#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AM-MTL-Net: 化学关联驱动的多任务学习模型

结构:
1. 共享编码器: 双流1D-CNN (NIR + Raman)
2. 门控融合: Gated Fusion 决定NIR/Raman各占多少
3. 任务特定解码器: 5个MLP头 (N, P, K, pH, OM)
4. 动态不确定性加权: 可学习的log_vars参数

设计原则:
- 控制参数量（600样本，编码器输出256维）
- 门控融合比concat更稳定
- GroupNorm替代BatchNorm（小batch更稳定）

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


# ============ 注意力模块 ============

class ECA1D(nn.Module):
    """Efficient Channel Attention for 1D"""
    
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) / gamma) + b))
        k = t if t % 2 == 1 else t + 1
        k = max(3, k)
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)  # (B, C, 1)
        y = y.squeeze(-1).unsqueeze(1)  # (B, 1, C)
        y = self.conv(y)  # (B, 1, C)
        y = torch.sigmoid(y).squeeze(1).unsqueeze(-1)  # (B, C, 1)
        return x * y


class GatedFusion(nn.Module):
    """
    门控融合模块
    
    g = sigmoid(W [e_nir; e_raman])
    e = g * e_nir + (1-g) * e_raman
    """
    
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 256):
        super().__init__()
        self.out_dim = out_dim
        
        self.proj_n = nn.Linear(in_dim, out_dim)
        self.proj_r = nn.Linear(in_dim, out_dim)
        
        self.gate = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
            nn.Sigmoid()
        )
    
    def forward(self, n: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            n: NIR向量 (B, in_dim)
            r: Raman向量 (B, in_dim)
        Returns:
            fused: (B, out_dim)
        """
        n_proj = self.proj_n(n)  # (B, out_dim)
        r_proj = self.proj_r(r)  # (B, out_dim)
        
        g = self.gate(torch.cat([n, r], dim=1))  # (B, out_dim)
        
        # 门控加权融合
        fused = g * n_proj + (1 - g) * r_proj
        return fused


# ============ 共享编码器 ============

class SpectralEncoder(nn.Module):
    """
    光谱编码器（控参版本）
    
    结构: 64 -> 128 -> 256
    每层: Conv1D + GroupNorm + GELU + Dropout + Pool
    最后: Global Average Pooling
    """
    
    def __init__(self,
                 input_length: int,
                 out_channels: int = 256,
                 dropout_rate: float = 0.2,
                 use_attention: bool = True,
                 num_groups: int = 8):
        super().__init__()
        
        self.out_channels = out_channels
        
        # 确保num_groups合理
        def get_groups(c):
            return min(num_groups, c)
        
        # 第一层: 64通道
        self.layer1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.GroupNorm(get_groups(64), 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.GroupNorm(get_groups(64), 64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate)
        )
        
        # 第二层: 128通道
        self.layer2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.GroupNorm(get_groups(128), 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.GroupNorm(get_groups(128), 128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate)
        )
        
        # 第三层: 256通道
        self.layer3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.GroupNorm(get_groups(256), 256),
            nn.GELU(),
            nn.Conv1d(256, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(get_groups(out_channels), out_channels),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate)
        )
        
        # 可选的通道注意力
        self.use_attention = use_attention
        if use_attention:
            self.attention = ECA1D(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, L)
        Returns:
            (B, out_channels)
        """
        x = self.layer1(x)  # (B, 64, L/2)
        x = self.layer2(x)  # (B, 128, L/4)
        x = self.layer3(x)  # (B, 256, L/8)
        
        if self.use_attention:
            x = self.attention(x)
        
        # Global Average Pooling
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)  # (B, 256)
        return x


# ============ 任务头 ============

class TaskHead(nn.Module):
    """
    任务特定解码器
    
    结构: 256 -> 128 -> 1
    """
    
    def __init__(self, 
                 in_dim: int = 256, 
                 hidden_dim: int = 128,
                 dropout_rate: float = 0.1):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)  # (B, 1)


# ============ 任务级融合模块 ============

class TaskSpecificGatedFusion(nn.Module):
    """
    任务级门控融合模块
    
    每个任务有独立的gate，允许不同任务学习不同的NIR/Raman融合权重。
    解决共享gate导致弱任务（P/K）被牺牲的问题。
    
    Args:
        task_names: 任务名称列表
        in_dim: 输入特征维度
        out_dim: 输出特征维度
        hidden: 门控网络隐藏层维度
    """
    
    def __init__(self,
                 task_names: List[str],
                 in_dim: int = 256,
                 out_dim: int = 256,
                 hidden: int = 128):
        super().__init__()
        
        self.task_names = task_names
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # 共享投影层
        self.proj_n = nn.Linear(in_dim, out_dim)
        self.proj_r = nn.Linear(in_dim, out_dim)
        
        # 每任务独立的gate
        self.task_gates = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(in_dim * 2, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, out_dim),
                nn.Sigmoid()
            )
            for task in task_names
        })
    
    def forward(self, 
                n: torch.Tensor, 
                r: torch.Tensor,
                task_name: str = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            n: NIR编码 (B, in_dim)
            r: Raman编码 (B, in_dim)
            task_name: 如果指定，只返回该任务的融合结果
        
        Returns:
            如果task_name指定: 返回 (B, out_dim)
            否则: 返回 {task_name: (B, out_dim)} 字典
        """
        n_proj = self.proj_n(n)  # (B, out_dim)
        r_proj = self.proj_r(r)  # (B, out_dim)
        concat = torch.cat([n, r], dim=1)  # (B, in_dim*2)
        
        if task_name is not None:
            g = self.task_gates[task_name](concat)
            return g * n_proj + (1 - g) * r_proj
        else:
            results = {}
            for task in self.task_names:
                g = self.task_gates[task](concat)
                results[task] = g * n_proj + (1 - g) * r_proj
            return results
    
    def get_gate_weights(self, n: torch.Tensor, r: torch.Tensor) -> Dict[str, torch.Tensor]:
        """获取各任务的gate权重（用于可视化/分析）"""
        concat = torch.cat([n, r], dim=1)
        return {task: self.task_gates[task](concat) for task in self.task_names}


# ============ AM-MTL-Net主模型 ============

class AM_MTL_Net(nn.Module):
    """
    化学关联驱动的多任务学习网络
    
    Args:
        nir_length: NIR光谱长度
        raman_length: Raman光谱长度
        num_tasks: 任务数量（默认5: N, P, K, pH, OM）
        task_names: 任务名称列表
        encoder_dim: 编码器输出维度
        fusion_dim: 融合后维度
        fusion_hidden: 门控融合隐藏层
        head_hidden: 任务头隐藏层
        encoder_dropout: 编码器dropout
        head_dropout: 任务头dropout
        use_attention: 是否使用通道注意力
        use_duw: 是否使用动态不确定性加权
        task_specific_fusion: 是否使用任务级融合（解决弱任务被压制问题）
    """
    
    def __init__(self,
                 nir_length: int = 1844,
                 raman_length: int = 1401,  # ROI裁剪后
                 num_tasks: int = 5,
                 task_names: List[str] = None,
                 encoder_dim: int = 256,
                 fusion_dim: int = 256,
                 fusion_hidden: int = 128,
                 head_hidden: int = 128,
                 encoder_dropout: float = 0.2,
                 head_dropout: float = 0.1,
                 use_attention: bool = True,
                 use_duw: bool = True,
                 task_specific_fusion: bool = False,
                 use_amplitude_features: bool = False):  # 新增：幅值特征
        super().__init__()
        
        self.num_tasks = num_tasks
        self.task_names = task_names or ['N', 'P', 'K', 'pH', 'OM']
        self.use_duw = use_duw
        self.fusion_dim = fusion_dim
        self.task_specific_fusion = task_specific_fusion
        self.use_amplitude_features = use_amplitude_features
        
        # 幅值特征维度（nir_mean, nir_std, nir_l2, raman_l2 = 4维）
        self.amplitude_dim = 4 if use_amplitude_features else 0
        
        # 共享编码器
        self.nir_encoder = SpectralEncoder(
            input_length=nir_length,
            out_channels=encoder_dim,
            dropout_rate=encoder_dropout,
            use_attention=use_attention
        )
        self.raman_encoder = SpectralEncoder(
            input_length=raman_length,
            out_channels=encoder_dim,
            dropout_rate=encoder_dropout,
            use_attention=use_attention
        )
        
        # 门控融合（支持任务级或共享）
        if task_specific_fusion:
            # 每任务独立gate，解决弱任务被压制问题
            self.fusion = TaskSpecificGatedFusion(
                task_names=self.task_names,
                in_dim=encoder_dim,
                out_dim=fusion_dim,
                hidden=fusion_hidden
            )
        else:
            # 共享gate（原始设计）
            self.fusion = GatedFusion(
                in_dim=encoder_dim,
                hidden=fusion_hidden,
                out_dim=fusion_dim
            )
        
        # 任务特定头（输入维度包含幅值特征）
        self.head_input_dim = fusion_dim + self.amplitude_dim
        self.task_heads = nn.ModuleDict({
            task: TaskHead(self.head_input_dim, head_hidden, head_dropout)
            for task in self.task_names
        })
        
        # 动态不确定性加权参数
        if use_duw:
            # log_vars = log(σ²), 初始化为0表示σ²=1
            self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, 
                nir: torch.Tensor, 
                raman: torch.Tensor,
                nir_raw: torch.Tensor = None,
                raman_raw: torch.Tensor = None,
                return_features: bool = False,
                modality: str = "fusion") -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            nir: (B, 1, L_nir) 预处理后的NIR光谱
            raman: (B, 1, L_raman) 预处理后的Raman光谱
            nir_raw: (B, 1, L_nir) 原始NIR光谱（用于幅值特征，可选）
            raman_raw: (B, 1, L_raman) 原始Raman光谱（用于幅值特征，可选）
            return_features: 是否返回中间特征
            modality: 模态选择
                - "fusion": 双流融合 (默认)
                - "nir_only": 仅使用NIR
                - "raman_only": 仅使用Raman
        
        Returns:
            predictions: {task_name: (B, 1)}
            或 (predictions, features) if return_features
        """
        # 编码
        e_nir = self.nir_encoder(nir)  # (B, 256)
        e_raman = self.raman_encoder(raman)  # (B, 256)
        
        # 计算幅值特征（如果启用且提供了原始光谱）
        amplitude_features = None
        if self.use_amplitude_features:
            if nir_raw is not None and raman_raw is not None:
                amplitude_features = self._compute_amplitude_features(nir_raw, raman_raw)
            else:
                # 如果没有原始光谱，用预处理后的近似
                amplitude_features = self._compute_amplitude_features(nir, raman)
        
        # 多任务预测
        predictions = {}
        
        # 根据模态选择特征
        if modality == "nir_only":
            # 仅使用NIR，跳过融合
            for task_name in self.task_names:
                head_input = self._concat_amplitude(e_nir, amplitude_features)
                predictions[task_name] = self.task_heads[task_name](head_input)
            shared = e_nir  # for return_features
        elif modality == "raman_only":
            # 仅使用Raman，跳过融合
            for task_name in self.task_names:
                head_input = self._concat_amplitude(e_raman, amplitude_features)
                predictions[task_name] = self.task_heads[task_name](head_input)
            shared = e_raman  # for return_features
        else:
            # 默认: 门控融合
            if self.task_specific_fusion:
                # 任务级融合：每个任务有独立的gate
                fused_features = self.fusion(e_nir, e_raman)  # Dict[task, Tensor]
                for task_name in self.task_names:
                    head_input = self._concat_amplitude(fused_features[task_name], amplitude_features)
                    predictions[task_name] = self.task_heads[task_name](head_input)
                shared = None  # 任务级融合没有单一shared表示
            else:
                # 共享融合
                shared = self.fusion(e_nir, e_raman)  # (B, 256)
                for task_name in self.task_names:
                    head_input = self._concat_amplitude(shared, amplitude_features)
                    predictions[task_name] = self.task_heads[task_name](head_input)
        
        if return_features:
            features = {
                'nir_embedding': e_nir,
                'raman_embedding': e_raman,
            }
            if shared is not None:
                features['shared_representation'] = shared
            if self.task_specific_fusion and modality == "fusion":
                features['task_fused'] = fused_features
            if amplitude_features is not None:
                features['amplitude'] = amplitude_features
            return predictions, features
        
        return predictions
    
    def get_task_weights(self) -> torch.Tensor:
        """获取DUW任务权重 (precision = 1/σ²)"""
        if self.use_duw:
            return torch.exp(-self.log_vars)
        return torch.ones(self.num_tasks)
    
    def get_task_uncertainties(self) -> torch.Tensor:
        """获取任务不确定性 (σ²)"""
        if self.use_duw:
            return torch.exp(self.log_vars)
        return torch.ones(self.num_tasks)

    def _compute_amplitude_features(self, nir: torch.Tensor, raman: torch.Tensor) -> torch.Tensor:
        """
        计算原始光谱的幅值特征（保留被SNV/L2归一化丢弃的尺度信息）
        
        Args:
            nir: NIR原始光谱 (B, nir_length) 或 (B, 1, nir_length)
            raman: Raman原始光谱 (B, raman_length) 或 (B, 1, raman_length)
            
        Returns:
            amplitude_features: (B, 4) 包含 [nir_mean, nir_std, nir_l2, raman_l2]
        """
        # 处理3D输入
        if nir.dim() == 3:
            nir = nir.squeeze(1)
        if raman.dim() == 3:
            raman = raman.squeeze(1)
        
        # 计算NIR特征
        nir_mean = nir.mean(dim=1, keepdim=True)  # (B, 1)
        nir_std = nir.std(dim=1, keepdim=True)    # (B, 1)
        nir_l2 = torch.norm(nir, p=2, dim=1, keepdim=True)  # (B, 1)
        
        # 计算Raman特征
        raman_l2 = torch.norm(raman, p=2, dim=1, keepdim=True)  # (B, 1)
        
        # 拼接幅值特征 (B, 4)
        amplitude_features = torch.cat([nir_mean, nir_std, nir_l2, raman_l2], dim=1)
        
        return amplitude_features
    
    def _concat_amplitude(self, features: torch.Tensor, amplitude_features: torch.Tensor) -> torch.Tensor:
        """
        将幅值特征拼接到融合特征
        
        Args:
            features: 融合特征 (B, fusion_dim)
            amplitude_features: 幅值特征 (B, 4)，如果为None则直接返回features
            
        Returns:
            concatenated: (B, fusion_dim + 4) 或 (B, fusion_dim)
        """
        if amplitude_features is None or not self.use_amplitude_features:
            return features
        return torch.cat([features, amplitude_features], dim=1)


# ============ 单任务基线模型（用于对比实验） ============

class STL_Net(nn.Module):
    """
    单任务学习模型（用于STL vs MTL对比）
    
    结构与AM-MTL-Net相同，但只有一个任务头
    """
    
    def __init__(self,
                 nir_length: int = 1844,
                 raman_length: int = 1401,
                 task_name: str = 'N',
                 encoder_dim: int = 256,
                 fusion_dim: int = 256,
                 fusion_hidden: int = 128,
                 head_hidden: int = 128,
                 encoder_dropout: float = 0.2,
                 head_dropout: float = 0.1,
                 use_attention: bool = True):
        super().__init__()
        
        self.task_name = task_name
        
        # 共享编码器
        self.nir_encoder = SpectralEncoder(
            input_length=nir_length,
            out_channels=encoder_dim,
            dropout_rate=encoder_dropout,
            use_attention=use_attention
        )
        self.raman_encoder = SpectralEncoder(
            input_length=raman_length,
            out_channels=encoder_dim,
            dropout_rate=encoder_dropout,
            use_attention=use_attention
        )
        
        # 门控融合
        self.fusion = GatedFusion(
            in_dim=encoder_dim,
            hidden=fusion_hidden,
            out_dim=fusion_dim
        )
        
        # 单任务头
        self.head = TaskHead(fusion_dim, head_hidden, head_dropout)
    
    def forward(self, nir: torch.Tensor, raman: torch.Tensor) -> torch.Tensor:
        e_nir = self.nir_encoder(nir)
        e_raman = self.raman_encoder(raman)
        shared = self.fusion(e_nir, e_raman)
        return self.head(shared)


# ============ 模型工厂函数 ============

def create_am_mtl_net(config: Dict = None, **kwargs) -> AM_MTL_Net:
    """
    创建AM-MTL-Net模型
    
    Args:
        config: 配置字典
        **kwargs: 其他参数
    
    Returns:
        AM_MTL_Net模型
    """
    default_config = {
        'nir_length': 1844,
        'raman_length': 1401,
        'num_tasks': 5,
        'task_names': ['N', 'P', 'K', 'pH', 'OM'],
        'encoder_dim': 256,
        'fusion_dim': 256,
        'fusion_hidden': 128,
        'head_hidden': 128,
        'encoder_dropout': 0.2,
        'head_dropout': 0.1,
        'use_attention': True,
        'use_duw': True,
        'use_amplitude_features': False  # 新增：是否使用幅值特征
    }
    
    if config:
        default_config.update(config)
    default_config.update(kwargs)
    
    return AM_MTL_Net(**default_config)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == '__main__':
    print("=" * 80)
    print("AM-MTL-Net 模型测试")
    print("=" * 80)
    
    # 创建模型
    model = create_am_mtl_net(
        nir_length=1844,
        raman_length=1401,  # ROI裁剪后
        use_duw=True
    )
    
    print(f"\n任务: {model.task_names}")
    print(f"DUW: {model.use_duw}")
    
    # 参数统计
    total, trainable = count_parameters(model)
    print(f"\n参数量:")
    print(f"  总计: {total:,}")
    print(f"  可训练: {trainable:,}")
    print(f"  模型大小: ~{total * 4 / 1024 / 1024:.2f} MB")
    
    # 测试前向传播
    batch_size = 8
    nir_input = torch.randn(batch_size, 1, 1844)
    raman_input = torch.randn(batch_size, 1, 1401)
    
    predictions, features = model(nir_input, raman_input, return_features=True)
    
    print(f"\n输出形状:")
    for task, pred in predictions.items():
        print(f"  {task}: {pred.shape}")
    
    print(f"\n特征形状:")
    for name, feat in features.items():
        print(f"  {name}: {feat.shape}")
    
    # DUW权重
    if model.use_duw:
        weights = model.get_task_weights()
        uncertainties = model.get_task_uncertainties()
        print(f"\n初始DUW权重:")
        for i, task in enumerate(model.task_names):
            print(f"  {task}: weight={weights[i].item():.4f}, σ²={uncertainties[i].item():.4f}")
    
    print("\n✓ 模型测试通过!")

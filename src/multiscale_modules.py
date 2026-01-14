#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多尺度池化和任务特定注意力模块
用于增强对 K/P 等弱信号属性的特征提取能力

设计思路:
1. 多尺度金字塔池化 (SPP): 捕获不同粒度的光谱特征
2. 任务特定注意力: 让每个任务学习关注自己需要的特征波段
3. 局部特征保留: 避免全局池化丢失局部信息
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScalePooling1D(nn.Module):
    """
    多尺度金字塔池化 (Spatial Pyramid Pooling for 1D)
    
    将特征图在多个尺度上池化，捕获局部和全局信息
    """
    
    def __init__(self, pool_sizes=[1, 2, 4, 8], pool_type='avg'):
        """
        Args:
            pool_sizes: 池化输出的尺寸列表，例如 [1, 2, 4, 8]
                        1 = 全局池化
                        2 = 分成2段
                        4 = 分成4段
                        8 = 分成8段
            pool_type: 'avg' 或 'max'
        """
        super().__init__()
        self.pool_sizes = pool_sizes
        self.pool_type = pool_type
        # 总输出维度 = sum(pool_sizes) * channels
        
    def forward(self, x):
        """
        Args:
            x: (B, C, L) 输入特征图
        Returns:
            (B, C * sum(pool_sizes)) 多尺度特征向量
        """
        B, C, L = x.shape
        features = []
        
        for size in self.pool_sizes:
            if self.pool_type == 'avg':
                pooled = F.adaptive_avg_pool1d(x, size)  # (B, C, size)
            else:
                pooled = F.adaptive_max_pool1d(x, size)  # (B, C, size)
            features.append(pooled.view(B, -1))  # (B, C * size)
        
        return torch.cat(features, dim=1)  # (B, C * sum(pool_sizes))
    
    def output_dim(self, channels):
        """计算输出维度"""
        return channels * sum(self.pool_sizes)


class TaskSpecificAttention(nn.Module):
    """
    任务特定注意力模块
    
    为每个任务学习独立的注意力权重，允许不同任务关注不同的特征维度
    """
    
    def __init__(self, in_dim, num_tasks, hidden_dim=64, dropout=0.1):
        """
        Args:
            in_dim: 输入特征维度
            num_tasks: 任务数量
            hidden_dim: 隐藏层维度
            dropout: dropout比例
        """
        super().__init__()
        self.num_tasks = num_tasks
        
        # 共享的特征变换
        self.shared_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # 每个任务的注意力权重生成器
        self.task_attention = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, in_dim),
                nn.Sigmoid()
            ) for _ in range(num_tasks)
        ])
        
    def forward(self, x):
        """
        Args:
            x: (B, D) 输入特征
        Returns:
            list of (B, D): 每个任务的加权特征
        """
        shared = self.shared_proj(x)  # (B, hidden_dim)
        
        weighted_features = []
        for attn in self.task_attention:
            weights = attn(shared)  # (B, D)
            weighted = x * weights  # (B, D) 元素级乘法
            weighted_features.append(weighted)
        
        return weighted_features


class SpectralBandAttention(nn.Module):
    """
    光谱波段注意力
    
    在空间维度（波长方向）上学习注意力，关注重要的光谱区域
    """
    
    def __init__(self, channels, num_bands=16, dropout=0.1):
        """
        Args:
            channels: 输入通道数
            num_bands: 将光谱分成多少个波段进行注意力
            dropout: dropout比例
        """
        super().__init__()
        self.num_bands = num_bands
        
        # 波段级注意力
        self.band_attn = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels // 4, 1),
        )
        
    def forward(self, x):
        """
        Args:
            x: (B, C, L) 输入特征图
        Returns:
            (B, C, L) 注意力加权后的特征图
        """
        B, C, L = x.shape
        
        # 将空间维度分成若干波段
        band_size = L // self.num_bands
        if band_size == 0:
            band_size = 1
            actual_bands = L
        else:
            actual_bands = self.num_bands
        
        # 计算每个波段的注意力
        band_features = []
        for i in range(actual_bands):
            start = i * band_size
            end = start + band_size if i < actual_bands - 1 else L
            band = x[:, :, start:end]  # (B, C, band_len)
            band_avg = band.mean(dim=-1)  # (B, C)
            band_features.append(band_avg)
        
        band_stack = torch.stack(band_features, dim=1)  # (B, num_bands, C)
        
        # 计算注意力分数
        attn_scores = self.band_attn(band_stack).squeeze(-1)  # (B, num_bands)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, num_bands)
        
        # 将注意力权重扩展回原始空间维度
        expanded_weights = torch.zeros(B, L, device=x.device)
        for i in range(actual_bands):
            start = i * band_size
            end = start + band_size if i < actual_bands - 1 else L
            expanded_weights[:, start:end] = attn_weights[:, i:i+1]
        
        # 应用注意力
        weighted = x * expanded_weights.unsqueeze(1)  # (B, C, L)
        
        return weighted + x  # 残差连接


class EnhancedEncoder(nn.Module):
    """
    增强型编码器
    
    结合多尺度池化和波段注意力，提取更丰富的特征
    """
    
    def __init__(
        self, 
        in_channels, 
        dropout_rate=0.3,
        use_groupnorm=False,
        num_groups=8,
        pool_sizes=[1, 2, 4, 8],
        use_band_attention=True,
        num_bands=16
    ):
        super().__init__()
        self.use_band_attention = use_band_attention
        
        # 归一化层工厂
        def get_norm(c):
            if use_groupnorm:
                return nn.GroupNorm(min(num_groups, c), c)
            return nn.BatchNorm1d(c)
        
        # 特征提取主干
        self.backbone = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, padding=7),
            get_norm(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=15, padding=7),
            get_norm(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate),

            nn.Conv1d(64, 128, kernel_size=11, padding=5),
            get_norm(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=11, padding=5),
            get_norm(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate),

            nn.Conv1d(128, 256, kernel_size=7, padding=3),
            get_norm(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=7, padding=3),
            get_norm(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate),

            nn.Conv1d(256, 512, kernel_size=5, padding=2),
            get_norm(512),
            nn.ReLU(inplace=True),
        )
        
        # 波段注意力
        if use_band_attention:
            self.band_attn = SpectralBandAttention(512, num_bands=num_bands)
        
        # 多尺度池化
        self.multi_scale_pool = MultiScalePooling1D(pool_sizes=pool_sizes)
        self.out_dim = self.multi_scale_pool.output_dim(512)
        
    def forward(self, x):
        """
        Args:
            x: (B, 1, L) 输入光谱
        Returns:
            (B, out_dim) 多尺度特征向量
        """
        feat = self.backbone(x)  # (B, 512, L')
        
        if self.use_band_attention:
            feat = self.band_attn(feat)  # (B, 512, L')
        
        return self.multi_scale_pool(feat)  # (B, out_dim)


class MultiScaleMTLModel(nn.Module):
    """
    多尺度多任务学习模型
    
    核心改进:
    1. 多尺度池化替代全局池化
    2. 波段注意力保留局部信息
    3. 任务特定注意力让每个任务关注自己需要的特征
    """
    
    def __init__(
        self,
        nir_channels=1845,
        raman_channels=3201,
        num_tasks=5,
        task_names=None,
        dropout_rate=0.3,
        use_groupnorm=False,
        num_groups=8,
        # 多尺度参数
        pool_sizes=[1, 2, 4, 8],
        use_band_attention=True,
        num_bands=16,
        # 任务特定注意力参数
        use_task_attention=True,
        task_attn_hidden=128,
        # 模态设置
        modality="fusion"
    ):
        super().__init__()
        
        self.modality = modality.lower()
        self.num_tasks = num_tasks
        self.task_names = task_names or [f'Task_{i}' for i in range(num_tasks)]
        self.use_task_attention = use_task_attention
        self.use_duw = True  # 支持DUW损失
        
        # DUW 所需的可学习日志方差参数
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        
        # 编码器
        encoder_kwargs = dict(
            dropout_rate=dropout_rate,
            use_groupnorm=use_groupnorm,
            num_groups=num_groups,
            pool_sizes=pool_sizes,
            use_band_attention=use_band_attention,
            num_bands=num_bands,
        )
        
        if self.modality in ["fusion", "both"]:
            self.nir_encoder = EnhancedEncoder(nir_channels, **encoder_kwargs)
            self.raman_encoder = EnhancedEncoder(raman_channels, **encoder_kwargs)
            encoder_out_dim = self.nir_encoder.out_dim * 2
        elif self.modality == "nir_only":
            self.nir_encoder = EnhancedEncoder(nir_channels, **encoder_kwargs)
            self.raman_encoder = None
            encoder_out_dim = self.nir_encoder.out_dim
        elif self.modality == "raman_only":
            self.nir_encoder = None
            self.raman_encoder = EnhancedEncoder(raman_channels, **encoder_kwargs)
            encoder_out_dim = self.raman_encoder.out_dim
        else:
            raise ValueError(f"不支持的模态: {modality}")
        
        # 特征压缩
        hidden_dim = 512
        self.feature_compress = nn.Sequential(
            nn.Linear(encoder_out_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim) if use_groupnorm else nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.LayerNorm(256) if use_groupnorm else nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
        )
        
        # 任务特定注意力
        if use_task_attention:
            self.task_attention = TaskSpecificAttention(
                in_dim=256, 
                num_tasks=num_tasks,
                hidden_dim=task_attn_hidden,
                dropout=dropout_rate
            )
        
        # 任务头部
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(64, 1)
            ) for _ in range(num_tasks)
        ])
        
    def forward(self, nir, raman, return_features=False, modality=None):
        """
        前向传播
        
        Args:
            modality: 可选，用于兼容训练器接口（但实际使用self.modality）
        """
        # 编码
        if self.modality == "fusion":
            nir_feat = self.nir_encoder(nir)
            raman_feat = self.raman_encoder(raman)
            fused = torch.cat([nir_feat, raman_feat], dim=1)
        elif self.modality == "nir_only":
            fused = self.nir_encoder(nir)
        else:  # raman_only
            fused = self.raman_encoder(raman)
        
        # 共享特征
        shared = self.feature_compress(fused)  # (B, 256)
        
        # 任务预测
        predictions = {}
        if self.use_task_attention:
            task_features = self.task_attention(shared)
            for i, (name, head) in enumerate(zip(self.task_names, self.task_heads)):
                predictions[name] = head(task_features[i])
        else:
            for name, head in zip(self.task_names, self.task_heads):
                predictions[name] = head(shared)
        
        if return_features:
            return predictions, {'shared': shared, 'fused': fused}
        return predictions

    def get_task_weights(self):
        """获取当前任务权重（用于DUW监控）"""
        # 转换为权重：weight = 1 / (2 * sigma^2), sigma^2 = exp(log_var)
        return torch.exp(-self.log_vars)


def create_multiscale_model(num_tasks=5, task_names=None, **kwargs):
    """工厂函数创建多尺度模型"""
    return MultiScaleMTLModel(
        num_tasks=num_tasks,
        task_names=task_names,
        **kwargs
    )


if __name__ == '__main__':
    print("=" * 60)
    print("多尺度多任务模型测试")
    print("=" * 60)
    
    # 测试多尺度池化
    print("\n1. 测试 MultiScalePooling1D:")
    pool = MultiScalePooling1D(pool_sizes=[1, 2, 4, 8])
    x = torch.randn(4, 512, 100)
    out = pool(x)
    print(f"   输入: {x.shape}")
    print(f"   输出: {out.shape}")
    print(f"   预期输出维度: {pool.output_dim(512)}")
    
    # 测试完整模型
    print("\n2. 测试 MultiScaleMTLModel (Fusion):")
    model = create_multiscale_model(
        num_tasks=5,
        task_names=['N', 'P', 'K', 'pH', 'OM'],
        nir_channels=1845,
        raman_channels=3201,
        modality="fusion"
    )
    
    nir = torch.randn(4, 1, 1845)
    raman = torch.randn(4, 1, 3201)
    preds = model(nir, raman)
    
    print(f"   预测输出:")
    for name, pred in preds.items():
        print(f"     {name}: {pred.shape}")
    
    params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {params:,}")
    
    # 测试 NIR-only 模式
    print("\n3. 测试 MultiScaleMTLModel (NIR-only):")
    model_nir = create_multiscale_model(
        num_tasks=5,
        task_names=['N', 'P', 'K', 'pH', 'OM'],
        modality="nir_only"
    )
    preds_nir = model_nir(nir, raman)
    params_nir = sum(p.numel() for p in model_nir.parameters())
    print(f"   参数量: {params_nir:,}")
    
    print("\n✓ 所有测试通过!")

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多任务模型定义：MultiTaskSpectralCNN
支持同时预测多种土壤成分（K值、氮、磷、有机质等）

v2.1 改进:
- 添加可选注意力机制（与AdvancedSpectralCNN一致）
"""

import torch
import torch.nn as nn
from src.attention_modules import (
    SEBlock1D, ECA1D, CBAM1D,
    AttentionPooling1D,
    GatedFusion, CrossGatedFusion, TwoTokenMHA, BandTokenCrossAttention
)


class MultiTaskSpectralCNN(nn.Module):
    """
    多任务光谱CNN模型
    支持同时预测多个土壤成分指标
    """

    def __init__(
        self, 
        nir_channels=1845, 
        raman_channels=3201, 
        num_tasks=4, 
        dropout_rate=0.3, 
        task_names=None,
        # 注意力参数 (v2.1)
        use_groupnorm=False,
        num_groups=8,
        channel_attention="none",
        se_reduction=16,
        eca_kernel_size=0,
        cbam_reduction=16,
        cbam_spatial_kernel=7,
        pooling_type="avg",
        pooling_hidden=128,
        pooling_dropout=0.0,
        fusion_type="concat",
        fusion_dim=256,
        attn_heads=4,
        attn_dropout=0.1,
        band_tokens=8,
        gate_hidden=64
    ):
        """
        Args:
            nir_channels: NIR光谱通道数
            raman_channels: Raman光谱通道数
            num_tasks: 预测任务数量（默认4：N、P、K、OM）
            dropout_rate: Dropout比例
            task_names: 任务名称列表，如['N', 'P', 'K', 'OM']
            (其他注意力参数同AdvancedSpectralCNN)
        """
        super(MultiTaskSpectralCNN, self).__init__()

        self.nir_channels = nir_channels
        self.raman_channels = raman_channels
        self.num_tasks = num_tasks
        self.task_names = task_names or [f'Task_{i}' for i in range(num_tasks)]
        
        # 注意力配置
        self.use_groupnorm = use_groupnorm
        self.num_groups = num_groups
        self.channel_attention = channel_attention.lower()
        self.pooling_type = pooling_type.lower()
        self.fusion_type = fusion_type.lower()
        self.fusion_dim = fusion_dim
        
        # 参数校验
        if fusion_type in ["mha2", "band_cross_attn"] and fusion_dim % attn_heads != 0:
            raise ValueError(f"fusion_dim={fusion_dim} 必须能被 attn_heads={attn_heads} 整除")
        if fusion_type == "band_cross_attn" and band_tokens < 2:
            raise ValueError(f"band_tokens={band_tokens} 必须 >= 2")

        # 归一化层工厂函数
        def get_norm_layer(num_channels):
            if use_groupnorm:
                return nn.GroupNorm(num_groups=min(num_groups, num_channels), 
                                   num_channels=num_channels)
            else:
                return nn.BatchNorm1d(num_channels)

        # 构建分支（不包含最后的池化层）
        def make_branch():
            layers = [
                nn.Conv1d(1, 64, kernel_size=15, padding=7),
                get_norm_layer(64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 64, kernel_size=15, padding=7),
                get_norm_layer(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),

                nn.Conv1d(64, 128, kernel_size=11, padding=5),
                get_norm_layer(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 128, kernel_size=11, padding=5),
                get_norm_layer(128),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),

                nn.Conv1d(128, 256, kernel_size=7, padding=3),
                get_norm_layer(256),
                nn.ReLU(inplace=True),
                nn.Conv1d(256, 256, kernel_size=7, padding=3),
                get_norm_layer(256),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),

                nn.Conv1d(256, 512, kernel_size=5, padding=2),
                get_norm_layer(512),
                nn.ReLU(inplace=True),
            ]
            
            # 添加通道注意力
            if self.channel_attention in ["se", "squeeze_excitation"]:
                layers.append(SEBlock1D(channels=512, reduction=se_reduction, dropout=pooling_dropout))
            elif self.channel_attention in ["eca", "eca1d"]:
                layers.append(ECA1D(channels=512, k_size=eca_kernel_size))
            elif self.channel_attention in ["cbam", "cbam1d"]:
                layers.append(CBAM1D(
                    channels=512, 
                    reduction=cbam_reduction, 
                    spatial_kernel=cbam_spatial_kernel
                ))
            
            return nn.Sequential(*layers)

        # ===== 共享特征提取器 =====
        self.nir_branch = make_branch()
        self.raman_branch = make_branch()
        
        # 池化层
        if self.pooling_type == "attn":
            self.attn_pool_n = AttentionPooling1D(
                channels=512, 
                hidden=pooling_hidden, 
                dropout=pooling_dropout
            )
            self.attn_pool_r = AttentionPooling1D(
                channels=512, 
                hidden=pooling_hidden, 
                dropout=pooling_dropout
            )
        
        # 融合模块
        if self.fusion_type == "gate":
            self.gate_fusion = GatedFusion(
                in_dim=512, 
                hidden=gate_hidden, 
                out_dim=fusion_dim
            )
        elif self.fusion_type == "cross_gate":
            self.cross_gate_fusion = CrossGatedFusion(
                dim=512, 
                hidden=gate_hidden, 
                out_dim=fusion_dim
            )
        elif self.fusion_type == "mha2":
            self.mha2_fusion = TwoTokenMHA(
                dim=fusion_dim,
                heads=attn_heads, 
                dropout=attn_dropout
            )
            self.proj_n = nn.Linear(512, fusion_dim)
            self.proj_r = nn.Linear(512, fusion_dim)
        elif self.fusion_type == "band_cross_attn":
            self.band_cross_attn_fusion = BandTokenCrossAttention(
                channels=512, 
                tokens=band_tokens, 
                dim=fusion_dim, 
                heads=attn_heads, 
                dropout=attn_dropout
            )
        
        # 计算融合后的维度
        if self.fusion_type == "concat":
            fused_dim = 1024
        else:
            fused_dim = fusion_dim

        # ===== 共享融合层 =====
        self.shared_fusion = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512) if use_groupnorm else nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.LayerNorm(256) if use_groupnorm else nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
        )

        # ===== 任务特定头部 =====
        # 为每个任务创建独立的预测头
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

    def forward(self, nir, raman, return_features=False):
        """
        前向传播
        
        Args:
            nir: NIR光谱输入 (B, 1, L_nir)
            raman: Raman光谱输入 (B, 1, L_raman)
            return_features: 是否返回中间特征（用于可视化）
        
        Returns:
            predictions: 字典 {task_name: prediction_tensor}
            或 (predictions, features) 如果return_features=True
        """
        # 特征提取 (B, 512, L')
        feat_nir = self.nir_branch(nir)
        feat_raman = self.raman_branch(raman)
        
        # 池化
        if self.pooling_type == "avg":
            vec_n = torch.nn.functional.adaptive_avg_pool1d(feat_nir, 1).squeeze(-1)  # (B, 512)
            vec_r = torch.nn.functional.adaptive_avg_pool1d(feat_raman, 1).squeeze(-1)  # (B, 512)
        else:  # attn
            vec_n = self.attn_pool_n(feat_nir)  # (B, 512)
            vec_r = self.attn_pool_r(feat_raman)  # (B, 512)
        
        # 融合
        if self.fusion_type == "concat":
            fused = torch.cat([vec_n, vec_r], dim=1)  # (B, 1024)
        elif self.fusion_type == "gate":
            fused = self.gate_fusion(vec_n, vec_r)  # (B, fusion_dim)
        elif self.fusion_type == "cross_gate":
            fused = self.cross_gate_fusion(vec_n, vec_r)  # (B, fusion_dim)
        elif self.fusion_type == "mha2":
            vec_n = self.proj_n(vec_n)  # (B, fusion_dim)
            vec_r = self.proj_r(vec_r)  # (B, fusion_dim)
            fused = self.mha2_fusion(vec_n, vec_r)  # (B, fusion_dim)
        elif self.fusion_type == "band_cross_attn":
            fused = self.band_cross_attn_fusion(feat_nir, feat_raman)  # (B, fusion_dim)
        else:
            raise ValueError(f"不支持的融合类型: {self.fusion_type}")

        # 共享特征
        shared_features = self.shared_fusion(fused)  # (B, 256)

        # 多任务预测
        predictions = {}
        for i, (task_name, head) in enumerate(zip(self.task_names, self.task_heads)):
            predictions[task_name] = head(shared_features)  # (B, 1)

        if return_features:
            features = {
                'nir_features': vec_n,
                'raman_features': vec_r,
                'fused_features': fused,
                'shared_features': shared_features
            }
            return predictions, features
        
        return predictions

    def get_task_prediction(self, nir, raman, task_name):
        """
        获取单个任务的预测结果
        
        Args:
            nir: NIR光谱输入
            raman: Raman光谱输入
            task_name: 任务名称
        
        Returns:
            prediction: 该任务的预测值
        """
        predictions = self.forward(nir, raman)
        return predictions[task_name]


class MultiTaskWithWeights(nn.Module):
    """
    带可学习权重的多任务模型
    自动平衡不同任务的损失
    """
    
    def __init__(self, base_model, num_tasks):
        super(MultiTaskWithWeights, self).__init__()
        self.base_model = base_model
        self.num_tasks = num_tasks
        
        # 可学习的任务权重（使用对数参数化避免负值）
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
    
    def forward(self, nir, raman):
        return self.base_model(nir, raman)
    
    def get_task_weights(self):
        """获取当前任务权重"""
        # 转换为权重：weight = 1 / (2 * sigma^2), sigma^2 = exp(log_var)
        return torch.exp(-self.log_vars)
    
    def compute_weighted_loss(self, predictions, targets, criterion):
        """
        计算加权多任务损失
        
        Args:
            predictions: 字典 {task_name: pred}
            targets: 字典 {task_name: target}
            criterion: 损失函数
        
        Returns:
            total_loss: 总损失
            task_losses: 各任务损失字典
        """
        task_losses = {}
        total_loss = 0
        
        for i, task_name in enumerate(self.base_model.task_names):
            if task_name in predictions and task_name in targets:
                loss = criterion(predictions[task_name], targets[task_name])
                
                # 自适应权重：loss_weighted = loss / (2 * sigma^2) + log(sigma)
                precision = torch.exp(-self.log_vars[i])
                weighted_loss = precision * loss + self.log_vars[i]
                
                task_losses[task_name] = loss.item()
                total_loss += weighted_loss
        
        return total_loss, task_losses


def create_multitask_model(num_tasks=4, task_names=None, use_adaptive_weights=False, **kwargs):
    """
    创建多任务模型的工厂函数
    
    Args:
        num_tasks: 任务数量
        task_names: 任务名称列表
        use_adaptive_weights: 是否使用自适应权重
        **kwargs: 传递给MultiTaskSpectralCNN的其他参数
    
    Returns:
        model: 多任务模型
    """
    base_model = MultiTaskSpectralCNN(
        num_tasks=num_tasks,
        task_names=task_names,
        **kwargs
    )
    
    if use_adaptive_weights:
        return MultiTaskWithWeights(base_model, num_tasks)
    
    return base_model


if __name__ == '__main__':
    # 测试模型
    print("=" * 80)
    print("多任务光谱CNN模型测试")
    print("=" * 80)
    
    # 创建模型
    task_names = ['N', 'P', 'K', 'OM']
    model = create_multitask_model(
        num_tasks=4,
        task_names=task_names,
        nir_channels=1845,
        raman_channels=3201,
        dropout_rate=0.3
    )
    
    # 测试输入
    batch_size = 8
    nir_input = torch.randn(batch_size, 1, 1845)
    raman_input = torch.randn(batch_size, 1, 3201)
    
    # 前向传播
    predictions = model(nir_input, raman_input)
    
    print("\n模型输出:")
    for task_name, pred in predictions.items():
        print(f"  {task_name}: {pred.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型参数:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  模型大小: ~{total_params * 4 / 1024 / 1024:.2f} MB")
    
    print("\n✓ 模型测试通过!")

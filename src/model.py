#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型定义入口：AdvancedSpectralCNN v2.0
将模型从旧版脚本中抽离，作为统一可复用的导入点。

v2.0 改进:
- 支持 GroupNorm/LayerNorm 替换 BatchNorm（小样本更稳定）
- 可配置归一化方式（use_groupnorm参数）

v2.1 改进:
- 添加可选注意力机制：SE/ECA/CBAM（分支内通道注意力）
- 添加可选池化方式：avg/attn（AttentionPooling）
- 添加可选融合方式：concat/gate/cross_gate/mha2/band_cross_attn
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.attention_modules import (
    SEBlock1D, ECA1D, CBAM1D,
    AttentionPooling1D,
    GatedFusion, CrossGatedFusion, TwoTokenMHA, BandTokenCrossAttention
)


class AdvancedSpectralCNN(nn.Module):
    """
    专为光谱数据设计的高级1D CNN
    
    Args:
        nir_channels: NIR光谱通道数（默认1845）
        raman_channels: Raman光谱通道数（默认3201）
        dropout_rate: Dropout比例（默认0.3）
        use_groupnorm: 是否使用GroupNorm替换BatchNorm（小样本推荐True）
        num_groups: GroupNorm的分组数（默认8）
        
        # 注意力机制参数 (v2.1)
        channel_attention: 分支内通道注意力类型 (none|se|eca|cbam)
        se_reduction: SE模块的reduction比例（默认16）
        eca_kernel_size: ECA模块的卷积核大小（0=auto）
        cbam_reduction: CBAM通道注意力的reduction比例（默认16）
        cbam_spatial_kernel: CBAM空间注意力的卷积核大小（默认7）
        
        pooling_type: 池化方式 (avg|attn)
        pooling_hidden: AttentionPooling的隐藏层大小（默认128）
        pooling_dropout: AttentionPooling的dropout（默认0.0）
        
        fusion_type: 融合方式 (concat|gate|cross_gate|mha2|band_cross_attn)
        fusion_dim: 融合输出维度（默认256）
        attn_heads: MHA的头数（默认4）
        attn_dropout: 注意力模块的dropout（默认0.1）
        band_tokens: BandTokenCrossAttention的谱段数量（默认8）
        gate_hidden: 门控融合的隐藏层大小（默认64）
    """

    def __init__(
        self, 
        nir_channels=1845, 
        raman_channels=3201, 
        dropout_rate=0.3,
        use_groupnorm=True, 
        num_groups=8,
        # 注意力参数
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
        super(AdvancedSpectralCNN, self).__init__()

        self.nir_channels = nir_channels
        self.raman_channels = raman_channels
        self.use_groupnorm = use_groupnorm
        self.num_groups = num_groups
        
        # 注意力配置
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
                # GroupNorm: 将通道分组，每组内归一化（不受batch size影响）
                return nn.GroupNorm(num_groups=min(num_groups, num_channels), 
                                   num_channels=num_channels)
            else:
                # BatchNorm: 传统方法
                return nn.BatchNorm1d(num_channels)

        # 构建分支（不包含最后的池化层，以便插入注意力模块）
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
            
            # 在末尾添加通道注意力模块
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

        # NIR和Raman分支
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
        # else: 使用 avg pooling（在forward中）
        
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
                dim=fusion_dim,  # 需要先投影到fusion_dim
                heads=attn_heads, 
                dropout=attn_dropout
            )
            # 添加投影层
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
        # else: concat（在forward中）
        
        # 计算融合后的维度
        if self.fusion_type == "concat":
            fused_dim = 1024  # 512 + 512
        else:
            fused_dim = fusion_dim
        
        # 回归头（全连接层使用LayerNorm，更稳定）
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512) if use_groupnorm else nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.LayerNorm(256) if use_groupnorm else nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128) if use_groupnorm else nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

    def forward(self, nir, raman):
        # 输入形状: (B, C=1, L)
        # 分支特征提取 (B, 512, L')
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
            # 注意：使用特征图而不是池化后的向量
            fused = self.band_cross_attn_fusion(feat_nir, feat_raman)  # (B, fusion_dim)
        else:
            raise ValueError(f"不支持的融合类型: {self.fusion_type}")

        # 回归头
        out = self.head(fused)
        return out


class LegacyAdvancedSpectralCNN(nn.Module):
    """
    Legacy AdvancedSpectralCNN (20251231 checkpoints).

    This architecture matches state dict keys that include:
    - nir_branch / raman_branch
    - attention (MultiheadAttention)
    - fusion (MLP head)
    """

    def __init__(
        self,
        dropout_rate: float = 0.35,
        num_heads: int = 1,
        pool: str = "max",
        attention_residual: bool = True,
        attention_batch_first: bool = False,
    ) -> None:
        super().__init__()
        self.pool = pool
        self.attention_residual = attention_residual
        self.attention_batch_first = attention_batch_first

        def make_branch() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=15, padding=7),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 64, kernel_size=15, padding=7),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),
                nn.Conv1d(64, 128, kernel_size=11, padding=5),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 128, kernel_size=11, padding=5),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),
                nn.Conv1d(128, 256, kernel_size=7, padding=3),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Conv1d(256, 256, kernel_size=7, padding=3),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout_rate),
                nn.Conv1d(256, 512, kernel_size=5, padding=2),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
            )

        self.nir_branch = make_branch()
        self.raman_branch = make_branch()
        self.attention = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=num_heads,
            batch_first=attention_batch_first,
        )
        self.fusion = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    def _pool(self, feat: torch.Tensor) -> torch.Tensor:
        if self.pool == "max":
            return F.adaptive_max_pool1d(feat, 1).squeeze(-1)
        return F.adaptive_avg_pool1d(feat, 1).squeeze(-1)

    def forward(self, nir: torch.Tensor, raman: torch.Tensor) -> torch.Tensor:
        feat_nir = self.nir_branch(nir)
        feat_raman = self.raman_branch(raman)

        vec_n = self._pool(feat_nir)
        vec_r = self._pool(feat_raman)

        if self.attention_batch_first:
            tokens = torch.stack([vec_n, vec_r], dim=1)
        else:
            tokens = torch.stack([vec_n, vec_r], dim=0)

        attn_out, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        if self.attention_residual:
            attn_out = attn_out + tokens

        if self.attention_batch_first:
            fused = attn_out.reshape(attn_out.shape[0], -1)
        else:
            fused = attn_out.transpose(0, 1).reshape(attn_out.shape[1], -1)
        return self.fusion(fused)

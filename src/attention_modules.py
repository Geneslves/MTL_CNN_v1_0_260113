"""
注意力机制模块集合
包含: SE/ECA/CBAM(分支内注意力), AttentionPooling(池化注意力), 
     GatedFusion/CrossGatedFusion/TwoTokenMHA/BandTokenCrossAttention(跨模态融合)
"""

import math
import torch
import torch.nn as nn


# ============ 分支内注意力 (Channel Attention) ============

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation Block for 1D (通道注意力)"""
    
    def __init__(self, channels: int, reduction: int = 16, dropout: float = 0.0):
        super().__init__()
        hidden = max(4, channels // max(1, int(reduction)))
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        b, c, _ = x.shape
        y = self.avg_pool(x).view(b, c)  # (B, C)
        y = self.fc(y).view(b, c, 1)     # (B, C, 1)
        return x * y


class ECA1D(nn.Module):
    """Efficient Channel Attention for 1D (更轻量的通道注意力)"""
    
    def __init__(self, channels: int, k_size: int = 0, gamma: int = 2, b: int = 1):
        super().__init__()
        # k_size=0 采用自动映射策略
        if not k_size or int(k_size) <= 0:
            t = int(abs((math.log2(max(channels, 2)) / gamma) + b))
            k = t if t % 2 == 1 else t + 1
            k = max(3, k)
        else:
            k = int(k_size)
            if k % 2 == 0:
                k += 1
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        y = self.avg_pool(x)                        # (B, C, 1)
        y = y.squeeze(-1).unsqueeze(1)              # (B, 1, C)
        y = self.conv(y)                            # (B, 1, C)
        y = torch.sigmoid(y).squeeze(1).unsqueeze(-1)  # (B, C, 1)
        return x * y


class CBAM1D(nn.Module):
    """Convolutional Block Attention Module for 1D (通道+空间注意力)"""
    
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(4, channels // max(1, int(reduction)))
        
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        
        # Spatial attention (1D)
        k = int(spatial_kernel)
        if k % 2 == 0:
            k += 1
        k = max(3, k)
        self.spatial_conv = nn.Conv1d(2, 1, kernel_size=k, padding=k // 2, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C, L)
        """
        b, c, _ = x.shape
        
        # Channel attention
        avg = self.avg_pool(x).view(b, c)
        mx = self.max_pool(x).view(b, c)
        ch = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1)
        x = x * ch
        
        # Spatial attention (1D)
        avg_out = torch.mean(x, dim=1, keepdim=True)      # (B, 1, L)
        max_out, _ = torch.max(x, dim=1, keepdim=True)    # (B, 1, L)
        sp = torch.cat([avg_out, max_out], dim=1)         # (B, 2, L)
        sp = torch.sigmoid(self.spatial_conv(sp))         # (B, 1, L)
        return x * sp


# ============ 池化注意力 ============

class AttentionPooling1D(nn.Module):
    """沿光谱轴的注意力池化 (学习哪些波段位置更重要)"""
    
    def __init__(self, channels: int, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, L)
        Returns:
            (B, C)
        """
        a = self.score(x)                   # (B, 1, L)
        w = torch.softmax(a, dim=-1)        # (B, 1, L)
        pooled = torch.sum(x * w, dim=-1)   # (B, C)
        return pooled


# ============ 跨模态融合注意力 ============

class GatedFusion(nn.Module):
    """门控融合 (Gated Multimodal Unit)"""
    
    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = None):
        super().__init__()
        self.out_dim = out_dim or in_dim
        self.proj_n = nn.Linear(in_dim, self.out_dim)
        self.proj_r = nn.Linear(in_dim, self.out_dim)
        self.gate = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.out_dim),
            nn.Sigmoid()
        )
    
    def forward(self, n: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            n: NIR向量 (B, in_dim)
            r: Raman向量 (B, in_dim)
        Returns:
            (B, out_dim)
        """
        n2 = self.proj_n(n)
        r2 = self.proj_r(r)
        g = self.gate(torch.cat([n, r], dim=1))
        return g * n2 + (1 - g) * r2


class CrossGatedFusion(nn.Module):
    """交叉门控融合 (NIR用Raman调制, Raman用NIR调制)"""
    
    def __init__(self, dim: int, hidden: int = 64, out_dim: int = None):
        super().__init__()
        self.out_dim = out_dim or dim
        self.proj = nn.Linear(dim, self.out_dim)
        self.g_nr = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.out_dim),
            nn.Sigmoid()
        )
        self.g_rn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.out_dim),
            nn.Sigmoid()
        )
    
    def forward(self, n: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            n: NIR向量 (B, dim)
            r: Raman向量 (B, dim)
        Returns:
            (B, out_dim)
        """
        n2 = self.proj(n)
        r2 = self.proj(r)
        gn = self.g_nr(r)   # Raman生成对NIR的门
        gr = self.g_rn(n)   # NIR生成对Raman的门
        n3 = gn * n2
        r3 = gr * r2
        return 0.5 * (n3 + r3)


class TwoTokenMHA(nn.Module):
    """两Token多头注意力 (将NIR/Raman视为两个token)"""
    
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 必须能被 heads={heads} 整除"
        self.mha = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=heads, 
            dropout=dropout, 
            batch_first=True
        )
    
    def forward(self, n: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            n: NIR向量 (B, dim)
            r: Raman向量 (B, dim)
        Returns:
            (B, dim)
        """
        tokens = torch.stack([n, r], dim=1)  # (B, 2, dim)
        out, _ = self.mha(tokens, tokens, tokens, need_weights=False)
        return out.mean(dim=1)  # (B, dim)


class BandTokenCrossAttention(nn.Module):
    """谱段交叉融合注意力 (将光谱切成多个谱段token做交叉注意力)"""
    
    def __init__(
        self, 
        channels: int, 
        tokens: int = 8, 
        dim: int = 256, 
        heads: int = 4, 
        dropout: float = 0.1
    ):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} 必须能被 heads={heads} 整除"
        assert tokens >= 2, f"tokens={tokens} 必须 >= 2"
        
        self.tokens = tokens
        self.proj_n = nn.Linear(channels, dim)
        self.proj_r = nn.Linear(channels, dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=heads, 
            dropout=dropout, 
            batch_first=True
        )
        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True)
        )
    
    def _to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        将 (B, C, L) 切成 (B, T, C) tokens
        """
        b, c, l = x.shape
        t = self.tokens
        # Pad to multiple of t
        pad = (t - (l % t)) % t
        if pad:
            x = torch.nn.functional.pad(x, (0, pad))
            l = l + pad
        # Reshape and mean
        x = x.view(b, c, t, l // t).mean(dim=-1)  # (B, C, T)
        return x.permute(0, 2, 1).contiguous()    # (B, T, C)
    
    def forward(self, feat_n: torch.Tensor, feat_r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_n: NIR特征 (B, C, L)
            feat_r: Raman特征 (B, C, L)
        Returns:
            (B, dim)
        """
        n = self._to_tokens(feat_n)           # (B, T, C)
        r = self._to_tokens(feat_r)           # (B, T, C)
        n = self.proj_n(n)                    # (B, T, dim)
        r = self.proj_r(r)                    # (B, T, dim)
        out, _ = self.attn(n, r, r, need_weights=False)  # (B, T, dim)
        out = self.out(out)
        return out.mean(dim=1)                # (B, dim)

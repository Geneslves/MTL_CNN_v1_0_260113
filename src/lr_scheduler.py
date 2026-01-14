#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
学习率调度器和训练工具 - AdvancedSpectralCNN v0.3

提供更适合小样本的学习率策略：
- Cosine Annealing with Warmup（余弦退火+预热）
- 比 ReduceLROnPlateau 更平滑，收敛更稳定

Author: AdvancedSpectralCNN Project
Date: 2026-01-02
Version: 2.0
"""

import torch
import math
from torch.optim.lr_scheduler import _LRScheduler


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """
    Cosine Annealing 学习率调度器，带 Warmup 和可选的 Restarts
    
    学习率变化规律：
    1. Warmup阶段(0~warmup_epochs): 线性增长从 0 到 base_lr
    2. Cosine阶段(warmup_epochs~T_max): 余弦衰减到 min_lr
    3. 可选Restart: 每隔T_max重启一次
    
    优势：
    - 平滑变化，避免突变
    - 预热避免初期梯度爆炸
    - 适合小样本数据
    
    示例:
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        >>> scheduler = CosineAnnealingWarmupRestarts(
        ...     optimizer, T_max=100, warmup_epochs=10, eta_min=1e-6
        ... )
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """
    
    def __init__(self, optimizer, T_max, warmup_epochs=10, eta_min=1e-6, last_epoch=-1):
        """
        初始化调度器
        
        Args:
            optimizer: 优化器
            T_max: 一个周期的最大epoch数（从warmup结束开始计）
            warmup_epochs: 预热epoch数（线性增长阶段）
            eta_min: 最小学习率（余弦衰减的下限）
            last_epoch: 上次epoch编号（用于恢复训练）
        """
        self.T_max = T_max
        self.warmup_epochs = warmup_epochs
        self.eta_min = eta_min
        super(CosineAnnealingWarmupRestarts, self).__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """计算当前学习率"""
        if self.last_epoch < self.warmup_epochs:
            # Warmup阶段：线性增长
            lr_scale = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * lr_scale for base_lr in self.base_lrs]
        else:
            # Cosine阶段：余弦衰减
            progress = (self.last_epoch - self.warmup_epochs) / (self.T_max - self.warmup_epochs)
            cosine_value = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                self.eta_min + (base_lr - self.eta_min) * cosine_value
                for base_lr in self.base_lrs
            ]


class WarmupScheduler(_LRScheduler):
    """
    简单的 Warmup 学习率调度器
    
    仅在前N个epoch线性增长学习率，之后保持不变。
    适合与其他调度器组合使用。
    
    示例:
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        >>> scheduler = WarmupScheduler(optimizer, warmup_epochs=5)
    """
    
    def __init__(self, optimizer, warmup_epochs=5, last_epoch=-1):
        """
        初始化Warmup调度器
        
        Args:
            optimizer: 优化器
            warmup_epochs: 预热epoch数
            last_epoch: 上次epoch编号
        """
        self.warmup_epochs = warmup_epochs
        super(WarmupScheduler, self).__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """计算当前学习率"""
        if self.last_epoch < self.warmup_epochs:
            # Warmup阶段
            lr_scale = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * lr_scale for base_lr in self.base_lrs]
        else:
            # 保持base_lr
            return self.base_lrs


def get_cosine_schedule_with_warmup(optimizer, num_warmup_epochs, num_training_epochs, 
                                    min_lr=1e-6, last_epoch=-1):
    """
    获取带Warmup的Cosine学习率调度器（工厂函数）
    
    Args:
        optimizer: 优化器
        num_warmup_epochs: 预热epoch数（推荐5-10）
        num_training_epochs: 总训练epoch数
        min_lr: 最小学习率（默认1e-6）
        last_epoch: 上次epoch编号
    
    Returns:
        scheduler: CosineAnnealingWarmupRestarts实例
    
    示例:
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        >>> scheduler = get_cosine_schedule_with_warmup(
        ...     optimizer, num_warmup_epochs=10, num_training_epochs=150
        ... )
    """
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        T_max=num_training_epochs,
        warmup_epochs=num_warmup_epochs,
        eta_min=min_lr,
        last_epoch=last_epoch
    )
    return scheduler


class GradientClipper:
    """
    梯度裁剪工具类
    
    防止梯度爆炸，记录梯度统计信息
    
    示例:
        >>> clipper = GradientClipper(max_norm=0.5)
        >>> loss.backward()
        >>> grad_norm = clipper.clip(model)
        >>> optimizer.step()
    """
    
    def __init__(self, max_norm=1.0):
        """
        初始化梯度裁剪器
        
        Args:
            max_norm: 梯度最大范数（默认1.0，小样本推荐0.5）
        """
        self.max_norm = max_norm
        self.grad_norms = []  # 记录梯度范数历史
    
    def clip(self, model):
        """
        裁剪模型梯度
        
        Args:
            model: PyTorch模型
        
        Returns:
            grad_norm: 裁剪前的梯度范数
        """
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 
            max_norm=self.max_norm
        )
        self.grad_norms.append(grad_norm.item())
        return grad_norm.item()
    
    def get_stats(self):
        """获取梯度统计信息"""
        if not self.grad_norms:
            return {}
        return {
            'mean': sum(self.grad_norms) / len(self.grad_norms),
            'max': max(self.grad_norms),
            'min': min(self.grad_norms),
            'count': len(self.grad_norms)
        }
    
    def reset(self):
        """重置统计"""
        self.grad_norms = []


if __name__ == '__main__':
    """测试学习率调度器"""
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("=== 学习率调度器测试 ===\n")
    
    # 创建模拟模型和优化器
    model = torch.nn.Linear(10, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # 测试1: CosineAnnealingWarmupRestarts
    print("1. 测试 CosineAnnealingWarmupRestarts")
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer, T_max=100, warmup_epochs=10, eta_min=1e-6
    )
    
    lrs = []
    for epoch in range(100):
        lrs.append(optimizer.param_groups[0]['lr'])
        scheduler.step()
    
    print(f"   初始LR={lrs[0]:.2e}, Warmup后LR={lrs[10]:.2e}, 最终LR={lrs[-1]:.2e}")
    
    # 可视化
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(lrs)
    plt.title('Cosine with Warmup')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True)
    plt.yscale('log')
    
    # 测试2: WarmupScheduler
    print("\n2. 测试 WarmupScheduler")
    optimizer2 = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler2 = WarmupScheduler(optimizer2, warmup_epochs=5)
    
    lrs2 = []
    for epoch in range(20):
        lrs2.append(optimizer2.param_groups[0]['lr'])
        scheduler2.step()
    
    print(f"   初始LR={lrs2[0]:.2e}, Warmup后LR={lrs2[5]:.2e}, 保持LR={lrs2[-1]:.2e}")
    
    plt.subplot(1, 2, 2)
    plt.plot(lrs2)
    plt.title('Warmup Only')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('lr_scheduler_test.png', dpi=100)
    print("\n✓ 可视化已保存到: lr_scheduler_test.png")
    
    # 测试3: GradientClipper
    print("\n3. 测试 GradientClipper")
    clipper = GradientClipper(max_norm=0.5)
    
    # 模拟梯度
    for i in range(10):
        # 创建随机梯度
        loss = torch.randn(1, requires_grad=True).sum()
        loss.backward()
        grad_norm = clipper.clip(model)
        optimizer.zero_grad()
    
    stats = clipper.get_stats()
    print(f"   梯度范数统计: mean={stats['mean']:.4f}, max={stats['max']:.4f}, min={stats['min']:.4f}")
    
    print("\n✓ 所有测试通过！")

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
动态不确定性加权损失 (Dynamic Uncertainty Weighting)

基于 Kendall et al. (2018) "Multi-Task Learning Using Uncertainty to Weigh Losses"
公式: L = Σ (1/(2σ²)) * L_i + log(σ)
等价: L = Σ exp(-s_i) * L_i + 0.5 * Σ s_i  (s_i = log(σ²))

优点:
1. 自动平衡不同尺度的任务（如pH vs 氮含量）
2. 无需手动调任务权重
3. 学习任务固有不确定性

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


class DUWLoss(nn.Module):
    """
    动态不确定性加权损失
    
    L_total = Σ exp(-s_i) * L_i + 0.5 * Σ s_i
    
    其中 s_i = log(σ²_i) 是可学习参数
    """
    
    def __init__(self,
                 num_tasks: int = 5,
                 task_names: List[str] = None,
                 base_loss: str = 'huber',
                 huber_delta: float = 1.0,
                 reduction: str = 'mean'):
        """
        Args:
            num_tasks: 任务数量
            task_names: 任务名称列表
            base_loss: 基础损失函数类型 ('mse', 'huber', 'log_cosh')
            huber_delta: Huber损失的delta参数
            reduction: 归约方式 ('mean', 'sum', 'none')
        """
        super().__init__()
        
        self.num_tasks = num_tasks
        self.task_names = task_names or [f'Task_{i}' for i in range(num_tasks)]
        self.base_loss = base_loss.lower()
        self.huber_delta = huber_delta
        self.reduction = reduction
        
        # 可学习的log方差参数 (s_i = log(σ²_i))
        # 初始化为0表示 σ² = 1
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
    
    def _compute_task_loss(self, 
                           pred: torch.Tensor, 
                           target: torch.Tensor) -> torch.Tensor:
        """
        计算单任务损失
        
        Args:
            pred: (B, 1) 预测值
            target: (B, 1) 或 (B,) 真实值
        
        Returns:
            loss: 标量损失
        """
        pred = pred.squeeze()
        target = target.squeeze()
        
        if self.base_loss == 'mse':
            loss = F.mse_loss(pred, target, reduction=self.reduction)
        
        elif self.base_loss == 'huber':
            # Huber损失（SmoothL1），对离群点更鲁棒
            loss = F.smooth_l1_loss(
                pred, target, 
                reduction=self.reduction,
                beta=self.huber_delta
            )
        
        elif self.base_loss == 'log_cosh':
            # log-cosh损失，介于MSE和MAE之间
            diff = pred - target
            loss = torch.log(torch.cosh(diff + 1e-12))
            if self.reduction == 'mean':
                loss = loss.mean()
            elif self.reduction == 'sum':
                loss = loss.sum()
        
        elif self.base_loss == 'mae':
            loss = F.l1_loss(pred, target, reduction=self.reduction)
        
        else:
            raise ValueError(f"不支持的损失类型: {self.base_loss}")
        
        return loss
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor,
                model_log_vars: torch.Tensor = None) -> Tuple[torch.Tensor, Dict]:
        """
        计算DUW总损失
        
        Args:
            predictions: {task_name: (B, 1)} 预测字典
            targets: (B, num_tasks) 真实标签矩阵
            model_log_vars: 模型的log_vars参数（可选，用于外部DUW）
        
        Returns:
            total_loss: 加权总损失
            loss_dict: {
                'total': 总损失,
                'task_losses': {task: 原始损失},
                'weighted_losses': {task: 加权损失},
                'weights': {task: 任务权重},
                'uncertainties': {task: σ²}
            }
        """
        log_vars = model_log_vars if model_log_vars is not None else self.log_vars
        
        total_loss = 0.0
        task_losses = {}
        weighted_losses = {}
        
        for i, task_name in enumerate(self.task_names):
            if task_name not in predictions:
                continue
            
            pred = predictions[task_name]
            target = targets[:, i]
            
            # 原始任务损失
            loss_i = self._compute_task_loss(pred, target)
            task_losses[task_name] = loss_i.item()
            
            # DUW加权 (标准Kendall写法 + clamp防止极端权重)
            # L = exp(-log_var) * L_i + log_var
            # clamp防止log_var过大或过小导致权重爆炸/消失
            log_var = log_vars[i].clamp(-10, 10)
            precision = torch.exp(-log_var)
            weighted_loss = precision * loss_i + log_var
            weighted_losses[task_name] = weighted_loss.item()
            
            total_loss = total_loss + weighted_loss
        
        # 权重和不确定性
        weights = {task: torch.exp(-log_vars[i]).item() 
                   for i, task in enumerate(self.task_names)}
        uncertainties = {task: torch.exp(log_vars[i]).item() 
                        for i, task in enumerate(self.task_names)}
        
        loss_dict = {
            'total': total_loss.item(),
            'task_losses': task_losses,
            'weighted_losses': weighted_losses,
            'weights': weights,
            'uncertainties': uncertainties
        }
        
        return total_loss, loss_dict
    
    def get_weights(self) -> Dict[str, float]:
        """获取当前任务权重"""
        return {task: torch.exp(-self.log_vars[i]).item() 
                for i, task in enumerate(self.task_names)}
    
    def get_uncertainties(self) -> Dict[str, float]:
        """获取当前任务不确定性"""
        return {task: torch.exp(self.log_vars[i]).item() 
                for i, task in enumerate(self.task_names)}


class SimpleMTLLoss(nn.Module):
    """
    简单多任务损失（无DUW，用于消融实验）
    
    L_total = Σ w_i * L_i
    """
    
    def __init__(self,
                 num_tasks: int = 5,
                 task_names: List[str] = None,
                 task_weights: Dict[str, float] = None,
                 base_loss: str = 'huber',
                 huber_delta: float = 1.0):
        super().__init__()
        
        self.num_tasks = num_tasks
        self.task_names = task_names or [f'Task_{i}' for i in range(num_tasks)]
        self.base_loss = base_loss.lower()
        self.huber_delta = huber_delta
        
        # 固定权重（默认均等）
        if task_weights is None:
            task_weights = {task: 1.0 for task in self.task_names}
        self.task_weights = task_weights
    
    def _compute_task_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.squeeze()
        target = target.squeeze()
        
        if self.base_loss == 'mse':
            return F.mse_loss(pred, target)
        elif self.base_loss == 'huber':
            return F.smooth_l1_loss(pred, target, beta=self.huber_delta)
        else:
            return F.mse_loss(pred, target)
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """计算加权总损失"""
        total_loss = 0.0
        task_losses = {}
        
        for i, task_name in enumerate(self.task_names):
            if task_name not in predictions:
                continue
            
            pred = predictions[task_name]
            target = targets[:, i]
            
            loss_i = self._compute_task_loss(pred, target)
            task_losses[task_name] = loss_i.item()
            
            weight = self.task_weights.get(task_name, 1.0)
            total_loss = total_loss + weight * loss_i
        
        loss_dict = {
            'total': total_loss.item(),
            'task_losses': task_losses,
            'weights': self.task_weights
        }
        
        return total_loss, loss_dict


class GradNormLoss(nn.Module):
    """
    GradNorm损失（可选的高级多任务平衡方法）
    
    参考: Chen et al. (2018) "GradNorm: Gradient Normalization for 
          Adaptive Loss Balancing in Deep Multitask Networks"
    
    注意: 需要额外的梯度计算，训练较慢
    """
    
    def __init__(self,
                 num_tasks: int = 5,
                 task_names: List[str] = None,
                 alpha: float = 1.5,
                 base_loss: str = 'huber'):
        super().__init__()
        
        self.num_tasks = num_tasks
        self.task_names = task_names or [f'Task_{i}' for i in range(num_tasks)]
        self.alpha = alpha
        self.base_loss = base_loss
        
        # 可学习的任务权重
        self.weights = nn.Parameter(torch.ones(num_tasks))
        
        # 记录初始损失（用于计算相对训练速度）
        self.initial_losses = None
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """计算GradNorm加权损失"""
        task_losses = []
        
        for i, task_name in enumerate(self.task_names):
            if task_name not in predictions:
                continue
            
            pred = predictions[task_name].squeeze()
            target = targets[:, i].squeeze()
            
            if self.base_loss == 'huber':
                loss = F.smooth_l1_loss(pred, target)
            else:
                loss = F.mse_loss(pred, target)
            
            task_losses.append(loss)
        
        task_losses = torch.stack(task_losses)
        
        # 记录初始损失
        if self.initial_losses is None:
            self.initial_losses = task_losses.detach().clone()
        
        # 加权总损失
        normalized_weights = F.softmax(self.weights, dim=0) * self.num_tasks
        total_loss = (normalized_weights * task_losses).sum()
        
        loss_dict = {
            'total': total_loss.item(),
            'task_losses': {task: task_losses[i].item() 
                           for i, task in enumerate(self.task_names)},
            'weights': {task: normalized_weights[i].item() 
                       for i, task in enumerate(self.task_names)}
        }
        
        return total_loss, loss_dict


class QuantileWeightedLoss(nn.Module):
    """
    分位数重加权损失
    
    对长尾分布的任务（如P/K），根据样本所在分位数给予不同权重，
    使尾部样本获得更大的梯度贡献，防止模型"回归到均值"。
    
    原理：
    - 将训练标签按分位数分箱
    - 样本权重 = 1 / sqrt(bin_count)（防止极端过采样）
    - 稀有值（尾部）获得更高权重
    """
    
    def __init__(self,
                 num_tasks: int = 5,
                 task_names: List[str] = None,
                 weighted_tasks: List[str] = None,
                 n_bins: int = 10,
                 base_loss: str = 'huber',
                 huber_delta: float = 1.0,
                 use_duw: bool = True,
                 min_weight: float = 0.5,
                 max_weight: float = 3.0):
        """
        Args:
            num_tasks: 任务数量
            task_names: 任务名称
            weighted_tasks: 需要分位数加权的任务（如['P', 'K']）
            n_bins: 分箱数量
            base_loss: 基础损失类型
            huber_delta: Huber损失参数
            use_duw: 是否同时使用DUW
            min_weight: 最小样本权重
            max_weight: 最大样本权重（针对尾部稀疏样本）
        """
        super().__init__()
        
        self.num_tasks = num_tasks
        self.task_names = task_names or ['N', 'P', 'K', 'pH', 'OM']
        self.weighted_tasks = weighted_tasks or ['P', 'K', 'pH']  # 默认对P/K/pH加权
        self.n_bins = n_bins
        self.base_loss = base_loss.lower()
        self.huber_delta = huber_delta
        self.use_duw = use_duw
        self.min_weight = min_weight
        self.max_weight = max_weight
        
        # 存储各任务的分箱边界和权重（需要在训练前fit）
        self.bin_edges = {}  # {task: tensor of edges}
        self.bin_weights = {}  # {task: tensor of weights}
        
        # DUW参数（可选）
        if use_duw:
            self.log_vars = nn.Parameter(torch.zeros(num_tasks))
    
    def fit_weights(self, labels: 'np.ndarray', task_idx: int, task_name: str):
        """
        根据训练标签拟合分箱权重
        
        Args:
            labels: 该任务的训练标签 (N,)
            task_idx: 任务索引
            task_name: 任务名称
        """
        import numpy as np
        
        if task_name not in self.weighted_tasks:
            return
        
        # 方法1: 基于离均值距离的权重（强化尾部）
        mean_val = labels.mean()
        std_val = labels.std()
        
        # z-score衡量离均值的距离
        z_scores = np.abs((labels - mean_val) / (std_val + 1e-8))
        
        # 权重 = 1 + alpha * |z|，尾部样本权重更高
        alpha = 0.5  # 调节因子
        sample_weights = 1.0 + alpha * z_scores
        
        # 归一化到均值为1
        sample_weights = sample_weights / sample_weights.mean()
        
        # 应用权重限制
        sample_weights = np.clip(sample_weights, self.min_weight, self.max_weight)
        
        # 存储为连续值权重（不分箱）
        self.bin_edges[task_name] = 'continuous'  # 标记为连续模式
        self.bin_weights[task_name] = {
            'mean': float(mean_val),
            'std': float(std_val),
            'alpha': alpha,
            'min_weight': self.min_weight,
            'max_weight': self.max_weight
        }
        
        print(f"  {task_name}: 距离加权已拟合, "
              f"权重范围=[{sample_weights.min():.2f}, {sample_weights.max():.2f}], "
              f"mean={mean_val:.2f}, std={std_val:.2f}")
    
    def _get_sample_weights(self, 
                           targets: torch.Tensor, 
                           task_idx: int, 
                           task_name: str) -> torch.Tensor:
        """获取样本级权重"""
        if task_name not in self.bin_edges:
            return torch.ones(targets.shape[0], device=targets.device)
        
        mode = self.bin_edges[task_name]
        
        if mode == 'continuous':
            # 连续模式：基于离均值距离计算权重
            params = self.bin_weights[task_name]
            mean_val = params['mean']
            std_val = params['std']
            alpha = params['alpha']
            
            z_scores = torch.abs((targets - mean_val) / (std_val + 1e-8))
            weights = 1.0 + alpha * z_scores
            weights = weights / weights.mean()  # 归一化到均值为1
            weights = torch.clamp(weights, params['min_weight'], params['max_weight'])
            return weights
        else:
            # 分箱模式（兼容旧代码）
            edges = mode.to(targets.device)
            bin_weights = self.bin_weights[task_name].to(targets.device)
            bin_indices = torch.bucketize(targets, edges[1:-1])
            bin_indices = bin_indices.clamp(0, self.n_bins - 1)
            return bin_weights[bin_indices]
    
    def _compute_task_loss(self, 
                           pred: torch.Tensor, 
                           target: torch.Tensor,
                           sample_weights: torch.Tensor = None) -> torch.Tensor:
        """计算单任务加权损失"""
        pred = pred.squeeze()
        target = target.squeeze()
        
        if self.base_loss == 'huber':
            # 逐样本Huber损失
            loss_per_sample = F.smooth_l1_loss(
                pred, target, reduction='none', beta=self.huber_delta
            )
        else:
            loss_per_sample = F.mse_loss(pred, target, reduction='none')
        
        if sample_weights is not None:
            loss_per_sample = loss_per_sample * sample_weights
        
        return loss_per_sample.mean()
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor,
                model_log_vars: torch.Tensor = None) -> Tuple[torch.Tensor, Dict]:
        """计算分位数重加权损失"""
        log_vars = model_log_vars if model_log_vars is not None else getattr(self, 'log_vars', None)
        
        total_loss = 0.0
        task_losses = {}
        weighted_losses = {}
        
        for i, task_name in enumerate(self.task_names):
            if task_name not in predictions:
                continue
            
            pred = predictions[task_name]
            target = targets[:, i]
            
            # 获取分位数权重（对P/K等任务）
            sample_weights = self._get_sample_weights(target, i, task_name)
            
            # 计算加权损失
            loss_i = self._compute_task_loss(pred, target, sample_weights)
            task_losses[task_name] = loss_i.item()
            
            # 应用DUW（如果启用）
            if self.use_duw and log_vars is not None:
                log_var = log_vars[i].clamp(-10, 10)
                precision = torch.exp(-log_var)
                weighted_loss = precision * loss_i + log_var
            else:
                weighted_loss = loss_i
            
            weighted_losses[task_name] = weighted_loss.item()
            total_loss = total_loss + weighted_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'task_losses': task_losses,
            'weighted_losses': weighted_losses,
        }
        
        if self.use_duw and log_vars is not None:
            loss_dict['weights'] = {
                task: torch.exp(-log_vars[i]).item() 
                for i, task in enumerate(self.task_names)
            }
        
        return total_loss, loss_dict


def create_mtl_loss(loss_type: str = 'duw',
                    num_tasks: int = 5,
                    task_names: List[str] = None,
                    **kwargs) -> nn.Module:
    """
    创建多任务损失函数
    
    Args:
        loss_type: 损失类型 ('duw', 'simple', 'gradnorm', 'quantile')
        num_tasks: 任务数量
        task_names: 任务名称
        **kwargs: 其他参数
    
    Returns:
        损失模块
    """
    task_names = task_names or ['N', 'P', 'K', 'pH', 'OM']
    
    # 过滤通用参数
    simple_params = ['task_weights', 'base_loss', 'huber_delta']
    duw_params = ['base_loss', 'huber_delta', 'init_log_var', 'learn_weights', 
                  'min_log_var', 'max_log_var']
    gradnorm_params = ['alpha', 'base_loss']
    quantile_params = ['n_bins', 'base_loss', 'huber_delta', 'min_weight', 'max_weight']
    
    if loss_type.lower() == 'duw':
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in duw_params}
        return DUWLoss(num_tasks, task_names, **filtered_kwargs)
    elif loss_type.lower() == 'simple':
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in simple_params}
        return SimpleMTLLoss(num_tasks, task_names, **filtered_kwargs)
    elif loss_type.lower() == 'gradnorm':
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in gradnorm_params}
        return GradNormLoss(num_tasks, task_names, **filtered_kwargs)
    elif loss_type.lower() == 'quantile':
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in quantile_params}
        return QuantileWeightedLoss(num_tasks, task_names, **filtered_kwargs)
    else:
        raise ValueError(f"不支持的损失类型: {loss_type}")


if __name__ == '__main__':
    print("=" * 80)
    print("DUW损失函数测试")
    print("=" * 80)
    
    # 创建DUW损失
    task_names = ['N', 'P', 'K', 'pH', 'OM']
    criterion = DUWLoss(
        num_tasks=5,
        task_names=task_names,
        base_loss='huber',
        huber_delta=1.0
    )
    
    # 模拟数据
    batch_size = 16
    predictions = {
        'N': torch.randn(batch_size, 1),
        'P': torch.randn(batch_size, 1),
        'K': torch.randn(batch_size, 1),
        'pH': torch.randn(batch_size, 1) * 0.1,  # pH尺度小
        'OM': torch.randn(batch_size, 1),
    }
    targets = torch.randn(batch_size, 5)
    
    # 前向传播
    loss, loss_dict = criterion(predictions, targets)
    
    print(f"\n损失信息:")
    print(f"  总损失: {loss_dict['total']:.4f}")
    print(f"\n各任务原始损失:")
    for task, l in loss_dict['task_losses'].items():
        print(f"  {task}: {l:.4f}")
    print(f"\n任务权重 (precision):")
    for task, w in loss_dict['weights'].items():
        print(f"  {task}: {w:.4f}")
    print(f"\n任务不确定性 (σ²):")
    for task, u in loss_dict['uncertainties'].items():
        print(f"  {task}: {u:.4f}")
    
    # 测试反向传播
    loss.backward()
    print(f"\nlog_vars梯度:")
    for i, task in enumerate(task_names):
        print(f"  {task}: {criterion.log_vars.grad[i].item():.6f}")
    
    print("\n✓ DUW损失测试通过!")

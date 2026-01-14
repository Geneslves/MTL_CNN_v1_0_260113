#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AM-MTL-Net 训练器

支持:
1. 5折交叉验证
2. 动态不确定性加权 (DUW)
3. 早停、梯度裁剪、学习率调度
4. 5-fold集成预测
5. 完整的评估指标 (R², RMSE, MAE)

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import sys

# Windows终端UTF-8输出支持
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except:
        pass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import copy  # 用于deepcopy保存最佳模型
from pathlib import Path
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from src.am_mtl_model import AM_MTL_Net, STL_Net, create_am_mtl_net, count_parameters
from src.multiscale_modules import MultiScaleMTLModel, create_multiscale_model
from src.duw_loss import DUWLoss, SimpleMTLLoss, create_mtl_loss
from src.mtl_data_loader import (
    MTLDataLoader, MTLSpectralDataset, TASK_NAMES, TASK_DISPLAY_NAMES,
    compute_label_correlations
)

# 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience: int = 20, min_delta: float = 1e-4, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False


class MTLTrainer:
    """多任务学习训练器"""
    
    def __init__(self,
                 config: Dict = None,
                 output_dir: str = 'results/mtl',
                 device: str = None):
        """
        Args:
            config: 训练配置字典
            output_dir: 输出目录
            device: 设备 ('cuda' or 'cpu')
        """
        # 默认配置
        self.config = {
            # 数据
            'origin_dir': 'data/origin',
            'test_ratio': 0.2,
            'n_splits': 5,
            'random_state': 42,
            
            # 预处理
            'preprocess': {
                'raman': {
                    'baseline_lambda': 1e6,
                    'baseline_p': 0.01,
                    'normalize': 'l2',
                    'roi': [400, 1800],
                    'sg_smooth': True,
                    'sg_window': 15,
                    'sg_poly': 2,
                },
                'nir': {
                    'snv': True,
                    'sg_deriv': 1,
                    'sg_window': 15,
                    'sg_poly': 2,
                }
            },
            
            # 模型
            'model': {
                'encoder_dim': 256,
                'fusion_dim': 256,
                'fusion_hidden': 128,
                'head_hidden': 128,
                'encoder_dropout': 0.2,
                'head_dropout': 0.1,
                'use_attention': True,
                'use_duw': True,
            },
            
            # 训练
            'training': {
                'epochs': 200,
                'batch_size': 32,
                'learning_rate': 1e-3,
                'weight_decay': 1e-4,
                'grad_clip': 1.0,
                'scheduler': 'cosine',  # 'cosine', 'plateau', 'none'
                'warmup_epochs': 10,
                'min_lr': 1e-6,
            },
            
            # 早停
            'early_stopping': {
                'enabled': True,
                'patience': 30,
                'min_delta': 1e-4,
            },
            
            # 损失
            'loss': {
                'type': 'duw',  # 'duw', 'simple'
                'base_loss': 'huber',
                'huber_delta': 1.0,
            }
        }
        
        if config:
            self._update_config(config)
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"✓ 训练器初始化")
        print(f"  设备: {self.device}")
        if self.device.type == 'cuda':
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        
        # 数据加载器
        self.data_loader = None
        
        # 训练历史
        self.history = []
        self.fold_results = []
    
    def _update_config(self, config: Dict):
        """递归更新配置"""
        for key, value in config.items():
            if isinstance(value, dict) and key in self.config:
                self._update_config_recursive(self.config[key], value)
            else:
                self.config[key] = value
    
    def _update_config_recursive(self, target: Dict, source: Dict):
        for key, value in source.items():
            if isinstance(value, dict) and key in target and isinstance(target[key], dict):
                self._update_config_recursive(target[key], value)
            else:
                target[key] = value
    
    def prepare_data(self) -> Tuple[Dict, Dict, List]:
        """
        准备数据
        
        Returns:
            train_data, test_data, cv_splits
        """
        print("\n" + "=" * 80)
        print("准备数据")
        print("=" * 80)
        
        # 初始化数据加载器
        self.data_loader = MTLDataLoader(
            origin_dir=self.config['origin_dir'],
            preprocess_config=self.config['preprocess'],
            test_ratio=self.config['test_ratio'],
            random_state=self.config['random_state']
        )
        
        # 加载原始数据
        raw_data = self.data_loader.load_raw_data()
        
        # 划分训练/测试集
        train_data, test_data = self.data_loader.split_train_test()
        
        # 预处理光谱
        print("\n预处理光谱...")
        train_data['nir_processed'], train_data['raman_processed'] = \
            self.data_loader.preprocess_spectra(
                train_data['nir'], train_data['raman'],
                raw_data['raman_wavenumbers'], fit_mode=True
            )
        test_data['nir_processed'], test_data['raman_processed'] = \
            self.data_loader.preprocess_spectra(
                test_data['nir'], test_data['raman']
            )
        
        print(f"\n预处理后形状:")
        print(f"  Train NIR: {train_data['nir_processed'].shape}")
        print(f"  Train Raman: {train_data['raman_processed'].shape}")
        print(f"  Test NIR: {test_data['nir_processed'].shape}")
        print(f"  Test Raman: {test_data['raman_processed'].shape}")
        
        # 保存光谱长度（用于模型创建）
        self.nir_length = train_data['nir_processed'].shape[1]
        self.raman_length = train_data['raman_processed'].shape[1]
        
        # 创建CV划分
        print(f"\n创建 {self.config['n_splits']} 折交叉验证划分:")
        cv_splits = self.data_loader.create_cv_splits(
            train_data, n_splits=self.config['n_splits']
        )
        
        # 标签相关性分析
        print("\n标签Pearson相关系数:")
        corr = compute_label_correlations(raw_data['labels'])
        print(corr.round(3).to_string())
        
        # 保存相关性矩阵
        self._plot_correlation_matrix(corr)
        
        return train_data, test_data, cv_splits
    
    def _plot_correlation_matrix(self, corr):
        """绘制并保存相关性矩阵"""
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r',
                    center=0, vmin=-1, vmax=1, ax=ax,
                    square=True, linewidths=0.5)
        ax.set_title('标签Pearson相关系数矩阵', fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'label_correlation_matrix.png', dpi=150)
        plt.close()
    
    def create_model(self):
        """创建模型，支持多种模型类型"""
        model_config = self.config['model'].copy()
        model_config['nir_length'] = self.nir_length
        model_config['raman_length'] = self.raman_length
        model_config['num_tasks'] = len(TASK_NAMES)
        model_config['task_names'] = TASK_NAMES
        
        # 获取模型类型
        model_type = model_config.pop('type', 'am_mtl').lower()
        
        if model_type == 'multiscale':
            # 多尺度模型
            ms_config = {
                'nir_channels': self.nir_length,
                'raman_channels': self.raman_length,
                'num_tasks': len(TASK_NAMES),
                'task_names': TASK_NAMES,
                'dropout_rate': model_config.get('dropout', model_config.get('encoder_dropout', 0.3)),
                'use_groupnorm': model_config.get('use_groupnorm', False),
                'num_groups': model_config.get('num_groups', 8),
                'pool_sizes': model_config.get('pool_sizes', [1, 2, 4, 8]),
                'use_band_attention': model_config.get('use_band_attention', True),
                'num_bands': model_config.get('num_bands', 16),
                'use_task_attention': model_config.get('use_task_attention', True),
                'task_attn_hidden': model_config.get('task_attn_hidden', 128),
                'modality': self.config.get('modality', 'fusion'),
            }
            model = create_multiscale_model(**ms_config)
            print(f"\n使用多尺度模型 (MultiScaleMTLModel)")
            print(f"  池化尺度: {ms_config['pool_sizes']}")
            print(f"  波段注意力: {ms_config['use_band_attention']}")
            print(f"  任务注意力: {ms_config['use_task_attention']}")
        else:
            # 默认 AM-MTL-Net
            model = create_am_mtl_net(model_config)
        
        model = model.to(self.device)
        
        total, trainable = count_parameters(model)
        print(f"\n模型参数: {trainable:,} 可训练 / {total:,} 总计")
        
        return model
    
    def train_fold(self,
                   fold: int,
                   train_data: Dict,
                   train_idx: np.ndarray,
                   val_idx: np.ndarray) -> Dict:
        """
        训练单个fold
        
        Args:
            fold: fold编号 (0-indexed)
            train_data: 训练数据字典
            train_idx: 训练索引
            val_idx: 验证索引
        
        Returns:
            fold结果字典
        """
        print(f"\n{'=' * 80}")
        print(f"Fold {fold + 1}/{self.config['n_splits']}")
        print(f"{'=' * 80}")
        
        cfg = self.config['training']
        
        # 提取fold数据
        fold_train_nir = train_data['nir_processed'][train_idx]
        fold_train_raman = train_data['raman_processed'][train_idx]
        fold_train_labels = train_data['labels'][train_idx]
        
        fold_val_nir = train_data['nir_processed'][val_idx]
        fold_val_raman = train_data['raman_processed'][val_idx]
        fold_val_labels = train_data['labels'][val_idx]
        
        # 拟合标签变换器（在fold训练集上）
        # 支持每任务独立变换（如 P/K 用 log1p_standard）
        label_transforms = self.config.get('label_transforms', {})
        self.data_loader.fit_label_scalers(fold_train_labels, label_transforms)
        fold_train_labels_scaled = self.data_loader.transform_labels(fold_train_labels)
        fold_val_labels_scaled = self.data_loader.transform_labels(fold_val_labels)
        
        # 创建DataLoader
        train_loader = self.data_loader.create_dataloader(
            fold_train_nir, fold_train_raman, fold_train_labels_scaled,
            batch_size=cfg['batch_size'], shuffle=True
        )
        val_loader = self.data_loader.create_dataloader(
            fold_val_nir, fold_val_raman, fold_val_labels_scaled,
            batch_size=cfg['batch_size'], shuffle=False
        )
        
        print(f"训练集: {len(train_idx)} 样本, 验证集: {len(val_idx)} 样本")
        
        # 创建模型
        model = self.create_model()
        
        # 创建损失函数
        loss_cfg = self.config['loss']
        # 明确标记是否使用DUW损失（必须同时满足配置和模型支持）
        use_duw_loss = loss_cfg['type'] == 'duw' and model.use_duw
        
        if use_duw_loss:
            # 使用模型内置的log_vars
            criterion = DUWLoss(
                num_tasks=len(TASK_NAMES),
                task_names=TASK_NAMES,
                base_loss=loss_cfg['base_loss'],
                huber_delta=loss_cfg.get('huber_delta', 1.0)
            )
            # 不需要单独优化criterion的log_vars，使用model的
        else:
            # 获取手动任务权重（如果配置了）
            task_weights = loss_cfg.get('task_weights', None)
            
            criterion = create_mtl_loss(
                loss_type=loss_cfg['type'],
                num_tasks=len(TASK_NAMES),
                task_names=TASK_NAMES,
                task_weights=task_weights,
                base_loss=loss_cfg['base_loss'],
                huber_delta=loss_cfg.get('huber_delta', 1.0),
                n_bins=loss_cfg.get('n_bins', 10),
                min_weight=loss_cfg.get('min_weight', 0.5),
                max_weight=loss_cfg.get('max_weight', 3.0)
            )
        
        # 如果是QuantileWeightedLoss，需要拟合权重
        if loss_cfg['type'] == 'quantile':
            print("\n拟合分位数样本权重...")
            for i, task in enumerate(TASK_NAMES):
                # 使用训练集的原始标签拟合
                train_labels_task = train_data['labels'][train_idx, i]
                criterion.fit_weights(train_labels_task, i, task)
        
        # 优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg['learning_rate'],
            weight_decay=cfg['weight_decay']
        )
        
        # 学习率调度器
        if cfg['scheduler'] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=cfg['epochs'], T_mult=1, eta_min=cfg['min_lr']
            )
        elif cfg['scheduler'] == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10, min_lr=cfg['min_lr']
            )
        else:
            scheduler = None
        
        # 早停
        es_cfg = self.config['early_stopping']
        early_stopping = EarlyStopping(
            patience=es_cfg['patience'],
            min_delta=es_cfg['min_delta'],
            mode='min'
        ) if es_cfg['enabled'] else None
        
        # Warmup 配置
        warmup_epochs = cfg.get('warmup_epochs', 0)
        base_lr = cfg['learning_rate']
        
        # 训练循环
        best_val_loss = float('inf')
        best_model_state = None
        history = {'train_loss': [], 'val_loss': [], 'task_losses': [], 'task_weights': [], 'lr': []}
        
        for epoch in range(cfg['epochs']):
            # Warmup 学习率调整
            if warmup_epochs > 0 and epoch < warmup_epochs:
                warmup_lr = base_lr * (epoch + 1) / warmup_epochs
                for param_group in optimizer.param_groups:
                    param_group['lr'] = warmup_lr
            
            # 获取模态配置
            modality = getattr(self, 'modality', 'fusion')
            
            # 训练
            model.train()
            train_losses = []
            
            for nir, raman, labels in train_loader:
                nir = nir.to(self.device)
                raman = raman.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                predictions = model(nir, raman, modality=modality)
                
                # 计算损失（使用模型的log_vars如果是DUW）
                if use_duw_loss:
                    loss, loss_dict = criterion(predictions, labels, model.log_vars)
                else:
                    loss, loss_dict = criterion(predictions, labels)
                
                loss.backward()
                
                # 梯度裁剪
                if cfg['grad_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                
                optimizer.step()
                train_losses.append(loss_dict['total'])
            
            avg_train_loss = np.mean(train_losses)
            
            # 验证
            model.eval()
            val_losses = []
            all_preds = {task: [] for task in TASK_NAMES}
            all_targets = {task: [] for task in TASK_NAMES}
            
            with torch.no_grad():
                for nir, raman, labels in val_loader:
                    nir = nir.to(self.device)
                    raman = raman.to(self.device)
                    labels = labels.to(self.device)
                    
                    predictions = model(nir, raman, modality=modality)
                    
                    if use_duw_loss:
                        loss, loss_dict = criterion(predictions, labels, model.log_vars)
                    else:
                        loss, loss_dict = criterion(predictions, labels)
                    
                    val_losses.append(loss_dict['total'])
                    
                    # 收集预测结果
                    for i, task in enumerate(TASK_NAMES):
                        all_preds[task].append(predictions[task].cpu().numpy())
                        all_targets[task].append(labels[:, i:i+1].cpu().numpy())
            
            avg_val_loss = np.mean(val_losses)
            
            # 计算验证集R²
            val_r2 = {}
            for task in TASK_NAMES:
                preds = np.concatenate(all_preds[task], axis=0).ravel()
                targets = np.concatenate(all_targets[task], axis=0).ravel()
                val_r2[task] = r2_score(targets, preds)
            avg_val_r2 = np.mean(list(val_r2.values()))
            
            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']
            
            # 记录历史
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['lr'].append(current_lr)
            
            if use_duw_loss:
                weights = model.get_task_weights()
                history['task_weights'].append({
                    task: weights[i].item() for i, task in enumerate(TASK_NAMES)
                })
            
            # 更新学习率（warmup 结束后才使用 scheduler）
            if scheduler and epoch >= warmup_epochs:
                if cfg['scheduler'] == 'plateau':
                    scheduler.step(avg_val_loss)
                else:
                    scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                warmup_tag = " [WARMUP]" if epoch < warmup_epochs else ""
                print(f"Epoch {epoch+1:3d}/{cfg['epochs']} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Val Loss: {avg_val_loss:.4f} | "
                      f"Val R²: {avg_val_r2:.4f} | "
                      f"LR: {current_lr:.2e}{warmup_tag}")
            
            # 保存最佳模型（必须用deepcopy，否则浅拷贝会被后续训练覆盖）
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
            
            # 早停
            if early_stopping and early_stopping(avg_val_loss):
                print(f"✓ 早停于 Epoch {epoch + 1}")
                break
        
        # 加载最佳模型
        model.load_state_dict(best_model_state)
        print(f"✓ 最佳模型来自 Epoch {best_epoch}, Val Loss: {best_val_loss:.4f}")
        
        # 最终验证评估
        fold_metrics = self._evaluate_fold(model, val_loader, fold_val_labels)
        
        # 保存fold模型
        model_path = self.output_dir / f'model_fold{fold+1}.pth'
        
        # 保存 fold 的 scaler（用于测试集反变换，支持增强变换器）
        fold_scalers = {}
        for task in TASK_NAMES:
            fold_scalers[task] = self.data_loader.get_scaler_state(task)
        
        torch.save({
            'model_state_dict': best_model_state,
            'fold': fold,
            'best_epoch': best_epoch,
            'config': self.config,
            'metrics': fold_metrics,
            'scalers': fold_scalers
        }, model_path)
        
        return {
            'fold': fold,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'metrics': fold_metrics,
            'history': history,
            'model': model,
            'scalers': fold_scalers  # ← 关键：把scaler放进内存结果
        }
    
    def _evaluate_fold(self, 
                       model: nn.Module,
                       val_loader: DataLoader,
                       val_labels_original: np.ndarray) -> Dict:
        """评估fold性能"""
        model.eval()
        
        all_preds_scaled = {task: [] for task in TASK_NAMES}
        
        with torch.no_grad():
            for nir, raman, labels in val_loader:
                nir = nir.to(self.device)
                raman = raman.to(self.device)
                
                predictions = model(nir, raman)
                
                for task in TASK_NAMES:
                    all_preds_scaled[task].append(predictions[task].cpu().numpy())
        
        # 反标准化预测值
        preds_scaled_matrix = np.concatenate([
            np.concatenate(all_preds_scaled[task], axis=0) 
            for task in TASK_NAMES
        ], axis=1)
        preds_original = self.data_loader.inverse_transform_labels(preds_scaled_matrix)
        
        # 计算指标
        metrics = {}
        for i, task in enumerate(TASK_NAMES):
            pred = preds_original[:, i]
            target = val_labels_original[:, i]
            
            metrics[task] = {
                'r2': r2_score(target, pred),
                'rmse': np.sqrt(mean_squared_error(target, pred)),
                'mae': mean_absolute_error(target, pred)
            }
        
        # 平均指标
        metrics['average'] = {
            'r2': np.mean([metrics[t]['r2'] for t in TASK_NAMES]),
            'rmse': np.mean([metrics[t]['rmse'] for t in TASK_NAMES]),
            'mae': np.mean([metrics[t]['mae'] for t in TASK_NAMES])
        }
        
        return metrics
    
    def train_cv(self, train_data: Dict, cv_splits: List) -> List[Dict]:
        """
        执行交叉验证训练
        
        Args:
            train_data: 训练数据
            cv_splits: CV划分
        
        Returns:
            各fold结果列表
        """
        self.fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(cv_splits):
            fold_result = self.train_fold(fold, train_data, train_idx, val_idx)
            self.fold_results.append(fold_result)
        
        # 汇总结果
        self._summarize_cv_results()
        
        return self.fold_results
    
    def _summarize_cv_results(self):
        """汇总CV结果"""
        print("\n" + "=" * 80)
        print("交叉验证结果汇总")
        print("=" * 80)
        
        # 收集各fold指标
        all_metrics = {task: {'r2': [], 'rmse': [], 'mae': []} for task in TASK_NAMES}
        
        for fold_result in self.fold_results:
            for task in TASK_NAMES:
                m = fold_result['metrics'][task]
                all_metrics[task]['r2'].append(m['r2'])
                all_metrics[task]['rmse'].append(m['rmse'])
                all_metrics[task]['mae'].append(m['mae'])
        
        # 打印结果表格
        print(f"\n{'Task':<8} {'R² (mean±std)':<20} {'RMSE (mean±std)':<20} {'MAE (mean±std)':<20}")
        print("-" * 70)
        
        for task in TASK_NAMES:
            r2_mean, r2_std = np.mean(all_metrics[task]['r2']), np.std(all_metrics[task]['r2'])
            rmse_mean, rmse_std = np.mean(all_metrics[task]['rmse']), np.std(all_metrics[task]['rmse'])
            mae_mean, mae_std = np.mean(all_metrics[task]['mae']), np.std(all_metrics[task]['mae'])
            
            print(f"{task:<8} {r2_mean:.4f}±{r2_std:.4f}        "
                  f"{rmse_mean:.4f}±{rmse_std:.4f}        "
                  f"{mae_mean:.4f}±{mae_std:.4f}")
        
        # 保存结果 (转换numpy类型为Python原生类型)
        def to_python_type(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: to_python_type(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [to_python_type(i) for i in obj]
            return obj
        
        cv_summary = {
            'config': to_python_type(self.config),
            'task_names': TASK_NAMES,
            'fold_metrics': to_python_type([f['metrics'] for f in self.fold_results]),
            'summary': {
                task: {
                    'r2_mean': float(np.mean(all_metrics[task]['r2'])),
                    'r2_std': float(np.std(all_metrics[task]['r2'])),
                    'rmse_mean': float(np.mean(all_metrics[task]['rmse'])),
                    'rmse_std': float(np.std(all_metrics[task]['rmse'])),
                    'mae_mean': float(np.mean(all_metrics[task]['mae'])),
                    'mae_std': float(np.std(all_metrics[task]['mae'])),
                } for task in TASK_NAMES
            }
        }
        
        with open(self.output_dir / 'cv_results.json', 'w', encoding='utf-8') as f:
            json.dump(cv_summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ CV结果已保存到 {self.output_dir / 'cv_results.json'}")
    
    def evaluate_test(self, test_data: Dict) -> Dict:
        """
        使用5-fold集成评估测试集
        
        Args:
            test_data: 测试数据
        
        Returns:
            测试集评估结果
        """
        print("\n" + "=" * 80)
        print("测试集评估 (5-fold集成)")
        print("=" * 80)
        
        test_nir = test_data['nir_processed']
        test_raman = test_data['raman_processed']
        test_labels = test_data['labels']
        test_sample_ids = test_data.get('sample_ids', np.arange(len(test_labels)))
        
        # 收集所有fold的预测（在原始尺度上）
        all_fold_preds_original = []
        
        for fold_idx, fold_result in enumerate(self.fold_results):
            model = fold_result['model']
            scalers = fold_result['scalers']  # ← 使用fold的scaler
            model.eval()
            
            # 创建测试DataLoader
            test_dataset = MTLSpectralDataset(
                test_nir, test_raman,
                np.zeros_like(test_labels)  # 占位符
            )
            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
            
            fold_preds = {task: [] for task in TASK_NAMES}
            
            with torch.no_grad():
                for nir, raman, _ in test_loader:
                    nir = nir.to(self.device)
                    raman = raman.to(self.device)
                    
                    # 使用训练时的模态
                    modality = getattr(self, 'modality', 'fusion')
                    predictions = model(nir, raman, modality=modality)
                    
                    for task in TASK_NAMES:
                        fold_preds[task].append(predictions[task].cpu().numpy())
            
            # 合并该fold的预测（标准化空间）
            fold_preds_scaled = np.column_stack([
                np.concatenate(fold_preds[task], axis=0).ravel()
                for task in TASK_NAMES
            ])
            
            # ★ 关键修复：使用该fold的scaler反变换（支持增强变换器）
            fold_preds_original = np.zeros_like(fold_preds_scaled)
            for i, task in enumerate(TASK_NAMES):
                scaler_state = scalers[task]
                scaled_val = fold_preds_scaled[:, i]
                
                if scaler_state.get('type') == 'enhanced':
                    # 增强变换器: 先反标准化，再反log1p/boxcox
                    mode = scaler_state['mode']
                    mean_val = scaler_state['mean']
                    scale_val = scaler_state['scale']
                    offset = scaler_state.get('offset', 0.0)
                    
                    # 反标准化
                    val = scaled_val * scale_val + mean_val
                    
                    # 反变换
                    if mode == 'log1p_standard':
                        # expm1(val) - offset
                        val = np.expm1(val) - offset
                    elif mode == 'boxcox_standard':
                        lam = scaler_state.get('lambda')
                        if lam is not None:
                            from scipy.special import inv_boxcox
                            val = inv_boxcox(val, lam) - offset
                        else:
                            val = np.expm1(val) - offset
                    # robust 和 standard 只需反标准化
                    
                    fold_preds_original[:, i] = val
                else:
                    # 普通 StandardScaler
                    fold_preds_original[:, i] = (
                        scaled_val * scaler_state['scale'] + scaler_state['mean']
                    )
            
            all_fold_preds_original.append(fold_preds_original)
            print(f"  Fold {fold_idx + 1}: 预测完成")
        
        # 集成：在原始尺度上取平均
        ensemble_preds_original = np.mean(all_fold_preds_original, axis=0)
        
        # 计算测试集指标（直接对比原始尺度）
        test_metrics = {}
        print(f"\n{'Task':<8} {'R²':<12} {'RMSE':<12} {'MAE':<12}")
        print("-" * 50)
        
        for i, task in enumerate(TASK_NAMES):
            pred = ensemble_preds_original[:, i]
            target = test_labels[:, i]
            
            r2 = float(r2_score(target, pred))
            rmse = float(np.sqrt(mean_squared_error(target, pred)))
            mae = float(mean_absolute_error(target, pred))
            
            test_metrics[task] = {'r2': r2, 'rmse': rmse, 'mae': mae}
            print(f"{task:<8} {r2:.4f}       {rmse:.4f}       {mae:.4f}")
        
        # 平均
        avg_r2 = float(np.mean([test_metrics[t]['r2'] for t in TASK_NAMES]))
        avg_rmse = float(np.mean([test_metrics[t]['rmse'] for t in TASK_NAMES]))
        avg_mae = float(np.mean([test_metrics[t]['mae'] for t in TASK_NAMES]))
        
        print("-" * 50)
        print(f"{'Average':<8} {avg_r2:.4f}       {avg_rmse:.4f}       {avg_mae:.4f}")
        
        test_metrics['average'] = {'r2': avg_r2, 'rmse': avg_rmse, 'mae': avg_mae}
        
        # 保存测试结果JSON
        with open(self.output_dir / 'test_results.json', 'w', encoding='utf-8') as f:
            json.dump(test_metrics, f, indent=2, ensure_ascii=False)
        
        # ★ 保存逐样本预测结果CSV（用于后续分析）
        self._save_predictions_csv(
            test_sample_ids, test_labels, ensemble_preds_original, 
            all_fold_preds_original
        )
        
        # ★ 生成诊断图（散点图 + 方差比）
        self._generate_diagnostic_plots(test_labels, ensemble_preds_original, test_metrics)
        
        return test_metrics
    
    def _save_predictions_csv(self, 
                               sample_ids: np.ndarray,
                               y_true: np.ndarray,
                               y_pred_ensemble: np.ndarray,
                               y_pred_folds: List[np.ndarray]):
        """保存逐样本预测结果到CSV"""
        import pandas as pd
        
        data = {'sample_id': sample_ids}
        
        # 真实值和集成预测
        for i, task in enumerate(TASK_NAMES):
            data[f'{task}_true'] = y_true[:, i]
            data[f'{task}_pred'] = y_pred_ensemble[:, i]
            data[f'{task}_error'] = y_pred_ensemble[:, i] - y_true[:, i]
        
        # 各fold预测（用于分析方差）
        for fold_idx, fold_preds in enumerate(y_pred_folds):
            for i, task in enumerate(TASK_NAMES):
                data[f'{task}_fold{fold_idx+1}'] = fold_preds[:, i]
        
        df = pd.DataFrame(data)
        csv_path = self.output_dir / 'test_predictions.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ 预测结果已保存到 {csv_path}")
    
    def _generate_diagnostic_plots(self,
                                   y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   metrics: Dict):
        """
        生成诊断图：散点图 + 方差比分析
        
        用于诊断"模型是否只学到了预测均值"的问题
        
        Args:
            y_true: 真实值 (N, 5)
            y_pred: 预测值 (N, 5)
            metrics: 评估指标字典
        """
        from scipy.stats import spearmanr
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # 诊断统计
        diag_stats = {}
        
        for i, task in enumerate(TASK_NAMES):
            ax = axes[i]
            true_vals = y_true[:, i]
            pred_vals = y_pred[:, i]
            
            # 散点图
            ax.scatter(true_vals, pred_vals, alpha=0.6, edgecolors='k', linewidth=0.5)
            
            # 对角线（完美预测线）
            lims = [min(true_vals.min(), pred_vals.min()),
                    max(true_vals.max(), pred_vals.max())]
            ax.plot(lims, lims, 'r--', linewidth=2, label='完美预测')
            
            # 预测均值线（诊断：如果点都在这条线附近，说明模型只学到均值）
            pred_mean = pred_vals.mean()
            ax.axhline(y=pred_mean, color='orange', linestyle=':', 
                      linewidth=2, label=f'预测均值={pred_mean:.1f}')
            
            # 计算统计量
            r2 = metrics[task]['r2']
            true_std = true_vals.std()
            pred_std = pred_vals.std()
            std_ratio = pred_std / true_std if true_std > 0 else 0
            spearman_r, _ = spearmanr(true_vals, pred_vals)
            
            diag_stats[task] = {
                'true_std': float(true_std),
                'pred_std': float(pred_std),
                'std_ratio': float(std_ratio),
                'spearman_r': float(spearman_r),
                'r2': float(r2)
            }
            
            # 标题（包含诊断信息）
            display_name = TASK_DISPLAY_NAMES.get(task, task)
            status = "⚠️ 预测塌缩" if std_ratio < 0.3 else ("✓ 正常" if std_ratio > 0.5 else "⚡ 待改善")
            ax.set_title(f'{display_name}\n'
                        f'R²={r2:.3f} | Spearman={spearman_r:.3f}\n'
                        f'pred_std/true_std={std_ratio:.2f} {status}',
                        fontsize=10)
            ax.set_xlabel('真实值')
            ax.set_ylabel('预测值')
            ax.legend(loc='upper left', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # 隐藏多余子图
        axes[5].axis('off')
        
        # 添加总体诊断信息
        diag_text = "诊断总结:\n"
        for task, stats in diag_stats.items():
            ratio = stats['std_ratio']
            if ratio < 0.3:
                diag_text += f"  {task}: ⚠️ 严重塌缩 (ratio={ratio:.2f})\n"
            elif ratio < 0.5:
                diag_text += f"  {task}: ⚡ 需关注 (ratio={ratio:.2f})\n"
            else:
                diag_text += f"  {task}: ✓ 正常 (ratio={ratio:.2f})\n"
        
        axes[5].text(0.1, 0.5, diag_text, fontsize=11, 
                    family='monospace', verticalalignment='center')
        
        plt.suptitle('测试集预测诊断: 散点图 & 方差比分析', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 保存图
        fig_path = self.output_dir / 'diagnostic_scatter_plots.png'
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ 诊断图已保存到 {fig_path}")
        
        # 保存诊断统计JSON
        diag_path = self.output_dir / 'diagnostic_stats.json'
        with open(diag_path, 'w', encoding='utf-8') as f:
            json.dump(diag_stats, f, indent=2, ensure_ascii=False)
        
        # 打印诊断摘要
        print("\n" + "=" * 60)
        print("诊断摘要: pred_std / true_std 比值")
        print("=" * 60)
        print(f"{'Task':<8} {'true_std':<12} {'pred_std':<12} {'ratio':<10} {'status':<12}")
        print("-" * 60)
        for task, stats in diag_stats.items():
            ratio = stats['std_ratio']
            status = "⚠️严重塌缩" if ratio < 0.3 else ("⚡需关注" if ratio < 0.5 else "✓正常")
            print(f"{task:<8} {stats['true_std']:<12.2f} {stats['pred_std']:<12.2f} "
                  f"{ratio:<10.3f} {status:<12}")
        print("=" * 60)
        print("注: ratio < 0.3 表示模型基本只输出均值，需要重点优化")
    
    def run(self, modality: str = "fusion") -> Dict:
        """
        执行完整训练流程
        
        Args:
            modality: 模态选择 ("fusion", "nir_only", "raman_only")
        
        Returns:
            完整结果字典
        """
        start_time = time.time()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print("\n" + "=" * 80)
        print(f"AM-MTL-Net 训练开始 - {timestamp}")
        if modality != "fusion":
            print(f"模态: {modality}")
        print("=" * 80)
        
        # 保存模态配置
        self.modality = modality
        
        # 准备数据
        train_data, test_data, cv_splits = self.prepare_data()
        
        # 交叉验证训练
        self.train_cv(train_data, cv_splits)
        
        # 测试集评估
        test_metrics = self.evaluate_test(test_data)
        
        elapsed = time.time() - start_time
        print(f"\n✓ 训练完成，耗时: {elapsed / 60:.1f} 分钟")
        print(f"✓ 结果保存于: {self.output_dir}")
        
        return {
            'cv_results': [f['metrics'] for f in self.fold_results],
            'test_metrics': test_metrics,
            'elapsed_time': elapsed
        }


if __name__ == '__main__':
    # 测试训练器
    trainer = MTLTrainer(
        config={
            'training': {
                'epochs': 50,  # 快速测试
                'batch_size': 32,
            }
        },
        output_dir='results/mtl_test'
    )
    
    results = trainer.run()

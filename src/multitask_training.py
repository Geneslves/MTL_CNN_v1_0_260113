#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多任务训练脚本
同时预测多种土壤成分：N、P、K、有机质等
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from multitask_model import create_multitask_model
from model import AdvancedSpectralCNN

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class MultiTaskSpectralDataset(Dataset):
    """多任务光谱数据集"""
    
    def __init__(self, nir_data, raman_data, labels_dict):
        """
        Args:
            nir_data: NIR光谱数据 (N, L_nir)
            raman_data: Raman光谱数据 (N, L_raman)
            labels_dict: 标签字典 {task_name: labels_array}
        """
        self.nir_data = torch.FloatTensor(nir_data)
        self.raman_data = torch.FloatTensor(raman_data)
        
        # 将所有标签转换为tensor
        self.labels = {}
        for task_name, labels in labels_dict.items():
            self.labels[task_name] = torch.FloatTensor(labels)
        
        self.task_names = list(labels_dict.keys())
    
    def __len__(self):
        return len(self.nir_data)
    
    def __getitem__(self, idx):
        nir = self.nir_data[idx].unsqueeze(0)  # (1, L_nir)
        raman = self.raman_data[idx].unsqueeze(0)  # (1, L_raman)
        
        labels = {task: self.labels[task][idx].unsqueeze(0) 
                 for task in self.task_names}
        
        return nir, raman, labels


class MultiTaskTrainer:
    """多任务训练器"""
    
    def __init__(self, data_dir='data/processed', output_dir='results/multitask',
                 task_configs=None, n_splits=5, random_state=42):
        """
        Args:
            data_dir: 数据目录
            output_dir: 结果输出目录
            task_configs: 任务配置字典 {task_name: {'file_prefix': 'xxx', 'display_name': 'xxx'}}
            n_splits: 交叉验证折数
            random_state: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.n_splits = n_splits
        self.random_state = random_state
        
        # 默认任务配置
        if task_configs is None:
            task_configs = {
                'N': {'file_prefix': 'nitrogen', 'display_name': '氮含量'},
                'P': {'file_prefix': 'phosphorus', 'display_name': '磷含量'},
                'K': {'file_prefix': 'k_values', 'display_name': 'K值'},
                'OM': {'file_prefix': 'organic_matter', 'display_name': '有机质'}
            }
        
        self.task_configs = task_configs
        self.task_names = list(task_configs.keys())
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✓ 使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    def load_data(self):
        """加载多任务数据"""
        print("\n" + "=" * 80)
        print("加载多任务数据")
        print("=" * 80)
        
        # 加载光谱数据（清洁版本）
        train_nir = np.load(self.data_dir / 'train_nir_spectra_clean.npy')
        train_raman = np.load(self.data_dir / 'train_raman_spectra_clean.npy')
        test_nir = np.load(self.data_dir / 'test_nir_spectra_clean.npy')
        test_raman = np.load(self.data_dir / 'test_raman_spectra_clean.npy')
        
        print(f"✓ 光谱数据加载完成")
        print(f"  训练集: {train_nir.shape[0]} 样本")
        print(f"  测试集: {test_nir.shape[0]} 样本")
        print(f"  NIR维度: {train_nir.shape[1]}")
        print(f"  Raman维度: {train_raman.shape[1]}")
        
        # 加载标签数据
        train_labels = {}
        test_labels = {}
        available_tasks = []
        
        print(f"\n✓ 加载标签数据:")
        for task_name, config in self.task_configs.items():
            file_prefix = config['file_prefix']
            display_name = config['display_name']
            
            train_file = self.data_dir / f'train_{file_prefix}_clean.npy'
            test_file = self.data_dir / f'test_{file_prefix}_clean.npy'
            
            # 尝试加载清洁版本，如果不存在则尝试普通版本
            if train_file.exists() and test_file.exists():
                train_labels[task_name] = np.load(train_file)
                test_labels[task_name] = np.load(test_file)
                source = "clean"
            else:
                train_file = self.data_dir / f'train_{file_prefix}.npy'
                test_file = self.data_dir / f'test_{file_prefix}.npy'
                
                if train_file.exists() and test_file.exists():
                    train_labels[task_name] = np.load(train_file)
                    test_labels[task_name] = np.load(test_file)
                    source = "原始"
                else:
                    print(f"  ⚠️  {display_name} ({task_name}): 数据文件不存在，跳过")
                    continue
            
            available_tasks.append(task_name)
            print(f"  ✓ {display_name} ({task_name}): "
                  f"范围 [{train_labels[task_name].min():.2f}, {train_labels[task_name].max():.2f}], "
                  f"来源: {source}")
        
        if not available_tasks:
            raise ValueError("❌ 没有可用的任务数据！")
        
        # 更新任务列表
        self.task_names = available_tasks
        self.task_configs = {k: v for k, v in self.task_configs.items() if k in available_tasks}
        
        print(f"\n✓ 成功加载 {len(available_tasks)} 个任务: {', '.join(available_tasks)}")
        
        return train_nir, train_raman, train_labels, test_nir, test_raman, test_labels
    
    def create_dataloaders(self, nir_data, raman_data, labels_dict, 
                          batch_size=32, shuffle=True):
        """创建数据加载器"""
        dataset = MultiTaskSpectralDataset(nir_data, raman_data, labels_dict)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
        return dataloader
    
    def train_epoch(self, model, train_loader, criterion, optimizer, 
                   scalers_dict, task_weights=None, use_amp=True, clip_grad=1.0):
        """训练一个epoch
        
        Args:
            task_weights: 任务权重字典，用于平衡不同任务的重要性
            clip_grad: 梯度裁剪阈值，防止梯度爆炸
        """
        model.train()
        epoch_losses = {task: 0.0 for task in self.task_names}
        epoch_loss_total = 0.0
        num_batches = 0
        
        # 默认任务权重均等
        if task_weights is None:
            task_weights = {task: 1.0 for task in self.task_names}
        
        scaler = torch.cuda.amp.GradScaler() if use_amp and self.device.type == 'cuda' else None
        
        for nir, raman, labels in train_loader:
            nir = nir.to(self.device)
            raman = raman.to(self.device)
            
            # 标准化标签
            labels_scaled = {}
            for task in self.task_names:
                labels_scaled[task] = torch.FloatTensor(
                    scalers_dict[task].transform(labels[task].cpu().numpy())
                ).to(self.device)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if use_amp and scaler is not None:
                with torch.cuda.amp.autocast():
                    predictions = model(nir, raman)
                    
                    # 计算加权多任务损失
                    total_loss = 0
                    for task in self.task_names:
                        task_loss = criterion(predictions[task], labels_scaled[task])
                        weighted_loss = task_loss * task_weights.get(task, 1.0)
                        total_loss += weighted_loss
                        epoch_losses[task] += task_loss.item()
                
                scaler.scale(total_loss).backward()
                
                # 梯度裁剪（在unscale之后）
                if clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                
                scaler.step(optimizer)
                scaler.update()
            else:
                predictions = model(nir, raman)
                
                # 计算加权多任务损失
                total_loss = 0
                for task in self.task_names:
                    task_loss = criterion(predictions[task], labels_scaled[task])
                    weighted_loss = task_loss * task_weights.get(task, 1.0)
                    total_loss += weighted_loss
                    epoch_losses[task] += task_loss.item()
                
                total_loss.backward()
                
                # 梯度裁剪
                if clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                
                optimizer.step()
            
            epoch_loss_total += total_loss.item()
            num_batches += 1
        
        # 返回平均损失
        avg_losses = {task: loss / num_batches for task, loss in epoch_losses.items()}
        avg_loss_total = epoch_loss_total / num_batches
        
        return avg_loss_total, avg_losses
    
    def evaluate(self, model, data_loader, scalers_dict):
        """评估模型"""
        model.eval()
        
        all_predictions = {task: [] for task in self.task_names}
        all_targets = {task: [] for task in self.task_names}
        
        with torch.no_grad():
            for nir, raman, labels in data_loader:
                nir = nir.to(self.device)
                raman = raman.to(self.device)
                
                predictions = model(nir, raman)
                
                # 收集预测和真实值
                for task in self.task_names:
                    pred_scaled = predictions[task].cpu().numpy()
                    pred_original = scalers_dict[task].inverse_transform(pred_scaled)
                    
                    target_original = labels[task].cpu().numpy()
                    
                    all_predictions[task].extend(pred_original.flatten())
                    all_targets[task].extend(target_original.flatten())
        
        # 计算指标
        metrics = {}
        for task in self.task_names:
            pred = np.array(all_predictions[task])
            target = np.array(all_targets[task])
            
            r2 = r2_score(target, pred)
            rmse = np.sqrt(mean_squared_error(target, pred))
            mae = mean_absolute_error(target, pred)
            
            metrics[task] = {
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'predictions': pred,
                'targets': target
            }
        
        return metrics
    
    def train_fold(self, fold, train_nir, train_raman, train_labels, 
                   val_nir, val_raman, val_labels, config):
        """训练单个fold"""
        print(f"\n{'=' * 80}", flush=True)
        print(f"Fold {fold + 1}/{self.n_splits} 训练", flush=True)
        print(f"{'=' * 80}", flush=True)
        
        # 创建标签标准化器
        scalers = {}
        label_ranges = {}
        for task in self.task_names:
            scaler = StandardScaler()
            scaler.fit(train_labels[task].reshape(-1, 1))
            scalers[task] = scaler
            label_ranges[task] = (train_labels[task].min(), train_labels[task].max())
        
        # 计算任务权重（基于标签范围自动平衡）
        task_weights = {}
        if config.get('auto_task_weights', True):
            max_range = max(r[1] - r[0] for r in label_ranges.values())
            for task in self.task_names:
                task_range = label_ranges[task][1] - label_ranges[task][0]
                # 范围大的任务权重小，范围小的任务权重大，保持平衡
                task_weights[task] = max_range / (task_range + 1e-8)
            
            # 归一化权重
            total_weight = sum(task_weights.values())
            task_weights = {k: v / total_weight * len(self.task_names) 
                          for k, v in task_weights.items()}
            
            print(f"\n✓ 自动任务权重平衡:")
            for task in self.task_names:
                display_name = self.task_configs[task]['display_name']
                print(f"  {display_name}: {task_weights[task]:.4f} "
                      f"(范围: [{label_ranges[task][0]:.2f}, {label_ranges[task][1]:.2f}])")
        else:
            task_weights = {task: 1.0 for task in self.task_names}
        
        # 创建数据加载器
        train_loader = self.create_dataloaders(
            train_nir, train_raman, train_labels,
            batch_size=config['batch_size'], shuffle=True
        )
        
        val_loader = self.create_dataloaders(
            val_nir, val_raman, val_labels,
            batch_size=config['batch_size'], shuffle=False
        )
        
        # 创建模型
        model = create_multitask_model(
            num_tasks=len(self.task_names),
            task_names=self.task_names,
            nir_channels=train_nir.shape[1],
            raman_channels=train_raman.shape[1],
            dropout_rate=config['dropout_rate']
        ).to(self.device)
        
        # 优化器和损失函数
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # 更好的学习率调度器（CosineAnnealingWarmRestarts）
        if config.get('use_cosine_scheduler', False):
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=20, T_mult=2, eta_min=config['learning_rate'] * 0.01
            )
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10
            )
        
        # 训练循环
        best_val_loss = float('inf')
        best_val_r2 = -float('inf')
        patience_counter = 0
        history = {
            'train_loss': [], 
            'val_loss': [], 
            'val_metrics': [],
            'learning_rates': []
        }
        
        print(f"\n开始训练 (总共 {config['epochs']} epochs, patience={config['patience']})")
        
        for epoch in range(config['epochs']):
            # 训练
            train_loss, train_task_losses = self.train_epoch(
                model, train_loader, criterion, optimizer, scalers,
                task_weights=task_weights,
                use_amp=config.get('use_amp', True),
                clip_grad=config.get('clip_grad', 1.0)
            )
            
            # 验证
            val_metrics = self.evaluate(model, val_loader, scalers)
            
            # 计算平均验证R²和损失
            avg_val_r2 = np.mean([m['r2'] for m in val_metrics.values()])
            val_loss = 1 - avg_val_r2  # 转换为损失（越小越好）
            
            # 记录历史
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_metrics'].append(val_metrics)
            history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            # 学习率调整
            if config.get('use_cosine_scheduler', False):
                scheduler.step()
            else:
                scheduler.step(val_loss)
            
            # 早停检查（使用R²而不是loss，更直观）
            if avg_val_r2 > best_val_r2:
                best_val_r2 = avg_val_r2
                best_val_loss = val_loss
                patience_counter = 0
                
                # 保存最佳模型
                best_model_state = model.state_dict()
                best_metrics = val_metrics
                best_epoch = epoch + 1
            else:
                patience_counter += 1
            
            # 改进的进度显示
            if (epoch + 1) % 10 == 0 or epoch == 0 or patience_counter >= config['patience']:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nEpoch {epoch + 1}/{config['epochs']} (LR: {current_lr:.2e})", flush=True)
                print(f"  训练损失: {train_loss:.4f} | 验证R²: {avg_val_r2:.4f} (最佳: {best_val_r2:.4f} @ Epoch {best_epoch})", flush=True)
                print(f"  各任务验证R²:", end='', flush=True)
                for task in self.task_names:
                    r2 = val_metrics[task]['r2']
                    symbol = "↑" if r2 > best_metrics.get(task, {}).get('r2', 0) else " "
                    print(f" {task}={r2:.4f}{symbol}", end='', flush=True)
                print(f" | Patience: {patience_counter}/{config['patience']}", flush=True)
            
            # 早停
            if patience_counter >= config['patience']:
                print(f"\n⚠️  早停触发 (patience={config['patience']})")
                print(f"✓ 最佳模型来自 Epoch {best_epoch}, 平均R²={best_val_r2:.4f}")
                break
        
        # 训练完成统计
        if patience_counter < config['patience']:
            print(f"\n✓ 训练完成 ({config['epochs']} epochs)")
            print(f"✓ 最佳模型来自 Epoch {best_epoch}, 平均R²={best_val_r2:.4f}")
        
        # 加载最佳模型
        model.load_state_dict(best_model_state)
        
        return model, best_metrics, history
    
    def save_results(self, results, config):
        """保存结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 生成任务标签 (例如: N_OM, K_P, N_P_K)
        task_label = '_'.join(sorted(self.task_names))
        
        # 创建带任务标签的目录名
        exp_dir = self.output_dir / f'multitask_{task_label}_{timestamp}'
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存配置（添加任务信息）
        config_with_tasks = config.copy()
        config_with_tasks['tasks'] = self.task_names
        config_with_tasks['task_label'] = task_label
        config_with_tasks['task_display_names'] = [
            self.task_configs[task]['display_name'] for task in self.task_names
        ]
        
        with open(exp_dir / 'config.json', 'w', encoding='utf-8') as f:
            json.dump(config_with_tasks, f, indent=2, ensure_ascii=False)
        
        # 保存结果（添加元数据）
        results_file = exp_dir / 'results.json'
        
        # 转换numpy数组为列表
        save_results = {
            'metadata': {
                'tasks': self.task_names,
                'task_label': task_label,
                'num_tasks': len(self.task_names),
                'timestamp': timestamp,
                'n_splits': self.n_splits
            },
            'fold_results': {}
        }
        
        for fold_name, fold_results in results.items():
            save_results['fold_results'][fold_name] = {}
            for task, metrics in fold_results.items():
                save_results['fold_results'][fold_name][task] = {
                    'r2': float(metrics['r2']),
                    'rmse': float(metrics['rmse']),
                    'mae': float(metrics['mae'])
                }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(save_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 结果已保存到: {exp_dir}")
        print(f"  任务组合: {task_label} ({', '.join([self.task_configs[t]['display_name'] for t in self.task_names])})")
        
        return exp_dir
    
    def evaluate_on_test_set(self, train_nir, train_raman, train_labels, 
                            test_nir, test_raman, test_labels, config, save_dir):
        """在测试集上进行最终评估并保存预测结果"""
        import pandas as pd
        
        print("\n训练最终模型（使用全部训练数据）...")
        
        # 数据标准化
        nir_scaler = StandardScaler()
        raman_scaler = StandardScaler()
        
        train_nir_scaled = nir_scaler.fit_transform(train_nir)
        train_raman_scaled = raman_scaler.fit_transform(train_raman)
        test_nir_scaled = nir_scaler.transform(test_nir)
        test_raman_scaled = raman_scaler.transform(test_raman)
        
        # 标准化标签
        label_scalers = {}
        train_labels_scaled = {}
        test_labels_scaled = {}
        
        for task in self.task_names:
            scaler = StandardScaler()
            train_labels_scaled[task] = scaler.fit_transform(train_labels[task].reshape(-1, 1)).flatten()
            test_labels_scaled[task] = scaler.transform(test_labels[task].reshape(-1, 1)).flatten()
            label_scalers[task] = scaler
        
        # 创建数据加载器
        train_nir_tensor = torch.FloatTensor(train_nir_scaled).unsqueeze(1)
        train_raman_tensor = torch.FloatTensor(train_raman_scaled).unsqueeze(1)
        train_labels_tensor = torch.FloatTensor(
            np.stack([train_labels_scaled[task] for task in self.task_names], axis=1)
        )
        
        train_dataset = TensorDataset(train_nir_tensor, train_raman_tensor, train_labels_tensor)
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
        
        test_nir_tensor = torch.FloatTensor(test_nir_scaled).unsqueeze(1)
        test_raman_tensor = torch.FloatTensor(test_raman_scaled).unsqueeze(1)
        test_labels_tensor = torch.FloatTensor(
            np.stack([test_labels_scaled[task] for task in self.task_names], axis=1)
        )
        
        test_dataset = TensorDataset(test_nir_tensor, test_raman_tensor, test_labels_tensor)
        test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)
        
        # 创建模型
        model = create_multitask_model(
            num_tasks=len(self.task_names),
            task_names=self.task_names,
            dropout_rate=config['dropout_rate']
        ).to(self.device)
        
        # 训练
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # 训练简化版（快速收敛）
        epochs = min(50, config['epochs'] // 2)  # 使用一半epoch数或最多50轮
        print(f"快速训练 {epochs} 轮...")
        
        for epoch in range(epochs):
            model.train()
            for nir, raman, labels in train_loader:
                nir, raman, labels = nir.to(self.device), raman.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                predictions = model(nir, raman)  # 返回字典 {task: tensor}
                
                # 计算每个任务的损失并求和
                total_loss = 0
                for i, task in enumerate(self.task_names):
                    task_pred = predictions[task].squeeze()
                    task_true = labels[:, i]
                    total_loss += nn.MSELoss()(task_pred, task_true)
                
                total_loss.backward()
                optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs} 完成", flush=True)
        
        # 在测试集上评估
        print("\n在测试集上评估...")
        model.eval()
        
        all_predictions = {task: [] for task in self.task_names}
        all_targets = {task: [] for task in self.task_names}
        
        with torch.no_grad():
            for nir, raman, labels in test_loader:
                nir, raman = nir.to(self.device), raman.to(self.device)
                predictions = model(nir, raman)  # 返回字典 {task: tensor}
                
                labels_np = labels.numpy()
                
                for i, task in enumerate(self.task_names):
                    pred_np = predictions[task].cpu().numpy().squeeze()
                    all_predictions[task].extend(pred_np)
                    all_targets[task].extend(labels_np[:, i])
        
        # 反标准化
        test_results = {}
        for task in self.task_names:
            pred_scaled = np.array(all_predictions[task]).reshape(-1, 1)
            true_scaled = np.array(all_targets[task]).reshape(-1, 1)
            
            pred = label_scalers[task].inverse_transform(pred_scaled).flatten()
            true = label_scalers[task].inverse_transform(true_scaled).flatten()
            
            r2 = r2_score(true, pred)
            rmse = np.sqrt(mean_squared_error(true, pred))
            mae = mean_absolute_error(true, pred)
            
            test_results[task] = {
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'predictions': pred,
                'targets': true
            }
            
            display_name = self.task_configs[task]['display_name']
            print(f"\n{display_name}测试集性能:")
            print(f"  R² = {r2:.4f}")
            print(f"  RMSE = {rmse:.4f}")
            print(f"  MAE = {mae:.4f}")
        
        # 保存预测结果到CSV
        print("\n保存预测结果...")
        predictions_data = {'样本ID': range(1, len(test_nir) + 1)}
        
        for task in self.task_names:
            display_name = self.task_configs[task]['display_name']
            predictions_data[f'{display_name}_真实值'] = test_results[task]['targets']
            predictions_data[f'{display_name}_预测值'] = test_results[task]['predictions']
            predictions_data[f'{display_name}_误差'] = (
                test_results[task]['predictions'] - test_results[task]['targets']
            )
        
        df = pd.DataFrame(predictions_data)
        csv_path = save_dir / 'test_predictions.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ 预测结果已保存: {csv_path}")
        
        # 保存测试集性能到JSON
        test_metrics_file = save_dir / 'test_metrics.json'
        test_metrics_save = {
            'test_performance': {
                task: {
                    'r2': float(test_results[task]['r2']),
                    'rmse': float(test_results[task]['rmse']),
                    'mae': float(test_results[task]['mae'])
                }
                for task in self.task_names
            }
        }
        
        with open(test_metrics_file, 'w', encoding='utf-8') as f:
            json.dump(test_metrics_save, f, indent=2, ensure_ascii=False)
        print(f"✓ 测试集性能已保存: {test_metrics_file}")
        
        return test_results
    
    def visualize_results(self, results, save_dir, full_results=None):
        """可视化多任务结果 - 增强版"""
        print("\n生成可视化图表...")
        
        # 创建可视化目录
        viz_dir = save_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)
        
        # 准备数据
        folds = list(results.keys())
        
        # 1. 主性能对比图 (4合1)
        self._create_main_performance_plot(results, folds, viz_dir)
        
        # 2. 详细性能表格
        self._create_performance_table(results, folds, viz_dir)
        
        # 3. 各任务箱形图对比
        self._create_boxplot_comparison(results, folds, viz_dir)
        
        # 4. 雷达图 - 多维性能对比
        self._create_radar_chart(results, folds, viz_dir)
        
        # 5. 热力图 - 任务相关性分析
        self._create_correlation_heatmap(results, folds, viz_dir)
        
        # 如果有完整结果（包含predictions和targets），创建更多图表
        if full_results is not None:
            # 6. 预测散点图（每个任务、每个fold）
            self._create_prediction_scatter_plots(full_results, viz_dir)
            
            # 7. 残差分析图
            self._create_residual_analysis(full_results, viz_dir)
            
            # 8. 误差分布直方图
            self._create_error_distribution(full_results, viz_dir)
            
            # 9. 各Fold综合分析（每个fold一张图）
            self._create_individual_fold_analysis(full_results, viz_dir)
        
        print(f"✓ 所有可视化已保存到: {viz_dir}")
    
    def _create_main_performance_plot(self, results, folds, save_dir):
        """创建主性能对比图"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('多任务模型性能对比', fontsize=16, fontweight='bold')
        
        # R²对比
        ax1 = axes[0, 0]
        r2_data = {task: [results[fold][task]['r2'] for fold in folds] 
                  for task in self.task_names}
        
        x = np.arange(len(folds))
        width = 0.8 / len(self.task_names)
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.task_names)))
        
        for i, (task, r2_values) in enumerate(r2_data.items()):
            ax1.bar(x + i * width, r2_values, width, 
                   label=self.task_configs[task]['display_name'],
                   color=colors[i], alpha=0.8)
        
        ax1.set_xlabel('Fold', fontsize=11)
        ax1.set_ylabel('R² Score', fontsize=11)
        ax1.set_title('各任务R²对比', fontsize=12, fontweight='bold')
        ax1.set_xticks(x + width * (len(self.task_names) - 1) / 2)
        ax1.set_xticklabels([f.replace('Fold_', '') for f in folds])
        ax1.legend()
        ax1.grid(alpha=0.3, axis='y')
        
        # RMSE对比
        ax2 = axes[0, 1]
        rmse_data = {task: [results[fold][task]['rmse'] for fold in folds] 
                    for task in self.task_names}
        
        for i, (task, rmse_values) in enumerate(rmse_data.items()):
            ax2.bar(x + i * width, rmse_values, width,
                   label=self.task_configs[task]['display_name'],
                   color=colors[i], alpha=0.8)
        
        ax2.set_xlabel('Fold', fontsize=11)
        ax2.set_ylabel('RMSE', fontsize=11)
        ax2.set_title('各任务RMSE对比', fontsize=12, fontweight='bold')
        ax2.set_xticks(x + width * (len(self.task_names) - 1) / 2)
        ax2.set_xticklabels([f.replace('Fold_', '') for f in folds])
        ax2.legend()
        ax2.grid(alpha=0.3, axis='y')
        
        # 平均性能（水平柱状图）
        ax3 = axes[1, 0]
        avg_r2 = {task: np.mean(r2_data[task]) for task in self.task_names}
        std_r2 = {task: np.std(r2_data[task]) for task in self.task_names}
        
        task_labels = [self.task_configs[task]['display_name'] for task in self.task_names]
        y_pos = np.arange(len(task_labels))
        
        bars = ax3.barh(y_pos, list(avg_r2.values()), xerr=list(std_r2.values()),
                       capsize=5, alpha=0.7, color=colors)
        
        # 添加数值标签
        for i, (v, std) in enumerate(zip(avg_r2.values(), std_r2.values())):
            ax3.text(v + std + 0.02, i, f'{v:.4f}±{std:.4f}', 
                    va='center', fontsize=9)
        
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(task_labels)
        ax3.set_xlabel('平均 R² ± std', fontsize=11)
        ax3.set_title('各任务平均性能', fontsize=12, fontweight='bold')
        ax3.grid(axis='x', alpha=0.3)
        
        # MAE对比
        ax4 = axes[1, 1]
        mae_data = {task: [results[fold][task]['mae'] for fold in folds] 
                   for task in self.task_names}
        
        for i, (task, mae_values) in enumerate(mae_data.items()):
            ax4.bar(x + i * width, mae_values, width,
                   label=self.task_configs[task]['display_name'],
                   color=colors[i], alpha=0.8)
        
        ax4.set_xlabel('Fold', fontsize=11)
        ax4.set_ylabel('MAE', fontsize=11)
        ax4.set_title('各任务MAE对比', fontsize=12, fontweight='bold')
        ax4.set_xticks(x + width * (len(self.task_names) - 1) / 2)
        ax4.set_xticklabels([f.replace('Fold_', '') for f in folds])
        ax4.legend()
        ax4.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_dir / 'multitask_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 主性能对比图")
    
    def _create_performance_table(self, results, folds, save_dir):
        """创建性能表格可视化"""
        fig, ax = plt.subplots(figsize=(14, max(6, len(self.task_names) * 2)))
        ax.axis('tight')
        ax.axis('off')
        
        # 准备表格数据
        table_data = [['任务', 'R² (mean±std)', 'RMSE (mean±std)', 'MAE (mean±std)']]
        
        for task in self.task_names:
            display_name = self.task_configs[task]['display_name']
            r2_values = [results[fold][task]['r2'] for fold in folds]
            rmse_values = [results[fold][task]['rmse'] for fold in folds]
            mae_values = [results[fold][task]['mae'] for fold in folds]
            
            table_data.append([
                display_name,
                f"{np.mean(r2_values):.4f} ± {np.std(r2_values):.4f}",
                f"{np.mean(rmse_values):.4f} ± {np.std(rmse_values):.4f}",
                f"{np.mean(mae_values):.4f} ± {np.std(mae_values):.4f}"
            ])
        
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.2, 0.27, 0.27, 0.27])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # 设置表头样式
        for i in range(4):
            table[(0, i)].set_facecolor('#3498db')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # 设置数据行颜色（渐变）
        colors = plt.cm.Blues(np.linspace(0.2, 0.5, len(self.task_names)))
        for i in range(1, len(table_data)):
            for j in range(4):
                table[(i, j)].set_facecolor(colors[i-1])
        
        plt.title(f'{len(folds)}-Fold 交叉验证性能汇总表', 
                 fontsize=14, fontweight='bold', pad=20)
        
        plt.savefig(save_dir / 'performance_table.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 性能表格")
    
    def _create_boxplot_comparison(self, results, folds, save_dir):
        """创建箱形图对比"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('各任务性能分布对比（箱形图）', fontsize=14, fontweight='bold')
        
        metrics = ['r2', 'rmse', 'mae']
        titles = ['R² Score 分布', 'RMSE 分布', 'MAE 分布']
        ylabels = ['R² Score', 'RMSE', 'MAE']
        
        for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
            data = []
            labels = []
            
            for task in self.task_names:
                values = [results[fold][task][metric] for fold in folds]
                data.append(values)
                labels.append(self.task_configs[task]['display_name'])
            
            bp = ax.boxplot(data, labels=labels, patch_artist=True, 
                           widths=0.6, showmeans=True)
            
            # 设置颜色
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.task_names)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # 标记中位数
            for median in bp['medians']:
                median.set(color='red', linewidth=2)
            
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # 旋转x轴标签
            ax.tick_params(axis='x', rotation=15)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'boxplot_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 箱形图对比")
    
    def _create_radar_chart(self, results, folds, save_dir):
        """创建雷达图 - 多维性能对比"""
        from math import pi
        
        # 计算平均性能
        categories = ['R²', 'RMSE\n(归一化)', 'MAE\n(归一化)', '稳定性\n(1-std_r2)']
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        angles = [n / len(categories) * 2 * pi for n in range(len(categories))]
        angles += angles[:1]
        
        ax.set_theta_offset(pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.task_names)))
        
        for task, color in zip(self.task_names, colors):
            r2_values = [results[fold][task]['r2'] for fold in folds]
            rmse_values = [results[fold][task]['rmse'] for fold in folds]
            mae_values = [results[fold][task]['mae'] for fold in folds]
            
            # 归一化 RMSE 和 MAE (0-1，值越小越好，所以用1减)
            all_rmse = [results[f][t]['rmse'] for f in folds for t in self.task_names]
            all_mae = [results[f][t]['mae'] for f in folds for t in self.task_names]
            
            norm_rmse = 1 - (np.mean(rmse_values) - min(all_rmse)) / (max(all_rmse) - min(all_rmse) + 1e-8)
            norm_mae = 1 - (np.mean(mae_values) - min(all_mae)) / (max(all_mae) - min(all_mae) + 1e-8)
            
            values = [
                np.mean(r2_values),
                norm_rmse,
                norm_mae,
                1 - np.std(r2_values)  # 稳定性：std越小越好
            ]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=self.task_configs[task]['display_name'],
                   color=color)
            ax.fill(angles, values, alpha=0.15, color=color)
        
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
        ax.grid(True)
        
        plt.title('多任务多维性能雷达图', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(save_dir / 'radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 雷达图")
    
    def _create_correlation_heatmap(self, results, folds, save_dir):
        """创建热力图 - 任务相关性分析"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('任务间相关性分析', fontsize=14, fontweight='bold')
        
        task_labels = [self.task_configs[task]['display_name'] for task in self.task_names]
        
        # 1. R²相关性
        r2_data = {task: [results[fold][task]['r2'] for fold in folds] 
                  for task in self.task_names}
        corr_matrix_r2 = np.zeros((len(self.task_names), len(self.task_names)))
        
        for i, task1 in enumerate(self.task_names):
            for j, task2 in enumerate(self.task_names):
                corr_matrix_r2[i, j] = np.corrcoef(r2_data[task1], r2_data[task2])[0, 1]
        
        sns.heatmap(corr_matrix_r2, annot=True, fmt='.3f', cmap='coolwarm',
                   xticklabels=task_labels, yticklabels=task_labels,
                   ax=axes[0], vmin=-1, vmax=1, cbar_kws={'label': '相关系数'})
        axes[0].set_title('R² 相关性', fontsize=12, fontweight='bold')
        
        # 2. RMSE相关性
        rmse_data = {task: [results[fold][task]['rmse'] for fold in folds] 
                    for task in self.task_names}
        corr_matrix_rmse = np.zeros((len(self.task_names), len(self.task_names)))
        
        for i, task1 in enumerate(self.task_names):
            for j, task2 in enumerate(self.task_names):
                corr_matrix_rmse[i, j] = np.corrcoef(rmse_data[task1], rmse_data[task2])[0, 1]
        
        sns.heatmap(corr_matrix_rmse, annot=True, fmt='.3f', cmap='coolwarm',
                   xticklabels=task_labels, yticklabels=task_labels,
                   ax=axes[1], vmin=-1, vmax=1, cbar_kws={'label': '相关系数'})
        axes[1].set_title('RMSE 相关性', fontsize=12, fontweight='bold')
        
        # 3. 综合性能相关性（R² - normalized_RMSE）
        综合_data = {}
        for task in self.task_names:
            r2_vals = r2_data[task]
            rmse_vals = rmse_data[task]
            # 归一化RMSE
            all_rmse = [v for vals in rmse_data.values() for v in vals]
            norm_rmse = [(v - min(all_rmse)) / (max(all_rmse) - min(all_rmse) + 1e-8) 
                        for v in rmse_vals]
            综合_data[task] = [r2 - nrmse for r2, nrmse in zip(r2_vals, norm_rmse)]
        
        corr_matrix_综合 = np.zeros((len(self.task_names), len(self.task_names)))
        for i, task1 in enumerate(self.task_names):
            for j, task2 in enumerate(self.task_names):
                corr_matrix_综合[i, j] = np.corrcoef(综合_data[task1], 综合_data[task2])[0, 1]
        
        sns.heatmap(corr_matrix_综合, annot=True, fmt='.3f', cmap='coolwarm',
                   xticklabels=task_labels, yticklabels=task_labels,
                   ax=axes[2], vmin=-1, vmax=1, cbar_kws={'label': '相关系数'})
        axes[2].set_title('综合性能相关性', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 相关性热力图")
    
    def _create_prediction_scatter_plots(self, full_results, save_dir):
        """创建预测散点图（每个任务）"""
        n_tasks = len(self.task_names)
        n_folds = len(full_results)
        
        # 为每个任务创建一张图，包含所有fold
        for task in self.task_names:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.ravel()
            
            display_name = self.task_configs[task]['display_name']
            fig.suptitle(f'{display_name} - 各Fold预测结果', fontsize=14, fontweight='bold')
            
            for fold_idx, (fold_name, fold_data) in enumerate(full_results.items()):
                if fold_idx >= 5:  # 最多显示5个fold
                    break
                
                ax = axes[fold_idx]
                
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                r2 = fold_data[task]['r2']
                rmse = fold_data[task]['rmse']
                mae = fold_data[task]['mae']
                
                # 散点图
                ax.scatter(targets, predictions, alpha=0.6, s=30, 
                          edgecolors='black', linewidth=0.5)
                
                # 完美预测线
                min_val = min(targets.min(), predictions.min())
                max_val = max(targets.max(), predictions.max())
                ax.plot([min_val, max_val], [min_val, max_val], 
                       'r--', lw=2, label='完美预测')
                
                # 添加拟合线
                from scipy import stats
                slope, intercept, r_value, p_value, std_err = stats.linregress(targets, predictions)
                line = slope * targets + intercept
                ax.plot(targets, line, 'g-', linewidth=2, alpha=0.7, 
                       label=f'拟合线 (R²={r_value**2:.4f})')
                
                # 性能文本
                textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}'
                ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', 
                       facecolor='wheat', alpha=0.7))
                
                ax.set_xlabel('真实值', fontsize=11)
                ax.set_ylabel('预测值', fontsize=11)
                ax.set_title(f'Fold {fold_idx + 1}', fontsize=12, fontweight='bold')
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal', adjustable='box')
            
            # 第6个子图：所有fold合并
            ax = axes[5]
            all_targets = []
            all_predictions = []
            
            for fold_data in full_results.values():
                all_targets.extend(fold_data[task]['targets'])
                all_predictions.extend(fold_data[task]['predictions'])
            
            all_targets = np.array(all_targets)
            all_predictions = np.array(all_predictions)
            
            # 使用hexbin显示密度
            hexbin = ax.hexbin(all_targets, all_predictions, gridsize=30, 
                              cmap='YlOrRd', mincnt=1)
            plt.colorbar(hexbin, ax=ax, label='样本密度')
            
            min_val = min(all_targets.min(), all_predictions.min())
            max_val = max(all_targets.max(), all_predictions.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            
            overall_r2 = r2_score(all_targets, all_predictions)
            overall_rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
            
            textstr = f'整体 R² = {overall_r2:.4f}\n整体 RMSE = {overall_rmse:.4f}'
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=dict(boxstyle='round', 
                   facecolor='wheat', alpha=0.7))
            
            ax.set_xlabel('真实值', fontsize=11)
            ax.set_ylabel('预测值', fontsize=11)
            ax.set_title('所有Fold合并', fontsize=12, fontweight='bold')
            ax.set_aspect('equal', adjustable='box')
            
            plt.tight_layout()
            plt.savefig(save_dir / f'prediction_scatter_{task}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"  ✓ 预测散点图 ({len(self.task_names)}个任务)")
    
    def _create_residual_analysis(self, full_results, save_dir):
        """创建残差分析图"""
        n_tasks = len(self.task_names)
        fig, axes = plt.subplots(n_tasks, 3, figsize=(18, 6 * n_tasks))
        
        if n_tasks == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('残差分析 - 各任务', fontsize=14, fontweight='bold')
        
        for task_idx, task in enumerate(self.task_names):
            display_name = self.task_configs[task]['display_name']
            
            # 收集所有fold的数据
            all_targets = []
            all_predictions = []
            
            for fold_data in full_results.values():
                all_targets.extend(fold_data[task]['targets'])
                all_predictions.extend(fold_data[task]['predictions'])
            
            all_targets = np.array(all_targets)
            all_predictions = np.array(all_predictions)
            all_residuals = all_targets - all_predictions
            
            # 1. 残差散点图
            ax1 = axes[task_idx, 0]
            ax1.scatter(all_predictions, all_residuals, alpha=0.5, s=20)
            ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
            
            # 添加趋势线
            z = np.polyfit(all_predictions, all_residuals, 1)
            p = np.poly1d(z)
            x_trend = np.linspace(all_predictions.min(), all_predictions.max(), 100)
            ax1.plot(x_trend, p(x_trend), "g:", linewidth=2, 
                    label=f'趋势: y={z[0]:.3f}x+{z[1]:.2f}')
            
            ax1.set_xlabel('预测值', fontsize=11)
            ax1.set_ylabel('残差 (真实 - 预测)', fontsize=11)
            ax1.set_title(f'{display_name} - 残差散点图', fontsize=12, fontweight='bold')
            ax1.legend(fontsize=9)
            ax1.grid(True, alpha=0.3)
            
            # 2. 残差直方图
            ax2 = axes[task_idx, 1]
            ax2.hist(all_residuals, bins=50, alpha=0.7, edgecolor='black', color='skyblue')
            ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='零残差')
            ax2.axvline(x=np.mean(all_residuals), color='g', linestyle=':', 
                       linewidth=2, label=f'均值={np.mean(all_residuals):.4f}')
            
            ax2.set_xlabel('残差值', fontsize=11)
            ax2.set_ylabel('频数', fontsize=11)
            ax2.set_title(f'{display_name} - 残差分布', fontsize=12, fontweight='bold')
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # 3. Q-Q图 (正态性检验)
            ax3 = axes[task_idx, 2]
            from scipy import stats as scipy_stats
            
            standardized = (all_residuals - np.mean(all_residuals)) / (np.std(all_residuals) + 1e-8)
            scipy_stats.probplot(standardized, dist="norm", plot=ax3)
            
            ax3.set_title(f'{display_name} - Q-Q图 (正态性)', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 残差分析图")
    
    def _create_error_distribution(self, full_results, save_dir):
        """创建误差分布图"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.ravel()
        
        fig.suptitle('误差分布分析', fontsize=14, fontweight='bold')
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.task_names)))
        
        # 1. 绝对误差分布（叠加直方图）
        ax1 = axes[0]
        for task, color in zip(self.task_names, colors):
            all_errors = []
            for fold_data in full_results.values():
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                errors = np.abs(targets - predictions)
                all_errors.extend(errors)
            
            display_name = self.task_configs[task]['display_name']
            ax1.hist(all_errors, bins=40, alpha=0.6, label=display_name, 
                    color=color, edgecolor='black')
        
        ax1.set_xlabel('绝对误差', fontsize=11)
        ax1.set_ylabel('频数', fontsize=11)
        ax1.set_title('绝对误差分布对比', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. 相对误差分布（箱形图）
        ax2 = axes[1]
        relative_errors_data = []
        labels = []
        
        for task in self.task_names:
            all_relative_errors = []
            for fold_data in full_results.values():
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                relative_errors = np.abs((targets - predictions) / (targets + 1e-8)) * 100
                all_relative_errors.extend(relative_errors)
            
            relative_errors_data.append(all_relative_errors)
            labels.append(self.task_configs[task]['display_name'])
        
        bp = ax2.boxplot(relative_errors_data, labels=labels, patch_artist=True,
                        widths=0.6, showmeans=True)
        
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax2.set_ylabel('相对误差 (%)', fontsize=11)
        ax2.set_title('相对误差分布对比', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.tick_params(axis='x', rotation=15)
        
        # 3. 累积误差曲线
        ax3 = axes[2]
        for task, color in zip(self.task_names, colors):
            all_abs_errors = []
            for fold_data in full_results.values():
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                abs_errors = np.abs(targets - predictions)
                all_abs_errors.extend(abs_errors)
            
            sorted_errors = np.sort(all_abs_errors)
            cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
            
            display_name = self.task_configs[task]['display_name']
            ax3.plot(sorted_errors, cumulative, linewidth=2, 
                    label=display_name, color=color)
        
        ax3.set_xlabel('绝对误差', fontsize=11)
        ax3.set_ylabel('累积百分比 (%)', fontsize=11)
        ax3.set_title('累积误差曲线', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 误差统计表
        ax4 = axes[3]
        ax4.axis('tight')
        ax4.axis('off')
        
        table_data = [['任务', 'MAE', '中位数误差', '90%分位误差', '最大误差']]
        
        for task in self.task_names:
            all_abs_errors = []
            for fold_data in full_results.values():
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                abs_errors = np.abs(targets - predictions)
                all_abs_errors.extend(abs_errors)
            
            all_abs_errors = np.array(all_abs_errors)
            display_name = self.task_configs[task]['display_name']
            
            table_data.append([
                display_name,
                f'{np.mean(all_abs_errors):.4f}',
                f'{np.median(all_abs_errors):.4f}',
                f'{np.percentile(all_abs_errors, 90):.4f}',
                f'{np.max(all_abs_errors):.4f}'
            ])
        
        table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                         colWidths=[0.15, 0.15, 0.2, 0.2, 0.15])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # 设置表头样式
        for i in range(5):
            table[(0, i)].set_facecolor('#3498db')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax4.set_title('误差统计摘要', fontsize=12, fontweight='bold', pad=10)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 误差分布图")
    
    def _create_individual_fold_analysis(self, full_results, save_dir):
        """为每个Fold创建综合分析图"""
        for fold_idx, (fold_name, fold_data) in enumerate(full_results.items()):
            fig = plt.figure(figsize=(20, 6 * len(self.task_names)))
            gs = fig.add_gridspec(len(self.task_names), 3, hspace=0.3, wspace=0.3)
            
            fig.suptitle(f'{fold_name} - 各任务详细分析', 
                        fontsize=14, fontweight='bold')
            
            for task_idx, task in enumerate(self.task_names):
                display_name = self.task_configs[task]['display_name']
                
                targets = fold_data[task]['targets']
                predictions = fold_data[task]['predictions']
                residuals = targets - predictions
                
                r2 = fold_data[task]['r2']
                rmse = fold_data[task]['rmse']
                mae = fold_data[task]['mae']
                
                # 1. 预测散点图
                ax1 = fig.add_subplot(gs[task_idx, 0])
                ax1.scatter(targets, predictions, alpha=0.6, s=30,
                           edgecolors='black', linewidth=0.5)
                
                min_val = min(targets.min(), predictions.min())
                max_val = max(targets.max(), predictions.max())
                ax1.plot([min_val, max_val], [min_val, max_val], 
                        'r--', lw=2, label='完美预测')
                
                textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}'
                ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
                        verticalalignment='top', bbox=dict(boxstyle='round',
                        facecolor='wheat', alpha=0.7))
                
                ax1.set_xlabel('真实值', fontsize=11)
                ax1.set_ylabel('预测值', fontsize=11)
                ax1.set_title(f'{display_name} - 预测结果', 
                            fontsize=12, fontweight='bold')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                ax1.set_aspect('equal', adjustable='box')
                
                # 2. 残差图
                ax2 = fig.add_subplot(gs[task_idx, 1])
                ax2.scatter(predictions, residuals, alpha=0.6, s=30,
                           edgecolors='black', linewidth=0.5)
                ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
                
                # 添加±2σ区域
                mean_residual = np.mean(residuals)
                std_residual = np.std(residuals)
                ax2.axhline(y=mean_residual, color='g', linestyle=':', 
                           linewidth=1.5, label=f'均值={mean_residual:.4f}')
                ax2.fill_between([predictions.min(), predictions.max()],
                                mean_residual - 2*std_residual,
                                mean_residual + 2*std_residual,
                                alpha=0.2, color='gray', label='±2σ')
                
                ax2.set_xlabel('预测值', fontsize=11)
                ax2.set_ylabel('残差 (真实 - 预测)', fontsize=11)
                ax2.set_title(f'{display_name} - 残差分析',
                            fontsize=12, fontweight='bold')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                # 3. 误差分布
                ax3 = fig.add_subplot(gs[task_idx, 2])
                ax3.hist(residuals, bins=30, alpha=0.7, edgecolor='black',
                        color='skyblue')
                ax3.axvline(x=0, color='r', linestyle='--', linewidth=2,
                           label='零残差')
                ax3.axvline(x=mean_residual, color='g', linestyle=':',
                           linewidth=2, label=f'均值={mean_residual:.4f}')
                
                ax3.set_xlabel('残差值', fontsize=11)
                ax3.set_ylabel('频数', fontsize=11)
                ax3.set_title(f'{display_name} - 残差分布',
                            fontsize=12, fontweight='bold')
                ax3.legend()
                ax3.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plt.savefig(save_dir / f'{fold_name}_analysis.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"  ✓ 各Fold综合分析 ({len(full_results)}个fold)")


def main():
    """主函数"""
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='多任务土壤成分预测训练')
    parser.add_argument('--tasks', nargs='+', 
                       choices=['N', 'P', 'K', 'OM'],
                       default=['N', 'P', 'K', 'OM'],
                       help='要预测的任务列表 (默认: N P K OM)')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=150, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout率')
    parser.add_argument('--patience', type=int, default=25, help='早停patience')
    parser.add_argument('--n_splits', type=int, default=5, help='K-Fold折数')
    parser.add_argument('--random_seed', type=int, default=42, help='随机种子')
    parser.add_argument('--clip_grad', type=float, default=1.0, help='梯度裁剪阈值 (0=不裁剪)')
    parser.add_argument('--no_auto_weights', action='store_true', help='禁用自动任务权重平衡')
    parser.add_argument('--use_cosine_scheduler', action='store_true', help='使用余弦学习率调度')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("多任务土壤成分预测训练 (优化版)")
    print("=" * 80)
    print(f"✓ 预测任务: {', '.join(args.tasks)}")
    print(f"✓ 任务数量: {len(args.tasks)}")
    print(f"✓ 优化特性:")
    print(f"  • 梯度裁剪: {'启用 (阈值={})'.format(args.clip_grad) if args.clip_grad > 0 else '禁用'}")
    print(f"  • 任务权重平衡: {'禁用' if args.no_auto_weights else '自动平衡'}")
    print(f"  • 学习率调度: {'余弦退火' if args.use_cosine_scheduler else 'ReduceLROnPlateau'}")
    print(f"  • 混合精度训练: 启用")
    
    # 配置
    config = {
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'dropout_rate': args.dropout,
        'patience': args.patience,
        'use_amp': True,
        'clip_grad': args.clip_grad,
        'auto_task_weights': not args.no_auto_weights,
        'use_cosine_scheduler': args.use_cosine_scheduler
    }
    
    # 根据选择的任务创建任务配置
    all_task_configs = {
        'N': {'file_prefix': 'nitrogen', 'display_name': '氮含量'},
        'P': {'file_prefix': 'phosphorus', 'display_name': '磷含量'},
        'K': {'file_prefix': 'k_values', 'display_name': 'K值'},
        'OM': {'file_prefix': 'organic_matter', 'display_name': '有机质'}
    }
    
    # 只保留选中的任务
    selected_task_configs = {task: all_task_configs[task] for task in args.tasks}
    
    # 创建训练器
    trainer = MultiTaskTrainer(
        data_dir='data/processed',
        output_dir='results/multitask',
        task_configs=selected_task_configs,
        n_splits=args.n_splits,
        random_state=args.random_seed
    )
    
    # 加载数据
    train_nir, train_raman, train_labels, test_nir, test_raman, test_labels = trainer.load_data()
    
    # 交叉验证
    kfold = KFold(n_splits=trainer.n_splits, shuffle=True, random_state=trainer.random_state)
    
    all_results = {}
    all_full_results = {}  # 保存完整结果（包含predictions和targets）
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_nir)):
        # 划分数据
        fold_train_nir = train_nir[train_idx]
        fold_train_raman = train_raman[train_idx]
        fold_train_labels = {task: labels[train_idx] for task, labels in train_labels.items()}
        
        fold_val_nir = train_nir[val_idx]
        fold_val_raman = train_raman[val_idx]
        fold_val_labels = {task: labels[val_idx] for task, labels in train_labels.items()}
        
        # 训练
        model, best_metrics, history = trainer.train_fold(
            fold, fold_train_nir, fold_train_raman, fold_train_labels,
            fold_val_nir, fold_val_raman, fold_val_labels, config
        )
        
        # 保存简化结果（用于JSON）
        all_results[f'Fold_{fold + 1}'] = {
            task: {k: v for k, v in metrics.items() 
                   if k not in ['predictions', 'targets']}
            for task, metrics in best_metrics.items()
        }
        
        # 保存完整结果（用于可视化）
        all_full_results[f'Fold_{fold + 1}'] = best_metrics
        
        print(f"\nFold {fold + 1} 最佳验证结果:")
        for task in trainer.task_names:
            display_name = trainer.task_configs[task]['display_name']
            metrics = best_metrics[task]
            print(f"  {display_name}: R²={metrics['r2']:.4f}, "
                  f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}")
    
    # 保存和可视化结果
    save_dir = trainer.save_results(all_results, config)
    trainer.visualize_results(all_results, save_dir, full_results=all_full_results)
    
    # 在测试集上进行最终评估和预测
    print("\n" + "=" * 80)
    print("测试集最终评估")
    print("=" * 80)
    test_predictions = trainer.evaluate_on_test_set(
        train_nir, train_raman, train_labels,
        test_nir, test_raman, test_labels,
        config, save_dir
    )
    
    # 打印总结
    print("\n" + "=" * 80)
    print("训练完成 - 结果摘要")
    print("=" * 80)
    
    for task in trainer.task_names:
        display_name = trainer.task_configs[task]['display_name']
        r2_values = [all_results[f'Fold_{i+1}'][task]['r2'] 
                    for i in range(trainer.n_splits)]
        avg_r2 = np.mean(r2_values)
        std_r2 = np.std(r2_values)
        
        print(f"{display_name}: R² = {avg_r2:.4f} ± {std_r2:.4f}")
    
    # 保存终端输出报告到结果目录
    terminal_report_lines = []
    terminal_report_lines.append("=" * 80)
    terminal_report_lines.append("训练完成 - 结果摘要")
    terminal_report_lines.append("=" * 80)
    terminal_report_lines.append("")
    
    for task in trainer.task_names:
        display_name = trainer.task_configs[task]['display_name']
        r2_values = [all_results[f'Fold_{i+1}'][task]['r2'] 
                    for i in range(trainer.n_splits)]
        avg_r2 = np.mean(r2_values)
        std_r2 = np.std(r2_values)
        
        terminal_report_lines.append(f"{display_name}: R² = {avg_r2:.4f} ± {std_r2:.4f}")
    
    terminal_report_lines.append("")
    terminal_report_lines.append(f"结果已保存到: {save_dir}")
    terminal_report_lines.append(f"  - cross_validation_results.json")
    terminal_report_lines.append(f"  - test_predictions.csv")
    terminal_report_lines.append(f"  - test_metrics.json")
    terminal_report_lines.append(f"  - visualizations/ (多张可视化图表)")
    
    terminal_report = '\n'.join(terminal_report_lines)
    
    # 保存到文件
    with open(save_dir / 'TERMINAL_OUTPUT.txt', 'w', encoding='utf-8') as f:
        f.write(terminal_report)
    
    print(f"\n✓ 终端输出报告已保存: {save_dir / 'TERMINAL_OUTPUT.txt'}")


if __name__ == '__main__':
    main()

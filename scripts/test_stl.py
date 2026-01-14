#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单任务学习快速测试脚本

验证 P/K 是否可以单独学习（排除多任务负迁移）

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.am_mtl_model import STL_Net
from src.mtl_data_loader import MTLDataLoader, TASK_NAMES


def run_stl_experiment(task_name: str = 'P', epochs: int = 100):
    """运行单任务实验"""
    print(f"\n{'='*80}")
    print(f"单任务学习实验: {task_name}")
    print(f"{'='*80}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载数据
    data_loader = MTLDataLoader(
        origin_dir='data/origin',
        test_ratio=0.2,
        random_state=42
    )
    
    raw_data = data_loader.load_raw_data()
    train_data, test_data = data_loader.split_train_test()
    
    # 获取波数轴用于ROI裁剪
    raman_wavenumbers = raw_data.get('raman_wavenumbers')
    
    # 预处理（传入波数轴以进行ROI裁剪）
    train_nir, train_raman = data_loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=True
    )
    test_nir, test_raman = data_loader.preprocess_spectra(
        test_data['nir'], test_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=False
    )
    
    # 获取任务索引
    task_idx = TASK_NAMES.index(task_name)
    
    # 提取该任务的标签
    train_labels = train_data['labels'][:, task_idx]
    test_labels = test_data['labels'][:, task_idx]
    
    print(f"\n训练集: {len(train_labels)} 样本")
    print(f"测试集: {len(test_labels)} 样本")
    print(f"标签范围: [{train_labels.min():.2f}, {train_labels.max():.2f}]")
    print(f"标签均值: {train_labels.mean():.2f}, 标准差: {train_labels.std():.2f}")
    
    # 标签标准化
    label_mean = train_labels.mean()
    label_std = train_labels.std()
    train_labels_scaled = (train_labels - label_mean) / label_std
    test_labels_scaled = (test_labels - label_mean) / label_std
    
    # 划分验证集
    train_nir_split, val_nir_split, train_raman_split, val_raman_split, \
        train_y, val_y = train_test_split(
            train_nir, train_raman, train_labels_scaled,
            test_size=0.2, random_state=42
        )
    
    # 创建数据加载器
    def create_loader(nir, raman, labels, batch_size=32, shuffle=True):
        nir_t = torch.FloatTensor(nir).unsqueeze(1)
        raman_t = torch.FloatTensor(raman).unsqueeze(1)
        labels_t = torch.FloatTensor(labels).unsqueeze(1)
        dataset = TensorDataset(nir_t, raman_t, labels_t)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    train_loader = create_loader(train_nir_split, train_raman_split, train_y)
    val_loader = create_loader(val_nir_split, val_raman_split, val_y, shuffle=False)
    
    # 创建模型
    model = STL_Net(
        nir_length=train_nir.shape[1],
        raman_length=train_raman.shape[1],
        task_name=task_name,
        encoder_dim=256,
        fusion_dim=256,
        use_attention=True
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数: {total_params:,}")
    
    # 优化器和损失
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    criterion = nn.SmoothL1Loss()
    
    # 训练
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0
        for nir, raman, labels in train_loader:
            nir, raman, labels = nir.to(device), raman.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(nir, raman)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item() * nir.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        # 验证
        model.eval()
        val_loss = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for nir, raman, labels in val_loader:
                nir, raman, labels = nir.to(device), raman.to(device), labels.to(device)
                outputs = model(nir, raman)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * nir.size(0)
                
                val_preds.append(outputs.cpu().numpy())
                val_targets.append(labels.cpu().numpy())
        
        val_loss /= len(val_loader.dataset)
        
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        
        # 反标准化计算R²
        val_preds_orig = val_preds * label_std + label_mean
        val_targets_orig = val_targets * label_std + label_mean
        val_r2 = r2_score(val_targets_orig, val_preds_orig)
        
        # 计算预测std比值
        pred_std = val_preds_orig.std()
        true_std = val_targets_orig.std()
        std_ratio = pred_std / true_std if true_std > 0 else 0
        
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_loss:.4f} | "
                  f"Val: {val_loss:.4f} | R²: {val_r2:.4f} | std_ratio: {std_ratio:.3f}")
    
    # 加载最佳模型测试
    model.load_state_dict(best_model_state)
    model.eval()
    
    # 测试集评估
    test_nir_t = torch.FloatTensor(test_nir).unsqueeze(1).to(device)
    test_raman_t = torch.FloatTensor(test_raman).unsqueeze(1).to(device)
    
    with torch.no_grad():
        test_preds = model(test_nir_t, test_raman_t).cpu().numpy()
    
    # 反标准化
    test_preds_orig = test_preds * label_std + label_mean
    
    # 计算指标
    test_r2 = r2_score(test_labels, test_preds_orig)
    test_rmse = np.sqrt(mean_squared_error(test_labels, test_preds_orig))
    test_mae = mean_absolute_error(test_labels, test_preds_orig)
    
    pred_std = test_preds_orig.std()
    true_std = test_labels.std()
    std_ratio = pred_std / true_std
    
    print(f"\n{'='*60}")
    print(f"测试集结果 ({task_name})")
    print(f"{'='*60}")
    print(f"R²:        {test_r2:.4f}")
    print(f"RMSE:      {test_rmse:.4f}")
    print(f"MAE:       {test_mae:.4f}")
    print(f"pred_std:  {pred_std:.4f}")
    print(f"true_std:  {true_std:.4f}")
    print(f"std_ratio: {std_ratio:.4f}")
    
    return {
        'task': task_name,
        'r2': test_r2,
        'rmse': test_rmse,
        'mae': test_mae,
        'std_ratio': std_ratio
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='P', 
                        choices=['N', 'P', 'K', 'pH', 'OM'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--all', action='store_true', help='测试所有任务')
    
    args = parser.parse_args()
    
    if args.all:
        results = []
        for task in ['N', 'P', 'K', 'pH', 'OM']:
            result = run_stl_experiment(task, args.epochs)
            results.append(result)
        
        print(f"\n{'='*80}")
        print("单任务学习汇总")
        print(f"{'='*80}")
        print(f"{'Task':<8} {'R²':<10} {'RMSE':<10} {'MAE':<10} {'std_ratio':<10}")
        print("-" * 50)
        for r in results:
            print(f"{r['task']:<8} {r['r2']:<10.4f} {r['rmse']:<10.4f} "
                  f"{r['mae']:<10.4f} {r['std_ratio']:<10.4f}")
    else:
        run_stl_experiment(args.task, args.epochs)

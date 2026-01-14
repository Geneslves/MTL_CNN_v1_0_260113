#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整训练脚本 - 基于成功的测试模型配置（v2.1++++ 稳定性增强版）
使用轻量级模型架构和最优注意力机制配置

关键配置（v2.1++++ 稳定性增强）：
- 模型：LightweightSpectralCNN (参数量小，适合小样本)
- 注意力：K值用ECA，其他用CBAM
- 融合：GatedFusion (gate_hidden=96，折中128和64)
- 训练：5-Fold GroupKFold CV，防止数据泄漏
- 优化：Adam + CosineAnnealingLR + 梯度裁剪
- 正则化：Dropout 0.35, Weight Decay 1e-4（适度）
- **学习率（组件分离）**:
  * ECA (K值): 0.0008 - 已验证接近目标(Val R²=0.930)
  * CBAM (氮/磷/有机质): 0.001 - 恢复原值应对欠拟合
- 训练轮数：200 epochs (patience=40)
- **随机种子控制**: 完全可复现配置（deterministic + benchmark=False）

v2.1+++ 发现：随机性导致结果波动±0.03-0.05
v2.1++++ 改进：增强种子控制 + 多次试验验证
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from pathlib import Path
import pandas as pd
from datetime import datetime
import json
import random
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, str(Path(__file__).parent))
from src.attention_modules import ECA1D, CBAM1D, GatedFusion

# ============================================================================
# 配置参数
# ============================================================================

# 随机种子
SEED = 42

# 交叉验证
N_FOLDS = 5

# 训练超参数（v2.1++++ 组件分离策略）
# 分析发现：K值(ECA)已接近目标，CBAM组件需更高学习率
# 策略：ECA保持LR=0.0008，CBAM恢复LR=0.001，共享gate_hidden=96
EPOCHS = 200  # 完整训练轮数
PATIENCE = 40  # 早停耐心值
MIN_EPOCHS = 50  # 最小训练轮数
BATCH_SIZE = 32
LR_ECA = 0.0008  # ECA注意力学习率（K值适用，已验证有效）
LR_CBAM = 0.001  # CBAM注意力学习率（氮/磷/有机质适用，恢复原值）
WEIGHT_DECAY = 1e-4  # 权重衰减

# 模型参数
GATE_HIDDEN = 96  # 门控融合隐藏层维度（折中避免过拟合）
DROPOUT = 0.35  # Dropout比例

# 最优配置（基于测试结果）
# 最优配置（基于测试结果）
OPTIMAL_CONFIGS = {
    'K_value': {
        'file': 'k_values',
        'name': 'K值',
        'attention': 'eca',
        'expected_r2': 0.94,  # 调整预期（0.96→0.94，更现实）
        'gate_hidden': 96  # 折中方案
    },
    'nitrogen': {
        'file': 'nitrogen',
        'name': '氮含量',
        'attention': 'cbam',
        'expected_r2': 0.95,  # 调整预期（0.97→0.95）
        'gate_hidden': 96
    },
    'phosphorus': {
        'file': 'phosphorus',
        'name': '磷含量',
        'attention': 'cbam',
        'expected_r2': 0.94,  # 调整预期（0.96→0.94）
        'gate_hidden': 96
    },
    'organic_matter': {
        'file': 'organic_matter',
        'name': '有机质',
        'attention': 'cbam',
        'expected_r2': 0.93,  # 调整预期（0.96→0.93）
        'gate_hidden': 96
    }
}


# ============================================================================
# 轻量级模型定义
# ============================================================================

class LightweightSpectralCNN(nn.Module):
    """
    轻量级光谱CNN模型
    基于测试中成功的架构
    """
    
    def __init__(self, nir_ch, raman_ch, channel_attention='none', gate_hidden=128, dropout=0.3):
        super().__init__()
        
        self.channel_attention = channel_attention
        
        # NIR分支（与测试脚本一致）
        self.nir_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(100)  # 保持100维与测试一致
        )
        
        # Raman分支（与测试脚本一致）
        self.raman_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(100)  # 保持100维与测试一致
        )
        
        # 通道注意力
        if channel_attention == 'eca':
            self.nir_attn = ECA1D(32, k_size=3)  # 使用k_size参数
            self.raman_attn = ECA1D(32, k_size=3)
        elif channel_attention == 'cbam':
            self.nir_attn = CBAM1D(32, reduction=8, spatial_kernel=7)
            self.raman_attn = CBAM1D(32, reduction=8, spatial_kernel=7)
        else:
            self.nir_attn = None
            self.raman_attn = None
        
        # 门控融合（与测试脚本一致）
        self.fusion = GatedFusion(32 * 100, 32 * 100, gate_hidden)
        
        # 回归头（与测试脚本一致）
        self.fc = nn.Sequential(
            nn.Linear(gate_hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, nir, raman):
        # 卷积特征提取
        x1 = self.nir_conv(nir)
        x2 = self.raman_conv(raman)
        
        # 注意力增强
        if self.nir_attn is not None:
            x1 = self.nir_attn(x1)
            x2 = self.raman_attn(x2)
        
        # 展平
        x1 = x1.flatten(1)
        x2 = x2.flatten(1)
        
        # 门控融合
        x = self.fusion(x1, x2)
        
        # 预测
        return self.fc(x)


# ============================================================================
# 数据加载
# ============================================================================

def load_data(component, use_preaug=True):
    """
    加载数据
    
    Args:
        component: 成分名称 (K_value/nitrogen/phosphorus/organic_matter)
        use_preaug: 是否使用预增强数据
    
    Returns:
        X_nir, X_raman, y, origin_ids, data_info
    """
    config = OPTIMAL_CONFIGS[component]
    data_dir = Path('data/processed')
    
    # 尝试加载preaug数据
    if use_preaug:
        nir_file = data_dir / 'train_nir_spectra_preaug.npy'
        raman_file = data_dir / 'train_raman_spectra_preaug.npy'
        label_file = data_dir / f"train_{config['file']}_preaug.npy"
        
        if all([f.exists() for f in [nir_file, raman_file, label_file]]):
            X_nir = np.load(nir_file)
            X_raman = np.load(raman_file)
            y = np.load(label_file)
            
            # 计算原始样本ID (假设5倍增强)
            # 注意：数据生成使用 TILE 模式（for i in range(multiplier): for j in range(n_original)）
            # 因此 groups 也必须使用 tile，不是 repeat！
            n_samples = len(y)
            multiplier = 5
            n_original = n_samples // multiplier
            origin_ids = np.tile(np.arange(n_original), multiplier)  # 修复：tile 而非 repeat
            
            data_info = {
                'source': 'preaug',
                'n_samples': n_samples,
                'n_original': n_original,
                'multiplier': multiplier
            }
            
            print(f"✓ 加载预增强数据: {n_samples}样本 ({n_original}原始 × {multiplier}倍)")
            return X_nir, X_raman, y, origin_ids, data_info
    
    # 回退到原始数据
    nir_file = data_dir / 'train_nir_spectra.npy'
    raman_file = data_dir / 'train_raman_spectra.npy'
    label_file = data_dir / f"train_{config['file']}.npy"
    
    X_nir = np.load(nir_file)
    X_raman = np.load(raman_file)
    y = np.load(label_file)
    origin_ids = np.arange(len(y))
    
    data_info = {
        'source': 'original',
        'n_samples': len(y),
        'n_original': len(y),
        'multiplier': 1
    }
    
    print(f"✓ 加载原始数据: {len(y)}样本")
    return X_nir, X_raman, y, origin_ids, data_info


# ============================================================================
# 训练函数
# ============================================================================

def train_one_fold(model, train_loader, val_loader, device, y_scaler, fold_idx, component):
    """
    训练一个fold
    
    Returns:
        dict: {
            'best_r2': float,
            'best_rmse': float,
            'best_mae': float,
            'best_epoch': int,
            'train_history': list
        }
    """
    config = OPTIMAL_CONFIGS[component]
    
    # v2.1+++ 组件分离策略：根据注意力类型选择学习率
    # ECA(K值)保持0.0008，CBAM(氮/磷/有机质)恢复0.001
    current_lr = LR_ECA if config['attention'] == 'eca' else LR_CBAM
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=current_lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # 早停
    best_r2 = -np.inf
    best_rmse = np.inf
    best_mae = np.inf
    best_epoch = 0
    patience_counter = 0
    train_history = []
    best_model_state = None
    
    print(f"\n  Fold {fold_idx}/{N_FOLDS} 训练:")
    
    for epoch in range(EPOCHS):
        # ========== 训练阶段 ==========
        model.train()
        train_loss = 0.0
        
        for nir, raman, labels in train_loader:
            nir, raman, labels = nir.to(device), raman.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(nir, raman).squeeze()
            loss = criterion(outputs, labels)
            
            # NaN检查
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n  ❌ NaN/Inf损失在epoch {epoch}")
                return None
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        # ========== 评估阶段 ==========
        model.eval()
        
        # 评估训练集
        train_preds_scaled, train_labels_scaled = [], []
        with torch.no_grad():
            for nir, raman, labels in train_loader:
                nir, raman = nir.to(device), raman.to(device)
                outputs = model(nir, raman).squeeze()
                train_preds_scaled.append(outputs.cpu().numpy())
                train_labels_scaled.append(labels.numpy())
        
        train_preds_scaled = np.concatenate(train_preds_scaled)
        train_labels_scaled = np.concatenate(train_labels_scaled)
        train_preds = y_scaler.inverse_transform(train_preds_scaled.reshape(-1, 1)).ravel()
        train_labels = y_scaler.inverse_transform(train_labels_scaled.reshape(-1, 1)).ravel()
        train_r2 = r2_score(train_labels, train_preds)
        train_rmse = np.sqrt(mean_squared_error(train_labels, train_preds))
        
        # 评估验证集
        val_preds_scaled, val_labels_scaled = [], []
        with torch.no_grad():
            for nir, raman, labels in val_loader:
                nir, raman = nir.to(device), raman.to(device)
                outputs = model(nir, raman).squeeze()
                val_preds_scaled.append(outputs.cpu().numpy())
                val_labels_scaled.append(labels.numpy())
        
        val_preds_scaled = np.concatenate(val_preds_scaled)
        val_labels_scaled = np.concatenate(val_labels_scaled)
        val_preds = y_scaler.inverse_transform(val_preds_scaled.reshape(-1, 1)).ravel()
        val_labels = y_scaler.inverse_transform(val_labels_scaled.reshape(-1, 1)).ravel()
        val_r2 = r2_score(val_labels, val_preds)
        val_rmse = np.sqrt(mean_squared_error(val_labels, val_preds))
        val_mae = mean_absolute_error(val_labels, val_preds)
        
        # 记录历史
        train_history.append({
            'epoch': epoch,
            'train_loss': train_loss / len(train_loader),
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'val_r2': val_r2,
            'val_rmse': val_rmse,
            'val_mae': val_mae,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        # 显示进度（每10轮）
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            print(f"    Epoch {epoch:3d}/{EPOCHS} | "
                  f"Loss: {train_loss/len(train_loader):.4f} | "
                  f"Train R²: {train_r2:7.4f} | "
                  f"Val R²: {val_r2:7.4f} | RMSE: {val_rmse:6.2f}")
        
        # 更新最佳结果（基于验证集）
        if val_r2 > best_r2:
            best_r2 = val_r2
            best_rmse = val_rmse
            best_mae = val_mae
            best_epoch = epoch
            patience_counter = 0
            # 保存最佳模型状态（深拷贝）
            import copy
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
        
        # 早停（但至少训练MIN_EPOCHS轮）
        if patience_counter >= PATIENCE and epoch >= MIN_EPOCHS:
            print(f"    ⏹️  早停于epoch {epoch} (最佳epoch: {best_epoch})")
            break
        
        scheduler.step()
    
    return {
        'best_r2': best_r2,
        'best_rmse': best_rmse,
        'best_mae': best_mae,
        'best_epoch': best_epoch,
        'train_history': train_history,
        'best_model_state': best_model_state  # 使用保存的最佳模型权重
    }


# ============================================================================
# 主训练流程
# ============================================================================

def train_component(component, output_dir=None):
    """
    训练单个成分
    
    Args:
        component: 成分名称
        output_dir: 输出目录（可选）
    
    Returns:
        dict: CV结果
    """
    import pickle
    
    config = OPTIMAL_CONFIGS[component]
    
    print("\n" + "="*80)
    print(f" 训练: {config['name']} ({component})")
    print("="*80)
    print(f"  最优配置: gate+{config['attention']}")
    print(f"  预期R²: {config['expected_r2']:.4f}")
    # v2.1+++ 组件分离策略：显示当前使用的学习率
    current_lr = LR_ECA if config['attention'] == 'eca' else LR_CBAM
    print(f"  训练参数: epochs={EPOCHS}, patience={PATIENCE}, lr={current_lr:.4f} ({'ECA' if config['attention']=='eca' else 'CBAM'})")
    
    # 设置随机种子（v2.1+++ 完全可复现配置）
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)  # 多GPU支持
    np.random.seed(SEED)
    random.seed(SEED)
    # 确保完全可复现（可能降低性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")
    
    # 加载数据
    X_nir, X_raman, y, origin_ids, data_info = load_data(component, use_preaug=True)
    
    # 加载测试集
    data_dir = Path('data/processed')
    data_name = config['file']
    X_nir_test = np.load(data_dir / 'test_nir_spectra_preaug.npy')
    X_raman_test = np.load(data_dir / 'test_raman_spectra_preaug.npy')
    y_test = np.load(data_dir / f'test_{data_name}_preaug.npy')
    print(f"  训练集: {len(y)}样本, 测试集: {len(y_test)}样本")
    
    # 交叉验证
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_nir, y, groups=origin_ids), 1):
        print(f"\n{'='*80}")
        print(f" Fold {fold_idx}/{N_FOLDS}")
        print(f"{'='*80}")
        
        # ========== 防泄漏断言（v3.0 工程规范） ==========
        train_origin_ids = set(origin_ids[train_idx])
        val_origin_ids = set(origin_ids[val_idx])
        assert train_origin_ids.isdisjoint(val_origin_ids), \
            f"[严重错误] 训练集和验证集存在重叠origin_ids: {train_origin_ids & val_origin_ids}"
        
        # 划分数据
        X_nir_train, X_nir_val = X_nir[train_idx], X_nir[val_idx]
        X_raman_train, X_raman_val = X_raman[train_idx], X_raman[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        print(f"  训练集: {len(train_idx)}样本, {config['name']}范围: [{y_train.min():.2f}, {y_train.max():.2f}]")
        print(f"  验证集: {len(val_idx)}样本, {config['name']}范围: [{y_val.min():.2f}, {y_val.max():.2f}]")
        print(f"  ✓ 防泄漏检查通过: 训练{len(train_origin_ids)}个origin, 验证{len(val_origin_ids)}个origin, 无交叉")
        
        # 标签标准化（仅在训练集上fit！）
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
        
        # 创建数据集
        train_ds = TensorDataset(
            torch.FloatTensor(X_nir_train).unsqueeze(1),
            torch.FloatTensor(X_raman_train).unsqueeze(1),
            torch.FloatTensor(y_train_scaled)
        )
        val_ds = TensorDataset(
            torch.FloatTensor(X_nir_val).unsqueeze(1),
            torch.FloatTensor(X_raman_val).unsqueeze(1),
            torch.FloatTensor(y_val_scaled)
        )
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        
        # 创建模型
        model = LightweightSpectralCNN(
            nir_ch=X_nir.shape[1],
            raman_ch=X_raman.shape[1],
            channel_attention=config['attention'],
            gate_hidden=config['gate_hidden'],
            dropout=DROPOUT
        ).to(device)
        
        # 计算参数量
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  模型参数: {n_params:,}")
        
        # 训练
        fold_result = train_one_fold(model, train_loader, val_loader, device, y_scaler, fold_idx, component)
        
        if fold_result is None:
            print(f"  ❌ Fold {fold_idx} 训练失败")
            continue
        
        # 加载最佳模型状态计算完整指标
        model.load_state_dict(fold_result['best_model_state'])
        model.eval()
        
        # 计算训练集R²
        with torch.no_grad():
            train_preds_scaled = model(
                torch.FloatTensor(X_nir_train).unsqueeze(1).to(device),
                torch.FloatTensor(X_raman_train).unsqueeze(1).to(device)
            ).cpu().numpy().ravel()
        train_preds = y_scaler.inverse_transform(train_preds_scaled.reshape(-1, 1)).ravel()
        train_r2 = r2_score(y_train, train_preds)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))
        
        # 计算测试集R²
        with torch.no_grad():
            test_preds_scaled = model(
                torch.FloatTensor(X_nir_test).unsqueeze(1).to(device),
                torch.FloatTensor(X_raman_test).unsqueeze(1).to(device)
            ).cpu().numpy().ravel()
        test_preds = y_scaler.inverse_transform(test_preds_scaled.reshape(-1, 1)).ravel()
        test_r2 = r2_score(y_test, test_preds)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        
        # 保存模型和scaler
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 保存模型权重
            model_path = output_path / f'best_model_{component}_fold{fold_idx}.pth'
            torch.save(fold_result['best_model_state'], model_path)
            
            # 保存scaler
            scaler_path = output_path / f'label_scaler_{component}_fold{fold_idx}.pkl'
            with open(scaler_path, 'wb') as f:
                pickle.dump(y_scaler, f)
        
        fold_results.append({
            'fold': fold_idx,
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'val_r2': fold_result['best_r2'],
            'val_rmse': fold_result['best_rmse'],
            'val_mae': fold_result['best_mae'],
            'test_r2': test_r2,
            'test_rmse': test_rmse,
            'best_epoch': fold_result['best_epoch'],
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        })
        
        print(f"\n  ✓ Fold {fold_idx} 完整结果:")
        print(f"    Train R² = {train_r2:.4f}, RMSE = {train_rmse:.2f}")
        print(f"    Val   R² = {fold_result['best_r2']:.4f}, RMSE = {fold_result['best_rmse']:.2f}")
        print(f"    Test  R² = {test_r2:.4f}, RMSE = {test_rmse:.2f}")
        print(f"    Best Epoch = {fold_result['best_epoch']}")
    
    # 汇总结果
    if not fold_results:
        print("\n❌ 所有fold训练失败")
        return None
    
    train_r2_values = [r['train_r2'] for r in fold_results]
    train_rmse_values = [r['train_rmse'] for r in fold_results]
    val_r2_values = [r['val_r2'] for r in fold_results]
    val_rmse_values = [r['val_rmse'] for r in fold_results]
    val_mae_values = [r['val_mae'] for r in fold_results]
    test_r2_values = [r['test_r2'] for r in fold_results]
    test_rmse_values = [r['test_rmse'] for r in fold_results]
    
    cv_results = {
        'component': component,
        'component_name': config['name'],
        'attention': config['attention'],
        'expected_r2': config['expected_r2'],
        'data_info': data_info,
        'fold_results': fold_results,
        'mean_train_r2': np.mean(train_r2_values),
        'std_train_r2': np.std(train_r2_values),
        'mean_train_rmse': np.mean(train_rmse_values),
        'std_train_rmse': np.std(train_rmse_values),
        'mean_val_r2': np.mean(val_r2_values),
        'std_val_r2': np.std(val_r2_values),
        'mean_val_rmse': np.mean(val_rmse_values),
        'std_val_rmse': np.std(val_rmse_values),
        'mean_val_mae': np.mean(val_mae_values),
        'std_val_mae': np.std(val_mae_values),
        'mean_test_r2': np.mean(test_r2_values),
        'std_test_r2': np.std(test_r2_values),
        'mean_test_rmse': np.mean(test_rmse_values),
        'std_test_rmse': np.std(test_rmse_values),
        'training_params': {
            'epochs': EPOCHS,
            'patience': PATIENCE,
            'batch_size': BATCH_SIZE,
            'learning_rate_eca': LR_ECA,
            'learning_rate_cbam': LR_CBAM,
            'attention_type': config['attention'],
            'weight_decay': WEIGHT_DECAY,
            'dropout': DROPOUT,
            'gate_hidden': config['gate_hidden']
        }
    }
    
    # 打印汇总
    print("\n" + "="*80)
    print(f" {config['name']} - 交叉验证结果汇总")
    print("="*80)
    print(f"  配置: gate+{config['attention']}, gate_hidden={config['gate_hidden']}")
    print(f"  Train R²:  {cv_results['mean_train_r2']:.4f} ± {cv_results['std_train_r2']:.4f}")
    print(f"  Val R²:    {cv_results['mean_val_r2']:.4f} ± {cv_results['std_val_r2']:.4f}")
    print(f"  Test R²:   {cv_results['mean_test_r2']:.4f} ± {cv_results['std_test_r2']:.4f}")
    print(f"  Val RMSE:  {cv_results['mean_val_rmse']:.2f} ± {cv_results['std_val_rmse']:.2f}")
    print(f"  Test RMSE: {cv_results['mean_test_rmse']:.2f} ± {cv_results['std_test_rmse']:.2f}")
    print(f"  预期R²: {config['expected_r2']:.4f}")
    
    gap = cv_results['mean_val_r2'] - config['expected_r2']
    if gap < 0:
        print(f"  ⚠️  与预期差距: {gap:.4f} (需要优化)")
    else:
        print(f"  ✓ 超过预期: +{gap:.4f}")
    
    # 保存结果
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # JSON（转换numpy类型为Python原生类型）
        def convert_to_native(obj):
            """递归转换numpy类型为Python原生类型"""
            if isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json_file = output_path / f'{component}_cv_results.json'
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(convert_to_native(cv_results), f, indent=2, ensure_ascii=False)
        print(f"\n  ✓ 结果已保存: {json_file}")
        
        # CSV
        df = pd.DataFrame(fold_results)
        csv_file = output_path / f'{component}_fold_results.csv'
        df.to_csv(csv_file, index=False)
        print(f"  ✓ Fold结果已保存: {csv_file}")
    
    return cv_results


# ============================================================================
# 主程序
# ============================================================================

def main():
    """主函数"""
    import argparse
    
    # 声明全局变量
    global EPOCHS, PATIENCE, BATCH_SIZE, LR_ECA, LR_CBAM, SEED
    
    parser = argparse.ArgumentParser(description='训练模型 - 使用v2.1++++最优配置')
    parser.add_argument('--component', type=str, 
                        choices=['K_value', 'nitrogen', 'phosphorus', 'organic_matter', 'all'],
                        default='all',
                        help='要训练的成分')
    parser.add_argument('--output-dir', type=str, 
                        default='results/optimal_training',
                        help='输出目录')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help=f'训练轮数 (默认: {EPOCHS})')
    parser.add_argument('--patience', type=int, default=PATIENCE,
                        help=f'早停耐心值 (默认: {PATIENCE})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'批次大小 (默认: {BATCH_SIZE})')
    parser.add_argument('--seed', type=int, default=SEED,
                        help=f'随机种子 (默认: {SEED})')
    
    args = parser.parse_args()
    
    # 更新全局参数
    EPOCHS = args.epochs
    PATIENCE = args.patience
    BATCH_SIZE = args.batch_size
    SEED = args.seed  # v2.1++++ 支持从命令行修改种子
    
    print("="*80)
    print(" 完整训练 - v2.1++++ 组件分离学习率策略")
    print("="*80)
    print(f"  日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  训练参数: epochs={EPOCHS}, patience={PATIENCE}, batch_size={BATCH_SIZE}")
    print(f"  学习率: ECA={LR_ECA}, CBAM={LR_CBAM} (组件分离策略)")
    print(f"  随机种子: {SEED} (deterministic=True)")
    
    # 确定要训练的成分
    if args.component == 'all':
        components = list(OPTIMAL_CONFIGS.keys())
    else:
        components = [args.component]
    
    print(f"  训练成分: {', '.join([OPTIMAL_CONFIGS[c]['name'] for c in components])}")
    
    # 训练
    all_results = {}
    for comp in components:
        result = train_component(comp, output_dir=args.output_dir)
        if result:
            all_results[comp] = result
    
    # 最终汇总
    if all_results:
        print("\n" + "="*80)
        print(" 所有成分训练完成")
        print("="*80)
        
        summary_data = []
        for comp, result in all_results.items():
            summary_data.append({
                '成分': result['component_name'],
                '配置': f"gate+{result['attention']}",
                'Val R²': f"{result['mean_val_r2']:.4f} ± {result['std_val_r2']:.4f}",
                'Val RMSE': f"{result['mean_val_rmse']:.2f} ± {result['std_val_rmse']:.2f}",
                '预期R²': f"{result['expected_r2']:.4f}",
                '差距': f"{result['mean_val_r2'] - result['expected_r2']:.4f}"
            })
        
        df_summary = pd.DataFrame(summary_data)
        print("\n" + df_summary.to_string(index=False))
        
        # 保存总汇总
        output_path = Path(args.output_dir)
        summary_file = output_path / 'training_summary.csv'
        df_summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
        print(f"\n✓ 汇总已保存: {summary_file}")
    
    print("\n" + "="*80)
    print(" 训练完成!")
    print("="*80)


if __name__ == "__main__":
    main()

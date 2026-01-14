#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PLS基线实验 - 验证光谱是否包含各任务信息

使用偏最小二乘回归（PLS）作为传统方法基线：
- 如果PLS能预测 → 光谱有信息，CNN模型问题
- 如果PLS不能预测 → 光谱本身信息不足

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import numpy as np
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.mtl_data_loader import MTLDataLoader, TASK_NAMES

warnings.filterwarnings('ignore')


def evaluate_predictions(y_true, y_pred, task_name):
    """评估预测结果"""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    # 计算std_ratio
    pred_std = y_pred.std()
    true_std = y_true.std()
    std_ratio = pred_std / true_std if true_std > 0 else 0
    
    return {
        'task': task_name,
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'pred_std': pred_std,
        'true_std': true_std,
        'std_ratio': std_ratio
    }


def run_pls_baseline(n_components_range=range(2, 21, 2)):
    """运行PLS基线实验"""
    print("=" * 80)
    print("PLS基线实验 - 验证光谱信息量")
    print("=" * 80)
    
    # 加载数据
    data_loader = MTLDataLoader(
        origin_dir='data/origin',
        test_ratio=0.2,
        random_state=42
    )
    
    raw_data = data_loader.load_raw_data()
    train_data, test_data = data_loader.split_train_test()
    
    # 预处理
    raman_wavenumbers = raw_data.get('raman_wavenumbers')
    train_nir, train_raman = data_loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=True
    )
    test_nir, test_raman = data_loader.preprocess_spectra(
        test_data['nir'], test_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=False
    )
    
    # 合并NIR和Raman作为特征
    X_train = np.hstack([train_nir, train_raman])
    X_test = np.hstack([test_nir, test_raman])
    y_train = train_data['labels']
    y_test = test_data['labels']
    
    print(f"\n数据形状:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_train: {y_train.shape}")
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # 对每个任务运行PLS
    print(f"\n{'='*80}")
    print("PLS回归结果 (5-fold CV选择最优n_components)")
    print("=" * 80)
    
    for task_idx, task_name in enumerate(TASK_NAMES):
        y_task_train = y_train[:, task_idx]
        y_task_test = y_test[:, task_idx]
        
        # 标签标准化
        y_mean = y_task_train.mean()
        y_std = y_task_train.std()
        y_train_scaled = (y_task_train - y_mean) / y_std
        
        # 通过CV选择最优n_components
        best_r2 = -np.inf
        best_n = 2
        
        for n in n_components_range:
            pls = PLSRegression(n_components=n, max_iter=1000)
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            
            try:
                y_cv_pred = cross_val_predict(pls, X_train_scaled, y_train_scaled, cv=cv)
                cv_r2 = r2_score(y_train_scaled, y_cv_pred)
                
                if cv_r2 > best_r2:
                    best_r2 = cv_r2
                    best_n = n
            except:
                continue
        
        # 用最优参数训练最终模型
        pls = PLSRegression(n_components=best_n, max_iter=1000)
        pls.fit(X_train_scaled, y_train_scaled)
        
        # 测试集预测
        y_pred_scaled = pls.predict(X_test_scaled).ravel()
        y_pred = y_pred_scaled * y_std + y_mean
        
        # 评估
        metrics = evaluate_predictions(y_task_test, y_pred, task_name)
        metrics['best_n_components'] = best_n
        metrics['cv_r2'] = best_r2
        results[task_name] = metrics
        
        print(f"\n{task_name}:")
        print(f"  最优n_components: {best_n}")
        print(f"  CV R²: {best_r2:.4f}")
        print(f"  Test R²: {metrics['r2']:.4f}")
        print(f"  Test RMSE: {metrics['rmse']:.4f}")
        print(f"  std_ratio: {metrics['std_ratio']:.4f}")
    
    return results


def run_multiple_models():
    """运行多种传统模型对比"""
    print("\n" + "=" * 80)
    print("多模型对比实验")
    print("=" * 80)
    
    # 加载数据
    data_loader = MTLDataLoader(
        origin_dir='data/origin',
        test_ratio=0.2,
        random_state=42
    )
    
    raw_data = data_loader.load_raw_data()
    train_data, test_data = data_loader.split_train_test()
    
    raman_wavenumbers = raw_data.get('raman_wavenumbers')
    train_nir, train_raman = data_loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=True
    )
    test_nir, test_raman = data_loader.preprocess_spectra(
        test_data['nir'], test_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=False
    )
    
    # 合并特征
    X_train = np.hstack([train_nir, train_raman])
    X_test = np.hstack([test_nir, test_raman])
    y_train = train_data['labels']
    y_test = test_data['labels']
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 定义模型
    models = {
        'PLS-10': PLSRegression(n_components=10, max_iter=1000),
        'PLS-15': PLSRegression(n_components=15, max_iter=1000),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.01, max_iter=5000),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
        'RF': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'GBR': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    }
    
    all_results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"模型: {model_name}")
        print("=" * 60)
        
        model_results = {}
        
        for task_idx, task_name in enumerate(TASK_NAMES):
            y_task_train = y_train[:, task_idx]
            y_task_test = y_test[:, task_idx]
            
            # 标签标准化
            y_mean = y_task_train.mean()
            y_std = y_task_train.std()
            y_train_scaled = (y_task_train - y_mean) / y_std
            
            # 训练
            try:
                model_clone = clone_model(model)
                model_clone.fit(X_train_scaled, y_train_scaled)
                
                # 预测
                y_pred_scaled = model_clone.predict(X_test_scaled).ravel()
                y_pred = y_pred_scaled * y_std + y_mean
                
                # 评估
                metrics = evaluate_predictions(y_task_test, y_pred, task_name)
                model_results[task_name] = metrics
                
                print(f"  {task_name}: R²={metrics['r2']:.4f}, "
                      f"RMSE={metrics['rmse']:.4f}, std_ratio={metrics['std_ratio']:.4f}")
            except Exception as e:
                print(f"  {task_name}: 错误 - {e}")
                model_results[task_name] = {'r2': np.nan, 'rmse': np.nan, 'std_ratio': np.nan}
        
        all_results[model_name] = model_results
    
    return all_results


def clone_model(model):
    """克隆sklearn模型"""
    from sklearn.base import clone
    return clone(model)


def run_separate_modality_pls():
    """分别用NIR和Raman运行PLS，分析各模态贡献"""
    print("\n" + "=" * 80)
    print("模态分离PLS实验 - 分析NIR vs Raman贡献")
    print("=" * 80)
    
    # 加载数据
    data_loader = MTLDataLoader(
        origin_dir='data/origin',
        test_ratio=0.2,
        random_state=42
    )
    
    raw_data = data_loader.load_raw_data()
    train_data, test_data = data_loader.split_train_test()
    
    raman_wavenumbers = raw_data.get('raman_wavenumbers')
    train_nir, train_raman = data_loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=True
    )
    test_nir, test_raman = data_loader.preprocess_spectra(
        test_data['nir'], test_data['raman'],
        raman_wavenumbers=raman_wavenumbers, fit_mode=False
    )
    
    y_train = train_data['labels']
    y_test = test_data['labels']
    
    modalities = {
        'NIR-only': (train_nir, test_nir),
        'Raman-only': (train_raman, test_raman),
        'NIR+Raman': (np.hstack([train_nir, train_raman]), np.hstack([test_nir, test_raman]))
    }
    
    results = {}
    
    for modality_name, (X_train, X_test) in modalities.items():
        print(f"\n模态: {modality_name} (特征维度: {X_train.shape[1]})")
        print("-" * 50)
        
        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        modality_results = {}
        
        for task_idx, task_name in enumerate(TASK_NAMES):
            y_task_train = y_train[:, task_idx]
            y_task_test = y_test[:, task_idx]
            
            y_mean = y_task_train.mean()
            y_std = y_task_train.std()
            y_train_scaled = (y_task_train - y_mean) / y_std
            
            # PLS with optimal n_components
            best_r2 = -np.inf
            best_n = 5
            
            for n in [5, 10, 15, 20]:
                if n > min(X_train_scaled.shape):
                    continue
                try:
                    pls = PLSRegression(n_components=n, max_iter=1000)
                    cv = KFold(n_splits=5, shuffle=True, random_state=42)
                    y_cv_pred = cross_val_predict(pls, X_train_scaled, y_train_scaled, cv=cv)
                    cv_r2 = r2_score(y_train_scaled, y_cv_pred)
                    if cv_r2 > best_r2:
                        best_r2 = cv_r2
                        best_n = n
                except:
                    continue
            
            pls = PLSRegression(n_components=best_n, max_iter=1000)
            pls.fit(X_train_scaled, y_train_scaled)
            
            y_pred_scaled = pls.predict(X_test_scaled).ravel()
            y_pred = y_pred_scaled * y_std + y_mean
            
            metrics = evaluate_predictions(y_task_test, y_pred, task_name)
            modality_results[task_name] = metrics
            
            print(f"  {task_name}: R²={metrics['r2']:.4f}, std_ratio={metrics['std_ratio']:.4f}")
        
        results[modality_name] = modality_results
    
    return results


def print_summary(pls_results, modality_results=None):
    """打印汇总结果"""
    print("\n" + "=" * 80)
    print("PLS基线实验汇总")
    print("=" * 80)
    
    print(f"\n{'Task':<8} {'CV R²':<10} {'Test R²':<10} {'RMSE':<10} {'std_ratio':<12} {'可学习性':<10}")
    print("-" * 70)
    
    for task in TASK_NAMES:
        r = pls_results[task]
        cv_r2 = r.get('cv_r2', 0)
        test_r2 = r['r2']
        rmse = r['rmse']
        std_ratio = r['std_ratio']
        
        # 判断可学习性
        if test_r2 > 0.3 and std_ratio > 0.5:
            status = "✅ 好"
        elif test_r2 > 0.1 or std_ratio > 0.3:
            status = "⚡ 中等"
        else:
            status = "❌ 差"
        
        print(f"{task:<8} {cv_r2:<10.4f} {test_r2:<10.4f} {rmse:<10.4f} {std_ratio:<12.4f} {status:<10}")
    
    print("\n" + "=" * 80)
    print("结论分析")
    print("=" * 80)
    
    good_tasks = [t for t in TASK_NAMES if pls_results[t]['r2'] > 0.2]
    bad_tasks = [t for t in TASK_NAMES if pls_results[t]['r2'] <= 0.1]
    
    if good_tasks:
        print(f"\n✓ 光谱包含信息的任务: {good_tasks}")
        print("  → CNN模型应该能够学习这些任务")
    
    if bad_tasks:
        print(f"\n✗ 光谱信息不足的任务: {bad_tasks}")
        print("  → 即使传统方法也难以预测，可能需要:")
        print("     1. 额外的传感器/特征")
        print("     2. 更多样本")
        print("     3. 不同的预处理方法")
    
    if modality_results:
        print("\n模态贡献分析:")
        for task in TASK_NAMES:
            nir_r2 = modality_results['NIR-only'][task]['r2']
            raman_r2 = modality_results['Raman-only'][task]['r2']
            fusion_r2 = modality_results['NIR+Raman'][task]['r2']
            
            better_modality = "NIR" if nir_r2 > raman_r2 else "Raman"
            print(f"  {task}: NIR R²={nir_r2:.3f}, Raman R²={raman_r2:.3f}, "
                  f"Fusion R²={fusion_r2:.3f} → 主导: {better_modality}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='PLS基线实验')
    parser.add_argument('--full', action='store_true', help='运行完整实验（包含多模型对比）')
    parser.add_argument('--modality', action='store_true', help='运行模态分离实验')
    
    args = parser.parse_args()
    
    # 运行PLS基线
    pls_results = run_pls_baseline()
    
    # 模态分离实验
    modality_results = None
    if args.modality:
        modality_results = run_separate_modality_pls()
    
    # 多模型对比
    if args.full:
        multi_results = run_multiple_models()
    
    # 打印汇总
    print_summary(pls_results, modality_results)

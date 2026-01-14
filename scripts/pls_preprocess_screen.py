#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PLS预处理快速筛选脚本

用于快速评估不同NIR预处理组合对K/pH任务的影响，
找到最适合弱任务的预处理配置。

测试组合:
1. SNV + SG(deriv=1) [当前默认]
2. SNV + SG(deriv=0) [保留更多幅值/低频]
3. 仅SG(deriv=1) [保留散射幅值差异]
4. MSC + SG(deriv=1) [可能对某些任务更友好]
5. mean-center + SG(deriv=0) [最朴素基线]
6. SNV + SG(deriv=2) [二阶导数]
7. 不做任何预处理 [原始光谱基线]

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.signal import savgol_filter
import warnings
warnings.filterwarnings('ignore')

# 任务名称（显示用）
TASK_NAMES = ['N', 'P', 'K', 'pH', 'OM']

# 原始列名映射
LABEL_COLUMNS = {
    'N': '碱解氮\nmg/kg',
    'P': '速效磷\nmg/kg',
    'K': '有效钾\nmg/kg',
    'pH': 'pH',
    'OM': '有机质\ng/kg'
}


def snv(spectra):
    """标准正态变换 (SNV)"""
    mean_vals = np.mean(spectra, axis=1, keepdims=True)
    std_vals = np.std(spectra, axis=1, keepdims=True)
    std_vals[std_vals == 0] = 1
    return (spectra - mean_vals) / std_vals


def msc(spectra, reference=None):
    """多元散射校正 (MSC)"""
    if reference is None:
        reference = np.mean(spectra, axis=0)
    
    corrected = np.zeros_like(spectra)
    for i in range(spectra.shape[0]):
        # 最小二乘拟合：spectrum = a + b * reference
        coeffs = np.polyfit(reference, spectra[i], 1)
        corrected[i] = (spectra[i] - coeffs[1]) / coeffs[0]
    return corrected, reference


def sg_filter(spectra, window=15, polyorder=2, deriv=0):
    """Savitzky-Golay滤波/导数"""
    return savgol_filter(spectra, window, polyorder, deriv=deriv, axis=1)


def mean_center(spectra):
    """均值中心化"""
    return spectra - np.mean(spectra, axis=0)


def load_data():
    """加载NIR数据和标签"""
    origin_dir = Path('data/origin')
    
    # 加载标签
    label_file = origin_dir / '855_labels.xlsx'
    label_df = pd.read_excel(label_file)
    
    # 加载NIR（使用平均光谱）
    nir_file = origin_dir / '855_NIR_Data_Export_Average.xlsx'
    nir_df = pd.read_excel(nir_file)
    
    # 通过序号对齐样本
    label_ids = label_df['序号'].values
    nir_ids = nir_df.iloc[:, 0].values
    
    # 找到共同的样本
    common_ids = np.intersect1d(label_ids, nir_ids)
    print(f"✓ 样本对齐: Labels={len(label_ids)}, NIR={len(nir_ids)}, 共同={len(common_ids)}")
    
    # 筛选共同样本
    label_mask = np.isin(label_ids, common_ids)
    nir_mask = np.isin(nir_ids, common_ids)
    
    # 使用中文列名提取标签
    label_cols = [LABEL_COLUMNS[task] for task in TASK_NAMES]
    labels = label_df[label_mask][label_cols].values
    nir_data = nir_df[nir_mask].iloc[:, 1:].values.astype(np.float64)
    sample_ids = common_ids
    
    print(f"✓ 加载数据: {nir_data.shape[0]} 样本, NIR {nir_data.shape[1]} 点")
    print(f"  标签范围:")
    for i, task in enumerate(TASK_NAMES):
        print(f"    {task}: {labels[:, i].min():.2f} ~ {labels[:, i].max():.2f} "
              f"(mean={labels[:, i].mean():.2f}, std={labels[:, i].std():.2f})")
    
    return nir_data, labels, sample_ids


def create_preprocess_configs():
    """创建预处理配置列表"""
    configs = [
        {
            'name': 'SNV+SG1 (默认)',
            'steps': ['snv', 'sg1'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 1}
        },
        {
            'name': 'SNV+SG0 (保留幅值)',
            'steps': ['snv', 'sg0'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 0}
        },
        {
            'name': '仅SG1 (保留散射)',
            'steps': ['sg1'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 1}
        },
        {
            'name': 'MSC+SG1',
            'steps': ['msc', 'sg1'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 1}
        },
        {
            'name': 'Mean-Center+SG0 (朴素)',
            'steps': ['mc', 'sg0'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 0}
        },
        {
            'name': 'SNV+SG2 (二阶导)',
            'steps': ['snv', 'sg2'],
            'sg_params': {'window': 21, 'polyorder': 3, 'deriv': 2}  # 二阶导需要更大窗口
        },
        {
            'name': '原始光谱 (基线)',
            'steps': [],
            'sg_params': {}
        },
        {
            'name': 'SNV only',
            'steps': ['snv'],
            'sg_params': {}
        },
        {
            'name': 'MSC+SG0',
            'steps': ['msc', 'sg0'],
            'sg_params': {'window': 15, 'polyorder': 2, 'deriv': 0}
        },
    ]
    return configs


def apply_preprocess(spectra, config):
    """应用预处理配置"""
    X = spectra.copy()
    msc_ref = None
    
    for step in config['steps']:
        if step == 'snv':
            X = snv(X)
        elif step == 'msc':
            X, msc_ref = msc(X)
        elif step == 'mc':
            X = mean_center(X)
        elif step.startswith('sg'):
            params = config['sg_params']
            deriv = int(step[2]) if len(step) > 2 else params.get('deriv', 0)
            X = sg_filter(X, 
                         window=params.get('window', 15),
                         polyorder=params.get('polyorder', 2),
                         deriv=deriv)
    
    return X, msc_ref


def run_pls_cv(X, y, n_components_range=range(2, 21), n_splits=5):
    """
    运行PLS交叉验证，选择最优成分数
    
    Returns:
        best_n_components: 最优成分数
        cv_r2: 交叉验证R²
        cv_preds: OOF预测
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    best_score = -np.inf
    best_n = 2
    
    # 网格搜索最优成分数
    for n_comp in n_components_range:
        if n_comp >= X.shape[1]:
            break
            
        try:
            pls = PLSRegression(n_components=n_comp)
            preds = cross_val_predict(pls, X, y, cv=kf)
            r2 = r2_score(y, preds)
            
            if r2 > best_score:
                best_score = r2
                best_n = n_comp
        except:
            continue
    
    # 用最优成分数获取OOF预测
    pls = PLSRegression(n_components=best_n)
    cv_preds = cross_val_predict(pls, X, y, cv=kf)
    cv_r2 = r2_score(y, cv_preds)
    
    return best_n, cv_r2, cv_preds


def evaluate_preprocess_config(nir_data, labels, config, test_ratio=0.2):
    """评估单个预处理配置"""
    # 随机划分
    np.random.seed(42)
    n_samples = len(labels)
    indices = np.random.permutation(n_samples)
    test_size = int(n_samples * test_ratio)
    train_idx, test_idx = indices[test_size:], indices[:test_size]
    
    # 应用预处理
    X_processed, msc_ref = apply_preprocess(nir_data, config)
    
    X_train, X_test = X_processed[train_idx], X_processed[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    for task_idx, task_name in enumerate(TASK_NAMES):
        y_tr = y_train[:, task_idx]
        y_te = y_test[:, task_idx]
        
        # CV调参
        best_n, cv_r2, _ = run_pls_cv(X_train_scaled, y_tr)
        
        # 测试集评估
        pls = PLSRegression(n_components=best_n)
        pls.fit(X_train_scaled, y_tr)
        preds = pls.predict(X_test_scaled).flatten()
        
        test_r2 = r2_score(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        mae = mean_absolute_error(y_te, preds)
        std_ratio = preds.std() / y_te.std() if y_te.std() > 0 else 0
        
        results[task_name] = {
            'best_n': best_n,
            'cv_r2': cv_r2,
            'test_r2': test_r2,
            'rmse': rmse,
            'mae': mae,
            'std_ratio': std_ratio
        }
    
    return results


def main():
    print("=" * 80)
    print("PLS 预处理快速筛选")
    print("目标: 找到对 K/pH 最友好的 NIR 预处理组合")
    print("=" * 80)
    
    # 加载数据
    nir_data, labels, _ = load_data()
    
    # 创建配置
    configs = create_preprocess_configs()
    
    # 存储所有结果
    all_results = {}
    
    print("\n" + "-" * 80)
    print("运行预处理筛选...")
    print("-" * 80)
    
    for config in configs:
        print(f"\n测试: {config['name']}")
        try:
            results = evaluate_preprocess_config(nir_data, labels, config)
            all_results[config['name']] = results
            
            # 打印关键任务结果
            for task in ['K', 'pH']:
                r = results[task]
                print(f"  {task}: Test R²={r['test_r2']:.4f}, CV R²={r['cv_r2']:.4f}, "
                      f"std_ratio={r['std_ratio']:.3f}, n_comp={r['best_n']}")
        except Exception as e:
            print(f"  ❌ 错误: {e}")
            continue
    
    # 汇总报告
    print("\n" + "=" * 80)
    print("预处理筛选结果汇总")
    print("=" * 80)
    
    # 按K任务Test R²排序
    print("\n【按 K 任务 Test R² 排序】")
    print("-" * 75)
    print(f"{'预处理配置':<25} | {'K R²':>8} | {'K std':>8} | {'pH R²':>8} | {'N R²':>8}")
    print("-" * 75)
    
    k_sorted = sorted(all_results.items(), 
                      key=lambda x: x[1]['K']['test_r2'], reverse=True)
    for name, results in k_sorted:
        print(f"{name:<25} | "
              f"{results['K']['test_r2']:>8.4f} | "
              f"{results['K']['std_ratio']:>8.3f} | "
              f"{results['pH']['test_r2']:>8.4f} | "
              f"{results['N']['test_r2']:>8.4f}")
    
    # 按pH任务排序
    print("\n【按 pH 任务 Test R² 排序】")
    print("-" * 75)
    print(f"{'预处理配置':<25} | {'pH R²':>8} | {'pH std':>8} | {'K R²':>8} | {'OM R²':>8}")
    print("-" * 75)
    
    ph_sorted = sorted(all_results.items(), 
                       key=lambda x: x[1]['pH']['test_r2'], reverse=True)
    for name, results in ph_sorted:
        print(f"{name:<25} | "
              f"{results['pH']['test_r2']:>8.4f} | "
              f"{results['pH']['std_ratio']:>8.3f} | "
              f"{results['K']['test_r2']:>8.4f} | "
              f"{results['OM']['test_r2']:>8.4f}")
    
    # 综合平均排序
    print("\n【综合评分（所有任务平均 Test R²）】")
    print("-" * 75)
    avg_sorted = sorted(all_results.items(),
                        key=lambda x: np.mean([x[1][t]['test_r2'] for t in TASK_NAMES]),
                        reverse=True)
    for name, results in avg_sorted[:5]:
        avg_r2 = np.mean([results[t]['test_r2'] for t in TASK_NAMES])
        print(f"{name:<25} | Avg R²={avg_r2:.4f} | "
              f"N={results['N']['test_r2']:.3f}, "
              f"P={results['P']['test_r2']:.3f}, "
              f"K={results['K']['test_r2']:.3f}, "
              f"pH={results['pH']['test_r2']:.3f}, "
              f"OM={results['OM']['test_r2']:.3f}")
    
    # 推荐
    print("\n" + "=" * 80)
    print("推荐")
    print("=" * 80)
    
    if len(k_sorted) == 0:
        print("  ❌ 没有成功的结果，请检查数据")
    else:
        best_k_config = k_sorted[0][0]
        best_ph_config = ph_sorted[0][0]
        best_avg_config = avg_sorted[0][0]
        
        print(f"  对 K 最优:  {best_k_config} (R²={k_sorted[0][1]['K']['test_r2']:.4f})")
        print(f"  对 pH 最优: {best_ph_config} (R²={ph_sorted[0][1]['pH']['test_r2']:.4f})")
        print(f"  综合最优:   {best_avg_config}")
        
        if best_k_config != 'SNV+SG1 (默认)':
            print(f"\n  ⚡ 建议: K任务可尝试 '{best_k_config}' 预处理方案")
        if best_ph_config != 'SNV+SG1 (默认)':
            print(f"  ⚡ 建议: pH任务可尝试 '{best_ph_config}' 预处理方案")
    
    # 保存结果
    import json
    output_dir = Path('results/pls_preprocess_screen')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 转换为可序列化格式
    serializable_results = {}
    for name, results in all_results.items():
        serializable_results[name] = {
            task: {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                   for k, v in task_results.items()}
            for task, task_results in results.items()
        }
    
    with open(output_dir / 'preprocess_screen_results.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✓ 结果保存到 {output_dir}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验结果汇总脚本

汇总并对比多个实验运行的结果

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from pathlib import Path
import pandas as pd
import numpy as np
import argparse


def load_experiment_results(result_dir):
    """加载单个实验结果"""
    result_dir = Path(result_dir)
    
    # 尝试加载测试结果
    test_results_file = result_dir / 'test_results.json'
    if test_results_file.exists():
        with open(test_results_file, 'r') as f:
            return json.load(f)
    
    # 尝试加载STL结果
    stl_results_file = result_dir / 'stl_baseline' / 'stl_results.json'
    if stl_results_file.exists():
        with open(stl_results_file, 'r') as f:
            return {'stl': json.load(f)}
    
    # 尝试加载模态消融结果
    modality_results = {}
    modality_dir = result_dir / 'modality_ablation'
    if modality_dir.exists():
        for modality in ['nir_only', 'raman_only', 'fusion']:
            mod_test_file = modality_dir / modality / 'test_results.json'
            if mod_test_file.exists():
                with open(mod_test_file, 'r') as f:
                    modality_results[modality] = json.load(f)
        if modality_results:
            return {'modality_ablation': modality_results}
    
    return None


def summarize_results(results, name):
    """从结果中提取关键指标"""
    summary = {'experiment': name}
    
    # 处理不同类型的结果
    if 'stl' in results:
        for task, metrics in results['stl'].items():
            summary[f'{task}_r2'] = metrics['r2']
        summary['type'] = 'STL'
    elif 'modality_ablation' in results:
        summary['type'] = 'Modality'
        for modality, mod_results in results['modality_ablation'].items():
            if 'task_metrics' in mod_results:
                for task, metrics in mod_results['task_metrics'].items():
                    summary[f'{modality}_{task}_r2'] = metrics.get('r2', 0)
    elif 'task_metrics' in results:
        for task, metrics in results['task_metrics'].items():
            summary[f'{task}_r2'] = metrics.get('r2', 0)
            summary[f'{task}_std_ratio'] = metrics.get('std_ratio', 0)
        summary['type'] = 'MTL'
    
    return summary


def find_all_experiments(base_dir='results/mtl'):
    """查找所有实验目录"""
    base_dir = Path(base_dir)
    experiments = []
    
    if not base_dir.exists():
        return experiments
    
    for exp_dir in sorted(base_dir.iterdir()):
        if exp_dir.is_dir() and exp_dir.name.startswith('202'):  # 时间戳目录
            experiments.append(exp_dir)
    
    return experiments


def main():
    parser = argparse.ArgumentParser(description='实验结果汇总')
    parser.add_argument('--base-dir', type=str, default='results/mtl',
                        help='实验结果基础目录')
    parser.add_argument('--latest', type=int, default=10,
                        help='只显示最近N个实验')
    args = parser.parse_args()
    
    print("=" * 80)
    print("AM-MTL-Net 实验结果汇总")
    print("=" * 80)
    
    experiments = find_all_experiments(args.base_dir)
    
    if not experiments:
        print(f"在 {args.base_dir} 中未找到实验结果")
        return
    
    # 只取最近N个
    experiments = experiments[-args.latest:]
    
    print(f"\n找到 {len(experiments)} 个实验:\n")
    
    all_summaries = []
    
    for exp_dir in experiments:
        print(f"读取: {exp_dir.name}")
        results = load_experiment_results(exp_dir)
        
        if results:
            summary = summarize_results(results, exp_dir.name)
            all_summaries.append(summary)
            
            # 打印简要信息
            if summary.get('type') == 'MTL':
                print(f"  类型: MTL")
                for task in ['N', 'P', 'K', 'pH', 'OM']:
                    r2 = summary.get(f'{task}_r2', '-')
                    std_ratio = summary.get(f'{task}_std_ratio', '-')
                    if isinstance(r2, float):
                        print(f"    {task}: R²={r2:.4f}, std_ratio={std_ratio:.3f}")
            elif summary.get('type') == 'STL':
                print(f"  类型: STL")
                for task in ['N', 'P', 'K', 'pH', 'OM']:
                    r2 = summary.get(f'{task}_r2', '-')
                    if isinstance(r2, float):
                        print(f"    {task}: R²={r2:.4f}")
            elif summary.get('type') == 'Modality':
                print(f"  类型: 模态消融")
                for modality in ['nir_only', 'raman_only', 'fusion']:
                    r2_values = [summary.get(f'{modality}_{task}_r2', 0) for task in ['N', 'P', 'K', 'pH', 'OM']]
                    if any(r2_values):
                        avg_r2 = np.mean([r for r in r2_values if r != 0])
                        print(f"    {modality}: avg R²={avg_r2:.4f}")
        else:
            print(f"  ⚠️ 无法读取结果")
        
        print()
    
    # 如果有多个MTL结果，创建对比表
    mtl_results = [s for s in all_summaries if s.get('type') == 'MTL']
    if len(mtl_results) > 1:
        print("\n" + "=" * 80)
        print("MTL实验对比")
        print("=" * 80)
        
        df = pd.DataFrame(mtl_results)
        r2_cols = [c for c in df.columns if c.endswith('_r2')]
        if r2_cols:
            print(df[['experiment'] + r2_cols].to_string(index=False))
    
    print("\n✓ 汇总完成")


if __name__ == '__main__':
    main()

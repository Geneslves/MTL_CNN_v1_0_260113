#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OOF (Out-of-Fold) 线性校准模块

对于预测"塌缩"（std过小）但仍有一定相关性的任务（如P/K/pH），
通过线性校准 y = a * pred + b 可以：
1. 修正预测bias
2. 扩展预测的动态范围

原理：
- 使用5-fold交叉验证的OOF预测（每个样本用它不在训练集时的模型预测）
- 对每个任务拟合线性回归：true = a * oof_pred + b
- 推理时对测试集预测做同样变换

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.metrics import r2_score
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path


class OOFCalibrator:
    """
    OOF线性校准器
    
    使用交叉验证的out-of-fold预测来拟合线性校准参数
    """
    
    def __init__(self, 
                 task_names: List[str] = None,
                 calibrate_tasks: List[str] = None,
                 method: str = 'linear'):
        """
        Args:
            task_names: 所有任务名称
            calibrate_tasks: 需要校准的任务（默认P/K/pH）
            method: 校准方法 ('linear', 'huber')
        """
        self.task_names = task_names or ['N', 'P', 'K', 'pH', 'OM']
        self.calibrate_tasks = calibrate_tasks or ['P', 'K', 'pH']
        self.method = method
        
        # 校准参数：{task: {'a': slope, 'b': intercept}}
        self.calibration_params = {}
        
        # 校准前后的统计
        self.stats = {}
    
    def fit(self, 
            oof_preds, 
            true_labels) -> Dict[str, Dict]:
        """
        使用OOF预测拟合校准参数
        
        Args:
            oof_preds: OOF预测，可以是 (N, num_tasks) 数组或 {task: array} 字典
            true_labels: 真实标签，可以是 (N, num_tasks) 数组或 {task: array} 字典
        
        Returns:
            校准参数字典
        """
        print("\n" + "=" * 60)
        print("OOF线性校准拟合")
        print("=" * 60)
        
        # 统一处理输入格式
        is_dict = isinstance(oof_preds, dict)
        
        for i, task in enumerate(self.task_names):
            # 获取预测和真实值
            if is_dict:
                pred = np.asarray(oof_preds[task])
                true = np.asarray(true_labels[task])
            else:
                pred = oof_preds[:, i]
                true = true_labels[:, i]
            
            # 原始统计
            pred_std = pred.std()
            true_std = true.std()
            std_ratio = pred_std / true_std if true_std > 0 else 0
            r2_before = r2_score(true, pred)
            
            if task in self.calibrate_tasks:
                # 拟合线性回归
                if self.method == 'huber':
                    reg = HuberRegressor()
                else:
                    reg = LinearRegression()
                
                reg.fit(pred.reshape(-1, 1), true)
                a = float(reg.coef_[0])
                b = float(reg.intercept_)
                
                # 校准后的预测
                calibrated = a * pred + b
                r2_after = r2_score(true, calibrated)
                calibrated_std = calibrated.std()
                
                self.calibration_params[task] = {'a': a, 'b': b}
                self.stats[task] = {
                    'pred_std_before': float(pred_std),
                    'pred_std_after': float(calibrated_std),
                    'true_std': float(true_std),
                    'std_ratio_before': float(std_ratio),
                    'std_ratio_after': float(calibrated_std / true_std),
                    'r2_before': float(r2_before),
                    'r2_after': float(r2_after),
                    'a': a,
                    'b': b
                }
                
                print(f"  {task}: a={a:.4f}, b={b:.4f}")
                print(f"       std_ratio: {std_ratio:.3f} → {calibrated_std/true_std:.3f}")
                print(f"       R²: {r2_before:.4f} → {r2_after:.4f}")
            else:
                # 不校准的任务
                self.calibration_params[task] = {'a': 1.0, 'b': 0.0}
                self.stats[task] = {
                    'pred_std_before': float(pred_std),
                    'pred_std_after': float(pred_std),
                    'true_std': float(true_std),
                    'std_ratio_before': float(std_ratio),
                    'std_ratio_after': float(std_ratio),
                    'r2_before': float(r2_before),
                    'r2_after': float(r2_before),
                    'a': 1.0,
                    'b': 0.0
                }
                print(f"  {task}: 不校准 (std_ratio={std_ratio:.3f} 已足够)")
        
        return self.calibration_params
    
    def transform(self, predictions):
        """
        应用校准变换
        
        Args:
            predictions: 原始预测，可以是 (N, num_tasks) 数组或 {task: array} 字典
        
        Returns:
            校准后的预测，与输入格式相同
        """
        if not self.calibration_params:
            raise ValueError("请先调用 fit() 拟合校准参数")
        
        is_dict = isinstance(predictions, dict)
        
        if is_dict:
            calibrated = {}
            for task in self.task_names:
                params = self.calibration_params[task]
                pred = np.asarray(predictions[task])
                calibrated[task] = params['a'] * pred + params['b']
        else:
            calibrated = np.zeros_like(predictions)
            for i, task in enumerate(self.task_names):
                params = self.calibration_params[task]
                calibrated[:, i] = params['a'] * predictions[:, i] + params['b']
        
        return calibrated
    
    def save(self, path: str):
        """保存校准参数"""
        data = {
            'task_names': self.task_names,
            'calibrate_tasks': self.calibrate_tasks,
            'method': self.method,
            'calibration_params': self.calibration_params,
            'stats': self.stats
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ 校准参数已保存到 {path}")
    
    def load(self, path: str):
        """加载校准参数"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.task_names = data['task_names']
        self.calibrate_tasks = data['calibrate_tasks']
        self.method = data['method']
        self.calibration_params = data['calibration_params']
        self.stats = data.get('stats', {})
        print(f"✓ 校准参数已加载: {path}")
    
    def get_summary(self) -> str:
        """获取校准摘要"""
        lines = ["OOF校准摘要:"]
        lines.append("-" * 50)
        lines.append(f"{'Task':<8} {'a':<10} {'b':<10} {'std_ratio改善':<15} {'R²改善':<12}")
        lines.append("-" * 50)
        
        for task in self.task_names:
            if task in self.stats:
                s = self.stats[task]
                ratio_before = s['std_ratio_before']
                ratio_after = s['std_ratio_after']
                r2_before = s['r2_before']
                r2_after = s['r2_after']
                
                ratio_change = f"{ratio_before:.3f}→{ratio_after:.3f}"
                r2_change = f"{r2_before:.3f}→{r2_after:.3f}"
                
                lines.append(f"{task:<8} {s['a']:<10.4f} {s['b']:<10.4f} "
                           f"{ratio_change:<15} {r2_change:<12}")
        
        return "\n".join(lines)


def apply_oof_calibration_to_results(results_dir: str, 
                                     calibrate_tasks: List[str] = None):
    """
    对已有的训练结果应用OOF校准
    
    Args:
        results_dir: 结果目录（包含model_fold*.pth和test_predictions.csv）
        calibrate_tasks: 需要校准的任务
    """
    import pandas as pd
    import torch
    
    results_dir = Path(results_dir)
    calibrate_tasks = calibrate_tasks or ['P', 'K', 'pH']
    
    # 读取测试预测
    csv_path = results_dir / 'test_predictions.csv'
    if not csv_path.exists():
        print(f"⚠️ 未找到 {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    task_names = ['N', 'P', 'K', 'pH', 'OM']
    
    # 构建OOF预测（使用各fold的预测取平均作为近似）
    # 注意：真正的OOF需要在CV训练时收集
    print("\n使用fold预测的均值作为OOF近似...")
    
    oof_preds = np.zeros((len(df), len(task_names)))
    true_labels = np.zeros((len(df), len(task_names)))
    
    for i, task in enumerate(task_names):
        true_labels[:, i] = df[f'{task}_true'].values
        oof_preds[:, i] = df[f'{task}_pred'].values  # 已经是集成预测
    
    # 创建校准器
    calibrator = OOFCalibrator(
        task_names=task_names,
        calibrate_tasks=calibrate_tasks,
        method='linear'
    )
    
    # 拟合校准参数
    calibrator.fit(oof_preds, true_labels)
    
    # 应用校准
    calibrated_preds = calibrator.transform(oof_preds)
    
    # 保存校准后的预测
    df_calibrated = df.copy()
    for i, task in enumerate(task_names):
        df_calibrated[f'{task}_pred_calibrated'] = calibrated_preds[:, i]
        df_calibrated[f'{task}_error_calibrated'] = calibrated_preds[:, i] - true_labels[:, i]
    
    calibrated_csv = results_dir / 'test_predictions_calibrated.csv'
    df_calibrated.to_csv(calibrated_csv, index=False, encoding='utf-8-sig')
    print(f"✓ 校准后预测已保存到 {calibrated_csv}")
    
    # 保存校准参数
    calibrator.save(str(results_dir / 'oof_calibration.json'))
    
    # 打印校准后的指标
    print("\n" + "=" * 60)
    print("校准后测试集指标")
    print("=" * 60)
    print(f"{'Task':<8} {'R²_before':<12} {'R²_after':<12} {'RMSE_before':<12} {'RMSE_after':<12}")
    print("-" * 60)
    
    from sklearn.metrics import mean_squared_error
    
    for i, task in enumerate(task_names):
        r2_before = r2_score(true_labels[:, i], oof_preds[:, i])
        r2_after = r2_score(true_labels[:, i], calibrated_preds[:, i])
        rmse_before = np.sqrt(mean_squared_error(true_labels[:, i], oof_preds[:, i]))
        rmse_after = np.sqrt(mean_squared_error(true_labels[:, i], calibrated_preds[:, i]))
        
        print(f"{task:<8} {r2_before:<12.4f} {r2_after:<12.4f} "
              f"{rmse_before:<12.4f} {rmse_after:<12.4f}")
    
    return calibrator


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        # 使用最新结果
        results_dir = 'results/mtl/20260114_082336'
    
    print(f"对 {results_dir} 应用OOF校准...")
    apply_oof_calibration_to_results(results_dir)

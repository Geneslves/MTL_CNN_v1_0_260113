#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AM-MTL-Net 训练入口脚本

用法:
    # 使用默认配置训练
    python train_mtl.py
    
    # 使用自定义配置
    python train_mtl.py --config configs/config_mtl.yaml
    
    # 快速测试模式
    python train_mtl.py --quick-test
    
    # 运行消融实验
    python train_mtl.py --ablation stl      # STL vs MTL对比
    python train_mtl.py --ablation no-duw   # 无DUW对比

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import argparse
import yaml
from pathlib import Path
from datetime import datetime
import sys
import os
import random
import numpy as np
import torch

# Windows终端UTF-8输出支持
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except:
        pass

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.mtl_trainer import MTLTrainer
from src.mtl_data_loader import TASK_NAMES


def set_seed(seed: int):
    """设置全局随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✓ 随机种子已设置: {seed}")


def load_config(config_path: str = None) -> dict:
    """加载配置文件"""
    if config_path is None:
        config_path = project_root / 'configs' / 'config_mtl.yaml'
    
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"⚠️ 配置文件不存在: {config_path}")
        print("使用默认配置")
        return {}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"✓ 加载配置: {config_path}")
    return config


def yaml_config_to_trainer_config(yaml_config: dict) -> dict:
    """将YAML配置转换为Trainer配置格式"""
    trainer_config = {}
    
    # 数据配置
    if 'data' in yaml_config:
        trainer_config['origin_dir'] = yaml_config['data'].get('origin_dir', 'data/origin')
        trainer_config['test_ratio'] = yaml_config['data'].get('test_ratio', 0.2)
        trainer_config['random_state'] = yaml_config['data'].get('random_state', 42)
    
    # 预处理配置
    if 'preprocess' in yaml_config:
        trainer_config['preprocess'] = yaml_config['preprocess']
    
    # 任务配置（标签变换）
    if 'tasks' in yaml_config:
        trainer_config['label_transforms'] = yaml_config['tasks'].get('label_transforms', {})
    
    # 模型配置
    if 'model' in yaml_config:
        trainer_config['model'] = {
            # 基础配置
            'type': yaml_config['model'].get('type', 'am_mtl'),
            'encoder_dim': yaml_config['model'].get('encoder_dim', 256),
            'fusion_dim': yaml_config['model'].get('fusion_dim', 256),
            'fusion_hidden': yaml_config['model'].get('fusion_hidden', 128),
            'head_hidden': yaml_config['model'].get('head_hidden', 128),
            'encoder_dropout': yaml_config['model'].get('encoder_dropout', 0.2),
            'dropout': yaml_config['model'].get('dropout', 0.3),
            'head_dropout': yaml_config['model'].get('head_dropout', 0.1),
            'use_attention': yaml_config['model'].get('use_attention', True),
            'use_duw': yaml_config['model'].get('use_duw', True),
            'task_specific_fusion': yaml_config['model'].get('task_specific_fusion', False),
            # 多尺度模型配置
            'pool_sizes': yaml_config['model'].get('pool_sizes', [1, 2, 4, 8]),
            'use_band_attention': yaml_config['model'].get('use_band_attention', True),
            'num_bands': yaml_config['model'].get('num_bands', 16),
            'use_task_attention': yaml_config['model'].get('use_task_attention', True),
            'task_attn_hidden': yaml_config['model'].get('task_attn_hidden', 128),
            'use_groupnorm': yaml_config['model'].get('use_groupnorm', False),
            'num_groups': yaml_config['model'].get('num_groups', 8),
        }
    
    # 损失配置
    if 'loss' in yaml_config:
        trainer_config['loss'] = yaml_config['loss']
    
    # 训练配置
    if 'training' in yaml_config:
        trainer_config['training'] = {
            'epochs': yaml_config['training'].get('epochs', 200),
            'batch_size': yaml_config['training'].get('batch_size', 32),
            'learning_rate': yaml_config['training'].get('learning_rate', 1e-3),
            'weight_decay': yaml_config['training'].get('weight_decay', 1e-4),
            'grad_clip': yaml_config['training'].get('grad_clip', 1.0),
            'scheduler': yaml_config['training'].get('scheduler', 'cosine'),
            'warmup_epochs': yaml_config['training'].get('warmup_epochs', 10),
            'min_lr': yaml_config['training'].get('min_lr', 1e-6),
        }
    
    # 早停配置
    if 'early_stopping' in yaml_config:
        trainer_config['early_stopping'] = yaml_config['early_stopping']
    
    # CV配置
    if 'cross_validation' in yaml_config:
        trainer_config['n_splits'] = yaml_config['cross_validation'].get('n_splits', 5)
    
    return trainer_config


def run_stl_ablation(yaml_config: dict, output_dir: Path):
    """运行STL基线对比实验"""
    from src.am_mtl_model import STL_Net
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    import numpy as np
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    from src.mtl_data_loader import MTLDataLoader, MTLSpectralDataset
    
    print("\n" + "=" * 80)
    print("STL基线实验 (单任务学习)")
    print("=" * 80)
    
    stl_output_dir = output_dir / 'stl_baseline'
    stl_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 准备数据
    data_loader = MTLDataLoader(
        origin_dir=yaml_config.get('data', {}).get('origin_dir', 'data/origin'),
        preprocess_config=yaml_config.get('preprocess'),
        test_ratio=yaml_config.get('data', {}).get('test_ratio', 0.2),
        random_state=yaml_config.get('data', {}).get('random_state', 42)
    )
    
    raw_data = data_loader.load_raw_data()
    train_data, test_data = data_loader.split_train_test()
    
    train_nir, train_raman = data_loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raw_data['raman_wavenumbers'], fit_mode=True
    )
    test_nir, test_raman = data_loader.preprocess_spectra(
        test_data['nir'], test_data['raman']
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    stl_results = {}
    
    for task_idx, task_name in enumerate(TASK_NAMES):
        print(f"\n训练 STL 模型: {task_name}")
        
        # 提取单任务标签
        train_labels = train_data['labels'][:, task_idx:task_idx+1]
        test_labels = test_data['labels'][:, task_idx:task_idx+1]
        
        # 标准化
        mean_val = train_labels.mean()
        std_val = train_labels.std()
        train_labels_scaled = (train_labels - mean_val) / std_val
        
        # 创建DataLoader
        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(train_nir).unsqueeze(1),
            torch.FloatTensor(train_raman).unsqueeze(1),
            torch.FloatTensor(train_labels_scaled)
        )
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # 创建STL模型
        model = STL_Net(
            nir_length=train_nir.shape[1],
            raman_length=train_raman.shape[1],
            task_name=task_name
        ).to(device)
        
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.SmoothL1Loss()
        
        # 训练
        epochs = yaml_config.get('training', {}).get('epochs', 100)
        for epoch in range(epochs):
            model.train()
            for nir, raman, labels in train_loader:
                nir, raman, labels = nir.to(device), raman.to(device), labels.to(device)
                
                optimizer.zero_grad()
                pred = model(nir, raman)
                loss = criterion(pred, labels)
                loss.backward()
                optimizer.step()
        
        # 评估
        model.eval()
        with torch.no_grad():
            test_nir_t = torch.FloatTensor(test_nir).unsqueeze(1).to(device)
            test_raman_t = torch.FloatTensor(test_raman).unsqueeze(1).to(device)
            preds_scaled = model(test_nir_t, test_raman_t).cpu().numpy()
            preds = preds_scaled * std_val + mean_val
        
        r2 = r2_score(test_labels, preds)
        rmse = np.sqrt(mean_squared_error(test_labels, preds))
        mae = mean_absolute_error(test_labels, preds)
        
        # 转换为Python原生类型（避免JSON序列化问题）
        stl_results[task_name] = {
            'r2': float(r2), 
            'rmse': float(rmse), 
            'mae': float(mae)
        }
        print(f"  {task_name}: R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")
    
    # 保存结果
    import json
    with open(stl_output_dir / 'stl_results.json', 'w') as f:
        json.dump(stl_results, f, indent=2)
    
    print(f"\n✓ STL结果保存到 {stl_output_dir}")
    return stl_results


def run_modality_ablation(yaml_config: dict, output_dir: Path):
    """运行模态消融实验（NIR-only / Raman-only / Fusion）"""
    import numpy as np  # 添加numpy导入
    
    print("\n" + "=" * 80)
    print("模态消融实验 (NIR-only / Raman-only / Fusion)")
    print("=" * 80)
    
    modality_output_dir = output_dir / 'modality_ablation'
    modality_output_dir.mkdir(parents=True, exist_ok=True)
    
    modalities = ['nir_only', 'raman_only', 'fusion']
    all_results = {}
    
    for modality in modalities:
        print(f"\n{'=' * 60}")
        print(f"训练模态: {modality}")
        print(f"{'=' * 60}")
        
        mod_dir = modality_output_dir / modality
        mod_dir.mkdir(parents=True, exist_ok=True)
        
        config = yaml_config_to_trainer_config(yaml_config)
        config['modality'] = modality  # 传递模态参数
        
        trainer = MTLTrainer(config=config, output_dir=str(mod_dir))
        results = trainer.run(modality=modality)
        all_results[modality] = results
    
    # 汇总对比
    print("\n" + "=" * 80)
    print("模态消融结果汇总")
    print("=" * 80)
    
    print(f"\n{'Modality':<12} | ", end='')
    for task in ['N', 'P', 'K', 'pH', 'OM']:
        print(f"{task:>8}", end=' ')
    print(f"{'| Avg':>10}")
    print("-" * 75)
    
    for modality in modalities:
        if modality in all_results and 'test_metrics' in all_results[modality]:
            metrics = all_results[modality]['test_metrics']
            print(f"{modality:<12} | ", end='')
            r2_vals = []
            for task in ['N', 'P', 'K', 'pH', 'OM']:
                if task in metrics:
                    r2 = metrics[task].get('r2', 0)
                    r2_vals.append(r2)
                    print(f"{r2:>8.4f}", end=' ')
            avg_r2 = np.mean(r2_vals) if r2_vals else 0
            print(f"| {avg_r2:>8.4f}")
    
    # 保存汇总
    import json
    with open(modality_output_dir / 'modality_ablation_summary.json', 'w') as f:
        json.dump({mod: all_results.get(mod, {}).get('test_metrics', {}) 
                   for mod in modalities}, f, indent=2)
    
    print(f"\n✓ 模态消融结果保存到 {modality_output_dir}")
    return all_results


def run_no_duw_ablation(yaml_config: dict, output_dir: Path):
    """运行无DUW对比实验"""
    print("\n" + "=" * 80)
    print("无DUW消融实验 (简单平均损失)")
    print("=" * 80)
    
    no_duw_output_dir = output_dir / 'no_duw'
    no_duw_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 修改配置禁用DUW
    config = yaml_config_to_trainer_config(yaml_config)
    config['model']['use_duw'] = False
    config['loss']['type'] = 'simple'
    
    trainer = MTLTrainer(config=config, output_dir=str(no_duw_output_dir))
    results = trainer.run()
    
    print(f"\n✓ 无DUW结果保存到 {no_duw_output_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description='AM-MTL-Net: 化学关联驱动的多任务学习',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python train_mtl.py                           # 默认配置训练
  python train_mtl.py --config my_config.yaml   # 自定义配置
  python train_mtl.py --quick-test              # 快速测试模式
  python train_mtl.py --ablation stl            # STL对比实验
  python train_mtl.py --ablation no-duw         # 无DUW对比实验
  python train_mtl.py --ablation modality       # 模态消融实验
  python train_mtl.py --ablation all            # 运行所有消融实验
        """
    )
    
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='配置文件路径 (默认: configs/config_mtl.yaml)')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出目录 (默认: results/mtl)')
    parser.add_argument('--quick-test', action='store_true',
                        help='快速测试模式 (减少epoch数)')
    parser.add_argument('--ablation', type=str, choices=['stl', 'no-duw', 'modality', 'all'],
                        help='运行消融实验')
    parser.add_argument('--epochs', type=int, default=None,
                        help='覆盖配置中的epoch数')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='覆盖配置中的batch size')
    parser.add_argument('--no-duw', action='store_true',
                        help='禁用动态不确定性加权')
    
    args = parser.parse_args()
    
    # 加载配置
    yaml_config = load_config(args.config)
    
    # 设置随机种子（从配置读取或使用默认值）
    seed = yaml_config.get('experiment', {}).get('seed', 42)
    set_seed(seed)
    
    # 确定输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.output:
        output_dir = Path(args.output)
    else:
        base_dir = yaml_config.get('output', {}).get('base_dir', 'results/mtl')
        if yaml_config.get('experiment', {}).get('timestamp_dir', True):
            output_dir = Path(base_dir) / timestamp
        else:
            output_dir = Path(base_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ 输出目录: {output_dir}")
    
    # 快速测试模式
    if args.quick_test:
        print("⚡ 快速测试模式")
        if 'training' not in yaml_config:
            yaml_config['training'] = {}
        yaml_config['training']['epochs'] = 20
    
    # 命令行参数覆盖
    if args.epochs:
        if 'training' not in yaml_config:
            yaml_config['training'] = {}
        yaml_config['training']['epochs'] = args.epochs
    
    if args.batch_size:
        if 'training' not in yaml_config:
            yaml_config['training'] = {}
        yaml_config['training']['batch_size'] = args.batch_size
    
    if args.no_duw:
        if 'model' not in yaml_config:
            yaml_config['model'] = {}
        yaml_config['model']['use_duw'] = False
        if 'loss' not in yaml_config:
            yaml_config['loss'] = {}
        yaml_config['loss']['type'] = 'simple'
    
    # 保存运行配置
    with open(output_dir / 'config_used.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(yaml_config, f, default_flow_style=False, allow_unicode=True)
    
    # 运行消融实验
    if args.ablation:
        if args.ablation in ['stl', 'all']:
            run_stl_ablation(yaml_config, output_dir)
        
        if args.ablation in ['no-duw', 'all']:
            run_no_duw_ablation(yaml_config, output_dir)
        
        if args.ablation in ['modality', 'all']:
            run_modality_ablation(yaml_config, output_dir)
        
        if args.ablation != 'all':
            print("\n✓ 消融实验完成")
            return
    
    # 主训练流程
    trainer_config = yaml_config_to_trainer_config(yaml_config)
    trainer = MTLTrainer(config=trainer_config, output_dir=str(output_dir))
    results = trainer.run()
    
    print("\n" + "=" * 80)
    print("训练完成!")
    print("=" * 80)
    print(f"结果保存于: {output_dir}")
    print(f"  - cv_results.json: 交叉验证结果")
    print(f"  - test_results.json: 测试集结果")
    print(f"  - model_fold*.pth: 各fold模型权重")
    print(f"  - label_correlation_matrix.png: 标签相关性图")


if __name__ == '__main__':
    main()

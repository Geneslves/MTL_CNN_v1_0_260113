#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
任务分组训练脚本

根据标签相关性将5个任务分成多个组分别训练：
- Group A: N + OM（强相关 r=0.81）
- Group B: P + K（中等相关 r=0.57）
- Group C: pH（与其他弱相关，单独训练）

这可以显著减少负迁移，让弱任务（P/K）能获得更充分的梯度。

Author: AM-MTL-Net Project
Date: 2026-01-14
"""

import argparse
import yaml
import torch
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.mtl_trainer import MTLTrainer
from src.mtl_data_loader import MTLDataLoader, TASK_NAMES


# 任务分组定义
TASK_GROUPS = {
    'group_a': {
        'name': 'N+OM',
        'tasks': ['N', 'OM'],
        'description': '强相关组（r=0.81）'
    },
    'group_b': {
        'name': 'P+K',
        'tasks': ['P', 'K'],
        'description': '中等相关组（r=0.57）'
    },
    'group_c': {
        'name': 'pH',
        'tasks': ['pH'],
        'description': 'pH单独训练'
    },
    'group_all': {
        'name': 'All',
        'tasks': ['N', 'P', 'K', 'pH', 'OM'],
        'description': '全部5任务（对照组）'
    }
}


class GroupedMTLTrainer:
    """
    分组多任务训练器
    
    按任务组分别训练模型，最后合并预测结果
    """
    
    def __init__(self, 
                 config: dict,
                 output_dir: str,
                 groups: list = None):
        """
        Args:
            config: 训练配置
            output_dir: 输出目录
            groups: 要训练的组列表，如 ['group_a', 'group_b', 'group_c']
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 默认训练所有分组
        self.groups = groups or ['group_a', 'group_b', 'group_c']
        
        # 存储各组结果
        self.group_results = {}
        self.group_models = {}
    
    def train_group(self, group_key: str) -> dict:
        """训练单个任务组"""
        group_info = TASK_GROUPS[group_key]
        tasks = group_info['tasks']
        
        print("\n" + "=" * 80)
        print(f"训练任务组: {group_info['name']} - {group_info['description']}")
        print(f"任务: {tasks}")
        print("=" * 80)
        
        # 创建组输出目录
        group_dir = self.output_dir / group_key
        group_dir.mkdir(parents=True, exist_ok=True)
        
        # 修改配置以只训练指定任务
        group_config = self._create_group_config(tasks)
        
        # 创建并运行训练器
        trainer = GroupTaskTrainer(
            config=group_config,
            output_dir=str(group_dir),
            task_subset=tasks
        )
        
        results = trainer.run()
        
        self.group_results[group_key] = results
        self.group_models[group_key] = trainer.fold_results
        
        return results
    
    def _create_group_config(self, tasks: list) -> dict:
        """为任务组创建配置"""
        config = self.config.copy()
        
        # 更新模型配置
        if 'model' not in config:
            config['model'] = {}
        config['model']['num_tasks'] = len(tasks)
        config['model']['task_names'] = tasks
        
        # 更新标签变换配置（只保留该组的任务）
        if 'label_transforms' in config:
            config['label_transforms'] = {
                k: v for k, v in config['label_transforms'].items() if k in tasks
            }
        
        return config
    
    def run(self) -> dict:
        """运行所有任务组的训练"""
        start_time = datetime.now()
        
        print("\n" + "=" * 80)
        print("任务分组训练")
        print(f"分组: {self.groups}")
        print("=" * 80)
        
        # 逐组训练
        for group_key in self.groups:
            self.train_group(group_key)
        
        # 汇总结果
        summary = self._create_summary()
        
        # 保存汇总
        summary_path = self.output_dir / 'grouped_training_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"\n✓ 分组训练完成，耗时: {elapsed/60:.1f} 分钟")
        print(f"✓ 结果保存于: {self.output_dir}")
        
        return summary
    
    def _create_summary(self) -> dict:
        """创建训练结果汇总"""
        summary = {
            'groups': {},
            'comparison': {}
        }
        
        all_task_metrics = {}
        
        for group_key, results in self.group_results.items():
            group_info = TASK_GROUPS[group_key]
            
            summary['groups'][group_key] = {
                'name': group_info['name'],
                'tasks': group_info['tasks'],
                'test_metrics': results.get('test_metrics', {})
            }
            
            # 收集各任务指标
            if 'test_metrics' in results:
                for task in group_info['tasks']:
                    if task in results['test_metrics']:
                        all_task_metrics[task] = {
                            'group': group_key,
                            **results['test_metrics'][task]
                        }
        
        summary['all_task_metrics'] = all_task_metrics
        
        # 打印对比表
        print("\n" + "=" * 80)
        print("分组训练结果汇总")
        print("=" * 80)
        print(f"{'Task':<8} {'Group':<12} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
        print("-" * 60)
        
        for task in TASK_NAMES:
            if task in all_task_metrics:
                m = all_task_metrics[task]
                print(f"{task:<8} {m['group']:<12} {m['r2']:<10.4f} "
                      f"{m['rmse']:<10.4f} {m['mae']:<10.4f}")
        
        return summary


class GroupTaskTrainer(MTLTrainer):
    """
    支持任务子集的训练器
    
    继承自MTLTrainer，但只训练指定的任务子集
    """
    
    def __init__(self, 
                 config: dict = None,
                 output_dir: str = 'results/grouped',
                 task_subset: list = None):
        # 修改配置以适应任务子集
        if task_subset:
            if 'model' not in config:
                config['model'] = {}
            config['model']['num_tasks'] = len(task_subset)
            config['model']['task_names'] = task_subset
        
        super().__init__(config, output_dir)
        self.task_subset = task_subset or TASK_NAMES
        self.task_indices = [TASK_NAMES.index(t) for t in self.task_subset]
        
        # 覆盖父类的 TASK_NAMES 引用
        self._task_names_override = self.task_subset
    
    def create_model(self):
        """创建只包含指定任务的模型"""
        from src.am_mtl_model import create_am_mtl_net
        
        model_cfg = self.config.get('model', {})
        
        model = create_am_mtl_net(
            nir_length=self.nir_length,
            raman_length=self.raman_length,
            num_tasks=len(self.task_subset),
            task_names=self.task_subset,
            encoder_dim=model_cfg.get('encoder_dim', 256),
            fusion_dim=model_cfg.get('fusion_dim', 256),
            fusion_hidden=model_cfg.get('fusion_hidden', 128),
            head_hidden=model_cfg.get('head_hidden', 128),
            encoder_dropout=model_cfg.get('encoder_dropout', 0.2),
            head_dropout=model_cfg.get('head_dropout', 0.1),
            use_attention=model_cfg.get('use_attention', True),
            use_duw=model_cfg.get('use_duw', True),
            task_specific_fusion=model_cfg.get('task_specific_fusion', True)
        )
        
        return model.to(self.device)
    
    def _extract_task_labels(self, labels: np.ndarray) -> np.ndarray:
        """提取任务子集的标签"""
        return labels[:, self.task_indices]


def load_config(config_path: str = None) -> dict:
    """加载配置"""
    if config_path is None:
        config_path = project_root / 'configs' / 'config_mtl.yaml'
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='任务分组训练')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--groups', nargs='+', 
                        choices=['group_a', 'group_b', 'group_c', 'group_all'],
                        default=['group_a', 'group_b', 'group_c'])
    parser.add_argument('--epochs', type=int, default=None)
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    if args.epochs:
        if 'training' not in config:
            config['training'] = {}
        config['training']['epochs'] = args.epochs
    
    # 输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output or f'results/mtl_grouped/{timestamp}'
    
    # 转换为trainer config格式
    from train_mtl import yaml_config_to_trainer_config
    trainer_config = yaml_config_to_trainer_config(config)
    
    # 运行分组训练
    grouped_trainer = GroupedMTLTrainer(
        config=trainer_config,
        output_dir=output_dir,
        groups=args.groups
    )
    
    results = grouped_trainer.run()
    
    print("\n✓ 分组训练完成!")
    print(f"结果保存于: {output_dir}")


if __name__ == '__main__':
    main()

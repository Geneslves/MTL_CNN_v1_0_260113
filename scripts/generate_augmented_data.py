#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
预增强数据生成器 - AdvancedSpectralCNN v2.1

生成用于LightweightSpectralCNN训练的预增强数据。
逻辑：
1. 读取 train_nir_spectra.npy, train_raman_spectra.npy (由 generate_data_from_raw.py 生成)
2. 读取 对应标签文件
3. 生成 multiplier 倍数据：
   - Copy 1: 原始数据 (不增强)
   - Copy 2..N: 增强数据 (使用 SynchronizedSpectralAugmentation)
   - 堆叠方式: vstack([Copy1, Copy2, ...]) => 对应 np.tile(ids)
4. 保存为 *_preaug.npy
5. 测试集数据: 直接复制为 *_preaug.npy (保持文件名一致性，但不增强)

用法:
    python scripts/generate_augmented_data.py --multiplier 5
    python manage.py generate --multiplier 5

Author: Copilot
Date: 2026-01-13
"""

import sys
import argparse
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.enhanced_augmentation import SynchronizedSpectralAugmentation

def generate_augmented_data(data_dir='data/processed', multiplier=5, seed=42):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"❌ 数据目录不存在: {data_dir}")
        return

    print(f"\n🚀 开始生成预增强数据 (倍率: {multiplier})")
    print(f"📂 数据目录: {data_dir}")

    # 1. 加载训练光谱
    try:
        train_nir = np.load(data_dir / 'train_nir_spectra.npy')
        train_raman = np.load(data_dir / 'train_raman_spectra.npy')
        print(f"✓ 加载训练光谱: NIR {train_nir.shape}, Raman {train_raman.shape}")
    except FileNotFoundError as e:
        print(f"❌ 找不到基础光谱文件: {e}")
        print("请先运行: python scripts/generate_data_from_raw.py")
        return

    # 2. 初始化增强器
    # 参数参考 config.yaml 或 enhanced_augmentation.py 推荐值
    augmenter = SynchronizedSpectralAugmentation(
        gaussian_noise=0.01,
        baseline_shift=0.02,
        intensity_scale=(0.98, 1.02),
        wavelength_shift=0,
        apply_prob=0.7,      # 提高概率确保多样性
        random_mask=True,
        mask_prob=0.3
    )
    
    # 3. 生成增强后的光谱列表
    # 结构: [Original, Aug1, Aug2, ..., Aug(M-1)]
    aug_nir_list = [train_nir]
    aug_raman_list = [train_raman]
    
    print("\n⚡ 正在执行光谱增强...")
    # 设置随机种子确保可重复 (对每一次增强Pass使用不同但确定的种子)
    np.random.seed(seed)
    
    # 进度条
    total_passes = multiplier - 1
    if total_passes > 0:
        for i in range(total_passes):
            print(f"  - 生成增强副本 {i+1}/{total_passes} ...")
            
            aug_nir_pass = []
            aug_raman_pass = []
            
            # 逐样本处理以确保随机性（mask位置等）
            for j in tqdm(range(len(train_nir)), desc=f"Pass {i+1}", leave=False):
                an, ar = augmenter(train_nir[j], train_raman[j])
                aug_nir_pass.append(an)
                aug_raman_pass.append(ar)
                
            aug_nir_list.append(np.array(aug_nir_pass))
            aug_raman_list.append(np.array(aug_raman_pass))

    # 4. 拼接
    X_nir_final = np.concatenate(aug_nir_list, axis=0)
    X_raman_final = np.concatenate(aug_raman_list, axis=0)
    
    print(f"✓ 增强完成. 最终形状: NIR {X_nir_final.shape}, Raman {X_raman_final.shape}")
    
    # 保存光谱
    np.save(data_dir / 'train_nir_spectra_preaug.npy', X_nir_final)
    np.save(data_dir / 'train_raman_spectra_preaug.npy', X_raman_final)
    print("✓ 已保存增强光谱文件")

    # 5. 处理标签 (对每个成分进行 Tile 重复)
    components = ['nitrogen', 'phosphorus', 'k_values', 'organic_matter']
    print("\n🏷️  处理标签文件:")
    
    for comp in components:
        filename = f"train_{comp}.npy"
        if (data_dir / filename).exists():
            y = np.load(data_dir / filename)
            # Tile: [y, y, y...] 对应 [Orig, Aug1, Aug2...]
            y_aug = np.tile(y, multiplier)
            
            save_path = data_dir / f"train_{comp}_preaug.npy"
            np.save(save_path, y_aug)
            print(f"  ✓ {comp}: {y.shape} -> {y_aug.shape}")
        else:
            print(f"  ⚠️  未找到标签文件: {filename}")

    # 6. 处理测试集 (Copy only)
    print("\n📦 处理测试集 (复制为preaug命名)...")
    test_files = [
        'test_nir_spectra', 'test_raman_spectra',
        'test_nitrogen', 'test_phosphorus', 'test_k_values', 'test_organic_matter'
    ]
    
    for base_name in test_files:
        src_path = data_dir / f"{base_name}.npy"
        dst_path = data_dir / f"{base_name}_preaug.npy"
        
        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            # print(f"  ✓ Copied: {src_path.name} -> {dst_path.name}")
        else:
            print(f"  ⚠️  Test file not found: {src_path.name}")
            
    # 【新增】处理样本ID
    print("\n🆔 处理样本ID...")
    if (data_dir / 'train_ids.npy').exists():
        ids = np.load(data_dir / 'train_ids.npy')
        # ID也需要增强吗？train_with_optimal_config.py 重新计算 origin_ids。
        # 但如果我们要保持一致性，也可以保存一个 train_ids_preaug.npy
        ids_aug = np.tile(ids, multiplier)
        np.save(data_dir / 'train_ids_preaug.npy', ids_aug)
        print(f"  ✓ train_ids: {len(ids)} -> {len(ids_aug)}")
        
    if (data_dir / 'test_ids.npy').exists():
        shutil.copy2(data_dir / 'test_ids.npy', data_dir / 'test_ids_preaug.npy')

    print("\n✅ 所有预增强数据生成完毕！")
    print(f"  Multiplier: {multiplier}")
    print(f"  Total Train Samples: {len(X_nir_final)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='生成预增强数据')
    parser.add_argument('--multiplier', type=int, default=5, help='增强倍数 (默认: 5)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='数据目录')
    # 兼容 manage.py 的其他参数 (可能传入 --all, --components 等，这里统一忽略或处理)
    parser.add_argument('--all', action='store_true', help='(兼容参数，已默认处理所有)')
    parser.add_argument('--components', nargs='+', help='(兼容参数，已默认处理所有)')
    parser.add_argument('--source', type=str, help='(兼容参数)')
    
    args = parser.parse_args()
    
    generate_augmented_data(
        data_dir=args.data_dir,
        multiplier=args.multiplier,
        seed=args.seed
    )

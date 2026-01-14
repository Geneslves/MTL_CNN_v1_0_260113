#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进的光谱数据增强模块 - AdvancedSpectralCNN v0.3

关键改进：
1. NIR/Raman严格同步（共享随机状态）
2. 支持按相对位置比例同步mask（解决长度不同问题）
3. 可控的增强强度和概率
4. 仅在训练侧在线增强（不涉及测试集）

推荐参数（小样本）：
- gaussian_noise=0.01 (很小的噪声)
- baseline_shift=0.02 (轻微基线漂移)
- intensity_scale=(0.98, 1.02) (很小的强度变化)
- wavelength_shift=0 (禁用，保护峰位)
- mask_prob=0.3 (30%概率应用mask)

Author: AdvancedSpectralCNN Project
Date: 2026-01-02
Version: 2.0
"""

import numpy as np
import torch
from typing import Tuple, Optional


class SynchronizedSpectralAugmentation:
    """
    同步的双模态光谱增强器
    
    特点：
    - NIR/Raman使用同一随机种子（同步增强）
    - 按相对位置比例同步mask（适配不同长度）
    - 所有参数可配置且有明确的物理意义
    
    示例:
        >>> aug = SynchronizedSpectralAugmentation(
        ...     gaussian_noise=0.01,
        ...     baseline_shift=0.02,
        ...     intensity_scale=(0.98, 1.02),
        ...     apply_prob=0.5
        ... )
        >>> nir_aug, raman_aug = aug(nir, raman)
    """
    
    def __init__(self,
                 gaussian_noise: float = 0.01,
                 baseline_shift: float = 0.02,
                 intensity_scale: Tuple[float, float] = (0.98, 1.02),
                 wavelength_shift: int = 0,
                 apply_prob: float = 0.5,
                 random_mask: bool = True,
                 mask_ratio: float = 0.05,
                 mask_prob: float = 0.3):
        """
        初始化同步增强器
        
        Args:
            gaussian_noise: 高斯噪声标准差（相对于光谱std）
                          推荐: 0.005-0.02（小样本用更小值）
            baseline_shift: 基线漂移范围（相对于均值）
                          推荐: 0.01-0.05
            intensity_scale: 强度缩放范围 (min, max)
                           推荐: (0.95, 1.05) 或更窄
            wavelength_shift: 波长轴偏移点数
                            ⚠️ 默认0（禁用），仅用于低分辨率光谱
            apply_prob: 每种增强的应用概率
                       推荐: 0.3-0.7
            random_mask: 是否启用随机mask增强
            mask_ratio: 单次mask的比例（相对于总长度）
            mask_prob: 应用mask的概率
        """
        self.gaussian_noise = gaussian_noise
        self.baseline_shift = baseline_shift
        self.intensity_scale = intensity_scale
        self.wavelength_shift = wavelength_shift
        self.apply_prob = apply_prob
        self.random_mask = random_mask
        self.mask_ratio = mask_ratio
        self.mask_prob = mask_prob
        
        # 参数验证
        assert 0 <= gaussian_noise <= 0.1, "gaussian_noise应在0-0.1范围"
        assert 0 <= baseline_shift <= 0.2, "baseline_shift应在0-0.2范围"
        assert 0.5 <= intensity_scale[0] < intensity_scale[1] <= 2.0, \
               "intensity_scale范围无效"
        assert 0 <= apply_prob <= 1.0, "apply_prob应在0-1范围"
        assert 0 <= mask_ratio <= 0.2, "mask_ratio应在0-0.2范围"
        assert 0 <= mask_prob <= 1.0, "mask_prob应在0-1范围"
        
        if wavelength_shift > 0:
            import warnings
            warnings.warn(
                f"⚠️ wavelength_shift={wavelength_shift} 已启用，可能破坏光谱特征峰位置！",
                UserWarning
            )
    
    def __call__(self, nir: np.ndarray, raman: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        同步增强NIR和Raman光谱
        
        Args:
            nir: (n_samples, n_nir) 或 (n_nir,) NIR光谱
            raman: (n_samples, n_raman) 或 (n_raman,) Raman光谱
        
        Returns:
            nir_aug, raman_aug: 增强后的光谱
        """
        # 创建独立的随机生成器（用于同步）
        rng = np.random.default_rng()
        seed = rng.integers(0, 2**31)
        
        # NIR增强（使用seed）
        nir_aug = self._augment_single(nir, seed, 'nir')
        
        # Raman增强（使用相同的seed，确保同步）
        raman_aug = self._augment_single(raman, seed, 'raman')
        
        return nir_aug, raman_aug
    
    def _augment_single(self, spectrum: np.ndarray, seed: int, modality: str) -> np.ndarray:
        """
        对单个模态应用增强（使用固定seed保证同步）
        
        Args:
            spectrum: 光谱数据
            seed: 随机种子（NIR和Raman共享）
            modality: 'nir' 或 'raman'
        
        Returns:
            augmented: 增强后的光谱
        """
        rng = np.random.default_rng(seed)  # 使用固定seed
        aug = spectrum.copy()
        
        # 1. 高斯噪声（共享决策，独立噪声）
        if rng.random() < self.apply_prob and self.gaussian_noise > 0:
            noise_std = self.gaussian_noise * np.std(aug, axis=-1, keepdims=True)
            noise = rng.normal(0, noise_std, aug.shape)
            aug = aug + noise
        
        # 2. 基线漂移（共享shift值）
        if rng.random() < self.apply_prob and self.baseline_shift > 0:
            shift = rng.uniform(-self.baseline_shift, self.baseline_shift)
            mean_mag = np.mean(np.abs(aug), axis=-1, keepdims=True)
            aug = aug + shift * mean_mag
        
        # 3. 强度缩放（共享scale值）
        if rng.random() < self.apply_prob:
            scale = rng.uniform(*self.intensity_scale)
            aug = aug * scale
        
        # 4. 波长偏移（共享shift值，慎用！）
        if rng.random() < self.apply_prob and self.wavelength_shift > 0:
            shift = rng.integers(-self.wavelength_shift, self.wavelength_shift + 1)
            aug = np.roll(aug, shift, axis=-1)
        
        # 5. 随机mask（按相对位置比例同步）
        if rng.random() < self.mask_prob and self.random_mask:
            aug = self._apply_random_mask(aug, rng)
        
        return aug
    
    def _apply_random_mask(self, spectrum: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        应用随机mask（按相对位置比例）
        
        关键：使用相对位置（0-1之间的比例），而非绝对索引
        这样NIR/Raman即使长度不同，也能mask到"对应"的位置
        
        Args:
            spectrum: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            rng: 随机生成器
        
        Returns:
            masked: mask后的光谱
        """
        masked = spectrum.copy()
        length = spectrum.shape[-1]
        
        # 计算mask长度
        mask_length = max(1, int(length * self.mask_ratio))
        
        # 随机选择相对位置（0-1之间）
        relative_start = rng.random()  # 0-1之间的起始比例
        
        # 转换为绝对位置
        abs_start = int(relative_start * (length - mask_length))
        abs_end = abs_start + mask_length
        
        # 应用mask（设为0或均值）
        if masked.ndim == 1:
            masked[abs_start:abs_end] = 0
        else:
            masked[:, abs_start:abs_end] = 0
        
        return masked
    
    def get_config(self):
        """获取当前配置（用于保存/记录）"""
        return {
            'gaussian_noise': self.gaussian_noise,
            'baseline_shift': self.baseline_shift,
            'intensity_scale': self.intensity_scale,
            'wavelength_shift': self.wavelength_shift,
            'apply_prob': self.apply_prob,
            'random_mask': self.random_mask,
            'mask_ratio': self.mask_ratio,
            'mask_prob': self.mask_prob
        }


def get_recommended_augmentation(target: str = 'nitrogen', 
                                 strength: str = 'mild') -> SynchronizedSpectralAugmentation:
    """
    获取针对不同目标的推荐增强配置
    
    Args:
        target: 预测目标 ('nitrogen', 'phosphorus', 'organic_matter', 'k_values')
        strength: 增强强度 ('mild', 'moderate', 'strong')
    
    Returns:
        augmentation: 配置好的增强器
    """
    # 基础配置（mild - 适合小样本）
    if strength == 'mild':
        config = {
            'gaussian_noise': 0.01,
            'baseline_shift': 0.02,
            'intensity_scale': (0.98, 1.02),
            'wavelength_shift': 0,
            'apply_prob': 0.4,
            'random_mask': True,
            'mask_ratio': 0.03,
            'mask_prob': 0.2
        }
    # 中等强度
    elif strength == 'moderate':
        config = {
            'gaussian_noise': 0.02,
            'baseline_shift': 0.05,
            'intensity_scale': (0.95, 1.05),
            'wavelength_shift': 0,
            'apply_prob': 0.5,
            'random_mask': True,
            'mask_ratio': 0.05,
            'mask_prob': 0.3
        }
    # 强增强
    else:  # strong
        config = {
            'gaussian_noise': 0.03,
            'baseline_shift': 0.08,
            'intensity_scale': (0.90, 1.10),
            'wavelength_shift': 0,
            'apply_prob': 0.6,
            'random_mask': True,
            'mask_ratio': 0.08,
            'mask_prob': 0.4
        }
    
    # K值和有机质：更保守的增强（对基线更敏感）
    if target in ['k_values', 'organic_matter']:
        config['baseline_shift'] *= 0.5
        config['gaussian_noise'] *= 0.8
    
    return SynchronizedSpectralAugmentation(**config)


if __name__ == '__main__':
    """测试同步增强"""
    print("=== 同步光谱增强测试 ===\n")
    
    # 生成模拟数据（不同长度）
    np.random.seed(42)
    nir = np.random.randn(10, 1845) + 10  # 10样本, 1845波长
    raman = np.random.randn(10, 3201) + 5  # 10样本, 3201波长
    
    # 测试1: 基本增强
    print("1. 测试基本同步增强")
    aug = SynchronizedSpectralAugmentation(
        gaussian_noise=0.02,
        baseline_shift=0.05,
        apply_prob=1.0  # 确保所有增强都应用
    )
    nir_aug, raman_aug = aug(nir, raman)
    print(f"   NIR: {nir.shape} -> {nir_aug.shape}")
    print(f"   Raman: {raman.shape} -> {raman_aug.shape}")
    print(f"   NIR均值变化: {np.mean(nir):.4f} -> {np.mean(nir_aug):.4f}")
    print(f"   Raman均值变化: {np.mean(raman):.4f} -> {np.mean(raman_aug):.4f}\n")
    
    # 测试2: 同步mask（关键测试）
    print("2. 测试同步mask（不同长度）")
    aug_mask = SynchronizedSpectralAugmentation(
        gaussian_noise=0,
        baseline_shift=0,
        apply_prob=0,
        random_mask=True,
        mask_ratio=0.1,
        mask_prob=1.0
    )
    
    # 单样本测试
    nir_single = nir[0:1]
    raman_single = raman[0:1]
    nir_masked, raman_masked = aug_mask(nir_single, raman_single)
    
    # 检查mask位置（应该在相对位置上对齐）
    nir_zero_ratio = np.sum(nir_masked == 0) / nir_masked.size
    raman_zero_ratio = np.sum(raman_masked == 0) / raman_masked.size
    print(f"   NIR mask比例: {nir_zero_ratio:.3f}")
    print(f"   Raman mask比例: {raman_zero_ratio:.3f}")
    print(f"   比例差异: {abs(nir_zero_ratio - raman_zero_ratio):.4f} (应接近0)\n")
    
    # 测试3: 推荐配置
    print("3. 测试不同目标的推荐配置")
    for target in ['nitrogen', 'k_values']:
        for strength in ['mild', 'moderate']:
            aug_rec = get_recommended_augmentation(target, strength)
            config = aug_rec.get_config()
            print(f"   {target} ({strength}): noise={config['gaussian_noise']:.3f}, "
                  f"baseline={config['baseline_shift']:.3f}")
    
    # 测试4: 可复现性（相同seed应产生相同结果）
    print("\n4. 测试可复现性")
    np.random.seed(123)
    aug_rep = SynchronizedSpectralAugmentation(apply_prob=1.0)
    nir_1, raman_1 = aug_rep(nir[0:1], raman[0:1])
    
    np.random.seed(123)
    nir_2, raman_2 = aug_rep(nir[0:1], raman[0:1])
    
    assert np.allclose(nir_1, nir_2), "NIR增强不可复现！"
    assert np.allclose(raman_1, raman_2), "Raman增强不可复现！"
    print("   ✓ 可复现性验证通过")
    
    print("\n✓ 所有测试通过！")

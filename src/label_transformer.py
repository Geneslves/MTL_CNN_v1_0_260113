#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
增强的标签变换模块 - AdvancedSpectralCNN v0.3

支持多种目标变换策略以提高模型性能：
- standard: 标准化（均值0，方差1）
- robust: 鲁棒标准化（使用中位数和四分位距）
- log1p_standard: log1p变换 + 标准化（适用于正偏态分布）
- boxcox_standard: Box-Cox变换 + 标准化（自动寻找最优lambda）

推荐配置：
- K值/有机质: log1p_standard (偏态分布明显)
- 氮/磷: standard 或 robust (接近正态)

Author: AdvancedSpectralCNN Project
Date: 2026-01-02
Version: 2.0
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Union, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy import stats
from scipy.special import inv_boxcox
import warnings


class EnhancedLabelTransformer:
    """
    增强的标签变换器
    
    支持多种变换模式，每个target独立保存状态
    
    示例:
        >>> transformer = EnhancedLabelTransformer(mode='log1p_standard')
        >>> y_train_scaled = transformer.fit_transform(y_train)
        >>> y_pred_original = transformer.inverse_transform(y_pred_scaled)
        >>> transformer.save('y_transform_state_nitrogen.pkl')
    """
    
    def __init__(self, mode: str = 'standard', boxcox_shift: float = 1e-6):
        """
        初始化标签变换器
        
        Args:
            mode: 变换模式，可选：
                - 'standard': StandardScaler（默认）
                - 'robust': RobustScaler（对异常值鲁棒）
                - 'log1p_standard': log1p + StandardScaler（适用于正偏态）
                - 'boxcox_standard': Box-Cox + StandardScaler（自动寻优）
            boxcox_shift: Box-Cox变换的偏移量（确保正值）
        """
        valid_modes = ['standard', 'robust', 'log1p_standard', 'boxcox_standard']
        if mode not in valid_modes:
            raise ValueError(f"mode必须是 {valid_modes} 之一，当前: {mode}")
        
        self.mode = mode
        self.boxcox_shift = boxcox_shift
        self.scaler = None
        self.lambda_ = None  # Box-Cox参数
        self.offset = 0.0    # Box-Cox偏移量
        self.is_fitted = False
        
        # 统计信息（用于调试）
        self.y_min = None
        self.y_max = None
        self.y_mean = None
        self.y_std = None
    
    def fit(self, y: np.ndarray) -> 'EnhancedLabelTransformer':
        """
        拟合变换参数
        
        Args:
            y: (n_samples,) 原始标签
        
        Returns:
            self: 返回自身以支持链式调用
        """
        y = np.asarray(y).reshape(-1)
        
        # 保存原始统计信息
        self.y_min = np.min(y)
        self.y_max = np.max(y)
        self.y_mean = np.mean(y)
        self.y_std = np.std(y)
        
        if self.mode == 'standard':
            # 标准StandardScaler
            self.scaler = StandardScaler()
            self.scaler.fit(y.reshape(-1, 1))
        
        elif self.mode == 'robust':
            # RobustScaler（对异常值更鲁棒）
            self.scaler = RobustScaler()
            self.scaler.fit(y.reshape(-1, 1))
        
        elif self.mode == 'log1p_standard':
            # log1p + StandardScaler（适用于正偏态分布）
            if np.any(y < 0):
                warnings.warn(
                    f"log1p_standard需要非负值，但发现负值: min={self.y_min:.4f}，"
                    "将自动偏移到非负区间",
                    UserWarning
                )
                self.offset = abs(self.y_min) + self.boxcox_shift
            else:
                self.offset = 0.0
            
            y_shifted = y + self.offset
            y_log = np.log1p(y_shifted)
            self.scaler = StandardScaler()
            self.scaler.fit(y_log.reshape(-1, 1))
        
        elif self.mode == 'boxcox_standard':
            # Box-Cox + StandardScaler（自动寻找最优lambda）
            if np.any(y <= 0):
                # 偏移到正值区间
                self.offset = abs(self.y_min) + self.boxcox_shift
            else:
                self.offset = self.boxcox_shift
            
            y_positive = y + self.offset
            try:
                y_boxcox, self.lambda_ = stats.boxcox(y_positive)
                self.scaler = StandardScaler()
                self.scaler.fit(y_boxcox.reshape(-1, 1))
            except Exception as e:
                warnings.warn(
                    f"Box-Cox变换失败: {e}，回退到log1p_standard",
                    UserWarning
                )
                self.mode = 'log1p_standard'
                self.offset = 0.0
                return self.fit(y)  # 递归调用
        
        self.is_fitted = True
        print(f"✓ LabelTransformer已拟合: mode={self.mode}")
        print(f"  原始范围: [{self.y_min:.4f}, {self.y_max:.4f}], "
              f"均值={self.y_mean:.4f}, 标准差={self.y_std:.4f}")
        if self.mode == 'boxcox_standard':
            print(f"  Box-Cox lambda={self.lambda_:.4f}, offset={self.offset:.4f}")
        elif self.mode == 'log1p_standard' and self.offset > 0:
            print(f"  log1p offset={self.offset:.4f}")
        
        return self
    
    def transform(self, y: np.ndarray) -> np.ndarray:
        """
        转换标签
        
        Args:
            y: (n_samples,) 原始标签
        
        Returns:
            y_scaled: (n_samples,) 变换后的标签
        """
        if not self.is_fitted:
            raise ValueError("变换器未拟合，请先调用 fit()")
        
        y = np.asarray(y).reshape(-1)
        
        if self.mode == 'standard' or self.mode == 'robust':
            return self.scaler.transform(y.reshape(-1, 1)).ravel()
        
        elif self.mode == 'log1p_standard':
            y_shifted = y + self.offset
            y_log = np.log1p(y_shifted)
            return self.scaler.transform(y_log.reshape(-1, 1)).ravel()
        
        elif self.mode == 'boxcox_standard':
            y_positive = y + self.offset
            y_boxcox = stats.boxcox(y_positive, lmbda=self.lambda_)
            return self.scaler.transform(y_boxcox.reshape(-1, 1)).ravel()
    
    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """
        拟合并转换（仅用于训练集）
        
        Args:
            y: (n_samples,) 原始标签
        
        Returns:
            y_scaled: (n_samples,) 变换后的标签
        """
        self.fit(y)
        return self.transform(y)
    
    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        反向转换（预测值还原到原始尺度）
        
        Args:
            y_scaled: (n_samples,) 变换后的标签
        
        Returns:
            y_original: (n_samples,) 原始尺度的标签
        """
        if not self.is_fitted:
            raise ValueError("变换器未拟合，请先调用 fit()")
        
        y_scaled = np.asarray(y_scaled).reshape(-1, 1)
        
        if self.mode == 'standard' or self.mode == 'robust':
            return self.scaler.inverse_transform(y_scaled).ravel()
        
        elif self.mode == 'log1p_standard':
            y_log = self.scaler.inverse_transform(y_scaled).ravel()
            y_shifted = np.expm1(y_log)  # expm1 = exp(x) - 1
            return y_shifted - self.offset
        
        elif self.mode == 'boxcox_standard':
            y_boxcox = self.scaler.inverse_transform(y_scaled).ravel()
            y_positive = inv_boxcox(y_boxcox, self.lambda_)
            return y_positive - self.offset
    
    def save(self, filepath: Union[str, Path]):
        """
        保存变换器状态
        
        Args:
            filepath: 保存路径（推荐格式: 'y_transform_state_{target}.pkl'）
        """
        if not self.is_fitted:
            warnings.warn("变换器未拟合，保存的状态可能无效")
        
        state = {
            'mode': self.mode,
            'boxcox_shift': self.boxcox_shift,
            'scaler': self.scaler,
            'lambda_': self.lambda_,
            'offset': self.offset,
            'is_fitted': self.is_fitted,
            'y_min': self.y_min,
            'y_max': self.y_max,
            'y_mean': self.y_mean,
            'y_std': self.y_std
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"✓ LabelTransformer状态已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'EnhancedLabelTransformer':
        """
        加载变换器状态
        
        ⚠️ 安全警告：pickle.load() 可能导致任意代码执行。
        仅加载您自己生成的、可信的 .pkl 文件。
        不要加载来自不信任来源的文件。
        
        Args:
            filepath: 保存路径
        
        Returns:
            transformer: 加载的变换器对象
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        # 安全检查：只允许加载 .pkl 文件
        if filepath.suffix.lower() not in ['.pkl', '.pickle']:
            raise ValueError(f"不支持的文件格式: {filepath.suffix}，仅支持 .pkl/.pickle")
        
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        transformer = cls(mode=state['mode'], boxcox_shift=state['boxcox_shift'])
        transformer.scaler = state['scaler']
        transformer.lambda_ = state['lambda_']
        transformer.offset = state['offset']
        transformer.is_fitted = state['is_fitted']
        transformer.y_min = state['y_min']
        transformer.y_max = state['y_max']
        transformer.y_mean = state['y_mean']
        transformer.y_std = state['y_std']
        
        print(f"✓ LabelTransformer已从 {filepath} 加载")
        print(f"  mode={transformer.mode}, 原始范围=[{transformer.y_min:.4f}, {transformer.y_max:.4f}]")
        return transformer


def get_recommended_mode(target: str) -> str:
    """
    获取针对不同目标的推荐变换模式
    
    Args:
        target: 预测目标 ('nitrogen', 'phosphorus', 'organic_matter', 'k_values')
    
    Returns:
        mode: 推荐的变换模式
    """
    # K值和有机质通常具有正偏态分布
    if target in ['k_values', 'organic_matter']:
        return 'log1p_standard'
    
    # 氮磷含量分布相对均匀，使用Huber损失配合robust scaler
    elif target in ['nitrogen', 'phosphorus']:
        return 'robust'
    
    # 默认
    return 'standard'


if __name__ == '__main__':
    """测试增强的标签变换器"""
    print("=== 增强LabelTransformer测试 ===\n")
    
    # 生成模拟数据（正偏态分布）
    np.random.seed(42)
    y_train = np.abs(np.random.randn(100) * 20 + 50)  # 正偏态
    y_test = np.abs(np.random.randn(20) * 20 + 50)
    
    # 测试所有模式
    modes = ['standard', 'robust', 'log1p_standard', 'boxcox_standard']
    
    for mode in modes:
        print(f"\n{'='*50}")
        print(f"测试模式: {mode}")
        print('='*50)
        
        # 初始化并拟合
        transformer = EnhancedLabelTransformer(mode=mode)
        y_train_scaled = transformer.fit_transform(y_train)
        
        # 转换测试集
        y_test_scaled = transformer.transform(y_test)
        
        # 反向转换
        y_train_restored = transformer.inverse_transform(y_train_scaled)
        y_test_restored = transformer.inverse_transform(y_test_scaled)
        
        # 验证一致性
        train_error = np.abs(y_train - y_train_restored).max()
        test_error = np.abs(y_test - y_test_restored).max()
        
        print(f"\n转换后均值={np.mean(y_train_scaled):.4f}, 标准差={np.std(y_train_scaled):.4f}")
        print(f"反向转换误差: train_max={train_error:.2e}, test_max={test_error:.2e}")
        assert train_error < 1e-6, f"{mode} 训练集还原误差过大！"
        assert test_error < 1e-6, f"{mode} 测试集还原误差过大！"
        print("✓ 一致性验证通过")
        
        # 测试保存与加载
        save_path = Path(f'temp_transform_state_{mode}.pkl')
        transformer.save(save_path)
        transformer_loaded = EnhancedLabelTransformer.load(save_path)
        y_loaded = transformer_loaded.inverse_transform(y_test_scaled)
        assert np.allclose(y_loaded, y_test_restored), f"{mode} 加载后结果不一致！"
        print("✓ 保存/加载一致性验证通过")
        save_path.unlink()  # 删除临时文件
    
    # 测试推荐模式
    print(f"\n{'='*50}")
    print("推荐变换模式:")
    print('='*50)
    for target in ['nitrogen', 'phosphorus', 'organic_matter', 'k_values']:
        mode = get_recommended_mode(target)
        print(f"  {target}: {mode}")
    
    print("\n✓ 所有测试通过！")


# 为了兼容旧版本保存的模型，添加别名
LabelTransformer = EnhancedLabelTransformer

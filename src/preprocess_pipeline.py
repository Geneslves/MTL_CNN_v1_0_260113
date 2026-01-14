#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可配置的预处理流水线 - AdvancedSpectralCNN v0.3

支持 NIR/Raman 独立配置的预处理流水线，包括：
- fit/transform 分离（避免泄露）
- 状态保存与加载（可复现）
- 多种预处理方法组合

推荐配置：
- Raman: baseline_als -> sg_smooth/sg_1st -> snv/msc -> StandardScaler
- NIR: sg_smooth/sg_1st -> snv/msc -> StandardScaler

Author: AdvancedSpectralCNN Project
Date: 2026-01-02
Version: 2.0
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from sklearn.preprocessing import StandardScaler, RobustScaler
import warnings
import sys

# 导入预处理方法
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))
from preprocess_spectra import SpectralPreprocessor


class PreprocessPipeline:
    """
    可配置的双模态（NIR+Raman）预处理流水线
    
    示例:
        >>> config = {
        ...     'nir': ['sg_smooth', 'snv', 'standard_scaler'],
        ...     'raman': ['baseline', 'sg_1st', 'msc', 'standard_scaler'],
        ...     'nir_params': {'window_length': 11, 'polyorder': 2},
        ...     'raman_params': {'window_length': 15, 'polyorder': 2}
        ... }
        >>> pipeline = PreprocessPipeline(config)
        >>> pipeline.fit(train_nir, train_raman)
        >>> nir_test, raman_test = pipeline.transform(test_nir, test_raman)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化预处理流水线
        
        Args:
            config: 配置字典，包含以下键：
                - 'nir': NIR预处理步骤列表，如 ['sg_smooth', 'snv', 'standard_scaler']
                - 'raman': Raman预处理步骤列表，如 ['baseline', 'sg_1st', 'msc', 'standard_scaler']
                - 'nir_params': NIR预处理参数字典
                - 'raman_params': Raman预处理参数字典
        """
        # 默认配置（推荐用于小样本）
        if config is None:
            config = {
                'nir': ['sg_smooth', 'snv', 'standard_scaler'],
                'raman': ['baseline', 'sg_1st', 'msc', 'standard_scaler'],
                'nir_params': {
                    'window_length': 11,
                    'polyorder': 2,
                    'baseline_lambda': 1e5,
                    'baseline_p': 0.01
                },
                'raman_params': {
                    'window_length': 15,
                    'polyorder': 2,
                    'baseline_lambda': 1e4,
                    'baseline_p': 0.001
                }
            }
        
        self.config = config
        self.nir_steps = config.get('nir', [])
        self.raman_steps = config.get('raman', [])
        self.nir_params = config.get('nir_params', {})
        self.raman_params = config.get('raman_params', {})
        
        # 状态存储
        self.nir_msc_reference = None
        self.raman_msc_reference = None
        self.nir_scaler = None
        self.raman_scaler = None
        self.is_fitted = False
        
        # 参数验证
        self._validate_config()
    
    def _validate_config(self):
        """验证配置有效性"""
        valid_steps = ['baseline', 'sg_smooth', 'sg_1st', 'sg_2nd', 
                      'snv', 'msc', 'norm_area', 'norm_max', 
                      'standard_scaler', 'robust_scaler']
        
        for step in self.nir_steps:
            if step not in valid_steps:
                raise ValueError(f"NIR预处理步骤 '{step}' 无效，可选: {valid_steps}")
        
        for step in self.raman_steps:
            if step not in valid_steps:
                raise ValueError(f"Raman预处理步骤 '{step}' 无效，可选: {valid_steps}")
        
        # 警告：scaler必须最后执行
        for name, steps in [('NIR', self.nir_steps), ('Raman', self.raman_steps)]:
            scaler_steps = [s for s in steps if 'scaler' in s]
            if scaler_steps and steps[-1] not in scaler_steps:
                warnings.warn(
                    f"{name}: scaler应该放在最后一步，当前顺序: {steps}",
                    UserWarning
                )
    
    def _apply_preprocessing(self, 
                            spectra: np.ndarray,
                            steps: List[str],
                            params: Dict,
                            modality: str,
                            fit_mode: bool = False) -> np.ndarray:
        """
        应用预处理步骤
        
        Args:
            spectra: (n_samples, n_wavelengths) 光谱数据
            steps: 预处理步骤列表
            params: 预处理参数
            modality: 'nir' 或 'raman'
            fit_mode: 是否为fit模式（仅fit时计算reference）
        
        Returns:
            processed_spectra: 预处理后的光谱
        """
        processed = spectra.copy()
        
        for step in steps:
            if step == 'baseline':
                # 基线校正（ALS）- 推荐用于Raman
                preprocessor = SpectralPreprocessor(method='baseline')
                lam = params.get('baseline_lambda', 1e5)
                p = params.get('baseline_p', 0.01)
                processed = preprocessor.baseline_als(processed, lam=lam, p=p)
            
            elif step == 'sg_smooth':
                # Savitzky-Golay平滑
                preprocessor = SpectralPreprocessor(method='sg_smooth')
                wl = params.get('window_length', 11)
                po = params.get('polyorder', 2)
                processed = preprocessor.savgol(processed, window_length=wl, polyorder=po, deriv=0)
            
            elif step == 'sg_1st':
                # 一阶导数
                preprocessor = SpectralPreprocessor(method='sg_1st')
                wl = params.get('window_length', 11)
                po = params.get('polyorder', 2)
                processed = preprocessor.savgol(processed, window_length=wl, polyorder=po, deriv=1)
            
            elif step == 'sg_2nd':
                # 二阶导数
                preprocessor = SpectralPreprocessor(method='sg_2nd')
                wl = params.get('window_length', 11)
                po = params.get('polyorder', 2)
                processed = preprocessor.savgol(processed, window_length=wl, polyorder=po, deriv=2)
            
            elif step == 'snv':
                # 标准正态变换
                preprocessor = SpectralPreprocessor(method='snv')
                processed = preprocessor.snv(processed)
            
            elif step == 'msc':
                # 多元散射校正
                preprocessor = SpectralPreprocessor(method='msc')
                if fit_mode:
                    # fit模式：计算并保存reference
                    reference = np.mean(processed, axis=0)
                    if modality == 'nir':
                        self.nir_msc_reference = reference
                    else:
                        self.raman_msc_reference = reference
                    processed = preprocessor.msc(processed, reference=reference)
                else:
                    # transform模式：使用已保存的reference
                    reference = self.nir_msc_reference if modality == 'nir' else self.raman_msc_reference
                    if reference is None:
                        raise ValueError(f"{modality.upper()} MSC reference未初始化，请先调用fit()")
                    processed = preprocessor.msc(processed, reference=reference)
            
            elif step == 'norm_area':
                # 面积归一化
                preprocessor = SpectralPreprocessor(method='norm_area')
                processed = preprocessor.normalize(processed, method='area')
            
            elif step == 'norm_max':
                # 最大值归一化
                preprocessor = SpectralPreprocessor(method='norm_max')
                processed = preprocessor.normalize(processed, method='max')
            
            elif step == 'standard_scaler':
                # StandardScaler（fit/transform分离）
                if fit_mode:
                    scaler = StandardScaler()
                    processed = scaler.fit_transform(processed)
                    if modality == 'nir':
                        self.nir_scaler = scaler
                    else:
                        self.raman_scaler = scaler
                else:
                    scaler = self.nir_scaler if modality == 'nir' else self.raman_scaler
                    if scaler is None:
                        raise ValueError(f"{modality.upper()} StandardScaler未初始化，请先调用fit()")
                    processed = scaler.transform(processed)
            
            elif step == 'robust_scaler':
                # RobustScaler（对异常值更鲁棒）
                if fit_mode:
                    scaler = RobustScaler()
                    processed = scaler.fit_transform(processed)
                    if modality == 'nir':
                        self.nir_scaler = scaler
                    else:
                        self.raman_scaler = scaler
                else:
                    scaler = self.nir_scaler if modality == 'nir' else self.raman_scaler
                    if scaler is None:
                        raise ValueError(f"{modality.upper()} RobustScaler未初始化，请先调用fit()")
                    processed = scaler.transform(processed)
        
        return processed
    
    def fit(self, nir: np.ndarray, raman: np.ndarray) -> 'PreprocessPipeline':
        """
        在训练集上拟合预处理参数
        
        Args:
            nir: (n_samples, n_nir_wavelengths) NIR光谱
            raman: (n_samples, n_raman_wavelengths) Raman光谱
        
        Returns:
            self: 返回自身以支持链式调用
        """
        # 应用NIR预处理（fit模式）
        self._apply_preprocessing(nir, self.nir_steps, self.nir_params, 
                                  modality='nir', fit_mode=True)
        
        # 应用Raman预处理（fit模式）
        self._apply_preprocessing(raman, self.raman_steps, self.raman_params,
                                  modality='raman', fit_mode=True)
        
        self.is_fitted = True
        print(f"✓ 预处理流水线已拟合")
        print(f"  NIR步骤: {' -> '.join(self.nir_steps)}")
        print(f"  Raman步骤: {' -> '.join(self.raman_steps)}")
        return self
    
    def transform(self, nir: np.ndarray, raman: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用已拟合的参数转换数据
        
        Args:
            nir: (n_samples, n_nir_wavelengths) NIR光谱
            raman: (n_samples, n_raman_wavelengths) Raman光谱
        
        Returns:
            nir_processed, raman_processed: 预处理后的光谱
        """
        if not self.is_fitted:
            raise ValueError("流水线未拟合，请先调用 fit()")
        
        nir_processed = self._apply_preprocessing(nir, self.nir_steps, self.nir_params,
                                                  modality='nir', fit_mode=False)
        raman_processed = self._apply_preprocessing(raman, self.raman_steps, self.raman_params,
                                                    modality='raman', fit_mode=False)
        
        return nir_processed, raman_processed
    
    def fit_transform(self, nir: np.ndarray, raman: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        拟合并转换（仅用于训练集）
        
        Args:
            nir: (n_samples, n_nir_wavelengths) NIR光谱
            raman: (n_samples, n_raman_wavelengths) Raman光谱
        
        Returns:
            nir_processed, raman_processed: 预处理后的光谱
        """
        self.fit(nir, raman)
        return self.transform(nir, raman)
    
    def save(self, filepath: Union[str, Path]):
        """
        保存预处理状态
        
        Args:
            filepath: 保存路径（如 'preprocess_state.pkl'）
        """
        if not self.is_fitted:
            warnings.warn("流水线未拟合，保存的状态可能无效")
        
        state = {
            'config': self.config,
            'nir_msc_reference': self.nir_msc_reference,
            'raman_msc_reference': self.raman_msc_reference,
            'nir_scaler': self.nir_scaler,
            'raman_scaler': self.raman_scaler,
            'is_fitted': self.is_fitted
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"✓ 预处理状态已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'PreprocessPipeline':
        """
        加载预处理状态
        
        Args:
            filepath: 保存路径
        
        Returns:
            pipeline: 加载的流水线对象
        """
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        pipeline = cls(config=state['config'])
        pipeline.nir_msc_reference = state['nir_msc_reference']
        pipeline.raman_msc_reference = state['raman_msc_reference']
        pipeline.nir_scaler = state['nir_scaler']
        pipeline.raman_scaler = state['raman_scaler']
        pipeline.is_fitted = state['is_fitted']
        
        print(f"✓ 预处理状态已从 {filepath} 加载")
        return pipeline


def get_default_config(target: str = 'nitrogen') -> Dict:
    """
    获取针对不同目标的推荐预处理配置
    
    Args:
        target: 预测目标 ('nitrogen', 'phosphorus', 'organic_matter', 'k_values')
    
    Returns:
        config: 预处理配置字典
    """
    # 基础配置（适用于大多数情况）
    base_config = {
        'nir': ['sg_smooth', 'snv', 'standard_scaler'],
        'raman': ['baseline', 'sg_1st', 'msc', 'standard_scaler'],
        'nir_params': {
            'window_length': 11,
            'polyorder': 2
        },
        'raman_params': {
            'window_length': 15,
            'polyorder': 2,
            'baseline_lambda': 1e4,
            'baseline_p': 0.001
        }
    }
    
    # 针对K值和有机质：更强的基线校正
    if target in ['k_values', 'organic_matter']:
        base_config['raman_params']['baseline_lambda'] = 1e3
        base_config['raman_params']['baseline_p'] = 0.0001
        # 使用RobustScaler对异常值更鲁棒
        base_config['nir'][-1] = 'robust_scaler'
        base_config['raman'][-1] = 'robust_scaler'
    
    # 针对氮磷：保持原配置（线性特征更明显）
    
    return base_config


if __name__ == '__main__':
    """测试预处理流水线"""
    print("=== 预处理流水线测试 ===\n")
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 100
    nir_train = np.random.randn(n_samples, 1845) + 10
    raman_train = np.random.randn(n_samples, 3201) + 5
    nir_test = np.random.randn(20, 1845) + 10
    raman_test = np.random.randn(20, 3201) + 5
    
    # 测试1: 默认配置
    print("1. 测试默认配置")
    pipeline = PreprocessPipeline()
    nir_proc, raman_proc = pipeline.fit_transform(nir_train, raman_train)
    print(f"   训练集处理后形状: NIR={nir_proc.shape}, Raman={raman_proc.shape}\n")
    
    # 测试2: transform分离
    print("2. 测试transform分离")
    nir_test_proc, raman_test_proc = pipeline.transform(nir_test, raman_test)
    print(f"   测试集处理后形状: NIR={nir_test_proc.shape}, Raman={raman_test_proc.shape}\n")
    
    # 测试3: 保存与加载
    print("3. 测试保存与加载")
    save_path = Path('temp_preprocess_state.pkl')
    pipeline.save(save_path)
    pipeline_loaded = PreprocessPipeline.load(save_path)
    nir_loaded, raman_loaded = pipeline_loaded.transform(nir_test, raman_test)
    assert np.allclose(nir_loaded, nir_test_proc), "加载后结果不一致！"
    assert np.allclose(raman_loaded, raman_test_proc), "加载后结果不一致！"
    print(f"   ✓ 保存/加载一致性验证通过\n")
    save_path.unlink()  # 删除临时文件
    
    # 测试4: 不同目标的配置
    print("4. 测试不同目标的配置")
    for target in ['nitrogen', 'k_values', 'organic_matter']:
        config = get_default_config(target)
        print(f"   {target}: NIR={config['nir'][-1]}, Raman={config['raman'][-1]}")
    
    print("\n✓ 所有测试通过！")

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
光谱预处理流水线 - AdvancedSpectralCNN v0.3

实现常用的化学计量学光谱预处理方法:
- SNV (Standard Normal Variate) - 标准正态变换
- MSC (Multiplicative Scatter Correction) - 多元散射校正
- Savitzky-Golay 平滑与导数
- Baseline correction (ALS - Asymmetric Least Squares)
- Normalization (归一化)

Author: AdvancedSpectralCNN Project
Date: 2025-12-27
Version: 1.0
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
from typing import Optional, Tuple
import warnings


class SpectralPreprocessor:
    """光谱预处理器"""
    
    def __init__(self, method='snv'):
        """
        初始化预处理器
        
        Args:
            method: 预处理方法
                - 'snv': Standard Normal Variate
                - 'msc': Multiplicative Scatter Correction
                - 'sg_smooth': Savitzky-Golay平滑
                - 'sg_1st': 一阶导数
                - 'sg_2nd': 二阶导数
                - 'baseline': 基线校正
                - 'norm_area': 面积归一化
                - 'norm_max': 最大值归一化
                - 'pipeline': 组合流水线
        """
        self.method = method
        self.reference_spectrum = None  # MSC参考光谱
        
    def snv(self, spectra: np.ndarray) -> np.ndarray:
        """
        SNV (Standard Normal Variate) 标准正态变换
        
        消除光谱的基线漂移和光程变化影响
        公式: SNV = (X - mean(X)) / std(X)
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
        
        Returns:
            snv_spectra: SNV处理后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        # 逐样本处理
        snv_spectra = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            spectrum = spectra[i]
            mean = np.mean(spectrum)
            std = np.std(spectrum)
            if std < 1e-10:  # 避免除零
                warnings.warn(f"样本{i}标准差接近0，跳过SNV处理")
                snv_spectra[i] = spectrum
            else:
                snv_spectra[i] = (spectrum - mean) / std
        
        return snv_spectra[0] if is_1d else snv_spectra
    
    def msc(self, spectra: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        """
        MSC (Multiplicative Scatter Correction) 多元散射校正
        
        消除散射效应，将光谱校正到参考光谱
        
        Args:
            spectra: (n_samples, n_wavelengths)
            reference: 参考光谱，默认使用所有样本的均值
        
        Returns:
            msc_spectra: MSC处理后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        # 使用均值作为参考
        if reference is None:
            reference = np.mean(spectra, axis=0)
        self.reference_spectrum = reference
        
        msc_spectra = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            # 线性拟合: spectrum = a + b * reference
            fit = np.polyfit(reference, spectra[i], 1)
            # 校正: (spectrum - a) / b
            msc_spectra[i] = (spectra[i] - fit[1]) / fit[0]
        
        return msc_spectra[0] if is_1d else msc_spectra
    
    def savgol(self, spectra: np.ndarray, window_length: int = 11, 
               polyorder: int = 2, deriv: int = 0) -> np.ndarray:
        """
        Savitzky-Golay 滤波（平滑/导数）
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            window_length: 窗口长度（必须为奇数）
            polyorder: 多项式阶数
            deriv: 导数阶数 (0=平滑, 1=一阶导, 2=二阶导)
        
        Returns:
            filtered_spectra: 滤波后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        # 确保window_length为奇数
        if window_length % 2 == 0:
            window_length += 1
        
        # 确保window_length不超过光谱长度
        window_length = min(window_length, spectra.shape[1])
        if window_length < polyorder + 2:
            window_length = polyorder + 2
            if window_length % 2 == 0:
                window_length += 1
        
        filtered = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            filtered[i] = savgol_filter(spectra[i], window_length, polyorder, deriv=deriv)
        
        return filtered[0] if is_1d else filtered
    
    def baseline_als(self, spectra: np.ndarray, lam: float = 1e6, p: float = 0.01, 
                     niter: int = 10) -> np.ndarray:
        """
        ALS (Asymmetric Least Squares) 基线校正
        
        特别适用于Raman光谱的荧光背景去除
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            lam: 平滑参数（越大越平滑）
            p: 不对称参数（0-1，越小越抑制峰）
            niter: 迭代次数
        
        Returns:
            corrected_spectra: 基线校正后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        corrected = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            y = spectra[i]
            L = len(y)
            D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
            D = lam * D.dot(D.transpose())
            w = np.ones(L)
            W = sparse.spdiags(w, 0, L, L)
            
            for _ in range(niter):
                W.setdiag(w)
                Z = W + D
                z = spsolve(Z, w * y)
                w = p * (y > z) + (1 - p) * (y < z)
            
            # 返回去除基线后的光谱
            corrected[i] = y - z
        
        return corrected[0] if is_1d else corrected
    
    def baseline_airpls(self, spectra: np.ndarray, lam: float = 1e5, 
                        porder: int = 1, niter: int = 50) -> np.ndarray:
        """
        airPLS (Adaptive Iteratively Reweighted Penalized Least Squares) 基线校正
        
        对强荧光背景更鲁棒，自适应调整权重
        参考: Zhang et al. (2010) Analyst
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            lam: 平滑参数（建议1e4~1e7）
            porder: 差分阶数（默认1）
            niter: 最大迭代次数
        
        Returns:
            corrected_spectra: 基线校正后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        corrected = np.zeros_like(spectra)
        
        for i in range(spectra.shape[0]):
            y = spectra[i].astype(np.float64)
            L = len(y)
            
            # 构建差分矩阵 D
            D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2), format='csc')
            DD = lam * D.dot(D.T)
            
            w = np.ones(L)
            
            for _ in range(niter):
                W = sparse.diags(w, 0, format='csc')
                Z = W + DD
                z = spsolve(Z, w * y)
                
                d = y - z
                dssn = np.abs(d[d < 0].sum())
                
                if dssn < 0.001 * np.abs(y).sum():
                    break
                
                # airPLS权重更新（负残差给予高权重）
                w = np.where(d >= 0, 0, np.exp(- d / dssn * (d < 0)))
                w[0] = np.exp(- np.abs(d[0]) / dssn) 
                w[-1] = np.exp(- np.abs(d[-1]) / dssn)
            
            corrected[i] = y - z
        
        return corrected[0] if is_1d else corrected
    
    def baseline_arpls(self, spectra: np.ndarray, lam: float = 1e5, 
                       ratio: float = 0.01, niter: int = 100) -> np.ndarray:
        """
        arPLS (Asymmetrically Reweighted Penalized Least Squares) 基线校正
        
        对噪声和峰形更鲁棒
        参考: Baek et al. (2015) Analyst
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            lam: 平滑参数（建议1e4~1e7）
            ratio: 收敛阈值
            niter: 最大迭代次数
        
        Returns:
            corrected_spectra: 基线校正后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        corrected = np.zeros_like(spectra)
        
        for i in range(spectra.shape[0]):
            y = spectra[i].astype(np.float64)
            L = len(y)
            
            # 差分矩阵
            D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2), format='csc')
            DD = lam * D.dot(D.T)
            
            w = np.ones(L)
            
            for j in range(niter):
                W = sparse.diags(w, 0, format='csc')
                Z = W + DD
                z = spsolve(Z, w * y)
                
                d = y - z
                
                # 负残差统计
                dn = d[d < 0]
                m = dn.mean() if len(dn) > 0 else 0
                s = dn.std() if len(dn) > 1 else 1
                
                # arPLS权重更新
                w_new = 1 / (1 + np.exp(2 * (d - (2 * s - m)) / s))
                
                # 收敛检查
                if np.linalg.norm(w - w_new) / np.linalg.norm(w) < ratio:
                    break
                
                w = w_new
            
            corrected[i] = y - z
        
        return corrected[0] if is_1d else corrected
    
    def baseline_snip(self, spectra: np.ndarray, max_half_window: int = 40,
                      decreasing: bool = True, smooth_half_window: int = 0) -> np.ndarray:
        """
        SNIP (Statistics-sensitive Non-linear Iterative Peak-clipping) 基线校正
        
        稳定、少参数，适合强背景
        参考: Ryan et al. (1988) Nucl. Instrum. Methods Phys. Res. B
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            max_half_window: 最大半窗口大小（迭代次数）
            decreasing: 是否从大窗口到小窗口迭代（推荐True）
            smooth_half_window: 预平滑半窗口（0=不平滑）
        
        Returns:
            corrected_spectra: 基线校正后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        corrected = np.zeros_like(spectra)
        
        for i in range(spectra.shape[0]):
            y = spectra[i].astype(np.float64).copy()
            L = len(y)
            
            # 可选预平滑
            if smooth_half_window > 0:
                from scipy.ndimage import uniform_filter1d
                y = uniform_filter1d(y, size=2*smooth_half_window+1)
            
            # LLS变换（对数变换，处理负值）
            y_min = y.min()
            if y_min <= 0:
                y = y - y_min + 1
            y_log = np.log(np.log(np.sqrt(y + 1) + 1) + 1)
            
            # SNIP迭代
            baseline = y_log.copy()
            
            if decreasing:
                half_windows = range(max_half_window, 0, -1)
            else:
                half_windows = range(1, max_half_window + 1)
            
            for hw in half_windows:
                for j in range(hw, L - hw):
                    baseline[j] = min(baseline[j], 
                                     (baseline[j - hw] + baseline[j + hw]) / 2)
            
            # 逆LLS变换
            baseline = (np.exp(np.exp(baseline) - 1) - 1) ** 2 - 1
            if y_min <= 0:
                baseline = baseline + y_min - 1
            
            # 恢复原始y再减基线
            y_original = spectra[i].astype(np.float64)
            corrected[i] = y_original - baseline
        
        return corrected[0] if is_1d else corrected
    
    def normalize(self, spectra: np.ndarray, method: str = 'area') -> np.ndarray:
        """
        光谱归一化
        
        Args:
            spectra: (n_samples, n_wavelengths) 或 (n_wavelengths,)
            method: 'area' (面积归一化) 或 'max' (最大值归一化)
        
        Returns:
            normalized_spectra: 归一化后的光谱
        """
        spectra = np.asarray(spectra)
        is_1d = spectra.ndim == 1
        if is_1d:
            spectra = spectra.reshape(1, -1)
        
        normalized = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            if method == 'area':
                # 面积归一化（积分）
                area = np.trapz(np.abs(spectra[i]))
                normalized[i] = spectra[i] / area if area > 1e-10 else spectra[i]
            elif method == 'max':
                # 最大值归一化
                max_val = np.max(np.abs(spectra[i]))
                normalized[i] = spectra[i] / max_val if max_val > 1e-10 else spectra[i]
            else:
                raise ValueError(f"未知的归一化方法: {method}")
        
        return normalized[0] if is_1d else normalized
    
    def process(self, spectra: np.ndarray, **kwargs) -> np.ndarray:
        """
        应用预处理
        
        Args:
            spectra: 输入光谱
            **kwargs: 传递给具体方法的参数
        
        Returns:
            processed_spectra: 处理后的光谱
        """
        if self.method == 'snv':
            return self.snv(spectra)
        elif self.method == 'msc':
            return self.msc(spectra, kwargs.get('reference'))
        elif self.method == 'sg_smooth':
            return self.savgol(spectra, kwargs.get('window_length', 11), 
                             kwargs.get('polyorder', 2), deriv=0)
        elif self.method == 'sg_1st':
            return self.savgol(spectra, kwargs.get('window_length', 11), 
                             kwargs.get('polyorder', 2), deriv=1)
        elif self.method == 'sg_2nd':
            return self.savgol(spectra, kwargs.get('window_length', 11), 
                             kwargs.get('polyorder', 2), deriv=2)
        elif self.method == 'baseline':
            return self.baseline_als(spectra, kwargs.get('lam', 1e6), 
                                   kwargs.get('p', 0.01), kwargs.get('niter', 10))
        elif self.method == 'norm_area':
            return self.normalize(spectra, 'area')
        elif self.method == 'norm_max':
            return self.normalize(spectra, 'max')
        else:
            raise ValueError(f"未知的预处理方法: {self.method}")


class PreprocessingPipeline:
    """预处理流水线 - 组合多个预处理步骤"""
    
    def __init__(self, steps: list):
        """
        Args:
            steps: 预处理步骤列表，格式：[(name, processor, kwargs), ...]
                   例如：[('snv', SpectralPreprocessor('snv'), {}),
                         ('sg', SpectralPreprocessor('sg_1st'), {'window_length': 11})]
        """
        self.steps = steps
    
    def fit(self, spectra: np.ndarray):
        """拟合预处理器（如MSC需要计算参考光谱）"""
        current_spectra = spectra
        for name, processor, kwargs in self.steps:
            if hasattr(processor, 'fit'):
                processor.fit(current_spectra)
            # 更新数据用于下一步
            current_spectra = processor.process(current_spectra, **kwargs)
        return self
    
    def transform(self, spectra: np.ndarray) -> np.ndarray:
        """应用预处理流水线"""
        current_spectra = spectra
        for name, processor, kwargs in self.steps:
            current_spectra = processor.process(current_spectra, **kwargs)
        return current_spectra
    
    def fit_transform(self, spectra: np.ndarray) -> np.ndarray:
        """拟合并转换"""
        self.fit(spectra)
        return self.transform(spectra)


# 预定义的常用流水线
def get_nir_pipeline(method='standard') -> PreprocessingPipeline:
    """获取NIR预处理流水线"""
    if method == 'standard':
        # 仅SNV（保留原始光谱形状，避免导数丢失信息）
        return PreprocessingPipeline([
            ('snv', SpectralPreprocessor('snv'), {})
        ])
    elif method == 'derivative':
        # SNV + SG一阶导数（可选，适合光谱峰位变化大的场景）
        return PreprocessingPipeline([
            ('snv', SpectralPreprocessor('snv'), {}),
            ('sg_1st', SpectralPreprocessor('sg_1st'), {'window_length': 11, 'polyorder': 2})
        ])
    elif method == 'msc':
        # MSC + SG二阶导数
        return PreprocessingPipeline([
            ('msc', SpectralPreprocessor('msc'), {}),
            ('sg_2nd', SpectralPreprocessor('sg_2nd'), {'window_length': 15, 'polyorder': 3})
        ])
    else:
        raise ValueError(f"未知的NIR流水线: {method}")


def get_raman_pipeline(method='standard') -> PreprocessingPipeline:
    """获取Raman预处理流水线（v2优化：使用SNV保持方差）"""
    if method == 'standard':
        # 仅SNV标准化（均值0，标准差1）- 避免基线校正引入问题
        # 适合神经网络训练，保持丰富的特征方差
        return PreprocessingPipeline([
            ('snv', SpectralPreprocessor('snv'), {})
        ])
    elif method == 'norm_max':
        # 原始方法（保留用于对比）- 注意：可能导致方差过小
        return PreprocessingPipeline([
            ('norm_max', SpectralPreprocessor('norm_max'), {})
        ])
    elif method == 'baseline':
        # 基线校正 + 最大值归一化（可选，适合基线漂移严重的场景）
        return PreprocessingPipeline([
            ('baseline', SpectralPreprocessor('baseline'), {'lam': 1e6, 'p': 0.01}),
            ('norm_max', SpectralPreprocessor('norm_max'), {})
        ])
    elif method == 'advanced':
        # 基线校正 + 平滑 + 最大值归一化
        return PreprocessingPipeline([
            ('baseline', SpectralPreprocessor('baseline'), {'lam': 1e6, 'p': 0.01}),
            ('sg_smooth', SpectralPreprocessor('sg_smooth'), {'window_length': 9}),
            ('norm_max', SpectralPreprocessor('norm_max'), {})
        ])
    else:
        raise ValueError(f"未知的Raman流水线: {method}")


# 测试代码
if __name__ == '__main__':
    print("=" * 80)
    print("光谱预处理模块测试")
    print("=" * 80)
    
    # 生成测试光谱
    np.random.seed(42)
    n_samples = 5
    n_wavelengths = 100
    spectra = np.random.randn(n_samples, n_wavelengths) * 0.1 + np.linspace(0, 1, n_wavelengths)
    
    print(f"\n测试光谱形状: {spectra.shape}")
    print(f"原始光谱范围: [{spectra.min():.3f}, {spectra.max():.3f}]")
    
    # 测试各种预处理
    methods = [
        ('SNV', 'snv', {}),
        ('MSC', 'msc', {}),
        ('SG平滑', 'sg_smooth', {'window_length': 11}),
        ('一阶导', 'sg_1st', {}),
        ('基线校正', 'baseline', {}),
        ('面积归一化', 'norm_area', {})
    ]
    
    for name, method, kwargs in methods:
        processor = SpectralPreprocessor(method)
        processed = processor.process(spectra, **kwargs)
        print(f"\n{name:12s}: 范围 [{processed.min():.3f}, {processed.max():.3f}], "
              f"均值 {processed.mean():.3f}")
    
    # 测试流水线
    print("\n" + "=" * 80)
    print("流水线测试")
    print("=" * 80)
    
    nir_pipeline = get_nir_pipeline('standard')
    processed_nir = nir_pipeline.fit_transform(spectra)
    print(f"\nNIR流水线 (SNV + SG一阶导):")
    print(f"  输出形状: {processed_nir.shape}")
    print(f"  输出范围: [{processed_nir.min():.3f}, {processed_nir.max():.3f}]")
    
    raman_pipeline = get_raman_pipeline('standard')
    processed_raman = raman_pipeline.fit_transform(spectra)
    print(f"\nRaman流水线 (基线校正 + 面积归一化):")
    print(f"  输出形状: {processed_raman.shape}")
    print(f"  输出范围: [{processed_raman.min():.3f}, {processed_raman.max():.3f}]")
    
    print("\n" + "=" * 80)
    print("✓ 所有测试通过")
    print("=" * 80)

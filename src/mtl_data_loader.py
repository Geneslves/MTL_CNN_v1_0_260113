#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多任务数据加载器 - AM-MTL-Net

从 data/origin 目录加载原始Excel数据，实现：
1. NIR + Raman + 5任务标签（N, P, K, pH, OM）的对齐
2. 固定物理隔离测试集（20% hold-out）
3. 预处理管道（Raman基线校正 + NIR SNV）
4. 5折交叉验证数据划分
5. 每任务独立标签变换（支持 log1p/boxcox 处理偏态分布）

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# 导入预处理方法
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))
from preprocess_spectra import SpectralPreprocessor

# 导入增强标签变换器
sys.path.insert(0, str(Path(__file__).parent))
from label_transformer import EnhancedLabelTransformer


# ============ 任务配置 ============
TASK_NAMES = ['N', 'P', 'K', 'pH', 'OM']  # 固定顺序
TASK_COLUMN_MAP = {
    'N': '碱解氮\nmg/kg',
    'P': '速效磷\nmg/kg', 
    'K': '有效钾\nmg/kg',
    'pH': 'pH',
    'OM': '有机质\ng/kg'
}
TASK_DISPLAY_NAMES = {
    'N': '碱解氮 (mg/kg)',
    'P': '速效磷 (mg/kg)',
    'K': '有效钾 (mg/kg)',
    'pH': 'pH值',
    'OM': '有机质 (g/kg)'
}


class MTLSpectralDataset(Dataset):
    """多任务光谱数据集"""
    
    def __init__(self, 
                 nir_data: np.ndarray, 
                 raman_data: np.ndarray, 
                 labels: np.ndarray,
                 task_names: List[str] = None):
        """
        Args:
            nir_data: NIR光谱数据 (N, L_nir)
            raman_data: Raman光谱数据 (N, L_raman)
            labels: 5维标签 (N, 5) - 固定顺序 [N, P, K, pH, OM]
            task_names: 任务名称列表
        """
        self.nir_data = torch.FloatTensor(nir_data)
        self.raman_data = torch.FloatTensor(raman_data)
        self.labels = torch.FloatTensor(labels)
        self.task_names = task_names or TASK_NAMES
        
        assert self.labels.shape[1] == len(self.task_names), \
            f"标签维度 {self.labels.shape[1]} != 任务数 {len(self.task_names)}"
    
    def __len__(self):
        return len(self.nir_data)
    
    def __getitem__(self, idx):
        nir = self.nir_data[idx].unsqueeze(0)  # (1, L_nir)
        raman = self.raman_data[idx].unsqueeze(0)  # (1, L_raman)
        label = self.labels[idx]  # (5,)
        return nir, raman, label


class MTLDataLoader:
    """多任务数据加载器"""
    
    def __init__(self,
                 origin_dir: str = 'data/origin',
                 nir_file: str = '855_NIR_Data_Export_Average.xlsx',
                 raman_file: str = 'merged_data_avg_Raman.xlsx',
                 labels_file: str = '855_labels.xlsx',
                 preprocess_config: Dict = None,
                 test_ratio: float = 0.2,
                 random_state: int = 42):
        """
        Args:
            origin_dir: 原始数据目录
            nir_file: NIR数据文件名
            raman_file: Raman数据文件名
            labels_file: 标签文件名
            preprocess_config: 预处理配置
            test_ratio: 测试集比例
            random_state: 随机种子
        """
        self.origin_dir = Path(origin_dir)
        self.nir_file = nir_file
        self.raman_file = raman_file
        self.labels_file = labels_file
        self.test_ratio = test_ratio
        self.random_state = random_state
        
        # 默认预处理配置（推荐稳态配置）
        self.preprocess_config = preprocess_config or {
            'raman': {
                'baseline_method': 'airPLS',  # 基线校正方法
                'baseline_lambda': 1e6,
                'baseline_p': 0.01,
                'normalize': 'l2',  # L2归一化
                'roi': [400, 1800],  # 指纹区ROI
                'sg_smooth': True,
                'sg_window': 15,
                'sg_poly': 2,
            },
            'nir': {
                'crop': None,  # 波段裁剪 [start_cm, end_cm]
                'snv': True,  # SNV散射校正
                'sg_deriv': 1,  # SG一阶导数
                'sg_window': 15,
                'sg_poly': 2,
            }
        }
        
        # 数据缓存
        self._raw_data = None
        self._processed_data = None
        self._scalers = {}  # 标签标准化器
        
    def load_raw_data(self) -> Dict:
        """加载原始Excel数据并对齐"""
        print("=" * 80)
        print("加载原始数据 (data/origin)")
        print("=" * 80)
        
        # 加载NIR
        nir_path = self.origin_dir / self.nir_file
        nir_df = pd.read_excel(nir_path)
        nir_ids = nir_df.iloc[:, 0].astype(str).str.strip().values
        nir_wavenumbers = nir_df.columns[1:].to_numpy(dtype=np.float32)
        nir_spectra = nir_df.iloc[:, 1:].values.astype(np.float32)
        print(f"✓ NIR: {nir_spectra.shape[0]} 样本, {nir_spectra.shape[1]} 波长点")
        print(f"  波数范围: {nir_wavenumbers.min():.1f} - {nir_wavenumbers.max():.1f} cm⁻¹")
        
        # 加载Raman
        raman_path = self.origin_dir / self.raman_file
        raman_df = pd.read_excel(raman_path)
        raman_ids = raman_df.iloc[:, 0].astype(str).str.strip().values
        raman_wavenumbers = raman_df.columns[1:].to_numpy(dtype=np.float32)
        raman_spectra = raman_df.iloc[:, 1:].values.astype(np.float32)
        print(f"✓ Raman: {raman_spectra.shape[0]} 样本, {raman_spectra.shape[1]} 波长点")
        print(f"  波数范围: {raman_wavenumbers.min():.1f} - {raman_wavenumbers.max():.1f} cm⁻¹")
        
        # 加载标签
        labels_path = self.origin_dir / self.labels_file
        labels_df = pd.read_excel(labels_path)
        label_ids = labels_df['序号'].astype(str).str.strip().values
        
        # 提取5个任务的标签
        labels_dict = {}
        for task_name in TASK_NAMES:
            col_name = TASK_COLUMN_MAP[task_name]
            if col_name in labels_df.columns:
                labels_dict[task_name] = pd.to_numeric(
                    labels_df[col_name], errors='coerce'
                ).values.astype(np.float32)
            else:
                raise ValueError(f"标签列 '{col_name}' 不存在于 {labels_file}")
        
        print(f"✓ 标签: {len(label_ids)} 样本, {len(TASK_NAMES)} 任务")
        for task in TASK_NAMES:
            vals = labels_dict[task]
            valid = ~np.isnan(vals)
            print(f"  {task}: 范围 [{vals[valid].min():.2f}, {vals[valid].max():.2f}], "
                  f"缺失 {(~valid).sum()}")
        
        # 对齐三个数据源
        common_ids = set(nir_ids) & set(raman_ids) & set(label_ids)
        common_ids = sorted(common_ids, key=lambda x: int(x) if x.isdigit() else x)
        
        print(f"\n✓ 样本对齐:")
        print(f"  NIR: {len(nir_ids)}, Raman: {len(raman_ids)}, Labels: {len(label_ids)}")
        print(f"  交集: {len(common_ids)} 样本")
        
        # 按交集重排
        nir_idx_map = {id_: i for i, id_ in enumerate(nir_ids)}
        raman_idx_map = {id_: i for i, id_ in enumerate(raman_ids)}
        label_idx_map = {id_: i for i, id_ in enumerate(label_ids)}
        
        aligned_nir = np.stack([nir_spectra[nir_idx_map[id_]] for id_ in common_ids])
        aligned_raman = np.stack([raman_spectra[raman_idx_map[id_]] for id_ in common_ids])
        
        # 构建5维标签矩阵
        aligned_labels = np.zeros((len(common_ids), len(TASK_NAMES)), dtype=np.float32)
        for i, task_name in enumerate(TASK_NAMES):
            aligned_labels[:, i] = np.array([
                labels_dict[task_name][label_idx_map[id_]] for id_ in common_ids
            ])
        
        # 处理缺失值（用中位数填充）
        for i in range(aligned_labels.shape[1]):
            mask = np.isnan(aligned_labels[:, i])
            if mask.any():
                median_val = np.nanmedian(aligned_labels[:, i])
                aligned_labels[mask, i] = median_val
                print(f"  ⚠️  {TASK_NAMES[i]}: 用中位数 {median_val:.2f} 填充 {mask.sum()} 个缺失值")
        
        # 填充光谱缺失值
        aligned_nir = np.nan_to_num(aligned_nir, nan=0.0)
        aligned_raman = np.nan_to_num(aligned_raman, nan=0.0)
        
        self._raw_data = {
            'nir': aligned_nir,
            'raman': aligned_raman,
            'labels': aligned_labels,
            'sample_ids': np.array(common_ids),
            'nir_wavenumbers': nir_wavenumbers,
            'raman_wavenumbers': raman_wavenumbers,
            'task_names': TASK_NAMES
        }
        
        return self._raw_data
    
    def preprocess_spectra(self, nir: np.ndarray, raman: np.ndarray,
                           raman_wavenumbers: np.ndarray = None,
                           fit_mode: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        预处理光谱数据
        
        Args:
            nir: NIR光谱 (N, L_nir)
            raman: Raman光谱 (N, L_raman)
            raman_wavenumbers: Raman波数轴（用于ROI裁剪）
            fit_mode: 是否为fit模式（用于MSC参考谱等）
        
        Returns:
            (processed_nir, processed_raman)
        """
        cfg_nir = self.preprocess_config.get('nir', {})
        cfg_raman = self.preprocess_config.get('raman', {})
        preprocessor = SpectralPreprocessor()
        
        # ========== Raman预处理 ==========
        processed_raman = raman.copy()
        
        # 1. ROI裁剪（指纹区）
        roi = cfg_raman.get('roi')
        if roi and raman_wavenumbers is not None:
            roi_start, roi_end = roi
            mask = (raman_wavenumbers >= roi_start) & (raman_wavenumbers <= roi_end)
            processed_raman = processed_raman[:, mask]
            if fit_mode:
                self._raman_roi_mask = mask
                print(f"  Raman ROI: {roi_start}-{roi_end} cm⁻¹, {mask.sum()} 点")
        elif hasattr(self, '_raman_roi_mask'):
            processed_raman = processed_raman[:, self._raman_roi_mask]
        
        # 2. 基线校正（去荧光）- 支持多种方法
        baseline_method = cfg_raman.get('baseline_method', 'ALS').lower()
        baseline_lambda = cfg_raman.get('baseline_lambda', 1e6)
        baseline_p = cfg_raman.get('baseline_p', 0.01)
        
        if baseline_method in ['als', 'baseline_als']:
            processed_raman = preprocessor.baseline_als(
                processed_raman, lam=baseline_lambda, p=baseline_p
            )
            method_name = 'ALS'
        elif baseline_method in ['airpls', 'air_pls']:
            processed_raman = preprocessor.baseline_airpls(
                processed_raman, lam=baseline_lambda
            )
            method_name = 'airPLS'
        elif baseline_method in ['arpls', 'ar_pls']:
            processed_raman = preprocessor.baseline_arpls(
                processed_raman, lam=baseline_lambda
            )
            method_name = 'arPLS'
        elif baseline_method in ['snip']:
            max_hw = cfg_raman.get('snip_max_half_window', 40)
            processed_raman = preprocessor.baseline_snip(
                processed_raman, max_half_window=max_hw
            )
            method_name = 'SNIP'
        else:
            # 默认使用ALS
            processed_raman = preprocessor.baseline_als(
                processed_raman, lam=baseline_lambda, p=baseline_p
            )
            method_name = 'ALS (default)'
        
        if fit_mode:
            print(f"  Raman 基线校正: {method_name}, λ={baseline_lambda:.0e}")
        
        # 3. SG平滑
        if cfg_raman.get('sg_smooth', False):
            sg_window = cfg_raman.get('sg_window', 15)
            sg_poly = cfg_raman.get('sg_poly', 2)
            processed_raman = preprocessor.savgol(
                processed_raman, window_length=sg_window, polyorder=sg_poly, deriv=0
            )
        
        # 4. L2归一化
        norm_method = cfg_raman.get('normalize', 'l2')
        if norm_method == 'l2':
            norms = np.linalg.norm(processed_raman, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-10, None)  # 避免除零
            processed_raman = processed_raman / norms
        elif norm_method == 'area':
            areas = np.abs(processed_raman).sum(axis=1, keepdims=True)
            areas = np.clip(areas, 1e-10, None)
            processed_raman = processed_raman / areas
        
        # ========== NIR预处理 ==========
        processed_nir = nir.copy()
        
        # 1. SNV散射校正
        if cfg_nir.get('snv', True):
            processed_nir = preprocessor.snv(processed_nir)
            if fit_mode:
                print(f"  NIR SNV: 应用")
        
        # 2. SG导数
        sg_deriv = cfg_nir.get('sg_deriv', 0)
        if sg_deriv > 0:
            sg_window = cfg_nir.get('sg_window', 15)
            sg_poly = cfg_nir.get('sg_poly', 2)
            processed_nir = preprocessor.savgol(
                processed_nir, window_length=sg_window, polyorder=sg_poly, deriv=sg_deriv
            )
            if fit_mode:
                print(f"  NIR SG: window={sg_window}, poly={sg_poly}, deriv={sg_deriv}")
        
        return processed_nir, processed_raman
    
    def split_train_test(self, 
                         stratify_task: str = None) -> Tuple[Dict, Dict]:
        """
        划分训练集和测试集（固定物理隔离）
        
        Args:
            stratify_task: 用于分层抽样的任务名（可选）
        
        Returns:
            (train_data, test_data)
        """
        if self._raw_data is None:
            self.load_raw_data()
        
        data = self._raw_data
        n_samples = len(data['sample_ids'])
        indices = np.arange(n_samples)
        
        # 分层抽样（可选）
        stratify = None
        if stratify_task and stratify_task in TASK_NAMES:
            task_idx = TASK_NAMES.index(stratify_task)
            # 将连续值分箱用于分层
            stratify = pd.qcut(data['labels'][:, task_idx], q=5, labels=False, duplicates='drop')
        
        train_idx, test_idx = train_test_split(
            indices,
            test_size=self.test_ratio,
            random_state=self.random_state,
            stratify=stratify
        )
        
        print(f"\n✓ 数据划分 (test_ratio={self.test_ratio}):")
        print(f"  训练集: {len(train_idx)} 样本")
        print(f"  测试集: {len(test_idx)} 样本")
        
        train_data = {
            'nir': data['nir'][train_idx],
            'raman': data['raman'][train_idx],
            'labels': data['labels'][train_idx],
            'sample_ids': data['sample_ids'][train_idx],
            'indices': train_idx
        }
        test_data = {
            'nir': data['nir'][test_idx],
            'raman': data['raman'][test_idx],
            'labels': data['labels'][test_idx],
            'sample_ids': data['sample_ids'][test_idx],
            'indices': test_idx
        }
        
        return train_data, test_data
    
    def create_cv_splits(self, 
                         train_data: Dict,
                         n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        创建K折交叉验证划分
        
        Args:
            train_data: 训练数据字典
            n_splits: 折数
        
        Returns:
            List of (train_indices, val_indices)
        """
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        n_samples = len(train_data['sample_ids'])
        
        splits = []
        for fold, (train_idx, val_idx) in enumerate(kfold.split(np.arange(n_samples))):
            splits.append((train_idx, val_idx))
            print(f"  Fold {fold+1}: train={len(train_idx)}, val={len(val_idx)}")
        
        return splits
    
    def fit_label_scalers(self, 
                          labels: np.ndarray,
                          transform_config: Dict[str, str] = None) -> Dict[str, any]:
        """
        拟合标签变换器（在训练集上）
        
        支持每任务独立变换模式：
        - standard: 标准化（默认）
        - robust: 鲁棒标准化
        - log1p_standard: log1p + 标准化（适合P/K偏态分布）
        - boxcox_standard: Box-Cox + 标准化
        
        Args:
            labels: 训练集标签 (N, 5)
            transform_config: 每任务变换配置，如 {'P': 'log1p_standard', 'K': 'log1p_standard'}
        
        Returns:
            变换器字典 {task_name: transformer}
        """
        # 默认配置：P/K使用log1p，其他使用standard
        default_config = {
            'N': 'standard',
            'P': 'log1p_standard',  # P偏态明显
            'K': 'log1p_standard',  # K偏态明显
            'pH': 'standard',
            'OM': 'standard'
        }
        
        if transform_config:
            default_config.update(transform_config)
        
        self._scalers = {}
        self._transform_modes = {}
        
        print("\n标签变换配置:")
        for i, task_name in enumerate(TASK_NAMES):
            mode = default_config.get(task_name, 'standard')
            self._transform_modes[task_name] = mode
            
            if mode in ['log1p_standard', 'boxcox_standard', 'robust']:
                # 使用 EnhancedLabelTransformer
                transformer = EnhancedLabelTransformer(mode=mode)
                transformer.fit(labels[:, i])
                self._scalers[task_name] = transformer
                print(f"  {task_name}: {mode} (min={labels[:, i].min():.2f}, max={labels[:, i].max():.2f})")
            else:
                # 使用 StandardScaler
                scaler = StandardScaler()
                scaler.fit(labels[:, i:i+1])
                self._scalers[task_name] = scaler
                print(f"  {task_name}: standard (μ={labels[:, i].mean():.2f}, σ={labels[:, i].std():.2f})")
        
        return self._scalers
    
    def transform_labels(self, labels: np.ndarray) -> np.ndarray:
        """变换标签"""
        if not self._scalers:
            raise ValueError("请先调用 fit_label_scalers")
        
        scaled = np.zeros_like(labels)
        for i, task_name in enumerate(TASK_NAMES):
            transformer = self._scalers[task_name]
            if isinstance(transformer, EnhancedLabelTransformer):
                scaled[:, i] = transformer.transform(labels[:, i])
            else:
                scaled[:, i] = transformer.transform(labels[:, i:i+1]).ravel()
        return scaled
    
    def inverse_transform_labels(self, scaled_labels: np.ndarray) -> np.ndarray:
        """反变换标签"""
        if not self._scalers:
            raise ValueError("请先调用 fit_label_scalers")
        
        labels = np.zeros_like(scaled_labels)
        for i, task_name in enumerate(TASK_NAMES):
            transformer = self._scalers[task_name]
            if isinstance(transformer, EnhancedLabelTransformer):
                labels[:, i] = transformer.inverse_transform(scaled_labels[:, i])
            else:
                labels[:, i] = transformer.inverse_transform(
                    scaled_labels[:, i:i+1]
                ).ravel()
        return labels
    
    def get_scaler_state(self, task_name: str) -> Dict:
        """获取单个任务的 scaler 状态（用于保存到 checkpoint）"""
        transformer = self._scalers.get(task_name)
        if transformer is None:
            return {}
        
        if isinstance(transformer, EnhancedLabelTransformer):
            return {
                'type': 'enhanced',
                'mode': transformer.mode,
                'mean': float(transformer.scaler.mean_[0]),
                'scale': float(transformer.scaler.scale_[0]),
                'offset': float(transformer.offset),
                'lambda': float(transformer.lambda_) if transformer.lambda_ is not None else None
            }
        else:
            return {
                'type': 'standard',
                'mode': 'standard',
                'mean': float(transformer.mean_[0]),
                'scale': float(transformer.scale_[0])
            }
    
    def create_dataloader(self,
                          nir: np.ndarray,
                          raman: np.ndarray, 
                          labels: np.ndarray,
                          batch_size: int = 32,
                          shuffle: bool = True) -> DataLoader:
        """创建PyTorch DataLoader"""
        dataset = MTLSpectralDataset(nir, raman, labels, TASK_NAMES)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True
        )
    
    def get_task_info(self) -> Dict:
        """获取任务信息"""
        return {
            'task_names': TASK_NAMES,
            'task_column_map': TASK_COLUMN_MAP,
            'task_display_names': TASK_DISPLAY_NAMES,
            'num_tasks': len(TASK_NAMES)
        }


def compute_label_correlations(labels: np.ndarray, 
                                task_names: List[str] = None) -> pd.DataFrame:
    """
    计算标签之间的Pearson相关系数矩阵
    
    Args:
        labels: (N, 5) 标签矩阵
        task_names: 任务名称
    
    Returns:
        相关系数DataFrame
    """
    task_names = task_names or TASK_NAMES
    df = pd.DataFrame(labels, columns=task_names)
    return df.corr(method='pearson')


if __name__ == '__main__':
    # 测试数据加载
    print("=" * 80)
    print("MTL数据加载器测试")
    print("=" * 80)
    
    loader = MTLDataLoader(origin_dir='data/origin')
    raw_data = loader.load_raw_data()
    
    # 划分训练/测试
    train_data, test_data = loader.split_train_test()
    
    # 预处理
    print("\n预处理光谱...")
    train_nir, train_raman = loader.preprocess_spectra(
        train_data['nir'], train_data['raman'],
        raw_data['raman_wavenumbers'], fit_mode=True
    )
    test_nir, test_raman = loader.preprocess_spectra(
        test_data['nir'], test_data['raman']
    )
    
    print(f"\n预处理后形状:")
    print(f"  Train NIR: {train_nir.shape}, Raman: {train_raman.shape}")
    print(f"  Test NIR: {test_nir.shape}, Raman: {test_raman.shape}")
    
    # 标签相关性
    print("\n标签相关系数矩阵:")
    corr = compute_label_correlations(raw_data['labels'])
    print(corr.round(3).to_string())
    
    # 创建DataLoader
    loader.fit_label_scalers(train_data['labels'])
    train_labels_scaled = loader.transform_labels(train_data['labels'])
    
    dataloader = loader.create_dataloader(train_nir, train_raman, train_labels_scaled)
    
    # 测试迭代
    for nir_batch, raman_batch, label_batch in dataloader:
        print(f"\nBatch shapes:")
        print(f"  NIR: {nir_batch.shape}")
        print(f"  Raman: {raman_batch.shape}")
        print(f"  Labels: {label_batch.shape}")
        break
    
    print("\n✓ 数据加载器测试通过!")

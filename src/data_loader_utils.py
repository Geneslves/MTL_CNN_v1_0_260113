#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据加载工具模块

提供从原始Excel到增强Dataset的完整数据流
兼容旧的SpectralAugmentation和新的DualSpectralAugDataset
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


def load_raw_excel_data(
    raw_dir: Path = Path('data/raw'),
    nir_file: str = 'NIRraw.xlsx',
    raman_file: str = 'Ramanraw.xlsx',
    labels_file: str = 'labels.xlsx'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载原始Excel文件
    
    参数:
        raw_dir: 原始数据目录
        nir_file: NIR文件名
        raman_file: Raman文件名
        labels_file: 标签文件名
    
    返回:
        (nir_df, raman_df, labels_df)
    """
    raw_dir = Path(raw_dir)
    
    nir_df = pd.read_excel(raw_dir / nir_file)
    raman_df = pd.read_excel(raw_dir / raman_file)
    labels_df = pd.read_excel(raw_dir / labels_file)
    
    return nir_df, raman_df, labels_df


def extract_spectra_and_labels(
    nir_df: pd.DataFrame,
    raman_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    target_columns: Dict[str, int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """
    从原始DataFrame提取光谱、波数轴和标签
    
    数据结构:
        - NIR/Raman第一行（索引0）是实际样本数据，列名是波数
        - 第一列是"化验室编号"
        - NIR波数：降序 (11542→3946 cm⁻¹)
        - Raman波数：升序 (200→3400 cm⁻¹)
    
    参数:
        nir_df: NIR DataFrame
        raman_df: Raman DataFrame
        labels_df: Labels DataFrame
        target_columns: 标签列索引字典 {'nitrogen': 12, 'phosphorus': 13, ...}
    
    返回:
        (X_nir, X_raman, x_nir, x_raman, labels_dict, sample_ids)
        X_nir: NIR光谱 (N, L_nir)
        X_raman: Raman光谱 (N, L_raman)
        x_nir: NIR波数轴 (L_nir,) - 降序
        x_raman: Raman波数轴 (L_raman,) - 升序
        labels_dict: 标签字典 {'nitrogen': (N,), 'phosphorus': (N,), ...}
        sample_ids: 样本ID (N,)
    """
    if target_columns is None:
        target_columns = {
            'nitrogen': 12,
            'phosphorus': 13,
            'k_values': 14,
            'organic_matter': 15
        }
    
    # 提取样本ID
    nir_ids = nir_df.iloc[:, 0].astype(str).str.strip().values
    raman_ids = raman_df.iloc[:, 0].astype(str).str.strip().values
    
    # Labels的ID列（labels.xlsx中列名是"化验室编号"）
    label_ids = labels_df['化验室编号'].astype(str).str.strip().values
    
    # 提取波数轴（列名，跳过第一列"化验室编号"）
    x_nir = nir_df.columns[1:].to_numpy(np.float32)  # 降序
    x_raman = raman_df.columns[1:].to_numpy(np.float32)  # 升序
    
    # 提取光谱数据（跳过第一列ID）
    X_nir_df = nir_df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    X_raman_df = raman_df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    
    # 提取标签（使用中文列名映射）
    label_col_map = {
        'nitrogen': 'N',
        'phosphorus': 'P',
        'k_values': 'K',
        'organic_matter': 'OM'
    }
    
    labels_dict = {}
    for name, col_idx in target_columns.items():
        # 优先使用中文列名
        col_name = label_col_map.get(name, col_idx)
        if isinstance(col_name, str) and col_name in labels_df.columns:
            labels_dict[name] = pd.to_numeric(labels_df[col_name], errors='coerce').values
        elif isinstance(col_idx, int) and col_idx < labels_df.shape[1]:
            labels_dict[name] = pd.to_numeric(labels_df.iloc[:, col_idx], errors='coerce').values
        else:
            raise ValueError(f"标签列 {name} 找不到（尝试列名'{col_name}'和索引{col_idx}）")
    
    # 构建带ID索引的DataFrame
    X_nir_indexed = pd.DataFrame(X_nir_df.values, index=nir_ids)
    X_raman_indexed = pd.DataFrame(X_raman_df.values, index=raman_ids)
    
    labels_indexed = pd.DataFrame(labels_dict, index=label_ids)
    
    # 取交集对齐
    common_ids = set(X_nir_indexed.index) & set(X_raman_indexed.index) & set(labels_indexed.index)
    common_ids = sorted(common_ids)
    
    if len(common_ids) == 0:
        raise ValueError("三个数据源没有共同的样本ID！")
    
    # 按common_ids重排
    X_nir = X_nir_indexed.loc[common_ids].values.astype(np.float32)
    X_raman = X_raman_indexed.loc[common_ids].values.astype(np.float32)
    labels_aligned = labels_indexed.loc[common_ids]
    
    # 更新labels_dict为对齐后的数据
    for name in labels_dict.keys():
        labels_dict[name] = labels_aligned[name].values.astype(np.float32)
    
    sample_ids = np.array(common_ids)
    
    # 处理缺失值（用列均值填充）
    X_nir = pd.DataFrame(X_nir).fillna(pd.DataFrame(X_nir).mean()).values.astype(np.float32)
    X_raman = pd.DataFrame(X_raman).fillna(pd.DataFrame(X_raman).mean()).values.astype(np.float32)
    
    return X_nir, X_raman, x_nir, x_raman, labels_dict, sample_ids


def prepare_dual_spectral_data(
    raw_dir: Path = Path('data/raw'),
    target: str = 'nitrogen'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    准备双光谱数据，适配DualSpectralAugDataset
    
    参数:
        raw_dir: 原始数据目录
        target: 目标标签 ('nitrogen', 'phosphorus', 'k_values', 'organic_matter')
    
    返回:
        (X_nir, X_raman, x_nir, x_raman, y, sample_ids)
    """
    # 加载原始数据
    nir_df, raman_df, labels_df = load_raw_excel_data(raw_dir)
    
    # 提取光谱和标签
    X_nir, X_raman, x_nir, x_raman, labels_dict, sample_ids = extract_spectra_and_labels(
        nir_df, raman_df, labels_df
    )
    
    # 提取目标标签
    if target not in labels_dict:
        raise ValueError(f"目标标签 '{target}' 不存在，可选: {list(labels_dict.keys())}")
    
    y = labels_dict[target]
    
    return X_nir, X_raman, x_nir, x_raman, y, sample_ids


def verify_data_alignment(
    X_nir: np.ndarray,
    X_raman: np.ndarray,
    y: np.ndarray,
    sample_ids: np.ndarray
) -> None:
    """
    验证数据对齐一致性
    
    参数:
        X_nir: NIR光谱 (N, L_nir)
        X_raman: Raman光谱 (N, L_raman)
        y: 标签 (N,)
        sample_ids: 样本ID (N,)
    """
    N = X_nir.shape[0]
    
    assert X_raman.shape[0] == N, f"Raman样本数 {X_raman.shape[0]} != NIR样本数 {N}"
    assert y.shape[0] == N, f"标签数 {y.shape[0]} != 样本数 {N}"
    assert sample_ids.shape[0] == N, f"ID数 {sample_ids.shape[0]} != 样本数 {N}"
    
    print(f"✓ 数据对齐验证通过:")
    print(f"  样本数: {N}")
    print(f"  NIR维度: {X_nir.shape[1]}")
    print(f"  Raman维度: {X_raman.shape[1]}")
    
    # 处理标签中的nan
    valid_y = y[~np.isnan(y)]
    if len(valid_y) > 0:
        print(f"  标签范围: [{valid_y.min():.2f}, {valid_y.max():.2f}], 有效样本 {len(valid_y)}/{len(y)}")
    else:
        print(f"  标签: 全部为nan！")
    
    print(f"  样本ID前3: {sample_ids[:3].tolist()}")


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == '__main__':
    """
    演示数据加载流程
    """
    print("="*80)
    print("数据加载工具演示")
    print("="*80)
    
    # 方法1：直接准备数据
    print("\n方法1: 直接准备双光谱数据")
    X_nir, X_raman, x_nir, x_raman, y, sample_ids = prepare_dual_spectral_data(
        raw_dir=Path('data/raw'),
        target='nitrogen'
    )
    
    verify_data_alignment(X_nir, X_raman, y, sample_ids)
    
    print(f"\n波数轴信息:")
    print(f"  NIR波数轴: {x_nir[0]:.2f} → {x_nir[-1]:.2f} cm⁻¹ (降序)")
    print(f"  Raman波数轴: {x_raman[0]:.2f} → {x_raman[-1]:.2f} cm⁻¹ (升序)")
    
    # 方法2：分步加载
    print("\n方法2: 分步加载数据")
    nir_df, raman_df, labels_df = load_raw_excel_data()
    print(f"  NIR DataFrame shape: {nir_df.shape}")
    print(f"  Raman DataFrame shape: {raman_df.shape}")
    print(f"  Labels DataFrame shape: {labels_df.shape}")
    
    X_nir2, X_raman2, x_nir2, x_raman2, labels_dict, sample_ids2 = extract_spectra_and_labels(
        nir_df, raman_df, labels_df
    )
    
    print(f"\n提取结果:")
    print(f"  标签类型: {list(labels_dict.keys())}")
    for name, values in labels_dict.items():
        valid_values = values[~np.isnan(values)]
        if len(valid_values) > 0:
            print(f"  {name}: 范围 [{valid_values.min():.2f}, {valid_values.max():.2f}], 有效样本 {len(valid_values)}/{len(values)}")
        else:
            print(f"  {name}: 全部为nan！")
    
    print("\n" + "="*80)
    print("✓ 数据加载工具测试通过！")
    print("="*80)

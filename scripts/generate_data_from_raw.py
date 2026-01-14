#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从原始Excel文件生成训练数据
将 data/raw 中的 Excel 文件转换为 data/processed 中的 .npy 文件
"""

import sys
import io
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Ensure UTF-8 output on Windows consoles to avoid encoding errors
if sys.platform == 'win32':
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)
        kernel32.SetConsoleCP(65001)
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 导入预处理模块
from scripts.preprocess_spectra import get_nir_pipeline, get_raman_pipeline


def _make_stratify_labels(y: np.ndarray, q_primary: int = 5, q_fallback: int = 3) -> np.ndarray:
    """Create stratify labels via quantile bins with a fallback."""
    y = np.asarray(y)
    try:
        return np.asarray(pd.qcut(y, q=q_primary, labels=False, duplicates='drop'))
    except Exception:
        return np.asarray(pd.qcut(y, q=q_fallback, labels=False, duplicates='drop'))


def _compute_combined_score(labels: dict) -> np.ndarray:
    """Compute a combined (0-1 normalized) score across components for stratification."""
    keys = ['nitrogen', 'phosphorus', 'k_values', 'organic_matter']
    n = len(labels['nitrogen'])
    combined = np.zeros(n, dtype=np.float64)
    for key in keys:
        y = np.asarray(labels[key], dtype=np.float64)
        y_min = np.nanmin(y)
        y_max = np.nanmax(y)
        denom = (y_max - y_min) if (y_max - y_min) != 0 else 1.0
        combined += (y - y_min) / denom
    return combined


def _find_good_split(
    n_samples: int,
    stratify_labels,
    y_focus,
    test_size: float,
    random_state: int,
    max_attempts: int = 200,
):
    """Try multiple seeds to find a split where y_focus(test) is within y_focus(train) if provided."""
    indices = np.arange(n_samples)
    best = None
    best_coverage = -1e9

    for attempt in range(max_attempts):
        rs = random_state + attempt
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=rs,
            shuffle=True,
            stratify=stratify_labels if stratify_labels is not None else None,
        )

        if y_focus is None:
            return train_idx, test_idx

        y_train = y_focus[train_idx]
        y_test = y_focus[test_idx]
        train_min, train_max = float(np.min(y_train)), float(np.max(y_train))
        test_min, test_max = float(np.min(y_test)), float(np.max(y_test))

        in_range = (test_min >= train_min) and (test_max <= train_max)

        # Coverage score: penalize how far test range exceeds train range.
        span = max(train_max - train_min, 1e-12)
        coverage = 1.0
        if test_min < train_min:
            coverage -= (train_min - test_min) / span
        if test_max > train_max:
            coverage -= (test_max - train_max) / span

        if coverage > best_coverage:
            best_coverage = coverage
            best = (train_idx, test_idx, rs, train_min, train_max, test_min, test_max)

        if in_range:
            return train_idx, test_idx

    if best is None:
        # Should never happen, but keep a safe fallback.
        train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state, shuffle=True)
        return train_idx, test_idx

    train_idx, test_idx, rs, train_min, train_max, test_min, test_max = best
    print(
        f"⚠️ 未找到完全满足范围约束的划分，使用最佳方案: "
        f"seed={rs}, 覆盖率≈{best_coverage:.2%}, "
        f"train[{train_min:.2f},{train_max:.2f}] test[{test_min:.2f},{test_max:.2f}]"
    )
    return train_idx, test_idx

def load_raw_excel_data():
    """加载原始Excel数据"""
    print("=" * 80)
    print("步骤1: 加载原始Excel数据")
    print("=" * 80)
    
    raw_dir = Path("data/raw")
    
    # 检查文件是否存在
    required_files = {
        'NIRraw.xlsx': 'NIR光谱数据',
        'Ramanraw.xlsx': 'Raman光谱数据',
        'labels.xlsx': 'K值标签'
    }
    
    for filename, desc in required_files.items():
        filepath = raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"❌ 缺少文件: {filepath}")
        print(f"✓ 发现文件: {filename} ({desc})")
    
    print("\n正在读取Excel文件...")
    
    # 读取NIR数据
    print("  - 读取 NIRraw.xlsx...")
    nir_df = pd.read_excel(raw_dir / 'NIRraw.xlsx', engine='openpyxl', header=None)
    print(f"    原始形状: {nir_df.shape}")
    
    # 读取Raman数据
    print("  - 读取 Ramanraw.xlsx...")
    raman_df = pd.read_excel(raw_dir / 'Ramanraw.xlsx', engine='openpyxl', header=None)
    print(f"    原始形状: {raman_df.shape}")
    
    # 读取标签数据
    print("  - 读取 labels.xlsx...")
    labels_df = pd.read_excel(raw_dir / 'labels.xlsx', engine='openpyxl', header=None)
    print(f"    原始形状: {labels_df.shape}")
    
    return nir_df, raman_df, labels_df


def process_data(nir_df, raman_df, labels_df):
    """处理和清洗数据 - 使用样本ID严格对齐"""
    print("\n" + "=" * 80)
    print("步骤2: 数据处理与清洗（基于样本ID对齐）")
    print("=" * 80)
    
    print("\n原始数据形状:")
    print(f"  NIR原始:    {nir_df.shape}")
    print(f"  Raman原始:  {raman_df.shape}")
    print(f"  Labels原始: {labels_df.shape}")
    
    # ===== 第1步：提取样本ID =====
    print("\n【关键】提取样本ID进行对齐...")
    
    # NIR和Raman的第0列包含样本ID（从第2行开始，第1行是波长）
    nir_ids = nir_df.iloc[1:, 0].astype(str).str.strip().values
    raman_ids = raman_df.iloc[1:, 0].astype(str).str.strip().values
    
    # Labels的第11列包含样本ID（从第2行开始，第1行是标题）
    # 根据实际数据结构，labels的第一列（索引0）可能也是ID，需要确认
    # 这里假设第11列是ID，如需调整请修改索引
    if labels_df.shape[1] >= 12:
        label_ids = labels_df.iloc[1:, 11].astype(str).str.strip().values
    else:
        # 如果列数不足，尝试第0列
        print("  ⚠️ Labels列数<12，尝试使用第0列作为ID")
        label_ids = labels_df.iloc[1:, 0].astype(str).str.strip().values
    
    print(f"  NIR样本ID数量:    {len(nir_ids)} (前3个: {nir_ids[:3].tolist()})")
    print(f"  Raman样本ID数量:  {len(raman_ids)} (前3个: {raman_ids[:3].tolist()})")
    print(f"  Labels样本ID数量: {len(label_ids)} (前3个: {label_ids[:3].tolist()})")
    
    # ===== 第2步：提取光谱数据和标签（未对齐） =====
    print("\n提取光谱数据（跳过第一行波长和第一列ID）...")
    nir_spectral = nir_df.iloc[1:, 1:].apply(pd.to_numeric, errors='coerce')
    raman_spectral = raman_df.iloc[1:, 1:].apply(pd.to_numeric, errors='coerce')
    
    print("\n提取标签数据（从列12-15）...")
    labels_values = labels_df.iloc[1:, :]
    labels_numeric = labels_values.apply(pd.to_numeric, errors='coerce')
    
    if labels_numeric.shape[1] >= 16:
        nitrogen_raw = labels_numeric.iloc[:, 12].values
        phosphorus_raw = labels_numeric.iloc[:, 13].values
        k_values_raw = labels_numeric.iloc[:, 14].values
        organic_matter_raw = labels_numeric.iloc[:, 15].values
    else:
        raise ValueError(f"❌ Labels文件列数不足 (需要至少16列，实际{labels_numeric.shape[1]}列)")
    
    # ===== 第3步：构建带ID索引的DataFrame =====
    print("\n构建带ID索引的DataFrame...")
    nir_df_indexed = pd.DataFrame(nir_spectral.values, index=nir_ids)
    raman_df_indexed = pd.DataFrame(raman_spectral.values, index=raman_ids)
    labels_df_indexed = pd.DataFrame({
        'nitrogen': nitrogen_raw,
        'phosphorus': phosphorus_raw,
        'k_values': k_values_raw,
        'organic_matter': organic_matter_raw
    }, index=label_ids)
    
    # ===== 第4步：取交集对齐 =====
    print("\n【核心对齐】取三个数据源的样本ID交集...")
    nir_set = set(nir_ids)
    raman_set = set(raman_ids)
    label_set = set(label_ids)

    # 交集按 labels.xlsx 的顺序保留，避免 set 打乱顺序
    common_ids = [sid for sid in label_ids if sid in nir_set and sid in raman_set]
    nir_only = sorted(nir_set - raman_set - label_set)
    raman_only = sorted(raman_set - nir_set - label_set)
    label_only = sorted(label_set - nir_set - raman_set)

    print(f"  NIR唯一ID数:    {len(nir_set)}")
    print(f"  Raman唯一ID数:  {len(raman_set)}")
    print(f"  Labels唯一ID数: {len(label_set)}")
    print(f"  → 交集ID数:     {len(common_ids)}")
    if nir_only:
        print(f"  NIR独有ID: {len(nir_only)} (前5个: {nir_only[:5]})")
    if raman_only:
        print(f"  Raman独有ID: {len(raman_only)} (前5个: {raman_only[:5]})")
    if label_only:
        print(f"  Labels独有ID: {len(label_only)} (前5个: {label_only[:5]})")

    if len(common_ids) == 0:
        raise ValueError("❌ 三个数据源没有共同的样本ID！请检查ID列是否正确。")
    
    # ===== 第5步：按common_ids重排 =====
    print("\n按交集ID重排数据...")
    nir_aligned = nir_df_indexed.loc[common_ids].values
    raman_aligned = raman_df_indexed.loc[common_ids].values
    labels_aligned = labels_df_indexed.loc[common_ids]
    
    nitrogen = labels_aligned['nitrogen'].values
    phosphorus = labels_aligned['phosphorus'].values
    k_values = labels_aligned['k_values'].values
    organic_matter = labels_aligned['organic_matter'].values
    
    # ===== 第6步：对齐一致性断言 =====
    print("\n【严格断言】验证对齐一致性...")
    aligned_ids = np.array(common_ids)
    
    # 确保所有数据长度一致
    assert nir_aligned.shape[0] == len(aligned_ids), "NIR样本数与ID数不一致"
    assert raman_aligned.shape[0] == len(aligned_ids), "Raman样本数与ID数不一致"
    assert len(nitrogen) == len(aligned_ids), "Nitrogen样本数与ID数不一致"
    assert len(phosphorus) == len(aligned_ids), "Phosphorus样本数与ID数不一致"
    assert len(k_values) == len(aligned_ids), "K样本数与ID数不一致"
    assert len(organic_matter) == len(aligned_ids), "OM样本数与ID数不一致"
    
    print("  ✓ 所有数据长度一致性检查通过")
    
    # ===== 第7步：处理缺失值 =====
    print("\n处理缺失值...")
    # 光谱数据填充列均值
    nir_df_filled = pd.DataFrame(nir_aligned).fillna(pd.DataFrame(nir_aligned).mean())
    raman_df_filled = pd.DataFrame(raman_aligned).fillna(pd.DataFrame(raman_aligned).mean())
    
    nir_array = nir_df_filled.values
    raman_array = raman_df_filled.values
    
    # ===== 第8步：移除包含NaN/Inf的样本 =====
    print("\n移除包含NaN/Inf的样本...")
    valid_mask = (
        ~np.isnan(nir_array).any(axis=1) &
        ~np.isnan(raman_array).any(axis=1) &
        ~np.isnan(nitrogen) & ~np.isinf(nitrogen) &
        ~np.isnan(phosphorus) & ~np.isinf(phosphorus) &
        ~np.isnan(k_values) & ~np.isinf(k_values) &
        ~np.isnan(organic_matter) & ~np.isinf(organic_matter)
    )
    
    nir_array = nir_array[valid_mask]
    raman_array = raman_array[valid_mask]
    nitrogen = nitrogen[valid_mask]
    phosphorus = phosphorus[valid_mask]
    k_values = k_values[valid_mask]
    organic_matter = organic_matter[valid_mask]
    sample_ids = aligned_ids[valid_mask]  # 保留对应的ID
    
    print(f"  移除前: {len(aligned_ids)} 个样本")
    print(f"  移除后: {len(sample_ids)} 个样本")
    print(f"  移除数量: {len(aligned_ids) - len(sample_ids)}")
    
    # ===== 第9步：最终验证 =====
    print(f"\n【最终数据形状】")
    print(f"  样本ID:     {sample_ids.shape}")
    print(f"  NIR:        {nir_array.shape}")
    print(f"  Raman:      {raman_array.shape}")
    print(f"  氮(N):      {nitrogen.shape}")
    print(f"  磷(P):      {phosphorus.shape}")
    print(f"  钾(K):      {k_values.shape}")
    print(f"  有机质(OM): {organic_matter.shape}")
    
    print(f"\n【成分统计】")
    print(f"  氮(N):      范围 [{nitrogen.min():.2f}, {nitrogen.max():.2f}], 均值 {nitrogen.mean():.2f} ± {nitrogen.std():.2f}")
    print(f"  磷(P):      范围 [{phosphorus.min():.2f}, {phosphorus.max():.2f}], 均值 {phosphorus.mean():.2f} ± {phosphorus.std():.2f}")
    print(f"  钾(K):      范围 [{k_values.min():.2f}, {k_values.max():.2f}], 均值 {k_values.mean():.2f} ± {k_values.std():.2f}")
    print(f"  有机质(OM): 范围 [{organic_matter.min():.2f}, {organic_matter.max():.2f}], 均值 {organic_matter.mean():.2f} ± {organic_matter.std():.2f}")
    
    print("\n✅ 基于样本ID的严格对齐完成！")
    
    return nir_array, raman_array, nitrogen, phosphorus, k_values, organic_matter, sample_ids


def split_and_save_data(
    nir_array,
    raman_array,
    nitrogen,
    phosphorus,
    k_values,
    organic_matter,
    sample_ids,  # 新增参数
    test_size=0.2,
    random_state=42,
    stratify_by: str = 'combined',
    focus_component: str = 'nitrogen',
):
    """划分训练集和测试集，并保存为.npy文件（包含样本ID）"""
    print("\n" + "=" * 80)
    print("步骤3: 划分数据集并保存（含样本ID）")
    print("=" * 80)
    
    # 创建输出目录
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 划分训练集和测试集
    print(f"\n划分比例: 训练集 {int((1-test_size)*100)}% / 测试集 {int(test_size*100)}%")
    print(f"随机种子: {random_state}")

    labels_dict = {
        'nitrogen': np.asarray(nitrogen),
        'phosphorus': np.asarray(phosphorus),
        'k_values': np.asarray(k_values),
        'organic_matter': np.asarray(organic_matter),
    }

    stratify_labels = None
    stratify_by = (stratify_by or 'none').lower()
    if stratify_by in ('none', 'random'):
        print("✓ 使用随机划分（不分层）")
    elif stratify_by in labels_dict:
        print(f"✓ 使用分层划分：按 {stratify_by} 的分位数分层")
        stratify_labels = _make_stratify_labels(labels_dict[stratify_by])
    elif stratify_by == 'combined':
        print("✓ 使用分层划分：按四成分综合得分分层")
        combined_score = _compute_combined_score(labels_dict)
        stratify_labels = _make_stratify_labels(combined_score)
    else:
        print(f"⚠️ 未知 stratify_by={stratify_by}，回退为随机划分")

    y_focus = labels_dict.get((focus_component or '').lower())
    if y_focus is not None:
        print(f"✓ 重点范围约束：尽量保证测试集 {focus_component} 落在训练集范围内")
    else:
        print("⚠️ 未找到 focus_component，对范围不做约束")

    train_idx, test_idx = _find_good_split(
        n_samples=len(k_values),
        stratify_labels=stratify_labels,
        y_focus=y_focus,
        test_size=test_size,
        random_state=random_state,
        max_attempts=200,
    )
    
    # 分割光谱数据
    train_nir = nir_array[train_idx]
    test_nir = nir_array[test_idx]
    train_raman = raman_array[train_idx]
    test_raman = raman_array[test_idx]
    
    # 分割所有成分标签
    train_nitrogen = nitrogen[train_idx]
    test_nitrogen = nitrogen[test_idx]
    train_phosphorus = phosphorus[train_idx]
    test_phosphorus = phosphorus[test_idx]
    train_k = k_values[train_idx]
    test_k = k_values[test_idx]
    train_organic_matter = organic_matter[train_idx]
    test_organic_matter = organic_matter[test_idx]
    
    # 【新增】分割样本ID
    train_ids = sample_ids[train_idx]
    test_ids = sample_ids[test_idx]
    
    print(f"\n✓ 训练集: {len(train_k)} 个样本")
    print(f"✓ 测试集: {len(test_k)} 个样本")
    
    # 【新增】验证ID一致性
    print("\n【ID一致性验证】")
    print(f"  训练ID数量: {len(train_ids)} (前3个: {train_ids[:3].tolist()})")
    print(f"  测试ID数量: {len(test_ids)} (前3个: {test_ids[:3].tolist()})")
    assert len(train_ids) == len(train_k), "训练集ID数量与样本数不一致"
    assert len(test_ids) == len(test_k), "测试集ID数量与样本数不一致"
    assert len(set(train_ids) & set(test_ids)) == 0, "训练集和测试集ID有重叠！"
    print("  ✓ ID一致性检查通过，训练/测试集无ID重叠")

    # 打印关键成分的范围（用于快速判断是否存在超范围外推）
    focus_component = (focus_component or '').lower()
    if focus_component in labels_dict:
        y_tr = labels_dict[focus_component][train_idx]
        y_te = labels_dict[focus_component][test_idx]
        print(
            f"\n【{focus_component} 范围检查】"
            f"\n  训练集范围: [{y_tr.min():.2f}, {y_tr.max():.2f}]"
            f"\n  测试集范围: [{y_te.min():.2f}, {y_te.max():.2f}]"
        )
    
    # ===== 【新增】光谱预处理 =====
    print("\n" + "=" * 80)
    print("光谱预处理（SNV + Savitzky-Golay + 基线校正）")
    print("=" * 80)
    
    # 创建预处理流水线
    nir_pipeline = get_nir_pipeline('standard')
    raman_pipeline = get_raman_pipeline('standard')
    
    print("\nNIR预处理流水线:")
    print("  1. SNV（标准正态变量变换）")
    print("  → 保留原始光谱形状，仅标准化")
    
    print("\nRaman预处理流水线:")
    print("  1. 最大值归一化")
    print("  → 简单归一化，避免复杂处理")
    
    # 应用预处理
    print("\n应用预处理...")
    print(f"  处理前NIR范围: [{train_nir.min():.4f}, {train_nir.max():.4f}]")
    print(f"  处理前Raman范围: [{train_raman.min():.4f}, {train_raman.max():.4f}]")
    
    # 【关键修复】在预处理前先转换为float64，避免int运算导致精度损失
    train_nir = train_nir.astype(np.float64)
    test_nir = test_nir.astype(np.float64)
    train_raman = train_raman.astype(np.float64)
    test_raman = test_raman.astype(np.float64)
    
    # 在训练集上fit，然后transform训练集和测试集
    train_nir_processed = nir_pipeline.fit_transform(train_nir)
    test_nir_processed = nir_pipeline.transform(test_nir)
    
    train_raman_processed = raman_pipeline.fit_transform(train_raman)
    test_raman_processed = raman_pipeline.transform(test_raman)
    
    print(f"  处理后NIR范围: [{train_nir_processed.min():.4f}, {train_nir_processed.max():.4f}]")
    print(f"  处理后Raman范围: [{train_raman_processed.min():.4f}, {train_raman_processed.max():.4f}]")
    
    # 【调试】检查预处理后的Raman数据质量
    print(f"  [DEBUG] Raman预处理后立即检查:")
    print(f"    dtype={train_raman_processed.dtype}")
    print(f"    独特值={len(np.unique(train_raman_processed.flatten()))}")
    print(f"    前10个值={train_raman_processed[0, :10]}")
    
    # 验证数据类型和质量
    assert train_nir_processed.dtype == np.float64, f"NIR应为float64，实际{train_nir_processed.dtype}"
    assert train_raman_processed.dtype == np.float64, f"Raman应为float64，实际{train_raman_processed.dtype}"
    
    # 验证Raman数据未被二值化
    raman_unique = len(np.unique(train_raman_processed.flatten()))
    if raman_unique < 100:
        print(f"  ⚠️  警告: Raman独特值过少({raman_unique})，可能存在数据质量问题")
    else:
        print(f"  ✓ Raman数据质量正常(独特值={raman_unique}, std={train_raman_processed.std():.3f})")
    
    print("  ✓ 预处理完成")
    
    # 保存数据（使用预处理后的光谱）
    print("\n保存数据文件...")
    files_to_save = [
        # 预处理后的光谱数据
        ('train_nir_spectra.npy', train_nir_processed, '训练NIR光谱（预处理）'),
        ('train_raman_spectra.npy', train_raman_processed, '训练Raman光谱（预处理）'),
        ('test_nir_spectra.npy', test_nir_processed, '测试NIR光谱（预处理）'),
        ('test_raman_spectra.npy', test_raman_processed, '测试Raman光谱（预处理）'),
        # 原始光谱（可选保存）
        ('train_nir_spectra_raw.npy', train_nir, '训练NIR光谱（原始）'),
        ('train_raman_spectra_raw.npy', train_raman, '训练Raman光谱（原始）'),
        ('test_nir_spectra_raw.npy', test_nir, '测试NIR光谱（原始）'),
        ('test_raman_spectra_raw.npy', test_raman, '测试Raman光谱（原始）'),
        # 所有成分标签
        ('train_nitrogen.npy', train_nitrogen, '训练氮(N)'),
        ('train_phosphorus.npy', train_phosphorus, '训练磷(P)'),
        ('train_k_values.npy', train_k, '训练钾(K)'),
        ('train_organic_matter.npy', train_organic_matter, '训练有机质(OM)'),
        ('test_nitrogen.npy', test_nitrogen, '测试氮(N)'),
        ('test_phosphorus.npy', test_phosphorus, '测试磷(P)'),
        ('test_k_values.npy', test_k, '测试钾(K)'),
        ('test_organic_matter.npy', test_organic_matter, '测试有机质(OM)'),
        # 样本ID
        ('sample_ids.npy', sample_ids, '全量样本ID'),
        ('train_ids.npy', train_ids, '训练样本ID'),
        ('test_ids.npy', test_ids, '测试样本ID'),
    ]
    
    for filename, data, desc in files_to_save:
        filepath = output_dir / filename
        np.save(filepath, data)
        size_mb = filepath.stat().st_size / 1024 / 1024
        print(f"  ✓ {desc:20s}: {filepath.name:30s} ({data.shape}, {size_mb:.2f}MB)")

    # 额外保存CSV格式的全量样本ID，便于人工排查
    sample_ids_csv = output_dir / "sample_ids.csv"
    pd.DataFrame({'sample_id': sample_ids}).to_csv(sample_ids_csv, index=False, encoding='utf-8')
    print(f"  ✓ 全量样本ID CSV:   {sample_ids_csv.name:30s} ({len(sample_ids)} 行)")
    
    print("\n✅ 数据保存完成（含预处理光谱和原始光谱，可对比效果）")
    
    # 返回预处理后的数据
    return (train_nir_processed, train_raman_processed, train_nitrogen, train_phosphorus, train_k, train_organic_matter,
            test_nir_processed, test_raman_processed, test_nitrogen, test_phosphorus, test_k, test_organic_matter,
            train_ids, test_ids)


def verify_generated_data(output_dir):
    """验证生成的数据"""
    print("\n" + "=" * 80)
    print("步骤4: 验证生成的数据")
    print("=" * 80)
    
    output_dir = Path(output_dir)
    
    required_files = [
        'train_nir_spectra.npy',
        'train_raman_spectra.npy',
        'train_nitrogen.npy',
        'train_phosphorus.npy',
        'train_k_values.npy',
        'train_organic_matter.npy',
        'test_nir_spectra.npy',
        'test_raman_spectra.npy',
        'test_nitrogen.npy',
        'test_phosphorus.npy',
        'test_k_values.npy',
        'test_organic_matter.npy',
        'sample_ids.npy',
        'train_ids.npy',  # 新增
        'test_ids.npy',   # 新增
    ]
    
    print("\n检查文件完整性...")
    all_exist = True
    for filename in required_files:
        filepath = output_dir / filename
        if filepath.exists():
            data = np.load(filepath)
            print(f"  ✓ {filename:30s}: {data.shape}")
        else:
            print(f"  ❌ {filename:30s}: 不存在")
            all_exist = False
    
    if all_exist:
        print("\n✅ 所有数据文件生成成功！")
        print("\n现在可以运行训练了:")
        print("  python src/cross_validation_training.py")
        print("或使用管理工具:")
        print("  python manage.py train")
    else:
        print("\n❌ 部分文件生成失败，请检查错误信息")
    
    return all_exist


def main():
    """主函数"""
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "从原始Excel生成训练数据" + " " * 28 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    try:
        # 1. 加载原始数据
        nir_df, raman_df, labels_df = load_raw_excel_data()
        
        # 2. 处理数据（返回sample_ids）
        nir_array, raman_array, nitrogen, phosphorus, k_values, organic_matter, sample_ids = process_data(nir_df, raman_df, labels_df)
        
        # 3. 划分并保存（传入sample_ids）
        split_and_save_data(nir_array, raman_array, nitrogen, phosphorus, k_values, organic_matter, sample_ids)
        
        # 4. 验证
        verify_generated_data("data/processed")
        
        print("\n" + "=" * 80)
        print("数据生成完成！")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

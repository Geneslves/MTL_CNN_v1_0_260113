#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
光谱数据可视化脚本

可视化原始数据和预处理后的数据：
1. NIR原始光谱 vs 预处理后光谱
2. Raman原始光谱 vs 预处理后光谱
3. 标签分布直方图

Author: AM-MTL-Net Project
Date: 2026-01-13
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'scripts'))

from mtl_data_loader import MTLDataLoader, TASK_NAMES, TASK_DISPLAY_NAMES


def plot_spectra_comparison(raw_spectra: np.ndarray, 
                            processed_spectra: np.ndarray,
                            wavenumbers: np.ndarray,
                            title: str,
                            xlabel: str = "波数 (cm⁻¹)",
                            n_samples: int = 50,
                            figsize: tuple = (14, 10)):
    """
    绘制原始与预处理光谱对比图
    
    Args:
        raw_spectra: 原始光谱 (N, L)
        processed_spectra: 预处理后光谱 (N, L')
        wavenumbers: 原始波数轴
        title: 图标题
        xlabel: X轴标签
        n_samples: 绘制样本数量
        figsize: 图像尺寸
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 随机选择样本
    np.random.seed(42)
    indices = np.random.choice(len(raw_spectra), min(n_samples, len(raw_spectra)), replace=False)
    
    # 颜色映射
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    
    # 1. 原始光谱 - 全部样本
    ax1 = axes[0, 0]
    for i, idx in enumerate(indices):
        ax1.plot(wavenumbers, raw_spectra[idx], alpha=0.5, linewidth=0.5, color=colors[i])
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("强度 (a.u.)")
    ax1.set_title(f"{title} - 原始光谱 ({n_samples}条)")
    ax1.grid(True, alpha=0.3)
    
    # 2. 原始光谱 - 均值±标准差
    ax2 = axes[0, 1]
    mean_raw = np.mean(raw_spectra, axis=0)
    std_raw = np.std(raw_spectra, axis=0)
    ax2.plot(wavenumbers, mean_raw, 'b-', linewidth=1.5, label='均值')
    ax2.fill_between(wavenumbers, mean_raw - std_raw, mean_raw + std_raw, 
                     alpha=0.3, color='blue', label='±1σ')
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("强度 (a.u.)")
    ax2.set_title(f"{title} - 原始光谱 (均值±标准差)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 处理预处理后的波数轴（可能裁剪过）
    if processed_spectra.shape[1] != len(wavenumbers):
        # Raman可能经过ROI裁剪
        proc_wavenumbers = np.linspace(wavenumbers.min(), wavenumbers.max(), 
                                        processed_spectra.shape[1])
    else:
        proc_wavenumbers = wavenumbers
    
    # 3. 预处理后光谱 - 全部样本
    ax3 = axes[1, 0]
    for i, idx in enumerate(indices):
        if idx < len(processed_spectra):
            ax3.plot(proc_wavenumbers, processed_spectra[idx], 
                     alpha=0.5, linewidth=0.5, color=colors[i])
    ax3.set_xlabel(xlabel)
    ax3.set_ylabel("强度 (标准化)")
    ax3.set_title(f"{title} - 预处理后光谱 ({n_samples}条)")
    ax3.grid(True, alpha=0.3)
    
    # 4. 预处理后光谱 - 均值±标准差
    ax4 = axes[1, 1]
    mean_proc = np.mean(processed_spectra, axis=0)
    std_proc = np.std(processed_spectra, axis=0)
    ax4.plot(proc_wavenumbers, mean_proc, 'r-', linewidth=1.5, label='均值')
    ax4.fill_between(proc_wavenumbers, mean_proc - std_proc, mean_proc + std_proc,
                     alpha=0.3, color='red', label='±1σ')
    ax4.set_xlabel(xlabel)
    ax4.set_ylabel("强度 (标准化)")
    ax4.set_title(f"{title} - 预处理后光谱 (均值±标准差)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_label_distribution(labels: np.ndarray, 
                           task_names: list = None,
                           figsize: tuple = (15, 10)):
    """
    绘制标签分布直方图
    
    Args:
        labels: 标签矩阵 (N, 5)
        task_names: 任务名称列表
        figsize: 图像尺寸
    """
    task_names = task_names or TASK_NAMES
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()
    
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12']
    
    for i, task in enumerate(task_names):
        ax = axes[i]
        data = labels[:, i]
        
        # 绘制直方图
        ax.hist(data, bins=30, color=colors[i], alpha=0.7, edgecolor='black')
        
        # 添加统计信息
        mean = np.mean(data)
        std = np.std(data)
        median = np.median(data)
        
        ax.axvline(mean, color='red', linestyle='--', linewidth=2, label=f'均值: {mean:.2f}')
        ax.axvline(median, color='blue', linestyle=':', linewidth=2, label=f'中位数: {median:.2f}')
        
        display_name = TASK_DISPLAY_NAMES.get(task, task)
        ax.set_xlabel(display_name)
        ax.set_ylabel("样本数")
        ax.set_title(f"{display_name}\n(σ={std:.2f}, 范围=[{data.min():.1f}, {data.max():.1f}])")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    for i in range(len(task_names), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle("五个预测目标的分布", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_correlation_matrix(labels: np.ndarray,
                           task_names: list = None,
                           figsize: tuple = (8, 6)):
    """
    绘制标签相关性矩阵热力图
    
    Args:
        labels: 标签矩阵 (N, 5)
        task_names: 任务名称列表
        figsize: 图像尺寸
    """
    task_names = task_names or TASK_NAMES
    
    # 计算Pearson相关系数
    corr_matrix = np.corrcoef(labels.T)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Pearson相关系数')
    
    # 设置刻度
    ax.set_xticks(range(len(task_names)))
    ax.set_yticks(range(len(task_names)))
    ax.set_xticklabels(task_names)
    ax.set_yticklabels(task_names)
    
    # 添加数值标签
    for i in range(len(task_names)):
        for j in range(len(task_names)):
            text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                          ha='center', va='center', 
                          color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black',
                          fontsize=12, fontweight='bold')
    
    ax.set_title('标签相关性矩阵', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_sample_spectra_detail(raw_nir: np.ndarray,
                               raw_raman: np.ndarray,
                               proc_nir: np.ndarray,
                               proc_raman: np.ndarray,
                               nir_wavenumbers: np.ndarray,
                               raman_wavenumbers: np.ndarray,
                               sample_idx: int = 0,
                               figsize: tuple = (14, 8)):
    """
    绘制单个样本的详细光谱对比
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 处理Raman预处理后的波数轴
    if proc_raman.shape[1] != len(raman_wavenumbers):
        proc_raman_wn = np.linspace(400, 1800, proc_raman.shape[1])  # ROI区间
    else:
        proc_raman_wn = raman_wavenumbers
    
    # NIR原始
    axes[0, 0].plot(nir_wavenumbers, raw_nir[sample_idx], 'b-', linewidth=1)
    axes[0, 0].set_xlabel('波数 (cm⁻¹)')
    axes[0, 0].set_ylabel('强度 (a.u.)')
    axes[0, 0].set_title(f'NIR原始光谱 (样本 #{sample_idx+1})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # NIR预处理后
    axes[0, 1].plot(nir_wavenumbers, proc_nir[sample_idx], 'r-', linewidth=1)
    axes[0, 1].set_xlabel('波数 (cm⁻¹)')
    axes[0, 1].set_ylabel('强度 (标准化)')
    axes[0, 1].set_title(f'NIR预处理后 (SNV + SG一阶导数)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Raman原始
    axes[1, 0].plot(raman_wavenumbers, raw_raman[sample_idx], 'g-', linewidth=1)
    axes[1, 0].set_xlabel('波数 (cm⁻¹)')
    axes[1, 0].set_ylabel('强度 (a.u.)')
    axes[1, 0].set_title(f'Raman原始光谱 (样本 #{sample_idx+1})')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Raman预处理后
    axes[1, 1].plot(proc_raman_wn, proc_raman[sample_idx], 'm-', linewidth=1)
    axes[1, 1].set_xlabel('波数 (cm⁻¹)')
    axes[1, 1].set_ylabel('强度 (标准化)')
    axes[1, 1].set_title(f'Raman预处理后 (airPLS基线校正 + 指纹区ROI)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'样本 #{sample_idx+1} 光谱详细对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def main():
    """主函数：生成所有可视化图"""
    print("=" * 80)
    print("光谱数据可视化")
    print("=" * 80)
    
    # 创建输出目录
    output_dir = project_root / 'results' / 'visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化数据加载器
    loader = MTLDataLoader(origin_dir='data/origin')
    
    # 加载原始数据
    print("\n加载原始数据...")
    raw_data = loader.load_raw_data()
    
    raw_nir = raw_data['nir']
    raw_raman = raw_data['raman']
    labels = raw_data['labels']
    nir_wavenumbers = raw_data['nir_wavenumbers']
    raman_wavenumbers = raw_data['raman_wavenumbers']
    
    print(f"\n原始数据形状:")
    print(f"  NIR: {raw_nir.shape}")
    print(f"  Raman: {raw_raman.shape}")
    print(f"  Labels: {labels.shape}")
    
    # 预处理光谱
    print("\n预处理光谱...")
    proc_nir, proc_raman = loader.preprocess_spectra(
        raw_nir, raw_raman, 
        raman_wavenumbers=raman_wavenumbers,
        fit_mode=True
    )
    
    print(f"\n预处理后数据形状:")
    print(f"  NIR: {proc_nir.shape}")
    print(f"  Raman: {proc_raman.shape}")
    
    # ============ 生成可视化图 ============
    
    print("\n生成可视化图...")
    
    # 1. NIR光谱对比
    print("  绘制NIR光谱对比图...")
    fig_nir = plot_spectra_comparison(
        raw_nir, proc_nir, nir_wavenumbers,
        title="NIR (近红外光谱)",
        n_samples=50
    )
    fig_nir.savefig(output_dir / 'nir_spectra_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig_nir)
    
    # 2. Raman光谱对比
    print("  绘制Raman光谱对比图...")
    fig_raman = plot_spectra_comparison(
        raw_raman, proc_raman, raman_wavenumbers,
        title="Raman (拉曼光谱)",
        n_samples=50
    )
    fig_raman.savefig(output_dir / 'raman_spectra_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig_raman)
    
    # 3. 标签分布
    print("  绘制标签分布图...")
    fig_labels = plot_label_distribution(labels)
    fig_labels.savefig(output_dir / 'label_distribution.png', dpi=150, bbox_inches='tight')
    plt.close(fig_labels)
    
    # 4. 相关性矩阵
    print("  绘制标签相关性矩阵...")
    fig_corr = plot_correlation_matrix(labels)
    fig_corr.savefig(output_dir / 'label_correlation.png', dpi=150, bbox_inches='tight')
    plt.close(fig_corr)
    
    # 5. 单样本详细对比（3个典型样本）
    print("  绘制典型样本详细对比...")
    for sample_idx in [0, len(raw_nir)//2, len(raw_nir)-1]:
        fig_detail = plot_sample_spectra_detail(
            raw_nir, raw_raman, proc_nir, proc_raman,
            nir_wavenumbers, raman_wavenumbers,
            sample_idx=sample_idx
        )
        fig_detail.savefig(output_dir / f'sample_{sample_idx+1}_detail.png', 
                          dpi=150, bbox_inches='tight')
        plt.close(fig_detail)
    
    print(f"\n✓ 所有可视化图已保存到: {output_dir}")
    print(f"\n生成的文件:")
    for f in sorted(output_dir.glob('*.png')):
        print(f"  - {f.name}")
    
    return output_dir


if __name__ == '__main__':
    main()

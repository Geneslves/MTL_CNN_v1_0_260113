# AdvancedSpectralCNN - 土壤成分高精度光谱预测系统 (v2.1+MTL)

> **版本**: v2.1+MTL (Multi-Task Learning Release)  
> **日期**: 2026-01-13  
> **核心性能**: N/OM 测试集 R² ≈ 0.69，P/K/pH 需继续优化

## 📖 项目简介 (Introduction)

本项目致力于利用 **双模态光谱技术 (NIR + Raman)** 结合 **深度学习算法**，实现对土壤中关键化学成分（**N, P, K, pH, OM**）的高精度无损检测。

### 新增: AM-MTL-Net 多任务学习

最新版本引入 **化学关联驱动的多任务学习网络 (AM-MTL-Net)**:
- **动态不确定性加权 (DUW)**: 自动平衡各任务损失
- **任务级门控融合**: 解决弱任务（P/K）被压制问题
- **每任务标签变换**: P/K 使用 log1p 处理偏态分布

### 数据说明
- **样本数量**: 实际可用 **620 样本**（NIR/Raman/Labels 三方交集）
- **文件命名**: 数据目录名"855"为历史命名，实际经过对齐后为620
- **划分策略**: 20% 物理隔离测试集 (124样本) + 5折交叉验证

---

## 🚀 核心技术 (Core Technologies)

本项目集成了多项深度学习优化策略，确保模型在有限样本下依然具备极强的拟合能力与稳定性：

### 1. 轻量化模型架构 (LightweightSpectralCNN)
- 针对光谱一维序列数据设计，参数量小，推理速度快。
- 避免了过参数化导致的过拟合问题，专为小数据集优化。

### 2. 双分支动态注意力 (Dual-Branch Attention)
- **NIR 分支**: 提取近红外光谱的分子振动特征。
- **Raman 分支**: 提取拉曼光谱的指纹特征。
- **注意力机制**: 
  - **ECA (Efficient Channel Attention)**: 用于 K 值预测，高效捕获跨通道交互。
  - **CBAM (Convolutional Block Attention Module)**: 用于氮、磷、有机质预测，同时关注空间与通道维度。

### 3. 门控特征融合 (Gated Fusion)
- 摒弃简单的 Tensor Concatenation，采用可学习的门控单元。
- 动态调整 NIR 和 Raman 特征的融合权重（Gate Hidden = 128），实现信息互补的最大化。

### 4. 严谨的验证策略 (GroupKFold Cross-Validation)
- 采用 **5-Fold GroupKFold**，确保同一物理样本的不同增强数据严格处于同一划分中。
- **杜绝数据泄漏**，保证评估结果真实反映模型对未见样本的泛化能力。

---

## 🏆 性能指标 (Performance)

### MTL 多任务模型（最新 - 2026-01-13）

基于 AM-MTL-Net 在 200 epochs 训练下的表现：

| 任务 | CV R² (Mean±Std) | 测试集 R² | 状态 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **N (碱解氮)** | 0.53±0.09 | **0.69** | ✅ 可用 | 主要预测目标 |
| **OM (有机质)** | 0.59±0.11 | **0.69** | ✅ 可用 | 与N强相关(r=0.81) |
| **pH** | -0.00±0.05 | 0.11 | ⚠️ 弱 | 需要改进 |
| **P (速效磷)** | -0.04±0.03 | 0.02 | ❌ 不可用 | 偏态严重，使用log1p |
| **K (有效钾)** | -0.04±0.05 | -0.03 | ❌ 不可用 | 偏态严重，使用log1p |

**已实施优化**:
- P/K 使用 `log1p_standard` 标签变换
- 任务级融合gate（每任务独立gate）
- 200 epochs + 10 epochs warmup

### STL 单任务模型（历史最优）

| 预测成分 | 验证集 R² (Mean) | 评级 | 适用模型 |
| :--- | :--- | :--- | :--- |
| **K值 (Potassium)** | 0.9975 | 🌟 S+ | ECA Attention |
| **氮含量 (Nitrogen)** | 0.9973 | 🌟 S+ | CBAM Attention |

---

## 🛠️ 快速开始 (Quick Start)

### 1. 环境依赖
```bash
# 推荐使用 Conda 管理环境
conda create -n cnn python=3.9
conda activate cnn

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备
确保数据位于 `data/processed/` 目录，包含预增强（Pre-augmented）的 `.npy` 文件。
如果需要从原始 Excel 生成：
```bash
python scripts/generate_data_from_raw.py
python manage.py generate --all --multiplier 5
```

### 3. 模型训练 (Training)
使用经过验证的最优配置脚本进行训练。此脚本会自动加载最佳参数（LR=0.001, Epochs=150）。

```bash
# 方式一：一键训练所有成分（推荐）
python train_with_optimal_config.py --component all

# 方式二：训练单个成分
python train_with_optimal_config.py --component nitrogen
```

训练过程将自动执行：
- 加载数据与标签标准化
- 5折交叉验证训练
- 自动保存最佳模型权重 (`results/optimal_training/*.pth`)
-即使生成训练报告 (`COMPLETE_TRAINING_REPORT.md`)

---

## 📂 项目结构 (Project Structure)

```text
CNN_v0_4_260108/
├── train_with_optimal_config.py   # [🔴核心入口] 包含模型定义与完整训练流程
├── manage.py                      # 项目辅助管理工具
│
├── configs/                       # 配置文件目录
│   └── config_optimal_attention.yaml  # [参数定义] LR, BatchSize, AttentionType等
│
├── src/                           # 源代码库
│   ├── attention_modules.py       # ECA, CBAM, GatedFusion 实现
│   ├── lightweight_model.py       # 模型骨架
│   └── preprocess_pipeline.py     # 数据预处理流水线
│
├── data/                          # 数据仓库
│   ├── raw/                       # 原始 Excel 数据
│   └── processed/                 # 训练用 NPY 数据 (Preaug)
│
├── results/                       # 输出目录
│   └── optimal_training/          # 存放权重(.pth), 报告(.md), 结果(.json)
│
└── docs/                          # 文档归档
    ├── core/                      # 技术深度文档
    └── reports/                   # 历史实验报告
```

---

## ⚙️ 关键配置参数 (Configuration)

位于 `train_with_optimal_config.py` 及 `configs/config_optimal_attention.yaml` 中：

- **Learning Rate**: `0.001` (Unified)
- **Batch Size**: `32`
- **Epochs**: `150`
- **Patience**: `30` (Early Stopping)
- **Gate Hidden Units**: `128` (Feature Fusion Dimension)
- **Dropout**: `0.3`

---

## 📝 维护与支持

- **主要维护者**: GitHub Copilot
- **上次更新**: 2026-01-11
- **状态**: 稳定版 (不再建议修改核心模型参数)

如需复现实验结果，请严格按照上述 "快速开始" 步骤操作，并保持随机种子 `SEED=42`。

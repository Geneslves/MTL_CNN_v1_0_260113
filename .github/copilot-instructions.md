# AdvancedSpectralCNN - v2.1 (2026-01-08)

**本项目保留20251231基线结果和最优注意力配置，完成项目精简重组。**

## 项目结构（v2.1精简版）

```
CNN_v0_4_260108/
├── manage.py              # 统一CLI入口
├── train_with_optimal_config.py  # 最优注意力训练脚本
├── requirements.txt       # 依赖包列表
├── README.md             # 项目说明（v2.1）
├── .gitignore            # Git配置
│
├── configs/              # 配置文件（精简为2个活跃+参考）
│   ├── config.yaml                    # 20251231基线配置（preaug+GroupNorm）
│   ├── config_optimal_attention.yaml  # 最优注意力配置（新增）
│   ├── base.yaml                      # v2.0基础配置（参考）
│   ├── config_attention_example.yaml  # 注意力示例（参考）
│   ├── targets/                       # 目标专用配置（继承base）
│   │   ├── nitrogen.yaml
│   │   ├── phosphorus.yaml
│   │   ├── k_value.yaml
│   │   └── organic_matter.yaml
│   └── archive/                       # 历史配置归档（6个）
│
├── results/                           # 结果目录（精简）
│   ├── cross_validation/
│   │   ├── 20251231_123842_K_value/        # 基线K值结果
│   │   ├── 20251231_125346_nitrogen/       # 基线氮结果
│   │   ├── 20251231_131030_phosphorus/     # 基线磷结果
│   │   ├── 20251231_133029_organic_matter/ # 基线有机质结果
│   │   └── latest/                         # 最新结果链接
│   └── optimal_training/                   # 最优注意力结果
│       ├── best_model_*_fold*.pth          # 模型权重（20个）
│       ├── label_scaler_*_fold*.pkl        # 标签缩放器（20个）
│       ├── *_cv_results.json
│       └── COMPLETE_TRAINING_REPORT.md
│
├── src/                  # 核心代码
│   ├── model.py                    # AdvancedSpectralCNN（双分支+GroupNorm）
│   ├── attention_modules.py        # 注意力模块（ECA/CBAM/GatedFusion）
│   ├── lightweight_model.py        # 轻量级模型
│   ├── cross_validation_training.py # 5折交叉验证（支持config.yaml）
│   ├── preprocess_pipeline.py      # 预处理流水线
│   ├── label_transformer.py        # 标签变换器
│   ├── lr_scheduler.py             # 学习率调度器
│   └── (其他源代码)
│
├── scripts/              # 数据处理脚本
│   ├── generate_data_from_raw.py   # raw Excel → processed NPY
│   ├── generate_augmented_data.py  # 生成 preaug 数据
│   └── verify_augmented_data.py    # 校验 preaug 数据
│
├── docs/                 # 文档（v2.1更新）
│   ├── GUIDE.md          # 使用指南
│   ├── CHANGELOG.md      # 变更历史（新增v2.1）
│   ├── PROJECT_STRUCTURE.md  # 结构说明
│   ├── RUN_COMMANDS.md       # 命令参考（v2.1更新）
│   ├── V2_1_CLEANUP_REPORT.md # v2.1清理报告（新增）
│   ├── V2_REFACTOR_REPORT.md  # v2.0重构报告
│   └── (其他文档)
│
└── data/                 # 数据目录
    ├── raw/              # 原始Excel
    └── processed/        # 处理后NPY
```

## v2.1核心改进（2026-01-08）

### 1. 配置精简与明确
- **保留2个活跃配置**:
  - `config.yaml` - 20251231基线（AdvancedSpectralCNN + preaug）
  - `config_optimal_attention.yaml` - 最优注意力（LightweightSpectralCNN + Attention）
- **归档6个历史配置**: `configs/archive/`
- **删除12个冗余配置**

### 2. 结果精简（98%减少）
- **保留**: 20251231四个成分 + optimal_training
- **删除**: ~114个其他日期的结果目录
- **清理**: final_training, test_train_r2, 测试CSV文件

### 3. 配置对比体系
| 特性 | 基线配置 | 最优注意力配置 |
|------|----------|----------------|
| 模型 | AdvancedSpectralCNN | LightweightSpectralCNN |
| 注意力 | 无 | ECA(K值)/CBAM(其他) |
| 学习率 | 0.0003 | 0.001 |
| Val R² | 0.93-0.95 | **0.99** |
| Test R² (K值) | **0.45** | -0.136 |
| 特点 | 泛化好 | 验证优，过拟合 |

## 核心工作流

### 1. 使用基线配置 (20251231)
```powershell
# 单个成分
python src/cross_validation_training.py --target nitrogen --model advanced --config configs/config.yaml

# 批量训练
python manage.py train --target all --model advanced
```

**对应结果**: `results/cross_validation/20251231_*`

### 2. 使用最优注意力配置
```powershell
# 单个成分
python train_with_optimal_config.py --component nitrogen

# 全部成分
python train_with_optimal_config.py --component all
```

**对应结果**: `results/optimal_training/`

### 3. 数据准备
```powershell
# 生成processed数据
python scripts/generate_data_from_raw.py

# 生成preaug数据
python manage.py generate --all --multiplier 2
```

## 配置文件详解

### config.yaml (基线配置)
```yaml
training:
  learning_rate: 0.0003
  epochs: 250
  batch_size: 32
  dropout_rate: 0.35
  weight_decay: 0.0003
model:
  type: advanced
  use_groupnorm: true
data:
  train_version_priority: [preaug]
augmentation:
  enabled: false
```

### config_optimal_attention.yaml (最优配置)
```yaml
model:
  type: "lightweight_attention"
  gate_hidden: 128
  dropout: 0.3
training:
  epochs: 150
  batch_size: 32
  learning_rate: 0.001
components:
  K_value:
    attention: "eca"
    expected_r2: 0.9859
  nitrogen:
    attention: "cbam"
    expected_r2: 0.9792
```

## 性能总结（v2.1）

### 基线配置 (20251231)
- **K值**: Test R² = 0.450, Val R² = 0.948±0.010
- **氮**: Test R² = 0.031, Val R² = 0.926±0.012
- **特点**: 测试集泛化好，适合小样本

### 最优注意力配置
- **K值**: Val R² = 0.996±0.001, Test R² = -0.136±0.020
- **氮**: Val R² = 0.994±0.002, Test R² = 0.012±0.021
- **特点**: 验证集优秀，测试集过拟合

## 文档导航

- **README.md** - 项目总览（v2.1）
- **docs/GUIDE.md** - 完整使用指南
- **docs/CHANGELOG.md** - 版本演进（v0.2→v1.0→v2.0→v2.1）
- **docs/RUN_COMMANDS.md** - 命令参考（v2.1）
- **docs/V2_1_CLEANUP_REPORT.md** - v2.1清理报告

## 依赖环境

- Python 3.9+
- PyTorch 2.8.0+ (CUDA 12.8)
- scikit-learn, numpy, pandas, matplotlib, seaborn
- openpyxl, pyyaml

---

**版本**: v2.1  
**日期**: 2026-01-08  
**重组内容**: 保留20251231基线和最优注意力配置，清理冗余结果和配置


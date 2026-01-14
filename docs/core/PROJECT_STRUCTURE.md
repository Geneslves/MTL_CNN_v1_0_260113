# 项目结构说明 - AdvancedSpectralCNN v2.0

**生成时间**: 2026-01-03  
**版本**: 2.0 精简重构版

---

## 📁 目录树

```
CNN_v0_2_251227/
│
├── 📄 核心文件
│   ├── manage.py                      # 统一CLI入口
│   ├── requirements.txt               # Python依赖
│   ├── test_optimization_v2.py        # 优化模块测试
│   ├── README.md                      # 项目总览
│   └── .gitignore                     # Git忽略规则
│
├── 📦 spectralcnn/                    # 新核心包（v2.0）
│   ├── __init__.py                    # 包入口
│   ├── augment/                       # 数据增强
│   │   ├── __init__.py
│   │   └── transforms.py              # 统一增强实现（合并4份）
│   ├── data/                          # 数据处理（预留）
│   ├── models/                        # 模型定义（预留）
│   └── train/                         # 训练逻辑（预留）
│
├── ⚙️ configs/                        # 配置文件（精简）
│   ├── base.yaml                      # 通用基础配置
│   ├── targets/                       # 目标专用（继承base）
│   │   ├── nitrogen.yaml
│   │   ├── phosphorus.yaml
│   │   ├── k_value.yaml
│   │   └── organic_matter.yaml
│   └── archive/                       # 旧配置归档（15+个）
│
├── 🧬 src/                            # 核心代码
│   ├── model.py                       # AdvancedSpectralCNN（双分支+注意力）
│   ├── lightweight_model.py           # 轻量级模型
│   ├── multitask_model.py             # 多任务模型
│   ├── preprocess_pipeline.py         # 预处理流水线（v2优化）
│   ├── label_transformer.py           # 标签变换器（v2新增）
│   ├── lr_scheduler.py                # 学习率调度器（v2新增）
│   ├── cross_validation_training.py   # 5折交叉验证训练
│   ├── multitask_training.py          # 多任务训练
│   ├── data_loader_utils.py           # 数据加载工具
│   └── archive/                       # 旧增强实现（3份）
│       ├── augmentation.py
│       ├── dual_spectral_augmentation.py
│       └── legacy_augmentation.py
│
├── 📊 data/                           # 数据目录
│   ├── raw/                           # 原始Excel
│   │   ├── NIRraw.xlsx
│   │   ├── Ramanraw.xlsx
│   │   └── labels.xlsx
│   └── processed/                     # 处理后NPY
│       ├── train_*.npy                # 训练集
│       ├── test_*.npy                 # 测试集
│       ├── *_clean.npy                # 清洗后数据
│       ├── *_preaug.npy               # 离线增强数据
│       └── *_outlier_ids.npy          # 异常值索引
│
├── 🔧 scripts/                        # 数据处理脚本
│   ├── generate_data_from_raw.py      # Excel → NPY（含分层划分）
│   ├── generate_augmented_data.py     # 生成离线增强数据
│   ├── verify_augmented_data.py       # 校验增强数据质量
│   └── preprocess_spectra.py          # 光谱预处理
│
├── 🛠️ tools/                          # 工具脚本
│   ├── compute_test_ensemble.py       # 计算测试集ensemble R²
│   ├── check_data_status.py           # 检查数据状态
│   ├── train_all_components.py        # 批量训练所有成分
│   ├── run_baseline_regression.py     # 传统回归基线
│   └── visualize_*.py                 # 可视化工具（多个）
│
├── 📖 docs/                           # 文档
│   ├── GUIDE.md                       # 使用指南（合并版）
│   ├── CHANGELOG.md                   # 变更历史（合并版）
│   ├── DUAL_SPECTRAL_*.md             # 双光谱技术文档（2个）
│   ├── RUN_COMMANDS.md                # 命令参考
│   ├── task5_groupnorm_report.md      # GroupNorm报告
│   └── archive/                       # 历史文档归档
│       ├── README_v1.md
│       ├── WINDOWS_QUICKSTART.md
│       ├── QUICK_REFERENCE_V2.md
│       ├── PROJECT_REFACTOR.md
│       ├── OPTIMIZATION_*.md          # 优化系列（6个）
│       ├── PROGRESS_*.md
│       ├── FINAL_COMPARISON.md
│       ├── MULTI_COMPONENT_COMPARISON.md
│       └── examples/                  # 代码示例
│           └── use_dual_spectral_augmentation.py
│
└── 📈 results/                        # 训练结果
    ├── cross_validation/              # 交叉验证结果
    │   └── latest/                    # 最新运行
    │       ├── visualizations/        # 图表
    │       ├── reports/               # 报告
    │       └── checkpoints/           # 模型检查点
    └── baselines/                     # 基线模型结果
```

---

## 📝 关键文件说明

### 入口与配置

| 文件 | 用途 | 关键特性 |
|------|------|----------|
| `manage.py` | 统一CLI入口 | 训练、数据生成、评估 |
| `configs/base.yaml` | 通用配置 | 所有target共享 |
| `configs/targets/*.yaml` | 目标专用配置 | 继承base.yaml，仅覆盖差异 |

### 核心模型

| 文件 | 用途 | 参数量 | v2.0改进 |
|------|------|--------|----------|
| `src/model.py` | 双分支CNN+注意力 | ~5.1M | GroupNorm支持 |
| `src/lightweight_model.py` | 轻量级模型 | ~10K | 快速原型 |
| `src/multitask_model.py` | 多任务学习 | ~5.2M | 4成分联合训练 |

### v2.0优化模块

| 文件 | 用途 | 核心功能 |
|------|------|----------|
| `src/preprocess_pipeline.py` | 预处理流水线 | NIR/Raman独立配置，fit/transform分离 |
| `src/label_transformer.py` | 标签变换 | log1p处理偏态，每target独立 |
| `src/lr_scheduler.py` | 学习率调度 | Cosine+Warmup，梯度裁剪 |
| `spectralcnn/augment/transforms.py` | 统一增强 | NIR/Raman同步（合并4份实现） |

### 训练与评估

| 文件 | 用途 | 特性 |
|------|------|------|
| `src/cross_validation_training.py` | 5折交叉验证 | GroupKFold防泄漏 |
| `tools/compute_test_ensemble.py` | Ensemble评估 | 跨折平均预测 |

### 数据处理

| 文件 | 用途 | 输入 → 输出 |
|------|------|-------------|
| `scripts/generate_data_from_raw.py` | 数据准备 | Excel → NPY（分层划分） |
| `scripts/generate_augmented_data.py` | 离线增强 | NPY → NPY_preaug（2x） |
| `scripts/verify_augmented_data.py` | 质量校验 | 检查增强数据合理性 |

### 文档

| 文件 | 用途 | 目标读者 |
|------|------|----------|
| `README.md` | 项目总览 | 所有用户 |
| `docs/GUIDE.md` | 使用指南 | 新用户 |
| `docs/CHANGELOG.md` | 变更历史 | 开发者 |
| `docs/DUAL_SPECTRAL_*.md` | 技术文档 | 高级用户 |

---

## 🔄 v2.0精简对比

### 配置文件

| 方面 | v1.0 | v2.0 | 改善 |
|------|------|------|------|
| 配置数量 | 15+ | 5 | **-67%** |
| 重复定义 | 大量 | 无（继承） | ✅ |
| 维护性 | 困难 | 简单 | ✅ |

### 代码实现

| 方面 | v1.0 | v2.0 | 改善 |
|------|------|------|------|
| 增强实现 | 4份 | 1份 | **-75%** |
| API统一性 | 分散 | 统一 | ✅ |
| 包结构 | 无 | `spectralcnn/` | ✅ |

### 文档

| 方面 | v1.0 | v2.0 | 改善 |
|------|------|------|------|
| 根目录文档 | 6+ | 1 | **-83%** |
| 内容分散 | 严重 | 集中 | ✅ |
| 查找性 | 困难 | 简单 | ✅ |

---

## 🚦 目录状态

### ✅ 已完成
- `spectralcnn/` - 新包结构创建
- `configs/` - 精简为5个（base + 4 targets）
- `docs/` - 合并为2个核心文档（GUIDE + CHANGELOG）
- `src/archive/` - 旧增强实现归档
- `docs/archive/` - 历史文档归档

### ⏳ 进行中
- `spectralcnn/` - 模块迁移（待复制src/模块）
- `manage.py` - 统一CLI开发（待支持--config）

### 📋 待规划
- 单元测试覆盖
- 超参数自动优化工具
- 模型可解释性分析

---

## 📌 快速导航

**新手入门**：
1. [README.md](../README.md) - 了解项目
2. [docs/GUIDE.md](GUIDE.md) - 学习使用

**开发者**：
1. [docs/CHANGELOG.md](CHANGELOG.md) - 查看变更
2. [configs/base.yaml](../configs/base.yaml) - 理解配置
3. [src/model.py](../src/model.py) - 研究模型

**调参优化**：
1. [docs/GUIDE.md#性能优化建议](GUIDE.md#性能优化建议)
2. [configs/targets/k_value.yaml](../configs/targets/k_value.yaml) - K值配置示例

---

**最后更新**: 2026-01-03  
**版本**: v2.0

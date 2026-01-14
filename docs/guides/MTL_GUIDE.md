# AM-MTL-Net 多任务学习指南

## 概述

AM-MTL-Net（Association-driven Multi-Task Learning Network）是一个化学关联驱动的多任务学习框架，用于同时预测土壤的5种成分：

| 任务 | 名称 | 单位 |
|------|------|------|
| N | 碱解氮 | mg/kg |
| P | 速效磷 | mg/kg |
| K | 有效钾 | mg/kg |
| pH | pH值 | - |
| OM | 有机质 | g/kg |

## 核心创新

1. **共享编码器 + 门控融合**: NIR和Raman双流编码，门控融合决定各模态贡献
2. **动态不确定性加权 (DUW)**: 自动平衡不同尺度任务（如pH vs 氮含量）
3. **化学关联驱动**: 利用土壤成分间的相关性（如N↔OM相关系数0.81）

## 快速开始

### 1. 使用默认配置训练

```powershell
python train_mtl.py
```

### 2. 快速测试模式

```powershell
python train_mtl.py --quick-test
```

### 3. 自定义配置

```powershell
python train_mtl.py --config configs/config_mtl.yaml --epochs 200
```

## 配置文件说明

主配置文件: `configs/config_mtl.yaml`

### 数据配置

```yaml
data:
  origin_dir: "data/origin"  # 使用原始Excel数据
  test_ratio: 0.2            # 20%固定物理隔离测试集
```

### 预处理配置

```yaml
preprocess:
  raman:
    baseline_lambda: 1.0e+6  # 基线校正参数
    roi: [400, 1800]         # 指纹区ROI
    normalize: "l2"          # L2归一化
  nir:
    snv: true                # SNV散射校正
    sg_deriv: 1              # SG一阶导数
```

### 模型配置

```yaml
model:
  encoder_dim: 256           # 编码器输出维度（控制参数量）
  fusion_type: "gate"        # 门控融合
  use_duw: true              # 启用动态不确定性加权
```

### 训练配置

```yaml
training:
  epochs: 200
  batch_size: 32
  learning_rate: 1.0e-3
  weight_decay: 1.0e-4       # L2正则
```

## 消融实验

### STL vs MTL 对比

```powershell
python train_mtl.py --ablation stl
```

### MTL vs MTL+DUW 对比

```powershell
python train_mtl.py --ablation no-duw
```

### 运行所有消融实验

```powershell
python train_mtl.py --ablation all
```

## 输出文件

训练完成后，结果保存在 `results/mtl/<timestamp>/`:

| 文件 | 描述 |
|------|------|
| `cv_results.json` | 5折交叉验证结果 |
| `test_results.json` | 测试集评估结果 |
| `model_fold*.pth` | 各fold模型权重 |
| `label_correlation_matrix.png` | 标签相关性热图 |
| `config_used.yaml` | 实际使用的配置 |

## 核心代码结构

```
src/
├── mtl_data_loader.py      # 多任务数据加载（5维标签）
├── am_mtl_model.py         # AM-MTL-Net模型定义
├── duw_loss.py             # 动态不确定性加权损失
└── mtl_trainer.py          # 完整训练器
```

## 模型架构

```
NIR光谱 ─► [NIR Encoder: 64→128→256] ─┐
                                       ├─► [Gated Fusion] ─► [Shared: 256] ─┬─► [Head N: 256→128→1]
Raman光谱 ─► [Raman Encoder: 64→128→256] ─┘                                 ├─► [Head P: 256→128→1]
                                                                             ├─► [Head K: 256→128→1]
                                                                             ├─► [Head pH: 256→128→1]
                                                                             └─► [Head OM: 256→128→1]
```

## DUW损失函数

```
L_total = Σ exp(-s_i) * L_i + 0.5 * Σ s_i

其中:
- s_i = log(σ²_i) 是可学习参数
- L_i 是第i个任务的Huber损失
- σ²_i 表示任务i的不确定性
```

## 预期结果

根据论文设计，MTL相比STL的预期提升：

| 任务 | STL基线 | MTL+DUW | 提升 |
|------|---------|---------|------|
| N | ★★★ | ★★★ | 小 (强信号) |
| P | ★ | ★★ | **大** (弱信号受益) |
| K | ★ | ★★ | **大** (弱信号受益) |
| pH | ★★ | ★★★ | 中 (DUW平衡尺度) |
| OM | ★★★ | ★★★ | 小 (强信号) |

## 常见问题

### Q: 为什么不使用数据增强？

A: 本项目设计原则是"不使用离线preaug，也不做任何数据增强"，以验证纯MTL架构的效果。

### Q: 如何禁用DUW？

```powershell
python train_mtl.py --no-duw
```

### Q: 如何调整batch size？

```powershell
python train_mtl.py --batch-size 16
```

## 论文实验设计

为论文准备的三个核心实验：

1. **Table: STL vs MTL** - 验证多任务学习的有效性
2. **Ablation: MTL vs MTL+DUW** - 验证动态加权的必要性
3. **Figure: Label Correlation** - 化学关联的证据支撑

## 参考文献

- Kendall et al. (2018) "Multi-Task Learning Using Uncertainty to Weigh Losses"
- Chen et al. (2018) "GradNorm: Gradient Normalization for Adaptive Loss Balancing"

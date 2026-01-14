# 项目精简重组报告 - v2.1 (2026-01-08)

## 背景

项目积累了大量实验结果和配置文件，需要精简保留核心配置和结果，便于后续维护和复现。

## 保留策略

### 1. 保留配置
- **20251231基线配置**: `configs/config.yaml`
- **最优注意力配置**: `configs/config_optimal_attention.yaml`（新建）
- **v2.0参考配置**: `configs/base.yaml`, `configs/config_attention_example.yaml`
- **历史配置归档**: `configs/archive/` 保留6个关键配置

### 2. 保留结果
- **20251231交叉验证结果**: `results/cross_validation/20251231_*` (4个目录)
- **最优注意力结果**: `results/optimal_training/`
- **删除**: final_training, test_train_r2, 其他日期的cross_validation结果

## 执行的清理操作

### 1. Results目录清理
```powershell
# 删除非20251231的cross_validation结果（保留114个目录）
Get-ChildItem results/cross_validation -Directory | 
    Where-Object { $_.Name -notmatch '^20251231' -and $_.Name -ne 'latest' } | 
    Remove-Item -Recurse -Force

# 删除final_training目录
Remove-Item results/final_training -Recurse -Force

# 删除test_train_r2目录
Remove-Item results/test_train_r2 -Recurse -Force

# 删除测试CSV文件
Remove-Item results/attention_robust_*.json, results/attention_robust_test.csv, 
           results/optimal_attention_final_test.csv -Force
```

**结果**: results目录从~115个子目录精简到6个（4个20251231 + latest + optimal_training）

### 2. Configs目录清理
```powershell
# 保留configs/archive中的6个关键配置，删除其他12个
Get-ChildItem configs/archive -File | 
    Where-Object { $_.Name -notin @(
        'config.yaml',
        'config_preaug.yaml',
        'config_optimized_v2.yaml',
        'config_optimized_v2_k_values.yaml',
        'config_optimized_v2_organic_matter.yaml',
        'config_organic_matter.yaml'
    )} | Remove-Item -Force
```

**结果**: configs/archive从18个文件精简到6个

### 3. 配置文件新建/更新
```yaml
# configs/config.yaml - 基于20251231结果重建
training:
  learning_rate: 0.0003
  epochs: 250
  batch_size: 32
  patience: 35
  dropout_rate: 0.35
  weight_decay: 0.0003
  grad_clip: 0.5
model:
  type: advanced
  use_groupnorm: true
data:
  train_version_priority: [preaug]
  test_version_priority: [preaug]
augmentation:
  enabled: false

# configs/config_optimal_attention.yaml - 新建（基于train_with_optimal_config.py硬编码参数）
experiment:
  seed: 42
  n_folds: 5
model:
  type: "lightweight_attention"
  gate_hidden: 128
  dropout: 0.3
training:
  epochs: 150
  patience: 30
  batch_size: 32
  learning_rate: 0.001
components:
  K_value:
    attention: "eca"
    expected_r2: 0.9859
  nitrogen:
    attention: "cbam"
    expected_r2: 0.9792
  # ... (其他成分)
```

## 精简效果

| 目录/类别 | 清理前 | 清理后 | 减少 |
|-----------|--------|--------|------|
| results/cross_validation 子目录 | ~118 | 5 | -113 |
| results/ 顶级目录 | 4 | 2 | -2 |
| configs/archive 文件 | 18 | 6 | -12 |
| configs/ 活跃配置 | 6 | 7 | +1 |

**总体**: 
- 结果目录减少 ~98%
- 配置文件减少 ~50%
- 新增明确的配置对照（基线 vs 最优注意力）

## 配置对应关系

### 基线配置 (config.yaml)
**对应结果**: 
- `results/cross_validation/20251231_123842_K_value/`
- `results/cross_validation/20251231_125346_nitrogen/`
- `results/cross_validation/20251231_131030_phosphorus/`
- `results/cross_validation/20251231_133029_organic_matter/`

**运行命令**:
```powershell
python src/cross_validation_training.py --target nitrogen --model advanced --config configs/config.yaml
```

**关键参数**:
- Model: AdvancedSpectralCNN
- LR: 0.0003, Batch: 32, Epochs: 250
- Data: preaug (76×5=380)
- Augmentation: disabled
- Normalization: GroupNorm

### 最优注意力配置 (config_optimal_attention.yaml)
**对应结果**:
- `results/optimal_training/`

**运行命令**:
```powershell
python train_with_optimal_config.py --component all
```

**关键参数**:
- Model: LightweightSpectralCNN
- Attention: ECA(K值) / CBAM(其他)
- Fusion: GatedFusion (hidden=128)
- LR: 0.001, Batch: 32, Epochs: 150
- Data: preaug (76×5=380)

## 性能对比

### K值
| 配置 | Val R² | Test R² | 特点 |
|------|--------|---------|------|
| 基线 | 0.948±0.010 | **0.450** | 泛化好 |
| 最优注意力 | **0.996±0.001** | -0.136±0.020 | 过拟合 |

### 氮含量
| 配置 | Val R² | Test R² | 特点 |
|------|--------|---------|------|
| 基线 | 0.926±0.012 | **0.031** | 泛化好 |
| 最优注意力 | **0.994±0.002** | 0.012±0.021 | 验证优 |

### 磷含量
| 配置 | Val R² | Test R² | 特点 |
|------|--------|---------|------|
| 基线 | (待补充) | (待补充) | - |
| 最优注意力 | **0.991±0.002** | -0.177±0.140 | 过拟合 |

### 有机质
| 配置 | Val R² | Test R² | 特点 |
|------|--------|---------|------|
| 基线 | (待补充) | (待补充) | - |
| 最优注意力 | **0.992±0.005** | -1.485±0.074 | 严重过拟合 |

## 结论

### 保留的配置特点
1. **基线配置**: 
   - AdvancedSpectralCNN + GroupNorm
   - 测试集泛化好（K值R²=0.45）
   - 适合小样本场景

2. **最优注意力配置**:
   - LightweightSpectralCNN + 注意力机制
   - 验证集性能极佳（R²~0.99）
   - 测试集过拟合严重

### 下一步工作
1. 融合两种配置优势:
   - 使用注意力机制 + 基线训练策略
   - 增强正则化（Dropout、权重衰减）
   - 降低学习率（0.001 → 0.0003）

2. 补充基线配置的磷/有机质测试集结果

3. 基于保留配置进行超参数优化

## 文档更新

- ✅ 创建 `README.md` - 项目总览
- ✅ 创建 `docs/V2_1_CLEANUP_REPORT.md` - 本清理报告
- ⏳ 更新 `docs/CHANGELOG.md` - 添加v2.1条目
- ⏳ 更新 `docs/RUN_COMMANDS.md` - 更新命令示例
- ⏳ 更新 `.github/copilot-instructions.md` - 更新项目结构

---

**清理日期**: 2026-01-08  
**版本**: v2.1  
**清理原因**: 精简冗余结果和配置，保留核心实验成果，便于复现和对比

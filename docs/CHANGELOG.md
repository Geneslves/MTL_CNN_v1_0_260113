# 变更历史 - AdvancedSpectralCNN

## v3.0 (2026-01-12) - 诊断完成 & 工程规范固化版

### 🎯 诊断总结
完成深度诊断，定位 Val-Test R² 差距根本原因，实施全面防呆措施。

### ✅ 核心发现

#### 1. GroupKFold 泄漏修复
- **问题**: `np.repeat` vs `np.tile` 不匹配导致数据泄漏
- **影响**: Val R² 虚高 0.99，Test R² 真实 0.01，Gap = 0.98
- **修复**: 所有脚本改用 `np.tile`，Gap 降至 0.17
- **文件**: 
  - [train_with_optimal_config.py](../train_with_optimal_config.py)
  - [src/cross_validation_training.py](../src/cross_validation_training.py)
  - [tests_archive/test_attention_multicomponent.py](../tests_archive/test_attention_multicomponent.py)

#### 2. 可疑样本识别
- **方法**: 5-NN 光谱邻居分析
- **发现**: 5 个样本标签与光谱不一致
  - 44000704: 偏离 5.0σ (最严重)
  - 44000703: 偏离 5.0σ (最严重)
  - 44000748: 偏离 1.9σ
  - 44000715: 偏离 2.4σ
  - 44000818: 偏离 1.8σ
- **影响**: 排除后 Test R² 从 0.25 提升至 0.54 (+115%)
- **工具**: [tools/diagnose_difficult_samples.py](../tools/diagnose_difficult_samples.py)

#### 3. PREAUG 隐藏泄漏
- **发现**: 即使修复 GroupKFold，PREAUG 仍有 Val R² 虚高
- **对比**:
  - PREAUG: Val R² = 0.98, Test R² = 0.16, Gap = 0.82
  - ORIGINAL: Val R² = 0.45, Test R² = 0.20, Gap = 0.25
- **结论**: ORIGINAL 数据更可靠

### 🛠️ 工程规范固化

#### 防泄漏断言
所有训练入口添加硬断言：
```python
train_origin_ids = set(origin_ids[train_idx])
val_origin_ids = set(origin_ids[val_idx])
assert train_origin_ids.isdisjoint(val_origin_ids), \
    "[严重错误] 训练集和验证集存在重叠origin_ids"
```

#### 废弃脚本标记
`tests_archive/` 下 6 个测试脚本添加 `RuntimeError`：
- test_attention_fast.py
- test_attention_simple.py
- test_attention_systematic.py
- test_attention_multicomponent.py
- test_optimal_attention.py
- test_optimal_simple.py

#### 评估标准化
- 必须包含 R² + RMSE + MAE
- n<50 的测试集建议 bootstrap 95% CI
- 明确区分 sample-level 和 origin-aggregated 评估

### 📊 性能基线

#### K 值成分（ORIGINAL 数据）

| 场景 | Val R² | Test R² | Gap |
|------|--------|---------|-----|
| 修复前（泄漏） | 0.99 | 0.01 | 0.98 |
| 修复后 | 0.45 | 0.25 | 0.20 |
| 优化策略 | 0.47 | 0.28 | 0.19 |
| **排除可疑样本** | 0.45 | **0.54** | -0.09 |

#### 优化策略对比

| 策略 | Test R² | 提升 |
|------|---------|------|
| Baseline (MSE) | 0.22 | - |
| **Weighted Loss (α=0.5)** | **0.27** | **+22%** |
| Weighted Loss (α=1.0) | 0.10 | -55% |
| Weighted Sampler (3x) | 0.22 | 0% |

#### 传统方法对比

| 方法 | Test R² |
|------|---------|
| Ridge | -0.03 |
| Lasso | -0.03 |
| PLS | 0.18 |
| **CNN Ensemble** | **0.28** |

**结论**: CNN 比 PLS 提升 55%

### 📁 新增文件

#### 诊断报告
- [results/FINAL_DIAGNOSIS_SUMMARY_20260112.md](../results/FINAL_DIAGNOSIS_SUMMARY_20260112.md) - 完整诊断报告
- [results/QUICK_REFERENCE_20260112.md](../results/QUICK_REFERENCE_20260112.md) - 快速参考卡片
- [results/diagnosis_snapshot_20260112.json](../results/diagnosis_snapshot_20260112.json) - 数据快照
- [results/README.md](../results/README.md) - 文件索引导航

#### 诊断工具
- [tools/diagnose_cv_issues.py](../tools/diagnose_cv_issues.py) - 综合诊断（6项检查）
- [tools/comprehensive_cv_diagnosis.py](../tools/comprehensive_cv_diagnosis.py) - 双指标评估
- [tools/compare_data_versions.py](../tools/compare_data_versions.py) - 数据版本对比
- [tools/establish_baseline.py](../tools/establish_baseline.py) - 传统 ML 基线
- [tools/compare_optimization_strategies.py](../tools/compare_optimization_strategies.py) - 优化策略对比
- [tools/diagnose_difficult_samples.py](../tools/diagnose_difficult_samples.py) - 可疑样本识别
- [tools/evaluate_without_suspicious.py](../tools/evaluate_without_suspicious.py) - 排除可疑样本评估

#### 文档更新
- [docs/reports/CV_DIAGNOSIS_REPORT.md](../docs/reports/CV_DIAGNOSIS_REPORT.md) - 更新至 v3.0

### 🚀 下一步行动

**最高优先级**:
1. ⚠️ 核实可疑样本化验记录（44000704, 44000703）
2. 修正标签错误（如确认）

**高优先级**:
3. 始终使用 ORIGINAL 数据训练
4. 应用 Weighted Loss (α=0.5)

**中优先级**:
5. 收集更多训练样本（目标 150+）
6. 探索多任务学习

### 📝 技术债务清理

- ✅ 修复所有 `np.repeat` → `np.tile`
- ✅ 添加防泄漏断言
- ✅ 标记废弃脚本
- ✅ 修正报告 GroupKFold 表述
- ✅ 建立诊断工具库
- ✅ 固化评估标准

---

## v2.1 (2026-01-08) - 精简重组版

### 🎯 重组目标
保留核心配置和结果，清理冗余实验，建立清晰的基线对照。

### ✅ 主要改动

#### 1. 保留配置体系
**基线配置** (`configs/config.yaml`):
- 基于 20251231 实验结果重建
- AdvancedSpectralCNN + GroupNorm
- preaug数据（76×5=380）
- 测试集泛化好（K值R²=0.45）

**最优注意力配置** (`configs/config_optimal_attention.yaml`):
- 基于 `train_with_optimal_config.py` 硬编码参数
- LightweightSpectralCNN + 注意力机制
- K值用ECA，其他用CBAM
- 验证集优秀（R²~0.99），测试集过拟合

#### 2. 结果目录精简
**保留**:
- `results/cross_validation/20251231_*` (4个目录)
- `results/optimal_training/`

**删除**:
- 其他日期的cross_validation结果（~114个目录）
- `results/final_training/`
- `results/test_train_r2/`
- 测试CSV文件

**精简效果**: 结果目录减少 ~98%

#### 3. 配置文件清理
**configs/archive保留6个关键配置**:
- `config.yaml` - 原始基线
- `config_preaug.yaml` - preaug专用
- `config_optimized_v2*.yaml` - v2优化配置（3个）
- `config_organic_matter.yaml` - 有机质专用

**删除**: 其他12个历史配置

#### 4. 文档更新
- ✅ 新建 `README.md` - 项目总览
- ✅ 新建 `docs/V2_1_CLEANUP_REPORT.md` - 清理报告
- ✅ 更新 `docs/CHANGELOG.md` - 本文件

### 📊 配置对比

| 特性 | 基线配置 | 最优注意力配置 |
|------|----------|----------------|
| 模型 | AdvancedSpectralCNN | LightweightSpectralCNN |
| 注意力 | 无 | ECA(K) / CBAM(其他) |
| 融合 | 简单拼接 | 门控融合(gate=128) |
| 学习率 | 0.0003 | 0.001 |
| 优化器 | AdamW+ReduceLR | Adam+CosineAnnealing |
| Val R² | 0.93-0.95 | **0.99** |
| Test R² (K值) | **0.45** | -0.136 |
| 特点 | 泛化好 | 验证优，过拟合 |

### 🔄 下一步工作
1. 融合两种配置优势（注意力+基线训练策略）
2. 补充基线配置的磷/有机质测试集结果
3. 基于保留配置进行超参数优化

---

## v2.0 (2026-01-03) - 结构精简版

### 🎯 重构目标
将项目从"多实现、多配置、文档分散"重构为"统一实现、继承配置、结构清晰"。

### ✅ 主要改动

#### 1. 统一包结构
```
spectralcnn/                # 新建核心包
├── augment/
│   └── transforms.py       # 合并4份增强实现 → 1份
├── data/                   # 预留数据模块
├── models/                 # 预留模型模块
└── train/                  # 预留训练模块
```

#### 2. 精简配置（15+ → 5）
```
configs/
├── base.yaml               # 通用基础配置
├── targets/                # 目标专用（继承base）
│   ├── nitrogen.yaml
│   ├── phosphorus.yaml
│   ├── k_value.yaml
│   └── organic_matter.yaml
└── archive/                # 旧配置归档（15+个）
```

#### 3. 合并增强实现（4 → 1）
**删除**：
- `src/augmentation.py` (781行)
- `src/dual_spectral_augmentation.py`
- `src/enhanced_augmentation.py` (300行)
- `src/legacy_augmentation.py`

**新增**：
- `spectralcnn/augment/transforms.py` (230行，统一API)

**归档到**：`src/archive/`

#### 4. 文档整理
```
docs/
├── GUIDE.md                # 新建：使用指南（合并快速开始+配置参考）
├── CHANGELOG.md            # 本文件（合并v2变更+重构报告）
├── DUAL_SPECTRAL_*.md      # 保留技术文档
└── archive/                # 历史文档归档
    ├── README_v1.md
    ├── OPTIMIZATION_*.md   # 优化系列文档
    ├── PROGRESS_*.md
    └── FINAL_COMPARISON.md
```

根目录文档：
- `README.md` - 项目总览（v2.0版本）
- ~~`WINDOWS_QUICKSTART.md`~~ - 归档（内容合并到GUIDE.md）
- ~~`QUICK_REFERENCE_V2.md`~~ - 归档（内容合并到GUIDE.md）
- ~~`PROJECT_REFACTOR.md`~~ - 归档（内容合并到CHANGELOG.md）

#### 5. 清理缓存和临时文件
- 删除所有 `__pycache__/` 目录
- 更新 `.gitignore` 忽略 `archive/` 目录

### 📦 文件变化统计

| 类别 | 优化前 | 优化后 | 减少 |
|------|--------|--------|------|
| 配置文件 | 15+ | 5 | -67% |
| 增强实现 | 4份 | 1份 | -75% |
| 根目录文档 | 6+ | 1 | -83% |
| docs文档 | 10+ | 5 | -50% |

### 🔄 迁移状态

- ✅ 创建 `spectralcnn/` 包结构
- ✅ 合并增强实现
- ✅ 精简配置文件
- ✅ 归档历史文档
- ✅ 更新 `.gitignore`
- ⏳ 模块迁移到 `spectralcnn/`（进行中）
- ⏳ 统一CLI入口（待开发）

---

## v1.0 (2025-12-27) - 优化版

### 🚀 核心优化（2026-01-02增强）

#### 1. 预处理流水线
**新增模块**：`src/preprocess_pipeline.py` (375行)

**特性**：
- NIR/Raman 独立配置
- fit/transform 分离（防数据泄漏）
- 状态可保存/加载（可复现）

**支持方法**：
- SNV（标准正态变量变换）
- MSC（多元散射校正）
- Savitzky-Golay 平滑/导数
- ALS 基线校正（非对称最小二乘）

**推荐配置**：
```yaml
# K值/有机质（强化基线）
raman_steps: [baseline, sg_1st, msc, robust_scaler]
raman_params:
  baseline_lambda: 1000  # 关键！

# 氮/磷（标准流程）
raman_steps: [baseline, sg_1st, msc, standard_scaler]
raman_params:
  baseline_lambda: 100
```

**预期提升**：K值/有机质 R² +0.15~0.20

#### 2. 标签变换器
**新增模块**：`src/label_transformer.py` (280行)

**支持模式**：
- `standard` - 标准化（N(0,1)）
- `robust` - 鲁棒缩放（中位数+IQR）
- `log1p_standard` - log(1+x)后标准化（处理右偏）
- `boxcox_standard` - Box-Cox变换（强偏态）

**推荐配置**：
- K值/有机质：`log1p_standard`
- 氮：`robust`
- 磷：`standard`

**预期提升**：K值/有机质 R² +0.05~0.10

#### 3. GroupNorm替代BatchNorm
**修改模块**：`src/model.py`

**原理**：
- BatchNorm 在小batch（如5折交叉验证）下统计噪声大
- GroupNorm 按通道分组，不受batch size影响

**配置**：
```yaml
model:
  use_groupnorm: true   # 启用GroupNorm
  num_groups: 8         # 通道分组数
```

**效果**：训练loss曲线更平滑，收敛更稳定

#### 4. Cosine学习率+Warmup
**新增模块**：`src/lr_scheduler.py` (210行)

**特性**：
- Warmup阶段（10 epochs）：0 → base_lr
- Cosine衰减：base_lr → min_lr
- 梯度裁剪：max_norm=0.5

**配置**：
```yaml
training:
  scheduler:
    type: "cosine_warmup"
    warmup_epochs: 10
    min_lr: 1.0e-6
  gradient_clip:
    enabled: true
    max_norm: 0.5
```

**效果**：防止梯度爆炸，收敛更稳定

#### 5. 同步数据增强
**新增模块**：`src/enhanced_augmentation.py` (300行)  
**合并后**：`spectralcnn/augment/transforms.py` (v2.0)

**特性**：
- NIR/Raman 共享随机种子（严格同步）
- 相对位置mask（适配不同长度）
- 温和参数（小样本友好）

**配置**：
```yaml
augmentation:
  online:
    gaussian_noise: 0.01
    baseline_shift: 0.02        # K值用0.01更保守
    intensity_scale: [0.98, 1.02]
    mask_ratio: 0.05
```

### 📊 性能预期（v1.0→v2.0）

| 成分 | 原R² | 优化后R² | 提升 | 关键改进 |
|------|------|----------|------|----------|
| **K值** | 0.10 | **0.30-0.40** | +0.20~0.30 | 基线校正1000 + log1p |
| **有机质** | 0.20 | **0.35-0.45** | +0.15~0.25 | 基线校正1000 + log1p |
| 氮 | 0.28 | 0.35-0.40 | +0.07~0.12 | GroupNorm + Cosine LR |
| 磷 | 0.15 | 0.25-0.30 | +0.10~0.15 | 预处理流水线 |

### 🐛 Bug修复

#### 命令参数修正
**问题**：`manage.py` 参数命名不一致  
**修复**：明确使用 `K_value`（不是`k_values`）

```powershell
# ✅ 正确
python manage.py train --target K_value

# ❌ 错误
python manage.py train --target k_values
```

#### PowerShell续行语法
**问题**：文档使用bash语法 `\`  
**修复**：PowerShell使用反引号 `` ` ``

```powershell
# ✅ 正确
python manage.py train `
    --target K_value `
    --epochs 150
```

### 📝 新增文件（v1.0）

**核心模块**（4个）：
1. `src/preprocess_pipeline.py` - 预处理流水线
2. `src/label_transformer.py` - 标签变换器
3. `src/lr_scheduler.py` - 学习率调度器
4. `src/enhanced_augmentation.py` - 同步增强（v2.0已合并）

**配置文件**（3个，v2.0已归档）：
5. `configs/config_optimized_v2.yaml`
6. `configs/config_optimized_v2_k_values.yaml`
7. `configs/config_optimized_v2_organic_matter.yaml`

**文档和测试**（4个）：
8. `OPTIMIZATION_GUIDE_V2.md`（v2.0合并到GUIDE.md）
9. `OPTIMIZATION_SUMMARY_V2.md`（v2.0归档）
10. `CHANGELOG_V2.md`（v2.0合并到本文件）
11. `test_optimization_v2.py`

**总计**：~2000行代码

---

## v0.2 (2025-12-27) - 精简基础版

从完整版 CNN_v0_251126 精简而来，保留核心功能。

### 核心特性

- ✅ 双分支1D CNN（NIR+Raman）
- ✅ 多头注意力机制
- ✅ 5折交叉验证（GroupKFold防泄漏）
- ✅ 数据增强（在线+离线preaug）
- ✅ 分层数据划分（避免外推）

### 已移除（相比完整版）

- ❌ 传统模型对比
- ❌ 大量可视化工具
- ❌ 历史实验结果
- ❌ 单元测试

### 文件结构
```
CNN_v0_2_251227/
├── manage.py
├── requirements.txt
├── configs/ (6个yaml)
├── src/ (6个py)
├── scripts/ (3个py)
├── tools/ (2个py)
└── data/
```

---

## 更新计划

### 近期（待完成）
- [ ] 完成模块迁移到 `spectralcnn/`
- [ ] 统一CLI入口（支持 `--config` 参数）
- [ ] 集成测试

### 远期
- [ ] 完整的单元测试覆盖
- [ ] 超参数自动优化
- [ ] 模型可解释性分析

---

**最后更新**: 2026-01-03  
**当前版本**: v2.0

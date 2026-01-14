# 使用指南 - AdvancedSpectralCNN v2.0

**版本**: 2.0 | **更新**: 2026-01-03

---

## 📚 目录

1. [快速开始](#快速开始)
2. [配置说明](#配置说明)
3. [高级用法](#高级用法)
4. [性能优化建议](#性能优化建议)
5. [常见问题](#常见问题)

---

## 🚀 快速开始

### Windows PowerShell 完整流程

```powershell
# 1. 激活环境
conda activate cnn

# 2. 进入项目目录
cd E:\Code\CNN\1D_CNN\CNN_v0_2_251227

# 3. 测试优化模块（可选）
python test_optimization_v2.py

# 4. 训练模型
# K值（预期最大提升 +0.20~0.30）
python manage.py train --target K_value --model advanced --epochs 150

# 有机质（预期提升 +0.15~0.25）
python manage.py train --target organic_matter --model advanced --epochs 150

# 氮（预期提升 +0.07~0.12）
python manage.py train --target nitrogen --model advanced --epochs 150

# 磷（预期提升 +0.10~0.15）
python manage.py train --target phosphorus --model advanced --epochs 150

# 5. 计算ensemble指标
python tools/compute_test_ensemble.py
```

### 所有支持的target值

| 参数值 | 成分 | 注意事项 |
|--------|------|----------|
| `K_value` | K值 | ⚠️ 大写K+下划线 |
| `nitrogen` | 氮含量 | |
| `phosphorus` | 磷含量 | |
| `organic_matter` | 有机质 | 下划线连接 |

---

## ⚙️ 配置说明

### 配置系统架构（v2.0 继承式）

```
configs/
├── base.yaml              # 通用配置（所有target共享）
└── targets/               # 目标专用配置
    ├── nitrogen.yaml      # 仅覆盖nitrogen特有的
    ├── phosphorus.yaml
    ├── k_value.yaml       # 仅覆盖K_value特有的
    └── organic_matter.yaml
```

### 核心配置项

#### 1. 预处理流水线 (`preprocessing`)

**Raman光谱**（关键！影响最大）：
```yaml
preprocessing:
  raman_steps: [baseline, sg_1st, msc, standard_scaler]  # 顺序执行
  raman_params:
    baseline_method: 'als'          # 非对称最小二乘
    baseline_lambda: 1000           # 平滑度（K值用1000，其他100）
    baseline_p: 0.001               # 不对称性
    sg_window_length: 11            # SG平滑窗口
    sg_polyorder: 2
```

**NIR光谱**：
```yaml
preprocessing:
  nir_steps: [sg_smooth, snv, standard_scaler]
  nir_params:
    sg_window_length: 15
    sg_polyorder: 2
```

#### 2. 标签变换 (`label_transform`)

处理偏态分布，提升回归性能：
```yaml
label_transform:
  mode: "log1p_standard"  # K值/有机质推荐
  # mode: "robust"        # 氮推荐
  # mode: "standard"      # 磷推荐
```

**模式对比**：
- `standard` - 标准化（均值0，方差1）
- `robust` - 鲁棒缩放（中位数，IQR）
- `log1p_standard` - log(1+x)后标准化（处理右偏）
- `boxcox_standard` - Box-Cox变换后标准化（强偏态）

#### 3. 模型架构 (`model`)

```yaml
model:
  use_groupnorm: true      # GroupNorm替代BatchNorm（小样本更稳定）
  num_groups: 8            # GroupNorm分组数
  dropout_rate: 0.4        # Dropout（防过拟合）
  attention_heads: 8       # 多头注意力
```

#### 4. 训练配置 (`training`)

```yaml
training:
  # 优化器
  optimizer:
    name: "AdamW"
    lr: 0.0001
    weight_decay: 0.01
  
  # 学习率调度（Cosine + Warmup）
  scheduler:
    type: "cosine_warmup"
    warmup_epochs: 10      # Warmup阶段
    min_lr: 1.0e-6         # 最小学习率
  
  # 梯度裁剪
  gradient_clip:
    enabled: true
    max_norm: 0.5          # 最大梯度范数
  
  # 损失函数
  loss:
    type: "huber"          # 对异常值鲁棒
    delta: 1.0
```

#### 5. 数据增强 (`augmentation`)

```yaml
augmentation:
  online:                          # 训练时动态增强
    enabled: true
    probability: 0.5               # 50%样本增强
    gaussian_noise: 0.01           # 温和参数
    baseline_shift: 0.02
    intensity_scale: [0.98, 1.02]
    mask_ratio: 0.05
```

---

## 🎓 高级用法

### 自定义配置流程

1. **复制基础配置**
```powershell
Copy-Item configs\targets\k_value.yaml configs\targets\my_config.yaml
```

2. **修改参数**（只需覆盖差异项）
```yaml
_base_: ../base.yaml  # 继承base.yaml

experiment:
  target: "K_value"

# 仅修改需要调整的参数
preprocessing:
  raman_params:
    baseline_lambda: 1500  # 更强的基线校正

training:
  optimizer:
    lr: 0.0002  # 更大的学习率
```

3. **使用自定义配置**（待CLI支持）
```powershell
python manage.py train --config configs/targets/my_config.yaml
```

### 查看训练结果

```powershell
# 训练结果保存在
results/cross_validation/latest/

# 目录结构
visualizations/         # 图表
├── loss_curves.png    # 损失曲线
├── r2_comparison.png  # R²对比
└── predictions_fold*.png  # 预测散点图

reports/               # 报告
├── CV_REPORT.md       # 交叉验证报告
└── metrics.csv        # 详细指标

checkpoints/           # 模型检查点
└── fold_*/
    └── best_model.pth
```

### 数据准备高级选项

```powershell
# 生成增强数据（2倍）
python manage.py generate --components N P K OM --multiplier 2

# 仅生成特定成分
python manage.py generate --components K --multiplier 3

# 校验数据质量
python scripts/verify_augmented_data.py --component nitrogen
```

---

## 📊 性能优化建议

### 按成分的最佳配置

#### K值（预期 0.10 → 0.30~0.40）

**关键优化**：
1. ✅ 强基线校正：`baseline_lambda: 1000`
2. ✅ log1p变换：处理右偏分布
3. ✅ 温和增强：避免破坏微弱信号

```yaml
# configs/targets/k_value.yaml 核心配置
preprocessing:
  raman_params:
    baseline_lambda: 1000
label_transform:
  mode: "log1p_standard"
augmentation:
  online:
    baseline_shift: 0.01  # 更保守
```

#### 有机质（预期 0.20 → 0.35~0.45）

与K值类似，同样受益于基线校正+log1p。

#### 氮（已达 0.28，目标 0.35~0.40）

**关键优化**：
1. ✅ GroupNorm：小样本更稳定
2. ✅ Cosine LR：避免震荡
3. ✅ 鲁棒缩放：对异常值不敏感

```yaml
# configs/targets/nitrogen.yaml 核心配置
model:
  use_groupnorm: true
label_transform:
  mode: "robust"
training:
  scheduler:
    type: "cosine_warmup"
```

#### 磷（预期 0.15 → 0.25~0.30）

标准配置即可，注意预处理顺序。

### 调参建议

| 超参数 | 默认值 | 调整范围 | 影响 |
|--------|--------|----------|------|
| `baseline_lambda` | 100 | 100-2000 | 基线平滑度↑ |
| `learning_rate` | 1e-4 | 5e-5~2e-4 | 收敛速度 |
| `dropout_rate` | 0.4 | 0.3-0.5 | 过拟合↓ |
| `warmup_epochs` | 10 | 5-15 | 训练稳定性↑ |
| `baseline_shift` | 0.02 | 0.01-0.05 | 增强强度 |

**调参策略**：
1. **K值/有机质**：优先调 `baseline_lambda`（1000→1500→2000）
2. **氮**：稳定为主，保守调参
3. **磷**：适度增强，`baseline_shift: 0.03`

---

## ❓ 常见问题

### Q1: `manage.py` 报错 `invalid choice: 'k_values'`

**原因**：参数名错误  
**解决**：使用 `K_value`（大写K+下划线）
```powershell
# ❌ 错误
python manage.py train --target k_values

# ✅ 正确
python manage.py train --target K_value
```

### Q2: PowerShell命令续行怎么写？

**解决**：使用反引号 `` ` ``（不是bash的`\`）
```powershell
python manage.py train `
    --target K_value `
    --model advanced `
    --epochs 150
```

### Q3: 如何使用新的预处理流水线？

**当前**：需要手动集成到训练脚本  
**未来**：CLI完成后自动支持  

**手动集成示例**：
```python
from src.preprocess_pipeline import PreprocessPipeline

# 训练脚本中
pipeline = PreprocessPipeline(config['preprocessing'])
pipeline.fit(nir_train, raman_train)
nir_test, raman_test = pipeline.transform(nir_test, raman_test)
```

### Q4: 旧配置文件去哪了？

已移至 `configs/archive/`，需要时可恢复。

### Q5: R²提升不明显怎么办？

1. 检查预处理：`baseline_lambda` 是否调整？
2. 检查数据：是否使用了 `preaug` 增强数据？
3. 检查标签变换：偏态分布是否用了 `log1p`？
4. 增加训练轮数：150 → 200 epochs

### Q6: 如何查看某一折的详细结果？

```powershell
# 查看fold 0的预测图
Start-Process "results\cross_validation\latest\visualizations\predictions_fold_0.png"

# 查看所有折的指标
Get-Content "results\cross_validation\latest\reports\metrics.csv"
```

---

## 📖 扩展阅读

- [README.md](../README.md) - 项目总览
- [PROJECT_REFACTOR.md](PROJECT_REFACTOR.md) - v2.0重构说明
- [CHANGELOG_V2.md](CHANGELOG_V2.md) - 详细变更日志
- [configs/base.yaml](../configs/base.yaml) - 完整配置示例

---

**最后更新**: 2026-01-03  
**适用版本**: v2.0+

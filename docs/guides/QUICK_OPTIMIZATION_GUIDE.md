# 快速优化指南

## 🚀 已应用优化（立即生效）

已修改 `train_with_optimal_config.py` 的关键参数：

### 修改的参数

```python
# 之前 → 优化后
EPOCHS = 150 → 250          # 充分训练
PATIENCE = 30 → 35          # 更耐心等待收敛
MIN_EPOCHS = 50 → 80        # 避免过早停止
LR = 0.001 → 0.0003         # 降低学习率3.3倍
WEIGHT_DECAY = 1e-4 → 3e-4  # 增强正则化
GATE_HIDDEN = 128 → 64      # 减小模型容量
DROPOUT = 0.3 → 0.35        # 增强Dropout
```

### 预期改进

| 成分 | 当前Val R² | 预期Val R² | 当前Test R² | 预期Test R² |
|------|-----------|-----------|------------|------------|
| K值 | 0.911±0.055 | **0.95-0.96** | -0.069±0.044 | **0.25-0.35** |
| 氮 | 0.994±0.002 | **0.97-0.98** | 0.012±0.021 | **0.10-0.20** |
| 磷 | 0.991±0.002 | **0.96-0.97** | -0.177±0.140 | **0.15-0.25** |
| 有机质 | 0.992±0.005 | **0.96-0.97** | -1.485±0.074 | **0.20-0.30** |

## 📝 立即开始训练

### 方式1: 单个成分快速验证（推荐）

```powershell
# 先测试K值（最具挑战性）
python train_with_optimal_config.py --component K_value

# 如果K值改善，再测试氮
python train_with_optimal_config.py --component nitrogen
```

### 方式2: 批量训练所有成分

```powershell
python train_with_optimal_config.py --component all
```

### 方式3: 使用新配置文件（可选）

```powershell
# 如果train_with_optimal_config.py需要支持config文件
python src/cross_validation_training.py --target K_value --model lightweight --config configs/config_attention_optimized.yaml
```

## 📊 训练监控

训练时关注：
1. **Val R²趋势**: 应稳定上升，不应剧烈波动
2. **Train-Val Gap**: 应<0.05，过大说明过拟合
3. **Fold间方差**: 应<±0.02，过大说明不稳定
4. **Loss曲线**: 应平滑下降，无剧烈震荡

## 🔍 结果对比

训练完成后，对比：
```
results/optimal_training/          # 旧版结果（参考）
results/optimized_training/        # 新版结果（如使用新输出目录）
```

关键指标：
- Val R² 均值和标准差
- Test R² 均值和标准差
- 最佳epoch分布（应在100-200之间）

## 🎯 进一步优化方向

如果效果仍不理想：

### 学习率微调
```python
# 如果验证集R²仍低
LR = 0.0002  # 进一步降低

# 如果训练太慢
LR = 0.0004  # 稍微提高
```

### 模型容量调整
```python
# 如果过拟合
GATE_HIDDEN = 48  # 进一步减小

# 如果欠拟合
GATE_HIDDEN = 96  # 稍微增大
```

### Dropout调整
```python
# 如果过拟合
DROPOUT = 0.4  # 增强

# 如果欠拟合
DROPOUT = 0.3  # 降低
```

## 📋 预期训练时间

| 成分 | 单折时间 | 5折总时间 |
|------|---------|----------|
| K值 | ~15-20分钟 | ~1.5-2小时 |
| 氮 | ~15-20分钟 | ~1.5-2小时 |
| 磷 | ~15-20分钟 | ~1.5-2小时 |
| 有机质 | ~15-20分钟 | ~1.5-2小时 |
| **全部** | - | **6-8小时** |

建议：先训练K值验证效果，再决定是否训练其他成分。

---

**准备好了吗？执行命令开始优化训练！**

```powershell
python train_with_optimal_config.py --component K_value
```

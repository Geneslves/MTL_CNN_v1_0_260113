# 运行命令速查（v2.1）

以下命令均在项目根目录执行。

## 基线配置 (20251231)

### 单个成分训练
```bash
# K值
python src/cross_validation_training.py --target K_value --model advanced --config configs/config.yaml

# 氮含量
python src/cross_validation_training.py --target nitrogen --model advanced --config configs/config.yaml

# 磷含量
python src/cross_validation_training.py --target phosphorus --model advanced --config configs/config.yaml

# 有机质
python src/cross_validation_training.py --target organic_matter --model advanced --config configs/config.yaml
```

### 批量训练
```bash
# 使用manage.py统一入口
python manage.py train --target all --model advanced --config configs/config.yaml
```

## 最优注意力配置

### 单个成分训练
```bash
# K值（使用ECA注意力）
python train_with_optimal_config.py --component K_value

# 氮含量（使用CBAM注意力）
python train_with_optimal_config.py --component nitrogen

# 磷含量（使用CBAM注意力）
python train_with_optimal_config.py --component phosphorus

# 有机质（使用CBAM注意力）
python train_with_optimal_config.py --component organic_matter
```

### 批量训练
```bash
# 训练全部成分
python train_with_optimal_config.py --component all

# 自定义参数
python train_with_optimal_config.py --component all --epochs 200 --batch-size 16 --lr 0.0005
```

## 数据准备

### 从原始Excel生成processed数据
```bash
# 生成原始train/test划分
python scripts/generate_data_from_raw.py

# 生成preaug数据（2倍增强）
python manage.py generate --all --multiplier 2 --source original

# 单个成分
python manage.py generate --components N --multiplier 2 --source original
```

### 校验数据质量
```bash
# 校验preaug数据
python scripts/verify_augmented_data.py --component N
python scripts/verify_augmented_data.py --component K
```

## 结果评估

### 查看最新结果
```bash
# 交叉验证结果（基线配置）
# 查看 results/cross_validation/latest/reports/CV_REPORT.md

# 最优注意力结果
# 查看 results/optimal_training/COMPLETE_TRAINING_REPORT.md
```

### 计算测试集ensemble R²
```bash
python tools/compute_test_ensemble.py
```

## 配置文件说明

- `configs/config.yaml` - 20251231基线配置（preaug + GroupNorm）
- `configs/config_optimal_attention.yaml` - 最优注意力配置（LightweightCNN + Attention）
- `configs/base.yaml` - v2.0基础配置（参考）
- `configs/config_attention_example.yaml` - 注意力配置示例（参考）
- `configs/targets/*.yaml` - 目标专用配置（继承base.yaml）

## 历史配置（归档）

```bash
# 使用归档配置（仅供参考，不推荐使用）
python src/cross_validation_training.py --target nitrogen --model advanced --config configs/archive/config_preaug.yaml
```

---

**更新日期**: 2026-01-08  
**版本**: v2.1

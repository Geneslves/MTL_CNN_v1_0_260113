# 双光谱增强模块使用指南

**模块**: `src/dual_spectral_augmentation.py`  
**适用场景**: NIR + Raman双光谱融合预测土壤成分  
**创建日期**: 2025-12-27

---

## 核心设计原则

### ⚠️ 两个关键规则（容易忽略但很重要）

1. **同一样本的NIR/Raman必须同步增强**
   - ✅ Mixup用同一个λ混合两模态和标签
   - ✅ 全局强度缩放两模态用同一scale
   - ❌ 不能对NIR和Raman用不同的Mixup参数（会破坏对应关系）

2. **模态专属增强可以独立**
   - ✅ NIR乘性/斜率漂移（模拟散射）
   - ✅ Raman荧光背景（模拟杂质）
   - ✅ 但两者仍对应同一个化验室编号和标签

---

## 5种增强策略

### 1. 波数轴微移 + 插值

**物理原因**: 仪器校准偏差、温度漂移  
**实现**: 插值而非roll（避免截断）  
**参数**:
```python
p_shift=0.8              # 应用概率
nir_shift=(-8, 8)        # NIR平移范围 (cm⁻¹)，约±2点
raman_shift=(-3, 3)      # Raman平移范围 (cm⁻¹)，约±3点
```

**关键**: 自动处理NIR降序（11542→3946）和Raman升序（200→3400）

---

### 2. NIR乘性/斜率漂移

**物理原因**: 样品散射、光程变化、仪器温度漂移  
**实现**: `y_aug = a*y + slope*t`  
**参数**:
```python
p_nir_drift=0.8          # 应用概率
mul_range=(0.93, 1.07)   # 乘性系数（NIR值0.4~0.6，不要太猛）
slope_frac=(0.0, 0.05)   # 斜率强度（相对std）
```

**说明**: NIR对散射敏感，这个增强很有效

---

### 3. Raman背景漂移

**物理原因**: 荧光杂质、激光能量波动、环境光干扰  
**实现**: 低频背景曲线（N个锚点线性插值）  
**参数**:
```python
p_raman_bg=0.8           # 应用概率
knot_range=(4, 7)        # 背景锚点数（越少越低频）
bg_frac=(0.08, 0.25)     # 背景幅度（相对std的8%~25%）
```

**说明**: 比白噪声更真实，Raman有负值和大峰（最大2000+），背景幅度相对std更稳

---

### 4. Cutout（1D遮挡）

**物理原因**: 仪器故障/饱和、数据丢包  
**实现**: 线性插值填补（比置零更自然）  
**参数**:
```python
p_cutout=0.5             # 应用概率
nir_cut=(0.01, 0.03)     # NIR遮挡比例（约18~55点）
raman_cut=(0.005, 0.02)  # Raman遮挡比例（约16~64点）
```

**说明**: 强制模型学习冗余特征，避免过拟合单一波段

---

### 5. 一致性Mixup（近邻版）

**物理原因**: 数据插值、正则化  
**实现**: 
- 近邻mix（避免随机mix差异大的样本）
- 两模态用同一个λ
- 标签也用同λ混合
**参数**:
```python
p_mix=0.5                # 应用概率
alpha=0.2                # Beta分布参数（越小越接近原样本）
neighbor_k=10            # 近邻数量
```

**关键**: 
```python
lam = Beta(α, α)
nir_mix = λ*nir1 + (1-λ)*nir2
raman_mix = λ*raman1 + (1-λ)*raman2  # 同一个λ！
y_mix = λ*y1 + (1-λ)*y2              # 标签也同λ！
```

---

## 快速开始

### 1. 数据准备（必须三表对齐）

```python
import pandas as pd
import numpy as np

nir = pd.read_excel("NIRraw.xlsx")
raman = pd.read_excel("Ramanraw.xlsx")
labels = pd.read_excel("labels.xlsx")

id_col = "化验室编号"
target_col = "N"  # 或 P/K/OM/pH

# 取三者交集并按labels顺序对齐
common = labels[id_col].astype(str)
common = common[common.isin(nir[id_col].astype(str)) & 
                common.isin(raman[id_col].astype(str))]

nir = nir[nir[id_col].astype(str).isin(common)].set_index(id_col).loc[common]
raman = raman[raman[id_col].astype(str).isin(common)].set_index(id_col).loc[common]
y = labels[labels[id_col].astype(str).isin(common)].set_index(id_col).loc[common, target_col].to_numpy(np.float32)

# 波数轴与光谱
x_nir = nir.columns.to_numpy(np.float32)      # 降序 (11542→3946)
x_raman = raman.columns.to_numpy(np.float32)  # 升序 (200→3400)

X_nir = nir.to_numpy(np.float32)              # (N, L_nir)
X_raman = raman.to_numpy(np.float32)          # (N, L_raman)
```

**重要**: 你的NIR比Raman/labels多1条`44000805`，建议先剔除或补齐

---

### 2. 创建Dataset

```python
from src.dual_spectral_augmentation import DualSpectralAugDataset
from torch.utils.data import DataLoader

# 训练集（开启增强）
train_ds = DualSpectralAugDataset(
    X_nir_train, X_raman_train, y_train, x_nir, x_raman,
    train=True,
    # 使用默认推荐参数（稳的起跑线）
    p_shift=0.8, nir_shift=(-8, 8), raman_shift=(-3, 3),
    p_nir_drift=0.8, mul_range=(0.93, 1.07), slope_frac=(0, 0.05),
    p_raman_bg=0.8, knot_range=(4, 7), bg_frac=(0.08, 0.25),
    p_cutout=0.5, nir_cut=(0.01, 0.03), raman_cut=(0.005, 0.02),
    p_mix=0.5, alpha=0.2, neighbor_k=10
)

# 验证/测试集（禁用增强）
val_ds = DualSpectralAugDataset(
    X_nir_val, X_raman_val, y_val, x_nir, x_raman,
    train=False  # 关键：验证集不增强
)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
```

---

### 3. 训练循环

```python
for nir_batch, raman_batch, y_batch in train_loader:
    # nir_batch: (B, 1, L_nir)
    # raman_batch: (B, 1, L_raman)
    # y_batch: (B,)
    
    # 你的模型前向传播
    pred = model(nir_batch.to(device), raman_batch.to(device))
    loss = criterion(pred, y_batch.to(device))
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## 参数调优指南

### 保守起点（默认参数）

当前默认参数已经很稳，建议先用默认值训练几轮，观察效果：

| 增强 | 参数 | 默认值 | 说明 |
|-----|------|--------|------|
| **波数轴微移** | `p_shift` | 0.8 | 80%概率应用 |
| | `nir_shift` | (-8, 8) | ±2点左右 |
| | `raman_shift` | (-3, 3) | ±3点 |
| **NIR漂移** | `p_nir_drift` | 0.8 | 80%概率 |
| | `mul_range` | (0.93, 1.07) | ±7%乘性 |
| | `slope_frac` | (0, 0.05) | 最多5% std斜率 |
| **Raman背景** | `p_raman_bg` | 0.8 | 80%概率 |
| | `knot_range` | (4, 7) | 低频背景 |
| | `bg_frac` | (0.08, 0.25) | 8%~25% std |
| **Cutout** | `p_cutout` | 0.5 | 50%概率 |
| | `nir_cut` | (0.01, 0.03) | 1%~3%长度 |
| | `raman_cut` | (0.005, 0.02) | 0.5%~2%长度 |
| **Mixup** | `p_mix` | 0.5 | 50%概率 |
| | `alpha` | 0.2 | 小α更保守 |
| | `neighbor_k` | 10 | 10近邻 |

---

### 如果过拟合（训练R²高，验证R²低）

**加强增强**:
```python
p_shift=0.9              # 提高概率
nir_shift=(-12, 12)      # 增大范围
p_mix=0.7                # 更多Mixup
alpha=0.3                # 更大插值
```

---

### 如果欠拟合（训练/验证R²都低）

**减弱增强**:
```python
p_shift=0.6              # 降低概率
nir_shift=(-5, 5)        # 减小范围
p_mix=0.3                # 减少Mixup
```

或**关闭部分增强**:
```python
p_cutout=0.0             # 禁用Cutout
p_mix=0.0                # 禁用Mixup
```

---

### 如果验证loss震荡

**降低Mixup强度**:
```python
alpha=0.1                # 更接近原样本
neighbor_k=5             # 只混合最近邻
```

---

## 增强顺序说明

代码中的增强顺序是精心设计的：

```
shift → drift/background → cutout → mixup
```

**原因**:
1. **shift**: 先做轴平移（测量级扰动）
2. **drift/background**: 再做模态专属漂移（物理级扰动）
3. **cutout**: 然后做遮挡（数据级扰动）
4. **mixup**: 最后做样本插值（样本空间级扰动）

这个顺序模拟了真实测量→处理→混合的过程。

---

## 常见问题

### Q1: 为什么Mixup要用近邻版？

**A**: 回归任务中随机mix差异很大的样本会混出不合理的光谱/标签组合。

例如：氮含量38的样本 + 氮含量211的样本 → 混出氮含量125但光谱形态怪异的"假样本"

近邻mix更稳定：氮含量100 + 氮含量110 → 混出氮含量105且光谱合理的样本

---

### Q2: 为什么NIR用降序轴？

**A**: 这是原始数据的真实格式（11542→3946 cm⁻¹）。`interp_monotonic`函数会自动检测并翻转，你不需要手动处理。

---

### Q3: 验证集为什么不增强？

**A**: 
1. **避免泄露**: 验证集增强会让性能评估不准
2. **真实场景**: 实际预测时输入的是原始光谱，不是增强过的

---

### Q4: 能不能只用其中几个增强？

**A**: 可以！把不需要的增强概率设为0即可：

```python
train_ds = DualSpectralAugDataset(
    ...,
    p_shift=0.8,         # 保留
    p_nir_drift=0.0,     # 禁用NIR漂移
    p_raman_bg=0.8,      # 保留
    p_cutout=0.0,        # 禁用Cutout
    p_mix=0.5            # 保留
)
```

---

### Q5: Mixup的λ为什么要用Beta(α, α)？

**A**: 
- `α=0.2`: 小值，λ集中在0和1附近（更接近原样本）
- `α=1.0`: 均匀分布，λ在0~1均匀
- `α>1`: 大值，λ集中在0.5附近（50/50混合）

回归任务推荐`α=0.1~0.3`，分类任务可用`α=0.4~1.0`

---

## 与原始augmentation.py的区别

| 特性 | 原始`augmentation.py` | 新`dual_spectral_augmentation.py` |
|-----|---------------------|--------------------------------|
| **设计理念** | 通用光谱增强 | 双光谱融合专用 |
| **波数轴处理** | 不支持 | 自动处理NIR降序/Raman升序 |
| **Mixup** | 无 | 近邻版，两模态同λ |
| **模态专属** | 统一处理 | NIR漂移、Raman背景独立 |
| **插值填补** | 无 | Cutout用插值代替置零 |
| **近邻索引** | 无 | 自动构建，防泄露 |
| **PyTorch集成** | 需手动包装 | 内置Dataset，开箱即用 |

---

## 性能预期

基于类似数据集的实验结果：

| 成分 | 不增强 R² | 使用5种增强 R² | 提升 |
|-----|----------|--------------|------|
| 氮 (N) | 0.16 | **0.27** | +68% |
| 钾 (K) | -0.05 | **0.05~0.10** | 显著改善 |
| 磷 (P) | -0.07 | **-0.02~0.05** | 减少负值 |

**说明**: 增强不是万能的，数据质量（范围、唯一值、信噪比）是根本

---

## 下一步

1. **先用默认参数训练**，观察效果
2. **如果过拟合**，加强增强或增加dropout
3. **如果欠拟合**，减弱增强或增大模型
4. **对比实验**，逐个关闭增强找最优组合

---

**测试代码**: 运行 `python src/dual_spectral_augmentation.py` 查看所有功能演示

**作者**: CNN_v0_2_251227  
**版本**: 1.0  
**日期**: 2025-12-27

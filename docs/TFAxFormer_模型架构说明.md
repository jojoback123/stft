# TFAxFormer: Time-Frequency Axial Transformer

> 面向 STFT 时频图的轴承故障诊断模型

---

## 一、模型命名

**TFAxFormer** = **T**ime-**F**requency **Ax**ial Trans**Former**

核心思想：在 STFT 时频图上，利用**方向感知**的窗口注意力和**全局轴向**注意力，分别捕获频率域和时间域的故障特征，最终通过多尺度特征融合完成分类。

---

## 二、模型总览

| 属性 | 值 |
|------|-----|
| 输入 | `[B, 2, 129, 33]`（实部+虚部，129 频率 bin × 33 时间帧） |
| 输出 | `[B, 6]`（6 类故障分类） |
| 参数量 | 23.5M |
| 架构范式 | 层级式 Vision Transformer（4 stage） |
| 核心注意力 | CSWin-TF 方向条带注意力 + 全局轴向注意力 |

**前向流水线：**

```
输入 [B,2,129,33]
  ↓
DirectionalStem（方向感知 CNN 下采样）→ [B,64,65,17]
  ↓
BandSelection（可学习频带选择门控）
  ↓
Stage 1: CSWin-TF Blocks ×2, dim=80   → [B,80,65,17]
  ↓ StageDownsample (2,1)
Stage 2: CSWin-TF Blocks ×2, dim=160  → [B,160,33,17]
  ↓ StageDownsample (2,2)
Stage 3: CSWin-TF Blocks ×6 + FreqAxial, dim=320  → [B,320,17,9]
  ↓ StageDownsample (1,1)
Stage 4: CSWin-TF Blocks ×2 + FreqAxial + TimeAxial, dim=640  → [B,640,17,9]
  ↓
MultiScalePool（4 stage 特征聚合 + GeM 池化）→ [B,640]
  ↓
Dropout(0.15) → Linear → [B,6]
```

---

## 三、各组件详细说明

### 3.1 DirectionalStem（方向感知 CNN 茎）

**设计动机：** STFT 时频图的频率轴和时间轴具有完全不同的物理含义。频率轴编码故障的特征频率成分（如内圈通过频率 BPFI、外圈通过频率 BPFO），时间轴编码这些频率成分的时间演化规律。传统的正方形卷积核无法感知这种各向异性。

**结构：** 三路并行分支 + 级联下采样。

```
输入 [B, 2, 129, 33]
  ↓ Pre: Conv2d(3×3) → LN → GELU → [B, 32, 129, 33]
  ├── Branch_F: Conv2d(5×1) → 频率方向感受野
  ├── Branch_T: Conv2d(1×5) → 时间方向感受野
  └── Branch_C: Conv2d(3×3, dilation=2) → 上下文（感受野 7×7）
  ↓ Concat + Conv2d(1×1) 融合 → [B, 64, 129, 33]
  ↓ AntiAliasDownsample(stride=2,1) → 频率减半
  ↓ Refine: Conv2d(3×3)
  ↓ AntiAliasDownsample(stride=1,2) → 时间减半
  → [B, 64, 65, 17]
```

**关键设计：**
- **频率分支 (5×1)**：捕获频率维度的局部模式，如窄带谐波峰
- **时间分支 (1×5)**：捕获时间维度的局部模式，如冲击响应的衰减
- **上下文分支 (3×3, d=2)**：用扩张卷积获得 7×7 的大感受野，捕获时频联合模式
- **反走样下采样 (AntiAliasDownsample)**：先 blur (AvgPool) 再下采样，避免频率混叠，同时有残差旁路保留高频细节

**类似结构参考：**
- **Inception Module** (Szegedy et al., 2015)：多尺度并行卷积的思想源头
- **HorNet** (Rao et al., 2022)：各向异性卷积在视觉中的应用

---

### 3.2 BandSelection（可学习频带选择）

**设计动机：** 轴承故障信号的能量集中在特定频率带（如转频及其倍频），大量频率 bin 包含的是背景噪声。需要一个轻量级的频率通道注意力来突出关键频带。

**结构：**
```
输入 [B, C, F, T]
  ↓ 时间维均值池化 → [B, C, F]
  ↓ Depthwise Conv1d(k=7) 沿频率轴
  ↓ Pointwise Conv1d(1×1)
  ↓ Sigmoid → score [B, C, F, 1]
  ↓ 输入 × score → 加权输出
```

**本质：** 沿频率轴的 SE-style 注意力 (Hu et al., 2018)，但用 1D 卷积替代全连接层，保留频率轴的局部性。

**类似结构参考：**
- **Squeeze-and-Excitation (SE)** (Hu et al., 2018)：通道注意力的经典范式
- **CBAM** (Woo et al., 2018)：空间+通道双重注意力

---

### 3.3 CSWin-TF 注意力（核心创新）

**设计动机：** 标准窗口注意力（如 Swin Transformer）用固定大小的正方形窗口划分特征图，对时频图而言不够灵活。频率维度需要覆盖更大范围以捕获宽带故障特征，而时间维度因为帧数少（33→17→9），更适合用较小窗口。CSWin-TF 将注意力分解为两个方向性分支，分别使用不同形状的窗口。

**结构：**

```
输入 x [B, C, F, T]
  ├── Freq-strip 分支 (75% heads):
  │     Conv1x1 → dim_f
  │     TFWindowMHSA(window=(64,8)) → 频率长条，覆盖大频率范围
  │     Conv1x1 → dim
  │     × freq_gate (learnable, init=1.0)
  │
  └── Time-strip 分支 (25% heads):
        Conv1x1 → dim_t
        TFWindowMHSA(window=(16,33)) → 时间长条，覆盖全时间范围
        Conv1x1 → dim
        × time_gate (learnable, init=0.33)
  ↓
  freq_gate × y_freq + time_gate × y_time
```

**关键设计：**
- **非对称 head 分配**：75% 的 attention heads 分给频率分支，25% 给时间分支。这反映了故障诊断中频率信息比时间信息更重要的领域先验
- **可学习门控**：`freq_gate` 初始化为 1.0（主导），`time_gate` 初始化为 0.33（辅助）。训练过程中门控值可自适应调整
- **频率分支窗口 (64×8)**：在频率轴上覆盖 64 bins（几乎全频带），在时间轴上只看 8 帧的局部
- **时间分支窗口 (16×33)**：在时间轴上覆盖 33 帧（全部时间帧），在频率轴上看 16 bins 的局部
- **Shifted Window**：交替使用 shift/no-shift 窗口（仅沿时间轴 shift），保证跨窗口信息流动

**类似结构参考：**
- **CSWin Transformer** (Dong et al., 2022)：十字形条带注意力的首创
- **Swin Transformer** (Liu et al., 2021)：移位窗口注意力的奠基工作
- **Pale Transformer** (Wu et al., 2022)：各向异性注意力的探索

---

### 3.4 全局轴向注意力（Global Axial Attention）

**设计动机：** CSWin-TF 的窗口注意力虽然高效，但受限于窗口大小无法建立真正的全局依赖。在深层 stage（Stage 3/4），特征图已经很小（17×9），可以负担全局注意力的计算开销。全局轴向注意力沿单一轴展开，计算量为 O(F²T + FT²)，远低于全局自注意力的 O((FT)²)。

**结构：**

```
TFWindowBlock 的 forward:
  x = x + DropPath(CSWin-TF(Norm(x)))       ← 局部窗口注意力
  x = x + DropPath(gate_f × FreqAxial(Norm(x)))  ← 全局频率轴向（Stage 2,3）
  x = x + DropPath(gate_t × TimeAxial(Norm(x)))  ← 全局时间轴向（Stage 3）
  x = x + DropPath(MLP(Norm(x)))             ← FFN
```

**频率轴向（FreqAxial）：**
- 将 [B, C, F, T] 重排为 [B×T, F, C]
- 对每个时间帧，所有频率 bin 之间做全局自注意力
- 可以捕获远距离频率成分之间的相关性（如基频与倍频的关系）
- 门控初始值 0.6，较强

**时间轴向（TimeAxial）：**
- 将 [B, C, F, T] 重排为 [B×F, T, C]
- 对每个频率 bin，所有时间帧之间做全局自注意力
- 捕获时域演化规律（如故障的周期性冲击模式）
- 门控初始值 0.03，极弱（训练中自适应增强）

**类似结构参考：**
- **Axial Attention** (Wang et al., 2020)：轴向注意力的原始工作
- **CCNet** (Huang et al., 2019)：十字交叉注意力，类似轴向思想
- **AxialDeepLab** (Wang et al., 2020)：轴向注意力在分割中的应用

---

### 3.5 StageFiLM（阶段级通道条件化）

**设计动机：** 每个 stage 结束后，用全局平均池化提取该 stage 的统计信息，通过 FiLM (Feature-wise Linear Modulation) 对特征图做通道级的 scale 和 bias 调制。这类似于 Batch Normalization 的可学习版本，但条件化于输入内容而非全局统计。

**结构：**
```
g = GAP(x) → [B, C]
film = FC(C→C//4) → GELU → FC(C//4→2C)
scale, bias = chunk(film, 2)
output = x × (1 + tanh(scale)) + bias
```

**类似结构参考：**
- **FiLM** (Perez et al., 2018)：条件化特征调制的经典工作
- **StyleGAN** (Karras et al., 2019)：AdaIN 机制的启发

---

### 3.6 MLP2d with DWConv（带深度可分离卷积的 FFN）

**设计动机：** 标准 Transformer 的 FFN 是两层全连接网络，缺乏局部归纳偏置。在 FC1 和 FC2 之间插入一个深度可分离卷积 (DWConv)，引入 3×3 的局部空间信息，有助于时频图中的局部特征提取。

**结构：**
```
x → FC(C→4C) → GELU → DWConv(3×3, groups=4C) → GELU → FC(4C→C)
```

MLP ratio 设为 2.0（而非标准的 4.0），降低参数量的同时配合 DWConv 的补偿。

**类似结构参考：**
- **CvT** (Wu et al., 2021)：卷积增强的 Vision Transformer
- **LocalViT** (Li et al., 2021)：在 FFN 中引入深度可分离卷积
- **MobileViT** (Mehta & Rastegari, 2022)：轻量级混合架构

---

### 3.7 MultiScalePool + GeM（多尺度特征聚合）

**设计动机：** 标准做法是只用最后一个 stage 的特征做分类（如 ViT 的 [CLS] token）。但在故障诊断中，浅层特征（高频率分辨率）和深层特征（高语义抽象）都很重要。多尺度聚合可以同时利用各层级的信息。

**结构：**
```
feats[0]: [B, 80, 65, 17]  → GeM → [B, 80]  → Linear(80→640)  ─┐
feats[1]: [B, 160, 33, 17] → GeM → [B, 160] → Linear(160→640) ─┤
feats[2]: [B, 320, 17, 9]  → GeM → [B, 320] → Linear(320→640) ─┤ Sum → LN
feats[3]: [B, 640, 17, 9]  → GeM → [B, 640] → Linear(640→640) ─┘
  ↓
[B, 640] → Dropout(0.15) → Linear(640→6)
```

**GeM (Generalized Mean Pooling)：**

$$\text{GeM}(x) = \left(\frac{1}{HW}\sum_{h,w} x_{h,w}^p\right)^{1/p}$$

其中 $p$ 是可学习参数（初始化为 3.0）。当 $p=1$ 时退化为平均池化，$p→∞$ 时趋向最大池化。训练中 $p$ 自适应到最优聚合方式。

**类似结构参考：**
- **FPN** (Lin et al., 2017)：多尺度特征金字塔网络
- **GeM Pooling** (Radenović et al., 2019)：图像检索中的广义均值池化
- **HRNet** (Sun et al., 2019)：多分辨率并行网络

---

## 四、与知名架构的对比

| 特性 | Swin Transformer | CSWin Transformer | FasterViT | **TFAxFormer** |
|------|-----------------|-------------------|-----------|---------------|
| 输入类型 | 自然图像 | 自然图像 | 自然图像 | **STFT 时频图** |
| 窗口类型 | 正方形窗口 | 十字形条带 | HAT 层级注意力 | **TF 方向条带 + 轴向** |
| 各向异性 | ✗ | 部分 | ✗ | **✓（频率/时间独立建模）** |
| 全局注意力 | 靠 shift 近似 | 条带覆盖 | carrier tokens | **显式轴向注意力** |
| 领域先验 | 无 | 无 | 无 | **频带选择 + 方向茎** |
| 池化方式 | GAP | GAP | GAP | **GeM + 多尺度融合** |
| 特征图形状 | 正方形 | 正方形 | 正方形 | **非对称矩形 (F≫T)** |

---

## 五、设计理念总结

TFAxFormer 的核心设计哲学是**让模型架构匹配数据的物理结构**：

1. **频率和时间是不同的物理量** → 用方向感知的 stem、非对称窗口、独立的 head 分配来分别建模
2. **故障特征在特定频带** → 用 BandSelection 做可学习的频带加权
3. **需要局部细节和全局上下文** → 用 CSWin-TF 窗口注意力捕获局部，轴向注意力捕获全局
4. **不同层级的特征互补** → 用多尺度池化融合浅层（高频率分辨率）和深层（高语义）特征
5. **时频图非对称** → 下采样策略非对称（频率先降，时间后降），保持合理的宽高比

---

## 六、参考文献

- Swin Transformer: Liu, Z. et al. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*.
- CSWin Transformer: Dong, X. et al. (2022). CSWin Transformer: A general vision transformer backbone with cross-shaped window self-attention. *CVPR*.
- FasterViT: Hatamizadeh, A. et al. (2023). FasterViT: Fast vision transformers with hierarchical attention. *ICLR*.
- Axial Attention: Wang, H. et al. (2020). Axial-DeepLab: Stand-alone axial-attention for panoptic segmentation. *ECCV*.
- GeM Pooling: Radenović, F. et al. (2019). Fine-tuning CNN image retrieval with no human annotation. *TPAMI*.
- FiLM: Perez, E. et al. (2018). FiLM: Visual reasoning with a general conditioning layer. *AAAI*.
- SE-Net: Hu, J. et al. (2018). Squeeze-and-excitation networks. *CVPR*.
- Inception: Szegedy, C. et al. (2015). Going deeper with convolutions. *CVPR*.
- CvT: Wu, H. et al. (2021). CvT: Introducing convolutions to vision transformers. *ICCV*.
- DropPath: Huang, G. et al. (2016). Deep networks with stochastic depth. *ECCV*.
- Mixup: Zhang, H. et al. (2018). mixup: Beyond empirical risk minimization. *ICLR*.
- CutMix: Yun, S. et al. (2019). CutMix: Regularization strategy to train strong classifiers with localizable features. *ICCV*.

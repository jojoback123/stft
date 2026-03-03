## TFAxFormer / DBAxialFormerV2 正则化策略说明

本文整理当前代码里“我是怎么做正则化/防过拟合”的整体过程，按**数据层 → 模型结构层 → 训练与优化层**三个层次来描述，并尽量对应到具体参数和代码位置，方便以后查阅和调参。

---

## 一、总体思路概览

**正则化总体框架：**

- **数据层**：
  - `TimeFreqSpecAugment`：对 STFT 时频图做随机频带/时间遮挡（SpecAugment 风格）
  - `MixupCutMix`：在 batch 维度上做 Mixup / CutMix，平滑决策边界、增强鲁棒性
- **模型结构层**：
  - `LayerNorm2d`、`DropPath`、`MLP2d` 内部的 `drop` 作为结构性正则化
  - 方向感知 `DirectionalStem` + 频带门控 `BandSelection` 抑制噪声频带
  - `StageFiLM`、`GeM` + `MultiScalePool` 等带有归一/重标定效果的模块
- **训练与优化层**：
  - `AdamW` 的 `weight_decay` 做 L2 权重衰减
  - `CrossEntropyLoss(label_smoothing=…)` 做标签平滑
  - `ModelEMA` 做指数滑动平均，得到更平滑、更泛化的权重
  - `Early Stopping` + 余弦退火学习率调度控制训练过程中的过拟合

---

## 二、数据层正则化流程

### 2.1 STFT 样本载入

对应文件：`utils.py` 中的 `BearingSTFTDataset` / `BearingSTFTManifestDataset`。

- 从 `.npy` 加载预计算好的 STFT：`x = np.load(...).astype(np.float32)`
- 得到张量形状 `[C, F, T]`（通常 C=2，实部+虚部）
- 可选 `transform` 应用于张量（这里挂的是 `TimeFreqSpecAugment`）

这一层主要依赖**离线预处理**得到的 STFT，代码内不再做显式的减均值/除方差，假设预处理阶段已经做好幅值或能量的合理缩放。

### 2.2 时频图增强：TimeFreqSpecAugment

对应类：`utils.py` 中的 `TimeFreqSpecAugment`。

- 输入：`[C, F, T]`
- 以概率 `p`（由 `specaug_p` 控制）触发增强：
  - 沿频率轴做 `num_freq_masks` 次随机遮挡，每次遮挡宽度 \(w_f \in [0, \text{freq_mask_param}]\)
  - 沿时间轴做 `num_time_masks` 次随机遮挡，每次遮挡宽度 \(w_t \in [0, \text{time_mask_param}]\)
  - 被遮挡区域直接置为 `0.0`
- 触发逻辑在 `train.py`：
  - 当 `--use_specaug` 或配置里的 `use_specaug: true` 时：
    - 构造 `train_transform = TimeFreqSpecAugment(...)`
    - 在 `create_loaders` / `create_loaders_from_manifests` 里作为 `train_ds` 的 `transform` 挂上

**作用**：在频率/时间上随机“抠掉”一部分 STFT 能量，迫使模型不能过度依赖某些局部强能量模式，提升对频带缺失、噪声干扰的鲁棒性，本质上是一种数据层的结构性正则化。

### 2.3 批级增强：MixupCutMix

对应类：`utils.py` 中的 `MixupCutMix`。

- 在 `train_one_epoch` 内被调用：
  - 以概率 `prob` 对整个 batch 触发 Mixup/CutMix
  - 先随机打乱索引：`indices = randperm(B)`
  - 决定使用 Mixup 还是 CutMix（由 `switch_prob` 决定）
- **Mixup 分支**：
  - 从 Beta 分布 `Beta(alpha, alpha)` 采样 `lam`
  - `x' = lam * x + (1 - lam) * x[indices]`
  - 损失：`lam * CE(logits, y) + (1-lam) * CE(logits, y[indices])`
- **CutMix 分支**：
  - 随机裁剪出矩形区域，将该区域替换为打乱样本中的 patch
  - `lam` 由被裁剪区域面积 / 整图面积决定
  - 损失同样用双标签加权的交叉熵

在 `train.py` 中，当 `--use_mixup` 为真时：

- 构造 `mixup_fn = MixupCutMix(mixup_alpha, cutmix_alpha, prob, switch_prob)`
- 在 `train_one_epoch` 中传入 `mixup_fn`

**作用**：在输入空间和标签空间双重平滑决策边界，减弱模型对单个样本噪声的记忆，从而显著缓解过拟合。结合 label smoothing，形成了一个比较激进的标签层正则化方案。

---

## 三、模型结构层的“内生正则化”

### 3.1 归一化与残差结构

**LayerNorm2d**

- 出现在 `TFWindowBlock` 内的 `norm1`、`norm2`，以及轴向注意力路径的 `norm_axial_f` / `norm_axial_t`。
- 在 `StageDownsample` 中，下采样后的特征也接了 `LayerNorm2d` + `GELU`。
- 对每个通道做归一化，有助于稳定训练、抑制梯度爆炸，也起到轻微正则效果。

**残差结构 + DropPath（随机深度）**

- `TFWindowBlock.forward`：
  - `x = x + drop_path(attn(norm1(x)))`
  - 可选的 `freq/time` 轴向注意力路径也通过 DropPath
  - `x = x + drop_path(mlp(norm2(x)))`
- `DropPath` 比例由 `drop_path_rate` 控制，整体参数在 `train.py` 中通过 `axial_drop_path_rate` 传入 `DBAxialFormerV2` → `HierarchicalAxialBackbone`。

**作用**：

- 残差 + 归一化是标准 Transformer 稳定训练的“软正则”。
- DropPath 随机丢弃一部分残差分支，使不同 mini-batch 看到的有效网络深度不同，相当于对深层表示做“结构性 dropout”，提升泛化。

### 3.2 带局部感知的 MLP：MLP2d

对应模块：`blocks.py` 中 `TFWindowBlock` 的 `self.mlp = MLP2d(...)`。

- 典型结构：`Linear → GELU → (可选 DWConv 3×3) → GELU → Linear`，内部带 `drop`。
- 当配置中 `mlp_use_dwconv=true` 时，DWConv 提供局部空间归纳偏置，使 FFN 既有全局通道建模，又兼顾局部结构。
- MLP 内部的 `drop` 相当于对通道维做随机丢弃，进一步正则化。

### 3.3 频带门控与阶段级调制（类归一化）

**BandSelection**

- 位于 `DBAxialFormerV2` 的 `self.band_selection`：
  - 对 `[B, C, F, T]` 沿时间维平均池化，得到 `[B, C, F]`
  - 用 1D depthwise + pointwise 卷积 + Sigmoid 得到频带权重 score
  - 输出 `x * score` 或带残差比例的加权（由 `band_selection_residual_scale` 控制）
- 本质是**频率轴方向的 SE-style 注意力**，在一定程度上抑制“总是高能量但无用”的噪声频段。

**StageFiLM**

- 在 `blocks.py` 中为每个 stage 提供 `StageFiLM`：
  - 全局平均池化：`g = GAP(x) → [B, C]`
  - 两层 MLP：`C → C//4 → 2C`
  - 拆分成 `scale, bias`，通过 `tanh` + broadcasting 施加到特征图：
    - `output = x * (1 + tanh(scale)) + bias`
- 功能上类似“条件化 BatchNorm / LayerNorm”，但统计完全由当前样本特征决定，而不是 batch 统计。

这些模块不是传统意义上的 L2/Dropout，但都在**抑制无效模式、对有用模式做重标定**，对泛化有帮助。

### 3.4 池化与分类头：GeM、MultiScalePool、Dropout

对应实现：`model.py` 中的 `GeM`、`MultiScalePool` 和分类头。

- 池化部分：
  - `GeM`：广义均值池化，\(p\) 为可学习参数，在平均池化与最大池化之间自适应。
  - `MultiScalePool`：对 4 个 stage 的 pooled 特征线性映射到统一维度后求和，再接 `LayerNorm`。
- 分类头：
  - `self.head_drop = nn.Dropout(head_dropout)`：dropout 比例由 `head_dropout` 超参控制。
  - `self.head = nn.Linear(dims[-1], num_classes)`。

**作用**：

- `GeM` 比 GAP 更灵活，相当于给 pooling 行为加了一个可学习的“正则超参”。
- 多尺度融合避免只依赖最后一层的高语义特征，使模型不至于只靠“最深层记忆化”。
- 分类头前的 Dropout 是最直接的输出层正则化。

---

## 四、训练与优化层正则化

### 4.1 权重衰减：AdamW(weight_decay)

对应实现：`train.py` 中优化器构造。

- `optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)`
- 超参 `weight_decay` 来自 `train_config` 或命令行 `--weight_decay`。
- 当 `--low_snr_preset` 为真时：
  - 自动提高下界：`args.weight_decay = max(args.weight_decay, 5e-4)`

**作用**：L2 正则，使权重不会无限增大，从而降低模型复杂度。

### 4.2 标签平滑：label_smoothing

对应实现：`train.py` 中损失函数构造。

- `criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)`
- 默认 `label_smoothing` 来自配置（通常 0.1 左右），在 `low_snr_preset` 下会被提升到至少 0.15。

**作用**：

- 把 one-hot 标签变成“软”标签，降低模型对单一类别的过度自信，对噪声标签和难样本更鲁棒。
- 与 Mixup/CutMix 叠加，相当于在标签层做了较强的正则化。

### 4.3 EMA 权重：ModelEMA

对应实现：`train.py` 中的 `ModelEMA`。

- 当 `--use_ema` 为真时：
  - `ema = ModelEMA(model, decay=args.ema_decay)`
  - 每个训练 step 之后 `ema.update(model)`
  - 验证与保存 best 模型时使用 `ema.ema` 的权重。
- `ModelEMA` 内部：
  - 每次更新：`v = decay * v + (1-decay) * new_param`

**作用**：

- 相当于一种“权重级别的平均模型（Polyak averaging）”，能显著降低模型在训练后期的震荡，对泛化有帮助。
- 从泛化角度看，也可以视作一种平滑型正则化。

### 4.4 早停与学习率调度

**Early Stopping**

- 通过 `early_stopping_patience` 控制，如果验证集准确率在 N 个 epoch 内不再提升，则提前终止训练。
- 在噪声数据集或模型容量偏大时，可以防止尾段小幅过拟合。

**学习率调度：线性 warmup + 余弦退火**

- 使用 `SequentialLR(LinearLR → CosineAnnealingLR)`：
  - warmup 防止一开始过大学习率导致不稳定；
  - 余弦退火在后期自动减小学习率，间接抑制过拟合。

尽管严格意义上 LR 策略不是“正则项”，但它直接影响模型多大程度上“记住训练集的细节”。

---

## 五、从一次训练的时间顺序看正则化“过程”

综合上述内容，一次训练 iteration 内，正则化相关的流程可以概括为：

1. **数据载入**：从 `.npy` 读入 STFT `[C,F,T]`。
2. **时频图数据增强**（可选）：
   - 若 `use_specaug=true`：对样本应用 `TimeFreqSpecAugment`，随机 mask 部分频带/时间段。
3. **batch 级增强**（可选）：
   - 若 `use_mixup=true`：在 `train_one_epoch` 中对 batch 做 Mixup / CutMix，得到混合输入与混合标签（再配合 label smoothing）。
4. **模型前向（结构层正则化隐含其中）**：
   - `DirectionalStem` + `BandSelection` 抑制无用频带；
   - 经过多 stage 的 `TFWindowBlock`，内部使用 `LayerNorm2d`、`DropPath`、`MLP2d(drop)`、轴向注意力等；
   - `StageFiLM` 在 stage 级做通道重标定；
   - 输出经过 `GeM` / `MultiScalePool` 聚合，再通过 `Dropout(head_dropout)` 与最终线性分类头。
5. **损失与优化**：
   - 使用带 `label_smoothing` 的交叉熵；
   - 优化器 `AdamW(weight_decay=…)` 施加 L2 权重衰减；
   - EMA（如开启）对权重做指数滑动平均。
6. **周期级控制**：
   - 每个 epoch 后根据验证集指标做 early stopping 判定；
   - 按 `warmup + cosine` 策略更新学习率。

---

## 六、小结

- 整体上，TFAxFormer / DBAxialFormerV2 采用了**多层次的正则化组合**：数据增强（SpecAugment + Mixup/CutMix）、结构级正则（LayerNorm2d、DropPath、MLP2d drop、BandSelection、StageFiLM、GeM/MultiScalePool）、以及优化层的 L2、标签平滑、EMA、早停和学习率策略。
- 这些手段针对 STFT 时频图和轴承故障诊断的特点进行了**定制化设计**，目标是在有限数据和噪声环境下提高泛化能力，同时兼顾训练稳定性和收敛速度。


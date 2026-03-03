# CSwin-TF: Directional Band Axial Transformer for Bearing Fault Diagnosis

基于 STFT 时频分析和方向性频带轴向 Transformer 的轴承故障诊断系统。

## 项目特点

- **方向性频带处理**：针对 STFT 时频图的频率和时间轴分别建模
- **轴向注意力机制**：高效的频率轴和时间轴注意力
- **噪声鲁棒性**：支持多种 SNR 级别的训练和评估
- **模块化设计**：灵活的模型配置和实验管理

## 项目结构

```
├── data/                    # 数据集目录
│   ├── meta/               # 元数据和标签映射
│   ├── splits/             # 训练/验证/测试划分
│   ├── processed/          # STFT 处理后的数据
│   └── raw/                # 原始振动信号数据
├── model/                   # 模型实现
│   └── db_axialformer_v2/  # 方向性频带轴向 Transformer
├── configs/                 # 训练配置文件
│   └── db_axialformer_v2/  # 模型配置
├── experiments/             # 实验脚本
├── STFT/                    # STFT 数据预处理
├── docs/                    # 文档
├── train.py                 # 训练入口
├── eval_checkpoint.py       # 模型评估
└── utils.py                 # 工具函数

```

## 快速开始

### 1. 数据准备

配置数据集路径 `configs/datasets.json`：

```json
{
  "datasets": {
    "PU": {
      "mat_root": "data/raw/PU"
    }
  }
}
```

构建数据索引：

```bash
python STFT/build_dataset.py --config configs/datasets.json --out_csv data/meta/index.csv
```

划分数据集：

```bash
python STFT/make_splits.py --index_csv data/meta/index.csv --out_dir data/splits
```

生成 STFT 特征：

```bash
python STFT/build_stft.py --splits_dir data/splits --out_root data/processed/stft_npy_noise_m4_ri_2ch
```

### 2. 训练模型

使用配置文件训练：

```bash
python train.py --config configs/db_axialformer_v2/b6_a3_p0p1_boost.json
```

### 3. 评估模型

```bash
python eval_checkpoint.py --checkpoint results/run/model_name/best.pt --config configs/db_axialformer_v2/b6_a3_p0p1_boost.json
```

## 实验

### 消融实验

运行 Stem 模块消融实验：

```bash
python experiments/db_axialformer_v2/run_stem6_policy.py
```

### SNR 泛化性测试

```bash
python experiments/db_axialformer_v2/run_generalization_snr.py
```

## 模型架构

详见 [TFAxFormer_模型架构说明.md](docs/TFAxFormer_模型架构说明.md)

## 依赖环境

```bash
pip install -r requirements.txt
```

主要依赖：
- PyTorch
- NumPy
- SciPy
- scikit-learn

## 引用

如果这个项目对你有帮助，欢迎 star 和引用。

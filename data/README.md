# 数据集目录结构

本目录包含项目所需的数据集文件。实际数据文件（.npy, .wav 等）不包含在 Git 仓库中。

## 目录结构

```
data/
├── meta/              # 元数据文件
│   ├── index.csv      # 数据索引
│   └── label_map.json # 标签映射
├── splits/            # 数据集划分
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── processed/         # 处理后的 STFT 数据
│   └── stft_npy_*/    # 不同噪声级别的处理数据
└── raw/               # 原始音频数据
```

## 数据准备

请将数据文件放置在相应目录中，确保与 manifest 文件中的路径一致。

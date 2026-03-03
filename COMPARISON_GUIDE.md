# 三模型对比实验说明

## 快速开始

### 一键启动（推荐）
```bash
./start_comparison.sh
```

### 手动启动
```bash
python run_three_model_comparison.py
```

## 实验配置

### 对比模型
1. **DB-AxialFormer** - 你的模型（方向性频带 + 轴向注意力）
2. **Swin-Transformer** - 窗口注意力
3. **CSwin-Transformer** - 交叉窗口注意力

### SNR 级别
- -4dB, -2dB, 0dB, +2dB, +4dB

### 总实验数
- 15 个（3 模型 × 5 SNR）

## 特点

✓ **完全自动化** - 无需任何确认，自动运行所有实验
✓ **自动保存** - 所有结果自动保存到 `results/run/`
✓ **配置管理** - 配置文件保存到 `configs/three_model_comparison/`
✓ **日志记录** - 训练日志保存到 `three_model_comparison.log`

## 监控进度

### 查看日志
```bash
tail -f three_model_comparison.log
```

### 查看结果目录
```bash
ls -lh results/run/
```

### 检查运行状态
```bash
ps aux | grep train.py
```

## 生成对比图

实验完成后，运行：
```bash
python experiments/plot_three_model_comparison.py
```

生成的文件：
- `results/analysis/three_model_comparison.png` - 柱状对比图
- `results/analysis/three_model_summary.txt` - 详细汇总表

## 备份结果

### 创建备份
```bash
python experiments/backup_experiments.py backup
```

### 查看备份
```bash
python experiments/backup_experiments.py list
```

### 恢复备份
```bash
python experiments/backup_experiments.py restore --backup_path backups/xxx.tar.gz
```

## 文件结构

```
├── run_three_model_comparison.py    # 主实验脚本
├── start_comparison.sh              # 一键启动脚本
├── experiments/
│   ├── plot_three_model_comparison.py  # 可视化脚本
│   └── backup_experiments.py           # 备份工具
├── configs/
│   └── three_model_comparison/      # 实验配置
├── results/
│   ├── run/                         # 实验结果
│   └── analysis/                    # 分析图表
└── backups/                         # 备份文件
```

## 注意事项

1. 确保数据集已准备好：
   - `data/processed/stft_npy_noise_m4_ri_2ch/`
   - `data/processed/stft_npy_noise_m2_ri_2ch/`
   - `data/processed/stft_npy_noise_0_ri_2ch/`
   - `data/processed/stft_npy_noise_p2_ri_2ch/`
   - `data/processed/stft_npy_noise_p4_ri_2ch/`

2. 每个实验约需 2-3 小时（120 epochs）

3. 建议定期备份结果，防止意外丢失

4. GPU 时间有限时，可以修改 `COMMON_CONFIG` 中的 `epochs` 参数

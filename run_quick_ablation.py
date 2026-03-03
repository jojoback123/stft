#!/usr/bin/env python3
"""
2小时快速架构消融实验
只运行最关键的4个对比实验
"""
import subprocess
import sys

# 最关键的4个实验（预计每个30-40分钟）
CRITICAL_EXPERIMENTS = [
    "arch_stem_directional",    # 完整版（基线）
    "arch_stem_standard",        # 标准Stem对照
    "arch_attn_axial_only",      # 纯Axial注意力
    "arch_attn_cswin_only",      # 纯CSwin注意力
]

print("""
╔════════════════════════════════════════════════════════════════╗
║          2小时快速架构消融实验                                  ║
╚════════════════════════════════════════════════════════════════╝

将运行以下4个关键实验（每个约30-40分钟）:

1. Directional Band Stem (完整版) - 你的最佳模型
2. Standard Stem - 标准对照组
3. 纯 Axial Attention - 测试轴向注意力
4. 纯 CSwin Transformer - 测试CSwin注意力

所有实验结果会自动保存到 results/run/
配置文件保存到 configs/ablation_architecture/

按 Ctrl+C 可随时停止
""")

input("按 Enter 开始实验...")

# 运行实验
cmd = [
    sys.executable,
    "experiments/db_axialformer_v2/run_architecture_ablation.py",
    "--experiments"
] + CRITICAL_EXPERIMENTS + [
    "--skip_existing"
]

print(f"\n执行命令: {' '.join(cmd)}\n")
subprocess.run(cmd)

print("""
╔════════════════════════════════════════════════════════════════╗
║          实验完成！                                             ║
╚════════════════════════════════════════════════════════════════╝

查看结果:
  python experiments/db_axialformer_v2/plot_architecture_comparison.py

备份结果:
  python experiments/backup_experiments.py backup

恢复结果:
  python experiments/backup_experiments.py restore --backup_path backups/xxx.tar.gz
""")

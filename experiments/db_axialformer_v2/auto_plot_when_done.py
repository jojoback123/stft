#!/usr/bin/env python3
"""
自动监控实验并在完成后生成图表
"""
import time
import subprocess
import sys
from pathlib import Path
import json


def check_all_experiments_done():
    """检查所有实验是否完成"""
    results_dir = Path("results/run")

    exp_names = [
        "db_axialformer_snr_m4", "db_axialformer_snr_m2", "db_axialformer_snr_0",
        "db_axialformer_snr_p2", "db_axialformer_snr_p4",
        "swin_transformer_snr_m4", "swin_transformer_snr_m2", "swin_transformer_snr_0",
        "swin_transformer_snr_p2", "swin_transformer_snr_p4"
    ]

    completed = 0
    for exp_name in exp_names:
        exp_dir = results_dir / exp_name
        if exp_dir.exists() and (exp_dir / "summary.json").exists():
            completed += 1

    return completed, len(exp_names)


def main():
    print("开始监控消融实验...")
    print("当所有实验完成后，将自动生成对比图表\n")

    last_completed = 0

    while True:
        completed, total = check_all_experiments_done()

        if completed != last_completed:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 进度: {completed}/{total} 实验完成")
            last_completed = completed

        if completed == total:
            print("\n" + "="*80)
            print("✓ 所有实验已完成！正在生成对比图表...")
            print("="*80 + "\n")

            # 生成图表
            subprocess.run([sys.executable, "experiments/db_axialformer_v2/plot_snr_comparison.py", "--detailed"])

            print("\n" + "="*80)
            print("✓ 消融实验全部完成！")
            print("="*80 + "\n")
            break

        time.sleep(60)  # 每分钟检查一次


if __name__ == "__main__":
    main()

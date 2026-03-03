#!/usr/bin/env python3
"""
消融实验：对比 DB-AxialFormer 和 Swin Transformer 在不同 SNR 级别下的性能
"""
import argparse
import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime


# SNR 级别配置
SNR_LEVELS = ["m4", "m2", "0", "p2", "p4"]  # -4dB, -2dB, 0dB, 2dB, 4dB

# 模型配置
MODELS = {
    "db_axialformer": {
        "base_config": "configs/db_axialformer_v2/snr_m4_c1.json",
        "model_type": "db_axialformer",
        "name": "DB-AxialFormer"
    },
    "swin_transformer": {
        "base_config": "configs/db_axialformer_v2/b6_ablation70_a0_cswin_tf_only.json",
        "model_type": "db_axialformer",
        "name": "Swin-Transformer"
    }
}


def create_snr_config(base_config_path, snr_level, model_key, output_dir):
    """为指定 SNR 级别创建配置文件"""
    with open(base_config_path, 'r') as f:
        config = json.load(f)

    # 更新数据路径
    config["data_root"] = f"data/processed/stft_npy_noise_{snr_level}_ri_2ch"

    # 更新运行名称
    config["run_name"] = f"{model_key}_snr_{snr_level}"

    # 保存配置
    output_path = output_dir / f"{model_key}_snr_{snr_level}.json"
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)

    return output_path


def run_experiment(config_path, dry_run=False):
    """运行单个实验"""
    cmd = [sys.executable, "train.py", "--train_config", str(config_path)]
    print(f"\n{'='*80}")
    print(f"[Run] {' '.join(cmd)}")
    print(f"{'='*80}\n")

    if dry_run:
        return True

    proc = subprocess.run(cmd)
    return proc.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="消融实验：对比不同模型在多个 SNR 级别下的性能")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()),
                        default=list(MODELS.keys()),
                        help="要测试的模型")
    parser.add_argument("--snr_levels", nargs="+", choices=SNR_LEVELS,
                        default=SNR_LEVELS,
                        help="要测试的 SNR 级别")
    parser.add_argument("--config_output_dir", type=str,
                        default="configs/ablation_snr",
                        help="生成配置文件的输出目录")
    parser.add_argument("--dry_run", action="store_true",
                        help="仅生成配置和打印命令，不实际运行")
    parser.add_argument("--skip_existing", action="store_true",
                        help="跳过已存在结果的实验")
    args = parser.parse_args()

    # 创建输出目录
    config_output_dir = Path(args.config_output_dir)
    config_output_dir.mkdir(parents=True, exist_ok=True)

    # 记录实验开始时间
    start_time = datetime.now()
    print(f"\n实验开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"测试模型: {', '.join([MODELS[m]['name'] for m in args.models])}")
    print(f"SNR 级别: {', '.join(args.snr_levels)} dB")
    print(f"总实验数: {len(args.models) * len(args.snr_levels)}\n")

    # 运行实验
    results = []
    failed = []

    for model_key in args.models:
        model_info = MODELS[model_key]
        print(f"\n{'#'*80}")
        print(f"# 模型: {model_info['name']}")
        print(f"{'#'*80}\n")

        for snr_level in args.snr_levels:
            exp_name = f"{model_key}_snr_{snr_level}"

            # 检查是否已存在结果
            if args.skip_existing:
                result_dir = Path("results/run") / exp_name
                if result_dir.exists() and (result_dir / "best.pt").exists():
                    print(f"[Skip] {exp_name} - 结果已存在")
                    continue

            # 创建配置文件
            config_path = create_snr_config(
                model_info["base_config"],
                snr_level,
                model_key,
                config_output_dir
            )

            print(f"\n配置文件已生成: {config_path}")

            # 运行实验
            success = run_experiment(config_path, args.dry_run)

            if success:
                results.append(exp_name)
                print(f"✓ {exp_name} 完成")
            else:
                failed.append(exp_name)
                print(f"✗ {exp_name} 失败")

    # 打印总结
    end_time = datetime.now()
    duration = end_time - start_time

    print(f"\n{'='*80}")
    print("实验总结")
    print(f"{'='*80}")
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {duration}")
    print(f"成功: {len(results)}/{len(results) + len(failed)}")

    if failed:
        print(f"\n失败的实验:")
        for exp in failed:
            print(f"  - {exp}")

    print(f"\n配置文件保存在: {config_output_dir}")
    print(f"结果保存在: results/run/")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

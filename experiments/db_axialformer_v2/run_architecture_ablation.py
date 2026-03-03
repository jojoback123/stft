#!/usr/bin/env python3
"""
模型架构消融实验 - 快速版本（适合有限GPU时间）
重点测试关键架构组件的影响
"""
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime


# 基础配置模板
BASE_CONFIG = {
    "data_root": "data/processed/stft_npy_noise_m4_ri_2ch",
    "epochs": 30,  # 快速实验，30轮足够看出趋势
    "batch_size": 32,
    "lr": 0.0002,
    "weight_decay": 0.001,
    "num_workers": 4,
    "val_ratio": 0.2,
    "seed": 42,
    "num_classes": 6,
    "in_channels": 2,
    "save_dir": "results/run",
    "use_manifest": True,
    "label_smoothing": 0.1,
    "scheduler": "cosine",
    "warmup_epochs": 5,
    "eta_min": 1e-6,
    "early_stopping_patience": 0
}


# 架构消融实验配置
ARCHITECTURE_ABLATIONS = {
    # 1. Stem 模块消融
    "arch_stem_directional": {
        "name": "Directional Band Stem (完整版)",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
        }
    },
    "arch_stem_standard": {
        "name": "Standard Stem (对照组)",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "standard",  # 标准stem
            "use_band_selection": False,
            "use_stem_antialias": False,
        }
    },
    "arch_stem_no_antialias": {
        "name": "Directional Stem 无抗锯齿",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": False,
        }
    },
    "arch_stem_no_band": {
        "name": "Directional Stem 无频带选择",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": False,
            "use_stem_antialias": True,
        }
    },

    # 2. 注意力机制消融
    "arch_attn_axial_only": {
        "name": "纯 Axial Attention",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "axial_cswin_tf_attn_stages": "",  # 不使用CSwin
            "axial_freq_axial_stages": "2,3",  # 使用频率轴向注意力
            "axial_time_axial_stages": "3",    # 使用时间轴向注意力
        }
    },
    "arch_attn_cswin_only": {
        "name": "纯 CSwin Transformer",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "axial_cswin_tf_attn_stages": "0,1,2,3",  # 全部使用CSwin
            "axial_freq_axial_stages": "",
            "axial_time_axial_stages": "",
        }
    },
    "arch_attn_hybrid": {
        "name": "混合注意力（推荐）",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "axial_cswin_tf_attn_stages": "0,1",  # 前两层CSwin
            "axial_freq_axial_stages": "2,3",      # 后两层频率轴向
            "axial_time_axial_stages": "3",        # 最后一层时间轴向
        }
    },

    # 3. Stem Channels 消融
    "arch_stem_ch64": {
        "name": "Stem Channels = 64",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 64,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
        }
    },
    "arch_stem_ch96": {
        "name": "Stem Channels = 96",
        "config": {
            "model_type": "db_axialformer",
            "stem_channels": 96,
            "axial_stem_type": "directional",
            "use_band_selection": True,
            "use_stem_antialias": True,
        }
    },
}


# 通用模型配置
COMMON_MODEL_CONFIG = {
    "dims": "80,160,320,640",
    "depths": "2,2,6,2",
    "axial_heads": "2,4,8,16",
    "axial_mlp_ratio": 4.0,
    "axial_drop_path_rate": 0.1,
    "axial_qkv_bias": True,
    "axial_attn_drop": 0.0,
    "axial_proj_drop": 0.0,
    "axial_stage_strides": "2,1;2,2;1,1",
    "mlp_use_dwconv": True,
    "mlp_dw_kernel_size": 3,
    "mlp_dwconv_stages": "0,1,2,3",
}


def create_ablation_config(exp_key, exp_info, output_dir):
    """创建消融实验配置"""
    config = BASE_CONFIG.copy()
    config.update(COMMON_MODEL_CONFIG)
    config.update(exp_info["config"])
    config["run_name"] = f"arch_ablation_{exp_key}"

    output_path = output_dir / f"{exp_key}.json"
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
    import argparse
    parser = argparse.ArgumentParser(description="模型架构消融实验")
    parser.add_argument("--experiments", nargs="+",
                       choices=list(ARCHITECTURE_ABLATIONS.keys()) + ["all"],
                       default=["all"],
                       help="要运行的实验")
    parser.add_argument("--config_output_dir", type=str,
                       default="configs/ablation_architecture",
                       help="配置文件输出目录")
    parser.add_argument("--dry_run", action="store_true",
                       help="仅生成配置，不运行")
    parser.add_argument("--skip_existing", action="store_true",
                       help="跳过已完成的实验")
    args = parser.parse_args()

    # 创建输出目录
    config_output_dir = Path(args.config_output_dir)
    config_output_dir.mkdir(parents=True, exist_ok=True)

    # 确定要运行的实验
    if "all" in args.experiments:
        experiments_to_run = list(ARCHITECTURE_ABLATIONS.keys())
    else:
        experiments_to_run = args.experiments

    start_time = datetime.now()
    print(f"\n{'='*80}")
    print(f"模型架构消融实验")
    print(f"{'='*80}")
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"实验数量: {len(experiments_to_run)}")
    print(f"每个实验: 30 epochs (快速版)")
    print(f"{'='*80}\n")

    # 打印实验列表
    print("实验列表:")
    for i, exp_key in enumerate(experiments_to_run, 1):
        exp_info = ARCHITECTURE_ABLATIONS[exp_key]
        print(f"  {i}. {exp_key}: {exp_info['name']}")
    print()

    # 运行实验
    results = []
    failed = []

    for exp_key in experiments_to_run:
        exp_info = ARCHITECTURE_ABLATIONS[exp_key]

        print(f"\n{'#'*80}")
        print(f"# 实验: {exp_info['name']}")
        print(f"# Key: {exp_key}")
        print(f"{'#'*80}\n")

        # 检查是否已存在
        if args.skip_existing:
            result_dir = Path("results/run") / f"arch_ablation_{exp_key}"
            if result_dir.exists() and (result_dir / "best.pt").exists():
                print(f"[Skip] {exp_key} - 结果已存在")
                continue

        # 创建配置
        config_path = create_ablation_config(exp_key, exp_info, config_output_dir)
        print(f"配置文件: {config_path}")

        # 运行实验
        success = run_experiment(config_path, args.dry_run)

        if success:
            results.append(exp_key)
            print(f"✓ {exp_key} 完成")
        else:
            failed.append(exp_key)
            print(f"✗ {exp_key} 失败")

    # 总结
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

    print(f"\n配置文件: {config_output_dir}")
    print(f"结果目录: results/run/")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

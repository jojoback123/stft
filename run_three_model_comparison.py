#!/usr/bin/env python3
"""
完全自动化的三模型对比实验
DB-AxialFormer vs Swin-Transformer vs CSwin-Transformer
在 5 个 SNR 级别下对比
"""
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime


# SNR 级别
SNR_LEVELS = ["m4", "m2", "0", "p2", "p4"]  # -4dB, -2dB, 0dB, 2dB, 4dB

# 三个模型的基础配置
MODELS = {
    "db_axialformer": {
        "name": "DB-AxialFormer",
        "config": {
            "model_type": "db_axialformer",
            "model_name": "db_axialformer",
            "axial_version": "v2",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "dims": "80,160,320,640",
            "depths": "2,2,6,2",
            "axial_heads": "2,4,8,16",
            "axial_mlp_ratio": 4.0,
            "axial_drop_path_rate": 0.1,
            "axial_qkv_bias": True,
            "axial_attn_drop": 0.0,
            "axial_proj_drop": 0.0,
            "axial_cswin_tf_attn_stages": "",
            "axial_freq_axial_stages": "2,3",
            "axial_time_axial_stages": "3",
            "axial_stage_strides": "2,1;2,2;1,1",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "mlp_use_dwconv": True,
            "mlp_dw_kernel_size": 3,
            "mlp_dwconv_stages": "0,1,2,3",
        }
    },
    "swin_transformer": {
        "name": "Swin-Transformer",
        "config": {
            "model_type": "db_axialformer",
            "model_name": "swin_transformer",
            "axial_version": "v2",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "dims": "80,160,320,640",
            "depths": "2,2,6,2",
            "axial_heads": "2,4,8,16",
            "axial_mlp_ratio": 4.0,
            "axial_drop_path_rate": 0.1,
            "axial_qkv_bias": True,
            "axial_attn_drop": 0.0,
            "axial_proj_drop": 0.0,
            "axial_cswin_attn_stages": "0,1,2,3",  # 使用Swin窗口注意力
            "axial_window_sizes": "8,8;8,8;8,4;8,4",
            "axial_time_shift_only": True,
            "axial_cswin_tf_attn_stages": "",
            "axial_freq_axial_stages": "",
            "axial_time_axial_stages": "",
            "axial_stage_strides": "2,1;2,2;1,1",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "mlp_use_dwconv": True,
            "mlp_dw_kernel_size": 3,
            "mlp_dwconv_stages": "0,1,2,3",
        }
    },
    "cswin_transformer": {
        "name": "CSwin-Transformer",
        "config": {
            "model_type": "db_axialformer",
            "model_name": "cswin_transformer",
            "axial_version": "v2",
            "stem_channels": 80,
            "axial_stem_type": "directional",
            "dims": "80,160,320,640",
            "depths": "2,2,6,2",
            "axial_heads": "2,4,8,16",
            "axial_mlp_ratio": 4.0,
            "axial_drop_path_rate": 0.1,
            "axial_qkv_bias": True,
            "axial_attn_drop": 0.0,
            "axial_proj_drop": 0.0,
            "axial_cswin_tf_attn_stages": "0,1,2,3",  # 使用CSwin TF注意力
            "axial_cswin_tf_freq_window_sizes": "64,8;64,8;64,4;64,4",
            "axial_cswin_tf_time_window_sizes": "16,33;16,33;8,17;8,17",
            "axial_cswin_tf_freq_head_ratio": 0.75,
            "axial_cswin_tf_freq_gate_init": 1.0,
            "axial_cswin_tf_time_gate_init": 0.33,
            "axial_freq_axial_stages": "",
            "axial_time_axial_stages": "",
            "axial_stage_strides": "2,1;2,2;1,1",
            "use_band_selection": True,
            "use_stem_antialias": True,
            "mlp_use_dwconv": True,
            "mlp_dw_kernel_size": 3,
            "mlp_dwconv_stages": "0,1,2,3",
        }
    }
}

# 通用训练配置
COMMON_CONFIG = {
    "epochs": 120,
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
    "label_smoothing": 0.15,
    "scheduler": "cosine",
    "warmup_epochs": 10,
    "eta_min": 1e-6,
    "early_stopping_patience": 20,
    "use_specaug": True,
    "specaug_p": 0.5,
    "specaug_freq_mask_param": 10,
    "specaug_time_mask_param": 3,
    "specaug_num_freq_masks": 1,
    "specaug_num_time_masks": 1,
}


def create_config(model_key, snr_level, output_dir):
    """创建配置文件"""
    config = COMMON_CONFIG.copy()
    config.update(MODELS[model_key]["config"])
    config["data_root"] = f"data/processed/stft_npy_noise_{snr_level}_ri_2ch"
    config["run_name"] = f"{model_key}_snr_{snr_level}"

    output_path = output_dir / f"{model_key}_snr_{snr_level}.json"
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)

    return output_path


def run_experiment(config_path):
    """运行单个实验"""
    cmd = [sys.executable, "train.py", "--train_config", str(config_path)]
    print(f"\n{'='*80}")
    print(f"[Run] {' '.join(cmd)}")
    print(f"{'='*80}\n")

    proc = subprocess.run(cmd)
    return proc.returncode == 0


def main():
    # 创建配置目录
    config_dir = Path("configs/three_model_comparison")
    config_dir.mkdir(parents=True, exist_ok=True)

    start_time = datetime.now()

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║          三模型自动对比实验                                     ║
╚════════════════════════════════════════════════════════════════╝

模型:
  1. DB-AxialFormer (方向性频带 + 轴向注意力)
  2. Swin-Transformer (窗口注意力)
  3. CSwin-Transformer (交叉窗口注意力)

SNR 级别: -4dB, -2dB, 0dB, +2dB, +4dB
总实验数: 15 个 (3 模型 × 5 SNR)

开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}

所有实验将自动运行，无需确认！
结果自动保存到: results/run/
配置保存到: {config_dir}

{'='*80}
""")

    # 生成所有配置
    print("正在生成配置文件...")
    all_configs = []
    for model_key in MODELS.keys():
        for snr_level in SNR_LEVELS:
            config_path = create_config(model_key, snr_level, config_dir)
            all_configs.append((model_key, snr_level, config_path))
            print(f"  ✓ {config_path.name}")

    print(f"\n✓ 已生成 {len(all_configs)} 个配置文件\n")

    # 运行所有实验
    results = []
    failed = []

    for i, (model_key, snr_level, config_path) in enumerate(all_configs, 1):
        model_name = MODELS[model_key]["name"]

        print(f"\n{'#'*80}")
        print(f"# 实验 {i}/{len(all_configs)}")
        print(f"# 模型: {model_name}")
        print(f"# SNR: {snr_level} dB")
        print(f"{'#'*80}\n")

        success = run_experiment(config_path)

        if success:
            results.append(f"{model_key}_snr_{snr_level}")
            print(f"✓ {model_key}_snr_{snr_level} 完成")
        else:
            failed.append(f"{model_key}_snr_{snr_level}")
            print(f"✗ {model_key}_snr_{snr_level} 失败")

    # 总结
    end_time = datetime.now()
    duration = end_time - start_time

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║          实验总结                                               ║
╚════════════════════════════════════════════════════════════════╝

开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}
结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}
总耗时: {duration}

成功: {len(results)}/{len(all_configs)}
失败: {len(failed)}/{len(all_configs)}
""")

    if failed:
        print("失败的实验:")
        for exp in failed:
            print(f"  - {exp}")

    print(f"""
结果保存在: results/run/
配置保存在: {config_dir}

生成对比图:
  python experiments/plot_three_model_comparison.py

{'='*80}
""")


if __name__ == "__main__":
    main()

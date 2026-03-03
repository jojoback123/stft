#!/usr/bin/env python3
"""
监控消融实验进度
"""
import json
from pathlib import Path
from datetime import datetime


def check_experiment_status():
    """检查所有实验的状态"""
    results_dir = Path("results/run")

    experiments = [
        # DB-AxialFormer
        ("db_axialformer_snr_m4", "DB-AxialFormer", "-4dB"),
        ("db_axialformer_snr_m2", "DB-AxialFormer", "-2dB"),
        ("db_axialformer_snr_0", "DB-AxialFormer", "0dB"),
        ("db_axialformer_snr_p2", "DB-AxialFormer", "+2dB"),
        ("db_axialformer_snr_p4", "DB-AxialFormer", "+4dB"),
        # Swin-Transformer
        ("swin_transformer_snr_m4", "Swin-Transformer", "-4dB"),
        ("swin_transformer_snr_m2", "Swin-Transformer", "-2dB"),
        ("swin_transformer_snr_0", "Swin-Transformer", "0dB"),
        ("swin_transformer_snr_p2", "Swin-Transformer", "+2dB"),
        ("swin_transformer_snr_p4", "Swin-Transformer", "+4dB"),
    ]

    print(f"\n{'='*100}")
    print(f"消融实验进度监控 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*100}\n")

    print(f"{'模型':<20} {'SNR':<8} {'状态':<12} {'最佳准确率':<12} {'当前轮次':<10}")
    print(f"{'-'*100}")

    completed = 0
    running = 0
    pending = 0

    for exp_name, model_name, snr in experiments:
        exp_dir = results_dir / exp_name

        if not exp_dir.exists():
            status = "⏳ 等待中"
            best_acc = "-"
            epoch = "-"
            pending += 1
        else:
            best_pt = exp_dir / "best.pt"
            summary_json = exp_dir / "summary.json"
            history_csv = exp_dir / "history.csv"

            if best_pt.exists() and summary_json.exists():
                # 实验完成
                with open(summary_json, 'r') as f:
                    summary = json.load(f)
                best_acc = f"{summary.get('best_val_acc', 0)*100:.2f}%"
                epoch = f"{summary.get('best_epoch', 0)}/{summary.get('total_epochs', 0)}"
                status = "✓ 完成"
                completed += 1
            elif history_csv.exists():
                # 正在运行
                with open(history_csv, 'r') as f:
                    lines = f.readlines()
                if len(lines) > 1:
                    last_line = lines[-1].strip().split(',')
                    epoch = last_line[0]
                    best_acc = f"{float(last_line[3])*100:.2f}%" if len(last_line) > 3 else "-"
                    status = "🔄 运行中"
                else:
                    status = "🔄 启动中"
                    best_acc = "-"
                    epoch = "0"
                running += 1
            else:
                status = "⏳ 准备中"
                best_acc = "-"
                epoch = "-"
                pending += 1

        print(f"{model_name:<20} {snr:<8} {status:<12} {best_acc:<12} {epoch:<10}")

    print(f"{'-'*100}")
    print(f"\n总计: {len(experiments)} 个实验")
    print(f"  ✓ 完成: {completed}")
    print(f"  🔄 运行中: {running}")
    print(f"  ⏳ 等待中: {pending}")
    print(f"\n{'='*100}\n")


if __name__ == "__main__":
    check_experiment_status()

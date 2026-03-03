#!/usr/bin/env python3
"""
生成消融实验对比图表
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse


def load_results():
    """加载所有实验结果"""
    results_dir = Path("results/run")

    experiments = {
        "DB-AxialFormer": {
            "snr_levels": ["-4dB", "-2dB", "0dB", "+2dB", "+4dB"],
            "exp_names": ["db_axialformer_snr_m4", "db_axialformer_snr_m2",
                         "db_axialformer_snr_0", "db_axialformer_snr_p2",
                         "db_axialformer_snr_p4"],
            "accuracies": [],
            "params": None
        },
        "Swin-Transformer": {
            "snr_levels": ["-4dB", "-2dB", "0dB", "+2dB", "+4dB"],
            "exp_names": ["swin_transformer_snr_m4", "swin_transformer_snr_m2",
                         "swin_transformer_snr_0", "swin_transformer_snr_p2",
                         "swin_transformer_snr_p4"],
            "accuracies": [],
            "params": None
        }
    }

    # 加载每个实验的结果
    for model_name, model_data in experiments.items():
        for exp_name in model_data["exp_names"]:
            exp_dir = results_dir / exp_name
            summary_file = exp_dir / "summary.json"

            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
                    acc = summary.get('best_val_acc', 0) * 100
                    model_data["accuracies"].append(acc)

                    # 记录参数量
                    if model_data["params"] is None:
                        model_data["params"] = summary.get('total_params', 0)
            else:
                model_data["accuracies"].append(0)

    return experiments


def plot_comparison(results, output_path="results/analysis/snr_comparison.png"):
    """绘制对比柱状图"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建输出目录
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 准备数据
    snr_levels = results["DB-AxialFormer"]["snr_levels"]
    db_axial_acc = results["DB-AxialFormer"]["accuracies"]
    swin_acc = results["Swin-Transformer"]["accuracies"]

    # 检查是否有有效数据
    if not any(db_axial_acc) and not any(swin_acc):
        print("警告: 没有找到完成的实验结果")
        return False

    # 设置图表
    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(snr_levels))
    width = 0.35

    # 绘制柱状图
    bars1 = ax.bar(x - width/2, db_axial_acc, width, label='DB-AxialFormer',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, swin_acc, width, label='Swin-Transformer',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.2)

    # 添加数值标签
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}%',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

    add_value_labels(bars1)
    add_value_labels(bars2)

    # 设置标签和标题
    ax.set_xlabel('SNR Level', fontsize=14, fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Model Performance Comparison Across Different SNR Levels',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(snr_levels, fontsize=12)
    ax.legend(fontsize=12, loc='lower right')

    # 设置网格
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # 设置y轴范围
    max_acc = max(max(db_axial_acc) if db_axial_acc else 0,
                  max(swin_acc) if swin_acc else 0)
    ax.set_ylim(0, min(105, max_acc + 10))

    # 添加参数量信息
    db_params = results["DB-AxialFormer"]["params"]
    swin_params = results["Swin-Transformer"]["params"]

    info_text = ""
    if db_params:
        info_text += f"DB-AxialFormer: {db_params/1e6:.2f}M params\n"
    if swin_params:
        info_text += f"Swin-Transformer: {swin_params/1e6:.2f}M params"

    if info_text:
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 对比图已保存到: {output_path}")

    return True


def plot_detailed_comparison(results, output_path="results/analysis/snr_comparison_detailed.png"):
    """绘制详细对比图（包含折线图和柱状图）"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    snr_levels = results["DB-AxialFormer"]["snr_levels"]
    db_axial_acc = results["DB-AxialFormer"]["accuracies"]
    swin_acc = results["Swin-Transformer"]["accuracies"]

    if not any(db_axial_acc) and not any(swin_acc):
        return False

    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：折线图
    x = np.arange(len(snr_levels))
    ax1.plot(x, db_axial_acc, marker='o', linewidth=2.5, markersize=10,
            label='DB-AxialFormer', color='#2E86AB')
    ax1.plot(x, swin_acc, marker='s', linewidth=2.5, markersize=10,
            label='Swin-Transformer', color='#A23B72')

    ax1.set_xlabel('SNR Level', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Test Accuracy (%)', fontsize=13, fontweight='bold')
    ax1.set_title('Accuracy Trend Across SNR Levels', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(snr_levels, fontsize=11)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 右图：柱状图
    width = 0.35
    bars1 = ax2.bar(x - width/2, db_axial_acc, width, label='DB-AxialFormer',
                   color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax2.bar(x + width/2, swin_acc, width, label='Swin-Transformer',
                   color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1.2)

    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}',
                        ha='center', va='bottom', fontsize=9)

    ax2.set_xlabel('SNR Level', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Test Accuracy (%)', fontsize=13, fontweight='bold')
    ax2.set_title('Accuracy Comparison by SNR Level', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(snr_levels, fontsize=11)
    ax2.legend(fontsize=11)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 详细对比图已保存到: {output_path}")

    return True


def generate_summary_table(results, output_path="results/analysis/snr_comparison_summary.txt"):
    """生成结果汇总表"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    snr_levels = results["DB-AxialFormer"]["snr_levels"]
    db_axial_acc = results["DB-AxialFormer"]["accuracies"]
    swin_acc = results["Swin-Transformer"]["accuracies"]

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("消融实验结果汇总 - SNR 级别对比\n")
        f.write("="*80 + "\n\n")

        # 表头
        f.write(f"{'SNR Level':<15} {'DB-AxialFormer':<20} {'Swin-Transformer':<20} {'Difference':<15}\n")
        f.write("-"*80 + "\n")

        # 数据行
        for i, snr in enumerate(snr_levels):
            db_acc = db_axial_acc[i] if i < len(db_axial_acc) else 0
            sw_acc = swin_acc[i] if i < len(swin_acc) else 0
            diff = db_acc - sw_acc

            f.write(f"{snr:<15} {db_acc:>18.2f}% {sw_acc:>18.2f}% {diff:>13.2f}%\n")

        f.write("-"*80 + "\n\n")

        # 统计信息
        if db_axial_acc and swin_acc:
            f.write("统计信息:\n")
            f.write(f"  DB-AxialFormer 平均准确率: {np.mean(db_axial_acc):.2f}%\n")
            f.write(f"  Swin-Transformer 平均准确率: {np.mean(swin_acc):.2f}%\n")
            f.write(f"  平均差异: {np.mean(db_axial_acc) - np.mean(swin_acc):.2f}%\n\n")

            f.write(f"  DB-AxialFormer 最高准确率: {max(db_axial_acc):.2f}% @ {snr_levels[db_axial_acc.index(max(db_axial_acc))]}\n")
            f.write(f"  Swin-Transformer 最高准确率: {max(swin_acc):.2f}% @ {snr_levels[swin_acc.index(max(swin_acc))]}\n\n")

        # 参数量
        db_params = results["DB-AxialFormer"]["params"]
        swin_params = results["Swin-Transformer"]["params"]

        if db_params or swin_params:
            f.write("模型参数量:\n")
            if db_params:
                f.write(f"  DB-AxialFormer: {db_params:,} ({db_params/1e6:.2f}M)\n")
            if swin_params:
                f.write(f"  Swin-Transformer: {swin_params:,} ({swin_params/1e6:.2f}M)\n")

        f.write("\n" + "="*80 + "\n")

    print(f"✓ 汇总表已保存到: {output_path}")

    # 同时打印到控制台
    with open(output_path, 'r', encoding='utf-8') as f:
        print("\n" + f.read())


def main():
    parser = argparse.ArgumentParser(description="生成消融实验对比图表")
    parser.add_argument("--output_dir", type=str, default="results/analysis",
                       help="输出目录")
    parser.add_argument("--detailed", action="store_true",
                       help="生成详细对比图")
    args = parser.parse_args()

    print("正在加载实验结果...")
    results = load_results()

    # 检查是否有完成的实验
    total_completed = sum(1 for acc in results["DB-AxialFormer"]["accuracies"] if acc > 0)
    total_completed += sum(1 for acc in results["Swin-Transformer"]["accuracies"] if acc > 0)

    if total_completed == 0:
        print("\n❌ 错误: 没有找到完成的实验结果")
        print("请确保至少有一个实验已完成训练\n")
        return

    print(f"✓ 找到 {total_completed}/10 个完成的实验\n")

    # 生成图表
    output_dir = Path(args.output_dir)

    # 基础对比图
    plot_comparison(results, output_dir / "snr_comparison.png")

    # 详细对比图
    if args.detailed:
        plot_detailed_comparison(results, output_dir / "snr_comparison_detailed.png")

    # 汇总表
    generate_summary_table(results, output_dir / "snr_comparison_summary.txt")

    print(f"\n✓ 所有图表已生成完成！")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()

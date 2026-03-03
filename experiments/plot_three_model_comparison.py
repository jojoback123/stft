#!/usr/bin/env python3
"""
三模型对比结果可视化
生成柱状图对比 DB-AxialFormer, Swin-Transformer, CSwin-Transformer
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results():
    """加载三个模型的实验结果"""
    results_dir = Path("results/run")

    models = {
        "DB-AxialFormer": {
            "key": "db_axialformer",
            "snr_levels": ["-4dB", "-2dB", "0dB", "+2dB", "+4dB"],
            "accuracies": [],
            "params": None,
            "color": "#2E86AB"
        },
        "Swin-Transformer": {
            "key": "swin_transformer",
            "snr_levels": ["-4dB", "-2dB", "0dB", "+2dB", "+4dB"],
            "accuracies": [],
            "params": None,
            "color": "#A23B72"
        },
        "CSwin-Transformer": {
            "key": "cswin_transformer",
            "snr_levels": ["-4dB", "-2dB", "0dB", "+2dB", "+4dB"],
            "accuracies": [],
            "params": None,
            "color": "#F18F01"
        }
    }

    snr_keys = ["m4", "m2", "0", "p2", "p4"]

    # 加载每个模型的结果
    for model_name, model_data in models.items():
        for snr_key in snr_keys:
            exp_name = f"{model_data['key']}_snr_{snr_key}"
            exp_dir = results_dir / exp_name
            summary_file = exp_dir / "summary.json"

            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    summary = json.load(f)
                    acc = summary.get('best_val_acc', 0) * 100
                    model_data["accuracies"].append(acc)

                    if model_data["params"] is None:
                        model_data["params"] = summary.get('total_params', 0)
            else:
                model_data["accuracies"].append(0)

    return models


def plot_comparison(results, output_path="results/analysis/three_model_comparison.png"):
    """绘制三模型对比柱状图"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 准备数据
    snr_levels = results["DB-AxialFormer"]["snr_levels"]
    db_acc = results["DB-AxialFormer"]["accuracies"]
    swin_acc = results["Swin-Transformer"]["accuracies"]
    cswin_acc = results["CSwin-Transformer"]["accuracies"]

    # 检查数据
    if not any(db_acc) and not any(swin_acc) and not any(cswin_acc):
        print("❌ 没有找到完成的实验结果")
        return False

    # 创建图表
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(snr_levels))
    width = 0.25

    # 绘制三组柱状图
    bars1 = ax.bar(x - width, db_acc, width, label='DB-AxialFormer',
                   color=results["DB-AxialFormer"]["color"], alpha=0.85,
                   edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x, swin_acc, width, label='Swin-Transformer',
                   color=results["Swin-Transformer"]["color"], alpha=0.85,
                   edgecolor='black', linewidth=1.2)
    bars3 = ax.bar(x + width, cswin_acc, width, label='CSwin-Transformer',
                   color=results["CSwin-Transformer"]["color"], alpha=0.85,
                   edgecolor='black', linewidth=1.2)

    # 添加数值标签
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)

    # 设置标签和标题
    ax.set_xlabel('SNR Level', fontsize=15, fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)', fontsize=15, fontweight='bold')
    ax.set_title('Three-Model Performance Comparison Across Different SNR Levels',
                fontsize=17, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(snr_levels, fontsize=13)
    ax.legend(fontsize=13, loc='lower right', framealpha=0.9)

    # 设置网格
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)

    # 设置y轴范围
    max_acc = max(
        max(db_acc) if db_acc else 0,
        max(swin_acc) if swin_acc else 0,
        max(cswin_acc) if cswin_acc else 0
    )
    ax.set_ylim(0, min(105, max_acc + 10))

    # 添加参数量信息
    info_lines = []
    for model_name, model_data in results.items():
        if model_data["params"]:
            info_lines.append(f"{model_name}: {model_data['params']/1e6:.2f}M params")

    if info_lines:
        info_text = "\n".join(info_lines)
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 对比图已保存: {output_path}")

    return True


def generate_summary_table(results, output_path="results/analysis/three_model_summary.txt"):
    """生成结果汇总表"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    snr_levels = results["DB-AxialFormer"]["snr_levels"]

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*100 + "\n")
        f.write("三模型对比实验结果汇总\n")
        f.write("="*100 + "\n\n")

        # 表头
        f.write(f"{'SNR Level':<12} {'DB-AxialFormer':<18} {'Swin-Transformer':<18} {'CSwin-Transformer':<18} {'Best Model':<15}\n")
        f.write("-"*100 + "\n")

        # 数据行
        for i, snr in enumerate(snr_levels):
            db_acc = results["DB-AxialFormer"]["accuracies"][i] if i < len(results["DB-AxialFormer"]["accuracies"]) else 0
            swin_acc = results["Swin-Transformer"]["accuracies"][i] if i < len(results["Swin-Transformer"]["accuracies"]) else 0
            cswin_acc = results["CSwin-Transformer"]["accuracies"][i] if i < len(results["CSwin-Transformer"]["accuracies"]) else 0

            best_acc = max(db_acc, swin_acc, cswin_acc)
            if best_acc == db_acc:
                best_model = "DB-AxialFormer"
            elif best_acc == swin_acc:
                best_model = "Swin-TF"
            else:
                best_model = "CSwin-TF"

            f.write(f"{snr:<12} {db_acc:>16.2f}% {swin_acc:>16.2f}% {cswin_acc:>16.2f}% {best_model:<15}\n")

        f.write("-"*100 + "\n\n")

        # 统计信息
        f.write("统计信息:\n")
        for model_name, model_data in results.items():
            accs = model_data["accuracies"]
            if accs and any(accs):
                f.write(f"\n{model_name}:\n")
                f.write(f"  平均准确率: {np.mean(accs):.2f}%\n")
                f.write(f"  最高准确率: {max(accs):.2f}% @ {snr_levels[accs.index(max(accs))]}\n")
                f.write(f"  最低准确率: {min([a for a in accs if a > 0]):.2f}% @ {snr_levels[accs.index(min([a for a in accs if a > 0]))]}\n")
                if model_data["params"]:
                    f.write(f"  参数量: {model_data['params']:,} ({model_data['params']/1e6:.2f}M)\n")

        f.write("\n" + "="*100 + "\n")

    print(f"✓ 汇总表已保存: {output_path}")

    # 打印到控制台
    with open(output_path, 'r', encoding='utf-8') as f:
        print("\n" + f.read())


def main():
    print("正在加载实验结果...")
    results = load_results()

    # 检查完成的实验数
    total_completed = sum(
        sum(1 for acc in model_data["accuracies"] if acc > 0)
        for model_data in results.values()
    )

    if total_completed == 0:
        print("\n❌ 错误: 没有找到完成的实验结果")
        print("请先运行: python run_three_model_comparison.py\n")
        return

    print(f"✓ 找到 {total_completed}/15 个完成的实验\n")

    # 生成图表
    plot_comparison(results)

    # 生成汇总表
    generate_summary_table(results)

    print(f"\n✓ 所有图表已生成完成！")


if __name__ == "__main__":
    main()

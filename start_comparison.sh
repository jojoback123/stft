#!/bin/bash
# 一键启动三模型对比实验

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║          三模型自动对比实验                                     ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "模型对比:"
echo "  1. DB-AxialFormer (你的模型)"
echo "  2. Swin-Transformer"
echo "  3. CSwin-Transformer"
echo ""
echo "SNR 级别: -4dB, -2dB, 0dB, +2dB, +4dB"
echo "总实验数: 15 个"
echo ""
echo "特点:"
echo "  ✓ 完全自动化，无需确认"
echo "  ✓ 自动保存所有结果"
echo "  ✓ 实验完成后自动生成对比图"
echo ""
echo "================================================================"
echo ""

# 运行实验
nohup python run_three_model_comparison.py > three_model_comparison.log 2>&1 &
PID=$!

echo "✓ 实验已在后台启动 (PID: $PID)"
echo ""
echo "查看进度:"
echo "  tail -f three_model_comparison.log"
echo ""
echo "查看结果:"
echo "  ls -lh results/run/"
echo ""
echo "生成对比图 (实验完成后):"
echo "  python experiments/plot_three_model_comparison.py"
echo ""
echo "备份结果:"
echo "  python experiments/backup_experiments.py backup"
echo ""
echo "================================================================"

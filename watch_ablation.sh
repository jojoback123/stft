#!/bin/bash
# 实时监控消融实验进度

echo "消融实验监控 - 按 Ctrl+C 退出"
echo ""

while true; do
    clear
    python experiments/db_axialformer_v2/monitor_ablation.py

    echo ""
    echo "最新训练日志:"
    echo "----------------------------------------"
    tail -10 ablation_snr_comparison.log 2>/dev/null || echo "日志文件未找到"
    echo "----------------------------------------"
    echo ""
    echo "刷新时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "下次刷新: 30秒后 (按 Ctrl+C 退出)"

    sleep 30
done

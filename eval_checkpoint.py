"""Evaluate a saved checkpoint on test set and print confusion matrix."""
import json
import torch
import torch.nn as nn
from pathlib import Path

from model.db_axialformer_v2 import DBAxialFormerV2
from utils import create_test_loader_from_manifests, evaluate_with_details


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = "results/run/b6_a3_p0p1_boost/best.pt"
    data_root = "data/processed/stft_npy_noise_m4_ri_2ch"

    model = DBAxialFormerV2(
        num_classes=6, in_channels=2, stem_channels=64,
        dims=(80, 160, 320, 640), depths=(2, 2, 6, 2), heads=(2, 4, 8, 16),
        mlp_ratio=2.0, drop_path_rate=0.18, axial_attn_drop=0.05,
        axial_cswin_tf_attn_stages=(0, 1, 2, 3),
        axial_cswin_tf_freq_window_sizes=((64, 8), (64, 8), (64, 4), (64, 4)),
        axial_cswin_tf_time_window_sizes=((16, 33), (16, 33), (8, 17), (8, 17)),
        axial_cswin_tf_freq_head_ratio=0.75,
        axial_cswin_tf_freq_gate_init=1.0,
        axial_cswin_tf_time_gate_init=0.33,
        axial_freq_axial_stages=(2, 3), axial_time_axial_stages=(3,),
        axial_freq_axial_gate_init=0.6, axial_time_axial_gate_init=0.03,
        use_stage_channel_gate=True, mlp_use_dwconv=True,
        mlp_dwconv_stages=(0, 1, 2, 3),
        head_dropout=0.15, use_gem_pool=True, gem_p_init=3.0, use_multiscale_pool=True,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded {ckpt_path}")

    test_loader, classes = create_test_loader_from_manifests(data_root, batch_size=32, num_workers=4)
    if test_loader is None:
        print("No test_manifest.csv found")
        return

    criterion = nn.CrossEntropyLoss()
    metrics = evaluate_with_details(model, test_loader, criterion, device, classes=classes)

    print(f"\nTest Acc:  {metrics['test_acc']:.4f}")
    print(f"Test Loss: {metrics['test_loss']:.4f}")
    print(f"Samples:   {metrics['num_samples']}")

    print(f"\nClasses: {metrics['classes']}")
    print("\nConfusion Matrix:")
    cm = metrics["confusion_matrix"]
    header = "        " + "  ".join(f"{c:>6s}" for c in metrics["classes"])
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:6d}" for v in row)
        print(f"{metrics['classes'][i]:>6s}  {row_str}")

    print("\nPer-class report:")
    report = metrics["classification_report"]
    for cls_name in metrics["classes"]:
        r = report.get(cls_name, {})
        print(f"  {cls_name:>6s}: prec={r.get('precision',0):.3f} rec={r.get('recall',0):.3f} f1={r.get('f1-score',0):.3f} n={r.get('support',0)}")


if __name__ == "__main__":
    main()

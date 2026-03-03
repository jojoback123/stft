"""Evaluate with Test-Time Augmentation (TTA)."""
import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model.db_axialformer_v2 import DBAxialFormerV2
from utils import create_test_loader_from_manifests


def build_model(device):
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
    return model


def tta_augmentations(x):
    """Generate TTA views from input [B, C, F, T]. Only time-axis ops."""
    views = [x]
    # 1) Time reversal
    views.append(x.flip(dims=[3]))
    # 2) Small time circular shift (+2)
    views.append(torch.roll(x, shifts=2, dims=3))
    # 3) Small time circular shift (-2)
    views.append(torch.roll(x, shifts=-2, dims=3))
    # 4) Small time circular shift (+4)
    views.append(torch.roll(x, shifts=4, dims=3))
    return views


def evaluate_tta(model, loader, device, n_views=5):
    model.eval()
    y_true_all, y_pred_all = [], []
    logits_sum_all = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            views = tta_augmentations(x)[:n_views]
            logits_sum = None
            for v in views:
                logits = model(v)
                probs = torch.softmax(logits, dim=1)
                if logits_sum is None:
                    logits_sum = probs
                else:
                    logits_sum = logits_sum + probs
            preds = logits_sum.argmax(dim=1)
            y_true_all.extend(y.cpu().numpy().tolist())
            y_pred_all.extend(preds.cpu().numpy().tolist())

    acc = accuracy_score(y_true_all, y_pred_all)
    return acc, y_true_all, y_pred_all


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = "results/run/b6_a3_p0p1_boost/best.pt"
    data_root = "data/processed/stft_npy_noise_m4_ri_2ch"

    model = build_model(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded {ckpt_path}")

    test_loader, classes = create_test_loader_from_manifests(data_root, batch_size=32, num_workers=4)
    if test_loader is None:
        print("No test_manifest.csv found")
        return

    # Baseline (no TTA)
    acc_base, _, _ = evaluate_tta(model, test_loader, device, n_views=1)
    print(f"\nBaseline (no TTA):  test_acc = {acc_base:.4f}")

    # TTA with 3 views (original + time_flip + freq_flip)
    acc_3, _, _ = evaluate_tta(model, test_loader, device, n_views=3)
    print(f"TTA (3 views):      test_acc = {acc_3:.4f}")

    # TTA with 5 views (all augmentations)
    acc_5, y_true, y_pred = evaluate_tta(model, test_loader, device, n_views=5)
    print(f"TTA (5 views):      test_acc = {acc_5:.4f}")

    print(f"\nClasses: {classes}")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("\nConfusion Matrix (TTA-5):")
    header = "        " + "  ".join(f"{c:>6s}" for c in classes)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:6d}" for v in row)
        print(f"{classes[i]:>6s}  {row_str}")

    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0,
    )
    print("\nPer-class report (TTA-5):")
    for cls_name in classes:
        r = report.get(cls_name, {})
        print(f"  {cls_name:>6s}: prec={r.get('precision',0):.3f} rec={r.get('recall',0):.3f} f1={r.get('f1-score',0):.3f}")


if __name__ == "__main__":
    main()

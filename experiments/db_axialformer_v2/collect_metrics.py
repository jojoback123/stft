import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model import CNNFasterViT, DBAxialFormerV2


def parse_int_tuple(s):
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def parse_stride_pairs(s):
    pairs = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [int(x.strip()) for x in part.split(",") if x.strip()]
        pairs.append((vals[0], vals[1]))
    return tuple(pairs)


def resolve_model_type(model_type, model_name):
    if model_name is None or str(model_name).strip() == "":
        return model_type
    name = str(model_name).strip().lower()
    alias = {
        "cnn_transformer": "cnn_fastervit",
        "baseline_cnn_transformer": "cnn_fastervit",
        "db_axialformer": "db_axialformer",
    }
    return alias.get(name, model_type)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_from_config(cfg, device):
    effective = resolve_model_type(cfg.get("model_type", "cnn_fastervit"), cfg.get("model_name", ""))
    if effective == "cnn_fastervit":
        dims = parse_int_tuple(cfg.get("dims", "96,192,384,768"))
        depths = parse_int_tuple(cfg.get("depths", "2,2,6,2"))
        return CNNFasterViT(
            num_classes=int(cfg["num_classes"]),
            in_channels=int(cfg.get("in_channels", 2)),
            stem_type=cfg.get("stem_type", "repvgg"),
            stem_channels=int(cfg.get("stem_channels", 64)),
            dims=dims,
            depths=depths,
        ).to(device)

    dims = parse_int_tuple(cfg.get("dims", "80,160,320,640"))
    depths = parse_int_tuple(cfg.get("depths", "2,2,6,2"))
    heads = parse_int_tuple(cfg.get("axial_heads", "2,4,8,16"))
    stage_strides = parse_stride_pairs(cfg.get("axial_stage_strides", "2,1;2,2;1,1"))
    return DBAxialFormerV2(
        num_classes=int(cfg["num_classes"]),
        in_channels=int(cfg.get("in_channels", 2)),
        stem_channels=int(cfg.get("stem_channels", 80)),
        dims=dims,
        depths=depths,
        heads=heads,
        mlp_ratio=float(cfg.get("axial_mlp_ratio", 4.0)),
        drop_path_rate=float(cfg.get("axial_drop_path_rate", 0.1)),
        axial_qkv_bias=bool(cfg.get("axial_qkv_bias", True)),
        axial_attn_drop=float(cfg.get("axial_attn_drop", 0.0)),
        axial_proj_drop=float(cfg.get("axial_proj_drop", 0.0)),
        use_band_selection=bool(cfg.get("use_band_selection", True)),
        use_stem_antialias=bool(cfg.get("use_stem_antialias", True)),
        stage_strides=stage_strides,
        print_stage_shapes=False,
    ).to(device)


def measure_latency_ms(model, device, warmup=20, repeat=100):
    model.eval()
    x = torch.randn(1, 2, 129, 33, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(repeat):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return (dt / repeat) * 1000.0


def load_json(path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=str, default="results/run")
    parser.add_argument("--config_dir", type=str, default="configs/db_axialformer_v2")
    parser.add_argument("--output_dir", type=str, default="results/analysis/db_axialformer_v2")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    config_dir = Path(args.config_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_by_run = {}
    for cfg_path in sorted(config_dir.glob("*.json")):
        cfg = load_json(cfg_path)
        run_name = cfg.get("run_name")
        if run_name:
            config_by_run[run_name] = cfg

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    for run_dir in sorted(run_root.glob("*")):
        if not run_dir.is_dir():
            continue
        run_name = run_dir.name
        summary = load_json(run_dir / "summary.json")
        test_summary = load_json(run_dir / "test_summary.json")

        macro_f1 = None
        report = test_summary.get("classification_report", {})
        if isinstance(report, dict):
            macro = report.get("macro avg", {})
            if isinstance(macro, dict):
                macro_f1 = macro.get("f1-score")

        row = {
            "run_name": run_name,
            "acc": test_summary.get("accuracy", summary.get("best_val_acc")),
            "macro_f1": macro_f1,
            "confusion_matrix": json.dumps(test_summary.get("confusion_matrix")),
            "params": summary.get("total_params"),
            "latency_ms": None,
        }

        cfg = config_by_run.get(run_name)
        if cfg is not None:
            model = build_model_from_config(cfg, device)
            row["params"] = row["params"] or count_parameters(model)
            row["latency_ms"] = measure_latency_ms(model, device)

        rows.append(row)

    out_json = output_dir / "metrics.json"
    out_csv = output_dir / "metrics.csv"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run_name", "acc", "macro_f1", "confusion_matrix", "params", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()

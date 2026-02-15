import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def parse_bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def load_plan(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=str, default="STFT_FasterViT/experiments/ablation_plan.csv")
    parser.add_argument("--save_root", type=str, default="STFT_FasterViT/fig/ablation")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    plan = load_plan(Path(args.plan))
    save_root = Path(args.save_root)
    save_root.mkdir(parents=True, exist_ok=True)

    records = []
    for row in plan:
        if not parse_bool(row.get("enabled", "1")):
            continue

        run_name = row["run_name"]
        cmd = [
            sys.executable,
            "STFT_FasterViT/train.py",
            "--data_root", row["data_root"],
            "--num_classes", row["num_classes"],
            "--epochs", row["epochs"],
            "--batch_size", row["batch_size"],
            "--lr", row["lr"],
            "--weight_decay", row["weight_decay"],
            "--seed", row["seed"],
            "--stem_type", row["stem_type"],
            "--stem_channels", row["stem_channels"],
            "--dims", row["dims"],
            "--depths", row["depths"],
            "--save_dir", str(save_root),
            "--run_name", run_name,
        ]
        if parse_bool(row.get("use_manifest", "1")):
            cmd.append("--use_manifest")

        print("[Run]", " ".join(cmd))
        if args.dry_run:
            continue

        proc = subprocess.run(cmd)
        summary_path = save_root / run_name / "summary.json"
        result = {
            "run_name": run_name,
            "exit_code": proc.returncode,
            "summary_path": str(summary_path),
            "best_val_acc": None,
        }
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                s = json.load(f)
            result["best_val_acc"] = s.get("best_val_acc")

        records.append(result)

    out_csv = save_root / "ablation_results.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_name", "exit_code", "best_val_acc", "summary_path"])
        w.writeheader()
        w.writerows(records)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()

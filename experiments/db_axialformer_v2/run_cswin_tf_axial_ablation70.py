import argparse
import subprocess
import sys
from pathlib import Path


ABLATION_CONFIGS = [
    "b6_ablation70_a0_cswin_tf_only.json",
    "b6_ablation70_a1_stage3_freq_axial.json",
    "b6_ablation70_a2_stage34_freq_axial.json",
    "b6_ablation70_a3_stage34_freq_stage4_time_axial.json",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_dir", type=str, default="configs/db_axialformer_v2")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    for name in ABLATION_CONFIGS:
        cfg = config_dir / name
        cmd = [sys.executable, "train.py", "--train_config", str(cfg)]
        print("[Run]", " ".join(cmd))
        if args.dry_run:
            continue
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"Run failed: {cfg}, code={proc.returncode}")


if __name__ == "__main__":
    main()

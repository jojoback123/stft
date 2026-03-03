import argparse
import subprocess
import sys
from pathlib import Path


ABALATION_CONFIGS = [
    "a1_cnn_transformer.json",
    "b1_baseline_directional_stem.json",
    "b2_axial_no_band_no_gate_no_aa.json",
    "b3_axial_band.json",
    "b4_axial_band_gate.json",
    "b5_axial_band_antialias.json",
    "c1_axial_band_gate_antialias.json",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_dir", type=str, default="configs/db_axialformer_v2")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    for name in ABALATION_CONFIGS:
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

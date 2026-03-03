import argparse
import subprocess
import sys
from pathlib import Path


SNR_CONFIGS = [
    "snr_m4_c1.json",
    "snr_m2_c1.json",
    "snr_0_c1.json",
    "snr_p2_c1.json",
    "snr_p4_c1.json",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_dir", type=str, default="configs/db_axialformer_v2")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    for name in SNR_CONFIGS:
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

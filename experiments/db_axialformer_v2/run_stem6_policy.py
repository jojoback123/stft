import argparse
import subprocess
import sys
from pathlib import Path


STEM6_CONFIGS = [
    "ablation_stem6/s0_baseline_orig.json",
    "ablation_stem6/s1_only_fuse_res.json",
    "ablation_stem6/s2_only_hidden_wide.json",
    "ablation_stem6/s3_only_band_res.json",
    "ablation_stem6/s4_fuse_plus_bandres.json",
    "ablation_stem6/s5_all_three.json",
]

DEFAULT_S1_CONFIG = "ablation_stem6/s1_only_fuse_res.json"


def run_one(config_dir: Path, rel_path: str, dry_run: bool) -> None:
    cfg = config_dir / rel_path
    cmd = [sys.executable, "train.py", "--train_config", str(cfg)]
    print("[Run]", " ".join(cmd))
    if dry_run:
        return

    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"Run failed: {cfg}, code={proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stem6 experiment policy: default run s1 only; use --full for all 6 ablations."
    )
    parser.add_argument("--config_dir", type=str, default="configs/db_axialformer_v2")
    parser.add_argument("--full", action="store_true", help="Run full stem6 ablation set (s0~s5).")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    targets = STEM6_CONFIGS if args.full else [DEFAULT_S1_CONFIG]

    for rel_path in targets:
        run_one(config_dir, rel_path, args.dry_run)


if __name__ == "__main__":
    main()


import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def map_pu_3class(class_name: str) -> Optional[Tuple[str, int]]:
    name = class_name.upper()
    if name.startswith("KI"):
        return ("IR", 1)
    if name.startswith("KA") or name.startswith("KB"):
        return ("OR", 2)
    if name.startswith("K"):
        return ("Normal", 0)
    return None


def remap_rows(rows: List[Dict[str, str]], max_per_new_class: int = 0) -> List[Dict[str, str]]:
    out = []
    counter = {"Normal": 0, "IR": 0, "OR": 0}

    for r in rows:
        mapped = map_pu_3class(r["class_name"])
        if mapped is None:
            continue
        new_name, new_label = mapped
        if max_per_new_class > 0 and counter[new_name] >= max_per_new_class:
            continue

        nr = dict(r)
        nr["class_name"] = new_name
        nr["label"] = str(new_label)
        out.append(nr)
        counter[new_name] += 1

    return out


def remap_one(in_root: Path, out_root: Path, split_name: str, max_per_new_class: int = 0) -> int:
    src = in_root / f"{split_name}_manifest.csv"
    if not src.exists():
        return 0
    rows = read_manifest(src)
    new_rows = remap_rows(rows, max_per_new_class=max_per_new_class)
    if not new_rows:
        raise ValueError(f"{src} remapped to empty rows.")
    dst = out_root / f"{split_name}_manifest.csv"
    write_manifest(dst, new_rows)
    return len(new_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_root", type=str, default="data/processed/stft_npy")
    parser.add_argument("--out_root", type=str, default="data/processed/stft_npy_3class")
    parser.add_argument(
        "--max_per_new_class",
        type=int,
        default=0,
        help="0 means keep all; >0 means cap rows per new class per split (useful for smoke test).",
    )
    args = parser.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    total = 0
    for split in ("train", "val", "test"):
        n = remap_one(in_root, out_root, split, max_per_new_class=args.max_per_new_class)
        if n > 0:
            print(f"{split}: {n} rows")
            total += n

    with open(out_root / "README_3class.txt", "w", encoding="utf-8") as f:
        f.write("3-class remap for PU-style class names.\n")
        f.write("Normal: K*\n")
        f.write("IR: KI*\n")
        f.write("OR: KA* and KB*\n")
        f.write(f"max_per_new_class={args.max_per_new_class}\n")

    print(f"Done. total rows: {total}, output: {out_root}")


if __name__ == "__main__":
    main()

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.model_selection import train_test_split


def read_index(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_csv", type=str, default="data/meta/index.csv")
    parser.add_argument("--out_dir", type=str, default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    rows = read_index(Path(args.index_csv))
    if not rows:
        raise RuntimeError("Empty index.csv, run build_dataset.py first.")

    # Build group-level entries to avoid leakage between splits.
    group_to_class = {}
    for r in rows:
        group_to_class[r["group_id"]] = r["class_name"]

    groups = sorted(group_to_class.keys())
    group_labels = [group_to_class[g] for g in groups]

    g_trainval, g_test = train_test_split(
        groups,
        test_size=args.test_ratio,
        random_state=args.seed,
        stratify=group_labels,
    )
    label_map_trainval = [group_to_class[g] for g in g_trainval]
    g_train, g_val = train_test_split(
        g_trainval,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=label_map_trainval,
    )

    split_of_group = {}
    for g in g_train:
        split_of_group[g] = "train"
    for g in g_val:
        split_of_group[g] = "val"
    for g in g_test:
        split_of_group[g] = "test"

    all_classes = sorted(set(r["class_name"] for r in rows))
    class_to_idx = {c: i for i, c in enumerate(all_classes)}

    out_rows = []
    for r in rows:
        x = dict(r)
        x["split"] = split_of_group[r["group_id"]]
        x["label"] = class_to_idx[r["class_name"]]
        out_rows.append(x)

    by_split = defaultdict(list)
    for r in out_rows:
        by_split[r["split"]].append(r)

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "train.csv", by_split["train"])
    write_csv(out_dir / "val.csv", by_split["val"])
    write_csv(out_dir / "test.csv", by_split["test"])

    meta_dir = Path("data/meta")
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)

    print(
        f"Done. train={len(by_split['train'])}, "
        f"val={len(by_split['val'])}, test={len(by_split['test'])}"
    )


if __name__ == "__main__":
    main()


import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.io import loadmat


def load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_numeric(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in {"i", "u", "f"}:
        return np.array([], dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        return np.array([], dtype=np.float32)
    if arr.ndim > 1:
        # Prefer the longest axis and flatten it.
        axis = int(np.argmax(arr.shape))
        arr = np.take(arr, indices=0, axis=1 - axis) if arr.ndim == 2 else arr.reshape(-1)
    return arr.astype(np.float32).reshape(-1)


def _walk_mat_value(value, prefix: str, out: List[Tuple[str, np.ndarray]], min_signal_len: int):
    arr = np.asarray(value)

    if arr.dtype.kind in {"i", "u", "f"}:
        sig = flatten_numeric(arr)
        if sig.size >= min_signal_len:
            out.append((prefix, sig))
        return

    if arr.dtype.names is not None:
        for idx in np.ndindex(arr.shape):
            elem = arr[idx]
            idx_str = ",".join(str(i) for i in idx)
            for field in arr.dtype.names:
                field_val = elem[field]
                _walk_mat_value(field_val, f"{prefix}.{field}[{idx_str}]", out, min_signal_len)
        return

    if arr.dtype == object:
        for idx in np.ndindex(arr.shape):
            item = arr[idx]
            idx_str = ",".join(str(i) for i in idx)
            _walk_mat_value(item, f"{prefix}[{idx_str}]", out, min_signal_len)


def read_mat_candidates(path: Path, min_signal_len: int) -> List[Tuple[str, np.ndarray]]:
    data = loadmat(str(path))
    out: List[Tuple[str, np.ndarray]] = []
    for k, v in data.items():
        if k.startswith("__"):
            continue
        _walk_mat_value(v, k, out, min_signal_len)
    return out


def class_name_from_path(mat_path: Path, mat_root: Path) -> str:
    rel_parent = mat_path.parent.relative_to(mat_root)
    if str(rel_parent) == ".":
        return "unknown"
    return str(rel_parent).replace("\\", "__").replace("/", "__")


def iter_mat_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*.mat"):
        if p.is_file():
            yield p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/datasets.json")
    parser.add_argument("--out_csv", type=str, default="data/meta/index.csv")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    seg_cfg = cfg["segmentation"]
    segment_len = int(seg_cfg["segment_len"])
    segment_hop = int(seg_cfg["segment_hop"])
    max_segments_per_file = int(seg_cfg["max_segments_per_file"])
    min_signal_len = int(seg_cfg.get("min_signal_len", segment_len))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    global_id = 0

    for dataset_name, dcfg in cfg["datasets"].items():
        mat_root = Path(dcfg["mat_root"])
        default_fs = float(dcfg["fs"])
        preferred_keys = set(dcfg.get("preferred_signal_keys", []))
        only_preferred = bool(dcfg.get("only_preferred", False))

        if not mat_root.exists():
            print(f"[Skip] {dataset_name} mat_root not found: {mat_root}")
            continue

        for mat_path in iter_mat_files(mat_root):
            cls = class_name_from_path(mat_path, mat_root)
            try:
                candidates = read_mat_candidates(mat_path, min_signal_len=min_signal_len)
            except Exception as e:
                print(f"[Warn] fail to read {mat_path}: {e}")
                continue

            if not candidates:
                continue

            # Keep preferred keys first via case-insensitive substring match.
            def is_preferred(key: str) -> bool:
                key_l = key.lower()
                return any(p.lower() in key_l for p in preferred_keys)

            candidates.sort(key=lambda x: (not is_preferred(x[0]), x[0]))

            # If only_preferred is set, discard non-preferred channels entirely.
            if only_preferred and preferred_keys:
                candidates = [(k, s) for k, s in candidates if is_preferred(k)]
                if not candidates:
                    continue

            for key, signal in candidates:
                n = len(signal)
                seg_count = 0
                for start in range(0, max(1, n - segment_len + 1), segment_hop):
                    end = start + segment_len
                    if end > n:
                        break
                    sample_id = f"{global_id:09d}"
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "dataset": dataset_name,
                            "class_name": cls,
                            "mat_path": str(mat_path),
                            "signal_key": key,
                            "fs": default_fs,
                            "start": start,
                            "end": end,
                            "group_id": f"{dataset_name}::{mat_path.name}::{key}",
                        }
                    )
                    global_id += 1
                    seg_count += 1
                    if seg_count >= max_segments_per_file:
                        break

    fieldnames = [
        "sample_id",
        "dataset",
        "class_name",
        "mat_path",
        "signal_key",
        "fs",
        "start",
        "end",
        "group_id",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()

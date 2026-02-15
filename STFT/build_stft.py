import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.io import loadmat


def flatten_numeric(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in {"i", "u", "f"}:
        return np.array([], dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        return np.array([], dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr.astype(np.float32)


def _walk_mat_value(value, prefix: str, out: Dict[str, np.ndarray]):
    arr = np.asarray(value)

    if arr.dtype.kind in {"i", "u", "f"}:
        sig = flatten_numeric(arr)
        if sig.size > 0:
            out[prefix] = sig
        return

    if arr.dtype.names is not None:
        for idx in np.ndindex(arr.shape):
            elem = arr[idx]
            idx_str = ",".join(str(i) for i in idx)
            for field in arr.dtype.names:
                field_val = elem[field]
                _walk_mat_value(field_val, f"{prefix}.{field}[{idx_str}]", out)
        return

    if arr.dtype == object:
        for idx in np.ndindex(arr.shape):
            item = arr[idx]
            idx_str = ",".join(str(i) for i in idx)
            _walk_mat_value(item, f"{prefix}[{idx_str}]", out)


def extract_signals_from_mat(mat_path: str) -> Dict[str, np.ndarray]:
    data = loadmat(mat_path)
    out: Dict[str, np.ndarray] = {}
    for k, v in data.items():
        if k.startswith("__"):
            continue
        _walk_mat_value(v, k, out)
    return out


def read_split_csv(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stft_feature(
    signal: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int,
) -> np.ndarray:
    x = torch.from_numpy(signal)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        return_complex=True,
        center=True,
    )
    mag = spec.abs()
    log_mag = torch.log1p(mag)
    arr = log_mag.numpy().astype(np.float32)
    arr = (arr - arr.mean()) / (arr.std() + 1e-6)
    return arr[None, :, :]


def load_signal_cache(cache: Dict[Tuple[str, str], np.ndarray], mat_path: str, key: str) -> np.ndarray:
    cache_key = (mat_path, key)
    if cache_key in cache:
        return cache[cache_key]
    signals = extract_signals_from_mat(mat_path)
    if key not in signals:
        raise KeyError(f"signal_key={key} not found in {mat_path}")
    sig = signals[key]
    if sig.size == 0:
        raise ValueError(f"key={key} in {mat_path} is empty")
    cache[cache_key] = sig
    return sig


def process_split(
    rows: List[Dict],
    split_name: str,
    out_root: Path,
    n_fft: int,
    hop_length: int,
    win_length: int,
):
    out_manifest = []
    cache: Dict[Tuple[str, str], np.ndarray] = {}

    for r in rows:
        mat_path = r["mat_path"]
        key = r["signal_key"]
        start = int(r["start"])
        end = int(r["end"])
        label = int(r["label"])
        class_name = r["class_name"]
        sample_id = r["sample_id"]

        sig = load_signal_cache(cache, mat_path, key)
        if end > len(sig):
            continue
        segment = sig[start:end]
        feat = stft_feature(
            segment,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )

        save_dir = out_root / split_name / class_name
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{sample_id}.npy"
        np.save(save_path, feat)

        out_manifest.append(
            {
                "sample_id": sample_id,
                "path": str(save_path),
                "label": str(label),
                "class_name": class_name,
                "split": split_name,
            }
        )

    manifest_path = out_root / f"{split_name}_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "path", "label", "class_name", "split"]
        )
        writer.writeheader()
        writer.writerows(out_manifest)

    print(f"{split_name}: saved {len(out_manifest)} samples -> {manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--out_root", type=str, default="data/processed/stft_npy")
    parser.add_argument("--n_fft", type=int, default=256)
    parser.add_argument("--hop_length", type=int, default=64)
    parser.add_argument("--win_length", type=int, default=256)
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        rows = read_split_csv(splits_dir / f"{split}.csv")
        process_split(
            rows=rows,
            split_name=split,
            out_root=out_root,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
            win_length=args.win_length,
        )


if __name__ == "__main__":
    main()

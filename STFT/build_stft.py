import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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


_WINDOW_FN = {
    "hann": torch.hann_window,
    "hamming": torch.hamming_window,
    "blackman": torch.blackman_window,
}


def parse_snr_set(snr_set_str: str) -> List[float]:
    vals = []
    for x in snr_set_str.split(","):
        x = x.strip()
        if x:
            vals.append(float(x))
    if not vals:
        raise ValueError("snr_set is empty. Example: -4,-2,0,2,4")
    return vals


def parse_apply_splits(mode: str) -> Set[str]:
    mapping = {
        "train": {"train"},
        "val": {"val"},
        "test": {"test"},
        "train_val": {"train", "val"},
        "train_test": {"train", "test"},
        "val_test": {"val", "test"},
        "all": {"train", "val", "test"},
    }
    if mode not in mapping:
        raise ValueError(f"Unsupported noise_apply_split={mode}")
    return mapping[mode]


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    # SNR(dB) = 10*log10(P_signal / P_noise)
    sig = signal.astype(np.float32, copy=False)
    p_signal = float(np.mean(sig ** 2) + 1e-12)
    snr_linear = 10.0 ** (snr_db / 10.0)
    p_noise = p_signal / max(snr_linear, 1e-12)
    noise = rng.normal(loc=0.0, scale=np.sqrt(p_noise), size=sig.shape).astype(np.float32)
    return sig + noise


def stft_feature(
    signal: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window_type: str = "hann",
    feature_type: str = "mag",
) -> np.ndarray:
    x = torch.from_numpy(signal)
    win_fn = _WINDOW_FN.get(window_type)
    window = win_fn(win_length) if win_fn is not None else None
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,
    )
    if feature_type == "mag":
        mag = spec.abs()
        log_mag = torch.log1p(mag)
        arr = log_mag.numpy().astype(np.float32)
        arr = (arr - arr.mean()) / (arr.std() + 1e-6)
        return arr[None, :, :]

    if feature_type == "ri":
        real = spec.real.numpy().astype(np.float32)
        imag = spec.imag.numpy().astype(np.float32)
        real = (real - real.mean()) / (real.std() + 1e-6)
        imag = (imag - imag.mean()) / (imag.std() + 1e-6)
        return np.stack([real, imag], axis=0)

    raise ValueError(f"Unsupported feature_type={feature_type}")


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
    window_type: str = "hann",
    feature_type: str = "mag",
    noise_mode: str = "none",
    fixed_snr_db: float = 0.0,
    snr_set: Optional[List[float]] = None,
    noise_apply_splits: Optional[Set[str]] = None,
    rng: Optional[np.random.Generator] = None,
):
    out_manifest = []
    cache: Dict[Tuple[str, str], np.ndarray] = {}

    if rng is None:
        rng = np.random.default_rng(42)
    if snr_set is None:
        snr_set = [-4.0, -2.0, 0.0, 2.0, 4.0]
    if noise_apply_splits is None:
        noise_apply_splits = {"train"}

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

        applied_snr_db = ""
        if split_name in noise_apply_splits and noise_mode != "none":
            if noise_mode == "fixed":
                applied_snr_db = f"{fixed_snr_db:g}"
                segment = add_awgn(segment, fixed_snr_db, rng)
            elif noise_mode == "random_set":
                chosen_snr = float(rng.choice(snr_set))
                applied_snr_db = f"{chosen_snr:g}"
                segment = add_awgn(segment, chosen_snr, rng)
            else:
                raise ValueError(f"Unsupported noise_mode={noise_mode}")

        feat = stft_feature(
            segment,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window_type=window_type,
            feature_type=feature_type,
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
                "snr_db": applied_snr_db,
            }
        )

    manifest_path = out_root / f"{split_name}_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "path", "label", "class_name", "split", "snr_db"]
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
    parser.add_argument("--window_type", type=str, default="hann",
                        choices=["hann", "hamming", "blackman"],
                        help="Window function for STFT (default: hann)")
    parser.add_argument("--feature_type", type=str, default="mag",
                        choices=["mag", "ri"],
                        help="STFT feature type: mag=log-magnitude, ri=real+imag (2-channel)")
    parser.add_argument("--noise_mode", type=str, default="none",
                        choices=["none", "fixed", "random_set"],
                        help="Add AWGN in time domain before STFT")
    parser.add_argument("--snr_db", type=float, default=0.0,
                        help="Fixed SNR dB when noise_mode=fixed")
    parser.add_argument("--snr_set", type=str, default="-4,-2,0,2,4",
                        help="SNR set for noise_mode=random_set")
    parser.add_argument("--noise_apply_split", type=str, default="train",
                        choices=["train", "val", "test", "train_val", "train_test", "val_test", "all"],
                        help="Which split(s) to apply AWGN")
    parser.add_argument("--noise_seed", type=int, default=42,
                        help="Random seed for AWGN sampling")
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    snr_set = parse_snr_set(args.snr_set)
    noise_apply_splits = parse_apply_splits(args.noise_apply_split)
    rng = np.random.default_rng(args.noise_seed)

    for split in ["train", "val", "test"]:
        rows = read_split_csv(splits_dir / f"{split}.csv")
        process_split(
            rows=rows,
            split_name=split,
            out_root=out_root,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
            win_length=args.win_length,
            window_type=args.window_type,
            feature_type=args.feature_type,
            noise_mode=args.noise_mode,
            fixed_snr_db=args.snr_db,
            snr_set=snr_set,
            noise_apply_splits=noise_apply_splits,
            rng=rng,
        )


if __name__ == "__main__":
    main()

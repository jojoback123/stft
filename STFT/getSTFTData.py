import argparse
from pathlib import Path
import numpy as np
import torch


def load_signal(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        x = np.load(path)
    else:
        x = np.loadtxt(path, delimiter=",", ndmin=1)
    x = np.asarray(x).squeeze()
    if x.ndim > 1:
        x = x[:, 0]
    return x.astype(np.float32)


def stft_image(signal: np.ndarray, n_fft: int, hop_length: int, win_length: int) -> np.ndarray:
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


def sliding_segments(x: np.ndarray, seg_len: int, seg_hop: int):
    if len(x) < seg_len:
        pad = np.zeros(seg_len - len(x), dtype=np.float32)
        yield np.concatenate([x, pad], axis=0)
        return
    for s in range(0, len(x) - seg_len + 1, seg_hop):
        yield x[s:s + seg_len]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=str, default="data/raw")
    parser.add_argument("--output_root", type=str, default="data/processed")
    parser.add_argument("--segment_len", type=int, default=2048)
    parser.add_argument("--segment_hop", type=int, default=512)
    parser.add_argument("--max_segments_per_file", type=int, default=200)
    parser.add_argument("--n_fft", type=int, default=256)
    parser.add_argument("--hop_length", type=int, default=64)
    parser.add_argument("--win_length", type=int, default=256)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    classes = [p for p in input_root.iterdir() if p.is_dir()]
    classes.sort(key=lambda p: p.name)

    total = 0
    for cls in classes:
        out_cls = output_root / cls.name
        out_cls.mkdir(parents=True, exist_ok=True)

        files = sorted([p for p in cls.iterdir() if p.is_file() and p.suffix.lower() in [".npy", ".csv", ".txt"]])
        for f in files:
            sig = load_signal(f)
            count = 0
            for i, seg in enumerate(sliding_segments(sig, args.segment_len, args.segment_hop)):
                if count >= args.max_segments_per_file:
                    break
                img = stft_image(seg, args.n_fft, args.hop_length, args.win_length)
                save_name = f"{f.stem}_{i:04d}.npy"
                np.save(out_cls / save_name, img)
                count += 1
                total += 1

    print(f"Done. Saved {total} samples to: {output_root}")


if __name__ == "__main__":
    main()

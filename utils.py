import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader


class BearingSTFTDataset(Dataset):
    def __init__(self, samples: List[Path], labels: List[int]):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = np.load(self.samples[idx]).astype(np.float32)
        y = self.labels[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class BearingSTFTManifestDataset(Dataset):
    def __init__(self, manifest_rows, processed_root: Path):
        self.rows = manifest_rows
        self.processed_root = Path(processed_root).resolve()

    def __len__(self):
        return len(self.rows)

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)

        if p.is_absolute():
            return p

        cwd = Path.cwd()
        candidates = [p, cwd / p, cwd.parent / p, self.processed_root / p, self.processed_root.parent / p]

        # Handle manifests that store repo-name-prefixed relative paths.
        if len(p.parts) > 1 and p.parts[0].lower() == cwd.name.lower():
            stripped = Path(*p.parts[1:])
            candidates.extend(
                [
                    stripped,
                    cwd / stripped,
                    cwd.parent / stripped,
                    self.processed_root / stripped,
                    self.processed_root.parent / stripped,
                ]
            )

        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    def __getitem__(self, idx):
        r = self.rows[idx]
        sample_path = self._resolve_path(r["path"])
        x = np.load(sample_path).astype(np.float32)
        y = int(r["label"])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_index(data_root: str) -> Tuple[List[Path], List[int], List[str]]:
    root = Path(data_root)
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    samples, labels = [], []
    for c in classes:
        for f in sorted((root / c).glob("*.npy")):
            samples.append(f)
            labels.append(class_to_idx[c])
    return samples, labels, classes


def split_dataset(samples, labels, val_ratio=0.2, seed=42):
    idx = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(idx)

    n_val = int(len(idx) * val_ratio)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    train_samples = [samples[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    return train_samples, train_labels, val_samples, val_labels


def create_loaders(data_root, batch_size=32, val_ratio=0.2, num_workers=0, seed=42):
    samples, labels, classes = build_index(data_root)
    tr_s, tr_l, va_s, va_l = split_dataset(samples, labels, val_ratio=val_ratio, seed=seed)

    train_ds = BearingSTFTDataset(tr_s, tr_l)
    val_ds = BearingSTFTDataset(va_s, va_l)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, classes


def _read_manifest(path: Path):
    import csv

    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def create_loaders_from_manifests(processed_root, batch_size=32, num_workers=0):
    root = Path(processed_root)
    train_rows = _read_manifest(root / "train_manifest.csv")
    val_rows = _read_manifest(root / "val_manifest.csv")

    train_ds = BearingSTFTManifestDataset(train_rows, processed_root=root)
    val_ds = BearingSTFTManifestDataset(val_rows, processed_root=root)

    classes = sorted(list({r["class_name"] for r in train_rows + val_rows}))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, classes


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())

    loss = total_loss / max(len(loader.dataset), 1)
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    return loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            y_true.extend(y.detach().cpu().numpy().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())

    loss = total_loss / max(len(loader.dataset), 1)
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    return loss, acc

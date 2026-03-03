import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader


class TimeFreqSpecAugment:
    """
    Lightweight SpecAugment-style masking for STFT input [C, F, T].
    Applied only on training samples.
    """

    def __init__(
        self,
        freq_mask_param: int = 16,
        time_mask_param: int = 6,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        p: float = 0.5,
    ):
        self.freq_mask_param = int(max(0, freq_mask_param))
        self.time_mask_param = int(max(0, time_mask_param))
        self.num_freq_masks = int(max(0, num_freq_masks))
        self.num_time_masks = int(max(0, num_time_masks))
        self.p = float(min(max(p, 0.0), 1.0))

    def _mask_along_axis(self, x: torch.Tensor, axis: int, mask_param: int, n_mask: int) -> torch.Tensor:
        if mask_param <= 0 or n_mask <= 0:
            return x
        length = x.shape[axis]
        if length <= 1:
            return x
        for _ in range(n_mask):
            w = random.randint(0, min(mask_param, length - 1))
            if w <= 0:
                continue
            s = random.randint(0, length - w)
            if axis == 1:  # frequency axis in [C, F, T]
                x[:, s : s + w, :] = 0.0
            else:  # time axis in [C, F, T]
                x[:, :, s : s + w] = 0.0
        return x

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        x = x.clone()
        x = self._mask_along_axis(x, axis=1, mask_param=self.freq_mask_param, n_mask=self.num_freq_masks)
        x = self._mask_along_axis(x, axis=2, mask_param=self.time_mask_param, n_mask=self.num_time_masks)
        return x


class MixupCutMix:
    """Batch-level Mixup or CutMix on [B, C, F, T] spectrograms."""

    def __init__(
        self,
        mixup_alpha: float = 0.4,
        cutmix_alpha: float = 1.0,
        prob: float = 0.5,
        switch_prob: float = 0.5,
    ):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        if random.random() > self.prob:
            return x, y, y, 1.0
        indices = torch.randperm(x.size(0), device=x.device)
        use_mixup = random.random() < self.switch_prob
        alpha = self.mixup_alpha if use_mixup else self.cutmix_alpha
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        lam = max(lam, 1.0 - lam)
        if use_mixup:
            x = lam * x + (1.0 - lam) * x[indices]
        else:
            _, _, H, W = x.shape
            rh = int(H * math.sqrt(1.0 - lam))
            rw = int(W * math.sqrt(1.0 - lam))
            cy, cx = random.randint(0, H), random.randint(0, W)
            y1, y2 = max(0, cy - rh // 2), min(H, cy + rh // 2)
            x1, x2 = max(0, cx - rw // 2), min(W, cx + rw // 2)
            x = x.clone()
            x[:, :, y1:y2, x1:x2] = x[indices, :, y1:y2, x1:x2]
            lam = 1.0 - (y2 - y1) * (x2 - x1) / float(H * W)
        return x, y, y[indices], lam


class BearingSTFTDataset(Dataset):
    def __init__(self, samples: List[Path], labels: List[int], transform=None):
        self.samples = samples
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = np.load(self.samples[idx]).astype(np.float32)
        y = self.labels[idx]
        x = torch.from_numpy(x)
        if self.transform is not None:
            x = self.transform(x)
        return x, torch.tensor(y, dtype=torch.long)


class BearingSTFTManifestDataset(Dataset):
    def __init__(self, manifest_rows, processed_root: Path, transform=None):
        self.rows = manifest_rows
        self.processed_root = Path(processed_root).resolve()
        self.transform = transform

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
        x = torch.from_numpy(x)
        if self.transform is not None:
            x = self.transform(x)
        return x, torch.tensor(y, dtype=torch.long)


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


def create_loaders(data_root, batch_size=32, val_ratio=0.2, num_workers=0, seed=42, train_transform=None):
    samples, labels, classes = build_index(data_root)
    tr_s, tr_l, va_s, va_l = split_dataset(samples, labels, val_ratio=val_ratio, seed=seed)

    train_ds = BearingSTFTDataset(tr_s, tr_l, transform=train_transform)
    val_ds = BearingSTFTDataset(va_s, va_l)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, classes


def _read_manifest(path: Path):
    import csv

    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def create_loaders_from_manifests(processed_root, batch_size=32, num_workers=0, train_transform=None):
    root = Path(processed_root)
    train_rows = _read_manifest(root / "train_manifest.csv")
    val_rows = _read_manifest(root / "val_manifest.csv")

    train_ds = BearingSTFTManifestDataset(train_rows, processed_root=root, transform=train_transform)
    val_ds = BearingSTFTManifestDataset(val_rows, processed_root=root)

    classes = sorted(list({r["class_name"] for r in train_rows + val_rows}))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, classes


def create_test_loader_from_manifests(processed_root, batch_size=32, num_workers=0):
    root = Path(processed_root)
    test_manifest = root / "test_manifest.csv"
    if not test_manifest.exists():
        return None, None

    test_rows = _read_manifest(test_manifest)
    test_ds = BearingSTFTManifestDataset(test_rows, processed_root=root)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    classes = sorted(list({r["class_name"] for r in test_rows if "class_name" in r and r["class_name"]}))
    if not classes:
        label_ids = sorted(list({int(r["label"]) for r in test_rows if "label" in r}))
        classes = [str(i) for i in label_ids]
    return test_loader, classes


def train_one_epoch(model, loader, criterion, optimizer, device, ema=None, mixup_fn=None):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if mixup_fn is not None:
            x_mix, y_a, y_b, lam = mixup_fn(x, y)
        else:
            x_mix, y_a, y_b, lam = x, y, y, 1.0

        optimizer.zero_grad()
        logits = model(x_mix)
        loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update(model)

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


def evaluate_with_details(model, loader, criterion, device, classes=None) -> Dict:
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

    test_loss = total_loss / max(len(loader.dataset), 1)
    test_acc = accuracy_score(y_true, y_pred) if y_true else 0.0

    if classes:
        target_names = list(classes)
        labels = list(range(len(target_names)))
    else:
        labels = sorted(list(set(y_true) | set(y_pred)))
        target_names = [str(i) for i in labels]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "num_samples": int(len(y_true)),
        "classes": target_names,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

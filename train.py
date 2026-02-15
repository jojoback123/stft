import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from model import CNNFasterViT
from utils import (
    set_seed,
    create_loaders,
    create_loaders_from_manifests,
    train_one_epoch,
    evaluate,
)


def parse_int_tuple(s):
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def load_train_config(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_parser(config):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_config", type=str, default="configs/train_config.json")
    parser.add_argument("--data_root", type=str, default=config.get("data_root", "data/processed"))
    parser.add_argument("--epochs", type=int, default=config.get("epochs", 50))
    parser.add_argument("--batch_size", type=int, default=config.get("batch_size", 32))
    parser.add_argument("--lr", type=float, default=config.get("lr", 1e-3))
    parser.add_argument("--weight_decay", type=float, default=config.get("weight_decay", 1e-4))
    parser.add_argument("--num_workers", type=int, default=config.get("num_workers", 0))
    parser.add_argument("--val_ratio", type=float, default=config.get("val_ratio", 0.2))
    parser.add_argument("--seed", type=int, default=config.get("seed", 42))
    parser.add_argument(
        "--stem_type",
        type=str,
        default=config.get("stem_type", "repvgg"),
        choices=["repvgg", "mobileone", "ddb", "acnet"],
    )
    parser.add_argument("--stem_channels", type=int, default=config.get("stem_channels", 64))
    parser.add_argument("--dims", type=str, default=config.get("dims", "96,192,384,768"))
    parser.add_argument("--depths", type=str, default=config.get("depths", "2,2,6,2"))
    parser.add_argument("--num_classes", type=int, default=config.get("num_classes"))
    parser.add_argument("--save_dir", type=str, default=config.get("save_dir", "fig/run"))
    parser.add_argument("--run_name", type=str, default=config.get("run_name", "baseline"))
    parser.add_argument("--use_manifest", action="store_true", default=bool(config.get("use_manifest", False)))
    return parser


def save_curves(history, out_path: Path):
    epochs = [x[0] for x in history]
    train_loss = [x[1] for x in history]
    train_acc = [x[2] for x in history]
    val_loss = [x[3] for x in history]
    val_acc = [x[4] for x in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)

    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="train_acc")
    axes[1].plot(epochs, val_acc, label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Acc")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--train_config", type=str, default="configs/train_config.json")
    pre_args, _ = pre_parser.parse_known_args()

    config = load_train_config(pre_args.train_config)
    parser = build_parser(config)
    args = parser.parse_args()

    if args.num_classes is None:
        raise ValueError("num_classes is required. Set it in train_config.json or pass --num_classes.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.use_manifest:
        train_loader, val_loader, classes = create_loaders_from_manifests(
            args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        train_loader, val_loader, classes = create_loaders(
            args.data_root,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
            num_workers=args.num_workers,
            seed=args.seed,
        )

    if args.num_classes != len(classes):
        print(f"[Warn] num_classes={args.num_classes}, discovered={len(classes)}. Using arg value.")

    dims = parse_int_tuple(args.dims)
    depths = parse_int_tuple(args.depths)
    if len(dims) != 4 or len(depths) != 4:
        raise ValueError("dims and depths must have 4 integers, e.g. 96,192,384,768 and 2,2,6,2")

    model = CNNFasterViT(
        num_classes=args.num_classes,
        stem_type=args.stem_type,
        stem_channels=args.stem_channels,
        dims=dims,
        depths=depths,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    save_dir = Path(args.save_dir) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        history.append((epoch, tr_loss, tr_acc, va_loss, va_acc))
        save_curves(history, save_dir / "loss_acc_curve.png")
        print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model": model.state_dict(), "classes": classes}, save_dir / "best.pt")

    with open(save_dir / "history.csv", "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
        for e, tl, ta, vl, va in history:
            f.write(f"{e},{tl:.6f},{ta:.6f},{vl:.6f},{va:.6f}\n")

    summary = {
        "run_name": args.run_name,
        "train_config": args.train_config,
        "seed": args.seed,
        "stem_type": args.stem_type,
        "stem_channels": args.stem_channels,
        "dims": dims,
        "depths": depths,
        "best_val_acc": best_acc,
        "epochs": args.epochs,
    }
    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Training done. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()

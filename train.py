import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from model import CNNFasterViT, PlainFasterViT, OfficialFasterViT, OfficialTimmModel
from utils import (
    set_seed,
    create_loaders,
    create_loaders_from_manifests,
    train_one_epoch,
    evaluate,
)


def parse_int_tuple(s):
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def parse_stride_pairs(s):
    pairs = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [int(x.strip()) for x in part.split(",") if x.strip()]
        if len(vals) != 2:
            raise ValueError(f"Each stride pair must be 'h,w', got: {part}")
        pairs.append((vals[0], vals[1]))
    return tuple(pairs)


def parse_float_tuple(s):
    return tuple(float(x.strip()) for x in s.split(",") if x.strip())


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
        choices=["repvgg", "mobileone", "ddb", "acnet", "nrcnn", "dirband"],
    )
    parser.add_argument("--stem_channels", type=int, default=config.get("stem_channels", 64))
    parser.add_argument("--model_type", type=str, default=config.get("model_type", "cnn_fastervit"),
                        choices=["cnn_fastervit", "plain_fastervit", "official_fastervit", "official_timm"])
    parser.add_argument("--dims", type=str, default=config.get("dims", "96,192,384,768"))
    parser.add_argument("--depths", type=str, default=config.get("depths", "2,2,6,2"))
    parser.add_argument("--num_classes", type=int, default=config.get("num_classes"))
    parser.add_argument("--in_channels", type=int, default=config.get("in_channels", 1))
    parser.add_argument("--use_dafa", action="store_true", default=bool(config.get("use_dafa", False)))
    parser.add_argument("--dafa_variant", type=str, default=config.get("dafa_variant", "basic"),
                        choices=["basic", "plus"])
    parser.add_argument("--dafa_stages", type=str, default=config.get("dafa_stages", "0,1,2,3"),
                        help="Comma-separated stage indices to apply DAFA, e.g. 0,1")
    parser.add_argument("--dafa_kernel_f", type=int, default=config.get("dafa_kernel_f", 7))
    parser.add_argument("--dafa_kernel_t", type=int, default=config.get("dafa_kernel_t", 5))
    parser.add_argument("--dafa_dilation_t", type=int, default=config.get("dafa_dilation_t", 2))
    parser.add_argument("--dafa_attn_dropout", type=float, default=config.get("dafa_attn_dropout", 0.1))
    parser.add_argument("--use_tf_adapt", action="store_true", default=bool(config.get("use_tf_adapt", False)))
    parser.add_argument("--tf_kernel_f", type=int, default=config.get("tf_kernel_f", 7))
    parser.add_argument("--tf_kernel_t", type=int, default=config.get("tf_kernel_t", 5))
    parser.add_argument(
        "--tf_adapt_stages",
        type=str,
        default=config.get("tf_adapt_stages", "0,1,2,3"),
        help="Comma-separated stage indices to use dual-axis mixer, e.g. 2,3",
    )
    parser.add_argument(
        "--tf_downsample_strides",
        type=str,
        default=config.get("tf_downsample_strides", "1,1;2,1;2,2"),
        help="Semicolon-separated stride pairs, e.g. 2,1;2,1;2,2",
    )
    parser.add_argument("--downsample_mode", type=str, default=config.get("downsample_mode", "standard"),
                        choices=["standard", "aa_res"])
    parser.add_argument("--mixer_use_reliability_gate", action="store_true",
                        default=bool(config.get("mixer_use_reliability_gate", True)))
    parser.add_argument("--mixer_use_layer_scale", action="store_true",
                        default=bool(config.get("mixer_use_layer_scale", True)))
    parser.add_argument("--mixer_layer_scale_init", type=float,
                        default=config.get("mixer_layer_scale_init", 1e-4))
    parser.add_argument("--ffn_type", type=str, default=config.get("ffn_type", "mlp"),
                        choices=["mlp", "res_ffn_lite"])
    parser.add_argument("--ffn_kernel_f", type=int, default=config.get("ffn_kernel_f", 3))
    parser.add_argument("--ffn_kernel_t", type=int, default=config.get("ffn_kernel_t", 3))
    parser.add_argument("--ffn_dropout", type=float, default=config.get("ffn_dropout", 0.0))
    parser.add_argument("--use_pgha", action="store_true", default=bool(config.get("use_pgha", False)))
    parser.add_argument("--pgha_reduction", type=int, default=config.get("pgha_reduction", 4))
    parser.add_argument("--pgha_prior_bands", type=str, default=config.get("pgha_prior_bands", "0.12,0.22,0.35"))
    parser.add_argument("--pgha_prior_sigma", type=float, default=config.get("pgha_prior_sigma", 0.04))
    parser.add_argument("--low_snr_preset", action="store_true", default=bool(config.get("low_snr_preset", False)),
                        help="Apply a robust training preset for low SNR runs.")
    parser.add_argument("--patch_size", type=int, default=config.get("patch_size", 4))
    parser.add_argument("--official_model_name", type=str, default=config.get("official_model_name", "faster_vit_0_224"))
    parser.add_argument("--official_input_size", type=int, default=config.get("official_input_size", 224))
    parser.add_argument("--save_dir", type=str, default=config.get("save_dir", "fig/run"))
    parser.add_argument("--run_name", type=str, default=config.get("run_name", "baseline"))
    parser.add_argument("--use_manifest", action="store_true", default=bool(config.get("use_manifest", False)))
    parser.add_argument("--label_smoothing", type=float, default=config.get("label_smoothing", 0.1))
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler", "cosine"),
                        choices=["none", "cosine"], help="LR scheduler type")
    parser.add_argument("--warmup_epochs", type=int, default=config.get("warmup_epochs", 5))
    parser.add_argument("--eta_min", type=float, default=config.get("eta_min", 1e-6))
    parser.add_argument("--early_stopping_patience", type=int,
                        default=config.get("early_stopping_patience", 15),
                        help="Stop if val_acc does not improve for N epochs (0=disabled)")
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

    if args.low_snr_preset:
        # Conservative schedule for noisy data and newly introduced modules.
        args.lr = min(args.lr, 2e-4)
        args.weight_decay = max(args.weight_decay, 5e-4)
        args.warmup_epochs = max(args.warmup_epochs, 10)
        args.label_smoothing = max(args.label_smoothing, 0.15)
        args.early_stopping_patience = max(args.early_stopping_patience, 20)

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
    dafa_stages = parse_int_tuple(args.dafa_stages)
    tf_adapt_stages = parse_int_tuple(args.tf_adapt_stages)
    tf_downsample_strides = parse_stride_pairs(args.tf_downsample_strides)
    pgha_prior_bands = parse_float_tuple(args.pgha_prior_bands)
    if len(dims) != 4 or len(depths) != 4:
        raise ValueError("dims and depths must have 4 integers, e.g. 96,192,384,768 and 2,2,6,2")
    if any(s < 0 or s > 3 for s in dafa_stages):
        raise ValueError(f"dafa_stages must be within [0,3], got {dafa_stages}")
    if any(s < 0 or s > 3 for s in tf_adapt_stages):
        raise ValueError(f"tf_adapt_stages must be within [0,3], got {tf_adapt_stages}")
    if len(tf_downsample_strides) != 3:
        raise ValueError(
            f"tf_downsample_strides must contain 3 pairs for 4-stage backbone, got {tf_downsample_strides}"
        )

    if args.model_type == "cnn_fastervit":
        model = CNNFasterViT(
            num_classes=args.num_classes,
            in_channels=args.in_channels,
            stem_type=args.stem_type,
            stem_channels=args.stem_channels,
            dims=dims,
            depths=depths,
            use_dafa=args.use_dafa,
            dafa_variant=args.dafa_variant,
            dafa_stages=dafa_stages,
            dafa_kernel_f=args.dafa_kernel_f,
            dafa_kernel_t=args.dafa_kernel_t,
            dafa_dilation_t=args.dafa_dilation_t,
            dafa_attn_dropout=args.dafa_attn_dropout,
            use_tf_adapt=args.use_tf_adapt,
            tf_kernel_f=args.tf_kernel_f,
            tf_kernel_t=args.tf_kernel_t,
            tf_adapt_stages=tf_adapt_stages,
            tf_downsample_strides=tf_downsample_strides,
            downsample_mode=args.downsample_mode,
            mixer_use_reliability_gate=args.mixer_use_reliability_gate,
            mixer_use_layer_scale=args.mixer_use_layer_scale,
            mixer_layer_scale_init=args.mixer_layer_scale_init,
            ffn_type=args.ffn_type,
            ffn_kernel_f=args.ffn_kernel_f,
            ffn_kernel_t=args.ffn_kernel_t,
            ffn_dropout=args.ffn_dropout,
            use_pgha=args.use_pgha,
            pgha_reduction=args.pgha_reduction,
            pgha_prior_bands=pgha_prior_bands,
            pgha_prior_sigma=args.pgha_prior_sigma,
        ).to(device)
    else:
        if args.model_type == "plain_fastervit":
            model = PlainFasterViT(
                num_classes=args.num_classes,
                in_channels=args.in_channels,
                dims=dims,
                depths=depths,
                patch_size=args.patch_size,
                use_dafa=args.use_dafa,
                dafa_variant=args.dafa_variant,
                dafa_stages=dafa_stages,
                dafa_kernel_f=args.dafa_kernel_f,
                dafa_kernel_t=args.dafa_kernel_t,
                dafa_dilation_t=args.dafa_dilation_t,
                dafa_attn_dropout=args.dafa_attn_dropout,
                use_tf_adapt=args.use_tf_adapt,
                tf_kernel_f=args.tf_kernel_f,
                tf_kernel_t=args.tf_kernel_t,
                tf_adapt_stages=tf_adapt_stages,
                tf_downsample_strides=tf_downsample_strides,
                downsample_mode=args.downsample_mode,
                mixer_use_reliability_gate=args.mixer_use_reliability_gate,
                mixer_use_layer_scale=args.mixer_use_layer_scale,
                mixer_layer_scale_init=args.mixer_layer_scale_init,
                ffn_type=args.ffn_type,
                ffn_kernel_f=args.ffn_kernel_f,
                ffn_kernel_t=args.ffn_kernel_t,
                ffn_dropout=args.ffn_dropout,
                use_pgha=args.use_pgha,
                pgha_reduction=args.pgha_reduction,
                pgha_prior_bands=pgha_prior_bands,
                pgha_prior_sigma=args.pgha_prior_sigma,
            ).to(device)
        else:
            if args.model_type == "official_fastervit":
                model = OfficialFasterViT(
                    num_classes=args.num_classes,
                    in_channels=args.in_channels,
                    model_name=args.official_model_name,
                    input_size=args.official_input_size,
                ).to(device)
            else:
                model = OfficialTimmModel(
                    num_classes=args.num_classes,
                    in_channels=args.in_channels,
                    model_name=args.official_model_name,
                    input_size=args.official_input_size,
                ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # LR scheduler: linear warmup -> cosine annealing
    scheduler = None
    if args.scheduler == "cosine":
        warmup_epochs = min(args.warmup_epochs, args.epochs)
        cosine_epochs = max(args.epochs - warmup_epochs, 1)
        warmup_sched = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
        cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=args.eta_min)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                                 milestones=[warmup_epochs])

    save_dir = Path(args.save_dir) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        history.append((epoch, tr_loss, tr_acc, va_loss, va_acc))
        save_curves(history, save_dir / "loss_acc_curve.png")
        print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"| val_loss={va_loss:.4f} val_acc={va_acc:.4f} | lr={current_lr:.2e}")

        if va_acc > best_acc:
            best_acc = va_acc
            no_improve = 0
            torch.save({"model": model.state_dict(), "classes": classes}, save_dir / "best.pt")
        else:
            no_improve += 1

        # Early stopping
        if args.early_stopping_patience > 0 and no_improve >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {no_improve} epochs)")
            break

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
        "model_type": args.model_type,
        "patch_size": args.patch_size,
        "official_model_name": args.official_model_name,
        "official_input_size": args.official_input_size,
        "in_channels": args.in_channels,
        "use_dafa": args.use_dafa,
        "dafa_variant": args.dafa_variant,
        "dafa_stages": dafa_stages,
        "dafa_kernel_f": args.dafa_kernel_f,
        "dafa_kernel_t": args.dafa_kernel_t,
        "dafa_dilation_t": args.dafa_dilation_t,
        "dafa_attn_dropout": args.dafa_attn_dropout,
        "use_tf_adapt": args.use_tf_adapt,
        "tf_kernel_f": args.tf_kernel_f,
        "tf_kernel_t": args.tf_kernel_t,
        "tf_adapt_stages": tf_adapt_stages,
        "tf_downsample_strides": tf_downsample_strides,
        "downsample_mode": args.downsample_mode,
        "mixer_use_reliability_gate": args.mixer_use_reliability_gate,
        "mixer_use_layer_scale": args.mixer_use_layer_scale,
        "mixer_layer_scale_init": args.mixer_layer_scale_init,
        "ffn_type": args.ffn_type,
        "ffn_kernel_f": args.ffn_kernel_f,
        "ffn_kernel_t": args.ffn_kernel_t,
        "ffn_dropout": args.ffn_dropout,
        "use_pgha": args.use_pgha,
        "pgha_reduction": args.pgha_reduction,
        "pgha_prior_bands": pgha_prior_bands,
        "pgha_prior_sigma": args.pgha_prior_sigma,
        "low_snr_preset": args.low_snr_preset,
        "dims": dims,
        "depths": depths,
        "best_val_acc": best_acc,
        "epochs_ran": len(history),
        "epochs_total": args.epochs,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "label_smoothing": args.label_smoothing,
        "early_stopping_patience": args.early_stopping_patience,
    }
    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Training done. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()

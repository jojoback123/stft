import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from model import DBAxialFormerV2
from utils import (
    set_seed,
    create_loaders,
    create_loaders_from_manifests,
    create_test_loader_from_manifests,
    TimeFreqSpecAugment,
    MixupCutMix,
    train_one_epoch,
    evaluate,
    evaluate_with_details,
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


def parse_str_tuple(s):
    return tuple(x.strip() for x in str(s).split(",") if x.strip())


def _get_train_labels(dataset):
    if hasattr(dataset, "labels"):
        return [int(x) for x in dataset.labels]
    if hasattr(dataset, "rows"):
        return [int(r["label"]) for r in dataset.rows]
    raise ValueError("Unsupported dataset type for confusion sampler")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if not v.dtype.is_floating_point:
                v.copy_(msd[k])
            else:
                v.mul_(self.decay).add_(msd[k], alpha=1.0 - self.decay)


def resolve_model_type(model_type: str, model_name: str) -> str:
    if model_name is None or str(model_name).strip() == "":
        return model_type
    name = str(model_name).strip().lower()
    alias = {
        "db_axialformer": "db_axialformer",
    }
    if name not in alias:
        raise ValueError(f"Unsupported model_name={model_name}. Supported: {sorted(alias.keys())}")
    return alias[name]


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
                        choices=["cnn_fastervit", "plain_fastervit", "official_fastervit", "official_timm", "db_axialformer"])
    parser.add_argument("--model_name", type=str, default=config.get("model_name", ""),
                        help="Optional alias to switch model family, e.g. cnn_transformer or db_axialformer.")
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
    parser.add_argument("--axial_heads", type=str, default=config.get("axial_heads", "2,4,8,16"))
    parser.add_argument(
        "--axial_version",
        type=str,
        default=str(config.get("axial_version", "v2")),
        choices=["v1", "v2"],
        help="Choose db_axialformer implementation: v1 (original axial) or v2 (new experimental line).",
    )
    parser.add_argument("--axial_mlp_ratio", type=float, default=config.get("axial_mlp_ratio", 4.0))
    parser.add_argument("--axial_drop_path_rate", type=float, default=config.get("axial_drop_path_rate", 0.1))
    parser.add_argument("--axial_qkv_bias", action="store_true", default=bool(config.get("axial_qkv_bias", True)))
    parser.add_argument("--axial_attn_drop", type=float, default=config.get("axial_attn_drop", 0.0))
    parser.add_argument("--axial_proj_drop", type=float, default=config.get("axial_proj_drop", 0.0))
    parser.add_argument(
        "--axial_window_sizes",
        type=str,
        default=config.get("axial_window_sizes", "8,8;8,8;8,4;8,4"),
        help="Semicolon-separated stage window sizes (wf,wt), e.g. 8,8;8,8;8,4;8,4",
    )
    parser.add_argument(
        "--axial_time_shift_only",
        action="store_true",
        default=bool(config.get("axial_time_shift_only", True)),
        help="Use shifted windows only along time axis (recommended baseline).",
    )
    parser.add_argument(
        "--axial_tf_shift_stages",
        type=str,
        default=str(config.get("axial_tf_shift_stages", "")),
        help="Stage indices that use freq+time shift even when axial_time_shift_only=True, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_cross_shaped_stages",
        type=str,
        default=str(config.get("axial_cross_shaped_stages", "")),
        help="Stage indices that alternate (wf,wt)<->(wt,wf) across blocks, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_hybrid_attn_stages",
        type=str,
        default=str(config.get("axial_hybrid_attn_stages", "")),
        help="Stage indices using hybrid local+strip attention, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_cswin_attn_stages",
        type=str,
        default=str(config.get("axial_cswin_attn_stages", "")),
        help="Stage indices using pure CSWin strip attention, e.g. 0,1,2,3",
    )
    parser.add_argument(
        "--axial_cswin_tf_attn_stages",
        type=str,
        default=str(config.get("axial_cswin_tf_attn_stages", "")),
        help="Stage indices using TF-aware CSWin strips, e.g. 0,1,2,3",
    )
    parser.add_argument(
        "--axial_cswin_tf_freq_window_sizes",
        type=str,
        default=str(config.get("axial_cswin_tf_freq_window_sizes", "64,8;64,8;64,4;64,4")),
        help="Freq-strip window sizes per stage (wf,wt), e.g. 64,8;64,8;64,4;64,4",
    )
    parser.add_argument(
        "--axial_cswin_tf_time_window_sizes",
        type=str,
        default=str(config.get("axial_cswin_tf_time_window_sizes", "16,33;16,33;8,17;8,17")),
        help="Time-strip window sizes per stage (wf,wt), e.g. 16,33;16,33;8,17;8,17",
    )
    parser.add_argument(
        "--axial_cswin_tf_freq_head_ratio",
        type=float,
        default=float(config.get("axial_cswin_tf_freq_head_ratio", 0.75)),
        help="Head ratio allocated to freq-strip branch in CSWin-TF.",
    )
    parser.add_argument(
        "--axial_cswin_tf_freq_gate_init",
        type=float,
        default=float(config.get("axial_cswin_tf_freq_gate_init", 1.0)),
        help="Initial residual gate of CSWin-TF freq-strip branch.",
    )
    parser.add_argument(
        "--axial_cswin_tf_time_gate_init",
        type=float,
        default=float(config.get("axial_cswin_tf_time_gate_init", 0.33)),
        help="Initial residual gate of CSWin-TF time-strip branch.",
    )
    parser.add_argument(
        "--axial_hybrid_strip_ratio",
        type=float,
        default=float(config.get("axial_hybrid_strip_ratio", 0.5)),
        help="Channel ratio used by strip attention branches in hybrid block.",
    )
    parser.add_argument(
        "--axial_hybrid_strip_heads",
        type=int,
        default=int(config.get("axial_hybrid_strip_heads", 2)),
        help="Head count for each strip branch in hybrid block.",
    )
    parser.add_argument(
        "--axial_multiscale_window_stages",
        type=str,
        default=str(config.get("axial_multiscale_window_stages", "")),
        help="Stage indices using multiscale TF-window branch, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_aux_window_sizes",
        type=str,
        default=str(config.get("axial_aux_window_sizes", "8,4;8,4;16,2;16,2")),
        help="Aux window size per stage for multiscale branch, e.g. 8,4;8,4;16,2;16,2",
    )
    parser.add_argument(
        "--axial_aux_window_ratio",
        type=float,
        default=float(config.get("axial_aux_window_ratio", 0.5)),
        help="Channel ratio for multiscale auxiliary branch.",
    )
    parser.add_argument(
        "--axial_aux_window_heads",
        type=int,
        default=int(config.get("axial_aux_window_heads", 2)),
        help="Head count for multiscale auxiliary branch.",
    )
    parser.add_argument(
        "--axial_freq_bias_stages",
        type=str,
        default=str(config.get("axial_freq_bias_stages", "")),
        help="Stage indices enabling learnable frequency bias in attention logits, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_freq_bias_max_bins",
        type=int,
        default=int(config.get("axial_freq_bias_max_bins", 256)),
        help="Frequency bias table size for interpolation.",
    )
    parser.add_argument(
        "--axial_pad_freq_to",
        type=int,
        default=int(config.get("axial_pad_freq_to", 0)),
        help="Pad/crop frequency bins to fixed size after backbone projection. <=0 disables.",
    )
    parser.add_argument(
        "--axial_freq_axial_stages",
        type=str,
        default=str(config.get("axial_freq_axial_stages", "")),
        help="Stage indices enabling global frequency-axial attention, e.g. 2,3",
    )
    parser.add_argument(
        "--axial_time_axial_stages",
        type=str,
        default=str(config.get("axial_time_axial_stages", "")),
        help="Stage indices enabling global time-axial attention, e.g. 3",
    )
    parser.add_argument(
        "--axial_freq_axial_gate_init",
        type=float,
        default=float(config.get("axial_freq_axial_gate_init", 0.6)),
        help="Initial residual gate for freq-axial branch.",
    )
    parser.add_argument(
        "--axial_time_axial_gate_init",
        type=float,
        default=float(config.get("axial_time_axial_gate_init", 0.1)),
        help="Initial residual gate for time-axial branch.",
    )
    parser.add_argument(
        "--use_stage_channel_gate",
        action="store_true",
        default=bool(config.get("use_stage_channel_gate", True)),
        help="Enable lightweight stage-level global channel gate.",
    )
    parser.add_argument("--mlp_use_dwconv", action="store_true", default=bool(config.get("mlp_use_dwconv", False)))
    parser.add_argument("--mlp_dw_kernel_size", type=int, default=int(config.get("mlp_dw_kernel_size", 3)))
    parser.add_argument("--mlp_dwconv_stages", type=str, default=str(config.get("mlp_dwconv_stages", "0,1,2,3")))
    parser.add_argument("--use_confusion_sampler", action="store_true", default=bool(config.get("use_confusion_sampler", False)))
    parser.add_argument(
        "--confusion_focus_classes",
        type=str,
        default=str(config.get("confusion_focus_classes", "K001,KA07")),
        help="Comma-separated class names to upweight in sampler",
    )
    parser.add_argument(
        "--confusion_focus_weight",
        type=float,
        default=float(config.get("confusion_focus_weight", 2.0)),
        help="Sampling weight multiplier for focus classes",
    )
    parser.add_argument("--use_band_selection", action="store_true", default=bool(config.get("use_band_selection", True)))
    parser.add_argument("--use_stem_antialias", action="store_true", default=bool(config.get("use_stem_antialias", True)))
    parser.add_argument(
        "--axial_stem_type",
        type=str,
        default=str(config.get("axial_stem_type", "directional")),
        choices=["directional", "none"],
        help="Stem type for db_axialformer: directional CNN stem or none(simple projection).",
    )
    parser.add_argument(
        "--stem_hidden_ratio",
        type=float,
        default=float(config.get("stem_hidden_ratio", 0.5)),
        help="Hidden channel ratio in stem pre block relative to stem_channels.",
    )
    parser.add_argument(
        "--stem_use_fuse_residual",
        action="store_true",
        default=bool(config.get("stem_use_fuse_residual", False)),
        help="Use residual shortcut around stem branch fusion.",
    )
    parser.add_argument(
        "--band_selection_residual_scale",
        type=float,
        default=float(config.get("band_selection_residual_scale", 0.0)),
        help="Residual scale for band selection gating. 0.0 means pure multiplicative gate.",
    )
    parser.add_argument("--axial_stage_strides", type=str, default=config.get("axial_stage_strides", "2,1;2,2;1,1"))
    parser.add_argument(
        "--print_stage_shapes",
        action="store_true",
        default=bool(config.get("print_stage_shapes", False)),
        help="Print F,T resolution changes once in model forward.",
    )
    parser.add_argument("--save_dir", type=str, default=config.get("save_dir", "fig/run"))
    parser.add_argument("--run_name", type=str, default=config.get("run_name", "baseline"))
    parser.add_argument("--use_manifest", action="store_true", default=bool(config.get("use_manifest", False)))
    parser.add_argument("--use_specaug", action="store_true", default=bool(config.get("use_specaug", False)))
    parser.add_argument("--specaug_p", type=float, default=config.get("specaug_p", 0.5))
    parser.add_argument("--specaug_freq_mask_param", type=int, default=config.get("specaug_freq_mask_param", 16))
    parser.add_argument("--specaug_time_mask_param", type=int, default=config.get("specaug_time_mask_param", 6))
    parser.add_argument("--specaug_num_freq_masks", type=int, default=config.get("specaug_num_freq_masks", 2))
    parser.add_argument("--specaug_num_time_masks", type=int, default=config.get("specaug_num_time_masks", 2))
    parser.add_argument("--label_smoothing", type=float, default=config.get("label_smoothing", 0.1))
    parser.add_argument("--use_ema", action="store_true", default=bool(config.get("use_ema", False)))
    parser.add_argument("--ema_decay", type=float, default=config.get("ema_decay", 0.999))
    parser.add_argument("--scheduler", type=str, default=config.get("scheduler", "cosine"),
                        choices=["none", "cosine"], help="LR scheduler type")
    parser.add_argument("--warmup_epochs", type=int, default=config.get("warmup_epochs", 5))
    parser.add_argument("--eta_min", type=float, default=config.get("eta_min", 1e-6))
    parser.add_argument("--early_stopping_patience", type=int,
                        default=config.get("early_stopping_patience", 15),
                        help="Stop if val_acc does not improve for N epochs (0=disabled)")
    parser.add_argument("--use_mixup", action="store_true", default=bool(config.get("use_mixup", False)),
                        help="Enable Mixup/CutMix batch augmentation.")
    parser.add_argument("--mixup_alpha", type=float, default=config.get("mixup_alpha", 0.4))
    parser.add_argument("--cutmix_alpha", type=float, default=config.get("cutmix_alpha", 1.0))
    parser.add_argument("--mixup_prob", type=float, default=config.get("mixup_prob", 0.5))
    parser.add_argument("--mixup_switch_prob", type=float, default=config.get("mixup_switch_prob", 0.5))
    parser.add_argument("--head_dropout", type=float, default=config.get("head_dropout", 0.0))
    parser.add_argument("--use_gem_pool", action="store_true", default=bool(config.get("use_gem_pool", False)))
    parser.add_argument("--gem_p_init", type=float, default=config.get("gem_p_init", 3.0))
    parser.add_argument("--use_multiscale_pool", action="store_true",
                        default=bool(config.get("use_multiscale_pool", False)))
    parser.add_argument("--resume_from", type=str, default=config.get("resume_from", ""),
                        help="Path to checkpoint (best.pt) to resume/finetune from.")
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

    train_transform = None
    if args.use_specaug:
        train_transform = TimeFreqSpecAugment(
            freq_mask_param=args.specaug_freq_mask_param,
            time_mask_param=args.specaug_time_mask_param,
            num_freq_masks=args.specaug_num_freq_masks,
            num_time_masks=args.specaug_num_time_masks,
            p=args.specaug_p,
        )

    if args.use_manifest:
        train_loader, val_loader, classes = create_loaders_from_manifests(
            args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            train_transform=train_transform,
        )
    else:
        train_loader, val_loader, classes = create_loaders(
            args.data_root,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
            num_workers=args.num_workers,
            seed=args.seed,
            train_transform=train_transform,
        )

    if args.num_classes != len(classes):
        print(f"[Warn] num_classes={args.num_classes}, discovered={len(classes)}. Using arg value.")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    if args.use_confusion_sampler:
        focus_classes = parse_str_tuple(args.confusion_focus_classes)
        if not focus_classes:
            raise ValueError("use_confusion_sampler=True requires non-empty confusion_focus_classes")
        unknown = [c for c in focus_classes if c not in class_to_idx]
        if unknown:
            raise ValueError(f"Unknown confusion_focus_classes={unknown}, known={classes}")
        if args.confusion_focus_weight <= 1.0:
            raise ValueError("confusion_focus_weight must be > 1.0")

        labels = _get_train_labels(train_loader.dataset)
        focus_idx_set = {class_to_idx[c] for c in focus_classes}
        sample_weights = [
            float(args.confusion_focus_weight if y in focus_idx_set else 1.0)
            for y in labels
        ]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_loader.dataset,
            batch_size=train_loader.batch_size,
            sampler=sampler,
            num_workers=train_loader.num_workers,
            collate_fn=train_loader.collate_fn,
            pin_memory=train_loader.pin_memory,
            drop_last=train_loader.drop_last,
        )
        print(
            f"[ConfusionSampler] focus_classes={focus_classes}, weight={args.confusion_focus_weight}, "
            f"samples={len(sample_weights)}"
        )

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

    effective_model_type = resolve_model_type(args.model_type, args.model_name)
    heads = parse_int_tuple(args.axial_heads)
    axial_tf_shift_stages = parse_int_tuple(args.axial_tf_shift_stages)
    axial_cross_shaped_stages = parse_int_tuple(args.axial_cross_shaped_stages)
    axial_hybrid_attn_stages = parse_int_tuple(args.axial_hybrid_attn_stages)
    axial_cswin_attn_stages = parse_int_tuple(args.axial_cswin_attn_stages)
    axial_cswin_tf_attn_stages = parse_int_tuple(args.axial_cswin_tf_attn_stages)
    axial_multiscale_window_stages = parse_int_tuple(args.axial_multiscale_window_stages)
    axial_freq_bias_stages = parse_int_tuple(args.axial_freq_bias_stages)
    axial_freq_axial_stages = parse_int_tuple(args.axial_freq_axial_stages)
    axial_time_axial_stages = parse_int_tuple(args.axial_time_axial_stages)
    mlp_dwconv_stages = parse_int_tuple(args.mlp_dwconv_stages)
    axial_stage_strides = parse_stride_pairs(args.axial_stage_strides)
    axial_window_sizes = parse_stride_pairs(args.axial_window_sizes)
    axial_aux_window_sizes = parse_stride_pairs(args.axial_aux_window_sizes)
    axial_cswin_tf_freq_window_sizes = parse_stride_pairs(args.axial_cswin_tf_freq_window_sizes)
    axial_cswin_tf_time_window_sizes = parse_stride_pairs(args.axial_cswin_tf_time_window_sizes)
    if len(heads) != 4:
        raise ValueError(f"axial_heads must have 4 integers, got {heads}")
    if len(axial_stage_strides) != 3:
        raise ValueError(f"axial_stage_strides must have 3 pairs for 4 stages, got {axial_stage_strides}")
    if len(axial_window_sizes) != 4:
        raise ValueError(f"axial_window_sizes must have 4 pairs for 4 stages, got {axial_window_sizes}")
    if len(axial_aux_window_sizes) != 4:
        raise ValueError(f"axial_aux_window_sizes must have 4 pairs for 4 stages, got {axial_aux_window_sizes}")
    if len(axial_cswin_tf_freq_window_sizes) != 4:
        raise ValueError(
            f"axial_cswin_tf_freq_window_sizes must have 4 pairs for 4 stages, got {axial_cswin_tf_freq_window_sizes}"
        )
    if len(axial_cswin_tf_time_window_sizes) != 4:
        raise ValueError(
            f"axial_cswin_tf_time_window_sizes must have 4 pairs for 4 stages, got {axial_cswin_tf_time_window_sizes}"
        )
    if any(s < 0 or s > 3 for s in axial_tf_shift_stages):
        raise ValueError(f"axial_tf_shift_stages must be within [0,3], got {axial_tf_shift_stages}")
    if any(s < 0 or s > 3 for s in axial_cross_shaped_stages):
        raise ValueError(f"axial_cross_shaped_stages must be within [0,3], got {axial_cross_shaped_stages}")
    if any(s < 0 or s > 3 for s in axial_hybrid_attn_stages):
        raise ValueError(f"axial_hybrid_attn_stages must be within [0,3], got {axial_hybrid_attn_stages}")
    if any(s < 0 or s > 3 for s in axial_cswin_attn_stages):
        raise ValueError(f"axial_cswin_attn_stages must be within [0,3], got {axial_cswin_attn_stages}")
    if any(s < 0 or s > 3 for s in axial_cswin_tf_attn_stages):
        raise ValueError(f"axial_cswin_tf_attn_stages must be within [0,3], got {axial_cswin_tf_attn_stages}")
    if any(s < 0 or s > 3 for s in axial_multiscale_window_stages):
        raise ValueError(
            f"axial_multiscale_window_stages must be within [0,3], got {axial_multiscale_window_stages}"
        )
    if any(s < 0 or s > 3 for s in axial_freq_bias_stages):
        raise ValueError(f"axial_freq_bias_stages must be within [0,3], got {axial_freq_bias_stages}")
    if any(s < 0 or s > 3 for s in axial_freq_axial_stages):
        raise ValueError(f"axial_freq_axial_stages must be within [0,3], got {axial_freq_axial_stages}")
    if any(s < 0 or s > 3 for s in axial_time_axial_stages):
        raise ValueError(f"axial_time_axial_stages must be within [0,3], got {axial_time_axial_stages}")
    if args.axial_hybrid_strip_ratio <= 0.0:
        raise ValueError(f"axial_hybrid_strip_ratio must be > 0, got {args.axial_hybrid_strip_ratio}")
    if not (0.0 < args.axial_cswin_tf_freq_head_ratio < 1.0):
        raise ValueError(
            f"axial_cswin_tf_freq_head_ratio must be in (0,1), got {args.axial_cswin_tf_freq_head_ratio}"
        )
    if args.axial_hybrid_strip_heads < 1:
        raise ValueError(f"axial_hybrid_strip_heads must be >=1, got {args.axial_hybrid_strip_heads}")
    if args.axial_aux_window_ratio <= 0.0:
        raise ValueError(f"axial_aux_window_ratio must be > 0, got {args.axial_aux_window_ratio}")
    if args.axial_aux_window_heads < 1:
        raise ValueError(f"axial_aux_window_heads must be >=1, got {args.axial_aux_window_heads}")
    if args.axial_freq_bias_max_bins < 2:
        raise ValueError(f"axial_freq_bias_max_bins must be >=2, got {args.axial_freq_bias_max_bins}")
    if any(s < 0 or s > 3 for s in mlp_dwconv_stages):
        raise ValueError(f"mlp_dwconv_stages must be within [0,3], got {mlp_dwconv_stages}")

    model = DBAxialFormerV2(
        num_classes=args.num_classes,
        in_channels=args.in_channels,
        stem_channels=args.stem_channels,
        axial_stem_type=args.axial_stem_type,
        stem_use_fuse_residual=args.stem_use_fuse_residual,
        stem_hidden_ratio=args.stem_hidden_ratio,
        band_selection_residual_scale=args.band_selection_residual_scale,
        dims=dims,
        depths=depths,
        heads=heads,
        mlp_ratio=args.axial_mlp_ratio,
        drop_path_rate=args.axial_drop_path_rate,
        axial_qkv_bias=args.axial_qkv_bias,
        axial_attn_drop=args.axial_attn_drop,
        axial_proj_drop=args.axial_proj_drop,
        axial_window_sizes=axial_window_sizes,
        axial_time_shift_only=args.axial_time_shift_only,
        axial_tf_shift_stages=axial_tf_shift_stages,
        axial_cross_shaped_stages=axial_cross_shaped_stages,
        axial_hybrid_attn_stages=axial_hybrid_attn_stages,
        axial_cswin_attn_stages=axial_cswin_attn_stages,
        axial_cswin_tf_attn_stages=axial_cswin_tf_attn_stages,
        axial_cswin_tf_freq_window_sizes=axial_cswin_tf_freq_window_sizes,
        axial_cswin_tf_time_window_sizes=axial_cswin_tf_time_window_sizes,
        axial_cswin_tf_freq_head_ratio=args.axial_cswin_tf_freq_head_ratio,
        axial_cswin_tf_freq_gate_init=args.axial_cswin_tf_freq_gate_init,
        axial_cswin_tf_time_gate_init=args.axial_cswin_tf_time_gate_init,
        axial_freq_axial_stages=axial_freq_axial_stages,
        axial_time_axial_stages=axial_time_axial_stages,
        axial_freq_axial_gate_init=args.axial_freq_axial_gate_init,
        axial_time_axial_gate_init=args.axial_time_axial_gate_init,
        axial_hybrid_strip_ratio=args.axial_hybrid_strip_ratio,
        axial_hybrid_strip_heads=args.axial_hybrid_strip_heads,
        axial_multiscale_window_stages=axial_multiscale_window_stages,
        axial_aux_window_sizes=axial_aux_window_sizes,
        axial_aux_window_ratio=args.axial_aux_window_ratio,
        axial_aux_window_heads=args.axial_aux_window_heads,
        axial_freq_bias_stages=axial_freq_bias_stages,
        axial_freq_bias_max_bins=args.axial_freq_bias_max_bins,
        axial_pad_freq_to=args.axial_pad_freq_to,
        use_stage_channel_gate=args.use_stage_channel_gate,
        mlp_use_dwconv=args.mlp_use_dwconv,
        mlp_dw_kernel_size=args.mlp_dw_kernel_size,
        mlp_dwconv_stages=mlp_dwconv_stages,
        use_band_selection=args.use_band_selection,
        use_stem_antialias=args.use_stem_antialias,
        stage_strides=axial_stage_strides,
        print_stage_shapes=args.print_stage_shapes,
        head_dropout=args.head_dropout,
        use_gem_pool=args.use_gem_pool,
        gem_p_init=args.gem_p_init,
        use_multiscale_pool=args.use_multiscale_pool,
    ).to(device)
    total_params = count_parameters(model)
    print(f"Model: {effective_model_type} | Params: {total_params:,}")

    if args.resume_from and Path(args.resume_from).exists():
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[Resume] Loaded weights from {args.resume_from}")

    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None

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

    mixup_fn = None
    if args.use_mixup:
        mixup_fn = MixupCutMix(
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob,
        )
        print(f"[MixupCutMix] alpha_mix={args.mixup_alpha}, alpha_cut={args.cutmix_alpha}, "
              f"prob={args.mixup_prob}, switch={args.mixup_switch_prob}")

    save_dir = Path(args.save_dir) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, ema=ema, mixup_fn=mixup_fn)
        eval_model = ema.ema if ema is not None else model
        va_loss, va_acc = evaluate(eval_model, val_loader, criterion, device)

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
            best_state = ema.ema.state_dict() if ema is not None else model.state_dict()
            torch.save({"model": best_state, "classes": classes, "used_ema": bool(ema is not None)}, save_dir / "best.pt")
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

    test_metrics = None
    best_ckpt = save_dir / "best.pt"
    if args.use_manifest:
        test_loader, test_classes = create_test_loader_from_manifests(
            args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        if test_loader is None:
            print("[Info] test_manifest.csv not found, skip test evaluation.")
        else:
            if best_ckpt.exists():
                ckpt = torch.load(best_ckpt, map_location=device)
                model.load_state_dict(ckpt["model"])
            eval_model = model.eval()
            test_metrics = evaluate_with_details(
                eval_model,
                test_loader,
                criterion,
                device,
                classes=test_classes if test_classes else classes,
            )
            with open(save_dir / "test_summary.json", "w", encoding="utf-8") as f:
                json.dump(test_metrics, f, ensure_ascii=False, indent=2)
            print(
                f"Test done. test_loss={test_metrics['test_loss']:.4f} "
                f"test_acc={test_metrics['test_acc']:.4f}"
            )
    else:
        print("[Info] use_manifest=False, skip auto test evaluation.")

    summary = {
        "run_name": args.run_name,
        "train_config": args.train_config,
        "seed": args.seed,
        "stem_type": args.stem_type,
        "stem_channels": args.stem_channels,
        "model_type": args.model_type,
        "model_name": args.model_name,
        "effective_model_type": effective_model_type,
        "patch_size": args.patch_size,
        "official_model_name": args.official_model_name,
        "official_input_size": args.official_input_size,
        "axial_heads": heads,
        "axial_version": args.axial_version,
        "axial_mlp_ratio": args.axial_mlp_ratio,
        "axial_drop_path_rate": args.axial_drop_path_rate,
        "axial_qkv_bias": args.axial_qkv_bias,
        "axial_attn_drop": args.axial_attn_drop,
        "axial_proj_drop": args.axial_proj_drop,
        "axial_window_sizes": axial_window_sizes,
        "axial_time_shift_only": args.axial_time_shift_only,
        "axial_tf_shift_stages": axial_tf_shift_stages,
        "axial_cross_shaped_stages": axial_cross_shaped_stages,
        "axial_hybrid_attn_stages": axial_hybrid_attn_stages,
        "axial_cswin_attn_stages": axial_cswin_attn_stages,
        "axial_cswin_tf_attn_stages": axial_cswin_tf_attn_stages,
        "axial_cswin_tf_freq_window_sizes": axial_cswin_tf_freq_window_sizes,
        "axial_cswin_tf_time_window_sizes": axial_cswin_tf_time_window_sizes,
        "axial_cswin_tf_freq_head_ratio": args.axial_cswin_tf_freq_head_ratio,
        "axial_cswin_tf_freq_gate_init": args.axial_cswin_tf_freq_gate_init,
        "axial_cswin_tf_time_gate_init": args.axial_cswin_tf_time_gate_init,
        "axial_hybrid_strip_ratio": args.axial_hybrid_strip_ratio,
        "axial_hybrid_strip_heads": args.axial_hybrid_strip_heads,
        "axial_multiscale_window_stages": axial_multiscale_window_stages,
        "axial_aux_window_sizes": axial_aux_window_sizes,
        "axial_aux_window_ratio": args.axial_aux_window_ratio,
        "axial_aux_window_heads": args.axial_aux_window_heads,
        "axial_freq_bias_stages": axial_freq_bias_stages,
        "axial_freq_bias_max_bins": args.axial_freq_bias_max_bins,
        "axial_pad_freq_to": args.axial_pad_freq_to,
        "axial_freq_axial_stages": axial_freq_axial_stages,
        "axial_time_axial_stages": axial_time_axial_stages,
        "axial_freq_axial_gate_init": args.axial_freq_axial_gate_init,
        "axial_time_axial_gate_init": args.axial_time_axial_gate_init,
        "use_stage_channel_gate": args.use_stage_channel_gate,
        "mlp_use_dwconv": args.mlp_use_dwconv,
        "mlp_dw_kernel_size": args.mlp_dw_kernel_size,
        "mlp_dwconv_stages": mlp_dwconv_stages,
        "use_confusion_sampler": args.use_confusion_sampler,
        "confusion_focus_classes": parse_str_tuple(args.confusion_focus_classes),
        "confusion_focus_weight": args.confusion_focus_weight,
        "use_band_selection": args.use_band_selection,
        "use_stem_antialias": args.use_stem_antialias,
        "axial_stem_type": args.axial_stem_type,
        "stem_hidden_ratio": args.stem_hidden_ratio,
        "stem_use_fuse_residual": args.stem_use_fuse_residual,
        "band_selection_residual_scale": args.band_selection_residual_scale,
        "axial_stage_strides": axial_stage_strides,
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
        "print_stage_shapes": args.print_stage_shapes,
        "total_params": total_params,
        "best_val_acc": best_acc,
        "epochs_ran": len(history),
        "epochs_total": args.epochs,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "label_smoothing": args.label_smoothing,
        "use_ema": args.use_ema,
        "ema_decay": args.ema_decay,
        "use_specaug": args.use_specaug,
        "specaug_p": args.specaug_p,
        "specaug_freq_mask_param": args.specaug_freq_mask_param,
        "specaug_time_mask_param": args.specaug_time_mask_param,
        "specaug_num_freq_masks": args.specaug_num_freq_masks,
        "specaug_num_time_masks": args.specaug_num_time_masks,
        "early_stopping_patience": args.early_stopping_patience,
        "use_mixup": args.use_mixup,
        "mixup_alpha": args.mixup_alpha,
        "cutmix_alpha": args.cutmix_alpha,
        "mixup_prob": args.mixup_prob,
        "mixup_switch_prob": args.mixup_switch_prob,
        "head_dropout": args.head_dropout,
        "use_gem_pool": args.use_gem_pool,
        "gem_p_init": args.gem_p_init,
        "use_multiscale_pool": args.use_multiscale_pool,
    }
    if test_metrics is not None:
        summary["test_loss"] = test_metrics["test_loss"]
        summary["test_acc"] = test_metrics["test_acc"]
        summary["test_samples"] = test_metrics["num_samples"]

    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Training done. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()

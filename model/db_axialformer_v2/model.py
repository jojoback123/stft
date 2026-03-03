from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import HierarchicalAxialBackbone
from .stem import BandSelection, DirectionalStem, SimplePatchStem


class GeM(nn.Module):
    """Generalized Mean Pooling: (mean(x^p))^(1/p) with learnable p."""

    def __init__(self, p_init: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=self.eps).pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)


class MultiScalePool(nn.Module):
    """Aggregate features from all backbone stages via projection and summation."""

    def __init__(self, dims: tuple, out_dim: int, use_gem: bool = False, gem_p_init: float = 3.0):
        super().__init__()
        self.projs = nn.ModuleList([nn.Linear(d, out_dim) for d in dims])
        self.norm = nn.LayerNorm(out_dim)
        self.pools = nn.ModuleList([GeM(gem_p_init) for _ in dims]) if use_gem else None

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        parts = []
        for i, feat in enumerate(feats):
            pooled = self.pools[i](feat) if self.pools is not None else feat.mean(dim=(2, 3))
            parts.append(self.projs[i](pooled))
        return self.norm(sum(parts))


class DBAxialFormerV2(nn.Module):
    """
    Input : [B, 2, 129, 33]
    Output: [B, num_classes]
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 2,
        stem_channels: int = 80,
        axial_stem_type: str = "directional",
        stem_use_fuse_residual: bool = False,
        stem_hidden_ratio: float = 0.5,
        band_selection_residual_scale: float = 0.0,
        dims: tuple[int, int, int, int] = (80, 160, 320, 640),
        depths: tuple[int, int, int, int] = (2, 2, 6, 2),
        heads: tuple[int, int, int, int] = (2, 4, 8, 16),
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        axial_qkv_bias: bool = True,
        axial_attn_drop: float = 0.0,
        axial_proj_drop: float = 0.0,
        axial_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (8, 8),
            (8, 8),
            (8, 4),
            (8, 4),
        ),
        axial_time_shift_only: bool = True,
        axial_tf_shift_stages: tuple[int, ...] = (),
        axial_cross_shaped_stages: tuple[int, ...] = (),
        axial_hybrid_attn_stages: tuple[int, ...] = (),
        axial_cswin_attn_stages: tuple[int, ...] = (),
        axial_cswin_tf_attn_stages: tuple[int, ...] = (),
        axial_cswin_tf_freq_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (64, 8),
            (64, 8),
            (64, 4),
            (64, 4),
        ),
        axial_cswin_tf_time_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (16, 33),
            (16, 33),
            (8, 17),
            (8, 17),
        ),
        axial_cswin_tf_freq_head_ratio: float = 0.75,
        axial_cswin_tf_freq_gate_init: float = 1.0,
        axial_cswin_tf_time_gate_init: float = 0.33,
        axial_freq_axial_stages: tuple[int, ...] = (),
        axial_time_axial_stages: tuple[int, ...] = (),
        axial_freq_axial_gate_init: float = 0.6,
        axial_time_axial_gate_init: float = 0.1,
        axial_hybrid_strip_ratio: float = 0.5,
        axial_hybrid_strip_heads: int = 2,
        axial_multiscale_window_stages: tuple[int, ...] = (),
        axial_aux_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (8, 4),
            (8, 4),
            (16, 2),
            (16, 2),
        ),
        axial_aux_window_ratio: float = 0.5,
        axial_aux_window_heads: int = 2,
        axial_freq_bias_stages: tuple[int, ...] = (),
        axial_freq_bias_max_bins: int = 256,
        axial_pad_freq_to: int = 0,
        use_stage_channel_gate: bool = True,
        mlp_use_dwconv: bool = False,
        mlp_dw_kernel_size: int = 3,
        mlp_dwconv_stages: tuple[int, ...] = (0, 1, 2, 3),
        use_band_selection: bool = True,
        use_stem_antialias: bool = True,
        stage_strides: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = ((2, 1), (2, 2), (1, 1)),
        print_stage_shapes: bool = False,
        head_dropout: float = 0.0,
        use_gem_pool: bool = False,
        gem_p_init: float = 3.0,
        use_multiscale_pool: bool = False,
    ):
        super().__init__()
        self.print_stage_shapes = bool(print_stage_shapes)
        self._shape_printed = False

        stem_type = str(axial_stem_type).strip().lower()
        if stem_type == "directional":
            self.stem = DirectionalStem(
                in_ch=in_channels,
                out_ch=stem_channels,
                use_antialias=use_stem_antialias,
                use_fuse_residual=stem_use_fuse_residual,
                hidden_ratio=stem_hidden_ratio,
            )
        elif stem_type in ("none", "simple"):
            self.stem = SimplePatchStem(in_ch=in_channels, out_ch=stem_channels)
        else:
            raise ValueError(f"Unsupported axial_stem_type={axial_stem_type}, expected directional|none")
        self.band_selection = (
            BandSelection(stem_channels, residual_scale=band_selection_residual_scale)
            if use_band_selection
            else nn.Identity()
        )
        self.backbone = HierarchicalAxialBackbone(
            in_channels=stem_channels,
            dims=dims,
            depths=depths,
            heads=heads,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            qkv_bias=axial_qkv_bias,
            attn_drop=axial_attn_drop,
            proj_drop=axial_proj_drop,
            mlp_use_dwconv=mlp_use_dwconv,
            mlp_dw_kernel_size=mlp_dw_kernel_size,
            mlp_dwconv_stages=mlp_dwconv_stages,
            stage_strides=stage_strides,
            window_sizes=axial_window_sizes,
            time_shift_only=axial_time_shift_only,
            tf_shift_stages=axial_tf_shift_stages,
            cross_shaped_stages=axial_cross_shaped_stages,
            hybrid_attn_stages=axial_hybrid_attn_stages,
            cswin_attn_stages=axial_cswin_attn_stages,
            cswin_tf_attn_stages=axial_cswin_tf_attn_stages,
            cswin_tf_freq_window_sizes=axial_cswin_tf_freq_window_sizes,
            cswin_tf_time_window_sizes=axial_cswin_tf_time_window_sizes,
            cswin_tf_freq_head_ratio=axial_cswin_tf_freq_head_ratio,
            cswin_tf_freq_gate_init=axial_cswin_tf_freq_gate_init,
            cswin_tf_time_gate_init=axial_cswin_tf_time_gate_init,
            freq_axial_stages=axial_freq_axial_stages,
            time_axial_stages=axial_time_axial_stages,
            freq_axial_gate_init=axial_freq_axial_gate_init,
            time_axial_gate_init=axial_time_axial_gate_init,
            hybrid_strip_ratio=axial_hybrid_strip_ratio,
            hybrid_strip_heads=axial_hybrid_strip_heads,
            multiscale_window_stages=axial_multiscale_window_stages,
            multiscale_aux_window_sizes=axial_aux_window_sizes,
            multiscale_aux_ratio=axial_aux_window_ratio,
            multiscale_aux_heads=axial_aux_window_heads,
            freq_bias_stages=axial_freq_bias_stages,
            freq_bias_max_bins=axial_freq_bias_max_bins,
            pad_freq_to=axial_pad_freq_to,
            use_stage_channel_gate=use_stage_channel_gate,
        )
        self.use_multiscale_pool = bool(use_multiscale_pool)
        if use_multiscale_pool:
            self.pool = MultiScalePool(dims, dims[-1], use_gem=use_gem_pool, gem_p_init=gem_p_init)
        elif use_gem_pool:
            self.pool = GeM(gem_p_init)
        else:
            self.pool = None
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.head = nn.Linear(dims[-1], num_classes)

    def _maybe_print_shapes(
        self,
        in_shape: tuple[int, int],
        stem_shape: tuple[int, int],
        backbone_shapes: list[tuple[int, int]],
    ) -> None:
        if not self.print_stage_shapes or self._shape_printed:
            return
        print(
            "[DB-AxialFormerV2] F,T flow: "
            f"input={in_shape} -> stem={stem_shape} -> backbone={backbone_shapes}"
        )
        self._shape_printed = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_shape = (x.shape[2], x.shape[3])
        x = self.stem(x)
        stem_shape = (x.shape[2], x.shape[3])
        x = self.band_selection(x)
        feats, backbone_shapes = self.backbone(x)
        self._maybe_print_shapes(input_shape, stem_shape, backbone_shapes)
        if self.use_multiscale_pool:
            x = self.pool(feats)
        elif self.pool is not None:
            x = self.pool(feats[-1])
        else:
            x = feats[-1].mean(dim=(2, 3))
        x = self.head_drop(x)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

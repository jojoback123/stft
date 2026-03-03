from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import StageDownsample, StageFiLM, TFWindowBlock
from .common import LayerNorm2d


class HierarchicalAxialBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 80,
        dims: tuple[int, int, int, int] = (80, 160, 320, 640),
        depths: tuple[int, int, int, int] = (2, 2, 6, 2),
        heads: tuple[int, int, int, int] = (2, 4, 8, 16),
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mlp_use_dwconv: bool = False,
        mlp_dw_kernel_size: int = 3,
        mlp_dwconv_stages: tuple[int, ...] = (0, 1, 2, 3),
        stage_strides: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = ((2, 1), (2, 2), (1, 1)),
        window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (8, 8),
            (8, 8),
            (8, 4),
            (8, 4),
        ),
        time_shift_only: bool = True,
        tf_shift_stages: tuple[int, ...] = (),
        cross_shaped_stages: tuple[int, ...] = (),
        hybrid_attn_stages: tuple[int, ...] = (),
        cswin_attn_stages: tuple[int, ...] = (),
        cswin_tf_attn_stages: tuple[int, ...] = (),
        cswin_tf_freq_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (64, 8),
            (64, 8),
            (64, 4),
            (64, 4),
        ),
        cswin_tf_time_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (16, 33),
            (16, 33),
            (8, 17),
            (8, 17),
        ),
        cswin_tf_freq_head_ratio: float = 0.75,
        cswin_tf_freq_gate_init: float = 1.0,
        cswin_tf_time_gate_init: float = 0.33,
        freq_axial_stages: tuple[int, ...] = (),
        time_axial_stages: tuple[int, ...] = (),
        freq_axial_gate_init: float = 0.6,
        time_axial_gate_init: float = 0.1,
        hybrid_strip_ratio: float = 0.5,
        hybrid_strip_heads: int = 2,
        multiscale_window_stages: tuple[int, ...] = (),
        multiscale_aux_window_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] = (
            (8, 4),
            (8, 4),
            (16, 2),
            (16, 2),
        ),
        multiscale_aux_ratio: float = 0.5,
        multiscale_aux_heads: int = 2,
        freq_bias_stages: tuple[int, ...] = (),
        freq_bias_max_bins: int = 256,
        pad_freq_to: int = 0,
        use_stage_channel_gate: bool = True,
    ):
        super().__init__()
        if len(dims) != 4 or len(depths) != 4 or len(heads) != 4:
            raise ValueError("dims/depths/heads must each contain 4 values")
        if len(stage_strides) != 3:
            raise ValueError("stage_strides must contain 3 stride pairs for 4 stages")
        if len(window_sizes) != 4:
            raise ValueError("window_sizes must contain 4 (wf,wt) pairs")
        if len(cswin_tf_freq_window_sizes) != 4:
            raise ValueError("cswin_tf_freq_window_sizes must contain 4 (wf,wt) pairs")
        if len(cswin_tf_time_window_sizes) != 4:
            raise ValueError("cswin_tf_time_window_sizes must contain 4 (wf,wt) pairs")
        if len(multiscale_aux_window_sizes) != 4:
            raise ValueError("multiscale_aux_window_sizes must contain 4 (wf,wt) pairs")
        self.mlp_dwconv_stages = set(int(s) for s in mlp_dwconv_stages)
        self.tf_shift_stages = set(int(s) for s in tf_shift_stages)
        self.cross_shaped_stages = set(int(s) for s in cross_shaped_stages)
        self.hybrid_attn_stages = set(int(s) for s in hybrid_attn_stages)
        self.cswin_attn_stages = set(int(s) for s in cswin_attn_stages)
        self.cswin_tf_attn_stages = set(int(s) for s in cswin_tf_attn_stages)
        self.freq_axial_stages = set(int(s) for s in freq_axial_stages)
        self.time_axial_stages = set(int(s) for s in time_axial_stages)
        self.multiscale_window_stages = set(int(s) for s in multiscale_window_stages)
        self.freq_bias_stages = set(int(s) for s in freq_bias_stages)
        if any(s < 0 or s > 3 for s in self.mlp_dwconv_stages):
            raise ValueError(f"mlp_dwconv_stages must be within [0,3], got {sorted(self.mlp_dwconv_stages)}")
        if any(s < 0 or s > 3 for s in self.tf_shift_stages):
            raise ValueError(f"tf_shift_stages must be within [0,3], got {sorted(self.tf_shift_stages)}")
        if any(s < 0 or s > 3 for s in self.cross_shaped_stages):
            raise ValueError(f"cross_shaped_stages must be within [0,3], got {sorted(self.cross_shaped_stages)}")
        if any(s < 0 or s > 3 for s in self.hybrid_attn_stages):
            raise ValueError(f"hybrid_attn_stages must be within [0,3], got {sorted(self.hybrid_attn_stages)}")
        if any(s < 0 or s > 3 for s in self.cswin_attn_stages):
            raise ValueError(f"cswin_attn_stages must be within [0,3], got {sorted(self.cswin_attn_stages)}")
        if any(s < 0 or s > 3 for s in self.cswin_tf_attn_stages):
            raise ValueError(f"cswin_tf_attn_stages must be within [0,3], got {sorted(self.cswin_tf_attn_stages)}")
        if any(s < 0 or s > 3 for s in self.freq_axial_stages):
            raise ValueError(f"freq_axial_stages must be within [0,3], got {sorted(self.freq_axial_stages)}")
        if any(s < 0 or s > 3 for s in self.time_axial_stages):
            raise ValueError(f"time_axial_stages must be within [0,3], got {sorted(self.time_axial_stages)}")
        if any(s < 0 or s > 3 for s in self.multiscale_window_stages):
            raise ValueError(f"multiscale_window_stages must be within [0,3], got {sorted(self.multiscale_window_stages)}")
        if any(s < 0 or s > 3 for s in self.freq_bias_stages):
            raise ValueError(f"freq_bias_stages must be within [0,3], got {sorted(self.freq_bias_stages)}")
        self.pad_freq_to = int(pad_freq_to)
        self.time_shift_only = bool(time_shift_only)

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=1, bias=False),
            LayerNorm2d(dims[0]),
            nn.GELU(),
        )

        total_blocks = sum(depths)
        dpr = torch.linspace(0, drop_path_rate, total_blocks).tolist()
        idx = 0

        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.stage_gates = nn.ModuleList()
        for i in range(4):
            blocks = []
            stage_time_shift_only = self.time_shift_only and (i not in self.tf_shift_stages)
            for block_idx in range(depths[i]):
                window_size = window_sizes[i]
                if i in self.cross_shaped_stages and (block_idx % 2 == 1):
                    window_size = (window_size[1], window_size[0])
                blocks.append(
                    TFWindowBlock(
                        dim=dims[i],
                        heads=heads[i],
                        window_size=window_size,
                        use_shift=(block_idx % 2 == 1),
                        time_shift_only=stage_time_shift_only,
                        use_hybrid_attn=(i in self.hybrid_attn_stages),
                        use_cswin_attn=(i in self.cswin_attn_stages),
                        use_cswin_tf_attn=(i in self.cswin_tf_attn_stages),
                        cswin_tf_freq_window_size=cswin_tf_freq_window_sizes[i],
                        cswin_tf_time_window_size=cswin_tf_time_window_sizes[i],
                        cswin_tf_freq_head_ratio=cswin_tf_freq_head_ratio,
                        cswin_tf_freq_gate_init=cswin_tf_freq_gate_init,
                        cswin_tf_time_gate_init=cswin_tf_time_gate_init,
                        use_multiscale_window=(i in self.multiscale_window_stages),
                        multiscale_aux_window_size=multiscale_aux_window_sizes[i],
                        multiscale_aux_ratio=multiscale_aux_ratio,
                        multiscale_aux_heads=multiscale_aux_heads,
                        use_freq_axial=(i in self.freq_axial_stages),
                        use_time_axial=(i in self.time_axial_stages),
                        freq_axial_gate_init=freq_axial_gate_init,
                        time_axial_gate_init=time_axial_gate_init,
                        use_freq_bias=(i in self.freq_bias_stages),
                        freq_bias_max_bins=freq_bias_max_bins,
                        hybrid_strip_ratio=hybrid_strip_ratio,
                        hybrid_strip_heads=hybrid_strip_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=dpr[idx],
                        mlp_use_dwconv=bool(mlp_use_dwconv and i in self.mlp_dwconv_stages),
                        mlp_dw_kernel_size=mlp_dw_kernel_size,
                    )
                )
                idx += 1
            self.stages.append(nn.Sequential(*blocks))
            self.stage_gates.append(StageFiLM(dims[i]) if use_stage_channel_gate else nn.Identity())
            if i < 3:
                self.downs.append(StageDownsample(dims[i], dims[i + 1], stride=stage_strides[i]))

    def _align_freq_bins(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_freq_to <= 0:
            return x
        f = x.shape[2]
        if f == self.pad_freq_to:
            return x
        if f > self.pad_freq_to:
            return x[:, :, : self.pad_freq_to, :]
        pad_f = self.pad_freq_to - f
        return F.pad(x, (0, 0, 0, pad_f))

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
        x = self.proj(x)
        x = self._align_freq_bins(x)
        feats: list[torch.Tensor] = []
        shapes: list[tuple[int, int]] = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            x = self.stage_gates[i](x)
            feats.append(x)
            shapes.append((x.shape[2], x.shape[3]))
            if i < len(self.downs):
                x = self.downs[i](x)
                shapes.append((x.shape[2], x.shape[3]))
        return feats, shapes


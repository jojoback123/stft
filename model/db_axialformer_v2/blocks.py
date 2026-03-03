from __future__ import annotations

import torch
import torch.nn as nn

from .axial import AxialMHSA, CSWinMHSA, CSWinTFMHSA, HybridTFCSWinMHSA, MultiScaleTFWindowMHSA, TFWindowMHSA
from .common import DropPath, LayerNorm2d, MLP2d


class TFWindowBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        window_size: tuple[int, int],
        use_shift: bool = True,
        time_shift_only: bool = True,
        use_hybrid_attn: bool = False,
        use_cswin_attn: bool = False,
        use_cswin_tf_attn: bool = False,
        cswin_tf_freq_window_size: tuple[int, int] = (64, 8),
        cswin_tf_time_window_size: tuple[int, int] = (16, 33),
        cswin_tf_freq_head_ratio: float = 0.75,
        cswin_tf_freq_gate_init: float = 1.0,
        cswin_tf_time_gate_init: float = 0.33,
        use_multiscale_window: bool = False,
        multiscale_aux_window_size: tuple[int, int] = (16, 2),
        multiscale_aux_ratio: float = 0.5,
        multiscale_aux_heads: int = 2,
        use_freq_axial: bool = False,
        use_time_axial: bool = False,
        freq_axial_gate_init: float = 0.6,
        time_axial_gate_init: float = 0.1,
        use_freq_bias: bool = False,
        freq_bias_max_bins: int = 256,
        hybrid_strip_ratio: float = 0.5,
        hybrid_strip_heads: int = 2,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        mlp_use_dwconv: bool = False,
        mlp_dw_kernel_size: int = 3,
    ):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        shift_size = (0, 0)
        if use_shift:
            wf, wt = int(window_size[0]), int(window_size[1])
            shift_size = (0, wt // 2) if time_shift_only else (wf // 2, wt // 2)
        if use_hybrid_attn:
            self.attn = HybridTFCSWinMHSA(
                dim=dim,
                num_heads=heads,
                window_size=window_size,
                shift_size=shift_size,
                strip_ratio=hybrid_strip_ratio,
                strip_heads=hybrid_strip_heads,
                use_freq_bias=use_freq_bias,
                freq_bias_max_bins=freq_bias_max_bins,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
        elif use_cswin_attn:
            self.attn = CSWinMHSA(
                dim=dim,
                strip_ratio=hybrid_strip_ratio,
                strip_heads=hybrid_strip_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
        elif use_cswin_tf_attn:
            self.attn = CSWinTFMHSA(
                dim=dim,
                num_heads=heads,
                freq_window_size=cswin_tf_freq_window_size,
                time_window_size=cswin_tf_time_window_size,
                freq_head_ratio=cswin_tf_freq_head_ratio,
                shift_size=shift_size,
                use_freq_bias=use_freq_bias,
                freq_bias_max_bins=freq_bias_max_bins,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                freq_gate_init=cswin_tf_freq_gate_init,
                time_gate_init=cswin_tf_time_gate_init,
            )
        elif use_multiscale_window:
            self.attn = MultiScaleTFWindowMHSA(
                dim=dim,
                num_heads=heads,
                window_size=window_size,
                shift_size=shift_size,
                aux_window_size=multiscale_aux_window_size,
                aux_ratio=multiscale_aux_ratio,
                aux_heads=multiscale_aux_heads,
                use_freq_bias=use_freq_bias,
                freq_bias_max_bins=freq_bias_max_bins,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
        else:
            self.attn = TFWindowMHSA(
                dim=dim,
                num_heads=heads,
                window_size=window_size,
                shift_size=shift_size,
                use_freq_bias=use_freq_bias,
                freq_bias_max_bins=freq_bias_max_bins,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
        self.norm2 = LayerNorm2d(dim)
        self.use_freq_axial = bool(use_freq_axial)
        self.use_time_axial = bool(use_time_axial)
        if self.use_freq_axial:
            self.norm_axial_f = LayerNorm2d(dim)
            self.axial_f = AxialMHSA(
                dim=dim,
                num_heads=heads,
                axis="freq",
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
            self.axial_f_gate = nn.Parameter(torch.tensor(float(freq_axial_gate_init)))
        if self.use_time_axial:
            self.norm_axial_t = LayerNorm2d(dim)
            self.axial_t = AxialMHSA(
                dim=dim,
                num_heads=heads,
                axis="time",
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
            )
            self.axial_t_gate = nn.Parameter(torch.tensor(float(time_axial_gate_init)))
        self.mlp = MLP2d(
            dim,
            mlp_ratio=mlp_ratio,
            drop=proj_drop,
            use_dwconv=mlp_use_dwconv,
            dw_kernel_size=mlp_dw_kernel_size,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        if self.use_freq_axial:
            x = x + self.drop_path(self.axial_f_gate * self.axial_f(self.norm_axial_f(x)))
        if self.use_time_axial:
            x = x + self.drop_path(self.axial_t_gate * self.axial_t(self.norm_axial_t(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class StageDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            LayerNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StageFiLM(nn.Module):
    """Stage-level global summary conditioning via FiLM."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // max(reduction, 1), 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x.mean(dim=(2, 3))
        film = self.fc2(self.act(self.fc1(g)))
        scale, bias = torch.chunk(film, 2, dim=1)
        scale = torch.tanh(scale).unsqueeze(-1).unsqueeze(-1)
        bias = bias.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + scale) + bias


from __future__ import annotations

import torch
import torch.nn as nn

from .common import LayerNorm2d


class AntiAliasDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]):
        super().__init__()
        self.blur = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.main = nn.Sequential(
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
        )
        self.skip = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=stride, padding=1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            LayerNorm2d(out_channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.main(self.blur(x)) + self.skip(x))


class BandSelection(nn.Module):
    """
    Learnable band selection:
    1) avg-pool along time -> [B, C, F]
    2) lightweight 1D depthwise + pointwise
    3) scale x[:, :, f, :] by score[:, :, f]
    """

    def __init__(self, channels: int, kernel_size: int = 7, residual_scale: float = 0.0):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"BandSelection kernel_size must be odd and >=1, got {kernel_size}")
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=3)
        score = self.act(self.pw(self.dw(pooled))).unsqueeze(-1)
        return x * (1.0 + self.residual_scale * score)


class DirectionalStem(nn.Module):
    """
    Three-branch stem:
    - frequency branch: 5x1
    - time branch: 1x5
    - context branch: 3x3, dilation=2
    Fusion by concat + 1x1 conv.
    """

    def __init__(
        self,
        in_ch: int = 2,
        out_ch: int = 80,
        use_antialias: bool = True,
        use_fuse_residual: bool = False,
        hidden_ratio: float = 0.5,
    ):
        super().__init__()
        self.use_antialias = bool(use_antialias)
        self.use_fuse_residual = bool(use_fuse_residual)
        hidden = max(int(round(out_ch * float(hidden_ratio))), 16)
        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, stride=1, padding=1, bias=False),
            LayerNorm2d(hidden),
            nn.GELU(),
        )
        self.pre_proj = (
            nn.Sequential(
                nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False),
                LayerNorm2d(out_ch),
            )
            if self.use_fuse_residual
            else nn.Identity()
        )

        b1 = out_ch // 3
        b2 = out_ch // 3
        b3 = out_ch - b1 - b2
        self.branch_f = nn.Sequential(
            nn.Conv2d(hidden, b1, kernel_size=(5, 1), padding=(2, 0), bias=False),
            LayerNorm2d(b1),
            nn.GELU(),
        )
        self.branch_t = nn.Sequential(
            nn.Conv2d(hidden, b2, kernel_size=(1, 5), padding=(0, 2), bias=False),
            LayerNorm2d(b2),
            nn.GELU(),
        )
        self.branch_c = nn.Sequential(
            nn.Conv2d(hidden, b3, kernel_size=3, padding=2, dilation=2, bias=False),
            LayerNorm2d(b3),
            nn.GELU(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            LayerNorm2d(out_ch),
            nn.GELU(),
        )

        self.down_f = AntiAliasDownsample(out_ch, out_ch, stride=(2, 1))
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_ch),
            nn.GELU(),
        )
        self.down_t = AntiAliasDownsample(out_ch, out_ch, stride=(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        shortcut = self.pre_proj(x)
        x = torch.cat([self.branch_f(x), self.branch_t(x), self.branch_c(x)], dim=1)
        x = self.fuse(x)
        if self.use_fuse_residual:
            x = x + shortcut
        if self.use_antialias:
            x = self.down_f(x)
            x = self.refine(x)
            x = self.down_t(x)
        return x


class SimplePatchStem(nn.Module):
    """Minimal non-CNN stem: 1x1 projection without spatial mixing."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            LayerNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


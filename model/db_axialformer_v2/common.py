from __future__ import annotations

import torch
import torch.nn as nn


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor.div(keep_prob)


class LayerNorm2d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class MLP2d(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        use_dwconv: bool = False,
        dw_kernel_size: int = 3,
    ):
        super().__init__()
        if dw_kernel_size < 1 or dw_kernel_size % 2 == 0:
            raise ValueError(f"dw_kernel_size must be odd and >=1, got {dw_kernel_size}")
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.use_dwconv = bool(use_dwconv)
        if self.use_dwconv:
            self.dwconv = nn.Conv2d(
                hidden,
                hidden,
                kernel_size=dw_kernel_size,
                padding=dw_kernel_size // 2,
                groups=hidden,
                bias=False,
            )
            self.dw_act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        if self.use_dwconv:
            x = x.permute(0, 3, 1, 2)
            x = self.dw_act(self.dwconv(x))
            x = x.permute(0, 2, 3, 1)
        x = self.fc2(x)
        x = self.drop2(x)
        return x.permute(0, 3, 1, 2)


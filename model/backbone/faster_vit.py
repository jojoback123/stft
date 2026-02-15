import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(hidden, dim, 1),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class WindowMixer(nn.Module):
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class FasterViTBlock(nn.Module):
    def __init__(self, dim, kernel_size=7, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.mix = WindowMixer(dim, kernel_size=kernel_size)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x):
        x = x + self.mix(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 2, 1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class FasterViTBackbone(nn.Module):
    def __init__(self, in_channels=64, dims=(96, 192, 384, 768), depths=(2, 2, 6, 2), kernel_size=7):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 1, 1, 0, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )

        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()

        for i, (d, n) in enumerate(zip(dims, depths)):
            blocks = [FasterViTBlock(d, kernel_size=kernel_size) for _ in range(n)]
            self.stages.append(nn.Sequential(*blocks))
            if i < len(dims) - 1:
                self.downs.append(Downsample(dims[i], dims[i + 1]))

    def forward(self, x):
        x = self.proj(x)
        feats = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            feats.append(x)
            if i < len(self.downs):
                x = self.downs[i](x)
        return feats

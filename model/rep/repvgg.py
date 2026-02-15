import torch
import torch.nn as nn


class RepVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.id_bn = nn.BatchNorm2d(in_channels) if (in_channels == out_channels and stride == 1) else None
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv3(x) + self.conv1(x)
        if self.id_bn is not None:
            out = out + self.id_bn(x)
        return self.act(out)

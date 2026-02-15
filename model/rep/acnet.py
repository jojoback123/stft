import torch
import torch.nn as nn


class ACBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.k3 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.k1h = nn.Conv2d(in_channels, out_channels, (1, 3), stride, (0, 1), bias=False)
        self.k1v = nn.Conv2d(in_channels, out_channels, (3, 1), stride, (1, 0), bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.k3(x) + self.k1h(x) + self.k1v(x)
        return self.act(self.bn(y))

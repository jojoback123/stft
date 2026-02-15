import torch
import torch.nn as nn

from .backbone import FasterViTBackbone
from .rep import RepVGGBlock, MobileOneBlock, DDBlock, ACBlock


class CNNStem(nn.Module):
    def __init__(self, in_ch=1, out_ch=64, stem_type="repvgg"):
        super().__init__()
        stem_type = stem_type.lower()
        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.GELU(),
        )

        if stem_type == "repvgg":
            block = RepVGGBlock(out_ch // 2, out_ch, stride=2)
        elif stem_type == "mobileone":
            block = MobileOneBlock(out_ch // 2, out_ch, stride=2)
        elif stem_type == "acnet":
            block = ACBlock(out_ch // 2, out_ch, stride=2)
        elif stem_type == "ddb":
            block = nn.Sequential(
                nn.Conv2d(out_ch // 2, out_ch, 3, 2, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                DDBlock(out_ch),
            )
        else:
            raise ValueError(f"Unsupported stem_type: {stem_type}")

        self.block = block

    def forward(self, x):
        x = self.pre(x)
        x = self.block(x)
        return x


class CNNFasterViT(nn.Module):
    def __init__(self, num_classes, stem_type="repvgg", stem_channels=64, dims=(96, 192, 384, 768), depths=(2, 2, 6, 2)):
        super().__init__()
        self.stem = CNNStem(in_ch=1, out_ch=stem_channels, stem_type=stem_type)
        self.backbone = FasterViTBackbone(in_channels=stem_channels, dims=dims, depths=depths)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        feats = self.backbone(x)
        x = feats[-1]
        x = x.mean(dim=(2, 3))
        return self.head(x)

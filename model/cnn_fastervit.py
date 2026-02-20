import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import FasterViTBackbone
from .rep import RepVGGBlock, MobileOneBlock, DDBlock, ACBlock


class PhysicsGuidedHybridAttention(nn.Module):
    """
    PGHA: physics-guided hybrid attention.
    - Channel gate for global denoising.
    - Frequency prior gate for fault-band emphasis.
    - Time-frequency spatial gate for local enhancement.
    """

    def __init__(
        self,
        channels,
        reduction=4,
        prior_bands=(0.12, 0.22, 0.35),
        prior_sigma=0.04,
        prior_resolution=256,
    ):
        super().__init__()
        hidden = max(channels // max(reduction, 1), 8)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sa = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.freq_conv = nn.Conv2d(1, 1, kernel_size=(7, 1), padding=(3, 0), bias=False)
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.data_scale = nn.Parameter(torch.tensor(1.0))
        self.out_scale = nn.Parameter(torch.tensor(0.5))
        self.act = nn.Sigmoid()

        xs = torch.linspace(0.0, 1.0, prior_resolution, dtype=torch.float32)
        prior = torch.zeros(prior_resolution, dtype=torch.float32)
        sigma = float(prior_sigma)
        for b in prior_bands:
            b = float(b)
            prior += torch.exp(-((xs - b) ** 2) / (2.0 * sigma * sigma))
        prior = prior / (prior.max() + 1e-6)
        self.register_buffer("freq_prior", prior.view(1, 1, prior_resolution, 1), persistent=False)

    def _prior_for(self, x):
        f = x.shape[2]
        return F.interpolate(self.freq_prior, size=(f, 1), mode="bilinear", align_corners=False)

    def forward(self, x):
        ca = self.act(self.ca(x))
        xf = x.mean(dim=1, keepdim=True).mean(dim=3, keepdim=True)
        df = self.act(self.freq_conv(xf))
        pf = self._prior_for(x)
        fg = self.act(self.data_scale * df + self.prior_scale * pf)
        sa_in = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        sa = self.act(self.sa(sa_in))
        attn = ca * fg * sa
        return x * (1.0 + self.out_scale * attn)


class ECALayer(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.act(y).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)


class FrontendAntiAliasDownsample(nn.Module):
    """
    Lightweight anti-aliased downsample for stem/front-end stages.
    """

    def __init__(self, channels, stride=(2, 2)):
        super().__init__()
        self.blur = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.main = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride, 1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.skip = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=stride, padding=1),
            nn.Conv2d(channels, channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.main(self.blur(x)) + self.skip(x))


class BandAttention(nn.Module):
    """
    Frequency-band guided attention:
    - Aggregate over time.
    - Learn lightweight 1D frequency weights.
    """

    def __init__(self, channels, kernel_size=7):
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"BandAttention kernel_size must be odd and >=1, got {kernel_size}")
        self.freq_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.proj = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, F, T]
        freq_avg = x.mean(dim=3)  # [B, C, F]
        weight = self.act(self.proj(self.freq_conv(freq_avg))).unsqueeze(-1)  # [B, C, F, 1]
        return x * (1.0 + weight)


class DirectionalStem(nn.Module):
    """
    Direction-aware stem for time-frequency maps:
    1) directional conv block (5x1, 1x5, dilated 3x3)
    2) band attention
    3) anti-aliased progressive downsample:
       129x33 -> 65x33 -> 65x17
    """

    def __init__(self, in_ch=1, out_ch=64):
        super().__init__()
        hidden = out_ch // 2
        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )

        b1 = out_ch // 3
        b2 = out_ch // 3
        b3 = out_ch - b1 - b2

        self.branch_f = nn.Sequential(
            nn.Conv2d(hidden, b1, kernel_size=(5, 1), stride=1, padding=(2, 0), bias=False),
            nn.BatchNorm2d(b1),
            nn.GELU(),
        )
        self.branch_t = nn.Sequential(
            nn.Conv2d(hidden, b2, kernel_size=(1, 5), stride=1, padding=(0, 2), bias=False),
            nn.BatchNorm2d(b2),
            nn.GELU(),
        )
        self.branch_d = nn.Sequential(
            nn.Conv2d(hidden, b3, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(b3),
            nn.GELU(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.band_attn = BandAttention(out_ch, kernel_size=7)
        self.down_f = FrontendAntiAliasDownsample(out_ch, stride=(2, 1))
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.down_t = FrontendAntiAliasDownsample(out_ch, stride=(1, 2))

    def forward(self, x):
        x = self.pre(x)
        x = torch.cat([self.branch_f(x), self.branch_t(x), self.branch_d(x)], dim=1)
        x = self.fuse(x)
        x = self.band_attn(x)
        x = self.down_f(x)
        x = self.refine(x)
        x = self.down_t(x)
        return x


class NoiseRobustStem(nn.Module):
    """
    Noise-robust multi-branch CNN stem:
    - Frequency-oriented branch (3x1)
    - Time-oriented branch (1x3)
    - Dilated context branch (3x3, dilation=2)
    """

    def __init__(self, in_ch=1, out_ch=64):
        super().__init__()
        mid = out_ch // 2

        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, 2, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )

        b1 = out_ch // 3
        b2 = out_ch // 3
        b3 = out_ch - b1 - b2

        self.branch_f = nn.Sequential(
            nn.Conv2d(mid, b1, kernel_size=(3, 1), stride=2, padding=(1, 0), bias=False),
            nn.BatchNorm2d(b1),
            nn.GELU(),
        )
        self.branch_t = nn.Sequential(
            nn.Conv2d(mid, b2, kernel_size=(1, 3), stride=2, padding=(0, 1), bias=False),
            nn.BatchNorm2d(b2),
            nn.GELU(),
        )
        self.branch_d = nn.Sequential(
            nn.Conv2d(mid, b3, kernel_size=3, stride=2, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(b3),
            nn.GELU(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.eca = ECALayer(out_ch, k_size=3)

    def forward(self, x):
        x = self.pre(x)
        x = torch.cat([self.branch_f(x), self.branch_t(x), self.branch_d(x)], dim=1)
        x = self.fuse(x)
        x = self.eca(x)
        return x


class CNNStem(nn.Module):
    def __init__(self, in_ch=1, out_ch=64, stem_type="repvgg"):
        super().__init__()
        stem_type = stem_type.lower()
        if stem_type == "nrcnn":
            self.pre = None
            self.block = NoiseRobustStem(in_ch=in_ch, out_ch=out_ch)
            return
        if stem_type == "dirband":
            self.pre = None
            self.block = DirectionalStem(in_ch=in_ch, out_ch=out_ch)
            return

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
        if self.pre is None:
            return self.block(x)
        return self.block(self.pre(x))


class CNNFasterViT(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels=1,
        stem_type="repvgg",
        stem_channels=64,
        dims=(96, 192, 384, 768),
        depths=(2, 2, 6, 2),
        use_dafa=False,
        dafa_variant="basic",
        dafa_stages=(0, 1, 2, 3),
        dafa_kernel_f=7,
        dafa_kernel_t=5,
        dafa_dilation_t=2,
        dafa_attn_dropout=0.1,
        use_tf_adapt=False,
        tf_kernel_f=7,
        tf_kernel_t=5,
        tf_adapt_stages=(0, 1, 2, 3),
        tf_downsample_strides=((1, 1), (2, 1), (2, 2)),
        downsample_mode="standard",
        mixer_use_reliability_gate=True,
        mixer_use_layer_scale=True,
        mixer_layer_scale_init=1e-4,
        ffn_type="mlp",
        ffn_kernel_f=3,
        ffn_kernel_t=3,
        ffn_dropout=0.0,
        use_pgha=False,
        pgha_reduction=4,
        pgha_prior_bands=(0.12, 0.22, 0.35),
        pgha_prior_sigma=0.04,
    ):
        super().__init__()
        self.stem = CNNStem(in_ch=in_channels, out_ch=stem_channels, stem_type=stem_type)
        self.pgha = (
            PhysicsGuidedHybridAttention(
                channels=stem_channels,
                reduction=pgha_reduction,
                prior_bands=pgha_prior_bands,
                prior_sigma=pgha_prior_sigma,
            )
            if use_pgha
            else nn.Identity()
        )
        self.backbone = FasterViTBackbone(
            in_channels=stem_channels,
            dims=dims,
            depths=depths,
            use_dafa=use_dafa,
            dafa_variant=dafa_variant,
            dafa_stages=dafa_stages,
            dafa_kernel_f=dafa_kernel_f,
            dafa_kernel_t=dafa_kernel_t,
            dafa_dilation_t=dafa_dilation_t,
            dafa_attn_dropout=dafa_attn_dropout,
            use_tf_adapt=use_tf_adapt,
            tf_kernel_f=tf_kernel_f,
            tf_kernel_t=tf_kernel_t,
            tf_adapt_stages=tf_adapt_stages,
            tf_downsample_strides=tf_downsample_strides,
            downsample_mode=downsample_mode,
            mixer_use_reliability_gate=mixer_use_reliability_gate,
            mixer_use_layer_scale=mixer_use_layer_scale,
            mixer_layer_scale_init=mixer_layer_scale_init,
            ffn_type=ffn_type,
            ffn_kernel_f=ffn_kernel_f,
            ffn_kernel_t=ffn_kernel_t,
            ffn_dropout=ffn_dropout,
        )
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.pgha(x)
        feats = self.backbone(x)
        x = feats[-1]
        x = x.mean(dim=(2, 3))
        return self.head(x)


class PlainFasterViT(nn.Module):
    """
    Pure FasterViT-style model without CNN stem blocks.
    Uses a lightweight patch embedding and then FasterViT backbone.
    """

    def __init__(
        self,
        num_classes,
        in_channels=1,
        dims=(96, 192, 384, 768),
        depths=(2, 2, 6, 2),
        patch_size=4,
        use_dafa=False,
        dafa_variant="basic",
        dafa_stages=(0, 1, 2, 3),
        dafa_kernel_f=7,
        dafa_kernel_t=5,
        dafa_dilation_t=2,
        dafa_attn_dropout=0.1,
        use_tf_adapt=False,
        tf_kernel_f=7,
        tf_kernel_t=5,
        tf_adapt_stages=(0, 1, 2, 3),
        tf_downsample_strides=((1, 1), (2, 1), (2, 2)),
        downsample_mode="standard",
        mixer_use_reliability_gate=True,
        mixer_use_layer_scale=True,
        mixer_layer_scale_init=1e-4,
        ffn_type="mlp",
        ffn_kernel_f=3,
        ffn_kernel_t=3,
        ffn_dropout=0.0,
        use_pgha=False,
        pgha_reduction=4,
        pgha_prior_bands=(0.12, 0.22, 0.35),
        pgha_prior_sigma=0.04,
    ):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=patch_size, stride=patch_size, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )
        self.pgha = (
            PhysicsGuidedHybridAttention(
                channels=dims[0],
                reduction=pgha_reduction,
                prior_bands=pgha_prior_bands,
                prior_sigma=pgha_prior_sigma,
            )
            if use_pgha
            else nn.Identity()
        )
        self.backbone = FasterViTBackbone(
            in_channels=dims[0],
            dims=dims,
            depths=depths,
            use_dafa=use_dafa,
            dafa_variant=dafa_variant,
            dafa_stages=dafa_stages,
            dafa_kernel_f=dafa_kernel_f,
            dafa_kernel_t=dafa_kernel_t,
            dafa_dilation_t=dafa_dilation_t,
            dafa_attn_dropout=dafa_attn_dropout,
            use_tf_adapt=use_tf_adapt,
            tf_kernel_f=tf_kernel_f,
            tf_kernel_t=tf_kernel_t,
            tf_adapt_stages=tf_adapt_stages,
            tf_downsample_strides=tf_downsample_strides,
            downsample_mode=downsample_mode,
            mixer_use_reliability_gate=mixer_use_reliability_gate,
            mixer_use_layer_scale=mixer_use_layer_scale,
            mixer_layer_scale_init=mixer_layer_scale_init,
            ffn_type=ffn_type,
            ffn_kernel_f=ffn_kernel_f,
            ffn_kernel_t=ffn_kernel_t,
            ffn_dropout=ffn_dropout,
        )
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pgha(x)
        feats = self.backbone(x)
        x = feats[-1].mean(dim=(2, 3))
        return self.head(x)


class OfficialFasterViT(nn.Module):
    """
    Wrapper around official FasterViT implementation.
    Only adaptation is input size matching (interpolation) for non-224 inputs.
    """

    def __init__(
        self,
        num_classes,
        in_channels=1,
        model_name="faster_vit_0_224",
        input_size=224,
    ):
        super().__init__()
        import fastervit

        self.model_name = model_name
        self.input_size = int(input_size)
        self.net = fastervit.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            in_chans=in_channels,
        )

    def forward(self, x):
        if x.shape[-2] != self.input_size or x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return self.net(x)


class OfficialTimmModel(nn.Module):
    """
    Wrapper for standard timm models (e.g., ViT/Swin).
    Only adaptation is input size matching by interpolation.
    """

    def __init__(
        self,
        num_classes,
        in_channels=1,
        model_name="vit_base_patch16_224",
        input_size=224,
    ):
        super().__init__()
        import timm

        self.model_name = model_name
        self.input_size = int(input_size)
        self.net = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            in_chans=in_channels,
        )

    def forward(self, x):
        if x.shape[-2] != self.input_size or x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return self.net(x)

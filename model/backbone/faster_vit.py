import torch
import torch.nn as nn


def _validate_odd_kernel(k: int, name: str):
    if k < 1 or k % 2 == 0:
        raise ValueError(f"{name} must be odd and >=1, got {k}")


class DualAxisFaultAttention(nn.Module):
    """
    Dual-axis attention for time-frequency maps:
    - Frequency branch emphasizes fault-related bands.
    - Time branch emphasizes transient/impulsive patterns.
    """

    def __init__(self, channels: int, kernel_f: int = 7, kernel_t: int = 5, dilation_t: int = 2):
        super().__init__()
        _validate_odd_kernel(kernel_f, "kernel_f")
        _validate_odd_kernel(kernel_t, "kernel_t")

        self.freq_dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_f, 1),
            padding=(kernel_f // 2, 0),
            groups=channels,
            bias=False,
        )
        self.freq_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.time_dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_t),
            padding=(0, dilation_t * (kernel_t // 2)),
            dilation=(1, dilation_t),
            groups=channels,
            bias=False,
        )
        self.time_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.wf = nn.Parameter(torch.tensor(1.0))
        self.wt = nn.Parameter(torch.tensor(1.0))
        self.w0 = nn.Parameter(torch.tensor(0.0))
        self.act = nn.Sigmoid()

    def forward(self, x):
        xf = x.mean(dim=3, keepdim=True)  # [B, C, F, 1]
        af = self.act(self.freq_pw(self.freq_dw(xf)))

        xt = x.mean(dim=2, keepdim=True)  # [B, C, 1, T]
        at = self.act(self.time_pw(self.time_dw(xt)))

        a = self.act(self.wf * af + self.wt * at + self.w0)
        return x * (1.0 + a)


class EnhancedDualAxisFaultAttention(nn.Module):
    """
    DAFA+ (enhanced): multi-scale + noise-aware + near-identity init.

    Compared with basic DAFA:
    1) Multi-scale frequency/time branches improve robustness under heavy noise.
    2) Reliability gate suppresses attention when feature SNR proxy is low.
    3) Near-identity initialization avoids early over-amplification.
    """

    def __init__(
        self,
        channels: int,
        kernel_f: int = 7,
        kernel_t: int = 5,
        dilation_t: int = 2,
        attn_dropout: float = 0.1,
        init_bias: float = -4.0,
    ):
        super().__init__()
        _validate_odd_kernel(kernel_f, "kernel_f")
        _validate_odd_kernel(kernel_t, "kernel_t")
        _validate_odd_kernel(3, "kernel")

        # Frequency multi-scale branch (k=3 and k=kernel_f)
        self.freq_dw_s = nn.Conv2d(
            channels,
            channels,
            kernel_size=(3, 1),
            padding=(1, 0),
            groups=channels,
            bias=False,
        )
        self.freq_dw_l = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_f, 1),
            padding=(kernel_f // 2, 0),
            groups=channels,
            bias=False,
        )
        self.freq_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Time multi-scale branch (k=3 and dilated k=kernel_t)
        self.time_dw_s = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, 3),
            padding=(0, 1),
            groups=channels,
            bias=False,
        )
        self.time_dw_l = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_t),
            padding=(0, dilation_t * (kernel_t // 2)),
            dilation=(1, dilation_t),
            groups=channels,
            bias=False,
        )
        self.time_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.freq_alpha = nn.Parameter(torch.tensor(0.5))
        self.time_alpha = nn.Parameter(torch.tensor(0.5))

        # Reliability gate: down-weight attention when feature variance dominates.
        self.rel_scale = nn.Parameter(torch.tensor(3.0))
        self.rel_bias = nn.Parameter(torch.tensor(-1.0))

        # Fusion gate with near-identity initialization.
        self.wf = nn.Parameter(torch.tensor(0.0))
        self.wt = nn.Parameter(torch.tensor(0.0))
        self.w0 = nn.Parameter(torch.tensor(init_bias))

        self.attn_drop = nn.Dropout2d(attn_dropout) if attn_dropout > 0 else nn.Identity()
        self.act = nn.Sigmoid()

    def _reliability(self, x):
        # shape: [B, C, 1, 1]
        mean_abs = x.abs().mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False)
        snr_proxy = mean_abs / (std + 1e-6)
        return self.act(self.rel_scale * snr_proxy + self.rel_bias)

    def forward(self, x):
        xf = x.mean(dim=3, keepdim=True)  # [B, C, F, 1]
        af_s = self.freq_dw_s(xf)
        af_l = self.freq_dw_l(xf)
        af = self.freq_pw(self.freq_alpha * af_s + (1.0 - self.freq_alpha) * af_l)
        af = self.act(af)

        xt = x.mean(dim=2, keepdim=True)  # [B, C, 1, T]
        at_s = self.time_dw_s(xt)
        at_l = self.time_dw_l(xt)
        at = self.time_pw(self.time_alpha * at_s + (1.0 - self.time_alpha) * at_l)
        at = self.act(at)

        a = self.act(self.wf * af + self.wt * at + self.w0)
        a = self.attn_drop(a)

        rel = self._reliability(x)
        return x * (1.0 + rel * a)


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


class ResFFNLite(nn.Module):
    """
    Residual FFN with dual-axis depthwise branches.
    Keeps a lightweight form while injecting frequency/time priors.
    """

    def __init__(self, dim, mlp_ratio=4.0, drop=0.0, kernel_f=3, kernel_t=3):
        super().__init__()
        _validate_odd_kernel(kernel_f, "ffn_kernel_f")
        _validate_odd_kernel(kernel_t, "ffn_kernel_t")
        hidden = int(dim * mlp_ratio)
        self.in_proj = nn.Conv2d(dim, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.f_dw = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=(kernel_f, 1),
            padding=(kernel_f // 2, 0),
            groups=hidden,
            bias=False,
        )
        self.t_dw = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=(1, kernel_t),
            padding=(0, kernel_t // 2),
            groups=hidden,
            bias=False,
        )
        self.gate = nn.Conv2d(hidden * 2, hidden, 1, bias=False)
        self.drop = nn.Dropout(drop)
        self.out_proj = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        z = self.in_proj(x)
        bf = self.f_dw(z)
        bt = self.t_dw(z)
        g = torch.sigmoid(self.gate(torch.cat([bf, bt], dim=1)))
        # Inner residual keeps FFN optimization stable in deeper stages.
        y = z + g * bf + (1.0 - g) * bt
        y = self.act(y)
        y = self.drop(y)
        y = self.out_proj(y)
        y = self.drop(y)
        return y


class WindowMixer(nn.Module):
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class DualAxisMixer(nn.Module):
    """
    Time-frequency adapted mixer:
    - frequency branch: depthwise conv on frequency axis
    - time branch: depthwise conv on time axis
    - gated fusion between two branches
    """

    def __init__(self, dim, kernel_f=7, kernel_t=5, use_reliability_gate=True):
        super().__init__()
        _validate_odd_kernel(kernel_f, "kernel_f")
        _validate_odd_kernel(kernel_t, "kernel_t")
        self.use_reliability_gate = use_reliability_gate
        self.freq_dw = nn.Conv2d(
            dim, dim, kernel_size=(kernel_f, 1), padding=(kernel_f // 2, 0), groups=dim, bias=False
        )
        self.time_dw = nn.Conv2d(
            dim, dim, kernel_size=(1, kernel_t), padding=(0, kernel_t // 2), groups=dim, bias=False
        )
        self.gate = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        if self.use_reliability_gate:
            self.rel_scale = nn.Parameter(torch.tensor(2.0))
            self.rel_bias = nn.Parameter(torch.tensor(-1.0))

    def _reliability(self, x):
        mean_abs = x.abs().mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False)
        snr_proxy = mean_abs / (std + 1e-6)
        return torch.sigmoid(self.rel_scale * snr_proxy + self.rel_bias)

    def forward(self, x):
        xf = self.freq_dw(x)
        xt = self.time_dw(x)
        g = torch.sigmoid(self.gate(torch.cat([xf, xt], dim=1)))
        y = g * xf + (1.0 - g) * xt
        y = self.proj(y)
        if self.use_reliability_gate:
            y = self._reliability(x) * y
        return y


class FasterViTBlock(nn.Module):
    def __init__(
        self,
        dim,
        kernel_size=7,
        mlp_ratio=4.0,
        drop=0.0,
        mixer_type="window",
        kernel_f=7,
        kernel_t=5,
        use_reliability_gate=True,
        use_layer_scale=True,
        layer_scale_init=1e-4,
        ffn_type="mlp",
        ffn_kernel_f=3,
        ffn_kernel_t=3,
        ffn_dropout=0.0,
    ):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        if mixer_type == "window":
            self.mix = WindowMixer(dim, kernel_size=kernel_size)
        elif mixer_type == "dual_axis":
            self.mix = DualAxisMixer(
                dim,
                kernel_f=kernel_f,
                kernel_t=kernel_t,
                use_reliability_gate=use_reliability_gate,
            )
        else:
            raise ValueError(f"Unsupported mixer_type={mixer_type}")
        self.norm2 = nn.BatchNorm2d(dim)
        if ffn_type == "mlp":
            self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)
        elif ffn_type == "res_ffn_lite":
            self.mlp = ResFFNLite(
                dim,
                mlp_ratio=mlp_ratio,
                drop=ffn_dropout,
                kernel_f=ffn_kernel_f,
                kernel_t=ffn_kernel_t,
            )
        else:
            raise ValueError(f"Unsupported ffn_type={ffn_type}")
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.ls1 = nn.Parameter(layer_scale_init * torch.ones(dim))
            self.ls2 = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x):
        y1 = self.mix(self.norm1(x))
        y2 = self.mlp(self.norm2(x))
        if self.use_layer_scale:
            y1 = self.ls1.view(1, -1, 1, 1) * y1
            y2 = self.ls2.view(1, -1, 1, 1) * y2
        x = x + y1
        x = x + y2
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(2, 2)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class AntiAliasResDownsample(nn.Module):
    """
    Anti-aliased residual downsample:
    - blur + strided depthwise branch for robustness
    - avg-pool skip branch to preserve weak patterns
    """

    def __init__(self, in_channels, out_channels, stride=(2, 2)):
        super().__init__()
        self.stride = stride
        self.blur = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip_pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        self.skip_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        main = self.main(self.blur(x))
        skip = self.skip_proj(self.skip_pool(x))
        return self.act(main + skip)


class FasterViTBackbone(nn.Module):
    def __init__(
        self,
        in_channels=64,
        dims=(96, 192, 384, 768),
        depths=(2, 2, 6, 2),
        kernel_size=7,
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
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], 1, 1, 0, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )
        self.use_dafa = use_dafa
        self.dafa_variant = dafa_variant
        self.dafa_stages = set(dafa_stages)
        self.use_tf_adapt = use_tf_adapt
        self.tf_adapt_stages = set(tf_adapt_stages)
        self.downsample_mode = downsample_mode
        if any(s < 0 or s >= len(dims) for s in self.tf_adapt_stages):
            raise ValueError(
                f"tf_adapt_stages must be within [0,{len(dims)-1}], got {sorted(self.tf_adapt_stages)}"
            )
        if len(tf_downsample_strides) != len(dims) - 1:
            raise ValueError(
                f"tf_downsample_strides must have {len(dims)-1} pairs, got {len(tf_downsample_strides)}"
            )
        self.tf_downsample_strides = tuple(tuple(s) for s in tf_downsample_strides)

        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.stage_attn = nn.ModuleList()

        for i, (d, n) in enumerate(zip(dims, depths)):
            mixer_type = "dual_axis" if (self.use_tf_adapt and i in self.tf_adapt_stages) else "window"
            blocks = [
                FasterViTBlock(
                    d,
                    kernel_size=kernel_size,
                    mixer_type=mixer_type,
                    kernel_f=tf_kernel_f,
                    kernel_t=tf_kernel_t,
                    use_reliability_gate=mixer_use_reliability_gate,
                    use_layer_scale=mixer_use_layer_scale,
                    layer_scale_init=mixer_layer_scale_init,
                    ffn_type=ffn_type,
                    ffn_kernel_f=ffn_kernel_f,
                    ffn_kernel_t=ffn_kernel_t,
                    ffn_dropout=ffn_dropout,
                )
                for _ in range(n)
            ]
            self.stages.append(nn.Sequential(*blocks))
            if self.use_dafa and i in self.dafa_stages:
                if self.dafa_variant == "basic":
                    self.stage_attn.append(
                        DualAxisFaultAttention(
                            channels=d,
                            kernel_f=dafa_kernel_f,
                            kernel_t=dafa_kernel_t,
                            dilation_t=dafa_dilation_t,
                        )
                    )
                elif self.dafa_variant == "plus":
                    self.stage_attn.append(
                        EnhancedDualAxisFaultAttention(
                            channels=d,
                            kernel_f=dafa_kernel_f,
                            kernel_t=dafa_kernel_t,
                            dilation_t=dafa_dilation_t,
                            attn_dropout=dafa_attn_dropout,
                        )
                    )
                else:
                    raise ValueError(f"Unsupported dafa_variant={self.dafa_variant}")
            else:
                self.stage_attn.append(nn.Identity())
            if i < len(dims) - 1:
                stride = self.tf_downsample_strides[i] if self.use_tf_adapt else (2, 2)
                if self.downsample_mode == "aa_res":
                    self.downs.append(AntiAliasResDownsample(dims[i], dims[i + 1], stride=stride))
                elif self.downsample_mode == "standard":
                    self.downs.append(Downsample(dims[i], dims[i + 1], stride=stride))
                else:
                    raise ValueError(f"Unsupported downsample_mode={self.downsample_mode}")

    def forward(self, x):
        x = self.proj(x)
        feats = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            x = self.stage_attn[i](x)
            feats.append(x)
            if i < len(self.downs):
                x = self.downs[i](x)
        return feats

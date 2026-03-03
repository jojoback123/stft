from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TFWindowMHSA(nn.Module):
    """Window MHSA on feature maps [B, C, F, T]."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int],
        shift_size: tuple[int, int] = (0, 0),
        use_freq_bias: bool = False,
        freq_bias_max_bins: int = 256,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if len(window_size) != 2 or min(window_size) < 1:
            raise ValueError(f"window_size must be (wf, wt), got {window_size}")
        if len(shift_size) != 2:
            raise ValueError(f"shift_size must be (sf, st), got {shift_size}")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = (int(window_size[0]), int(window_size[1]))
        self.shift_size = (int(shift_size[0]), int(shift_size[1]))
        self.use_freq_bias = bool(use_freq_bias)
        self.freq_bias_max_bins = int(freq_bias_max_bins)
        if self.use_freq_bias and self.freq_bias_max_bins < 2:
            raise ValueError(f"freq_bias_max_bins must be >=2, got {self.freq_bias_max_bins}")

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        wf, wt = self.window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * wf - 1) * (2 * wt - 1), num_heads)
        )
        relative_position_index = self._build_relative_position_index(wf, wt)
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        if self.use_freq_bias:
            self.freq_bias_table = nn.Parameter(torch.zeros(self.freq_bias_max_bins, num_heads))
            nn.init.trunc_normal_(self.freq_bias_table, std=0.02)

    @staticmethod
    def _build_relative_position_index(wf: int, wt: int) -> torch.Tensor:
        coords_f = torch.arange(wf)
        coords_t = torch.arange(wt)
        coords = torch.stack(torch.meshgrid(coords_f, coords_t, indexing="ij"))  # [2, wf, wt]
        coords_flatten = torch.flatten(coords, 1)  # [2, wf*wt]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, n, n]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [n, n, 2]
        relative_coords[:, :, 0] += wf - 1
        relative_coords[:, :, 1] += wt - 1
        relative_coords[:, :, 0] *= 2 * wt - 1
        return relative_coords.sum(-1)  # [n, n]

    @staticmethod
    def _window_partition(x: torch.Tensor, wf: int, wt: int) -> torch.Tensor:
        # x: [B, F, T, C]
        b, f, t, c = x.shape
        x = x.view(b, f // wf, wf, t // wt, wt, c)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, wf * wt, c)

    @staticmethod
    def _window_reverse(windows: torch.Tensor, wf: int, wt: int, f: int, t: int, b: int, c: int) -> torch.Tensor:
        x = windows.view(b, f // wf, t // wt, wf, wt, c)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, f, t, c)

    @staticmethod
    def _partition_freq_indices(fp: int, tp: int, wf: int, wt: int, sf: int, st: int, device: torch.device) -> torch.Tensor:
        freq_idx = torch.arange(fp, device=device).view(1, fp, 1, 1).expand(1, fp, tp, 1)
        if sf > 0 or st > 0:
            freq_idx = torch.roll(freq_idx, shifts=(-sf, -st), dims=(1, 2))
        return TFWindowMHSA._window_partition(freq_idx, wf, wt).squeeze(-1).long()  # [nW, n]

    def _get_attn_mask(
        self,
        f: int,
        t: int,
        wf: int,
        wt: int,
        sf: int,
        st: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if sf == 0 and st == 0:
            return None
        img_mask = torch.zeros((1, f, t, 1), device=device)
        cnt = 0
        f_slices = (
            slice(0, -wf),
            slice(-wf, -sf) if sf > 0 else slice(-wf, None),
            slice(-sf, None) if sf > 0 else slice(0, 0),
        )
        t_slices = (
            slice(0, -wt),
            slice(-wt, -st) if st > 0 else slice(-wt, None),
            slice(-st, None) if st > 0 else slice(0, 0),
        )
        for fs in f_slices:
            if fs.start == fs.stop:
                continue
            for ts in t_slices:
                if ts.start == ts.stop:
                    continue
                img_mask[:, fs, ts, :] = cnt
                cnt += 1
        mask_windows = self._window_partition(img_mask, wf, wt)  # [nW, n, 1]
        mask_windows = mask_windows.squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T]
        b, c, f, t = x.shape
        wf = min(self.window_size[0], f)
        wt = min(self.window_size[1], t)
        sf = min(self.shift_size[0], max(wf - 1, 0))
        st = min(self.shift_size[1], max(wt - 1, 0))

        pad_f = (wf - f % wf) % wf
        pad_t = (wt - t % wt) % wt
        x = x.permute(0, 2, 3, 1)  # [B, F, T, C]
        if pad_f > 0 or pad_t > 0:
            x = F.pad(x, (0, 0, 0, pad_t, 0, pad_f))
        fp, tp = x.shape[1], x.shape[2]

        if sf > 0 or st > 0:
            shifted_x = torch.roll(x, shifts=(-sf, -st), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = self._window_partition(shifted_x, wf, wt)  # [nW*B, n, C]
        bs, n, _ = x_windows.shape
        qkv = self.qkv(x_windows).reshape(bs, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if (wf, wt) == self.window_size:
            rel_index = self.relative_position_index
            rel_bias = self.relative_position_bias_table[rel_index.reshape(-1)].view(wf * wt, wf * wt, -1)
            rel_bias = rel_bias.permute(2, 0, 1).contiguous()
            attn = attn + rel_bias.unsqueeze(0)
        else:
            # Fallback when runtime feature map is smaller than configured window.
            coords_f = torch.arange(wf, device=x.device)
            coords_t = torch.arange(wt, device=x.device)
            coords = torch.stack(torch.meshgrid(coords_f, coords_t, indexing="ij"))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            distance = relative_coords.abs().float().sum(dim=0)
            attn = attn - distance.unsqueeze(0).unsqueeze(0) / math.sqrt(max(wf * wt, 1))

        if self.use_freq_bias:
            bias = self.freq_bias_table.transpose(0, 1).unsqueeze(0)  # [1, H, Fmax]
            bias = F.interpolate(bias, size=fp, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)  # [Fp, H]
            freq_windows = self._partition_freq_indices(fp, tp, wf, wt, sf, st, x.device)  # [nW, n]
            w_bias = bias[freq_windows]  # [nW, n, H]
            w_bias = w_bias.permute(0, 2, 1).contiguous()  # [nW, H, n]
            pair_bias = w_bias.unsqueeze(-1) + w_bias.unsqueeze(-2)  # [nW, H, n, n]
            n_w = pair_bias.shape[0]
            attn = attn.view(b, n_w, self.num_heads, n, n) + pair_bias.unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn_mask = (
            self._get_attn_mask(fp, tp, wf, wt, sf, st, x.device)
            if (sf > 0 or st > 0)
            else None
        )
        if attn_mask is not None:
            n_w = attn_mask.shape[0]
            attn = attn.view(b, n_w, self.num_heads, n, n) + attn_mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        y = (attn @ v).transpose(1, 2).reshape(bs, n, c)
        y = self.proj_drop(self.proj(y))
        y = self._window_reverse(y, wf, wt, fp, tp, b, c)

        if sf > 0 or st > 0:
            y = torch.roll(y, shifts=(sf, st), dims=(1, 2))
        if pad_f > 0 or pad_t > 0:
            y = y[:, :f, :t, :]
        return y.permute(0, 3, 1, 2).contiguous()


class MultiScaleTFWindowMHSA(nn.Module):
    """Main TF-window branch + low-cost larger-window auxiliary branch."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int],
        shift_size: tuple[int, int],
        aux_window_size: tuple[int, int],
        aux_ratio: float = 0.5,
        aux_heads: int = 2,
        use_freq_bias: bool = False,
        freq_bias_max_bins: int = 256,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.main = TFWindowMHSA(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=shift_size,
            use_freq_bias=use_freq_bias,
            freq_bias_max_bins=freq_bias_max_bins,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        aux_heads = max(int(aux_heads), 1)
        aux_dim = max(int(dim * float(aux_ratio)), aux_heads)
        aux_dim = max((aux_dim // aux_heads) * aux_heads, aux_heads)
        self.aux_in = nn.Conv2d(dim, aux_dim, kernel_size=1, bias=False)
        self.aux = TFWindowMHSA(
            dim=aux_dim,
            num_heads=aux_heads,
            window_size=aux_window_size,
            shift_size=shift_size,
            use_freq_bias=use_freq_bias,
            freq_bias_max_bins=freq_bias_max_bins,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.aux_out = nn.Conv2d(aux_dim, dim, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_main = self.main(x)
        y_aux = self.aux_out(self.aux(self.aux_in(x)))
        return y_main + self.gamma * y_aux


class _StripMHSA(nn.Module):
    """Directional strip attention on [B, C, F, T]."""

    def __init__(
        self,
        dim: int,
        strip_dim: int,
        num_heads: int,
        axis: str,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if axis not in ("time", "freq"):
            raise ValueError(f"axis must be 'time' or 'freq', got {axis}")
        if strip_dim % num_heads != 0:
            raise ValueError(f"strip_dim={strip_dim} must be divisible by num_heads={num_heads}")
        self.axis = axis
        self.num_heads = num_heads
        self.head_dim = strip_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.proj_in = nn.Conv2d(dim, strip_dim, kernel_size=1, bias=False)
        self.qkv = nn.Linear(strip_dim, strip_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_seq = nn.Linear(strip_dim, strip_dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.proj_out = nn.Conv2d(strip_dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, f, t = x.shape
        y = self.proj_in(x)  # [B, Cs, F, T]
        cs = y.shape[1]
        y = y.permute(0, 2, 3, 1).contiguous()  # [B, F, T, Cs]
        if self.axis == "time":
            seq = y.view(b * f, t, cs)
            n = t
        else:
            seq = y.permute(0, 2, 1, 3).contiguous().view(b * t, f, cs)
            n = f

        bs = seq.shape[0]
        qkv = self.qkv(seq).reshape(bs, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(bs, n, cs)
        out = self.proj_drop(self.proj_seq(out))

        if self.axis == "time":
            out = out.view(b, f, t, cs).permute(0, 3, 1, 2).contiguous()
        else:
            out = out.view(b, t, f, cs).permute(0, 3, 2, 1).contiguous()
        return self.proj_out(out)


class HybridTFCSWinMHSA(nn.Module):
    """
    Hybrid attention:
    local TF-window + time-strip + freq-strip.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int],
        shift_size: tuple[int, int] = (0, 0),
        strip_ratio: float = 0.5,
        strip_heads: int = 2,
        use_freq_bias: bool = False,
        freq_bias_max_bins: int = 256,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.local = TFWindowMHSA(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=shift_size,
            use_freq_bias=use_freq_bias,
            freq_bias_max_bins=freq_bias_max_bins,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        strip_heads = max(int(strip_heads), 1)
        strip_dim = max(int(dim * float(strip_ratio)), strip_heads)
        strip_dim = max((strip_dim // strip_heads) * strip_heads, strip_heads)
        self.time_strip = _StripMHSA(
            dim=dim,
            strip_dim=strip_dim,
            num_heads=strip_heads,
            axis="time",
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.freq_strip = _StripMHSA(
            dim=dim,
            strip_dim=strip_dim,
            num_heads=strip_heads,
            axis="freq",
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_local = self.local(x)
        x_time = self.time_strip(x)
        x_freq = self.freq_strip(x)
        return x_local + self.alpha * x_time + self.beta * x_freq


class CSWinMHSA(nn.Module):
    """Pure directional CSWin-style attention: time-strip + freq-strip."""

    def __init__(
        self,
        dim: int,
        strip_ratio: float = 0.5,
        strip_heads: int = 2,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        strip_heads = max(int(strip_heads), 1)
        strip_dim = max(int(dim * float(strip_ratio)), strip_heads)
        strip_dim = max((strip_dim // strip_heads) * strip_heads, strip_heads)
        self.time_strip = _StripMHSA(
            dim=dim,
            strip_dim=strip_dim,
            num_heads=strip_heads,
            axis="time",
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.freq_strip = _StripMHSA(
            dim=dim,
            strip_dim=strip_dim,
            num_heads=strip_heads,
            axis="freq",
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.time_strip(x) + self.beta * self.freq_strip(x)


class CSWinTFMHSA(nn.Module):
    """
    Time-frequency CSWin-style attention:
    - freq-strip branch: long on frequency / short on time
    - time-strip branch: short on frequency / long on time
    Branches use separate channel projections and are fused by learnable gates.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        freq_window_size: tuple[int, int] = (64, 8),
        time_window_size: tuple[int, int] = (16, 33),
        freq_head_ratio: float = 0.75,
        shift_size: tuple[int, int] = (0, 0),
        use_freq_bias: bool = False,
        freq_bias_max_bins: int = 256,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        freq_gate_init: float = 1.0,
        time_gate_init: float = 0.33,
    ):
        super().__init__()
        if num_heads < 1:
            raise ValueError(f"num_heads must be >=1, got {num_heads}")
        if not (0.0 < float(freq_head_ratio) < 1.0):
            raise ValueError(f"freq_head_ratio must be within (0,1), got {freq_head_ratio}")

        if num_heads == 1:
            freq_heads = 1
            time_heads = 1
        else:
            freq_heads = int(round(num_heads * float(freq_head_ratio)))
            freq_heads = max(1, min(num_heads - 1, freq_heads))
            time_heads = num_heads - freq_heads

        def _align_dim(base_dim: int, target_ratio: float, min_heads: int) -> int:
            target = max(int(round(base_dim * target_ratio)), min_heads)
            return max((target // min_heads) * min_heads, min_heads)

        freq_dim = _align_dim(dim, float(freq_head_ratio), freq_heads)
        time_dim = _align_dim(dim, 1.0 - float(freq_head_ratio), time_heads)

        self.freq_in = nn.Conv2d(dim, freq_dim, kernel_size=1, bias=False)
        self.freq_attn = TFWindowMHSA(
            dim=freq_dim,
            num_heads=freq_heads,
            window_size=freq_window_size,
            shift_size=shift_size,
            use_freq_bias=use_freq_bias,
            freq_bias_max_bins=freq_bias_max_bins,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.freq_out = nn.Conv2d(freq_dim, dim, kernel_size=1, bias=False)

        self.time_in = nn.Conv2d(dim, time_dim, kernel_size=1, bias=False)
        self.time_attn = TFWindowMHSA(
            dim=time_dim,
            num_heads=time_heads,
            window_size=time_window_size,
            shift_size=shift_size,
            use_freq_bias=use_freq_bias,
            freq_bias_max_bins=freq_bias_max_bins,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.time_out = nn.Conv2d(time_dim, dim, kernel_size=1, bias=False)

        self.freq_gate = nn.Parameter(torch.tensor(float(freq_gate_init)))
        self.time_gate = nn.Parameter(torch.tensor(float(time_gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_freq = self.freq_out(self.freq_attn(self.freq_in(x)))
        y_time = self.time_out(self.time_attn(self.time_in(x)))
        return self.freq_gate * y_freq + self.time_gate * y_time


class AxialMHSA(nn.Module):
    """Axial MHSA over one axis on feature map [B, C, F, T]."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        axis: str,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if axis not in ("freq", "time"):
            raise ValueError(f"axis must be 'freq' or 'time', got {axis}")
        self.dim = dim
        self.axis = axis
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _to_seq(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
        b, c, f, t = x.shape
        if self.axis == "freq":
            seq = x.permute(0, 3, 2, 1).reshape(b * t, f, c)
            return seq, b, f, t
        seq = x.permute(0, 2, 3, 1).reshape(b * f, t, c)
        return seq, b, f, t

    def _from_seq(self, y: torch.Tensor, b: int, f: int, t: int) -> torch.Tensor:
        if self.axis == "freq":
            return y.reshape(b, t, f, self.dim).permute(0, 3, 2, 1).contiguous()
        return y.reshape(b, f, t, self.dim).permute(0, 3, 1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq, b, f, t = self._to_seq(x)
        bs, n, c = seq.shape
        qkv = self.qkv(seq).reshape(bs, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        y = (attn @ v).transpose(1, 2).reshape(bs, n, c)
        y = self.proj_drop(self.proj(y))
        return self._from_seq(y, b, f, t)


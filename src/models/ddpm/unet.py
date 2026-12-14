"""Kiến trúc U-Net nhỏ cho DDPM unconditional .

Tự cài đặt hoàn toàn bằng PyTorch:
- Sinusoidal timestep embedding + Time embedding MLP.
- Residual blocks dùng GroupNorm (tự chọn số group chia hết channel) + SiLU + Conv2d 3x3 + dropout.
- Self-Attention 2D tại các độ phân giải cấu hình (ví dụ 16x16).
- Downsample bằng Conv2d stride 2; Upsample bằng nearest-neighbor + Conv2d 3x3.
- Skip connections giữa nhánh encoder và decoder.
- Zero-initialize lớp Conv2d cuối cùng; tuyệt đối không dùng BatchNorm.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def valid_num_groups(num_channels: int, max_groups: int = 32) -> int:
    """Chọn ước số lớn nhất <= max_groups chia hết `num_channels` cho GroupNorm."""
    if num_channels <= 0:
        raise ValueError(f"num_channels phải > 0, nhận {num_channels}")
    limit = min(max_groups, num_channels)
    for g in range(limit, 0, -1):
        if num_channels % g == 0:
            return g
    return 1


def _choose_num_heads(channels: int, target_head_dim: int = 32, max_heads: int = 8) -> int:
    """Chọn số attention head hợp lệ chia hết `channels`."""
    if channels >= target_head_dim and channels % target_head_dim == 0:
        return channels // target_head_dim
    for h in range(min(max_heads, channels), 0, -1):
        if channels % h == 0:
            return h
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Biểu diễn bước thời gian t bằng hàm sin/cos (Ho et al., 2020)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim phải > 0, nhận {dim}")
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.unsqueeze(0)
        t = t.view(-1).float()
        half = self.dim // 2
        if half == 0:
            return t.unsqueeze(-1)
        denom = max(half - 1, 1)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / denom
        )
        args = t.unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class Downsample(nn.Module):
    """Giảm một nửa kích thước không gian bằng tích chập 3x3 stride 2."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Tăng gấp đôi kích thước không gian bằng nearest-neighbor + tích chập 3x3."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class ResBlock(nn.Module):
    """Khối Residual kết hợp GroupNorm, SiLU, Dropout và chiếu time embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        self.norm1 = nn.GroupNorm(valid_num_groups(in_channels), in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )

        self.norm2 = nn.GroupNorm(valid_num_groups(out_channels), out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.shortcut(x)


class SelfAttention2d(nn.Module):
    """Self-Attention 2D trên không gian đặc trưng (H x W)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_heads = _choose_num_heads(self.channels)
        self.head_dim = self.channels // self.num_heads
        self.scale = self.head_dim**-0.5

        self.norm = nn.GroupNorm(valid_num_groups(self.channels), self.channels)
        self.qkv = nn.Conv2d(self.channels, self.channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(self.channels, self.channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b * self.num_heads, self.head_dim, n).transpose(1, 2)  # (B*H, N, D)
        k = k.reshape(b * self.num_heads, self.head_dim, n)                  # (B*H, D, N)
        v = v.reshape(b * self.num_heads, self.head_dim, n).transpose(1, 2)  # (B*H, N, D)

        attn_logits = torch.bmm(q.float(), k.float()) * self.scale
        attn = torch.softmax(attn_logits, dim=-1).to(dtype=v.dtype)
        out = torch.bmm(attn, v)                                             # (B*H, N, D)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj_out(out)


class ResAttnStage(nn.Module):
    """Gói một ResBlock và (tuỳ chọn) một SelfAttention2d ở cùng độ phân giải."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float,
        use_attention: bool,
    ) -> None:
        super().__init__()
        self.res = ResBlock(in_channels, out_channels, time_emb_dim, dropout=dropout)
        self.attn: nn.Module = SelfAttention2d(out_channels) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.res(x, t_emb)
        return self.attn(h)


class UNet(nn.Module):
    """U-Net dự đoán nhiễu epsilon_theta(x_t, t) cho DDPM unconditional."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | None = None,
        image_size: int = 32,
        base_channels: int = 64,
        channel_mult: Sequence[int] = (1, 2, 2, 4),
        num_res_blocks: int = 2,
        attention_resolutions: Sequence[int] = (16,),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_ch_final = int(in_channels if out_channels is None else out_channels)
        if not channel_mult:
            raise ValueError("channel_mult không được rỗng.")
        num_downsamples = len(channel_mult) - 1
        min_factor = 2**num_downsamples
        if image_size % min_factor != 0:
            raise ValueError(
                f"image_size={image_size} phải chia hết cho 2^(len(channel_mult)-1)={min_factor}."
            )

        self.in_channels = int(in_channels)
        self.out_channels = out_ch_final
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.channel_mult = tuple(int(m) for m in channel_mult)
        self.num_res_blocks = int(num_res_blocks)
        self.attention_resolutions = tuple(int(r) for r in attention_resolutions)
        self.dropout = float(dropout)

        time_emb_dim = self.base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(self.base_channels),
            nn.Linear(self.base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.init_conv = nn.Conv2d(self.in_channels, self.base_channels, kernel_size=3, padding=1)

        # Encoder (downsampling path) + lưu kích thước kênh cho skip connections
        self.down_blocks = nn.ModuleList()
        skip_channels: list[int] = [self.base_channels]
        curr_ch = self.base_channels
        curr_res = self.image_size
        attn_set = set(self.attention_resolutions)

        for level, mult in enumerate(self.channel_mult):
            target_ch = self.base_channels * mult
            for _ in range(self.num_res_blocks):
                self.down_blocks.append(
                    ResAttnStage(
                        curr_ch,
                        target_ch,
                        time_emb_dim,
                        dropout=self.dropout,
                        use_attention=(curr_res in attn_set),
                    )
                )
                curr_ch = target_ch
                skip_channels.append(curr_ch)
            if level != len(self.channel_mult) - 1:
                self.down_blocks.append(Downsample(curr_ch))
                curr_res //= 2
                skip_channels.append(curr_ch)

        # Bottleneck (middle block)
        self.mid_block1 = ResBlock(curr_ch, curr_ch, time_emb_dim, dropout=self.dropout)
        self.mid_attn = SelfAttention2d(curr_ch)
        self.mid_block2 = ResBlock(curr_ch, curr_ch, time_emb_dim, dropout=self.dropout)

        # Decoder (upsampling path) đối xứng với skip_channels
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(self.channel_mult))):
            target_ch = self.base_channels * mult
            for _ in range(self.num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(
                    ResAttnStage(
                        curr_ch + skip_ch,
                        target_ch,
                        time_emb_dim,
                        dropout=self.dropout,
                        use_attention=(curr_res in attn_set),
                    )
                )
                curr_ch = target_ch
            if level != 0:
                self.up_blocks.append(Upsample(curr_ch))
                curr_res *= 2

        if skip_channels:
            raise AssertionError(f"Còn dư skip_channels chưa nối: {skip_channels}")

        self.out_norm = nn.GroupNorm(valid_num_groups(curr_ch), curr_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(curr_ch, self.out_channels, kernel_size=3, padding=1)

        # Zero-initialize lớp tích chập cuối cùng theo Ho et al. (2020)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def get_config(self) -> dict:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "image_size": self.image_size,
            "base_channels": self.base_channels,
            "channel_mult": list(self.channel_mult),
            "num_res_blocks": self.num_res_blocks,
            "attention_resolutions": list(self.attention_resolutions),
            "dropout": self.dropout,
        }

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        elif t.shape[0] != x.shape[0]:
            if t.shape[0] == 1:
                t = t.expand(x.shape[0])
            else:
                raise ValueError(f"Batch của t ({t.shape[0]}) khác batch của x ({x.shape[0]}).")

        t_emb = self.time_mlp(t)
        h = self.init_conv(x)
        skips: list[torch.Tensor] = [h]

        for module in self.down_blocks:
            if isinstance(module, ResAttnStage):
                h = module(h, t_emb)
            else:
                h = module(h)
            skips.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for module in self.up_blocks:
            if isinstance(module, ResAttnStage):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = module(h, t_emb)
            else:
                h = module(h)

        return self.out_conv(self.out_act(self.out_norm(h)))

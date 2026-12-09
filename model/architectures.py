"""GestaltArchitecture and canonical typical baselines for Gestalt-to-Mel synthesis.

Shared contract (wrapped in torch.nn.Sigmoid() during training and inference):
    Input:  (B, 2, T)         gestalt curves at 10 Hz ([0]=contour, [1]=energy)
    Output: (B, 80, T * 10)   raw mel logits at 100 Hz (arbitrary T, even or odd)

Models included:
    - GestaltArchitecture (primary 3-stage multi-scale synthesis architecture)
    - TypicalLSTM, TypicalRCNN, TypicalCNN, TypicalTransformer (canonical baselines for comparison)
"""
from __future__ import annotations

import math
import zlib
from typing import Dict, Optional, Sequence, Tuple, Type

import torch
from torch import nn
import torch.nn.functional as F


# Core (LEGO) building blocks for all architectures
def _same_padding(kernel_size: int, dilation: int = 1) -> Tuple[int, int]:
    total = (kernel_size - 1) * dilation
    return total // 2, total - total // 2


def _zero_init_conv_same(layer: Conv1dSame) -> None:
    nn.init.zeros_(layer.conv.weight)
    if layer.conv.bias is not None:
        nn.init.zeros_(layer.conv.bias)


def _replicate_avg_pool1d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return x
    left = kernel_size // 2
    right = kernel_size - 1 - left
    return F.avg_pool1d(F.pad(x, (left, right), mode="replicate"), kernel_size=kernel_size, stride=1)


def _stage_factors(scale_factor: int) -> Tuple[int, int]:
    stage1 = 2 if scale_factor % 2 == 0 else 1
    return stage1, scale_factor // stage1


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _kaiser_sinc_lowpass(cutoff: float = 0.25, beta: float = 6.0, kernel_size: int = 11) -> torch.Tensor:
    half = (kernel_size - 1) // 2
    n = torch.arange(-half, half + 1, dtype=torch.float32)
    window = torch.kaiser_window(kernel_size, periodic=False, beta=beta, dtype=torch.float32)
    kernel = 2.0 * cutoff * torch.sinc(2.0 * cutoff * n) * window
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size)


class ChannelLayerNorm(nn.Module):
    """Batch-independent LayerNorm over channels for (B, C, T) tensors."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply LayerNorm across channel dimension C for (B, C, T)."""
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class Conv1dSame(nn.Module):
    """1D convolution preserving sequence length T."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1,
                 groups: int = 1, bias: bool = True):
        super().__init__()
        self.pad = _same_padding(kernel_size, dilation)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pad and apply 1D convolution preserving sequence length."""
        return self.conv(F.pad(x, self.pad))


class ResBlock1D(nn.Module):
    """Pre-activation residual block with LayerNorm and zero-initialized final conv."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_ch: int, out_ch: Optional[int] = None, kernel_size: int = 3,
                 dilation: int = 1, norm: Optional[str] = "layer", dropout: float = 0.0):
        super().__init__()
        out_ch = out_ch or in_ch
        n1 = ChannelLayerNorm(in_ch) if norm == "layer" else nn.Identity()
        n2 = ChannelLayerNorm(out_ch) if norm == "layer" else nn.Identity()
        self.body = nn.Sequential(
            n1,
            nn.GELU(),
            Conv1dSame(in_ch, out_ch, kernel_size, dilation),
            n2,
            nn.GELU(),
            nn.Dropout(dropout),
            Conv1dSame(out_ch, out_ch, kernel_size, 1),
        )
        nn.init.zeros_(self.body[-1].conv.weight)
        nn.init.zeros_(self.body[-1].conv.bias)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-activation residual convolutions."""
        return self.skip(x) + self.body(x)


class SqueezeExcite1D(nn.Module):
    """Global channel-attention gating for (B, C, T) feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Gate channels by global average-pooled context."""
        return x * self.mlp(x.mean(dim=2)).unsqueeze(-1)


class PixelShuffle1D(nn.Module):
    """Sub-pixel temporal reshuffle: (B, C * r, T) -> (B, C, T * r)."""

    def __init__(self, factor: int):
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reshuffle channel groups into temporal frames."""
        b, cr, t = x.shape
        c = cr // self.factor
        return x.view(b, c, self.factor, t).permute(0, 1, 3, 2).reshape(b, c, t * self.factor)


class Upsample1D(nn.Module):
    """Temporal upsampling by integer factor using linear interpolation or subpixel shuffle."""

    def __init__(self, in_ch: int, out_ch: int, factor: int = 2, mode: str = "linear_conv",
                 kernel_size: int = 5):
        super().__init__()
        self.mode = mode
        self.factor = factor
        if mode == "linear_conv":
            self.conv = Conv1dSame(in_ch, out_ch, kernel_size)
        elif mode == "subpixel":
            self.conv = nn.Sequential(Conv1dSame(in_ch, out_ch * factor, kernel_size), PixelShuffle1D(factor))
        else:
            raise ValueError(f"Unknown upsample mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample temporal axis by self.factor."""
        if self.mode == "linear_conv":
            x = F.interpolate(x, scale_factor=self.factor, mode="linear", align_corners=False)
        return self.conv(x)


class RNNBlock(nn.Module):
    """Bidirectional LSTM/GRU wrapper for (B, C, T) tensors with projection, residual, and LayerNorm."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, channels: int, hidden: int = 128, cell: str = "lstm", num_layers: int = 1,
                 bidirectional: bool = True, dropout: float = 0.0, residual: bool = True):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(channels, hidden, num_layers=num_layers, batch_first=True,
                           bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.proj = nn.Linear(hidden * (2 if bidirectional else 1), channels)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RNN sequence modeling with channel projection and LayerNorm."""
        h = x.transpose(1, 2)
        out, _ = self.rnn(h)
        out = self.drop(self.proj(out))
        out = self.norm(h + out if self.residual else out)
        return out.transpose(1, 2)


class DualPathRNN(nn.Module):
    """Dual-path RNN splitting sequence into chunks for intra-chunk and inter-chunk modeling."""

    def __init__(self, channels: int, hidden: int = 128, chunk_size: int = 16, num_blocks: int = 1,
                 cell: str = "gru"):
        super().__init__()
        self.chunk_size = chunk_size
        self.intra = nn.ModuleList(RNNBlock(channels, hidden, cell, bidirectional=True) for _ in range(num_blocks))
        self.inter = nn.ModuleList(RNNBlock(channels, hidden, cell, bidirectional=True) for _ in range(num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process intra-chunk and inter-chunk sequences across reshaped chunks."""
        b, c, t = x.shape
        k = self.chunk_size
        pad = (-t) % k
        x = F.pad(x, (0, pad))
        s = x.shape[-1] // k
        x = x.view(b, c, s, k)
        for intra, inter in zip(self.intra, self.inter):
            h = x.permute(0, 2, 1, 3).reshape(b * s, c, k)
            x = intra(h).view(b, s, c, k).permute(0, 2, 1, 3)
            h = x.permute(0, 3, 1, 2).reshape(b * k, c, s)
            x = inter(h).view(b, k, c, s).permute(0, 2, 3, 1)
        return x.reshape(b, c, s * k)[..., :t]


class SwiGLUFFN(nn.Module):
    """Pre-RMSNorm SwiGLU feed-forward network for (B, T, C) tensors."""

    def __init__(self, channels: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden = max(16, ((2 * ff_mult * channels) // 3 // 8) * 8)
        self.norm = nn.RMSNorm(channels)
        self.gate_val = nn.Linear(channels, 2 * hidden)
        self.out = nn.Linear(hidden, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-norm SwiGLU feed-forward transformation."""
        gate, val = self.gate_val(self.norm(x)).chunk(2, dim=-1)
        return self.drop(self.out(self.drop(F.silu(gate) * val)))


class RoPESelfAttention1D(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention with Rotary Position Embeddings."""

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1, rope_theta: float = 10000.0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        head_dim = channels // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.norm = nn.RMSNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out_proj = nn.Linear(channels, channels)
        self.out_drop = nn.Dropout(dropout)

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head self-attention with Rotary Position Embeddings."""
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        pos = torch.arange(t, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(pos, self.inv_freq)
        angles = torch.cat((freqs, freqs), dim=-1)
        cos = angles.cos().to(dtype=q.dtype)[None, None, :, :]
        sin = angles.sin().to(dtype=q.dtype)[None, None, :, :]

        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        return self.out_drop(self.out_proj(attn.transpose(1, 2).contiguous().view(b, t, c)))


class RoPESwiGLUConformerBlock(nn.Module):
    """Batch-independent Conformer block using RMSNorm, SwiGLU FFNs, and RoPE attention."""

    def __init__(self, channels: int, num_heads: int = 4, conv_kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        self.ff1 = SwiGLUFFN(channels, ff_mult=4, dropout=dropout)
        self.attn = RoPESelfAttention1D(channels, num_heads=num_heads, dropout=dropout)
        self.conv_norm = nn.RMSNorm(channels)
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 2 * channels, 1),
            nn.GLU(dim=1),
            Conv1dSame(channels, channels, conv_kernel, groups=channels),
            ChannelLayerNorm(channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 1),
            nn.Dropout(dropout),
        )
        self.ff2 = SwiGLUFFN(channels, ff_mult=4, dropout=dropout)
        self.out_norm = nn.RMSNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Macaron-style Conformer block to (B, C, T)."""
        h = x.transpose(1, 2)
        h = h + 0.5 * self.ff1(h)
        h = h + self.attn(h)
        h = h + self.conv(self.conv_norm(h).transpose(1, 2)).transpose(1, 2)
        h = h + 0.5 * self.ff2(h)
        return self.out_norm(h).transpose(1, 2)


class SnakeBeta1d(nn.Module):
    """Learnable periodic SnakeBeta activation: x + exp(-beta) * sin^2(exp(alpha) * x)."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply periodic SnakeBeta activation."""
        a = self.alpha.clamp(-5.0, 5.0).exp()
        b = self.beta.clamp(-5.0, 5.0).exp()
        return x + (1.0 / (b + 1e-9)) * torch.sin(a * x).pow(2)


class AntiAliasedSnake1d(nn.Module):
    """Anti-aliased SnakeBeta activation (2x upsample -> lowpass -> SnakeBeta -> lowpass -> 2x downsample)."""

    def __init__(self, channels: int, kernel_size: int = 11):
        super().__init__()
        self.pad = (kernel_size - 1) // 2
        self.snake = SnakeBeta1d(channels)
        self.register_buffer("lowpass", _kaiser_sinc_lowpass(cutoff=0.25, kernel_size=kernel_size), persistent=False)

    def _apply_lowpass(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        weight = self.lowpass.to(device=x.device, dtype=x.dtype).expand(c, 1, -1)
        return F.conv1d(F.pad(x, (self.pad, self.pad), mode="replicate"), weight, groups=c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2x upsampled low-passed SnakeBeta activation."""
        h = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        h = self._apply_lowpass(h)
        h = self.snake(h)
        h = self._apply_lowpass(h)
        return h[:, :, ::2]


class AntiAliasedSnakeBlock1D(nn.Module):
    """Pre-activation residual 1D conv block with AntiAliasedSnake1d activations."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.norm1 = ChannelLayerNorm(channels)
        self.act1 = AntiAliasedSnake1d(channels)
        self.conv1 = Conv1dSame(channels, channels, kernel_size, dilation=dilation)
        self.norm2 = ChannelLayerNorm(channels)
        self.act2 = AntiAliasedSnake1d(channels)
        self.drop = nn.Dropout(dropout)
        self.conv2 = Conv1dSame(channels, channels, kernel_size, dilation=1)
        _zero_init_conv_same(self.conv2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual anti-aliased SnakeBeta convolution block."""
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.drop(self.act2(self.norm2(h))))
        return x + h


class GlobalResponseNorm1D(nn.Module):
    """ConvNeXt V2 Global Response Normalization for (B, T, C) tensors."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Global Response Normalization across channel norms."""
        gx = torch.sqrt(x.pow(2).sum(dim=1, keepdim=True) + 1e-8)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block1D(nn.Module):
    """1D ConvNeXt V2 block with depthwise conv, LayerNorm, GELU, GRN, and residual connection."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1,
                 expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dwconv = Conv1dSame(channels, channels, kernel_size=kernel_size, dilation=dilation, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, expansion * channels)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm1D(expansion * channels)
        self.pwconv2 = nn.Linear(expansion * channels, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply depthwise ConvNeXt V2 residual block."""
        h = self.dwconv(x).transpose(1, 2)
        h = self.pwconv1(self.norm(h))
        h = self.grn(self.act(h))
        h = self.drop(self.pwconv2(h)).transpose(1, 2)
        return x + h


class ModernRoPEHybridBlock(nn.Module):
    """10 Hz core block: BiLSTM + RoPE-SwiGLU Conformer + SqueezeExcite + residual."""

    def __init__(self, channels: int, num_heads: int = 4, conv_kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        self.lstm = RNNBlock(
            channels, hidden=channels, cell="lstm", bidirectional=True, dropout=dropout, residual=True
        )
        self.conformer = RoPESwiGLUConformerBlock(
            channels, num_heads=num_heads, conv_kernel=conv_kernel, dropout=dropout
        )
        self.se = SqueezeExcite1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply BiLSTM, Conformer, and Squeeze-Excite with residual skip."""
        h = self.lstm(x)
        h = self.conformer(h)
        h = self.se(h)
        return x + h


class SymmetricPaceFeatureExtractor(nn.Module):
    """Extracts 7 * C zero-phase velocity, acceleration, and pace-contrast features at 10 Hz."""

    def __init__(self, in_channels: int = 2, fast_window: int = 3, slow_window: int = 11):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels * 7
        self.fast_window = fast_window
        self.slow_window = slow_window

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract raw, velocity, acceleration, and pace-contrast channels."""
        x_pad = F.pad(x, (1, 1), mode="replicate")
        dx = 0.5 * (x_pad[:, :, 2:] - x_pad[:, :, :-2])
        d2x = x_pad[:, :, 2:] - 2.0 * x + x_pad[:, :, :-2]
        abs_dx = dx.abs()
        fast_vel = _replicate_avg_pool1d(abs_dx, self.fast_window)
        slow_vel = _replicate_avg_pool1d(abs_dx, self.slow_window)
        pace_contrast = fast_vel - slow_vel
        return torch.cat([x, dx, abs_dx, d2x, fast_vel, slow_vel, pace_contrast], dim=1)


class ZeroInitPaceFiLMConditioner(nn.Module):
    """100 Hz FiLM + skip conditioner with zero-initialized film and skip convolutions."""

    def __init__(self, feat_channels: int, channels: int, kernel_size: int = 5):
        super().__init__()
        self.norm = ChannelLayerNorm(channels)
        self.film = Conv1dSame(feat_channels, 2 * channels, kernel_size=kernel_size)
        self.skip = Conv1dSame(feat_channels, channels, kernel_size=kernel_size)
        _zero_init_conv_same(self.film)
        _zero_init_conv_same(self.skip)

    def forward(self, h: torch.Tensor, cond_100hz: torch.Tensor) -> torch.Tensor:
        """Modulate 100 Hz features via FiLM scale/shift and residual skip."""
        gamma, beta = self.film(cond_100hz).chunk(2, dim=1)
        return h + self.norm(h) * torch.tanh(gamma) + beta + self.skip(cond_100hz)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding + MLP for flow matching time t in [0, 1]."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode scalar flow time t into a (B, dim) sinusoidal embedding."""
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half, 1))
        angles = t.unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)


class TimeConditionedConvNeXtBlock(nn.Module):
    """Time-modulated ConvNeXtV2 block for 100 Hz flow velocity estimation."""

    def __init__(self, channels: int, time_dim: int, kernel_size: int = 7,
                 dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.time_proj = nn.Linear(time_dim, channels * 2)
        self.block = ConvNeXtV2Block1D(channels, kernel_size=kernel_size, dilation=dilation, dropout=dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Apply time-conditioned ConvNeXt V2 block."""
        scale, shift = self.time_proj(t_emb).unsqueeze(-1).chunk(2, dim=1)
        return self.block(x * (1.0 + torch.tanh(scale)) + shift)


# Main Architecture: GestaltArchitecture
class GestaltArchitecture(nn.Module):
    """Primary Gestalt-to-Mel synthesis architecture.

    Combines:
      - Un-normalized raw stem + zero-initialized SymmetricPaceFeatureExtractor projection
      - 10 Hz ModernRoPEHybridBlock stack (BiLSTM + RoPE-SwiGLU Conformer + SqueezeExcite)
      - 2-stage upsampling: 2x linear_conv -> 20 Hz AntiAliasedSnake + DualPathRNN -> 5x subpixel
      - 100 Hz ZeroInitPaceFiLMConditioner
      - Either direct 3x dilated ConvNeXtV2Block1D head (flow_matching=False, raw logits)
        or iterative rectified Flow Matching head (flow_matching=True, outputs in [0, 1])

    Designed and implemented by Krzysztof Nowicki.
    """

    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-instance-attributes
    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10,
                 channels: int = 128, num_blocks: int = 2, num_heads: int = 4,
                 conv_kernel: int = 15, dropout: float = 0.1, chunk_size: int = 16,
                 flow_matching: bool = False, flow_dilations: Sequence[int] = (1, 2, 4, 8, 1, 2),
                 flow_steps: int = 20, cfg_scale: float = 3.5):
        super().__init__()
        self.out_channels = out_channels
        self.scale_factor = scale_factor
        self.flow_matching = flow_matching
        self.flow_steps = flow_steps
        self.cfg_scale = cfg_scale

        self.raw_stem = nn.Sequential(
            Conv1dSame(in_channels, channels, kernel_size=7),
            nn.SiLU(),
        )
        self.pace_extractor = SymmetricPaceFeatureExtractor(in_channels=in_channels)
        feat_ch = self.pace_extractor.out_channels
        self.pace_proj = Conv1dSame(feat_ch, channels, kernel_size=5)
        _zero_init_conv_same(self.pace_proj)
        self.stem_res = ResBlock1D(channels, kernel_size=5, norm="layer", dropout=dropout)

        self.sequence_blocks = nn.ModuleList([
            ModernRoPEHybridBlock(channels, num_heads=num_heads, conv_kernel=conv_kernel, dropout=dropout)
            for _ in range(num_blocks)
        ])

        stage1, stage2 = _stage_factors(scale_factor)
        self.up_stage1 = Upsample1D(channels, channels, factor=stage1, mode="linear_conv", kernel_size=5)
        self.rhythm_refine_20hz = nn.Sequential(
            AntiAliasedSnakeBlock1D(channels, kernel_size=5, dilation=1, dropout=dropout),
            DualPathRNN(channels, hidden=channels // 2, chunk_size=chunk_size, num_blocks=1, cell="gru"),
            AntiAliasedSnakeBlock1D(channels, kernel_size=5, dilation=2, dropout=dropout),
        )
        self.up_stage2 = Upsample1D(channels, channels, factor=stage2, mode="subpixel", kernel_size=5)
        self.cond_100hz = ZeroInitPaceFiLMConditioner(feat_ch, channels, kernel_size=5)

        if self.flow_matching:
            self.null_cond = nn.Parameter(torch.zeros(1, channels, 1))
            self.time_emb = SinusoidalTimeEmbedding(channels)
            self.xt_in = Conv1dSame(out_channels + channels, channels, kernel_size=5)
            self.flow_blocks = nn.ModuleList([
                TimeConditionedConvNeXtBlock(channels, channels, kernel_size=7, dilation=d, dropout=dropout)
                for d in flow_dilations
            ])
            self.vel_head = Conv1dSame(channels, out_channels, kernel_size=7)
            _zero_init_conv_same(self.vel_head)
        else:
            self.mel_refinement = nn.Sequential(
                ConvNeXtV2Block1D(channels, kernel_size=7, dilation=1, dropout=dropout),
                ConvNeXtV2Block1D(channels, kernel_size=7, dilation=2, dropout=dropout),
                ConvNeXtV2Block1D(channels, kernel_size=7, dilation=4, dropout=dropout),
            )
            self.head = Conv1dSame(channels, out_channels, kernel_size=7)
            _zero_init_conv_same(self.head)
            self.raw_out_skip = Conv1dSame(in_channels, out_channels, kernel_size=5)
            _zero_init_conv_same(self.raw_out_skip)

    def encode_100hz(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, 2, T) gestalt through 10 Hz -> 20 Hz -> 100 Hz conditioning stages."""
        pace_feats = self.pace_extractor(x)
        h = self.stem_res(self.raw_stem(x) + self.pace_proj(pace_feats))
        for block in self.sequence_blocks:
            h = block(h)

        h = self.up_stage1(h)
        h = self.rhythm_refine_20hz(h)
        h = self.up_stage2(h)

        cond_100 = F.interpolate(pace_feats, size=h.shape[-1], mode="linear", align_corners=False)
        return self.cond_100hz(h, cond_100)

    def _velocity_from_cond(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = F.silu(self.xt_in(torch.cat([x_t, cond], dim=1)))
        for block in self.flow_blocks:
            h = block(h, t_emb)
        return self.vel_head(h)

    def compute_flow_loss(self, gestalt: torch.Tensor, target_mel: torch.Tensor,
                          cond_dropout: float = 0.1, grad_weight: float = 0.25) -> torch.Tensor:
        """Compute rectified flow L1 loss + spectral gradient consistency on implied x_1."""
        if not self.flow_matching:
            raise RuntimeError("compute_flow_loss() requires flow_matching=True.")
        b = target_mel.shape[0]
        x1 = target_mel * 2.0 - 1.0
        x0 = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(b, device=target_mel.device) * 0.8)
        t_view = t.view(b, 1, 1)

        xt = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        cond = self.encode_100hz(gestalt)
        if cond_dropout > 0:
            drop_mask = torch.rand(b, device=target_mel.device) < cond_dropout
            cond = torch.where(drop_mask.view(-1, 1, 1), self.null_cond.expand_as(cond), cond)
        pred_v = self._velocity_from_cond(xt, t, cond)
        flow_loss = F.l1_loss(pred_v, target_v)

        if grad_weight <= 0:
            return flow_loss

        mel_hat = ((xt + (1.0 - t_view) * pred_v).clamp(-1.0, 1.0) + 1.0) * 0.5
        loss_t = F.l1_loss(mel_hat[:, :, 1:] - mel_hat[:, :, :-1], target_mel[:, :, 1:] - target_mel[:, :, :-1])
        loss_f = F.l1_loss(mel_hat[:, 1:, :] - mel_hat[:, :-1, :], target_mel[:, 1:, :] - target_mel[:, :-1, :])
        return flow_loss + grad_weight * (loss_t + loss_f)

    @staticmethod
    def _signal_seed(signal: torch.Tensor) -> int:
        arr = torch.round(signal.detach().cpu().float() * 1e4).to(torch.int32).contiguous().numpy()
        return int(zlib.crc32(arr.tobytes()) & 0x7FFFFFFF)

    @torch.no_grad()
    def sample(self, gestalt: torch.Tensor, num_steps: Optional[int] = None,
               cfg_scale: Optional[float] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Sample (B, 80, 10*T) mel spectrogram in [0, 1] via 2nd-order midpoint ODE integration."""
        if not self.flow_matching:
            return torch.sigmoid(self.forward(gestalt))
        steps = num_steps or self.flow_steps
        cfg = self.cfg_scale if cfg_scale is None else cfg_scale
        b, _, t_g = gestalt.shape
        t_mel = t_g * self.scale_factor

        cond = self.encode_100hz(gestalt)
        null = self.null_cond.expand_as(cond) if cfg != 1.0 else None

        if seed is not None:
            gen = torch.Generator(device=gestalt.device).manual_seed(seed)
            x = torch.randn((b, self.out_channels, t_mel), device=gestalt.device, dtype=gestalt.dtype, generator=gen)
        elif not self.training:
            x = torch.cat([
                torch.randn(
                    (1, self.out_channels, t_mel),
                    device=gestalt.device,
                    dtype=gestalt.dtype,
                    generator=torch.Generator(device=gestalt.device).manual_seed(self._signal_seed(gestalt[i])),
                )
                for i in range(b)
            ], dim=0)
        else:
            x = torch.randn((b, self.out_channels, t_mel), device=gestalt.device, dtype=gestalt.dtype)

        def _vel(cur_x: torch.Tensor, cur_t: float) -> torch.Tensor:
            t_vec = torch.full((b,), cur_t, device=gestalt.device, dtype=gestalt.dtype)
            v_cond = self._velocity_from_cond(cur_x, t_vec, cond)
            if null is None:
                return v_cond
            v_uncond = self._velocity_from_cond(cur_x, t_vec, null)
            return v_uncond + cfg * (v_cond - v_uncond)

        dt = 1.0 / steps
        for i in range(steps):
            t0 = i * dt
            v1 = _vel(x, t0)
            x_mid = x + 0.5 * dt * v1
            v2 = _vel(x_mid, t0 + 0.5 * dt)
            x = x + dt * v2

        return ((x.clamp(-1.0, 1.0)) + 1.0) * 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict 100 Hz mel spectrogram (or sample via flow matching)."""
        if self.flow_matching:
            return self.sample(x)
        h = self.encode_100hz(x)
        h = self.mel_refinement(h)
        x_100 = F.interpolate(x, size=h.shape[-1], mode="linear", align_corners=False)
        return self.head(h) + self.raw_out_skip(x_100)



# Typical Baselines for Sequence-to-Sequence Architecture for comparison
def _conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int = 5,
                  dilation: int = 1) -> nn.Sequential:
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd for symmetric padding, got {kernel_size}")
    padding = dilation * (kernel_size - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, dilation=dilation),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    )


def _sinusoidal_positional_encoding(length: int, dim: int, device: torch.device,
                                    dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    positions = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=dtype) / max(half, 1))
    angles = positions * freqs
    pe = torch.cat([angles.sin(), angles.cos()], dim=1)
    if pe.shape[1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[1]))
    return pe.unsqueeze(0)


class _BaseBaselineSR(nn.Module):
    """Shared contract validation and linear upsampling helper for canonical baselines."""

    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or scale_factor < 1:
            raise ValueError(
                f"Invalid contract dimensions: in={in_channels}, out={out_channels}, scale={scale_factor}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factor = scale_factor

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input (B, C, T), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.shape[1]}")

    def upsample_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Linearly upsample temporal sequence by self.scale_factor."""
        if self.scale_factor == 1:
            return x
        return F.interpolate(x, scale_factor=self.scale_factor, mode="linear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, in_channels, T) to (B, out_channels, T * scale_factor)."""
        raise NotImplementedError


class TypicalLSTM(_BaseBaselineSR):
    """Vanilla stacked LSTM baseline: Linear -> stacked LSTM -> linear x10 -> Linear."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10,
                 hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.1,
                 bidirectional: bool = False):
        super().__init__(in_channels=in_channels, out_channels=out_channels, scale_factor=scale_factor)
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.output_proj = nn.Linear(lstm_out_dim, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run stacked LSTM baseline forward pass."""
        self._validate_input(x)
        h = self.input_proj(x.transpose(1, 2))
        h, _ = self.lstm(h)
        h = self.upsample_sequence(self.dropout(h).transpose(1, 2))
        return self.output_proj(h.transpose(1, 2)).transpose(1, 2)


class TypicalRCNN(_BaseBaselineSR):
    """Classic RCNN baseline: 2x Conv1d+ReLU -> stacked GRU/LSTM -> ConvTranspose1d x10 -> Conv1d."""

    _RNN_CLASSES = {"gru": nn.GRU, "lstm": nn.LSTM}

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10,
                 hidden_dim: int = 128, num_layers: int = 2, rnn_type: str = "gru",
                 dropout: float = 0.1, bidirectional: bool = False):
        super().__init__(in_channels=in_channels, out_channels=out_channels, scale_factor=scale_factor)
        rnn_key = rnn_type.lower()
        if rnn_key not in self._RNN_CLASSES:
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'; choose from {sorted(self._RNN_CLASSES)}")

        self.conv_stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.rnn = self._RNN_CLASSES[rnn_key](
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        rnn_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(rnn_out_dim, hidden_dim, kernel_size=scale_factor, stride=scale_factor),
            nn.ReLU(),
        )
        self.head = nn.Conv1d(hidden_dim, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run RCNN baseline forward pass."""
        self._validate_input(x)
        h = self.conv_stem(x)
        h, _ = self.rnn(h.transpose(1, 2))
        h = self.upsample(self.dropout(h).transpose(1, 2))
        return self.head(h)


class TypicalCNN(_BaseBaselineSR):
    """Vanilla dilated 1D Conv Encoder-Decoder baseline."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10,
                 hidden_dim: int = 128, dilations: Sequence[int] = (1, 2, 4), kernel_size: int = 5):
        super().__init__(in_channels=in_channels, out_channels=out_channels, scale_factor=scale_factor)
        self.stem = _conv_bn_relu(in_channels, hidden_dim, kernel_size=kernel_size, dilation=1)
        self.encoder = nn.Sequential(
            *[_conv_bn_relu(hidden_dim, hidden_dim, kernel_size=kernel_size, dilation=d) for d in dilations]
        )
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode="nearest"),
            _conv_bn_relu(hidden_dim, hidden_dim, kernel_size=kernel_size, dilation=1),
        )
        self.head = nn.Conv1d(hidden_dim, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run dilated 1D CNN baseline forward pass."""
        self._validate_input(x)
        h = self.encoder(self.stem(x))
        return self.head(self.upsample(h))


class TypicalTransformer(_BaseBaselineSR):
    """Vanilla Transformer Encoder baseline with fixed sinusoidal positional encoding."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, in_channels: int = 2, out_channels: int = 80, scale_factor: int = 10,
                 d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1):
        super().__init__(in_channels=in_channels, out_channels=out_channels, scale_factor=scale_factor)
        self.d_model = d_model
        self.input_proj = nn.Linear(in_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(d_model, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run Transformer Encoder baseline forward pass."""
        self._validate_input(x)
        h = self.input_proj(x.transpose(1, 2))
        pe = _sinusoidal_positional_encoding(h.shape[1], self.d_model, h.device, h.dtype)
        h = self.encoder(h + pe)
        return self.head(self.upsample_sequence(h.transpose(1, 2)))


BASELINE_REGISTRY: Dict[str, Type[_BaseBaselineSR]] = {
    "typical_lstm": TypicalLSTM,
    "typical_rcnn": TypicalRCNN,
    "typical_cnn": TypicalCNN,
    "typical_transformer": TypicalTransformer,
}

NON_ARCH_MODEL_KWARGS = {"in_channels", "out_channels", "scale_factor"}


def build_model(name: str, n_mels: int = 80, upsample: int = 10, **model_kwargs) -> nn.Module:
    """Every option has the same contract: (B, 2, T) -> (B, n_mels, T * upsample)."""
    clean_kwargs = {k: v for k, v in model_kwargs.items() if k not in NON_ARCH_MODEL_KWARGS}
    if name == "blackbox":
        from model.baseline.gestalt_model import GestaltToMelodyBlackBox  # pylint: disable=import-outside-toplevel
        return GestaltToMelodyBlackBox(in_channels=2, n_mels=n_mels, upsample=upsample)
    if name == "gestalt_flow":
        clean_kwargs["flow_matching"] = True
        return GestaltArchitecture(in_channels=2, out_channels=n_mels, scale_factor=upsample, **clean_kwargs)
    if name in ("gestalt_architecture", "gestalt_arch"):
        net = GestaltArchitecture(in_channels=2, out_channels=n_mels, scale_factor=upsample, **clean_kwargs)
        if clean_kwargs.get("flow_matching"):
            return net
    elif name in BASELINE_REGISTRY:
        net = BASELINE_REGISTRY[name](in_channels=2, out_channels=n_mels, scale_factor=upsample, **clean_kwargs)
    else:
        raise ValueError(f"Unknown model: {name}")
    return nn.Sequential(net, nn.Sigmoid())


def verify_architectures() -> None:
    """Verify I/O shapes, finiteness, and gradients for GestaltArchitecture and all typical baselines."""
    from model.baseline.gestalt_model import check_output_format  # pylint: disable=import-outside-toplevel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_std = torch.randn(2, 2, 40, device=device)
    x_odd = torch.randn(2, 2, 37, device=device)

    candidates: Dict[str, nn.Module] = {
        "gestalt_architecture (light_weight)": GestaltArchitecture(channels=128, num_blocks=2),
        "gestalt_architecture (extended)": GestaltArchitecture(channels=192, num_blocks=3),
        **{k: cls() for k, cls in BASELINE_REGISTRY.items()},
    }
    for name, net in candidates.items():
        net = net.to(device)
        net.eval()
        with torch.no_grad():
            y_std = torch.sigmoid(net(x_std))
            y_odd = torch.sigmoid(net(x_odd))
            check_output_format(y_std, x_std)
            check_output_format(y_odd, x_odd)
        net.train()
        net.zero_grad(set_to_none=True)
        torch.sigmoid(net(x_odd)).pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        print(f"  [OK] {name:<36s} | params={sum(p.numel() for p in net.parameters()):,}")


if __name__ == "__main__":
    verify_architectures()

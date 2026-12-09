"""Residual 1D convolution block used by the blackbox baseline."""
import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """Residual block with symmetric 'same' padding for dilated 1D convolutions."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.total_padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=0, dilation=dilation)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=0, dilation=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two padded 1D convolutions with a residual skip connection."""
        x_padded = F.pad(x, (self.total_padding // 2, (self.total_padding + 1) // 2))
        out = self.relu(self.conv1(x_padded))
        pad_conv2 = (self.kernel_size - 1) // 2
        out = self.conv2(F.pad(out, (pad_conv2, pad_conv2)))
        return x + out

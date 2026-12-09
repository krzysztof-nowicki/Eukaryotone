"""The most basic gestalt -> music model: a small conv black box.

    input   (B, 2, T)        gestalt: contour + energy, 10 frames/s, values in [0, 1]
    output  (B, 80, T * 10)  log-mel spectrogram, 100 frames/s, values in [0, 1]

    gestalt ─ conv ─ [ResidualBlock1D d=1,2,4,8] ─ upsample x10 ─ conv ─ conv 1x1 ─ sigmoid ─ mel
                       (your block from model/blocks.py, at gestalt rate = cheap context)

Purpose: prove the pipeline works end to end (data -> training -> plant input ->
mel -> audio) and give a number every real model must beat. It is trained
with L1 (a regression), so it predicts the *average* music for a gestalt -
expect blurry, droning output. That's fine for a baseline; see GUIDE.md §5.

Any model with the same input/output contract can replace it, e.g.
    model.reference.architectures.CRNN(scale_factor=10, in_channels=2, out_channels=80)
"""
import torch
from torch import nn

from model.blocks import ResidualBlock1D


class GestaltToMelodyBlackBox(nn.Module):
    """(B, in_channels, T) -> (B, n_mels, T * upsample) in [0, 1]."""

    def __init__(self, in_channels: int = 2, n_mels: int = 80, upsample: int = 10, hidden: int = 128,
                 num_blocks: int = 4):
        super().__init__()
        self.upsample_factor = upsample
        self.inp = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        # receptive field at gestalt rate: 1 + 4 (inp) + sum(2*d + 2) over d=1,2,4,8 = 43 frames = 4.3 s
        self.context = nn.Sequential(*[ResidualBlock1D(hidden, kernel_size=3, dilation=2 ** i)
                                       for i in range(num_blocks)])
        self.up = nn.Upsample(scale_factor=upsample, mode="nearest")
        self.refine = nn.Sequential(nn.Conv1d(hidden, hidden, kernel_size=5, padding=2), nn.GELU())
        self.out = nn.Conv1d(hidden, n_mels, kernel_size=1)

    def forward(self, skeleton: torch.Tensor) -> torch.Tensor:
        """Map (B, in_channels, T) gestalt to (B, n_mels, T * upsample) in [0, 1]."""
        h = self.context(self.inp(skeleton))
        h = self.refine(self.up(h))
        return torch.sigmoid(self.out(h))


def check_output_format(mel: torch.Tensor, skeleton: torch.Tensor, n_mels: int = 80, upsample: int = 10) -> None:
    """Raise AssertionError if 'mel' is not a valid model output for 'gestalt'.

    Use it after every model change and on every generation: shape, value
    range and finiteness are the contract the rest of the pipeline relies on.
    """
    assert mel.dim() == skeleton.dim() == 3, f"expected 3D tensors, got {mel.shape} and {skeleton.shape}"
    assert mel.shape[0] == skeleton.shape[0], "batch size changed"
    assert mel.shape[1] == n_mels, f"expected {n_mels} mel bands, got {mel.shape[1]}"
    assert mel.shape[2] == skeleton.shape[2] * upsample, \
        f"expected {skeleton.shape[2] * upsample} mel frames for {skeleton.shape[2]} gestalt frames, got {mel.shape[2]}"
    assert torch.isfinite(mel).all(), "output contains NaN/inf"
    assert mel.min() >= 0 and mel.max() <= 1, f"output outside [0, 1]: {mel.min():.3f}..{mel.max():.3f}"

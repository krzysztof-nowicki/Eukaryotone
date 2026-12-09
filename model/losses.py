"""Loss functions and discriminator for Gestalt-to-Mel training."""
from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class MelSpectralLoss(nn.Module):
    """L1 mel reconstruction loss + weighted first-order time and frequency gradient L1."""

    def __init__(self, lambda_time: float = 0.5, lambda_freq: float = 0.5):
        super().__init__()
        self.lambda_time = lambda_time
        self.lambda_freq = lambda_freq

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute L1 + weighted temporal/frequency gradient L1 loss."""
        l1 = F.l1_loss(pred, target)
        loss_t = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
        loss_f = F.l1_loss(pred[:, 1:, :] - pred[:, :-1, :], target[:, 1:, :] - target[:, :-1, :])
        return l1 + self.lambda_time * loss_t + self.lambda_freq * loss_f


class MelPatchGANDiscriminator(nn.Module):
    """2D spectral-norm PatchGAN discriminator on (B, 80, T_mel) log-mel spectrograms."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        c = base_channels
        self.blocks = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(1, c, kernel_size=4, stride=2, padding=1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(c * 4, c * 4, kernel_size=3, stride=1, padding=1)), nn.LeakyReLU(0.2)),
        ])
        self.head = sn(nn.Conv2d(c * 4, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, mel01: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return patch realism logits and intermediate feature maps."""
        h = mel01.unsqueeze(1)
        feats: List[torch.Tensor] = []
        for block in self.blocks:
            h = block(h)
            feats.append(h)
        return self.head(h), feats


def mel_feature_matching_loss(real_feats: List[torch.Tensor], fake_feats: List[torch.Tensor]) -> torch.Tensor:
    """L1 feature-matching loss across MelPatchGAN intermediate feature maps."""
    return sum(F.l1_loss(f, r.detach()) for r, f in zip(real_feats, fake_feats)) / max(len(real_feats), 1)

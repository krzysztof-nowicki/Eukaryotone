"""Native 16 kHz / 100 fps iSTFT Vocos vocoder matching gestalt/audio.py geometry.

Uses exact STFT parameters from gestalt/audio.py:
    sample_rate = 16000, n_fft = 1024, hop_length = 160 (100 fps), n_mels = 80.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import librosa
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from gestalt.audio import DB_RANGE, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE
from model.architectures import ChannelLayerNorm, Conv1dSame, ConvNeXtV2Block1D

DEFAULT_VOCOS16K_CHECKPOINT = Path("model/output/vocoder_16k/vocos16k.pth")


class DifferentiableMel16k(nn.Module):
    """Differentiable PyTorch 16 kHz log-mel extractor matching gestalt.audio.mel_spectrogram."""

    def __init__(self) -> None:
        super().__init__()
        mel_fb = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def forward(self, wav: torch.Tensor, trim_frames: int | None = None) -> torch.Tensor:
        """Convert (B, N) waveform at 16 kHz to (B, 80, T_mel) normalized log-mel in [0, 1]."""
        spec = torch.stft(
            wav,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spec.real.pow(2) + spec.imag.pow(2)
        mel_power = torch.matmul(self.mel_fb, power).clamp_min(1e-10)
        log_power = 10.0 * torch.log10(mel_power)
        ref = log_power.amax(dim=(1, 2), keepdim=True)
        db = (log_power - ref).clamp(min=-DB_RANGE, max=0.0)
        mel01 = db / DB_RANGE + 1.0
        if trim_frames is not None:
            mel01 = mel01[:, :, :trim_frames]
        return mel01


class ISTFTHead(nn.Module):
    """Predict complex STFT magnitude + unit phase and synthesize waveform via exact 16 kHz iSTFT."""

    def __init__(self, channels: int, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        self.proj = nn.Linear(channels, 3 * self.n_freqs)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Convert (B, C, T_mel) backbone features to (B, T_mel * hop_length) audio."""
        t_mel = features.shape[-1]
        out = self.proj(features.transpose(1, 2)).transpose(1, 2)
        log_mag, cos_raw, sin_raw = out.chunk(3, dim=1)

        mag = torch.exp(log_mag.clamp(min=-12.0, max=6.0))
        phase_norm = torch.sqrt(cos_raw.pow(2) + sin_raw.pow(2) + 1e-8)
        real = mag * (cos_raw / phase_norm)
        imag = mag * (sin_raw / phase_norm)

        # Center STFT on T_mel * hop_length samples produces T_mel + 1 frames.
        real = F.pad(real, (0, 1), mode="replicate")
        imag = F.pad(imag, (0, 1), mode="replicate")
        spec = torch.complex(real.float(), imag.float())
        return torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.float(),
            center=True,
            length=t_mel * self.hop_length,
        )


class Vocos16k(nn.Module):
    """Native 16 kHz / 100 fps iSTFT neural vocoder using ConvNeXtV2 blocks."""

    def __init__(self, n_mels: int = N_MELS, channels: int = 256, num_layers: int = 6,
                 kernel_size: int = 7, dropout: float = 0.0) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            Conv1dSame(n_mels, channels, kernel_size=kernel_size),
            ChannelLayerNorm(channels),
        )
        self.blocks = nn.ModuleList([
            ConvNeXtV2Block1D(channels, kernel_size=kernel_size, dilation=1, expansion=4, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = ChannelLayerNorm(channels)
        self.head = ISTFTHead(channels, n_fft=N_FFT, hop_length=HOP_LENGTH)

    def forward(self, mel01: torch.Tensor) -> torch.Tensor:
        """Convert (B, 80, T_mel) mel spectrogram in [0, 1] to (B, T_mel * 160) float32 audio."""
        h = self.stem(mel01)
        for block in self.blocks:
            h = block(h)
        return self.head(self.final_norm(h))

    @torch.no_grad()
    def infer_numpy(self, mel01: np.ndarray, device: str = "cpu", chunk_frames: int = 800,
                    overlap: int = 32) -> np.ndarray:
        """Chunked inference for arbitrary-length (80, T_mel) mel spectrograms -> (N,) float32."""
        self.eval()
        t_total = mel01.shape[1]
        if t_total <= chunk_frames:
            x = torch.from_numpy(mel01).float().unsqueeze(0).to(device)
            wav = self.forward(x)[0].cpu().numpy()
        else:
            pieces: List[np.ndarray] = []
            for start in range(0, t_total, chunk_frames):
                lo = max(0, start - overlap)
                hi = min(t_total, start + chunk_frames + overlap)
                x = torch.from_numpy(mel01[:, lo:hi]).float().unsqueeze(0).to(device)
                y = self.forward(x)[0].cpu().numpy()
                cut_left = (start - lo) * HOP_LENGTH
                keep_len = (min(start + chunk_frames, t_total) - start) * HOP_LENGTH
                pieces.append(y[cut_left:cut_left + keep_len])
            wav = np.concatenate(pieces)

        peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
        if peak > 1e-7:
            wav = wav / peak * 0.9
        return wav.astype(np.float32)


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT spectral convergence + log-magnitude L1 loss."""

    def __init__(
        self,
        resolutions: Sequence[Tuple[int, int, int]] = (
            (1024, 160, 1024),
            (512, 128, 512),
            (256, 64, 256),
        ),
    ) -> None:
        super().__init__()
        self.resolutions = tuple(resolutions)
        for idx, (_, _, win) in enumerate(self.resolutions):
            self.register_buffer(f"win_{idx}", torch.hann_window(win), persistent=False)

    def forward(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        """Compute average spectral convergence and log-magnitude L1 loss."""
        total = pred_wav.new_tensor(0.0)
        for idx, (n_fft, hop, win) in enumerate(self.resolutions):
            window = getattr(self, f"win_{idx}")
            p_mag = torch.stft(pred_wav, n_fft, hop, win, window, return_complex=True).abs().clamp_min(1e-7)
            t_mag = torch.stft(target_wav, n_fft, hop, win, window, return_complex=True).abs().clamp_min(1e-7)
            sc = torch.norm(t_mag - p_mag, p="fro") / torch.norm(t_mag, p="fro").clamp_min(1e-7)
            log_l1 = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
            total = total + sc + log_l1
        return total / len(self.resolutions)


class _STFTDiscriminatorBlock(nn.Module):
    """2D spectral-norm discriminator at one STFT resolution."""

    def __init__(self, n_fft: int, hop_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        sn = nn.utils.parametrizations.spectral_norm
        self.layers = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(1, 32, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(32, 64, kernel_size=(3, 9), stride=(2, 2), padding=(1, 4))), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(64, 128, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))), nn.LeakyReLU(0.2)),
            sn(nn.Conv2d(128, 1, kernel_size=(3, 3), stride=1, padding=1)),
        ])

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return patch logits and intermediate log-STFT feature maps."""
        mag = torch.stft(
            wav, self.n_fft, self.hop_length, self.n_fft, self.window, return_complex=True
        ).abs().clamp_min(1e-7)
        h = torch.log(mag).unsqueeze(1)
        feats: List[torch.Tensor] = []
        for layer in self.layers[:-1]:
            h = layer(h)
            feats.append(h)
        logits = self.layers[-1](h)
        return logits, feats


class MultiResSTFTDiscriminator(nn.Module):
    """Multi-resolution 2D STFT discriminator for sharp audio harmonics and transients."""

    def __init__(self, resolutions: Sequence[Tuple[int, int]] = ((1024, 160), (512, 128))) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_STFTDiscriminatorBlock(n_fft, hop) for n_fft, hop in resolutions])

    def forward(self, wav: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        """Run all STFT resolution discriminators on a waveform batch."""
        logits, fmap = [], []
        for block in self.blocks:
            l_out, f_out = block(wav)
            logits.append(l_out)
            fmap.append(f_out)
        return logits, fmap


def load_vocos16k(checkpoint: str | Path = DEFAULT_VOCOS16K_CHECKPOINT, device: str = "cpu") -> Vocos16k:
    """Load a trained Vocos16k checkpoint for inference."""
    ckpt = torch.load(checkpoint, map_location=device)
    kwargs = ckpt.get("model_kwargs") or {}
    model = Vocos16k(**kwargs).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

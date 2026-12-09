"""Additive harmonic resynthesis from mel spectrograms or gestalt curves.

Synthesizes audio directly from scale-snapped pitch and energy contours:
    s(t) = A(t) * sum_{k=1}^K a_k * sin(2*pi * integral(k * f0(tau) dtau) + phi_k)

Used as a lightweight alternative to phase retrieval (Griffin-Lim) or neural
vocoders, avoiding phase estimation artifacts and vocoder hiss.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from gestalt.audio import HOP_LENGTH, N_MELS, SAMPLE_RATE
from gestalt.extract import FRAME_RATE
from gestalt.midi_synth import _MEL_FREQS, snap_pitch_to_scale


def midi_to_hz(midi_pitch: float) -> float:
    """Convert MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))


def hz_to_midi(freq_hz: float) -> float:
    """Convert frequency in Hz to fractional MIDI note number."""
    f = max(20.0, freq_hz)
    return 69.0 + 12.0 * np.log2(f / 440.0)


# pylint: disable=too-many-positional-arguments,too-many-locals
def synthesize_harmonic(
    mel_or_gestalt: np.ndarray,
    scale: str = "pentatonic",
    root: int = 0,
    num_harmonics: int = 6,
    overtone_decay: float = 1.3,
    smooth_pitch_sigma: float = 3.0,
    fs: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize mono audio from a (80, T) mel spectrogram or (2, T) gestalt using additive harmonics.

    Args:
        mel_or_gestalt: (80, T) mel or (2, T) gestalt array in [0, 1].
        scale: Scale name for pitch snapping ("pentatonic", "major", "minor", etc.).
        root: Scale root offset in semitones (0=C, 2=D, ...).
        num_harmonics: Number of harmonic partials (fundamental + k*f0).
        overtone_decay: Amplitude decay exponent across partials (1 / k^overtone_decay).
        smooth_pitch_sigma: Gaussian smoothing sigma for pitch transitions.
        fs: Target sample rate in Hz (default 16000).

    Returns:
        Mono float32 audio array normalized to 0.9 peak amplitude.
    """
    arr = np.asarray(mel_or_gestalt, dtype=np.float32)

    if arr.ndim == 2 and arr.shape[0] == 2:
        # Gestalt input: [0]=contour, [1]=energy at 10 fps
        fps = FRAME_RATE
        contour = arr[0]
        energy = arr[1]
        n_frames = len(contour)

        # Map contour [0, 1] to musical pitch range MIDI 48 (C3) .. 84 (C6)
        midi_pitch = 48.0 + contour * 36.0
        # Energy directly
        envelope = np.clip(energy, 0.0, 1.0)

    elif arr.ndim == 2 and arr.shape[0] == N_MELS:
        # Mel spectrogram input: (80, T) at 100 fps
        fps = SAMPLE_RATE / HOP_LENGTH  # 100
        n_frames = arr.shape[1]

        # Extract pitch contour via weighted spectral centroid
        freqs = _MEL_FREQS[:50]
        mel_sub = arr[:50, :]
        p = mel_sub ** 2
        sum_p = np.sum(p, axis=0) + 1e-8
        f0_hz = np.sum(freqs[:, None] * p, axis=0) / sum_p
        f0_hz = np.clip(f0_hz, 80.0, 1800.0)
        midi_pitch = np.array([hz_to_midi(f) for f in f0_hz])

        # Energy from average mel power
        envelope = np.mean(arr, axis=0)
        e_max = max(float(np.max(envelope)), 1e-6)
        envelope = np.clip(envelope / e_max, 0.0, 1.0)
    else:
        raise ValueError(f"Expected shape (2, T) or (80, T), got {arr.shape}")

    # Snap pitches to musical scale
    snapped_midi = np.array([
        snap_pitch_to_scale(p, scale_name=scale, root=root)
        for p in midi_pitch
    ], dtype=np.float32)

    # Smooth the pitch curve with gentle Gaussian filter to create smooth legato glides
    if smooth_pitch_sigma > 0:
        snapped_midi = gaussian_filter1d(snapped_midi, sigma=smooth_pitch_sigma)

    # Convert smoothed MIDI pitches to instantaneous frequency in Hz
    f0_curve = np.array([midi_to_hz(p) for p in snapped_midi], dtype=np.float32)

    # Interpolate pitch curve and envelope to audio sample rate
    total_seconds = n_frames / fps
    total_samples = int(total_seconds * fs)
    t_source = np.linspace(0, total_seconds, n_frames)
    t_target = np.linspace(0, total_seconds, total_samples)

    f0_audio = np.interp(t_target, t_source, f0_curve)
    env_audio = np.interp(t_target, t_source, envelope)

    # Apply cubic curve to envelope for natural acoustic volume perception
    env_audio = np.clip(env_audio ** 1.5, 0.0, 1.0)

    # Compute continuous phase: phi(t) = 2*pi * cumsum(f0(t) * dt)
    dt = 1.0 / fs
    phase_fundamental = 2.0 * np.pi * np.cumsum(f0_audio) * dt

    # Additive synthesis over K harmonics
    audio = np.zeros(total_samples, dtype=np.float64)
    for k in range(1, num_harmonics + 1):
        amp = 1.0 / (k ** overtone_decay)
        # Add subtle fixed phase offset per overtone to avoid harsh phase alignment
        phi_k = (k - 1) * 0.4
        harmonic_phase = k * phase_fundamental + phi_k
        audio += amp * np.sin(harmonic_phase)

    # Multiply by envelope
    audio = audio * env_audio

    # Fade in / out (50ms) to eliminate any start/end clicks
    fade_len = min(int(0.05 * fs), total_samples // 4)
    if fade_len > 0:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)
        audio[:fade_len] *= fade_in
        audio[-fade_len:] *= fade_out

    # Normalize to peak 0.90
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.90

    return audio.astype(np.float32)

"""f: any 1D signal -> gestalt of shape (2, n_frames), values in [0, 1].

The gestalt describes *how a signal moves*, not what it is:
channel 0 - contour
channel 1 - energy
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

FRAME_RATE = 10                    # gestalt frames per second of output music
SKELETON_CHANNELS = ("contour", "energy")
MIN_SAMPLES_PER_FRAME = 32         # short signals are stretched to at least this
MIN_LOG_CHANGE = 0.7               # ~one octave (pitch) or ~6 dB (loudness), in natural-log units


def to_mono(values: np.ndarray, channel: Optional[int] = None) -> np.ndarray:
    """(N,) or (N, C) -> (N,). channel=None averages channels, an int picks one.

    For multi-electrode bio recordings prefer picking a channel: averaging
    differential electrodes can cancel the signal out.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return values
    if channel is None:
        return values.mean(axis=1)
    return values[:, channel]


def stretch_if_short(x: np.ndarray, n_frames: int, min_spf: int = MIN_SAMPLES_PER_FRAME) -> Tuple[np.ndarray, bool]:
    """Cubic interpolation up to n_frames * min_spf samples if the signal is shorter.

    Stretching adds no information - it only makes slow curves. Inventing the
    musical detail is the model's job.
    """
    target = n_frames * min_spf
    if len(x) >= target:
        return x, False
    if len(x) == 1:
        return np.full(target, x[0]), True
    t_new = np.linspace(0, len(x) - 1, target)
    return CubicSpline(np.arange(len(x)), x)(t_new), True


def frame_features(x: np.ndarray, n_frames: int) -> Dict[str, np.ndarray]:
    """Per-window trend (mean), rms (std) and spectral centroid (cycles per window)."""
    edges = np.linspace(0, len(x), n_frames + 1).round().astype(int)
    trend = np.empty(n_frames)
    rms = np.empty(n_frames)
    centroid = np.full(n_frames, np.nan)
    for k in range(n_frames):
        w = x[edges[k]:edges[k + 1]]
        trend[k] = w.mean()
        d = w - trend[k]
        rms[k] = np.sqrt(np.mean(d * d))
        power = np.abs(np.fft.rfft(d * np.hanning(len(d)))) ** 2
        total = power.sum()
        if total > 0:
            centroid[k] = (np.arange(len(power)) * power).sum() / total
    return {"trend": trend, "rms": rms, "centroid": centroid}


def robust_squash(v: np.ndarray, rel_floor: float = 0.05, abs_floor: float = 0.0) -> np.ndarray:
    """Map a curve to (0, 1): 0.5 at its median, tanh-squashed by a robust scale.

    scale = max(MAD, rel_floor * robust range): MAD makes outliers (spikes) saturate
    instead of squeezing everything else; the range floor keeps tiny noise on
    an otherwise still signal near 0.5. abs_floor is a minimum scale in the
    curve's own units (use it when those units mean something). NaNs become 0.5.
    """
    v = np.asarray(v, dtype=np.float64)
    finite = np.isfinite(v)
    out = np.full(v.shape, 0.5)
    if not finite.any():
        return out
    vf = v[finite]
    med = np.median(vf)
    mad = 1.4826 * np.median(np.abs(vf - med))
    robust_range = np.percentile(vf, 98) - np.percentile(vf, 2)  # max-min would let one spike dominate
    scale = max(mad, rel_floor * robust_range, abs_floor, 1e-12)
    out[finite] = 0.5 + 0.5 * np.tanh((vf - med) / scale / 2.0)
    return out


def moving_average(v: np.ndarray, k: int) -> np.ndarray:
    """Centered moving average with edge padding (k <= 1 -> unchanged)."""
    if k <= 1 or len(v) < 2:
        return v
    padded = np.pad(v, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def extract_skeleton(x: np.ndarray, n_frames: int, contour_mode: str = "auto", smooth_frames: int = 3,
                     return_info: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """f(signal) -> (2, n_frames) float32 gestalt in [0, 1].

    Args:
        x: 1D signal (use to_mono first), any units, any sample rate.
        n_frames: output length. Music: duration_s * FRAME_RATE.
                  Bio: target_music_seconds * FRAME_RATE.
        contour_mode: 'auto' (blend by w), 'trend' (w=1) or 'frequency' (w=0).
                      Forcing a mode is useful when mains hum or other fast
                      noise dominates a bio recording and pushes w towards 0.
        smooth_frames: moving-average length applied to both curves.
        return_info: also return a dict with w and diagnostics.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    x = np.where(np.isfinite(x), x, 0.0)
    if len(x) == 0:
        raise ValueError("empty signal")
    x, stretched = stretch_if_short(x, n_frames)
    feats = frame_features(x, n_frames)
    trend = feats["trend"]
    slow_var = float((1.4826 * np.median(np.abs(trend - np.median(trend)))) ** 2)
    fast_var = float(np.median(feats["rms"] ** 2))
    if contour_mode == "auto":
        w = slow_var / (slow_var + fast_var) if slow_var + fast_var > 0 else 1.0
    elif contour_mode == "trend":
        w = 1.0
    elif contour_mode == "frequency":
        w = 0.0
    else:
        raise ValueError(f"Unknown contour_mode: {contour_mode}")

    rms = feats["rms"]
    centroid = np.where(rms > 1e-6 * max(rms.max(), 1e-30), feats["centroid"], np.nan)
    pitch_curve = robust_squash(np.log1p(centroid), abs_floor=MIN_LOG_CHANGE)
    contour = w * robust_squash(feats["trend"]) + (1 - w) * pitch_curve
    # loudness is perceived logarithmically
    energy = robust_squash(np.log(rms + 1e-6 * max(rms.max(), 1e-30)), abs_floor=MIN_LOG_CHANGE)

    skeleton = np.stack([moving_average(contour, smooth_frames), moving_average(energy, smooth_frames)])
    skeleton = np.clip(skeleton, 0.0, 1.0).astype(np.float32)
    if not return_info:
        return skeleton
    info = {"w": w, "stretched": stretched, "samples_used": len(x), "samples_per_frame": len(x) / n_frames}
    return skeleton, info


extract_gestalt = extract_skeleton

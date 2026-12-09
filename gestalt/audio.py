"""
Music audio <-> log-mel spectrogram, the output format of the gestalt->music model.
"""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from gestalt.extract import FRAME_RATE

try:
    import librosa
except ImportError:  # pragma: no cover
    librosa = None

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 160
N_MELS = 80
DB_RANGE = 80.0
MEL_FRAMES_PER_SKELETON_FRAME = SAMPLE_RATE // HOP_LENGTH // FRAME_RATE
SAMPLES_PER_SKELETON_FRAME = SAMPLE_RATE // FRAME_RATE


def _require_librosa():
    if librosa is None:
        raise ImportError("librosa is required. Install with: pip install librosa")


def resample_audio(x: np.ndarray, fs: float, target_fs: int = SAMPLE_RATE) -> np.ndarray:
    """Polyphase resampling with anti-aliasing, e.g. 44100 -> 16000 (up 160, down 441)."""
    if int(fs) == target_fs:
        return np.asarray(x, dtype=np.float32)
    ratio = Fraction(target_fs, int(round(fs))).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator).astype(np.float32)


def mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Mono audio at SAMPLE_RATE -> (N_MELS, n_frames) float32 in [0, 1]."""
    _require_librosa()
    power = librosa.feature.melspectrogram(y=np.asarray(audio, dtype=np.float32), sr=SAMPLE_RATE, n_fft=N_FFT,
                                           hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0)
    db = librosa.power_to_db(power, ref=np.max, top_db=DB_RANGE)  # in [-DB_RANGE, 0]
    return (db / DB_RANGE + 1.0).astype(np.float32)


def mel_quantiles(mels, n_quantiles: int = 201, frame_step: int = 7) -> np.ndarray:
    """Value distribution of real mels (e.g. the training set), as sorted quantiles."""
    values = np.concatenate([np.asarray(m)[:, ::frame_step].ravel() for m in mels])
    return np.quantile(values, np.linspace(0, 1, n_quantiles)).astype(np.float32)


def restore_contrast(mel01: np.ndarray, reference_quantiles: np.ndarray) -> np.ndarray:
    """Quantile mapping: give a model mel the same value distribution as real music.

    A model trained with L1/MSE predicts the *average* of possible spectra, so its
    mel is too smooth: quiet bands are never really quiet (-> constant hiss) and
    loud ones never really loud. Mapping its quantiles onto the real-music quantiles
    keeps the order of values (what is louder stays louder) but restores the
    contrast. It cannot add detail the model didn't predict.
    """
    q = np.linspace(0, 1, len(reference_quantiles))
    return np.interp(mel01, np.quantile(mel01, q), reference_quantiles).astype(np.float32)


def mel_to_audio(mel01: np.ndarray, n_iter: int = 32) -> np.ndarray:
    """(N_MELS, n_frames) in [0, 1] -> mono audio at SAMPLE_RATE via Griffin-Lim.

    Griffin-Lim guesses the phase iteratively; expect a "phasey", metallic
    sound (more iterations don't fix it). Fast and dependency-free, fine for
    tests; for listening use gestalt.vocoder.BigVGANVocoder.
    """
    _require_librosa()
    db = (np.clip(mel01, 0.0, 1.0) - 1.0) * DB_RANGE
    power = librosa.db_to_power(db)
    audio = librosa.feature.inverse.mel_to_audio(power, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
                                                 n_iter=n_iter)
    peak = np.max(np.abs(audio))
    return (audio / peak * 0.9 if peak > 0 else audio).astype(np.float32)

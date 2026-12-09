"""Domain-agnostic "gestalt" representation shared by music and bio signals.

    extract.py  f(signal) -> gestalt (2, n_frames): contour + energy curves in [0, 1]
    audio.py    music audio <-> log-mel spectrogram (the model's output format)
    vocoder.py  mel -> audio with a pretrained BigVGAN (much better than Griffin-Lim)

The same f is applied to music (training) and to plant / fungi signals (inference).
"""
from gestalt.extract import FRAME_RATE, SKELETON_CHANNELS, extract_gestalt, to_mono
from gestalt.audio import (SAMPLE_RATE, HOP_LENGTH, N_MELS, MEL_FRAMES_PER_SKELETON_FRAME,
                            mel_spectrogram, mel_to_audio, mel_quantiles, resample_audio, restore_contrast)
from gestalt.midi_synth import synthesize_instrument, INSTRUMENTS, SCALES
from gestalt.harmonic_synth import synthesize_harmonic

__all__ = [
    "FRAME_RATE", "SKELETON_CHANNELS", "extract_gestalt", "to_mono",
    "SAMPLE_RATE", "HOP_LENGTH", "N_MELS", "MEL_FRAMES_PER_SKELETON_FRAME",
    "mel_spectrogram", "mel_to_audio", "mel_quantiles", "resample_audio", "restore_contrast",
    "synthesize_instrument", "synthesize_harmonic", "INSTRUMENTS", "SCALES",
]

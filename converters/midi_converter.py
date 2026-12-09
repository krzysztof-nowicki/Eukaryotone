"""MIDI file conversion helpers.

Convert MIDI files into the project's MusicSignal container.
Uses pretty_midi for loading MIDI files. Audio is rendered either with
pretty_midi's sine-wave synthesizer (default, sounds like beeps) or, when a
SoundFont (.sf2) is given, with tinysoundfont (real instrument samples).
"""
import time
from functools import lru_cache

import numpy as np
from data_classes.musicsignal import MusicSignal, MusicMetadata

try:
    import pretty_midi
except ImportError:
    pretty_midi = None

try:
    import tinysoundfont
except ImportError:
    tinysoundfont = None

RELEASE_SECONDS = 1.0  # rendered after the last note so release tails are not cut off


@lru_cache(maxsize=2)
def _soundfont_bytes(soundfont: str) -> bytes:
    with open(soundfont, "rb") as f:
        return f.read()


def render_soundfont(file_path: str, soundfont: str, fs: int, duration: float,
                     time_budget: float = None) -> np.ndarray:
    """Render a MIDI file with a SoundFont -> (n_samples, 2) float32 stereo.

    time_budget: give up (TimeoutError) after this many seconds of rendering.
    Normal files render ~500x faster than real time, but a few (tens of thousands
    of controller events) slow tinysoundfont down to slower than real time.
    """
    if tinysoundfont is None:
        raise ImportError("tinysoundfont is required for SoundFont rendering. Install with: pip install tinysoundfont")
    synth = tinysoundfont.Synth(samplerate=int(fs))
    synth.sfload(_soundfont_bytes(str(soundfont)))
    sequencer = tinysoundfont.Sequencer(synth)
    sequencer.midi_load(str(file_path))
    n_samples = int((duration + RELEASE_SECONDS) * fs)
    chunk = int(5 * fs)  # render in pieces so the time budget can be checked
    start = time.perf_counter()
    parts = []
    for begin in range(0, n_samples, chunk):
        parts.append(np.frombuffer(synth.generate(min(chunk, n_samples - begin)), dtype=np.float32).copy())
        if time_budget is not None and time.perf_counter() - start > time_budget:
            raise TimeoutError(f"rendering slower than {time_budget:g}s budget")
    return np.concatenate(parts).reshape(-1, 2)

# pylint: disable=too-many-arguments, too-many-positional-arguments
def convert_midi(file_path, channels=None, author=None, music_type=None,
                 length=None, source=None, fs=44100, soundfont=None, max_seconds=None, time_budget=None):
    """
    Convert MIDI file to MusicSignal object.

    Requires:
        pip install pretty_midi

    Args:
        file_path: Path to MIDI file
        channels: List of channel names (optional)
        author: Author/composer
        music_type: Music type
        length: Duration in seconds (auto-calculated if not provided)
        source: Source/dataset name
        fs: Sampling frequency used during synthesis
        soundfont: Path to a .sf2 file. None = pretty_midi sine waves (mono),
                   a path = real instrument sounds via tinysoundfont (stereo)
        max_seconds: Render at most this many seconds (SoundFont only; None = whole file)
        time_budget: Give up after this many seconds of rendering (SoundFont only)

    Returns:
        MusicSignal object
    """
    if pretty_midi is None:
        raise ImportError(
            "pretty_midi is required. Install with: pip install pretty_midi"
        )

    try:
        midi = pretty_midi.PrettyMIDI(file_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load MIDI file '{file_path}': {e}"
        ) from e

    if soundfont is not None:
        duration = midi.get_end_time() if max_seconds is None else min(midi.get_end_time(), max_seconds)
        audio_array = render_soundfont(file_path, soundfont, fs, duration, time_budget)
        default_channels = ["Left", "Right"]
    else:
        # Sine-wave synthesis, converted to (n_samples, 1)
        audio_array = midi.synthesize(fs=fs).astype(np.float32).reshape(-1, 1)
        default_channels = ["Mono"]

    n_samples, n_channels = audio_array.shape
    time_axis = np.arange(n_samples, dtype=np.float64) / fs

    if channels is None:
        channels = default_channels

    if length is None:
        length = midi.get_end_time()

    metadata = MusicMetadata(
        author=author or "unknown",
        music_type=music_type or "unknown",
        length=float(length),
        source=source or str(file_path),
        extra={
            "source_file": str(file_path),
            "original_format": "MIDI",
            "n_channels": n_channels,
            "n_samples": n_samples,
            "renderer": f"soundfont:{soundfont}" if soundfont is not None else "pretty_midi.synthesize",
            "tempo_changes": len(midi.get_tempo_changes()[0]),
            "instruments": len(midi.instruments),
        },
    )

    return MusicSignal(
        values=audio_array,
        fs=int(fs),
        channels=channels,
        time=time_axis,
        metadata=metadata,
    )

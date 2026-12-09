"""WAV file conversion helpers.

Convert WAV PCM data into the project's BioSignal container. The
function keeps a broad argument list for compatibility with the other
converters and downstream code.
"""

import wave
import numpy as np
from data_classes.biosignal import BioSignal


def _pcm_bytes_to_float(raw: bytes, sample_width: int) -> np.ndarray:
    """Decode interleaved PCM bytes into float32 values (still in integer units).

    WAV stores 8-bit audio as unsigned bytes and 16/24/32-bit audio as signed
    little-endian integers. Reading everything as int16 only works for 16-bit.
    """
    if sample_width == 1:
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if sample_width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)  # sign-extend
        return ints.astype(np.float32)
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32)
    raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")


# Keep the converter API compatible with other converters; disable the
# too-many-arguments warning for this function.
# pylint: disable=too-many-arguments, too-many-positional-arguments
def convert_wav(file_path, channels=None, organism=None, species=None,
                recording_type=None, units=None, source=None):
    """
    Convert WAV file to BioSignal object.
    
    Args:
        file_path: Path to WAV file
        channels: List of channel names (optional)
        organism: Type of organism (plant, fungi, human, etc.)
        species: Species name
        recording_type: Type of recording (WAV, microphone, etc.)
        units: Signal units (V, mV, µV, etc.)
        source: Source/dataset name
    
    Returns:
        BioSignal object
    """
    with wave.open(file_path, 'rb') as wav_file:
        n_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        fs = wav_file.getframerate()
        n_frames = wav_file.getnframes()

        audio_data = wav_file.readframes(n_frames)
        audio_array = _pcm_bytes_to_float(audio_data, sample_width)

        if n_channels > 1:
            audio_array = audio_array.reshape(-1, n_channels).T
        else:
            audio_array = audio_array.reshape(1, -1)

    if channels is None:
        channels = [f"Ch{i + 1}" for i in range(n_channels)]

    time = np.arange(n_frames, dtype=np.float64) / fs

    metadata = {
        'source_file': str(file_path),
        'sample_width': sample_width,
        'original_format': 'WAV'
    }

    return BioSignal.from_parts(
        values=audio_array.T,
        fs=fs,
        channels=channels,
        time=time,
        organism=organism or "unknown",
        species=species or "unknown",
        recording_type=recording_type or "WAV",
        units=units or "unknown",
        source=source or "WAV_recording",
        extra=metadata,
    )

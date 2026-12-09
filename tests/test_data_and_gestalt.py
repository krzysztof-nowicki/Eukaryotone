"""Essential tests for signal converters, BioSignal metadata, and Gestalt extraction."""
import wave

import numpy as np
import pytest

from convert_all_bio import detect_organism_from_path, process_data_folder
from converters.csv_converter import convert_csv
from converters.wav_converter import convert_wav
from gestalt import MEL_FRAMES_PER_SKELETON_FRAME, N_MELS, extract_gestalt, mel_spectrogram
from gestalt.audio import SAMPLE_RATE, SAMPLES_PER_SKELETON_FRAME


def _write_wav(path, ints, sample_width, fs=8000):
    if sample_width == 2:
        raw = ints.astype("<i2").tobytes()
    elif sample_width == 3:
        raw = ints.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        raw = ints.astype("<i4").tobytes()
    with wave.open(str(path), "wb") as w:
        # pylint: disable=no-member
        w.setnchannels(1)
        w.setsampwidth(sample_width)
        w.setframerate(fs)
        w.writeframes(raw)


def _sweep(f0, f1, seconds=4.0, sr=SAMPLE_RATE):
    t = np.arange(int(seconds * sr)) / sr
    freq = np.linspace(f0, f1, len(t))
    return 0.5 * np.sin(2 * np.pi * np.cumsum(freq) / sr)


def test_wav_and_csv_converters(tmp_path):
    """Verify WAV decoding/time axis and CSV timestamp sampling-rate inference."""
    ints = np.array([0, 30000, -30000, 15000, -1, 1], dtype=np.int64)
    wav_path = tmp_path / "test.wav"
    _write_wav(wav_path, ints, sample_width=2, fs=8000)
    bio_wav = convert_wav(str(wav_path))
    np.testing.assert_allclose(bio_wav.values[:, 0], ints.astype(np.float32), rtol=1e-6)
    np.testing.assert_allclose(np.diff(bio_wav.time), 1 / 8000)

    csv_path = tmp_path / "fungi.csv"
    rows = ['"","Ch A (V)","Ch B (V)"'] + [f'"00:00:{i:02d}","0.00{i % 3}","0.001"' for i in range(30)]
    csv_path.write_text("\n".join(rows), encoding="utf-8")
    bio_csv = convert_csv(str(csv_path))
    assert bio_csv.fs == pytest.approx(1.0)
    assert bio_csv.values.shape == (30, 2)


def test_folder_conversion_avoids_overwrite_and_detects_organism(tmp_path):
    """Verify duplicate filenames across folders don't collide and species labels parse cleanly."""
    data = tmp_path / "data"
    (data / "plants" / "a").mkdir(parents=True)
    (data / "plants" / "b").mkdir(parents=True)
    _write_wav(data / "plants" / "a" / "rec.wav", np.ones(50, dtype=np.int64), 2)
    _write_wav(data / "plants" / "b" / "rec.wav", np.full(50, 7, dtype=np.int64), 2)
    out = tmp_path / "out"
    process_data_folder(str(data), str(out))
    assert len(list(out.glob("*.npz"))) == 2

    org, sp, _, _ = detect_organism_from_path("data/plants/Dionaea/Venus - ET/Trap 8/rec.wav")
    assert org == "plant" and sp == "Dionaea"
    org_h, sp_h, _, _ = detect_organism_from_path("data/baby/r01.edf")
    assert org_h == "human" and sp_h == "Homo sapiens (infant)"


def test_gestalt_shape_range_and_nan():
    """Verify (2, N) float32 [0, 1] output across extreme lengths and NaN resilience."""
    for length in (3, 1_000, 200_000):
        sk = extract_gestalt(np.random.randn(length), 200)
        assert sk.shape == (2, 200) and sk.dtype == np.float32
        assert sk.min() >= 0 and sk.max() <= 1

    x = np.linspace(0, 1, 10_000)
    x[100:200] = np.nan
    assert np.isfinite(extract_gestalt(x, 200)).all()


def test_gestalt_bio_and_music_tracking():
    """Slow ramps track trend (w > 0.9); audio sweeps track pitch (w < 0.05) and loudness."""
    rng = np.random.default_rng(0)
    bio_ramp = np.linspace(0, 1, 20_000) + 0.01 * rng.standard_normal(20_000)
    sk_bio, info_bio = extract_gestalt(bio_ramp, 200, return_info=True)
    assert info_bio["w"] > 0.9
    assert np.corrcoef(sk_bio[0], np.arange(200))[0, 1] > 0.95

    audio_up = _sweep(200, 2000)
    n = len(audio_up) // SAMPLES_PER_SKELETON_FRAME
    sk_up, info_up = extract_gestalt(audio_up, n, return_info=True)
    assert info_up["w"] < 0.05
    assert np.corrcoef(sk_up[0], np.arange(n))[0, 1] > 0.9

    crescendo = _sweep(440, 440) * np.linspace(0.01, 1, 64_000)
    n_c = len(crescendo) // SAMPLES_PER_SKELETON_FRAME
    assert np.corrcoef(extract_gestalt(crescendo, n_c)[1], np.arange(n_c))[0, 1] > 0.9


def test_gestalt_invariances_and_mel_alignment():
    """Verify scale/offset/spike invariance and 10:1 mel alignment."""
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 3 * np.linspace(0, 1, 20_000)) + 0.01 * rng.standard_normal(20_000)
    base = extract_gestalt(x, 200)
    assert np.allclose(base, extract_gestalt(x * 1e4, 200), atol=1e-4)
    assert np.allclose(base, extract_gestalt(x + 500.0, 200), atol=1e-4)

    spiked = x.copy()
    spiked[10_000] = 1e6
    assert extract_gestalt(spiked, 200)[0].std() > 0.1

    audio = _sweep(300, 600, seconds=3.0)
    n = len(audio) // SAMPLES_PER_SKELETON_FRAME
    mel = mel_spectrogram(audio)
    assert mel.shape[0] == N_MELS
    assert mel.shape[1] >= n * MEL_FRAMES_PER_SKELETON_FRAME
    assert mel.min() >= 0 and mel.max() <= 1

"""Shared pytest fixtures for Planty tests."""
import numpy as np
import pytest

from data_classes.musicsignal import MusicSignal
from prepare_music_dataset import prepare_music_file


def _melody(seconds: float, fs: int = 22050, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(seconds * 4)):
        n = fs // 4
        t = np.arange(n) / fs
        out.append(rng.uniform(0.1, 0.8) * np.sin(2 * np.pi * rng.uniform(150, 1500) * t) * np.hanning(n))
    return np.concatenate(out).astype(np.float32)


@pytest.fixture(scope="session")
def music_dir(tmp_path_factory):
    """Create 4 tiny prepared (gestalt, mel) NPZ files for training and dataset tests."""
    raw = tmp_path_factory.mktemp("raw")
    out = tmp_path_factory.mktemp("prepared")
    for i in range(4):
        audio = np.stack([_melody(12, seed=i)] * 2, axis=1)
        MusicSignal(values=audio, fs=22050, channels=["L", "R"]).save(str(raw / f"song{i}.npz"))
        prepare_music_file(raw / f"song{i}.npz", out / f"song{i}.npz")
    return out

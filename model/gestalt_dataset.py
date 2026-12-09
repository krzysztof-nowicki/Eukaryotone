"""Dataset of (gestalt, mel) crops from data_prepared/music.

Each item:
    gestalt  (2, crop_frames)                       model input, 10 frames/s
    mel       (80, crop_frames * 10)                 model target, 100 frames/s
Both are cut from the same time span, so they are aligned frame by frame.

Compared to the old SignalDataset this one:
  * reads small prepared files and can cache them all in RAM (fast)
  * draws 'samples_per_file' crops per song per epoch
  * supports deterministic crops for validation
  * splits by *song* (split_files), so validation never hears a training song
"""
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


def list_prepared_files(data_dir: Union[str, Sequence[str]]) -> List[Path]:
    """Prepared .npz files in one folder or several (e.g. real recordings + rendered MIDI)."""
    dirs = [data_dir] if isinstance(data_dir, (str, Path)) else list(data_dir)
    files = sorted(f for d in dirs for f in Path(d).glob("*.npz"))
    if not files:
        raise RuntimeError(f"No prepared .npz files in {dirs}. Run prepare_music_dataset.py first.")
    return files


def split_files(files: Sequence[Path], val_fraction: float = 0.1, seed: int = 0) -> Tuple[List[Path], List[Path]]:
    """Split by song. At least one validation file if there are >= 2 files."""
    files = list(files)
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = max(1, int(round(len(files) * val_fraction))) if len(files) > 1 else 0
    return sorted(files[n_val:]), sorted(files[:n_val])


class GestaltMelodyDataset(Dataset):
    """(gestalt crop, mel crop) pairs from prepared music files."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, files: Sequence[Path], crop_frames: int = 40, samples_per_file: int = 1,
                 deterministic: bool = False, seed: int = 0, cache: bool = True):
        super().__init__()
        self.crop_frames = crop_frames
        self.samples_per_file = samples_per_file
        self.deterministic = deterministic
        self.seed = seed
        self.cache = cache
        self._cache = {}
        self.files = []
        self.ratio: Optional[int] = None
        for path in files:
            skeleton, mel = self._read(path)
            ratio = mel.shape[1] // skeleton.shape[1]
            if self.ratio is None:
                self.ratio = ratio
            elif ratio != self.ratio:
                raise ValueError(f"{path.name}: mel/gestalt ratio {ratio} != {self.ratio}")
            if skeleton.shape[1] >= crop_frames:  # too-short songs are skipped, not crashed on
                self.files.append(path)
            if cache and path in self.files:
                self._cache[path] = (skeleton, mel)
        if not self.files:
            raise RuntimeError(f"No file is at least {crop_frames} gestalt frames long")

    @staticmethod
    def _read(path: Path):
        with np.load(path, allow_pickle=True) as d:
            sk = d["gestalt"] if "gestalt" in d else d["skeleton"]
            # pylint: disable=no-member
            return sk.astype(np.float32), d["mel"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.files) * self.samples_per_file

    def __getitem__(self, idx: int):
        path = self.files[idx // self.samples_per_file]
        skeleton, mel = self._cache[path] if path in self._cache else self._read(path)
        max_start = skeleton.shape[1] - self.crop_frames
        if self.deterministic:
            start = int(np.random.default_rng(self.seed + idx).integers(0, max_start + 1))
        else:
            start = random.randint(0, max_start)
        sk = skeleton[:, start:start + self.crop_frames]
        m = mel[:, start * self.ratio:(start + self.crop_frames) * self.ratio]
        return torch.from_numpy(np.ascontiguousarray(sk)), torch.from_numpy(np.ascontiguousarray(m))

"""Prepare music for the gestalt -> music model.

For every MusicSignal NPZ (from convert_music.py):
    stereo -> mono -> resample to 16 kHz -> (optionally truncate)
    -> mel spectrogram (80, 100 fps)  = model TARGET
    -> gestalt f(audio) (2, 10 fps)  = model INPUT
and save one small NPZ per song into the output folder (+ manifest.json).

Sizes: a 3-minute song is ~45 MB as converted 44.1 kHz float32 audio but
~1.5 MB prepared (float16 mel), so the prepared set fits in RAM.

Run from the repo root:
    python prepare_music_dataset.py --input music_data_converted/jazz --limit 50
    python prepare_music_dataset.py --input music_data_converted --max-seconds 240
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from data_classes.musicsignal import MusicSignal
from gestalt import FRAME_RATE, MEL_FRAMES_PER_SKELETON_FRAME, extract_gestalt, mel_spectrogram, resample_audio, \
    to_mono
from gestalt.audio import SAMPLE_RATE, SAMPLES_PER_SKELETON_FRAME


def prepare_audio(audio: np.ndarray, fs: float, max_seconds: float = None):
    """Mono audio at any fs -> (gestalt (2, T), mel (80, T * 10)), time-aligned.

    Exposed separately so tests (and you) can run it on synthetic audio.
    """
    audio = resample_audio(audio, fs, SAMPLE_RATE)
    if max_seconds:
        audio = audio[:int(max_seconds * SAMPLE_RATE)]
    n_frames = len(audio) // SAMPLES_PER_SKELETON_FRAME
    if n_frames == 0:
        raise ValueError("audio shorter than one gestalt frame")
    audio = audio[:n_frames * SAMPLES_PER_SKELETON_FRAME]  # whole frames only -> exact alignment
    gestalt = extract_gestalt(audio, n_frames)
    mel = mel_spectrogram(audio)[:, :n_frames * MEL_FRAMES_PER_SKELETON_FRAME]
    return gestalt, mel


def prepare_music_file(npz_path: Path, out_path: Path, max_seconds: float = None, min_seconds: float = 5.0) -> dict:
    """Prepare one MusicSignal NPZ. Returns a manifest entry."""
    music = MusicSignal.load(str(npz_path))
    duration = music.values.shape[0] / music.fs
    if duration < min_seconds:
        raise ValueError(f"too short ({duration:.1f}s)")
    gestalt, mel = prepare_audio(to_mono(music.values), music.fs, max_seconds)
    save_prepared(out_path, gestalt, mel, music.metadata.music_type, music.metadata.author, str(npz_path))
    return {"file": out_path.name, "source": str(npz_path), "music_type": music.metadata.music_type,
            "seconds": gestalt.shape[1] / FRAME_RATE}


# pylint: disable=too-many-arguments,too-many-positional-arguments
def save_prepared(out_path: Path, gestalt: np.ndarray, mel: np.ndarray, music_type: str, author: str,
                  source: str) -> None:
    """The prepared-file format read by model/gestalt_dataset.py."""
    np.savez(out_path, gestalt=gestalt, mel=mel.astype(np.float16), frame_rate=FRAME_RATE,
             mel_frames_per_gestalt_frame=MEL_FRAMES_PER_SKELETON_FRAME, music_type=music_type,
             author=author, source=source)


def main():
    """CLI entry point to prepare MusicSignal NPZ files into (gestalt, mel) pairs."""
    # song titles like 'Musètte' crash print() on a Windows cp1250 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", default=["music_data_converted/FAM"],
                        help="folders with MusicSignal NPZ files (searched recursively)")
    parser.add_argument("--output", default="data_prepared/music")
    parser.add_argument("--limit", type=int, default=None, help="max number of songs (random subset)")
    parser.add_argument("--max-seconds", type=float, default=300.0, help="truncate long pieces (0 = no limit)")
    parser.add_argument("--seed", type=int, default=86356836845)
    args = parser.parse_args()

    files = sorted(p for folder in args.input for p in Path(folder).rglob("*.npz") if p.name != "conversion_report.npz")
    if args.limit and len(files) > args.limit:
        rng = np.random.default_rng(args.seed)
        files = [files[i] for i in sorted(rng.choice(len(files), args.limit, replace=False))]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, errors = [], []
    for i, path in enumerate(files, 1):
        # parent folder in the name avoids collisions between datasets
        out_path = out_dir / f"{path.parent.name}__{path.stem}.npz"
        if out_path.exists():
            print(f"[{i}/{len(files)}] exists, skipping {out_path.name}")
            with np.load(out_path, allow_pickle=True) as d:
                manifest.append({"file": out_path.name, "source": str(path), "music_type": str(d["music_type"]),
                                 "seconds": d["gestalt"].shape[1] / FRAME_RATE})  # pylint: disable=no-member
            continue
        try:
            entry = prepare_music_file(path, out_path, args.max_seconds or None)
            manifest.append(entry)
            print(f"[{i}/{len(files)}] OK  {out_path.name} ({entry['seconds']:.0f}s)")
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{path}: {exc}")
            print(f"[{i}/{len(files)}] SKIP {path.name}: {exc}")

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"songs": manifest, "errors": errors, "frame_rate": FRAME_RATE,
                   "mel_frames_per_gestalt_frame": MEL_FRAMES_PER_SKELETON_FRAME}, f, indent=2)
    hours = sum(e["seconds"] for e in manifest) / 3600
    print(f"\nPrepared {len(manifest)} songs ({hours:.1f} h), {len(errors)} skipped -> {out_dir}")


if __name__ == "__main__":
    main()

"""Turn converted bio signals into gestalts the music model can read.

For every BioSignal NPZ (from convert_all_bio.py):
    pick a channel -> f(signal) with n_frames = target_seconds * FRAME_RATE
and save {gestalt, metadata, w} per recording (+ manifest.json).

Time mapping (your choice, it's artistic):
    --duration-mode fixed : every recording becomes --seconds of music
    --duration-mode log   : longer recordings give longer music,
                            15 s -> ~70 s, 1 h -> ~210 s, 18 h -> ~290 s (clipped to 30..360 s)

Run from the repo root:
    python prepare_bio_dataset.py                       # all of data_converted, 180 s each
    python prepare_bio_dataset.py --organism fungi --duration-mode log
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from data_classes.biosignal import BioSignal
from gestalt import FRAME_RATE, extract_gestalt, to_mono


def target_seconds(duration_s: float, mode: str = "fixed", fixed_seconds: float = 180.0) -> float:
    """Length of the generated music for a recording of 'duration_s' seconds."""
    if mode == "fixed":
        return fixed_seconds
    if mode == "log":
        return float(np.clip(60.0 * np.log10(duration_s + 1.0), 30.0, 360.0))
    raise ValueError(f"Unknown duration mode: {mode}")


def pick_channel(values: np.ndarray) -> int:
    """The most informative channel: most distinct values, then largest spread.

    Matters for the fungi CSVs: they were exported with 1 mV resolution, so on
    some electrodes the signal is only 1-5 distinct values (or all zeros),
    while another electrode of the same recording has ~100.
    """
    if values.ndim == 1 or values.shape[1] == 1:
        return 0
    n_distinct = [len(np.unique(values[:, c])) for c in range(values.shape[1])]
    spread = [float(np.std(values[:, c])) for c in range(values.shape[1])]
    return max(range(values.shape[1]), key=lambda c: (n_distinct[c], spread[c]))


def apply_speed_and_repeat(x: np.ndarray, speed: float = 1.0, repeat: float = 1.0, mirror: bool = True) -> np.ndarray:
    """Repeat and/or speed up 1D signal x before gestalt extraction.

    - repeat: number of copies (e.g. 2 or 3)
    - speed: speed multiplier (e.g. 2.0 = twice as fast, effectively 2 copies)
    - mirror: if True, alternating copies are reversed (forward, backward, forward)
      so the join boundaries have zero jump (no clicks/artifacts).
    """
    total = float(repeat * speed)
    if total <= 0 or np.isclose(total, 1.0):
        return x

    full_copies = int(total)
    frac = total - full_copies
    pieces = []
    for i in range(full_copies):
        pieces.append(x[::-1] if (mirror and i % 2 == 1) else x)
    if frac > 1e-4:
        rem_len = max(1, int(round(len(x) * frac)))
        pieces.append(x[::-1][:rem_len] if (mirror and full_copies % 2 == 1) else x[:rem_len])
    return np.concatenate(pieces)


# pylint: disable=too-many-arguments,too-many-positional-arguments
def prepare_bio_signal(bio: BioSignal, seconds: float, channel="auto", contour_mode: str = "auto",
                       notch: Optional[float] = None, speed: float = 1.0, repeat: float = 1.0,
                       mirror: bool = True):
    """BioSignal -> (gestalt (2, seconds * FRAME_RATE), info dict). channel: int or 'auto'.
    
    If 'notch' is provided (e.g. 50.0 or 60.0 Hz), an IIR notch filter is applied to remove
    mains hum before gestalt extraction.
    'speed' and 'repeat' control temporal dynamics: repeating (with mirror=True) speeds up
    slow plant signals and eliminates boundary jumps.
    """
    if notch is not None and bio.fs > 2.0 * notch:
        bio = bio.notch_filter(freq=notch)
    if bio.values.ndim == 1:
        channel = None
    elif channel == "auto":
        channel = pick_channel(bio.values)
    else:
        channel = min(int(channel), bio.values.shape[1] - 1)
    x = to_mono(bio.values, channel)

    # Speed up and/or repeat signal before gestalt extraction
    x = apply_speed_and_repeat(x, speed=speed, repeat=repeat, mirror=mirror)

    gestalt, info = extract_gestalt(x, int(round(seconds * FRAME_RATE)), contour_mode=contour_mode,
                                      return_info=True)
    info["channel"] = channel
    info["distinct_values"] = int(len(np.unique(x)))
    return gestalt, info


def main():
    """CLI entry point to convert BioSignal NPZ files into prepared gestalt NPZ files."""
    # song titles like 'Musètte' crash print() on a Windows cp1250 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data_converted")
    parser.add_argument("--output", default="data_prepared/bio")
    parser.add_argument("--organism", default=None, help="only plant / fungi / human")
    parser.add_argument("--channel", default="auto", help="channel index or 'auto' (most informative)")
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--duration-mode", choices=["fixed", "log"], default="fixed")
    parser.add_argument("--contour-mode", choices=["auto", "trend", "frequency"], default="auto")
    parser.add_argument(
        "--notch", type=float, default=None, metavar="HZ",
        help="notch filter frequency in Hz (e.g. 50 or 60) to remove mains hum",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (e.g. 2.0 or 3.0)")
    parser.add_argument("--repeat", type=float, default=1.0, help="number of times to repeat the plant signal")
    parser.add_argument("--no-mirror", action="store_true", help="use standard repeats instead of mirrored repeats")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, weights = [], defaultdict(list)
    for path in sorted(Path(args.input).glob("*.npz")):
        try:
            bio = BioSignal.load(str(path))
        except (OSError, ValueError, KeyError) as exc:
            print(f"SKIP {path.name}: {exc}")
            continue
        organism = bio.metadata.organism
        if args.organism and organism != args.organism:
            continue
        duration = bio.values.shape[0] / bio.fs
        seconds = target_seconds(duration, args.duration_mode, args.seconds)
        mirror = not args.no_mirror
        gestalt, info = prepare_bio_signal(bio, seconds, args.channel, args.contour_mode,
                                            notch=args.notch, speed=args.speed, repeat=args.repeat, mirror=mirror)
        np.savez(out_dir / path.name, gestalt=gestalt, organism=organism, species=bio.metadata.species,
                 source=str(path), original_seconds=duration, w=info["w"], frame_rate=FRAME_RATE)
        weights[organism].append(info["w"])
        manifest.append({"file": path.name, "organism": organism, "original_seconds": duration,
                         "music_seconds": seconds, "w": info["w"], "stretched": info["stretched"],
                         "channel": info["channel"], "distinct_values": info["distinct_values"]})
        if info["distinct_values"] < 10:
            print(f"   WARNING: only {info['distinct_values']} distinct values - mostly quantization, not signal")
        print(f"OK {path.name[:60]:60s} {organism:6s} {duration:9.1f}s -> {seconds:5.0f}s  w={info['w']:.3f}")

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"recordings": manifest, "frame_rate": FRAME_RATE}, f, indent=2)
    print(f"\nPrepared {len(manifest)} recordings -> {out_dir}")
    print("w = share of slow movement (1: contour follows the level, 0: contour follows oscillation speed)")
    for organism, ws in weights.items():
        print(f"  {organism:6s} n={len(ws):3d}  median w={np.median(ws):.3f}  min={np.min(ws):.3f}")


if __name__ == "__main__":
    main()

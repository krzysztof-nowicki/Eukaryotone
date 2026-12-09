"""Render MIDI files with a SoundFont and prepare them for the gestalt -> music model.

Run from the repo root:
    python prepare_midi_dataset.py --count 20 --listen 5     # quick test + 5 WAVs to listen to
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from converters.midi_converter import convert_midi, pretty_midi
from prepare_music_dataset import prepare_audio, save_prepared
from gestalt import FRAME_RATE, MEL_FRAMES_PER_SKELETON_FRAME
from gestalt.audio import SAMPLE_RATE

INDEX_NAME = "_midi_index.txt"
PIANO_PROGRAMS = set(range(8))  # General MIDI 0-7: the piano family
MANIFEST_NAME = "manifest.json"


def index_midi_files(midi_root: Path, out_dir: Path) -> list:
    """All .mid/.midi paths under midi_root, relative to it. Cached: walking 255k files is slow."""
    index_path = out_dir / INDEX_NAME
    if index_path.exists():
        return index_path.read_text(encoding="utf-8").splitlines()
    print(f"Indexing MIDI files in {midi_root} (once, cached in {index_path}) ...")
    paths = []
    for folder, _, names in os.walk(midi_root):
        paths.extend(os.path.relpath(os.path.join(folder, n), midi_root).replace("\\", "/")
                     for n in names if n.lower().endswith((".mid", ".midi")))
    paths.sort()
    index_path.write_text("\n".join(paths), encoding="utf-8")
    print(f"  {len(paths):,} MIDI files")
    return paths


RENDER_BUDGET_SECONDS = 10.0  # normal pieces take < 1 s; a few files are pathologically slow (see midi_converter)
MAX_MIDI_SECONDS = 20 * 60  # longer "pieces" are almost always broken files (a stray event hours later)


def check_midi(path: Path, min_seconds: float, min_notes_per_second: float) -> dict:
    """Parse and filter one MIDI file. Raises ValueError with the reason when rejected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            midi = pretty_midi.PrettyMIDI(str(path))
        except Exception as exc:  # pylint: disable=broad-exception-caught  # corrupt files raise anything
            raise ValueError(f"unreadable: {type(exc).__name__}") from exc
    duration = midi.get_end_time()
    if duration < min_seconds:
        raise ValueError(f"short ({duration:.0f}s)")
    if duration > MAX_MIDI_SECONDS:
        raise ValueError(f"too long ({duration / 60:.0f} min)")
    melodic = [i for i in midi.instruments if not i.is_drum and i.notes]
    if not melodic:
        raise ValueError("no melodic instrument")
    n_notes = sum(len(i.notes) for i in midi.instruments)
    if n_notes / duration < min_notes_per_second:
        raise ValueError(f"sparse ({n_notes / duration:.1f} notes/s)")
    programs = sorted({int(i.program) for i in melodic})
    has_drums = any(i.is_drum for i in midi.instruments)
    return {"midi_seconds": round(duration, 1), "programs": programs, "has_drums": has_drums,
            "solo_piano": set(programs) <= PIANO_PROGRAMS and not has_drums}


def trim_silence(audio: np.ndarray, rel_threshold: float = 1e-3) -> np.ndarray:
    """Cut leading/trailing silence (MIDI files often start with empty bars)."""
    loud = np.flatnonzero(np.abs(audio) > rel_threshold * max(float(np.abs(audio).max()), 1e-12))
    return audio[loud[0]:loud[-1] + 1] if len(loud) else audio[:0]


def folder_gb(folder: Path) -> float:
    """Return total size in gigabytes of .npz files in folder."""
    return sum(p.stat().st_size for p in folder.glob("*.npz")) / 1e9


def main():  # pylint: disable=too-many-locals,too-many-statements
    """CLI entry point to render MIDI files and save (gestalt, mel) training pairs."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # most files in the collection trigger pretty_midi's "tempo change on non-zero track" warning
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="pretty_midi")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--midi-root", default="data_music/midi/mid")
    parser.add_argument("--soundfont", default="soundfonts/GeneralUser-GS.sf2")
    parser.add_argument("--output", default="data_prepared/midi")
    parser.add_argument("--count", type=int, default=2000, help="total prepared pieces wanted in --output")
    parser.add_argument("--max-seconds", type=float, default=240.0, help="truncate long pieces")
    parser.add_argument("--min-seconds", type=float, default=30.0, help="skip shorter files (fragments)")
    parser.add_argument("--min-notes-per-second", type=float, default=1.0)
    parser.add_argument("--max-piano-share", type=float, default=0.5,
                        help="max fraction of solo-piano pieces (1 = no limit)")
    parser.add_argument("--max-gb", type=float, default=10.0, help="stop when --output reaches this size")
    parser.add_argument("--listen", type=int, default=0, help="also write the first N renders as WAV")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if pretty_midi is None:
        raise ImportError("pretty_midi is required. Install with: pip install pretty_midi")
    midi_root, out_dir = Path(args.midi_root), Path(args.output)
    if not Path(args.soundfont).exists():
        raise FileNotFoundError(f"SoundFont not found: {args.soundfont}")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / MANIFEST_NAME
    manifest = {"pieces": [], "rejected": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    done = {p["source"] for p in manifest["pieces"]} | set(manifest["rejected"])

    def save_manifest():
        manifest.update(frame_rate=FRAME_RATE, mel_frames_per_gestalt_frame=MEL_FRAMES_PER_SKELETON_FRAME,
                        soundfont=args.soundfont, seed=args.seed)
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    paths = index_midi_files(midi_root, out_dir)
    order = np.random.default_rng(args.seed).permutation(len(paths))
    listen_dir = out_dir / "listen"
    start, accepted_now = time.time(), 0
    n_piano = sum(p.get("solo_piano", False) for p in manifest["pieces"])
    quota_skipped = 0
    print(f"{len(manifest['pieces'])} pieces already prepared, target {args.count}")

    for k in order:
        if len(manifest["pieces"]) >= args.count:
            break
        rel = paths[k]
        if rel in done:
            continue
        path = midi_root / rel
        try:
            info = check_midi(path, args.min_seconds, args.min_notes_per_second)
            if info["solo_piano"] and n_piano >= args.max_piano_share * args.count:
                quota_skipped += 1  # fine file, just over quota: not marked as rejected
                continue
            # render a margin beyond --max-seconds: leading silence is trimmed afterwards
            music = convert_midi(str(path), music_type="midi", source=rel, fs=SAMPLE_RATE, soundfont=args.soundfont,
                                 max_seconds=args.max_seconds + 30.0, time_budget=RENDER_BUDGET_SECONDS)
            audio = trim_silence(music.to_mono())
            if len(audio) < args.min_seconds * SAMPLE_RATE or audio.std() < 1e-4:
                raise ValueError("silent or too short after rendering")
            gestalt, mel = prepare_audio(audio, SAMPLE_RATE, args.max_seconds)
        except (ValueError, OSError, RuntimeError, TimeoutError) as exc:
            manifest["rejected"][rel] = str(exc)
            continue

        out_path = out_dir / f"midi__{Path(rel).stem}.npz"
        save_prepared(out_path, gestalt, mel, "midi", "unknown", rel)
        manifest["pieces"].append({"file": out_path.name, "source": rel, "seconds": gestalt.shape[1] / FRAME_RATE,
                                   **info})
        accepted_now += 1
        n_piano += info["solo_piano"]
        if accepted_now <= args.listen:
            listen_dir.mkdir(exist_ok=True)
            clip = audio[:int(args.max_seconds * SAMPLE_RATE)]
            wavfile.write(listen_dir / f"{Path(rel).stem}.wav", SAMPLE_RATE,
                          (clip / max(float(np.abs(clip).max()), 1e-9) * 0.9).astype(np.float32))

        if accepted_now % 25 == 0:
            save_manifest()
            size = folder_gb(out_dir)
            rate = accepted_now / (time.time() - start)
            left = (args.count - len(manifest["pieces"])) / max(rate, 1e-9)
            print(f"  {len(manifest['pieces'])}/{args.count} prepared, {len(manifest['rejected'])} rejected, "
                  f"{size:.2f} GB, ~{left / 60:.0f} min left")
            if size >= args.max_gb:
                print(f"Stopping: {out_dir} reached --max-gb {args.max_gb}")
                break

    save_manifest()
    pieces = manifest["pieces"]
    reasons = {}
    for reason in manifest["rejected"].values():
        key = reason.split(" (")[0]
        reasons[key] = reasons.get(key, 0) + 1
    print(f"\nPrepared {len(pieces)} pieces ({sum(p['seconds'] for p in pieces) / 3600:.1f} h, "
          f"{folder_gb(out_dir):.2f} GB) -> {out_dir}")
    print(f"Rejected {len(manifest['rejected'])}: {reasons}")
    print(f"Solo piano: {n_piano} of {len(pieces)} ({quota_skipped} more skipped by --max-piano-share this run)")


if __name__ == "__main__":
    main()

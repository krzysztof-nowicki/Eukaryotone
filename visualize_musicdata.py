"""Load and visualize a converted MusicSignal NPZ."""
import argparse
from pathlib import Path

from data_classes.musicsignal import MusicSignal


def main() -> None:
    """Load a converted MusicSignal NPZ and display its info and plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=None, help="Path to a converted MusicSignal NPZ")
    args = parser.parse_args()

    if args.file:
        path = Path(args.file)
    else:
        candidates = sorted(Path("music_data_converted").rglob("*.npz"))
        if not candidates:
            raise FileNotFoundError("No converted MusicSignal NPZ files found in music_data_converted/.")
        path = candidates[0]

    musicsignal = MusicSignal.load(str(path))
    musicsignal.info()
    musicsignal.plot()


if __name__ == "__main__":
    main()

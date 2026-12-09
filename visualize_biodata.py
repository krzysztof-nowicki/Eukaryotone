"""Load and visualize a converted BioSignal NPZ."""
import argparse
from pathlib import Path

from data_classes.biosignal import BioSignal


def main() -> None:
    """Load a converted BioSignal NPZ and display its info and plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="data_converted/2nd Jan.npz", help="Path to a converted BioSignal NPZ")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        candidates = sorted(Path("data_converted").glob("*.npz"))
        if not candidates:
            raise FileNotFoundError("No converted BioSignal NPZ files found in data_converted/.")
        path = candidates[0]

    biosignal = BioSignal.load(str(path))
    biosignal.info()
    biosignal.plot()


if __name__ == "__main__":
    main()

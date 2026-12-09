"""CSV converter helpers.

This module converts simple CSV exports into the project's BioSignal
container. It avoids heavy refactoring to keep behavior stable; the
function signature is intentionally wide to preserve downstream callers.
"""

import pandas as pd
import numpy as np
from data_classes.biosignal import BioSignal


def infer_fs_from_timestamps(time_strings):
    """Estimate the sampling rate from 'HH:MM:SS' strings (median spacing).

    Returns None if the strings can't be parsed or have no spacing.
    """
    times = pd.to_timedelta(pd.Series(time_strings), errors="coerce").dropna()
    if len(times) < 2:
        return None
    step = times.diff().dropna().dt.total_seconds().median()
    return 1.0 / step if step and step > 0 else None


# The converter function is intentionally permissive in the number of
# keyword arguments it accepts (they are mapped into metadata).
# Disable pylint too-many-arguments warnings for backwards compatibility.
# pylint: disable=too-many-arguments, too-many-positional-arguments
def convert_csv(
        file_path,
        fs=None,
        channels=None,
        organism=None,
        species=None,
        recording_type=None,
        units=None,
        source=None
):
    """
    Convert CSV file to BioSignal object.

    Expected CSV format:
    HH:MM:SS, ch1, ch2, ch3, ...

    If fs is None it is inferred from the timestamps (falls back to 1 Hz).
    """

    df = pd.read_csv(file_path, header=None)
    time_strings = df.iloc[:, 0].astype(str)

    signal = (
        df.iloc[:, 1:]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )

    valid_rows = ~np.isnan(signal).any(axis=1)
    signal = signal[valid_rows]
    time_strings = time_strings[valid_rows].reset_index(drop=True)

    n_samples = signal.shape[0]
    fs_source = "given"
    if fs is None:
        fs = infer_fs_from_timestamps(time_strings) or 1.0
        fs_source = "inferred_from_timestamps"

    time = np.arange(n_samples, dtype=np.float64) / fs

    if channels is None:
        channels = [f"Ch{i + 1}" for i in range(signal.shape[1])]

    metadata = {
        "source_file": str(file_path),
        "original_format": "CSV",
        "original_time": time_strings.tolist(),
        "n_rows": len(df),
        "n_samples": n_samples,
        "n_channels": signal.shape[1],
        "fs_source": fs_source,
    }

    # Use the new structured BioSignal factory which accepts primitive
    # parts and builds Signal/Metadata internally.
    return BioSignal.from_parts(
        values=signal,
        fs=fs,
        channels=channels,
        time=time,
        organism=organism or "unknown",
        species=species or "unknown",
        recording_type=recording_type or "Differential CSV",
        units=units or "unknown",
        source=source or "CSV_data",
        extra=metadata,
    )

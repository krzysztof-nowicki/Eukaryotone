"""Explore converted signals (BioSignal and MusicSignal NPZ files) with pandas and matplotlib.

    from data_explorer import DataExplorer
    ex = DataExplorer()                        # scans data_converted + music_data_converted
    ex.catalog                                 # DataFrame, one row per NPZ, no samples loaded
    ex.summary()                               # files / hours / fs / size per group
    ex.select(organism="fungi")                # filtered catalog (plain pandas from there on)
    ex.plot_overview()                         # what is in the database
    ex.plot_signal("2nd Jan")                  # trace envelope + spectrogram + PSD + histogram
    ex.plot_spectra(per_group=5)               # cross-organism normalized spectra
    ex.plot_gestalt("2nd Jan", seconds=60)    # the gestalt the model will see
    feats = ex.features(ex.select(domain="bio"))
    ex.plot_features(feats)

The catalog only reads NPZ headers (shape, fs, metadata strings), never the
signal arrays, and is cached per data folder in '.catalog_cache.pkl' keyed by
file size + mtime: the first scan of a slow disk can take minutes, later ones
only read new or changed files.

Signals can be referred to by file name without extension ("2nd Jan"), by
path relative to their data folder, or by a catalog row.

Run as a script for a text summary and the overview figure:
    python data_explorer.py [--roots data_converted music_data_converted] [--rebuild]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal as scipy_signal
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from data_classes.biosignal import BioSignal
from data_classes.musicsignal import MusicSignal
from data_classes.signal_base import Signal

DEFAULT_ROOTS = ("data_converted", "music_data_converted")
CACHE_NAME = ".catalog_cache.pkl"
SignalKey = Union[str, pd.Series]

# Colors follow the entity, never its rank: plant is always blue, fungi always orange...
# (validated categorical palette, slots 1-3 are safe together on every chart form)
GROUP_COLORS = {"plant": "#2a78d6", "fungi": "#eb6834", "human": "#1baf7a", "music": "#6250d6",
                "unknown": "#8a8984"}
EXTRA_COLORS = ("#eda100", "#e87ba4", "#008300", "#e34948")
GROUP_ORDER = tuple(GROUP_COLORS)
INK, INK_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e5e4df"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "planty_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
STYLE = {
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.5, "legend.frameon": False, "legend.fontsize": 8,
}


# ---------------------------------------------------------------- catalog

def _read_header(path: Path) -> Dict:
    """Shape + scalar fields of one NPZ, without reading the signal array."""
    with np.load(path, allow_pickle=True) as data:
        with data.zip.open("signal.npy") as f:
            version = np.lib.format.read_magic(f)
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, _, _ = reader(f)
        fields = {key: data[key].tolist() for key in data.files if key not in ("signal", "time", "metadata")}
    n_samples = int(shape[0])
    n_channels = int(shape[1]) if len(shape) > 1 else 1
    fs = float(fields.get("fs", 0.0))
    domain = "bio" if "organism" in fields else "music" if "author" in fields else "unknown"
    return {
        "domain": domain,
        "group": fields.get("organism", "unknown") if domain == "bio" else domain,
        "subgroup": fields.get("species") if domain == "bio" else fields.get("music_type"),
        "fs": fs,
        "n_samples": n_samples,
        "n_channels": n_channels,
        "duration_s": n_samples / fs if fs else np.nan,
        "channels": ", ".join(str(c) for c in fields.get("channel_names", [])),
        **{key: str(fields[key]) for key in ("organism", "species", "recording_type", "units", "source",
                                             "author", "music_type") if key in fields},
    }


def _scan_root(root: Path, rebuild: bool = False) -> pd.DataFrame:
    """Catalog of one data folder, reusing the cache for unchanged files."""
    cache_path = root / CACHE_NAME
    cached = pd.read_pickle(cache_path) if cache_path.exists() and not rebuild else pd.DataFrame()
    cached = cached.set_index("relpath") if not cached.empty else cached

    rows: List[Dict] = []
    fresh = 0
    for path in sorted(root.rglob("*.npz")):
        relpath = path.relative_to(root).as_posix()
        stat = path.stat()
        if relpath in cached.index:
            old = cached.loc[relpath]
            if old["size_mb"] == stat.st_size / 1e6 and old["mtime"] == stat.st_mtime:
                rows.append({"relpath": relpath, **old.to_dict()})
                continue
        if fresh == 0:
            print(f"Reading NPZ headers in {root} (cached in {CACHE_NAME}) ...")
        fresh += 1
        try:
            header = _read_header(path)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[SKIP] {relpath}: {exc}")
            continue
        rows.append({"relpath": relpath, "name": path.stem, "path": str(path.resolve()), "root": str(root),
                     **header, "size_mb": stat.st_size / 1e6, "mtime": stat.st_mtime})
        if fresh % 100 == 0:
            print(f"  {fresh} files read")

    df = pd.DataFrame(rows)
    if fresh or len(df) != len(cached):
        df.to_pickle(cache_path)
    return df


def _ordered_groups(groups: Iterable[str]) -> List[str]:
    present = set(groups)
    return [g for g in GROUP_ORDER if g in present] + sorted(present - set(GROUP_ORDER))


def _time_unit(seconds: float):
    """(divisor, label) that keeps a time axis readable."""
    if seconds >= 3 * 3600:
        return 3600.0, "h"
    if seconds >= 3 * 60:
        return 60.0, "min"
    return 1.0, "s"


def _envelope(x: np.ndarray, max_points: int):
    """(bin centers, min, max) per bin: keeps spikes visible, unlike interpolation."""
    n = len(x)
    if n <= max_points:
        idx = np.arange(n)
        return idx, x, x
    k = n // max_points
    binned = x[:k * max_points].reshape(max_points, k)
    return np.arange(max_points) * k + k / 2, binned.min(axis=1), binned.max(axis=1)


def _welch(x: np.ndarray, fs: float):
    """Welch PSD without the DC bin."""
    nperseg = int(np.clip(2 ** np.floor(np.log2(max(len(x) / 8, 1))), 16, 65536))
    freqs, psd = scipy_signal.welch(x - x.mean(), fs=fs, nperseg=min(nperseg, len(x)))
    return freqs[1:], psd[1:]


def _channel_label(sig: Signal, channel: Optional[int]) -> str:
    return "mean of channels" if channel is None else f"channel {sig.channels[channel]}"


# ---------------------------------------------------------------- explorer

class DataExplorer:
    """Catalog + plots over one or more folders of converted NPZ signals."""

    def __init__(self, roots: Sequence[str] = DEFAULT_ROOTS, rebuild: bool = False):
        frames = [_scan_root(Path(r), rebuild) for r in roots if Path(r).exists()]
        frames = [f for f in frames if not f.empty]
        if not frames:
            raise FileNotFoundError(f"No NPZ files found in {list(roots)}")
        df = pd.concat(frames, ignore_index=True)
        groups = _ordered_groups(df["group"])
        df["group"] = pd.Categorical(df["group"], categories=groups, ordered=True)
        df["domain"] = df["domain"].astype("category")
        self.catalog = df.drop(columns=["mtime"])
        extra = iter(EXTRA_COLORS * 4)
        self.colors = {g: GROUP_COLORS.get(g) or next(extra) for g in groups}

    # ---------------- querying

    def select(self, **filters) -> pd.DataFrame:
        """Catalog rows matching every filter: a value, a list of values or a predicate.

        ex.select(organism="plant", n_channels=1)
        ex.select(group=["plant", "fungi"], duration_s=lambda d: d > 600)
        """
        mask = pd.Series(True, index=self.catalog.index)
        for column, wanted in filters.items():
            col = self.catalog[column]
            if callable(wanted):
                mask &= col.map(wanted).fillna(False).astype(bool)
            elif isinstance(wanted, (list, tuple, set)):
                mask &= col.isin(wanted)
            else:
                mask &= col == wanted
        return self.catalog[mask]

    def summary(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Files, total hours, typical length, sampling rates and disk size per group."""
        df = self.catalog if df is None else df
        return df.groupby("group", observed=True).agg(
            files=("name", "size"),
            subgroups=("subgroup", "nunique"),
            hours=("duration_s", lambda s: round(s.sum() / 3600, 1)),
            median_min=("duration_s", lambda s: round(s.median() / 60, 1)),
            fs_hz=("fs", lambda s: ", ".join(f"{v:g}" for v in sorted(s.unique()))),
            channels=("n_channels", lambda s: f"{s.min()}-{s.max()}" if s.min() != s.max() else str(s.min())),
            size_gb=("size_mb", lambda s: round(s.sum() / 1000, 2)),
        )

    def row(self, key: SignalKey) -> pd.Series:
        """Catalog row for a name, relative path or row."""
        if isinstance(key, pd.Series):
            return key
        hits = self.catalog[(self.catalog["name"] == key) | (self.catalog["relpath"] == key)]
        if len(hits) == 1:
            return hits.iloc[0]
        if len(hits) > 1:
            raise KeyError(f"'{key}' is ambiguous, use a relative path: {hits['relpath'].tolist()}")
        close = self.catalog[self.catalog["name"].str.contains(str(key), case=False, regex=False)]
        raise KeyError(f"No signal named '{key}'. Similar: {close['name'].head(10).tolist()}")

    def load(self, key: SignalKey) -> Signal:
        """Full BioSignal / MusicSignal for a catalog entry."""
        row = self.row(key)
        cls = MusicSignal if row["domain"] == "music" else BioSignal
        return cls.load(row["path"])

    def _mono(self, sig: Signal, channel: Union[int, str, None]):
        """(1D signal, channel index or None). 'auto' picks the bio pipeline's channel."""
        if channel == "auto":
            if isinstance(sig, BioSignal):
                from prepare_bio_dataset import pick_channel  # pylint: disable=import-outside-toplevel
                channel = pick_channel(sig.values)
            else:
                channel = None
        if channel is not None:
            channel = min(int(channel), sig.n_channels - 1)
        return sig.to_mono(channel), channel

    # ---------------- plots

    def plot_overview(self, df: Optional[pd.DataFrame] = None, show: bool = True) -> plt.Figure:
        """Files and hours per group, recording lengths and sampling rates."""
        df = self.catalog if df is None else df
        groups = [g for g in df["group"].cat.categories if (df["group"] == g).any()]
        counts = df.groupby("group", observed=True).size().reindex(groups)
        hours = (df.groupby("group", observed=True)["duration_s"].sum() / 3600).reindex(groups)
        colors = [self.colors[g] for g in groups]
        y = np.arange(len(groups))
        rng = np.random.default_rng(0)

        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(2, 2, figsize=(12, 1.6 + 0.55 * len(groups) * 2), sharey=True)
            for ax, values, title, fmt in ((axes[0, 0], counts, "Recordings per group", "{:,.0f}"),
                                           (axes[0, 1], hours, "Recorded hours per group", "{:,.1f} h")):
                ax.barh(y, values, color=colors, height=0.6, edgecolor="#fcfcfb", linewidth=2)
                for yi, v in zip(y, values):
                    ax.text(v, yi, "  " + fmt.format(v), va="center", fontsize=8, color=INK_SECONDARY)
                ax.set_title(title)
                ax.grid(axis="y", visible=False)
                ax.margins(x=0.15)

            for ax, column, title, label in ((axes[1, 0], "duration_s", "Recording length", "seconds (log)"),
                                             (axes[1, 1], "fs", "Sampling rate", "Hz (log)")):
                for yi, g in zip(y, groups):
                    vals = df.loc[df["group"] == g, column].dropna().to_numpy()
                    jitter = rng.uniform(-0.2, 0.2, len(vals))
                    ax.scatter(vals, yi + jitter, s=14, color=self.colors[g], alpha=0.55, linewidths=0)
                    if len(vals):
                        ax.plot([np.median(vals)] * 2, [yi - 0.3, yi + 0.3], color=INK, linewidth=2)
                ax.set_xscale("log")
                ax.set_title(title)
                ax.set_xlabel(f"{label}; black tick = median")
                ax.grid(axis="y", visible=False)

            axes[0, 0].set_yticks(y, groups)
            axes[0, 0].invert_yaxis()
            fig.suptitle(f"{len(df):,} signals, {df['duration_s'].sum() / 3600:,.0f} hours, "
                         f"{df['size_mb'].sum() / 1000:,.1f} GB", x=0.01, ha="left", color=INK)
            fig.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_signal(self, key: SignalKey, channel: Union[int, str, None] = "auto", max_points: int = 4000,
                    show: bool = True) -> plt.Figure:
        """All channels as min/max envelopes, plus spectrogram, PSD and value histogram of one channel.

        channel: index, None (mean of channels) or 'auto' (bio: the pipeline's pick, music: mean).
        """
        row = self.row(key)
        sig = self.load(row)
        x, channel = self._mono(sig, channel)
        div, unit = _time_unit(sig.duration)
        color = self.colors.get(row["group"], GROUP_COLORS["unknown"])
        shown = min(sig.n_channels, 8)

        with plt.rc_context(STYLE):
            fig = plt.figure(figsize=(13, 1.1 * shown + 4.2), layout="constrained")
            grid = fig.add_gridspec(shown + 1, 3, height_ratios=[1] * shown + [3.2])
            trace_axes = []
            for i in range(shown):
                ax = fig.add_subplot(grid[i, :], sharex=trace_axes[0] if trace_axes else None)
                idx, lo, hi = _envelope(sig.values[:, i].astype(np.float64), max_points)
                t = idx / sig.fs / div
                ax.fill_between(t, lo, hi, color=color, linewidth=0.8, edgecolor=color,
                                alpha=1.0 if i == channel or channel is None else 0.45)
                ax.set_ylabel(str(sig.channels[i]), rotation=0, ha="right", va="center")
                ax.tick_params(labelbottom=i == shown - 1)
                trace_axes.append(ax)
            trace_axes[-1].set_xlabel(f"time ({unit})")
            more = f" (first {shown} of {sig.n_channels} channels)" if sig.n_channels > shown else ""
            units = (
                row.get("units")
                if row.get("units") not in (None, "unknown") and pd.notna(row.get("units"))
                else ""
            )
            trace_axes[0].set_title(f"{row['name']}  ·  {row['group']} / {row['subgroup']}  ·  {sig.fs:g} Hz, "
                                    f"{sig.duration / div:.1f} {unit}{more}" + (f"  ·  {units}" if units else ""))

            ax_spec, ax_psd, ax_hist = (fig.add_subplot(grid[shown, k]) for k in range(3))
            self._draw_spectrogram(ax_spec, x, sig.fs, div, unit)
            ax_spec.set_title(f"Spectrogram, {_channel_label(sig, channel)}")

            freqs, psd = _welch(x, sig.fs)
            ax_psd.loglog(freqs, psd, color=color)
            ax_psd.set_title("Power spectral density")
            ax_psd.set_xlabel("frequency (Hz)")
            ax_psd.set_ylabel("power / Hz")

            ax_hist.hist(x, bins=100, color=color, edgecolor="#fcfcfb", linewidth=0.3)
            ax_hist.set_yscale("log")
            ax_hist.set_title(f"Values ({len(np.unique(x)):,} distinct)")
            ax_hist.set_xlabel(units or "value")
            ax_hist.set_ylabel("samples (log)")
        if show:
            plt.show()
        return fig

    @staticmethod
    def _draw_spectrogram(ax: plt.Axes, x: np.ndarray, fs: float, div: float, unit: str) -> None:
        if len(x) < 128:
            ax.text(0.5, 0.5, "too short", transform=ax.transAxes, ha="center", color=INK_SECONDARY)
            return
        nperseg = int(np.clip(2 ** np.floor(np.log2(len(x) / 300)), 64, 16384))
        freqs, times, power = scipy_signal.spectrogram(x - x.mean(), fs=fs, nperseg=nperseg,
                                                       noverlap=nperseg // 2)
        db = 10 * np.log10(power + 1e-30)
        # exact zeros (quantized, flat stretches) sit at -300 dB; scale on real power, show 80 dB of range
        vmax = np.percentile(db[power > 0], 99.5) if (power > 0).any() else 0.0
        vmin = max(np.percentile(db[power > 0], 5) if (power > 0).any() else vmax - 80, vmax - 80)
        mesh = ax.pcolormesh(times / div, freqs, db, cmap=SEQUENTIAL, vmin=vmin, vmax=vmax, shading="auto",
                             rasterized=True)
        ax.figure.colorbar(mesh, ax=ax, label="dB", pad=0.01)
        ax.set_xlabel(f"time ({unit})")
        ax.set_ylabel("frequency (Hz)")
        ax.grid(False)

    def plot_spectra(self, df: Optional[pd.DataFrame] = None, per_group: int = 5, seed: int = 0,
                     show: bool = True) -> plt.Figure:
        """Normalized PSDs of a random sample per group: thin lines per signal, thick = group median.

        Each PSD is divided by its total power, so units (mV, uS, audio) cancel and
        only the *shape* of the spectrum is compared across organisms.
        """
        df = self.catalog if df is None else df
        rng = np.random.default_rng(seed)
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=(11, 6))
            for group in [g for g in df["group"].cat.categories if (df["group"] == g).any()]:
                rows = df[df["group"] == group]
                rows = rows.iloc[sorted(rng.choice(len(rows), min(per_group, len(rows)), replace=False))]
                curves = []
                for _, row in rows.iterrows():
                    sig = self.load(row)
                    freqs, psd = _welch(self._mono(sig, "auto")[0], sig.fs)
                    total = np.trapezoid(psd, freqs)
                    if total <= 0:
                        continue
                    psd = psd / total
                    ax.loglog(freqs, psd, color=self.colors[group], linewidth=0.8, alpha=0.3)
                    curves.append((freqs, psd))
                if not curves:
                    continue
                lo = max(c[0][0] for c in curves)
                hi = min(c[0][-1] for c in curves)
                if hi > lo:
                    grid = np.logspace(np.log10(lo), np.log10(hi), 300)
                    median = np.median([np.interp(grid, f, p) for f, p in curves], axis=0)
                    ax.loglog(grid, median, color=self.colors[group], linewidth=2.2,
                              label=f"{group} (median of {len(curves)})")
            ax.set_title("Spectral shape by group (PSD / total power)")
            ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("relative power density (1/Hz)")
            ax.legend(loc="lower left")
            fig.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_gestalt(self, key: SignalKey, seconds: Optional[float] = None, channel: Union[int, str, None] = "auto",
                      notch: Optional[Union[float, bool]] = None, show: bool = True) -> plt.Figure:
        """The input signal next to the gestalt (contour, energy) the music model receives.

        Uses the same code path as prepare_bio_dataset / prepare_music_dataset.
        Bio: the recording is mapped onto 'seconds' of music (default 60).
        Music: real time, truncated to 'seconds' if given.
        If 'notch' is given (e.g. 50.0 or True for 50 Hz), an IIR notch filter is applied
        before gestalt extraction.
        """
        # pylint: disable=import-outside-toplevel
        from gestalt import FRAME_RATE, extract_gestalt
        from gestalt.audio import SAMPLE_RATE, resample_audio

        row = self.row(key)
        sig = self.load(row)
        notch_str = ""
        if notch:
            notch_freq = 50.0 if notch is True else float(notch)
            if sig.fs > 2.0 * notch_freq:
                sig = sig.notch_filter(freq=notch_freq)
                notch_str = f" (notch {notch_freq:.0f} Hz)"
        x, channel = self._mono(sig, channel)
        if row["domain"] == "music":
            audio = resample_audio(x, sig.fs, SAMPLE_RATE)
            if seconds:
                audio = audio[:int(seconds * SAMPLE_RATE)]
            gestalt, info = extract_gestalt(audio, max(1, len(audio) * FRAME_RATE // SAMPLE_RATE), return_info=True)
            x = x[:int(len(audio) / SAMPLE_RATE * sig.fs)]
        else:
            gestalt, info = extract_gestalt(x, int(round((seconds or 60.0) * FRAME_RATE)), return_info=True)

        color = self.colors.get(row["group"], GROUP_COLORS["unknown"])
        div, unit = _time_unit(len(x) / sig.fs)
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(3, 1, figsize=(12, 7), height_ratios=[1.3, 1, 1])
            idx, lo, hi = _envelope(x, 4000)
            axes[0].fill_between(idx / sig.fs / div, lo, hi, color=color, linewidth=0.8, edgecolor=color)
            axes[0].set_title(f"{row['name']}  ·  input{notch_str}, {_channel_label(sig, channel)}")
            axes[0].set_xlabel(f"recording time ({unit})")
            t_music = np.arange(gestalt.shape[1]) / FRAME_RATE
            for ax, curve, title in ((axes[1], gestalt[0], "Contour (where is it)"),
                                     (axes[2], gestalt[1], "Energy (how much is going on)")):
                ax.plot(t_music, curve, color=INK, linewidth=1.5)
                ax.axhline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle=":")
                ax.set_ylim(0, 1)
                ax.set_title(title)
                ax.set_xlabel("music time (s)")
            axes[1].text(0.995, 0.95, f"w = {info['w']:.2f}  (1 = trend, 0 = oscillation speed)"
                         + ("  ·  stretched" if info["stretched"] else ""),
                         transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color=INK_SECONDARY)
            fig.tight_layout()
        if show:
            plt.show()
        return fig

    # ---------------- features

    def features(self, df: Optional[pd.DataFrame] = None, channel: Union[int, str, None] = "auto",
                 gestalt_frames: int = 600) -> pd.DataFrame:
        """Per-signal statistics as a DataFrame (loads every signal in df - filter first for music).

        flat_fraction : share of consecutive samples that are identical (quantization / clipping / dropouts)
        gestalt_w    : blend weight of the gestalt contour at 'gestalt_frames' frames
                        (1 = slow trend dominates, 0 = oscillation speed dominates)
        """
        from gestalt import extract_gestalt  # pylint: disable=import-outside-toplevel

        df = self.catalog if df is None else df
        records = []
        for i, (_, row) in enumerate(df.iterrows(), 1):
            print(f"\r  features {i}/{len(df)}: {row['name'][:50]:<50}", end="", flush=True)
            try:
                sig = self.load(row)
            except (OSError, ValueError, KeyError) as exc:
                print(f"\n[SKIP] {row['relpath']}: {exc}")
                continue
            x, picked = self._mono(sig, channel)
            freqs, psd = _welch(x, sig.fs)
            power = psd.sum()
            _, info = extract_gestalt(x, gestalt_frames, return_info=True)
            records.append({
                "relpath": row["relpath"],
                "channel": -1 if picked is None else picked,
                "mean": x.mean(),
                "std": x.std(),
                "ptp": np.ptp(x),
                "skew": stats.skew(x),
                "kurtosis": stats.kurtosis(x),
                "distinct_values": len(np.unique(x)),
                "flat_fraction": float(np.mean(np.diff(x) == 0)) if len(x) > 1 else 1.0,
                "dominant_hz": freqs[np.argmax(psd)] if power > 0 else np.nan,
                "centroid_hz": (freqs * psd).sum() / power if power > 0 else np.nan,
                "gestalt_w": info["w"],
            })
        print()
        feats = pd.DataFrame(records)
        meta = df[["relpath", "name", "domain", "group", "subgroup", "fs", "duration_s"]]
        return meta.merge(feats, on="relpath", how="inner")

    def plot_features(self, feats: pd.DataFrame, columns: Optional[List[str]] = None,
                      show: bool = True) -> plt.Figure:
        """One small panel per feature: every signal is a dot, rows are groups, black tick = median."""
        columns = columns or ["std", "kurtosis", "flat_fraction", "dominant_hz", "centroid_hz", "gestalt_w"]
        groups = [g for g in feats["group"].cat.categories if (feats["group"] == g).any()]
        rng = np.random.default_rng(0)
        n_cols = 3
        n_rows = int(np.ceil(len(columns) / n_cols))
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, (0.45 * len(groups) + 1.2) * n_rows),
                                     sharey=True, squeeze=False)
            for ax, column in zip(axes.flat, columns):
                values = feats[column].astype(float)
                positive = values[values > 0]
                use_log = len(positive) == values.notna().sum() and positive.max() / positive.min() > 100
                for yi, g in enumerate(groups):
                    v = values[feats["group"] == g].dropna().to_numpy()
                    ax.scatter(v, yi + rng.uniform(-0.2, 0.2, len(v)), s=14, color=self.colors[g], alpha=0.6,
                               linewidths=0)
                    if len(v):
                        ax.plot([np.median(v)] * 2, [yi - 0.3, yi + 0.3], color=INK, linewidth=2)
                if use_log:
                    ax.set_xscale("log")
                ax.set_title(column + (" (log)" if use_log else ""))
                ax.grid(axis="y", visible=False)
            for ax in list(axes.flat)[len(columns):]:
                ax.set_visible(False)
            axes[0, 0].set_yticks(range(len(groups)), groups)
            axes[0, 0].invert_yaxis()
            fig.tight_layout()
        if show:
            plt.show()
        return fig


def main():
    """Print the catalog summary and show the overview figure."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS))
    parser.add_argument("--rebuild", action="store_true", help="ignore the cached catalog")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    explorer = DataExplorer(args.roots, rebuild=args.rebuild)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(explorer.summary())
        print()
        print(explorer.catalog.groupby(["group", "subgroup"], observed=True).size()
              .sort_values(ascending=False).head(20).to_string())
    if not args.no_plot:
        explorer.plot_overview()


if __name__ == "__main__":
    main()

"""Eukaryotone Interactive Demo: Convert any biosignal, audio file, or mic recording into music.

Launch locally:
    python demo_app.py

Launch headless:
    python demo_app.py --host 0.0.0.0 --port 8000 --no-browser
"""
# pylint: disable=too-many-lines
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
import webbrowser
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.io import wavfile
import torch
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# pylint: disable=wrong-import-position
from converters import convert_csv, convert_edf, convert_midi, convert_mp3, convert_wav
from data_classes.biosignal import BioSignal
from data_classes.musicsignal import MusicSignal
from experiments.common import extract_midi_metrics, extract_stage_curves, write_wav_pcm16
from experiments.synth_toolkit import get_conditioning_summary, synthesize_ablation
from gestalt import FRAME_RATE, SAMPLE_RATE, extract_gestalt, to_mono
from model.gestalt_generate import follow_scores, load_model
# pylint: enable=wrong-import-position

CHECKPOINTS_DIR = PROJECT_ROOT / "model" / "output"
FALLBACK_CHECKPOINT = CHECKPOINTS_DIR / "gestalt_flow_extended_classical_jazz_s2000_lr0.0004_b16_c8.0s.pth"
PREFERRED_CHECKPOINT = CHECKPOINTS_DIR / "gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth"
SOUNDFONT_PATH = PROJECT_ROOT / "soundfonts" / "GeneralUser-GS.sf2"
DEMO_SAMPLES_DIR = PROJECT_ROOT / "demo_samples"

SUPPORTED_EXTENSIONS = (".wav", ".edf", ".csv", ".mp3", ".mid", ".midi", ".npz")
CFG_SCALE = 3.5
MAX_CACHE_ITEMS = 24

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, Any] = {}
_ARTIFACTS_LOCK = threading.Lock()
_ARTIFACTS: "OrderedDict[str, Tuple[bytes, str]]" = OrderedDict()

PRESET_FILES: Dict[str, Dict[str, str]] = {
    "mimosa_tap": {
        "label": "Plant: Mimosa pudica (Tap WAV)",
        "file": "mimosa_tap.wav",
        "kind": "bio",
    },
    "dionaea_resting": {
        "label": "Plant: Dionaea Venus Flytrap (Gestalt NPZ)",
        "file": "dionaea_resting_gestalt.npz",
        "kind": "bio",
    },
    "fungi_mycelium": {
        "label": "Fungi: Pleurotus Mycelium (CSV)",
        "file": "fungi_mycelium.csv",
        "kind": "bio",
    },
    "human_sleep_eeg": {
        "label": "Human: Sleep EEG n16 (BioSignal NPZ)",
        "file": "human_sleep_eeg.npz",
        "kind": "bio",
    },
}


class GenerateRequest(BaseModel):
    """JSON payload for /api/generate (no python-multipart required)."""

    filename: Optional[str] = None
    content_b64: Optional[str] = None
    preset_id: Optional[str] = None
    source_kind: str = Field(default="file", pattern="^(file|mic|preset)$")
    duration_s: float = Field(default=15.0, ge=4.0, le=30.0)
    synth_mode: str = Field(default="both", pattern="^(ensemble|piano|both)$")
    contour_mode: str = Field(default="auto", pattern="^(auto|trend|frequency)$")
    channel: Optional[int] = Field(default=None, ge=0, le=64)
    csv_fs_hz: Optional[float] = Field(default=None, gt=0.0, le=200000.0)


def _download_if_configured(target: Path, env_var: str) -> None:
    """Download a missing model or SoundFont asset when an override URL env var is set."""
    if target.exists():
        return
    url = os.environ.get(env_var, "").strip()
    if not url:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[demo] Downloading {target.name} from {env_var}...")
    urllib.request.urlretrieve(url, str(target))


def _ensure_assets() -> Tuple[Path, Path]:
    """Ensure model checkpoint and SoundFont exist locally (or download via env URLs)."""
    _download_if_configured(PREFERRED_CHECKPOINT, "EUKARYOTONE_CHECKPOINT_URL")
    _download_if_configured(SOUNDFONT_PATH, "EUKARYOTONE_SOUNDFONT_URL")

    if PREFERRED_CHECKPOINT.exists():
        ckpt = PREFERRED_CHECKPOINT
    elif FALLBACK_CHECKPOINT.exists():
        ckpt = FALLBACK_CHECKPOINT
    else:
        raise FileNotFoundError(
            f"Model checkpoint not found at '{PREFERRED_CHECKPOINT}'. "
            "Place a trained .pth checkpoint in model/output/ or set EUKARYOTONE_CHECKPOINT_URL."
        )

    if not SOUNDFONT_PATH.exists():
        raise FileNotFoundError(
            f"SoundFont not found at '{SOUNDFONT_PATH}'. "
            "Place GeneralUser-GS.sf2 in soundfonts/ or set EUKARYOTONE_SOUNDFONT_URL."
        )
    return ckpt, SOUNDFONT_PATH


def _get_model() -> Tuple[torch.nn.Module, int, str, str]:
    """Lazily load and cache the flagship GestaltFlow model."""
    with _MODEL_LOCK:
        if "model" in _MODEL_CACHE:
            return (
                _MODEL_CACHE["model"],
                _MODEL_CACHE["upsample"],
                _MODEL_CACHE["device"],
                _MODEL_CACHE["ckpt_name"],
            )
        ckpt_path, _ = _ensure_assets()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, upsample = load_model(str(ckpt_path), device=device)
        _MODEL_CACHE.update(
            {
                "model": model,
                "upsample": upsample,
                "device": device,
                "ckpt_name": ckpt_path.name,
            }
        )
        return model, upsample, device, ckpt_path.name


def _store_artifact(data: bytes, media_type: str, ext: str) -> str:
    """Store generated WAV/MIDI/PNG bytes in a bounded in-memory cache."""
    key = f"{uuid.uuid4().hex}.{ext}"
    with _ARTIFACTS_LOCK:
        _ARTIFACTS[key] = (data, media_type)
        while len(_ARTIFACTS) > MAX_CACHE_ITEMS * 5:
            _ARTIFACTS.popitem(last=False)
    return f"/api/artifact/{key}"


def _read_wav_fallback(file_path: Path) -> BioSignal:
    """Load PCM or IEEE-float WAV files when standard wave module cannot decode float WAVs."""
    try:
        return convert_wav(str(file_path))
    except (wave.Error, ValueError):
        fs, arr = wavfile.read(str(file_path))
        vals = np.asarray(arr, dtype=np.float32)
        if vals.ndim == 1:
            vals = vals[:, None]
        n_ch = vals.shape[1]
        return BioSignal.from_parts(
            values=vals,
            fs=float(fs),
            channels=[f"Ch{i + 1}" for i in range(n_ch)],
            recording_type="WAV",
            source="WAV_scipy_fallback",
        )


def _read_csv_with_fallback(file_path: Path, csv_fs_hz: Optional[float]) -> BioSignal:
    """Load HH:MM:SS plant/fungi CSV via convert_csv, or fall back to plain numeric CSV."""
    sig = convert_csv(str(file_path), fs=csv_fs_hz)
    if sig.values.size > 0 and sig.values.shape[1] > 0:
        return sig

    df = pd.read_csv(file_path)
    num_df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
    if num_df.empty:
        # Retry without header row
        df = pd.read_csv(file_path, header=None)
        num_df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
    if num_df.empty:
        raise ValueError("CSV file contains no valid numeric signal columns.")

    vals = num_df.to_numpy(dtype=np.float32)
    fs = float(csv_fs_hz) if csv_fs_hz else 100.0
    return BioSignal.from_parts(
        values=vals,
        fs=fs,
        channels=[str(c) for c in num_df.columns],
        recording_type="Numeric CSV",
        source="CSV_numeric_fallback",
    )


def _resample_gestalt(arr: np.ndarray, n_frames: int) -> np.ndarray:
    """Crop or resize a precomputed (2, T) gestalt to (2, n_frames)."""
    if arr.shape[1] >= n_frames:
        return arr[:, :n_frames].astype(np.float32, copy=False)
    t_old = np.linspace(0.0, 1.0, arr.shape[1])
    t_new = np.linspace(0.0, 1.0, n_frames)
    c0 = np.interp(t_new, t_old, arr[0])
    c1 = np.interp(t_new, t_old, arr[1])
    return np.stack([c0, c1]).astype(np.float32)


def _load_input_signal(
    file_path: Path,
    *,
    n_frames: int,
    channel: Optional[int],
    contour_mode: str,
    csv_fs_hz: Optional[float],
    soundfont_path: Path,
    source_kind: str,
) -> Dict[str, Any]:
    """Load any supported project format and extract its (2, n_frames) Gestalt."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported format '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")

    if ext == ".npz":
        with np.load(file_path, allow_pickle=True) as data:
            keys = set(data.files)
            if "gestalt" in keys or "skeleton" in keys:
                key = "gestalt" if "gestalt" in keys else "skeleton"
                raw_g = np.asarray(data[key], dtype=np.float32)
                gestalt = _resample_gestalt(raw_g, n_frames)
                w_val = float(data["w"]) if "w" in keys and np.isfinite(float(data["w"])) else 1.0
                return {
                    "gestalt": gestalt,
                    "w": w_val,
                    "mono": None,
                    "fs": float(FRAME_RATE),
                    "channels": ["gestalt_contour", "gestalt_energy"],
                    "raw_audio": None,
                    "format_label": "Prepared Gestalt NPZ",
                    "input_seconds": float(gestalt.shape[1] / FRAME_RATE),
                }
            if "signal" in keys:
                sig = MusicSignal.load(str(file_path)) if "author" in keys else BioSignal.load(str(file_path))
                fmt_label = "MusicSignal NPZ" if "author" in keys else "BioSignal NPZ"
            else:
                first_arr = np.asarray(data[data.files[0]], dtype=np.float32)
                if first_arr.ndim == 1:
                    first_arr = first_arr[:, None]
                sig = BioSignal.from_parts(
                    values=first_arr,
                    fs=csv_fs_hz or 100.0,
                    channels=[f"Ch{i + 1}" for i in range(first_arr.shape[1])],
                )
                fmt_label = "Array NPZ"
    elif ext == ".wav":
        sig = _read_wav_fallback(file_path)
        fmt_label = "Mic WAV" if source_kind == "mic" else "WAV"
    elif ext == ".edf":
        sig = convert_edf(str(file_path))
        fmt_label = "EDF"
    elif ext == ".csv":
        sig = _read_csv_with_fallback(file_path, csv_fs_hz)
        fmt_label = "CSV"
    elif ext == ".mp3":
        sig = convert_mp3(str(file_path))
        fmt_label = "MP3"
    else:  # .mid / .midi
        sig = convert_midi(
            str(file_path),
            soundfont=str(soundfont_path) if soundfont_path.exists() else None,
            max_seconds=60.0,
        )
        fmt_label = "MIDI"

    values = np.asarray(sig.values, dtype=np.float64)
    n_ch = 1 if values.ndim == 1 else values.shape[1]
    picked_ch = channel if (channel is not None and 0 <= channel < n_ch) else None
    mono = to_mono(values, channel=picked_ch)
    if len(mono) == 0:
        raise ValueError("Loaded signal contains 0 samples.")

    fs = float(getattr(sig, "fs", 100.0) or 100.0)
    gestalt, info = extract_gestalt(mono, n_frames=n_frames, contour_mode=contour_mode, return_info=True)
    w_val = float(info["w"])

    is_acoustic = (
        source_kind == "mic"
        or ext in (".mp3", ".mid", ".midi")
        or (ext == ".wav" and fs >= 8000.0 and w_val < 0.5)
    )
    raw_audio = mono.astype(np.float32) if is_acoustic else None
    if raw_audio is not None and np.max(np.abs(raw_audio)) > 1.0:
        # Normalize integer PCM audio to [-1, 1] for accurate raw_rms gating.
        peak = float(np.max(np.abs(raw_audio)))
        scale_div = 32768.0 if peak > 10.0 else peak
        raw_audio = (raw_audio / scale_div).astype(np.float32)

    return {
        "gestalt": gestalt,
        "w": w_val,
        "mono": mono,
        "fs": fs,
        "channels": list(getattr(sig, "channels", [f"Ch{i + 1}" for i in range(n_ch)])),
        "raw_audio": raw_audio,
        "format_label": fmt_label,
        "input_seconds": float(len(mono) / max(fs, 1e-6)),
    }


def _render_diagnostic_png(
    loaded: Dict[str, Any],
    mel: np.ndarray,
    primary_pm: Any,
    audio: np.ndarray,
    *,
    primary_mode: str,
    upsample: int,
) -> bytes:
    """Render a thread-safe 3-panel Matplotlib figure (Input -> Gestalt -> Mel + MIDI)."""
    gestalt = loaded["gestalt"]
    duration_s = gestalt.shape[1] / float(FRAME_RATE)
    t_g = np.linspace(0.0, duration_s, gestalt.shape[1])

    fig = Figure(figsize=(10.5, 6.8), dpi=130)
    FigureCanvasAgg(fig)
    ax0, ax1, ax2 = fig.subplots(3, 1, gridspec_kw={"height_ratios": [1.0, 1.0, 1.5]})

    mono = loaded["mono"]
    if mono is not None and len(mono) > 0:
        stride = max(1, len(mono) // 2500)
        y_plot = mono[::stride]
        t_raw = np.linspace(0.0, loaded["input_seconds"], len(y_plot))
        ax0.plot(t_raw, y_plot, color="#0f766e", linewidth=0.9)
        ax0.set_title(
            f"1. Input Signal ({loaded['format_label']}, fs={loaded['fs']:.1f} Hz, "
            f"{loaded['input_seconds']:.1f}s -> mapped to {duration_s:.0f}s music)",
            fontsize=9.5,
        )
        ax0.set_ylabel("Amplitude")
    else:
        ax0.text(0.5, 0.5, "Pre-extracted Gestalt NPZ (no raw waveform stored)",
                 ha="center", va="center", transform=ax0.transAxes, fontsize=9.5, color="#475569")
        ax0.set_title(f"1. Input ({loaded['format_label']}, {duration_s:.0f}s)", fontsize=9.5)
    ax0.grid(alpha=0.25)

    ax1.plot(t_g, gestalt[0], color="#2563eb", linewidth=1.6, label="Contour (ch 0)")
    ax1.plot(t_g, gestalt[1], color="#ea580c", linewidth=1.4, label="Energy (ch 1)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Gestalt [0, 1]")
    ax1.set_title(f"2. Extracted 2-Line Gestalt (w={loaded['w']:.3f}; 1=slow trend, 0=oscillatory pitch)", fontsize=9.5)
    ax1.legend(loc="upper right", fontsize=8, ncol=2)
    ax1.grid(alpha=0.25)

    ax2.imshow(
        mel,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration_s, 0, mel.shape[0]],
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    curves = extract_stage_curves(gestalt, mel, primary_pm, audio=audio, upsample=upsample)
    lead_pitch = curves["midi_pitch"]
    finite = np.isfinite(lead_pitch)
    if np.any(finite):
        # Overlay scaled MIDI contour (MIDI [36..96] -> mel band [10..70]) for visual tracking check.
        y_scaled = np.where(finite, 10.0 + (lead_pitch - 36.0) * (60.0 / 60.0), np.nan)
        ax2.plot(t_g, y_scaled, color="#38bdf8", linewidth=1.8, label=f"{primary_mode.title()} MIDI Pitch")
        ax2.legend(loc="upper right", fontsize=8)
    ax2.set_xlabel("Output Music Time (seconds)")
    ax2.set_ylabel("Mel Band (0..79)")
    ax2.set_title(f"3. GestaltFlow Mel Spectrogram + A5 {primary_mode.title()} Lead Pitch Contour", fontsize=9.5)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


def _load_request_signal(
    req: GenerateRequest,
    n_frames: int,
    soundfont_path: Path,
) -> Tuple[Dict[str, Any], str]:
    """Load an uploaded file or preset and remove any temporary upload."""
    tmp_path: Optional[Path] = None
    try:
        if req.source_kind == "preset":
            if not req.preset_id or req.preset_id not in PRESET_FILES:
                raise ValueError(f"Unknown preset_id '{req.preset_id}'.")
            preset_path = DEMO_SAMPLES_DIR / PRESET_FILES[req.preset_id]["file"]
            if not preset_path.exists():
                raise FileNotFoundError(f"Preset sample missing: {preset_path}")
            target_path = preset_path
            display_name = PRESET_FILES[req.preset_id]["label"]
        else:
            if not req.content_b64 or not req.filename:
                raise ValueError("Uploaded file content and filename are required.")
            raw_bytes = base64.b64decode(req.content_b64)
            ext = Path(req.filename).suffix.lower() or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)
            target_path = tmp_path
            display_name = req.filename

        loaded = _load_input_signal(
            target_path,
            n_frames=n_frames,
            channel=req.channel,
            contour_mode=req.contour_mode,
            csv_fs_hz=req.csv_fs_hz,
            soundfont_path=soundfont_path,
            source_kind=req.source_kind,
        )
        return loaded, display_name
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _generate_mel(
    gestalt: np.ndarray,
    model: torch.nn.Module,
    upsample: int,
    device: str,
) -> np.ndarray:
    """Run the loaded model and return its predicted mel spectrogram."""
    tensor_in = torch.from_numpy(gestalt).unsqueeze(0).to(device)
    with _MODEL_LOCK, torch.no_grad():
        if hasattr(model, "sample") and getattr(model, "flow_matching", False):
            mel_out = model.sample(tensor_in, cfg_scale=CFG_SCALE)
        else:
            mel_out = model(tensor_in)
    return mel_out[0, :, :gestalt.shape[1] * upsample].cpu().numpy().astype(np.float32)


def _correlation_or_none(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Return correlation when both curves have enough finite, varying samples."""
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(mask)) < 4:
        return None
    va, vb = a[mask], b[mask]
    if float(np.std(va)) < 1e-6 or float(np.std(vb)) < 1e-6:
        return None
    value = float(np.corrcoef(va, vb)[0, 1])
    return value if math.isfinite(value) else None


def _synthesize_mode_outputs(
    req: GenerateRequest,
    loaded: Dict[str, Any],
    pred_mel: np.ndarray,
    upsample: int,
) -> Tuple[Dict[str, Dict[str, Any]], Any, np.ndarray, str]:
    """Synthesize each requested mode and return output summaries and the primary render."""
    gestalt = loaded["gestalt"]
    modes: List[str] = ["ensemble", "piano"] if req.synth_mode == "both" else [req.synth_mode]
    outputs: Dict[str, Dict[str, Any]] = {}
    primary_pm = None
    primary_audio = None
    primary_mode = modes[0]

    for mode in modes:
        pm, audio, desc = synthesize_ablation(
            pred_mel,
            gestalt,
            synth_mode=mode,
            ablation="A5_gestalt_anchored",
            w=loaded["w"],
            raw_audio=loaded["raw_audio"],
            raw_fs=int(round(loaded["fs"])) if loaded["raw_audio"] is not None else SAMPLE_RATE,
        )
        if primary_pm is None:
            primary_pm = pm
            primary_audio = audio
            primary_mode = mode

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
            wav_tmp = Path(tmp_wav.name)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp_mid:
            mid_tmp = Path(tmp_mid.name)
        try:
            write_wav_pcm16(wav_tmp, audio)
            pm.write(str(mid_tmp))
            wav_bytes = wav_tmp.read_bytes()
            mid_bytes = mid_tmp.read_bytes()
        finally:
            wav_tmp.unlink(missing_ok=True)
            mid_tmp.unlink(missing_ok=True)

        wav_url = _store_artifact(wav_bytes, "audio/wav", "wav")
        mid_url = _store_artifact(mid_bytes, "audio/midi", "mid")
        midi_m = extract_midi_metrics(pm, total_duration_s=req.duration_s)
        curves = extract_stage_curves(gestalt, pred_mel, pm, audio=audio, upsample=upsample)
        mel_m = follow_scores(gestalt, pred_mel, upsample=upsample)
        cond = get_conditioning_summary(desc)

        outputs[mode] = {
            "wav_url": wav_url,
            "mid_url": mid_url,
            "note_count": int(midi_m["note_count"]),
            "lead_notes_per_second": round(float(midi_m["lead_notes_per_second"]), 2),
            "mean_pitch_midi": (
                round(float(midi_m["mean_pitch_midi"]), 1) if math.isfinite(midi_m["mean_pitch_midi"]) else None
            ),
            "mean_abs_interval_st": (
                round(float(midi_m["mean_abs_interval_semitones"]), 2)
                if math.isfinite(midi_m["mean_abs_interval_semitones"])
                else None
            ),
            "polyphony_mean": round(float(midi_m["polyphony_mean"]), 2),
            "scale": cond["chosen_scale"],
            "lead_instrument": cond["chosen_ens_lead_inst"] if mode == "ensemble" else cond["chosen_piano_inst"],
            "activity_score": round(float(desc.activity_score), 3),
            "midi_contour_follow": _correlation_or_none(curves["gestalt_contour"], curves["midi_pitch"]),
            "midi_energy_follow": _correlation_or_none(curves["gestalt_energy"], curves["midi_velocity"]),
            "mel_contour_follow": (
                round(float(mel_m["contour_follow"]), 3) if math.isfinite(mel_m["contour_follow"]) else None
            ),
        }

    return outputs, primary_pm, primary_audio, primary_mode


def _run_generation_pipeline(req: GenerateRequest) -> Dict[str, Any]:
    """Execute load -> Gestalt -> GestaltFlow -> A5 SoundFont synthesis."""
    t0 = time.perf_counter()
    _, soundfont_path = _ensure_assets()
    model, upsample, device, ckpt_name = _get_model()
    loaded, display_name = _load_request_signal(
        req,
        n_frames=int(round(req.duration_s * FRAME_RATE)),
        soundfont_path=soundfont_path,
    )
    gestalt = loaded["gestalt"]
    pred_mel = _generate_mel(gestalt, model, upsample, device)
    outputs, primary_pm, primary_audio, primary_mode = _synthesize_mode_outputs(req, loaded, pred_mel, upsample)
    plot_bytes = _render_diagnostic_png(
        loaded,
        pred_mel,
        primary_pm,
        primary_audio,
        primary_mode=primary_mode,
        upsample=upsample,
    )
    plot_url = _store_artifact(plot_bytes, "image/png", "png")

    return {
        "input_name": display_name,
        "format": loaded["format_label"],
        "channels": loaded["channels"],
        "input_fs_hz": round(float(loaded["fs"]), 2),
        "input_seconds": round(float(loaded["input_seconds"]), 2),
        "output_seconds": req.duration_s,
        "w": round(float(loaded["w"]), 3),
        "checkpoint": ckpt_name,
        "device": device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "plot_url": plot_url,
        "outputs": outputs,
    }


APP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eukaryotone — Signal to Music Demo</title>
<style>
  :root {
    --bg: #f8fafc; --card: #ffffff; --border: #cbd5e1;
    --text: #0f172a; --muted: #475569; --accent: #0f766e; --accent2: #2563eb;
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 24px 16px;
  }
  .wrap { max-width: 960px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 1.55rem; }
  .sub { color: var(--muted); margin: 0 0 18px; font-size: 0.95rem; }
  .grid { display: grid; grid-template-columns: 1fr; gap: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 18px;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab {
    border: 1px solid var(--border); background: #f1f5f9; color: var(--text);
    padding: 7px 14px; border-radius: 7px; cursor: pointer; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; align-items: end; }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input[type="file"], input[type="number"], select {
    padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; background: #fff;
  }
  button.primary {
    background: var(--accent2); color: #fff; border: none; padding: 10px 18px;
    border-radius: 7px; font-weight: 600; cursor: pointer; font-size: 0.95rem;
  }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  button.secondary {
    background: #f1f5f9; color: var(--text); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 7px; cursor: pointer; font-weight: 600;
  }
  button.danger {
    background: #dc2626; color: #fff; border: none;
    padding: 8px 14px; border-radius: 7px; cursor: pointer; font-weight: 600;
  }
  .preset-grid { display: flex; flex-wrap: wrap; gap: 8px; }
  .preset-btn {
    border: 1px solid var(--border); background: #f8fafc; padding: 8px 12px;
    border-radius: 7px; cursor: pointer; font-size: 0.88rem;
  }
  .preset-btn.selected { border-color: var(--accent); background: #ccfbf1; font-weight: 600; }
  .status { font-size: 0.9rem; color: var(--muted); margin-left: 8px; }
  .err { color: #b91c1c; background: #fee2e2; padding: 10px 12px; border-radius: 7px; margin-top: 10px; }
  .out-box { border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-top: 12px; }
  audio { width: 100%; margin: 8px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 8px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }
  img.diag { width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; margin-top: 12px; }
  canvas.scope { width: 100%; height: 64px; background: #0f172a; border-radius: 6px; margin-top: 8px; }
  a.dl { color: var(--accent2); text-decoration: none; font-weight: 600; margin-right: 12px; font-size: 0.88rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Eukaryotone: Signal-to-Music Research Demo</h1>
  <p class="sub">
    Upload any recording in our project formats (<code>.edf</code>, <code>.wav</code>, <code>.csv</code>,
    <code>.mp3</code>, <code>.mid</code>, <code>.npz</code>), record live with your microphone, or try a built-in organism sample.
    Runs <strong>Gestalt extraction &rarr; GestaltFlow &rarr; A5 SoundFont synthesis</strong>.
  </p>

  <div class="grid">
    <div class="card">
      <div class="tabs">
        <button class="tab active" data-tab="file">1. Upload Signal File</button>
        <button class="tab" data-tab="mic">2. Record Microphone</button>
        <button class="tab" data-tab="preset">3. Built-in Samples</button>
      </div>

      <div id="tab-file" class="panel active">
        <label for="fileInput">Select Signal File (.edf, .wav, .csv, .mp3, .mid, .midi, .npz)</label>
        <input id="fileInput" type="file" accept=".edf,.wav,.csv,.mp3,.mid,.midi,.npz">
        <div class="row">
          <div>
            <label for="channelInput">Channel index (blank = auto mono)</label>
            <input id="channelInput" type="number" min="0" max="64" placeholder="auto" style="width:140px">
          </div>
          <div>
            <label for="csvFsInput">CSV sample rate Hz (if no timestamps)</label>
            <input id="csvFsInput" type="number" min="0.1" step="any" placeholder="auto / 100" style="width:160px">
          </div>
        </div>
      </div>

      <div id="tab-mic" class="panel">
        <div class="row" style="margin-top:0">
          <button id="recStart" class="secondary">Start Microphone Recording</button>
          <button id="recStop" class="danger" disabled>Stop</button>
          <span id="recStatus" class="status">Ready to record</span>
        </div>
        <canvas id="micCanvas" class="scope" width="800" height="64"></canvas>
        <audio id="micPreview" controls style="display:none"></audio>
      </div>

      <div id="tab-preset" class="panel">
        <label>Choose a real organism recording from the project:</label>
        <div id="presetGrid" class="preset-grid"></div>
      </div>

      <hr style="border:none; border-top:1px solid #e2e8f0; margin:14px 0">

      <div class="row">
        <div>
          <label for="durSelect">Output Duration</label>
          <select id="durSelect">
            <option value="10">10 seconds</option>
            <option value="15" selected>15 seconds</option>
            <option value="20">20 seconds</option>
            <option value="30">30 seconds</option>
          </select>
        </div>
        <div>
          <label for="modeSelect">Synthesis Mode</label>
          <select id="modeSelect">
            <option value="both" selected>Ensemble + Piano</option>
            <option value="ensemble">Ensemble (5-instrument A5)</option>
            <option value="piano">Piano (Solo A5)</option>
          </select>
        </div>
        <div>
          <label for="contourSelect">Contour Mode</label>
          <select id="contourSelect">
            <option value="auto" selected>auto (adaptive w)</option>
            <option value="trend">trend (force slow bio w=1)</option>
            <option value="frequency">frequency (force pitch w=0)</option>
          </select>
        </div>
        <div>
          <button id="genBtn" class="primary">Generate Music</button>
          <span id="genStatus" class="status"></span>
        </div>
      </div>
      <div id="errBox" class="err" style="display:none"></div>
    </div>

    <div id="resultCard" class="card" style="display:none">
      <h2 style="margin:0 0 8px; font-size:1.15rem;">Generated Output</h2>
      <div id="metaSummary" class="status" style="margin-left:0"></div>
      <div id="outputsContainer"></div>
      <img id="diagImg" class="diag" alt="Signal to Gestalt to Music diagram">
    </div>
  </div>
</div>

<script>
const PRESETS = __PRESETS_JSON__;
let activeTab = "file";
let selectedPreset = PRESETS.length ? PRESETS[0].id : null;
let micWavBlob = null;
let audioCtx = null, mediaStream = null, processor = null, micChunks = [], recTimer = null, recStartMs = 0;

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + activeTab));
  });
});

const presetGrid = document.getElementById("presetGrid");
PRESETS.forEach((p, idx) => {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "preset-btn" + (idx === 0 ? " selected" : "");
  b.textContent = p.label;
  b.addEventListener("click", () => {
    selectedPreset = p.id;
    document.querySelectorAll(".preset-btn").forEach(x => x.classList.remove("selected"));
    b.classList.add("selected");
  });
  presetGrid.appendChild(b);
});

function encodeWavMono16(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

function drawScope(samples) {
  const c = document.getElementById("micCanvas");
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const step = Math.max(1, Math.floor(samples.length / c.width));
  for (let x = 0; x < c.width; x++) {
    const v = samples[x * step] || 0;
    const y = (0.5 - 0.45 * v) * c.height;
    if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

document.getElementById("recStart").addEventListener("click", async () => {
  try {
    micChunks = [];
    micWavBlob = null;
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(mediaStream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = ev => {
      const ch = new Float32Array(ev.inputBuffer.getChannelData(0));
      micChunks.push(ch);
      drawScope(ch);
    };
    src.connect(processor);
    processor.connect(audioCtx.destination);
    recStartMs = Date.now();
    document.getElementById("recStart").disabled = true;
    document.getElementById("recStop").disabled = false;
    recTimer = setInterval(() => {
      const sec = ((Date.now() - recStartMs) / 1000).toFixed(1);
      document.getElementById("recStatus").textContent = "Recording... " + sec + "s";
    }, 100);
  } catch (err) {
    document.getElementById("recStatus").textContent = "Mic error: " + err.message;
  }
});

document.getElementById("recStop").addEventListener("click", async () => {
  clearInterval(recTimer);
  if (processor) processor.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
  const sr = audioCtx ? audioCtx.sampleRate : 44100;
  if (audioCtx) await audioCtx.close();

  const total = micChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(total);
  let pos = 0;
  for (const c of micChunks) { merged.set(c, pos); pos += c.length; }
  micWavBlob = encodeWavMono16(merged, sr);
  const prev = document.getElementById("micPreview");
  prev.src = URL.createObjectURL(micWavBlob);
  prev.style.display = "block";
  document.getElementById("recStart").disabled = false;
  document.getElementById("recStop").disabled = true;
  document.getElementById("recStatus").textContent =
    "Recorded " + (total / sr).toFixed(1) + "s @ " + sr + " Hz";
});

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const s = reader.result;
      resolve(s.split(",")[1]);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

document.getElementById("genBtn").addEventListener("click", async () => {
  const errBox = document.getElementById("errBox");
  const status = document.getElementById("genStatus");
  const btn = document.getElementById("genBtn");
  errBox.style.display = "none";
  status.textContent = "Generating music...";
  btn.disabled = true;

  try {
    const payload = {
      source_kind: activeTab,
      duration_s: parseFloat(document.getElementById("durSelect").value),
      synth_mode: document.getElementById("modeSelect").value,
      contour_mode: document.getElementById("contourSelect").value,
    };
    if (activeTab === "file") {
      const f = document.getElementById("fileInput").files[0];
      if (!f) throw new Error("Please select a signal file first.");
      payload.filename = f.name;
      payload.content_b64 = await blobToBase64(f);
      const chVal = document.getElementById("channelInput").value.trim();
      if (chVal !== "") payload.channel = parseInt(chVal, 10);
      const fsVal = document.getElementById("csvFsInput").value.trim();
      if (fsVal !== "") payload.csv_fs_hz = parseFloat(fsVal);
    } else if (activeTab === "mic") {
      if (!micWavBlob) throw new Error("Please record audio from your microphone first.");
      payload.filename = "mic_recording.wav";
      payload.content_b64 = await blobToBase64(micWavBlob);
    } else {
      payload.preset_id = selectedPreset;
    }

    const resp = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Generation failed");

    document.getElementById("resultCard").style.display = "block";
    document.getElementById("metaSummary").innerHTML =
      "<strong>" + data.input_name + "</strong> (" + data.format + ", " +
      data.input_fs_hz + " Hz, " + data.input_seconds + "s) &bull; w=" + data.w +
      " &bull; " + data.checkpoint + " (" + data.device + ", " + data.elapsed_s + "s)";

    const container = document.getElementById("outputsContainer");
    container.innerHTML = "";
    for (const [mode, info] of Object.entries(data.outputs)) {
      const box = document.createElement("div");
      box.className = "out-box";
      box.innerHTML =
        "<strong>" + mode.toUpperCase() + "</strong> &mdash; Scale: <code>" + info.scale +
        "</code> | Lead: <code>" + info.lead_instrument + "</code> | Activity: <code>" + info.activity_score + "</code>" +
        "<audio controls src='" + info.wav_url + "'></audio>" +
        "<div><a class='dl' href='" + info.wav_url + "' download='eukaryotone_" + mode + ".wav'>Download WAV</a>" +
        "<a class='dl' href='" + info.mid_url + "' download='eukaryotone_" + mode + ".mid'>Download MIDI</a></div>" +
        "<table><tr><th>Notes</th><th>Tempo (notes/s)</th><th>Mean Pitch (MIDI)</th><th>Mean |Interval|</th>" +
        "<th>Polyphony</th><th>MIDI Contour Follow</th><th>MIDI Energy Follow</th></tr>" +
        "<tr><td>" + info.note_count + "</td><td>" + info.lead_notes_per_second + "</td><td>" +
        (info.mean_pitch_midi ?? "-") + "</td><td>" + (info.mean_abs_interval_st ?? "-") + "</td><td>" +
        info.polyphony_mean + "</td><td>" +
        (info.midi_contour_follow !== null ? info.midi_contour_follow.toFixed(3) : "-") + "</td><td>" +
        (info.midi_energy_follow !== null ? info.midi_energy_follow.toFixed(3) : "-") + "</td></tr></table>";
      container.appendChild(box);
    }
    document.getElementById("diagImg").src = data.plot_url;
    status.textContent = "Done (" + data.elapsed_s + "s)";
  } catch (err) {
    errBox.textContent = err.message;
    errBox.style.display = "block";
    status.textContent = "";
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


def create_app() -> FastAPI:
    """Build the FastAPI application for the Eukaryotone demo."""
    application = FastAPI(title="Eukaryotone Demo", version="1.0")

    @application.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        presets = [
            {"id": pid, "label": spec["label"]}
            for pid, spec in PRESET_FILES.items()
            if (DEMO_SAMPLES_DIR / spec["file"]).exists()
        ]
        html = APP_HTML.replace("__PRESETS_JSON__", json.dumps(presets))
        return HTMLResponse(content=html)

    @application.get("/api/health")
    def health() -> Dict[str, Any]:
        ckpt_ok = PREFERRED_CHECKPOINT.exists() or FALLBACK_CHECKPOINT.exists()
        return {
            "status": "ok",
            "checkpoint_ready": ckpt_ok,
            "soundfont_ready": SOUNDFONT_PATH.exists(),
            "supported_extensions": list(SUPPORTED_EXTENSIONS),
        }

    @application.post("/api/generate")
    def generate_endpoint(req: GenerateRequest) -> Dict[str, Any]:
        try:
            return _run_generation_pipeline(req)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/artifact/{key}")
    def get_artifact(key: str) -> Response:
        with _ARTIFACTS_LOCK:
            item = _ARTIFACTS.get(key)
        if item is None:
            raise HTTPException(status_code=404, detail="Artifact expired or not found.")
        data, media_type = item
        return Response(content=data, media_type=media_type)

    return application


app = create_app()


def main() -> None:
    """Launch the Eukaryotone demo web server."""
    parser = argparse.ArgumentParser(description="Launch the Eukaryotone Signal-to-Music Demo UI.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    args = parser.parse_args()

    url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port}"
    print(f"[Eukaryotone Demo] Starting at {url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

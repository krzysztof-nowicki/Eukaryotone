"""Shared utilities for Eukaryotone experiments (loading, batched inference, SoundFont synthesis, metrics)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.io import wavfile
import torch

from gestalt import FRAME_RATE, SAMPLE_RATE
from gestalt.audio import mel_spectrogram
from gestalt.midi_synth import (
    create_pretty_midi,
    gestalt_to_notes,
    mel_to_ensemble_midi,
    mel_to_notes,
    render_midi_soundfont,
)
from model.baseline.gestalt_model import check_output_format
from model.benchmarking_tools import compute_spectral_metrics
from model.gestalt_generate import follow_scores


def load_bio_gestalt(npz_path: Union[str, Path], seconds: float = 30.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Load a prepared bio NPZ ('gestalt' or legacy 'skeleton') cropped to 'seconds'."""
    n_frames = int(round(seconds * FRAME_RATE))
    with np.load(npz_path, allow_pickle=True) as data:
        if "gestalt" in data:
            arr = np.asarray(data["gestalt"], dtype=np.float32)
        elif "skeleton" in data:
            arr = np.asarray(data["skeleton"], dtype=np.float32)
        else:
            raise KeyError(f"Prepared NPZ '{npz_path}' has neither 'gestalt' nor 'skeleton'.")
        gestalt = arr[:, :n_frames]
        meta = {
            "original_seconds": float(data["original_seconds"]) if "original_seconds" in data else 0.0,
            "w": float(data["w"]) if "w" in data else float("nan"),
        }
    return gestalt, meta


def compute_gestalt_stats(gestalt: np.ndarray, w: float = float("nan")) -> Dict[str, float]:
    """Summarize raw (2, T) gestalt input dynamics."""
    contour = gestalt[0].astype(np.float64)
    energy = gestalt[1].astype(np.float64)
    c_diff = np.abs(np.diff(contour)) if len(contour) > 1 else np.zeros(1)
    e_diff = np.abs(np.diff(energy)) if len(energy) > 1 else np.zeros(1)
    return {
        "gestalt_frames": int(gestalt.shape[1]),
        "gestalt_duration_s": float(gestalt.shape[1] / FRAME_RATE),
        "gestalt_w": float(w),
        "gestalt_contour_mean": float(np.mean(contour)),
        "gestalt_contour_std": float(np.std(contour)),
        "gestalt_contour_range": float(np.max(contour) - np.min(contour)),
        "gestalt_energy_mean": float(np.mean(energy)),
        "gestalt_energy_std": float(np.std(energy)),
        "gestalt_energy_range": float(np.max(energy) - np.min(energy)),
        "gestalt_velocity_mean": float(np.mean(c_diff + e_diff)),
    }


# pylint: disable=too-many-arguments,too-many-positional-arguments
@torch.no_grad()
def generate_mel_batch(
    model: torch.nn.Module,
    gestalts: Sequence[np.ndarray],
    device: str,
    upsample: int = 10,
    batch_size: int = 8,
    cfg_scale: Optional[float] = None,
) -> List[np.ndarray]:
    """Run batched inference for (2, T) gestalt arrays on GPU/CPU with optional CFG override."""
    if not gestalts:
        return []
    model.eval()
    outputs: List[np.ndarray] = []
    for start in range(0, len(gestalts), batch_size):
        chunk = gestalts[start:start + batch_size]
        # Pad only if lengths differ inside a batch, then slice back to each item's exact T * upsample.
        max_t = max(g.shape[1] for g in chunk)
        padded = np.zeros((len(chunk), 2, max_t), dtype=np.float32)
        for i, g in enumerate(chunk):
            padded[i, :, :g.shape[1]] = g
            if g.shape[1] < max_t:
                padded[i, :, g.shape[1]:] = g[:, -1:]
        tensor_in = torch.from_numpy(padded).to(device)
        if cfg_scale is not None and hasattr(model, "sample") and getattr(model, "flow_matching", False):
            mel_out = model.sample(tensor_in, cfg_scale=cfg_scale)
        else:
            mel_out = model(tensor_in)
        check_output_format(mel_out, tensor_in, upsample=upsample)
        mel_np = mel_out.cpu().numpy()
        for i, g in enumerate(chunk):
            outputs.append(mel_np[i, :, :g.shape[1] * upsample].astype(np.float32))
    return outputs


def synthesize_midi_and_audio(
    mel_or_gestalt: np.ndarray,
    synth_mode: str = "piano",
    scale: str = "pentatonic",
    harmonize: bool = True,
    adaptive_rhythm: bool = False,
) -> Tuple[object, np.ndarray]:
    """Convert mel (80, T) or gestalt (2, T) into a PrettyMIDI score and SoundFont audio."""
    arr = np.asarray(mel_or_gestalt, dtype=np.float32)
    mode = synth_mode.lower()
    if mode == "ensemble":
        if arr.shape[0] != 80:
            raise ValueError("Ensemble synthesis requires an 80-band mel spectrogram.")
        pm = mel_to_ensemble_midi(arr, scale=scale)
    else:
        if arr.ndim == 2 and arr.shape[0] == 2:
            notes = gestalt_to_notes(
                arr,
                scale=scale,
                harmonize=harmonize,
                adaptive_rhythm=adaptive_rhythm,
            )
        elif arr.ndim == 2 and arr.shape[0] == 80:
            notes = mel_to_notes(
                arr,
                scale=scale,
                harmonize=harmonize,
                adaptive_rhythm=adaptive_rhythm,
            )
        else:
            raise ValueError(f"Expected shape (2, T) or (80, T), got {arr.shape}")
        pm = create_pretty_midi(notes, instrument=mode)

    total_notes = sum(len(inst.notes) for inst in pm.instruments)
    if total_notes == 0:
        return pm, np.zeros(int(SAMPLE_RATE * 2.0), dtype=np.float32)
    audio = render_midi_soundfont(pm, fs=SAMPLE_RATE)
    return pm, audio


def write_wav_pcm16(path: Union[str, Path], audio: np.ndarray, fs: int = SAMPLE_RATE) -> None:
    """Save mono float32 audio in [-1, 1] as compact 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), fs, pcm)


def _extract_top_melody_line(pm: object, onset_tol_s: float = 0.025) -> List[object]:
    """Select lead melody notes without simultaneous bass/chord octave-jump artifacts."""
    instruments = getattr(pm, "instruments", [])
    if not instruments:
        return []
    # For multi-track ensemble arrangements, prefer the dedicated lead instrument if populated.
    for inst in instruments:
        if getattr(inst, "name", "").lower() == "lead" and inst.notes:
            return sorted(inst.notes, key=lambda n: (n.start, -n.pitch))

    all_notes = sorted((n for inst in instruments for n in inst.notes), key=lambda n: (n.start, -n.pitch))
    if not all_notes:
        return []
    topline: List[object] = []
    cur_group: List[object] = [all_notes[0]]
    for note in all_notes[1:]:
        if note.start - cur_group[0].start <= onset_tol_s:
            cur_group.append(note)
        else:
            topline.append(max(cur_group, key=lambda n: n.pitch))
            cur_group = [note]
    topline.append(max(cur_group, key=lambda n: n.pitch))
    return topline


def extract_midi_metrics(pm: object, total_duration_s: float) -> Dict[str, float]:
    """Compute pitch register, melodic motion ('hopping' vs 'stable'), and rhythm metrics."""
    all_notes = sorted(
        (n for inst in getattr(pm, "instruments", []) for n in inst.notes),
        key=lambda n: (n.start, n.pitch),
    )
    if not all_notes:
        return {
            "note_count": 0,
            "lead_note_count": 0,
            "notes_per_second": 0.0,
            "lead_notes_per_second": 0.0,
            "mean_pitch_midi": float("nan"),
            "median_pitch_midi": float("nan"),
            "min_pitch_midi": float("nan"),
            "max_pitch_midi": float("nan"),
            "pitch_range_semitones": 0.0,
            "pitch_std_semitones": 0.0,
            "mean_freq_hz": float("nan"),
            "low_register_ratio": 0.0,
            "high_register_ratio": 0.0,
            "mean_abs_interval_semitones": 0.0,
            "max_abs_interval_semitones": 0.0,
            "large_leap_ratio": 0.0,
            "stepwise_ratio": 0.0,
            "repeat_note_ratio": 0.0,
            "direction_changes_per_sec": 0.0,
            "mean_note_duration_s": 0.0,
            "std_note_duration_s": 0.0,
            "polyphony_mean": 0.0,
            "active_time_ratio": 0.0,
            "mean_velocity": 0.0,
            "velocity_std": 0.0,
        }

    pitches = np.array([n.pitch for n in all_notes], dtype=np.float64)
    durations = np.array([max(0.01, n.end - n.start) for n in all_notes], dtype=np.float64)
    velocities = np.array([n.velocity for n in all_notes], dtype=np.float64)

    lead_notes = _extract_top_melody_line(pm)
    lead_pitches = np.array([n.pitch for n in lead_notes], dtype=np.float64)
    if len(lead_pitches) >= 2:
        diffs = np.diff(lead_pitches)
        abs_diffs = np.abs(diffs)
        mean_abs_int = float(np.mean(abs_diffs))
        max_abs_int = float(np.max(abs_diffs))
        large_leap_ratio = float(np.mean(abs_diffs >= 5.0))
        stepwise_ratio = float(np.mean((abs_diffs >= 1.0) & (abs_diffs <= 2.0)))
        repeat_ratio = float(np.mean(abs_diffs == 0.0))
        nonzero_signs = np.sign(diffs[diffs != 0.0])
        dir_changes = int(np.sum(nonzero_signs[1:] * nonzero_signs[:-1] < 0)) if len(nonzero_signs) >= 2 else 0
    else:
        mean_abs_int = 0.0
        max_abs_int = 0.0
        large_leap_ratio = 0.0
        stepwise_ratio = 0.0
        repeat_ratio = 1.0 if len(lead_pitches) == 1 else 0.0
        dir_changes = 0

    # Sample polyphony on a 20 Hz grid across total_duration_s
    n_grid = max(1, int(round(total_duration_s * 20.0)))
    grid_counts = np.zeros(n_grid, dtype=np.int32)
    for n in all_notes:
        s_idx = max(0, min(n_grid, int(math.floor(n.start * 20.0))))
        e_idx = max(s_idx + 1, min(n_grid, int(math.ceil(n.end * 20.0))))
        grid_counts[s_idx:e_idx] += 1

    dur_safe = max(total_duration_s, 1e-6)
    lead_freqs = 440.0 * (2.0 ** ((lead_pitches - 69.0) / 12.0)) if len(lead_pitches) > 0 else np.array([math.nan])
    return {
        "note_count": int(len(all_notes)),
        "lead_note_count": int(len(lead_notes)),
        "notes_per_second": float(len(all_notes) / dur_safe),
        "lead_notes_per_second": float(len(lead_notes) / dur_safe),
        "mean_pitch_midi": float(np.mean(lead_pitches)),
        "median_pitch_midi": float(np.median(lead_pitches)),
        "min_pitch_midi": float(np.min(pitches)),
        "max_pitch_midi": float(np.max(pitches)),
        "pitch_range_semitones": float(np.max(pitches) - np.min(pitches)),
        "pitch_std_semitones": float(np.std(lead_pitches)),
        "mean_freq_hz": float(np.mean(lead_freqs)),
        "low_register_ratio": float(np.mean(pitches < 60.0)),
        "high_register_ratio": float(np.mean(lead_pitches >= 72.0)),
        "mean_abs_interval_semitones": mean_abs_int,
        "max_abs_interval_semitones": max_abs_int,
        "large_leap_ratio": large_leap_ratio,
        "stepwise_ratio": stepwise_ratio,
        "repeat_note_ratio": repeat_ratio,
        "direction_changes_per_sec": float(dir_changes / dur_safe),
        "mean_note_duration_s": float(np.mean(durations)),
        "std_note_duration_s": float(np.std(durations)),
        "polyphony_mean": float(np.mean(grid_counts)),
        "active_time_ratio": float(np.mean(grid_counts > 0)),
        "mean_velocity": float(np.mean(velocities)),
        "velocity_std": float(np.std(velocities)),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Pearson correlation with optional boolean mask and zero-variance guard."""
    if mask is not None:
        a = a[mask]
        b = b[mask]
    if len(a) < 3 or np.std(a) <= 1e-6 or np.std(b) <= 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def extract_stage_curves(
    gestalt: np.ndarray,
    eval_mel: np.ndarray,
    pm: object,
    audio: np.ndarray,
    upsample: int = 10,
) -> Dict[str, np.ndarray]:
    """Compute 10 Hz time-aligned curves across Gestalt, Mel, Final MIDI, and Final Audio."""
    t_len = gestalt.shape[1]
    frames = eval_mel[:, :t_len * upsample].reshape(eval_mel.shape[0], t_len, upsample).mean(axis=2)
    mel_loudness = frames.mean(axis=0).astype(np.float64)
    weights = frames / np.maximum(frames.sum(axis=0, keepdims=True), 1e-8)
    mel_height = (np.arange(eval_mel.shape[0])[:, None] * weights).sum(axis=0).astype(np.float64)
    mel_flux_curve = np.zeros(t_len, dtype=np.float64)
    if t_len >= 2:
        mel_flux_curve[1:] = np.mean(np.abs(np.diff(frames, axis=1)), axis=0)

    # Resample MIDI lead pitch, total velocity energy, and onset density onto the 10 Hz gestalt grid.
    lead_notes = _extract_top_melody_line(pm)
    all_notes = [n for inst in getattr(pm, "instruments", []) for n in inst.notes]
    midi_pitch = np.full(t_len, np.nan, dtype=np.float64)
    midi_velocity = np.zeros(t_len, dtype=np.float64)
    midi_onsets = np.zeros(t_len, dtype=np.float64)

    for note in lead_notes:
        s_idx = max(0, min(t_len, int(math.floor(note.start * FRAME_RATE))))
        e_idx = max(s_idx + 1, min(t_len, int(math.ceil(note.end * FRAME_RATE))))
        midi_pitch[s_idx:e_idx] = float(note.pitch)
        if 0 <= s_idx < t_len:
            midi_onsets[s_idx] += 1.0

    for note in all_notes:
        s_idx = max(0, min(t_len, int(math.floor(note.start * FRAME_RATE))))
        e_idx = max(s_idx + 1, min(t_len, int(math.ceil(note.end * FRAME_RATE))))
        midi_velocity[s_idx:e_idx] = np.maximum(midi_velocity[s_idx:e_idx], float(note.velocity))

    # Smooth onset impulse train with a 0.5s window so pace correlates smoothly with gestalt velocity.
    win = np.ones(5, dtype=np.float64) / 5.0
    midi_onset_rate = np.convolve(np.pad(midi_onsets, (2, 2), mode="edge"), win, mode="valid")[:t_len]

    raw_rms_curve = np.zeros(t_len, dtype=np.float64)
    spf = max(1, int(round(SAMPLE_RATE / FRAME_RATE)))
    for k in range(t_len):
        seg = audio[k * spf:(k + 1) * spf]
        if len(seg) > 0:
            raw_rms_curve[k] = float(np.sqrt(np.mean(np.square(seg))))
    # Smooth over 0.5s so percussive piano hammer attacks don't mask phrase-level loudness.
    audio_rms_curve = np.convolve(np.pad(raw_rms_curve, (2, 2), mode="edge"), win, mode="valid")[:t_len]

    g_vel = np.zeros(t_len, dtype=np.float64)
    if t_len >= 2:
        g_vel[1:] = np.abs(np.diff(gestalt[0])) + np.abs(np.diff(gestalt[1]))

    return {
        "gestalt_contour": gestalt[0].astype(np.float64),
        "gestalt_energy": gestalt[1].astype(np.float64),
        "gestalt_velocity": g_vel,
        "mel_height": mel_height,
        "mel_loudness": mel_loudness,
        "mel_flux_curve": mel_flux_curve,
        "midi_pitch": midi_pitch,
        "midi_velocity": midi_velocity,
        "midi_onset_rate": midi_onset_rate,
        "audio_rms_curve": audio_rms_curve,
    }


def compute_end_to_end_follow(
    gestalt: np.ndarray,
    eval_mel: np.ndarray,
    pm: object,
    audio: np.ndarray,
    upsample: int = 10,
) -> Dict[str, float]:
    """Measure frame-by-frame alignment across Gestalt -> Mel -> Final MIDI -> Final Audio."""
    curves = extract_stage_curves(gestalt, eval_mel, pm, audio, upsample=upsample)
    active_pitch = np.isfinite(curves["midi_pitch"])
    return {
        "midi_contour_follow": _safe_corr(curves["gestalt_contour"], curves["midi_pitch"], mask=active_pitch),
        "midi_energy_follow": _safe_corr(curves["gestalt_energy"], curves["midi_velocity"]),
        "midi_pace_follow": _safe_corr(curves["gestalt_velocity"], curves["midi_onset_rate"]),
        "mel_to_midi_contour_corr": _safe_corr(curves["mel_height"], curves["midi_pitch"], mask=active_pitch),
        "mel_to_midi_energy_corr": _safe_corr(curves["mel_loudness"], curves["midi_velocity"]),
        "audio_energy_follow": _safe_corr(curves["gestalt_energy"], curves["audio_rms_curve"]),
    }


def extract_full_music_metrics(
    gestalt: np.ndarray,
    pm: object,
    audio: np.ndarray,
    pred_mel: Optional[np.ndarray] = None,
    upsample: int = 10,
) -> Dict[str, float]:
    """Combine MIDI musicality, mel spectral richness, audio dynamics, and end-to-end follow scores."""
    duration_s = gestalt.shape[1] / float(FRAME_RATE)
    eval_mel = pred_mel
    if eval_mel is None:
        eval_mel = mel_spectrogram(audio)[:, :gestalt.shape[1] * upsample]
    scores = follow_scores(gestalt, eval_mel, upsample=upsample)
    mel_spec = compute_spectral_metrics(eval_mel)

    audio_mel = mel_spectrogram(audio)
    audio_spec = compute_spectral_metrics(audio_mel)
    audio_rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) > 0 else 0.0

    midi_metrics = extract_midi_metrics(pm, total_duration_s=duration_s)
    e2e_follow = compute_end_to_end_follow(gestalt, eval_mel, pm, audio, upsample=upsample)
    return {
        **midi_metrics,
        "mel_dr_db": float(mel_spec["dynamic_range_db"]),
        "mel_entropy": float(mel_spec["spectral_entropy"]),
        "mel_flux": float(scores["spectral_flux"]),
        "audio_dr_db": float(audio_spec["dynamic_range_db"]),
        "audio_entropy": float(audio_spec["spectral_entropy"]),
        "audio_rms": audio_rms,
        "contour_follow": float(scores["contour_follow"]),
        "energy_follow": float(scores["energy_follow"]),
        "pace_follow": float(scores["pace_follow"]),
        **e2e_follow,
    }

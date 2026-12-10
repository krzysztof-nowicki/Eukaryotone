"""Expressive, signal-conditioned SoundFont synthesis variants for Experiment 3."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pretty_midi

from gestalt import SAMPLE_RATE
from gestalt.audio import HOP_LENGTH, N_MELS
from gestalt.midi_synth import (
    ENSEMBLE_PRESETS,
    INSTRUMENTS,
    create_pretty_midi,
    mel_to_ensemble_midi,
    mel_to_notes,
    render_midi_soundfont,
    snap_pitch_to_scale,
)

ABLATION_MODES = (
    "A0_baseline",
    "A1_rhythm_unfreeze",
    "A2_pitch_freedom",
    "A3_activity_gating",
    "A4_signal_conditioned",
    "A5_gestalt_anchored",
)

_HARMONIC_WEIGHTS: Tuple[Tuple[int, float], ...] = (
    (1, 1.00),
    (2, 0.55),
    (3, 0.35),
    (4, 0.22),
    (5, 0.14),
    (6, 0.10),
)


@dataclass(frozen=True)
class SignalDescriptor:
    """Signal-derived descriptors used to condition SoundFont mapping without species labels."""

    w: float
    contour_mean: float
    contour_std: float
    energy_mean: float
    energy_std: float
    gestalt_velocity: float
    mel_mean: float
    mel_std: float
    mel_flux: float
    mel_centroid_norm: float
    activity_score: float
    raw_rms: Optional[float] = None
    raw_centroid_hz: Optional[float] = None


def _moving_avg(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) == 0:
        return x.astype(np.float32, copy=False)
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    padded = np.pad(x, (pad_l, pad_r), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _mel_freqs_16k(n_mels: int = N_MELS, fmax: float = SAMPLE_RATE * 0.5) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    max_mel = min_log_mel + np.log(fmax / min_log_hz) / logstep
    mels = np.linspace(0.0, max_mel, n_mels)
    hz = np.where(mels < min_log_mel, mels * f_sp, min_log_hz * np.exp(logstep * (mels - min_log_mel)))
    return hz.astype(np.float32)


def _harmonic_salience(mel01: np.ndarray, min_pitch: int = 36, max_pitch: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    """Project (80, T) mel spectrogram onto harmonic pitch templates over MIDI [min_pitch..max_pitch]."""
    freqs = _mel_freqs_16k(N_MELS, SAMPLE_RATE * 0.5)
    valid_freqs = np.maximum(freqs, 1e-3)
    pitches = np.arange(min_pitch, max_pitch + 1, dtype=np.int32)
    sigma_semi = 0.70

    mat = np.zeros((len(pitches), N_MELS), dtype=np.float32)
    for row, pitch in enumerate(pitches):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        weights_sum = 0.0
        for harm, h_weight in _HARMONIC_WEIGHTS:
            fh = f0 * harm
            if fh >= SAMPLE_RATE * 0.48:
                break
            semi_dist = 12.0 * np.log2(valid_freqs / fh)
            kernel = np.exp(-0.5 * (semi_dist / sigma_semi) ** 2)
            kernel[0] = 0.0
            mat[row] += h_weight * kernel.astype(np.float32)
            weights_sum += h_weight
        row_norm = float(np.sum(mat[row]))
        if row_norm > 1e-6 and weights_sum > 0:
            mat[row] /= row_norm

    band_floor = np.percentile(mel01, 20, axis=1, keepdims=True)
    mel_clean = np.maximum(mel01 - 0.60 * band_floor, 0.0) ** 1.35
    return pitches, (mat @ mel_clean).astype(np.float32)


def compute_signal_descriptor(
    gestalt: np.ndarray,
    mel01: np.ndarray,
    w: float = 1.0,
    raw_audio: Optional[np.ndarray] = None,
    raw_fs: int = SAMPLE_RATE,
) -> SignalDescriptor:
    """Summarize measurable input gestalt, mel, and optional raw acoustic properties."""
    g = np.asarray(gestalt, dtype=np.float64)
    m = np.asarray(mel01, dtype=np.float64)
    contour = g[0]
    energy = g[1]
    g_vel = float(np.mean(np.abs(np.diff(contour)) + np.abs(np.diff(energy)))) if g.shape[1] > 1 else 0.0

    m_flux = float(np.mean(np.abs(np.diff(m, axis=1)))) if m.shape[1] > 1 else 0.0
    m_mean = float(np.mean(m))
    m_std = float(np.std(m))
    band_power = np.mean(np.maximum(m, 0.0), axis=1)
    band_sum = float(np.sum(band_power))
    m_cent = (
        float(np.sum(np.arange(m.shape[0]) * band_power) / (band_sum * max(m.shape[0] - 1, 1)))
        if band_sum > 1e-8
        else 0.3
    )

    e_std = float(np.std(energy))
    c_std = float(np.std(contour))
    g_activity = float(np.clip((g_vel / 0.11) * 0.55 + (e_std / 0.18) * 0.30 + (c_std / 0.18) * 0.15, 0.0, 1.0))
    m_activity = float(np.clip((m_std / 0.15) * 0.45 + (m_flux / 0.045) * 0.55, 0.0, 1.0))

    raw_rms: Optional[float] = None
    raw_centroid_hz: Optional[float] = None
    raw_activity_scale = 0.0
    if raw_audio is not None and len(raw_audio) > 0:
        x = np.asarray(raw_audio, dtype=np.float64).ravel()
        raw_rms = float(np.sqrt(np.mean(x * x)))
        if raw_rms > 1e-5:
            spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
            freqs = np.fft.rfftfreq(len(x), d=1.0 / max(raw_fs, 1))
            s_sum = float(np.sum(spec))
            if s_sum > 1e-12:
                raw_centroid_hz = float(np.sum(freqs * spec) / s_sum)
        else:
            raw_centroid_hz = 0.0
        # Attenuate silent audio controls cleanly so near-silence stays sparse/quiet.
        if raw_rms < 2e-3:
            g_activity *= float(np.clip(raw_rms / 2e-3, 0.0, 1.0))
        raw_activity_scale = raw_rms

    _ = raw_activity_scale
    comb_act = 0.70 * g_activity + 0.30 * (g_activity * m_activity + 0.15 * m_activity)
    activity_score = float(np.clip(comb_act, 0.0, 1.0))
    if g_vel < 0.004 and e_std < 0.005 and c_std < 0.005:
        activity_score = 0.02

    w_safe = float(w) if np.isfinite(w) else 1.0
    return SignalDescriptor(
        w=float(np.clip(w_safe, 0.0, 1.0)),
        contour_mean=float(np.mean(contour)),
        contour_std=c_std,
        energy_mean=float(np.mean(energy)),
        energy_std=e_std,
        gestalt_velocity=g_vel,
        mel_mean=m_mean,
        mel_std=m_std,
        mel_flux=m_flux,
        mel_centroid_norm=m_cent,
        activity_score=activity_score,
        raw_rms=raw_rms,
        raw_centroid_hz=raw_centroid_hz,
    )


def _adaptive_spans(
    onset_env: np.ndarray,
    energy_curve: np.ndarray,
    fps: float,
    note_step_seconds: float,
    energy_threshold: float,
) -> List[Tuple[int, int]]:
    t_len = len(onset_env)
    if t_len == 0:
        return []
    win = max(3, int(round(0.45 * fps)))
    local_bg = _moving_avg(onset_env, win)
    pace_scale = max(float(np.percentile(local_bg, 95)), 0.15)
    local_pace = np.clip(local_bg / pace_scale, 0.0, 1.0)

    base_frames = max(1, int(round(note_step_seconds * fps)))
    min_frames = max(4 if fps >= 50 else 1, int(round(note_step_seconds * 0.45 * fps)))
    max_calm_frames = max(base_frames * 3, int(round(0.95 * fps)))
    min_fast_frames = max(min_frames, int(round(base_frames * 0.50)))

    onset_thresh = max(0.07, 0.45 * float(np.std(onset_env)))
    peak_radius = max(1, int(round(0.02 * fps)))
    is_peak = np.zeros(t_len, dtype=bool)
    for f in range(1, t_len):
        if energy_curve[f] < energy_threshold:
            continue
        lo = max(0, f - peak_radius)
        hi = min(t_len, f + peak_radius + 1)
        if onset_env[f] >= np.max(onset_env[lo:hi]) and onset_env[f] > onset_env[f - 1]:
            if onset_env[f] > local_bg[f] + onset_thresh:
                is_peak[f] = True

    spans: List[Tuple[int, int]] = []
    cur = 0
    while cur < t_len:
        pace_here = float(np.mean(local_pace[cur:min(t_len, cur + min_frames)]))
        target_max = max(min_frames, int(round(max_calm_frames * (1.0 - pace_here) + min_fast_frames * pace_here)))
        limit = min(t_len, cur + target_max)
        end_frame = limit
        for f in range(cur + min_frames, limit):
            if is_peak[f]:
                end_frame = f
                break
        spans.append((cur, end_frame))
        cur = end_frame
    return spans


# pylint: disable=too-many-arguments,too-many-positional-arguments
def _pick_peaks(
    scores: np.ndarray,
    pitches: np.ndarray,
    lo_pitch: int,
    hi_pitch: int,
    scale: str,
    root: int,
    max_notes: int,
    min_gap: int = 3,
    rel_thresh: float = 0.48,
) -> List[Tuple[int, float]]:
    mask = (pitches >= lo_pitch) & (pitches <= hi_pitch)
    sub_p = pitches[mask]
    sub_s = scores[mask]
    if len(sub_s) == 0 or float(np.max(sub_s)) <= 1e-6:
        return []
    cutoff = float(np.max(sub_s)) * rel_thresh
    order = np.argsort(sub_s)[::-1]
    chosen: List[Tuple[int, float]] = []
    for idx in order:
        val = float(sub_s[idx])
        if val < cutoff:
            break
        snapped = snap_pitch_to_scale(float(sub_p[idx]), scale_name=scale, root=root)
        if snapped < lo_pitch or snapped > hi_pitch:
            continue
        if all(abs(snapped - ep) >= min_gap for ep, _ in chosen):
            chosen.append((snapped, val))
            if len(chosen) >= max_notes:
                break
    return sorted(chosen, key=lambda item: item[0])


def _macro_spans(spans: List[Tuple[int, int]], fps: float, min_sec: float) -> List[Tuple[int, int]]:
    if not spans:
        return []
    min_frames = max(1, int(round(min_sec * fps)))
    out: List[Tuple[int, int]] = []
    cur_s, cur_e = spans[0]
    for s_f, e_f in spans[1:]:
        if (cur_e - cur_s) >= min_frames:
            out.append((cur_s, cur_e))
            cur_s, cur_e = s_f, e_f
        else:
            cur_e = e_f
    out.append((cur_s, cur_e))
    return out


def _select_signal_conditioning(desc: SignalDescriptor) -> Dict[str, object]:
    """Derive deterministic scale, root, pitch register, pacing, and ensemble preset from signal traits."""
    root = int(round((desc.contour_mean - 0.25) * 18.0 + (1.0 - desc.w) * 4.0)) % 12

    if desc.gestalt_velocity < 0.045 and desc.mel_flux < 0.032:
        scale = "major" if desc.contour_mean >= 0.52 else "pentatonic"
    elif desc.gestalt_velocity < 0.088:
        scale = "dorian" if desc.contour_std >= 0.13 else "minor"
    else:
        scale = "blues" if desc.w >= 0.5 else "chromatic"

    shift = int(round((desc.contour_mean - 0.50) * 16.0 + (0.50 - desc.w) * 6.0))
    if desc.raw_centroid_hz is not None:
        if desc.raw_centroid_hz > 1800.0:
            shift += 7
        elif desc.raw_centroid_hz < 320.0 and desc.w < 0.5:
            shift -= 4
    shift = int(np.clip(shift, -8, 12))

    # Map activity & flux directly to rhythmic step speed (calm = slower, active = brisker).
    pace = float(np.clip(0.55 * (desc.gestalt_velocity / 0.12) + 0.45 * (desc.mel_flux / 0.05), 0.0, 1.0))
    piano_step = float(np.clip(0.68 - 0.44 * pace, 0.22, 0.72))
    ens_step = float(np.clip(1.28 - 0.80 * pace, 0.42, 1.32))
    phrase_sec = float(np.clip(4.0 - 2.3 * pace, 1.5, 4.0))

    # Choose ensemble instrumentation & active voices purely from signal character.
    if desc.activity_score < 0.28:
        preset_cfg: Dict[str, Optional[str]] = {
            "bass": "cello" if desc.energy_mean > 0.45 else None,
            "pad": "synth_pad",
            "harmony": None,
            "lead": "piano" if desc.contour_mean < 0.55 else "marimba",
            "shimmer": None,
        }
        piano_inst = "electric_piano"
    elif desc.raw_centroid_hz is not None and desc.raw_centroid_hz > 1800.0:
        preset_cfg = {
            "bass": None,
            "pad": "synth_pad" if desc.activity_score > 0.45 else None,
            "harmony": "acoustic_guitar",
            "lead": "flute",
            "shimmer": "music_box",
        }
        piano_inst = "piano"
    elif desc.w < 0.5:
        preset_cfg = dict(ENSEMBLE_PRESETS["lofi_jazz"])
        piano_inst = "piano"
    elif desc.activity_score >= 0.58:
        preset_cfg = dict(ENSEMBLE_PRESETS["orchestral"])
        piano_inst = "piano"
    else:
        preset_cfg = dict(ENSEMBLE_PRESETS["chamber"])
        piano_inst = "piano"

    return {
        "root": root,
        "scale": scale,
        "pitch_shift": shift,
        "piano_step": piano_step,
        "ens_step": ens_step,
        "phrase_sec": phrase_sec,
        "ensemble_cfg": preset_cfg,
        "piano_inst": piano_inst,
    }


def get_conditioning_summary(desc: SignalDescriptor) -> Dict[str, Any]:
    """Return human-readable A4/A5 dynamic conditioning choices for logging and SQLite export."""
    cond = _select_signal_conditioning(desc)
    ens_cfg = dict(cond["ensemble_cfg"])  # type: ignore[arg-type]
    return {
        "chosen_scale": str(cond["scale"]),
        "chosen_root": int(cond["root"]),  # type: ignore[arg-type]
        "chosen_pitch_shift": int(cond["pitch_shift"]),  # type: ignore[arg-type]
        "chosen_piano_step_s": float(cond["piano_step"]),  # type: ignore[arg-type]
        "chosen_ens_step_s": float(cond["ens_step"]),  # type: ignore[arg-type]
        "chosen_piano_inst": str(cond["piano_inst"]),
        "chosen_ens_lead_inst": str(ens_cfg.get("lead") or "none"),
        "chosen_ens_pad_inst": str(ens_cfg.get("pad") or "none"),
        "chosen_ens_bass_inst": str(ens_cfg.get("bass") or "none"),
    }


def _build_energy_and_onset(
    mel01: np.ndarray,
    gestalt: np.ndarray,
    desc: SignalDescriptor,
    use_activity_gate: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mel_diff = np.diff(mel01, axis=1, prepend=mel01[:, :1])
    flux_full = np.mean(np.maximum(mel_diff, 0.0), axis=0)
    flux_scale = max(float(np.percentile(flux_full, 98)), float(np.max(flux_full)) * 0.5, 1e-6)
    flux_norm = np.clip(flux_full / flux_scale, 0.0, 1.0)

    high_flux = np.mean(np.maximum(mel_diff[52:, :], 0.0), axis=0)
    hf_scale = max(float(np.percentile(high_flux, 98)), 1e-6)
    hf_norm = np.clip(high_flux / hf_scale, 0.0, 1.0)

    frame_energy = np.mean(mel01, axis=0)
    local_scale = max(float(np.percentile(frame_energy, 98)), 1e-6)
    e_local = _moving_avg(np.clip(frame_energy / local_scale, 0.0, 1.0), window=7)

    if use_activity_gate:
        # Blend corpus-anchored energy with input gestalt energy envelope and activity gate.
        e_global = np.clip((frame_energy - 0.035) / 0.26, 0.0, 1.0)
        g_e = np.interp(
            np.linspace(0.0, 1.0, mel01.shape[1]),
            np.linspace(0.0, 1.0, gestalt.shape[1]),
            gestalt[1],
        ).astype(np.float32)
        gate = 0.15 + 0.85 * desc.activity_score
        if desc.activity_score <= 0.05:
            gate = 0.05
        e_norm = np.clip((0.45 * e_global + 0.35 * e_local + 0.20 * g_e) * gate, 0.0, 1.0).astype(np.float32)
    else:
        e_norm = e_local

    e_diff = np.maximum(np.diff(e_norm, prepend=e_norm[:1]), 0.0)
    e_scale = max(float(np.percentile(e_diff, 98)), 1e-6)
    onset_env = (0.68 * flux_norm + 0.32 * np.clip(e_diff / e_scale, 0.0, 1.0)).astype(np.float32)
    return e_norm, onset_env, flux_norm.astype(np.float32), hf_norm.astype(np.float32)


def _gestalt_span_values(
    gestalt: np.ndarray, s_f: int, e_f: int, upsample: int = 10
) -> Tuple[float, float]:
    """Return mean (contour, energy) of gestalt over a 100 Hz mel frame slice."""
    g_s = max(0, min(gestalt.shape[1] - 1, s_f // upsample))
    g_e = max(g_s + 1, min(gestalt.shape[1], (e_f + upsample - 1) // upsample))
    return float(np.mean(gestalt[0, g_s:g_e])), float(np.mean(gestalt[1, g_s:g_e]))


def _apply_contour_prior(
    sal_vec: np.ndarray,
    pitches: np.ndarray,
    g_contour: float,
    lo_pitch: int,
    hi_pitch: int,
    sigma_semi: float = 7.5,
) -> np.ndarray:
    """Weight harmonic salience softly toward the target pitch implied by gestalt[0]."""
    target_p = lo_pitch + g_contour * (hi_pitch - lo_pitch)
    prior = np.exp(-0.5 * ((pitches.astype(np.float32) - target_p) / sigma_semi) ** 2)
    return sal_vec * (0.25 + 0.75 * prior)


# pylint: disable=too-many-locals
def _build_expressive_piano_midi(
    mel01: np.ndarray,
    gestalt: np.ndarray,
    desc: SignalDescriptor,
    ablation: str,
) -> pretty_midi.PrettyMIDI:
    fps = SAMPLE_RATE / HOP_LENGTH

    if ablation == "A1_rhythm_unfreeze":
        notes = mel_to_notes(
            mel01,
            scale="pentatonic",
            note_step_seconds=0.30,
            harmonize=True,
            adaptive_rhythm=True,
        )
        return create_pretty_midi(notes, instrument="piano")

    use_gate = ablation in ("A3_activity_gating", "A4_signal_conditioned", "A5_gestalt_anchored")
    use_cond = ablation in ("A4_signal_conditioned", "A5_gestalt_anchored")
    anchor_gestalt = ablation == "A5_gestalt_anchored"
    cond = _select_signal_conditioning(desc) if use_cond else None
    scale = str(cond["scale"]) if cond else "dorian"
    root = int(cond["root"]) if cond else 0
    shift = int(cond["pitch_shift"]) if cond else 0
    step_sec = float(cond["piano_step"]) if cond else 0.30
    inst_name = str(cond["piano_inst"]) if cond else "piano"

    lo_p = max(36, 42 + shift)
    hi_p = min(96, 88 + shift)
    pitches, salience = _harmonic_salience(mel01, min_pitch=lo_p, max_pitch=hi_p)
    e_norm, onset_env, flux_norm, _ = _build_energy_and_onset(mel01, gestalt, desc, use_activity_gate=use_gate)

    energy_thresh = 0.11 if use_gate else 0.08
    spans = _adaptive_spans(onset_env, e_norm, fps, note_step_seconds=step_sec, energy_threshold=energy_thresh)
    notes: List[pretty_midi.Note] = []
    vel_floor = 26 if use_gate else 40
    vel_span = 88 if use_gate else 74

    prev_pitch: Optional[int] = None
    for idx, (s_f, e_f) in enumerate(spans):
        seg_e = float(np.mean(e_norm[s_f:e_f]))
        if seg_e < energy_thresh:
            prev_pitch = None
            continue
        g_c, g_e = _gestalt_span_values(gestalt, s_f, e_f)
        seg_sal = np.mean(salience[:, s_f:e_f], axis=1)
        if anchor_gestalt:
            seg_sal = _apply_contour_prior(seg_sal, pitches, g_c, lo_p, hi_p)
            seg_e = 0.60 * seg_e + 0.40 * g_e * (0.20 + 0.80 * desc.activity_score)
        seg_flux = float(np.mean(flux_norm[s_f:e_f]))
        peaks = _pick_peaks(seg_sal, pitches, lo_p, hi_p, scale=scale, root=root, max_notes=1)
        if not peaks:
            continue
        p_note = peaks[0][0]
        t_start, t_end = s_f / fps, e_f / fps
        dur = max(0.08, (t_end - t_start) * 0.92)
        if p_note == prev_pitch and notes and seg_flux < 0.36 and (t_end - notes[-1].start) < 1.8:
            notes[-1].end = t_start + dur
            continue

        vel = int(np.clip(vel_floor + vel_span * (seg_e ** 0.80) + 10.0 * seg_flux, 24, 122))
        notes.append(pretty_midi.Note(velocity=vel, pitch=p_note, start=t_start, end=t_start + dur))
        prev_pitch = p_note

        # Add supporting bass only when energy & activity justify harmonic weight.
        allow_bass = (not use_gate or (desc.activity_score > 0.25 and seg_e > 0.22)) and (idx % 2 == 0)
        if allow_bass and (p_note - 12) >= 36:
            notes.append(
                pretty_midi.Note(
                    velocity=max(24, int(vel * 0.72)),
                    pitch=p_note - 12,
                    start=t_start,
                    end=t_start + dur,
                )
            )

    return create_pretty_midi(notes, instrument=inst_name)


def _append_macro_bass_pad(
    bass: Optional[pretty_midi.Instrument],
    pad: Optional[pretty_midi.Instrument],
    macro_spans: List[Tuple[int, int]],
    salience: np.ndarray,
    pitches: np.ndarray,
    e_norm: np.ndarray,
    fps: float,
    energy_thresh: float,
    use_gate: bool,
    scale: str,
    root: int,
    shift: int,
) -> None:
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """Populate bass and pad tracks over macro phrase spans."""
    prev_bass: Optional[int] = None
    prev_pad: Tuple[int, ...] = ()
    for s_f, e_f in macro_spans:
        bar_e = float(np.mean(e_norm[s_f:e_f]))
        if bar_e < energy_thresh * 0.90:
            prev_bass = None
            prev_pad = ()
            continue
        bar_sal = np.mean(salience[:, s_f:e_f], axis=1)
        t_start, t_end = s_f / fps, e_f / fps
        if bass is not None:
            b_peaks = _pick_peaks(bar_sal, pitches, 36, min(58, 55 + shift), scale, root, max_notes=1)
            if b_peaks:
                bp = b_peaks[0][0]
                if bp == prev_bass and bass.notes:
                    bass.notes[-1].end = max(bass.notes[-1].end, t_end - 0.04)
                else:
                    vel = int(np.clip(32 + 64 * (bar_e ** 0.85), 26, 98))
                    bass.notes.append(pretty_midi.Note(vel, bp, t_start, max(t_start + 0.12, t_end - 0.04)))
                    prev_bass = bp
        if pad is not None and (not use_gate or bar_e >= energy_thresh * 1.1):
            p_peaks = _pick_peaks(
                bar_sal, pitches, 48 + shift // 2, 68 + shift // 2, scale, root, max_notes=2, min_gap=5
            )
            p_tup = tuple(p for p, _ in p_peaks)
            if p_tup and p_tup == prev_pad and len(pad.notes) >= len(p_tup):
                for n in pad.notes[-len(p_tup):]:
                    n.end = max(n.end, t_end - 0.02)
            elif p_tup:
                vel = int(np.clip(24 + 48 * (bar_e ** 0.9), 22, 76))
                for pp in p_tup:
                    pad.notes.append(pretty_midi.Note(vel, pp, t_start, max(t_start + 0.15, t_end - 0.03)))
                prev_pad = p_tup


def _append_harmony_chords(
    harmony: Optional[pretty_midi.Instrument],
    harmony_spans: List[Tuple[int, int]],
    salience: np.ndarray,
    pitches: np.ndarray,
    e_norm: np.ndarray,
    flux_norm: np.ndarray,
    fps: float,
    energy_thresh: float,
    use_gate: bool,
    scale: str,
    root: int,
    shift: int,
) -> None:
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """Populate 2-note chord harmony track."""
    if harmony is None:
        return
    prev_ch: Tuple[int, ...] = ()
    for s_f, e_f in harmony_spans:
        bar_e = float(np.mean(e_norm[s_f:e_f]))
        if bar_e < energy_thresh * (1.20 if use_gate else 1.0):
            prev_ch = ()
            continue
        bar_sal = np.mean(salience[:, s_f:e_f], axis=1)
        bar_flux = float(np.mean(flux_norm[s_f:e_f]))
        ch_peaks = _pick_peaks(
            bar_sal, pitches, 48 + shift // 2, 74 + shift, scale, root, max_notes=2, min_gap=4
        )
        ch_tup = tuple(p for p, _ in ch_peaks)
        if ch_tup and (ch_tup != prev_ch or bar_flux > 0.35):
            t_start, t_end = s_f / fps, e_f / fps
            dur = max(0.22, t_end - t_start)
            base_vel = int(np.clip(32 + 64 * (bar_e ** 0.85), 28, 102))
            for vi, cp in enumerate(ch_tup):
                harmony.notes.append(
                    pretty_midi.Note(max(26, int(base_vel * (1.0 - 0.12 * vi))), cp, t_start, t_start + dur * 0.9)
                )
            prev_ch = ch_tup


def _append_lead_and_shimmer(
    lead: Optional[pretty_midi.Instrument],
    shimmer: Optional[pretty_midi.Instrument],
    spans: List[Tuple[int, int]],
    salience: np.ndarray,
    pitches: np.ndarray,
    e_norm: np.ndarray,
    flux_norm: np.ndarray,
    hf_norm: np.ndarray,
    fps: float,
    step_sec: float,
    energy_thresh: float,
    use_gate: bool,
    activity_score: float,
    scale: str,
    root: int,
    shift: int,
    gestalt: Optional[np.ndarray] = None,
    anchor_gestalt: bool = False,
) -> None:
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """Populate lead melody and high-frequency transient shimmer accents."""
    hf_thresh = max(0.55, float(np.percentile(hf_norm, 92)))
    prev_lead: Optional[int] = None
    last_shimmer_t = -1.0
    lead_lo = max(48, 60 + shift)
    lead_hi = min(96, 86 + shift)
    for s_f, e_f in spans:
        seg_e = float(np.mean(e_norm[s_f:e_f]))
        if seg_e < energy_thresh:
            prev_lead = None
            continue
        seg_sal = np.mean(salience[:, s_f:e_f], axis=1)
        if anchor_gestalt and gestalt is not None:
            g_c, g_e = _gestalt_span_values(gestalt, s_f, e_f)
            seg_sal = _apply_contour_prior(seg_sal, pitches, g_c, lead_lo, lead_hi)
            seg_e = 0.60 * seg_e + 0.40 * g_e * (0.20 + 0.80 * activity_score)
        seg_flux = float(np.mean(flux_norm[s_f:e_f]))
        seg_hf = float(np.max(hf_norm[s_f:e_f]))
        l_peaks = _pick_peaks(seg_sal, pitches, lead_lo, lead_hi, scale, root, max_notes=1)
        if not l_peaks:
            continue
        lp = l_peaks[0][0]
        t_start, t_end = s_f / fps, e_f / fps
        dur = max(0.14, t_end - t_start)
        if lead is not None:
            if lp == prev_lead and lead.notes and seg_flux < 0.42:
                lead.notes[-1].end = t_start + dur * 0.90
            else:
                l_vel = int(np.clip(36 + 72 * (seg_e ** 0.8) + 12.0 * seg_flux, 30, 118))
                lead.notes.append(pretty_midi.Note(l_vel, lp, t_start, t_start + dur * 0.88))
                prev_lead = lp

        if (
            shimmer is not None
            and seg_hf >= hf_thresh
            and (not use_gate or seg_e >= energy_thresh * 1.15)
            and (t_start - last_shimmer_t) >= max(0.70, step_sec * 1.5)
        ):
            acc_p = snap_pitch_to_scale(min(94, lp + 12), scale_name=scale, root=root)
            acc_v = int(np.clip(38 + 60 * seg_hf * (0.4 + 0.6 * activity_score), 30, 108))
            shimmer.notes.append(pretty_midi.Note(acc_v, acc_p, t_start, t_start + min(0.24, dur * 0.7)))
            last_shimmer_t = t_start


# pylint: disable=too-many-locals
def _build_expressive_ensemble_midi(
    mel01: np.ndarray,
    gestalt: np.ndarray,
    desc: SignalDescriptor,
    ablation: str,
) -> pretty_midi.PrettyMIDI:
    fps = SAMPLE_RATE / HOP_LENGTH

    use_gate = ablation in ("A3_activity_gating", "A4_signal_conditioned", "A5_gestalt_anchored")
    use_cond = ablation in ("A4_signal_conditioned", "A5_gestalt_anchored")
    anchor_gestalt = ablation == "A5_gestalt_anchored"
    cond = _select_signal_conditioning(desc) if use_cond else None
    scale = str(cond["scale"]) if cond else ("pentatonic" if ablation == "A1_rhythm_unfreeze" else "dorian")
    root = int(cond["root"]) if cond else 0
    shift = int(cond["pitch_shift"]) if cond else 0

    pace = float(np.clip(0.55 * (desc.gestalt_velocity / 0.12) + 0.45 * (desc.mel_flux / 0.05), 0.0, 1.0))
    step_sec = float(cond["ens_step"]) if cond else float(np.clip(1.22 - 0.75 * pace, 0.45, 1.25))
    phrase_sec = float(cond["phrase_sec"]) if cond else float(np.clip(3.8 - 2.1 * pace, 1.6, 3.8))
    ens_cfg: Dict[str, Optional[str]] = (
        dict(cond["ensemble_cfg"])  # type: ignore[arg-type]
        if cond
        else dict(ENSEMBLE_PRESETS["chamber"])
    )

    pitches, salience = _harmonic_salience(
        mel01, min_pitch=max(36, 36 + min(0, shift)), max_pitch=min(96, 88 + max(0, shift))
    )
    e_norm, onset_env, flux_norm, hf_norm = _build_energy_and_onset(mel01, gestalt, desc, use_activity_gate=use_gate)

    energy_thresh = 0.13 if use_gate else 0.11
    spans = _adaptive_spans(onset_env, e_norm, fps, note_step_seconds=step_sec, energy_threshold=energy_thresh)
    harmony_spans = _macro_spans(spans, fps, min_sec=max(0.75, phrase_sec * 0.55))
    macro_spans = _macro_spans(spans, fps, min_sec=phrase_sec)

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)

    def _mk(role: str) -> Optional[pretty_midi.Instrument]:
        name = ens_cfg.get(role)
        if not name:
            return None
        prog = INSTRUMENTS.get(name, 0)
        return pretty_midi.Instrument(program=prog, name=role)

    bass = _mk("bass")
    pad = _mk("pad")
    harmony = _mk("harmony")
    lead = _mk("lead")
    shimmer = _mk("shimmer")

    _append_macro_bass_pad(
        bass, pad, macro_spans, salience, pitches, e_norm, fps, energy_thresh, use_gate, scale, root, shift
    )
    _append_harmony_chords(
        harmony, harmony_spans, salience, pitches, e_norm, flux_norm, fps, energy_thresh, use_gate, scale, root, shift
    )
    _append_lead_and_shimmer(
        lead, shimmer, spans, salience, pitches, e_norm, flux_norm, hf_norm,
        fps, step_sec, energy_thresh, use_gate, desc.activity_score, scale, root, shift,
        gestalt=gestalt, anchor_gestalt=anchor_gestalt,
    )

    pm.instruments.extend(inst for inst in (bass, pad, harmony, lead, shimmer) if inst is not None and inst.notes)
    return pm


# pylint: disable=too-many-arguments,too-many-positional-arguments
def synthesize_ablation(
    mel01: np.ndarray,
    gestalt: np.ndarray,
    synth_mode: str = "piano",
    ablation: str = "A4_signal_conditioned",
    w: float = 1.0,
    raw_audio: Optional[np.ndarray] = None,
    raw_fs: int = SAMPLE_RATE,
) -> Tuple[pretty_midi.PrettyMIDI, np.ndarray, SignalDescriptor]:
    """Render mel + gestalt under a named Experiment 3 SoundFont mapping configuration."""
    if ablation not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation '{ablation}'. Expected one of {ABLATION_MODES}")

    mel_arr = np.asarray(mel01, dtype=np.float32)
    gestalt_arr = np.asarray(gestalt, dtype=np.float32)
    desc = compute_signal_descriptor(gestalt_arr, mel_arr, w=w, raw_audio=raw_audio, raw_fs=raw_fs)
    mode = synth_mode.lower()

    if ablation == "A0_baseline":
        if mode == "ensemble":
            pm = mel_to_ensemble_midi(mel_arr, scale="pentatonic")
        else:
            notes = mel_to_notes(mel_arr, scale="pentatonic", note_step_seconds=0.6, adaptive_rhythm=False)
            pm = create_pretty_midi(notes, instrument="piano")
    elif mode == "ensemble":
        pm = _build_expressive_ensemble_midi(mel_arr, gestalt_arr, desc, ablation=ablation)
    else:
        pm = _build_expressive_piano_midi(mel_arr, gestalt_arr, desc, ablation=ablation)

    total_notes = sum(len(inst.notes) for inst in pm.instruments)
    if total_notes == 0:
        return pm, np.zeros(int(SAMPLE_RATE * 2.0), dtype=np.float32), desc
    audio = render_midi_soundfont(pm, fs=SAMPLE_RATE)
    return pm, audio, desc

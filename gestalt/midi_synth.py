"""Digital instrument and MIDI synthesis for Planty.

Converts (80, T) mel spectrograms or (2, T) gestalt curves into scale-snapped
MIDI notes and renders them with a SoundFont (GeneralUser-GS.sf2).
"""
from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import pretty_midi
except ImportError:
    pretty_midi = None

try:
    import tinysoundfont
except ImportError:
    tinysoundfont = None

from gestalt.audio import HOP_LENGTH, N_MELS, SAMPLE_RATE
from gestalt.extract import FRAME_RATE

DEFAULT_SOUNDFONT = Path(__file__).resolve().parents[1] / "soundfonts" / "GeneralUser-GS.sf2"

# General MIDI program numbers
INSTRUMENTS: Dict[str, int] = {
    "piano": 0,           # Acoustic Grand Piano
    "bright_piano": 1,    # Bright Acoustic Piano
    "electric_piano": 4,  # Electric Piano 1 (Rhodes / DX7)
    "harpsichord": 6,     # Harpsichord
    "music_box": 10,      # Music Box
    "vibraphone": 11,     # Vibraphone
    "marimba": 12,        # Marimba
    "acoustic_guitar": 24,# Acoustic Guitar (nylon)
    "electric_guitar": 27,# Electric Guitar (clean)
    "violin": 40,         # Violin
    "cello": 42,          # Cello
    "strings": 48,        # String Ensemble 1 (warm orchestral)
    "synth_strings": 50,  # Synth Strings 1
    "choir": 52,          # Choir Aahs
    "flute": 73,          # Flute
    "synth_pad": 88,      # Warm Pad
    "synth_lead": 80,     # Square Lead
}

DEFAULT_ENSEMBLE_INSTRUMENTS: Dict[str, Optional[Union[str, int]]] = {
    "bass": "cello",
    "pad": "strings",
    "harmony": "piano",
    "lead": "vibraphone",
    "shimmer": "marimba",
}

ENSEMBLE_PRESETS: Dict[str, Dict[str, Optional[Union[str, int]]]] = {
    "chamber": dict(DEFAULT_ENSEMBLE_INSTRUMENTS),
    "lofi_jazz": {
        "bass": "cello",
        "pad": "synth_pad",
        "harmony": "electric_piano",
        "lead": "flute",
        "shimmer": "vibraphone",
    },
    "acoustic": {
        "bass": "cello",
        "pad": None,
        "harmony": "acoustic_guitar",
        "lead": "flute",
        "shimmer": "music_box",
    },
    "orchestral": {
        "bass": "cello",
        "pad": "strings",
        "harmony": "piano",
        "lead": "violin",
        "shimmer": "marimba",
    },
}

_HARMONIC_WEIGHTS: Tuple[Tuple[int, float], ...] = (
    (1, 1.00),
    (2, 0.55),
    (3, 0.35),
    (4, 0.22),
    (5, 0.14),
    (6, 0.10),
)

# Musical scale interval templates (relative to root note, semitones 0..11)
SCALES: Dict[str, List[int]] = {
    "pentatonic": [0, 2, 4, 7, 9],            # Major Pentatonic - naturally pleasant, no clash
    "minor_pentatonic": [0, 3, 5, 7, 10],     # Minor Pentatonic - bluesy / soulful
    "major": [0, 2, 4, 5, 7, 9, 11],          # Diatonic Major
    "minor": [0, 2, 3, 5, 7, 8, 10],          # Natural Minor (Aeolian)
    "dorian": [0, 2, 3, 5, 7, 9, 10],         # Dorian mode - Celtic / Jazz
    "blues": [0, 3, 5, 6, 7, 10],             # Blues hexatonic
    "chromatic": list(range(12)),        # Unconstrained chromatic
}

# Precalculated mel center frequencies (80 bands from 0 to 8000 Hz, Slaney formula)
_MEL_FREQS = np.array([
    0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 280.0, 320.0, 360.0,
    400.0, 440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0, 720.0, 760.0,
    802.7, 851.6, 903.6, 958.8, 1017.4, 1079.6, 1145.7, 1215.8, 1290.2, 1369.2,
    1453.0, 1541.9, 1636.3, 1736.4, 1842.7, 1955.4, 2074.9, 2201.8, 2336.3, 2479.0,
    2630.3, 2790.8, 2961.0, 3141.5, 3332.9, 3535.8, 3750.9, 3978.8, 4220.3, 4476.1,
    4747.0, 5033.8, 5337.5, 5658.9, 5999.0, 6358.8, 6739.4, 7141.8, 7567.2, 8016.7,
    8491.7, 8993.4, 9523.3, 10082.9, 10673.7, 11297.3, 11955.5, 12650.0, 13382.7, 14155.6,
    14970.6, 15830.0, 16736.0, 17691.0, 18697.5, 19758.1, 20875.4, 22052.2, 23291.6, 24596.7
][:80], dtype=np.float32)


@lru_cache(maxsize=4)
def _load_soundfont_bytes(sf_path: str) -> bytes:
    with open(sf_path, "rb") as f:
        return f.read()


def snap_pitch_to_scale(midi_pitch: float, scale_name: str = "pentatonic", root: int = 0) -> int:
    """Snaps continuous MIDI pitch to the nearest note in a musical scale."""
    scale = SCALES.get(scale_name.lower(), SCALES["pentatonic"])
    p_int = int(round(midi_pitch))
    best_p = p_int
    min_dist = 999.0

    for delta in range(-4, 5):
        cand = p_int + delta
        semitone = (cand - root) % 12
        if semitone in scale:
            dist = abs(cand - midi_pitch)
            if dist < min_dist:
                min_dist = dist
                best_p = cand
    return int(best_p)


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge padding."""
    if window <= 1 or len(x) == 0:
        return x.astype(np.float32, copy=False)
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    padded = np.pad(x, (pad_l, pad_r), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _adaptive_note_spans(
    onset_env: np.ndarray,
    frame_energy_norm: np.ndarray,
    fps: float,
    note_step_seconds: float,
    energy_threshold: float,
) -> List[Tuple[int, int]]:
    """Segments frames into variable-duration spans driven by onset density and flux peaks."""
    t_len = len(onset_env)
    if t_len == 0:
        return []

    win = max(3, int(round(0.5 * fps)))
    local_bg = _moving_average(onset_env, win)
    pace_scale = max(float(np.percentile(local_bg, 95)), 0.15)
    local_pace = np.clip(local_bg / pace_scale, 0.0, 1.0)

    base_frames = max(1, int(round(note_step_seconds * fps)))
    # Preserve tight 80ms minimum for legacy short steps (<=0.35s); scale up for slower steps
    min_sec = note_step_seconds * 0.45 if note_step_seconds > 0.35 else min(0.08, note_step_seconds * 0.4)
    min_frames = max(1, int(round(min_sec * fps)))
    if fps >= 50:
        min_frames = max(4, min_frames)
    max_calm_frames = max(base_frames * 3, int(round(0.85 * fps)))
    min_fast_frames = max(min_frames, int(round(base_frames * 0.55)))

    onset_thresh = max(0.08, 0.5 * float(np.std(onset_env)))
    peak_radius = max(1, int(round(0.02 * fps)))
    is_peak = np.zeros(t_len, dtype=bool)
    for f in range(1, t_len):
        if frame_energy_norm[f] < energy_threshold:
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
        target_max = int(round(max_calm_frames * (1.0 - pace_here) + min_fast_frames * pace_here))
        target_max = max(min_frames, target_max)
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
def _emit_mel_chunk_notes(
    notes: List[pretty_midi.Note],
    chunk: np.ndarray,
    freqs: np.ndarray,
    chunk_energy: float,
    start_time: float,
    end_time: float,
    scale: str,
    root: int,
    min_pitch: int,
    max_pitch: int,
    harmonize: bool,
    add_bass: bool,
) -> None:
    """Extracts dominant pitch from a mel slice and appends melody (+ optional bass) notes."""
    spectrum = np.mean(chunk, axis=1)
    spectrum_sq = spectrum ** 2
    sum_p = np.sum(spectrum_sq)
    centroid_hz = float(np.sum(freqs * spectrum_sq) / sum_p) if sum_p > 1e-8 else 440.0

    peak_idx = int(np.argmax(spectrum))
    if 0 < peak_idx < len(spectrum) - 1:
        a, b, c = spectrum[peak_idx - 1], spectrum[peak_idx], spectrum[peak_idx + 1]
        denom = 2 * (2 * b - a - c)
        delta = (a - c) / denom if denom != 0 else 0.0
        peak_hz = freqs[min(len(freqs) - 1, max(0, int(peak_idx + delta)))]
    else:
        peak_hz = freqs[peak_idx]

    f0 = max(65.4, min(0.7 * peak_hz + 0.3 * centroid_hz, 2093.0))
    continuous_pitch = max(min_pitch, min(max_pitch, 69.0 + 12.0 * np.log2(f0 / 440.0)))
    snapped_pitch = snap_pitch_to_scale(continuous_pitch, scale_name=scale, root=root)
    velocity = int(np.clip(45 + 70 * (chunk_energy ** 0.8), 35, 120))

    note_dur = end_time - start_time
    actual_end = start_time + max(0.08, note_dur * 0.92)

    notes.append(pretty_midi.Note(
        velocity=velocity,
        pitch=snapped_pitch,
        start=start_time,
        end=actual_end,
    ))

    if harmonize and add_bass:
        bass_pitch = snapped_pitch - 12
        if bass_pitch >= 36:
            notes.append(pretty_midi.Note(
                velocity=max(35, int(velocity * 0.75)),
                pitch=bass_pitch,
                start=start_time,
                end=actual_end,
            ))


# pylint: disable=too-many-positional-arguments,too-many-locals
def mel_to_notes(
    mel01: np.ndarray,
    scale: str = "pentatonic",
    root: int = 0,
    min_pitch: int = 45,  # A2
    max_pitch: int = 84,  # C6
    bpm: float = 120.0,  # pylint: disable=unused-argument  # retained for caller compatibility
    note_step_seconds: float = 0.6,  # 16th or 8th note duration
    harmonize: bool = True,
    energy_threshold: float = 0.08,
    adaptive_rhythm: bool = False,
) -> List[pretty_midi.Note]:
    """Decodes an (80, T) mel spectrogram into discrete musical notes."""
    if pretty_midi is None:
        raise ImportError("pretty_midi is required. Install with: pip install pretty_midi")

    mel01 = np.asarray(mel01, dtype=np.float32)
    _, t_len = mel01.shape
    fps = SAMPLE_RATE / HOP_LENGTH  # 100 fps

    mel_sub = mel01[:45, :]  # focus on melody/harmony range
    freqs = _MEL_FREQS[:45]
    notes: List[pretty_midi.Note] = []

    frame_energy = np.mean(mel01, axis=0)
    e_max = max(float(np.max(frame_energy)), 1e-6)
    frame_energy_norm = frame_energy / e_max

    if adaptive_rhythm:
        mel_diff = np.diff(mel01, axis=1, prepend=mel01[:, :1])
        flux = np.mean(np.maximum(mel_diff, 0.0), axis=0)
        flux_scale = max(float(np.percentile(flux, 98)), float(np.max(flux)) * 0.5, 1e-6)
        flux_norm = np.clip(flux / flux_scale, 0.0, 1.0)

        e_diff = np.diff(frame_energy_norm, prepend=frame_energy_norm[:1])
        e_onset = np.maximum(e_diff, 0.0)
        e_scale = max(float(np.percentile(e_onset, 98)), float(np.max(e_onset)) * 0.5, 1e-6)
        e_onset_norm = np.clip(e_onset / e_scale, 0.0, 1.0)

        onset_env = (0.65 * flux_norm + 0.35 * e_onset_norm).astype(np.float32)
        spans = _adaptive_note_spans(onset_env, frame_energy_norm, fps, note_step_seconds, energy_threshold)

        note_idx = 0
        for start_frame, end_frame in spans:
            chunk_energy = float(np.mean(frame_energy_norm[start_frame:end_frame]))
            if chunk_energy < energy_threshold:
                continue
            _emit_mel_chunk_notes(
                notes, mel_sub[:, start_frame:end_frame], freqs, chunk_energy,
                start_frame / fps, end_frame / fps, scale, root, min_pitch, max_pitch,
                harmonize, add_bass=(note_idx % 2 == 0),
            )
            note_idx += 1
        return notes

    step_frames = max(1, int(note_step_seconds * fps))
    for start_frame in range(0, t_len, step_frames):
        end_frame = min(t_len, start_frame + step_frames)
        chunk_energy = float(np.mean(frame_energy_norm[start_frame:end_frame]))
        if chunk_energy < energy_threshold:
            continue
        _emit_mel_chunk_notes(
            notes, mel_sub[:, start_frame:end_frame], freqs, chunk_energy,
            start_frame / fps, end_frame / fps, scale, root, min_pitch, max_pitch,
            harmonize, add_bass=((start_frame // step_frames) % 2 == 0),
        )

    return notes


# pylint: disable=too-many-positional-arguments,too-many-locals
def gestalt_to_notes(
    gestalt: np.ndarray,
    scale: str = "pentatonic",
    root: int = 0,
    min_pitch: int = 48,  # C3
    max_pitch: int = 84,  # C6
    note_step_seconds: float = 0.25,
    harmonize: bool = True,
    adaptive_rhythm: bool = False,
) -> List[pretty_midi.Note]:
    """Decodes a (2, T) gestalt (contour + energy) directly into musical notes."""
    if pretty_midi is None:
        raise ImportError("pretty_midi is required. Install with: pip install pretty_midi")

    gestalt = np.asarray(gestalt, dtype=np.float32)
    contour = gestalt[0]
    energy = gestalt[1]
    n_frames = len(contour)

    if adaptive_rhythm:
        c_diff = np.abs(np.diff(contour, prepend=contour[:1]))
        c_scale = max(float(np.percentile(c_diff, 98)), float(np.max(c_diff)) * 0.5, 1e-6)
        e_diff = np.maximum(np.diff(energy, prepend=energy[:1]), 0.0)
        e_scale = max(float(np.percentile(e_diff, 98)), float(np.max(e_diff)) * 0.5, 1e-6)
        onset_env = (0.6 * np.clip(c_diff / c_scale, 0.0, 1.0) + 0.4 * np.clip(e_diff / e_scale, 0.0, 1.0)).astype(
            np.float32
        )
        spans = _adaptive_note_spans(onset_env, energy, float(FRAME_RATE), note_step_seconds, energy_threshold=0.05)
    else:
        step_frames = max(1, int(note_step_seconds * FRAME_RATE))
        spans = [(s, min(n_frames, s + step_frames)) for s in range(0, n_frames, step_frames)]

    notes = []
    note_idx = 0
    for idx, (start_frame, end_frame) in enumerate(spans):
        c_val = float(np.mean(contour[start_frame:end_frame]))
        e_val = float(np.mean(energy[start_frame:end_frame]))

        start_time = start_frame / FRAME_RATE
        end_time = end_frame / FRAME_RATE

        if e_val < 0.05:
            continue

        # Linear contour mapping to pitch range
        continuous_pitch = min_pitch + c_val * (max_pitch - min_pitch)
        snapped_pitch = snap_pitch_to_scale(continuous_pitch, scale_name=scale, root=root)

        velocity = int(np.clip(45 + 75 * (e_val ** 0.8), 35, 120))
        note_dur = end_time - start_time
        actual_end = start_time + max(0.08, note_dur * 0.92)

        notes.append(pretty_midi.Note(
            velocity=velocity,
            pitch=snapped_pitch,
            start=start_time,
            end=actual_end,
        ))

        use_bass = (note_idx % 2 == 0) if adaptive_rhythm else (idx % 2 == 0)
        if harmonize and use_bass:
            bass_pitch = snapped_pitch - 12
            if bass_pitch >= 36:
                notes.append(pretty_midi.Note(
                    velocity=max(35, int(velocity * 0.7)),
                    pitch=bass_pitch,
                    start=start_time,
                    end=actual_end,
                ))
        note_idx += 1

    return notes


def create_pretty_midi(
    notes: List[pretty_midi.Note],
    instrument: str = "piano",
    bpm: float = 120.0,
) -> pretty_midi.PrettyMIDI:
    """Builds a PrettyMIDI object with the selected instrument."""
    if pretty_midi is None:
        raise ImportError("pretty_midi is required.")

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    program = INSTRUMENTS.get(instrument.lower(), 0)
    inst = pretty_midi.Instrument(program=program, name=instrument)
    inst.notes.extend(notes)
    pm.instruments.append(inst)
    return pm


@lru_cache(maxsize=4)
def _mel_frequencies_16k(n_mels: int = N_MELS, fmax: float = SAMPLE_RATE * 0.5) -> np.ndarray:
    """Return Slaney mel center frequencies matching 16 kHz / 80-band librosa extraction."""
    try:
        import librosa  # pylint: disable=import-outside-toplevel
        return librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=fmax).astype(np.float32)
    except ImportError:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        max_mel = min_log_mel + np.log(fmax / min_log_hz) / logstep
        mels = np.linspace(0.0, max_mel, n_mels)
        hz = np.where(mels < min_log_mel, mels * f_sp, min_log_hz * np.exp(logstep * (mels - min_log_mel)))
        return hz.astype(np.float32)


@lru_cache(maxsize=4)
def _harmonic_salience_matrix(min_pitch: int = 36, max_pitch: int = 84) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute (P, 80) harmonic template projection matrix over 16 kHz mel bands."""
    freqs = _mel_frequencies_16k(N_MELS, SAMPLE_RATE * 0.5)
    pitches = np.arange(min_pitch, max_pitch + 1, dtype=np.int32)
    valid_freqs = np.maximum(freqs, 1e-3)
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
    return pitches, mat


# pylint: disable=too-many-positional-arguments
def _pick_separated_peaks(
    scores: np.ndarray,
    pitches: np.ndarray,
    lo_pitch: int,
    hi_pitch: int,
    scale: str,
    root: int,
    max_notes: int = 3,
    min_gap: int = 3,
    rel_thresh: float = 0.48,
) -> List[Tuple[int, float]]:
    """Select up to 'max_notes' scale-snapped harmonic peaks separated by 'min_gap' semitones."""
    mask = (pitches >= lo_pitch) & (pitches <= hi_pitch)
    sub_pitches = pitches[mask]
    sub_scores = scores[mask]
    if len(sub_scores) == 0 or float(np.max(sub_scores)) <= 1e-6:
        return []

    cutoff = float(np.max(sub_scores)) * rel_thresh
    order = np.argsort(sub_scores)[::-1]
    chosen: List[Tuple[int, float]] = []
    for idx in order:
        val = float(sub_scores[idx])
        if val < cutoff:
            break
        snapped = snap_pitch_to_scale(float(sub_pitches[idx]), scale_name=scale, root=root)
        if snapped < lo_pitch or snapped > hi_pitch:
            continue
        if all(abs(snapped - existing_p) >= min_gap for existing_p, _ in chosen):
            chosen.append((snapped, val))
            if len(chosen) >= max_notes:
                break
    return sorted(chosen, key=lambda item: item[0])


def _macro_harmonic_spans(
    spans: List[Tuple[int, int]],
    fps: float,
    min_phrase_sec: float = 0.85,
) -> List[Tuple[int, int]]:
    """Group rhythmic spans into longer macro bars for bass and legato pad harmony."""
    if not spans:
        return []
    min_frames = max(1, int(round(min_phrase_sec * fps)))
    macro: List[Tuple[int, int]] = []
    cur_start, cur_end = spans[0]
    for s_frame, e_frame in spans[1:]:
        if (cur_end - cur_start) >= min_frames:
            macro.append((cur_start, cur_end))
            cur_start, cur_end = s_frame, e_frame
        else:
            cur_end = e_frame
    macro.append((cur_start, cur_end))
    return macro


def _resolve_ensemble_program(spec: Optional[Union[str, int]]) -> Optional[int]:
    """Resolve an ensemble voice instrument name, GM program int, or None/'off'."""
    if spec is None:
        return None
    if isinstance(spec, (int, np.integer)):
        return int(np.clip(int(spec), 0, 127))
    key = str(spec).strip().lower()
    if key in ("", "none", "off"):
        return None
    aliases = {"epiano": "electric_piano", "guitar": "acoustic_guitar"}
    key = aliases.get(key, key)
    if key not in INSTRUMENTS:
        raise ValueError(f"Unknown instrument '{spec}'. Choose from: {sorted(INSTRUMENTS.keys())} or GM int 0..127")
    return INSTRUMENTS[key]


def _resolve_ensemble_config(
    ensemble_instruments: Optional[Union[str, Dict[str, Optional[Union[str, int]]]]]
) -> Dict[str, Optional[int]]:
    """Merge a preset name or partial {role: instrument} override onto defaults."""
    cfg: Dict[str, Optional[Union[str, int]]] = dict(DEFAULT_ENSEMBLE_INSTRUMENTS)
    if isinstance(ensemble_instruments, str):
        preset = ensemble_instruments.strip().lower()
        if preset not in ENSEMBLE_PRESETS:
            raise ValueError(f"Unknown ensemble preset '{ensemble_instruments}'. Choose: {sorted(ENSEMBLE_PRESETS)}")
        cfg.update(ENSEMBLE_PRESETS[preset])
    elif isinstance(ensemble_instruments, dict):
        unknown = set(ensemble_instruments.keys()) - set(DEFAULT_ENSEMBLE_INSTRUMENTS.keys())
        if unknown:
            raise ValueError(
                f"Unknown ensemble role(s) {sorted(unknown)}; valid: {sorted(DEFAULT_ENSEMBLE_INSTRUMENTS)}"
            )
        cfg.update(ensemble_instruments)
    return {role: _resolve_ensemble_program(val) for role, val in cfg.items()}


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def mel_to_ensemble_midi(
    mel01: np.ndarray,
    scale: str = "pentatonic",
    root: int = 0,
    bpm: float = 120.0,
    note_step_seconds: float = 0.96,
    energy_threshold: float = 0.12,
    phrase_seconds: float = 3.2,
    ensemble_instruments: Optional[Union[str, Dict[str, Optional[Union[str, int]]]]] = None,
) -> pretty_midi.PrettyMIDI:
    """Decode an (80, T) mel spectrogram into a spacious, calm multi-instrument PrettyMIDI score.

    Uses all 80 bands via a 1..6 harmonic pitch template matrix (C2..C6) plus
    upper-band (3-8 kHz) transient flux, smoothing melody/harmony changes and
    merging repeated pitches so plant melodies breathe rather than flutter.
    Pass 'ensemble_instruments' as a preset name ('ENSEMBLE_PRESETS') or partial
    dict overriding '{bass, pad, harmony, lead, shimmer}' (use 'None' to mute a role).
    """
    if pretty_midi is None:
        raise ImportError("pretty_midi is required. Install with: pip install pretty_midi")

    mel01 = np.asarray(mel01, dtype=np.float32)
    _, t_len = mel01.shape
    fps = SAMPLE_RATE / HOP_LENGTH  # 100 fps

    frame_energy = np.mean(mel01, axis=0)
    e_max = max(float(np.max(frame_energy)), 1e-6)
    e_norm = _moving_average(np.clip(frame_energy / e_max, 0.0, 1.0), window=9)

    # Subtract per-band baseline floor and sharpen peaks before harmonic unfolding
    band_floor = np.percentile(mel01, 20, axis=1, keepdims=True)
    mel_clean = np.maximum(mel01 - 0.65 * band_floor, 0.0) ** 1.4
    pitches, harm_mat = _harmonic_salience_matrix(min_pitch=36, max_pitch=84)
    salience = harm_mat @ mel_clean  # (49, T)

    mel_diff = np.diff(mel01, axis=1, prepend=mel01[:, :1])
    flux_full = np.mean(np.maximum(mel_diff, 0.0), axis=0)
    flux_scale = max(float(np.percentile(flux_full, 98)), float(np.max(flux_full)) * 0.5, 1e-6)
    flux_norm = np.clip(flux_full / flux_scale, 0.0, 1.0)

    # High-band (3.0 - 8.0 kHz) transient flux drives rare shimmer accents
    high_flux = np.mean(np.maximum(mel_diff[52:, :], 0.0), axis=0)
    hf_scale = max(float(np.percentile(high_flux, 98)), 1e-6)
    hf_norm = np.clip(high_flux / hf_scale, 0.0, 1.0)
    hf_threshold = max(0.55, float(np.percentile(hf_norm, 92)))

    e_diff = np.maximum(np.diff(e_norm, prepend=e_norm[:1]), 0.0)
    e_scale = max(float(np.percentile(e_diff, 98)), 1e-6)
    onset_env = (0.7 * flux_norm + 0.3 * np.clip(e_diff / e_scale, 0.0, 1.0)).astype(np.float32)

    spans = _adaptive_note_spans(onset_env, e_norm, fps, note_step_seconds, energy_threshold)
    harmony_spans = _macro_harmonic_spans(spans, fps, min_phrase_sec=max(0.85, phrase_seconds * 0.55))
    macro_spans = _macro_harmonic_spans(spans, fps, min_phrase_sec=phrase_seconds)

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    role_programs = _resolve_ensemble_config(ensemble_instruments)

    def _inst(role: str):
        prog = role_programs[role]
        return pretty_midi.Instrument(program=prog, name=role) if prog is not None else None

    cello = _inst("bass")
    strings = _inst("pad")
    piano = _inst("harmony")
    vibes = _inst("lead")
    marimba = _inst("shimmer")

    # 1. Macro harmonic bars (~1.6s+): calm Cello bass + breathing String Pad (ties repeats)
    prev_bass: Optional[int] = None
    prev_pad: Tuple[int, ...] = ()
    for s_f, e_f in macro_spans:
        bar_e = float(np.mean(e_norm[s_f:e_f]))
        if bar_e < energy_threshold * 0.85:
            prev_bass = None
            prev_pad = ()
            continue
        bar_sal = np.mean(salience[:, s_f:e_f], axis=1)
        t_start, t_end = s_f / fps, e_f / fps
        if t_end - t_start <= 0.05:
            continue
        bass_peaks = (
            _pick_separated_peaks(bar_sal, pitches, 36, 55, scale, root, max_notes=1)
            if cello is not None else []
        )
        if bass_peaks and cello is not None:
            b_pitch = bass_peaks[0][0]
            if b_pitch == prev_bass and cello.notes:
                cello.notes[-1].end = max(cello.notes[-1].start + 0.02, t_end * 0.96 + 0.04 * t_start)
            else:
                vel = int(np.clip(40 + 52 * (bar_e ** 0.85), 32, 94))
                cello.notes.append(pretty_midi.Note(vel, b_pitch, t_start, max(t_start + 0.02, t_end - 0.04)))
                prev_bass = b_pitch

        pad_peaks = (
            _pick_separated_peaks(bar_sal, pitches, 48, 67, scale, root, max_notes=2, min_gap=5)
            if strings is not None else []
        )
        pad_pitches = tuple(p for p, _ in pad_peaks)
        if strings is not None and pad_pitches and pad_pitches == prev_pad and len(strings.notes) >= len(pad_pitches):
            for n in strings.notes[-len(pad_pitches):]:
                n.end = max(n.start + 0.02, t_end - 0.02)
        elif strings is not None and pad_pitches:
            for p_pitch in pad_pitches:
                vel = int(np.clip(28 + 42 * (bar_e ** 0.9), 26, 74))
                strings.notes.append(pretty_midi.Note(vel, p_pitch, t_start, max(t_start + 0.02, t_end - 0.03)))
            prev_pad = pad_pitches

    # 2. Harmony bars (~0.9s+): Piano clean 2-note chord voicings with dynamic sustain pedal
    if piano is not None:
        pedal_down = False
        prev_chord: Tuple[int, ...] = ()
        for idx, (s_f, e_f) in enumerate(harmony_spans):
            bar_e = float(np.mean(e_norm[s_f:e_f]))
            if bar_e < energy_threshold:
                prev_chord = ()
                if pedal_down:
                    piano.control_changes.append(pretty_midi.ControlChange(64, 0, s_f / fps))
                    pedal_down = False
                continue

            bar_sal = np.mean(salience[:, s_f:e_f], axis=1)
            bar_flux = float(np.mean(flux_norm[s_f:e_f]))
            t_start, t_end = s_f / fps, e_f / fps

            want_pedal = bar_flux < 0.28 and (idx % 3 != 2)
            if want_pedal != pedal_down:
                piano.control_changes.append(pretty_midi.ControlChange(64, 127 if want_pedal else 0, t_start))
                pedal_down = want_pedal

            chord_peaks = _pick_separated_peaks(bar_sal, pitches, 48, 72, scale, root, max_notes=2, min_gap=4)
            chord_pitches = tuple(p for p, _ in chord_peaks)
            if chord_pitches and (chord_pitches != prev_chord or bar_flux > 0.35):
                base_vel = int(np.clip(38 + 58 * (bar_e ** 0.85), 32, 102))
                dur = max(0.25, t_end - t_start)
                for voice_i, c_pitch in enumerate(chord_pitches):
                    v_scaled = max(30, int(base_vel * (1.0 - 0.12 * voice_i)))
                    piano.notes.append(pretty_midi.Note(v_scaled, c_pitch, t_start, t_start + dur * 0.90))
                prev_chord = chord_pitches

        if pedal_down:
            piano.control_changes.append(pretty_midi.ControlChange(64, 0, t_len / fps))

    # 3. Spacious melody (~0.48s adaptive spans, ties identical pitches) + sparse shimmer accents
    prev_lead: Optional[int] = None
    last_shimmer_t: float = -1.0
    for s_f, e_f in spans:
        seg_e = float(np.mean(e_norm[s_f:e_f]))
        if seg_e < energy_threshold:
            prev_lead = None
            continue

        seg_sal = np.mean(salience[:, s_f:e_f], axis=1)
        seg_flux = float(np.mean(flux_norm[s_f:e_f]))
        seg_hf = float(np.max(hf_norm[s_f:e_f]))
        t_start, t_end = s_f / fps, e_f / fps
        dur = max(0.18, t_end - t_start)

        lead_peaks = _pick_separated_peaks(seg_sal, pitches, 62, 84, scale, root, max_notes=1)
        if not lead_peaks:
            continue
        l_pitch = lead_peaks[0][0]

        # Tie repeated pitches unless an expressive onset flux peak arrives
        if vibes is not None:
            if l_pitch == prev_lead and vibes.notes and seg_flux < 0.45:
                vibes.notes[-1].end = t_start + dur * 0.90
            else:
                lead_vel = int(np.clip(46 + 62 * (seg_e ** 0.8) + 10 * seg_flux, 38, 114))
                vibes.notes.append(pretty_midi.Note(lead_vel, l_pitch, t_start, t_start + dur * 0.88))
                prev_lead = l_pitch

        if (
            marimba is not None
            and seg_hf >= hf_threshold
            and (t_start - last_shimmer_t) >= max(0.90, note_step_seconds * 1.8)
        ):
            accent_pitch = snap_pitch_to_scale(min(88, l_pitch + 12), scale_name=scale, root=root)
            accent_vel = int(np.clip(45 + 52 * seg_hf, 40, 104))
            marimba.notes.append(pretty_midi.Note(accent_vel, accent_pitch, t_start, t_start + min(0.24, dur * 0.7)))
            last_shimmer_t = t_start

    # 4. Smooth expression curves (CC 11) onto Strings & Cello
    cc_step = 4
    for frame in range(0, t_len, cc_step):
        expr = int(np.clip(32 + 92 * (float(e_norm[frame]) ** 0.85), 24, 124))
        t_cc = frame / fps
        if strings is not None:
            strings.control_changes.append(pretty_midi.ControlChange(11, expr, t_cc))
        if cello is not None:
            cello.control_changes.append(pretty_midi.ControlChange(11, expr, t_cc))

    pm.instruments.extend(inst for inst in (cello, strings, piano, vibes, marimba) if inst is not None)
    return pm


def render_midi_soundfont(
    pm: pretty_midi.PrettyMIDI,
    soundfont_path: Union[str, Path] = DEFAULT_SOUNDFONT,
    fs: int = SAMPLE_RATE,
) -> np.ndarray:
    """Renders a PrettyMIDI object with a SoundFont to float32 mono audio at fs."""
    if tinysoundfont is None:
        raise ImportError("tinysoundfont is required for SoundFont rendering.")

    sf_path = Path(soundfont_path)
    if not sf_path.exists():
        raise FileNotFoundError(f"SoundFont not found at '{sf_path}'.")

    # Render via temporary MIDI file to preserve sequence timing
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        pm.write(tmp_path)
        synth = tinysoundfont.Synth(samplerate=int(fs))
        synth.sfload(_load_soundfont_bytes(str(sf_path)))
        sequencer = tinysoundfont.Sequencer(synth)
        sequencer.midi_load(tmp_path)

        duration = pm.get_end_time() + 1.0  # release tail
        n_samples = int(duration * fs)
        chunk = int(4 * fs)
        parts = []

        for begin in range(0, n_samples, chunk):
            c_len = min(chunk, n_samples - begin)
            parts.append(np.frombuffer(synth.generate(c_len), dtype=np.float32).copy())

        audio_stereo = np.concatenate(parts).reshape(-1, 2)
        # Downmix to mono
        audio_mono = audio_stereo.mean(axis=1)

        # Normalize to peak 0.90
        peak = np.max(np.abs(audio_mono))
        if peak > 0:
            audio_mono = audio_mono / peak * 0.90
        return audio_mono.astype(np.float32)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


def synthesize_instrument(
    mel_or_gestalt: np.ndarray,
    instrument: str = "piano",
    scale: str = "pentatonic",
    root: int = 0,
    bpm: float = 120.0,
    note_step_seconds: float = 0.25,
    harmonize: bool = True,
    soundfont_path: Union[str, Path] = DEFAULT_SOUNDFONT,
    fs: int = SAMPLE_RATE,
    save_midi_path: Optional[Union[str, Path]] = None,
    adaptive_rhythm: bool = False,
    mode: str = "single",
    ensemble_instruments: Optional[Union[str, Dict[str, Optional[Union[str, int]]]]] = None,
) -> np.ndarray:
    """Convert a (80, T) mel spectrogram or (2, T) gestalt into SoundFont-rendered instrument audio."""
    arr = np.asarray(mel_or_gestalt, dtype=np.float32)
    use_ensemble = mode.lower() == "ensemble" or instrument.lower() == "ensemble"

    if use_ensemble and arr.ndim == 2 and arr.shape[0] == N_MELS:
        ens_step = 0.96 if note_step_seconds == 0.25 else note_step_seconds
        pm = mel_to_ensemble_midi(
            arr, scale=scale, root=root, bpm=bpm, note_step_seconds=ens_step,
            ensemble_instruments=ensemble_instruments,
        )
        if sum(len(inst.notes) for inst in pm.instruments) == 0:
            return np.zeros(int(fs * 2.0), dtype=np.float32)
    else:
        if arr.ndim == 2 and arr.shape[0] == 2:
            notes = gestalt_to_notes(
                arr, scale=scale, root=root,
                note_step_seconds=note_step_seconds, harmonize=harmonize,
                adaptive_rhythm=adaptive_rhythm,
            )
        elif arr.ndim == 2 and arr.shape[0] == N_MELS:
            notes = mel_to_notes(
                arr, scale=scale, root=root, bpm=bpm,
                note_step_seconds=note_step_seconds, harmonize=harmonize,
                adaptive_rhythm=adaptive_rhythm,
            )
        else:
            raise ValueError(f"Expected shape (2, T) or (80, T), got {arr.shape}")

        if not notes:
            return np.zeros(int(fs * 2.0), dtype=np.float32)

        pm = create_pretty_midi(notes, instrument=instrument, bpm=bpm)

    if save_midi_path is not None:
        try:
            pm.write(str(save_midi_path))
        except Exception as e:  # pylint: disable=broad-exception-caught
            print(f"[Warning] Could not save MIDI file to '{save_midi_path}': {e}")

    return render_midi_soundfont(pm, soundfont_path=soundfont_path, fs=fs)

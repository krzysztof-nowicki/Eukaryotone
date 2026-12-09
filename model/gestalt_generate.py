"""
Generate music from a bio signal (or a synthetic test signal) with a trained gestalt model.
"""
import argparse
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch

from model import DEFAULT_CHECKPOINT
from model.architectures import build_model
from model.baseline.gestalt_model import check_output_format
from model.gestalt_dataset import list_prepared_files
from gestalt import FRAME_RATE, SAMPLE_RATE, extract_gestalt, mel_quantiles, mel_to_audio, restore_contrast


class PipelineResult:
    """Container for pipeline outputs supporting tuple unpacking: mel, audio = generate_music(...)"""

    # pylint: disable=redefined-outer-name
    def __init__(self, mel: np.ndarray, audio: Optional[np.ndarray], gestalt: np.ndarray,
                 follow_scores: Optional[Dict[str, float]] = None, info: Optional[Dict[str, Any]] = None):
        self.mel = mel
        self.audio = audio
        self.gestalt = gestalt
        self.follow_scores = follow_scores or {}
        self.info = info or {}

    def __iter__(self):
        """Allows 'mel, audio = generate_music(...)' or 'mel, audio, *rest = ...'"""
        return iter((self.mel, self.audio))

    def __getitem__(self, idx):
        return (self.mel, self.audio)[idx]

    def __repr__(self):
        dur = f"{len(self.audio) / SAMPLE_RATE:.1f}s" if self.audio is not None else "None"
        return f"PipelineResult(mel={self.mel.shape}, audio={dur}, gestalt={self.gestalt.shape})"


def synthetic_signal(kind: str, seconds: float = 60.0, fs: float = 100.0, seed: int = 0) -> np.ndarray:
    """Bio-like test signals with a known 'correct' musical reaction."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    noise = 0.01 * rng.standard_normal(len(t))
    if kind == "ramp":   # slowly rising -> contour should rise
        return t / t[-1] + noise
    if kind == "flat":   # still -> contour ~0.5, steady output
        return np.zeros_like(t) + noise
    if kind == "steps":  # sudden jumps -> sudden changes
        return np.floor(4 * t / t[-1]) / 3 + noise
    if kind == "wave":   # slow oscillation -> up/down melody
        return np.sin(2 * np.pi * 3 * t / t[-1]) + noise
    raise ValueError(f"Unknown test signal: {kind}")


def load_model(checkpoint: str, device: str):
    """Load a trained Gestalt model checkpoint and its upsample factor."""
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        fallback_name = "skeleton_blackbox.pth" if "gestalt" in ckpt_path.name else "gestalt_blackbox.pth"
        fallback = ckpt_path.parent / fallback_name
        if fallback.exists():
            checkpoint = str(fallback)
    ckpt = torch.load(checkpoint, map_location=device)
    model_kwargs = dict(ckpt.get("model_kwargs") or {})
    state_dict = ckpt["model_state"]
    # Compatibility remap for checkpoints saved when GestaltConditionEncoder was separate.
    if any(k.startswith("cond_encoder.") for k in state_dict):
        state_dict = {
            (k[len("cond_encoder."):] if k.startswith("cond_encoder.") else k): v
            for k, v in state_dict.items()
        }
        model_kwargs["flow_matching"] = True
    model = build_model(ckpt["model_name"], upsample=ckpt["upsample"], **model_kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt["upsample"]



@torch.no_grad()
def generate_mel(model, gestalt: np.ndarray, device: str, upsample: int = 10) -> np.ndarray:
    """(2, T) gestalt -> (80, T * upsample) mel, with the format check."""
    sk = torch.from_numpy(gestalt).float().unsqueeze(0).to(device)
    mel = model(sk)
    check_output_format(mel, sk, upsample=upsample)
    return mel[0].cpu().numpy()


def follow_scores(gestalt: np.ndarray, mel: np.ndarray, upsample: int = 10) -> dict:
    """Correlations between input controls and output properties, per gestalt frame."""
    t = gestalt.shape[1]
    frames = mel[:, :t * upsample].reshape(mel.shape[0], t, upsample).mean(axis=2)  # (80, T)
    loudness = frames.mean(axis=0)
    weights = frames / np.maximum(frames.sum(axis=0, keepdims=True), 1e-8)
    height = (np.arange(mel.shape[0])[:, None] * weights).sum(axis=0)  # mean mel band

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else float("nan")

    if t >= 2:
        gestalt_vel = np.abs(np.diff(gestalt[0])) + np.abs(np.diff(gestalt[1]))
        mel_frame_flux = np.mean(np.abs(np.diff(frames, axis=1)), axis=0)
        pace_follow = corr(gestalt_vel, mel_frame_flux)
    else:
        pace_follow = float("nan")

    spectral_flux = float(np.mean(np.abs(np.diff(mel, axis=1)))) if mel.shape[1] >= 2 else 0.0

    return {
        "contour_follow": corr(gestalt[0], height),
        "energy_follow": corr(gestalt[1], loudness),
        "pace_follow": pace_follow,
        "output_height_std": float(height.std()),
        "output_loudness_std": float(loudness.std()),
        "spectral_flux": spectral_flux,
    }


def reference_quantiles(data_dirs, max_files: int = 40) -> np.ndarray:
    """Mel value distribution of the real music the model was trained on (for restore_contrast)."""
    files = list_prepared_files(data_dirs)[:max_files]
    if not files:
        raise FileNotFoundError(f"no prepared music in {data_dirs} (needed for --contrast-ref)")
    mels = []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            mels.append(d["mel"])
    return mel_quantiles(mels)


# pylint: disable=too-many-arguments,too-many-positional-arguments
def mel_to_wav(mel: np.ndarray,
               vocoder: Union[str, Callable[[np.ndarray], Union[np.ndarray, torch.Tensor]], None] = "piano",
               contrast_ref=None,
               griffin_lim_iters: int = 32,
               vocoder_dir: Optional[str] = None,
               scale: str = "pentatonic",
               harmonize: bool = True,
               save_midi_path: Optional[Path] = None,
               adaptive_rhythm: bool = False,
               ensemble: Optional[Union[str, Dict[str, Optional[str]]]] = None,
               verbose: bool = True) -> Optional[np.ndarray]:
    """Model mel -> audio: optional contrast restoration, then digital instrument, harmonic, or vocoder.

    Accepts:
        - 'piano' (or any instrument in gestalt.midi_synth.INSTRUMENTS): SoundFont MIDI synthesis (default)
        - 'ensemble': Multi-instrument SoundFont ensemble arrangement
        - 'harmonic': Clean additive harmonic sinusoidal resynthesis
        - 'griffinlim': Fast algorithmic phase retrieval
        - 'vocos16k': Native 16 kHz iSTFT neural vocoder
        - None / 'none' / 'no_audio': Returns None (bypasses audio generation)
        - Callable: Any custom spec2audio function 'fn(mel) -> audio'
    """
    if vocoder is None or (not callable(vocoder) and str(vocoder).lower() in ("none", "no_audio")):
        return None

    if contrast_ref is not None:
        mel = restore_contrast(mel, contrast_ref)

    if callable(vocoder):
        if verbose:
            print(f"[synth] synthesizing audio using custom callable: {vocoder}")
        out = vocoder(mel)
        if isinstance(out, torch.Tensor):
            out = out.squeeze().detach().cpu().numpy()
        out = np.asarray(out, dtype=np.float32)
        peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
        return (out / peak * 0.9 if peak > 1e-7 else out).astype(np.float32)

    synth_name = str(vocoder).lower()
    if verbose:
        print(f"[synth] synthesizing audio using: {synth_name}")

    if synth_name == "griffinlim":
        return mel_to_audio(mel, n_iter=griffin_lim_iters)
    if synth_name == "vocos16k":
        from gestalt.vocoder_16k import DEFAULT_VOCOS16K_CHECKPOINT, load_vocos16k  # pylint: disable=import-outside-toplevel
        ckpt_path = Path(vocoder_dir) if vocoder_dir else DEFAULT_VOCOS16K_CHECKPOINT
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Vocos16k checkpoint not found at '{ckpt_path}'. Run: python train_vocoder_16k.py"
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        out_wav = load_vocos16k(ckpt_path, device=device).infer_numpy(mel, device=device)
    elif synth_name == "harmonic":
        from gestalt.harmonic_synth import synthesize_harmonic  # pylint: disable=import-outside-toplevel
        out_wav = synthesize_harmonic(mel, scale=scale)
    else:
        from gestalt.midi_synth import INSTRUMENTS, synthesize_instrument  # pylint: disable=import-outside-toplevel
        if synth_name == "ensemble":
            out_wav = synthesize_instrument(
                mel,
                mode="ensemble",
                scale=scale,
                harmonize=harmonize,
                save_midi_path=save_midi_path,
                adaptive_rhythm=True,
                ensemble_instruments=ensemble,
            )
        elif synth_name in INSTRUMENTS or synth_name in ("epiano", "guitar"):
            inst_map = {"epiano": "electric_piano", "guitar": "acoustic_guitar"}
            out_wav = synthesize_instrument(
                mel,
                instrument=inst_map.get(synth_name, synth_name),
                scale=scale,
                harmonize=harmonize,
                save_midi_path=save_midi_path,
                adaptive_rhythm=adaptive_rhythm,
            )
        else:
            raise ValueError(
                f"Unknown synth/vocoder '{vocoder}'. Choose 'piano' (or another SoundFont instrument), "
                "'ensemble', 'harmonic', 'griffinlim', 'vocos16k', None, or pass a callable."
            )
    return out_wav


def parse_ensemble_spec(spec: Optional[str]) -> Optional[Union[str, Dict[str, Optional[str]]]]:
    """Parse an ensemble preset name or 'role=instrument,...' override string."""
    if not spec:
        return None
    if "=" not in spec:
        return spec
    out: Dict[str, Optional[str]] = {}
    for pair in spec.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def generate_spectrogram(source: Union[str, Path, np.ndarray, object],
                         checkpoint: str = DEFAULT_CHECKPOINT,
                         seconds: float = 60.0,
                         channel: Optional[int] = None,
                         device: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Stage 1: Generates (mel, gestalt, info) BEFORE audio synthesis.

    Computes the 80-band log-mel spectrogram first, allowing inspection, plotting,
    or feeding into different spec2audio methods without rerunning the generator model.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, upsample = load_model(checkpoint, device)
    info = {"seconds": seconds, "checkpoint": checkpoint}

    if isinstance(source, np.ndarray) and source.ndim == 2 and source.shape[0] == 2:
        gestalt = source.astype(np.float32)
        info["type"] = "precomputed_gestalt"
    elif hasattr(source, "values") and hasattr(source, "channels"):
        # BioSignal or Signal instance
        from prepare_bio_dataset import prepare_bio_signal  # pylint: disable=import-outside-toplevel
        gestalt, bio_info = prepare_bio_signal(source, seconds, channel=channel if channel is not None else "auto")
        info.update(bio_info)
    elif isinstance(source, (str, Path)) and (Path(source).is_file() or Path(source).suffix == ".npz"):
        p = Path(source)
        with np.load(p, allow_pickle=True) as d:
            if "gestalt" in d:
                gestalt = d["gestalt"].astype(np.float32)  # pylint: disable=no-member
                info["source_file"] = str(p)
                info["type"] = "gestalt_npz"
            else:
                from data_classes.biosignal import BioSignal  # pylint: disable=import-outside-toplevel
                from prepare_bio_dataset import prepare_bio_signal  # pylint: disable=import-outside-toplevel
                bio = BioSignal.load(str(p))
                gestalt, bio_info = prepare_bio_signal(bio, seconds, channel=channel if channel is not None else "auto")
                info.update(bio_info)
                info["source_file"] = str(p)
    elif isinstance(source, np.ndarray) and source.ndim in (1, 2):
        from gestalt.extract import to_mono  # pylint: disable=import-outside-toplevel
        x = to_mono(source)
        n_frames = int(seconds * FRAME_RATE)
        gestalt, extract_info = extract_gestalt(x, n_frames, return_info=True)
        info.update(extract_info)
        info["type"] = "raw_array"
    elif isinstance(source, str) and source in ("ramp", "flat", "steps", "wave"):
        x = synthetic_signal(source, seconds=seconds)
        n_frames = int(seconds * FRAME_RATE)
        gestalt, extract_info = extract_gestalt(x, n_frames, return_info=True)
        info.update(extract_info)
        info["type"] = f"synthetic_{source}"
    else:
        raise ValueError(f"Unsupported source input: {type(source)}")

    mel = generate_mel(model, gestalt, device, upsample)
    return mel, gestalt, info


# pylint: disable=too-many-positional-arguments
def generate_music(source: Union[str, Path, np.ndarray, object],
                   checkpoint: str = DEFAULT_CHECKPOINT,
                   vocoder: Union[str, Callable[[np.ndarray], np.ndarray], None] = "piano",
                   seconds: float = 60.0,
                   channel: Optional[int] = None,
                   contrast: bool = False,
                   contrast_ref: Optional[Union[list, np.ndarray]] = None,
                   device: Optional[str] = None,
                   vocoder_dir: Optional[str] = None,
                   griffin_lim_iters: int = 32) -> PipelineResult:
    """High-level end-to-end generator returning both the spectrogram and audio.

    Supports tuple unpacking:
        mel, audio = generate_music(source)
    """
    mel, gestalt, info = generate_spectrogram(source, checkpoint, seconds, channel, device)
    ref_quantiles = None
    if contrast:
        if contrast_ref is None and Path("data_prepared/music").exists():
            ref_quantiles = reference_quantiles(["data_prepared/music"])
        elif contrast_ref is not None:
            ref_quantiles = reference_quantiles(contrast_ref) if isinstance(contrast_ref, list) else contrast_ref
    audio = mel_to_wav(mel, vocoder, ref_quantiles, griffin_lim_iters, vocoder_dir)
    scores = follow_scores(gestalt, mel)
    return PipelineResult(mel, audio, gestalt, scores, info)


def save_outputs(name: str, out_dir: Path, gestalt: np.ndarray, mel: np.ndarray, audio: np.ndarray = None):
    """Save predicted mel numpy array, optional WAV, and diagnostic spectrogram figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{name}_mel.npy", mel)
    if audio is not None:
        import soundfile as sf  # pylint: disable=import-outside-toplevel
        sf.write(out_dir / f"{name}.wav", audio, SAMPLE_RATE)
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    t_sk = np.arange(gestalt.shape[1]) / FRAME_RATE
    axes[0].plot(t_sk, gestalt[0], label="contour")
    axes[0].plot(t_sk, gestalt[1], label="energy")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"{name}: input gestalt")
    axes[1].imshow(mel, origin="lower", aspect="auto", extent=[0, mel.shape[1] / (FRAME_RATE * 10), 0, mel.shape[0]])
    axes[1].set_title("generated mel spectrogram")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("mel band")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=100)
    plt.close(fig)


def main():
    """CLI entry point for generating music from a bio or synthetic gestalt."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="prepared bio gestalt NPZ (prepare_bio_dataset.py)")
    source.add_argument("--test-signal", choices=["ramp", "flat", "steps", "wave"])
    parser.add_argument("--seconds", type=float, default=60.0, help="music length for --test-signal")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default="model/output/generated")
    parser.add_argument(
        "--vocoder",
        choices=["piano", "strings", "harmonic", "vocos16k", "griffinlim"],
        default="piano",
        help="audio synthesis: 'piano'/'strings' (SoundFont), 'vocos16k', 'harmonic', or 'griffinlim'",
    )
    parser.add_argument("--vocoder-dir", default=None,
                        help="custom directory/path for vocoder weights (default: vocoders/bigvgan_...)")
    parser.add_argument("--contrast-ref", nargs="+", default=["data_prepared/music"],
                        help="prepared music folder(s) whose mel contrast the output should get")
    parser.add_argument("--no-contrast", action="store_true", help="vocode the raw model mel")
    parser.add_argument("--griffin-lim-iters", type=int, default=32)
    parser.add_argument("--no-audio", action="store_true", help="skip mel -> audio (fast)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, upsample = load_model(args.checkpoint, device)
    if args.input:
        with np.load(args.input, allow_pickle=True) as d:
            gestalt = d["gestalt"].astype(np.float32)  # pylint: disable=no-member
        name = Path(args.input).stem
    else:
        x = synthetic_signal(args.test_signal, seconds=args.seconds)
        # the SAME f as for real recordings
        gestalt = extract_gestalt(x, int(args.seconds * FRAME_RATE))
        name = f"test_{args.test_signal}"

    mel = generate_mel(model, gestalt, device, upsample)
    print(f"gestalt {gestalt.shape} -> mel {mel.shape}  ({mel.shape[1] / (FRAME_RATE * upsample):.0f} s), "
          f"range {mel.min():.3f}..{mel.max():.3f}  [format OK]")
    for key, value in follow_scores(gestalt, mel, upsample).items():
        print(f"  {key:20s} {value:+.3f}")
    audio = None
    if not args.no_audio:
        contrast_ref = None if args.no_contrast else reference_quantiles(args.contrast_ref)
        audio = mel_to_wav(mel, args.vocoder, contrast_ref, args.griffin_lim_iters, vocoder_dir=args.vocoder_dir)
    save_outputs(name, Path(args.out), gestalt, mel, audio)
    print(f"saved to {args.out}/{name}.*")


if __name__ == "__main__":
    main()

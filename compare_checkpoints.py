"""Batch checkpoint evaluation and audio synthesis for trained models.

Scans 'model/output/' for trained '.pth' checkpoints, ranks them by
validation L1 loss, and runs inference on a bio recording, synthetic signal,
or training track to produce '.wav' audio, spectrogram plots, and 'PLAYLIST.md'.

Synthesis Modes:
    1. Digital Instrument / SoundFont:
       --synth-mode piano         Acoustic Grand Piano via GeneralUser-GS.sf2 (pristine, zero vocoder noise)
       --synth-mode strings       Warm Orchestral String Ensemble
       --synth-mode epiano        Electric Piano (Rhodes / DX7)
       --synth-mode marimba       Percussive wooden marimba
       --synth-mode guitar        Acoustic nylon guitar
       --synth-mode flute         Solo acoustic flute
       --synth-mode synth_pad     Warm ambient synth pad
       --synth-mode midi          Exports both .mid MIDI file and rendered .wav audio
    2. Clean Additive Harmonic:
       --synth-mode harmonic      Pure crystalline sinusoidal overtone resynthesis (zero phase noise)
    3. Classic Vocoders:
       --synth-mode bigvgan       Pretrained neural vocoder
       --synth-mode griffinlim    Fast algorithmic phase retrieval

Training Music Input Mode:
    Evaluate how faithfully models reconstruct real training music from its gestalt blueprint:
    python compare_checkpoints.py --top 20 --training-music fam --synth-mode piano
    python compare_checkpoints.py --top 20 --training-music jazz --synth-mode strings
    python compare_checkpoints.py --top 20 --training-music "data_prepared/classical/..."

Usage Examples:
    # Run top 20 models on default bio signal (Pleurotus fungi) rendered as Grand Piano:
    python compare_checkpoints.py --top 20 --synth-mode piano

    # Run top 20 models on a plant recording (Mimosa) rendered as Orchestral Strings:
    python compare_checkpoints.py --top 20 --bio-path "data_prepared/bio/19 Dec 1730.npz" --synth-mode strings

    # Compare top 20 models reconstructing training songs from the FAM dataset:
    python compare_checkpoints.py --top 20 --training-music fam --synth-mode piano

    # Clean harmonic additive synthesis snapped to Celtic/Jazz Dorian scale:
    python compare_checkpoints.py --top 20 --synth-mode harmonic --scale dorian
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from scipy.io import wavfile
import torch

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from model.benchmarking_tools import (
    compute_spectral_metrics,
    get_ranked_checkpoints,
    load_input_signal,
    save_diagnostic_plot,
)
from model.gestalt_generate import (
    follow_scores,
    generate_mel,
    load_model,
    mel_to_wav,
    parse_ensemble_spec,
)
from gestalt import FRAME_RATE, SAMPLE_RATE
from gestalt.midi_synth import ENSEMBLE_PRESETS, INSTRUMENTS, SCALES, synthesize_instrument

DEFAULT_CHECKPOINTS_DIR = Path("model/output")
DEFAULT_OUTPUT_DIR = Path("comparison_outputs/top20_music")
DEFAULT_BIO_PATH = Path("data_prepared/bio/19 Dec 1730.npz")

SYNTH_MODES = [
    "piano", "ensemble", "strings", "epiano", "marimba", "guitar", "flute", "synth_pad",
    "harmonic", "midi", "vocos16k", "griffinlim", "none"
]


def parse_args():
    """Parse CLI arguments for checkpoint comparison and synthesis."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=20,
                        help="Number of top best-performing models to evaluate (default: 20). Pass 0 for all.")
    parser.add_argument("--checkpoints-dir", default=str(DEFAULT_CHECKPOINTS_DIR),
                        help="Directory containing trained .pth checkpoints")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="Directory to save generated audio, plots, and comparison report")
    parser.add_argument("--bio-path", default=str(DEFAULT_BIO_PATH),
                        help="Path to biological signal NPZ (or None to use synthetic)")
    parser.add_argument("--signal-kind", choices=["bio", "ramp", "wave", "steps", "flat"], default="bio",
                        help="Type of input signal to feed into models when not using --training-music")
    parser.add_argument("--seconds", type=float, default=30.0,
                        help="Duration in seconds of the test signal (default: 30.0)")

    # Synthesis mode options
    parser.add_argument("--synth-mode", "--vocoder", dest="synth_mode", choices=SYNTH_MODES, default="piano",
                        help="Audio generation/synthesis mode (default: piano). Options: piano, strings, epiano, "
                             "marimba, guitar, flute, synth_pad, harmonic, midi, vocos16k, griffinlim, none")
    parser.add_argument("--scale", choices=list(SCALES.keys()), default="pentatonic",
                        help="Musical scale for pitch snapping (default: pentatonic)")
    parser.add_argument("--instrument", default="piano",
                        help=f"Instrument for MIDI/SoundFont rendering (choices: {', '.join(INSTRUMENTS.keys())})")
    parser.add_argument("--ensemble", default=None,
                        help=f"Ensemble preset ({', '.join(ENSEMBLE_PRESETS.keys())}) or role=inst overrides "
                             "(e.g. 'lead=flute,pad=off' for bass/pad/harmony/lead/shimmer).")
    parser.add_argument("--no-harmonize", action="store_true",
                        help="Disable bass harmonization in SoundFont rendering (single melody voice only)")
    parser.add_argument("--adaptive-rhythm", action="store_true",
                        help="Enable flux/onset-driven adaptive note durations in MIDI/SoundFont synthesis")
    parser.add_argument(
        "--paradigm-showcase",
        action="store_true",
        help="Run side-by-side comparison: Algorithmic Gestalt->MIDI vs Neural->MIDI vs Neural->Vocos16k.",
    )
    parser.add_argument(
        "--instrumental-showcase",
        action="store_true",
        help="Benchmark light_weight & extended GestaltFlowMatcher + instrumental Vocos16k checkpoints.",
    )

    # Training music input option
    parser.add_argument(
        "--training-music",
        default=None,
        help="Input a real training music piece: provide a file path or dataset name "
             "(fam, jazz, classical, midi). Evaluates how faithfully models reconstruct training music.",
    )
    parser.add_argument("--random-training-music", action="store_true",
                        help="Randomly pick a track from the specified dataset instead of the first track")

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional filter: only include specific model architectures (e.g. gestalt_architecture typical_cnn)",
    )
    return parser.parse_args()


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def run_top_models_evaluation(
    checkpoints_dir: Path,
    output_dir: Path,
    top_n: int,
    signal_kind: str,
    bio_path: str,
    training_music: Optional[str],
    random_training_music: bool,
    seconds: float,
    synth_mode: str,
    scale: str = "pentatonic",
    instrument: str = "piano",
    harmonize: bool = True,
    model_filter: Optional[List[str]] = None,
    adaptive_rhythm: bool = False,
    ensemble: Optional[Union[str, Dict[str, Optional[str]]]] = None,
):
    """Evaluate and rank checkpoints on a bio, synthetic, or training music signal."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print(f"PLANTY TOP-{top_n} MODEL MUSIC EVALUATION & SYNTHESIS PIPELINE")
    print("=" * 80)
    print(f"Checkpoints Dir : {checkpoints_dir.resolve()}")
    print(f"Output Playlist : {output_dir.resolve()}")
    print(f"Device          : {device}")
    print(f"Synthesis Mode  : {synth_mode.upper()} (Scale: {scale}, Harmonize: {harmonize}, "
          f"Adaptive Rhythm: {adaptive_rhythm})")

    # Load input signal (Gestalt, name, and optional GT Mel)
    gestalt, signal_name, gt_mel, info = load_input_signal(
        signal_kind=signal_kind,
        bio_path=bio_path,
        training_music=training_music,
        seconds=seconds,
        random_pick=random_training_music,
    )
    is_training_mode = gt_mel is not None

    print(f"Test Signal     : {signal_name} ({gestalt.shape[1] / FRAME_RATE:.1f}s)")
    if is_training_mode:
        print(f"Training Info   : Author='{info.get('author')}', Type='{info.get('music_type')}'")
        print(f"                  Source='{info.get('source_file')}'")

    # Discover and rank top checkpoints
    ranked = get_ranked_checkpoints(checkpoints_dir, top_n=top_n, model_filter=model_filter)
    if not ranked:
        print("[ERROR] No valid checkpoints found to evaluate.")
        return

    print(f"\n[SELECTION] Identified Top {len(ranked)} Model(s) ranked by Validation Loss:\n")
    for idx, r in enumerate(ranked, 1):
        label = r.get("display_model", r["model"])
        print(f"  {idx:02d}. {label:<34s} | {r['dataset']:<10s} | Steps={r['steps']:<4d} | "
              f"Val L1={r['val_l1']:.4f} (Advantage over baseline: +{r['delta']:.4f})")

    vocoder_inst = None
    if synth_mode == "vocos16k":
        from gestalt.vocoder_16k import DEFAULT_VOCOS16K_CHECKPOINT, load_vocos16k  # pylint: disable=import-outside-toplevel
        if not DEFAULT_VOCOS16K_CHECKPOINT.exists():
            raise FileNotFoundError(
                f"Vocos16k checkpoint missing at '{DEFAULT_VOCOS16K_CHECKPOINT}'. Run train_vocoder_16k.py first."
            )
        vocos_model = load_vocos16k(DEFAULT_VOCOS16K_CHECKPOINT, device=device)

        def _vocos_infer(m: np.ndarray) -> np.ndarray:
            return vocos_model.infer_numpy(m, device=device)

        vocoder_inst = _vocos_infer

    # Render Ground Truth Audio if training music mode
    gt_audio_file = None
    if is_training_mode and gt_mel is not None:
        print("\n" + "-" * 80)
        print("RENDERING GROUND TRUTH AUDIO REFERENCE")
        print("-" * 80)
        gt_audio_file = output_dir / f"ground_truth_{signal_name}.wav"
        gt_midi_file = output_dir / f"ground_truth_{signal_name}.mid" if synth_mode == "midi" else None
        try:
            gt_audio = mel_to_wav(
                gt_mel,
                vocoder=(
                    vocoder_inst
                    if (synth_mode == "vocos16k" and vocoder_inst is not None)
                    else (instrument if synth_mode == "midi" else synth_mode)
                ),
                scale=scale,
                harmonize=harmonize,
                save_midi_path=gt_midi_file,
                adaptive_rhythm=adaptive_rhythm,
                verbose=False,
            )
            if gt_audio is not None and len(gt_audio) > 0:
                wavfile.write(gt_audio_file, SAMPLE_RATE, gt_audio)
                print(f"  --> Saved Ground Truth Audio: {gt_audio_file.name} ({len(gt_audio)/SAMPLE_RATE:.1f}s)")
        except Exception as gt_err:  # pylint: disable=broad-exception-caught
            print(f"  [Warning] Ground truth audio synthesis error: {gt_err}")

    model_records = []
    generated_mels = {}

    print("\n" + "=" * 80)
    print("GENERATING MUSIC & EVALUATING CHECKPOINTS")
    print("=" * 80)

    for rank, r in enumerate(ranked, 1):
        ckpt_path = r["path"]
        label = r.get("display_model", r["model"])
        model_tag = f"rank{rank:02d}_{label}_{r['dataset']}_val{r['val_l1']:.4f}"
        print(f"\n[{rank:02d}/{len(ranked)}] Evaluating: {label} ({r['dataset']}, val L1: {r['val_l1']:.4f})")

        try:
            model, upsample = load_model(str(ckpt_path), device)
            t0 = time.time()
            mel = generate_mel(model, gestalt, device, upsample=upsample)
            inf_time = time.time() - t0
            generated_mels[model_tag] = mel

            scores = follow_scores(gestalt, mel, upsample=upsample)
            spectral = compute_spectral_metrics(mel)

            # Reconstruction metrics (if training music mode)
            recon_l1 = None
            mel_corr = None
            if is_training_mode and gt_mel is not None:
                mel_crop = mel[:, :gt_mel.shape[1]]
                gt_crop = gt_mel[:, :mel.shape[1]]
                recon_l1 = float(np.mean(np.abs(mel_crop - gt_crop)))
                # Pearson correlation coefficient
                corr_mat = np.corrcoef(mel_crop.ravel(), gt_crop.ravel())
                mel_corr = float(corr_mat[0, 1]) if not np.isnan(corr_mat[0, 1]) else 0.0

            # Audio synthesis
            audio = None
            wav_file = output_dir / f"{model_tag}_{signal_name}.wav"
            midi_file = output_dir / f"{model_tag}_{signal_name}.mid" if synth_mode == "midi" else None

            try:
                audio = mel_to_wav(
                    mel,
                    vocoder=(
                        vocoder_inst
                        if (synth_mode == "vocos16k" and vocoder_inst is not None)
                        else (instrument if synth_mode == "midi" else synth_mode)
                    ),
                    scale=scale,
                    harmonize=harmonize,
                    save_midi_path=midi_file,
                    adaptive_rhythm=adaptive_rhythm,
                    ensemble=ensemble,
                    verbose=False,
                )
                if audio is not None and len(audio) > 0:
                    wavfile.write(wav_file, SAMPLE_RATE, audio)
                    print(f"  --> Saved Audio : {wav_file.name} ({len(audio)/SAMPLE_RATE:.1f}s)")
            except Exception as wav_err:  # pylint: disable=broad-exception-caught
                print(f"  [Warning] Audio synthesis error: {wav_err}")

            # Spectrogram figure
            png_file = output_dir / f"{model_tag}_{signal_name}.png"
            save_diagnostic_plot(
                png_file, gestalt, mel, audio,
                title=f"{label} ({r['dataset']})",
                rank=rank, val_l1=r["val_l1"],
                gt_mel=gt_mel, recon_l1=recon_l1, mel_corr=mel_corr
            )
            print(f"  --> Saved Plot  : {png_file.name}")

            record = {
                "rank": rank,
                "tag": model_tag,
                "model": label,
                "dataset": r["dataset"],
                "steps": r["steps"],
                "val_l1": r["val_l1"],
                "mean_mel": r["mean_mel"],
                "delta": r["delta"],
                "recon_l1": recon_l1,
                "mel_corr": mel_corr,
                "contour_follow": scores.get("contour_follow", float("nan")),
                "energy_follow": scores.get("energy_follow", float("nan")),
                "pace_follow": scores.get("pace_follow", float("nan")),
                "spectral_flux": scores.get("spectral_flux", 0.0),
                "dynamic_range_db": spectral["dynamic_range_db"],
                "entropy": spectral["spectral_entropy"],
                "inference_time": round(inf_time, 3),
                "wav_file": wav_file.name,
                "wav_path": str(wav_file.resolve()),
                "png_file": png_file.name,
                "png_path": str(png_file.resolve()),
            }
            model_records.append(record)

            pf_str = f"{record['pace_follow']:+.3f}" if not np.isnan(record["pace_follow"]) else "N/A"
            if is_training_mode and recon_l1 is not None and mel_corr is not None:
                print(f"  [Reconstruction] L1 Error: {recon_l1:.4f} | Mel Correlation: {mel_corr:+.4f} | "
                      f"Contour Follow: {record['contour_follow']:+.3f} | Pace Follow: {pf_str} | "
                      f"Flux: {record['spectral_flux']:.4f}")
            else:
                print(f"  [Scores] Contour Follow: {record['contour_follow']:+.3f} | "
                      f"Energy Follow: {record['energy_follow']:+.3f} | Pace Follow: {pf_str} | "
                      f"Flux: {record['spectral_flux']:.4f} | Dyn Range: {record['dynamic_range_db']:.1f} dB")

        except Exception as gen_err:  # pylint: disable=broad-exception-caught
            print(f"  [FAILED] Could not generate from checkpoint {ckpt_path.name}: {gen_err}")

    # Generate PLAYLIST.md
    playlist_path = output_dir / "PLAYLIST.md"
    try:
        with open(playlist_path, "w", encoding="utf-8") as f:
            f.write(f"# Top-{len(model_records)} Model Music Listening Guide & Playlist\n\n")
            f.write(f"- **Evaluated Checkpoints**: Top {len(model_records)} models from '{checkpoints_dir}'\n")
            f.write(f"- **Input Signal**: '{signal_name}' ({seconds:.1f} seconds)\n")
            f.write(f"- **Synthesis Mode**: '{synth_mode}' (Scale: '{scale}', Harmonize: '{harmonize}', "
                    f"Adaptive Rhythm: '{adaptive_rhythm}')\n")
            if is_training_mode:
                f.write("- **Evaluation Mode**: **Training Music Reconstruction Fidelity**\n")
                f.write(f"- **Source Track**: '{info.get('source_file')}'\n")
                if gt_audio_file and gt_audio_file.exists():
                    f.write(f"- **Original Reference Audio**: [▶ Play Ground Truth WAV]({gt_audio_file.name})\n")
            f.write("\n")

            f.write("## 🎧 How to Evaluate the Audio Output\n\n")
            if is_training_mode:
                f.write("When comparing models on training music:\n")
                f.write("1. **Mel Reconstruction Fidelity (Recon L1)**: Lower is better. "
                        "Measures average difference between predicted and true mel bands.\n")
                f.write("2. **Mel Correlation (Pearson r)**: Higher is better (up to +1.0). "
                        "Measures whether the model captured melodic hooks and harmonic progressions.\n")
                f.write("3. **Subjective Listening**: Play the Ground Truth audio, then listen to Rank #01 "
                        "and #02 to hear how close the instrument reproduction is!\n\n")
            else:
                f.write(
                    "When listening to these '.wav' files, check for the following three core musical properties:\n"
                )
                f.write("1. **Pitch Articulation (Contour Tracking)**: Does the melody rise when the blue "
                        "contour curve rises, or does it sit at a monotonous drone?\n")
                f.write("2. **Dynamic Range & Expression**: Does volume crescendo during peaks and subside "
                        "during still sections, or is it flat?\n")
                f.write("3. **Harmonic Texture**: Do you hear distinct instrument timbres (piano, strings, chords) "
                        "or smoothed static noise?\n\n")

            f.write("## 🏆 Ranked Models & Audio Links\n\n")
            if is_training_mode:
                f.write("| Rank | Model Architecture | Dataset | Val L1 | Recon L1 | Mel Corr | "
                        "Contour Follow | Pace Follow | Flux | Listen (.wav) | Spectrogram (.png) |\n")
                f.write("|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
                for r in model_records:
                    cf = f"{r['contour_follow']:+.3f}" if not np.isnan(r['contour_follow']) else "N/A"
                    pf = f"{r['pace_follow']:+.3f}" if not np.isnan(r['pace_follow']) else "N/A"
                    r_l1 = f"{r['recon_l1']:.4f}" if r['recon_l1'] is not None else "N/A"
                    r_corr = f"{r['mel_corr']:+.3f}" if r['mel_corr'] is not None else "N/A"
                    f.write(
                        f"| **#{r['rank']:02d}** | **{r['model']}** | '{r['dataset']}' | "
                        f"'{r['val_l1']:.4f}' | '{r_l1}' | '{r_corr}' | '{cf}' | '{pf}' | "
                        f"'{r['spectral_flux']:.4f}' | [▶ Play WAV]({r['wav_file']}) "
                        f"| [📊 View Plot]({r['png_file']}) |\n"
                    )
            else:
                f.write("| Rank | Model Architecture | Dataset | Val L1 | Contour Follow | "
                        "Pace Follow | Flux | Dyn Range | Listen (.wav) | Spectrogram (.png) |\n")
                f.write("|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
                for r in model_records:
                    cf = f"{r['contour_follow']:+.3f}" if not np.isnan(r['contour_follow']) else "N/A"
                    pf = f"{r['pace_follow']:+.3f}" if not np.isnan(r['pace_follow']) else "N/A"
                    f.write(
                        f"| **#{r['rank']:02d}** | **{r['model']}** | '{r['dataset']}' | "
                        f"'{r['val_l1']:.4f}' | '{cf}' | '{pf}' | '{r['spectral_flux']:.4f}' | "
                        f"'{r['dynamic_range_db']:.1f} dB' | "
                        f"[▶ Play WAV]({r['wav_file']}) | [📊 View Plot]({r['png_file']}) |\n"
                    )

            f.write("\n## 🔍 Deep Breakdown per Model\n\n")
            for r in model_records:
                pf = f"{r['pace_follow']:+.3f}" if not np.isnan(r['pace_follow']) else "N/A"
                f.write(f"### Rank #{r['rank']:02d}: {r['model']} ({r['dataset']})\n")
                f.write(
                    f"- **Validation Loss**: '{r['val_l1']:.4f}' "
                    f"(Baseline: '{r['mean_mel']:.4f}', Margin: '+{r['delta']:.4f}')\n"
                )
                if is_training_mode and r['recon_l1'] is not None:
                    f.write(f"- **Reconstruction L1 Error**: '{r['recon_l1']:.4f}'\n")
                    f.write(f"- **Melody Pearson Correlation**: '{r['mel_corr']:+.4f}'\n")
                f.write(f"- **Contour Follow Score**: '{r['contour_follow']:+.3f}'\n")
                f.write(f"- **Energy Follow Score**: '{r['energy_follow']:+.3f}'\n")
                f.write(f"- **Pace Follow Score**: '{pf}'\n")
                f.write(f"- **Spectral Flux**: '{r['spectral_flux']:.4f}'\n")
                f.write(f"- **Dynamic Range**: '{r['dynamic_range_db']:.1f} dB'\n")
                f.write(f"- **Spectral Entropy**: '{r['entropy']:.2f}'\n")
                f.write(f"- **Inference Latency**: '{r['inference_time']:.3f} s'\n")
                f.write(f"- **Audio File**: '{r['wav_file']}'\n")
                f.write(f"- **Spectrogram**: ![{r['tag']}]({r['png_file']})\n\n")
                f.write("---\n\n")

        print(f"\n[PLAYLIST] Created complete listening guide: {playlist_path.resolve()}")
    except OSError as e:
        print(f"[Warning] Could not write PLAYLIST.md: {e}")

    print("\n" + "=" * 80)
    print(f"EVALUATION COMPLETE: {len(model_records)} audio files ready in {output_dir.resolve()}")
    print("=" * 80)


def _save_paradigm_figure(
    out_png: Path,
    gestalt: np.ndarray,
    audio: np.ndarray,
    title: str,
    mel: Optional[np.ndarray] = None,
) -> None:
    """Plot input gestalt, optional predicted mel (or audio mel), and synthesized waveform."""
    from gestalt.audio import mel_spectrogram  # pylint: disable=import-outside-toplevel

    disp_mel = mel if mel is not None else mel_spectrogram(audio)
    save_diagnostic_plot(
        out_png,
        gestalt,
        disp_mel,
        audio,
        title=title,
        rank=0,
        val_l1=0.0,
    )


# pylint: disable=too-many-arguments,too-many-positional-arguments
def _evaluate_showcase_candidate(
    slug: str,
    title: str,
    ckpt_path: Optional[Path],
    mode: str,
    desc: str,
    gestalt: np.ndarray,
    signal_name: str,
    output_dir: Path,
    device: str,
    scale: str,
    harmonize: bool,
    vocos_fn: Optional[Callable[[np.ndarray], np.ndarray]],
) -> Optional[Dict[str, Any]]:
    """Run inference, audio synthesis, metrics, and WAV/PNG export for one showcase entry."""
    from gestalt.audio import mel_spectrogram  # pylint: disable=import-outside-toplevel
    from gestalt.midi_synth import (  # pylint: disable=import-outside-toplevel
        gestalt_to_notes,
        mel_to_ensemble_midi,
        mel_to_notes,
        render_midi_soundfont,
    )

    if ckpt_path is not None and not ckpt_path.exists():
        print(f"[SKIP] Missing checkpoint: {ckpt_path}")
        return None
    if mode == "vocos16k" and vocos_fn is None:
        print(f"[SKIP] Vocos16k checkpoint missing for {slug}")
        return None

    pred_mel = None
    if ckpt_path is None:
        audio = synthesize_instrument(gestalt, instrument="piano", scale=scale, harmonize=harmonize)
        notes_count = len(gestalt_to_notes(gestalt, scale=scale, harmonize=harmonize))
        eval_mel = mel_spectrogram(audio)[:, :gestalt.shape[1] * 10]
        scores = follow_scores(gestalt, eval_mel)
        spec = compute_spectral_metrics(eval_mel)
    else:
        model, upsample = load_model(str(ckpt_path), device)
        pred_mel = generate_mel(model, gestalt, device, upsample=upsample)
        scores = follow_scores(gestalt, pred_mel, upsample=upsample)
        spec = compute_spectral_metrics(pred_mel)
        if mode == "vocos16k":
            audio = vocos_fn(pred_mel)
            notes_count = 0
        elif mode == "ensemble":
            pm = mel_to_ensemble_midi(pred_mel, scale=scale)
            notes_count = sum(len(inst.notes) for inst in pm.instruments)
            audio = render_midi_soundfont(pm) if notes_count > 0 else np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
        else:
            audio = synthesize_instrument(pred_mel, instrument="piano", scale=scale, harmonize=harmonize)
            notes_count = len(mel_to_notes(pred_mel, scale=scale, harmonize=harmonize))

    wav_file = output_dir / f"{slug}_{signal_name}.wav"
    png_file = output_dir / f"{slug}_{signal_name}.png"
    wavfile.write(wav_file, SAMPLE_RATE, audio)
    _save_paradigm_figure(png_file, gestalt, audio, title, mel=pred_mel)

    audio_mel = mel_spectrogram(audio)
    audio_spec = compute_spectral_metrics(audio_mel)
    print(
        f"[SHOWCASE] {slug} -> Mel DR={spec['dynamic_range_db']:.1f}dB | "
        f"Audio DR={audio_spec['dynamic_range_db']:.1f}dB | "
        f"CF={scores['contour_follow']:+.3f} EF={scores['energy_follow']:+.3f}"
    )
    return {
        "slug": slug,
        "title": title,
        "mode": mode,
        "desc": desc,
        "mel_dr_db": spec["dynamic_range_db"],
        "mel_entropy": spec["spectral_entropy"],
        "mel_flux": scores["spectral_flux"],
        "audio_dr_db": audio_spec["dynamic_range_db"],
        "cf": scores["contour_follow"],
        "ef": scores["energy_follow"],
        "pf": scores["pace_follow"],
        "notes": notes_count,
        "wav": wav_file.name,
        "png": png_file.name,
    }


# pylint: disable=too-many-positional-arguments
def run_paradigm_showcase(
    checkpoints_dir: Path,
    output_dir: Path,
    bio_path: str,
    seconds: float = 30.0,
    scale: str = "pentatonic",
    harmonize: bool = True,
) -> None:
    """Compare algorithmic Gestalt->MIDI vs Neural->MIDI vs Neural->Vocos16k side-by-side."""
    from gestalt.vocoder_16k import DEFAULT_VOCOS16K_CHECKPOINT, load_vocos16k  # pylint: disable=import-outside-toplevel

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("*.wav"):
        old_file.unlink(missing_ok=True)
    for old_file in output_dir.glob("*.png"):
        old_file.unlink(missing_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gestalt, signal_name, _, _ = load_input_signal("bio", bio_path, None, seconds=seconds)

    vocos_fn = None
    if DEFAULT_VOCOS16K_CHECKPOINT.exists():
        vocos = load_vocos16k(DEFAULT_VOCOS16K_CHECKPOINT, device=device)

        def _vocos_fn(m: np.ndarray) -> np.ndarray:
            return vocos.infer_numpy(m, device=device)

        vocos_fn = _vocos_fn

    candidates = [
        (
            "01_algorithmic_gestalt_piano",
            "Algorithmic Gestalt -> MIDI (No Model)",
            None,
            "piano",
            "No neural network: raw contour/energy directly to scale-snapped piano notes.",
        ),
        (
            "02_gestalt_light_weight_piano",
            "GestaltArchitecture (light_weight) -> MIDI Piano",
            checkpoints_dir / "gestalt_architecture_light_weight_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "piano",
            "L1/MelSpectral baseline converted to monophonic melody + octave bass MIDI.",
        ),
        (
            "03_gestalt_extended_piano",
            "GestaltArchitecture (extended) -> MIDI Piano",
            checkpoints_dir / "gestalt_architecture_extended_fam_s2000_lr0.0004_b16_c8.0s.pth",
            "piano",
            "Extended 8.29M baseline converted to monophonic melody + octave bass MIDI.",
        ),
        (
            "04_gestalt_light_weight_vocos16k",
            "GestaltArchitecture (light_weight) -> Vocos16k",
            checkpoints_dir / "gestalt_architecture_light_weight_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "vocos16k",
            "Full 80-band L1 spectrogram vocoded natively at 16 kHz / 100 fps.",
        ),
        (
            "05_gestalt_adv_vocos16k",
            "GestaltArchitecture + MelPatchGAN -> Vocos16k",
            checkpoints_dir / "gestalt_architecture_adv_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "vocos16k",
            "Adversarially sharpened 80-band spectrogram vocoded with Vocos16k.",
        ),
        (
            "06_gestalt_flow_vocos16k",
            "GestaltFlowMatcher (Flow Matching) -> Vocos16k",
            checkpoints_dir / "gestalt_flow_light_weight_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "vocos16k",
            "Conditional Flow Matching spectrogram vocoded with Vocos16k.",
        ),
        (
            "07_gestalt_adv_piano",
            "GestaltArchitecture + MelPatchGAN -> MIDI Piano",
            checkpoints_dir / "gestalt_architecture_adv_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "piano",
            "Adversarial model rendered via SoundFont piano.",
        ),
        (
            "08_gestalt_flow_piano",
            "GestaltFlowMatcher -> MIDI Piano",
            checkpoints_dir / "gestalt_flow_light_weight_fam_s2000_lr0.0005_b16_c8.0s.pth",
            "piano",
            "Flow matching model rendered via SoundFont piano.",
        ),
    ]

    rows = []
    for slug, title, ckpt_path, mode, desc in candidates:
        row = _evaluate_showcase_candidate(
            slug, title, ckpt_path, mode, desc, gestalt, signal_name,
            output_dir, device, scale, harmonize, vocos_fn,
        )
        if row is not None:
            rows.append(row)

    md_lines = [
        "# Generation Paradigm Comparison",
        "",
        f"- **Input Bio Signal**: '{signal_name}' ('{seconds:.1f}s')",
        f"- **MIDI Scale**: '{scale}' (Harmonize: '{harmonize}')",
        "- **Native Vocoder**: 'Vocos16k' ('16 kHz / 100 fps' trained on 'music_data_converted/FAM')",
        "",
        "## What to Listen For",
        (
            "1. **Stage 1 ('01_algorithmic_gestalt_piano')**: No neural network — "
            "notes follow the slow voltage contour directly."
        ),
        (
            "2. **Stage 2 ('02', '03' '-> MIDI Piano')**: Neural model adds musical phrasing "
            "and note variety, while 'mel_to_notes' simplifies 80 bands to 1 melody + octave bass."
        ),
        (
            "3. **Stage 3 ('04', '05', '06' '-> Vocos16k')**: Preserves the full 80-band spectrogram "
            "directly into 16 kHz audio, comparing L1 blur vs. MelPatchGAN vs. Flow Matching."
        ),
        "",
        "| Track | Pipeline | Mel DR (dB) | Mel Flux | Audio DR (dB) | Notes | CF / EF / PF | Listen | Plot |",
        "|:---|:---|---:|---:|---:|---:|:---|:---:|:---:|",
    ]
    for r in rows:
        notes_str = str(r["notes"]) if r["notes"] > 0 else "continuous"
        md_lines.append(
            f"| **{r['title']}** | '{r['mode']}' | {r['mel_dr_db']:.1f} | {r['mel_flux']:.4f} | "
            f"{r['audio_dr_db']:.1f} | {notes_str} | '{r['cf']:+.2f}' / '{r['ef']:+.2f}' / '{r['pf']:+.2f}' | "
            f"[WAV]({r['wav']}) | [PNG]({r['png']}) |"
        )
    (output_dir / "PLAYLIST.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[SHOWCASE] Saved comparison playlist to {output_dir / 'PLAYLIST.md'}")


# pylint: disable=too-many-positional-arguments,too-many-locals
def run_instrumental_showcase(
    checkpoints_dir: Path,
    output_dir: Path,
    bio_path: str,
    seconds: float = 30.0,
    scale: str = "pentatonic",
    harmonize: bool = True,
) -> None:
    """Benchmark deterministic, flow (light & extended), and matched instrumental Vocos16k pipelines."""
    from gestalt.vocoder_16k import DEFAULT_VOCOS16K_CHECKPOINT, load_vocos16k  # pylint: disable=import-outside-toplevel

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("*.wav"):
        old_file.unlink(missing_ok=True)
    for old_file in output_dir.glob("*.png"):
        old_file.unlink(missing_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gestalt, signal_name, _, _ = load_input_signal("bio", bio_path, None, seconds=seconds)

    voc_dir = checkpoints_dir / "vocoder_16k"
    voc_paths = {
        "fam": DEFAULT_VOCOS16K_CHECKPOINT,
        "classical": voc_dir / "vocos16k_classical.pth",
        "jazz": voc_dir / "vocos16k_jazz.pth",
        "classical_jazz": voc_dir / "vocos16k_classical_jazz.pth",
    }
    vocos_fns: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for key, vpath in voc_paths.items():
        if vpath.exists():
            model_v = load_vocos16k(vpath, device=device)

            def _make_fn(v_mod):
                return lambda m: v_mod.infer_numpy(m, device=device)

            vocos_fns[key] = _make_fn(model_v)

    def _voc_for_ds(ds: str) -> str:
        if ds in ("classical", "jazz", "classical_jazz"):
            return ds
        if ds == "all_music" and "classical_jazz" in vocos_fns:
            return "classical_jazz"
        return "fam"

    entries = [
        (
            "00_algorithmic_gestalt_piano",
            "Algorithmic Gestalt -> MIDI (No Model)",
            None,
            "piano",
            "fam",
            "Zero-model baseline.",
        ),
    ]
    idx = 1
    for ds in ("classical", "jazz", "classical_jazz", "fam", "all_music"):
        voc_key = _voc_for_ds(ds)
        for cfg_key, model_prefix, lr_str, label in [
            ("light_weight", "gestalt_architecture", "0.0005", f"Determ {ds} (light_weight)"),
            ("extended", "gestalt_architecture", "0.0004", f"Determ {ds} (extended)"),
            ("light_weight", "gestalt_flow", "0.0005", f"Flow {ds} (light_weight)"),
            ("extended", "gestalt_flow", "0.0004", f"Flow {ds} (extended)"),
        ]:
            ckpt = checkpoints_dir / f"{model_prefix}_{cfg_key}_{ds}_s2000_lr{lr_str}_b16_c8.0s.pth"
            if not ckpt.exists():
                continue
            for mode in ("vocos16k", "piano", "ensemble"):
                slug = f"{idx:02d}_{model_prefix}_{cfg_key}_{ds}_{mode}"
                if mode == "vocos16k":
                    mode_label = f"Vocos16k[{voc_key}]"
                elif mode == "ensemble":
                    mode_label = "MIDI Ensemble (5-Inst)"
                else:
                    mode_label = "MIDI Piano"
                title = f"{label} -> {mode_label}"
                entries.append((slug, title, ckpt, mode, voc_key, f"{model_prefix} {cfg_key} on {ds}"))
                idx += 1

    rows = []
    for slug, title, ckpt_path, mode, voc_key, desc in entries:
        row = _evaluate_showcase_candidate(
            slug, title, ckpt_path, mode, desc, gestalt, signal_name,
            output_dir, device, scale, harmonize, vocos_fns.get(voc_key),
        )
        if row is not None:
            rows.append(row)

    md_lines = [
        "# Instrumental Vocos16k & Gestalt Flow Paradigm Benchmark",
        "",
        f"- **Input Bio Signal**: '{signal_name}' ('{seconds:.1f}s')",
        f"- **MIDI Scale**: '{scale}' (Harmonize: '{harmonize}')",
        "",
        "| Track | Mode | Mel DR (dB) | Mel Flux | Mel Entropy | "
        "Audio DR (dB) | Notes | CF / EF / PF | Listen | Plot |",
        "|:---|:---|---:|---:|---:|---:|---:|:---|:---:|:---:|",
    ]
    for r in rows:
        notes_str = str(r["notes"]) if r["notes"] > 0 else "continuous"
        md_lines.append(
            f"| **{r['title']}** | '{r['mode']}' | {r['mel_dr_db']:.1f} | {r['mel_flux']:.4f} | "
            f"{r['mel_entropy']:.2f} | {r['audio_dr_db']:.1f} | {notes_str} | "
            f"'{r['cf']:+.2f}' / '{r['ef']:+.2f}' / '{r['pf']:+.2f}' | "
            f"[WAV]({r['wav']}) | [PNG]({r['png']}) |"
        )
    (output_dir / "PLAYLIST.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (output_dir / "benchmark_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[SHOWCASE] Saved instrumental comparison playlist to {output_dir / 'PLAYLIST.md'}")


def main():
    """CLI entry point for evaluating and comparing trained checkpoints."""
    args = parse_args()
    if args.instrumental_showcase:
        run_instrumental_showcase(
            checkpoints_dir=Path(args.checkpoints_dir),
            output_dir=Path(args.output_dir),
            bio_path=args.bio_path,
            seconds=args.seconds,
            scale=args.scale,
            harmonize=not args.no_harmonize,
        )
        return
    if args.paradigm_showcase:
        run_paradigm_showcase(
            checkpoints_dir=Path(args.checkpoints_dir),
            output_dir=Path(args.output_dir),
            bio_path=args.bio_path,
            seconds=args.seconds,
            scale=args.scale,
            harmonize=not args.no_harmonize,
        )
        return
    run_top_models_evaluation(
        checkpoints_dir=Path(args.checkpoints_dir),
        output_dir=Path(args.output_dir),
        top_n=args.top,
        signal_kind=args.signal_kind,
        bio_path=args.bio_path,
        training_music=args.training_music,
        random_training_music=args.random_training_music,
        seconds=args.seconds,
        synth_mode=args.synth_mode,
        scale=args.scale,
        instrument=args.instrument,
        harmonize=not args.no_harmonize,
        model_filter=args.models,
        adaptive_rhythm=args.adaptive_rhythm,
        ensemble=parse_ensemble_spec(args.ensemble),
    )


if __name__ == "__main__":
    main()

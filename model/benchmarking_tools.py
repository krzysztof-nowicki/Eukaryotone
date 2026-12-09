"""Benchmarking, sweep orchestration, checkpoint ranking, and diagnostic evaluation tools.

Separates multi-run experiment suites, Markdown/CSV/JSON reporting, checkpoint
discovery, bio/spectral metrics, and diagnostic plotting from single-run training
('model/gestalt_train.py') and inference/synthesis ('model/gestalt_generate.py').
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gestalt import FRAME_RATE, SAMPLE_RATE, extract_gestalt
from model.gestalt_generate import follow_scores, generate_mel, synthetic_signal
from model.gestalt_train import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    end_mlflow_runs,
    resolve_gestalt_preset,
    train,
)

CHECKPOINTS_DIR = Path("model/output")
DOCS_DIR = Path("docs")
BIO_TEST_PATH = "data_prepared/bio/19 Dec 1730.npz"

DATASET_PRESETS: Dict[str, List[str]] = {
    "fam": ["data_prepared/fam"],
    "midi": ["data_prepared/midi"],
    "combined": ["data_prepared/fam", "data_prepared/midi"],
    "current": ["data_prepared/music"],
    "classical": ["data_prepared/classical"],
    "jazz": ["data_prepared/jazz"],
    "classical_jazz": ["data_prepared/classical", "data_prepared/jazz"],
    "all_music": ["data_prepared/fam", "data_prepared/midi", "data_prepared/classical", "data_prepared/jazz"],
}

AVAILABLE_MODELS = [
    "gestalt_architecture",
    "gestalt_arch",
    "gestalt_flow",
    "typical_lstm",
    "typical_rcnn",
    "typical_cnn",
    "typical_transformer",
    "blackbox",
]

TYPICAL_BASELINES = ["typical_lstm", "typical_rcnn", "typical_cnn", "typical_transformer"]
GESTALT_DATASETS = ["jazz", "classical", "fam", "combined"]
TYPICAL_DATASETS = ["jazz", "classical"]
DEFAULT_SWEEP_MODELS = ["gestalt_architecture", *TYPICAL_BASELINES]
DEFAULT_SWEEP_STEPS = [2000]
DEFAULT_SWEEP_LRS = [5e-4]
DEFAULT_SWEEP_BATCHES = [16]
DEFAULT_SWEEP_CROPS = [8.0]


@dataclass
# pylint: disable=too-many-instance-attributes
class RunSpec:
    """Complete specification for a single training + evaluation run."""

    model_name: str
    config_name: str
    dataset_name: str
    steps: int = 2000
    lr: float = 5e-4
    lr_schedule: str = "cosine"
    batch_size: int = 16
    crop_seconds: float = 8.0
    weight_decay: float = 0.01
    lambda_time: float = 0.5
    lambda_freq: float = 0.5
    loss_type: str = "mel_spectral"
    eta_min_ratio: float = 0.05
    grad_clip_norm: float = 1.0
    early_stopping_patience: Optional[int] = 200
    early_stopping_min_steps: int = 1000
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    group: str = "custom"


def compute_spectral_metrics(mel: np.ndarray) -> Dict[str, float]:
    """Compute spectral richness, dynamic range, and entropy of a mel spectrogram."""
    val = np.clip(mel, 1e-6, 1.0)
    p = val / (val.sum(axis=0, keepdims=True) + 1e-12)
    entropy_per_frame = -np.sum(p * np.log2(p + 1e-12), axis=0)
    mean_entropy = float(np.mean(entropy_per_frame))

    power = val.mean(axis=0)
    db = 10.0 * np.log10(power + 1e-6)
    dynamic_range_db = float(np.percentile(db, 95) - np.percentile(db, 5))

    return {
        "mel_mean": float(np.mean(val)),
        "mel_std": float(np.std(val)),
        "spectral_entropy": mean_entropy,
        "dynamic_range_db": dynamic_range_db,
    }


def evaluate_bio_response(
    model: torch.nn.Module, bio_gestalt: np.ndarray, device: str, upsample: int
) -> Dict[str, float]:
    """Compute bio-signal follow scores and spectral richness metrics for a model."""
    mel = generate_mel(model, bio_gestalt, device=device, upsample=upsample)
    scores = follow_scores(bio_gestalt, mel, upsample=upsample)
    spec = compute_spectral_metrics(mel)
    return {
        "bio_contour_follow": float(scores["contour_follow"]),
        "bio_energy_follow": float(scores["energy_follow"]),
        "bio_pace_follow": float(scores["pace_follow"]),
        "bio_spectral_flux": float(scores["spectral_flux"]),
        "bio_dynamic_range_db": float(spec["dynamic_range_db"]),
        "bio_spectral_entropy": float(spec["spectral_entropy"]),
    }


# pylint: disable=too-many-locals,too-many-branches,too-many-nested-blocks
def get_ranked_checkpoints(
    checkpoints_dir: Path, top_n: int = 20, model_filter: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Discover and rank trained .pth checkpoints in checkpoints_dir by validation L1 loss."""
    summary_md = checkpoints_dir / "benchmark_summary.md"
    records: List[Dict[str, Any]] = []
    seen_paths = set()

    if summary_md.exists():
        text = summary_md.read_text(encoding="utf-8")
        pattern = re.compile(
            r"\|\s*\d+\s*\|\s*\*\*([^\*]+)\*\*\s*\|\s*['']([^'']+)['']\s*\|\s*(\d+)\s*\|"
            r"\s*([\d\.]+)\s*\|\s*(\d+)\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)\s*\|"
            r"\s*(\w+)\s*\|\s*[\d\.]+s\s*\|\s*['']([^'']+)['']"
        )
        for line in text.splitlines():
            m = pattern.search(line)
            if not m:
                continue
            model, dataset, steps, lr, batch, val_l1, mean_mel, _beats, status = m.groups()
            if status != "SUCCESS":
                continue
            val_float, mean_float = float(val_l1), float(mean_mel)
            candidates = (
                list(checkpoints_dir.glob(f"{model}_{dataset}_s{steps}_lr{lr}_b{batch}_c*.pth"))
                or list(checkpoints_dir.glob(f"{model}_*_{dataset}_s{steps}_lr{lr}_b{batch}_c*.pth"))
                or list(checkpoints_dir.glob(f"{model}_{dataset}_s{steps}_lr{lr}_*.pth"))
                or list(checkpoints_dir.glob(f"{model}_*_{dataset}_s{steps}_lr{lr}_*.pth"))
                or list(checkpoints_dir.glob(f"{model}_{dataset}_*.pth"))
                or list(checkpoints_dir.glob(f"{model}_*_{dataset}_*.pth"))
            )
            for pth in candidates:
                if pth in seen_paths or (model_filter and model not in model_filter):
                    continue
                seen_paths.add(pth)
                config_name = None
                try:
                    ckpt_meta = torch.load(pth, map_location="cpu")
                    config_name = ckpt_meta.get("config_name")
                except Exception:  # pylint: disable=broad-exception-caught
                    pass
                display_model = (
                    f"{model}_{config_name}" if config_name and model == "gestalt_architecture" else model
                )
                records.append({
                    "path": pth,
                    "model": model,
                    "display_model": display_model,
                    "config_name": config_name or "",
                    "dataset": dataset,
                    "steps": int(steps),
                    "lr": float(lr),
                    "batch": int(batch),
                    "val_l1": val_float,
                    "mean_mel": mean_float,
                    "delta": mean_float - val_float,
                })
                break

    for pth in checkpoints_dir.glob("*.pth"):
        if pth in seen_paths:
            continue
        try:
            ckpt_meta = torch.load(pth, map_location="cpu")
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        if not isinstance(ckpt_meta, dict) or "model_name" not in ckpt_meta or "upsample" not in ckpt_meta:
            continue

        model_name = str(ckpt_meta["model_name"])
        config_name = str(ckpt_meta.get("config_name") or "")
        hist = ckpt_meta.get("history")
        json_file = pth.with_suffix(".json")
        if not hist and json_file.exists():
            try:
                hist = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:  # pylint: disable=broad-exception-caught
                hist = None

        val_float = float(ckpt_meta["best_val_l1"]) if "best_val_l1" in ckpt_meta else 999.0
        mean_float, steps_val = 999.0, 0
        if isinstance(hist, list) and len(hist) > 0:
            if val_float == 999.0 and "val_l1" in hist[-1]:
                val_float = float(min(h["val_l1"] for h in hist if "val_l1" in h))
            mean_float = float(hist[-1].get("mean_mel_l1", 0.16))
            steps_val = int(hist[-1].get("step", 0))

        if model_filter and model_name not in model_filter:
            continue
        seen_paths.add(pth)
        display_model = (
            f"{model_name}_{config_name}" if config_name and model_name == "gestalt_architecture" else model_name
        )
        records.append({
            "path": pth,
            "model": model_name,
            "display_model": display_model,
            "config_name": config_name,
            "dataset": "unknown",
            "steps": steps_val,
            "lr": 0.0,
            "val_l1": val_float,
            "mean_mel": mean_float,
            "delta": mean_float - val_float,
        })

    records.sort(key=lambda r: r["val_l1"])
    return records[:top_n] if top_n > 0 else records


def resolve_training_music_file(spec: str, random_pick: bool = False) -> Path:
    """Resolve a training music file path or dataset specifier into an NPZ file path."""
    p = Path(spec)
    if p.exists() and p.is_file():
        return p

    candidate_dir = Path("data_prepared") / spec
    if candidate_dir.exists() and candidate_dir.is_dir():
        files = sorted(candidate_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz files found in '{candidate_dir}'.")
        return random.choice(files) if random_pick else files[0]

    all_prepared = list(Path("data_prepared").glob(f"**/*{spec}*.npz"))
    if all_prepared:
        return random.choice(all_prepared) if random_pick else all_prepared[0]

    raise FileNotFoundError(f"Could not resolve training music path or dataset '{spec}'.")


def load_input_signal(
    signal_kind: str,
    bio_path: str,
    training_music: Optional[str],
    seconds: float,
    random_pick: bool = False,
) -> Tuple[np.ndarray, str, Optional[np.ndarray], Dict[str, Any]]:
    """Load input gestalt, signal tag, optional ground-truth mel, and metadata dict."""
    n_frames = int(seconds * FRAME_RATE)

    if training_music:
        npz_path = resolve_training_music_file(training_music, random_pick=random_pick)
        with np.load(npz_path, allow_pickle=True) as d:
            # pylint: disable=unsubscriptable-object
            if "skeleton" in d:
                gestalt = d["skeleton"][:, :n_frames].astype(np.float32)
            elif "gestalt" in d:
                gestalt = d["gestalt"][:, :n_frames].astype(np.float32)
            else:
                raise KeyError(f"NPZ '{npz_path}' has neither 'skeleton' nor 'gestalt'.")
            gt_mel = d["mel"][:, :n_frames * 10].astype(np.float32) if "mel" in d else None
            # pylint: enable=unsubscriptable-object
            info = {
                "source_file": str(npz_path),
                "author": str(d.get("author", "Unknown")),
                "music_type": str(d.get("music_type", "Unknown")),
                "original_source": str(d.get("source", "")),
            }
            return gestalt, f"train_{npz_path.parent.name}_{npz_path.stem[:30]}", gt_mel, info

    if signal_kind == "bio":
        bp = Path(bio_path)
        if not bp.exists():
            print(f"[WARN] Bio file '{bp}' not found. Falling back to synthetic 'ramp' signal.")
            return load_input_signal("ramp", bio_path, None, seconds)
        with np.load(bp, allow_pickle=True) as d:
            # pylint: disable=unsubscriptable-object
            if "gestalt" in d:
                gestalt = d["gestalt"][:, :n_frames].astype(np.float32)
            elif "skeleton" in d:
                gestalt = d["skeleton"][:, :n_frames].astype(np.float32)
            elif "signal" in d:
                gestalt = extract_gestalt(d["signal"], n_frames)
            else:
                raise KeyError(f"Bio file '{bp}' has no valid signal key.")
            # pylint: enable=unsubscriptable-object
            return gestalt, f"bio_{bp.stem}", None, {"source_file": str(bp)}

    sig = synthetic_signal(signal_kind, seconds=seconds, fs=100.0)
    return extract_gestalt(sig, n_frames), f"synthetic_{signal_kind}", None, {"kind": signal_kind}


# pylint: disable=too-many-positional-arguments
def save_diagnostic_plot(
    out_png: Path,
    gestalt: np.ndarray,
    pred_mel: np.ndarray,
    audio: Optional[np.ndarray],
    title: str,
    rank: int,
    val_l1: float,
    gt_mel: Optional[np.ndarray] = None,
    recon_l1: Optional[float] = None,
    mel_corr: Optional[float] = None,
) -> None:
    """Save a multi-panel diagnostic plot: Gestalt -> [GT Mel] -> Pred Mel -> [Diff Heatmap / Audio]."""
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    if gt_mel is not None:
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=False,
                                 gridspec_kw={"height_ratios": [1, 2, 2, 1.5]})
        t_sk = np.arange(gestalt.shape[1]) / FRAME_RATE
        axes[0].plot(t_sk, gestalt[0], label="Contour (Pitch)", color="#2a78d6", lw=1.5)
        axes[0].plot(t_sk, gestalt[1], label="Energy (Loudness)", color="#eb6834", lw=1.5)
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].set_ylabel("Gestalt [0, 1]")
        axes[0].set_title(f"Rank #{rank:02d} | {title} (Val L1: {val_l1:.4f})", fontsize=11, fontweight="bold")
        axes[0].legend(loc="upper right", frameon=False)
        axes[0].grid(True, alpha=0.3)

        t_mel = np.arange(gt_mel.shape[1]) / (FRAME_RATE * 10)
        im0 = axes[1].imshow(gt_mel, origin="lower", aspect="auto", cmap="viridis",
                             extent=[0, t_mel[-1], 0, 80], vmin=0.0, vmax=1.0)
        axes[1].set_ylabel("Mel Band (0-80)")
        axes[1].set_title("Original Ground Truth Music Mel Spectrogram", fontsize=10, fontweight="bold")
        plt.colorbar(im0, ax=axes[1], fraction=0.046, pad=0.04)

        score_text = ""
        if recon_l1 is not None and mel_corr is not None:
            score_text = f" | Recon L1 Error: {recon_l1:.4f} | Mel Correlation: {mel_corr:+.3f}"
        im1 = axes[2].imshow(pred_mel, origin="lower", aspect="auto", cmap="magma",
                             extent=[0, t_mel[-1], 0, 80], vmin=0.0, vmax=1.0)
        axes[2].set_ylabel("Mel Band (0-80)")
        axes[2].set_title(f"Model Reconstruction from Gestalt{score_text}", fontsize=10, fontweight="bold")
        plt.colorbar(im1, ax=axes[2], fraction=0.046, pad=0.04)

        diff = np.abs(pred_mel - gt_mel[:, :pred_mel.shape[1]])
        im2 = axes[3].imshow(diff, origin="lower", aspect="auto", cmap="Reds",
                             extent=[0, t_mel[-1], 0, 80], vmin=0.0, vmax=0.4)
        axes[3].set_ylabel("Mel Band")
        axes[3].set_xlabel("Time (seconds)")
        axes[3].set_title("Reconstruction Error (|Predicted - Ground Truth|)", fontsize=10, fontweight="bold")
        plt.colorbar(im2, ax=axes[3], fraction=0.046, pad=0.04, label="Error")
    else:
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=False,
                                 gridspec_kw={"height_ratios": [1, 2, 1]})
        t_sk = np.arange(gestalt.shape[1]) / FRAME_RATE
        axes[0].plot(t_sk, gestalt[0], label="Contour (Pitch/Brightness)", color="#2a78d6", lw=1.5)
        axes[0].plot(t_sk, gestalt[1], label="Energy (Loudness/RMS)", color="#eb6834", lw=1.5)
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].set_ylabel("Normalized [0, 1]")
        axes[0].set_title(f"Rank #{rank:02d} | {title} (Val L1: {val_l1:.4f})", fontsize=11, fontweight="bold")
        axes[0].legend(loc="upper right", frameon=False)
        axes[0].grid(True, alpha=0.3)

        t_mel = np.arange(pred_mel.shape[1]) / (FRAME_RATE * 10)
        im = axes[1].imshow(pred_mel, origin="lower", aspect="auto", cmap="magma",
                            extent=[0, t_mel[-1], 0, 80], vmin=0.0, vmax=1.0)
        axes[1].set_ylabel("Mel Band (0-80)")
        axes[1].set_title("Generated 80-Band Mel Spectrogram", fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Intensity")

        if audio is not None and len(audio) > 0:
            t_aud = np.arange(len(audio)) / SAMPLE_RATE
            axes[2].plot(t_aud, audio, color="#2a78d6", lw=0.6, alpha=0.85)
            axes[2].set_ylim(-1.05, 1.05)
            axes[2].set_ylabel("Amplitude")
            axes[2].set_xlabel("Time (seconds)")
            axes[2].set_title("Synthesized Audio Waveform (16 kHz)", fontsize=10, fontweight="bold")
        else:
            axes[2].text(0.5, 0.5, "Audio synthesis skipped / unavailable", ha="center", va="center")
            axes[2].set_axis_off()

    plt.tight_layout()
    try:
        fig.savefig(out_png, dpi=120)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[Warning] Could not save plot {out_png.name}: {exc}")
    plt.close(fig)


def get_available_dataset_presets() -> List[str]:
    """Return dataset presets that have prepared .npz files on disk."""
    available = []
    for name in ["fam", "midi", "combined", "classical", "jazz", "current"]:
        paths = DATASET_PRESETS.get(name, [])
        if any(Path(p).exists() and any(Path(p).glob("*.npz")) for p in paths):
            if name not in available:
                available.append(name)
    return available or ["fam"]


# pylint: disable=too-many-positional-arguments
def build_preset_spec(
    preset_name: str,
    dataset_name: str,
    steps_override: Optional[int],
    patience_override: Optional[int],
    min_steps_override: Optional[int],
    model_name: str = "gestalt_architecture",
) -> RunSpec:
    """Resolve a saved preset and dataset name into a concrete RunSpec."""
    canonical, model_kwargs, t_params = resolve_gestalt_preset(preset_name)
    is_flow = model_name == "gestalt_flow" or bool(model_kwargs.get("flow_matching", False))
    if is_flow:
        model_kwargs = {**model_kwargs, "flow_matching": True}
    steps = steps_override if steps_override is not None else int(t_params.get("steps", 2000))
    patience = patience_override if patience_override is not None else t_params.get("early_stopping_patience", 200)
    if patience is not None and patience <= 0:
        patience = None
    min_steps = (
        min_steps_override
        if min_steps_override is not None
        else int(t_params.get("early_stopping_min_steps", 1000))
    )
    return RunSpec(
        model_name=model_name,
        config_name=canonical,
        dataset_name=dataset_name,
        steps=steps,
        lr=float(t_params.get("lr", 5e-4)),
        lr_schedule=str(t_params.get("lr_schedule", "cosine")),
        batch_size=int(t_params.get("batch_size", 16)),
        crop_seconds=float(t_params.get("crop_seconds", 8.0)),
        weight_decay=float(t_params.get("weight_decay", 0.01)),
        lambda_time=float(t_params.get("lambda_time", 0.5)),
        lambda_freq=float(t_params.get("lambda_freq", 0.5)),
        loss_type=str(t_params.get("loss_type", "mel_spectral")),
        eta_min_ratio=float(t_params.get("eta_min_ratio", 0.05)),
        grad_clip_norm=float(t_params.get("grad_clip_norm", 1.0)),
        early_stopping_patience=patience,
        early_stopping_min_steps=min_steps,
        model_kwargs=model_kwargs,
        group="gestalt_flow" if is_flow else "gestalt",
    )


def build_gestalt_and_baselines_suite(
    steps: int = 2000,
    patience: Optional[int] = 200,
    min_steps: int = 1000,
    baseline_crop_seconds: float = 4.0,
) -> List[RunSpec]:
    """Build the 16-run matrix: 8 Gestalt (light_weight & extended x 4 datasets) + 8 typical (jazz & classical)."""
    specs: List[RunSpec] = []
    for preset in ("light_weight", "extended"):
        for ds in GESTALT_DATASETS:
            specs.append(build_preset_spec(preset, ds, steps, patience, min_steps))

    for ds in TYPICAL_DATASETS:
        for base_name in TYPICAL_BASELINES:
            specs.append(RunSpec(
                model_name=base_name,
                config_name="cosine_5e4",
                dataset_name=ds,
                steps=steps,
                lr=5e-4,
                lr_schedule="cosine",
                batch_size=16,
                crop_seconds=baseline_crop_seconds,
                weight_decay=0.01,
                early_stopping_patience=patience,
                early_stopping_min_steps=min_steps,
                group="typical_baseline",
            ))
    return specs


# pylint: disable=too-many-arguments,too-many-positional-arguments
def build_custom_sweep_specs(
    datasets_list: Sequence[str],
    models: Optional[Sequence[str]] = None,
    steps_list: Optional[Sequence[int]] = None,
    lr_list: Optional[Sequence[float]] = None,
    batch_sizes: Optional[Sequence[int]] = None,
    crops_list: Optional[Sequence[float]] = None,
    lr_schedule: str = "cosine",
    weight_decay: float = 0.01,
    loss_type: str = "mel_spectral",
    patience: Optional[int] = 200,
    min_steps: int = 1000,
) -> List[RunSpec]:
    """Build RunSpec grid for custom model/hyperparameter sweeps."""
    resolved_models = models if models is not None else DEFAULT_SWEEP_MODELS
    resolved_steps = steps_list if steps_list is not None else DEFAULT_SWEEP_STEPS
    resolved_lrs = lr_list if lr_list is not None else DEFAULT_SWEEP_LRS
    resolved_batches = batch_sizes if batch_sizes is not None else DEFAULT_SWEEP_BATCHES
    resolved_crops = crops_list if crops_list is not None else DEFAULT_SWEEP_CROPS

    specs: List[RunSpec] = []
    for ds, model_name, st, lr, b, c in itertools.product(
        datasets_list, resolved_models, resolved_steps, resolved_lrs, resolved_batches, resolved_crops
    ):
        specs.append(RunSpec(
            model_name=model_name,
            config_name=f"{lr_schedule}_c{c}s",
            dataset_name=ds,
            steps=st,
            lr=lr,
            lr_schedule=lr_schedule,
            batch_size=b,
            crop_seconds=c,
            weight_decay=weight_decay,
            loss_type=loss_type,
            early_stopping_patience=patience,
            early_stopping_min_steps=min_steps,
        ))
    return specs


def _valid_dataset_paths(dataset_name: str) -> List[str]:
    paths = DATASET_PRESETS[dataset_name]
    return [p for p in paths if Path(p).exists() and any(Path(p).glob("*.npz"))]


def _make_post_eval(bio_gestalt: Optional[np.ndarray], cache: Dict[str, float]):
    """Build an evaluation callback bound to a specific bio gestalt and output cache."""

    def _post_eval(model: torch.nn.Module, dev: str, upsample: int) -> Dict[str, float]:
        if bio_gestalt is None:
            return {}
        cache.update(evaluate_bio_response(model, bio_gestalt, dev, upsample))
        return cache

    return _post_eval


def write_benchmark_reports(
    results: List[Dict[str, Any]], total_time_s: float, suite_label: str, experiment_name: str
) -> None:
    """Write benchmark_summary.md in model/output/ and structured JSON/CSV/Markdown reports in docs/."""
    summary_path = CHECKPOINTS_DIR / "benchmark_summary.md"
    try:
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("# Planty Benchmark Suite Execution Summary\n\n")
            f.write(f"- **Suite**: '{suite_label}'\n")
            f.write(f"- **MLflow Experiment**: '{experiment_name}' ('{DEFAULT_TRACKING_URI}')\n")
            f.write(f"- **Completed Runs**: {len(results)}\n")
            f.write(f"- **Total Duration**: {total_time_s / 60:.1f} minutes\n\n")
            f.write("| Run | Model | Dataset | Steps | LR | Batch | Val L1 | Mean Mel | Beats? | Time (s) | Status |\n")
            f.write("|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|\n")
            for r in results:
                val_s = f"{r['val_l1']:.4f}" if r.get("val_l1") is not None else "-"
                mean_s = f"{r['mean_mel_l1']:.4f}" if r.get("mean_mel_l1") is not None else "-"
                beats_s = "YES" if r.get("beats_baseline") else "NO"
                f.write(
                    f"| {r['run']} | **{r['model']}** | '{r['dataset']}' | {r['steps']} | {r['lr']} | "
                    f"{r['batch_size']} | {val_s} | {mean_s} | {beats_s} | {r['duration_s']}s | '{r['status']}' |\n"
                )
    except OSError:
        pass

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_stem = (
        "gestalt_and_baselines_results"
        if suite_label == "gestalt_and_baselines"
        else f"{suite_label}_results"
    )
    (DOCS_DIR / f"{report_stem}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fieldnames = [
        "run", "group", "model", "config_name", "dataset", "steps", "best_step", "stopped_step",
        "early_stopped", "lr", "lr_schedule", "batch_size", "crop_s", "weight_decay", "params",
        "val_l1", "final_val_l1", "train_l1", "mean_mel_l1", "margin_vs_baseline", "beats_baseline",
        "bio_contour_follow", "bio_energy_follow", "bio_pace_follow", "bio_dynamic_range_db",
        "bio_spectral_entropy", "duration_s", "checkpoint", "status",
    ]
    with open(DOCS_DIR / f"{report_stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    ok_rows = [r for r in results if r.get("status") == "SUCCESS"]
    lines = [
        f"# Planty Training Results ('{suite_label}')",
        "",
        f"- **MLflow Experiment**: '{experiment_name}' ('{DEFAULT_TRACKING_URI}')",
        f"- **Completed Runs**: {len(ok_rows)}/{len(results)}",
        f"- **Total Duration**: {total_time_s / 60:.1f} minutes",
        "",
        "| Run | Group | Model | Config | Dataset | Params | Best Val L1 | Best Step | "
        "Stopped Step | Mean Mel | Margin | Bio CF / EF / PF | Dyn Range | Time |",
        "|:---:|:---|:---|:---|:---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in sorted(ok_rows, key=lambda x: (x["dataset"], x["val_l1"])):
        lines.append(
            f"| {r['run']} | '{r['group']}' | **{r['model']}** | '{r['config_name']}' | '{r['dataset']}' | "
            f"{r['params']:,} | **'{r['val_l1']:.4f}'** | {r['best_step']} | {r['stopped_step']} | "
            f"'{r['mean_mel_l1']:.4f}' | '+{r['margin_vs_baseline']:.4f}' | "
            f"'{r['bio_contour_follow']:+.2f}' / '{r['bio_energy_follow']:+.2f}' / "
            f"'{r['bio_pace_follow']:+.2f}' | {r['bio_dynamic_range_db']:.1f} dB | {r['duration_s']}s |"
        )
    (DOCS_DIR / f"{report_stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# pylint: disable=too-many-locals
def run_specs(
    specs: List[RunSpec],
    log_every: int = 50,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    bio_eval: bool = True,
    suite_label: str = "benchmark",
) -> List[Dict[str, Any]]:
    """Execute a list of RunSpec experiments with MLflow logging and summary reporting."""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    bio_gestalt = None
    if bio_eval and Path(BIO_TEST_PATH).exists():
        bio_gestalt, _, _, _ = load_input_signal("bio", BIO_TEST_PATH, None, seconds=30.0)

    valid_specs = []
    for spec in specs:
        if _valid_dataset_paths(spec.dataset_name):
            valid_specs.append(spec)
        else:
            print(f"[WARNING] Skipping {spec.model_name}/{spec.config_name} on '{spec.dataset_name}': no .npz files.")

    if not valid_specs:
        print("[ERROR] No valid prepared datasets found to run benchmarks on.")
        return []

    results: List[Dict[str, Any]] = []
    total_runs = len(valid_specs)
    suite_start = time.time()
    print(f"\n[SUITE] Starting '{suite_label}': {total_runs} scheduled run(s) -> MLflow '{experiment_name}'\n")

    for idx, spec in enumerate(valid_specs, 1):
        ds_paths = _valid_dataset_paths(spec.dataset_name)
        tag = (
            f"{spec.model_name}_{spec.config_name}_{spec.dataset_name}"
            f"_s{spec.steps}_lr{spec.lr}_b{spec.batch_size}_c{spec.crop_seconds}s"
        )
        ckpt_file = CHECKPOINTS_DIR / f"{tag}.pth"
        run_name = f"{spec.model_name}_{spec.config_name}_{spec.dataset_name}_s{spec.steps}"

        print("-" * 80)
        print(f"Run {idx}/{total_runs}: {spec.model_name} ({spec.config_name}) | dataset={spec.dataset_name} | "
              f"steps={spec.steps} | lr={spec.lr} ({spec.lr_schedule}) | crop={spec.crop_seconds}s | "
              f"patience={spec.early_stopping_patience}")
        print(f"Checkpoint: {ckpt_file}")
        print("-" * 80)

        bio_cache: Dict[str, float] = {}
        post_eval_fn = _make_post_eval(bio_gestalt, bio_cache)

        end_mlflow_runs()
        t0 = time.time()
        try:
            model, history = train(
                data_dir=ds_paths,
                model_name=spec.model_name,
                steps=spec.steps,
                batch_size=spec.batch_size,
                crop_seconds=spec.crop_seconds,
                lr=spec.lr,
                checkpoint=str(ckpt_file),
                log_every=log_every,
                seed=0,
                model_kwargs=spec.model_kwargs,
                weight_decay=spec.weight_decay,
                lr_schedule=spec.lr_schedule,
                lambda_time=spec.lambda_time,
                lambda_freq=spec.lambda_freq,
                experiment_name=experiment_name,
                mlflow_tags={
                    "suite": suite_label,
                    "group": spec.group,
                    "config_name": spec.config_name,
                    "dataset": spec.dataset_name,
                },
                run_name=run_name,
                save_best=True,
                extra_metrics_fn=post_eval_fn if bio_gestalt is not None else None,
                early_stopping_patience=spec.early_stopping_patience,
                early_stopping_min_steps=spec.early_stopping_min_steps,
                eta_min_ratio=spec.eta_min_ratio,
                grad_clip_norm=spec.grad_clip_norm,
                loss_type=spec.loss_type,
                config_name=spec.config_name,
                tracking_uri=DEFAULT_TRACKING_URI,
            )
            duration = round(time.time() - t0, 1)
            best_entry = min(history, key=lambda h: h["val_l1"])
            final_entry = history[-1]
            best_val = float(best_entry["val_l1"])
            mean_mel = float(best_entry["mean_mel_l1"])
            stopped_step = int(final_entry["step"])
            params_count = sum(p.numel() for p in model.parameters())

            res = {
                "run": idx,
                "tag": tag,
                "group": spec.group,
                "model": spec.model_name,
                "config_name": spec.config_name,
                "dataset": spec.dataset_name,
                "steps": spec.steps,
                "best_step": int(best_entry["step"]),
                "stopped_step": stopped_step,
                "early_stopped": stopped_step < spec.steps,
                "lr": spec.lr,
                "lr_schedule": spec.lr_schedule,
                "batch_size": spec.batch_size,
                "crop_s": spec.crop_seconds,
                "weight_decay": spec.weight_decay,
                "params": params_count,
                "train_l1": round(float(final_entry["train_l1"]), 5),
                "val_l1": round(best_val, 5),
                "final_val_l1": round(float(final_entry["val_l1"]), 5),
                "mean_mel_l1": round(mean_mel, 5),
                "margin_vs_baseline": round(mean_mel - best_val, 5),
                "beats_baseline": best_val < mean_mel,
                "bio_contour_follow": round(bio_cache.get("bio_contour_follow", float("nan")), 4),
                "bio_energy_follow": round(bio_cache.get("bio_energy_follow", float("nan")), 4),
                "bio_pace_follow": round(bio_cache.get("bio_pace_follow", float("nan")), 4),
                "bio_dynamic_range_db": round(bio_cache.get("bio_dynamic_range_db", float("nan")), 2),
                "bio_spectral_entropy": round(bio_cache.get("bio_spectral_entropy", float("nan")), 3),
                "checkpoint": str(ckpt_file),
                "duration_s": duration,
                "status": "SUCCESS",
            }
            results.append(res)
            print(f"[COMPLETED] {run_name} -> Best Val L1={best_val:.4f} @ step {best_entry['step']} "
                  f"(stopped @ {stopped_step}, Baseline={mean_mel:.4f}) in {duration:.1f}s\n")
        except Exception as exc:  # pylint: disable=broad-exception-caught
            duration = round(time.time() - t0, 1)
            print(f"[FAILED] Run {tag} failed: {exc}\n")
            results.append({
                "run": idx,
                "tag": tag,
                "group": spec.group,
                "model": spec.model_name,
                "config_name": spec.config_name,
                "dataset": spec.dataset_name,
                "steps": spec.steps,
                "lr": spec.lr,
                "batch_size": spec.batch_size,
                "crop_s": spec.crop_seconds,
                "status": f"FAILED: {exc}",
                "duration_s": duration,
            })
        finally:
            end_mlflow_runs()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        write_benchmark_reports(results, time.time() - suite_start, suite_label, experiment_name)

    return results

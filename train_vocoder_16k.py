"""Train the native 16 kHz / 100 fps Vocos16k iSTFT vocoder on converted music audio.

    python train_vocoder_16k.py --steps 3000
    python train_vocoder_16k.py --steps 100 --max-files 10   # quick smoke test

Uses Multi-Resolution STFT loss, 16 kHz mel-consistency loss, and an optional
multi-resolution 2D STFT discriminator (hinge GAN + feature matching).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from converters.midi_converter import convert_midi
from data_classes.musicsignal import MusicSignal
from gestalt.audio import HOP_LENGTH, SAMPLE_RATE, resample_audio
from gestalt.vocoder_16k import (
    DEFAULT_VOCOS16K_CHECKPOINT,
    DifferentiableMel16k,
    MultiResSTFTDiscriminator,
    MultiResolutionSTFTLoss,
    Vocos16k,
)
from model.gestalt_dataset import split_files
from model.gestalt_train import DEFAULT_TRACKING_URI, end_mlflow_runs, seed_everything, start_mlflow_run

DEFAULT_EXPERIMENT = "Planty Vocos16k Vocoder Training"
DEFAULT_SOUNDFONT = "soundfonts/GeneralUser-GS.sf2"
AUDIO_EXTENSIONS = ("*.npz", "*.mid", "*.midi")


class WaveformCropDataset(Dataset):
    """Random 16 kHz mono waveform crops loaded from MusicSignal NPZ or MIDI files."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        files: Sequence[Path],
        crop_frames: int = 128,
        samples_per_file: int = 16,
        max_seconds_per_file: float = 45.0,
        deterministic: bool = False,
        seed: int = 0,
        soundfont: Optional[str] = DEFAULT_SOUNDFONT,
    ) -> None:
        super().__init__()
        self.crop_frames = crop_frames
        self.crop_samples = crop_frames * HOP_LENGTH
        self.samples_per_file = samples_per_file
        self.deterministic = deterministic
        self.seed = seed
        self.clips: List[np.ndarray] = []

        sf_path = soundfont if (soundfont and Path(soundfont).exists()) else None
        for path in files:
            sig = self._load_signal(path, max_seconds_per_file, sf_path)
            if sig is None:
                continue
            max_raw = int(max_seconds_per_file * sig.fs)
            mono = sig.to_mono()[:max_raw]
            wav = mono if sig.fs == SAMPLE_RATE else resample_audio(mono, sig.fs, SAMPLE_RATE)
            peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
            if peak <= 1e-5:
                continue
            wav = (wav / peak * 0.9).astype(np.float32)
            if len(wav) >= self.crop_samples:
                self.clips.append(np.ascontiguousarray(wav, dtype=np.float32))

        if not self.clips:
            raise RuntimeError(f"No clips had at least {self.crop_samples} samples at {SAMPLE_RATE} Hz.")

    @staticmethod
    def _load_signal(path: Path, max_seconds: float, soundfont: Optional[str]) -> Optional[MusicSignal]:
        if path.suffix.lower() in {".mid", ".midi"}:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning, module="pretty_midi")
                    return convert_midi(
                        str(path),
                        fs=SAMPLE_RATE,
                        soundfont=soundfont,
                        max_seconds=max_seconds,
                        time_budget=5.0,
                    )
            except Exception as err:  # pylint: disable=broad-exception-caught
                print(f"[SKIP MIDI] {path.name}: {err}")
                return None
        return MusicSignal.load(str(path))

    def __len__(self) -> int:
        return len(self.clips) * self.samples_per_file

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav = self.clips[idx // self.samples_per_file]
        max_start = len(wav) - self.crop_samples
        if self.deterministic:
            start = int(np.random.default_rng(self.seed + idx).integers(0, max_start + 1))
        else:
            start = random.randint(0, max_start)
        return torch.from_numpy(np.ascontiguousarray(wav[start:start + self.crop_samples]))


def _feature_matching_loss(
    real_fmaps: List[List[torch.Tensor]],
    fake_fmaps: List[List[torch.Tensor]],
) -> torch.Tensor:
    loss = real_fmaps[0][0].new_tensor(0.0)
    count = 0
    for r_list, f_list in zip(real_fmaps, fake_fmaps):
        for r_feat, f_feat in zip(r_list, f_list):
            loss = loss + F.l1_loss(f_feat, r_feat.detach())
            count += 1
    return loss / max(count, 1)


@torch.no_grad()
# pylint: disable=too-many-positional-arguments
def evaluate_vocoder(
    model: Vocos16k,
    mel_fn: DifferentiableMel16k,
    mr_stft: MultiResolutionSTFTLoss,
    loader: DataLoader,
    crop_frames: int,
    device: str,
) -> Dict[str, float]:
    """Evaluate validation multi-resolution STFT and mel reconstruction L1."""
    model.eval()
    stft_sum, mel_sum, batches = 0.0, 0.0, 0
    for wav in loader:
        wav = wav.to(device)
        mel = mel_fn(wav, trim_frames=crop_frames)
        pred_wav = model(mel)
        pred_mel = mel_fn(pred_wav, trim_frames=crop_frames)
        stft_sum += mr_stft(pred_wav, wav).item()
        mel_sum += F.l1_loss(pred_mel, mel).item()
        batches += 1
    model.train()
    return {
        "val_stft": stft_sum / max(batches, 1),
        "val_mel_l1": mel_sum / max(batches, 1),
    }


def _collect_audio_files(audio_dirs: Sequence[str], max_files: int, seed: int) -> List[Path]:
    """Collect a balanced, deterministically shuffled set of NPZ/MIDI paths across directories."""
    rng = random.Random(seed)
    per_dir: List[List[Path]] = []
    for d in audio_dirs:
        root = Path(d)
        found = sorted({p for ext in AUDIO_EXTENSIONS for p in root.rglob(ext)})
        rng.shuffle(found)
        per_dir.append(found)

    # Interleave directories round-robin so mixed campaigns stay balanced up to max_files
    balanced: List[Path] = []
    for row in itertools.zip_longest(*per_dir):
        for item in row:
            if item is not None:
                balanced.append(item)
                if len(balanced) >= max_files:
                    return balanced
    return balanced


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
def train_vocoder(
    audio_dir: Union[str, Sequence[str]] = "music_data_converted/FAM",
    steps: int = 3000,
    batch_size: int = 16,
    crop_frames: int = 128,
    max_files: int = 120,
    max_seconds_per_file: float = 45.0,
    lr: float = 4e-4,
    adv_weight: float = 0.1,
    adv_start_step: int = 400,
    channels: int = 256,
    num_layers: int = 6,
    log_every: int = 100,
    seed: int = 0,
    device: Optional[str] = None,
    checkpoint: str = str(DEFAULT_VOCOS16K_CHECKPOINT),
    experiment_name: str = DEFAULT_EXPERIMENT,
    enable_mlflow: bool = True,
    audio_dirs: Optional[Sequence[str]] = None,
    soundfont: Optional[str] = DEFAULT_SOUNDFONT,
    run_name: Optional[str] = None,
) -> Tuple[Vocos16k, List[Dict[str, float]]]:
    """Train Vocos16k with MR-STFT + Mel consistency + optional STFT discriminator."""
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if audio_dirs is not None:
        resolved_dirs = list(audio_dirs)
    elif isinstance(audio_dir, (list, tuple)):
        resolved_dirs = list(audio_dir)
    else:
        resolved_dirs = [audio_dir]

    files = _collect_audio_files(resolved_dirs, max_files=max_files, seed=seed)
    if not files:
        raise RuntimeError(f"No .npz/.mid audio files found in {resolved_dirs}.")

    train_files, val_files = split_files(files, val_fraction=0.1, seed=seed)
    print(f"[Vocos16k] Loading {len(train_files)} train / {len(val_files)} val audio clips from {resolved_dirs}...")
    train_set = WaveformCropDataset(
        train_files,
        crop_frames=crop_frames,
        samples_per_file=16,
        max_seconds_per_file=max_seconds_per_file,
        seed=seed,
        soundfont=soundfont,
    )
    val_set = WaveformCropDataset(
        val_files or train_files,
        crop_frames=crop_frames,
        samples_per_file=8,
        max_seconds_per_file=max_seconds_per_file,
        deterministic=True,
        seed=seed,
        soundfont=soundfont,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=len(train_set) > batch_size)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    model_kwargs = {"channels": channels, "num_layers": num_layers}
    model = Vocos16k(**model_kwargs).to(device)
    disc = MultiResSTFTDiscriminator().to(device)
    mel_fn = DifferentiableMel16k().to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr * 0.5, weight_decay=0.01, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, steps), eta_min=lr * 0.05)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, steps), eta_min=lr * 0.025)

    active_run = None
    if enable_mlflow:
        run_slug = run_name or f"{Path(checkpoint).stem}_ch{channels}_l{num_layers}_s{steps}"
        active_run = start_mlflow_run(experiment_name, run_slug, DEFAULT_TRACKING_URI)
        if active_run is not None:
            try:
                mlflow.log_params({
                    "audio_dirs": ",".join(resolved_dirs),
                    "num_files": len(files),
                    "train_clips": len(train_set.clips),
                    "val_clips": len(val_set.clips),
                    "channels": channels,
                    "num_layers": num_layers,
                    "steps": steps,
                    "batch_size": batch_size,
                    "crop_frames": crop_frames,
                    "lr": lr,
                    "adv_weight": adv_weight,
                    "parameters": sum(p.numel() for p in model.parameters()),
                })
            except Exception as err:  # pylint: disable=broad-exception-caught
                print(f"[MLflow Warning] {err}")

    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_step = 0
    best_state = None
    batches = itertools.cycle(train_loader)
    t0 = time.time()
    running_g = 0.0

    try:
        for step in range(1, steps + 1):
            wav = next(batches).to(device)
            mel = mel_fn(wav, trim_frames=crop_frames)
            pred_wav = model(mel)

            # 1. Discriminator update once adversarial warmup finishes
            if adv_weight > 0 and step >= adv_start_step:
                real_logits, _ = disc(wav)
                fake_logits, _ = disc(pred_wav.detach())
                loss_d = sum(
                    torch.mean(F.relu(1.0 - rl)) + torch.mean(F.relu(1.0 + fl))
                    for rl, fl in zip(real_logits, fake_logits)
                ) / len(real_logits)
                opt_d.zero_grad()
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()
                sched_d.step()

            # 2. Generator update: MR-STFT + Mel L1 + optional GAN/FM
            pred_mel = mel_fn(pred_wav, trim_frames=crop_frames)
            loss_stft = mr_stft(pred_wav, wav)
            loss_mel = F.l1_loss(pred_mel, mel)
            loss_g = loss_stft + 10.0 * loss_mel

            if adv_weight > 0 and step >= adv_start_step:
                _, real_fmaps = disc(wav)
                fake_logits, fake_fmaps = disc(pred_wav)
                loss_adv = sum(torch.mean(-fl) for fl in fake_logits) / len(fake_logits)
                loss_fm = _feature_matching_loss(real_fmaps, fake_fmaps)
                loss_g = loss_g + adv_weight * (loss_adv + 2.0 * loss_fm)

            opt_g.zero_grad()
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_g.step()
            sched_g.step()
            running_g += loss_g.item()

            if step % log_every == 0 or step == steps:
                done = log_every if step % log_every == 0 else step % log_every
                val_metrics = evaluate_vocoder(model, mel_fn, mr_stft, val_loader, crop_frames, device)
                score = val_metrics["val_stft"] + 10.0 * val_metrics["val_mel_l1"]
                if score < best_val:
                    best_val = score
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                entry = {
                    "step": step,
                    "train_loss": running_g / done,
                    "val_stft": val_metrics["val_stft"],
                    "val_mel_l1": val_metrics["val_mel_l1"],
                    "val_score": score,
                }
                history.append(entry)
                print(
                    f"[Vocos16k] step {step:5d}  train={entry['train_loss']:.4f}  "
                    f"val_stft={entry['val_stft']:.4f}  val_mel_l1={entry['val_mel_l1']:.4f}  "
                    f"({time.time() - t0:.0f}s)"
                )
                if active_run is not None:
                    try:
                        mlflow.log_metrics({
                            "train_loss": entry["train_loss"],
                            "val_stft": entry["val_stft"],
                            "val_mel_l1": entry["val_mel_l1"],
                            "best_val_score": best_val,
                        }, step=step)
                    except Exception:  # pylint: disable=broad-exception-caught
                        pass
                running_g = 0.0

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        ckpt_path = Path(checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": best_state or model.state_dict(),
            "model_name": "vocos16k",
            "model_kwargs": model_kwargs,
            "audio_dirs": resolved_dirs,
            "best_val_score": best_val,
            "best_step": best_step,
            "history": history,
        }, ckpt_path)
        ckpt_path.with_suffix(".json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[Vocos16k] saved {ckpt_path} (best_step={best_step}, best_score={best_val:.4f})")
        if active_run is not None:
            try:
                mlflow.log_metrics({"final_best_val_score": best_val, "best_step": float(best_step)})
                mlflow.log_artifact(str(ckpt_path))
            except Exception:  # pylint: disable=broad-exception-caught
                pass
    finally:
        end_mlflow_runs()

    return model, history


def main() -> None:
    """CLI entry point for training the Vocos16k vocoder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", default="music_data_converted/FAM")
    parser.add_argument("--audio-dirs", nargs="+", default=None, help="One or more directories of NPZ/MIDI files.")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-frames", type=int, default=128)
    parser.add_argument("--max-files", type=int, default=120)
    parser.add_argument("--max-seconds", type=float, default=45.0)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--adv-weight", type=float, default=0.1)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--soundfont", default=DEFAULT_SOUNDFONT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--checkpoint", default=str(DEFAULT_VOCOS16K_CHECKPOINT))
    args = parser.parse_args()

    train_vocoder(
        audio_dirs=args.audio_dirs or [args.audio_dir],
        steps=args.steps,
        batch_size=args.batch_size,
        crop_frames=args.crop_frames,
        max_files=args.max_files,
        max_seconds_per_file=args.max_seconds,
        lr=args.lr,
        adv_weight=args.adv_weight,
        channels=args.channels,
        num_layers=args.num_layers,
        log_every=args.log_every,
        seed=args.seed,
        soundfont=args.soundfont,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()

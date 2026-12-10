"""Training script for gestalt -> mel models with MLflow tracking and early stopping.

    python -m model.gestalt_train --preset light_weight --data data_prepared/jazz
    python -m model.gestalt_train --preset extended --data data_prepared/jazz data_prepared/classical
    python -m model.gestalt_train --model typical_cnn --data data_prepared/jazz --crop-seconds 4.0

Reports, besides the loss, the "mean-mel" baseline: always predicting the
average training spectrogram frame. If the model doesn't clearly beat it, it
has not learned to use the gestalt at all.
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import DEFAULT_CHECKPOINT
from model.architectures import NON_ARCH_MODEL_KWARGS, GestaltArchitecture, build_model
from model.gestalt_dataset import GestaltMelodyDataset, list_prepared_files, split_files
from model.baseline.gestalt_model import check_output_format
from model.losses import MelPatchGANDiscriminator, MelSpectralLoss, mel_feature_matching_loss

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME = "Planty Music Gestalt-to-Mel Training"
GESTALT_CONFIGS_PATH = Path(__file__).resolve().parents[1] / "docs" / "gestalt_configs.json"

_FALLBACK_PRESETS: Dict[str, Dict[str, Any]] = {
    "light_weight": {
        "aliases": ["default"],
        "model_kwargs": {
            "channels": 128,
            "num_blocks": 2,
            "num_heads": 4,
            "conv_kernel": 15,
            "dropout": 0.1,
            "chunk_size": 16,
        },
        "training_params": {
            "lr": 5e-4,
            "lr_schedule": "cosine",
            "eta_min_ratio": 0.05,
            "weight_decay": 0.01,
            "batch_size": 16,
            "crop_seconds": 8.0,
            "grad_clip_norm": 1.0,
            "loss_type": "mel_spectral",
            "lambda_time": 0.5,
            "lambda_freq": 0.5,
            "steps": 2000,
            "early_stopping_patience": 200,
            "early_stopping_min_steps": 1000,
            "save_best": True,
        },
    },
    "extended": {
        "model_kwargs": {
            "channels": 192,
            "num_blocks": 3,
            "num_heads": 4,
            "conv_kernel": 15,
            "dropout": 0.1,
            "chunk_size": 16,
        },
        "training_params": {
            "lr": 4e-4,
            "lr_schedule": "cosine",
            "eta_min_ratio": 0.05,
            "weight_decay": 0.02,
            "batch_size": 16,
            "crop_seconds": 8.0,
            "grad_clip_norm": 1.0,
            "loss_type": "mel_spectral",
            "lambda_time": 0.5,
            "lambda_freq": 0.5,
            "steps": 2000,
            "early_stopping_patience": 200,
            "early_stopping_min_steps": 1000,
            "save_best": True,
        },
    },
}

def load_gestalt_configs(configs_path: Path = GESTALT_CONFIGS_PATH) -> Dict[str, Dict[str, Any]]:
    """Load saved GestaltArchitecture configs from docs/gestalt_configs.json with fallback."""
    if configs_path.exists():
        try:
            payload = json.loads(configs_path.read_text(encoding="utf-8"))
            configs = payload.get("configs", {})
            if configs:
                return configs
        except Exception as err:  # pylint: disable=broad-exception-caught
            print(f"[Config Warning] Could not parse {configs_path}: {err}. Using built-in presets.")
    return _FALLBACK_PRESETS


def resolve_gestalt_preset(
    preset_name: str, configs_path: Path = GESTALT_CONFIGS_PATH
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Resolve a preset name or alias (e.g. 'light_weight', 'default', 'extended') to kwargs."""
    configs = load_gestalt_configs(configs_path)
    target = preset_name.lower()
    matched_key = None
    matched_cfg = None
    for key, cfg in configs.items():
        aliases = [a.lower() for a in cfg.get("aliases", [])]
        if target == key.lower() or target in aliases:
            matched_key = key
            matched_cfg = cfg
            break
    if matched_cfg is None:
        available = sorted(configs.keys())
        raise ValueError(f"Unknown Gestalt preset '{preset_name}'. Available presets: {available}")

    raw_model_kwargs = dict(matched_cfg.get("model_kwargs", {}))
    model_kwargs = {k: v for k, v in raw_model_kwargs.items() if k not in NON_ARCH_MODEL_KWARGS}
    training_params = dict(matched_cfg.get("training_params", {}))
    return matched_key, model_kwargs, training_params


def build_loss(loss_type: str = "mel_spectral", lambda_time: float = 0.5, lambda_freq: float = 0.5) -> torch.nn.Module:
    """Build the training loss function."""
    key = loss_type.lower()
    if key == "mel_spectral":
        return MelSpectralLoss(lambda_time=lambda_time, lambda_freq=lambda_freq)
    if key == "l1":
        return torch.nn.L1Loss()
    if key == "smooth_l1":
        return torch.nn.SmoothL1Loss(beta=0.05)
    if key == "mse":
        return torch.nn.MSELoss()
    raise ValueError(f"Unknown loss_type '{loss_type}'. Choose from: mel_spectral, l1, smooth_l1, mse")


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: str,
             mean_frame: Optional[torch.Tensor] = None) -> Tuple[float, Optional[float]]:
    """Compute validation L1 loss (and optional mean-mel baseline L1)."""
    model.eval()
    total, total_mean, n = 0.0, 0.0, 0
    for gestalt, mel in loader:
        gestalt, mel = gestalt.to(device), mel.to(device)
        pred = model(gestalt)
        check_output_format(pred, gestalt)
        total += F.l1_loss(pred, mel, reduction="sum").item()
        if mean_frame is not None:
            total_mean += F.l1_loss(mean_frame.expand_as(mel), mel, reduction="sum").item()
        n += mel.numel()
    model.train()
    return total / n, (total_mean / n if mean_frame is not None else None)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch PRNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def start_mlflow_run(experiment_name: str, run_name: str, tracking_uri: Optional[str]):
    """Safely initialize an MLflow run without failing training on DB errors."""
    try:
        while mlflow.active_run():
            mlflow.end_run()
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        return mlflow.start_run(run_name=run_name)
    except Exception as mlf_err:  # pylint: disable=broad-exception-caught
        print(f"[MLflow Warning] Could not start MLflow run: {mlf_err}. Proceeding with training...")
        return None


def end_mlflow_runs() -> None:
    """Ensure no active MLflow runs remain open."""
    try:
        while mlflow.active_run():
            mlflow.end_run()
    except Exception:  # pylint: disable=broad-exception-caught
        pass


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements,too-many-nested-blocks
def train(data_dir="data_prepared/music", model_name="blackbox", steps=2000, batch_size=16, crop_seconds=8.0,
          lr=5e-4, device=None, checkpoint=DEFAULT_CHECKPOINT, log_every=50, seed=0,
          model_kwargs=None, weight_decay=0.01, lr_schedule="cosine",
          lambda_time=0.5, lambda_freq=0.5, experiment_name=DEFAULT_EXPERIMENT_NAME,
          mlflow_tags=None, run_name=None, save_best=True, extra_metrics_fn: Optional[Callable] = None,
          early_stopping_patience: Optional[int] = None, early_stopping_min_steps: int = 0,
          early_stopping_min_delta: float = 0.0, eta_min_ratio: float = 0.05,
          grad_clip_norm: float = 1.0, loss_type: str = "mel_spectral",
          config_name: Optional[str] = None, tracking_uri: Optional[str] = DEFAULT_TRACKING_URI,
          enable_mlflow: bool = True, adv_weight: float = 0.0, adv_start_step: int = 200):
    """Train a gestalt -> mel model with optional cosine LR, early stopping, and MLflow logging."""
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {k: v for k, v in (model_kwargs or {}).items() if k not in NON_ARCH_MODEL_KWARGS}

    crop_frames = int(crop_seconds * 10)
    train_files, val_files = split_files(list_prepared_files(data_dir), val_fraction=0.1, seed=seed)

    train_set = GestaltMelodyDataset(train_files, crop_frames, samples_per_file=8, seed=seed)
    val_set = GestaltMelodyDataset(
        val_files or train_files, crop_frames, samples_per_file=8, deterministic=True, seed=seed
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=len(train_set) > batch_size)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    print(f"device={device}  train songs={len(train_set.files)}  val songs={len(val_set.files)}  "
          f"crop={crop_seconds}s ({crop_frames} gestalt / {crop_frames * train_set.ratio} mel frames)")

    mean_frame = torch.stack([m.mean(dim=1) for _, m in (train_set[i] for i in range(len(train_set)))]).mean(0)
    mean_frame = mean_frame.view(1, -1, 1).to(device)

    model = build_model(model_name, upsample=train_set.ratio, **model_kwargs).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"model={model_name}  config={config_name or 'default'}  parameters={param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * eta_min_ratio)
        if lr_schedule == "cosine"
        else None
    )

    loss_func = build_loss(loss_type=loss_type, lambda_time=lambda_time, lambda_freq=lambda_freq)
    is_flow = isinstance(model, GestaltArchitecture) and model.flow_matching
    disc = MelPatchGANDiscriminator().to(device) if (adv_weight > 0 and not is_flow) else None
    opt_d = (
        torch.optim.AdamW(disc.parameters(), lr=lr * 0.5, weight_decay=weight_decay, betas=(0.5, 0.99))
        if disc is not None
        else None
    )
    run_name = run_name or f"{model_name}_{config_name or 'default'}_s{steps}_b{batch_size}_c{crop_seconds}_lr{lr}"
    active_mlflow_run = start_mlflow_run(experiment_name, run_name, tracking_uri) if enable_mlflow else None

    history = []
    best_val = float("inf")
    best_step = 0
    last_improve_step = 0
    best_state = None
    early_stopped = False
    stopped_step = steps

    try:
        if active_mlflow_run is not None:
            try:
                if mlflow_tags:
                    mlflow.set_tags(mlflow_tags)
                params_payload: Dict[str, Any] = {
                    "model_name": model_name,
                    "config_name": config_name or "default",
                    "steps": steps,
                    "batch_size": batch_size,
                    "crop_seconds": crop_seconds,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "lr_schedule": lr_schedule,
                    "eta_min_ratio": eta_min_ratio,
                    "grad_clip_norm": grad_clip_norm,
                    "loss_type": "flow_matching" if is_flow else loss_type,
                    "adv_weight": adv_weight,
                    "lambda_time": lambda_time,
                    "lambda_freq": lambda_freq,
                    "early_stopping_patience": (
                        early_stopping_patience if early_stopping_patience is not None else "none"
                    ),
                    "early_stopping_min_steps": early_stopping_min_steps,
                    "save_best": save_best,
                    "device": device,
                    "data_dir": data_dir if isinstance(data_dir, str) else ", ".join(data_dir),
                    "parameters": param_count,
                }
                for mk, mv in model_kwargs.items():
                    params_payload[f"arch_{mk}"] = mv
                mlflow.log_params(params_payload)
            except Exception as param_err:  # pylint: disable=broad-exception-caught
                print(f"[MLflow Warning] Could not log params: {param_err}")

        batches = itertools.cycle(train_loader)
        start = time.time()
        running = 0.0
        for step in range(1, steps + 1):
            gestalt, mel = next(batches)
            gestalt, mel = gestalt.to(device), mel.to(device)
            if is_flow:
                loss = model.compute_flow_loss(gestalt, mel)
            else:
                pred = model(gestalt)
                if disc is not None and opt_d is not None and step >= adv_start_step:
                    real_logits, _ = disc(mel)
                    fake_logits, _ = disc(pred.detach())
                    loss_d = 0.5 * (
                        torch.mean(F.relu(1.0 - real_logits)) + torch.mean(F.relu(1.0 + fake_logits))
                    )
                    opt_d.zero_grad()
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), grad_clip_norm)
                    opt_d.step()

                loss = loss_func(pred, mel)
                if disc is not None and step >= adv_start_step:
                    _, real_feats = disc(mel)
                    fake_logits, fake_feats = disc(pred)
                    loss_adv = torch.mean(-fake_logits)
                    loss_fm = mel_feature_matching_loss(real_feats, fake_feats)
                    loss = loss + adv_weight * (loss_adv + 2.0 * loss_fm)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running += loss.item()

            if step % log_every == 0 or step == steps:
                val, val_mean = evaluate(model, val_loader, device, mean_frame)
                done = log_every if step % log_every == 0 else step % log_every
                train_avg = running / done
                if val < (best_val - early_stopping_min_delta):
                    best_val = val
                    best_step = step
                    last_improve_step = step
                    if save_best:
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                history.append({
                    "step": step,
                    "train_l1": train_avg,
                    "val_l1": val,
                    "mean_mel_l1": val_mean,
                    "lr": optimizer.param_groups[0]["lr"],
                })
                print(f"step {step:5d}  train loss {train_avg:.4f}  val L1 {val:.4f}  "
                      f"(mean-mel {val_mean:.4f} | best {best_val:.4f} @ {best_step})  {time.time() - start:.0f}s")

                if active_mlflow_run is not None:
                    try:
                        mlflow.log_metrics({
                            "train_loss": train_avg,
                            "val_loss": val,
                            "best_val_loss": best_val,
                            "mean_mel_loss": val_mean,
                            "current_lr": optimizer.param_groups[0]["lr"],
                        }, step=step)
                    except Exception as metric_err:  # pylint: disable=broad-exception-caught
                        print(f"MLflow could not log metrics: {metric_err}")
                running = 0.0

                if (
                    early_stopping_patience is not None
                    and step >= early_stopping_min_steps
                    and 0 < early_stopping_patience <= (step - max(last_improve_step, early_stopping_min_steps))
                ):
                    early_stopped = True
                    stopped_step = step
                    print(
                        f"[EarlyStopping] Stopping at step {step} "
                        f"(no improvement for {step - last_improve_step} steps; "
                        f"best={best_val:.4f} @ step {best_step})."
                    )
                    break

        duration_s = round(time.time() - start, 1)
        state_to_save = best_state if (save_best and best_state is not None) else model.state_dict()
        if save_best and best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        try:
            ckpt_path = Path(checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": state_to_save,
                "model_name": model_name,
                "config_name": config_name or "default",
                "upsample": train_set.ratio,
                "model_kwargs": model_kwargs,
                "best_val_l1": best_val,
                "best_step": best_step,
                "early_stopped": early_stopped,
                "stopped_step": stopped_step,
                "history": history,
                "crop_seconds": crop_seconds,
            }, ckpt_path)
            ckpt_path.with_suffix(".json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"saved {ckpt_path}")

            if active_mlflow_run is not None:
                try:
                    last_entry = history[-1]
                    metrics_to_log: Dict[str, float] = {
                        "final_best_val_loss": float(best_val),
                        "best_step": float(best_step),
                        "final_val_loss": float(last_entry["val_l1"]),
                        "final_train_loss": float(last_entry["train_l1"]),
                        "final_mean_mel_loss": float(last_entry["mean_mel_l1"]),
                        "margin_vs_baseline": float(last_entry["mean_mel_l1"] - best_val),
                        "early_stopped": 1.0 if early_stopped else 0.0,
                        "stopped_step": float(stopped_step),
                        "duration_s": float(duration_s),
                    }
                    if extra_metrics_fn is not None:
                        extra = extra_metrics_fn(model, device, train_set.ratio)
                        if extra:
                            metrics_to_log.update(extra)
                    mlflow.log_metrics(metrics_to_log)
                    mlflow.log_artifact(str(ckpt_path))
                except Exception as art_err:  # pylint: disable=broad-exception-caught
                    print(f"[MLflow Warning] Could not log artifact to MLflow: {art_err}")
        except Exception as save_err:  # pylint: disable=broad-exception-caught
            print(f"[Warning] Could not save checkpoint to {checkpoint}: {save_err}")
    finally:
        end_mlflow_runs()

    return model, history


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for Gestalt training."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=["data_prepared/music"], help="One or more prepared folders")
    parser.add_argument("--model", default="gestalt_architecture", help="Model name registered in build_model")
    parser.add_argument("--preset", "--config", dest="preset", default=None,
                        help="Optional Gestalt preset from docs/gestalt_configs.json (light_weight, extended)")
    parser.add_argument("--steps", type=int, default=None, help="Max training steps (default: 2000 or preset)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 16 or preset)")
    parser.add_argument(
        "--crop-seconds", type=float, default=None, help="Crop duration in seconds (default: 8.0 or preset)"
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 5e-4 or preset)")
    parser.add_argument(
        "--lr-schedule", choices=["constant", "cosine"], default=None, help="LR schedule (default: cosine)"
    )
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay (default: 0.01 or preset)")
    parser.add_argument("--loss-type", choices=["mel_spectral", "l1", "smooth_l1", "mse"], default=None)
    parser.add_argument("--flow", action="store_true",
                        help="Enable rectified flow matching head on GestaltArchitecture")
    parser.add_argument("--adv-weight", type=float, default=0.0,
                        help="MelPatchGAN adversarial loss weight (>0 enables GAN training)")
    parser.add_argument("--adv-start-step", type=int, default=200,
                        help="Warmup steps before enabling MelPatchGAN adversarial loss")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Stop if val_loss does not improve for N steps (default: preset or disabled; 0 to disable)",
    )
    parser.add_argument("--early-stopping-min-steps", type=int, default=None,
                        help="Minimum step before early stopping can trigger (default: 1000 or preset)")
    parser.add_argument("--log-every", type=int, default=50, help="Evaluation and MLflow logging frequency")
    parser.add_argument(
        "--no-save-best", action="store_true", help="Save final step weights instead of best val weights"
    )
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME, help="MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="Optional MLflow run name")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Output checkpoint path")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point for training Gestalt models."""
    args = parse_args()
    model_kwargs: Dict[str, Any] = {}
    t_params: Dict[str, Any] = {}
    config_name = "default"
    if args.preset:
        config_name, model_kwargs, t_params = resolve_gestalt_preset(args.preset)
    if args.flow:
        model_kwargs["flow_matching"] = True

    steps = args.steps if args.steps is not None else int(t_params.get("steps", 2000))
    batch_size = args.batch_size if args.batch_size is not None else int(t_params.get("batch_size", 16))
    crop_seconds = args.crop_seconds if args.crop_seconds is not None else float(t_params.get("crop_seconds", 8.0))
    lr = args.lr if args.lr is not None else float(t_params.get("lr", 5e-4))
    lr_schedule = args.lr_schedule if args.lr_schedule is not None else str(t_params.get("lr_schedule", "cosine"))
    weight_decay = args.weight_decay if args.weight_decay is not None else float(t_params.get("weight_decay", 0.01))
    loss_type = args.loss_type if args.loss_type is not None else str(t_params.get("loss_type", "mel_spectral"))
    patience = (
        args.early_stopping_patience
        if args.early_stopping_patience is not None
        else t_params.get("early_stopping_patience")
    )
    if patience is not None and patience <= 0:
        patience = None
    min_steps = (
        args.early_stopping_min_steps
        if args.early_stopping_min_steps is not None
        else int(t_params.get("early_stopping_min_steps", 1000))
    )

    train(
        data_dir=args.data,
        model_name=args.model,
        steps=steps,
        batch_size=batch_size,
        crop_seconds=crop_seconds,
        lr=lr,
        checkpoint=args.checkpoint,
        log_every=args.log_every,
        seed=args.seed,
        model_kwargs=model_kwargs,
        weight_decay=weight_decay,
        lr_schedule=lr_schedule,
        lambda_time=float(t_params.get("lambda_time", 0.5)),
        lambda_freq=float(t_params.get("lambda_freq", 0.5)),
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        save_best=not args.no_save_best,
        early_stopping_patience=patience,
        early_stopping_min_steps=min_steps,
        eta_min_ratio=float(t_params.get("eta_min_ratio", 0.05)),
        grad_clip_norm=float(t_params.get("grad_clip_norm", 1.0)),
        loss_type=loss_type,
        config_name=config_name,
        adv_weight=args.adv_weight,
        adv_start_step=args.adv_start_step,
    )


if __name__ == "__main__":
    main()

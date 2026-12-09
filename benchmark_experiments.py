"""Benchmark and training runner for GestaltArchitecture and baseline models.

Imports suite builders and training orchestration from model.gestalt_train and
runs preset or custom training configurations with MLflow tracking, early
stopping, bio-signal follow evaluation, and markdown/CSV/JSON reporting in 'docs/'.

Usage:
    # 1. Run the refactored 16-run suite (8 Gestalt light_weight/extended + 8 typical baselines):
    python benchmark_experiments.py --suite gestalt_and_baselines

    # 2. Quick sanity check (60 steps):
    python benchmark_experiments.py --quick

    # 3. Custom sweep with Gestalt presets or registered models:
    python benchmark_experiments.py --presets light_weight extended --datasets fam combined --steps 2000

    # 4. List all available models, presets, and dataset configurations:
    python benchmark_experiments.py --list
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from model.benchmarking_tools import (
    AVAILABLE_MODELS,
    CHECKPOINTS_DIR,
    DATASET_PRESETS,
    DEFAULT_SWEEP_STEPS,
    RunSpec,
    build_custom_sweep_specs,
    build_gestalt_and_baselines_suite,
    build_preset_spec,
    get_available_dataset_presets,
    run_specs,
)
from model.gestalt_train import DEFAULT_EXPERIMENT_NAME, load_gestalt_configs


def print_info() -> None:
    """Display available model presets, models, datasets, and checkpoint directory."""
    configs = load_gestalt_configs()
    print("=" * 75)
    print("PLANTY MODEL BENCHMARK & EXPERIMENTATION SUITE")
    print("=" * 75)
    print("\n[Gestalt Config Presets (docs/gestalt_configs.json)]:")
    for k, cfg in configs.items():
        mk = cfg.get("model_kwargs", {})
        tp = cfg.get("training_params", {})
        print(f"  - {k:<14s}: ch={mk.get('channels')}, blocks={mk.get('num_blocks')}, "
              f"lr={tp.get('lr')}, wd={tp.get('weight_decay')}, crop={tp.get('crop_seconds')}s")
    print("\n[Available Models]:")
    for m in AVAILABLE_MODELS:
        print(f"  - {m:<30s}")
    print("\n[Available Dataset Presets]:")
    for k, paths in DATASET_PRESETS.items():
        exists = any(Path(p).exists() and any(Path(p).glob("*.npz")) for p in paths)
        status = "[AVAILABLE]" if exists else "[NOT FOUND]"
        print(f"  - {k:<12s}: {', '.join(paths)} {status}")
    print("\n[Checkpoints Output Directory]:", CHECKPOINTS_DIR.resolve())
    print("=" * 75)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark and sweep execution."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=["custom", "gestalt_and_baselines"], default="custom",
                        help="Predefined experiment suite to execute.")
    parser.add_argument("--presets", nargs="+", default=None,
                        help="Gestalt config presets from docs/gestalt_configs.json (e.g. light_weight extended).")
    parser.add_argument("--models", nargs="+", default=None, choices=AVAILABLE_MODELS,
                        help="Models to train in custom sweep.")
    parser.add_argument("--steps", nargs="+", type=int, default=None,
                        help="Max steps (default: [2000]).")
    parser.add_argument("--learning-rates", "--lr", nargs="+", type=float, default=None,
                        help="Learning rates to test (default: [5e-4]).")
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--loss-type", choices=["mel_spectral", "l1", "smooth_l1", "mse"], default="mel_spectral")
    parser.add_argument(
        "--crops", nargs="+", type=float, default=None, help="Crop lengths in seconds (default: [8.0])."
    )
    parser.add_argument(
        "--batch-sizes", "--batch-size", nargs="+", type=int, default=None, help="Batch sizes (default: [16])."
    )
    parser.add_argument("--datasets", nargs="+", default=None, choices=list(DATASET_PRESETS.keys()))
    parser.add_argument("--early-stopping-patience", type=int, default=200,
                        help="Stop if val_loss does not improve for N steps (0 to disable, default: 200).")
    parser.add_argument("--early-stopping-min-steps", type=int, default=1000,
                        help="Minimum steps before early stopping can trigger (default: 1000).")
    parser.add_argument(
        "--log-every", type=int, default=50, help="Validation & MLflow logging frequency (default: 50)."
    )
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME, help="MLflow experiment name.")
    parser.add_argument("--suite-label", default=None, help="Report filename stem override for custom runs.")
    parser.add_argument("--no-bio-eval", action="store_true", help="Skip bio-signal evaluation after training.")
    parser.add_argument("--quick", action="store_true", help="Quick sanity check: 60 steps, log every 30.")
    parser.add_argument("--list", action="store_true", help="Print available models, presets, datasets, and exit.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point to run benchmark suites or custom parameter sweeps."""
    args = parse_args()
    if args.list:
        print_info()
        return

    log_every = 30 if args.quick else args.log_every
    patience = None if args.early_stopping_patience <= 0 else args.early_stopping_patience
    min_steps = 0 if args.quick else args.early_stopping_min_steps

    if args.suite == "gestalt_and_baselines":
        steps = 60 if args.quick else (args.steps[0] if args.steps else 2000)
        specs = build_gestalt_and_baselines_suite(
            steps=steps,
            patience=patience,
            min_steps=min_steps,
        )
        run_specs(
            specs,
            log_every=log_every,
            experiment_name=args.experiment_name,
            bio_eval=not args.no_bio_eval,
            suite_label="gestalt_and_baselines",
        )
        return

    steps_list = [60] if args.quick else (args.steps if args.steps is not None else DEFAULT_SWEEP_STEPS)
    datasets_list = args.datasets if args.datasets is not None else get_available_dataset_presets()
    specs: List[RunSpec] = []

    if args.presets:
        preset_models = args.models if args.models is not None else ["gestalt_architecture"]
        for model_name in preset_models:
            for preset in args.presets:
                for ds in datasets_list:
                    for st in steps_list:
                        specs.append(build_preset_spec(preset, ds, st, patience, min_steps, model_name=model_name))
    else:
        specs = build_custom_sweep_specs(
            datasets_list=datasets_list,
            models=args.models,
            steps_list=steps_list,
            lr_list=args.learning_rates,
            batch_sizes=args.batch_sizes,
            crops_list=args.crops,
            lr_schedule=args.lr_schedule,
            weight_decay=args.weight_decay,
            loss_type=args.loss_type,
            patience=patience,
            min_steps=min_steps,
        )

    run_specs(
        specs,
        log_every=log_every,
        experiment_name=args.experiment_name,
        bio_eval=not args.no_bio_eval,
        suite_label=args.suite_label or "custom",
    )


if __name__ == "__main__":
    main()

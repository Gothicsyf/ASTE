#!/usr/bin/env python3
"""Unified config-driven entry point for ASTE experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    if "experiment" not in config:
        raise ValueError("Missing required top-level key: experiment")
    return config


def value(config: dict[str, Any], section: str, key: str, default: Any = None) -> Any:
    payload = config.get(section, {})
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration section {section!r} must be a mapping")
    return payload.get(key, default)


def path_value(raw: Any, label: str) -> str:
    if raw is None or str(raw).strip() in {"", "CHANGE_ME", "null", "None"}:
        raise ValueError(f"Set {label} in the YAML configuration before running")
    expanded = Path(os.path.expandvars(os.path.expanduser(str(raw))))
    if not expanded.is_absolute():
        expanded = ROOT / expanded
    return str(expanded.resolve())


def add(args: list[str], flag: str, raw: Any, *, boolean: bool = False) -> None:
    if boolean:
        if bool(raw):
            args.append(flag)
        return
    if raw is not None:
        args.extend([flag, str(raw)])


def add_many(args: list[str], flag: str, raw: Any) -> None:
    if raw:
        args.append(flag)
        args.extend(str(item) for item in raw)


def build_deap_args(config: dict[str, Any]) -> list[str]:
    args: list[str] = []
    add(args, "--pt-file", path_value(value(config, "data", "pt_file"), "data.pt_file"))
    add(args, "--task", value(config, "data", "task", "valence"))
    add(args, "--output-root", path_value(value(config, "output", "root"), "output.root"))
    for key, flag, default in (
        ("outer_folds", "--outer-folds", 5), ("run_outer_folds", "--run-outer-folds", None),
        ("inner_folds", "--inner-folds", 5), ("split_seed", "--split-seed", 3407),
    ):
        add(args, flag, value(config, "protocol", key, default))
    add_many(args, "--subjects", value(config, "protocol", "subjects"))
    for key, flag, default in (
        ("seed", "--train-seed", 3407), ("epochs", "--epochs", 200),
        ("patience", "--patience", 60), ("batch_size", "--batch-size", 512),
        ("lr", "--lr", 1e-3), ("weight_decay", "--weight-decay", 1e-4),
        ("noise_level", "--noise-level", 0.5),
    ):
        add(args, flag, value(config, "training", key, default))
    add(args, "--num-workers", value(config, "runtime", "num_workers", 8))
    add(args, "--device", value(config, "runtime", "device", "auto"))
    overrides = config.get("model", {})
    if overrides:
        add(args, "--model-overrides", json.dumps(overrides, separators=(",", ":")))
    return args


def build_seed_within_args(config: dict[str, Any]) -> list[str]:
    args: list[str] = []
    add(args, "--pt-file", path_value(value(config, "data", "pt_file"), "data.pt_file"))
    add(args, "--task", "emotion")
    add(args, "--output-root", path_value(value(config, "output", "root"), "output.root"))
    for key, flag, default in (
        ("outer_folds", "--outer-folds", 5), ("run_outer_folds", "--run-outer-folds", None),
        ("inner_folds", "--inner-folds", 5), ("split_seed", "--split-seed", 3407),
    ):
        add(args, flag, value(config, "protocol", key, default))
    add_many(args, "--subjects", value(config, "protocol", "subjects"))
    add_many(args, "--sessions", value(config, "protocol", "sessions"))
    for key, flag, default in (
        ("seed", "--train-seed", 3407), ("epochs", "--epochs", 200),
        ("patience", "--patience", 30), ("batch_size", "--batch-size", 512),
        ("lr", "--lr", 3e-4), ("weight_decay", "--weight-decay", 1e-2),
        ("label_smoothing", "--label-smoothing", 0.05), ("grad_clip", "--grad-clip", 1.0),
    ):
        add(args, flag, value(config, "training", key, default))
    add(args, "--no-augment", not bool(value(config, "training", "augment", True)), boolean=True)
    add(args, "--num-workers", value(config, "runtime", "num_workers", 8))
    add(args, "--device", value(config, "runtime", "device", "auto"))
    overrides = config.get("model", {})
    if overrides:
        add(args, "--model-overrides", json.dumps(overrides, separators=(",", ":")))
    return args


def build_seed_loso_args(config: dict[str, Any]) -> list[str]:
    args: list[str] = []
    add(args, "--pt", path_value(value(config, "data", "pt_file"), "data.pt_file"))
    add(args, "--splits", path_value(value(config, "protocol", "splits"), "protocol.splits"))
    add(args, "--output", path_value(value(config, "output", "root"), "output.root"))
    add_many(args, "--folds", value(config, "protocol", "folds"))
    for key, flag, default in (
        ("epochs", "--epochs", 100), ("patience", "--patience", 20),
        ("batch_size", "--batch-size", 512), ("seed", "--seed", 42),
        ("augment_noise", "--augment-noise", 0.0), ("lr", "--lr", 3e-4),
        ("weight_decay", "--weight-decay", 1e-2),
        ("label_smoothing", "--label-smoothing", 0.05),
    ):
        add(args, flag, value(config, "training", key, default))
    for key, flag, default in (
        ("ms_depth", "--ms-depth", 6), ("dropout", "--dropout", 0.5),
        ("time_pooling", "--time-pooling", "mean"),
    ):
        add(args, flag, value(config, "model", key, default))
    add(args, "--workers", value(config, "runtime", "num_workers", 4))
    add(args, "--device", value(config, "runtime", "device", "auto"))
    add(args, "--resume", value(config, "runtime", "resume", False), boolean=True)
    return args


def build_transfer_args(config: dict[str, Any]) -> list[str]:
    args: list[str] = []
    add(args, "--direction", value(config, "data", "direction", "D2S"))
    add(args, "--deap-pt", path_value(value(config, "data", "deap_pt"), "data.deap_pt"))
    add(args, "--seed-pt", path_value(value(config, "data", "seed_pt"), "data.seed_pt"))
    add(args, "--ratings-csv", path_value(value(config, "data", "ratings_csv"), "data.ratings_csv"))
    add(args, "--output", path_value(value(config, "output", "root"), "output.root"))
    checkpoint = value(config, "model", "init_checkpoint", "scratch")
    if str(checkpoint).lower() not in {"scratch", "none", "null", "random_init", "from_scratch"}:
        checkpoint = path_value(checkpoint, "model.init_checkpoint")
    add(args, "--init-checkpoint", checkpoint)
    add_many(args, "--source-train-subjects", value(config, "protocol", "source_train_subjects"))
    add_many(args, "--source-val-subjects", value(config, "protocol", "source_val_subjects"))
    for key, flag, default in (
        ("seed", "--seed", 3407), ("epochs", "--epochs", 50),
        ("batch_size", "--batch-size", 512), ("lr", "--lr", 1e-3),
        ("weight_decay", "--weight-decay", 1e-4),
    ):
        add(args, flag, value(config, "training", key, default))
    for key, flag, default in (
        ("ms_depth", "--ms-depth", 4), ("dropout", "--dropout", 0.5),
        ("target_time_len", "--target-time-len", 128),
    ):
        add(args, flag, value(config, "model", key, default))
    add(args, "--lambda-freq", value(config, "bsat", "lambda_freq", 1.0))
    add_many(args, "--sensitivity-grid", value(config, "bsat", "sensitivity_grid", []))
    add(args, "--num-workers", value(config, "runtime", "num_workers", 0))
    add(args, "--device", value(config, "runtime", "device", "auto"))
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--print-command", action="store_true", help="Validate and print resolved arguments without training")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    experiment = str(config["experiment"])
    if experiment == "deap_within":
        runner_args = build_deap_args(config)
        runner_module = "deap_within"
    elif experiment == "seed_within":
        runner_args = build_seed_within_args(config)
        runner_module = "seed_within"
    elif experiment == "seed_loso":
        runner_args = build_seed_loso_args(config)
        runner_module = "seed_loso"
    elif experiment == "transfer_bsat":
        runner_args = build_transfer_args(config)
        runner_module = "transfer_bsat"
    else:
        raise ValueError(f"Unsupported experiment: {experiment}")
    if args.print_command:
        print(json.dumps({"experiment": experiment, "arguments": runner_args}, ensure_ascii=False, indent=2))
        return 0
    if runner_module == "deap_within":
        from utils import deap_within as runner
    elif runner_module == "seed_within":
        from utils import seed_within as runner
    elif runner_module == "seed_loso":
        from utils import seed_loso as runner
    else:
        from utils.transfer import bsat as runner
    return int(runner.main(runner_args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

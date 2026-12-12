"""Minimal shared helpers for the bidirectional BSAT experiment."""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from models.aste_transfer import EEGEmotionNet
from utils.transfer.data_bridge import build_datasets


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def make_logger(log_path: Path, extra_paths: Optional[Sequence[Path]] = None, prefix: str = ""):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    extra_paths = list(extra_paths or [])

    def log(message: str) -> None:
        head = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        if prefix:
            head += f" [{prefix}]"
        line = f"{head} {message}"
        for path in [log_path, *extra_paths]:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        print(line, flush=True)

    return log


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_cross_dataset_bundle(config: dict[str, Any]):
    subjects = sorted(set(config["source_train_subjects"]) | set(config["source_val_subjects"]))
    return build_datasets(
        deap_pt_path=str(Path(config["deap_pt"]).expanduser()),
        seed_pt_path=str(Path(config["seed_pt"]).expanduser()),
        source_subjects=subjects,
        val_ratio=0.2,
        split_seed=int(config.get("seed", 3407)),
        target_filter_mode=str(config.get("target_filter_mode", "all")),
        target_filter_value=config.get("target_filter_value", "all"),
        train_noise_std=float(config.get("train_noise_std", 0.0)),
        source_train_subjects=config["source_train_subjects"],
        source_val_subjects=config["source_val_subjects"],
        target_time_len=int(config.get("target_time_len", 128)),
        target_norm_mode=str(config.get("target_norm_mode", "source_stats")),
        target_freq_alignment_mode=str(config.get("target_freq_alignment_mode", "none")),
        source_warmup_enabled=bool(config.get("source_warmup_enabled", False)),
        source_warmup_epochs=int(config.get("source_warmup_epochs", 0)),
        source_warmup_raw_labels=config.get("source_warmup_raw_labels"),
    )


def build_experiment_model(
    checkpoint_path: str | Path | None,
    device: torch.device,
    config: Optional[dict[str, Any]] = None,
) -> EEGEmotionNet:
    config = config or {}
    model = EEGEmotionNet(
        num_classes=2,
        ms_depth=int(config.get("ms_depth", 4)),
        freq_ch=5,
        time_in_ch=32,
        time_len=int(config.get("target_time_len", 128)),
        dropout=float(config.get("dropout", 0.5)),
        num_frames=3,
        film_hid=64,
        ablate="none",
    ).to(device)
    checkpoint_ref = "" if checkpoint_path is None else str(checkpoint_path).strip()
    if checkpoint_ref.lower() not in {"", "none", "null", "random_init", "scratch", "from_scratch"}:
        checkpoint = torch.load(checkpoint_ref, map_location=device, weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
    return model

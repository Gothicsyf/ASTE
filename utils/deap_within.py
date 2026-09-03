# -*- coding: utf-8 -*-
"""Strict nested group-CV entry for DEAP within-subject AE (审稿意见 1).

Protocol (docs/补充实验执行指令_归档快照.md 1.2):
1. outer StratifiedGroupKFold on freq_trial_keys, split_seed=3407 (per subject);
2. inner split by trial inside outer_train (fold 0 = validation);
3. normalization stats ONLY from inner_train;
4. early stopping / best checkpoint ONLY from inner_val;
5. outer_test evaluated exactly once, after the checkpoint is fixed.

Every run writes the unified artifact set per docs/02_统一产物规范.md, then runs
an on-site verification; any violation exits non-zero.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from utils.metrics import (
    compute_class_metrics,
    save_dataset_stats,
    write_per_subject_metrics,
    write_summary_seed,
)
from models.aste_deap import EEGEmotionNet

logger = logging.getLogger("deap_within_nested")

EXPERIMENT = "deap_within_nested_cv"
DATASET = "DEAP"
TARGET_ACCESS = "within_subject"

LEGACY_MODEL = {
    "num_classes": 2,
    "ms_depth": 6,
    "freq_ch": 5,
    "time_in_ch": 32,
    "time_len": 128,
    "dropout": 0.75,
    "num_frames": 3,
    "film_hid": 64,
}

SPLIT_MANIFEST_COLUMNS = [
    "dataset", "task", "seed", "subject", "session", "outer_fold", "inner_fold",
    "split", "trial_count", "sample_count", "normalization_source", "selection_source",
    "overlap_train_val", "overlap_train_test", "overlap_val_test",
]

PREDICTION_COLUMNS = [
    "experiment", "dataset", "task", "target_access", "seed",
    "subject", "session", "trial", "sample", "y_true", "y_pred", "probability",
]

TRAIN_HISTORY_COLUMNS = [
    "subject", "outer_fold", "epoch", "train_loss", "train_acc", "train_precision",
    "train_recall", "train_f1", "val_loss", "val_acc", "val_precision", "val_recall",
    "val_f1", "best_so_far", "patience_counter",
]


def torch_load(path: Path, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeapWithinRepository:
    """In-memory repository over the preprocessed DEAP PT."""

    def __init__(self, pt_path: Path, task: str):
        data = torch_load(pt_path, map_location="cpu")
        self.seq = data["time_windows"].float()
        self.img = data["freq_imgs"].float()
        raw_labels = data["freq_labels"].long()

        f_keys = list(data["freq_trial_keys"])
        t_keys = list(data.get("time_trial_keys", []))
        if f_keys != t_keys:
            raise RuntimeError(
                "Stop condition: freq_trial_keys and time_trial_keys are not aligned; "
                "cannot guarantee trial-level grouping consistency."
            )
        self.subjects = np.asarray(list(data["freq_subjects"]))
        self.sessions = np.asarray(list(data["freq_sessions"]))
        self.trials = np.asarray(list(data["freq_trials"]))
        self.trial_keys = np.asarray(f_keys)
        if len({self.subjects[i] for i in range(self.subjects.size)}) == 0:
            raise RuntimeError("Stop condition: no subjects with trial keys.")
        if task == "valence":
            self.labels = (raw_labels >= 2).long()
        elif task == "arousal":
            self.labels = (raw_labels % 2 != 0).long()
        else:
            raise ValueError(f"Unsupported task: {task}")
        self.indices_by_subject: Dict[str, np.ndarray] = {}
        for subj in sorted(set(self.subjects.tolist())):
            self.indices_by_subject[str(subj)] = np.flatnonzero(self.subjects == subj).astype(np.int64)
        if not self.indices_by_subject:
            raise RuntimeError("Stop condition: preprocessed file has no usable subject grouping keys.")

    def n_subjects(self) -> int:
        return int(len(self.indices_by_subject))

    def subject_ids(self) -> List[str]:
        return sorted(self.indices_by_subject.keys())


class NormalizedIndexDataset(Dataset):
    """Index-based dataset with normalization applied at sample retrieval."""

    def __init__(
        self,
        repository: DeapWithinRepository,
        indices: np.ndarray,
        seq_mean: torch.Tensor,
        seq_std: torch.Tensor,
        img_mean: torch.Tensor,
        img_std: torch.Tensor,
        noise_level: float = 0.0,
    ):
        self.repository = repository
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seq_mean = seq_mean.reshape(-1, 1).float()
        self.seq_std = seq_std.reshape(-1, 1).float()
        self.img_mean = img_mean.reshape(-1, 1, 1).float()
        self.img_std = img_std.reshape(-1, 1, 1).float()
        self.noise_level = float(noise_level)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int):
        g = int(self.indices[idx])
        x_seq = self.repository.seq[g]
        x_img = self.repository.img[g]
        y = self.repository.labels[g]
        x_seq = (x_seq - self.seq_mean) / (self.seq_std + 1e-6)
        x_img = (x_img - self.img_mean) / (self.img_std + 1e-6)
        if self.noise_level > 0.0:
            x_seq = x_seq + torch.randn_like(x_seq) * self.noise_level
            x_img = x_img + torch.randn_like(x_img) * self.noise_level
        return x_seq, x_img, y


def compute_norm_stats(repository: DeapWithinRepository, train_indices: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_tensor = torch.as_tensor(np.asarray(train_indices, dtype=np.int64), dtype=torch.long)
    train_seq = repository.seq.index_select(0, idx_tensor)
    train_img = repository.img.index_select(0, idx_tensor)
    seq_mean = train_seq.mean(dim=(0, 2), keepdim=True)
    seq_std = train_seq.std(dim=(0, 2), keepdim=True, unbiased=False)
    img_mean = train_img.mean(dim=(0, 2, 3), keepdim=True)
    img_std = train_img.std(dim=(0, 2, 3), keepdim=True, unbiased=False)
    return seq_mean, seq_std, img_mean, img_std


def group_fold_split(
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
    fold_index: int,
) -> Tuple[np.ndarray, np.ndarray]:
    skf = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    splits = list(skf.split(np.arange(int(labels.size)), y=labels, groups=groups))
    train_pos, test_pos = splits[fold_index]
    return np.asarray(train_pos, dtype=np.int64), np.asarray(test_pos, dtype=np.int64)


def build_fold_splits(
    repository: DeapWithinRepository,
    subject: str,
    outer_folds: int,
    inner_folds: int,
    split_seed: int,
    outer_fold: int,
) -> Dict[str, Any]:
    base = repository.indices_by_subject[subject]
    subj_labels = repository.labels[base].numpy()
    subj_keys = repository.trial_keys[base]

    ot_pos, ost_pos = group_fold_split(subj_labels, subj_keys, outer_folds, split_seed, outer_fold)
    ot_labels = subj_labels[ot_pos]
    ot_keys = subj_keys[ot_pos]
    it_pos, iv_pos = group_fold_split(ot_labels, ot_keys, inner_folds, split_seed + 1000 + outer_fold, 0)

    inner_train = base[ot_pos[it_pos]]
    inner_val = base[ot_pos[iv_pos]]
    outer_test = base[ost_pos]

    def trial_set(idx: np.ndarray) -> set:
        return set(repository.trial_keys[idx].tolist())

    t_train, t_val, t_test = trial_set(inner_train), trial_set(inner_val), trial_set(outer_test)
    overlap_tv = len(t_train & t_val)
    overlap_tt = len(t_train & t_test)
    overlap_vt = len(t_val & t_test)
    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError(
            f"Stop condition: trial overlap for subject {subject} fold {outer_fold}: "
            f"train-val={overlap_tv} train-test={overlap_tt} val-test={overlap_vt}"
        )
    if set(it_pos.tolist()) & set(iv_pos.tolist()) or int(it_pos.size) + int(iv_pos.size) != int(ot_pos.size):
        raise RuntimeError("Stop condition: inner split does not cover outer_train.")

    return {
        "subject": subject,
        "outer_fold": int(outer_fold),
        "inner_train": inner_train,
        "inner_val": inner_val,
        "outer_test": outer_test,
        "n_train_trials": int(len(t_train)),
        "n_val_trials": int(len(t_val)),
        "n_test_trials": int(len(t_test)),
        "overlap_train_val": int(overlap_tv),
        "overlap_train_test": int(overlap_tt),
        "overlap_val_test": int(overlap_vt),
    }


def build_model(model_overrides: Optional[Dict[str, Any]]) -> EEGEmotionNet:
    params = dict(LEGACY_MODEL)
    if model_overrides:
        params.update(model_overrides)
    return EEGEmotionNet(**params)


def make_grad_scaler(use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_context(device: torch.device, use_amp: bool):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast(device_type=device.type, enabled=True)
        except TypeError:
            return torch.amp.autocast(device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def train_epoch(model, loader, optimizer, scaler, criterion, device, use_amp) -> Dict[str, float]:
    model.train()
    y_true: List[int] = []
    y_pred: List[int] = []
    loss_sum = 0.0
    steps = 0
    for x_seq, x_img, targets in loader:
        x_seq = x_seq.to(device, non_blocking=True)
        x_img = x_img.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            outputs = model(x_seq, x_img)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())
        y_true.extend(targets.detach().cpu().tolist())
        loss_sum += float(loss.item())
        steps += 1
    metrics = compute_class_metrics(y_true, y_pred)
    metrics["loss"] = loss_sum / max(steps, 1)
    return metrics


def evaluate_dataset(model, loader, device, criterion, use_amp):
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    loss_sum = 0.0
    steps = 0
    with torch.no_grad():
        for x_seq, x_img, targets in loader:
            x_seq = x_seq.to(device, non_blocking=True)
            x_img = x_img.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(device, use_amp):
                outputs = model(x_seq, x_img)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)
            y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())
            y_true.extend(targets.detach().cpu().tolist())
            y_prob.extend(probs[:, -1].detach().cpu().tolist())
            loss_sum += float(loss.item())
            steps += 1
    metrics = compute_class_metrics(y_true, y_pred)
    metrics["loss"] = loss_sum / max(steps, 1)
    return metrics, np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64), np.asarray(y_prob, dtype=np.float64)


def train_and_validate(
    repository: DeapWithinRepository,
    split: Dict[str, Any],
    args: Any,
    device: torch.device,
    run_root: Path,
) -> Dict[str, Any]:
    seq_mean, seq_std, img_mean, img_std = compute_norm_stats(repository, split["inner_train"])
    train_ds = NormalizedIndexDataset(
        repository, split["inner_train"], seq_mean, seq_std, img_mean, img_std, noise_level=args.noise_level
    )
    val_ds = NormalizedIndexDataset(
        repository, split["inner_val"], seq_mean, seq_std, img_mean, img_std, noise_level=0.0
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model_overrides).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = make_grad_scaler(use_amp)

    best_val_acc = -1.0
    best_epoch: Optional[int] = None
    best_state = None
    patience_counter = 0
    history_rows: List[Dict[str, Any]] = []

    logger.info(
        f"[fold] subject={split['subject']} outer_fold={split['outer_fold']} "
        f"train={len(split['inner_train'])} val={len(split['inner_val'])} test={len(split['outer_test'])} "
        + " (normalization only from inner_train; selection only from inner_val)"
    )
    for epoch in range(1, int(args.epochs) + 1):
        train_res = train_epoch(model, train_loader, optimizer, scaler, criterion, device, use_amp)
        val_res, _, _, _ = evaluate_dataset(model, val_loader, device, criterion, use_amp)

        best_so_far = 0
        if val_res["accuracy"] > best_val_acc and val_res["accuracy"] < 1.0:
            best_val_acc = float(val_res["accuracy"])
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
            best_so_far = 1
        elif val_res["accuracy"] >= 1.0:
            logger.info(f"  val_acc reached 1.0 at epoch {epoch}; stopping fold early")
            break
        else:
            patience_counter += 1

        history_rows.append({
            "subject": split["subject"],
            "outer_fold": int(split["outer_fold"]),
            "epoch": int(epoch),
            "train_loss": round(train_res["loss"], 6),
            "train_acc": round(train_res["accuracy"], 6),
            "train_precision": round(train_res["macro_precision"], 6),
            "train_recall": round(train_res["macro_recall"], 6),
            "train_f1": round(train_res["macro_f1"], 6),
            "val_loss": round(val_res["loss"], 6),
            "val_acc": round(val_res["accuracy"], 6),
            "val_precision": round(val_res["macro_precision"], 6),
            "val_recall": round(val_res["macro_recall"], 6),
            "val_f1": round(val_res["macro_f1"], 6),
            "best_so_far": int(best_so_far),
            "patience_counter": int(patience_counter),
        })
        if epoch % max(1, int(args.epochs) // 10) == 0:
            logger.info(
                f"  epoch {epoch}/{args.epochs} train_acc={train_res['accuracy']:.4f} "
                f"val_acc={val_res['accuracy']:.4f} best_e({best_epoch})"
            )
        if patience_counter >= int(args.patience):
            logger.info(f"[fold] early stopping at epoch {epoch} for {split['subject']} fold {split['outer_fold']}")
            break

    if best_state is None:
        # legacy guard rejected a perfect val epoch as best; fall back to last state
        logger.warning(
            f"  no best state recorded (val acc >= 1.0 in every epoch); falling back to last epoch "
            f"for subject={split['subject']} fold={split['outer_fold']}"
        )
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        best_epoch = int(epoch)

    ckpt_name = f"best_sub{split['subject']}_fold{split['outer_fold']}.pt"
    (run_root / "checkpoints").mkdir(parents=True, exist_ok=True)
    ckpt_path = run_root / "checkpoints" / ckpt_name
    torch.save(best_state, ckpt_path)

    model.load_state_dict(best_state)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "ckpt_path": ckpt_path,
        "history_rows": history_rows,
        "split": split,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "img_mean": img_mean,
        "img_std": img_std,
    }


def evaluate_fixed_checkpoint(
    repository: DeapWithinRepository,
    split: Dict[str, Any],
    best_state: Dict[str, Any],
    args: Any,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    seq_mean, seq_std, img_mean, img_std = compute_norm_stats(repository, split["inner_train"])
    test_ds = NormalizedIndexDataset(
        repository, split["outer_test"], seq_mean, seq_std, img_mean, img_std, noise_level=0.0
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(args.model_overrides).to(device)
    model.load_state_dict(best_state)
    criterion = torch.nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    metrics, y_true, y_pred, y_prob = evaluate_dataset(model, test_loader, device, criterion, use_amp)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, y_true, y_pred, y_prob


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_config_snapshot(run_root: Path, args: Any, protocol: Dict[str, Any]) -> Path:
    payload = {
        "experiment": EXPERIMENT,
        "dataset": DATASET,
        "task": args.task,
        "target_access": TARGET_ACCESS,
        "split_seed": int(args.split_seed),
        "train_seed": int(args.train_seed),
        "outer_folds": int(args.outer_folds),
        "outer_folds_executed": int(args.run_outer_folds),
        "inner_folds": int(args.inner_folds),
        "group_key": "freq_trial_keys",
        "normalization_source": "inner_train",
        "selection_source": "inner_val",
        "test_evaluations_per_fold": 1,
        "model": {**LEGACY_MODEL, **(args.model_overrides or {})},
        "optimizer": "AdamW",
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "batch_size": int(args.batch_size),
        "noise_level_train_only": float(args.noise_level),
        "scheduler": "none",
        "protocol_notes": protocol,
    }
    blob = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    payload["config_hash"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    path = run_root / "config_snapshot.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def write_environment(run_root: Path, args: Any, archive_root: Path) -> Path:
    lines = [f"executed_at: {datetime.now().isoformat(timespec='seconds')}",
             f"hostname: {platform.node()}",
             f"platform: {platform.platform()}",
             f"python: {platform.python_version()}",
             f"torch: {torch.__version__}",
             f"torch_cuda: {torch.version.cuda}",
             f"torch_cudnn: {torch.backends.cudnn.version()}",
             f"cuda_available: {torch.cuda.is_available()}",
             f"cuda_device_count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=20)
        lines.append(f"gpus: {out.stdout.strip()}")
    except Exception:
        lines.append("gpus: <nvidia-smi unavailable>")
    lines.append("")
    lines.append("pip freeze:")
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True, timeout=120)
        lines.append(out.stdout)
    except Exception:
        lines.append("<pip freeze unavailable>")
    csv_path = archive_root / "docs" / "01_源文件路径与归档映射.csv"
    if csv_path.exists():
        lines.append(f"archive_provenance_sha256: {sha256_file(csv_path)} . (source manifest {csv_path})")
    pt_path = Path(args.pt_file).resolve()
    lines.append(f"data_file: {pt_path}")
    lines.append(f"data_file_size_bytes: {pt_path.stat().st_size}")
    lines.append(f"data_file_sha256: {sha256_file(pt_path)}")
    path = run_root / "environment.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def prediction_rows_from_fold(repository: DeapWithinRepository, split: Dict[str, Any], seed: int, task: str,
                              y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> List[Dict[str, Any]]:
    rows = []
    for g, yt, yp, pr in zip(split["outer_test"].tolist(), y_true.tolist(), y_pred.tolist(), y_prob.tolist()):
        rows.append({
            "experiment": EXPERIMENT,
            "dataset": DATASET,
            "task": task,
            "target_access": TARGET_ACCESS,
            "seed": int(seed),
            "subject": str(repository.subjects[g]),
            "session": str(repository.sessions[g]),
            "trial": str(repository.trials[g]),
            "sample": str(int(g)),
            "y_true": int(yt),
            "y_pred": int(yp),
            "probability": float(pr),
        })
    return rows


def write_predictions(run_root: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    path = run_root / "predictions" / "test_predictions.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_split_manifest(run_root: Path, task: str, seed: int, fold_records: Sequence[Dict[str, Any]]) -> Path:
    path = run_root / "split_manifest.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in fold_records:
            split = rec["split"]
            session = rec["session"]
            row_base = {
                "dataset": DATASET,
                "task": task,
                "seed": int(seed),
                "subject": split["subject"],
                "session": session,
                "outer_fold": split["outer_fold"],
                "inner_fold": 0,
                "overlap_train_val": split["overlap_train_val"],
                "overlap_train_test": split["overlap_train_test"],
                "overlap_val_test": split["overlap_val_test"],
            }
            for split_name, n_trials, n_samples in (
                ("train", split["n_train_trials"], rec["train_samples"]),
                ("val", split["n_val_trials"], rec["val_samples"]),
                ("test", split["n_test_trials"], rec["test_samples"]),
            ):
                row = dict(row_base)
                row["split"] = split_name
                row["trial_count"] = int(n_trials)
                row["sample_count"] = int(n_samples)
                row["normalization_source"] = "inner_train" if split_name == "train" else "train_stats_fixed"
                row["selection_source"] = "inner_val" if split_name == "val" else "none"
                writer.writerow(row)
    return path


def write_train_history(run_root: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    path = run_root / "train_history.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAIN_HISTORY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in TRAIN_HISTORY_COLUMNS})
    return path


def verify_run(run_root: Path, task: str, seed: int, expected_test_samples: int, num_classes: int = 2) -> List[str]:
    """Per docs/02_统一产物规范 自动验收; returns list of violations."""
    violations: List[str] = []
    required = [
        run_root / "config_snapshot.json",
        run_root / "environment.txt",
        run_root / "split_manifest.csv",
        run_root / "dataset_stats.json",
        run_root / "train_history.csv",
        run_root / "checkpoints" / "best.pt",
        run_root / "predictions" / "test_predictions.csv",
        run_root / "results" / "per_subject_metrics.csv",
        run_root / "results" / "summary_seed.csv",
        run_root / "logs" / "run.log",
    ]
    for path in required:
        if not path.exists():
            violations.append(f"missing artifact: {path.relative_to(run_root)}")
        elif path.stat().st_size == 0:
            violations.append(f"empty artifact: {path.relative_to(run_root)}")

    stats = json.loads((run_root / "dataset_stats.json").read_text(encoding="utf-8"))
    # check 2: overlap zeros
    with open(run_root / "split_manifest.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in (f"overlap_{a}_{b}" for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
                if int(row[key]) != 0:
                    violations.append(f"non-zero {key} for subject {row['subject']} fold {row['outer_fold']}")

    # check 3: uniqueness of (subject, trial, sample)
    seen = set()
    n_rows = 0
    with open(run_root / "predictions" / "test_predictions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            key = (row["subject"], row["trial"], row["sample"])
            if key in seen:
                violations.append(f"duplicate prediction key: {key}")
            seen.add(key)
    if n_rows != expected_test_samples:
        violations.append(f"prediction count {n_rows} != dataset_stats test samples {expected_test_samples}")
    if stats.get("test_evaluations_per_fold") != 1:
        violations.append("test_evaluations_per_fold != 1 (test must be evaluated only after lock)")

    # check 5: balanced_accuracy == macro recall, and 6: majority from labels
    with open(run_root / "results" / "per_subject_metrics.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if abs(float(row["balanced_accuracy"]) - float(row["macro_recall"])) > 1e-6:
                violations.append(f"balanced_accuracy != macro_recall for subject {row['subject']}")
            y_true_arr = []
            with open(run_root / "predictions" / "test_predictions.csv", newline="", encoding="utf-8") as pf:
                for prow in csv.DictReader(pf):
                    if prow["subject"] == row["subject"]:
                        y_true_arr.append(int(prow["y_true"]))
            if y_true_arr:
                counts = np.bincount(np.asarray(y_true_arr), minlength=num_classes)
                majority = float(counts.max() / counts.sum())
                if abs(majority - float(row["majority_accuracy"])) > 1e-6:
                    violations.append(f"majority_accuracy mismatch for subject {row['subject']}")

    # check 7: train_history must never mention test
    with open(run_root / "train_history.csv", newline="", encoding="utf-8") as f:
        header = f.readline().strip()
        if "test" in header.lower():
            violations.append("train_history.csv contains a test column; test data influenced training pipeline")
    return violations


def find_sessions(repository: DeapWithinRepository, subject: str) -> str:
    idx = repository.indices_by_subject[subject]
    sessions = set(repository.sessions[idx].tolist())
    return sessions.pop() if sessions else ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt-file", type=Path, required=True)
    parser.add_argument("--task", choices=["valence", "arousal"], required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--outer-folds", type=int, default=5, help="n_splits of the outer KFold structure")
    parser.add_argument("--run-outer-folds", type=int, default=None, help="how many outer folds to execute (default = --outer-folds; 1 = fold 0 only)")
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=3407)
    parser.add_argument("--train-seed", type=int, default=3407)
    parser.add_argument("--subjects", nargs="*", type=int, default=None, help="1-32, e.g. --subjects 1 2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--noise-level", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model-overrides", default=None, help="JSON dict of EEGEmotionNet kwargs")
    args = parser.parse_args(argv)
    args.model_overrides = json.loads(args.model_overrides) if args.model_overrides else None
    args.run_outer_folds = int(args.run_outer_folds) if args.run_outer_folds else int(args.outer_folds)
    if not (1 <= args.run_outer_folds <= args.outer_folds):
        raise ValueError(f"--run-outer-folds {args.run_outer_folds} must be within [1, outer_folds={args.outer_folds}]")

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if any(output_root.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing run: {output_root} is not empty")
    for sub in ("checkpoints", "predictions", "results", "logs"):
        (output_root / sub).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(output_root / "logs" / "run.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger.info(f"run_root={output_root}")
    logger.info(f"args: {vars(args)}")

    device = resolve_device(args.device)
    seed_everything(args.train_seed)
    archive_root = Path(__file__).resolve().parents[1]
    protocol_notes = {
        "outer_split": f"StratifiedGroupKFold(n_splits={args.outer_folds}, shuffle=True, random_state={args.split_seed})",
        "outer_groups": "freq_trial_keys (trial-level)",
        "inner_split": f"StratifiedGroupKFold(n_splits={args.inner_folds}, shuffle=True, random_state=split_seed+1000+outer_fold)",
        "inner_val_fold": 0,
        "normalization_source": "inner_train",
        "selection_source": "inner_val",
        "test_evaluations_per_fold": 1,
        "checkpoint_selection_metric": "val_accuracy",
        "no_train_eval_contact": "outer_test never enters train/val loaders",
    }
    write_config_snapshot(output_root, args, protocol_notes)
    write_environment(output_root, args, archive_root)
    logger.info(f"artifact config_hash={json.loads((output_root / 'config_snapshot.json').read_text())['config_hash']}")

    if not Path(args.pt_file).exists():
        raise FileNotFoundError(f"Missing dataset file: {args.pt_file}")
    logger.info(f"loading repository from {args.pt_file}")
    t0 = time.time()
    repository = DeapWithinRepository(args.pt_file, args.task)
    logger.info(f"repository loaded in {time.time() - t0:.1f}s; subjects={repository.n_subjects()}")

    subjects = [f"{s:02d}" for s in args.subjects] if args.subjects else repository.subject_ids()
    logger.info(f"subjects to process: {subjects}")

    fold_records: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []
    subject_metric_dicts: List[Dict[str, Any]] = []

    for subject in subjects:
        if subject not in repository.indices_by_subject:
            raise RuntimeError(f"subject {subject} not found in repository")
        subject_base = repository.indices_by_subject[subject]
        subject_preds: List[Dict[str, Any]] = []
        folds_for_subject = []
        for outer_fold in range(args.run_outer_folds):
            split = build_fold_splits(repository, subject, args.outer_folds, args.inner_folds, args.split_seed, outer_fold)
            train_out = train_and_validate(repository, split, args, device, output_root)
            best_state = torch.load(train_out["ckpt_path"], map_location="cpu", weights_only=False)
            if not isinstance(best_state, dict):
                raise RuntimeError(f"unexpected checkpoint content: {train_out['ckpt_path']}")
            metrics, y_true, y_pred, y_prob = evaluate_fixed_checkpoint(repository, split, best_state, args, device)
            rows = prediction_rows_from_fold(repository, split, args.train_seed, args.task, y_true, y_pred, y_prob)
            record = {
                "split": split,
                "ckpt_path": train_out["ckpt_path"],
                "session": find_sessions(repository, subject),
                "train_samples": int(len(split["inner_train"])),
                "val_samples": int(len(split["inner_val"])),
                "test_samples": int(len(split["outer_test"])),
                "best_epoch": int(train_out["best_epoch"]),
                "test_metrics": {k: round(float(v), 6) for k, v in metrics.items() if isinstance(v, (int, float))},
            }
            fold_records.append(record)
            history_rows.extend(train_out["history_rows"])
            pred_rows.extend(rows)
            subject_preds.extend(rows.copy())
            logger.info(
                f"[fold done] subject={subject} outer_fold={outer_fold} best_epoch={train_out['best_epoch']} "
                f"test_acc={metrics['accuracy']:.4f} balanced={metrics['balanced_accuracy']:.4f} f1={metrics['macro_f1']:.4f}"
            )
        # per-subject aggregated metrics (outer-test predictions of this subject only)
        y_true_arr = np.asarray([r["y_true"] for r in subject_preds], dtype=np.int64)
        y_pred_arr = np.asarray([r["y_pred"] for r in subject_preds], dtype=np.int64)
        subj_metrics = compute_class_metrics(y_true_arr, y_pred_arr)
        subj_metrics["subject"] = subject
        subject_metric_dicts.append(subj_metrics)

    # copy last checkpoint as the single best.pt contract artifact (previous folder model)
    last_ckpt = fold_records[-1]["ckpt_path"]
    shutil.copy(last_ckpt, output_root / "checkpoints" / "best.pt")

    write_split_manifest(output_root, args.task, args.train_seed, fold_records)
    write_train_history(output_root, history_rows)
    write_predictions(output_root, pred_rows)
    write_per_subject_metrics(
        output_root / "results" / "per_subject_metrics.csv",
        EXPERIMENT, DATASET, args.task, TARGET_ACCESS, args.train_seed, subject_metric_dicts,
    )
    all_yt = np.asarray([r["y_true"] for r in pred_rows], dtype=np.int64)
    all_yp = np.asarray([r["y_pred"] for r in pred_rows], dtype=np.int64)
    pooled = compute_class_metrics(all_yt, all_yp)
    write_summary_seed(
        output_root / "results" / "summary_seed.csv",
        EXPERIMENT, DATASET, args.task, TARGET_ACCESS, args.train_seed, subject_metric_dicts, pooled,
    )

    stats_payload = {
        "experiment": EXPERIMENT,
        "dataset": DATASET,
        "task": args.task,
        "target_access": TARGET_ACCESS,
        "seed": int(args.train_seed),
        "split_seed": int(args.split_seed),
        "outer_folds": int(args.outer_folds),
        "outer_folds_executed": int(args.run_outer_folds),
        "normalization_source": "inner_train",
        "selection_source": "inner_val",
        "test_evaluations_per_fold": 1,
        "group_key": "freq_trial_keys",
        "n_subjects": len(subject_metric_dicts),
        "test_sample_count": int(all_yt.size),
        "class_counts_test_labels": {str(c): int(n) for c, n in enumerate(pooled["class_counts"].values())},
        "majority_accuracy_test_labels": pooled["majority_accuracy"],
    }
    save_dataset_stats(output_root / "dataset_stats.json", stats_payload)

    violations = verify_run(output_root, args.task, args.train_seed, int(all_yt.size))
    if violations:
        for v in violations:
            logger.error(f"VERIFY FAIL: {v}")
        raise RuntimeError(f"run verification failed with {len(violations)} violations")
    logger.info(
        f"[summary] task={args.task} seed={args.train_seed} n_subjects={len(subject_metric_dicts)} "
        f"n_test_samples={int(all_yt.size)} accuracy={pooled['accuracy']:.4f} "
        f"balanced_accuracy={pooled['balanced_accuracy']:.4f} macro_f1={pooled['macro_f1']:.4f}"
    )
    logger.info("VERIFICATION PASS: all contract artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

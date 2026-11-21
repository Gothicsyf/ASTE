from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.strict_seed_dataset import StrictSeedDataset, fit_train_stats
from models.aste_seed import EEGEmotionNet


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((3, 3), dtype=np.int64)
    for true, pred in zip(yt, yp):
        cm[int(true), int(pred)] += 1
    precisions, recalls, f1s = [], [], []
    for cls in range(3):
        tp = float(cm[cls, cls])
        fp = float(cm[:, cls].sum() - cm[cls, cls])
        fn = float(cm[cls, :].sum() - cm[cls, cls])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
    return {
        "accuracy": float(np.mean(yt == yp)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm.tolist(),
    }


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_n = 0
    y_true, y_pred = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for freq, time, labels, _ in loader:
            freq, time, labels = freq.to(device), time.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(freq, time)
            logits = output[0] if isinstance(output, (tuple, list)) else output
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_n = labels.numel()
            total_loss += float(loss.item()) * batch_n
            total_n += batch_n
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    result = metrics(y_true, y_pred)
    result["loss"] = total_loss / max(total_n, 1)
    return result


class TestGuard:
    def __init__(self):
        self.checkpoint_frozen = False
        self.evaluation_calls = 0

    def freeze(self) -> None:
        self.checkpoint_frozen = True

    def authorize_once(self) -> None:
        if not self.checkpoint_frozen:
            raise RuntimeError("TEST evaluation requested before checkpoint freeze")
        if self.evaluation_calls != 0:
            raise RuntimeError("TEST evaluation may run exactly once")
        self.evaluation_calls += 1


def loader(dataset, batch_size, workers, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True)


def build_cyclic_splits(payload: dict[str, Any], sessions=(1, 2, 3)) -> list[tuple[str, dict[str, Any]]]:
    """Build independent cyclic SEED LOSO folds for each requested session."""
    freq_subjects = [int(x) for x in payload["freq_subjects"]]
    freq_sessions = [str(x) for x in payload["freq_sessions"]]
    time_subjects = [int(x) for x in payload["time_subjects"]]
    time_sessions = [str(x) for x in payload["time_sessions"]]
    if freq_subjects != time_subjects or freq_sessions != time_sessions:
        raise RuntimeError("Frequency/time sample metadata are not aligned")
    subjects = sorted(set(freq_subjects))
    if subjects != list(range(1, 16)):
        raise RuntimeError(f"Expected SEED subjects 1..15, got {subjects}")
    dates = {
        subject: sorted({session for owner, session in zip(freq_subjects, freq_sessions) if owner == subject})
        for subject in subjects
    }
    if list(payload["freq_trial_keys"]) != list(payload["time_trial_keys"]):
        raise RuntimeError("Frequency/time trial keys are not aligned")
    return [
        fold
        for session in sessions
        for fold in build_session_folds(freq_subjects, freq_sessions, subjects, dates, session)
    ]


def build_session_folds(freq_subjects, freq_sessions, subjects, dates, session):
    if session not in (1, 2, 3) or any(len(dates[s]) < session for s in subjects):
        raise ValueError(f"SEED session {session} is unavailable for one or more participants")
    session_dates = {subject: dates[subject][session - 1] for subject in subjects}
    session_indices = [
        index for index, (subject, session) in enumerate(zip(freq_subjects, freq_sessions))
        if session == session_dates[subject]
    ]
    folds: list[tuple[str, dict[str, Any]]] = []
    for test_subject in subjects:
        validation_subject = test_subject + 1 if test_subject < 15 else 1
        training_subjects = [s for s in subjects if s not in (test_subject, validation_subject)]
        split = {
            "dataset": "SEED",
            "session": session,
            "session_dates": {str(k): v for k, v in session_dates.items()},
            "test_subject": test_subject,
            "validation_subject": validation_subject,
            "training_subjects": training_subjects,
            "train_indices": [i for i in session_indices if freq_subjects[i] in training_subjects],
            "validation_indices": [i for i in session_indices if freq_subjects[i] == validation_subject],
            "test_indices": [i for i in session_indices if freq_subjects[i] == test_subject],
        }
        index_sets = [set(split[key]) for key in ("train_indices", "validation_indices", "test_indices")]
        if any(not indices for indices in index_sets):
            raise RuntimeError(f"Empty LOSO partition for test subject {test_subject}")
        if index_sets[0] & index_sets[1] or index_sets[0] & index_sets[2] or index_sets[1] & index_sets[2]:
            raise RuntimeError(f"Overlapping LOSO partitions for test subject {test_subject}")
        fold_name = f"session{session}/fold_testS{test_subject:02d}_valS{validation_subject:02d}"
        folds.append((fold_name, split))
    return folds


def run_fold(args, payload: dict, fold_name: str, split: dict, device: torch.device) -> dict:
    fold_dir = args.output / fold_name
    result_path = fold_dir / "result.json"
    if args.resume and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    fold_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)

    stats = fit_train_stats(payload, split["train_indices"])
    torch.save(stats, fold_dir / "train_fitted_stats.pt")
    train_ds = StrictSeedDataset(payload, split["train_indices"], stats)
    val_ds = StrictSeedDataset(payload, split["validation_indices"], stats)
    train_loader = loader(train_ds, args.batch_size, args.workers, True)
    val_loader = loader(val_ds, args.batch_size, args.workers, False)

    model = EEGEmotionNet(
        num_classes=3,
        ms_depth=args.ms_depth,
        dropout=args.dropout,
        ablate="none",
        time_pooling=args.time_pooling,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_criterion = nn.CrossEntropyLoss()
    eval_criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    curve_path = fold_dir / "learning_curve.csv"
    fields = ["epoch", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy", "lr"]
    with curve_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_result = run_epoch(model, train_loader, train_criterion, device, optimizer)
            val_result = run_epoch(model, val_loader, eval_criterion, device)
            row = {
                "epoch": epoch, "train_loss": train_result["loss"], "validation_loss": val_result["loss"],
                "train_accuracy": train_result["accuracy"], "validation_accuracy": val_result["accuracy"],
                "lr": optimizer.param_groups[0]["lr"],
            }
            writer.writerow(row)
            f.flush()
            print("ASTE", fold_name, row, flush=True)
            if val_result["loss"] < best_loss:
                best_loss = val_result["loss"]
                best_epoch = epoch
                stale = 0
                torch.save(model.state_dict(), fold_dir / "best.pt")
            else:
                stale += 1
            if stale >= args.patience:
                break

    guard = TestGuard()
    model.load_state_dict(torch.load(fold_dir / "best.pt", map_location=device))
    model.eval()
    guard.freeze()
    test_ds = StrictSeedDataset(payload, split["test_indices"], stats)
    test_loader = loader(test_ds, args.batch_size, args.workers, False)
    guard.authorize_once()
    test_result = run_epoch(model, test_loader, eval_criterion, device)
    test_result.update({
        "method": "ASTE", "session": split["session"], "test_subject": split["test_subject"],
        "validation_subject": split["validation_subject"], "best_epoch": best_epoch,
        "n_test": len(test_ds), "seed": args.seed, "checkpoint": str(fold_dir / "best.pt"),
        "test_guard_calls": guard.evaluation_calls,
        "normalization": "training_indices_only",
    })
    result_path.write_text(json.dumps(test_result, ensure_ascii=False, indent=2), encoding="utf-8")
    return test_result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--folds", nargs="*", type=int)
    p.add_argument("--sessions", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ms-depth", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--time-pooling", choices=["mean", "mean_std"], default="mean")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    payload = torch.load(args.pt, map_location="cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    split_items = build_cyclic_splits(payload, dict.fromkeys(args.sessions))
    if args.folds:
        wanted = set(args.folds)
        split_items = [item for item in split_items if int(item[1]["test_subject"]) in wanted]
    results = [run_fold(args, payload, name, split, device) for name, split in split_items]
    (args.output / "run_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

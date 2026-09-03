from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from utils.transfer.transfer_metrics import MetricAccumulator


@dataclass
class EngineOutput:
    history: List[Dict[str, float]]
    best_epoch: int
    best_checkpoint: str
    best_source_val: Dict[str, float]


def _save_prediction_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _default_log_sink(_: str) -> None:
    return


def _load_existing_history(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _run_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> tuple[Dict[str, float], List[Dict[str, object]]]:
    training = optimizer is not None
    model.train(training)
    metrics = MetricAccumulator()
    prediction_rows: List[Dict[str, object]] = []
    autocast_enabled = device.type == "cuda"

    for x_seq, x_img, labels, sample_ids, trial_keys, subjects, sessions in data_loader:
        x_seq = x_seq.to(device, non_blocking=True)
        x_img = x_img.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
            logits, _, _ = model(x_seq, x_img)
            loss = criterion(logits, labels)

        if training:
            assert optimizer is not None
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        metrics.update(logits, labels, float(loss.detach().cpu()))
        preds = torch.argmax(logits, dim=1).detach().cpu().tolist()
        y_true = labels.detach().cpu().tolist()
        for idx, sample_id in enumerate(sample_ids):
            prediction_rows.append(
                {
                    "sample_id": int(sample_id),
                    "subject": str(subjects[idx]),
                    "session": str(sessions[idx]),
                    "trial_key": str(trial_keys[idx]),
                    "label": int(y_true[idx]),
                    "prediction": int(preds[idx]),
                }
            )

    return metrics.summary(), prediction_rows


def evaluate_dataset(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    criterion: torch.nn.Module,
    batch_size: int,
    num_workers: int,
) -> tuple[Dict[str, float], List[Dict[str, object]]]:
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    return _run_epoch(model=model, data_loader=loader, device=device, criterion=criterion)


def train_source_only(
    model: torch.nn.Module,
    train_dataset,
    val_dataset,
    device: torch.device,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    num_workers: int,
    patience: Optional[int],
    log_fn: Optional[Callable[[str], None]] = None,
    resume_checkpoint: Optional[str | Path] = None,
    resume_epoch: int = 0,
) -> EngineOutput:
    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    result_dir = output_path / "results"
    log_dir = output_path / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history: List[Dict[str, float]] = []
    history_path = log_dir / "train_history.csv"
    best_checkpoint = checkpoint_dir / "best.pt"
    last_checkpoint = checkpoint_dir / "last.pt"
    best_val_acc = float("-inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_source_val: Dict[str, float] = {}
    epochs_without_improve = 0
    log_fn = log_fn or _default_log_sink

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "train_precision",
        "train_recall",
        "train_f1",
        "source_val_loss",
        "source_val_accuracy",
        "source_val_precision",
        "source_val_recall",
        "source_val_f1",
        "is_best",
    ]

    existing_rows = _load_existing_history(history_path)
    if existing_rows:
        history = [
            {
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_accuracy": float(row["train_accuracy"]),
                "train_precision": float(row["train_precision"]),
                "train_recall": float(row["train_recall"]),
                "train_f1": float(row["train_f1"]),
                "source_val_loss": float(row["source_val_loss"]),
                "source_val_accuracy": float(row["source_val_accuracy"]),
                "source_val_precision": float(row["source_val_precision"]),
                "source_val_recall": float(row["source_val_recall"]),
                "source_val_f1": float(row["source_val_f1"]),
                "is_best": str(row["is_best"]).lower() == "true",
            }
            for row in existing_rows
        ]
        for row in history:
            acc = float(row["source_val_accuracy"])
            loss = float(row["source_val_loss"])
            if acc > best_val_acc or (acc == best_val_acc and loss < best_val_loss):
                best_val_acc = acc
                best_val_loss = loss
                best_epoch = int(row["epoch"])
                best_source_val = {
                    "loss": loss,
                    "accuracy": acc,
                    "precision": float(row["source_val_precision"]),
                    "recall": float(row["source_val_recall"]),
                    "f1": float(row["source_val_f1"]),
                }
    else:
        with history_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    if resume_checkpoint is not None:
        checkpoint = torch.load(str(resume_checkpoint), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if "best_source_val" in checkpoint and checkpoint["best_source_val"]:
            best_source_val = dict(checkpoint["best_source_val"])
            best_val_acc = float(best_source_val.get("accuracy", best_val_acc))
            best_val_loss = float(best_source_val.get("loss", best_val_loss))
        if "best_epoch" in checkpoint:
            best_epoch = int(checkpoint["best_epoch"])

    for epoch in range(int(resume_epoch) + 1, int(epochs) + 1):
        train_summary, _ = _run_epoch(
            model=model,
            data_loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
        )
        with torch.no_grad():
            val_summary, val_rows = _run_epoch(
                model=model,
                data_loader=val_loader,
                device=device,
                criterion=criterion,
            )

        is_better = (val_summary["accuracy"] > best_val_acc) or (
            val_summary["accuracy"] == best_val_acc and val_summary["loss"] < best_val_loss
        )
        if is_better:
            best_val_acc = float(val_summary["accuracy"])
            best_val_loss = float(val_summary["loss"])
            best_epoch = epoch
            best_source_val = dict(val_summary)
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_source_val": best_source_val,
                    "selection_metric": "source_val_accuracy_only",
                    "best_epoch": best_epoch,
                },
                best_checkpoint,
            )
            _save_prediction_rows(result_dir / "source_val_best_predictions.csv", val_rows)
            log_fn(
                "BEST UPDATE "
                f"epoch={epoch} "
                f"source_val_acc={best_val_acc:.6f} "
                f"source_val_loss={best_val_loss:.6f}"
            )
        else:
            epochs_without_improve += 1

        row = {
            "epoch": epoch,
            "train_loss": float(train_summary["loss"]),
            "train_accuracy": float(train_summary["accuracy"]),
            "train_precision": float(train_summary["precision"]),
            "train_recall": float(train_summary["recall"]),
            "train_f1": float(train_summary["f1"]),
            "source_val_loss": float(val_summary["loss"]),
            "source_val_accuracy": float(val_summary["accuracy"]),
            "source_val_precision": float(val_summary["precision"]),
            "source_val_recall": float(val_summary["recall"]),
            "source_val_f1": float(val_summary["f1"]),
            "is_best": bool(is_better),
        }
        history.append(row)
        with history_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_epoch": best_epoch,
                "best_source_val": best_source_val,
                "selection_metric": "source_val_accuracy_only",
            },
            last_checkpoint,
        )
        log_fn(
            f"Epoch {epoch}/{epochs} "
            f"train_loss={train_summary['loss']:.6f} "
            f"train_acc={train_summary['accuracy']:.4f} "
            f"val_loss={val_summary['loss']:.6f} "
            f"val_acc={val_summary['accuracy']:.4f} "
            f"best={is_better}"
        )

        if patience is not None and int(patience) > 0 and epochs_without_improve >= int(patience):
            log_fn(
                f"EARLY STOP epoch={epoch} patience={int(patience)} "
                f"best_epoch={best_epoch} best_source_val_acc={best_val_acc:.6f}"
            )
            break

    if best_epoch == 0:
        raise RuntimeError("Training finished without producing a best checkpoint")

    log_fn(
        f"TRAIN FINISHED epochs_completed={len(history)} "
        f"best_epoch={best_epoch} best_source_val_acc={best_val_acc:.6f}"
    )

    return EngineOutput(
        history=history,
        best_epoch=best_epoch,
        best_checkpoint=str(best_checkpoint),
        best_source_val=best_source_val,
    )

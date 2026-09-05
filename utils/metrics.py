# -*- coding: utf-8 -*-
"""Revision metrics for the strict DEAP within-subject nested-CV protocol.

Per docs/02_统一产物规范:
- balanced_accuracy == mean of per-class recall;
- majority_accuracy is computed on-site from the test labels, never from a paper constant.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def compute_class_metrics(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 2) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = int(y_true.size)
    if n == 0:
        raise ValueError("compute_class_metrics called with empty predictions")
    class_counts = np.bincount(y_true, minlength=num_classes)
    per_class: Dict[int, Dict[str, float]] = {}
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[c] = {"count": int(class_counts[c]), "precision": precision, "recall": recall, "f1": f1}
    present = [c for c in range(num_classes) if class_counts[c] > 0]
    macro_precision = float(np.mean([per_class[c]["precision"] for c in present]))
    macro_recall = float(np.mean([per_class[c]["recall"] for c in present]))
    macro_f1 = float(np.mean([per_class[c]["f1"] for c in present]))
    return {
        "n_samples": n,
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": macro_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "majority_accuracy": float(class_counts.max() / n),
        "class_counts": {str(c): int(class_counts[c]) for c in range(num_classes)},
        "per_class": per_class,
    }


def row_from_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "accuracy": round(m["accuracy"], 6),
        "balanced_accuracy": round(m["balanced_accuracy"], 6),
        "macro_precision": round(m["macro_precision"], 6),
        "macro_recall": round(m["macro_recall"], 6),
        "macro_f1": round(m["macro_f1"], 6),
        "majority_accuracy": round(m["majority_accuracy"], 6),
    }


PER_SUBJECT_COLUMNS = [
    "experiment", "dataset", "task", "target_access", "seed", "subject",
    "n_samples", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
    "macro_f1", "majority_accuracy",
]

SUMMARY_SEED_COLUMNS = [
    "experiment", "dataset", "task", "target_access", "seed",
    "n_subjects", "n_samples", "accuracy", "balanced_accuracy", "macro_precision",
    "macro_recall", "macro_f1", "majority_accuracy",
    "reporting_unit", "reporting_unit_count", "reporting_mean_accuracy", "reporting_sd_accuracy",
]


def write_per_subject_metrics(
    output_path: Path,
    experiment: str,
    dataset: str,
    task: str,
    target_access: str,
    seed: int,
    subject_metrics: Iterable[Dict[str, Any]],
) -> None:
    rows = []
    for m in subject_metrics:
        row = {
            "experiment": experiment,
            "dataset": dataset,
            "task": task,
            "target_access": target_access,
            "seed": int(seed),
            "subject": str(m["subject"]),
            "n_samples": int(m["n_samples"]),
        }
        row.update(row_from_metrics(m))
        rows.append(row)
    rows.sort(key=lambda r: str(r["subject"]))
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PER_SUBJECT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_seed(
    output_path: Path,
    experiment: str,
    dataset: str,
    task: str,
    target_access: str,
    seed: int,
    subject_metrics: Sequence[Dict[str, Any]],
    pooled_metrics: Dict[str, Any],
    reporting_metrics: Optional[Sequence[Dict[str, Any]]] = None,
    reporting_unit: str = "subject",
) -> None:
    units = list(reporting_metrics) if reporting_metrics is not None else list(subject_metrics)
    unit_accs = [float(m["accuracy"]) for m in units]
    row = {
        "experiment": experiment,
        "dataset": dataset,
        "task": task,
        "target_access": target_access,
        "seed": int(seed),
        "n_subjects": int(len(subject_metrics)),
        "n_samples": int(pooled_metrics["n_samples"]),
        "reporting_unit": str(reporting_unit),
        "reporting_unit_count": int(len(units)),
        "reporting_mean_accuracy": round(float(np.mean(unit_accs)), 6) if unit_accs else "",
        "reporting_sd_accuracy": round(float(np.std(unit_accs)), 6) if unit_accs else "",
    }
    row.update(row_from_metrics(pooled_metrics))
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_SEED_COLUMNS)
        writer.writeheader()
        writer.writerow(row)


def save_dataset_stats(output_path: Path, payload: Dict[str, Any]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

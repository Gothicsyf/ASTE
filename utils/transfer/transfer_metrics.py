from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch


@dataclass
class MetricAccumulator:
    losses: List[float] = field(default_factory=list)
    y_true: List[int] = field(default_factory=list)
    y_pred: List[int] = field(default_factory=list)

    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss_value: float) -> None:
        preds = torch.argmax(logits, dim=1)
        self.losses.append(float(loss_value))
        self.y_true.extend(targets.detach().cpu().tolist())
        self.y_pred.extend(preds.detach().cpu().tolist())

    def summary(self) -> Dict[str, float]:
        y_true = np.asarray(self.y_true, dtype=np.int64)
        y_pred = np.asarray(self.y_pred, dtype=np.int64)
        if y_true.size == 0:
            return {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
        precisions: List[float] = []
        recalls: List[float] = []
        f1s: List[float] = []
        for cls in classes:
            tp = float(np.sum((y_true == cls) & (y_pred == cls)))
            fp = float(np.sum((y_true != cls) & (y_pred == cls)))
            fn = float(np.sum((y_true == cls) & (y_pred != cls)))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
        return {
            "loss": float(np.mean(self.losses)) if self.losses else 0.0,
            "accuracy": float(np.mean(y_true == y_pred)),
            "precision": float(np.mean(precisions)),
            "recall": float(np.mean(recalls)),
            "f1": float(np.mean(f1s)),
        }

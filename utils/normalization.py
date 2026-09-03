# -*- coding: utf-8 -*-
"""SEED normalization fixed to train-only scope.

Reference implementation (reference/seed_model/main-indep.py) computed subject-wise
min/max over ALL samples of a subject (including val/test sessions) and applied
those stats on the fly. This module is the protocol-safe replacement: min/max
stats are computed ONLY from the index set handed in (inner-train of a fold),
and the same formula (min / (max - min + 1e-6), per channel) is applied.

Formula match: reference computes f_min via img.amin(dim=(0,2,3), keepdim=True)
and t_min via seq.amin(dim=(0,2), keepdim=True), then stores
f_range = (f_max - f_min) + 1e-6, t_range = (t_max - t_min) + 1e-6.
"""
from __future__ import annotations

import numpy as np
import torch

EPS = 1e-6


def compute_minmax_stats(
    img: torch.Tensor,
    seq: torch.Tensor,
    indices: np.ndarray,
    chunk_size: int = 4096,
) -> dict:
    """Compute per-channel min/max over the given index set only.

    Returns dict with f_min [1,5,1,1], f_range [1,5,1,1], t_min [1,62,1],
    t_range [1,62,1] (same tensor shapes as the reference norm_stats entries).
    """
    idx = np.asarray(indices, dtype=np.int64)
    if img is not None:
        sel = img.index_select(0, torch.as_tensor(idx, dtype=torch.long))
        f_min = sel.amin(dim=(0, 2, 3), keepdim=True)
        f_max = sel.amax(dim=(0, 2, 3), keepdim=True)
    else:
        f_min = f_max = None
    if seq is not None:
        sel = seq.index_select(0, torch.as_tensor(idx, dtype=torch.long))
        t_min = sel.amin(dim=(0, 2), keepdim=True)
        t_max = sel.amax(dim=(0, 2), keepdim=True)
    else:
        t_min = t_max = None
    return {
        "f_min": f_min,
        "f_range": (f_max - f_min) + EPS if f_min is not None else None,
        "t_min": t_min,
        "t_range": (t_max - t_min) + EPS if t_min is not None else None,
    }


def normalize_img(img: torch.Tensor, stats: dict) -> torch.Tensor:
    """img [C,H,W] (or [N,C,H,W]) -> (img - f_min) / f_range, per channel."""
    if stats["f_min"] is None:
        return img
    return (img - stats["f_min"].view(-1, 1, 1)) / stats["f_range"].view(-1, 1, 1)


def normalize_seq(seq: torch.Tensor, stats: dict) -> torch.Tensor:
    """seq [C,T] (or [N,C,T]) -> (seq - t_min) / t_range, per channel."""
    if stats["t_min"] is None:
        return seq
    return (seq - stats["t_min"].view(-1, 1)) / stats["t_range"].view(-1, 1)


class TrainOnlyNormalizer:
    """Stats computed from a fixed index set (inner-train only); applied to any sample."""

    def __init__(self, img: torch.Tensor, seq: torch.Tensor, train_indices: np.ndarray):
        self.train_indices = np.asarray(train_indices, dtype=np.int64)
        self.stats = compute_minmax_stats(img, seq, self.train_indices)

    def apply(self, img: torch.Tensor, seq: torch.Tensor):
        return normalize_img(img, self.stats), normalize_seq(seq, self.stats)

    def stats_summary(self) -> dict:
        def _bounds(t: torch.Tensor) -> str:
            return [round(float(v), 6) for v in t.view(-1).tolist()]

        return {
            "n_stats_source_samples": int(self.train_indices.size),
            "f_min": _bounds(self.stats["f_min"]),
            "f_range": _bounds(self.stats["f_range"]),
            "t_min": _bounds(self.stats["t_min"]),
            "t_range": _bounds(self.stats["t_range"]),
        }

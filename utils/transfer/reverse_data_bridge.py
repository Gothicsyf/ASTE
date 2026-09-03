"""Reverse data bridge: SEED (source) → DEAP (target).

SEED: time [N, 62, 200], freq [N, 5, 32, 32], labels {0,1,2}
DEAP: time [N, 32, 128], freq [N, 5, 32, 32], labels {0,1,2,3}

Source: SEED [62,200] → select 32 shared DEAP channels → resample 200→128 → z-score
Target: DEAP [32,128] → already aligned → direct z-score (no channel selection)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from utils.transfer.data_bridge import (
    DatasetBundle,
    _build_channel_mapping,
    _compute_channel_time_stats,
    _load_pt,
    _resolve_source_subject_split,
    _select_subject_indices,
    _take_strings,
    _zscore,
    _zscore_with_optional_clip,
    _counts,
    decode_deap_valence,
    map_seed_binary,
    SEED_CHANNELS_62,
)


class _SeedSourceDataset(Dataset):
    """Source dataset for SEED→DEAP: SEED time [62,200] → [32,128] via ch select + resample."""
    def __init__(
        self,
        time_windows: torch.Tensor,
        freq_imgs: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        trial_keys: Sequence[object],
        subjects: Sequence[object],
        sessions: Sequence[object],
        time_mean: torch.Tensor,
        time_std: torch.Tensor,
        freq_mean: torch.Tensor,
        freq_std: torch.Tensor,
        seed_channel_indices: Sequence[int],
        target_time_len: int = 128,
        noise_std: float = 0.0,
        zscore_clip: Optional[float] = None,
        label_weight_map: Optional[Dict[int, float]] = None,
        raw_labels: Optional[torch.Tensor] = None,
    ):
        self.time_windows = time_windows
        self.freq_imgs = freq_imgs
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.trial_keys = _take_strings(trial_keys, self.indices)
        self.subjects = _take_strings(subjects, self.indices)
        self.sessions = _take_strings(sessions, self.indices)
        self.sample_ids = [int(i) for i in self.indices.tolist()]
        self.seed_channel_indices = torch.as_tensor(seed_channel_indices, dtype=torch.long)
        self.target_time_len = int(target_time_len)
        self.time_mean = time_mean.float()
        self.time_std = time_std.float()
        self.freq_mean = freq_mean.float()
        self.freq_std = freq_std.float()
        self.noise_std = float(noise_std)
        self.zscore_clip = None if zscore_clip is None else float(zscore_clip)
        self.raw_labels = raw_labels.long() if raw_labels is not None else None
        self.label_weight_map = {int(k): float(v) for k, v in (label_weight_map or {}).items()}

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int):
        raw_index = int(self.indices[item])
        # Time: channel selection + resample
        x_seq = self.time_windows[raw_index].float()
        x_seq = x_seq.index_select(0, self.seed_channel_indices)
        if x_seq.shape[-1] != self.target_time_len:
            x_seq = F.interpolate(x_seq.unsqueeze(0), size=self.target_time_len, mode="linear", align_corners=False).squeeze(0)
        x_seq = _zscore_with_optional_clip(x_seq, self.time_mean.squeeze(0), self.time_std.squeeze(0), self.zscore_clip)
        # Freq
        x_img = self.freq_imgs[raw_index].float()
        x_img = _zscore_with_optional_clip(x_img, self.freq_mean.squeeze(0), self.freq_std.squeeze(0), self.zscore_clip)
        # Noise
        if self.noise_std > 0.0:
            x_seq = x_seq + torch.randn_like(x_seq) * self.noise_std
            x_img = x_img + torch.randn_like(x_img) * self.noise_std
        raw_label_val = int(self.raw_labels[raw_index].item()) if self.raw_labels is not None else int(self.labels[raw_index].item())
        label = int(self.labels[raw_index].item())
        sample_weight = self.label_weight_map.get(raw_label_val, 1.0) if hasattr(self, 'label_weight_map') and self.label_weight_map else 1.0
        return (
            x_seq, x_img, label, sample_weight, label,
            self.sample_ids[item], self.trial_keys[item], self.subjects[item], self.sessions[item],
        )


class _DeapTargetDataset(Dataset):
    """Target dataset for SEED→DEAP: DEAP time [32,128] — already aligned, direct read."""
    def __init__(
        self,
        time_windows: torch.Tensor,
        freq_imgs: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        trial_keys: Sequence[object],
        subjects: Sequence[object],
        sessions: Sequence[object],
        time_mean: torch.Tensor,
        time_std: torch.Tensor,
        freq_mean: torch.Tensor,
        freq_std: torch.Tensor,
        target_zscore_clip: Optional[float] = None,
    ):
        self.time_windows = time_windows
        self.freq_imgs = freq_imgs
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.trial_keys = _take_strings(trial_keys, self.indices)
        self.subjects = _take_strings(subjects, self.indices)
        self.sessions = _take_strings(sessions, self.indices)
        self.sample_ids = [int(i) for i in self.indices.tolist()]
        self.time_mean = time_mean.float()
        self.time_std = time_std.float()
        self.freq_mean = freq_mean.float()
        self.freq_std = freq_std.float()
        self.target_zscore_clip = None if target_zscore_clip is None else float(target_zscore_clip)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int):
        raw_index = int(self.indices[item])
        x_seq = self.time_windows[raw_index].float()
        x_seq = _zscore_with_optional_clip(x_seq, self.time_mean.squeeze(0), self.time_std.squeeze(0), self.target_zscore_clip)
        x_img = self.freq_imgs[raw_index].float()
        x_img = _zscore_with_optional_clip(x_img, self.freq_mean.squeeze(0), self.freq_std.squeeze(0), self.target_zscore_clip)
        label = int(self.labels[raw_index].item())
        return x_seq, x_img, label, self.sample_ids[item], self.trial_keys[item], self.subjects[item], self.sessions[item]


def build_reverse_datasets(
    seed_pt_path: str | Path,
    deap_pt_path: str | Path,
    source_subjects: Sequence[str],
    val_ratio: float,
    split_seed: int,
    train_noise_std: float = 0.0,
    source_train_subjects: Optional[Sequence[str]] = None,
    source_val_subjects: Optional[Sequence[str]] = None,
    source_train_max_samples: Optional[int] = None,
    source_val_max_samples: Optional[int] = None,
    target_eval_max_samples: Optional[int] = None,
    target_time_len: int = 128,
    target_norm_mode: str = "source_stats",
    target_zscore_clip: Optional[float] = None,
    source_zscore_clip: Optional[float] = None,
    source_exclude_raw_labels: Optional[Sequence[int]] = None,
    source_label_mapping_mode: str = "default",
    source_label_weight_map: Optional[Dict[int, float]] = None,
    source_class_weight_alpha: Optional[float] = None,
) -> DatasetBundle:
    """Build datasets for SEED (source) → DEAP (target) reverse direction."""
    seed = _load_pt(seed_pt_path)
    deap = _load_pt(deap_pt_path)

    # Validate shapes
    assert tuple(seed["freq_imgs"].shape[1:]) == (5, 32, 32), f"SEED freq: {seed['freq_imgs'].shape}"
    assert tuple(seed["time_windows"].shape[1:]) == (62, 200), f"SEED time: {seed['time_windows'].shape}"
    assert tuple(deap["freq_imgs"].shape[1:]) == (5, 32, 32), f"DEAP freq: {deap['freq_imgs'].shape}"
    assert tuple(deap["time_windows"].shape[1:]) == (32, 128), f"DEAP time: {deap['time_windows'].shape}"

    # Channel mapping: DEAP 32 ch → indices in SEED 62 ch
    deap_channels = list(deap["channel_names"])
    shared_channels, seed_channel_indices = _build_channel_mapping(deap_channels)

    # Subject split (SEED subjects)
    train_subjects, val_subjects = _resolve_source_subject_split(
        source_subjects=source_subjects, val_ratio=val_ratio, split_seed=split_seed,
        source_train_subjects=source_train_subjects, source_val_subjects=source_val_subjects,
    )

    # Source (SEED) raw labels for filtering
    seed_raw_labels = seed["freq_labels"].long()
    # Source (SEED) binary labels
    if source_label_mapping_mode == "neutral_to_positive":
        seed_labels = (seed_raw_labels >= 1).long()
    else:
        seed_labels = map_seed_binary(seed["freq_labels"])

    train_indices = _select_subject_indices(seed["freq_subjects"], train_subjects)
    val_indices = _select_subject_indices(seed["freq_subjects"], val_subjects)
    if train_indices.size == 0 or val_indices.size == 0:
        raise ValueError("SEED source train/val split produced an empty subset")
    if source_train_max_samples is not None:
        train_indices = train_indices[:int(source_train_max_samples)]
    if source_val_max_samples is not None:
        val_indices = val_indices[:int(source_val_max_samples)]
    # Alpha-smoothed class weight (overrides label_weight_map if set)
    if source_class_weight_alpha is not None and source_class_weight_alpha > 0.0:
        n0 = int(np.sum(seed_labels[train_indices].numpy() == 0))
        n1 = int(np.sum(seed_labels[train_indices].numpy() == 1))
        n_total = n0 + n1
        w0_base = n_total / (2.0 * max(n0, 1))
        w1_base = n_total / (2.0 * max(n1, 1))
        alpha = float(source_class_weight_alpha)
        w0 = w0_base ** alpha
        w1 = w1_base ** alpha
        mean_w = (n0 * w0 + n1 * w1) / float(n_total)
        w0_norm = w0 / mean_w
        w1_norm = w1 / mean_w
        raw_to_binary = {0: 0, 1: 0, 2: 1}
        # Map raw labels to class weights
        source_label_weight_map = {}
        for raw_val, bin_val in raw_to_binary.items():
            source_label_weight_map[raw_val] = w0_norm if bin_val == 0 else w1_norm
    # Source raw label filtering (e.g., remove neutral)
    if source_exclude_raw_labels:
        exclude = [int(x) for x in source_exclude_raw_labels]
        train_mask = ~np.isin(seed_raw_labels[train_indices].cpu().numpy(), exclude)
        train_indices = train_indices[train_mask]
        val_mask = ~np.isin(seed_raw_labels[val_indices].cpu().numpy(), exclude)
        val_indices = val_indices[val_mask]

    # Compute stats on SEED source train
    time_mean_full, time_std_full = _compute_channel_time_stats(seed["time_windows"], train_indices, reduce_dims=(0, 2))
    freq_mean, freq_std = _compute_channel_time_stats(seed["freq_imgs"], train_indices, reduce_dims=(0, 2, 3))

    # Select channels from time stats (reduce_dims keeps [1,62,1], index_select on dim 1)
    seed_ch = torch.as_tensor(seed_channel_indices, dtype=torch.long)
    source_time_mean = time_mean_full.index_select(1, seed_ch)  # [1,62,1] → [1,32,1]
    source_time_std = time_std_full.index_select(1, seed_ch)

    # Source datasets
    train_dataset = _SeedSourceDataset(
        time_windows=seed["time_windows"], freq_imgs=seed["freq_imgs"], labels=seed_labels,
        indices=train_indices, trial_keys=seed["freq_trial_keys"],
        subjects=seed["freq_subjects"], sessions=seed["freq_sessions"],
        time_mean=source_time_mean, time_std=source_time_std,
        freq_mean=freq_mean, freq_std=freq_std,
        seed_channel_indices=seed_channel_indices, target_time_len=target_time_len, noise_std=train_noise_std,
        zscore_clip=source_zscore_clip,
        label_weight_map=source_label_weight_map,
        raw_labels=seed_raw_labels,
    )
    val_dataset = _SeedSourceDataset(
        time_windows=seed["time_windows"], freq_imgs=seed["freq_imgs"], labels=seed_labels,
        indices=val_indices, trial_keys=seed["freq_trial_keys"],
        subjects=seed["freq_subjects"], sessions=seed["freq_sessions"],
        time_mean=source_time_mean, time_std=source_time_std,
        freq_mean=freq_mean, freq_std=freq_std,
        seed_channel_indices=seed_channel_indices, target_time_len=target_time_len, noise_std=0.0,
        zscore_clip=source_zscore_clip,
        label_weight_map=source_label_weight_map,
        raw_labels=seed_raw_labels,
    )

    # Target (DEAP) labels: raw ≥ 2 → 1, raw < 2 → 0
    target_labels = decode_deap_valence(deap["freq_labels"])
    target_indices = np.arange(len(deap["freq_subjects"]), dtype=np.int64)
    if target_eval_max_samples is not None:
        target_indices = target_indices[:int(target_eval_max_samples)]

    # Target normalization stats
    norm_mode = str(target_norm_mode)
    _use_time_self = norm_mode in ("target_unlabeled_self", "target_time_self", "target_both_self")
    _use_freq_self = norm_mode in ("target_unlabeled_self", "target_freq_self", "target_both_self")
    if _use_time_self:
        target_time_mean, target_time_std = _compute_channel_time_stats(deap["time_windows"], target_indices, reduce_dims=(0, 2))
    else:
        target_time_mean, target_time_std = source_time_mean, source_time_std
    if _use_freq_self:
        target_freq_mean, target_freq_std = _compute_channel_time_stats(deap["freq_imgs"], target_indices, reduce_dims=(0, 2, 3))
    else:
        target_freq_mean, target_freq_std = freq_mean, freq_std

    target_dataset = _DeapTargetDataset(
        time_windows=deap["time_windows"], freq_imgs=deap["freq_imgs"], labels=target_labels,
        indices=target_indices, trial_keys=deap["freq_trial_keys"],
        subjects=deap["freq_subjects"], sessions=deap["freq_sessions"],
        time_mean=target_time_mean, time_std=target_time_std,
        freq_mean=target_freq_mean, freq_std=target_freq_std,
        target_zscore_clip=target_zscore_clip,
    )

    source_resample_applied = (target_time_len != int(seed["time_windows"].shape[-1]))
    stats: Dict[str, object] = {
        "source_dataset": "SEED", "target_dataset": "DEAP",
        "source_train_subjects": train_subjects, "source_val_subjects": val_subjects,
        "source_train_samples": len(train_dataset), "source_val_samples": len(val_dataset),
        "target_eval_subject_count": len(set(_take_strings(deap["freq_subjects"], target_indices))),
        "target_eval_samples": len(target_dataset),
        "source_train_label_counts": _counts([seed_labels[int(i)].item() for i in train_indices.tolist()]),
        "source_val_label_counts": _counts([seed_labels[int(i)].item() for i in val_indices.tolist()]),
        "target_eval_label_counts": _counts([target_labels[int(i)].item() for i in target_indices.tolist()]),
        "deap_channel_names": [str(x) for x in deap_channels],
        "shared_channels_in_deap_order": [str(x) for x in shared_channels],
        "seed_channel_indices_for_deap_order": [int(x) for x in seed_channel_indices],
        "source_label_rule": "SEED negative(0)+neutral(1)->0, positive(2)->1",
        "target_label_rule": "DEAP raw_label >= 2 -> 1 else 0",
        "time_alignment": {
            "source_raw_time_shape": [62, 200], "source_aligned_time_shape": [32, target_time_len],
            "target_raw_time_shape": [32, 128], "target_aligned_time_shape": [32, 128],
            "source_channel_mapping_rule": "SEED 62ch -> select 32 shared DEAP channels -> reorder to DEAP order",
            "target_channel_mapping_rule": "DEAP 32ch used directly (already aligned)",
            "source_resample_applied": source_resample_applied, "target_resample_applied": False,
        },
        "freq_alignment": {
            "freq_shape_source": [5, 32, 32], "freq_shape_target": [5, 32, 32],
            "strategy": "use native shared 5x32x32 frequency maps directly",
        },
        "source_zscore_clip": source_zscore_clip,
        "target_normalization": {
            "target_norm_mode": target_norm_mode, "target_zscore_clip": target_zscore_clip,
            "target_time_stats_source": "target_unlabeled_self" if _use_time_self else "source_train (SEED, channel-selected)",
            "target_freq_stats_source": "target_unlabeled_self" if _use_freq_self else "source_train (SEED)",
        },
        "target_true_labels_used_for_training": False,
        "target_true_labels_used_for_selection": False,
        "target_true_labels_used_for_best_checkpoint": False,
        "target_true_labels_used_only_for_posthoc_evaluation": True,
    }
    # Label stats for neutral treatment reporting
    raw_unique = torch.unique(seed_raw_labels).tolist()
    stats["source_raw_label_counts"] = {int(k): int(v) for k, v in zip(*torch.unique(seed_raw_labels, return_counts=True))}
    stats["source_binary_counts"] = {int(k): int(v) for k, v in zip(*torch.unique(seed_labels, return_counts=True))}
    stats["source_label_mapping_mode"] = source_label_mapping_mode
    stats["source_exclude_raw_labels"] = [int(x) for x in (source_exclude_raw_labels or [])]
    stats["source_label_weight_map"] = {int(k): float(v) for k, v in (source_label_weight_map or {}).items()}
    # Class weight alpha stats
    if source_class_weight_alpha is not None and source_class_weight_alpha > 0.0:
        stats["source_class_weight_alpha"] = float(source_class_weight_alpha)
        if source_label_weight_map:
            bin_w0 = source_label_weight_map.get(0, 1.0)
            bin_w1 = source_label_weight_map.get(2, 1.0)
            stats["source_class_weight_0"] = bin_w0
            stats["source_class_weight_1"] = bin_w1
            stats["class_weight_normalized"] = True
    return DatasetBundle(train_dataset=train_dataset, val_dataset=val_dataset, target_dataset=target_dataset, stats=stats)

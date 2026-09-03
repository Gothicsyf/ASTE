from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


SEED_CHANNELS_62 = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ",
    "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ", "PO4",
    "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]


def decode_deap_valence(raw_labels: torch.Tensor) -> torch.Tensor:
    return (raw_labels.long() >= 2).long()


def map_seed_binary(raw_labels: torch.Tensor) -> torch.Tensor:
    return (raw_labels.long() == 2).long()


@dataclass
class DatasetBundle:
    train_dataset: Dataset
    val_dataset: Dataset
    target_dataset: Dataset
    stats: Dict[str, object]


def _load_pt(path: str | Path) -> Dict[str, object]:
    return torch.load(str(path), map_location="cpu")


def _zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / (std + 1e-6)


def _zscore_with_optional_clip(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    clip_value: Optional[float] = None,
) -> torch.Tensor:
    out = _zscore(x, mean, std)
    if clip_value is not None:
        bound = float(clip_value)
        out = torch.clamp(out, min=-bound, max=bound)
    return out


def _quantile_summary(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "q25": 0.0,
            "q50": 0.0,
            "q75": 0.0,
        }
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q50": float(np.quantile(arr, 0.50)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def _compute_linear_distance_weights(
    raw_labels: torch.Tensor,
    threshold: float,
    min_weight: float,
    max_weight: float = 1.0,
) -> torch.Tensor:
    raw = raw_labels.float()
    distance = torch.abs(raw - float(threshold))
    dmin = float(distance.min().item())
    dmax = float(distance.max().item())
    if dmax <= dmin + 1e-12:
        return torch.full_like(raw, float(max_weight))
    normalized = (distance - dmin) / (dmax - dmin)
    return float(min_weight) + normalized * (float(max_weight) - float(min_weight))


def _compute_classwise_constant_weights(
    raw_labels: torch.Tensor,
    label_to_weight: Dict[int, float],
    default_weight: float = 1.0,
) -> torch.Tensor:
    weights = torch.full_like(raw_labels, float(default_weight), dtype=torch.float32)
    for raw_label, weight in label_to_weight.items():
        weights = torch.where(raw_labels.long() == int(raw_label), torch.full_like(weights, float(weight)), weights)
    return weights


def _compute_per_feature_mean_var(
    tensor: torch.Tensor,
    indices: np.ndarray,
    chunk_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sum_tensor = None
    sum_sq_tensor = None
    total_count = 0
    for start in range(0, int(indices.size), int(chunk_size)):
        chunk_indices = indices[start:start + chunk_size]
        chunk = tensor[chunk_indices].float()
        chunk_sum = chunk.sum(dim=0, keepdim=True)
        chunk_sq = (chunk * chunk).sum(dim=0, keepdim=True)
        if sum_tensor is None:
            sum_tensor = chunk_sum
            sum_sq_tensor = chunk_sq
        else:
            sum_tensor = sum_tensor + chunk_sum
            sum_sq_tensor = sum_sq_tensor + chunk_sq
        total_count += int(chunk.shape[0])
    if sum_tensor is None or sum_sq_tensor is None or total_count == 0:
        raise ValueError("Cannot compute per-feature statistics on empty indices")
    mean = sum_tensor / float(total_count)
    var = (sum_sq_tensor / float(total_count)) - (mean * mean)
    var = torch.clamp(var, min=1e-12)
    return mean, var


def _compute_bandwise_coral_lite_affine(
    source_freq: torch.Tensor,
    source_indices: np.ndarray,
    target_freq: torch.Tensor,
    target_indices: np.ndarray,
    shrinkage: float,
    eps: float,
) -> Dict[str, object]:
    source_mean, source_var = _compute_per_feature_mean_var(source_freq, source_indices)
    target_mean, target_var = _compute_per_feature_mean_var(target_freq, target_indices)
    band_source_var_mean = source_var.mean(dim=(2, 3), keepdim=True)
    band_target_var_mean = target_var.mean(dim=(2, 3), keepdim=True)
    shrinkage = float(shrinkage)
    eps = float(eps)
    source_var_shrunk = (1.0 - shrinkage) * source_var + shrinkage * band_source_var_mean
    target_var_shrunk = (1.0 - shrinkage) * target_var + shrinkage * band_target_var_mean
    scale = torch.sqrt(source_var_shrunk + eps) / torch.sqrt(target_var_shrunk + eps)
    bias = source_mean - scale * target_mean

    transformed_target_mean = target_mean * scale + bias
    transformed_target_var = target_var * (scale * scale)
    mean_gap_before = float(torch.sqrt(torch.mean((source_mean - target_mean) ** 2)).item())
    mean_gap_after = float(torch.sqrt(torch.mean((source_mean - transformed_target_mean) ** 2)).item())
    cov_gap_before = float(torch.sqrt(torch.mean((source_var_shrunk - target_var_shrunk) ** 2)).item())
    cov_gap_after = float(torch.sqrt(torch.mean((source_var_shrunk - transformed_target_var) ** 2)).item())
    return {
        "scale": scale.float(),
        "bias": bias.float(),
        "source_mean": source_mean.float(),
        "target_mean": target_mean.float(),
        "source_var": source_var_shrunk.float(),
        "target_var": target_var_shrunk.float(),
        "mean_gap_before": mean_gap_before,
        "mean_gap_after": mean_gap_after,
        "cov_gap_before": cov_gap_before,
        "cov_gap_after": cov_gap_after,
        "shrinkage": shrinkage,
        "eps": eps,
    }


def _subject_list(values: Sequence[object]) -> List[str]:
    return [str(v).zfill(2) for v in values]


def _take_strings(values: Sequence[object], indices: Sequence[int]) -> List[str]:
    return [str(values[int(i)]) for i in indices]


def _counts(labels: Iterable[int]) -> Dict[int, int]:
    arr = np.asarray(list(labels), dtype=np.int64)
    uniq, cnt = np.unique(arr, return_counts=True)
    return {int(k): int(v) for k, v in zip(uniq.tolist(), cnt.tolist())}


def _resolve_source_subject_split(
    source_subjects: Sequence[str],
    val_ratio: float,
    split_seed: int,
    source_train_subjects: Optional[Sequence[str]] = None,
    source_val_subjects: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    if source_train_subjects or source_val_subjects:
        train_subjects = _subject_list(source_train_subjects or [])
        val_subjects = _subject_list(source_val_subjects or [])
        if not train_subjects or not val_subjects:
            raise ValueError("Explicit source_train_subjects and source_val_subjects must both be non-empty")
        if set(train_subjects) & set(val_subjects):
            raise ValueError("source_train_subjects and source_val_subjects must be disjoint")
        return train_subjects, val_subjects

    unique_subjects = _subject_list(source_subjects)
    if len(unique_subjects) < 2:
        raise ValueError("At least two DEAP subjects are required for explicit train/val split")
    rng = np.random.default_rng(int(split_seed))
    shuffled = np.asarray(unique_subjects, dtype=object)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * float(val_ratio))))
    val_count = min(val_count, len(shuffled) - 1)
    val_subjects = sorted(shuffled[:val_count].tolist())
    train_subjects = sorted(shuffled[val_count:].tolist())
    return train_subjects, val_subjects


def _select_subject_indices(all_subjects: Sequence[object], selected_subjects: Sequence[str]) -> np.ndarray:
    wanted = set(_subject_list(selected_subjects))
    normalized = np.asarray(_subject_list(all_subjects), dtype=object)
    return np.where(np.isin(normalized, list(wanted)))[0].astype(np.int64)


def _build_channel_mapping(deap_channel_names: Sequence[str]) -> Tuple[List[str], List[int]]:
    seed_lookup = {name.upper(): idx for idx, name in enumerate(SEED_CHANNELS_62)}
    shared_channels: List[str] = []
    seed_indices: List[int] = []
    for channel in deap_channel_names:
        key = str(channel).upper()
        if key not in seed_lookup:
            raise KeyError(f"SEED 62-channel order is missing DEAP channel {channel!r}")
        shared_channels.append(str(channel))
        seed_indices.append(int(seed_lookup[key]))
    return shared_channels, seed_indices


def _collect_target_filter_metadata(
    subjects: Sequence[object],
    sessions: Sequence[object],
    target_filter_mode: str,
    target_filter_value: object,
) -> Tuple[np.ndarray, Dict[str, object]]:
    per_subject_sessions: Dict[str, List[str]] = defaultdict(list)
    for subject, session in zip(subjects, sessions):
        per_subject_sessions[str(subject)].append(str(session))

    subject_session_to_ordinal: Dict[Tuple[str, str], int] = {}
    examples: Dict[str, Dict[str, int]] = {}
    for subject, raw_sessions in per_subject_sessions.items():
        unique_sessions = sorted(set(raw_sessions))
        mapping = {session: idx + 1 for idx, session in enumerate(unique_sessions)}
        examples[subject] = mapping
        for session, ordinal in mapping.items():
            subject_session_to_ordinal[(subject, session)] = ordinal

    if target_filter_mode == "all":
        mask = np.ones(len(sessions), dtype=bool)
        exact_dates = sorted(set(str(x) for x in sessions))
        ordinals = []
    elif target_filter_mode.startswith("session_ordinal_"):
        requested_ordinal = int(target_filter_value)
        mask = np.asarray(
            [
                subject_session_to_ordinal[(str(subject), str(session))] == requested_ordinal
                for subject, session in zip(subjects, sessions)
            ],
            dtype=bool,
        )
        exact_dates = sorted(
            {
                str(session)
                for subject, session in zip(subjects, sessions)
                if subject_session_to_ordinal[(str(subject), str(session))] == requested_ordinal
            }
        )
        ordinals = [requested_ordinal]
    else:
        exact_date = str(target_filter_value)
        mask = np.asarray([str(session) == exact_date for session in sessions], dtype=bool)
        exact_dates = [exact_date]
        ordinals = sorted(
            {
                subject_session_to_ordinal[(str(subject), str(session))]
                for subject, session in zip(subjects, sessions)
                if str(session) == exact_date
            }
        )

    selected_indices = np.where(mask)[0].astype(np.int64)
    if selected_indices.size == 0:
        raise ValueError(
            f"No SEED target samples found for target_filter_mode={target_filter_mode}, "
            f"target_filter_value={target_filter_value}"
        )

    filtered_ordinals = [
        int(subject_session_to_ordinal[(str(subjects[int(i)]), str(sessions[int(i)]))])
        for i in selected_indices.tolist()
    ]
    metadata = {
        "target_filter_mode": str(target_filter_mode),
        "target_filter_value": target_filter_value,
        "target_exact_dates_selected": exact_dates,
        "target_session_ordinals_selected": ordinals,
        "target_session_ordinal_rule": (
            "Per subject, sort unique session date strings ascending and assign ordinals 1..N."
        ),
        "target_subject_session_ordinal_examples": {
            subject: mapping
            for subject, mapping in sorted(examples.items(), key=lambda item: item[0])[:5]
        },
        "target_filtered_session_ordinals_counts": _counts(filtered_ordinals),
    }
    return selected_indices, metadata


def _compute_channel_time_stats(
    tensor: torch.Tensor,
    indices: np.ndarray,
    reduce_dims: Tuple[int, ...],
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sum_tensor = None
    sum_sq_tensor = None
    total_count = 0

    for start in range(0, int(indices.size), int(chunk_size)):
        chunk_indices = indices[start:start + chunk_size]
        chunk = tensor[chunk_indices].float()
        chunk_sum = chunk.sum(dim=reduce_dims, keepdim=True)
        chunk_sq = (chunk * chunk).sum(dim=reduce_dims, keepdim=True)
        if sum_tensor is None:
            sum_tensor = chunk_sum
            sum_sq_tensor = chunk_sq
        else:
            sum_tensor = sum_tensor + chunk_sum
            sum_sq_tensor = sum_sq_tensor + chunk_sq
        chunk_count = chunk.numel() // int(np.prod([chunk.shape[d] for d in range(len(chunk.shape)) if d not in reduce_dims]))
        total_count += int(chunk_count)

    if sum_tensor is None or sum_sq_tensor is None or total_count == 0:
        raise ValueError("Cannot compute normalization statistics on empty source train split")

    mean = sum_tensor / float(total_count)
    var = (sum_sq_tensor / float(total_count)) - (mean * mean)
    var = torch.clamp(var, min=1e-12)
    std = torch.sqrt(var)
    return mean, std


class _BaseDataset(Dataset):
    def __init__(
        self,
        freq_imgs: torch.Tensor,
        labels: torch.Tensor,
        indices: np.ndarray,
        trial_keys: Sequence[object],
        subjects: Sequence[object],
        sessions: Sequence[object],
        freq_mean: torch.Tensor,
        freq_std: torch.Tensor,
        noise_std: float = 0.0,
    ) -> None:
        self.freq_imgs = freq_imgs
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.trial_keys = _take_strings(trial_keys, self.indices)
        self.subjects = _take_strings(subjects, self.indices)
        self.sessions = _take_strings(sessions, self.indices)
        self.sample_ids = [int(i) for i in self.indices.tolist()]
        self.freq_mean = freq_mean.float()
        self.freq_std = freq_std.float()
        self.noise_std = float(noise_std)

    def __len__(self) -> int:
        return int(self.indices.size)

    def _get_freq(self, raw_index: int) -> torch.Tensor:
        x_img = self.freq_imgs[raw_index].float()
        x_img = _zscore(x_img, self.freq_mean.squeeze(0), self.freq_std.squeeze(0))
        return x_img


class SourceDataset(_BaseDataset):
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
        noise_std: float = 0.0,
        raw_labels: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(freq_imgs, labels, indices, trial_keys, subjects, sessions, freq_mean, freq_std, noise_std)
        self.time_windows = time_windows
        self.time_mean = time_mean.float()
        self.time_std = time_std.float()
        self.raw_labels = None if raw_labels is None else raw_labels.long()
        self.sample_weights = None if sample_weights is None else sample_weights.float()

    def __getitem__(self, item: int):
        raw_index = int(self.indices[item])
        x_seq = self.time_windows[raw_index].float()
        x_seq = _zscore(x_seq, self.time_mean.squeeze(0), self.time_std.squeeze(0))
        x_img = self._get_freq(raw_index)
        if self.noise_std > 0.0:
            x_seq = x_seq + torch.randn_like(x_seq) * self.noise_std
            x_img = x_img + torch.randn_like(x_img) * self.noise_std
        label = int(self.labels[raw_index].item())
        sample_weight = 1.0 if self.sample_weights is None else float(self.sample_weights[raw_index].item())
        raw_label = label if self.raw_labels is None else int(self.raw_labels[raw_index].item())
        return (
            x_seq,
            x_img,
            label,
            sample_weight,
            raw_label,
            self.sample_ids[item],
            self.trial_keys[item],
            self.subjects[item],
            self.sessions[item],
        )


class TargetDataset(_BaseDataset):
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
        target_time_len: int,
        target_zscore_clip: Optional[float] = None,
        freq_alignment_scale: Optional[torch.Tensor] = None,
        freq_alignment_bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(freq_imgs, labels, indices, trial_keys, subjects, sessions, freq_mean, freq_std, noise_std=0.0)
        self.time_windows = time_windows
        self.time_mean = time_mean.float()
        self.time_std = time_std.float()
        self.seed_channel_indices = torch.as_tensor(seed_channel_indices, dtype=torch.long)
        self.target_time_len = int(target_time_len)
        self.target_zscore_clip = None if target_zscore_clip is None else float(target_zscore_clip)
        self.freq_alignment_scale = None if freq_alignment_scale is None else freq_alignment_scale.float()
        self.freq_alignment_bias = None if freq_alignment_bias is None else freq_alignment_bias.float()
        self._position_by_raw = {int(raw): idx for idx, raw in enumerate(self.indices.tolist())}
        self.residual_transfer_active = False
        self.residual_shift_class = np.full(self.indices.shape, fill_value=-1, dtype=np.int64)
        self.residual_delta_by_class: Dict[int, torch.Tensor] = {}
        self.residual_metadata: Dict[str, object] = {}

    def _apply_freq_alignment(self, x_img: torch.Tensor) -> torch.Tensor:
        if self.freq_alignment_scale is None or self.freq_alignment_bias is None:
            return x_img
        return x_img * self.freq_alignment_scale.squeeze(0) + self.freq_alignment_bias.squeeze(0)

    def clear_residual_transfer(self) -> None:
        self.residual_transfer_active = False
        self.residual_shift_class = np.full(self.indices.shape, fill_value=-1, dtype=np.int64)
        self.residual_delta_by_class = {}
        self.residual_metadata = {}

    def set_residual_transfer_active(self, active: bool) -> None:
        self.residual_transfer_active = bool(active) and bool(self.residual_delta_by_class)

    def update_residual_transfer(
        self,
        shift_raw_indices: Sequence[int],
        shift_classes: Sequence[int],
        delta_by_class: Dict[int, torch.Tensor],
        metadata: Optional[Dict[str, object]] = None,
    ) -> None:
        self.residual_shift_class = np.full(self.indices.shape, fill_value=-1, dtype=np.int64)
        for raw_index, cls in zip(shift_raw_indices, shift_classes):
            pos = self._position_by_raw.get(int(raw_index))
            if pos is None:
                continue
            self.residual_shift_class[pos] = int(cls)
        self.residual_delta_by_class = {
            int(cls): delta.detach().cpu().float().clone()
            for cls, delta in delta_by_class.items()
        }
        self.residual_metadata = dict(metadata or {})
        self.residual_transfer_active = bool(self.residual_delta_by_class)

    def _apply_residual_transfer(
        self,
        x_img: torch.Tensor,
        raw_indices: Optional[Sequence[int]] = None,
        include_residual_transfer: bool = True,
    ) -> torch.Tensor:
        if (not include_residual_transfer) or (not self.residual_transfer_active) or (not self.residual_delta_by_class):
            return x_img
        if raw_indices is None:
            return x_img
        if x_img.dim() == 3:
            raw_index = int(raw_indices if isinstance(raw_indices, (int, np.integer)) else raw_indices[0])
            pos = self._position_by_raw.get(raw_index)
            if pos is None:
                return x_img
            cls = int(self.residual_shift_class[pos])
            delta = self.residual_delta_by_class.get(cls)
            if delta is None:
                return x_img
            return x_img + delta.to(device=x_img.device, dtype=x_img.dtype)
        if x_img.dim() != 4:
            return x_img
        raw_indices_arr = np.asarray(raw_indices, dtype=np.int64)
        if raw_indices_arr.size == 0:
            return x_img
        positions = np.asarray([self._position_by_raw.get(int(raw), -1) for raw in raw_indices_arr], dtype=np.int64)
        valid_mask = positions >= 0
        if not np.any(valid_mask):
            return x_img
        shift_classes = np.full(raw_indices_arr.shape, fill_value=-1, dtype=np.int64)
        shift_classes[valid_mask] = self.residual_shift_class[positions[valid_mask]]
        out = x_img
        for cls, delta in self.residual_delta_by_class.items():
            mask = shift_classes == int(cls)
            if not np.any(mask):
                continue
            if out.data_ptr() == x_img.data_ptr():
                out = x_img.clone()
            out[torch.as_tensor(mask, dtype=torch.bool, device=out.device)] += delta.to(device=out.device, dtype=out.dtype)
        return out

    def get_transformed_freq_batch(
        self,
        raw_indices: Sequence[int],
        include_residual_transfer: bool = True,
    ) -> torch.Tensor:
        x_img = self.freq_imgs[raw_indices].float()
        x_img = self._apply_freq_alignment(x_img)
        x_img = self._apply_residual_transfer(
            x_img,
            raw_indices=raw_indices,
            include_residual_transfer=include_residual_transfer,
        )
        return x_img

    def __getitem__(self, item: int):
        raw_index = int(self.indices[item])
        x_seq = self.time_windows[raw_index].float().index_select(0, self.seed_channel_indices)
        if x_seq.shape[-1] != self.target_time_len:
            x_seq = F.interpolate(
                x_seq.unsqueeze(0),
                size=self.target_time_len,
                mode="linear",
                align_corners=False,
            ).squeeze(0)
        x_seq = _zscore_with_optional_clip(
            x_seq,
            self.time_mean.squeeze(0),
            self.time_std.squeeze(0),
            clip_value=self.target_zscore_clip,
        )
        x_img = self.get_transformed_freq_batch([raw_index], include_residual_transfer=True).squeeze(0)
        x_img = _zscore_with_optional_clip(
            x_img,
            self.freq_mean.squeeze(0),
            self.freq_std.squeeze(0),
            clip_value=self.target_zscore_clip,
        )
        label = int(self.labels[raw_index].item())
        return x_seq, x_img, label, self.sample_ids[item], self.trial_keys[item], self.subjects[item], self.sessions[item]


def build_datasets(
    deap_pt_path: str | Path,
    seed_pt_path: str | Path,
    source_subjects: Sequence[str],
    val_ratio: float,
    split_seed: int,
    target_filter_mode: str,
    target_filter_value: object,
    train_noise_std: float = 0.5,
    source_train_subjects: Optional[Sequence[str]] = None,
    source_val_subjects: Optional[Sequence[str]] = None,
    source_train_max_samples: Optional[int] = None,
    source_val_max_samples: Optional[int] = None,
    target_eval_max_samples: Optional[int] = None,
    target_time_len: int = 128,
    target_norm_mode: str = "source_stats",
    target_zscore_clip: Optional[float] = None,
    use_source_semantic_weighting: bool = False,
    source_semantic_weight_min: float = 0.5,
    source_semantic_weight_mode: str = "linear_threshold",
    source_boundary_weight: float = 0.5,
    source_extreme_weight: float = 1.0,
    source_warmup_enabled: bool = False,
    source_warmup_epochs: int = 0,
    source_warmup_raw_labels: Optional[Sequence[int]] = None,
    target_freq_alignment_mode: str = "none",
    target_freq_alignment_shrinkage: float = 0.05,
    target_freq_alignment_eps: float = 1e-4,
) -> DatasetBundle:
    deap = _load_pt(deap_pt_path)
    seed = _load_pt(seed_pt_path)

    if tuple(deap["freq_imgs"].shape[1:]) != (5, 32, 32):
        raise ValueError(f"DEAP freq_imgs shape must be [N,5,32,32], got {tuple(deap['freq_imgs'].shape)}")
    if tuple(deap["time_windows"].shape[1:]) != (32, 128):
        raise ValueError(f"DEAP time_windows shape must be [N,32,128], got {tuple(deap['time_windows'].shape)}")
    if tuple(seed["freq_imgs"].shape[1:]) != (5, 32, 32):
        raise ValueError(f"SEED freq_imgs shape must be [N,5,32,32], got {tuple(seed['freq_imgs'].shape)}")
    if tuple(seed["time_windows"].shape[1:]) != (62, 200):
        raise ValueError(f"SEED time_windows shape must be [N,62,200], got {tuple(seed['time_windows'].shape)}")

    deap_channels = list(deap["channel_names"])
    shared_channels, seed_channel_indices = _build_channel_mapping(deap_channels)

    train_subjects, val_subjects = _resolve_source_subject_split(
        source_subjects=source_subjects,
        val_ratio=val_ratio,
        split_seed=split_seed,
        source_train_subjects=source_train_subjects,
        source_val_subjects=source_val_subjects,
    )

    deap_raw_labels = deap["freq_labels"].long()
    deap_labels = decode_deap_valence(deap_raw_labels)
    train_indices = _select_subject_indices(deap["freq_subjects"], train_subjects)
    val_indices = _select_subject_indices(deap["freq_subjects"], val_subjects)
    if train_indices.size == 0 or val_indices.size == 0:
        raise ValueError("DEAP source train/val split produced an empty subset")

    if source_train_max_samples is not None:
        train_indices = train_indices[: int(source_train_max_samples)]
    if source_val_max_samples is not None:
        val_indices = val_indices[: int(source_val_max_samples)]

    source_raw_valence_available = bool(
        isinstance(deap.get("freq_labels"), torch.Tensor)
        and int(torch.unique(deap_raw_labels).numel()) >= 4
    )
    source_semantic_threshold = 1.5
    source_sample_weights = torch.ones_like(deap_raw_labels, dtype=torch.float32)
    source_semantic_weighting_enabled = bool(use_source_semantic_weighting and source_raw_valence_available)
    source_semantic_weighting_rule = "disabled"
    source_semantic_weight_mode = str(source_semantic_weight_mode)
    if source_semantic_weighting_enabled:
        if source_semantic_weight_mode == "linear_threshold":
            source_sample_weights = _compute_linear_distance_weights(
                raw_labels=deap_raw_labels,
                threshold=source_semantic_threshold,
                min_weight=float(source_semantic_weight_min),
                max_weight=1.0,
            )
            source_semantic_weighting_rule = (
                f"linear distance-to-threshold weighting on raw ordered DEAP valence labels; "
                f"threshold={source_semantic_threshold}, weights in [{float(source_semantic_weight_min):.3f}, 1.000]"
            )
        elif source_semantic_weight_mode == "classwise_constant":
            label_to_weight = {
                0: float(source_extreme_weight),
                1: float(source_boundary_weight),
                2: float(source_boundary_weight),
                3: float(source_extreme_weight),
            }
            source_sample_weights = _compute_classwise_constant_weights(
                raw_labels=deap_raw_labels,
                label_to_weight=label_to_weight,
                default_weight=float(source_extreme_weight),
            )
            source_semantic_weighting_rule = (
                "classwise constant weighting on raw ordered DEAP valence labels; "
                f"raw0={float(source_extreme_weight):.3f}, raw1={float(source_boundary_weight):.3f}, "
                f"raw2={float(source_boundary_weight):.3f}, raw3={float(source_extreme_weight):.3f}"
            )
        else:
            raise ValueError(
                f"Unsupported source_semantic_weight_mode={source_semantic_weight_mode!r}; "
                "expected one of ['linear_threshold', 'classwise_constant']"
            )

    warmup_raw_labels = [int(x) for x in (source_warmup_raw_labels if source_warmup_raw_labels is not None else [0, 3])]
    warmup_mask_train = np.isin(deap_raw_labels[train_indices].cpu().numpy(), warmup_raw_labels)
    warmup_train_count = int(np.count_nonzero(warmup_mask_train))
    source_warmup_sample_ratio = float(warmup_train_count / max(int(train_indices.size), 1))
    source_semantic_purity_mode = "none"
    if bool(source_warmup_enabled) and int(source_warmup_epochs) > 0:
        source_semantic_purity_mode = "extreme_anchor_warmup"
    elif source_semantic_weighting_enabled and source_semantic_weight_mode == "classwise_constant":
        source_semantic_purity_mode = "ambiguity_stronger_downweight"
    elif source_semantic_weighting_enabled:
        source_semantic_purity_mode = "source_semantic_weighting"

    time_mean, time_std = _compute_channel_time_stats(deap["time_windows"], train_indices, reduce_dims=(0, 2))
    freq_mean, freq_std = _compute_channel_time_stats(deap["freq_imgs"], train_indices, reduce_dims=(0, 2, 3))

    train_dataset = SourceDataset(
        time_windows=deap["time_windows"],
        freq_imgs=deap["freq_imgs"],
        labels=deap_labels,
        indices=train_indices,
        trial_keys=deap["freq_trial_keys"],
        subjects=deap["freq_subjects"],
        sessions=deap["freq_sessions"],
        time_mean=time_mean,
        time_std=time_std,
        freq_mean=freq_mean,
        freq_std=freq_std,
        noise_std=train_noise_std,
        raw_labels=deap_raw_labels,
        sample_weights=source_sample_weights,
    )
    val_dataset = SourceDataset(
        time_windows=deap["time_windows"],
        freq_imgs=deap["freq_imgs"],
        labels=deap_labels,
        indices=val_indices,
        trial_keys=deap["freq_trial_keys"],
        subjects=deap["freq_subjects"],
        sessions=deap["freq_sessions"],
        time_mean=time_mean,
        time_std=time_std,
        freq_mean=freq_mean,
        freq_std=freq_std,
        noise_std=0.0,
        raw_labels=deap_raw_labels,
        sample_weights=torch.ones_like(deap_raw_labels, dtype=torch.float32),
    )

    target_labels = map_seed_binary(seed["freq_labels"])
    target_indices, target_metadata = _collect_target_filter_metadata(
        subjects=seed["freq_subjects"],
        sessions=seed["freq_sessions"],
        target_filter_mode=target_filter_mode,
        target_filter_value=target_filter_value,
    )
    if target_eval_max_samples is not None:
        target_indices = target_indices[: int(target_eval_max_samples)]

    target_norm_mode = str(target_norm_mode)
    valid_target_norm_modes = {
        "source_stats",
        "target_time_self",
        "target_freq_self",
        "target_both_self",
    }
    if target_norm_mode not in valid_target_norm_modes:
        raise ValueError(
            f"Unsupported target_norm_mode={target_norm_mode!r}; expected one of {sorted(valid_target_norm_modes)}"
        )

    target_time_windows = seed["time_windows"][target_indices].float().index_select(
        1,
        torch.as_tensor(seed_channel_indices, dtype=torch.long),
    )
    if target_time_windows.shape[-1] != int(target_time_len):
        target_time_windows = F.interpolate(
            target_time_windows,
            size=int(target_time_len),
            mode="linear",
            align_corners=False,
        )
    target_time_mean_self, target_time_std_self = _compute_channel_time_stats(
        target_time_windows,
        np.arange(target_time_windows.shape[0], dtype=np.int64),
        reduce_dims=(0, 2),
    )
    target_freq_mean_self, target_freq_std_self = _compute_channel_time_stats(
        seed["freq_imgs"][target_indices].float(),
        np.arange(int(target_indices.size), dtype=np.int64),
        reduce_dims=(0, 2, 3),
    )

    use_target_time_self = target_norm_mode in {"target_time_self", "target_both_self"}
    use_target_freq_self = target_norm_mode in {"target_freq_self", "target_both_self"}
    target_time_mean = target_time_mean_self if use_target_time_self else time_mean
    target_time_std = target_time_std_self if use_target_time_self else time_std
    target_freq_mean = target_freq_mean_self if use_target_freq_self else freq_mean
    target_freq_std = target_freq_std_self if use_target_freq_self else freq_std

    target_freq_alignment_mode = str(target_freq_alignment_mode)
    freq_alignment_enabled = target_freq_alignment_mode != "none"
    if target_freq_alignment_mode not in {"none", "bandwise_coral_lite"}:
        raise ValueError(
            f"Unsupported target_freq_alignment_mode={target_freq_alignment_mode!r}; expected one of ['none','bandwise_coral_lite']"
        )
    freq_alignment_scale = None
    freq_alignment_bias = None
    freq_alignment_summary = {
        "enabled": freq_alignment_enabled,
        "mode": target_freq_alignment_mode,
        "source_stats": "source_train",
        "target_stats": "target_unlabeled",
        "target_true_labels_used_for_freq_alignment": False,
        "shrinkage": float(target_freq_alignment_shrinkage),
        "eps": float(target_freq_alignment_eps),
        "mean_gap_before": 0.0,
        "mean_gap_after": 0.0,
        "cov_gap_before": 0.0,
        "cov_gap_after": 0.0,
    }
    if target_freq_alignment_mode == "bandwise_coral_lite":
        coral = _compute_bandwise_coral_lite_affine(
            source_freq=deap["freq_imgs"],
            source_indices=train_indices,
            target_freq=seed["freq_imgs"],
            target_indices=target_indices,
            shrinkage=float(target_freq_alignment_shrinkage),
            eps=float(target_freq_alignment_eps),
        )
        freq_alignment_scale = coral["scale"]
        freq_alignment_bias = coral["bias"]
        freq_alignment_summary.update(
            {
                "mean_gap_before": float(coral["mean_gap_before"]),
                "mean_gap_after": float(coral["mean_gap_after"]),
                "cov_gap_before": float(coral["cov_gap_before"]),
                "cov_gap_after": float(coral["cov_gap_after"]),
            }
        )

    target_dataset = TargetDataset(
        time_windows=seed["time_windows"],
        freq_imgs=seed["freq_imgs"],
        labels=target_labels,
        indices=target_indices,
        trial_keys=seed["freq_trial_keys"],
        subjects=seed["freq_subjects"],
        sessions=seed["freq_sessions"],
        time_mean=target_time_mean,
        time_std=target_time_std,
        freq_mean=target_freq_mean,
        freq_std=target_freq_std,
        seed_channel_indices=seed_channel_indices,
        target_time_len=target_time_len,
        target_zscore_clip=target_zscore_clip,
        freq_alignment_scale=freq_alignment_scale,
        freq_alignment_bias=freq_alignment_bias,
    )

    target_time_len = int(target_time_len)
    target_resample = target_time_len != int(seed["time_windows"].shape[-1])
    target_length_strategy = (
        f"linear resample from 200 to {target_time_len} with align_corners=False"
        if target_resample
        else "keep native target length without temporal resample"
    )
    target_norm_summary = {
        "target_norm_mode": target_norm_mode,
        "target_zscore_clip": target_zscore_clip,
        "source_uses_source_train_stats_only": True,
        "target_time_stats_source": "target_unlabeled_self" if use_target_time_self else "source_train",
        "target_freq_stats_source": "target_unlabeled_self" if use_target_freq_self else "source_train",
        "target_unlabeled_statistics_used_for_normalization": bool(use_target_time_self or use_target_freq_self),
        "target_true_labels_used_for_normalization": False,
    }

    stats: Dict[str, object] = {
        "source_train_subjects": train_subjects,
        "source_val_subjects": val_subjects,
        "source_train_samples": len(train_dataset),
        "source_val_samples": len(val_dataset),
        "target_eval_samples": len(target_dataset),
        "source_train_label_counts": _counts([deap_labels[int(i)].item() for i in train_indices.tolist()]),
        "source_val_label_counts": _counts([deap_labels[int(i)].item() for i in val_indices.tolist()]),
        "target_eval_label_counts": _counts([target_labels[int(i)].item() for i in target_indices.tolist()]),
        "source_train_unique_trial_keys": len(set(train_dataset.trial_keys)),
        "source_val_unique_trial_keys": len(set(val_dataset.trial_keys)),
        "source_train_val_trial_overlap": len(set(train_dataset.trial_keys) & set(val_dataset.trial_keys)),
        "deap_channel_names": [str(x) for x in deap_channels],
        "seed_channel_names_62": [str(x) for x in SEED_CHANNELS_62],
        "shared_channels_in_deap_order": [str(x) for x in shared_channels],
        "seed_channel_indices_for_deap_order": [int(x) for x in seed_channel_indices],
        "time_alignment": {
            "source_time_shape": [32, 128],
            "target_raw_time_shape": [62, 200],
            "target_aligned_time_shape": [32, target_time_len],
            "channel_strategy": "select shared 32 channels and reorder to DEAP order",
            "length_strategy": target_length_strategy,
            "target_resample_applied": target_resample,
        },
        "target_normalization": target_norm_summary,
        "source_semantic_weighting": {
            "enabled": source_semantic_weighting_enabled,
            "source_raw_valence_available": source_raw_valence_available,
            "raw_label_key": "freq_labels",
            "raw_label_unique_values": [int(x) for x in torch.unique(deap_raw_labels).tolist()],
            "binary_threshold": source_semantic_threshold,
            "weight_mode": source_semantic_weight_mode if source_semantic_weighting_enabled else "none",
            "weight_rule": source_semantic_weighting_rule,
            "weight_stats": _quantile_summary(source_sample_weights[train_indices].cpu().numpy()),
        },
        "source_semantic_purity": {
            "mode": source_semantic_purity_mode,
            "source_warmup_enabled": bool(source_warmup_enabled and int(source_warmup_epochs) > 0),
            "source_warmup_epochs": int(source_warmup_epochs),
            "source_warmup_raw_labels": warmup_raw_labels,
            "source_warmup_sample_ratio": source_warmup_sample_ratio,
            "source_warmup_samples": warmup_train_count,
            "source_train_samples": int(train_indices.size),
        },
        "target_freq_alignment": freq_alignment_summary,
        "freq_alignment": {
            "source_freq_shape": [5, 32, 32],
            "target_freq_shape": [5, 32, 32],
            "strategy": "use native shared 5x32x32 frequency maps directly",
        },
        "source_label_rule": "raw freq_labels >= 2 -> 1 else 0",
        "target_label_rule": "negative(0)->0, neutral(1)->0, positive(2)->1",
        "source_train_time_mean": [float(x) for x in time_mean.view(-1).tolist()],
        "source_train_time_std": [float(x) for x in time_std.view(-1).tolist()],
        "source_train_freq_mean": [float(x) for x in freq_mean.view(-1).tolist()],
        "source_train_freq_std": [float(x) for x in freq_std.view(-1).tolist()],
        "target_time_mean_used": [float(x) for x in target_time_mean.view(-1).tolist()],
        "target_time_std_used": [float(x) for x in target_time_std.view(-1).tolist()],
        "target_freq_mean_used": [float(x) for x in target_freq_mean.view(-1).tolist()],
        "target_freq_std_used": [float(x) for x in target_freq_std.view(-1).tolist()],
    }
    stats.update(target_metadata)
    return DatasetBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        target_dataset=target_dataset,
        stats=stats,
    )

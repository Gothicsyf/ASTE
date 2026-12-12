from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .support import (
    aggregate_accuracy,
    build_experiment_model,
    evaluate_model,
    make_logger,
    save_eval_artifacts,
    save_json,
    save_rows_csv,
    source_batch_builder,
    target_batch_builder,
)
from .target_transfer_module import (
    collect_source_proj_payload,
    refresh_svm_gated_residual_transfer,
)


@dataclass
class SelectionState:
    selected_positions: np.ndarray
    raw_indices: np.ndarray
    pseudo_labels: np.ndarray
    pseudo_probs: np.ndarray
    confidences: np.ndarray
    margins: np.ndarray
    scores: np.ndarray
    route_ids: np.ndarray
    selected_per_class: Dict[int, int]
    selected_fraction: float
    collapse_flag: bool
    overlap_prev: float
    label_consistency_prev: float
    diagnostics: Dict[str, object]


PSEUDO_ROUTE_STRONG = 0
PSEUDO_ROUTE_WEAK = 1
PSEUDO_ROUTE_IGNORE = 2
PSEUDO_ROUTE_NAME = {
    PSEUDO_ROUTE_STRONG: "strong",
    PSEUDO_ROUTE_WEAK: "weak",
    PSEUDO_ROUTE_IGNORE: "ignore",
}


def _selection_snapshot(state: Optional[SelectionState], epoch: Optional[int] = None) -> Dict[str, object]:
    if state is None:
        return {
            "epoch": None if epoch is None else int(epoch),
            "selected_total": 0,
            "selected_class0": 0,
            "selected_class1": 0,
            "selected_fraction": 0.0,
            "collapse_flag": False,
            "overlap_prev": 0.0,
            "label_consistency_prev": 0.0,
            "selected_strong_total": 0,
            "selected_weak_total": 0,
            "selected_ignored_total": 0,
            "strong_class0": 0,
            "strong_class1": 0,
            "weak_class0": 0,
            "weak_class1": 0,
            "ignored_class0": 0,
            "ignored_class1": 0,
            "strong_fraction": 0.0,
            "weak_fraction": 0.0,
            "ignored_fraction": 0.0,
            "stability_promoted_ratio": 0.0,
            "proto_gate_pass_rate": 0.0,
            "quota_fill_from_proto_gate_ratio": 0.0,
            "quota_fill_fallback_ratio": 0.0,
            "selected_proto_agree_rate": 0.0,
            "selected_proto_margin_mean": 0.0,
            "selected_proto_margin_q25": 0.0,
            "selected_proto_margin_q50": 0.0,
            "selected_proto_margin_q75": 0.0,
        }
    return {
        "epoch": None if epoch is None else int(epoch),
        "selected_total": int(state.selected_positions.size),
        "selected_class0": int(state.selected_per_class.get(0, 0)),
        "selected_class1": int(state.selected_per_class.get(1, 0)),
        "selected_fraction": float(state.selected_fraction),
        "collapse_flag": bool(state.collapse_flag),
        "overlap_prev": float(state.overlap_prev),
        "label_consistency_prev": float(state.label_consistency_prev),
        "selected_strong_total": int(state.diagnostics.get("selected_strong_total", 0)),
        "selected_weak_total": int(state.diagnostics.get("selected_weak_total", 0)),
        "selected_ignored_total": int(state.diagnostics.get("selected_ignored_total", 0)),
        "strong_class0": int(state.diagnostics.get("strong_class0", 0)),
        "strong_class1": int(state.diagnostics.get("strong_class1", 0)),
        "weak_class0": int(state.diagnostics.get("weak_class0", 0)),
        "weak_class1": int(state.diagnostics.get("weak_class1", 0)),
        "ignored_class0": int(state.diagnostics.get("ignored_class0", 0)),
        "ignored_class1": int(state.diagnostics.get("ignored_class1", 0)),
        "strong_fraction": float(state.diagnostics.get("strong_fraction", 0.0)),
        "weak_fraction": float(state.diagnostics.get("weak_fraction", 0.0)),
        "ignored_fraction": float(state.diagnostics.get("ignored_fraction", 0.0)),
        "stability_promoted_ratio": float(state.diagnostics.get("stability_promoted_ratio", 0.0)),
        "proto_gate_pass_rate": float(state.diagnostics.get("proto_gate_pass_rate", 0.0)),
        "quota_fill_from_proto_gate_ratio": float(state.diagnostics.get("quota_fill_from_proto_gate_ratio", 0.0)),
        "quota_fill_fallback_ratio": float(state.diagnostics.get("quota_fill_fallback_ratio", 0.0)),
        "selected_proto_agree_rate": float(state.diagnostics.get("selected_proto_agree_rate", 0.0)),
        "selected_proto_margin_mean": float(state.diagnostics.get("selected_proto_margin_mean", 0.0)),
        "selected_proto_margin_q25": float(state.diagnostics.get("selected_proto_margin_q25", 0.0)),
        "selected_proto_margin_q50": float(state.diagnostics.get("selected_proto_margin_q50", 0.0)),
        "selected_proto_margin_q75": float(state.diagnostics.get("selected_proto_margin_q75", 0.0)),
    }


def _build_source_epoch_dataset(train_dataset: Dataset, epoch: int, config: Dict[str, object]) -> Tuple[Dataset, bool]:
    warmup_enabled = bool(config.get("source_warmup_enabled", False))
    warmup_epochs = int(config.get("source_warmup_epochs", 0))
    if (not warmup_enabled) or warmup_epochs <= 0 or epoch > warmup_epochs:
        return train_dataset, False
    raw_labels = getattr(train_dataset, "raw_labels", None)
    raw_indices = getattr(train_dataset, "indices", None)
    if raw_labels is None or raw_indices is None:
        return train_dataset, False
    warmup_raw_labels = {int(x) for x in config.get("source_warmup_raw_labels", [0, 3])}
    subset_positions = [
        item_idx
        for item_idx, raw_index in enumerate(raw_indices.tolist())
        if int(raw_labels[int(raw_index)].item()) in warmup_raw_labels
    ]
    if not subset_positions:
        return train_dataset, False
    return Subset(train_dataset, subset_positions), True


class SelectedTargetDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        raw_indices: Sequence[int],
        pseudo_labels: Sequence[int],
        pseudo_probs: Optional[Sequence[Sequence[float]]] = None,
        route_ids: Optional[Sequence[int]] = None,
        time_noise_std: float = 0.0,
        freq_noise_std: float = 0.0,
        time_mask_ratio: float = 0.0,
    ) -> None:
        self.base_dataset = base_dataset
        self.raw_indices = np.asarray(raw_indices, dtype=np.int64)
        self.pseudo_labels = np.asarray(pseudo_labels, dtype=np.int64)
        if pseudo_probs is None:
            pseudo_probs = np.eye(2, dtype=np.float32)[self.pseudo_labels]
        self.pseudo_probs = np.asarray(pseudo_probs, dtype=np.float32)
        if route_ids is None:
            route_ids = np.full(self.raw_indices.shape, PSEUDO_ROUTE_STRONG, dtype=np.int64)
        self.route_ids = np.asarray(route_ids, dtype=np.int64)
        self.time_noise_std = float(time_noise_std)
        self.freq_noise_std = float(freq_noise_std)
        self.time_mask_ratio = float(time_mask_ratio)
        self._position_by_raw = {int(raw): idx for idx, raw in enumerate(base_dataset.indices.tolist())}

    def __len__(self) -> int:
        return int(self.raw_indices.size)

    def __getitem__(self, item: int):
        raw = int(self.raw_indices[item])
        pos = int(self._position_by_raw[raw])
        x_seq, x_img, _, sample_id, trial_key, subject, session = self.base_dataset[pos]
        if self.time_noise_std > 0:
            x_seq = x_seq + torch.randn_like(x_seq) * self.time_noise_std
        if self.freq_noise_std > 0:
            x_img = x_img + torch.randn_like(x_img) * self.freq_noise_std
        if self.time_mask_ratio > 0:
            mask_len = max(1, int(round(x_seq.shape[-1] * self.time_mask_ratio)))
            start = np.random.randint(0, max(1, x_seq.shape[-1] - mask_len + 1))
            x_seq[..., start:start + mask_len] = 0.0
        return (
            x_seq,
            x_img,
            int(self.pseudo_labels[item]),
            torch.tensor(self.pseudo_probs[item], dtype=torch.float32),
            int(self.route_ids[item]),
            sample_id,
            trial_key,
            subject,
            session,
        )


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.scale, None


def gradient_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradientReversalFn.apply(x, float(scale))


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def _top2_margin(probs: torch.Tensor) -> torch.Tensor:
    sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
    return sorted_probs[:, 0] - sorted_probs[:, 1]


def _selection_probs_from_logits(
    logits: Optional[torch.Tensor],
    probs: torch.Tensor,
    selection_temperature: float,
) -> torch.Tensor:
    temperature = max(float(selection_temperature), 1e-6)
    if logits is not None:
        return torch.softmax(logits.detach().cpu() / temperature, dim=1)
    base_probs = probs.detach().cpu()
    if abs(temperature - 1.0) < 1e-8:
        return base_probs
    return torch.softmax(torch.log(base_probs.clamp_min(1e-12)) / temperature, dim=1)


def _score_quantiles(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {"q25": 0.0, "q50": 0.0, "q75": 0.0}
    q25, q50, q75 = np.quantile(values.astype(np.float64), [0.25, 0.50, 0.75])
    return {"q25": float(q25), "q50": float(q50), "q75": float(q75)}


def _fraction_to_count(total: int, fraction: float, ensure_nonzero: bool = False) -> int:
    total = int(total)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    if total <= 0 or fraction <= 0.0:
        return 0
    count = int(math.floor(total * fraction))
    if ensure_nonzero and count == 0:
        count = 1
    return min(total, count)


def _mode_counts(route_ids: np.ndarray, labels: np.ndarray) -> Dict[str, int]:
    route_ids = np.asarray(route_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    counts = {
        "selected_strong_total": int(np.sum(route_ids == PSEUDO_ROUTE_STRONG)),
        "selected_weak_total": int(np.sum(route_ids == PSEUDO_ROUTE_WEAK)),
        "selected_ignored_total": int(np.sum(route_ids == PSEUDO_ROUTE_IGNORE)),
        "strong_class0": int(np.sum((route_ids == PSEUDO_ROUTE_STRONG) & (labels == 0))),
        "strong_class1": int(np.sum((route_ids == PSEUDO_ROUTE_STRONG) & (labels == 1))),
        "weak_class0": int(np.sum((route_ids == PSEUDO_ROUTE_WEAK) & (labels == 0))),
        "weak_class1": int(np.sum((route_ids == PSEUDO_ROUTE_WEAK) & (labels == 1))),
        "ignored_class0": int(np.sum((route_ids == PSEUDO_ROUTE_IGNORE) & (labels == 0))),
        "ignored_class1": int(np.sum((route_ids == PSEUDO_ROUTE_IGNORE) & (labels == 1))),
    }
    total = max(1, route_ids.size)
    counts["strong_fraction"] = float(counts["selected_strong_total"] / total)
    counts["weak_fraction"] = float(counts["selected_weak_total"] / total)
    counts["ignored_fraction"] = float(counts["selected_ignored_total"] / total)
    return counts


def _route_selected_pseudo_labels(
    selected_positions: np.ndarray,
    pseudo: np.ndarray,
    selection_probs: np.ndarray,
    score: np.ndarray,
    config: Dict[str, object],
    previous_state: Optional[SelectionState],
) -> Tuple[np.ndarray, Dict[str, object]]:
    mode = str(config.get("pseudo_routing_mode", "all_hard"))
    selected_positions = np.asarray(selected_positions, dtype=np.int64)
    selected_labels = pseudo[selected_positions]
    selected_scores = score[selected_positions].astype(np.float64)
    route_ids = np.full(selected_positions.shape, PSEUDO_ROUTE_STRONG, dtype=np.int64)
    diagnostics: Dict[str, object] = {
        "pseudo_routing_mode": mode,
        "stability_promoted_ratio": 1.0 if selected_positions.size > 0 else 0.0,
        "routing_class0_strong_cutoff": -1.0,
        "routing_class0_weak_cutoff": -1.0,
        "routing_class0_ignore_cutoff": -1.0,
        "routing_class1_strong_cutoff": -1.0,
        "routing_class1_weak_cutoff": -1.0,
        "routing_class1_ignore_cutoff": -1.0,
    }
    if selected_positions.size == 0:
        diagnostics.update(_mode_counts(route_ids, selected_labels))
        return route_ids, diagnostics

    if mode == "all_hard":
        diagnostics.update(_mode_counts(route_ids, selected_labels))
        return route_ids, diagnostics

    if mode == "stability_strong_weak":
        route_ids[:] = PSEUDO_ROUTE_WEAK
        if previous_state is not None and previous_state.selected_positions.size > 0:
            prev_by_pos = {
                int(pos): int(lbl)
                for pos, lbl in zip(previous_state.selected_positions.tolist(), previous_state.pseudo_labels.tolist())
            }
            for idx, pos in enumerate(selected_positions.tolist()):
                if prev_by_pos.get(int(pos)) == int(selected_labels[idx]):
                    route_ids[idx] = PSEUDO_ROUTE_STRONG
        ignore_fraction = float(config.get("stability_ignore_bottom_fraction", 0.0))
        ignore_count = _fraction_to_count(selected_positions.size, ignore_fraction, ensure_nonzero=False)
        if ignore_count > 0:
            bottom_order = np.argsort(selected_scores, kind="mergesort")
            route_ids[bottom_order[:ignore_count]] = PSEUDO_ROUTE_IGNORE
        diagnostics["stability_promoted_ratio"] = float(np.mean(route_ids == PSEUDO_ROUTE_STRONG))
        diagnostics.update(_mode_counts(route_ids, selected_labels))
        return route_ids, diagnostics

    if mode == "dynamic_band":
        route_ids[:] = PSEUDO_ROUTE_IGNORE
        strong_fraction = float(config.get("dynamic_band_strong_fraction", 0.5))
        weak_fraction = float(config.get("dynamic_band_weak_fraction", 0.3))
        for cls in (0, 1):
            cls_local = np.where(selected_labels == cls)[0]
            if cls_local.size == 0:
                continue
            cls_scores = selected_scores[cls_local]
            cls_order = cls_local[np.argsort(cls_scores)[::-1]]
            strong_count = _fraction_to_count(cls_local.size, strong_fraction, ensure_nonzero=True)
            weak_count = _fraction_to_count(cls_local.size, weak_fraction, ensure_nonzero=strong_count < cls_local.size)
            weak_count = min(cls_local.size - strong_count, weak_count)
            strong_local = cls_order[:strong_count]
            weak_local = cls_order[strong_count : strong_count + weak_count]
            ignore_local = cls_order[strong_count + weak_count :]
            route_ids[strong_local] = PSEUDO_ROUTE_STRONG
            route_ids[weak_local] = PSEUDO_ROUTE_WEAK
            route_ids[ignore_local] = PSEUDO_ROUTE_IGNORE
            prefix = f"routing_class{cls}"
            diagnostics[f"{prefix}_strong_cutoff"] = float(np.min(selected_scores[strong_local])) if strong_local.size else -1.0
            diagnostics[f"{prefix}_weak_cutoff"] = float(np.min(selected_scores[weak_local])) if weak_local.size else -1.0
            diagnostics[f"{prefix}_ignore_cutoff"] = float(np.max(selected_scores[ignore_local])) if ignore_local.size else -1.0
        diagnostics["stability_promoted_ratio"] = float(np.mean(route_ids == PSEUDO_ROUTE_STRONG))
        diagnostics.update(_mode_counts(route_ids, selected_labels))
        return route_ids, diagnostics

    raise ValueError(f"Unsupported pseudo_routing_mode: {mode}")


def _soft_pseudo_kl_loss(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    if logits.numel() == 0:
        return torch.tensor(0.0, device=logits.device)
    target_probs = target_probs.clamp_min(1e-8)
    target_probs = target_probs / target_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return F.kl_div(F.log_softmax(logits, dim=1), target_probs, reduction="batchmean")


def _classwise_normalized_scores(
    score: np.ndarray,
    pseudo: np.ndarray,
    valid_indices: np.ndarray,
    method: str,
) -> np.ndarray:
    normalized = np.full(score.shape, -np.inf, dtype=np.float64)
    if valid_indices.size == 0:
        return normalized
    if method == "none":
        normalized[valid_indices] = score[valid_indices].astype(np.float64)
        return normalized
    for cls in (0, 1):
        cls_indices = valid_indices[pseudo[valid_indices] == cls]
        if cls_indices.size == 0:
            continue
        cls_scores = score[cls_indices].astype(np.float64)
        if method == "zscore":
            mean = float(np.mean(cls_scores))
            std = float(np.std(cls_scores))
            if std < 1e-12:
                normalized[cls_indices] = 0.0
            else:
                normalized[cls_indices] = (cls_scores - mean) / std
        elif method == "percentile":
            order = np.argsort(cls_scores, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(cls_scores.size, dtype=np.float64)
            normalized[cls_indices] = ranks / max(1, cls_scores.size - 1)
        else:
            raise ValueError(f"Unsupported classwise_score_norm: {method}")
    return normalized


def collect_unlabeled_target_predictions(
    model,
    dataset,
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    all_logits: List[torch.Tensor] = []
    all_probs: List[torch.Tensor] = []
    all_features: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), int(batch_size)):
            end = min(start + int(batch_size), len(dataset))
            raw_indices = dataset.indices[start:end]
            x_seq, x_img, _ = target_batch_builder(dataset, raw_indices, with_labels=False)
            x_seq = x_seq.to(device)
            x_img = x_img.to(device)
            logits, probs, aux = model(x_seq, x_img)
            logits_cpu = logits.detach().cpu()
            probs_cpu = probs.detach().cpu()
            feat_cpu = aux["proj_feat"].detach().cpu()
            all_logits.append(logits_cpu)
            all_probs.append(probs_cpu)
            all_features.append(feat_cpu)
            sample_ids = dataset.sample_ids[start:end]
            trial_keys = dataset.trial_keys[start:end]
            subjects = dataset.subjects[start:end]
            sessions = dataset.sessions[start:end]
            for idx in range(end - start):
                rows.append(
                    {
                        "dataset_position": start + idx,
                        "raw_index": int(raw_indices[idx]),
                        "sample_id": int(sample_ids[idx]),
                        "subject": str(subjects[idx]),
                        "session": str(sessions[idx]),
                        "trial_key": str(trial_keys[idx]),
                        "pseudo_label": int(torch.argmax(probs_cpu[idx]).item()),
                        "confidence": float(torch.max(probs_cpu[idx]).item()),
                        "margin": float(_top2_margin(probs_cpu[idx : idx + 1])[0].item()),
                        "prob_0": float(probs_cpu[idx, 0].item()),
                        "prob_1": float(probs_cpu[idx, 1].item()),
                    }
                )
    return {
        "rows": rows,
        "logits": torch.cat(all_logits, dim=0),
        "probs": torch.cat(all_probs, dim=0),
        "features": F.normalize(torch.cat(all_features, dim=0).float(), dim=1),
    }


def select_balanced_pseudo_labels(
    logits: Optional[torch.Tensor],
    probs: torch.Tensor,
    dataset_positions: Sequence[int],
    raw_indices: Sequence[int],
    config: Dict[str, object],
    previous_state: Optional[SelectionState] = None,
    proto_margin: Optional[np.ndarray] = None,
    proto_agree: Optional[np.ndarray] = None,
    nearest_proto_class: Optional[np.ndarray] = None,
) -> SelectionState:
    selection_temperature = float(config.get("selection_temperature", 1.0))
    selection_probs = _selection_probs_from_logits(logits=logits, probs=probs, selection_temperature=selection_temperature)
    pseudo = torch.argmax(selection_probs, dim=1).numpy().astype(np.int64)
    conf = torch.max(selection_probs, dim=1).values.numpy()
    margins = _top2_margin(selection_probs).numpy()
    total = len(dataset_positions)
    frac_start = float(config["selection_fraction_start"])
    frac_end = float(config["selection_fraction_end"])
    current_fraction = float(config["selection_fraction"])
    selection_fraction = float(np.clip(current_fraction, frac_start, frac_end))
    target_total = max(1, int(round(total * selection_fraction)))
    class_balance = {0: float(config["target_class_balance"][0]), 1: float(config["target_class_balance"][1])}
    min_per_class = {0: int(config["min_per_class"][0]), 1: int(config["min_per_class"][1])}
    class_thresholds = {0: float(config["class_conf_thresholds"][0]), 1: float(config["class_conf_thresholds"][1])}
    margin_threshold = float(config["margin_threshold"])
    base_score = conf + float(config["margin_weight"]) * margins
    proto_margin = np.zeros_like(base_score, dtype=np.float64) if proto_margin is None else np.asarray(proto_margin, dtype=np.float64)
    proto_agree = np.zeros_like(pseudo, dtype=bool) if proto_agree is None else np.asarray(proto_agree, dtype=bool)
    nearest_proto_class = (
        np.full_like(pseudo, fill_value=-1, dtype=np.int64)
        if nearest_proto_class is None
        else np.asarray(nearest_proto_class, dtype=np.int64)
    )
    proto_selection_mode = str(config.get("proto_selection_mode", "none"))
    proto_weight = float(config.get("proto_weight", 0.0))
    use_proto_rerank = proto_selection_mode == "proto_margin_rerank" and abs(proto_weight) > 1e-12
    use_proto_gate = proto_selection_mode == "proto_agreement_gate"
    score = base_score + proto_weight * proto_margin if use_proto_rerank else base_score.copy()
    selection_balance_mode = str(config.get("selection_balance_mode", "hard_quota"))
    class1_ratio_cap = config.get("class1_ratio_cap")
    class0_ratio_cap = config.get("class0_ratio_cap")
    class1_ratio_floor = config.get("class1_ratio_floor")
    class1_ratio_cap = None if class1_ratio_cap is None else float(class1_ratio_cap)
    class0_ratio_cap = None if class0_ratio_cap is None else float(class0_ratio_cap)
    class1_ratio_floor = None if class1_ratio_floor is None else float(class1_ratio_floor)
    class1_floor_mode = str(config.get("class1_floor_mode", "reserve_before_global_fill"))
    class1_floor_fill_enabled = bool(
        config.get("class1_floor_fill_enabled", selection_balance_mode == "hybrid_soft_cap" and class1_ratio_floor is not None)
    )
    class1_floor_reserve_before_global_fill = bool(
        config.get("class1_floor_reserve_before_global_fill", selection_balance_mode == "hybrid_soft_cap" and class1_ratio_floor is not None)
    )
    class1_floor_applied_epochwise = bool(config.get("class1_floor_applied_epochwise", True))
    selection_epoch = int(config.get("selection_epoch", 1))
    post_floor_fill_mode = str(config.get("post_floor_fill_mode", "global_only"))
    class1_incremental_fill_ratio = float(config.get("class1_incremental_fill_ratio", 0.0))
    classwise_score_norm = str(config.get("classwise_score_norm", "none"))
    class1_post_floor_incremental_fill_enabled = bool(
        config.get(
            "class1_post_floor_incremental_fill_enabled",
            post_floor_fill_mode == "dual_pool" and class1_incremental_fill_ratio > 0.0,
        )
    )
    use_global_fill_after_min_per_class = bool(
        config.get("use_global_fill_after_min_per_class", selection_balance_mode == "hybrid_soft_cap")
    )

    chosen_positions: List[int] = []
    selected_per_class: Dict[int, int] = {0: 0, 1: 0}
    valid_per_class: Dict[int, int] = {}
    quota_per_class: Dict[int, int] = {0: 0, 1: 0}
    ordered_valid_by_class: Dict[int, np.ndarray] = {}
    proto_gate_valid_per_class: Dict[int, int] = {}
    proto_gate_primary_selected_per_class: Dict[int, int] = {}
    proto_gate_fallback_selected_per_class: Dict[int, int] = {}
    proto_gate_pass_total = 0
    base_valid_total = 0
    for cls in (0, 1):
        valid = np.where(
            (pseudo == cls)
            & (conf >= class_thresholds[cls])
            & (margins >= margin_threshold)
        )[0]
        base_valid_total += int(valid.size)
        quota = max(min_per_class[cls], int(round(target_total * class_balance[cls])))
        valid_per_class[cls] = int(valid.size)
        if use_proto_gate and valid.size:
            proto_valid = valid[proto_agree[valid]]
            proto_gate_valid_per_class[cls] = int(proto_valid.size)
            proto_gate_pass_total += int(proto_valid.size)
            order = np.concatenate(
                [
                    proto_valid[np.argsort(base_score[proto_valid])[::-1]],
                    np.asarray([], dtype=np.int64),
                ]
            )
        else:
            proto_gate_valid_per_class[cls] = int(valid.size)
            proto_gate_pass_total += int(valid.size)
            order = valid[np.argsort(score[valid])[::-1]] if valid.size else np.asarray([], dtype=np.int64)
        ordered_valid_by_class[cls] = order
        quota_per_class[cls] = int(quota)

    min_selected_positions: List[int] = []
    for cls in (0, 1):
        order = ordered_valid_by_class[cls]
        chosen_min = order[: min(min_per_class[cls], order.size)]
        min_selected_positions.extend(chosen_min.tolist())
        selected_per_class[cls] = int(len(chosen_min))
    min_selected_positions = sorted(set(min_selected_positions))
    min_per_class_fill_count = int(len(min_selected_positions))
    remaining_budget_after_min_per_class = int(max(0, target_total - min_per_class_fill_count))

    global_fill_count = 0
    global_fill_class0_count = 0
    global_fill_class1_count = 0
    class1_floor_fill_count = 0
    class1_post_floor_incremental_fill_count = 0
    class1_post_floor_incremental_fill_ratio_realized = 0.0
    class1_floor_realized_ratio = float(selected_per_class.get(1, 0) / max(1, len(min_selected_positions)))
    remaining_budget_after_floor = int(remaining_budget_after_min_per_class)
    class1_floor_active = False
    all_target_predicted_positive_ratio = float(np.mean(pseudo == 1)) if pseudo.size else 0.0
    if selection_balance_mode == "hard_quota":
        chosen_positions = list(min_selected_positions)
        for cls in (0, 1):
            order = ordered_valid_by_class[cls]
            quota = quota_per_class[cls]
            if order.size == 0:
                if use_proto_gate and valid_per_class.get(cls, 0) > 0:
                    fallback_order = np.where(
                        (pseudo == cls)
                        & (conf >= class_thresholds[cls])
                        & (margins >= margin_threshold)
                    )[0]
                    fallback_order = fallback_order[np.argsort(base_score[fallback_order])[::-1]] if fallback_order.size else np.asarray([], dtype=np.int64)
                    chosen = fallback_order[: min(quota, fallback_order.size)]
                    proto_gate_primary_selected_per_class[cls] = 0
                    proto_gate_fallback_selected_per_class[cls] = int(len(chosen))
                else:
                    continue
            elif use_proto_gate:
                primary = order[: min(quota, order.size)]
                base_valid = np.where(
                    (pseudo == cls)
                    & (conf >= class_thresholds[cls])
                    & (margins >= margin_threshold)
                )[0]
                fallback_candidates = [idx for idx in base_valid[np.argsort(base_score[base_valid])[::-1]].tolist() if idx not in set(primary.tolist())]
                need = max(0, min(quota, base_valid.size) - primary.size)
                chosen = np.asarray(primary.tolist() + fallback_candidates[:need], dtype=np.int64)
                proto_gate_primary_selected_per_class[cls] = int(primary.size)
                proto_gate_fallback_selected_per_class[cls] = int(need)
            else:
                chosen = order[: min(quota, order.size)]
            chosen_positions.extend(chosen.tolist())
            selected_per_class[cls] = int(len(chosen))
        chosen_positions = sorted(set(chosen_positions))
    elif selection_balance_mode == "hybrid_soft_cap":
        chosen_set = set(min_selected_positions)
        chosen_positions = list(min_selected_positions)
        class1_cap_count = None if class1_ratio_cap is None else int(round(target_total * class1_ratio_cap))
        class0_cap_count = None if class0_ratio_cap is None else int(round(target_total * class0_ratio_cap))
        quota_per_class[1] = int(class1_cap_count) if class1_cap_count is not None else quota_per_class[1]
        quota_per_class[0] = int(class0_cap_count) if class0_cap_count is not None else quota_per_class[0]
        class1_floor_active = bool(
            class1_floor_fill_enabled
            and class1_ratio_floor is not None
            and class1_floor_reserve_before_global_fill
            and (class1_floor_applied_epochwise or selection_epoch == 1)
        )
        if class1_floor_active and remaining_budget_after_min_per_class > 0:
            floor_target_count = int(math.ceil(target_total * class1_ratio_floor))
            floor_target_count = max(selected_per_class.get(1, 0), floor_target_count)
            if class1_cap_count is not None:
                floor_target_count = min(floor_target_count, class1_cap_count)
            class1_order = ordered_valid_by_class[1]
            for idx in class1_order.tolist():
                if selected_per_class.get(1, 0) >= floor_target_count:
                    break
                if len(chosen_positions) >= target_total:
                    break
                if idx in chosen_set:
                    continue
                chosen_set.add(idx)
                chosen_positions.append(idx)
                selected_per_class[1] = int(selected_per_class.get(1, 0) + 1)
                class1_floor_fill_count += 1
            class1_floor_realized_ratio = float(selected_per_class.get(1, 0) / max(1, len(chosen_positions)))
        else:
            class1_floor_realized_ratio = float(selected_per_class.get(1, 0) / max(1, len(chosen_positions)))
        remaining_budget_after_floor = int(max(0, target_total - len(chosen_positions)))
        if use_global_fill_after_min_per_class and remaining_budget_after_floor > 0:
            threshold_per_sample = np.where(pseudo == 0, class_thresholds[0], class_thresholds[1])
            valid_all = np.where((conf >= threshold_per_sample) & (margins >= margin_threshold))[0]
            if post_floor_fill_mode == "dual_pool":
                incremental_target = int(round(remaining_budget_after_floor * class1_incremental_fill_ratio))
                incremental_target = max(0, min(remaining_budget_after_floor, incremental_target))
                class1_order = ordered_valid_by_class[1]
                if class1_post_floor_incremental_fill_enabled and incremental_target > 0:
                    for idx in class1_order.tolist():
                        if class1_post_floor_incremental_fill_count >= incremental_target:
                            break
                        if len(chosen_positions) >= target_total:
                            break
                        if idx in chosen_set:
                            continue
                        if class1_cap_count is not None and selected_per_class[1] >= class1_cap_count:
                            break
                        chosen_set.add(idx)
                        chosen_positions.append(idx)
                        selected_per_class[1] = int(selected_per_class.get(1, 0) + 1)
                        class1_post_floor_incremental_fill_count += 1
                remaining_budget_for_global = int(max(0, target_total - len(chosen_positions)))
                global_order = valid_all[np.argsort(score[valid_all])[::-1]] if valid_all.size else np.asarray([], dtype=np.int64)
            elif post_floor_fill_mode == "classwise_normalized_global":
                normalized_score = _classwise_normalized_scores(
                    score=score,
                    pseudo=pseudo,
                    valid_indices=valid_all,
                    method=classwise_score_norm,
                )
                if valid_all.size:
                    keys = np.stack(
                        [
                            score[valid_all].astype(np.float64),
                            normalized_score[valid_all].astype(np.float64),
                        ],
                        axis=0,
                    )
                    order = np.lexsort(keys)
                    global_order = valid_all[order[::-1]]
                else:
                    global_order = np.asarray([], dtype=np.int64)
                remaining_budget_for_global = remaining_budget_after_floor
            else:
                global_order = valid_all[np.argsort(score[valid_all])[::-1]] if valid_all.size else np.asarray([], dtype=np.int64)
                remaining_budget_for_global = remaining_budget_after_floor
            for idx in global_order.tolist():
                if remaining_budget_for_global <= 0:
                    break
                if len(chosen_positions) >= target_total:
                    break
                if idx in chosen_set:
                    continue
                cls = int(pseudo[idx])
                if cls == 1 and class1_cap_count is not None and selected_per_class[1] >= class1_cap_count:
                    continue
                if cls == 0 and class0_cap_count is not None and selected_per_class[0] >= class0_cap_count:
                    continue
                chosen_set.add(idx)
                chosen_positions.append(idx)
                selected_per_class[cls] = int(selected_per_class.get(cls, 0) + 1)
                global_fill_count += 1
                remaining_budget_for_global -= 1
                if cls == 0:
                    global_fill_class0_count += 1
                else:
                    global_fill_class1_count += 1
                    class1_post_floor_incremental_fill_count += 1
        chosen_positions = sorted(chosen_positions)
    else:
        raise ValueError(f"Unsupported selection_balance_mode: {selection_balance_mode}")

    chosen_positions = sorted(set(chosen_positions))
    selected_positions = np.asarray(chosen_positions, dtype=np.int64)
    if selected_positions.size == 0:
        topk = max(1, int(round(total * float(config["fallback_fraction"]))))
        selected_positions = np.argsort(score)[::-1][:topk].astype(np.int64)
        selected_per_class = {
            0: int(np.sum(pseudo[selected_positions] == 0)),
            1: int(np.sum(pseudo[selected_positions] == 1)),
        }

    collapse_flag = bool(selected_per_class.get(1, 0) == 0 or selected_per_class.get(0, 0) == 0)
    overlap_prev = 0.0
    label_consistency_prev = 0.0
    if previous_state is not None and previous_state.selected_positions.size > 0:
        prev_set = set(previous_state.selected_positions.tolist())
        cur_set = set(selected_positions.tolist())
        inter = prev_set & cur_set
        union = prev_set | cur_set
        overlap_prev = float(len(inter) / max(1, len(union)))
        if inter:
            prev_labels = {int(pos): int(lbl) for pos, lbl in zip(previous_state.selected_positions.tolist(), previous_state.pseudo_labels.tolist())}
            cur_labels = {int(pos): int(pseudo[pos]) for pos in inter}
            consistent = sum(int(prev_labels[pos] == cur_labels[pos]) for pos in inter)
            label_consistency_prev = float(consistent / len(inter))

    route_ids, route_diagnostics = _route_selected_pseudo_labels(
        selected_positions=selected_positions,
        pseudo=pseudo,
        selection_probs=selection_probs.numpy(),
        score=score,
        config=config,
        previous_state=previous_state,
    )

    diagnostics = {
        "proto_selection_mode": proto_selection_mode,
        "proto_weight": float(proto_weight),
        "proto_gate_pass_rate": float(proto_gate_pass_total / max(1, base_valid_total)),
        "quota_fill_from_proto_gate_ratio": float(
            sum(proto_gate_primary_selected_per_class.values()) / max(1, selected_positions.size)
        ),
        "quota_fill_fallback_ratio": float(
            sum(proto_gate_fallback_selected_per_class.values()) / max(1, selected_positions.size)
        ),
        "selection_balance_mode": selection_balance_mode,
        "selection_temperature": selection_temperature,
        "post_floor_fill_mode": post_floor_fill_mode,
        "class1_incremental_fill_ratio": float(class1_incremental_fill_ratio),
        "classwise_score_norm": classwise_score_norm,
        "class1_post_floor_incremental_fill_enabled": bool(class1_post_floor_incremental_fill_enabled),
        "class1_ratio_floor": class1_ratio_floor,
        "class1_ratio_cap": class1_ratio_cap,
        "class0_ratio_cap": class0_ratio_cap,
        "class1_floor_mode": class1_floor_mode,
        "class1_floor_fill_enabled": bool(class1_floor_fill_enabled),
        "class1_floor_reserve_before_global_fill": bool(class1_floor_reserve_before_global_fill),
        "class1_floor_applied_epochwise": bool(class1_floor_applied_epochwise),
        "class1_floor_active": bool(class1_floor_active),
        "class1_floor_fill_count": int(class1_floor_fill_count),
        "class1_floor_realized_ratio": float(class1_floor_realized_ratio),
        "class1_post_floor_incremental_fill_count": int(class1_post_floor_incremental_fill_count),
        "class1_post_floor_incremental_fill_ratio": float(
            class1_post_floor_incremental_fill_count / max(1, target_total - min_per_class_fill_count - class1_floor_fill_count)
        ),
        "target_total": int(target_total),
        "quota_class0": int(quota_per_class.get(0, 0)),
        "quota_class1": int(quota_per_class.get(1, 0)),
        "valid_class0": int(valid_per_class.get(0, 0)),
        "valid_class1": int(valid_per_class.get(1, 0)),
        "valid_total": int(valid_per_class.get(0, 0) + valid_per_class.get(1, 0)),
        "all_target_predicted_positive_ratio": float(all_target_predicted_positive_ratio),
        "quota_binding_class0": bool(
            quota_per_class.get(0, 0) > 0
            and valid_per_class.get(0, 0) > quota_per_class.get(0, 0)
            and selected_per_class.get(0, 0) >= quota_per_class.get(0, 0)
        ),
        "quota_binding_class1": bool(
            quota_per_class.get(1, 0) > 0
            and valid_per_class.get(1, 0) > quota_per_class.get(1, 0)
            and selected_per_class.get(1, 0) >= quota_per_class.get(1, 0)
        ),
        "global_fill_count": int(global_fill_count),
        "global_fill_class0_count": int(global_fill_class0_count),
        "global_fill_class1_count": int(global_fill_class1_count),
        "min_per_class_fill_count": int(min_per_class_fill_count),
        "remaining_budget_after_min_per_class": int(remaining_budget_after_min_per_class),
        "remaining_budget_after_floor": int(remaining_budget_after_floor),
        "realized_class1_ratio": float(selected_per_class.get(1, 0) / max(1, selected_positions.size)),
        "selected_class0_score_q25": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 0])["q25"])
        if selected_positions.size
        else 0.0,
        "selected_class0_score_q50": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 0])["q50"])
        if selected_positions.size
        else 0.0,
        "selected_class0_score_q75": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 0])["q75"])
        if selected_positions.size
        else 0.0,
        "selected_class1_score_q25": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 1])["q25"])
        if selected_positions.size
        else 0.0,
        "selected_class1_score_q50": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 1])["q50"])
        if selected_positions.size
        else 0.0,
        "selected_class1_score_q75": float(_score_quantiles(score[selected_positions][pseudo[selected_positions] == 1])["q75"])
        if selected_positions.size
        else 0.0,
        "source_target_prototype_distance_class0": -1.0,
        "source_target_prototype_distance_class1": -1.0,
        "selected_score_mean": float(np.mean(conf[selected_positions] + float(config["margin_weight"]) * margins[selected_positions]))
        if selected_positions.size
        else 0.0,
        "selected_proto_agree_rate": float(np.mean(proto_agree[selected_positions])) if selected_positions.size else 0.0,
        "selected_proto_margin_mean": float(np.mean(proto_margin[selected_positions])) if selected_positions.size else 0.0,
        "selected_proto_margin_q25": float(_score_quantiles(proto_margin[selected_positions])["q25"]) if selected_positions.size else 0.0,
        "selected_proto_margin_q50": float(_score_quantiles(proto_margin[selected_positions])["q50"]) if selected_positions.size else 0.0,
        "selected_proto_margin_q75": float(_score_quantiles(proto_margin[selected_positions])["q75"]) if selected_positions.size else 0.0,
        "selected_class0_proto_margin_mean": float(np.mean(proto_margin[selected_positions][pseudo[selected_positions] == 0]))
        if np.any(pseudo[selected_positions] == 0)
        else 0.0,
        "selected_class1_proto_margin_mean": float(np.mean(proto_margin[selected_positions][pseudo[selected_positions] == 1]))
        if np.any(pseudo[selected_positions] == 1)
        else 0.0,
    }
    diagnostics.update(route_diagnostics)

    return SelectionState(
        selected_positions=selected_positions,
        raw_indices=np.asarray(raw_indices, dtype=np.int64)[selected_positions],
        pseudo_labels=pseudo[selected_positions],
        pseudo_probs=selection_probs.numpy()[selected_positions].astype(np.float32),
        confidences=conf[selected_positions],
        margins=margins[selected_positions],
        scores=score[selected_positions].astype(np.float32),
        route_ids=route_ids,
        selected_per_class=selected_per_class,
        selected_fraction=selection_fraction,
        collapse_flag=collapse_flag,
        overlap_prev=overlap_prev,
        label_consistency_prev=label_consistency_prev,
        diagnostics=diagnostics,
    )


def update_ema_model(teacher_model, student_model, decay: float) -> None:
    with torch.no_grad():
        for teacher_param, student_param in zip(teacher_model.parameters(), student_model.parameters()):
            teacher_param.data.mul_(float(decay)).add_(student_param.data, alpha=1.0 - float(decay))


def compute_class_prototypes(features: torch.Tensor, labels: torch.Tensor, num_classes: int = 2) -> Dict[int, torch.Tensor]:
    features = F.normalize(features.float(), dim=1)
    prototypes: Dict[int, torch.Tensor] = {}
    for cls in range(int(num_classes)):
        mask = labels == int(cls)
        if torch.count_nonzero(mask).item() > 0:
            prototypes[int(cls)] = F.normalize(features[mask].mean(dim=0), dim=0)
    return prototypes


def ema_update_prototypes(
    memory: Dict[int, torch.Tensor],
    current: Dict[int, torch.Tensor],
    decay: float,
) -> Dict[int, torch.Tensor]:
    out = dict(memory)
    for cls, vector in current.items():
        if cls not in out:
            out[cls] = vector.detach().cpu()
        else:
            merged = float(decay) * out[cls] + (1.0 - float(decay)) * vector.detach().cpu()
            out[cls] = F.normalize(merged, dim=0)
    return out


def _prototype_loss(
    source_features: torch.Tensor,
    source_labels: torch.Tensor,
    target_features: Optional[torch.Tensor],
    target_pseudo: Optional[torch.Tensor],
    source_proto_memory: Dict[int, torch.Tensor],
    target_proto_memory: Dict[int, torch.Tensor],
    alignment_weight: float,
    target_compactness_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = source_features.device
    total_loss = torch.tensor(0.0, device=device)
    metrics = {"proto_alignment": 0.0, "target_compactness": 0.0}
    if target_features is not None and target_pseudo is not None and target_proto_memory:
        losses = []
        for cls, proto in target_proto_memory.items():
            mask = target_pseudo == int(cls)
            if torch.count_nonzero(mask).item() == 0:
                continue
            proto_tensor = proto.to(device)
            losses.append(F.mse_loss(F.normalize(target_features[mask], dim=1), proto_tensor.expand_as(target_features[mask])))
        if losses:
            compactness = torch.stack(losses).mean()
            total_loss = total_loss + float(target_compactness_weight) * compactness
            metrics["target_compactness"] = float(compactness.detach().cpu())
    align_terms = []
    for cls, source_proto in source_proto_memory.items():
        if cls in target_proto_memory:
            align_terms.append(F.mse_loss(source_proto.to(device), target_proto_memory[cls].to(device)))
    if align_terms:
        align_loss = torch.stack(align_terms).mean()
        total_loss = total_loss + float(alignment_weight) * align_loss
        metrics["proto_alignment"] = float(align_loss.detach().cpu())
    return total_loss, metrics


def _save_selection_history_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "selected_fraction",
                "selected_total",
                "selected_class0",
                "selected_class1",
                "selected_strong_total",
                "selected_weak_total",
                "selected_ignored_total",
                "strong_class0",
                "strong_class1",
                "weak_class0",
                "weak_class1",
                "ignored_class0",
                "ignored_class1",
                "strong_fraction",
                "weak_fraction",
                "ignored_fraction",
                "stability_promoted_ratio",
                "selected_class1_ratio",
                "confidence_mean",
                "margin_mean",
                "collapse_flag",
                "overlap_prev",
                "label_consistency_prev",
            ],
        ).writeheader()


def _save_train_history_header(path: Path, use_teacher: bool, use_prototypes: bool) -> None:
    fields = [
        "epoch",
        "source_ce",
        "source_semantic_weight_mean",
        "source_semantic_weight_q25",
        "source_semantic_weight_q50",
        "source_semantic_weight_q75",
        "pseudo_ce",
        "weak_soft_loss",
        "consistency_loss",
        "domain_adv_loss",
        "domain_adv_ramp",
        "proto_alignment_loss",
        "target_compactness_loss",
        "selected_target",
        "selected_strong_total",
        "selected_weak_total",
        "selected_ignored_total",
        "source_val_loss",
        "source_val_accuracy",
        "source_val_precision",
        "source_val_recall",
        "source_val_f1",
        "source_val_positive_recall",
        "is_best",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()


def _save_selection_diagnostics_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "selection_balance_mode",
                "selection_temperature",
                "post_floor_fill_mode",
                "class1_incremental_fill_ratio",
                "classwise_score_norm",
                "class1_post_floor_incremental_fill_enabled",
                "class1_ratio_floor",
                "class1_ratio_cap",
                "class0_ratio_cap",
                "class1_floor_mode",
                "class1_floor_fill_enabled",
                "class1_floor_reserve_before_global_fill",
                "class1_floor_applied_epochwise",
                "class1_floor_active",
                "class1_floor_fill_count",
                "class1_floor_realized_ratio",
                "class1_post_floor_incremental_fill_count",
                "class1_post_floor_incremental_fill_ratio",
                "target_total",
                "quota_class0",
                "quota_class1",
                "valid_class0",
                "valid_class1",
                "valid_total",
                "all_target_predicted_positive_ratio",
                "quota_binding_class0",
                "quota_binding_class1",
                "global_fill_count",
                "global_fill_class0_count",
                "global_fill_class1_count",
                "min_per_class_fill_count",
                "remaining_budget_after_min_per_class",
                "remaining_budget_after_floor",
                "selected_total",
                "selected_class0",
                "selected_class1",
                "selected_strong_total",
                "selected_weak_total",
                "selected_ignored_total",
                "strong_class0",
                "strong_class1",
                "weak_class0",
                "weak_class1",
                "ignored_class0",
                "ignored_class1",
                "selected_fraction",
                "strong_fraction",
                "weak_fraction",
                "ignored_fraction",
                "stability_promoted_ratio",
                "selected_class1_ratio",
                "realized_class1_ratio",
                "selected_class0_score_q25",
                "selected_class0_score_q50",
                "selected_class0_score_q75",
                "selected_class1_score_q25",
                "selected_class1_score_q50",
                "selected_class1_score_q75",
                "proto_selection_mode",
                "proto_weight",
                "proto_gate_pass_rate",
                "quota_fill_from_proto_gate_ratio",
                "quota_fill_fallback_ratio",
                "selected_proto_agree_rate",
                "selected_proto_margin_mean",
                "selected_proto_margin_q25",
                "selected_proto_margin_q50",
                "selected_proto_margin_q75",
                "selected_class0_proto_margin_mean",
                "selected_class1_proto_margin_mean",
                "source_target_prototype_distance_class0",
                "source_target_prototype_distance_class1",
                "confidence_mean",
                "margin_mean",
                "selected_score_mean",
                "pseudo_routing_mode",
                "routing_class0_strong_cutoff",
                "routing_class0_weak_cutoff",
                "routing_class0_ignore_cutoff",
                "routing_class1_strong_cutoff",
                "routing_class1_weak_cutoff",
                "routing_class1_ignore_cutoff",
                "collapse_flag",
                "overlap_prev",
                "label_consistency_prev",
            ],
        ).writeheader()


def _save_teacher_history_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "teacher_student_agreement",
                "teacher_student_kl",
            ],
        ).writeheader()


def _save_prototype_history_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "source_proto_updates_class0",
                "source_proto_updates_class1",
                "target_proto_updates_class0",
                "target_proto_updates_class1",
                "alignment_ramp",
            ],
        ).writeheader()


def _save_svm_gate_diagnostics_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "event",
                "svm_backend",
                "source_class0_count",
                "source_class1_count",
                "target_pseudo_class0_count",
                "target_pseudo_class1_count",
                "selected_class0_count",
                "selected_class1_count",
                "margin_abs_mean",
                "margin_abs_q25",
                "margin_abs_q50",
                "margin_abs_q75",
                "margin_min",
                "margin_max",
                "gate_coverage",
            ],
        ).writeheader()


def _save_residual_transfer_diagnostics_header(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "event",
                "gamma",
                "midpoint_alpha",
                "class0_enabled",
                "class1_enabled",
                "selected_class0_count",
                "selected_class1_count",
                "shifted_class0_count",
                "shifted_class1_count",
                "shifted_total_count",
                "delta_l2_class0",
                "delta_l2_class1",
                "source_target_proto_l2_class0",
                "source_target_proto_l2_class1",
            ],
        ).writeheader()


def train_balanced_uda(
    model,
    bundle,
    device: torch.device,
    config: Dict[str, object],
    output_dir: Path,
    log,
    use_teacher: bool,
    use_prototypes: bool,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    train_history_path = output_dir / "logs" / "train_history.csv"
    selection_history_path = output_dir / "logs" / "selection_history.csv"
    selection_diagnostics_path = output_dir / "logs" / "selection_diagnostics.csv"
    teacher_history_path = output_dir / "logs" / "teacher_history.csv"
    prototype_history_path = output_dir / "logs" / "prototype_history.csv"
    svm_gate_diagnostics_path = output_dir / "svm_gate_diagnostics.csv"
    residual_transfer_diagnostics_path = output_dir / "residual_transfer_diagnostics.csv"
    _save_train_history_header(train_history_path, use_teacher=use_teacher, use_prototypes=use_prototypes)
    _save_selection_history_header(selection_history_path)
    _save_selection_diagnostics_header(selection_diagnostics_path)
    _save_svm_gate_diagnostics_header(svm_gate_diagnostics_path)
    _save_residual_transfer_diagnostics_header(residual_transfer_diagnostics_path)
    if use_teacher:
        _save_teacher_history_header(teacher_history_path)
    if use_prototypes:
        _save_prototype_history_header(prototype_history_path)

    teacher_model = None
    if use_teacher:
        teacher_model = build_experiment_model(config["init_checkpoint"], device=device, config=config)
        teacher_model.load_state_dict(model.state_dict())
        teacher_model.eval()

    use_domain_adv = bool(config.get("use_domain_adv", False))
    domain_disc = None
    if use_domain_adv:
        domain_disc = DomainDiscriminator(
            input_dim=int(config.get("domain_disc_input_dim", 32)),
            hidden_dim=int(config.get("domain_disc_hidden", 64)),
        ).to(device)

    optim_params = list(model.parameters())
    if domain_disc is not None:
        optim_params.extend(domain_disc.parameters())

    optimizer = torch.optim.AdamW(
        optim_params,
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best_path = output_dir / "checkpoints" / "best.pt"
    last_path = output_dir / "checkpoints" / "last.pt"
    best_acc = float("-inf")
    best_loss = float("inf")
    best_epoch = 0
    best_source_val = {}
    previous_selection: Optional[SelectionState] = None
    current_selection_epoch = 0
    best_selection_snapshot = _selection_snapshot(None)
    current_selected_dataset: Optional[SelectedTargetDataset] = None
    latest_transfer_summary: Dict[str, object] = {
        "svm_gate_enabled": bool(config.get("use_svm_gated_residual_transfer", False)),
        "target_true_labels_used_for_svm_gate": False,
        "target_true_labels_used_for_target_prototype": False,
    }
    source_proto_memory: Dict[int, torch.Tensor] = {}
    target_proto_memory: Dict[int, torch.Tensor] = {}
    proto_selection_mode = str(config.get("proto_selection_mode", "none"))
    svm_gate_enabled = bool(config.get("use_svm_gated_residual_transfer", False))
    source_only_mode = bool(config.get("source_only_mode", False))
    source_purity = dict(bundle.stats.get("source_semantic_purity", {}))
    early_stop_patience = int(config.get("early_stop_patience", 0) or 0)
    early_stop_counter = 0
    run_completion_status = "natural_completed"
    last_completed_epoch = 0

    if source_only_mode:
        log("SOURCE-ONLY MODE enabled: target unlabeled training path is disabled; target set is reserved for final post-hoc evaluation only")

    for epoch in range(1, int(config["epochs"]) + 1):
        selection_fraction = float(config["selection_fraction_start"]) + (
            float(config["selection_fraction_end"]) - float(config["selection_fraction_start"])
        ) * ((epoch - 1) / max(1, int(config["epochs"]) - 1))
        refresh = previous_selection is None or ((epoch - 1) % int(config["refresh_interval"]) == 0)
        teacher_agreement = 0.0
        teacher_kl = 0.0
        ramp = min(1.0, max(0.0, (epoch - 1) / max(1, int(config["alignment_ramp_epochs"]))))
        domain_adv_ramp = min(1.0, max(0.0, (epoch - 1) / max(1, int(config.get("domain_adv_ramp_epochs", 1)))))

        if refresh and not source_only_mode:
            if hasattr(bundle.target_dataset, "set_residual_transfer_active"):
                bundle.target_dataset.set_residual_transfer_active(False)
            selector_model = teacher_model if teacher_model is not None else model
            target_pred = collect_unlabeled_target_predictions(
                model=selector_model,
                dataset=bundle.target_dataset,
                device=device,
                batch_size=int(config["batch_size"]),
            )
            current_source_proto: Dict[int, torch.Tensor] = {}
            source_payload = None
            if use_prototypes or proto_selection_mode != "none" or svm_gate_enabled:
                source_payload = collect_source_proj_payload(
                    model=model,
                    dataset=bundle.train_dataset,
                    device=device,
                    batch_size=int(config["batch_size"]),
                )
            if use_prototypes or proto_selection_mode != "none":
                current_source_proto = compute_class_prototypes(source_payload["proj_feat"], source_payload["labels"])
            transfer_artifacts = refresh_svm_gated_residual_transfer(
                model=model,
                bundle=bundle,
                device=device,
                batch_size=int(config["batch_size"]),
                config=config,
                epoch=epoch,
                source_payload=source_payload,
                target_stage1_payload={
                    "raw_indices": np.asarray([int(row["raw_index"]) for row in target_pred["rows"]], dtype=np.int64),
                    "features": target_pred["features"],
                },
            )
            latest_transfer_summary = dict(transfer_artifacts.summary)
            with svm_gate_diagnostics_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch",
                        "event",
                        "svm_backend",
                        "source_class0_count",
                        "source_class1_count",
                        "target_pseudo_class0_count",
                        "target_pseudo_class1_count",
                        "selected_class0_count",
                        "selected_class1_count",
                        "margin_abs_mean",
                        "margin_abs_q25",
                        "margin_abs_q50",
                        "margin_abs_q75",
                        "margin_min",
                        "margin_max",
                        "gate_coverage",
                    ],
                ).writerow(transfer_artifacts.svm_diag_row)
            with residual_transfer_diagnostics_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch",
                        "event",
                        "gamma",
                        "midpoint_alpha",
                        "class0_enabled",
                        "class1_enabled",
                        "selected_class0_count",
                        "selected_class1_count",
                        "shifted_class0_count",
                        "shifted_class1_count",
                        "shifted_total_count",
                        "delta_l2_class0",
                        "delta_l2_class1",
                        "source_target_proto_l2_class0",
                        "source_target_proto_l2_class1",
                    ],
                ).writerow(transfer_artifacts.residual_diag_row)
            log(
                f"SVM-GATE REFRESH epoch={epoch} enabled={latest_transfer_summary.get('svm_gate_enabled')} "
                f"backend={latest_transfer_summary.get('svm_backend')} "
                f"pseudo_cls0={latest_transfer_summary.get('svm_target_pseudo_class0_count')} "
                f"pseudo_cls1={latest_transfer_summary.get('svm_target_pseudo_class1_count')} "
                f"selected_cls0={latest_transfer_summary.get('svm_selected_class0_count')} "
                f"selected_cls1={latest_transfer_summary.get('svm_selected_class1_count')} "
                f"shifted={latest_transfer_summary.get('residual_shifted_sample_count')} "
                f"gate_coverage={float(latest_transfer_summary.get('residual_gate_coverage', 0.0)):.6f}"
            )
            target_proto_margin = None
            target_proto_agree = None
            target_nearest_proto_class = None
            if proto_selection_mode != "none" and 0 in current_source_proto and 1 in current_source_proto:
                proto_tensor = torch.stack([current_source_proto[0], current_source_proto[1]], dim=0)
                sim = torch.matmul(target_pred["features"], proto_tensor.T).cpu().numpy()
                target_pseudo = torch.argmax(target_pred["probs"], dim=1).numpy().astype(np.int64)
                target_nearest_proto_class = np.argmax(sim, axis=1).astype(np.int64)
                target_proto_agree = target_nearest_proto_class == target_pseudo
                target_proto_margin = sim[np.arange(sim.shape[0]), target_pseudo] - sim[np.arange(sim.shape[0]), 1 - target_pseudo]
            selection_cfg = dict(config)
            selection_cfg["selection_fraction"] = selection_fraction
            selection_cfg["selection_epoch"] = epoch
            previous = previous_selection
            previous_selection = select_balanced_pseudo_labels(
                logits=target_pred["logits"],
                probs=target_pred["probs"],
                dataset_positions=[int(row["dataset_position"]) for row in target_pred["rows"]],
                raw_indices=[int(row["raw_index"]) for row in target_pred["rows"]],
                config=selection_cfg,
                previous_state=previous,
                proto_margin=target_proto_margin,
                proto_agree=target_proto_agree,
                nearest_proto_class=target_nearest_proto_class,
            )
            current_selection_epoch = epoch
            current_selected_dataset = SelectedTargetDataset(
                base_dataset=bundle.target_dataset,
                raw_indices=previous_selection.raw_indices.tolist(),
                pseudo_labels=previous_selection.pseudo_labels.tolist(),
                pseudo_probs=previous_selection.pseudo_probs.tolist(),
                route_ids=previous_selection.route_ids.tolist(),
                time_noise_std=float(config.get("target_time_noise_std", 0.0)),
                freq_noise_std=float(config.get("target_freq_noise_std", 0.0)),
                time_mask_ratio=float(config.get("target_time_mask_ratio", 0.0)),
            )
            with selection_history_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch",
                        "selected_fraction",
                        "selected_total",
                        "selected_class0",
                        "selected_class1",
                        "selected_strong_total",
                        "selected_weak_total",
                        "selected_ignored_total",
                        "strong_class0",
                        "strong_class1",
                        "weak_class0",
                        "weak_class1",
                        "ignored_class0",
                        "ignored_class1",
                        "strong_fraction",
                        "weak_fraction",
                        "ignored_fraction",
                        "stability_promoted_ratio",
                        "selected_class1_ratio",
                        "confidence_mean",
                        "margin_mean",
                        "collapse_flag",
                        "overlap_prev",
                        "label_consistency_prev",
                    ],
                    ).writerow(
                        {
                            "epoch": epoch,
                            "selected_fraction": previous_selection.selected_fraction,
                            "selected_total": int(previous_selection.selected_positions.size),
                        "selected_class0": int(previous_selection.selected_per_class.get(0, 0)),
                        "selected_class1": int(previous_selection.selected_per_class.get(1, 0)),
                        "selected_strong_total": int(previous_selection.diagnostics.get("selected_strong_total", 0)),
                        "selected_weak_total": int(previous_selection.diagnostics.get("selected_weak_total", 0)),
                        "selected_ignored_total": int(previous_selection.diagnostics.get("selected_ignored_total", 0)),
                        "strong_class0": int(previous_selection.diagnostics.get("strong_class0", 0)),
                        "strong_class1": int(previous_selection.diagnostics.get("strong_class1", 0)),
                        "weak_class0": int(previous_selection.diagnostics.get("weak_class0", 0)),
                        "weak_class1": int(previous_selection.diagnostics.get("weak_class1", 0)),
                        "ignored_class0": int(previous_selection.diagnostics.get("ignored_class0", 0)),
                        "ignored_class1": int(previous_selection.diagnostics.get("ignored_class1", 0)),
                        "strong_fraction": float(previous_selection.diagnostics.get("strong_fraction", 0.0)),
                        "weak_fraction": float(previous_selection.diagnostics.get("weak_fraction", 0.0)),
                        "ignored_fraction": float(previous_selection.diagnostics.get("ignored_fraction", 0.0)),
                        "stability_promoted_ratio": float(previous_selection.diagnostics.get("stability_promoted_ratio", 0.0)),
                        "selected_class1_ratio": float(previous_selection.selected_per_class.get(1, 0) / max(1, previous_selection.selected_positions.size)),
                        "confidence_mean": float(np.mean(previous_selection.confidences)) if previous_selection.confidences.size else 0.0,
                        "margin_mean": float(np.mean(previous_selection.margins)) if previous_selection.margins.size else 0.0,
                        "collapse_flag": bool(previous_selection.collapse_flag),
                        "overlap_prev": float(previous_selection.overlap_prev),
                            "label_consistency_prev": float(previous_selection.label_consistency_prev),
                        }
                    )
            if use_prototypes:
                log(f"PROTO REFRESH epoch={epoch} source=train-set target=selected-pseudo")
                if source_payload is None:
                    source_summary, source_rows, source_payload = evaluate_model(
                        model=model,
                        dataset=bundle.train_dataset,
                        device=device,
                        batch_size=int(config["batch_size"]),
                        batch_builder=source_batch_builder,
                    )
                    del source_summary, source_rows
                    current_source_proto = compute_class_prototypes(source_payload["proj_feat"], source_payload["labels"])
                selected_target_features = target_pred["features"][previous_selection.selected_positions]
                selected_target_labels = torch.as_tensor(previous_selection.pseudo_labels, dtype=torch.long)
                current_target_proto = compute_class_prototypes(selected_target_features, selected_target_labels)
                source_proto_memory = ema_update_prototypes(source_proto_memory, current_source_proto, decay=float(config["prototype_ema"]))
                target_proto_memory = ema_update_prototypes(target_proto_memory, current_target_proto, decay=float(config["prototype_ema"]))
                with prototype_history_path.open("a", encoding="utf-8", newline="") as f:
                    csv.DictWriter(
                        f,
                        fieldnames=[
                            "epoch",
                            "source_proto_updates_class0",
                            "source_proto_updates_class1",
                            "target_proto_updates_class0",
                            "target_proto_updates_class1",
                            "alignment_ramp",
                        ],
                    ).writerow(
                        {
                            "epoch": epoch,
                            "source_proto_updates_class0": int(0 in current_source_proto),
                            "source_proto_updates_class1": int(1 in current_source_proto),
                            "target_proto_updates_class0": int(0 in current_target_proto),
                            "target_proto_updates_class1": int(1 in current_target_proto),
                            "alignment_ramp": float(ramp),
                        }
                    )
                log(
                    f"PROTO READY epoch={epoch} source_cls={(int(0 in current_source_proto), int(1 in current_source_proto))} "
                    f"target_cls={(int(0 in current_target_proto), int(1 in current_target_proto))} ramp={ramp:.4f}"
                )
                previous_selection.diagnostics["source_target_prototype_distance_class0"] = float(
                    torch.norm(current_source_proto[0] - current_target_proto[0]).item()
                ) if 0 in current_source_proto and 0 in current_target_proto else -1.0
                previous_selection.diagnostics["source_target_prototype_distance_class1"] = float(
                    torch.norm(current_source_proto[1] - current_target_proto[1]).item()
                ) if 1 in current_source_proto and 1 in current_target_proto else -1.0
            with selection_diagnostics_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch",
                        "selection_balance_mode",
                        "selection_temperature",
                        "post_floor_fill_mode",
                        "class1_incremental_fill_ratio",
                        "classwise_score_norm",
                        "class1_post_floor_incremental_fill_enabled",
                        "class1_ratio_floor",
                        "class1_ratio_cap",
                        "class0_ratio_cap",
                        "class1_floor_mode",
                        "class1_floor_fill_enabled",
                        "class1_floor_reserve_before_global_fill",
                        "class1_floor_applied_epochwise",
                        "class1_floor_active",
                        "class1_floor_fill_count",
                        "class1_floor_realized_ratio",
                        "class1_post_floor_incremental_fill_count",
                        "class1_post_floor_incremental_fill_ratio",
                        "target_total",
                        "quota_class0",
                        "quota_class1",
                        "valid_class0",
                        "valid_class1",
                        "valid_total",
                        "all_target_predicted_positive_ratio",
                        "quota_binding_class0",
                        "quota_binding_class1",
                        "global_fill_count",
                        "global_fill_class0_count",
                        "global_fill_class1_count",
                        "min_per_class_fill_count",
                        "remaining_budget_after_min_per_class",
                        "remaining_budget_after_floor",
                        "selected_total",
                        "selected_class0",
                        "selected_class1",
                        "selected_strong_total",
                        "selected_weak_total",
                        "selected_ignored_total",
                        "strong_class0",
                        "strong_class1",
                        "weak_class0",
                        "weak_class1",
                        "ignored_class0",
                        "ignored_class1",
                        "selected_fraction",
                        "strong_fraction",
                        "weak_fraction",
                        "ignored_fraction",
                        "stability_promoted_ratio",
                        "selected_class1_ratio",
                        "realized_class1_ratio",
                        "selected_class0_score_q25",
                        "selected_class0_score_q50",
                        "selected_class0_score_q75",
                        "selected_class1_score_q25",
                        "selected_class1_score_q50",
                        "selected_class1_score_q75",
                        "proto_selection_mode",
                        "proto_weight",
                        "proto_gate_pass_rate",
                        "quota_fill_from_proto_gate_ratio",
                        "quota_fill_fallback_ratio",
                        "selected_proto_agree_rate",
                        "selected_proto_margin_mean",
                        "selected_proto_margin_q25",
                        "selected_proto_margin_q50",
                        "selected_proto_margin_q75",
                        "selected_class0_proto_margin_mean",
                        "selected_class1_proto_margin_mean",
                        "source_target_prototype_distance_class0",
                        "source_target_prototype_distance_class1",
                        "confidence_mean",
                        "margin_mean",
                        "selected_score_mean",
                        "pseudo_routing_mode",
                        "routing_class0_strong_cutoff",
                        "routing_class0_weak_cutoff",
                        "routing_class0_ignore_cutoff",
                        "routing_class1_strong_cutoff",
                        "routing_class1_weak_cutoff",
                        "routing_class1_ignore_cutoff",
                        "collapse_flag",
                        "overlap_prev",
                        "label_consistency_prev",
                    ],
                ).writerow(
                    {
                        "epoch": epoch,
                        "selection_balance_mode": previous_selection.diagnostics.get("selection_balance_mode", "hard_quota"),
                        "selection_temperature": previous_selection.diagnostics.get("selection_temperature", 1.0),
                        "post_floor_fill_mode": previous_selection.diagnostics.get("post_floor_fill_mode", "global_only"),
                        "class1_incremental_fill_ratio": previous_selection.diagnostics.get("class1_incremental_fill_ratio", 0.0),
                        "classwise_score_norm": previous_selection.diagnostics.get("classwise_score_norm", "none"),
                        "class1_post_floor_incremental_fill_enabled": previous_selection.diagnostics.get(
                            "class1_post_floor_incremental_fill_enabled",
                            False,
                        ),
                        "class1_ratio_floor": previous_selection.diagnostics.get("class1_ratio_floor", ""),
                        "class1_ratio_cap": previous_selection.diagnostics.get("class1_ratio_cap", ""),
                        "class0_ratio_cap": previous_selection.diagnostics.get("class0_ratio_cap", ""),
                        "class1_floor_mode": previous_selection.diagnostics.get("class1_floor_mode", ""),
                        "class1_floor_fill_enabled": previous_selection.diagnostics.get("class1_floor_fill_enabled", False),
                        "class1_floor_reserve_before_global_fill": previous_selection.diagnostics.get(
                            "class1_floor_reserve_before_global_fill",
                            False,
                        ),
                        "class1_floor_applied_epochwise": previous_selection.diagnostics.get("class1_floor_applied_epochwise", True),
                        "class1_floor_active": previous_selection.diagnostics.get("class1_floor_active", False),
                        "class1_floor_fill_count": previous_selection.diagnostics.get("class1_floor_fill_count", 0),
                        "class1_floor_realized_ratio": previous_selection.diagnostics.get(
                            "class1_floor_realized_ratio",
                            float(previous_selection.selected_per_class.get(1, 0) / max(1, previous_selection.selected_positions.size)),
                        ),
                        "class1_post_floor_incremental_fill_count": previous_selection.diagnostics.get(
                            "class1_post_floor_incremental_fill_count",
                            0,
                        ),
                        "class1_post_floor_incremental_fill_ratio": previous_selection.diagnostics.get(
                            "class1_post_floor_incremental_fill_ratio",
                            0.0,
                        ),
                        "target_total": previous_selection.diagnostics.get("target_total", 0),
                        "quota_class0": previous_selection.diagnostics.get("quota_class0", 0),
                        "quota_class1": previous_selection.diagnostics.get("quota_class1", 0),
                        "valid_class0": previous_selection.diagnostics.get("valid_class0", 0),
                        "valid_class1": previous_selection.diagnostics.get("valid_class1", 0),
                        "valid_total": previous_selection.diagnostics.get("valid_total", 0),
                        "all_target_predicted_positive_ratio": previous_selection.diagnostics.get(
                            "all_target_predicted_positive_ratio",
                            0.0,
                        ),
                        "quota_binding_class0": previous_selection.diagnostics.get("quota_binding_class0", False),
                        "quota_binding_class1": previous_selection.diagnostics.get("quota_binding_class1", False),
                        "global_fill_count": previous_selection.diagnostics.get("global_fill_count", 0),
                        "global_fill_class0_count": previous_selection.diagnostics.get("global_fill_class0_count", 0),
                        "global_fill_class1_count": previous_selection.diagnostics.get("global_fill_class1_count", 0),
                        "min_per_class_fill_count": previous_selection.diagnostics.get("min_per_class_fill_count", 0),
                        "remaining_budget_after_min_per_class": previous_selection.diagnostics.get("remaining_budget_after_min_per_class", 0),
                        "remaining_budget_after_floor": previous_selection.diagnostics.get("remaining_budget_after_floor", 0),
                        "selected_total": int(previous_selection.selected_positions.size),
                        "selected_class0": int(previous_selection.selected_per_class.get(0, 0)),
                        "selected_class1": int(previous_selection.selected_per_class.get(1, 0)),
                        "selected_strong_total": int(previous_selection.diagnostics.get("selected_strong_total", 0)),
                        "selected_weak_total": int(previous_selection.diagnostics.get("selected_weak_total", 0)),
                        "selected_ignored_total": int(previous_selection.diagnostics.get("selected_ignored_total", 0)),
                        "strong_class0": int(previous_selection.diagnostics.get("strong_class0", 0)),
                        "strong_class1": int(previous_selection.diagnostics.get("strong_class1", 0)),
                        "weak_class0": int(previous_selection.diagnostics.get("weak_class0", 0)),
                        "weak_class1": int(previous_selection.diagnostics.get("weak_class1", 0)),
                        "ignored_class0": int(previous_selection.diagnostics.get("ignored_class0", 0)),
                        "ignored_class1": int(previous_selection.diagnostics.get("ignored_class1", 0)),
                        "selected_fraction": previous_selection.selected_fraction,
                        "strong_fraction": float(previous_selection.diagnostics.get("strong_fraction", 0.0)),
                        "weak_fraction": float(previous_selection.diagnostics.get("weak_fraction", 0.0)),
                        "ignored_fraction": float(previous_selection.diagnostics.get("ignored_fraction", 0.0)),
                        "stability_promoted_ratio": float(previous_selection.diagnostics.get("stability_promoted_ratio", 0.0)),
                        "selected_class1_ratio": float(previous_selection.selected_per_class.get(1, 0) / max(1, previous_selection.selected_positions.size)),
                        "realized_class1_ratio": previous_selection.diagnostics.get(
                            "realized_class1_ratio",
                            float(previous_selection.selected_per_class.get(1, 0) / max(1, previous_selection.selected_positions.size)),
                        ),
                        "selected_class0_score_q25": previous_selection.diagnostics.get("selected_class0_score_q25", 0.0),
                        "selected_class0_score_q50": previous_selection.diagnostics.get("selected_class0_score_q50", 0.0),
                        "selected_class0_score_q75": previous_selection.diagnostics.get("selected_class0_score_q75", 0.0),
                        "selected_class1_score_q25": previous_selection.diagnostics.get("selected_class1_score_q25", 0.0),
                        "selected_class1_score_q50": previous_selection.diagnostics.get("selected_class1_score_q50", 0.0),
                        "selected_class1_score_q75": previous_selection.diagnostics.get("selected_class1_score_q75", 0.0),
                        "proto_selection_mode": previous_selection.diagnostics.get("proto_selection_mode", "none"),
                        "proto_weight": previous_selection.diagnostics.get("proto_weight", 0.0),
                        "proto_gate_pass_rate": previous_selection.diagnostics.get("proto_gate_pass_rate", 0.0),
                        "quota_fill_from_proto_gate_ratio": previous_selection.diagnostics.get("quota_fill_from_proto_gate_ratio", 0.0),
                        "quota_fill_fallback_ratio": previous_selection.diagnostics.get("quota_fill_fallback_ratio", 0.0),
                        "selected_proto_agree_rate": previous_selection.diagnostics.get("selected_proto_agree_rate", 0.0),
                        "selected_proto_margin_mean": previous_selection.diagnostics.get("selected_proto_margin_mean", 0.0),
                        "selected_proto_margin_q25": previous_selection.diagnostics.get("selected_proto_margin_q25", 0.0),
                        "selected_proto_margin_q50": previous_selection.diagnostics.get("selected_proto_margin_q50", 0.0),
                        "selected_proto_margin_q75": previous_selection.diagnostics.get("selected_proto_margin_q75", 0.0),
                        "selected_class0_proto_margin_mean": previous_selection.diagnostics.get("selected_class0_proto_margin_mean", 0.0),
                        "selected_class1_proto_margin_mean": previous_selection.diagnostics.get("selected_class1_proto_margin_mean", 0.0),
                        "source_target_prototype_distance_class0": previous_selection.diagnostics.get(
                            "source_target_prototype_distance_class0",
                            -1.0,
                        ),
                        "source_target_prototype_distance_class1": previous_selection.diagnostics.get(
                            "source_target_prototype_distance_class1",
                            -1.0,
                        ),
                        "confidence_mean": float(np.mean(previous_selection.confidences)) if previous_selection.confidences.size else 0.0,
                        "margin_mean": float(np.mean(previous_selection.margins)) if previous_selection.margins.size else 0.0,
                        "selected_score_mean": previous_selection.diagnostics.get("selected_score_mean", 0.0),
                        "pseudo_routing_mode": previous_selection.diagnostics.get("pseudo_routing_mode", "all_hard"),
                        "routing_class0_strong_cutoff": previous_selection.diagnostics.get("routing_class0_strong_cutoff", -1.0),
                        "routing_class0_weak_cutoff": previous_selection.diagnostics.get("routing_class0_weak_cutoff", -1.0),
                        "routing_class0_ignore_cutoff": previous_selection.diagnostics.get("routing_class0_ignore_cutoff", -1.0),
                        "routing_class1_strong_cutoff": previous_selection.diagnostics.get("routing_class1_strong_cutoff", -1.0),
                        "routing_class1_weak_cutoff": previous_selection.diagnostics.get("routing_class1_weak_cutoff", -1.0),
                        "routing_class1_ignore_cutoff": previous_selection.diagnostics.get("routing_class1_ignore_cutoff", -1.0),
                        "collapse_flag": bool(previous_selection.collapse_flag),
                        "overlap_prev": float(previous_selection.overlap_prev),
                        "label_consistency_prev": float(previous_selection.label_consistency_prev),
                    }
                )
            route_by_position = {
                int(pos): int(route_id)
                for pos, route_id in zip(previous_selection.selected_positions.tolist(), previous_selection.route_ids.tolist())
            }
            proto_agree_by_position = {}
            proto_margin_by_position = {}
            nearest_proto_class_by_position = {}
            if target_proto_agree is not None and target_proto_margin is not None and target_nearest_proto_class is not None:
                proto_agree_by_position = {int(i): bool(target_proto_agree[i]) for i in range(len(target_proto_agree))}
                proto_margin_by_position = {int(i): float(target_proto_margin[i]) for i in range(len(target_proto_margin))}
                nearest_proto_class_by_position = {int(i): int(target_nearest_proto_class[i]) for i in range(len(target_nearest_proto_class))}
            save_rows_csv(
                output_dir / "results" / f"selection_epoch_{epoch:03d}.csv",
                [
                    {
                        **row,
                        "selected": int(int(row["dataset_position"]) in route_by_position),
                        "pseudo_route": PSEUDO_ROUTE_NAME[route_by_position[int(row["dataset_position"])]]
                        if int(row["dataset_position"]) in route_by_position
                        else "unselected",
                        "pseudo_route_id": route_by_position[int(row["dataset_position"])]
                        if int(row["dataset_position"]) in route_by_position
                        else -1,
                        "proto_agree": int(proto_agree_by_position.get(int(row["dataset_position"]), False)),
                        "proto_margin": float(proto_margin_by_position.get(int(row["dataset_position"]), 0.0)),
                        "nearest_proto_class": int(nearest_proto_class_by_position.get(int(row["dataset_position"]), -1)),
                    }
                    for row in target_pred["rows"]
                ],
            )
            log(
                f"SELECTION epoch={epoch} selected_total={int(previous_selection.selected_positions.size)} "
                f"proto_agree_rate={float(previous_selection.diagnostics.get('selected_proto_agree_rate', 0.0)):.4f} "
                f"strong={int(previous_selection.diagnostics.get('selected_strong_total', 0))} "
                f"weak={int(previous_selection.diagnostics.get('selected_weak_total', 0))} "
                f"ignore={int(previous_selection.diagnostics.get('selected_ignored_total', 0))} "
                f"class0={int(previous_selection.selected_per_class.get(0, 0))} "
                f"class1={int(previous_selection.selected_per_class.get(1, 0))} "
                f"collapse={previous_selection.collapse_flag}"
            )
        elif source_only_mode:
            current_selected_dataset = None

        source_epoch_dataset, source_warmup_active = _build_source_epoch_dataset(bundle.train_dataset, epoch, config)
        if source_warmup_active:
            log(
                "SOURCE WARMUP "
                f"epoch={epoch} raw_labels={source_purity.get('source_warmup_raw_labels', config.get('source_warmup_raw_labels', [0, 3]))} "
                f"sample_ratio={float(source_purity.get('source_warmup_sample_ratio', 0.0)):.6f}"
            )
        source_loader = DataLoader(
            source_epoch_dataset,
            batch_size=int(config["batch_size"]),
            shuffle=True,
            num_workers=int(config.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        target_loader = None
        target_iter = None
        if (not source_only_mode) and current_selected_dataset is not None and len(current_selected_dataset) > 0:
            target_loader = DataLoader(
                current_selected_dataset,
                batch_size=int(config["batch_size"]),
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            target_iter = iter(target_loader)

        model.train()
        source_ce_sum = 0.0
        source_weight_mean_sum = 0.0
        source_weight_q25_sum = 0.0
        source_weight_q50_sum = 0.0
        source_weight_q75_sum = 0.0
        pseudo_ce_sum = 0.0
        weak_soft_loss_sum = 0.0
        consistency_loss_sum = 0.0
        domain_adv_sum = 0.0
        proto_alignment_sum = 0.0
        target_compactness_sum = 0.0
        steps = 0
        agreements: List[float] = []
        kls: List[float] = []
        for source_batch in source_loader:
            sx_seq, sx_img, sy, sweight, *_ = source_batch
            sx_seq = sx_seq.to(device)
            sx_img = sx_img.to(device)
            sy = sy.long().to(device)
            sweight = sweight.float().to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                slogits, sprob, saux = model(sx_seq, sx_img)
                source_loss_per_sample = F.cross_entropy(slogits, sy, reduction="none")
                source_loss = (source_loss_per_sample * sweight).sum() / sweight.sum().clamp_min(1e-6)
                total_loss = float(config["source_ce_weight"]) * source_loss
                pseudo_loss = torch.tensor(0.0, device=device)
                weak_soft_loss = torch.tensor(0.0, device=device)
                consistency_loss = torch.tensor(0.0, device=device)
                domain_adv_loss = torch.tensor(0.0, device=device)
                proto_loss = torch.tensor(0.0, device=device)
                proto_metrics = {"proto_alignment": 0.0, "target_compactness": 0.0}
                if target_iter is not None:
                    try:
                        tx_seq, tx_img, tpseudo, tsoft, troute, *_ = next(target_iter)
                    except StopIteration:
                        target_iter = iter(target_loader)
                        tx_seq, tx_img, tpseudo, tsoft, troute, *_ = next(target_iter)
                    tx_seq = tx_seq.to(device)
                    tx_img = tx_img.to(device)
                    tpseudo = tpseudo.long().to(device)
                    tsoft = tsoft.to(device)
                    troute = troute.long().to(device)
                    tlogits, tprob, taux = model(tx_seq, tx_img)
                    strong_mask = troute == int(PSEUDO_ROUTE_STRONG)
                    weak_mask = troute == int(PSEUDO_ROUTE_WEAK)
                    if torch.count_nonzero(strong_mask).item() > 0:
                        pseudo_loss = F.cross_entropy(tlogits[strong_mask], tpseudo[strong_mask])
                        total_loss = total_loss + float(config["pseudo_ce_weight"]) * pseudo_loss
                    if torch.count_nonzero(weak_mask).item() > 0:
                        weak_soft_loss = _soft_pseudo_kl_loss(tlogits[weak_mask], tsoft[weak_mask])
                        total_loss = total_loss + float(config.get("weak_soft_weight", 0.0)) * weak_soft_loss
                    if domain_disc is not None:
                        domain_adv_weight = float(config.get("domain_adv_weight", 0.0)) * domain_adv_ramp
                        if domain_adv_weight > 0.0:
                            domain_features = torch.cat(
                                [
                                    saux["proj_feat"],
                                    taux["proj_feat"],
                                ],
                                dim=0,
                            )
                            domain_labels = torch.cat(
                                [
                                    torch.zeros(saux["proj_feat"].shape[0], dtype=torch.long, device=device),
                                    torch.ones(taux["proj_feat"].shape[0], dtype=torch.long, device=device),
                                ],
                                dim=0,
                            )
                            domain_logits = domain_disc(gradient_reverse(domain_features, scale=1.0))
                            domain_adv_loss = F.cross_entropy(domain_logits, domain_labels)
                            total_loss = total_loss + domain_adv_weight * domain_adv_loss
                    if teacher_model is not None:
                        with torch.no_grad():
                            teacher_logits, teacher_probs, _ = teacher_model(tx_seq, tx_img)
                        consistency_loss = F.kl_div(
                            F.log_softmax(tlogits, dim=1),
                            teacher_probs,
                            reduction="batchmean",
                        )
                        total_loss = total_loss + float(config["consistency_weight"]) * consistency_loss
                        agreements.append(float((torch.argmax(tprob, dim=1) == torch.argmax(teacher_probs, dim=1)).float().mean().item()))
                        kls.append(float(consistency_loss.detach().cpu()))
                    if use_prototypes and source_proto_memory:
                        proto_loss, proto_metrics = _prototype_loss(
                            source_features=saux["proj_feat"],
                            source_labels=sy,
                            target_features=taux["proj_feat"],
                            target_pseudo=tpseudo,
                            source_proto_memory=source_proto_memory,
                            target_proto_memory=target_proto_memory,
                            alignment_weight=float(config["prototype_alignment_weight"]) * ramp,
                            target_compactness_weight=float(config["target_compactness_weight"]),
                        )
                        total_loss = total_loss + proto_loss

            scaler.scale(total_loss).backward()
            if float(config.get("grad_clip_norm", 0.0)) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            if teacher_model is not None:
                update_ema_model(teacher_model, model, decay=float(config["teacher_ema_decay"]))

            source_ce_sum += float(source_loss.detach().cpu())
            source_weight_cpu = sweight.detach().cpu().numpy()
            source_weight_mean_sum += float(np.mean(source_weight_cpu))
            source_weight_q25_sum += float(np.quantile(source_weight_cpu, 0.25))
            source_weight_q50_sum += float(np.quantile(source_weight_cpu, 0.50))
            source_weight_q75_sum += float(np.quantile(source_weight_cpu, 0.75))
            pseudo_ce_sum += float(pseudo_loss.detach().cpu())
            weak_soft_loss_sum += float(weak_soft_loss.detach().cpu())
            consistency_loss_sum += float(consistency_loss.detach().cpu())
            domain_adv_sum += float(domain_adv_loss.detach().cpu())
            proto_alignment_sum += float(proto_metrics["proto_alignment"])
            target_compactness_sum += float(proto_metrics["target_compactness"])
            steps += 1

        if teacher_model is not None:
            teacher_agreement = float(np.mean(agreements)) if agreements else 0.0
            teacher_kl = float(np.mean(kls)) if kls else 0.0
            with teacher_history_path.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(
                    f,
                    fieldnames=["epoch", "teacher_student_agreement", "teacher_student_kl"],
                ).writerow(
                    {
                        "epoch": epoch,
                        "teacher_student_agreement": teacher_agreement,
                        "teacher_student_kl": teacher_kl,
                    }
                )

        source_val_summary, source_val_rows, source_val_payload = evaluate_model(
            model=model,
            dataset=bundle.val_dataset,
            device=device,
            batch_size=int(config["batch_size"]),
            batch_builder=source_batch_builder,
        )
        is_best = (float(source_val_summary["accuracy"]) > best_acc) or (
            float(source_val_summary["accuracy"]) == best_acc and float(source_val_summary["loss"]) < best_loss
        )
        if is_best:
            best_acc = float(source_val_summary["accuracy"])
            best_loss = float(source_val_summary["loss"])
            best_epoch = epoch
            best_source_val = dict(source_val_summary)
            best_selection_snapshot = _selection_snapshot(previous_selection, epoch=current_selection_epoch)
            early_stop_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_source_val": best_source_val,
                    "best_selection_snapshot": best_selection_snapshot,
                    "selection_metric": "source_val_accuracy_only",
                    "use_teacher": bool(use_teacher),
                    "use_prototypes": bool(use_prototypes),
                },
                best_path,
            )
            save_rows_csv(output_dir / "results" / "source_val_best_predictions.csv", source_val_rows)
            torch.save(source_val_payload, output_dir / "results" / "source_val_best_payload.pt")
            log(f"BEST UPDATE epoch={epoch} source_val_acc={best_acc:.6f} source_val_loss={best_loss:.6f}")
        else:
            early_stop_counter += 1
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_epoch": best_epoch,
                "best_source_val": best_source_val,
                "last_selection_snapshot": _selection_snapshot(previous_selection, epoch=current_selection_epoch),
                "selection_metric": "source_val_accuracy_only",
                "use_teacher": bool(use_teacher),
                "use_prototypes": bool(use_prototypes),
            },
            last_path,
        )
        with train_history_path.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "source_ce",
                    "source_semantic_weight_mean",
                    "source_semantic_weight_q25",
                    "source_semantic_weight_q50",
                    "source_semantic_weight_q75",
                    "pseudo_ce",
                    "weak_soft_loss",
                    "consistency_loss",
                    "domain_adv_loss",
                    "domain_adv_ramp",
                    "proto_alignment_loss",
                    "target_compactness_loss",
                    "selected_target",
                    "selected_strong_total",
                    "selected_weak_total",
                    "selected_ignored_total",
                    "source_val_loss",
                    "source_val_accuracy",
                    "source_val_precision",
                    "source_val_recall",
                    "source_val_f1",
                    "source_val_positive_recall",
                    "is_best",
                ],
            ).writerow(
                {
                    "epoch": epoch,
                    "source_ce": source_ce_sum / max(steps, 1),
                    "source_semantic_weight_mean": source_weight_mean_sum / max(steps, 1),
                    "source_semantic_weight_q25": source_weight_q25_sum / max(steps, 1),
                    "source_semantic_weight_q50": source_weight_q50_sum / max(steps, 1),
                    "source_semantic_weight_q75": source_weight_q75_sum / max(steps, 1),
                    "pseudo_ce": pseudo_ce_sum / max(steps, 1),
                    "weak_soft_loss": weak_soft_loss_sum / max(steps, 1),
                    "consistency_loss": consistency_loss_sum / max(steps, 1),
                    "domain_adv_loss": domain_adv_sum / max(steps, 1),
                    "domain_adv_ramp": domain_adv_ramp,
                    "proto_alignment_loss": proto_alignment_sum / max(steps, 1),
                    "target_compactness_loss": target_compactness_sum / max(steps, 1),
                    "selected_target": 0 if previous_selection is None else int(previous_selection.selected_positions.size),
                    "selected_strong_total": 0 if previous_selection is None else int(previous_selection.diagnostics.get("selected_strong_total", 0)),
                    "selected_weak_total": 0 if previous_selection is None else int(previous_selection.diagnostics.get("selected_weak_total", 0)),
                    "selected_ignored_total": 0 if previous_selection is None else int(previous_selection.diagnostics.get("selected_ignored_total", 0)),
                    "source_val_loss": float(source_val_summary["loss"]),
                    "source_val_accuracy": float(source_val_summary["accuracy"]),
                    "source_val_precision": float(source_val_summary["precision"]),
                    "source_val_recall": float(source_val_summary["recall"]),
                    "source_val_f1": float(source_val_summary["f1"]),
                    "source_val_positive_recall": float(source_val_summary["positive_recall"]),
                    "is_best": bool(is_best),
                }
            )
        log(
            f"EPOCH {epoch}/{int(config['epochs'])} source_ce={source_ce_sum / max(steps,1):.6f} "
            f"pseudo_ce={pseudo_ce_sum / max(steps,1):.6f} weak_soft={weak_soft_loss_sum / max(steps,1):.6f} "
            f"domain_adv={domain_adv_sum / max(steps,1):.6f} "
            f"selected_target={0 if previous_selection is None else int(previous_selection.selected_positions.size)} "
            f"source_val_acc={source_val_summary['accuracy']:.6f} source_val_f1={source_val_summary['f1']:.6f} best={is_best}"
        )
        last_completed_epoch = epoch
        if early_stop_patience > 0 and early_stop_counter >= early_stop_patience:
            run_completion_status = "early_stopped"
            log(
                f"EARLY STOP epoch={epoch} patience={early_stop_patience} "
                f"best_epoch={best_epoch} best_source_val_acc={best_acc:.6f}"
            )
            break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    log(
        f"EVAL START checkpoint=best.pt best_epoch={int(checkpoint['best_epoch'])} "
        f"selection_metric=source_val_accuracy_only target_labels_used_for_selection=False"
    )
    final_transfer_artifacts = refresh_svm_gated_residual_transfer(
        model=model,
        bundle=bundle,
        device=device,
        batch_size=int(config["batch_size"]),
        config=config,
        epoch=int(checkpoint["best_epoch"]),
    )
    latest_transfer_summary = dict(final_transfer_artifacts.summary)
    final_svm_row = dict(final_transfer_artifacts.svm_diag_row)
    final_svm_row["event"] = "best_checkpoint_eval"
    final_residual_row = dict(final_transfer_artifacts.residual_diag_row)
    final_residual_row["event"] = "best_checkpoint_eval"
    with svm_gate_diagnostics_path.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "event",
                "svm_backend",
                "source_class0_count",
                "source_class1_count",
                "target_pseudo_class0_count",
                "target_pseudo_class1_count",
                "selected_class0_count",
                "selected_class1_count",
                "margin_abs_mean",
                "margin_abs_q25",
                "margin_abs_q50",
                "margin_abs_q75",
                "margin_min",
                "margin_max",
                "gate_coverage",
            ],
        ).writerow(final_svm_row)
    with residual_transfer_diagnostics_path.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "event",
                "gamma",
                "midpoint_alpha",
                "class0_enabled",
                "class1_enabled",
                "selected_class0_count",
                "selected_class1_count",
                "shifted_class0_count",
                "shifted_class1_count",
                "shifted_total_count",
                "delta_l2_class0",
                "delta_l2_class1",
                "source_target_proto_l2_class0",
                "source_target_proto_l2_class1",
            ],
        ).writerow(final_residual_row)
    log(
        f"SVM-GATE EVAL best_epoch={int(checkpoint['best_epoch'])} "
        f"enabled={latest_transfer_summary.get('svm_gate_enabled')} "
        f"shifted={latest_transfer_summary.get('residual_shifted_sample_count')} "
        f"gate_coverage={float(latest_transfer_summary.get('residual_gate_coverage', 0.0)):.6f}"
    )
    source_eval_summary, source_eval_rows, source_eval_payload = evaluate_model(
        model=model,
        dataset=bundle.val_dataset,
        device=device,
        batch_size=int(config["batch_size"]),
        batch_builder=source_batch_builder,
    )
    target_eval_summary, target_eval_rows, target_eval_payload = evaluate_model(
        model=model,
        dataset=bundle.target_dataset,
        device=device,
        batch_size=int(config["batch_size"]),
        batch_builder=target_batch_builder,
    )
    save_eval_artifacts(output_dir / "results", "source_val_eval", source_eval_summary, source_eval_rows, source_eval_payload)
    save_eval_artifacts(output_dir / "results", "target_eval", target_eval_summary, target_eval_rows, target_eval_payload)
    final_selection_snapshot = _selection_snapshot(previous_selection, epoch=current_selection_epoch)
    time_alignment = dict(bundle.stats.get("time_alignment", {}))
    target_norm = dict(bundle.stats.get("target_normalization", {}))
    source_semantic = dict(bundle.stats.get("source_semantic_weighting", {}))
    source_purity = dict(bundle.stats.get("source_semantic_purity", {}))
    target_freq_alignment = dict(bundle.stats.get("target_freq_alignment", {}))
    dataflow = {
        "source_time_shape": time_alignment.get("source_time_shape", [32, 128]),
        "target_raw_time_shape": time_alignment.get("target_raw_time_shape", [62, 200]),
        "target_aligned_time_shape": time_alignment.get(
            "target_aligned_time_shape",
            [32, int(config.get("target_time_len", 128))],
        ),
        "target_resample_applied": bool(time_alignment.get("target_resample_applied", True)),
        "time_alignment_rule": str(time_alignment.get("length_strategy", "")),
        "target_time_len": int(config.get("target_time_len", 128)),
        "target_time_noise_std": float(config.get("target_time_noise_std", 0.0)),
        "target_freq_noise_std": float(config.get("target_freq_noise_std", 0.0)),
        "target_time_mask_ratio": float(config.get("target_time_mask_ratio", 0.0)),
        "target_norm_mode": str(target_norm.get("target_norm_mode", config.get("target_norm_mode", "source_stats"))),
        "target_zscore_clip": target_norm.get("target_zscore_clip", config.get("target_zscore_clip")),
        "source_uses_source_train_stats_only": bool(target_norm.get("source_uses_source_train_stats_only", True)),
        "target_time_stats_source": str(target_norm.get("target_time_stats_source", "source_train")),
        "target_freq_stats_source": str(target_norm.get("target_freq_stats_source", "source_train")),
        "target_unlabeled_statistics_used_for_normalization": bool(
            target_norm.get("target_unlabeled_statistics_used_for_normalization", False)
        ),
        "target_true_labels_used_for_normalization": bool(
            target_norm.get("target_true_labels_used_for_normalization", False)
        ),
        "source_semantic_weighting_enabled": bool(source_semantic.get("enabled", False)),
        "source_semantic_weighting_rule": str(source_semantic.get("weight_rule", "disabled")),
        "source_semantic_weight_stats": dict(source_semantic.get("weight_stats", {})),
        "source_raw_valence_available": bool(source_semantic.get("source_raw_valence_available", False)),
        "source_semantic_purity_mode": str(source_purity.get("mode", "none")),
        "source_warmup_enabled": bool(source_purity.get("source_warmup_enabled", False)),
        "source_warmup_epochs": int(source_purity.get("source_warmup_epochs", 0)),
        "source_warmup_raw_labels": [int(x) for x in source_purity.get("source_warmup_raw_labels", [])],
        "source_warmup_sample_ratio": float(source_purity.get("source_warmup_sample_ratio", 0.0)),
        "target_freq_alignment_enabled": bool(target_freq_alignment.get("enabled", False)),
        "target_freq_alignment_mode": str(target_freq_alignment.get("mode", "none")),
        "target_freq_alignment_source_stats": str(target_freq_alignment.get("source_stats", "source_train")),
        "target_freq_alignment_target_stats": str(target_freq_alignment.get("target_stats", "target_unlabeled")),
        "target_true_labels_used_for_freq_alignment": bool(
            target_freq_alignment.get("target_true_labels_used_for_freq_alignment", False)
        ),
        "freq_mean_gap_before": float(target_freq_alignment.get("mean_gap_before", 0.0)),
        "freq_mean_gap_after": float(target_freq_alignment.get("mean_gap_after", 0.0)),
        "freq_cov_gap_before": float(target_freq_alignment.get("cov_gap_before", 0.0)),
        "freq_cov_gap_after": float(target_freq_alignment.get("cov_gap_after", 0.0)),
        "svm_gate_enabled": bool(latest_transfer_summary.get("svm_gate_enabled", False)),
        "svm_gate_feature_space": str(latest_transfer_summary.get("svm_gate_feature_space", "proj_feat")),
        "svm_gate_top_ratio_per_class": float(latest_transfer_summary.get("svm_gate_top_ratio_per_class", 0.0)),
        "svm_gate_k_min_per_class": int(latest_transfer_summary.get("svm_gate_k_min_per_class", 0)),
        "svm_selected_class0_count": int(latest_transfer_summary.get("svm_selected_class0_count", 0)),
        "svm_selected_class1_count": int(latest_transfer_summary.get("svm_selected_class1_count", 0)),
        "svm_margin_abs_mean": float(latest_transfer_summary.get("svm_margin_abs_mean", 0.0)),
        "residual_gamma": float(latest_transfer_summary.get("residual_gamma", 0.0)),
        "residual_shifted_sample_count": int(latest_transfer_summary.get("residual_shifted_sample_count", 0)),
        "residual_shifted_class0_count": int(latest_transfer_summary.get("residual_shifted_class0_count", 0)),
        "residual_shifted_class1_count": int(latest_transfer_summary.get("residual_shifted_class1_count", 0)),
        "low_margin_action": str(latest_transfer_summary.get("low_margin_action", "no_shift")),
        "prototype_residual_midpoint_alpha": float(
            latest_transfer_summary.get("prototype_residual_midpoint_alpha", 0.5)
        ),
    }
    provenance = {
        "run_completion_status": run_completion_status,
        "stage_summary_origin": "train_balanced_uda",
        "selection_metric": "source_val_accuracy_only",
        "target_true_labels_used_for_training": False,
        "target_true_labels_used_for_selection": False,
        "target_true_labels_used_for_best_checkpoint": False,
        "target_true_labels_used_only_for_posthoc_evaluation": True,
        "target_true_labels_used_for_svm_gate": bool(
            latest_transfer_summary.get("target_true_labels_used_for_svm_gate", False)
        ),
        "target_true_labels_used_for_target_prototype": bool(
            latest_transfer_summary.get("target_true_labels_used_for_target_prototype", False)
        ),
        "target_unlabeled_training_usage": (
            "none"
            if source_only_mode
            else (
                "pseudo_label_training + prototype_based_transductive_training + domain_adversarial_alignment"
                if use_prototypes and use_domain_adv
                else (
                    "pseudo_label_training + prototype_based_transductive_training"
                    if use_prototypes
                    else (
                        "pseudo_label_training + domain_adversarial_alignment"
                        if use_domain_adv
                        else "pseudo_label_training"
                    )
                )
            )
        ),
        "pseudo_routing_mode": str(config.get("pseudo_routing_mode", "all_hard")),
        "weak_soft_weight": float(config.get("weak_soft_weight", 0.0)),
        "dynamic_band_strong_fraction": float(config.get("dynamic_band_strong_fraction", 1.0)),
        "dynamic_band_weak_fraction": float(config.get("dynamic_band_weak_fraction", 0.0)),
        "dynamic_band_ignore_fraction": float(config.get("dynamic_band_ignore_fraction", 0.0)),
        "proto_selection_mode": str(config.get("proto_selection_mode", "none")),
        "proto_weight": float(config.get("proto_weight", 0.0)),
        "domain_adv_enabled": bool(use_domain_adv),
        "domain_adv_weight": float(config.get("domain_adv_weight", 0.0)),
        "domain_adv_ramp_epochs": int(config.get("domain_adv_ramp_epochs", 1)),
        "domain_disc_hidden": int(config.get("domain_disc_hidden", 64)),
        "target_time_len": int(config.get("target_time_len", 128)),
        "target_time_noise_std": float(config.get("target_time_noise_std", 0.0)),
        "target_freq_noise_std": float(config.get("target_freq_noise_std", 0.0)),
        "target_time_mask_ratio": float(config.get("target_time_mask_ratio", 0.0)),
        "target_norm_mode": str(target_norm.get("target_norm_mode", config.get("target_norm_mode", "source_stats"))),
        "target_zscore_clip": target_norm.get("target_zscore_clip", config.get("target_zscore_clip")),
        "target_time_stats_source": str(target_norm.get("target_time_stats_source", "source_train")),
        "target_freq_stats_source": str(target_norm.get("target_freq_stats_source", "source_train")),
        "target_unlabeled_statistics_used_for_normalization": bool(
            target_norm.get("target_unlabeled_statistics_used_for_normalization", False)
        ),
        "target_true_labels_used_for_normalization": bool(
            target_norm.get("target_true_labels_used_for_normalization", False)
        ),
        "source_semantic_weighting_enabled": bool(source_semantic.get("enabled", False)),
        "source_semantic_weighting_rule": str(source_semantic.get("weight_rule", "disabled")),
        "source_semantic_weight_stats": dict(source_semantic.get("weight_stats", {})),
        "source_raw_valence_available": bool(source_semantic.get("source_raw_valence_available", False)),
        "source_semantic_purity_mode": str(source_purity.get("mode", "none")),
        "source_warmup_enabled": bool(source_purity.get("source_warmup_enabled", False)),
        "source_warmup_epochs": int(source_purity.get("source_warmup_epochs", 0)),
        "source_warmup_raw_labels": [int(x) for x in source_purity.get("source_warmup_raw_labels", [])],
        "source_warmup_sample_ratio": float(source_purity.get("source_warmup_sample_ratio", 0.0)),
        "early_stop_patience": early_stop_patience,
        "target_freq_alignment_enabled": bool(target_freq_alignment.get("enabled", False)),
        "target_freq_alignment_mode": str(target_freq_alignment.get("mode", "none")),
        "target_freq_alignment_source_stats": str(target_freq_alignment.get("source_stats", "source_train")),
        "target_freq_alignment_target_stats": str(target_freq_alignment.get("target_stats", "target_unlabeled")),
        "target_true_labels_used_for_freq_alignment": bool(
            target_freq_alignment.get("target_true_labels_used_for_freq_alignment", False)
        ),
        "freq_mean_gap_before": float(target_freq_alignment.get("mean_gap_before", 0.0)),
        "freq_mean_gap_after": float(target_freq_alignment.get("mean_gap_after", 0.0)),
        "freq_cov_gap_before": float(target_freq_alignment.get("cov_gap_before", 0.0)),
        "freq_cov_gap_after": float(target_freq_alignment.get("cov_gap_after", 0.0)),
        "svm_gate_enabled": bool(latest_transfer_summary.get("svm_gate_enabled", False)),
        "svm_gate_feature_space": str(latest_transfer_summary.get("svm_gate_feature_space", "proj_feat")),
        "svm_gate_top_ratio_per_class": float(latest_transfer_summary.get("svm_gate_top_ratio_per_class", 0.0)),
        "svm_gate_k_min_per_class": int(latest_transfer_summary.get("svm_gate_k_min_per_class", 0)),
        "svm_selected_class0_count": int(latest_transfer_summary.get("svm_selected_class0_count", 0)),
        "svm_selected_class1_count": int(latest_transfer_summary.get("svm_selected_class1_count", 0)),
        "svm_margin_abs_mean": float(latest_transfer_summary.get("svm_margin_abs_mean", 0.0)),
        "residual_gamma": float(latest_transfer_summary.get("residual_gamma", 0.0)),
        "residual_shifted_sample_count": int(latest_transfer_summary.get("residual_shifted_sample_count", 0)),
        "residual_shifted_class0_count": int(latest_transfer_summary.get("residual_shifted_class0_count", 0)),
        "residual_shifted_class1_count": int(latest_transfer_summary.get("residual_shifted_class1_count", 0)),
        "offline_evaluation_used": False,
        "manual_finalize_used": False,
    }
    log(
        f"EVAL END checkpoint=best.pt source_val_acc={source_eval_summary['accuracy']:.6f} "
        f"target_acc={target_eval_summary['accuracy']:.6f} target_f1={target_eval_summary['f1']:.6f} "
        f"target_pos_recall={target_eval_summary['positive_recall']:.6f}"
    )
    return {
        "best_epoch": best_epoch,
        "best_checkpoint": str(best_path),
        "best_source_val": best_source_val,
        "source_eval_summary": source_eval_summary,
        "target_eval_summary": target_eval_summary,
        "teacher_agreement": teacher_agreement,
        "teacher_kl": teacher_kl,
        "best_checkpoint_selection": checkpoint.get("best_selection_snapshot", best_selection_snapshot),
        "selected_total": int(checkpoint.get("best_selection_snapshot", best_selection_snapshot).get("selected_total", 0)),
        "selected_proto_agree_rate": float(
            checkpoint.get("best_selection_snapshot", best_selection_snapshot).get("selected_proto_agree_rate", 0.0)
        ),
        "quota_fill_fallback_ratio": float(
            checkpoint.get("best_selection_snapshot", best_selection_snapshot).get("quota_fill_fallback_ratio", 0.0)
        ),
        "final_training_state": {
            "last_completed_epoch": int(last_completed_epoch),
            "last_selection": final_selection_snapshot,
            "early_stopped": bool(run_completion_status == "early_stopped"),
            "early_stop_patience": int(early_stop_patience),
        },
        "source_semantic_purity_mode": str(source_purity.get("mode", "none")),
        "source_warmup_enabled": bool(source_purity.get("source_warmup_enabled", False)),
        "source_warmup_epochs": int(source_purity.get("source_warmup_epochs", 0)),
        "source_warmup_raw_labels": [int(x) for x in source_purity.get("source_warmup_raw_labels", [])],
        "source_warmup_sample_ratio": float(source_purity.get("source_warmup_sample_ratio", 0.0)),
        "source_semantic_weighting_enabled": bool(source_semantic.get("enabled", False)),
        "source_semantic_weighting_rule": str(source_semantic.get("weight_rule", "disabled")),
        "source_semantic_weight_stats": dict(source_semantic.get("weight_stats", {})),
        "source_raw_valence_available": bool(source_semantic.get("source_raw_valence_available", False)),
        "target_freq_alignment_enabled": bool(target_freq_alignment.get("enabled", False)),
        "target_freq_alignment_mode": str(target_freq_alignment.get("mode", "none")),
        "target_freq_alignment_source_stats": str(target_freq_alignment.get("source_stats", "source_train")),
        "target_freq_alignment_target_stats": str(target_freq_alignment.get("target_stats", "target_unlabeled")),
        "target_true_labels_used_for_freq_alignment": bool(
            target_freq_alignment.get("target_true_labels_used_for_freq_alignment", False)
        ),
        "freq_cov_gap_before": float(target_freq_alignment.get("cov_gap_before", 0.0)),
        "freq_cov_gap_after": float(target_freq_alignment.get("cov_gap_after", 0.0)),
        "target_true_labels_used_for_training": False,
        "target_true_labels_used_for_selection": False,
        "target_true_labels_used_for_best_checkpoint": False,
        "target_true_labels_used_for_svm_gate": bool(
            latest_transfer_summary.get("target_true_labels_used_for_svm_gate", False)
        ),
        "target_true_labels_used_for_target_prototype": bool(
            latest_transfer_summary.get("target_true_labels_used_for_target_prototype", False)
        ),
        "svm_gate_enabled": bool(latest_transfer_summary.get("svm_gate_enabled", False)),
        "svm_gate_top_ratio_per_class": float(latest_transfer_summary.get("svm_gate_top_ratio_per_class", 0.0)),
        "svm_gate_k_min_per_class": int(latest_transfer_summary.get("svm_gate_k_min_per_class", 0)),
        "svm_selected_class0_count": int(latest_transfer_summary.get("svm_selected_class0_count", 0)),
        "svm_selected_class1_count": int(latest_transfer_summary.get("svm_selected_class1_count", 0)),
        "svm_margin_abs_mean": float(latest_transfer_summary.get("svm_margin_abs_mean", 0.0)),
        "residual_gamma": float(latest_transfer_summary.get("residual_gamma", 0.0)),
        "residual_shifted_sample_count": int(latest_transfer_summary.get("residual_shifted_sample_count", 0)),
        "residual_shifted_class0_count": int(latest_transfer_summary.get("residual_shifted_class0_count", 0)),
        "residual_shifted_class1_count": int(latest_transfer_summary.get("residual_shifted_class1_count", 0)),
        "target_transfer_module": latest_transfer_summary,
        "dataflow": dataflow,
        "provenance": provenance,
    }

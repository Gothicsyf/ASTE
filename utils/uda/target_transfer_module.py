from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.svm import LinearSVC
except Exception:  # pragma: no cover - fallback is exercised only when sklearn is unavailable
    LinearSVC = None


@dataclass
class TargetTransferArtifacts:
    summary: Dict[str, object]
    svm_diag_row: Dict[str, object]
    residual_diag_row: Dict[str, object]


def _empty_summary(config: Dict[str, object], enabled: bool) -> Dict[str, object]:
    return {
        "svm_gate_enabled": bool(enabled),
        "svm_gate_feature_space": str(config.get("svm_gate_feature_space", "proj_feat")),
        "svm_gate_selection_mode": str(config.get("svm_gate_selection_mode", "top_ratio_per_class")),
        "svm_gate_top_ratio_per_class": float(config.get("svm_gate_top_ratio_per_class", 0.0)),
        "svm_gate_confidence_threshold": float(config.get("svm_gate_confidence_threshold", 0.0)),
        "svm_gate_confidence_transform": str(config.get("svm_gate_confidence_transform", "sigmoid_margin")),
        "svm_gate_k_min_per_class": int(config.get("svm_gate_k_min_per_class", 0)),
        "svm_backend": "disabled" if not enabled else "unknown",
        "target_true_labels_used_for_svm_gate": False,
        "target_true_labels_used_for_target_prototype": False,
        "svm_source_class0_count": 0,
        "svm_source_class1_count": 0,
        "svm_target_pseudo_class0_count": 0,
        "svm_target_pseudo_class1_count": 0,
        "svm_selected_class0_count": 0,
        "svm_selected_class1_count": 0,
        "svm_margin_abs_mean": 0.0,
        "svm_margin_abs_q25": 0.0,
        "svm_margin_abs_q50": 0.0,
        "svm_margin_abs_q75": 0.0,
        "svm_margin_min": 0.0,
        "svm_margin_max": 0.0,
        "residual_gamma": float(config.get("prototype_residual_gamma", 0.0)),
        "residual_shifted_sample_count": 0,
        "residual_shifted_class0_count": 0,
        "residual_shifted_class1_count": 0,
        "residual_gate_coverage": 0.0,
        "residual_class0_enabled": False,
        "residual_class1_enabled": False,
        "residual_delta_l2_class0": 0.0,
        "residual_delta_l2_class1": 0.0,
        "residual_source_target_proto_l2_class0": 0.0,
        "residual_source_target_proto_l2_class1": 0.0,
        "low_margin_action": str(config.get("low_margin_action", "no_shift")),
        "prototype_residual_midpoint_alpha": float(config.get("prototype_residual_midpoint_alpha", 0.5)),
        "high_margin_only_shift": True,
        "skipped_classes": [],
    }


def _quantiles(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": 0.0,
            "q25": 0.0,
            "q50": 0.0,
            "q75": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(np.mean(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q50": float(np.quantile(arr, 0.50)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _source_batch(dataset, raw_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_seq_raw = dataset.time_windows[raw_indices].float()
    x_img_raw = dataset.freq_imgs[raw_indices].float()
    x_seq = (x_seq_raw - dataset.time_mean) / (dataset.time_std + 1e-6)
    x_img = (x_img_raw - dataset.freq_mean) / (dataset.freq_std + 1e-6)
    labels = dataset.labels[raw_indices].long()
    return x_seq, x_img, labels


def _target_stage1_batch(dataset, raw_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x_seq_raw = dataset.time_windows[raw_indices].float().index_select(1, dataset.seed_channel_indices)
    if x_seq_raw.shape[-1] != dataset.target_time_len:
        x_seq_raw = F.interpolate(x_seq_raw, size=dataset.target_time_len, mode="linear", align_corners=False)
    x_seq = (x_seq_raw - dataset.time_mean) / (dataset.time_std + 1e-6)
    x_img_raw = dataset.get_transformed_freq_batch(raw_indices, include_residual_transfer=False)
    x_img = (x_img_raw - dataset.freq_mean) / (dataset.freq_std + 1e-6)
    clip_value = getattr(dataset, "target_zscore_clip", None)
    if clip_value is not None:
        bound = float(clip_value)
        x_seq = torch.clamp(x_seq, min=-bound, max=bound)
        x_img = torch.clamp(x_img, min=-bound, max=bound)
    return x_seq, x_img


def collect_source_proj_payload(
    model,
    dataset,
    device: torch.device,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    all_features = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), int(batch_size)):
            end = min(start + int(batch_size), len(dataset))
            raw_indices = dataset.indices[start:end]
            x_seq, x_img, labels = _source_batch(dataset, raw_indices)
            logits, probs, aux = model(x_seq.to(device), x_img.to(device))
            del logits, probs
            all_features.append(aux["proj_feat"].detach().cpu())
            all_labels.append(labels.detach().cpu())
    return {
        "proj_feat": torch.cat(all_features, dim=0),
        "labels": torch.cat(all_labels, dim=0),
    }


def collect_target_stage1_proj_features(
    model,
    dataset,
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    all_features = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), int(batch_size)):
            end = min(start + int(batch_size), len(dataset))
            raw_indices = dataset.indices[start:end]
            x_seq, x_img = _target_stage1_batch(dataset, raw_indices)
            logits, probs, aux = model(x_seq.to(device), x_img.to(device))
            del logits, probs
            all_features.append(aux["proj_feat"].detach().cpu())
    features = F.normalize(torch.cat(all_features, dim=0).float(), dim=1)
    return {
        "raw_indices": dataset.indices.copy(),
        "features": features,
    }


def _fit_linear_svm(source_features: np.ndarray, source_labels: np.ndarray) -> tuple[np.ndarray, float, str]:
    if LinearSVC is not None:
        clf = LinearSVC(
            C=1.0,
            dual=False,
            max_iter=5000,
            random_state=3407,
        )
        clf.fit(source_features, source_labels)
        weight = clf.coef_.reshape(-1).astype(np.float64)
        bias = float(clf.intercept_.reshape(-1)[0])
        return weight, bias, "sklearn_linearsvc"

    features = torch.as_tensor(source_features, dtype=torch.float32)
    labels = torch.as_tensor(source_labels, dtype=torch.float32) * 2.0 - 1.0
    weight = torch.zeros(features.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(400):
        margin = labels * (features.matmul(weight) + bias[0])
        hinge = torch.clamp(1.0 - margin, min=0.0).mean()
        reg = 0.5 * weight.pow(2).sum()
        loss = reg + hinge
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weight.detach().cpu().numpy().astype(np.float64), float(bias.detach().cpu().item()), "torch_hinge"


def _prototype_from_source_freq(dataset, class_label: int, chunk_size: int = 1024) -> Optional[torch.Tensor]:
    raw_indices = dataset.indices[dataset.labels[dataset.indices].cpu().numpy() == int(class_label)]
    if raw_indices.size == 0:
        return None
    mean_tensor = None
    total = 0
    for start in range(0, int(raw_indices.size), int(chunk_size)):
        chunk_indices = raw_indices[start:start + int(chunk_size)]
        chunk = dataset.freq_imgs[chunk_indices].float()
        chunk_sum = chunk.sum(dim=0)
        mean_tensor = chunk_sum if mean_tensor is None else mean_tensor + chunk_sum
        total += int(chunk.shape[0])
    if mean_tensor is None or total == 0:
        return None
    return mean_tensor / float(total)


def _prototype_from_target_stage1_freq(dataset, raw_indices: np.ndarray, chunk_size: int = 1024) -> Optional[torch.Tensor]:
    raw_indices = np.asarray(raw_indices, dtype=np.int64)
    if raw_indices.size == 0:
        return None
    mean_tensor = None
    total = 0
    for start in range(0, int(raw_indices.size), int(chunk_size)):
        chunk_indices = raw_indices[start:start + int(chunk_size)]
        chunk = dataset.get_transformed_freq_batch(chunk_indices, include_residual_transfer=False)
        chunk_sum = chunk.float().sum(dim=0)
        mean_tensor = chunk_sum if mean_tensor is None else mean_tensor + chunk_sum
        total += int(chunk.shape[0])
    if mean_tensor is None or total == 0:
        return None
    return mean_tensor / float(total)


def refresh_svm_gated_residual_transfer(
    model,
    bundle,
    device: torch.device,
    batch_size: int,
    config: Dict[str, object],
    epoch: Optional[int] = None,
    source_payload: Optional[Dict[str, torch.Tensor]] = None,
    target_stage1_payload: Optional[Dict[str, object]] = None,
) -> TargetTransferArtifacts:
    target_dataset = bundle.target_dataset
    enabled = bool(config.get("use_svm_gated_residual_transfer", False))
    summary = _empty_summary(config=config, enabled=enabled)
    diag_epoch = -1 if epoch is None else int(epoch)

    if not enabled:
        if hasattr(target_dataset, "clear_residual_transfer"):
            target_dataset.clear_residual_transfer()
        return TargetTransferArtifacts(
            summary=summary,
            svm_diag_row={
                "epoch": diag_epoch,
                "event": "disabled",
                "svm_backend": summary["svm_backend"],
                "source_class0_count": 0,
                "source_class1_count": 0,
                "target_pseudo_class0_count": 0,
                "target_pseudo_class1_count": 0,
                "selected_class0_count": 0,
                "selected_class1_count": 0,
                "margin_abs_mean": 0.0,
                "margin_abs_q25": 0.0,
                "margin_abs_q50": 0.0,
                "margin_abs_q75": 0.0,
                "margin_min": 0.0,
                "margin_max": 0.0,
                "gate_coverage": 0.0,
            },
            residual_diag_row={
                "epoch": diag_epoch,
                "event": "disabled",
                "gamma": float(summary["residual_gamma"]),
                "midpoint_alpha": float(summary["prototype_residual_midpoint_alpha"]),
                "class0_enabled": False,
                "class1_enabled": False,
                "selected_class0_count": 0,
                "selected_class1_count": 0,
                "shifted_class0_count": 0,
                "shifted_class1_count": 0,
                "shifted_total_count": 0,
                "delta_l2_class0": 0.0,
                "delta_l2_class1": 0.0,
                "source_target_proto_l2_class0": 0.0,
                "source_target_proto_l2_class1": 0.0,
            },
        )

    if source_payload is None:
        source_payload = collect_source_proj_payload(model, bundle.train_dataset, device=device, batch_size=batch_size)
    if target_stage1_payload is None:
        target_stage1_payload = collect_target_stage1_proj_features(
            model=model,
            dataset=target_dataset,
            device=device,
            batch_size=batch_size,
        )

    source_features = F.normalize(source_payload["proj_feat"].detach().cpu().float(), dim=1).numpy().astype(np.float64)
    source_labels = source_payload["labels"].detach().cpu().numpy().astype(np.int64)
    target_features = target_stage1_payload["features"].detach().cpu().numpy().astype(np.float64)
    target_raw_indices = np.asarray(target_stage1_payload["raw_indices"], dtype=np.int64)

    weight, bias, svm_backend = _fit_linear_svm(source_features=source_features, source_labels=source_labels)
    margins = target_features @ weight + bias
    pseudo_labels = (margins > 0.0).astype(np.int64)
    abs_margins = np.abs(margins)
    margin_stats = _quantiles(abs_margins)
    top_ratio = float(config.get("svm_gate_top_ratio_per_class", 0.3))
    selection_mode = str(config.get("svm_gate_selection_mode", "top_ratio_per_class"))
    confidence_threshold = float(config.get("svm_gate_confidence_threshold", 0.8))
    confidence_transform = str(config.get("svm_gate_confidence_transform", "sigmoid_margin"))
    k_min = int(config.get("svm_gate_k_min_per_class", 30))
    gamma = float(config.get("prototype_residual_gamma", 0.5))
    midpoint_alpha = float(config.get("prototype_residual_midpoint_alpha", 0.5))
    low_margin_action = str(config.get("low_margin_action", "no_shift"))
    if low_margin_action != "no_shift":
        raise ValueError(f"Unsupported low_margin_action={low_margin_action!r}; expected 'no_shift'")

    source_counts = {
        0: int(np.sum(source_labels == 0)),
        1: int(np.sum(source_labels == 1)),
    }
    target_counts = {
        0: int(np.sum(pseudo_labels == 0)),
        1: int(np.sum(pseudo_labels == 1)),
    }
    source_freq_proto = {
        0: _prototype_from_source_freq(bundle.train_dataset, class_label=0),
        1: _prototype_from_source_freq(bundle.train_dataset, class_label=1),
    }
    selected_indices_by_class: Dict[int, np.ndarray] = {}
    selected_raw_indices = []
    selected_shift_classes = []
    delta_by_class: Dict[int, torch.Tensor] = {}
    selected_counts = {0: 0, 1: 0}
    shifted_counts = {0: 0, 1: 0}
    delta_norms = {0: 0.0, 1: 0.0}
    proto_distances = {0: 0.0, 1: 0.0}
    residual_enabled = {0: False, 1: False}
    skipped_classes = []

    for cls in (0, 1):
        cls_positions = np.where(pseudo_labels == cls)[0]
        if cls_positions.size < k_min:
            skipped_classes.append(int(cls))
            selected_indices_by_class[cls] = np.asarray([], dtype=np.int64)
            continue
        if confidence_transform == "sigmoid_margin":
            cls_confidence = 1.0 / (1.0 + np.exp(-abs_margins[cls_positions]))
        else:
            raise ValueError(
                f"Unsupported svm_gate_confidence_transform={confidence_transform!r}; expected 'sigmoid_margin'"
            )
        if selection_mode == "top_ratio_per_class":
            top_k = int(math.ceil(cls_positions.size * top_ratio))
            top_k = min(cls_positions.size, max(k_min, top_k))
            cls_order = cls_positions[np.argsort(abs_margins[cls_positions])[::-1]]
            picked = np.asarray(cls_order[:top_k], dtype=np.int64)
        elif selection_mode == "confidence_threshold":
            picked = np.asarray(cls_positions[cls_confidence >= confidence_threshold], dtype=np.int64)
            if picked.size < k_min:
                skipped_classes.append(int(cls))
                selected_indices_by_class[cls] = np.asarray([], dtype=np.int64)
                continue
            picked = picked[np.argsort(abs_margins[picked])[::-1]]
        else:
            raise ValueError(
                f"Unsupported svm_gate_selection_mode={selection_mode!r}; "
                "expected one of ['top_ratio_per_class', 'confidence_threshold']"
            )
        selected_indices_by_class[cls] = picked
        selected_counts[cls] = int(picked.size)

        source_proto = source_freq_proto.get(cls)
        target_proto = _prototype_from_target_stage1_freq(target_dataset, target_raw_indices[picked])
        if source_proto is None or target_proto is None:
            skipped_classes.append(int(cls))
            continue
        midpoint = float(midpoint_alpha) * source_proto + (1.0 - float(midpoint_alpha)) * target_proto
        delta = midpoint - target_proto
        delta_by_class[int(cls)] = delta.float()
        residual_enabled[cls] = True
        proto_distances[cls] = float(torch.norm(source_proto - target_proto).item())
        delta_norms[cls] = float(torch.norm(delta).item())
        shifted_counts[cls] = int(picked.size)
        selected_raw_indices.extend(target_raw_indices[picked].tolist())
        selected_shift_classes.extend([int(cls)] * int(picked.size))

    if hasattr(target_dataset, "clear_residual_transfer"):
        target_dataset.clear_residual_transfer()
    if delta_by_class and hasattr(target_dataset, "update_residual_transfer"):
        target_dataset.update_residual_transfer(
            shift_raw_indices=selected_raw_indices,
            shift_classes=selected_shift_classes,
            delta_by_class={
                cls: gamma * delta
                for cls, delta in delta_by_class.items()
            },
            metadata={
                "epoch": diag_epoch,
                "svm_backend": svm_backend,
                "low_margin_action": low_margin_action,
                "high_margin_only_shift": True,
            },
        )
    elif hasattr(target_dataset, "clear_residual_transfer"):
        target_dataset.clear_residual_transfer()

    shifted_total = int(sum(shifted_counts.values()))
    gate_coverage = float(shifted_total / max(1, len(target_dataset)))
    summary.update(
        {
            "svm_backend": svm_backend,
            "svm_gate_selection_mode": selection_mode,
            "svm_gate_confidence_threshold": confidence_threshold,
            "svm_gate_confidence_transform": confidence_transform,
            "svm_source_class0_count": source_counts[0],
            "svm_source_class1_count": source_counts[1],
            "svm_target_pseudo_class0_count": target_counts[0],
            "svm_target_pseudo_class1_count": target_counts[1],
            "svm_selected_class0_count": selected_counts[0],
            "svm_selected_class1_count": selected_counts[1],
            "svm_margin_abs_mean": margin_stats["mean"],
            "svm_margin_abs_q25": margin_stats["q25"],
            "svm_margin_abs_q50": margin_stats["q50"],
            "svm_margin_abs_q75": margin_stats["q75"],
            "svm_margin_min": float(np.min(margins)) if margins.size else 0.0,
            "svm_margin_max": float(np.max(margins)) if margins.size else 0.0,
            "residual_shifted_sample_count": shifted_total,
            "residual_shifted_class0_count": shifted_counts[0],
            "residual_shifted_class1_count": shifted_counts[1],
            "residual_gate_coverage": gate_coverage,
            "residual_class0_enabled": bool(residual_enabled[0]),
            "residual_class1_enabled": bool(residual_enabled[1]),
            "residual_delta_l2_class0": delta_norms[0],
            "residual_delta_l2_class1": delta_norms[1],
            "residual_source_target_proto_l2_class0": proto_distances[0],
            "residual_source_target_proto_l2_class1": proto_distances[1],
            "skipped_classes": sorted(set(int(x) for x in skipped_classes)),
        }
    )
    return TargetTransferArtifacts(
        summary=summary,
        svm_diag_row={
            "epoch": diag_epoch,
            "event": "refresh",
            "svm_backend": svm_backend,
            "source_class0_count": source_counts[0],
            "source_class1_count": source_counts[1],
            "target_pseudo_class0_count": target_counts[0],
            "target_pseudo_class1_count": target_counts[1],
            "selected_class0_count": selected_counts[0],
            "selected_class1_count": selected_counts[1],
            "margin_abs_mean": margin_stats["mean"],
            "margin_abs_q25": margin_stats["q25"],
            "margin_abs_q50": margin_stats["q50"],
            "margin_abs_q75": margin_stats["q75"],
            "margin_min": float(np.min(margins)) if margins.size else 0.0,
            "margin_max": float(np.max(margins)) if margins.size else 0.0,
            "gate_coverage": gate_coverage,
        },
        residual_diag_row={
            "epoch": diag_epoch,
            "event": "refresh",
            "gamma": gamma,
            "midpoint_alpha": midpoint_alpha,
            "class0_enabled": bool(residual_enabled[0]),
            "class1_enabled": bool(residual_enabled[1]),
            "selected_class0_count": selected_counts[0],
            "selected_class1_count": selected_counts[1],
            "shifted_class0_count": shifted_counts[0],
            "shifted_class1_count": shifted_counts[1],
            "shifted_total_count": shifted_total,
            "delta_l2_class0": delta_norms[0],
            "delta_l2_class1": delta_norms[1],
            "source_target_proto_l2_class0": proto_distances[0],
            "source_target_proto_l2_class1": proto_distances[1],
        },
    )

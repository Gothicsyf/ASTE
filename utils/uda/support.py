from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from models.aste_transfer import EEGEmotionNet
from utils.transfer.reverse_data_bridge import build_reverse_datasets
from utils.transfer.support import make_logger, save_json


def save_rows_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def confusion_matrix_binary(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, int]:
    yt = np.asarray(list(y_true), dtype=np.int64)
    yp = np.asarray(list(y_pred), dtype=np.int64)
    return {
        "tn": int(np.sum((yt == 0) & (yp == 0))),
        "fp": int(np.sum((yt == 0) & (yp == 1))),
        "fn": int(np.sum((yt == 1) & (yp == 0))),
        "tp": int(np.sum((yt == 1) & (yp == 1))),
    }


def aggregate_accuracy(rows: List[Dict[str, object]], group_key: str) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append((int(row["label"]), int(row["prediction"])))
    out: List[Dict[str, object]] = []
    for key, values in sorted(grouped.items(), key=lambda item: item[0]):
        labels = np.asarray([v[0] for v in values], dtype=np.int64)
        preds = np.asarray([v[1] for v in values], dtype=np.int64)
        out.append(
            {
                group_key: key,
                "num_samples": int(labels.size),
                "accuracy": float(np.mean(labels == preds)),
                "positive_recall": float(
                    np.sum((labels == 1) & (preds == 1)) / np.sum(labels == 1) if np.sum(labels == 1) > 0 else 0.0
                ),
            }
        )
    return out


def resolve_device(device_cfg: str) -> torch.device:
    if str(device_cfg).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device_cfg))

def build_reverse_cross_dataset_bundle(config: Dict[str, object]):
    """Build dataset bundle for SEED→DEAP reverse direction."""
    all_subjects = sorted(set(config["source_train_subjects"]) | set(config["source_val_subjects"]))
    return build_reverse_datasets(
        seed_pt_path=config["seed_pt"],
        deap_pt_path=config["deap_pt"],
        source_subjects=all_subjects,
        val_ratio=0.2,
        split_seed=int(config.get("seed", 3407)),
        train_noise_std=float(config.get("train_noise_std", 0.0)),
        source_train_subjects=config["source_train_subjects"],
        source_val_subjects=config["source_val_subjects"],
        source_train_max_samples=config.get("source_train_max_samples"),
        source_val_max_samples=config.get("source_val_max_samples"),
        target_eval_max_samples=config.get("target_eval_max_samples"),
        target_time_len=int(config.get("target_time_len", 128)),
        target_norm_mode=str(config.get("target_norm_mode", "source_stats")),
        target_zscore_clip=config.get("target_zscore_clip"),
        source_zscore_clip=config.get("source_zscore_clip"),
        source_exclude_raw_labels=config.get("source_exclude_raw_labels"),
        source_label_mapping_mode=str(config.get("source_label_mapping_mode", "default")),
        source_label_weight_map=config.get("source_label_weight_map"),
        source_class_weight_alpha=config.get("source_class_weight_alpha"),
    )


def reverse_source_batch_builder(dataset, raw_indices: np.ndarray):
    """Source batch builder for reverse direction (SEED → DEAP).

    SEED time_windows is [62,200]; need channel selection + resample before z-score.
    """
    x_seq_raw = dataset.time_windows[raw_indices].float()
    x_img_raw = dataset.freq_imgs[raw_indices].float()
    x_seq = x_seq_raw.index_select(1, dataset.seed_channel_indices)
    if x_seq.shape[-1] != getattr(dataset, 'target_time_len', 128):
        x_seq = F.interpolate(x_seq, size=getattr(dataset, 'target_time_len', 128), mode="linear", align_corners=False)
    x_seq = (x_seq - dataset.time_mean) / (dataset.time_std + 1e-6)
    x_img = (x_img_raw - dataset.freq_mean) / (dataset.freq_std + 1e-6)
    labels = dataset.labels[raw_indices].long()
    return x_seq, x_img, labels


def build_nosegate_model(checkpoint_path: str | Path, device: torch.device) -> EEGEmotionNet:
    model = EEGEmotionNet(
        num_classes=2,
        ms_depth=4,
        freq_ch=5,
        time_in_ch=32,
        time_len=128,
        dropout=0.5,
        num_frames=3,
        film_hid=64,
        ablate="no_segate",
        use_convnext_bn=False,
    ).to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model

def build_experiment_model(checkpoint_path: str | Path, device: torch.device, config: Optional[Dict[str, object]] = None) -> EEGEmotionNet:
    ablate = "none"
    use_convnext_bn = False
    dropout = 0.5
    ms_depth = 4
    temporal_depth = 1
    freq_depth = 1
    if config:
        ablate = str(config.get("model_ablate", "none"))
        use_convnext_bn = bool(config.get("use_convnext_bn", False))
        dropout = float(config.get("dropout", 0.5))
        ms_depth = int(config.get("ms_depth", 4))
        temporal_depth = int(config.get("temporal_depth", 1))
        freq_depth = int(config.get("freq_depth", 1))

    model = EEGEmotionNet(
        num_classes=2,
        ms_depth=ms_depth,
        freq_ch=5,
        time_in_ch=32,
        time_len=128,
        dropout=dropout,
        num_frames=3,
        film_hid=64,
        ablate=ablate,
        use_convnext_bn=use_convnext_bn,
        temporal_depth=temporal_depth,
        freq_depth=freq_depth,
    ).to(device)
    checkpoint_ref = "" if checkpoint_path is None else str(checkpoint_path).strip()
    random_init_tokens = {"", "none", "null", "random_init", "scratch", "from_scratch"}
    if checkpoint_ref.lower() not in random_init_tokens:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Enable non-strict loading to allow structural ablation
        missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if missing or unexpected:
            print(f"[build_experiment_model] Partial loading for ablate={ablate}: missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print(f"[build_experiment_model] Using random initialization for ablate={ablate}")
    model.eval()
    return model


def source_batch_builder(dataset, raw_indices: np.ndarray):
    x_seq_raw = dataset.time_windows[raw_indices].float()
    x_img_raw = dataset.freq_imgs[raw_indices].float()
    x_seq = (x_seq_raw - dataset.time_mean) / (dataset.time_std + 1e-6)
    x_img = (x_img_raw - dataset.freq_mean) / (dataset.freq_std + 1e-6)
    labels = dataset.labels[raw_indices].long()
    return x_seq, x_img, labels


def target_batch_builder(dataset, raw_indices: np.ndarray, with_labels=True):
    if hasattr(dataset, "get_transformed_freq_batch"):
        x_img_raw = dataset.get_transformed_freq_batch(raw_indices, include_residual_transfer=True)
    else:
        x_img_raw = dataset.freq_imgs[raw_indices].float()
    x_seq_raw = dataset.time_windows[raw_indices].float()
    if hasattr(dataset, "seed_channel_indices"):
        x_seq_raw = x_seq_raw.index_select(1, dataset.seed_channel_indices)
    if x_seq_raw.shape[-1] != getattr(dataset, "target_time_len", 128):
        x_seq_raw = F.interpolate(x_seq_raw, size=dataset.target_time_len, mode="linear", align_corners=False)
    x_seq = (x_seq_raw - dataset.time_mean) / (dataset.time_std + 1e-6)
    if hasattr(dataset, "_apply_freq_alignment") and not hasattr(dataset, "get_transformed_freq_batch"):
        x_img_raw = dataset._apply_freq_alignment(x_img_raw)
    x_img = (x_img_raw - dataset.freq_mean) / (dataset.freq_std + 1e-6)
    clip_value = getattr(dataset, "target_zscore_clip", None)
    if clip_value is not None:
        bound = float(clip_value)
        x_seq = torch.clamp(x_seq, min=-bound, max=bound)
        x_img = torch.clamp(x_img, min=-bound, max=bound)
    labels = dataset.labels[raw_indices].long() if with_labels else None
    return x_seq, x_img, labels


def _slice_metadata(dataset, start: int, end: int):
    return (
        dataset.sample_ids[start:end],
        dataset.trial_keys[start:end],
        dataset.subjects[start:end],
        dataset.sessions[start:end],
    )


def metric_summary(y_true: List[int], y_pred: List[int], losses: List[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    classes = sorted(set(yt.tolist()) | set(yp.tolist()))
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for cls in classes:
        tp = float(np.sum((yt == cls) & (yp == cls)))
        fp = float(np.sum((yt != cls) & (yp == cls)))
        fn = float(np.sum((yt == cls) & (yp != cls)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(np.mean(yt == yp)) if yt.size else 0.0,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
    }


def evaluate_model(
    model: EEGEmotionNet,
    dataset,
    device: torch.device,
    batch_size: int,
    batch_builder,
) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, torch.Tensor]]:
    criterion = torch.nn.CrossEntropyLoss()
    y_true: List[int] = []
    y_pred: List[int] = []
    losses: List[float] = []
    rows: List[Dict[str, object]] = []
    all_logits: List[torch.Tensor] = []
    all_probs: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_proj_feat: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), int(batch_size)):
            end = min(start + int(batch_size), len(dataset))
            raw_indices = dataset.indices[start:end]
            x_seq, x_img, labels = batch_builder(dataset, raw_indices)
            x_seq = x_seq.to(device)
            x_img = x_img.to(device)
            labels = labels.to(device)
            logits, probs, aux = model(x_seq, x_img)
            loss = criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            logits_cpu = logits.detach().cpu()
            probs_cpu = probs.detach().cpu()
            labels_cpu = labels.detach().cpu()
            preds_cpu = preds.detach().cpu()
            y_true.extend(labels_cpu.tolist())
            y_pred.extend(preds_cpu.tolist())
            losses.append(float(loss.detach().cpu()))
            all_logits.append(logits_cpu)
            all_probs.append(probs_cpu)
            all_labels.append(labels_cpu)
            all_proj_feat.append(aux["proj_feat"].detach().cpu())
            sample_ids, trial_keys, subjects, sessions = _slice_metadata(dataset, start, end)
            for idx in range(end - start):
                rows.append(
                    {
                        "sample_id": int(sample_ids[idx]),
                        "subject": str(subjects[idx]),
                        "session": str(sessions[idx]),
                        "trial_key": str(trial_keys[idx]),
                        "label": int(labels_cpu[idx].item()),
                        "prediction": int(preds_cpu[idx].item()),
                        "prob_0": float(probs_cpu[idx, 0].item()),
                        "prob_1": float(probs_cpu[idx, 1].item()),
                        "logit_0": float(logits_cpu[idx, 0].item()),
                        "logit_1": float(logits_cpu[idx, 1].item()),
                    }
                )
    summary = metric_summary(y_true, y_pred, losses)
    cm = confusion_matrix_binary(y_true, y_pred)
    summary["positive_recall"] = float(cm["tp"] / (cm["tp"] + cm["fn"])) if (cm["tp"] + cm["fn"]) > 0 else 0.0
    summary["confusion_matrix"] = cm
    payload = {
        "logits": torch.cat(all_logits, dim=0),
        "probs": torch.cat(all_probs, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "proj_feat": torch.cat(all_proj_feat, dim=0),
    }
    return summary, rows, payload


def save_eval_artifacts(
    output_dir: Path,
    prefix: str,
    summary: Dict[str, object],
    rows: List[Dict[str, object]],
    payload: Dict[str, torch.Tensor],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / f"{prefix}.json", summary)
    save_rows_csv(output_dir / f"{prefix}_predictions.csv", rows)
    save_json(output_dir / f"{prefix}_confusion_matrix.json", summary["confusion_matrix"])
    save_rows_csv(output_dir / f"{prefix}_per_subject_accuracy.csv", aggregate_accuracy(rows, "subject"))
    save_rows_csv(output_dir / f"{prefix}_per_session_accuracy.csv", aggregate_accuracy(rows, "session"))
    torch.save(payload, output_dir / f"{prefix}_payload.pt")

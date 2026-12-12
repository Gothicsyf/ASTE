"""Source-only cross-dataset training and frozen-model BSAT evaluation for ASTE.

Trains a source-only checkpoint, selects it exclusively by source-validation
accuracy (tie-breaking by lower validation loss), and evaluates the frozen
model across fixed frequency BSAT interpolation coefficients. Target labels are
used only when computing final evaluation metrics and predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


from utils.transfer.support import build_cross_dataset_bundle, build_experiment_model, make_logger, save_json
from utils.transfer.engine import train_source_only
from utils.transfer.reverse_data_bridge import build_reverse_datasets


FORWARD_TRAIN = ["01", "02", "03", "04", "05", "06", "08", "09", "10", "11", "12", "13", "14", "16", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "32"]
FORWARD_VAL = ["07", "15", "17", "18", "19", "31"]
REVERSE_TRAIN = ["1", "10", "11", "12", "14", "2", "3", "4", "5", "7", "8", "9"]
REVERSE_VAL = ["13", "15", "6"]
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_ratings(path: Path) -> dict[tuple[str, str], float]:
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(str(row["Participant_id"]).zfill(2), str(row["Trial"]).zfill(2))] = float(row["Valence"])
    if len(out) != 1280: raise ValueError(f"Expected 1280 DEAP ratings, got {len(out)}")
    return out


def deap_labels(payload: dict, ratings: dict[tuple[str, str], float]) -> torch.Tensor:
    labels = torch.empty(len(payload["freq_subjects"]), dtype=torch.long)
    for i, (sub, trial_key) in enumerate(zip(payload["freq_subjects"], payload["freq_trial_keys"])):
        key = (str(sub).zfill(2), str(trial_key).split("_")[-1].zfill(2))
        labels[i] = int(ratings[key] > 5.0)
    return labels


class SourceView(Dataset):
    def __init__(self, base): self.base = base
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        row = self.base[i]
        return row[0], row[1], row[2], row[5], row[6], row[7], row[8]


class EvalView(Dataset):
    """Uses source preprocessing; BSAT is the only conditional operation."""
    def __init__(self, base, source_mean, source_std, target_mean=None, target_std=None, lam=0.0):
        self.base, self.indices, self.sample_ids = base, base.indices, base.sample_ids
        self.subjects, self.sessions, self.trial_keys = base.subjects, base.sessions, base.trial_keys
        self.labels = base.labels; self.lam = float(lam)
        self.source_mean, self.source_std = source_mean.float(), source_std.float()
        self.target_mean = None if target_mean is None else target_mean.float()
        self.target_std = None if target_std is None else target_std.float()
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        raw = int(self.indices[i]); x_time = self.base.time_windows[raw].float()
        channels = getattr(self.base, "seed_channel_indices", None)
        if channels is not None:
            x_time = x_time.index_select(0, channels)
            if x_time.shape[-1] != self.base.target_time_len:
                x_time = F.interpolate(x_time[None], size=self.base.target_time_len, mode="linear", align_corners=False)[0]
        x_time = (x_time - self.base.time_mean.squeeze(0)) / (self.base.time_std.squeeze(0) + 1e-6)
        raw_freq = self.base.freq_imgs[raw].float()
        if self.lam and self.target_mean is not None:
            recal = ((raw_freq - self.target_mean.squeeze(0)) / (self.target_std.squeeze(0) + 1e-6)) * self.source_std.squeeze(0) + self.source_mean.squeeze(0)
            raw_freq = (1.0 - self.lam) * raw_freq + self.lam * recal
        x_freq = (raw_freq - self.source_mean.squeeze(0)) / (self.source_std.squeeze(0) + 1e-6)
        return x_time, x_freq, int(self.labels[raw]), self.sample_ids[i], self.subjects[i], self.sessions[i]


def freq_stats(base) -> tuple[torch.Tensor, torch.Tensor]:
    total = 0; sum_x = sum_x2 = None
    for start in range(0, len(base.indices), 512):
        x = base.freq_imgs[base.indices[start:start + 512]].float()
        s, s2 = x.sum((0, 2, 3), keepdim=True), (x * x).sum((0, 2, 3), keepdim=True)
        sum_x = s if sum_x is None else sum_x + s; sum_x2 = s2 if sum_x2 is None else sum_x2 + s2
        total += x.shape[0] * x.shape[2] * x.shape[3]
    return sum_x / total, torch.sqrt(torch.clamp(sum_x2 / total - (sum_x / total) ** 2, min=1e-12))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    cm = np.zeros((2, 2), dtype=int)
    for a, b in zip(y, p): cm[int(a), int(b)] += 1
    recalls, f1s = [], []
    for c in (0, 1):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        recalls.append(recall); f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
    return {"accuracy": float((y == p).mean()), "balanced_accuracy": float(np.mean(recalls)), "macro_f1": float(np.mean(f1s)), "confusion_matrix": cm.tolist(), "per_class_recall": recalls, "n": int(y.size)}


def evaluate(model, dataset, device, batch_size: int, num_workers: int = 0) -> tuple[dict, dict]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y, pred, prob, subs, sess = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x_time, x_freq, labels, *metadata = batch
            subjects, sessions = metadata[-2], metadata[-1]
            logits, *_ = model(x_time.to(device), x_freq.to(device))
            pr = torch.softmax(logits, 1).cpu().numpy()
            y.extend(labels.numpy().tolist()); pred.extend(pr.argmax(1).tolist()); prob.extend(pr[:, 1].tolist())
            subs.extend(map(str, subjects)); sess.extend(map(str, sessions))
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    return metrics(y, pred), {"y_true": y, "y_pred": pred, "y_prob": prob, "subject_id": np.asarray(subs), "session_id": np.asarray(sess)}


def participant_rows(payload: dict) -> list[dict]:
    rows = []
    for subject in sorted(set(payload["subject_id"].tolist())):
        mask = payload["subject_id"] == subject; m = metrics(payload["y_true"][mask], payload["y_pred"][mask])
        rows.append({"subject_id": subject, "n": int(mask.sum()), **{k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}})
    return rows


def bootstrap(a: dict, b: dict, seed: int) -> list[dict]:
    subjects = np.asarray(sorted(set(a["subject_id"].tolist())))
    rng = np.random.default_rng(seed); draws = np.empty((10000, 3), dtype=float)
    lookup_a = {s: np.flatnonzero(a["subject_id"] == s) for s in subjects}; lookup_b = {s: np.flatnonzero(b["subject_id"] == s) for s in subjects}
    for i in range(10000):
        sampled = rng.choice(subjects, len(subjects), replace=True)
        ia = np.concatenate([lookup_a[s] for s in sampled]); ib = np.concatenate([lookup_b[s] for s in sampled])
        ma, mb = metrics(a["y_true"][ia], a["y_pred"][ia]), metrics(b["y_true"][ib], b["y_pred"][ib])
        draws[i] = [mb[k] - ma[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")]
    return [{"metric": k, "delta": float(draws[:, j].mean()), "ci_low": float(np.quantile(draws[:, j], .025)), "ci_high": float(np.quantile(draws[:, j], .975)), "resamples": 10000, "cluster_unit": "participant"} for j, k in enumerate(("accuracy", "balanced_accuracy", "macro_f1"))]


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def bundle_for(direction: str, args, config: dict):
    if direction == "D2S":
        bundle = build_cross_dataset_bundle(config)
        deap = torch.load(args.deap_pt, map_location="cpu", weights_only=False)
        labels = deap_labels(deap, load_ratings(Path(args.ratings_csv)))
        bundle.train_dataset.labels = labels; bundle.val_dataset.labels = labels
    else:
        bundle = build_reverse_datasets(seed_pt_path=args.seed_pt, deap_pt_path=args.deap_pt, source_subjects=args.source_train_subjects + args.source_val_subjects, val_ratio=.2, split_seed=args.seed, train_noise_std=0.0, source_train_subjects=args.source_train_subjects, source_val_subjects=args.source_val_subjects, target_time_len=args.target_time_len, target_norm_mode="source_stats", source_exclude_raw_labels=[])
        raw = bundle.train_dataset.raw_labels
        bundle.train_dataset.labels = (raw == 2).long(); bundle.val_dataset.labels = (raw == 2).long()
        deap = torch.load(args.deap_pt, map_location="cpu", weights_only=False)
        bundle.target_dataset.labels = deap_labels(deap, load_ratings(Path(args.ratings_csv)))
    return bundle


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--direction", choices=("D2S", "S2D"), required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=3407); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--deap-pt", required=True); ap.add_argument("--seed-pt", required=True); ap.add_argument("--ratings-csv", required=True)
    ap.add_argument("--init-checkpoint", default="scratch", help="Full source model checkpoint; skips source training when provided.")
    ap.add_argument("--source-train-subjects", nargs="+", default=None)
    ap.add_argument("--source-val-subjects", nargs="+", default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--ms-depth", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--target-time-len", type=int, default=128)
    ap.add_argument("--lambda-freq", type=float, default=1.0)
    ap.add_argument("--sensitivity-grid", nargs="*", type=float, default=[])
    args = ap.parse_args(argv)
    if args.source_train_subjects is None:
        args.source_train_subjects = FORWARD_TRAIN if args.direction == "D2S" else REVERSE_TRAIN
    if args.source_val_subjects is None:
        args.source_val_subjects = FORWARD_VAL if args.direction == "D2S" else REVERSE_VAL
    if set(args.source_train_subjects) & set(args.source_val_subjects):
        raise ValueError("source train and validation subjects must be disjoint")
    seed_everything(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out = args.output; out.mkdir(parents=True, exist_ok=True); log = make_logger(out / "run.log", prefix=f"BSAT-{args.direction}-seed{args.seed}")
    train_sub, val_sub = args.source_train_subjects, args.source_val_subjects
    model_ablate = "none"
    config = {"experiment_name": f"formal_bsat_{args.direction}", "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "num_workers": args.num_workers, "device": args.device, "lr": args.lr, "weight_decay": args.weight_decay, "deap_pt": args.deap_pt, "seed_pt": args.seed_pt, "ratings_csv": args.ratings_csv, "source_train_subjects": train_sub, "source_val_subjects": val_sub, "target_filter_mode": "all", "target_filter_value": "all", "target_norm_mode": "source_stats", "target_time_len": args.target_time_len, "target_freq_alignment_mode": "none", "train_noise_std": 0.0, "model_ablate": model_ablate, "ms_depth": args.ms_depth, "dropout": args.dropout, "init_checkpoint": args.init_checkpoint, "source_only_mode": True, "pseudo_ce_weight": 0.0, "prototype_alignment_weight": 0.0, "target_compactness_weight": 0.0, "use_domain_adv": False, "bsat_enabled": True, "lambda_freq": args.lambda_freq, "bsat_eps": 1e-6, "bsat_target_stats": "complete_unlabeled_target", "bsat_source_stats": "source_train_only"}
    save_json(out / "config_snapshot.json", config); bundle = bundle_for(args.direction, args, config); save_json(out / "dataset_stats.json", bundle.stats)
    model = build_experiment_model(args.init_checkpoint, device, config)
    best = Path(args.init_checkpoint) if str(args.init_checkpoint).strip().lower() not in {"", "none", "null", "random_init", "scratch", "from_scratch"} else out / "checkpoints" / "best.pt"
    if best == out / "checkpoints" / "best.pt" and best.exists():
        raise FileExistsError(
            f"Existing source checkpoint found at {best}. "
            "Use a fresh output directory or pass it explicitly with --init-checkpoint."
        )
    if best == out / "checkpoints" / "best.pt":
        train_source_only(model, SourceView(bundle.train_dataset), SourceView(bundle.val_dataset), device, torch.nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay), out, args.epochs, args.batch_size, args.num_workers, None, log)
    ckpt = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    (out / "source_checkpoint_path.txt").write_text(str(best) + "\n", encoding="utf-8"); (out / "source_checkpoint_hash.txt").write_text(sha256(best) + "\n", encoding="utf-8")
    source_mean, source_std = bundle.train_dataset.freq_mean, bundle.train_dataset.freq_std
    source_eval, _ = evaluate(model, SourceView(bundle.val_dataset), device, args.batch_size, args.num_workers)
    # Strict source-only is completed before target inputs are ever used for statistics.
    base_result, base_payload = evaluate(model, EvalView(bundle.target_dataset, source_mean, source_std, lam=0.0), device, args.batch_size, args.num_workers)
    all_rows = [{"direction": args.direction, "method": "source_only", "lambda_f": 0.0, "seed": args.seed, **{k: base_result[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n")}}]
    payloads, detailed = {0.0: base_payload}, {0.0: base_result}
    np.savez(out / "predictions_source_only.npz", **base_payload); save_csv(out / "participant_metrics_source_only.csv", participant_rows(base_payload))
    # The only target access added after this point is complete-set, unlabeled band statistics.
    target_mean, target_std = freq_stats(bundle.target_dataset); np.savez(out / "bsat_stats.npz", source_mean=source_mean.numpy(), source_std=source_std.numpy(), target_mean=target_mean.numpy(), target_std=target_std.numpy())
    # Evaluate the configured coefficient first, followed by the post-hoc sensitivity grid.
    lambdas = [float(args.lambda_freq)] + [float(x) for x in args.sensitivity_grid if float(x) not in {0.0, float(args.lambda_freq)}]
    for lam in lambdas:
        view = EvalView(bundle.target_dataset, source_mean, source_std, target_mean if lam else None, target_std if lam else None, lam)
        result, payload = evaluate(model, view, device, args.batch_size, args.num_workers); payloads[lam] = payload
        name = "source_only" if lam == 0 else f"bsat_lambda{lam:g}"; np.savez(out / f"predictions_{name}.npz", **payload); save_csv(out / f"participant_metrics_{name}.csv", participant_rows(payload))
        detailed[lam] = result
        all_rows.append({"direction": args.direction, "method": name, "lambda_f": lam, "seed": args.seed, **{k: result[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "n")}})
    save_csv(out / "lambda_sensitivity.csv", all_rows); configured = next(r for r in all_rows if r["lambda_f"] == float(args.lambda_freq)); base = next(r for r in all_rows if r["lambda_f"] == 0.0)
    boot = bootstrap(payloads[0.0], payloads[float(args.lambda_freq)], args.seed); save_csv(out / "paired_bootstrap.csv", boot)
    stage = {"direction": args.direction, "seed": args.seed, "source_train_subjects": train_sub, "source_val_subjects": val_sub, "target_subjects": sorted(set(map(str, bundle.target_dataset.subjects))), "checkpoint": str(best), "checkpoint_hash": sha256(best), "checkpoint_epoch": ckpt.get("best_epoch"), "checkpoint_selection_criterion": "source_validation_accuracy_then_lower_validation_loss", "bsat_enabled": True, "lambda_freq": float(args.lambda_freq), "lambda_interpretation": "configured_evaluation_with_posthoc_sensitivity_grid", "bsat_eps": 1e-6, "source_stats_source": "source_train_only", "target_stats_source": "complete_unlabeled_target", "target_labels_used_for_bsat": False, "target_labels_used_for_selection": False, "target_bn_update": False, "target_backward": False, "target_pseudo_label": False, "prototype_alignment": False, "target_compactness_enabled": False, "variance_shrinkage_enabled": False, "target_freq_alignment_mode": "none", "source_val": source_eval, "source_only": base, "bsat_configured": configured, "bootstrap": boot, "protocol_audit": {"source_training_target_labels": False, "normalization_target_labels": False, "bsat_statistics_target_labels": False, "lambda_setting_target_labels": False, "checkpoint_selection_target_labels": False, "early_stopping_target_labels": False, "target_adaptation_training": False, "final_evaluation_target_labels": True}}
    save_json(out / "stage_summary.json", stage); save_json(out / "target_eval.json", {"source_only": detailed[0.0], "bsat_configured": detailed[float(args.lambda_freq)]}); log("COMPLETED source-only and configured BSAT evaluation.")
    return 0


if __name__ == "__main__": raise SystemExit(main())

#!/usr/bin/env python3
"""Display evaluation summaries produced by an ASTE run."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from typing import Any


def _mean_sd(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 6), "sd": round(sd, 6)}


def _summarize_loso(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ("accuracy", "balanced_accuracy", "macro_f1")
    by_session: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_session[int(row["session"])].append(row)
        by_subject[int(row["test_subject"])].append(row)

    per_session: dict[str, Any] = {}
    for session in sorted(by_session):
        items = by_session[session]
        per_session[f"session_{session}"] = {
            "n_participants": len(items),
            **{m: _mean_sd([float(r[m]) for r in items]) for m in metrics},
        }

    subject_averages: dict[str, list[float]] = {m: [] for m in metrics}
    for subject in sorted(by_subject):
        items = by_subject[subject]
        for m in metrics:
            subject_averages[m].append(statistics.mean(float(r[m]) for r in items))

    return {
        "n_folds": len(rows),
        "n_participants": len(by_subject),
        "per_session": per_session,
        "participant_averaged": {m: _mean_sd(subject_averages[m]) for m in metrics},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Include raw per-fold records for LOSO runs")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    candidates = [
        root / "stage_summary.json",
        root / "target_eval.json",
        root / "run_results.json",
        root / "results" / "summary_seed.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        print(f"# {path}")
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if path.name == "run_results.json" and isinstance(payload, list) and payload and "test_subject" in payload[0]:
                output: dict[str, Any] = _summarize_loso(payload)
                if args.full:
                    output["folds"] = payload
                print(json.dumps(output, ensure_ascii=False, indent=2))
            else:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            with path.open(newline="", encoding="utf-8") as handle:
                print(json.dumps(list(csv.DictReader(handle)), ensure_ascii=False, indent=2))
        return 0
    raise FileNotFoundError(f"No supported evaluation artifact found under {root}")


if __name__ == "__main__":
    raise SystemExit(main())

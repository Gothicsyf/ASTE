#!/usr/bin/env python3
"""Generate strict cyclic SEED Session-1 LOSO split files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload = torch.load(args.pt, map_location="cpu", weights_only=False)
    freq_subjects = [int(x) for x in payload["freq_subjects"]]
    freq_sessions = [str(x) for x in payload["freq_sessions"]]
    time_subjects = [int(x) for x in payload["time_subjects"]]
    time_sessions = [str(x) for x in payload["time_sessions"]]
    if freq_subjects != time_subjects or freq_sessions != time_sessions:
        raise RuntimeError("Frequency/time sample metadata are not aligned")
    subjects = sorted(set(freq_subjects))
    if subjects != list(range(1, 16)):
        raise RuntimeError(f"Expected subjects 1..15, got {subjects}")
    session1 = {s: sorted({d for u, d in zip(freq_subjects, freq_sessions) if u == s})[0] for s in subjects}
    session1_indices = [i for i, (s, d) in enumerate(zip(freq_subjects, freq_sessions)) if d == session1[s]]
    args.output.mkdir(parents=True, exist_ok=True)
    for test_subject in subjects:
        validation_subject = test_subject + 1 if test_subject < 15 else 1
        training_subjects = [s for s in subjects if s not in (test_subject, validation_subject)]
        split = {
            "dataset": "SEED", "session": 1,
            "session_dates": {str(k): v for k, v in session1.items()},
            "test_subject": test_subject, "validation_subject": validation_subject,
            "training_subjects": training_subjects,
            "train_indices": [i for i in session1_indices if freq_subjects[i] in training_subjects],
            "validation_indices": [i for i in session1_indices if freq_subjects[i] == validation_subject],
            "test_indices": [i for i in session1_indices if freq_subjects[i] == test_subject],
            "seed": args.seed,
        }
        (args.output / f"fold_testS{test_subject:02d}_valS{validation_subject:02d}.json").write_text(
            json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

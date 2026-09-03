#!/usr/bin/env python3
"""Display evaluation artifacts produced by an ASTE run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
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
            print(json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2))
        else:
            with path.open(newline="", encoding="utf-8") as handle:
                print(json.dumps(list(csv.DictReader(handle)), ensure_ascii=False, indent=2))
        return 0
    raise FileNotFoundError(f"No supported evaluation artifact found under {root}")


if __name__ == "__main__":
    raise SystemExit(main())

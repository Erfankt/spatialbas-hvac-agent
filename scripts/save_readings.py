#!/usr/bin/env python3
"""Add the readings up to now to the files in data/synthetic_history/.

GitHub runs this once a day (.github/workflows/save-readings.yml) and commits the
result. The month's file is a plain CSV; where the repository still holds the same
month packed (December 2026), the packed file is removed, so each month has one file.

    python scripts/save_readings.py

SYNTHETIC data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import record                              # noqa: E402
from src.history import HISTORY_DIR                 # noqa: E402


def save(folder: Path = HISTORY_DIR, now: pd.Timestamp | None = None) -> record.Gap:
    gap = record.Record(folder).fill(now)
    if not gap.problem:
        for plain in Path(folder).glob("readings_????-??.csv"):
            plain.with_name(plain.name + ".gz").unlink(missing_ok=True)
    return gap


if __name__ == "__main__":
    gap = save()
    if gap.problem:
        raise SystemExit(gap.problem)
    print(f"Added {gap.steps} readings per point, up to {gap.last}." if gap.steps else "Nothing new to add.")

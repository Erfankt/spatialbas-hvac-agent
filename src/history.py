"""The saved year of the imaginary building: reading it back.

``scripts/build_history.py`` writes ``data/synthetic_history/``; this module
reads it. The readings are in the app's upload format, one file per month, so
``data_loader.load_csv`` accepts every file as it is.

    from src import history
    history.manifest()["basepoint"]                 # '2026-12-23 00:00'
    july = history.read("2026-07-01", "2026-07-31") # one month of readings
    history.points()                                # the 78 points in plain words

SYNTHETIC data. ``answers()`` is for grading only: never pass it to the agent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HISTORY_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic_history"


def manifest(folder: Path = HISTORY_DIR) -> dict:
    return json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))


def read(first=None, last=None, folder: Path = HISTORY_DIR) -> pd.DataFrame:
    """Readings from day ``first`` to day ``last`` (both included; the whole year when left out)."""
    m = manifest(folder)
    first = pd.Timestamp(first or m["first_reading"]).normalize()
    last = pd.Timestamp(last or m["last_reading"]).normalize()
    parts = []
    for f in m["files"]:
        if pd.Timestamp(f["last_day"]) < first or pd.Timestamp(f["first_day"]) > last:
            continue
        d = pd.read_csv(Path(folder) / f["file"], parse_dates=["timestamp"], keep_default_na=False,
                        na_values={"value": [""], "setpoint": [""]}, dtype={"floor": str, "zone": str})
        parts.append(d[(d["timestamp"] >= first) & (d["timestamp"] < last + pd.Timedelta(days=1))])
    if not parts:
        raise ValueError(f"No saved readings between {first:%Y-%m-%d} and {last:%Y-%m-%d}.")
    return pd.concat(parts, ignore_index=True)


def points(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(folder) / "points.csv", dtype=str)


def calendar(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(folder) / "calendar.csv", parse_dates=["start", "end"])


def answers(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    """What really went wrong. For grading only: the agent must never see this."""
    return pd.read_csv(Path(folder) / "answers" / "problems.csv", parse_dates=["start", "end"])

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

import gzip
import json
from pathlib import Path

import pandas as pd

HISTORY_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic_history"


def manifest(folder: Path = HISTORY_DIR) -> dict:
    return json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))


def month_files(folder: Path = HISTORY_DIR, packed: bool = False) -> dict[str, Path]:
    """Month -> its file. The plain CSV wins over the packed one: it can hold newer readings.
    ``packed`` leaves the plain ones out: only the saved year as it was delivered."""
    out = {}
    for pattern in ("readings_????-??.csv.gz", *(() if packed else ("readings_????-??.csv",))):
        for path in sorted(Path(folder).glob(pattern)):
            out[path.name[9:16]] = path
    return dict(sorted(out.items()))


def read(first=None, last=None, folder: Path = HISTORY_DIR, packed: bool = False) -> pd.DataFrame:
    """Readings from day ``first`` to day ``last`` (both included; the saved year when left out).
    Later days are found too once the app has recorded them (``src/record.py``)."""
    m = manifest(folder)
    first = pd.Timestamp(first or m["first_reading"]).normalize()
    last = pd.Timestamp(last or m["last_reading"]).normalize()
    parts = []
    for month, path in month_files(folder, packed).items():
        if not f"{first:%Y-%m}" <= month <= f"{last:%Y-%m}":
            continue
        d = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False,
                        na_values={"value": [""], "setpoint": [""]}, dtype={"floor": str, "zone": str})
        parts.append(d[(d["timestamp"] >= first) & (d["timestamp"] < last + pd.Timedelta(days=1))])
    if not parts:
        raise ValueError(f"No saved readings between {first:%Y-%m-%d} and {last:%Y-%m-%d}.")
    return pd.concat(parts, ignore_index=True)


def saved_csv(entry: dict, folder: Path = HISTORY_DIR) -> bytes:
    """One file of the saved year (an entry of ``manifest()["files"]``), as it was delivered.
    Once readings have been added to December 2026 it is a plain CSV, sorted by time: the saved
    lines are picked out of it and put back in their first order, point by point."""
    path = Path(folder) / entry["file"]
    if path.exists():
        with gzip.open(path, "rb") as fh:
            return fh.read()
    d = pd.read_csv(path.with_suffix(""), dtype=str, keep_default_na=False)
    d = d[d["timestamp"] < manifest(folder)["basepoint"]]
    order = {p: i for i, p in enumerate(points(folder)["sensor_id"])}
    d = d.iloc[d["sensor_id"].map(order).argsort(kind="stable")]
    return d.to_csv(index=False, lineterminator="\n").encode("utf-8")


def points(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(folder) / "points.csv", dtype=str)


def calendar(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(folder) / "calendar.csv", parse_dates=["start", "end"])


def answers(folder: Path = HISTORY_DIR) -> pd.DataFrame:
    """What really went wrong. For grading only: the agent must never see this."""
    return pd.read_csv(Path(folder) / "answers" / "problems.csv", parse_dates=["start", "end"])

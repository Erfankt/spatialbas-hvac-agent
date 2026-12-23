"""Write one year of readings of the imaginary building: its saved past.

    python scripts/build_history.py            # writes data/synthetic_history/
    python scripts/build_history.py --check    # builds the year again and compares it with the saved files

**The basepoint is 2026-12-23 00:00.** Everything before it is saved here, one
year back to 2025-12-23, a reading every 15 minutes for each of the 78 points.
What happens after the basepoint is not decided yet.

Written to ``data/synthetic_history/``:

* ``readings_YYYY-MM.csv.gz``   one file per month, in the app's upload format
* ``points.csv``                the 78 points in plain words
* ``calendar.csv``              closures, events, maintenance and weather spells
* ``manifest.json``             what is in the folder, with a checksum per file
* ``answers/problems.csv``      what really went wrong (never shown to the agent)
* ``answers/state_at_basepoint.json``   the building at the basepoint, to go on from

The building is ``src/world.py``: the invented three-floor office of the
bundled sample on real dates, with seasons, public holidays and a surprise now
and then. Everything follows from the building number, so running this again
gives the same files. SYNTHETIC: no real building is behind these numbers.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import world as W  # noqa: E402
from src.simulator import AHUS, STEP_MIN, ZONES  # noqa: E402

OUT = ROOT / "data" / "synthetic_history"
BUILDING_NUMBER = 1
FIRST_DAY, BASEPOINT = "2025-12-23", "2026-12-23"
SETTLE_DAYS = 14        # simulated before the first saved day and thrown away, so the building has settled
VERSION = 1             # raise it when the saved files are built again in a different way

_WHAT = {
    "OAT": "Outdoor air temperature", "OA-RH": "Outdoor air humidity",
    "HWST": "Hot water temperature leaving the boilers", "HWRT": "Hot water temperature coming back",
    "CHWST": "Chilled water temperature leaving the chiller", "CHWRT": "Chilled water temperature coming back",
    "DP": "Pressure difference in the water loop", "Fire": "Firing rate (how hard the boiler works)",
    "Speed": "Pump speed", "Power": "Electric power of the chiller", "SAT": "Temperature of the air it supplies",
    "MAT": "Temperature of the mixed outdoor and return air", "RAT": "Temperature of the air returning from the rooms",
    "DuctSP": "Air pressure in the supply duct", "FilterDP": "Pressure drop across the filter (rises as it gets dirty)",
    "SF": "Supply fan speed", "CHWV": "Cooling valve position", "HWV": "Preheat valve position",
    "OAD": "Outdoor-air damper position", "SupplyFlow": "Total air it supplies",
    "ZoneTemp": "Room temperature", "Airflow": "Air flowing into the room", "Damper": "Air damper position",
    "Reheat": "Reheat valve position", "DAT": "Temperature of the air entering the room",
}
_WHERE = {"WEATHER": "weather station", "HW": "hot-water plant", "BLR-1": "boiler 1", "BLR-2": "boiler 2",
          "HWP-1": "hot-water pump", "CHW": "chilled-water plant", "CH-1": "chiller", "CHWP-1": "chilled-water pump"}


def describe(point: str) -> str:
    """One point in plain words."""
    eq, _, name = point.partition(".")
    eq, name = (eq, name) if name else ("WEATHER", point)
    if eq.startswith("VAV-"):
        where = f"{ZONES[eq[4:]][1].lower()} (room {eq[4:]}, floor {ZONES[eq[4:]][0]})"
    elif eq in AHUS:
        where = AHUS[eq][0].lower()
    else:
        where = _WHERE[eq]
    return f"{_WHAT[name]}, {where}"


def simulate(first: str = FIRST_DAY, basepoint: str = BASEPOINT, seed: int = BUILDING_NUMBER):
    """Run the building from ``first`` up to, not including, ``basepoint``."""
    first, basepoint = pd.Timestamp(first), pd.Timestamp(basepoint)
    world = W.World(seed, first - pd.Timedelta(days=SETTLE_DAYS), quiet_before=first)
    for _ in range(SETTLE_DAYS):
        world.run_day()
    logs = [world.run_day() for _ in range((basepoint - first).days)]
    return world, logs


def csv_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def months(logs) -> dict[str, bytes]:
    """Month -> its readings as CSV text."""
    by_month: dict[str, list] = {}
    for g in logs:
        by_month.setdefault(f"{g.date:%Y-%m}", []).append(g)
    return {m: csv_bytes(W.readings(days)) for m, days in by_month.items()}


def points_table() -> pd.DataFrame:
    rows = [{"sensor_id": p, "what_it_is": describe(p), **{k: W.INFO[p][k] for k in (
        "equipment", "building", "floor", "zone", "sensor_type", "point_class", "unit")}} for p in W.POINTS]
    return pd.DataFrame(rows)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(out: Path = OUT) -> dict:
    world, logs = simulate()
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers").mkdir(exist_ok=True)
    files = []
    for month, data in months(logs).items():
        name = f"readings_{month}.csv.gz"
        with open(out / name, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
            fh.write(data)                             # no time stamp inside, so the file can be rebuilt exactly
        days = [g.date for g in logs if f"{g.date:%Y-%m}" == month]
        files.append({"file": name, "first_day": f"{days[0]:%Y-%m-%d}", "last_day": f"{days[-1]:%Y-%m-%d}",
                      "readings": len(days) * W.STEPS_PER_DAY * len(W.POINTS), "csv_sha256": _sha(data)})
    small = {"points.csv": csv_bytes(points_table()),
             "calendar.csv": csv_bytes(W.calendar(world, logs[0].date, logs[-1].date)),
             "answers/problems.csv": csv_bytes(W.answers(world)),
             "answers/state_at_basepoint.json": (json.dumps(world.state(), indent=1) + "\n").encode("utf-8")}
    for name, data in small.items():
        (out / name).write_bytes(data)
    last = logs[-1].date + pd.Timedelta(days=1) - pd.Timedelta(minutes=STEP_MIN)
    manifest = {
        "what": "SYNTHETIC readings of an imaginary three-floor office. Not measured in any real building.",
        "building_number": BUILDING_NUMBER, "version": VERSION, "made_by": "scripts/build_history.py",
        "first_reading": f"{logs[0].date:%Y-%m-%d %H:%M}", "last_reading": f"{last:%Y-%m-%d %H:%M}",
        "basepoint": f"{pd.Timestamp(BASEPOINT):%Y-%m-%d %H:%M}", "minutes_between_readings": STEP_MIN,
        "clock": "local standard time all year, no daylight saving", "days": len(logs), "points": len(W.POINTS),
        "readings": sum(f["readings"] for f in files), "status_values": ["occupied", "startup", "unoccupied"],
        "files": files, "other_files": {name: _sha(data) for name, data in small.items()},
        "answers": "answers/ holds what really went wrong. Never show it to the agent.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def check(out: Path = OUT) -> list[str]:
    """Build the year again and compare it with the saved files. Returns what differs."""
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    world, logs = simulate()
    wrong = []
    for (month, data), f in zip(months(logs).items(), manifest["files"]):
        with gzip.open(out / f["file"], "rb") as fh:
            saved = fh.read()
        if not (_sha(data) == f["csv_sha256"] == _sha(saved)):
            wrong.append(f["file"])
    if _sha(csv_bytes(W.answers(world))) != manifest["other_files"]["answers/problems.csv"]:
        wrong.append("answers/problems.csv")
    return wrong


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the saved files with a fresh build")
    if ap.parse_args().check:
        differs = check()
        print("The saved history matches a fresh build." if not differs else f"Different: {', '.join(differs)}")
        raise SystemExit(1 if differs else 0)
    m = build()
    print(f"{m['readings']:,} readings, {m['points']} points, {m['first_reading']} to {m['last_reading']}, "
          f"{len(m['files'])} monthly files -> {OUT}")

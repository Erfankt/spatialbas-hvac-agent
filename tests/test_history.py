"""The building on real dates (src/world.py) and its saved year (data/synthetic_history)."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data_loader, history
from src import world as W
from src.agent import triage
from src.live import KINDS

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _days(n: int, start: str, seed: int = 1, rate: float = 0.0):
    world = W.World(seed, start, rate=rate)
    return world, [world.run_day() for _ in range(n)]


def _col(point: str) -> int:
    return W.POINTS.index(point)


# --------------------------------------------------------------------------- the world
def test_same_number_gives_the_same_days():
    (_, a), (_, b), (_, other) = _days(2, "2026-02-09"), _days(2, "2026-02-09"), _days(1, "2026-02-09", seed=2)
    assert all(np.array_equal(x.V, y.V) and np.array_equal(x.SP, y.SP, equal_nan=True) for x, y in zip(a, b))
    assert not np.allclose(a[0].V, other[0].V)


def test_a_run_can_stop_at_midnight_and_go_on():
    whole, days = _days(6, "2026-07-06", rate=1.0)            # something breaks every day
    first, _ = _days(3, "2026-07-06", rate=1.0)
    saved = json.loads(json.dumps(first.state()))             # as it is written to a file
    again = W.World.from_state(saved)
    for day in days[3:]:
        log = again.run_day()
        assert log.date == day.date and np.array_equal(log.V, day.V)
        assert np.array_equal(log.SP, day.SP, equal_nan=True) and np.array_equal(log.started, day.started)
    key = lambda w: [(p.pid, p.kind, p.target, p.start, p.end) for p in w.problems if p.end >= again.day * 96 - 96]
    assert key(again) == key(whole) and len(whole.problems) >= 4


def test_weather_follows_the_seasons_without_jumps():
    climate = W.Climate(1)
    month = lambda first: np.concatenate([climate.day(W.day_number(first) + i)[0] for i in range(31)])
    january, july = month("2026-01-01"), month("2026-07-01")
    assert january.mean() < 60 < 78 < july.mean()
    assert np.abs(np.diff(january)).max() < 3 and np.abs(np.diff(july)).max() < 3      # also across midnight
    humidity = climate.day(W.day_number("2026-07-15"))[1]
    assert 10 <= humidity.min() and humidity.max() <= 99


def test_closed_days_and_maintenance():
    assert W.holiday_name("2026-11-26") == "Thanksgiving Day" and W.holiday_name("2026-11-27")
    assert W.holiday_name("2026-07-03") == "Independence Day"         # July 4, 2026 is a Saturday
    assert not W.holiday_name("2026-07-06") and not W.holiday_name("2026-12-23")
    assert sum(bool(W.holiday_name(d)) for d in pd.date_range("2026-01-01", "2026-12-31")) == 10
    assert W.filters_replaced("2026-06-06") and not W.filters_replaced("2026-06-13")
    assert W.date_of(W.day_number("2026-12-23")).dayofweek == W.day_number("2026-12-23") % 7 == 2


def test_summer_the_building_is_cool_when_people_arrive():
    _, days = _days(4, "2026-07-10")                           # Friday to Monday, no problems
    saturday, sunday, monday = days[1], days[2], days[3]
    rooms = [_col(f"VAV-{z}.ZoneTemp") for z in W.ZONES]
    weekend = np.vstack([saturday.V, sunday.V])
    assert 78 < weekend[:, rooms].max() < 81.5                 # a closed building is kept under its limit
    assert (weekend[:, _col("AHU-2.SF")] > 1).any()            # ... by running when a room gets there
    assert monday.started[:24].any() and not monday.started[24:].any()      # started early, before 06:00
    assert np.abs(monday.V[28:76, rooms] - 74).max() < 1.5     # 07:00 to 19:00: at the cooling setpoint
    assert monday.V[60, _col("CH-1.Power")] > 5 and monday.V[60, _col("BLR-1.Fire")] == 0


def test_winter_the_building_is_warm_when_people_arrive():
    _, days = _days(4, "2026-02-13")                           # Friday to Monday in a cold front
    monday = days[3]
    rooms = [_col(f"VAV-{z}.ZoneTemp") for z in W.ZONES]
    assert days[1].V[:, _col("OAT")].min() < 32
    assert np.vstack([d.V for d in days])[:, rooms].min() > 60                # the night limit holds
    assert monday.started[:24].any()
    assert monday.V[40:76, rooms].min() > 68.5                 # 10:00 to 19:00: at the heating setpoint
    assert monday.V[12, _col("AHU-1.SF")] > 1 and monday.V[12, _col("AHU-1.OAD")] == 0     # warm-up on return air
    assert np.isnan(monday.SP[12, _col("AHU-1.SAT")])
    assert monday.V[16:24, _col("BLR-2.Fire")].max() > 50      # both boilers for the warm-up


def test_readings_have_the_app_format_and_hold_no_answers(tmp_path):
    world = W.World(1, "2026-03-02", rate=1.0)
    days = [world.run_day() for _ in range(7)]                 # Saturday March 7: new filters
    table = W.readings(days)
    assert list(table.columns) == W.COLUMNS and len(table) == 7 * 96 * 78
    assert world.problems and not set(table.columns) & set(triage.HIDDEN_COLS)
    words = " ".join(map(str, pd.unique(table[["status", "operating_note"]].to_numpy().ravel())))
    assert not any(kind in words for kind in KINDS) and "P00" not in words
    assert set(table["status"]) == {"occupied", "startup", "unoccupied"}
    notes = table[table["operating_note"] == W.FILTER_NOTE]
    assert set(notes["zone"]) == set(W.AHUS) and notes["timestamp"].dt.dayofweek.eq(5).all()
    path = tmp_path / "week.csv"
    table.to_csv(path, index=False)
    loaded = data_loader.load_csv(path)                        # the app reads it as it is
    assert len(loaded) == len(table) and {"extra_equipment", "extra_point_class"} <= set(loaded.columns)
    answers = W.answers(world)
    assert len(answers) == len(world.problems) and answers["start"].min() >= pd.Timestamp("2026-03-02")


def test_calendar_lists_closures_events_and_maintenance():
    cal = W.calendar(W.World(1, "2026-11-01"), "2026-11-01", "2026-12-22")
    notes = " | ".join(cal["note"])
    assert "Thanksgiving Day" in notes and W.FILTER_NOTE in notes and (cal["end"] >= cal["start"]).all()
    spells = cal[cal["where"] == "weather"]
    assert set(spells["note"]) <= {"cold front", "warm spell"} and len(spells)


# --------------------------------------------------------------------------- the saved year
@pytest.fixture(scope="module")
def manifest():
    return history.manifest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()      # whatever git did to line ends


def test_saved_year_ends_at_the_basepoint(manifest):
    assert manifest["first_reading"] == "2025-12-23 00:00" and manifest["last_reading"] == "2026-12-22 23:45"
    assert manifest["basepoint"] == "2026-12-23 00:00" and manifest["minutes_between_readings"] == 15
    assert manifest["readings"] == 365 * 96 * 78 == sum(f["readings"] for f in manifest["files"])
    state = json.loads((history.HISTORY_DIR / "answers" / "state_at_basepoint.json").read_text(encoding="utf-8"))
    assert state["next_day"] == "2026-12-23" and W.World.from_state(state).run_day().date == pd.Timestamp("2026-12-23")


def test_saved_files_are_whole(manifest):
    for f in manifest["files"]:
        with gzip.open(history.HISTORY_DIR / f["file"], "rb") as fh:
            data = fh.read()
        assert _sha(data) == f["csv_sha256"], f["file"]
        assert data.count(b"\n") - 1 == f["readings"], f["file"]
    for name, sha in manifest["other_files"].items():
        assert _sha((history.HISTORY_DIR / name).read_bytes()) == sha, name


def test_saved_year_still_comes_out_of_the_code(manifest):
    """The first two days are built again. If this fails, the building's physics changed:
    build the year again (scripts/build_history.py) and say so, or undo the change."""
    build = _script("build_history")
    _, days = build.simulate(build.FIRST_DAY, "2025-12-25")
    again, saved = W.readings(days), history.read("2025-12-23", "2025-12-24")
    pd.testing.assert_frame_equal(saved, again, check_dtype=False)


def test_saved_readings_hold_no_answers(manifest):
    july = history.read("2026-07-06", "2026-07-08")
    assert list(july.columns) == W.COLUMNS and len(july) == 3 * 96 * 78
    assert july.groupby("sensor_id")["timestamp"].diff().dropna().eq(pd.Timedelta("15min")).all()
    assert not set(july.columns) & set(triage.HIDDEN_COLS)
    assert not any(kind in " ".join(july["operating_note"].unique()) for kind in KINDS)
    answers = history.answers()
    assert set(answers["kind"]) == set(KINDS)                  # every kind of problem happens in the year
    assert answers["start"].min() >= pd.Timestamp("2025-12-23") and answers["start"].max() < pd.Timestamp("2026-12-23")
    assert len(history.points()) == 78 and {"Thanksgiving Day" in n for n in history.calendar()["note"]} == {True, False}


def test_app_reads_a_saved_month(manifest):
    raw = data_loader.load_csv(history.HISTORY_DIR / manifest["files"][0]["file"])
    assert raw["sensor_id"].nunique() == 78 and raw["timestamp"].min() == pd.Timestamp("2025-12-23")
    assert set(raw["extra_point_class"]) == {"sensor", "command"}


# --------------------------------------------------------------------------- nothing else moved
def test_bundled_sample_is_unchanged(tmp_path, monkeypatch):
    """Year-round operation is opt-in: the late-winter sample must come out exactly as before."""
    sim = _script("simulate_hvac_system")
    monkeypatch.setattr(sim, "OUT", tmp_path)
    sim.main()
    with gzip.open(tmp_path / "hvac_system_sample.csv.gz", "rb") as new, \
            gzip.open(ROOT / "data" / "sample" / "hvac_system_sample.csv.gz", "rb") as old:
        assert _sha(new.read()) == _sha(old.read())

"""The growing record (src/record.py): gaps are filled, old lines stay, nothing is written twice."""

import shutil

import numpy as np
import pandas as pd
import pytest

from src import history, live, record
from src import world as W

T = pd.Timestamp


@pytest.fixture()
def folder(tmp_path):
    out = tmp_path / "history"
    (out / "answers").mkdir(parents=True)
    for name in ("manifest.json", "readings_2026-11.csv.gz", "readings_2026-12.csv.gz", "answers/state_at_basepoint.json"):
        shutil.copy(history.HISTORY_DIR / name, out / name)
    return out


def test_a_gap_is_filled_from_the_last_reading_to_now(folder):
    gap = record.Record(folder).fill(T("2026-12-23 13:07"))
    assert (gap.first, gap.last, gap.steps) == (T("2026-12-23 00:00"), T("2026-12-23 13:00"), 53)
    before = (folder / "readings_2026-12.csv").read_bytes()
    gap = record.Record(folder).fill(T("2026-12-29 10:00"))              # the app was closed for six days
    assert (gap.first, gap.last, gap.steps) == (T("2026-12-23 13:15"), T("2026-12-29 10:00"), 564)
    after = (folder / "readings_2026-12.csv").read_bytes()
    assert after.startswith(before) and len(after) > len(before)         # earlier lines are untouched
    assert record.Record(folder).fill(T("2026-12-29 10:14")).steps == 0  # nothing is due yet
    assert (folder / "readings_2026-12.csv").read_bytes() == after
    d = history.read("2026-12-01", "2026-12-29", folder)
    assert not d.duplicated(["timestamp", "sensor_id"]).any()
    assert d.groupby("sensor_id")["timestamp"].agg(lambda t: t.sort_values().diff().dropna().eq(record.STEP).all()).all()


def test_many_small_steps_give_the_same_files_as_one_big_one(folder, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(folder, other)
    rec = record.Record(folder)
    for now in ("2026-12-23 00:05", "2026-12-23 00:20", "2026-12-25 23:59", "2026-12-26 00:00", "2026-12-31 23:50",
                "2027-01-01 00:00"):                                     # also midnight alone, and a new month
        assert not rec.fill(T(now)).problem
    record.Record(folder).fill(T("2027-02-02 08:00"))
    record.Record(other).fill(T("2027-02-02 08:00"))
    names = sorted(p.name for p in folder.glob("*.csv"))
    assert names == [f"readings_{m}.csv" for m in ("2026-12", "2027-01", "2027-02")]     # plain CSV, one a month
    for name in names:
        assert (folder / name).read_bytes() == (other / name).read_bytes()
        assert (folder / name).read_bytes().startswith(record.HEADER)
    assert (folder / "readings_2026-12.csv.gz").read_bytes() == \
        (history.HISTORY_DIR / "readings_2026-12.csv.gz").read_bytes()                   # the original stays


@pytest.mark.parametrize("cut", [1, 40, 5000, 12000])
def test_an_unfinished_ending_is_repaired(folder, cut):
    record.Record(folder).fill(T("2026-12-24 09:00"))
    path = folder / "readings_2026-12.csv"
    whole = path.read_bytes()
    path.write_bytes(whole[:-cut])                                       # the computer went off while writing
    record.Record(folder).fill(T("2026-12-24 09:00"))
    assert path.read_bytes() == whole


def test_a_file_saved_by_excel_is_left_alone(folder):
    record.Record(folder).fill(T("2026-12-24 09:00"))
    path = folder / "readings_2026-12.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1] + ["12/24/2026 9:00" + lines[-1][19:]]) + "\n")
    changed = path.read_bytes()
    rec = record.Record(folder)
    gap = rec.fill(T("2026-12-24 10:00"))
    assert "Excel" in gap.problem and path.read_bytes() == changed
    d = rec.table(T("2026-12-20"), T("2026-12-24 10:00"))                # the app still has every reading
    assert d.groupby("sensor_id").size().eq(4 * 96 + 41).all()


def test_a_locked_file_is_written_later(folder, monkeypatch):
    rec = record.Record(folder)
    rec.fill(T("2026-12-23 09:00"))

    def locked(self, table):
        raise PermissionError("in use")
    with monkeypatch.context() as m:
        m.setattr(record.Record, "_append", locked)
        gap = rec.fill(T("2026-12-23 09:15"))
        assert "Excel" in gap.problem and gap.steps == 1
        assert rec.table(T("2026-12-23"), T("2026-12-23 09:15"))["timestamp"].max() == T("2026-12-23 09:15")
    gap = rec.fill(T("2026-12-23 09:30"))
    assert not gap.problem and gap.steps == 2 and rec.last_saved() == T("2026-12-23 09:30")


def test_detection_follows_the_record_and_uses_only_the_past(folder):
    rec = record.Record(folder)
    rec.fill(T("2026-12-29 10:00"))
    start = T("2026-12-28")
    table = rec.table(start - pd.Timedelta(days=28), T("2026-12-29 10:00"))
    whole = live.RecordRun(1, table, start)
    whole.feed(table)
    whole.catch_up()
    assert whole.now == T("2026-12-29 10:00") and whole.live_steps == 137
    part = live.RecordRun(1, table[table["timestamp"] < "2026-12-28 12:00"], start)
    part.catch_up()
    for c in ("resid", "z", "if_score"):
        np.testing.assert_array_equal(part.S[c][:part.n], whole.S[c][:part.n])
    assert not set(whole.frame(1).columns) & {"problem", "label"} and not whole.problems
    whole.set_answers(rec.problems(), W.EPOCH)
    first = whole.exam()["rows"][0]                                      # a boiler fails that night
    assert first["problem"].kind == "boiler_failure" and first["result"] == "found"
    listed = pd.read_csv(folder / "answers" / "problems_after_basepoint.csv")
    assert "boiler_failure" in set(listed["kind"]) and (pd.to_datetime(listed["start"]) <= whole.now).all()

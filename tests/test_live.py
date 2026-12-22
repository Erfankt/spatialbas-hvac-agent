"""The live building: repeatable, blind to the answers, and never looking ahead."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from src import live, preprocessing, seasonal
from src.agent import triage


@pytest.fixture(scope="module")
def run():
    r = live.LiveRun(1)
    r.advance(live.STEPS_PER_DAY)
    return r


def test_same_number_gives_the_same_building(run):
    again = live.LiveRun(1)
    for _ in range(live.STEPS_PER_DAY // 3):          # other step sizes, same result
        again.advance(3)
    assert np.array_equal(run.V[:run.n], again.V[:again.n])
    assert [(p.kind, p.target, p.start) for p in run.problems] == [(p.kind, p.target, p.start) for p in again.problems]
    assert [(a.equipment, a.raised, a.category) for a in run.alarms.values()] == \
        [(a.equipment, a.raised, a.category) for a in again.alarms.values()]


def test_other_number_gives_another_building(run):
    assert not np.allclose(live.Outdoors(1).day(30)[0], live.Outdoors(2).day(30)[0])


def test_answers_are_not_in_the_readings(run):
    for df in (run.frame(3), run.export_readings()):
        assert not set(df.columns) & (set(triage.HIDDEN_COLS) | {"extra_injected_anomaly", "problem"})
        text = " ".join(map(str, df.select_dtypes(exclude=[np.number, "datetime"]).iloc[:, :].stack().unique()))
        assert not any(k in text for k in live.KINDS)


def test_a_reading_is_judged_without_the_future():
    a, b = live.LiveRun(3, surprises=False), live.LiveRun(3, surprises=False)
    a.advance(8)
    i = a.n - 1
    before = {c: a.S[c][i].copy() for c in live.SCORES}
    b.advance(8)
    b.add_problem("stuck_valve", "AHU-1")             # the futures now differ
    a.advance(16)
    b.advance(16)
    for c in live.SCORES:
        np.testing.assert_array_equal(a.S[c][i], before[c])
        np.testing.assert_array_equal(a.S[c][i], b.S[c][i])


def test_first_surprise_is_noticed(run):
    first = run.exam()["rows"][0]
    assert first["problem"].kind == "boiler_failure"
    assert first["result"] == "found" and first["right_kind"] and first["hours"] <= 3


def test_frozen_sensor_is_noticed_and_exam_counts_it():
    r = live.LiveRun(4, surprises=False)
    p = r.add_problem("stuck_sensor", "AHU-2.RAT", hours=20)
    assert r.add_problem("stuck_valve", "AHU-2") is None          # one problem per machine at a time
    with pytest.raises(ValueError):
        r.add_problem("stuck_valve", "VAV-1-01")
    r.advance(16 * live.STEPS_PER_HOUR)
    col = r.V[p.start:r.n, r.col["AHU-2.RAT"]]
    assert np.ptp(col) == 0
    x = r.exam()
    assert x["found"] == x["happened"] == x["right_kind"] == 1


def test_forest_bank_equals_scikit_learn():
    rng = np.random.default_rng(0)
    n, k = len(preprocessing.CANDIDATE_FEATURES), 3
    bank, data = live.ForestBank(k, n), []
    for j in range(k):
        X = rng.normal(j, 1 + j, (600, n))
        if j == 1:
            X[:400, 5] = np.nan                       # mostly missing: that feature is left out
        data.append(X)
        bank.fit(j, X, np.ones(600, dtype=bool))
    rows = np.vstack([X[-1] for X in data])
    got = bank.score(rows)
    for j, X in enumerate(data):
        use = np.isfinite(X).mean(axis=0) >= 0.5
        A = X[:, use]
        Z = (A - A.mean(axis=0)) / A.std(axis=0)
        m = IsolationForest(n_estimators=live.TREES, contamination=live.CONTAMINATION, random_state=42).fit(Z)
        assert got[j] == pytest.approx(-m.score_samples(Z[-1:])[0], abs=1e-9)
        assert bank.cut[j] == pytest.approx(-m.offset_)


def test_routines_equal_the_batch_fit():
    rng, hours = np.random.default_rng(1), np.arange(28 * 96) / 4
    V = np.column_stack([70 + 5 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.5, len(hours)) for _ in range(2)])
    V[100:110, 1] += 40
    coef, spread = live.fit_routines(hours, V, np.ones(V.shape, dtype=bool))
    for j in range(2):
        fit = seasonal.fit_routine(hours, V[:, j], seasonal.WEEK_HOURS, 21)
        np.testing.assert_allclose(coef[:, j], fit.coef, atol=1e-6)
        assert spread[j] == pytest.approx(fit.scale, rel=1e-6)


def test_equipment_checks_do_not_give_up_on_a_verdict():
    a = live.Alarm("A01", "AHU-1", 0, pd.Timestamp(0), pd.Timestamp(0), "equipment", 1, "", "", "", "",
                   log=[(0, "equipment", 1)])
    assert not live.LiveRun._may_revise(a, "transition", None, True)
    a.category, a.priority = "unclear", 3
    assert live.LiveRun._may_revise(a, "event", None, True) and live.LiveRun._may_revise(a, "equipment", 1, False)


def test_triage_survives_a_period_without_calendar_notes(run):
    df = run.frame(1)
    df["extra_operating_note"] = ""
    assert list(triage.calendar_from_data(df).columns) == ["start", "end", "building", "note"]

import numpy as np
import pandas as pd
import pytest

from src import evaluation, seasonal
from tests.conftest import make_stream


def routine_stream(days=21, seed=0, sensor_id="ZAT-1", noise=0.3):
    """A zone with a weekday schedule: setpoint 71 by day, 65 at night and
    on weekends. The room follows its setpoint gradually (about 6% of the
    gap per 10 minutes), as a real zone does, plus noise."""
    n = days * 144
    df = make_stream(sensor_id, n=n, start="2026-01-05", noise=noise, seed=seed)
    ts = df["timestamp"]
    occupied = (ts.dt.dayofweek < 5) & (ts.dt.hour >= 6) & (ts.dt.hour < 19)
    sp = np.where(occupied, 71.0, 65.0)
    temp = np.empty(n)
    temp[0] = sp[0]
    for i in range(1, n):
        temp[i] = temp[i - 1] + 0.06 * (sp[i] - temp[i - 1])
    df["value"] = temp + (df["value"] - 70.0)
    return df


# ---- the fit ----------------------------------------------------------------

def test_design_matrix_shape_and_columns():
    X = seasonal.design_matrix(np.array([0.0, 6.0, 12.0]), 24.0, 2)
    assert X.shape == (3, 5)
    assert np.allclose(X[:, 0], 1.0)
    assert X[1, 1] == pytest.approx(np.cos(2 * np.pi * 6 / 24))


def test_fit_recovers_a_pure_daily_wave():
    hours = np.arange(0, 24 * 10, 1 / 6)
    values = 70 + 3 * np.sin(2 * np.pi * hours / 24) + np.random.default_rng(1).normal(0, 0.05, hours.size)
    fit = seasonal.fit_routine(hours, values, 24.0, 2)
    expected = seasonal.expected_values(fit, hours)
    assert np.abs(expected - (70 + 3 * np.sin(2 * np.pi * hours / 24))).max() < 0.05


def test_choose_period_by_history():
    assert seasonal.choose_period(28, 3) == (168.0, 21)
    assert seasonal.choose_period(5, 3) == (24.0, 3)
    assert seasonal.choose_period(1, 3) is None


def test_hours_since_epoch_is_weekly_phase_stable():
    mondays = pd.Series(pd.to_datetime(["2026-01-05", "2026-01-12"]))
    h = seasonal.hours_since_epoch(mondays)
    assert (h % 168 == 0).all()


# ---- the detector -------------------------------------------------------------

def test_schedule_changes_are_not_flagged():
    df = routine_stream()
    res = seasonal.seasonal_zscore(df, threshold=4.0)
    # A clean schedule is the routine itself: almost nothing is flagged.
    assert res.df["seasonal_flag"].mean() < 0.01


def test_failed_setback_is_flagged():
    df = routine_stream()
    night = (df["timestamp"] >= "2026-01-14 20:00") & (df["timestamp"] < "2026-01-15 05:00")
    df.loc[night, "value"] += 6.0  # stayed at day temperature overnight
    res = seasonal.seasonal_zscore(df, threshold=4.0)
    assert res.df.loc[night, "seasonal_flag"].mean() > 0.9
    assert res.df.loc[~night, "seasonal_flag"].mean() < 0.01


def test_spike_is_flagged_and_does_not_bend_the_routine():
    df = routine_stream()
    df.loc[1500, "value"] += 8.0
    res = seasonal.seasonal_zscore(df, threshold=4.0)
    assert bool(res.df.loc[1500, "seasonal_flag"])
    clean = seasonal.seasonal_zscore(routine_stream(), threshold=4.0)
    shift = (res.df["seasonal_expected"] - clean.df["seasonal_expected"]).abs().max()
    assert shift < 0.05


def test_gaps_are_allowed_and_never_filled():
    df = routine_stream().drop(index=range(1000, 1300)).reset_index(drop=True)
    res = seasonal.seasonal_zscore(df)
    assert len(res.df) == len(df)
    assert res.df["seasonal_z"].notna().all()


def test_short_history_falls_back_then_skips():
    short = routine_stream(days=4)
    res = seasonal.seasonal_zscore(short)
    assert res.fits["ZAT-1"].period_hours == 24.0
    assert any("daily routine" in n for n in res.notes)

    tiny = routine_stream(days=1)
    res = seasonal.seasonal_zscore(tiny)
    assert res.skipped == ["ZAT-1"]
    assert res.df["seasonal_z"].isna().all()
    assert not res.df["seasonal_flag"].any()


def test_constant_sensor_is_skipped_not_divided_by_zero():
    df = routine_stream(days=15)
    df["value"] = 55.0
    res = seasonal.seasonal_zscore(df)
    assert res.skipped == ["ZAT-1"]


def test_each_sensor_gets_its_own_routine(two_streams):
    res = seasonal.seasonal_zscore(two_streams)
    assert set(res.fits) == {"ZAT-1", "SAT-9"}
    assert res.fits["ZAT-1"].coef[0] == pytest.approx(70.0, abs=0.2)
    assert res.fits["SAT-9"].coef[0] == pytest.approx(55.0, abs=0.2)


def test_rejects_bad_settings(stream):
    with pytest.raises(ValueError):
        seasonal.seasonal_zscore(stream, threshold=0)
    with pytest.raises(ValueError):
        seasonal.seasonal_zscore(stream, harmonics_per_day=0)


# ---- the FFT diagnostic -------------------------------------------------------

def test_periodogram_finds_the_daily_cycle():
    df = routine_stream()
    spec = seasonal.periodogram(df["timestamp"], df["value"])
    assert spec is not None
    assert spec.loc[0, "period_hours"] == pytest.approx(24.0, rel=0.02)
    assert 0 < spec["share"].sum() <= 1


def test_periodogram_refuses_gaps():
    df = routine_stream().drop(index=range(100, 110))
    assert seasonal.periodogram(df["timestamp"], df["value"]) is None


# ---- evaluation knows the third method ------------------------------------------

def test_evaluation_includes_seasonal(stream):
    df = seasonal.seasonal_zscore(routine_stream()).df
    df["baseline_flag"] = False
    df["z_score"] = 0.0
    df["label"] = df["seasonal_flag"]
    df.loc[0, "label"] = True
    pairs = evaluation.pairwise_agreement(df)
    assert pairs["pair"].tolist() == ["Rolling z-score & Seasonal (Fourier)"]
    sens = evaluation.threshold_sensitivity(df)
    assert "Seasonal (Fourier)" in set(sens["method"])
    metrics = evaluation.label_metrics(df)
    assert "Seasonal (Fourier)" in set(metrics["method"])


def test_known_limit_instant_switches_leave_edge_residuals():
    """Documented limitation: a step with no lag is drawn as a smooth curve,
    so a few readings right at each switch stand out. Kept as a test so the
    README's claim stays true."""
    df = routine_stream()
    ts = df["timestamp"]
    occupied = (ts.dt.dayofweek < 5) & (ts.dt.hour >= 6) & (ts.dt.hour < 19)
    df["value"] = np.where(occupied, 71.0, 65.0) + np.random.default_rng(3).normal(0, 0.3, len(df))
    res = seasonal.seasonal_zscore(df, threshold=4.0)
    flagged_hours = set(res.df.loc[res.df["seasonal_flag"], "timestamp"].dt.hour)
    assert res.df["seasonal_flag"].any()
    assert flagged_hours <= {5, 6, 7, 18, 19, 20}

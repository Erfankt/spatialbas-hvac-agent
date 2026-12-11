import numpy as np
import pandas as pd

from src import baseline, pipeline
from tests.conftest import make_stream


def routine(days=21, seed=0, sensor_id="ZAT-1"):
    """A zone that warms up every weekday morning and cools every evening."""
    n = days * 144
    df = make_stream(sensor_id, n=n, start="2026-01-05", noise=0.15, seed=seed)
    ts = df["timestamp"]
    occ = (ts.dt.dayofweek < 5) & (ts.dt.hour >= 6) & (ts.dt.hour < 19)
    sp = np.where(occ, 71.0, 65.0)
    temp = np.empty(n)
    temp[0] = sp[0]
    for i in range(1, n):
        temp[i] = temp[i - 1] + 0.15 * (sp[i] - temp[i - 1])
    df["value"] = temp + (df["value"] - 70.0)
    df["setpoint"] = sp
    return df


def test_steps_run_in_order_and_add_their_columns():
    res = pipeline.run(routine())
    for col in ("flatline_flag", "seasonal_resid", "seasonal_flag", "z_input",
                "z_score", "baseline_flag", "if_score", "if_flag"):
        assert col in res.df.columns
    assert "seasonal_resid" in res.features


def test_zscore_on_leftovers_ignores_the_daily_schedule():
    df = routine()
    raw_z = baseline.rolling_zscore(df, 48, 4.0, 12).df["baseline_flag"].sum()
    layered = pipeline.run(df).df["baseline_flag"].sum()
    assert raw_z > 20          # every warm-up and setback trips the raw z-score
    assert layered < raw_z / 5  # with the routine removed, almost none do


def test_spike_is_still_caught_by_the_zscore_step():
    df = routine()
    df.loc[1500, "value"] += 6.0
    out = pipeline.run(df).df
    assert bool(out.loc[1500, "baseline_flag"])
    assert bool(out.loc[1500, "seasonal_flag"])


def test_stuck_readings_are_flagged_and_kept_out_of_learning():
    df = routine()
    stuck = slice(1600, 1900)
    df.loc[stuck, "value"] = 80.0  # frozen at an odd value for two days
    res = pipeline.run(df)
    out = res.df
    assert out.loc[1700:1899, "flatline_flag"].all()
    # The routine is learned as if the flagged rows were not there.
    flagged = out["flatline_flag"].to_numpy()
    kept = df[~flagged].reset_index(drop=True)
    from src import seasonal
    ref = seasonal.seasonal_zscore(kept).fits["ZAT-1"]
    assert np.allclose(res.seasonal_fits["ZAT-1"].coef, ref.coef, atol=1e-6)
    # ...and the stuck value does not drag the routine toward 80.
    assert out["seasonal_expected"].max() < 72.5


def test_sensor_without_a_routine_falls_back_to_raw_readings():
    short = make_stream("SHORT", n=200, seed=3)   # under two days
    res = pipeline.run(short)
    out = res.df
    assert out["seasonal_z"].isna().all()
    assert np.allclose(out["z_input"], out["value"])
    assert any("raw readings" in n for n in res.notes)


def test_feature_order_does_not_change_the_isolation_forest():
    df = routine(days=15, seed=3)
    a = pipeline.run(df, features=["value", "seasonal_resid", "delta", "hour_sin"])
    b = pipeline.run(df, features=["hour_sin", "delta", "seasonal_resid", "value"])
    assert a.features == b.features
    assert (a.df["if_flag"] == b.df["if_flag"]).all()

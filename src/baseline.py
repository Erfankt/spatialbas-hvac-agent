"""Transparent statistical baseline: rolling z-score (proposal §6.2).

For each sensor stream, every observation is compared with the mean and
standard deviation of the *preceding* ``window`` observations (the current
point is excluded so a spike cannot mask itself):

    z_t = (x_t - mean(x_{t-window} .. x_{t-1})) / std(x_{t-window} .. x_{t-1})

An observation is flagged when ``|z_t| >= threshold``.

Honest limitations, surfaced rather than hidden (proposal §6.2):
* Early observations (fewer than ``min_periods`` of history) get no score.
* If the trailing window has zero variance the z-score is undefined (NaN,
  not flagged by z) — but a run of identical readings is itself unusual for
  a live analog sensor, so those observations get an explicit
  ``flatline_flag`` ("possible stuck reading, review recommended").
* The threshold is a configurable assumption, not a universal HVAC limit.
* A short rolling window adapts to daily patterns but can also absorb slow
  drifts; sustained anomalies may only be flagged at their onset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_WINDOW = 48
DEFAULT_THRESHOLD = 3.0
DEFAULT_MIN_PERIODS = 12


@dataclass
class BaselineResult:
    df: pd.DataFrame
    window: int
    threshold: float
    n_scored: int
    n_flagged: int
    n_zero_variance: int
    n_unscored: int


def constant_window(df: pd.DataFrame, window: int = DEFAULT_WINDOW,
                    min_periods: int = DEFAULT_MIN_PERIODS) -> pd.Series:
    """True where the previous ``window`` readings of the same sensor are all
    identical (rolling max - min == 0): a possible stuck sensor.

    Always uses the raw ``value``. pandas' rolling std on a constant window
    returns tiny nonzero values (floating-point cancellation), so the range
    is used instead.
    """
    min_periods = max(2, min(min_periods, window))
    grouped = df.groupby("sensor_id", sort=False)["value"]

    def shifted(stat):
        s = getattr(grouped.rolling(window=window, min_periods=min_periods), stat)()
        s = s.reset_index(level=0, drop=True)
        return s.groupby(df["sensor_id"], sort=False).shift(1)

    rng = (shifted("max") - shifted("min")).reindex(df.index)
    return (rng == 0.0) & rng.notna()


def rolling_zscore(
    df: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    min_periods: int = DEFAULT_MIN_PERIODS,
    value_col: str = "value",
) -> BaselineResult:
    """Score a prepared frame; adds ``z_score`` and ``baseline_flag``.

    ``value_col`` is the series the z-score is computed on: the raw reading
    by default, or the seasonal leftover (reading minus usual value) in the
    layered pipeline. The constant-window flag always uses the raw reading.

    The input must be sorted per sensor stream (as produced by
    ``preprocessing.prepare``). The returned frame is a copy.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if window < 2:
        raise ValueError("window must be >= 2 observations")
    min_periods = max(2, min(min_periods, window))

    out = df.copy()
    grouped = out.groupby("sensor_id", sort=False)[value_col]

    # Trailing statistics excluding the current observation.
    def _shifted_roll(stat: str) -> pd.Series:
        rolled = grouped.rolling(window=window, min_periods=min_periods)
        series = getattr(rolled, stat)(ddof=0) if stat == "std" else getattr(rolled, stat)()
        series = series.reset_index(level=0, drop=True)
        return series.groupby(out["sensor_id"], sort=False).shift(1)

    out["baseline_mean"] = _shifted_roll("mean")
    out["baseline_std"] = _shifted_roll("std")

    # Exact zero-variance detection: pandas' rolling std on a constant
    # window returns tiny nonzero values (floating-point cancellation), so
    # a constant window is detected via rolling max - min == 0 instead.
    window_range = (_shifted_roll("max") - _shifted_roll("min")).to_numpy(dtype=float)
    flatline = window_range == 0.0
    if value_col != "value":
        flatline = constant_window(out, window, min_periods).to_numpy(dtype=bool)

    std = out["baseline_std"].to_numpy(dtype=float)
    mean = out["baseline_mean"].to_numpy(dtype=float)
    value = out[value_col].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where((std > 0) & ~flatline, (value - mean) / std, np.nan)
    out["z_score"] = z
    out["baseline_flag"] = pd.Series(np.abs(z) >= threshold, index=out.index).fillna(False)
    # A full trailing window of identical readings from a numeric sensor is
    # a distinct signal (possible stuck/flatlined reading or export artifact).
    out["flatline_flag"] = flatline & ~np.isnan(mean)

    zero_var = int(out["flatline_flag"].sum())
    n_scored = int(np.isfinite(z).sum())
    return BaselineResult(
        df=out,
        window=window,
        threshold=threshold,
        n_scored=n_scored,
        n_flagged=int(out["baseline_flag"].sum()),
        n_zero_variance=zero_var,
        n_unscored=len(out) - n_scored,
    )

"""Fourier seasonal baseline with a residual z-score.

Building sensors repeat a routine: cool at night, warm in the morning,
different on weekends. This method learns that routine for each sensor and
flags readings that are far from their usual value *for that time of the
week*, rather than far from the last few hours.

How it works, per sensor stream
-------------------------------
1. **Learn the routine.** Fit a Fourier series (sines and cosines) of the
   timestamp by least squares. With at least ``WEEKLY_MIN_DAYS`` of data the
   period is one week, so weekday and weekend shapes differ; otherwise the
   period is one day. ``harmonics_per_day`` sets how sharp a daily shape the
   series can draw (3 means cycles down to 8 hours).

       expected(t) = a0 + sum_k [ a_k cos(2 pi k t / P) + b_k sin(2 pi k t / P) ]

2. **Subtract it.** residual = reading - expected.
3. **Scale and flag.** robust z = residual / (1.4826 * MAD of residuals);
   flagged when |robust z| >= threshold.

The fit is made robust by refitting twice without readings whose residual
is above ``CLIP_MADS`` robust spreads, so the anomalies themselves do not
bend the routine.

Honest limitations
------------------
* The routine is fitted on the whole selected record, so a reading's
  expected value uses data before *and after* it. That suits retrospective
  review, not real-time alerting.
* Least squares on timestamps does not need evenly spaced data, so gaps are
  allowed and never filled in. The FFT spectrum (``periodogram``) is only a
  diagnostic and is computed only on evenly spaced streams.
* A sharp schedule switch is drawn as a smooth curve, so readings right at
  a switch can leave larger residuals.
* A sensor stuck at a plausible value is not this method's job; the
  constant-window check covers it.
* Like every method here, a flag is an unusual pattern worth review, not
  a fault.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WEEK_HOURS = 168.0
DAY_HOURS = 24.0
WEEKLY_MIN_DAYS = 14.0    # two full weeks before a weekly routine is fitted
DAILY_MIN_DAYS = 2.0      # below this, no routine can be learned
DEFAULT_HARMONICS_PER_DAY = 3
DEFAULT_THRESHOLD = 4.0
CLIP_MADS = 5.0
ROBUST_PASSES = 2
MAD_TO_SIGMA = 1.4826
_EPOCH = pd.Timestamp("2000-01-03")  # a Monday, so weekly phase is stable


@dataclass
class SeasonalFit:
    """The fitted routine for one sensor."""
    period_hours: float
    harmonics: int
    coef: np.ndarray
    scale: float
    n_used: int


@dataclass
class SeasonalResult:
    df: pd.DataFrame
    threshold: float
    harmonics_per_day: int
    n_scored: int
    n_flagged: int
    fits: dict[str, SeasonalFit] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def hours_since_epoch(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Timestamps as float hours from a fixed Monday (timezone dropped)."""
    ts = pd.DatetimeIndex(pd.to_datetime(ts))
    if ts.tz is not None:
        ts = ts.tz_convert(None)
    return np.asarray((ts - _EPOCH) / pd.Timedelta(hours=1), dtype=float)


def design_matrix(hours: np.ndarray, period_hours: float, harmonics: int) -> np.ndarray:
    """Columns: 1, cos(2 pi k t / P), sin(2 pi k t / P) for k = 1..harmonics."""
    cols = [np.ones_like(hours)]
    for k in range(1, harmonics + 1):
        w = 2.0 * np.pi * k * hours / period_hours
        cols.append(np.cos(w))
        cols.append(np.sin(w))
    return np.column_stack(cols)


def choose_period(span_days: float, harmonics_per_day: int) -> tuple[float, int] | None:
    """Weekly routine with enough history, daily with less, none below that.

    A weekly series needs 7 times as many harmonics to draw the same daily
    detail, because the daily cycle is its 7th harmonic.
    """
    if span_days >= WEEKLY_MIN_DAYS:
        return WEEK_HOURS, 7 * harmonics_per_day
    if span_days >= DAILY_MIN_DAYS:
        return DAY_HOURS, harmonics_per_day
    return None


def _mad_scale(r: np.ndarray) -> float:
    """Robust spread; values within rounding error of zero count as zero,
    so a sensor that never changes is reported, not divided by ~0."""
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0
    scale = float(MAD_TO_SIGMA * np.median(np.abs(r - np.median(r))))
    return scale if scale > 1e-9 else 0.0


def fit_routine(hours: np.ndarray, values: np.ndarray, period_hours: float,
                harmonics: int) -> SeasonalFit | None:
    """Robust least-squares Fourier fit. ``None`` when it cannot be fitted."""
    X = design_matrix(hours, period_hours, harmonics)
    keep = np.isfinite(values)
    if keep.sum() < 3 * X.shape[1]:
        return None
    coef = None
    for _ in range(ROBUST_PASSES + 1):
        coef, *_ = np.linalg.lstsq(X[keep], values[keep], rcond=None)
        resid = values - X @ coef
        scale = _mad_scale(resid[keep])
        if scale <= 0:
            return None
        new_keep = np.isfinite(values) & (np.abs(resid) <= CLIP_MADS * scale)
        if new_keep.sum() < 3 * X.shape[1] or (new_keep == keep).all():
            break
        keep = new_keep
    resid = values - X @ coef
    scale = _mad_scale(resid[keep])
    if scale <= 0:
        return None
    return SeasonalFit(period_hours, harmonics, coef, scale, int(keep.sum()))


def expected_values(fit: SeasonalFit, hours: np.ndarray) -> np.ndarray:
    return design_matrix(hours, fit.period_hours, fit.harmonics) @ fit.coef


def seasonal_zscore(
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    harmonics_per_day: int = DEFAULT_HARMONICS_PER_DAY,
    exclude_col: str | None = None,
) -> SeasonalResult:
    """Add ``seasonal_expected``, ``seasonal_resid``, ``seasonal_z`` and
    ``seasonal_flag`` to a prepared frame (returns a copy).

    Rows where ``exclude_col`` is True (for example readings already marked
    as a possible stuck sensor) are left out of *learning* the routine but
    are still scored against it."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if harmonics_per_day < 1:
        raise ValueError("harmonics_per_day must be at least 1")

    out = df.copy()
    expected = np.full(len(out), np.nan)
    z = np.full(len(out), np.nan)
    fits: dict[str, SeasonalFit] = {}
    skipped: list[str] = []
    weekly, daily = [], []

    for sensor_id, idx in out.groupby("sensor_id", sort=True).indices.items():
        ts = out["timestamp"].iloc[idx]
        values = out["value"].iloc[idx].to_numpy(dtype=float)
        fit_values = values.copy()
        if exclude_col is not None and exclude_col in out.columns:
            fit_values[out[exclude_col].iloc[idx].fillna(False).to_numpy(dtype=bool)] = np.nan
        span_days = (ts.max() - ts.min()) / pd.Timedelta(days=1)
        choice = choose_period(float(span_days), harmonics_per_day)
        if choice is None:
            skipped.append(str(sensor_id))
            continue
        hours = hours_since_epoch(ts)
        fit = fit_routine(hours, fit_values, *choice)
        if fit is None:
            skipped.append(str(sensor_id))
            continue
        fits[str(sensor_id)] = fit
        (weekly if fit.period_hours == WEEK_HOURS else daily).append(str(sensor_id))
        e = expected_values(fit, hours)
        expected[idx] = e
        z[idx] = (values - e) / fit.scale

    out["seasonal_expected"] = expected
    out["seasonal_resid"] = out["value"].to_numpy(dtype=float) - expected
    out["seasonal_z"] = z
    out["seasonal_flag"] = pd.Series(np.abs(z) >= threshold, index=out.index).fillna(False)

    notes = []
    if daily:
        notes.append(
            f"Seasonal baseline: {len(daily)} sensor(s) have under "
            f"{WEEKLY_MIN_DAYS:g} days of data, so only a daily routine was "
            f"fitted ({', '.join(daily)}).")
    if skipped:
        notes.append(
            f"Seasonal baseline skipped {len(skipped)} sensor(s) with under "
            f"{DAILY_MIN_DAYS:g} days of data or no variation "
            f"({', '.join(skipped)}). Their readings are left unscored.")

    return SeasonalResult(
        df=out,
        threshold=threshold,
        harmonics_per_day=harmonics_per_day,
        n_scored=int(np.isfinite(z).sum()),
        n_flagged=int(out["seasonal_flag"].sum()),
        fits=fits,
        skipped=skipped,
        notes=notes,
    )


def is_evenly_spaced(ts: pd.Series, tolerance: float = 0.0) -> bool:
    """True when every step between readings is the same length."""
    steps = pd.Series(pd.to_datetime(ts)).sort_values().diff().dropna()
    if steps.empty:
        return False
    return float((steps != steps.iloc[0]).mean()) <= tolerance


def periodogram(ts: pd.Series, values: pd.Series, top: int = 6) -> pd.DataFrame | None:
    """FFT power spectrum of one evenly spaced stream.

    Returns the ``top`` strongest cycles as period (hours) and their share
    of the total variance, or ``None`` when the stream has gaps or uneven
    spacing (an FFT needs evenly spaced samples, and nothing is filled in).
    """
    order = np.argsort(pd.to_datetime(ts).to_numpy())
    ts = pd.Series(pd.to_datetime(ts).to_numpy()[order])
    y = np.asarray(values, dtype=float)[order]
    if len(y) < 16 or not np.isfinite(y).all() or not is_evenly_spaced(ts):
        return None
    step_hours = (ts.iloc[1] - ts.iloc[0]) / pd.Timedelta(hours=1)
    y = y - y.mean()
    power = np.abs(np.fft.rfft(y)) ** 2
    freq = np.fft.rfftfreq(len(y), d=step_hours)  # cycles per hour
    power, freq = power[1:], freq[1:]             # drop the mean
    total = power.sum()
    if total <= 0:
        return None
    best = np.argsort(power)[::-1][:top]
    return pd.DataFrame({
        "period_hours": 1.0 / freq[best],
        "share": power[best] / total,
    }).reset_index(drop=True)

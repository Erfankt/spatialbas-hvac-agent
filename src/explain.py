"""Statistics behind each flagging approach, as small testable functions.

The dashboard's "How it works" tab uses these to show the arithmetic of each
method on the user's own data. They recompute values from raw readings
(rather than reading stored columns) so the worked examples are an
independent check on the detectors; the tests confirm the two agree.

Approaches explained
--------------------
Rolling z-score        z_t = (x_t - mu_t) / sigma_t over the previous W readings
Isolation Forest       s(x, n) = 2 ** (-E[h(x)] / c(n))
Constant window        range_t = max - min of the previous W readings == 0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Euler–Mascheroni constant, used in the harmonic-number approximation.
EULER_GAMMA = 0.5772156649015329

#: scikit-learn builds each isolation tree on a random subsample of up to
#: this many readings (``max_samples="auto"``), so this is the usual ``n``.
DEFAULT_TREE_SAMPLE_SIZE = 256

#: Plain-language meaning of each Isolation Forest feature.
FEATURE_MEANINGS: dict[str, str] = {
    "value": "The reading itself.",
    "seasonal_resid": "Leftover: the reading minus its usual value for that time of the week (from the seasonal step).",
    "delta": "Change since the previous reading of the same sensor.",
    "rolling_mean": "Average of the latest window of readings (including this one).",
    "rolling_std": "Spread (standard deviation) of the latest window of readings.",
    "setpoint_deviation": "Reading minus its setpoint; only where a setpoint exists.",
    "hour_sin": "Time of day on a 24-hour circle (sine), so 23:50 sits near 00:10.",
    "hour_cos": "Time of day on a 24-hour circle (cosine).",
    "is_weekend": "1 on Saturday and Sunday, otherwise 0.",
}


# --------------------------------------------------------------------------
# Rolling z-score
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ZScoreExample:
    timestamp: pd.Timestamp
    value: float
    window_mean: float
    window_std: float
    z: float
    threshold: float
    n_history: int
    flagged: bool


def zscore_example(
    values: pd.Series,
    position: int,
    window: int,
    threshold: float,
    min_periods: int = 12,
) -> ZScoreExample | None:
    """Recompute the rolling z-score for one reading from raw values.

    ``values`` is one sensor's readings in time order (index = timestamps or
    any index; the timestamp is read from the index if it is a datetime
    index, else left as NaT). The window is the up-to-``window`` readings
    *before* ``position``; the current reading is excluded, exactly as in
    ``baseline.rolling_zscore``. Returns ``None`` when there is not enough
    history (fewer than ``min_periods`` earlier readings).
    """
    if position < 0 or position >= len(values):
        raise IndexError("position outside the series")
    history = values.iloc[max(0, position - window):position].astype(float)
    if len(history) < max(2, min(min_periods, window)):
        return None
    mean = float(history.mean())
    std = float(history.std(ddof=0))
    x = float(values.iloc[position])
    z = (x - mean) / std if std > 0 else float("nan")
    ts = values.index[position]
    return ZScoreExample(
        timestamp=ts if isinstance(ts, pd.Timestamp) else pd.NaT,
        value=x,
        window_mean=mean,
        window_std=std,
        z=z,
        threshold=threshold,
        n_history=len(history),
        flagged=bool(np.isfinite(z) and abs(z) >= threshold),
    )


# --------------------------------------------------------------------------
# Isolation Forest
# --------------------------------------------------------------------------

def harmonic_number(i: float) -> float:
    """H(i) ~ ln(i) + Euler's constant (the approximation used by the
    Isolation Forest paper)."""
    return float(np.log(i) + EULER_GAMMA)


def expected_path_length(n: int) -> float:
    """c(n): average depth of an unsuccessful search in a binary search tree
    built on ``n`` points. It normalizes tree depth so scores are comparable
    across sample sizes.

        c(n) = 2 H(n - 1) - 2 (n - 1) / n     (c(2) = 1, c(1) = 0)
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * harmonic_number(n - 1) - 2.0 * (n - 1) / n


def isolation_score(mean_path_length: float, n: int) -> float:
    """Anomaly score s(x, n) = 2 ** (-E[h(x)] / c(n)), in (0, 1].

    ``E[h(x)]`` is the average number of random splits needed to isolate
    the reading across all trees. Near 1: isolated very quickly (unusual).
    Around 0.5 or below: about as deep as a typical point. The dashboard's
    ``if_score`` is this quantity (scikit-learn's ``-score_samples``).
    """
    c = expected_path_length(n)
    if c <= 0:
        raise ValueError("n must be at least 2")
    if mean_path_length < 0:
        raise ValueError("path length cannot be negative")
    return float(2.0 ** (-mean_path_length / c))


def score_cutoff(scores: pd.Series, flags: pd.Series) -> float:
    """The score where flagging starts: the lowest score among flagged
    readings (NaN when nothing is flagged). Flagging is a share-based cut
    (the top ``contamination`` fraction of a sensor's scores), so this is
    the realised threshold tau in "flag when s >= tau"."""
    flagged_scores = scores[flags.fillna(False).astype(bool)].dropna()
    return float(flagged_scores.min()) if len(flagged_scores) else float("nan")


# --------------------------------------------------------------------------
# Constant window
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FlatWindowExample:
    value_range: float
    n_history: int
    flagged: bool


def flat_window_example(
    values: pd.Series,
    position: int,
    window: int,
    min_periods: int = 12,
) -> FlatWindowExample | None:
    """Range (max - min) of the readings before ``position``; flagged when
    it is exactly zero. Returns ``None`` with too little history."""
    if position < 0 or position >= len(values):
        raise IndexError("position outside the series")
    history = values.iloc[max(0, position - window):position].astype(float)
    if len(history) < max(2, min(min_periods, window)):
        return None
    value_range = float(history.max() - history.min())
    return FlatWindowExample(
        value_range=value_range,
        n_history=len(history),
        flagged=value_range == 0.0,
    )

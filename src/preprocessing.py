"""Documented cleaning and feature construction (proposal §5.4, §6.3).

Design rules
------------
* Every row removed is counted and reported in a human-readable log —
  nothing disappears silently.
* Missing values are **never imputed automatically**. Gaps stay gaps.
* Original ``source_row`` indices and location fields are preserved so every
  flagged observation traces back to the source file (proposal §3).
* Feature windows are expressed in observations (not wall-clock time), which
  is transparent and robust to modest sampling irregularity; the effective
  time span is window x median sampling interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Features the Isolation Forest may use, in display order (proposal §6.3).
CANDIDATE_FEATURES = (
    "value",
    "seasonal_resid",
    "delta",
    "rolling_mean",
    "rolling_std",
    "setpoint_deviation",
    "hour_sin",
    "hour_cos",
    "is_weekend",
)


@dataclass
class PrepResult:
    """Cleaned data plus an explicit log of what was done."""

    df: pd.DataFrame
    log: list[str] = field(default_factory=list)
    dropped_invalid_timestamp: int = 0
    dropped_missing_value: int = 0
    dropped_exact_duplicates: int = 0
    dropped_conflicting_duplicates: int = 0


def prepare(df: pd.DataFrame) -> PrepResult:
    """Clean a canonical frame with an explicit, reproducible log.

    Steps (in order): drop rows with unparseable timestamps; drop rows with
    missing/non-finite values; drop exact duplicates; resolve timestamp
    collisions on a sensor by keeping the first occurrence; sort each sensor
    stream chronologically.
    """
    result = PrepResult(df=df)
    out = df.copy()

    mask = out["timestamp"].isna()
    result.dropped_invalid_timestamp = int(mask.sum())
    if result.dropped_invalid_timestamp:
        result.log.append(
            f"Dropped {result.dropped_invalid_timestamp:,} row(s) with "
            "unparseable timestamps."
        )
        out = out[~mask]

    numeric = pd.to_numeric(out["value"], errors="coerce")
    out = out.assign(value=numeric.where(np.isfinite(numeric)))
    mask = out["value"].isna()
    result.dropped_missing_value = int(mask.sum())
    if result.dropped_missing_value:
        result.log.append(
            f"Dropped {result.dropped_missing_value:,} row(s) with missing or "
            "non-finite values (no imputation performed)."
        )
        out = out[~mask]

    before = len(out)
    out = out.drop_duplicates(subset=["sensor_id", "timestamp", "value"])
    result.dropped_exact_duplicates = before - len(out)
    if result.dropped_exact_duplicates:
        result.log.append(
            f"Dropped {result.dropped_exact_duplicates:,} exact duplicate "
            "observation(s)."
        )

    before = len(out)
    out = out.drop_duplicates(subset=["sensor_id", "timestamp"], keep="first")
    result.dropped_conflicting_duplicates = before - len(out)
    if result.dropped_conflicting_duplicates:
        result.log.append(
            f"Dropped {result.dropped_conflicting_duplicates:,} conflicting "
            "duplicate(s) (same sensor and timestamp, different value); "
            "kept the first occurrence."
        )

    out = out.sort_values(["sensor_id", "timestamp"], kind="mergesort")
    out = out.reset_index(drop=True)
    result.log.append(
        f"Sorted {out['sensor_id'].nunique()} sensor stream(s) "
        f"chronologically; {len(out):,} observation(s) ready for analysis."
    )
    result.df = out
    return result


def build_features(
    df: pd.DataFrame,
    window: int = 48,
    min_periods: int = 12,
) -> pd.DataFrame:
    """Add per-stream model features to a *prepared* frame.

    Parameters
    ----------
    window:
        Rolling window length in observations (e.g., 48 obs at a 10-minute
        interval spans 8 hours).
    min_periods:
        Minimum observations required before rolling statistics are defined;
        earlier rows have NaN features and are excluded from model scoring
        (reported, not imputed).

    Features (proposal §6.3): raw ``value``; first difference ``delta``;
    ``rolling_mean`` / ``rolling_std`` of the trailing window;
    ``setpoint_deviation`` when a setpoint exists; time-of-week encodings
    ``hour_sin`` / ``hour_cos`` / ``is_weekend``.
    """
    if window < 2:
        raise ValueError("window must be >= 2 observations")
    min_periods = max(2, min(min_periods, window))

    out = df.copy()
    grouped = out.groupby("sensor_id", sort=False)["value"]
    out["delta"] = grouped.diff()
    rolling = grouped.rolling(window=window, min_periods=min_periods)
    out["rolling_mean"] = rolling.mean().reset_index(level=0, drop=True)
    out["rolling_std"] = rolling.std(ddof=0).reset_index(level=0, drop=True)

    if "setpoint" in out.columns and out["setpoint"].notna().any():
        out["setpoint_deviation"] = out["value"] - out["setpoint"]

    hours = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    out["is_weekend"] = (out["timestamp"].dt.dayofweek >= 5).astype(float)
    return out


def available_features(df: pd.DataFrame) -> list[str]:
    """Candidate features actually present (with any data) in this frame."""
    return [
        f for f in CANDIDATE_FEATURES
        if f in df.columns and df[f].notna().any()
    ]

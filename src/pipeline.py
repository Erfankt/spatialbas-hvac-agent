"""The layered detection pipeline: each step builds on the one before.

Order (and why):

1. **Constant window** (data-quality check). A sensor whose readings are all
   identical over the look-back window may be stuck; it is not reporting
   the room, so those readings are flagged and kept out of *learning* in
   the later steps (they are still scored).
2. **Seasonal baseline.** Learn each sensor's daily and weekly routine
   (Fourier series) and subtract it. The leftover is how far each reading
   is from its usual value for that time of the week. Large leftovers are
   flagged.
3. **Rolling z-score on the leftovers.** With the routine removed, normal
   schedule changes (the morning warm-up, the evening setback) no longer
   look like jumps; what remains are sudden changes relative to the last
   few hours.
4. **Isolation Forest**, with the leftover as one of its inputs, so that it
   judges "unusual compared with the routine" together with rate of change,
   setpoint gap and time of day.

A sensor the seasonal step cannot fit (too little data, or no variation)
falls back to its raw readings in steps 3 and 4; the run notes say which.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import baseline, preprocessing, seasonal
from . import isolation_forest as iforest

STEPS = ("Constant window", "Seasonal baseline", "Rolling z-score on leftovers",
         "Isolation Forest")


@dataclass
class PipelineResult:
    df: pd.DataFrame
    prep_log: list[str]
    features: list[str]
    seasonal_fits: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def run(
    raw: pd.DataFrame,
    window: int = 48,
    min_periods: int = 12,
    z_threshold: float = 4.0,
    seasonal_threshold: float = 4.0,
    harmonics_per_day: int = 3,
    contamination: float = 0.01,
    n_estimators: int = 200,
    features: list[str] | tuple[str, ...] | None = None,
) -> PipelineResult:
    # Commands (valve, damper, fan-speed and firing-rate outputs) are what the
    # controller asked for, not measurements. When the data say which points
    # are commands, only sensors are scored; commands are kept as context
    # for the charts and the review agent.
    context = None
    if "extra_point_class" in raw.columns:
        is_cmd = raw["extra_point_class"].astype(str).str.lower().eq("command")
        if is_cmd.any() and (~is_cmd).any():
            context, raw = raw[is_cmd].copy(), raw[~is_cmd].copy()
    res = _run(raw, window, min_periods, z_threshold, seasonal_threshold, harmonics_per_day,
               contamination, n_estimators, features)
    if context is not None:
        ctx = preprocessing.prepare(context).df
        for col in ("flatline_flag", "seasonal_flag", "baseline_flag", "if_flag", "if_scored"):
            ctx[col] = False
        res.df = (pd.concat([res.df, ctx], ignore_index=True)
                  .sort_values(["sensor_id", "timestamp"]).reset_index(drop=True))
        res.notes.append(f"{context['sensor_id'].nunique()} command point(s) (valves, dampers, fan and "
                         "pump speeds, firing rates) are shown as context and not scored.")
    return res


def _run(raw, window, min_periods, z_threshold, seasonal_threshold, harmonics_per_day,
         contamination, n_estimators, features) -> PipelineResult:
    prep = preprocessing.prepare(raw)
    df = preprocessing.build_features(prep.df, window=window, min_periods=min_periods)
    notes: list[str] = []

    # 1. Constant window: possible stuck sensor, kept out of learning.
    df["flatline_flag"] = baseline.constant_window(df, window, min_periods)

    # 2. Seasonal baseline, learned without the stuck readings.
    sres = seasonal.seasonal_zscore(df, threshold=seasonal_threshold,
                                    harmonics_per_day=harmonics_per_day,
                                    exclude_col="flatline_flag")
    df = sres.df
    notes += sres.notes

    # 3. Rolling z-score on the leftovers (raw readings where no routine).
    df["z_input"] = df["seasonal_resid"].where(df["seasonal_resid"].notna(), df["value"])
    if sres.skipped:
        notes.append("Rolling z-score uses raw readings for "
                     + ", ".join(sres.skipped) + " (no routine could be learned).")
    bres = baseline.rolling_zscore(df, window=window, threshold=z_threshold,
                                   min_periods=min_periods, value_col="z_input")
    df = bres.df

    # 4. Isolation Forest with the leftover as one of its inputs.
    chosen = list(features) if features else preprocessing.available_features(df)
    if "seasonal_resid" not in chosen and df["seasonal_resid"].notna().any():
        chosen = ["seasonal_resid", *chosen]
    chosen = [f for f in chosen if f in df.columns and df[f].notna().any()]
    # Always the same column order, whatever order the features were picked
    # in: the forest draws features at random, so order changes its flags.
    canonical = list(preprocessing.CANDIDATE_FEATURES)
    chosen = sorted(dict.fromkeys(chosen),
                    key=lambda f: (canonical.index(f) if f in canonical
                                   else len(canonical), f))
    ires = iforest.score_isolation_forest(df, chosen, contamination=contamination,
                                          n_estimators=n_estimators,
                                          exclude_col="flatline_flag")
    df = ires.df
    notes += ires.notes

    counts = {
        "constant": int(df["flatline_flag"].sum()),
        "seasonal": int(df["seasonal_flag"].sum()),
        "seasonal_scored": int(df["seasonal_z"].notna().sum()),
        "zscore": int(df["baseline_flag"].sum()),
        "zscore_scored": int(df["z_score"].notna().sum()),
        "iforest": int(df["if_flag"].sum()),
        "iforest_scored": int(df["if_scored"].sum()),
        "skipped_iforest": list(ires.skipped_streams),
    }
    return PipelineResult(df=df, prep_log=prep.log, features=chosen,
                          seasonal_fits=sres.fits, notes=notes, counts=counts)

"""Isolation Forest anomaly scoring (proposal §6.3–6.4).

Each sensor stream is modeled independently: streams measure different
quantities with different normal behavior, and the proposal requires keeping
measurement streams separate (§5.4). Features are standardized per stream
before fitting.

Scores and thresholds
---------------------
``if_score`` is ``-score_samples`` from scikit-learn, so **higher means more
anomalous**. ``if_flag`` marks the top ``contamination`` share of each
stream's scored observations. ``contamination`` is a configurable assumption
about how much of the data to flag — the true anomaly prevalence is unknown,
and the default must not be read as a fault rate (§6.4). Rows with undefined
features (early-window history gaps) are not scored; they are counted, never
imputed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DEFAULT_CONTAMINATION = 0.01
DEFAULT_N_ESTIMATORS = 200
DEFAULT_RANDOM_STATE = 42

#: Streams with fewer scored observations than this are skipped: an
#: ensemble fit on a handful of points is noise, not analysis.
MIN_SAMPLES_PER_STREAM = 64

#: A requested feature is used for a stream only when it is defined on at
#: least this share of the stream's rows. This keeps streams scoreable when
#: a context feature does not apply to them at all or most of the time
#: (e.g., ``setpoint_deviation`` on an outdoor-air sensor with no setpoint)
#: without silently imputing values.
FEATURE_AVAILABILITY_MIN = 0.5


@dataclass
class IForestResult:
    df: pd.DataFrame
    contamination: float
    n_estimators: int
    feature_cols: list[str]
    n_scored: int
    n_flagged: int
    skipped_streams: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def score_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    random_state: int = DEFAULT_RANDOM_STATE,
    min_samples: int = MIN_SAMPLES_PER_STREAM,
    exclude_col: str | None = None,
) -> IForestResult:
    """Fit one Isolation Forest per sensor stream and score it.

    Adds ``if_score`` (higher = more unusual), ``if_flag`` (bool), and
    ``if_scored`` (bool: row had complete features and its stream was
    large enough to model).

    Rows where ``exclude_col`` is True are scored but not used to train the
    model (for example readings from a possibly stuck sensor, which would
    otherwise teach the model that a frozen value is normal).
    """
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    if not feature_cols:
        raise ValueError("feature_cols must not be empty")
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"features not in frame: {missing}")

    out = df.copy()
    out["if_score"] = np.nan
    out["if_flag"] = False
    out["if_scored"] = False

    result = IForestResult(
        df=out,
        contamination=contamination,
        n_estimators=n_estimators,
        feature_cols=list(feature_cols),
        n_scored=0,
        n_flagged=0,
    )

    reduced_streams: list[str] = []
    for sensor_id, group in out.groupby("sensor_id", sort=False):
        # Per-stream feature selection: keep requested features defined on
        # at least FEATURE_AVAILABILITY_MIN of this stream's rows.
        availability = group[feature_cols].notna().mean()
        used = [c for c in feature_cols
                if availability[c] >= FEATURE_AVAILABILITY_MIN]
        if len(used) < len(feature_cols):
            dropped = sorted(set(feature_cols) - set(used))
            reduced_streams.append(f"{sensor_id} (without {', '.join(dropped)})")
        if not used:
            result.skipped_streams.append(str(sensor_id))
            continue

        features = group[used]
        complete = features.notna().all(axis=1)
        idx = group.index[complete]
        if len(idx) < min_samples:
            result.skipped_streams.append(str(sensor_id))
            continue

        X = features.loc[idx].to_numpy(dtype=float)
        train = np.ones(len(idx), dtype=bool)
        if exclude_col is not None and exclude_col in group.columns:
            train = ~group.loc[idx, exclude_col].fillna(False).to_numpy(dtype=bool)
            if train.sum() < min_samples:
                train[:] = True
        # Constant columns scale to 0 and carry no signal; that is fine.
        scaler = StandardScaler().fit(X[train])
        X = scaler.transform(X)
        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        model.fit(X[train])
        score = -model.score_samples(X)  # higher = more anomalous
        flag = model.predict(X) == -1

        out.loc[idx, "if_score"] = score
        out.loc[idx, "if_flag"] = flag
        out.loc[idx, "if_scored"] = True

    result.df = out
    result.n_scored = int(out["if_scored"].sum())
    result.n_flagged = int(out["if_flag"].sum())
    if reduced_streams:
        result.notes.append(
            f"{len(reduced_streams)} stream(s) scored on a reduced feature "
            "set because a feature was mostly undefined there: "
            + "; ".join(reduced_streams[:6])
            + ("…" if len(reduced_streams) > 6 else "")
        )
    if result.skipped_streams:
        result.notes.append(
            f"{len(result.skipped_streams)} stream(s) skipped with fewer than "
            f"{min_samples} complete-feature observations: "
            + ", ".join(result.skipped_streams[:8])
            + ("…" if len(result.skipped_streams) > 8 else "")
        )
    n_unscored = len(out) - result.n_scored
    if n_unscored:
        result.notes.append(
            f"{n_unscored:,} observation(s) not scored (incomplete rolling "
            "features at stream start, missing context, or skipped streams)."
        )
    return result


def flags_at_contamination(scores: pd.Series, contamination: float) -> pd.Series:
    """Re-threshold existing scores at a different contamination level.

    Isolation Forest scores do not depend on ``contamination`` — only the
    cut-off does — so sensitivity analysis can re-threshold the same scores
    (per stream) instead of refitting (proposal §10.2). NaN scores are never
    flagged.
    """
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    valid = scores.dropna()
    if valid.empty:
        return pd.Series(False, index=scores.index)
    cutoff = valid.quantile(1.0 - contamination)
    return scores.ge(cutoff).fillna(False)

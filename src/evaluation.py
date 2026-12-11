"""Method comparison, episodes, sensitivity, labels, injection (proposal §10).

Nothing in this module claims that a flag is a fault. Agreement between two
unsupervised methods is corroboration, not ground truth; conventional
metrics are computed only against an explicit label column, and the caller
is responsible for stating where those labels came from (§10.3–10.4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .isolation_forest import flags_at_contamination


# --------------------------------------------------------------------------
# Method agreement
# --------------------------------------------------------------------------

def compare_flags(df: pd.DataFrame) -> dict:
    """Summarize agreement between ``baseline_flag`` and ``if_flag``.

    Comparison is restricted to observations scored by *both* methods, so
    the two are judged on the same rows.
    """
    scored = df
    if "z_score" in df.columns:
        scored = scored[scored["z_score"].notna()]
    if "if_scored" in df.columns:
        scored = scored[scored["if_scored"]]

    base = scored.get("baseline_flag", pd.Series(False, index=scored.index))
    ifor = scored.get("if_flag", pd.Series(False, index=scored.index))
    both = int((base & ifor).sum())
    base_only = int((base & ~ifor).sum())
    if_only = int((~base & ifor).sum())
    union = both + base_only + if_only
    n = len(scored)
    return {
        "n_compared": n,
        "baseline_flagged": int(base.sum()),
        "baseline_pct": float(base.mean()) if n else 0.0,
        "iforest_flagged": int(ifor.sum()),
        "iforest_pct": float(ifor.mean()) if n else 0.0,
        "both": both,
        "baseline_only": base_only,
        "iforest_only": if_only,
        "neither": n - union,
        "jaccard": (both / union) if union else None,
    }


METHOD_FLAGS = (
    ("Rolling z-score", "baseline_flag", "z_score"),
    ("Seasonal (Fourier)", "seasonal_flag", "seasonal_z"),
    ("Isolation Forest", "if_flag", "if_score"),
)


def pairwise_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Jaccard agreement for every pair of methods present.

    Each pair is judged only on rows that both methods scored.
    """
    present = [m for m in METHOD_FLAGS if m[1] in df.columns and m[2] in df.columns]
    rows = []
    for i, (name_a, flag_a, score_a) in enumerate(present):
        for name_b, flag_b, score_b in present[i + 1:]:
            scored = df[df[score_a].notna() & df[score_b].notna()]
            a = scored[flag_a].fillna(False).astype(bool)
            b = scored[flag_b].fillna(False).astype(bool)
            both = int((a & b).sum())
            union = int((a | b).sum())
            rows.append({
                "pair": f"{name_a} & {name_b}",
                "compared": len(scored),
                "both": both,
                "only_first": int((a & ~b).sum()),
                "only_second": int((~a & b).sum()),
                "jaccard": both / union if union else None,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Episodes: isolated points vs sustained periods (proposal §10.2)
# --------------------------------------------------------------------------

def flag_episodes(df: pd.DataFrame, flag_col: str) -> pd.DataFrame:
    """Group consecutive flagged observations per sensor into episodes.

    Consecutive means adjacent observations in the (time-sorted) stream.
    Returns one row per episode: sensor, start, end, observation count,
    duration, and peak score where available.
    """
    if flag_col not in df.columns:
        return pd.DataFrame(
            columns=["sensor_id", "start", "end", "n_obs", "duration", "peak"]
        )
    episodes = []
    score_col = {"baseline_flag": "z_score", "if_flag": "if_score",
                 "seasonal_flag": "seasonal_z"}.get(flag_col)
    for sensor_id, group in df.groupby("sensor_id", sort=True):
        group = group.sort_values("timestamp")
        flags = group[flag_col].to_numpy(dtype=bool)
        if not flags.any():
            continue
        # Episode id increments whenever the flag switches off and on again.
        episode_id = (~flags).cumsum()
        flagged = group[flags]
        for _, ep in flagged.groupby(episode_id[flags]):
            peak = None
            if score_col and score_col in ep.columns:
                peak = float(ep[score_col].abs().max())
            episodes.append({
                "sensor_id": sensor_id,
                "start": ep["timestamp"].min(),
                "end": ep["timestamp"].max(),
                "n_obs": len(ep),
                "duration": ep["timestamp"].max() - ep["timestamp"].min(),
                "peak": peak,
            })
    out = pd.DataFrame(episodes)
    if len(out):
        out = out.sort_values(["sensor_id", "start"]).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------
# Threshold sensitivity (proposal §6.4, §10.2)
# --------------------------------------------------------------------------

def threshold_sensitivity(
    df: pd.DataFrame,
    z_thresholds: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0),
    contaminations: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
) -> pd.DataFrame:
    """Flag counts under a small grid of threshold settings.

    Baseline flags are recomputed from the stored ``z_score``; Isolation
    Forest flags are re-thresholded per stream from the stored ``if_score``
    (scores are independent of ``contamination``, so no refit is needed).
    """
    rows = []
    if "z_score" in df.columns:
        z = df["z_score"]
        n = int(z.notna().sum())
        for t in z_thresholds:
            flagged = int((z.abs() >= t).sum())
            rows.append({
                "method": "Rolling z-score",
                "setting": f"|z| >= {t:g}",
                "parameter": float(t),
                "flagged": flagged,
                "pct": flagged / n if n else 0.0,
            })
    if "seasonal_z" in df.columns and df["seasonal_z"].notna().any():
        sz = df["seasonal_z"]
        n = int(sz.notna().sum())
        for t in z_thresholds:
            flagged = int((sz.abs() >= t).sum())
            rows.append({
                "method": "Seasonal (Fourier)",
                "setting": f"|z| >= {t:g}",
                "parameter": float(t),
                "flagged": flagged,
                "pct": flagged / n if n else 0.0,
            })
    if "if_score" in df.columns and df["if_score"].notna().any():
        scored = df[df["if_score"].notna()]
        n = len(scored)
        for c in contaminations:
            flags = scored.groupby("sensor_id", sort=False)["if_score"].transform(
                lambda s: flags_at_contamination(s, c)
            ).astype(bool)
            flagged = int(flags.sum())
            rows.append({
                "method": "Isolation Forest",
                "setting": f"contamination = {c:g}",
                "parameter": float(c),
                "flagged": flagged,
                "pct": flagged / n if n else 0.0,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Label-based metrics — only when labels exist (proposal §10.3–10.4)
# --------------------------------------------------------------------------

def label_metrics(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame | None:
    """Precision/recall/F1 per method against an explicit label column.

    Returns ``None`` when no labels are present. The meaning of the result
    depends entirely on the labels' provenance: synthetic injections test
    pipeline response to known perturbations and do **not** demonstrate
    detection of real HVAC faults (§10.3).
    """
    if label_col not in df.columns or not df[label_col].fillna(False).any():
        return None
    rows = []
    y = df[label_col].fillna(False).astype(bool)
    for method, col in (("Rolling z-score", "baseline_flag"),
                        ("Seasonal (Fourier)", "seasonal_flag"),
                        ("Isolation Forest", "if_flag")):
        if col not in df.columns:
            continue
        pred = df[col].fillna(False).astype(bool)
        tp = int((pred & y).sum())
        fp = int((pred & ~y).sum())
        fn = int((~pred & y).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({
            "method": method,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return pd.DataFrame(rows)


def recall_by_kind(
    df: pd.DataFrame,
    label_col: str = "label",
    kind_col: str = "extra_anomaly_kind",
) -> pd.DataFrame | None:
    """Share of labeled rows flagged, broken down by anomaly kind.

    Useful with the synthetic sample (spike / drift / stuck / schedule) to
    show *which kinds of perturbation* each method responds to — point
    detectors typically catch spikes and miss slow drifts (§10.2, §10.5).
    """
    if label_col not in df.columns or kind_col not in df.columns:
        return None
    labeled = df[df[label_col].fillna(False).astype(bool)].copy()
    labeled[kind_col] = labeled[kind_col].astype(str).str.strip()
    labeled = labeled[labeled[kind_col].ne("") & labeled[kind_col].ne("nan")]
    if labeled.empty:
        return None
    rows = []
    for kind, group in labeled.groupby(kind_col, sort=True):
        row = {"anomaly_kind": kind, "labeled_rows": len(group)}
        for method, col in (("constant_recall", "flatline_flag"),
                            ("baseline_recall", "baseline_flag"),
                            ("seasonal_recall", "seasonal_flag"),
                            ("iforest_recall", "if_flag")):
            if col in group.columns:
                row[method] = float(group[col].fillna(False).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Injected-anomaly pipeline test (proposal §10.3)
# --------------------------------------------------------------------------

def inject_anomalies(
    df: pd.DataFrame,
    spike_count: int = 5,
    spike_scale: float = 6.0,
    stuck_length: int = 36,
    random_state: int = 7,
) -> pd.DataFrame:
    """Return a copy with artificial anomalies and an ``injected`` column.

    Two perturbation kinds on a randomly chosen stream subset:
    point spikes of ``spike_scale`` stream standard deviations, and one
    stuck-at run of ``stuck_length`` observations. This tests pipeline
    behavior on known perturbations only (§10.3).
    """
    rng = np.random.default_rng(random_state)
    out = df.copy().reset_index(drop=True)
    out["injected"] = False
    out["injected_kind"] = pd.array([None] * len(out), dtype="string")

    for sensor_id, group in out.groupby("sensor_id", sort=False):
        if len(group) < stuck_length * 3:
            continue
        std = float(group["value"].std(ddof=0)) or 1.0
        positions = group.index.to_numpy()

        n_spikes = min(spike_count, max(1, len(group) // 500))
        spike_idx = rng.choice(positions, size=n_spikes, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_spikes)
        out.loc[spike_idx, "value"] = (
            out.loc[spike_idx, "value"] + signs * spike_scale * std
        )
        out.loc[spike_idx, "injected"] = True
        out.loc[spike_idx, "injected_kind"] = "spike"

        start = int(rng.integers(stuck_length, len(group) - stuck_length))
        stuck_idx = positions[start:start + stuck_length]
        out.loc[stuck_idx, "value"] = float(out.loc[stuck_idx[0], "value"])
        out.loc[stuck_idx, "injected"] = True
        out.loc[stuck_idx, "injected_kind"] = "stuck"

    return out

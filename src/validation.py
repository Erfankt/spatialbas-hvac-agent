"""Data-quality checks for canonical HVAC/BAS frames (proposal §5.4, §10.1).

``validate`` never mutates the data. It returns a :class:`ValidationReport`
with structured issues (error / warning / info), a dataset summary, and a
per-sensor summary table. Errors mean the dataset cannot be analyzed as-is;
warnings describe quality problems that preprocessing will handle (and log)
or that the user should be aware of when interpreting results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_loader import REQUIRED_FIELDS

#: Streams shorter than this are warned about: too little history to
#: characterize "normal" operation. Configurable, not a universal rule.
MIN_OBSERVATIONS_PER_SENSOR = 50

SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    sensor_summary: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        """True when there are no blocking errors (warnings are allowed)."""
        return not any(i.severity == "error" for i in self.issues)

    def add(self, severity: str, code: str, message: str) -> None:
        self.issues.append(ValidationIssue(severity, code, message))

    def sorted_issues(self) -> list[ValidationIssue]:
        return sorted(self.issues, key=lambda i: SEVERITY_ORDER[i.severity])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [(i.severity, i.code, i.message) for i in self.sorted_issues()],
            columns=["severity", "code", "message"],
        )


def _sampling_stats(times: pd.Series) -> tuple[float | None, float | None]:
    """Median interval (seconds) and share of intervals > 1.5x the median."""
    times = times.dropna().sort_values()
    if len(times) < 3:
        return None, None
    deltas = times.diff().dropna().dt.total_seconds()
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return None, None
    median = float(deltas.median())
    if median <= 0:
        return None, None
    irregular = float((deltas > 1.5 * median).mean())
    return median, irregular


def validate(
    df: pd.DataFrame,
    min_observations: int = MIN_OBSERVATIONS_PER_SENSOR,
) -> ValidationReport:
    """Run all data-quality checks on a canonical frame."""
    report = ValidationReport()

    missing_cols = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing_cols:
        report.add("error", "missing_columns",
                   f"Missing required column(s): {', '.join(missing_cols)}.")
        return report
    if df.empty:
        report.add("error", "empty", "The dataset contains no rows.")
        return report

    n = len(df)
    bad_ts = int(df["timestamp"].isna().sum())
    bad_val = int(df["value"].isna().sum())
    inf_val = int(np.isinf(df["value"].to_numpy(dtype=float, na_value=np.nan)).sum())

    if bad_ts == n:
        report.add("error", "all_timestamps_invalid",
                   "No timestamp could be parsed. Check the column mapping "
                   "and the timestamp format.")
    elif bad_ts:
        report.add("warning", "invalid_timestamps",
                   f"{bad_ts:,} row(s) ({bad_ts / n:.1%}) have unparseable "
                   "timestamps; preprocessing will exclude them and log it.")

    if bad_val == n:
        report.add("error", "all_values_invalid",
                   "No numeric measurement could be parsed from the value "
                   "column. Check the column mapping.")
    elif bad_val:
        report.add("warning", "missing_values",
                   f"{bad_val:,} row(s) ({bad_val / n:.1%}) have missing or "
                   "non-numeric values; they are excluded, never imputed "
                   "automatically (proposal §5.4).")
    if inf_val:
        report.add("warning", "infinite_values",
                   f"{inf_val:,} row(s) contain infinite values — often a "
                   "sensor or export fault; they are treated as missing.")
    if not report.ok:
        return report

    valid = df.dropna(subset=["timestamp", "value"])

    exact_dups = int(valid.duplicated(subset=["sensor_id", "timestamp", "value"]).sum())
    key_dups = int(valid.duplicated(subset=["sensor_id", "timestamp"]).sum())
    conflicting = key_dups - exact_dups
    if exact_dups:
        report.add("warning", "duplicate_rows",
                   f"{exact_dups:,} exact duplicate observation(s) "
                   "(same sensor, timestamp, and value) will be dropped.")
    if conflicting > 0:
        report.add("warning", "conflicting_duplicates",
                   f"{conflicting:,} timestamp collision(s) with different "
                   "values on the same sensor; only the first occurrence is "
                   "kept and this is logged.")

    if not valid.groupby("sensor_id", sort=False)["timestamp"].apply(
            lambda s: s.is_monotonic_increasing).all():
        report.add("info", "unsorted",
                   "Observations are not in chronological order; "
                   "preprocessing sorts each sensor stream by time.")

    if "unit" not in df.columns or df["unit"].isna().all():
        report.add("warning", "no_units",
                   "No unit column found. Interpret magnitudes with care and "
                   "confirm units with the data provider (proposal §5.2).")
    elif df["unit"].dropna().astype(str).str.strip().nunique() > 1:
        units = ", ".join(sorted(df["unit"].dropna().astype(str).str.strip().unique())[:8])
        report.add("warning", "mixed_units",
                   f"Multiple units present ({units}). Do not compare streams "
                   "across units without reconciling them (proposal §5.3).")

    has_location = any(
        c in df.columns and df[c].notna().any() for c in ("building", "floor", "zone")
    )
    if not has_location:
        report.add("info", "no_location",
                   "No building/floor/zone identifiers found; spatial "
                   "filtering is unavailable, sensor IDs are still preserved "
                   "(proposal §7).")

    # ---- per-sensor summary -------------------------------------------------
    rows = []
    for sensor_id, group in valid.groupby("sensor_id", sort=True):
        median_s, irregular = _sampling_stats(group["timestamp"])
        rows.append({
            "sensor_id": sensor_id,
            "observations": len(group),
            "start": group["timestamp"].min(),
            "end": group["timestamp"].max(),
            "median_interval_s": median_s,
            "irregular_share": irregular,
            "min_value": float(group["value"].min()),
            "max_value": float(group["value"].max()),
            "std": float(group["value"].std(ddof=0)),
        })
    sensor_summary = pd.DataFrame(rows)
    report.sensor_summary = sensor_summary

    short = sensor_summary[sensor_summary["observations"] < min_observations]
    if len(short):
        report.add("warning", "short_streams",
                   f"{len(short)} sensor stream(s) have fewer than "
                   f"{min_observations} observations — too little history to "
                   "characterize normal operation reliably.")

    flat = sensor_summary[sensor_summary["std"] == 0.0]
    if len(flat):
        names = ", ".join(flat["sensor_id"].head(5))
        report.add("warning", "constant_streams",
                   f"{len(flat)} stream(s) are constant over the whole period "
                   f"(e.g., {names}) — possibly stuck sensors or status "
                   "points mapped as measurements.")

    irregular = sensor_summary[
        sensor_summary["irregular_share"].fillna(0) > 0.05
    ]
    if len(irregular):
        report.add("warning", "irregular_sampling",
                   f"{len(irregular)} stream(s) have >5% of intervals longer "
                   "than 1.5x their median sampling interval — gaps or "
                   "irregular logging; rolling statistics may be less "
                   "reliable there.")

    # ---- dataset summary ----------------------------------------------------
    report.summary = {
        "records": n,
        "usable_records": len(valid),
        "sensors": int(valid["sensor_id"].nunique()),
        "start": valid["timestamp"].min(),
        "end": valid["timestamp"].max(),
        "missing_value_share": bad_val / n,
        "invalid_timestamp_share": bad_ts / n,
        "has_setpoint": "setpoint" in df.columns and df["setpoint"].notna().any(),
        "has_label": "label" in df.columns and bool(pd.Series(df.get("label")).any()),
        "has_location": has_location,
    }
    return report

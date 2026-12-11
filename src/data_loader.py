"""Load HVAC/BAS CSV files into a canonical schema.

Canonical schema
----------------
Required fields (proposal §5.2):
    timestamp   datetime64 — observation time
    sensor_id   str        — identifies one measurement stream
    value       float      — the numeric HVAC measurement

Optional fields preserved when present:
    unit, building, floor, zone, setpoint, status, label

``label`` is an optional ground-truth/injected-anomaly marker (bool). It is
only used for pipeline testing or — if genuinely verified labels are ever
supplied — for conventional metrics (proposal §10.3–10.4).

The loader never drops or imputes rows; it only parses and renames.
Unparseable timestamps become NaT and non-numeric values become NaN so that
``validation`` can report them and ``preprocessing`` can remove them with an
explicit, documented log. Each row keeps its original position in
``source_row`` (1-based data row of the file) for traceability.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

REQUIRED_FIELDS = ("timestamp", "sensor_id", "value")
OPTIONAL_FIELDS = ("unit", "building", "floor", "zone", "setpoint", "status", "label")
LOCATION_FIELDS = ("building", "floor", "zone")
CANONICAL_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS

#: Lower-cased column-name synonyms used by :func:`detect_columns`.
COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "datetime", "date_time", "ts", "date",
                  "reading_time", "observed_at", "recorded_at"),
    "sensor_id": ("sensor_id", "sensor", "point", "point_id", "point_name",
                  "tag", "tag_name", "channel", "device_id", "meter_id"),
    "value": ("value", "reading", "measurement", "measured_value", "val",
              "present_value", "temperature", "temp"),
    "unit": ("unit", "units", "uom", "engineering_units"),
    "building": ("building", "building_id", "bldg", "site", "facility"),
    "floor": ("floor", "floor_id", "level", "storey", "story"),
    "zone": ("zone", "zone_id", "room", "room_id", "space", "space_id", "area"),
    "setpoint": ("setpoint", "set_point", "sp", "target", "setpoint_value"),
    "status": ("status", "equipment_status", "state", "mode", "occupancy",
               "on_off"),
    "label": ("label", "injected_anomaly", "is_anomaly", "anomaly_label",
              "fault", "fault_label", "ground_truth"),
}

_TRUE_TOKENS = {"1", "true", "t", "yes", "y", "anomaly", "fault"}
_FALSE_TOKENS = {"0", "false", "f", "no", "n", "normal", "", "nan", "none"}

SAMPLE_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample" /
    "synthetic_hvac_sample.csv"
)
SYSTEM_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample" /
    "hvac_system_sample.csv.gz"
)


def detect_columns(columns: list[str]) -> dict[str, str | None]:
    """Suggest a mapping from canonical field -> source column name.

    Matching is case-insensitive and treats spaces/dashes as underscores
    ("Point Name" matches "point_name"). Each source column is used at most
    once. Returns ``None`` for fields with no plausible match; the mapping
    is a *suggestion* the user can override.
    """
    def norm(c: str) -> str:
        return re.sub(r"[\s\-]+", "_", str(c).strip().lower())

    normalized = {norm(c): c for c in columns}
    taken: set[str] = set()
    mapping: dict[str, str | None] = {}
    for field in CANONICAL_FIELDS:
        found = None
        for synonym in COLUMN_SYNONYMS[field]:
            source = normalized.get(synonym)
            if source is not None and source not in taken:
                found = source
                taken.add(source)
                break
        mapping[field] = found
    return mapping


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse to datetime64; unparseable entries become NaT.

    Mixed or tz-aware inputs are standardized to UTC and then made
    tz-naive, so downstream code always sees one consistent, comparable
    clock (proposal §5.4).
    """
    try:
        parsed = pd.to_datetime(series, errors="coerce")
    except (ValueError, TypeError):
        # Mixed timezone offsets raise on recent pandas; force a common
        # UTC clock instead.
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


def _parse_label(series: pd.Series) -> pd.Series:
    """Coerce a label column to boolean (NaN/unknown tokens -> False)."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0.0)
    tokens = series.astype(str).str.strip().str.lower()
    return tokens.isin(_TRUE_TOKENS)


def load_csv(
    source: str | Path | io.IOBase | bytes,
    column_map: dict[str, str | None] | None = None,
) -> pd.DataFrame:
    """Read a CSV and return a DataFrame in the canonical schema.

    Parameters
    ----------
    source:
        File path, open file object, or raw bytes (as produced by a
        Streamlit upload widget).
    column_map:
        Mapping canonical field -> source column. When omitted,
        :func:`detect_columns` is used. Required fields that cannot be
        mapped raise ``ValueError`` (the dashboard surfaces this as a
        user-facing error instead of guessing).
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    raw = pd.read_csv(source, low_memory=False)
    raw.columns = [str(c).strip() for c in raw.columns]

    mapping = dict(column_map) if column_map else detect_columns(list(raw.columns))
    missing = [f for f in REQUIRED_FIELDS if not mapping.get(f)]
    if missing:
        raise ValueError(
            "Required column(s) could not be mapped: " + ", ".join(missing)
            + ". Expected timestamp, sensor identifier, and numeric value."
        )

    df = pd.DataFrame(index=raw.index)
    for field in CANONICAL_FIELDS:
        source_col = mapping.get(field)
        if source_col and source_col in raw.columns:
            df[field] = raw[source_col]

    # Keep any unmapped source columns for context (prefixed to avoid clashes).
    used = {c for c in mapping.values() if c}
    for col in raw.columns:
        if col not in used:
            df[f"extra_{col}"] = raw[col]

    df["timestamp"] = _parse_timestamps(df["timestamp"])
    df["sensor_id"] = df["sensor_id"].astype(str).str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "setpoint" in df.columns:
        df["setpoint"] = pd.to_numeric(df["setpoint"], errors="coerce")
    if "label" in df.columns:
        df["label"] = _parse_label(df["label"])
    for field in LOCATION_FIELDS:
        if field in df.columns:
            df[field] = df[field].astype(str).str.strip()

    # 1-based data row in the source file (header is row 0) for traceability.
    df.insert(0, "source_row", df.index + 1)
    return df.reset_index(drop=True)


def load_system_sample() -> pd.DataFrame:
    """Load the bundled synthetic HVAC system simulation (sample v3)."""
    if not SYSTEM_DATA_PATH.exists():
        raise FileNotFoundError(
            f"System sample not found at {SYSTEM_DATA_PATH}. "
            "Run scripts/simulate_hvac_system.py to create it."
        )
    return load_csv(SYSTEM_DATA_PATH)


def load_sample() -> pd.DataFrame:
    """Load the bundled, clearly-labeled synthetic sample dataset."""
    if not SAMPLE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Sample dataset not found at {SAMPLE_DATA_PATH}. "
            "Run scripts/generate_sample_data.py to create it."
        )
    return load_csv(SAMPLE_DATA_PATH)

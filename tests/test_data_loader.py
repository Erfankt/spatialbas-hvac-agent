import io

import pandas as pd
import pytest

from src import data_loader


CSV = b"""Time,Point Name,Reading,Units,Bldg,Room,set_point,injected_anomaly
2026-01-05 00:00,ZAT-1,70.1,degF,A,101,70,0
2026-01-05 00:10,ZAT-1,70.4,degF,A,101,70,0
2026-01-05 00:20,ZAT-1,not-a-number,degF,A,101,70,1
bad-time,ZAT-1,70.2,degF,A,101,70,0
"""


def test_detect_columns_matches_synonyms():
    mapping = data_loader.detect_columns(
        ["Time", "Point Name", "Reading", "Units", "Bldg", "Room", "set_point"]
    )
    assert mapping["timestamp"] == "Time"
    assert mapping["sensor_id"] == "Point Name"
    assert mapping["value"] == "Reading"
    assert mapping["unit"] == "Units"
    assert mapping["building"] == "Bldg"
    assert mapping["zone"] == "Room"
    assert mapping["setpoint"] == "set_point"


def test_detect_columns_never_reuses_a_source_column():
    mapping = data_loader.detect_columns(["temp", "sensor"])
    used = [v for v in mapping.values() if v]
    assert len(used) == len(set(used))


def test_load_csv_parses_and_preserves_traceability():
    df = data_loader.load_csv(io.BytesIO(CSV))
    assert list(df["source_row"]) == [1, 2, 3, 4]
    assert df["timestamp"].isna().sum() == 1      # bad-time -> NaT, kept
    assert df["value"].isna().sum() == 1          # not-a-number -> NaN, kept
    assert df["sensor_id"].eq("ZAT-1").all()
    assert df["setpoint"].eq(70.0).all()
    assert df["label"].tolist() == [False, False, True, False]


def test_load_csv_missing_required_column_raises():
    with pytest.raises(ValueError, match="timestamp"):
        data_loader.load_csv(io.BytesIO(b"sensor,value\na,1\n"))


def test_load_csv_keeps_unmapped_columns_as_extra():
    csv = b"timestamp,sensor_id,value,fan_speed\n2026-01-01,ZAT,70,0.4\n"
    df = data_loader.load_csv(io.BytesIO(csv))
    assert "extra_fan_speed" in df.columns


def test_load_csv_explicit_mapping_overrides_detection():
    csv = b"when,which,how_much\n2026-01-01 05:00,S1,71.5\n"
    df = data_loader.load_csv(
        io.BytesIO(csv),
        column_map={"timestamp": "when", "sensor_id": "which", "value": "how_much"},
    )
    assert df.loc[0, "value"] == 71.5
    assert df.loc[0, "timestamp"] == pd.Timestamp("2026-01-01 05:00")


def test_timezone_aware_timestamps_standardized_to_naive_utc():
    csv = (b"timestamp,sensor_id,value\n"
           b"2026-01-01T06:00:00-06:00,S1,70\n"
           b"2026-01-01T07:00:00-05:00,S1,71\n")
    df = data_loader.load_csv(io.BytesIO(csv))
    assert df["timestamp"].dt.tz is None
    assert df.loc[0, "timestamp"] == pd.Timestamp("2026-01-01 12:00:00")
    assert df.loc[1, "timestamp"] == pd.Timestamp("2026-01-01 12:00:00")

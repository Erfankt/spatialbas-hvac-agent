import numpy as np
import pandas as pd

from src import validation
from tests.conftest import make_stream


def codes(report):
    return {i.code for i in report.issues}


def test_clean_stream_validates_ok(stream):
    report = validation.validate(stream)
    assert report.ok
    assert report.summary["records"] == len(stream)
    assert report.summary["sensors"] == 1
    assert report.sensor_summary is not None
    assert report.sensor_summary.loc[0, "median_interval_s"] == 600.0


def test_missing_required_column_is_an_error(stream):
    report = validation.validate(stream.drop(columns=["value"]))
    assert not report.ok
    assert "missing_columns" in codes(report)


def test_empty_frame_is_an_error(stream):
    report = validation.validate(stream.iloc[0:0])
    assert not report.ok


def test_missing_values_warn_but_do_not_block(stream):
    stream.loc[5:9, "value"] = np.nan
    report = validation.validate(stream)
    assert report.ok
    assert "missing_values" in codes(report)


def test_all_invalid_values_block(stream):
    stream["value"] = np.nan
    assert not validation.validate(stream).ok


def test_duplicates_detected(stream):
    dup = pd.concat([stream, stream.iloc[[10]]], ignore_index=True)
    conflicting = stream.iloc[[20]].assign(value=99.9)
    dup = pd.concat([dup, conflicting], ignore_index=True)
    report = validation.validate(dup)
    assert "duplicate_rows" in codes(report)
    assert "conflicting_duplicates" in codes(report)


def test_constant_stream_warned():
    flat = make_stream("STUCK-1", noise=0.0)
    flat["value"] = 55.0
    report = validation.validate(flat)
    assert "constant_streams" in codes(report)


def test_short_stream_warned():
    report = validation.validate(make_stream(n=10))
    assert "short_streams" in codes(report)


def test_irregular_sampling_warned(stream):
    irregular = stream.drop(index=range(50, 350, 3)).reset_index(drop=True)
    report = validation.validate(irregular)
    assert "irregular_sampling" in codes(report)


def test_mixed_units_warned(stream):
    stream.loc[stream.index[:50], "unit"] = "degC"
    report = validation.validate(stream)
    assert "mixed_units" in codes(report)


def test_no_location_is_only_info():
    df = make_stream().drop(columns=["building", "floor", "zone"])
    report = validation.validate(df)
    assert report.ok
    assert "no_location" in codes(report)

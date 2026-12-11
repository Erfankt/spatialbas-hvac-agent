import numpy as np
import pandas as pd

from src import preprocessing
from tests.conftest import make_stream


def test_prepare_drops_and_logs_without_imputation(stream):
    stream.loc[3, "timestamp"] = pd.NaT
    stream.loc[7, "value"] = np.nan
    stream.loc[8, "value"] = np.inf
    messy = pd.concat([stream, stream.iloc[[20]]], ignore_index=True)

    result = preprocessing.prepare(messy)
    assert result.dropped_invalid_timestamp == 1
    assert result.dropped_missing_value == 2       # NaN and inf
    assert result.dropped_exact_duplicates == 1
    assert len(result.df) == len(stream) - 3
    assert len(result.log) >= 3
    # The gap stays a gap: the timestamps around a dropped row are NOT
    # bridged by any interpolated value.
    dropped_ts = stream.loc[7, "timestamp"]
    assert dropped_ts not in set(result.df["timestamp"])


def test_prepare_resolves_conflicting_duplicates_keeping_first(stream):
    conflict = stream.iloc[[5]].assign(value=999.0)
    messy = pd.concat([stream, conflict], ignore_index=True)
    result = preprocessing.prepare(messy)
    assert result.dropped_conflicting_duplicates == 1
    kept = result.df[result.df["timestamp"] == stream.loc[5, "timestamp"]]
    assert kept["value"].iloc[0] == stream.loc[5, "value"]


def test_prepare_sorts_each_stream(two_streams):
    shuffled = two_streams.sample(frac=1.0, random_state=3).reset_index(drop=True)
    result = preprocessing.prepare(shuffled)
    for _, group in result.df.groupby("sensor_id"):
        assert group["timestamp"].is_monotonic_increasing


def test_build_features_values(two_streams):
    prep = preprocessing.prepare(two_streams).df
    feat = preprocessing.build_features(prep, window=10, min_periods=5)

    one = feat[feat["sensor_id"] == "ZAT-1"].reset_index(drop=True)
    # delta is the first difference within the stream.
    assert np.isnan(one.loc[0, "delta"])
    assert one.loc[5, "delta"] == one.loc[5, "value"] - one.loc[4, "value"]
    # rolling mean over the trailing 10 observations (incl. current).
    expected = one["value"].iloc[10:20].mean()
    assert abs(one.loc[19, "rolling_mean"] - expected) < 1e-9
    # early rows have no rolling stats (never imputed).
    assert np.isnan(one.loc[0, "rolling_mean"])
    # time encodings are bounded and weekend flag is 0/1.
    assert feat["hour_sin"].between(-1, 1).all()
    assert set(feat["is_weekend"].unique()) <= {0.0, 1.0}


def test_setpoint_deviation_only_when_setpoint_exists(two_streams):
    prep = preprocessing.prepare(two_streams).df
    feat = preprocessing.build_features(prep)
    assert "setpoint_deviation" in feat.columns   # ZAT-1 has setpoints
    sat = feat[feat["sensor_id"] == "SAT-9"]
    assert sat["setpoint_deviation"].isna().all()

    no_sp = preprocessing.prepare(two_streams.drop(columns=["setpoint"])).df
    feat2 = preprocessing.build_features(no_sp)
    assert "setpoint_deviation" not in feat2.columns
    assert "setpoint_deviation" not in preprocessing.available_features(feat2)


def test_build_features_rejects_bad_window(stream):
    import pytest
    with pytest.raises(ValueError):
        preprocessing.build_features(stream, window=1)

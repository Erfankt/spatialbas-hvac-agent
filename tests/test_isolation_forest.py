import numpy as np
import pandas as pd
import pytest

from src import isolation_forest, preprocessing
from tests.conftest import make_stream


def featured(df, window=24, min_periods=8):
    prep = preprocessing.prepare(df).df
    return preprocessing.build_features(prep, window=window, min_periods=min_periods)


def test_spike_gets_high_score_and_flag(stream):
    stream.loc[250, "value"] += 10.0
    feat = featured(stream)
    cols = preprocessing.available_features(feat)
    result = isolation_forest.score_isolation_forest(feat, cols, contamination=0.01)
    df = result.df
    spike_score = df.loc[df["source_row"] == 251, "if_score"].iloc[0]
    assert df.loc[df["source_row"] == 251, "if_flag"].iloc[0]
    assert spike_score > df["if_score"].quantile(0.99) - 1e-12


def test_stream_without_setpoint_scored_on_reduced_features(two_streams):
    feat = featured(two_streams)
    cols = preprocessing.available_features(feat)
    assert "setpoint_deviation" in cols
    result = isolation_forest.score_isolation_forest(feat, cols)
    sat = result.df[result.df["sensor_id"] == "SAT-9"]
    assert sat["if_scored"].sum() > 0          # not skipped
    assert result.skipped_streams == []
    assert any("reduced feature set" in n for n in result.notes)


def test_small_stream_skipped():
    small = make_stream("TINY-1", n=40)
    feat = featured(small)
    cols = preprocessing.available_features(feat)
    result = isolation_forest.score_isolation_forest(feat, cols, min_samples=64)
    assert "TINY-1" in result.skipped_streams
    assert result.n_scored == 0
    assert not result.df["if_flag"].any()


def test_contamination_controls_flag_share(stream):
    feat = featured(stream)
    cols = preprocessing.available_features(feat)
    result = isolation_forest.score_isolation_forest(feat, cols, contamination=0.05)
    share = result.n_flagged / result.n_scored
    assert 0.02 <= share <= 0.10   # near the requested 5%


def test_deterministic_given_random_state(stream):
    feat = featured(stream)
    cols = preprocessing.available_features(feat)
    a = isolation_forest.score_isolation_forest(feat, cols, random_state=42)
    b = isolation_forest.score_isolation_forest(feat, cols, random_state=42)
    pd.testing.assert_series_equal(a.df["if_score"], b.df["if_score"])


def test_parameter_validation(stream):
    feat = featured(stream)
    with pytest.raises(ValueError):
        isolation_forest.score_isolation_forest(feat, ["value"], contamination=0.0)
    with pytest.raises(ValueError):
        isolation_forest.score_isolation_forest(feat, [])
    with pytest.raises(ValueError):
        isolation_forest.score_isolation_forest(feat, ["no_such_feature"])


def test_flags_at_contamination_quantile():
    scores = pd.Series(np.arange(100, dtype=float))
    flags = isolation_forest.flags_at_contamination(scores, 0.05)
    assert flags.sum() == 5
    assert flags.iloc[-5:].all()
    with_nan = scores.copy()
    with_nan.iloc[:10] = np.nan
    flags = isolation_forest.flags_at_contamination(with_nan, 0.1)
    assert not flags.iloc[:10].any()           # NaN never flagged

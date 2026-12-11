import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from src import baseline, explain
from tests.conftest import make_stream


# ---- Isolation Forest formulas --------------------------------------------

def test_expected_path_length_known_values():
    assert explain.expected_path_length(1) == 0.0
    assert explain.expected_path_length(2) == 1.0
    # c(256) = 2(ln 255 + 0.5772) - 2*255/256
    assert abs(explain.expected_path_length(256) - 10.2448) < 1e-3


def test_expected_path_length_increases_with_n():
    values = [explain.expected_path_length(n) for n in (3, 10, 64, 256, 1024)]
    assert values == sorted(values)


def test_isolation_score_anchor_points():
    n = 256
    c = explain.expected_path_length(n)
    assert explain.isolation_score(c, n) == pytest.approx(0.5)   # typical point
    assert explain.isolation_score(0.0, n) == pytest.approx(1.0)  # isolated at once
    assert explain.isolation_score(2 * c, n) == pytest.approx(0.25)


def test_isolation_score_decreases_with_path_length():
    scores = [explain.isolation_score(h, 256) for h in (1, 3, 6, 10, 14)]
    assert scores == sorted(scores, reverse=True)


def test_isolation_score_rejects_bad_input():
    with pytest.raises(ValueError):
        explain.isolation_score(3.0, 1)
    with pytest.raises(ValueError):
        explain.isolation_score(-1.0, 256)


def test_sklearn_negated_score_samples_is_the_paper_score():
    """The app's if_score is -score_samples; the formula's range is (0, 1]
    and sklearn's 'auto' threshold sits at 0.5."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    X[0] = [12, 12, 12]  # obvious outlier
    model = IsolationForest(n_estimators=100, random_state=0).fit(X)
    s = -model.score_samples(X)
    assert ((s > 0) & (s <= 1)).all()
    assert s[0] == s.max()
    assert model.offset_ == -0.5


def test_score_cutoff_is_lowest_flagged_score():
    scores = pd.Series([0.40, 0.45, 0.62, 0.70, np.nan])
    flags = pd.Series([False, False, True, True, False])
    assert explain.score_cutoff(scores, flags) == pytest.approx(0.62)
    assert np.isnan(explain.score_cutoff(scores, pd.Series(False, index=scores.index)))


# ---- z-score worked example agrees with the detector -----------------------

def test_zscore_example_matches_baseline_detector():
    stream = make_stream(n=300, seed=4)
    stream.loc[200, "value"] += 6.0
    result = baseline.rolling_zscore(stream, window=48, threshold=4.0, min_periods=12)
    values = result.df["value"].reset_index(drop=True)
    for pos in (20, 100, 200, 250):
        ex = explain.zscore_example(values, pos, window=48, threshold=4.0, min_periods=12)
        row = result.df.iloc[pos]
        assert ex is not None
        assert ex.window_mean == pytest.approx(row["baseline_mean"])
        assert ex.window_std == pytest.approx(row["baseline_std"])
        assert ex.z == pytest.approx(row["z_score"])
        assert ex.flagged == bool(row["baseline_flag"])
    assert explain.zscore_example(values, 200, 48, 4.0).flagged


def test_zscore_example_none_without_history():
    values = pd.Series(np.arange(30, dtype=float))
    assert explain.zscore_example(values, 5, window=48, threshold=3.0, min_periods=12) is None


def test_zscore_example_zero_spread_is_undefined_not_flagged():
    values = pd.Series([70.0] * 60 + [75.0])
    ex = explain.zscore_example(values, 60, window=48, threshold=3.0)
    assert ex is not None
    assert np.isnan(ex.z)
    assert not ex.flagged


def test_zscore_example_rejects_out_of_range_position():
    with pytest.raises(IndexError):
        explain.zscore_example(pd.Series([1.0, 2.0]), 5, window=10, threshold=3.0)


# ---- constant window --------------------------------------------------------

def test_flat_window_example_matches_detector():
    stream = make_stream(n=300, seed=5)
    stream.loc[100:200, "value"] = 61.25
    result = baseline.rolling_zscore(stream, window=48, min_periods=12)
    values = result.df["value"].reset_index(drop=True)
    for pos in (50, 150, 180, 250):
        ex = explain.flat_window_example(values, pos, window=48, min_periods=12)
        assert ex is not None
        assert ex.flagged == bool(result.df.iloc[pos]["flatline_flag"])
    assert explain.flat_window_example(values, 180, 48).value_range == 0.0
    assert explain.flat_window_example(values, 50, 48).value_range > 0.0


def test_flat_window_example_none_without_history():
    assert explain.flat_window_example(pd.Series([1.0] * 5), 3, window=48) is None


def test_feature_meanings_cover_every_candidate_feature():
    from src import preprocessing
    assert set(preprocessing.CANDIDATE_FEATURES) <= set(explain.FEATURE_MEANINGS)

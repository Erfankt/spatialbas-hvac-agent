import numpy as np
import pytest

from src import baseline
from tests.conftest import make_stream


def test_spike_is_flagged_with_large_z(stream):
    stream.loc[200, "value"] += 8.0  # ~26 sigma on noise=0.3
    result = baseline.rolling_zscore(stream, window=48, threshold=3.0)
    row = result.df.loc[200]
    assert row["baseline_flag"]
    assert abs(row["z_score"]) > 10
    assert result.n_flagged >= 1


def test_current_point_excluded_from_its_own_window(stream):
    # If the spike leaked into its own baseline window, the z-score would
    # shrink; verify the trailing mean at the spike equals the clean mean.
    spike_value = stream.loc[200, "value"] + 8.0
    clean_mean = stream.loc[152:199, "value"].mean()  # 48 trailing obs
    stream.loc[200, "value"] = spike_value
    result = baseline.rolling_zscore(stream, window=48, threshold=3.0)
    assert abs(result.df.loc[200, "baseline_mean"] - clean_mean) < 1e-9


def test_early_rows_unscored_not_flagged(stream):
    result = baseline.rolling_zscore(stream, window=48, min_periods=12)
    head = result.df.head(12)
    assert head["z_score"].isna().all()
    assert not head["baseline_flag"].any()
    assert result.n_unscored >= 12


def test_flatline_flagged_and_not_z_scored():
    stream = make_stream(n=300, noise=0.3, seed=5)
    stream.loc[100:200, "value"] = 61.25  # stuck run
    result = baseline.rolling_zscore(stream, window=48, min_periods=12)
    df = result.df
    stuck_tail = df.loc[160:200]          # window fully inside the run
    assert stuck_tail["flatline_flag"].all()
    assert stuck_tail["z_score"].isna().all()
    assert not stuck_tail["baseline_flag"].any()
    assert result.n_zero_variance >= len(stuck_tail)
    # Normal variation is never flagged as flatline.
    assert not df.loc[:99, "flatline_flag"].any()


def test_multiple_streams_scored_independently(two_streams):
    two_streams.loc[50, "value"] += 9.0   # spike in ZAT-1 only
    result = baseline.rolling_zscore(two_streams, window=48, threshold=4.0)
    flagged = result.df[result.df["baseline_flag"]]
    assert set(flagged["sensor_id"]) == {"ZAT-1"}


def test_parameter_validation(stream):
    with pytest.raises(ValueError):
        baseline.rolling_zscore(stream, threshold=0.0)
    with pytest.raises(ValueError):
        baseline.rolling_zscore(stream, window=1)


def test_no_false_flags_on_clean_noise(stream):
    result = baseline.rolling_zscore(stream, window=48, threshold=4.5)
    assert result.n_flagged <= len(stream) * 0.01

import numpy as np
import pandas as pd

from src import evaluation
from tests.conftest import make_stream


def small_flagged_frame():
    ts = pd.date_range("2026-01-05", periods=10, freq="10min")
    return pd.DataFrame({
        "timestamp": ts,
        "sensor_id": "S1",
        "value": np.arange(10.0),
        "z_score": [np.nan] + [0.1] * 9,
        "baseline_flag": [False, False, True, True, False, False, True, False, False, False],
        "if_score": [np.nan] + [0.4] * 9,
        "if_flag":       [False, False, True, False, False, False, False, True, False, False],
        "if_scored": [False] + [True] * 9,
        "label":         [False, False, True, True, False, False, False, True, False, False],
    })


def test_compare_flags_counts():
    cmp = evaluation.compare_flags(small_flagged_frame())
    assert cmp["n_compared"] == 9            # first row unscored by both
    assert cmp["baseline_flagged"] == 3
    assert cmp["iforest_flagged"] == 2
    assert cmp["both"] == 1
    assert cmp["baseline_only"] == 2
    assert cmp["iforest_only"] == 1
    assert cmp["neither"] == 5
    assert abs(cmp["jaccard"] - 1 / 4) < 1e-12


def test_flag_episodes_groups_consecutive_runs():
    df = small_flagged_frame()
    episodes = evaluation.flag_episodes(df, "baseline_flag")
    assert len(episodes) == 2                # rows 2-3 and row 6
    assert episodes.loc[0, "n_obs"] == 2
    assert episodes.loc[1, "n_obs"] == 1
    assert episodes.loc[0, "duration"] == pd.Timedelta("10min")


def test_flag_episodes_split_across_sensors():
    a = small_flagged_frame()
    b = small_flagged_frame().assign(sensor_id="S2")
    episodes = evaluation.flag_episodes(pd.concat([a, b]), "baseline_flag")
    assert len(episodes) == 4
    assert set(episodes["sensor_id"]) == {"S1", "S2"}


def test_label_metrics_math():
    metrics = evaluation.label_metrics(small_flagged_frame())
    base = metrics[metrics["method"] == "Rolling z-score"].iloc[0]
    # baseline: TP rows 2,3; FP row 6; FN row 7
    assert base["true_positives"] == 2
    assert base["false_positives"] == 1
    assert base["false_negatives"] == 1
    assert abs(base["precision"] - 2 / 3) < 1e-12
    assert abs(base["recall"] - 2 / 3) < 1e-12


def test_label_metrics_none_without_labels(stream):
    stream["baseline_flag"] = False
    assert evaluation.label_metrics(stream) is None


def test_recall_by_kind():
    df = small_flagged_frame()
    df["extra_anomaly_kind"] = ""
    df.loc[df["label"], "extra_anomaly_kind"] = ["spike", "spike", "drift"]
    table = evaluation.recall_by_kind(df)
    spike = table[table["anomaly_kind"] == "spike"].iloc[0]
    assert spike["labeled_rows"] == 2
    assert abs(spike["baseline_recall"] - 1.0) < 1e-12
    drift = table[table["anomaly_kind"] == "drift"].iloc[0]
    assert abs(drift["iforest_recall"] - 1.0) < 1e-12


def test_threshold_sensitivity_monotonic():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "sensor_id": "S1",
        "z_score": rng.normal(0, 1, 2000),
        "if_score": rng.normal(0.5, 0.1, 2000),
    })
    table = evaluation.threshold_sensitivity(df)
    z = table[table["method"] == "Rolling z-score"].sort_values("parameter")
    assert z["flagged"].is_monotonic_decreasing
    iso = table[table["method"] == "Isolation Forest"].sort_values("parameter")
    assert iso["flagged"].is_monotonic_increasing


def test_inject_anomalies_labels_and_shape(stream):
    injected = evaluation.inject_anomalies(stream, random_state=3)
    assert len(injected) == len(stream)
    assert injected["injected"].any()
    kinds = set(injected.loc[injected["injected"], "injected_kind"])
    assert kinds == {"spike", "stuck"}
    # Only injected rows differ from the original values.
    same = injected.loc[~injected["injected"], "value"].to_numpy()
    orig = stream.loc[~injected["injected"].to_numpy(), "value"].to_numpy()
    assert np.allclose(same, orig)

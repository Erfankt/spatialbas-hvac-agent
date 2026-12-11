"""Tests for the HVAC system simulation (sample v3) and the system-aware triage."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import data_loader, pipeline
from src import layout as layout_mod
from src.agent import system, triage

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def raw():
    return data_loader.load_system_sample()


@pytest.fixture(scope="module")
def episodes(raw):
    res = pipeline.run(raw)
    return triage.build_episodes(res.df, topology=system.load_topology()).episodes


def test_sample_shape_and_units(raw):
    assert raw["sensor_id"].nunique() == 78
    assert raw.groupby("sensor_id").size().nunique() == 1          # every point, every 15 min
    assert {"degF", "cfm", "%", "psi", "kW", "inH2O", "%RH"} <= set(raw["unit"].unique())
    assert set(raw["extra_point_class"].unique()) == {"sensor", "command"}


def test_topology_and_layout_cover_every_point(raw):
    topo = system.load_topology()
    eqs = set(topo["equipment"])
    assert set(raw["extra_equipment"].unique()) <= eqs
    for e, info in topo["equipment"].items():
        for parent in info.get("fed_by", {}).values():
            assert parent in eqs, (e, parent)
    assert layout_mod.covers(layout_mod.load_layout(layout_mod.SYSTEM_LAYOUT_PATH), raw["sensor_id"].unique())


def test_faults_are_labeled_and_physical(raw):
    faults = json.loads((SAMPLE / "hvac_system_faults.json").read_text())["faults"]
    assert len(faults) == 8
    labeled = raw.loc[raw["label"].fillna(False).astype(bool), "extra_fault_id"].unique()
    assert set(labeled) == set(faults)
    v = raw.pivot_table(index="timestamp", columns="sensor_id", values="value")
    f1 = faults["F1"]
    hot = v.loc[f1["start"]:f1["end"], "VAV-1-02.ZoneTemp"].max()
    assert hot > v.loc[:f1["start"], "VAV-1-02.ZoneTemp"].max()   # stuck valve warms the rooms downstream
    f3 = faults["F3"]
    assert v.loc[f3["start"]:f3["end"], "BLR-2.Fire"].max() == 0


def test_commands_are_context_not_scored(raw):
    res = pipeline.run(raw)
    cmd = res.df["extra_point_class"].eq("command")
    assert cmd.any() and not res.df.loc[cmd, ["seasonal_flag", "if_flag", "flatline_flag"]].any().any()


def test_system_triage_finds_every_fault_and_links_symptoms(episodes):
    faults = json.loads((SAMPLE / "hvac_system_faults.json").read_text())["faults"]
    plant = {"BLR-2": "HW-PLANT", "CH-1": "CHW-PLANT"}
    review = episodes[episodes["priority"].notna()]
    for fid, f in faults.items():
        s, e = pd.Timestamp(f["start"]) - pd.Timedelta("1h"), pd.Timestamp(f["end"]) + pd.Timedelta("1h")
        eq = plant.get(f["equipment"], f["equipment"])
        hit = review[(review["equipment"] == eq) & (review["start"] <= e) & (review["end"] >= s)]
        assert len(hit), fid
    assert len(review) < 0.1 * len(episodes)
    linked = episodes[episodes["category"] == "symptom"]
    assert len(linked) > 50 and linked["linked_to"].isin(episodes["episode_id"]).all()


def test_simple_sample_has_no_system_rules(episodes):
    res = pipeline.run(data_loader.load_sample())
    eps = triage.build_episodes(res.df).episodes
    assert not eps["category"].isin(["equipment", "symptom", "recurring", "performance"]).any()

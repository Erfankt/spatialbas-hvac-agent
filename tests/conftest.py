"""Shared fixtures: small deterministic frames for fast unit tests."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_stream(
    sensor_id: str = "ZAT-1",
    n: int = 400,
    start: str = "2026-01-05 00:00",
    freq: str = "10min",
    base: float = 70.0,
    noise: float = 0.3,
    seed: int = 0,
    setpoint: float | None = 70.0,
    building: str = "BLDG-A",
    zone: str = "Z-1",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq=freq)
    df = pd.DataFrame({
        "timestamp": ts,
        "sensor_id": sensor_id,
        "value": base + rng.normal(0, noise, n),
        "building": building,
        "floor": "1",
        "zone": zone,
        "unit": "degF",
    })
    if setpoint is not None:
        df["setpoint"] = setpoint
    df.insert(0, "source_row", np.arange(1, n + 1))
    return df


@pytest.fixture
def stream() -> pd.DataFrame:
    return make_stream()


@pytest.fixture
def two_streams() -> pd.DataFrame:
    a = make_stream("ZAT-1", seed=1)
    b = make_stream("SAT-9", seed=2, base=55.0, setpoint=None, zone="AHU")
    df = pd.concat([a, b], ignore_index=True)
    df["source_row"] = np.arange(1, len(df) + 1)
    return df

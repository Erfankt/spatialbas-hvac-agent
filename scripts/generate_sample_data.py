"""Generate the bundled SYNTHETIC sample dataset (proposal §5.3).

This data is artificial. It exists so the application can be demonstrated
and tested without institutional data. It must never be presented as
real-world validation. Every injected anomaly is labeled
(``injected_anomaly`` / ``anomaly_kind``) and documented in data/README.md.

Version 2 ("messier routine"): the building no longer follows one perfect
weekly schedule. It has a holiday, a mid-month change of opening hours, a
weekend event in one building and a cold front, all NORMAL operation and
NOT labeled as anomalies, but marked in ``operating_note`` so false alarms
on them can be counted.

Run from the project root:

    python scripts/generate_sample_data.py

Deterministic (fixed RNG seed): re-running reproduces the same file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "synthetic_hvac_sample.csv"

SEED = 42
START = pd.Timestamp("2026-10-01 00:00")
DAYS = 28
INTERVAL_MIN = 10
UNIT = "degF"

# ---- the routine and its irregularities (all normal operation) ------------
HOURS_BEFORE = (6.0, 19.0)                   # weekday occupied hours until Oct 18
HOURS_AFTER = (7.0, 20.0)                    # new opening hours from Mon Oct 19
SCHEDULE_CHANGE = pd.Timestamp("2026-10-19")
HOLIDAY = pd.Timestamp("2026-10-12")         # Monday, both buildings closed
EVENT_DAY = pd.Timestamp("2026-10-24")       # Saturday, BLDG-B open for an event
EVENT_HOURS = (8.0, 15.0)
FRONT_START = pd.Timestamp("2026-10-15 12:00")   # cold front: about -14 F over 12 h
FRONT_END = pd.Timestamp("2026-10-18 12:00")     # ... and back over a day

ZAT_OCCUPIED_SP, ZAT_SETBACK_SP = 71.0, 65.0
SAT_OCCUPIED_SP = 55.0


def _ar1(rng: np.random.Generator, n: int, sigma: float, phi: float = 0.9) -> np.ndarray:
    noise = np.zeros(n)
    eps = rng.normal(0.0, sigma * np.sqrt(1 - phi**2), n)
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + eps[i]
    return noise


def occupied(ts: pd.DatetimeIndex, building: str) -> np.ndarray:
    """Occupied flag for one building, including every irregularity."""
    hours = ts.hour + ts.minute / 60.0
    day = ts.normalize()
    weekday = ts.dayofweek < 5
    start = np.where(day >= SCHEDULE_CHANGE, HOURS_AFTER[0], HOURS_BEFORE[0])
    end = np.where(day >= SCHEDULE_CHANGE, HOURS_AFTER[1], HOURS_BEFORE[1])
    occ = weekday & (hours >= start) & (hours < end) & (day != HOLIDAY)
    if building == "BLDG-B":
        occ |= (day == EVENT_DAY) & (hours >= EVENT_HOURS[0]) & (hours < EVENT_HOURS[1])
    return np.asarray(occ)


def cold_front(ts: pd.DatetimeIndex) -> np.ndarray:
    """0 before the front, down to -14 F over 12 h, holding, then recovering."""
    h = np.asarray((ts - FRONT_START) / pd.Timedelta(hours=1), dtype=float)
    total = (FRONT_END - FRONT_START) / pd.Timedelta(hours=1)
    drop = np.clip(h / 12.0, 0, 1)
    recover = np.clip((h - (total - 24.0)) / 24.0, 0, 1)
    return -14.0 * drop * (1 - recover) * (h >= 0)


def operating_notes(ts: pd.DatetimeIndex, building: str) -> np.ndarray:
    """Plain-language notes on rows where the routine is irregular."""
    day = ts.normalize()
    hours = ts.hour + ts.minute / 60.0
    notes = np.full(len(ts), "", dtype=object)
    notes[np.asarray(day == HOLIDAY)] = "holiday: building closed"
    first_days = np.asarray((day >= SCHEDULE_CHANGE) & (day < SCHEDULE_CHANGE + pd.Timedelta(days=2))
                            & (ts.dayofweek < 5))
    notes[first_days] = "new opening hours 07:00-20:00"
    front = np.asarray((ts >= FRONT_START) & (ts < FRONT_END))
    notes[front & (notes == "")] = "cold front"
    if building == "BLDG-B":
        ev = np.asarray((day == EVENT_DAY) & (hours >= EVENT_HOURS[0] - 1) & (hours < EVENT_HOURS[1] + 2))
        notes[ev] = "weekend event"
    return notes


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = DAYS * 24 * 60 // INTERVAL_MIN
    ts = pd.date_range(START, periods=n, freq=f"{INTERVAL_MIN}min")
    hours = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    occ = {b: occupied(ts, b) for b in ("BLDG-A", "BLDG-B")}

    # ---- Outdoor air temperature (San Antonio, October) ---------------------
    day_cycle = -np.cos(2 * np.pi * (hours - 4.0) / 24.0)   # coolest ~4am
    weather = _ar1(rng, n, sigma=3.0, phi=0.995)             # multi-day wander
    oat = 72.0 + 11.0 * day_cycle + weather + cold_front(ts) + rng.normal(0, 0.4, n)

    frames: list[pd.DataFrame] = []

    def add_stream(sensor_id, sensor_type, building, floor, zone, value, setpoint, occ_b):
        frames.append(pd.DataFrame({
            "timestamp": ts,
            "building": building,
            "floor": floor,
            "zone": zone,
            "sensor_id": sensor_id,
            "sensor_type": sensor_type,
            "unit": UNIT,
            "value": np.round(value, 2),
            "setpoint": setpoint,
            "status": np.where(occ_b, "occupied", "unoccupied"),
            "operating_note": operating_notes(ts, building if building != "CAMPUS" else "BLDG-A")
            if building != "CAMPUS" else np.where(np.asarray((ts >= FRONT_START) & (ts < FRONT_END)), "cold front", ""),
            "injected_anomaly": False,
            "anomaly_kind": "",
        }))

    add_stream("OAT-SITE-01", "outdoor_air_temp", "CAMPUS", "0", "OUTDOOR",
               oat, np.full(n, np.nan), occ["BLDG-A"])

    # ---- Zone air temperatures ----------------------------------------------
    zones = [
        ("ZAT-A1-01", "BLDG-A", "1", "A1-01", 0.6),
        ("ZAT-A1-02", "BLDG-A", "1", "A1-02", 0.5),
        ("ZAT-A2-01", "BLDG-A", "2", "A2-01", 0.8),
        ("ZAT-B1-01", "BLDG-B", "1", "B1-01", 0.7),
        ("ZAT-B1-02", "BLDG-B", "1", "B1-02", 0.55),
    ]
    for sensor_id, building, floor, zone, coupling in zones:
        o = occ[building]
        sp = np.where(o, ZAT_OCCUPIED_SP, ZAT_SETBACK_SP)
        # Each day the plant reacts a little faster or slower (people, sun).
        daily_alpha = rng.uniform(0.045, 0.08, DAYS)
        alpha = np.repeat(daily_alpha, n // DAYS)
        temp = np.zeros(n)
        temp[0] = sp[0]
        for i in range(1, n):
            pull = alpha[i] * (sp[i] - temp[i - 1])
            outdoor = 0.006 * coupling * (oat[i] - temp[i - 1])
            temp[i] = temp[i - 1] + pull + outdoor
        temp = temp + _ar1(rng, n, sigma=0.35, phi=0.8)
        add_stream(sensor_id, "zone_air_temp", building, floor, zone, temp, sp, o)

    # ---- AHU supply air temperatures ----------------------------------------
    for sensor_id, building in (("SAT-AHU-A", "BLDG-A"), ("SAT-AHU-B", "BLDG-B")):
        o = occ[building]
        sat = np.where(
            o,
            SAT_OCCUPIED_SP + rng.normal(0, 0.8, n),
            68.0 + 0.25 * (oat - 72.0) + rng.normal(0, 1.2, n),  # unit off, floats
        )
        sat = pd.Series(sat).rolling(3, min_periods=1).mean().to_numpy()
        sat_sp = np.where(o, SAT_OCCUPIED_SP, np.nan)
        add_stream(sensor_id, "supply_air_temp", building, "1", "AHU", sat, sat_sp, o)

    df = pd.concat(frames, ignore_index=True)

    # ======================= Injected, labeled anomalies ======================
    def mark(mask: pd.Series, kind: str) -> None:
        df.loc[mask, "injected_anomaly"] = True
        df.loc[mask, "anomaly_kind"] = kind

    # (1) Isolated spikes: 6 single points on various sensors (±8–12 degF).
    spike_specs = [
        ("ZAT-A1-01", "2026-10-05 14:10", +9.5),
        ("ZAT-A2-01", "2026-10-08 03:40", -8.2),
        ("SAT-AHU-A", "2026-10-13 11:20", +11.6),
        ("ZAT-B1-02", "2026-10-15 17:50", +8.8),
        ("OAT-SITE-01", "2026-10-20 06:30", -10.4),
        ("ZAT-A1-01", "2026-10-26 09:00", -9.1),
    ]
    for sensor_id, when, bump in spike_specs:
        mask = (df["sensor_id"] == sensor_id) & (df["timestamp"] == pd.Timestamp(when))
        df.loc[mask, "value"] = np.round(df.loc[mask, "value"] + bump, 2)
        mark(mask, "spike")

    # (2) Gradual drift: ZAT-A1-02 reads +0.1 degF/hour for 48 h, then recovers.
    drift_start = pd.Timestamp("2026-10-20 00:00")
    drift_end = drift_start + pd.Timedelta(hours=48)
    mask = ((df["sensor_id"] == "ZAT-A1-02")
            & (df["timestamp"] >= drift_start) & (df["timestamp"] < drift_end))
    drift_hours = (df.loc[mask, "timestamp"] - drift_start).dt.total_seconds() / 3600.0
    df.loc[mask, "value"] = np.round(df.loc[mask, "value"] + 0.1 * drift_hours, 2)
    mark(mask, "drift")

    # (3) Stuck sensor: SAT-AHU-B frozen for 24 h from 2026-10-10 09:00.
    stuck_start = pd.Timestamp("2026-10-10 09:00")
    stuck_end = stuck_start + pd.Timedelta(hours=24)
    mask = ((df["sensor_id"] == "SAT-AHU-B")
            & (df["timestamp"] >= stuck_start) & (df["timestamp"] < stuck_end))
    df.loc[mask, "value"] = np.round(df.loc[mask, "value"].iloc[0], 2)
    mark(mask, "stuck")

    # (4) Schedule anomaly: zone B1-01 never sets back the night of
    #     2026-10-22 20:00 -> 10-23 07:00 (override left on). The setpoint
    #     column still shows setback, so the measurement deviates.
    mask = ((df["sensor_id"] == "ZAT-B1-01")
            & (df["timestamp"] >= pd.Timestamp("2026-10-22 20:00"))
            & (df["timestamp"] < pd.Timestamp("2026-10-23 07:00")))
    df.loc[mask, "value"] = np.round(ZAT_OCCUPIED_SP + rng.normal(0, 0.4, int(mask.sum())), 2)
    mark(mask, "schedule")

    return df


def main() -> None:
    df = generate()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    n_anom = int(df["injected_anomaly"].sum())
    print(f"Wrote {len(df):,} rows ({df['sensor_id'].nunique()} sensors) to {OUT_PATH}")
    print(f"Injected anomalies: {n_anom:,} rows ({n_anom / len(df):.2%}) — kinds: "
          f"{df.loc[df['injected_anomaly'], 'anomaly_kind'].value_counts().to_dict()}")
    notes = df.loc[df["operating_note"] != "", "operating_note"].value_counts().to_dict()
    print(f"Irregular-but-normal rows (operating_note): {notes}")


if __name__ == "__main__":
    main()

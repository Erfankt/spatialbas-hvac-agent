"""Simulate a small commercial HVAC system, plant to zones (synthetic sample v3).

    python scripts/simulate_hvac_system.py

Writes, all deterministic (seed 7):

* data/sample/hvac_system_sample.csv.gz   readings, long format (app schema)
* data/sample/hvac_system.json            equipment, points and how they connect
* data/sample/hvac_system_layout.json     the building model drawn on sheet 03
* data/sample/hvac_system_faults.json     the answer key: every injected fault

Everything here is invented: a generic three-floor office with a hot-water
plant, a chilled-water plant, two air handlers and nine VAV boxes with
hot-water reheat. The design follows common commercial practice (a VAV
reheat system with supply-air temperature reset and an economizer, in the
spirit of ASHRAE Guideline 36). It is not a model of any real building.

The physics live in ``src/simulator.py``, shared with the live building. They are
deliberately simple ("one level up" from independent
temperature curves): every zone is a single thermal capacitance, every
controller is proportional with limits, and the plants follow the loads.
What matters is that **the parts are connected**: weather and people drive
the zones, the zones drive the VAV boxes, the boxes drive the air handlers,
and the air handlers drive the plants. A fault in one element therefore
shows up downstream, which is what real fault diagnosis has to untangle.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simulator import (STEP_MIN, Building, Faults, layout, occupied,  # noqa: E402
                           point_info, topology)

OUT = ROOT / "data" / "sample"
SEED = 7
START = pd.Timestamp("2026-02-23 00:00")     # a Monday
DAYS = 28

EVENT_DAY = 19          # Saturday Mar 14: floor-3 event, AHU-2 on 08:00-14:00 (normal)
COLD_FRONT = (8, 11)    # days 8-10 (Mar 3-5): cold front
WARM_SPELL = (16, 19)   # days 16-18: warm spell


def fault_windows() -> dict:
    """The injected faults: where, when, what. Times are relative to START."""
    d = lambda day, hour=0.0: START + pd.Timedelta(days=day, hours=hour)
    return {
        "F1": dict(kind="stuck_valve", equipment="AHU-1", start=d(16, 8), end=d(18, 20),
                   root=["AHU-1.CHWV", "AHU-1.SAT"],
                   what="AHU-1 chilled-water valve stuck at about 25 % open during the warm spell. The "
                        "controller drives the valve command to 100 % but cooling cannot follow.",
                   symptoms="Supply air too warm in the afternoon; floors 1-2 VAV boxes go to maximum "
                            "airflow and rooms run warm; supply fan speeds up; less chilled-water load."),
        "F2": dict(kind="stuck_damper", equipment="VAV-2-02", start=d(2, 6), end=d(4, 19),
                   root=["VAV-2-02.Airflow"],
                   what="VAV-2-02 damper actuator failed closed: the damper command rises to 100 % but "
                        "almost no air reaches the corner office.",
                   symptoms="Zone 2-02 temperature climbs in the afternoon (west sun)."),
        "F3": dict(kind="boiler_failure", equipment="BLR-2", start=d(9, 3), end=d(9, 12),
                   root=["BLR-2.Fire", "HW.HWST"],
                   what="Boiler 2 locked out on the coldest morning of the cold front, so the plant "
                        "runs on one boiler and the hot-water supply falls well below its setpoint.",
                   symptoms="Reheat valves at 100 %, AHU preheat valves open, rooms below heating "
                            "setpoint during morning warm-up."),
        "F4": dict(kind="sensor_drift", equipment="VAV-3-01", start=d(22, 0), end=d(26, 0),
                   root=["VAV-3-01.ZoneTemp"],
                   what="Zone 3-01 temperature sensor drifts upward by about 0.1 °F per hour, then is "
                        "recalibrated.",
                   symptoms="The controller holds the wrong reading at setpoint, so the room itself gets "
                            "colder and the box delivers more air than its neighbors."),
        "F5": dict(kind="damper_stuck_open", equipment="AHU-2", start=d(8, 0), end=d(11, 0),
                   root=["AHU-2.MAT"],
                   what="AHU-2 outdoor-air damper linkage broke during the cold front: the damper sits "
                        "wide open whatever the command says.",
                   symptoms="Mixed air close to outdoor temperature, preheat valve wide open."),
        "F6": dict(kind="schedule_override", equipment="AHU-1", start=d(12, 0), end=d(14, 0),
                   root=["AHU-1.SF"],
                   what="AHU-1 left in manual 'occupied' over the weekend (Sat-Sun Mar 7-8).",
                   symptoms="Fan, supply airflow and chilled-water plant running when the building is "
                            "empty."),
        "F7": dict(kind="spike", equipment="CH-1", start=d(5, 14.25), end=d(5, 14.25),
                   root=["CHW.CHWRT"],
                   what="One corrupted chilled-water return temperature reading.", symptoms="None."),
        "F8": dict(kind="stuck_sensor", equipment="AHU-2", start=d(23, 9), end=d(24, 9),
                   root=["AHU-2.RAT"],
                   what="AHU-2 return-air temperature reading frozen for 24 h (controller point lost "
                        "communication).", symptoms="None."),
    }


def weather(t: pd.DatetimeIndex, rng) -> tuple[np.ndarray, np.ndarray]:
    day = (t - START).days.to_numpy()
    hour = (t.hour + t.minute / 60).to_numpy()
    daily = -np.cos((hour - 4) / 24 * 2 * np.pi)            # min ~04:00, max ~16:00
    mean = 61 + 2.5 * np.sin(day / 28 * 2 * np.pi)            # late-winter wander
    amp = np.full(len(t), 12.0)
    cold = (day >= COLD_FRONT[0]) & (day < COLD_FRONT[1])
    warm = (day >= WARM_SPELL[0]) & (day < WARM_SPELL[1])
    mean = np.where(cold, 41, mean)
    amp = np.where(cold, 7, amp)
    mean = np.where(warm, 74, mean)
    oat = mean + amp * daily
    wander = np.cumsum(rng.normal(0, 0.15, len(t)))
    wander -= pd.Series(wander).rolling(96, min_periods=1, center=True).mean().to_numpy()
    oat = oat + wander + rng.normal(0, 0.25, len(t))
    rh = np.clip(70 - 1.2 * (oat - 55) + rng.normal(0, 2, len(t)), 18, 98)
    return oat, rh


def simulate():
    rng = np.random.default_rng(SEED)
    t = pd.date_range(START, periods=DAYS * 24 * 60 // STEP_MIN, freq=f"{STEP_MIN}min")
    oat, rh = weather(t, rng)
    faults = fault_windows()

    def active(fid, ts):
        f = faults[fid]
        return f["start"] <= ts <= f["end"]

    n = len(t)
    building = Building(rng)
    rec: dict[str, np.ndarray] = {}
    sp: dict[str, np.ndarray] = {}
    for i, ts in enumerate(t):
        now = Faults(
            valve_stuck={"AHU-1"} if active("F1", ts) else set(),
            damper_closed={"2-02"} if active("F2", ts) else set(),
            boiler2_out=active("F3", ts),
            drift=({"3-01": 0.10 * (ts - faults["F4"]["start"]).total_seconds() / 3600}
                   if active("F4", ts) else {}),
            oad_open={"AHU-2"} if active("F5", ts) else set(),
            override={"AHU-1"} if active("F6", ts) else set())
        event = (ts - START).days == EVENT_DAY and 8 <= ts.hour + ts.minute / 60 < 14
        for pid, (v, setpoint) in building.step(ts, oat[i], rh[i], now, event=event).items():
            if pid not in rec:
                rec[pid] = np.full(n, np.nan)
                sp[pid] = np.full(n, np.nan)
            rec[pid][i] = v
            sp[pid][i] = setpoint
    return t, rec, sp, faults


def main() -> None:
    t, rec, sp, faults = simulate()
    rng = np.random.default_rng(SEED + 1)
    frames = []
    for pid, vals in rec.items():
        info = point_info(pid)
        v = vals.copy()
        if info["point_class"] == "sensor":
            # measurement noise, autocorrelated a little, sized to the unit
            scale = {"degF": 0.12, "%RH": 0.6, "psi": 0.15, "kW": 0.6, "inH2O": 0.01, "cfm": 8.0}[info["unit"]]
            e = pd.Series(rng.normal(0, scale, len(v))).ewm(alpha=0.5).mean().to_numpy()
            e = np.where(vals == 0, 0.25 * e, e)         # stopped equipment: small residual noise
            v = v + e
            if info["unit"] in ("cfm", "kW", "psi", "inH2O", "%RH"):
                v = np.abs(v)          # a sensor on stopped equipment still reads a little noise
        frames.append(pd.DataFrame({
            "timestamp": t, "building": info["building"], "floor": info["floor"], "zone": info["zone"],
            "equipment": info["equipment"], "sensor_id": pid, "sensor_type": info["sensor_type"],
            "point_class": info["point_class"], "unit": info["unit"],
            "value": np.round(v, 3 if info["unit"] == "inH2O" else 2),
            "setpoint": np.round(sp[pid], 2)}))
    df = pd.concat(frames, ignore_index=True)

    # Faults that act on readings only (not on the physics): spike, stuck sensor.
    f7 = faults["F7"]
    m = (df["sensor_id"] == "CHW.CHWRT") & (df["timestamp"] == f7["start"])
    df.loc[m, "value"] = df.loc[m, "value"] + 9.5
    f8 = faults["F8"]
    m = (df["sensor_id"] == "AHU-2.RAT") & df["timestamp"].between(f8["start"], f8["end"])
    df.loc[m, "value"] = float(df.loc[m, "value"].iloc[0])

    # Calendar notes (normal irregular operation)
    occ_flag = df["timestamp"].map(occupied)
    df["status"] = np.where(occ_flag, "occupied", "unoccupied")
    df["operating_note"] = ""
    day = (df["timestamp"] - START).dt.days
    df.loc[(day >= COLD_FRONT[0]) & (day < COLD_FRONT[1]), "operating_note"] = "cold front"
    df.loc[(day >= WARM_SPELL[0]) & (day < WARM_SPELL[1]), "operating_note"] = "warm spell"
    hour = df["timestamp"].dt.hour
    ev = (day == EVENT_DAY) & hour.between(8, 13) & (df["floor"].isin(["3", "R"]))
    df.loc[ev, "operating_note"] = "Saturday event on floor 3"
    df.loc[ev & df["floor"].eq("3"), "status"] = "occupied"

    # Answer key columns
    df["injected_anomaly"] = False
    df["anomaly_kind"] = ""
    df["fault_id"] = ""
    for fid, f in faults.items():
        win = df["timestamp"].between(f["start"], f["end"])
        root = win & df["sensor_id"].isin(f["root"])
        if f["kind"] in ("stuck_valve",):
            root &= ~((df["sensor_id"] == "AHU-1.CHWV") & (df["value"] < 99.5))
            root &= ~((df["sensor_id"] == "AHU-1.SAT") & (df["value"] <= df["setpoint"] + 1.5))
        if f["kind"] == "stuck_damper":
            root &= df["value"] < 200
        if f["kind"] == "boiler_failure":
            root &= ~((df["sensor_id"] == "HW.HWST") & (df["value"] > df["setpoint"] - 6))
        if f["kind"] == "schedule_override":
            unocc = df["timestamp"].map(lambda x: not occupied(x))
            root &= unocc & (df["value"] > 0)
        df.loc[root, ["injected_anomaly", "anomaly_kind", "fault_id"]] = [True, f["kind"], fid]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "hvac_system_sample.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)
    (OUT / "hvac_system.json").write_text(json.dumps(topology(), indent=1), encoding="utf-8")
    (OUT / "hvac_system_layout.json").write_text(json.dumps(layout(), indent=1), encoding="utf-8")
    key = {fid: {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in f.items()}
           for fid, f in faults.items()}
    (OUT / "hvac_system_faults.json").write_text(json.dumps(
        {"_comment": "Answer key for the synthetic sample v3. Never shown to the agent.", "faults": key},
        indent=1), encoding="utf-8")
    print(f"{len(df):,} rows, {df['sensor_id'].nunique()} points, {t[0]} to {t[-1]}, "
          f"{int(df['injected_anomaly'].sum())} labeled readings -> {path}")


if __name__ == "__main__":
    main()

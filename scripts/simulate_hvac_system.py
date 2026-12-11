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

The physics are deliberately simple ("one level up" from independent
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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"
SEED = 7
START = pd.Timestamp("2026-02-23 00:00")     # a Monday
DAYS = 28
STEP_MIN = 15
DT_H = STEP_MIN / 60
BUILDING = "BLDG-1"

# ---------------------------------------------------------------------------
# The building
# ---------------------------------------------------------------------------
ZONES = {
    # zone: (floor, name, facing, air handler, design max cfm)
    "1-01": ("1", "Lobby", "south", "AHU-1", 1400),
    "1-02": ("1", "Open office west", "west", "AHU-1", 1600),
    "1-03": ("1", "Training room", "east", "AHU-1", 1200),
    "2-01": ("2", "Open office south", "south", "AHU-1", 1600),
    "2-02": ("2", "Corner office west", "west", "AHU-1", 700),
    "2-03": ("2", "Conference room", "east", "AHU-1", 1000),
    "3-01": ("3", "Open office north", "north", "AHU-2", 1500),
    "3-02": ("3", "Open office south", "south", "AHU-2", 1500),
    "3-03": ("3", "Server and print room", "core", "AHU-2", 900),
}
AHUS = {"AHU-1": ("Air handler 1, floors 1-2", 10000), "AHU-2": ("Air handler 2, floor 3", 4800)}

OCC_START, OCC_END, WARMUP = 6.0, 19.0, 5.0     # weekdays
COOL_OCC, COOL_UNOCC, HEAT_OCC, HEAT_UNOCC = 74.0, 80.0, 70.0, 62.0
MIN_FLOW_FRAC = 0.30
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


def occupied(ts: pd.Timestamp) -> bool:
    h = ts.hour + ts.minute / 60
    return ts.dayofweek < 5 and OCC_START <= h < OCC_END


def solar(facing: str, h: float, oat: float) -> float:
    """Solar gain in Btu/h per 1000 cfm of design flow (rough, clear-ish late winter)."""
    if h < 7 or h > 18.5:
        return 0.0
    peak = {"east": 9.0, "south": 13.0, "west": 15.0, "north": 4.0, "core": 0.0}[facing]
    center = {"east": 9.5, "south": 12.5, "west": 15.5, "north": 12.5, "core": 12.0}[facing]
    return 1000 * peak * max(0.0, np.cos((h - center) / 7 * np.pi / 2)) ** 2


def simulate():
    rng = np.random.default_rng(SEED)
    t = pd.date_range(START, periods=DAYS * 24 * 60 // STEP_MIN, freq=f"{STEP_MIN}min")
    oat, rh = weather(t, rng)
    faults = fault_windows()

    def active(fid, ts):
        f = faults[fid]
        return f["start"] <= ts <= f["end"]

    n = len(t)
    zt = {z: 68.0 + rng.normal(0, 0.5) for z in ZONES}          # true room temperatures
    integ = {z: 0.0 for z in ZONES}
    rows = {k: np.full(n, np.nan) for k in []}
    rec: dict[str, np.ndarray] = {}
    sp: dict[str, np.ndarray] = {}

    def put(pid, i, v, setpoint=None):
        if pid not in rec:
            rec[pid] = np.full(n, np.nan)
            sp[pid] = np.full(n, np.nan)
        rec[pid][i] = v
        if setpoint is not None:
            sp[pid][i] = setpoint

    filt = {"AHU-1": 0.70, "AHU-2": 0.62}
    hwst_true_prev, cap_drift = 150.0, {z: 0.0 for z in ZONES}
    for i, ts in enumerate(t):
        h = ts.hour + ts.minute / 60
        occ = occupied(ts)
        wkday = ts.dayofweek < 5
        warmup = wkday and WARMUP <= h < OCC_START and oat[i] < 55
        event = (ts - START).days == EVENT_DAY and 8 <= h < 14
        night_low = {a: min(zt[z] for z in ZONES if ZONES[z][3] == a) < HEAT_UNOCC + 0.5 for a in AHUS}
        ahu_on = {"AHU-1": occ or warmup or active("F6", ts) or night_low["AHU-1"],
                  "AHU-2": occ or warmup or event or night_low["AHU-2"]}
        hw_enabled = oat[i] < 68

        # ---- plants: setpoints and what they can deliver ------------------
        hwst_sp = float(np.interp(oat[i], [30, 70], [165, 130]))
        chwst_sp = 44.0
        # ---- air handlers, part 1: supply-air setpoint (reset) ------------
        satsp = {a: float(np.interp(oat[i], [55, 70], [60, 55])) for a in AHUS}

        # ---- zones ----------------------------------------------------------
        z_out = {}
        for z, (floor, name, facing, ahu, vmax) in ZONES.items():
            vav = f"VAV-{z}"
            zocc = occ or (event and floor == "3")
            csp = COOL_OCC if zocc else COOL_UNOCC
            hsp = HEAT_OCC if (zocc or warmup) else HEAT_UNOCC
            # sensor the controller sees (F4: drift)
            drift = 0.0
            if z == "3-01" and active("F4", ts):
                drift = 0.10 * (ts - faults["F4"]["start"]).total_seconds() / 3600
            meas = zt[z] + drift
            on = ahu_on[ahu]
            vmin = MIN_FLOW_FRAC * vmax
            if on:
                if meas > csp - 0.5:                 # cooling: modulate airflow
                    integ[z] = np.clip(integ[z] + 0.08 * (meas - csp), 0, 1)
                    frac = np.clip(0.25 * (meas - csp + 1.0) + integ[z], 0, 1)
                    flow_sp = vmin + frac * (vmax - vmin)
                    reheat = 0.0
                elif meas < hsp + 0.5:               # heating: min air + reheat
                    integ[z] = 0.0
                    flow_sp = vmin * 1.3
                    reheat = float(np.clip(35 * (hsp + 0.5 - meas), 0, 100))
                else:
                    integ[z] *= 0.9
                    flow_sp, reheat = vmin, 0.0
            else:
                integ[z], flow_sp, reheat = 0.0, 0.0, 0.0
            damper = float(np.clip(100 * flow_sp / vmax * 1.05, 0, 100)) if on else 0.0
            flow = flow_sp
            if z == "2-02" and active("F2", ts) and on:      # F2: actuator failed closed
                damper = float(np.clip(damper + 60, 0, 100)) if flow_sp > vmin else damper
                flow = 0.06 * vmax
            z_out[z] = dict(on=on, flow=flow, flow_sp=flow_sp, damper=damper, reheat=reheat,
                            meas=meas, csp=csp, hsp=hsp, zocc=zocc, vav=vav)

        # ---- air handlers, part 2: mixing, coils, fan -----------------------
        ahu_out = {}
        for a, (aname, design) in AHUS.items():
            zs = [z for z in ZONES if ZONES[z][3] == a]
            on = ahu_on[a]
            flow = sum(z_out[z]["flow"] for z in zs)
            rat = float(np.mean([zt[z] for z in zs])) + 1.2 + (0.0 if on else 0.0)
            oad_cmd = 0.0
            if on:
                oad_cmd = 20.0 if (occ or event) else 0.0
                if oat[i] < 65 and rat > satsp[a]:           # economizer (mix down to the setpoint)
                    need = (rat - satsp[a]) / max(rat - oat[i], 1.0)
                    oad_cmd = float(np.clip(100 * need, oad_cmd, 100))
            oad_pos = 100.0 if (a == "AHU-2" and active("F5", ts)) else oad_cmd
            fr = oad_pos / 100 if on else 0.0
            mat = fr * oat[i] + (1 - fr) * rat if on else rat - 1.0
            hwv = chwv = 0.0
            sat = mat
            hw_avail = hwst_true_prev
            if on:
                if mat < satsp[a] - 0.5:                       # preheat
                    need = (satsp[a] - mat) * flow * 1.08
                    cap = max(flow, 1) * 1.08 * max(0.0, (hw_avail - mat)) * 0.45
                    hwv = float(np.clip(100 * need / max(cap, 1), 0, 100))
                    sat = mat + min(need, cap) / max(flow * 1.08, 1)
                elif mat > satsp[a] + 0.5:                     # cooling
                    need = (mat - satsp[a]) * flow * 1.08
                    cap = flow * 1.08 * max(0.0, mat - chwst_sp) * 0.75
                    chwv = float(np.clip(100 * need / max(cap, 1), 0, 100))
                    delivered = min(need, cap)
                    if a == "AHU-1" and active("F1", ts):      # F1: valve stuck ~25 %
                        delivered = min(delivered, 0.25 * cap)
                        if delivered < need:
                            chwv = 100.0
                    sat = mat - delivered / max(flow * 1.08, 1)
            speed = float(np.clip(100 * (flow / design) ** 0.9, 30, 100)) if on and flow > 0 else 0.0
            static_sp = float(np.interp(speed, [30, 100], [0.9, 1.5])) if on else 0.0
            filt[a] += 0.00008 * (speed / 100)
            fdp = filt[a] * (speed / 100) ** 2 if on else 0.0
            ahu_out[a] = dict(on=on, flow=flow, rat=rat, oad=oad_cmd, mat=mat, sat=sat, satsp=satsp[a],
                              hwv=hwv, chwv=chwv, speed=speed, static_sp=static_sp, fdp=fdp,
                              cool=max(0.0, (mat - sat) * flow * 1.08),
                              heat=max(0.0, (sat - mat) * flow * 1.08))

        # ---- zone heat balance (true temperatures) --------------------------
        reheat_load = 0.0
        for z, (floor, name, facing, ahu, vmax) in ZONES.items():
            o, a = z_out[z], ahu_out[ahu]
            dat = a["sat"] if o["on"] else zt[z]
            if o["reheat"] > 0 and o["on"]:
                dat_max = min(95.0, hwst_true_prev - 15)          # coil limited by water temperature
                rh_cap = o["flow"] * 1.08 * max(0.0, dat_max - a["sat"])
                rh_q = rh_cap * o["reheat"] / 100
                dat = a["sat"] + rh_q / max(o["flow"] * 1.08, 1)
                reheat_load += rh_q
            o["dat"] = dat
            ua = vmax * 0.38                              # Btu/h-F, envelope and infiltration
            people = (vmax * 4.5 if o["zocc"] else 0.0) * (1.6 if z == "1-03" and occ else 1.0)
            equip = vmax * (4.0 if z == "3-03" else 1.0)  # print/server room runs 24/7
            q = (ua * (oat[i] - zt[z]) + people + equip + solar(facing, h, oat[i]) * vmax / 1000
                 + o["flow"] * 1.08 * (dat - zt[z]))
            cap_btu_per_f = vmax * 18.0                   # thermal mass
            zt[z] = zt[z] + q * DT_H / cap_btu_per_f + rng.normal(0, 0.03)

        # ---- plants -----------------------------------------------------------
        heat_load = reheat_load + sum(a["heat"] for a in ahu_out.values())     # Btu/h
        cool_load = sum(a["cool"] for a in ahu_out.values())
        boiler_cap = 150_000.0                                      # Btu/h each
        f1 = float(np.clip(100 * heat_load / boiler_cap, 15, 100)) if heat_load > 5_000 else 0.0
        f2 = float(np.clip(100 * (heat_load - 0.85 * boiler_cap) / boiler_cap, 15, 100)) \
            if heat_load > 0.85 * boiler_cap else 0.0
        if active("F3", ts):
            f2 = 0.0
        delivered = (f1 + f2) / 100 * boiler_cap
        shortfall = max(0.0, heat_load - delivered)
        if hw_enabled:
            hwst_target = hwst_sp - shortfall / 6000.0
            if active("F3", ts) and heat_load > 0.85 * boiler_cap:
                hwst_target = min(hwst_target, hwst_sp - 22)
        else:
            hwst_target = max(80.0, hwst_true_prev - 2.0)
        hwst_true = 0.6 * hwst_true_prev + 0.4 * hwst_target
        hwst_true_prev = hwst_true
        hw_flow = heat_load / (500 * 20)                                 # gpm at 20 F dT
        hwp = float(np.clip(100 * hw_flow / 30, 25, 100)) if hw_enabled else 0.0
        hwrt = hwst_true - (heat_load / max(500 * max(hw_flow, 8), 1) if hw_enabled else 0.3)
        hwdp = (8 + 4 * (hwp - 25) / 75) if hw_enabled else 0.0

        tons = cool_load / 12000
        chiller_on = tons > 1.0
        chwst = chwst_sp + (0.4 * max(0.0, tons - 35) / 10 if chiller_on else 0.0) if chiller_on else 52.0
        chw_flow = max(60.0, tons * 24 / 10) if chiller_on else 0.0
        chwrt = chwst + (tons * 12000 / max(500 * chw_flow, 1) if chiller_on else 0.5)
        kw = (0.75 * tons + 4) if chiller_on else 0.0
        chwp = float(np.clip(100 * chw_flow / 150, 30, 100)) if chiller_on else 0.0
        chwdp = 15.0 if chiller_on else 0.0

        # ---- record ----------------------------------------------------------
        put("OAT", i, oat[i]); put("OA-RH", i, rh[i])
        put("HW.HWST", i, hwst_true, hwst_sp if hw_enabled else np.nan); put("HW.HWRT", i, hwrt)
        put("HW.DP", i, hwdp, 12.0 if hw_enabled else np.nan); put("BLR-1.Fire", i, f1); put("BLR-2.Fire", i, f2)
        put("HWP-1.Speed", i, hwp)
        put("CHW.CHWST", i, chwst, chwst_sp if chiller_on else np.nan); put("CHW.CHWRT", i, chwrt)
        put("CHW.DP", i, chwdp, 15.0 if chiller_on else np.nan); put("CH-1.Power", i, kw)
        put("CHWP-1.Speed", i, chwp)
        for a, o in ahu_out.items():
            put(f"{a}.SAT", i, o["sat"], o["satsp"] if o["on"] else np.nan)
            put(f"{a}.MAT", i, o["mat"]); put(f"{a}.RAT", i, o["rat"])
            put(f"{a}.DuctSP", i, o["static_sp"], o["static_sp"] if o["on"] else np.nan)
            put(f"{a}.FilterDP", i, o["fdp"]); put(f"{a}.SF", i, o["speed"])
            put(f"{a}.CHWV", i, o["chwv"]); put(f"{a}.HWV", i, o["hwv"]); put(f"{a}.OAD", i, o["oad"])
            put(f"{a}.SupplyFlow", i, o["flow"])
        for z, o in z_out.items():
            v = o["vav"]
            active_sp = o["csp"] if o["meas"] > (o["csp"] + o["hsp"]) / 2 else o["hsp"]
            put(f"{v}.ZoneTemp", i, o["meas"], active_sp)
            put(f"{v}.Airflow", i, o["flow"], o["flow_sp"])
            put(f"{v}.Damper", i, o["damper"]); put(f"{v}.Reheat", i, o["reheat"])
            put(f"{v}.DAT", i, o["dat"])
    return t, rec, sp, faults


# ---------------------------------------------------------------------------
# Points: type, unit, class, equipment, location
# ---------------------------------------------------------------------------
def point_info(pid: str) -> dict:
    eq, _, pt = pid.partition(".")
    if not pt:
        eq, pt = "WEATHER", pid
    table = {
        "OAT": ("outdoor_air_temp", "degF", "sensor"), "OA-RH": ("outdoor_air_humidity", "%RH", "sensor"),
        "HWST": ("hot_water_supply_temp", "degF", "sensor"), "HWRT": ("hot_water_return_temp", "degF", "sensor"),
        "CHWST": ("chilled_water_supply_temp", "degF", "sensor"),
        "CHWRT": ("chilled_water_return_temp", "degF", "sensor"),
        "DP": ("loop_differential_pressure", "psi", "sensor"), "Fire": ("boiler_firing_rate", "%", "command"),
        "Speed": ("pump_speed", "%", "command"), "Power": ("chiller_power", "kW", "sensor"),
        "SAT": ("supply_air_temp", "degF", "sensor"), "MAT": ("mixed_air_temp", "degF", "sensor"),
        "RAT": ("return_air_temp", "degF", "sensor"), "DuctSP": ("duct_static_pressure", "inH2O", "sensor"),
        "FilterDP": ("filter_differential_pressure", "inH2O", "sensor"), "SF": ("supply_fan_speed", "%", "command"),
        "CHWV": ("cooling_valve", "%", "command"), "HWV": ("preheat_valve", "%", "command"),
        "OAD": ("outdoor_air_damper", "%", "command"), "SupplyFlow": ("supply_airflow", "cfm", "sensor"),
        "ZoneTemp": ("zone_air_temp", "degF", "sensor"), "Airflow": ("zone_airflow", "cfm", "sensor"),
        "Damper": ("vav_damper", "%", "command"), "Reheat": ("reheat_valve", "%", "command"),
        "DAT": ("discharge_air_temp", "degF", "sensor"),
    }
    stype, unit, cls = table[pt]
    if eq == "WEATHER":
        floor, zone = "0", "OUTDOOR"
        building = "SITE"
    elif eq.startswith("VAV-"):
        zone = eq[4:]
        floor, building = ZONES[zone][0], BUILDING
    elif eq in ("HW", "BLR-1", "BLR-2", "HWP-1"):
        floor, zone, building = "1", "MECH", BUILDING
    elif eq in ("CHW", "CH-1", "CHWP-1"):
        floor, zone, building = "R", "CHILLER", BUILDING
    else:
        floor, zone, building = "R", eq, BUILDING
    equipment = {"HW": "HW-PLANT", "BLR-1": "HW-PLANT", "BLR-2": "HW-PLANT", "HWP-1": "HW-PLANT",
                 "CHW": "CHW-PLANT", "CH-1": "CHW-PLANT", "CHWP-1": "CHW-PLANT"}.get(eq, eq)
    return dict(sensor_type=stype, unit=unit, point_class=cls, equipment=equipment, building=building,
                floor=floor, zone=zone)


def topology() -> dict:
    eq = {
        "WEATHER": dict(type="Weather station", name="Outdoor air", serves=[], fed_by={}),
        "HW-PLANT": dict(type="Hot-water plant", name="Two gas boilers, one variable-speed pump",
                         serves=["AHU-1", "AHU-2"] + [f"VAV-{z}" for z in ZONES], fed_by={}),
        "CHW-PLANT": dict(type="Chilled-water plant", name="Air-cooled chiller, one variable-speed pump",
                          serves=["AHU-1", "AHU-2"], fed_by={}),
    }
    for a, (name, design) in AHUS.items():
        eq[a] = dict(type="Air handling unit", name=f"{name}, {design} cfm, economizer, preheat and "
                     "cooling coils", serves=[f"VAV-{z}" for z in ZONES if ZONES[z][3] == a],
                     fed_by={"chilled_water": "CHW-PLANT", "hot_water": "HW-PLANT", "outdoor_air": "WEATHER"})
    for z, (floor, name, facing, ahu, vmax) in ZONES.items():
        eq[f"VAV-{z}"] = dict(type="VAV box with hot-water reheat", name=f"{name} (floor {floor}, {facing})",
                              serves=[f"zone {z}"], fed_by={"air": ahu, "hot_water": "HW-PLANT"},
                              design_cfm=vmax)
    return {"_comment": "FICTIONAL HVAC system for the synthetic sample v3. Generic design, not a real building.",
            "building": BUILDING, "equipment": eq}


def layout() -> dict:
    def zone_sensors(z):
        return [f"VAV-{z}.{p}" for p in ("ZoneTemp", "Airflow", "Damper", "Reheat", "DAT")]
    floors = []
    for f in ("1", "2", "3"):
        rooms, x = [], 0
        zs = [z for z in ZONES if ZONES[z][0] == f]
        width = 12 if f == "1" else 16
        for z in zs:
            rooms.append({"zone": z, "name": ZONES[z][1], "rect": [x, 0, width, 18],
                          "sensors": zone_sensors(z)})
            x += width
        if f == "1":
            rooms.append({"zone": "MECH", "name": "Mechanical room (hot-water plant)", "rect": [x, 0, 12, 18],
                          "sensors": ["HW.HWST", "HW.HWRT", "HW.DP", "BLR-1.Fire", "BLR-2.Fire", "HWP-1.Speed"]})
        floors.append({"id": f, "rooms": rooms})
    ahu_pts = lambda a: [f"{a}.{p}" for p in ("SAT", "MAT", "RAT", "DuctSP", "FilterDP", "SF", "CHWV",
                                              "HWV", "OAD", "SupplyFlow")]
    return {"_comment": "FICTIONAL building for the synthetic sample v3; not a real BIM or IFC model.",
            "name": "Imaginary three-floor office", "floor_height": 4.0,
            "buildings": [{"id": BUILDING, "origin": [0, 0], "size": [48, 18], "floors": floors,
                           "roof": [{"zone": "AHU-1", "name": "Air handler 1", "rect": [1, 2, 17, 6],
                                     "height": 2.4, "sensors": ahu_pts("AHU-1")},
                                    {"zone": "AHU-2", "name": "Air handler 2", "rect": [20, 2, 17, 6],
                                     "height": 2.4, "sensors": ahu_pts("AHU-2")},
                                    {"zone": "CHILLER", "name": "Chiller and chilled-water pump",
                                     "rect": [38, 9, 9, 7], "height": 2.0,
                                     "sensors": ["CHW.CHWST", "CHW.CHWRT", "CHW.DP", "CH-1.Power",
                                                 "CHWP-1.Speed"]}]}],
            "site": [{"zone": "OUTDOOR", "name": "Weather station", "point": [-10, 24], "height": 6.0,
                      "sensors": ["OAT", "OA-RH"]}]}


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

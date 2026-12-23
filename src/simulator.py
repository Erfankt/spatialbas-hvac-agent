"""The invented building: what it contains and how it behaves, one step at a time.

One set of physics for two uses:

* ``scripts/simulate_hvac_system.py`` runs it for 28 days to write the bundled
  sample (sample v3), and
* ``src/live.py`` advances it reading by reading for the live building, and
* ``src/world.py`` runs it on real dates, through all four seasons
  (``Building(..., year_round=True)``, see "Year-round operation" below).

Everything here is invented: a generic three-floor office with a hot-water
plant, a chilled-water plant, two air handlers and nine VAV boxes with
hot-water reheat. It is not a model of any real building.

The physics are deliberately simple: every zone is a single thermal
capacitance, every controller is proportional with limits, and the plants
follow the loads. What matters is that **the parts are connected**: weather
and people drive the zones, the zones drive the VAV boxes, the boxes drive
the air handlers, and the air handlers drive the plants. A fault in one part
therefore shows up downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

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

# Year-round operation. Only ``Building(..., year_round=True)`` uses these; the
# bundled sample and the first live building keep the late-winter behavior.
MAX_LEAD = 4.0                    # optimal start: at most this many hours before people arrive
WARM_RATE, COOL_RATE = 0.9, 1.0   # degrees F per hour an early start can recover, roughly
HEAT_FLOW_MAX = 0.8               # share of its design airflow a box may use to warm a cold room
LATITUDE = 30.0                   # degrees north, for the length of the day


@dataclass
class Faults:
    """The problems acting on the building's physics at one moment."""

    valve_stuck: set = field(default_factory=set)     # AHUs whose cooling valve is stuck ~25 % open
    damper_closed: set = field(default_factory=set)   # zones whose VAV damper failed closed
    oad_open: set = field(default_factory=set)        # AHUs whose outdoor-air damper is stuck open
    override: set = field(default_factory=set)        # AHUs left running outside their schedule
    drift: dict = field(default_factory=dict)         # zone -> degrees F the room sensor reads high
    boiler2_out: bool = False                         # the lag boiler is locked out


NO_FAULTS = Faults()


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


def sun_gains(day_of_year: int, h: float, clear: float = 1.0) -> dict[str, float]:
    """Solar gain by facing for any day of the year, in Btu/h per 1000 cfm of design flow.

    The day is short in winter and long in summer. Low winter sun reaches far
    into the south rooms; high summer sun mostly misses them and lands on the
    east and west sides. ``clear`` is the sky: 1 for clear, about 0.3 for overcast.
    """
    decl = np.radians(23.44) * np.sin(2 * np.pi * (day_of_year - 81) / 365.25)
    length = 24 / np.pi * np.arccos(-np.tan(np.radians(LATITUDE)) * np.tan(decl))
    noon = 12.5
    if abs(h - noon) >= length / 2:
        return dict.fromkeys(("east", "south", "west", "north", "core"), 0.0)
    summer = (np.sin(decl) / np.sin(np.radians(23.44)) + 1) / 2        # 0 in midwinter, 1 in midsummer
    peak = {"east": 6.5 + 1.5 * summer, "south": 11.0 - 6.0 * summer, "west": 8.0 - 1.5 * summer,
            "north": 2.0 + 1.0 * summer, "core": 0.0}
    center = {"east": noon - 0.26 * length, "south": noon, "west": noon + 0.26 * length, "north": noon,
              "core": noon}
    return {k: float(1000 * clear * peak[k] * max(0.0, np.cos((h - center[k]) / (0.6 * length) * np.pi / 2)) ** 2)
            for k in peak}


class Building:
    """The building's physical state. ``step`` moves it forward 15 minutes.

    **Year-round operation** (``year_round=True``) adds what a building needs
    outside a mild late winter:

    * *Optimal start.* On a working day the whole building starts up to four
      hours early, as early as the coldest or warmest room needs to be at its
      setpoint when people arrive. ``started`` is True during that time.
    * *Warm-up on return air.* While a closed building is being heated, the air
      handler recirculates instead of mixing in cold outdoor air, and a box may
      move more air to a room that is far below its setpoint. The reheat valves
      also get a slow reset, so a room reaches its setpoint in cold weather.
    * *Night cooling limit.* A closed building is cooled when a room passes the
      unoccupied cooling setpoint, the mirror image of the night heating limit.
    * *Steadier switching.* Free cooling with outdoor air, the boilers and the
      chiller switch with a little slack around their limits, and a box changes
      its airflow smoothly at the edges of its dead band. Otherwise a quantity
      that hovers at a limit would switch back and forth with every reading.
    """

    def __init__(self, rng: np.random.Generator, year_round: bool = False):
        self.rng = rng
        self.year_round = year_round
        self.started = False                                  # optimal start has begun this morning
        self.night_cool = {a: False for a in AHUS}            # night cooling limit is running
        self.heat_integ = {z: 0.0 for z in ZONES}             # slow reset of each reheat valve, in %
        self.free_air = self.hw_on = self.chiller = False     # switches with a little slack (see step)
        self.zt = {z: 68.0 + rng.normal(0, 0.5) for z in ZONES}      # true room temperatures
        self.integ = {z: 0.0 for z in ZONES}
        self.filt = {"AHU-1": 0.70, "AHU-2": 0.62}
        self.hwst = 150.0

    def _year_round_modes(self, h: float, occ: bool, wkday: bool, f: Faults, event: bool,
                          event_start: bool) -> tuple[dict, dict]:
        """Which air handlers run, and which of them heat a closed building on return air."""
        meas = {z: self.zt[z] + f.drift.get(z, 0.0) for z in ZONES}     # what the controllers see
        if wkday and OCC_START - MAX_LEAD <= h < OCC_START:
            if not self.started:
                cold, hot = HEAT_OCC - min(meas.values()), max(meas.values()) - COOL_OCC
                lead = min(MAX_LEAD, max(cold / WARM_RATE, hot / COOL_RATE)) if max(cold, hot) > 0.5 else 0.0
                self.started = lead > 0 and h >= OCC_START - lead
        else:
            self.started = False
        on, recirc = {}, {}
        for a in AHUS:
            mine = [meas[z] for z in ZONES if ZONES[z][3] == a]
            low = min(mine) < HEAT_UNOCC + 0.5
            if max(mine) > COOL_UNOCC + 0.5:                  # on above 80.5, off again below 78.5
                self.night_cool[a] = True
            elif max(mine) < COOL_UNOCC - 1.5:
                self.night_cool[a] = False
            used = occ or (a == "AHU-2" and event)
            early = self.started or (a == "AHU-2" and event_start)
            on[a] = used or early or a in f.override or low or self.night_cool[a]
            cold, hot = HEAT_OCC - min(mine), max(mine) - COOL_OCC
            recirc[a] = not used and (low or (early and cold > 0.3 and cold >= hot))
        return on, recirc

    def step(self, ts: pd.Timestamp, oat: float, rh: float, f: Faults = NO_FAULTS,
             event: bool = False, holiday: bool = False, *, sun: dict | None = None,
             people: dict | None = None, event_start: bool = False) -> dict[str, tuple[float, float]]:
        """One 15-minute step. Returns point id -> (value, setpoint or NaN),
        before measurement noise.

        ``event`` is an occupied event on floor 3 outside normal hours;
        ``holiday`` keeps the building closed on a weekday.

        Year-round runs also pass ``sun`` (solar gain by facing, see
        ``sun_gains``), ``people`` (zone -> share of the usual number of
        people today) and ``event_start`` (floor 3 is being prepared for an
        event that has not begun).
        """
        rng, zt, integ = self.rng, self.zt, self.integ
        out: dict[str, tuple[float, float]] = {}

        def put(pid, v, setpoint=np.nan):
            out[pid] = (v, setpoint)

        h = ts.hour + ts.minute / 60
        occ = occupied(ts) and not holiday
        wkday = ts.dayofweek < 5 and not holiday
        recirc = dict.fromkeys(AHUS, False)
        free_air = oat < 65                                   # outdoor air is cool enough to cool with
        if self.year_round:
            warmup = False
            ahu_on, recirc = self._year_round_modes(h, occ, wkday, f, event, event_start)
            self.free_air = oat < 64 or (self.free_air and oat <= 66)
            self.hw_on = oat < 67 or (self.hw_on and oat <= 69)
            free_air = self.free_air
        else:
            warmup = wkday and WARMUP <= h < OCC_START and oat < 55
            night_low = {a: min(zt[z] for z in ZONES if ZONES[z][3] == a) < HEAT_UNOCC + 0.5 for a in AHUS}
            ahu_on = {a: occ or warmup or a in f.override or night_low[a] for a in AHUS}
            ahu_on["AHU-2"] = ahu_on["AHU-2"] or event
        hw_enabled = self.hw_on if self.year_round else oat < 68

        # ---- plants: setpoints and what they can deliver ------------------
        hwst_sp = float(np.interp(oat, [30, 70], [165, 130]))
        chwst_sp = 44.0
        # ---- air handlers, part 1: supply-air setpoint (reset) ------------
        satsp = {a: float(np.interp(oat, [55, 70], [60, 55])) for a in AHUS}

        # ---- zones ----------------------------------------------------------
        z_out = {}
        for z, (floor, name, facing, ahu, vmax) in ZONES.items():
            vav = f"VAV-{z}"
            zocc = occ or (event and floor == "3")
            early = self.started or (event_start and floor == "3")     # year-round: getting ready for people
            csp = COOL_OCC if (zocc or early) else COOL_UNOCC
            hsp = HEAT_OCC if (zocc or warmup or early) else HEAT_UNOCC
            meas = zt[z] + f.drift.get(z, 0.0)          # what the controller sees (a drifting sensor lies)
            on = ahu_on[ahu]
            vmin = MIN_FLOW_FRAC * vmax
            if on:
                if meas > csp - 0.5:                 # cooling: modulate airflow
                    self.heat_integ[z] = 0.0
                    integ[z] = np.clip(integ[z] + 0.08 * (meas - csp), 0, 1)
                    if self.year_round and meas < csp:   # cool enough: let go quickly, so the room is not over-cooled
                        integ[z] *= 0.85
                    frac = np.clip(0.25 * (meas - csp + (0.5 if self.year_round else 1.0)) + integ[z], 0, 1)
                    flow_sp = vmin + frac * (vmax - vmin)
                    reheat = 0.0
                elif meas < hsp + 0.5:               # heating: min air + reheat
                    integ[z] = 0.0
                    flow_sp = vmin * 1.3
                    reheat = float(np.clip(35 * (hsp + 0.5 - meas), 0, 100))
                    if self.year_round:
                        if reheat < 100:             # slow reset; it fades out toward the top of the band
                            self.heat_integ[z] = float(np.clip(self.heat_integ[z] + 3.0 * (hsp - meas), 0, 60))
                        reheat = float(np.clip(reheat + self.heat_integ[z] * min(1.0, 2 * (hsp + 0.5 - meas)),
                                               0, 100))
                        flow_sp = vmin * (1 + 0.3 * min(1.0, 2 * (hsp + 0.5 - meas)))
                        # far below setpoint: more warm air, not only warmer air
                        flow_sp += float(np.clip((hsp - 1.0 - meas) / 2.0, 0, 1)) * (HEAT_FLOW_MAX * vmax - flow_sp)
                else:
                    integ[z] *= 0.9
                    self.heat_integ[z] *= 0.9
                    flow_sp, reheat = vmin, 0.0
                    if self.year_round:              # let go of the extra air little by little
                        integ[z] *= 0.8 / 0.9
                        flow_sp = vmin + integ[z] * (vmax - vmin)
            else:
                integ[z], flow_sp, reheat = 0.0, 0.0, 0.0
                self.heat_integ[z] = 0.0
            damper = float(np.clip(100 * flow_sp / vmax * 1.05, 0, 100)) if on else 0.0
            flow = flow_sp
            if z in f.damper_closed and on:                 # actuator failed closed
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
                if free_air and rat > satsp[a] and not recirc[a]:   # economizer (mix down to the setpoint)
                    need = (rat - satsp[a]) / max(rat - oat, 1.0)
                    oad_cmd = float(np.clip(100 * need, oad_cmd, 100))
            oad_pos = 100.0 if a in f.oad_open else oad_cmd
            fr = oad_pos / 100 if on else 0.0
            mat = fr * oat + (1 - fr) * rat if on else rat - 1.0
            hwv = chwv = 0.0
            sat = mat
            hw_avail = self.hwst
            if on:
                if mat < satsp[a] - 0.5:                       # preheat
                    need = (satsp[a] - mat) * flow * 1.08
                    cap = max(flow, 1) * 1.08 * max(0.0, (hw_avail - mat)) * 0.45
                    hwv = float(np.clip(100 * need / max(cap, 1), 0, 100))
                    sat = mat + min(need, cap) / max(flow * 1.08, 1)
                elif mat > satsp[a] + 0.5 and not recirc[a]:   # cooling
                    need = (mat - satsp[a]) * flow * 1.08
                    cap = flow * 1.08 * max(0.0, mat - chwst_sp) * 0.75
                    chwv = float(np.clip(100 * need / max(cap, 1), 0, 100))
                    delivered = min(need, cap)
                    if a in f.valve_stuck:                     # valve stuck ~25 %
                        delivered = min(delivered, 0.25 * cap)
                        if delivered < need:
                            chwv = 100.0
                    sat = mat - delivered / max(flow * 1.08, 1)
            speed = float(np.clip(100 * (flow / design) ** 0.9, 30, 100)) if on and flow > 0 else 0.0
            static_sp = float(np.interp(speed, [30, 100], [0.9, 1.5])) if on else 0.0
            self.filt[a] += 0.00008 * (speed / 100)
            fdp = self.filt[a] * (speed / 100) ** 2 if on else 0.0
            ahu_out[a] = dict(on=on, flow=flow, rat=rat, oad=oad_cmd, mat=mat, sat=sat,
                              satsp=np.nan if recirc[a] else satsp[a],   # no supply-air target on return air
                              hwv=hwv, chwv=chwv, speed=speed, static_sp=static_sp, fdp=fdp,
                              cool=max(0.0, (mat - sat) * flow * 1.08),
                              heat=max(0.0, (sat - mat) * flow * 1.08))

        # ---- zone heat balance (true temperatures) --------------------------
        reheat_load = 0.0
        for z, (floor, name, facing, ahu, vmax) in ZONES.items():
            o, a = z_out[z], ahu_out[ahu]
            dat = a["sat"] if o["on"] else zt[z]
            if o["reheat"] > 0 and o["on"]:
                dat_max = min(95.0, self.hwst - 15)          # coil limited by water temperature
                rh_cap = o["flow"] * 1.08 * max(0.0, dat_max - a["sat"])
                rh_q = rh_cap * o["reheat"] / 100
                dat = a["sat"] + rh_q / max(o["flow"] * 1.08, 1)
                reheat_load += rh_q
            o["dat"] = dat
            ua = vmax * 0.38                              # Btu/h-F, envelope and infiltration
            if people is None:
                crowd = (vmax * 4.5 if o["zocc"] else 0.0) * (1.6 if z == "1-03" and occ else 1.0)
            else:
                crowd = vmax * 4.5 * people.get(z, 1.0) if o["zocc"] else 0.0
            equip = vmax * (4.0 if z == "3-03" else 1.0)  # print/server room runs 24/7
            gain = solar(facing, h, oat) if sun is None else sun[facing]
            q = (ua * (oat - zt[z]) + crowd + equip + gain * vmax / 1000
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
        if f.boiler2_out:
            f2 = 0.0
        delivered = (f1 + f2) / 100 * boiler_cap
        shortfall = max(0.0, heat_load - delivered)
        if hw_enabled:
            hwst_target = hwst_sp - shortfall / 6000.0
            if f.boiler2_out and heat_load > 0.85 * boiler_cap:
                hwst_target = min(hwst_target, hwst_sp - 22)
        else:
            hwst_target = max(80.0, self.hwst - 2.0)
        hwst_true = 0.6 * self.hwst + 0.4 * hwst_target
        self.hwst = hwst_true
        hw_flow = heat_load / (500 * 20)                                 # gpm at 20 F dT
        hwp = float(np.clip(100 * hw_flow / 30, 25, 100)) if hw_enabled else 0.0
        hwrt = hwst_true - (heat_load / max(500 * max(hw_flow, 8), 1) if hw_enabled else 0.3)
        hwdp = (8 + 4 * (hwp - 25) / 75) if hw_enabled else 0.0

        tons = cool_load / 12000
        chiller_on = tons > 1.0
        if self.year_round:
            chiller_on = self.chiller = tons > 1.2 or (self.chiller and tons >= 0.8)
        chwst = chwst_sp + (0.4 * max(0.0, tons - 35) / 10 if chiller_on else 0.0) if chiller_on else 52.0
        chw_flow = max(60.0, tons * 24 / 10) if chiller_on else 0.0
        chwrt = chwst + (tons * 12000 / max(500 * chw_flow, 1) if chiller_on else 0.5)
        kw = (0.75 * tons + 4) if chiller_on else 0.0
        chwp = float(np.clip(100 * chw_flow / 150, 30, 100)) if chiller_on else 0.0
        chwdp = 15.0 if chiller_on else 0.0

        # ---- record ----------------------------------------------------------
        put("OAT", oat); put("OA-RH", rh)
        put("HW.HWST", hwst_true, hwst_sp if hw_enabled else np.nan); put("HW.HWRT", hwrt)
        put("HW.DP", hwdp, 12.0 if hw_enabled else np.nan); put("BLR-1.Fire", f1); put("BLR-2.Fire", f2)
        put("HWP-1.Speed", hwp)
        put("CHW.CHWST", chwst, chwst_sp if chiller_on else np.nan); put("CHW.CHWRT", chwrt)
        put("CHW.DP", chwdp, 15.0 if chiller_on else np.nan); put("CH-1.Power", kw)
        put("CHWP-1.Speed", chwp)
        for a, o in ahu_out.items():
            put(f"{a}.SAT", o["sat"], o["satsp"] if o["on"] else np.nan)
            put(f"{a}.MAT", o["mat"]); put(f"{a}.RAT", o["rat"])
            put(f"{a}.DuctSP", o["static_sp"], o["static_sp"] if o["on"] else np.nan)
            put(f"{a}.FilterDP", o["fdp"]); put(f"{a}.SF", o["speed"])
            put(f"{a}.CHWV", o["chwv"]); put(f"{a}.HWV", o["hwv"]); put(f"{a}.OAD", o["oad"])
            put(f"{a}.SupplyFlow", o["flow"])
        for z, o in z_out.items():
            v = o["vav"]
            active_sp = o["csp"] if o["meas"] > (o["csp"] + o["hsp"]) / 2 else o["hsp"]
            put(f"{v}.ZoneTemp", o["meas"], active_sp)
            put(f"{v}.Airflow", o["flow"], o["flow_sp"])
            put(f"{v}.Damper", o["damper"]); put(f"{v}.Reheat", o["reheat"])
            put(f"{v}.DAT", o["dat"])
        return out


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

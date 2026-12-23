"""System knowledge for triage: what each point belongs to and how equipment connects.

A real building is not a bag of sensors. Points belong to equipment (a VAV
box has a zone temperature, an airflow, a damper and a reheat valve), and
equipment is connected (the chilled-water plant feeds the air handlers'
cooling coils, the air handlers feed the VAV boxes). This module lets the
triage rules use that structure:

* ``System``         point -> equipment, equipment -> connected equipment
* ``run_changes``    when each machine started or stopped
* ``check``          equipment checks that compare a command with its result,
                     the way a technician does ("the valve is wide open, so
                     why is the supply air still warm?")

The topology file (``data/sample/hvac_system.json``) is an invented system
for the synthetic sample v3. Brick and Project Haystack describe the same
relations for real buildings.

When no topology is given (the simple temperature sample, or an uploaded
CSV), every point is its own equipment and none of the checks apply, so the
triage falls back to the building-level rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

WEATHER_NOTES = ("cold front", "warm spell")         # calendar notes about weather, not about operation
SAMPLE_TOPOLOGY_PATH = Path(__file__).resolve().parents[2] / "data" / "sample" / "hvac_system.json"


def load_topology(path: str | Path = SAMPLE_TOPOLOGY_PATH) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


@dataclass
class System:
    topology: dict | None
    point_equipment: dict[str, str] = field(default_factory=dict)
    point_type: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_data(cls, df: pd.DataFrame, topology: dict | None) -> "System":
        pts = df.drop_duplicates("sensor_id").set_index("sensor_id")
        eq = {str(s): str(s) for s in pts.index}
        if "extra_equipment" in pts.columns:
            eq.update({str(s): str(e) for s, e in pts["extra_equipment"].items() if pd.notna(e) and str(e)})
        ptype = {}
        if "extra_sensor_type" in pts.columns:
            ptype = {str(s): str(t) for s, t in pts["extra_sensor_type"].items() if pd.notna(t)}
        return cls(topology, eq, ptype)

    @property
    def has_topology(self) -> bool:
        return bool(self.topology and self.topology.get("equipment"))

    def info(self, equipment: str) -> dict:
        return (self.topology or {}).get("equipment", {}).get(equipment, {})

    def type_of(self, equipment: str) -> str:
        return self.info(equipment).get("type", "")

    def points_of(self, equipment: str) -> list[str]:
        return sorted(p for p, e in self.point_equipment.items() if e == equipment)

    def point(self, equipment: str | None, sensor_type: str) -> str | None:
        if not equipment:
            return None
        hits = [p for p in self.points_of(equipment) if self.point_type.get(p) == sensor_type]
        return hits[0] if hits else None

    def parents(self, equipment: str) -> set[str]:
        return {v for v in self.info(equipment).get("fed_by", {}).values() if v and v != "WEATHER"}

    def children(self, equipment: str) -> set[str]:
        return {e for e in (self.topology or {}).get("equipment", {}) if equipment in self.parents(e)}

    def connected(self, equipment: str) -> set[str]:
        """Equipment one step away along air or water (both directions)."""
        return self.parents(equipment) | self.children(equipment)

    def peers(self, equipment: str) -> set[str]:
        """Same type of equipment fed by the same air handler."""
        if not self.has_topology:
            return set()
        me = self.info(equipment)
        air = me.get("fed_by", {}).get("air")
        return {e for e, i in self.topology["equipment"].items()
                if e != equipment and i.get("type") == me.get("type")
                and i.get("fed_by", {}).get("air") == air}

    def run_point(self, equipment: str) -> str | None:
        """The point that shows whether this equipment is running."""
        kind = self.type_of(equipment).lower()
        if "air handling" in kind:
            return self.point(equipment, "supply_fan_speed")
        if "vav" in kind:
            return self.point(self.info(equipment).get("fed_by", {}).get("air"), "supply_fan_speed")
        if "chilled" in kind:
            return self.point(equipment, "chiller_power")
        if "hot-water" in kind:
            return self.point(equipment, "pump_speed")
        return None


def wide(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Values, setpoints and seasonal leftovers as timestamp x point tables."""
    v = df.pivot_table(index="timestamp", columns="sensor_id", values="value", aggfunc="first").sort_index()

    def piv(c):
        if c not in df.columns:
            return pd.DataFrame(index=v.index)
        return df.pivot_table(index="timestamp", columns="sensor_id", values=c, aggfunc="first").reindex(v.index)

    return v, piv("setpoint"), piv("seasonal_resid")


def run_changes(sysm: System, V: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    """Start and stop times of each piece of equipment that has a run point."""
    out = {}
    if not sysm.has_topology:
        return out
    for eq in sysm.topology["equipment"]:
        rp = sysm.run_point(eq)
        if rp and rp in V.columns:
            on = V[rp].fillna(0) > 1.0
            out[eq] = V.index[on.ne(on.shift()) & on.shift().notna()]
    return out


@dataclass
class Finding:
    code: str
    scope: str          # "local": a command did not get its result at this equipment
                        # "performance": a setpoint is not met (may be caused elsewhere)
                        # "schedule": running when it should be off
    text: str
    until: object = None   # for findings that last beyond the episode (a whole off-schedule run)


def _hours(mask: pd.Series) -> float:
    if not len(mask):
        return 0.0
    step = pd.Series(mask.index).diff().median()
    return float(mask.sum()) * (step.total_seconds() / 3600 if pd.notna(step) else 0.25)


def check(sysm: System, equipment: str, start, end, V: pd.DataFrame, S: pd.DataFrame,
          status: pd.Series | None, calendar_note: str, R: pd.DataFrame | None = None) -> list[Finding]:
    """Equipment checks over an episode (padded by an hour on each side)."""
    if not sysm.has_topology:
        return []
    w = slice(start - pd.Timedelta("1h"), end + pd.Timedelta("1h"))
    kind = sysm.type_of(equipment).lower()

    def col(sensor_type, eq=equipment):
        return sysm.point(eq, sensor_type)

    def val(p):
        return V.loc[w, p] if p and p in V.columns else pd.Series(dtype=float)

    def spv(p):
        # A setpoint that never applied in this period (the chiller was off all
        # along) has no column: no setpoint, so nothing to compare with.
        return S.loc[w, p] if p and p in S.columns else pd.Series(float("nan"), index=V.loc[w].index)

    out: list[Finding] = []

    if "vav" in kind:
        dmp, flo, fsp = val(col("vav_damper")), val(col("zone_airflow")), spv(col("zone_airflow"))
        if len(dmp) and len(flo):
            starved = (dmp >= 90) & (flo < 0.5 * fsp) & (fsp > 0)
            if _hours(starved) >= 1:
                out.append(Finding("air_not_delivered", "local",
                                   f"damper commanded {dmp[starved].median():.0f} % for {_hours(starved):.1f} h "
                                   f"but airflow only {flo[starved].median():.0f} of {fsp[starved].median():.0f} cfm "
                                   "(damper, actuator or linkage)"))
        zt, ztsp = val(col("zone_air_temp")), spv(col("zone_air_temp"))
        vmax = sysm.info(equipment).get("design_cfm")
        peers = list(sysm.peers(equipment))
        if R is not None and len(zt) and len(flo) and vmax and peers and col("zone_airflow") in R.columns:
            # Spatial check on the leftovers: this box moves far more air than it
            # usually does at this time of week, while its neighbors on the same
            # air handler are at their usual airflow and its room reads setpoint.
            my_res = R.loc[w, col("zone_airflow")] / vmax
            pr = [R.loc[w, sysm.point(pe, "zone_airflow")] / sysm.info(pe)["design_cfm"] for pe in peers
                  if sysm.point(pe, "zone_airflow") in R.columns and sysm.info(pe).get("design_cfm")]
            if pr:
                peer_res = pd.concat(pr, axis=1).median(axis=1)
                over = (my_res > 0.2) & (peer_res.abs() < 0.08) & ((zt - ztsp).abs() < 1.5) & (flo > 0.2 * vmax)
                if _hours(over) >= 5:
                    out.append(Finding("sensor_reads_high", "local",
                                       f"box delivered about {100 * my_res[over].median():.0f} % of its design airflow "
                                       f"more than usual for {_hours(over):.1f} h while its neighbors on the same air "
                                       "handler were at their usual airflow and its room reading sat at setpoint "
                                       "(zone temperature sensor may read high, so the box over-cools the room)"))
        if len(zt) and len(flo):
            full = flo >= 0.85 * vmax if vmax else flo >= flo.max() * 0.95
            hot = (zt > ztsp + 3) & full
            if _hours(hot) >= 2:
                out.append(Finding("zone_not_satisfied", "performance",
                                   f"room {zt[hot].median():.1f} °F against {ztsp[hot].median():.0f} °F for "
                                   f"{_hours(hot):.1f} h with the box at full airflow"))

    if "air handling" in kind:
        sat, satsp = val(col("supply_air_temp")), spv(col("supply_air_temp"))
        chwv, fan = val(col("cooling_valve")), val(col("supply_fan_speed"))
        on = fan > 1 if len(fan) else pd.Series(dtype=bool)
        if len(sat) and len(chwv):
            warm = (chwv >= 95) & (sat > satsp + 3) & on
            if _hours(warm) >= 1:
                chw = next((p for p in sysm.parents(equipment) if "chilled" in sysm.type_of(p).lower()), None)
                chwst = val(sysm.point(chw, "chilled_water_supply_temp"))
                chwsp = spv(sysm.point(chw, "chilled_water_supply_temp"))
                plant_ok = bool(len(chwst)) and float((chwst[warm] - chwsp[warm]).median()) < 3
                where = ("chilled water is at its setpoint, so the valve or coil is the likely cause"
                         if plant_ok else "chilled water is warmer than its setpoint, so check the plant")
                out.append(Finding("cooling_not_delivered", "local" if plant_ok else "performance",
                                   f"cooling valve at {chwv[warm].median():.0f} % for {_hours(warm):.1f} h "
                                   f"but supply air {sat[warm].median():.1f} °F against {satsp[warm].median():.0f} °F; "
                                   + where))
        mat, oad, rat = val(col("mixed_air_temp")), val(col("outdoor_air_damper")), val(col("return_air_temp"))
        oat = val(sysm.point("WEATHER", "outdoor_air_temp"))
        if len(mat) and len(oad) and len(rat) and len(oat):
            expect = oad / 100 * oat + (1 - oad / 100) * rat
            off = ((mat - expect).abs() > 6) & on & ((rat - oat).abs() > 10)
            if _hours(off) >= 2:
                frac = ((rat - mat) / (rat - oat)).clip(0, 1)[off].median()
                out.append(Finding("mixed_air_mismatch", "local",
                                   f"outdoor-air damper commanded {oad[off].median():.0f} % but the mixed air "
                                   f"({mat[off].median():.1f} °F) behaves like about {100 * frac:.0f} % outdoor air "
                                   f"for {_hours(off):.1f} h (damper or linkage)"))
        fan_all = V[col("supply_fan_speed")] if col("supply_fan_speed") in V.columns else None
        # Weather explains warm rooms, not a fan that runs in an empty building.
        planned = [n for n in calendar_note.split("; ") if n and n not in WEATHER_NOTES]
        if status is not None and fan_all is not None and not planned:
            # Look at the whole off-schedule run that touches this episode, not
            # only the episode itself: an override can run all weekend.
            st = status.reindex(fan_all.index).ffill().fillna("occupied")
            zones = [sysm.point(c, "zone_air_temp") for c in sysm.children(equipment)]
            ztab = V[[z for z in zones if z in V.columns]]
            cold = ztab.min(axis=1) < 63 if len(ztab.columns) else pd.Series(False, index=fan_all.index)
            hot = ztab.max(axis=1) > 78 if len(ztab.columns) else cold       # and the summer mirror image
            after = (fan_all > 1) & (st == "unoccupied") & ~cold & ~hot
            run_id = (after != after.shift()).cumsum()
            touching = run_id[w][after[w]].unique()
            if len(touching):
                run = after[run_id.isin(touching) & after]
                hrs = _hours(run)
                if hrs >= 3:
                    out.append(Finding("runs_outside_schedule", "schedule",
                                       f"supply fan running at about {fan_all[run.index].median():.0f} % for "
                                       f"{hrs:.1f} h ({run.index.min():%a %b %d %H:%M} to {run.index.max():%a %H:%M}) "
                                       "while the building is unoccupied, with no event in the calendar and no "
                                       "night heating or cooling call (manual override or schedule error)",
                                       until=run.index.max()))

    if "hot-water" in kind:
        hws, hwsp = val(col("hot_water_supply_temp")), spv(col("hot_water_supply_temp"))
        if len(hws):
            low = hws < hwsp - 10
            if _hours(low) >= 1:
                fires = [p for p in sysm.points_of(equipment) if sysm.point_type.get(p) == "boiler_firing_rate"]
                F = V.loc[w, [p for p in fires if p in V.columns]]
                when = low[low].index
                idle = [p.split(".")[0] for p in F.columns if float(F.loc[when, p].max()) < 1]
                busy = [p for p in F.columns if float(F.loc[when, p].median()) > 90]
                if idle and busy:
                    out.append(Finding("boiler_not_firing", "local",
                                       f"hot-water supply {hws[low].median():.0f} °F against {hwsp[low].median():.0f} °F "
                                       f"for {_hours(low):.1f} h while {', '.join(idle)} stayed off and the other "
                                       "boiler was at full fire (lag boiler failed to start)"))
                else:
                    out.append(Finding("hw_below_setpoint", "performance",
                                       f"hot-water supply {hws[low].median():.0f} °F against {hwsp[low].median():.0f} °F "
                                       f"for {_hours(low):.1f} h"))

    if "chilled" in kind:
        chs, chsp = val(col("chilled_water_supply_temp")), spv(col("chilled_water_supply_temp"))
        if len(chs):
            warm = chs > chsp + 4
            if _hours(warm) >= 1:
                out.append(Finding("chw_above_setpoint", "performance",
                                   f"chilled-water supply {chs[warm].median():.1f} °F against {chsp[warm].median():.0f} °F "
                                   f"for {_hours(warm):.1f} h"))
    return out

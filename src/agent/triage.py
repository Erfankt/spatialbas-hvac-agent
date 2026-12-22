"""Turn the pipeline's flagged readings into reviewable episodes and sort them.

The pipeline flags single readings. A facility manager does not review
readings, they review *events*: "Lab B1-01 stayed warm all night on Oct 22".
This module

1. groups flagged readings of one sensor into **episodes** (flags less than
   an hour apart belong together),
2. collects the **context** a technician would check: the occupancy status,
   the setpoint, the operations calendar, and what the *neighboring* sensors
   in the same building did at the same time (the spatial check), and
3. applies a small set of **written triage rules** that sort each episode
   into a category with a stated reason.

Everything here is deterministic and inspectable. The agent (an LLM, or the
scripted offline stand-in) calls these functions as tools, explains the
result and decides what to put in the review queue. It never sees the
`label` / `anomaly_kind` columns of the synthetic sample: those are the
answer key, used only by `evals.py` to grade the agent.

A category is a *hypothesis for review*, never a diagnosis (proposal §1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLAG_COLS = ("flatline_flag", "seasonal_flag", "baseline_flag", "if_flag")
STEP_NAMES = {"flatline_flag": "constant window", "seasonal_flag": "seasonal baseline",
              "baseline_flag": "rolling z-score", "if_flag": "Isolation Forest"}
# Columns the agent must never see (answer key of the synthetic sample).
HIDDEN_COLS = ("label", "extra_anomaly_kind", "injected_anomaly", "anomaly_kind",
               "extra_fault_id", "fault_id")

GAP = pd.Timedelta("60min")          # flags closer than this form one episode
TRANSITION = pd.Timedelta("90min")   # start-up / shut-down window
SPIKE_JUMP_F = 4.0                   # a reading this far from its neighbors in time is a spike
LONG_EPISODE = pd.Timedelta("4h")

# The categories, in the order a reviewer should look at them.
CATEGORIES = {
    "equipment": ("Possible equipment fault", 1,
                  "A command did not get its result (a valve, damper or boiler did not do what it was "
                  "told). Send a technician to that equipment; the rule says which part to check."),
    "operation": ("Possible operation problem", 1,
                  "The equipment may not be following its schedule or setpoint. Check the BAS "
                  "schedule, overrides and the zone's actual conditions."),
    "sensor_stuck": ("Possible stuck sensor", 2,
                     "Readings did not change at all. Check the sensor wiring, the controller "
                     "point and whether the value is being overridden."),
    "sensor_drift": ("Possible sensor drift", 2,
                     "One sensor moved away from its usual values while its neighbors did not. "
                     "Compare with a handheld reference reading; recalibrate if needed."),
    "sensor_spike": ("Possible sensor glitch (spike)", 3,
                     "A single reading jumped and came straight back. Usually a communication or "
                     "sensor glitch; review only if it repeats."),
    "performance": ("Setpoint not met, cause not found", 2,
                    "A temperature or pressure stayed away from its setpoint and no connected root "
                    "cause was found. Check this equipment and what feeds it."),
    "unclear": ("Unclear, needs a person", 3,
                "No rule explains this episode. Look at the trend on sheet 03."),
    "transition": ("Start-up / shut-down transition, probably normal", None,
                   "Happened while the building switched between occupied and unoccupied mode. "
                   "Usually normal; review only if it happens much earlier or later than usual."),
    "event": ("Explained by a calendar event, probably normal", None,
              "The operations calendar lists an event at this time and neighboring sensors "
              "moved too."),
    "symptom": ("Effect of a problem elsewhere, see linked episode", None,
                "Connected equipment had a likely root cause at the same time. Fix that one first; "
                "this should clear with it."),
    "recurring": ("Recurs at the same time most days, probably routine", None,
                  "The same equipment is flagged at about this time on several days: a normal routine "
                  "the baseline does not capture. Review only if it is new."),
    "shared": ("Many rooms changed together, probably weather or schedule", None,
               "Unclear flags on at least five pieces of equipment at the same time. One cause for all, "
               "such as weather the calendar does not list, is more likely than five separate faults."),
    "minor": ("Small isolated flag, probably noise", None,
              "One or two readings, small change, neighbors normal."),
}


def sensor_kind(sensor_id: str, sensor_type: str | None = None) -> str:
    text = f"{sensor_type or ''} {sensor_id}".lower()
    if "outdoor" in text or text.split()[-1].startswith("oat"):
        return "outdoor"
    if "supply" in text or "sat" in text.split()[-1][:3]:
        return "supply"
    return "zone"


def visible(df: pd.DataFrame) -> pd.DataFrame:
    """The data with the answer-key columns removed."""
    return df.drop(columns=[c for c in HIDDEN_COLS if c in df.columns])


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def calendar_from_data(df: pd.DataFrame) -> pd.DataFrame:
    """Operations calendar entries (start, end, building, note).

    The synthetic sample records irregular-but-normal operation in its
    `operating_note` column (holiday, new hours, event, cold front). In a real
    building this is the facility's event calendar or operator log. For an
    uploaded CSV without such a column, the calendar starts empty and can be
    filled in on sheet 05.
    """
    col = "extra_operating_note" if "extra_operating_note" in df.columns else (
        "operating_note" if "operating_note" in df.columns else None)
    if col is None:
        return pd.DataFrame(columns=["start", "end", "building", "note"])
    notes = df[df[col].notna() & (df[col].astype(str).str.strip() != "")]
    rows = []
    for (bldg, note), g in notes.groupby([notes.get("building", "ALL"), col]):
        g = g.sort_values("timestamp")
        breaks = g["timestamp"].diff() > pd.Timedelta("1h")
        for _, part in g.groupby(breaks.cumsum()):
            rows.append({"start": part["timestamp"].min(), "end": part["timestamp"].max(),
                         "building": str(bldg), "note": str(note)})
    # The chosen dates can hold no notes at all; keep the columns either way.
    return (pd.DataFrame(rows, columns=["start", "end", "building", "note"])
            .sort_values("start").reset_index(drop=True))


def _calendar_hits(cal: pd.DataFrame, building: str, start, end) -> list[str]:
    if cal is None or cal.empty:
        return []
    c = cal[(cal["start"] <= end) & (cal["end"] >= start)]
    c = c[(c["building"].isin([building, "ALL", "CAMPUS", "", "nan"]))]
    return sorted(c["note"].astype(str).unique())


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------
@dataclass
class TriageResult:
    episodes: pd.DataFrame
    calendar: pd.DataFrame


WEATHER_DRIVEN = {"outdoor_air_temp", "outdoor_air_humidity", "mixed_air_temp", "return_air_temp",
                  "hot_water_supply_temp", "hot_water_return_temp", "chilled_water_supply_temp",
                  "chilled_water_return_temp", "chiller_power", "supply_airflow", "loop_differential_pressure"}
SPIKE_FLOOR = {"degF": SPIKE_JUMP_F, "cfm": 150.0, "%": 15.0, "%RH": 10.0, "psi": 2.0, "kW": 3.0,
               "inH2O": 0.2}


def _point_episodes(df: pd.DataFrame, sysm, cal, changes_bldg, run_ch, flagged, bldg_of, type_col) -> list[dict]:
    rows = []
    for sid, g in df.groupby("sensor_id", sort=True):
        f = g[g["_any"]]
        if f.empty:
            continue
        sid = str(sid)
        kind = sensor_kind(sid, g[type_col].iloc[0] if type_col else None)
        building = str(bldg_of.get(sid)) if bldg_of is not None else ""
        equipment = sysm.point_equipment.get(sid, sid)
        unit = str(g["unit"].iloc[0]) if "unit" in g.columns and pd.notna(g["unit"].iloc[0]) else ""
        occ_sp = None
        if "setpoint" in g.columns and "status" in g.columns:
            o = g.loc[g["status"].astype(str) == "occupied", "setpoint"].dropna()
            occ_sp = round(float(o.median()), 1) if len(o) else None
        vals = g.set_index("timestamp")["value"]
        med = vals.rolling(9, center=True, min_periods=3).median()
        jumps = (vals - med).abs()
        mad_diff = float(vals.diff().abs().median()) if len(vals) > 3 else 0.0
        spike_thr = max(SPIKE_FLOOR.get(unit, 0.0), 8 * mad_diff) if unit != "degF" or not unit else SPIKE_JUMP_F
        if not unit:
            spike_thr = SPIKE_JUMP_F
        # Peers for the spatial check: same type fed by the same air handler, or the building
        peer_eq = sysm.peers(equipment) if sysm.has_topology else None
        for _, ep in f.groupby((f["timestamp"].diff() > GAP).cumsum()):
            start, end = ep["timestamp"].min(), ep["timestamp"].max()
            steps = [STEP_NAMES[c] for c in FLAG_COLS if c in ep.columns and ep[c].fillna(False).any()]
            pad = pd.Timedelta("20min")
            others = flagged[(flagged["timestamp"].between(start - pad, end + pad)) & (flagged["sensor_id"] != sid)]
            if peer_eq is not None:
                others = others[others["sensor_id"].map(sysm.point_equipment).isin(peer_eq)]
            elif bldg_of is not None:
                others = others[others["sensor_id"].map(bldg_of).astype(str) == building]
            neighbors = []
            ep_times = ep["timestamp"].to_numpy()
            for nid, ng in others.groupby("sensor_id"):
                nt = ng["timestamp"].to_numpy()
                near = (np.abs(ep_times[:, None] - nt[None, :]) <= pad.to_timedelta64()).any(axis=1)
                if near.mean() >= 0.3:
                    neighbors.append(str(nid))
            jump = float(jumps.reindex(ep["timestamp"]).max()) if len(ep) else 0.0
            jump = 0.0 if np.isnan(jump) else jump
            sp = ep["setpoint"] if "setpoint" in ep.columns else pd.Series(dtype=float)
            status = ep["status"].astype(str) if "status" in ep.columns else pd.Series(dtype=str)
            unocc = ep[status == "unoccupied"] if len(status) else ep.iloc[0:0]
            resid = ep["seasonal_resid"].dropna() if "seasonal_resid" in ep.columns else pd.Series(dtype=float)
            near_change = False
            if building in changes_bldg and len(changes_bldg[building]):
                ch = changes_bldg[building]
                near_change = bool(((ch >= start - TRANSITION) & (ch <= end + TRANSITION)).any())
            run_eq = equipment if equipment in run_ch else None
            near_run = False
            if run_eq is not None and len(run_ch[run_eq]):
                ch = run_ch[run_eq]
                near_run = bool(((ch >= start - pd.Timedelta("45min")) & (ch <= end + pd.Timedelta("45min"))).any())
            rows.append({
                "sensor_id": sid, "equipment": equipment, "kind": kind,
                "weather_driven": sysm.point_type.get(sid, "") in WEATHER_DRIVEN, "unit": unit, "building": building,
                "location": " › ".join(str(ep[c].iloc[0]) for c in ("building", "floor", "zone")
                                       if c in ep.columns and pd.notna(ep[c].iloc[0])),
                "start": start, "end": end, "duration_h": round((end - start).total_seconds() / 3600, 2),
                "n_flagged": int(len(ep)), "steps": ", ".join(steps),
                "constant": bool(ep.get("flatline_flag", pd.Series(False)).fillna(False).any()),
                "peak_seasonal_z": round(float(ep["seasonal_z"].abs().max()), 1)
                if "seasonal_z" in ep.columns and ep["seasonal_z"].notna().any() else None,
                "value_min": round(float(ep["value"].min()), 1), "value_max": round(float(ep["value"].max()), 1),
                "usual_value": round(float(ep["seasonal_expected"].mean()), 1)
                if "seasonal_expected" in ep.columns and ep["seasonal_expected"].notna().any() else None,
                "setpoint": round(float(sp.mean()), 1) if sp.notna().any() else None,
                "status": "/".join(sorted(status.unique())) if len(status) else "",
                "unoccupied_share": round(float((status == "unoccupied").mean()), 2) if len(status) else None,
                "occupied_setpoint": occ_sp,
                "unoccupied_h": round(len(unocc) * _step_hours(g), 1),
                "unoccupied_value_median": round(float(unocc["value"].median()), 1) if len(unocc) else None,
                "unoccupied_setpoint": round(float(unocc["setpoint"].median()), 1)
                if len(unocc) and "setpoint" in unocc.columns and unocc["setpoint"].notna().any() else None,
                "one_sided_share": round(float(max((resid > 0).mean(), (resid < 0).mean())), 2) if len(resid) else 0.0,
                "jump_F": round(jump, 1), "spike_threshold": round(spike_thr, 2),
                "near_status_change": near_change, "near_run_change": near_run,
                "neighbors_flagged": ", ".join(neighbors),
                "calendar": "; ".join(_calendar_hits(cal, building, start, end)),
            })
    return rows


def _merge_by_equipment(rows: list[dict]) -> list[dict]:
    """Merge overlapping point episodes of the same equipment into one event.

    The event keeps the context of its most-flagged point (the "primary"
    point) and lists the other points. When every point is its own
    equipment (no topology), nothing changes.
    """
    out = []
    by_eq: dict[str, list[dict]] = {}
    for r in rows:
        by_eq.setdefault(r["equipment"], []).append(r)
    for eq, rs in by_eq.items():
        rs.sort(key=lambda r: r["start"])
        groups, cur = [], [rs[0]]
        cur_end = rs[0]["end"]
        for r in rs[1:]:
            if r["start"] <= cur_end + pd.Timedelta("30min"):
                cur.append(r)
                cur_end = max(cur_end, r["end"])
            else:
                groups.append(cur)
                cur, cur_end = [r], r["end"]
        groups.append(cur)
        for grp in groups:
            prim = max(grp, key=lambda r: (r["n_flagged"], r["duration_h"]))
            ev = dict(prim)
            ev["start"] = min(r["start"] for r in grp)
            ev["end"] = max(r["end"] for r in grp)
            ev["duration_h"] = round((ev["end"] - ev["start"]).total_seconds() / 3600, 2)
            ev["n_flagged"] = int(sum(r["n_flagged"] for r in grp))
            pts = sorted({r["sensor_id"] for r in grp}, key=lambda p: (p != prim["sensor_id"], p))
            ev["points"] = ", ".join(pts)
            ev["n_points"] = len(pts)
            ev["steps"] = ", ".join(s for s in STEP_NAMES.values() if any(s in r["steps"] for r in grp))
            ev["constant"] = any(r["constant"] for r in grp)
            ev["near_run_change"] = any(r["near_run_change"] for r in grp) and ev["duration_h"] <= 2.5
            ev["neighbors_flagged"] = ", ".join(sorted({n for r in grp for n in r["neighbors_flagged"].split(", ")
                                                        if n}))
            ev["calendar"] = "; ".join(sorted({c for r in grp for c in r["calendar"].split("; ") if c}))
            out.append(ev)
    return out


def build_episodes(df: pd.DataFrame, calendar: pd.DataFrame | None = None,
                   topology: dict | None = None) -> TriageResult:
    from . import system as sysmod

    df = visible(df).sort_values(["sensor_id", "timestamp"]).copy()
    flags = df[[c for c in FLAG_COLS if c in df.columns]].fillna(False).astype(bool)
    df["_any"] = flags.any(axis=1)
    cal = calendar_from_data(df) if calendar is None else calendar
    type_col = "extra_sensor_type" if "extra_sensor_type" in df.columns else None
    sysm = sysmod.System.from_data(df, topology)

    changes_bldg: dict[str, pd.Series] = {}
    if "status" in df.columns:
        for bldg, g in df.groupby("building" if "building" in df.columns else "sensor_id"):
            s = g.drop_duplicates("timestamp").set_index("timestamp")["status"].astype(str).sort_index()
            changes_bldg[str(bldg)] = s.index[s.ne(s.shift()) & s.shift().notna()].to_series()
    V = S = R = None
    run_ch: dict = {}
    if sysm.has_topology:
        V, S, R = sysmod.wide(df)
        run_ch = sysmod.run_changes(sysm, V)
    flagged = df[df["_any"]][["sensor_id", "timestamp"]]
    bldg_of = df.drop_duplicates("sensor_id").set_index("sensor_id").get("building")

    rows = _point_episodes(df, sysm, cal, changes_bldg, run_ch, flagged, bldg_of, type_col)
    if not rows:
        return TriageResult(pd.DataFrame(), cal)
    events = _merge_by_equipment(rows) if sysm.has_topology else [
        {**r, "points": r["sensor_id"], "n_points": 1} for r in rows]
    internal = ("finding_until", "check_until", "near_run_change", "spike_threshold", "weather_driven")

    status = None
    if sysm.has_topology and "status" in df.columns:
        b = df[df["building"].astype(str) != "SITE"] if "building" in df.columns else df
        status = b.drop_duplicates("timestamp").set_index("timestamp")["status"].astype(str).sort_index()
    for ev in events:
        found = (sysmod.check(sysm, ev["equipment"], ev["start"], ev["end"], V, S, status, ev["calendar"], R)
                 if sysm.has_topology else [])
        ev["check"] = "; ".join(f.text for f in found)
        ev["check_scope"] = (found[0].scope if found else "")
        ev["check_code"] = (found[0].code if found else "")
        untils = [f.until for f in found if f.until is not None]
        ev["finding_until"] = untils[0] if untils else pd.NaT
        ev["check_until"] = max([ev["end"]] + untils)
        ev["equipment_type"] = sysm.type_of(ev["equipment"])

    eps = pd.DataFrame(events).sort_values(["start", "equipment"]).reset_index(drop=True)
    eps.insert(0, "episode_id", [f"E{i + 1:03d}" for i in range(len(eps))])
    cats = eps.apply(classify, axis=1, result_type="expand")
    eps["category"], eps["rule"] = cats[0], cats[1]
    eps["linked_to"] = ""
    if sysm.has_topology:
        _link_symptoms(eps, sysm)
        _mark_recurring(eps)
    eps["category_label"] = eps["category"].map(lambda c: CATEGORIES[c][0])
    eps["priority"] = eps["category"].map(lambda c: CATEGORIES[c][1])
    eps = eps.drop(columns=[c for c in internal if c in eps.columns])
    return TriageResult(eps, cal)


def _link_symptoms(eps: pd.DataFrame, sysm) -> None:
    """R8: an episode on equipment connected to a likely root cause, at the same
    time, is marked as a downstream (or upstream) effect of that cause.

    Root causes are local equipment findings (a command that did not get its
    result) and schedule problems. A performance finding (a setpoint not met)
    on connected equipment is the classic symptom: AHU-1's stuck valve makes
    every room on floors 1-2 warm, but the rooms are not where to send the
    technician.
    """
    # One off-schedule run is one problem, even when several episodes touch it:
    # keep the first as the root and link the others to it.
    sched = eps[eps["check_scope"] == "schedule"].sort_values("start")
    for _, grp in sched.groupby(["equipment", "finding_until"]):
        first = grp.iloc[0]
        for i in grp.index[1:]:
            eps.at[i, "check_scope"] = "linked"
            eps.at[i, "category"] = "symptom"
            eps.at[i, "linked_to"] = first["episode_id"]
            eps.at[i, "rule"] = f"R8: part of the same off-schedule run as {first['episode_id']}."
    roots = eps[eps["check_scope"].isin(["local", "schedule"])]
    for i, ev in eps.iterrows():
        if ev["check_scope"] == "linked":
            continue
        if ev["check_scope"] in ("local", "schedule") or ev["category"] in ("sensor_stuck", "sensor_spike"):
            continue
        near = set(sysm.connected(ev["equipment"])) | {ev["equipment"]}
        best, best_key = None, None
        for _, r in roots.iterrows():
            if r["episode_id"] == ev["episode_id"] or r["equipment"] not in near:
                continue
            # rooms and loops take hours to recover after a fault clears
            r_end = max(r["end"], r["check_until"])
            lo, hi = max(r["start"] - pd.Timedelta("1h"), ev["start"]), min(r_end + pd.Timedelta("6h"), ev["end"])
            if lo <= hi:
                key = (r["equipment"] == ev["equipment"], (hi - lo).total_seconds())
                if best_key is None or key > best_key:
                    best, best_key = r, key
        if best is None:
            continue
        r, same = best, best["equipment"] == ev["equipment"]
        eps.at[i, "category"] = "symptom"
        eps.at[i, "linked_to"] = r["episode_id"]
        eps.at[i, "rule"] = (f"R8: at the same time as (or just after) {r['episode_id']} on "
                             f"{'the same equipment' if same else r['equipment']} "
                             f"({r['check_code'].replace('_', ' ')})"
                             + ("" if same else f", which is connected to {ev['equipment']}")
                             + "; likely an effect of that problem, not a separate one.")


def _mark_recurring(eps: pd.DataFrame, min_days: int = 3) -> None:
    """R10: an unclear episode that recurs at about the same time of day on
    several other days is a routine the seasonal baseline does not fit (for
    example the chiller's morning start), not a new problem."""
    tod = eps["start"].dt.hour * 60 + eps["start"].dt.minute
    day = eps["start"].dt.normalize()
    for i, ev in eps[eps["category"] == "unclear"].iterrows():
        same = eps[(eps["equipment"] == ev["equipment"]) & (day != day[i])
                   & ((tod - tod[i]).abs() <= 75)]
        n = same["start"].dt.normalize().nunique()
        if n >= min_days:
            eps.at[i, "category"] = "recurring"
            eps.at[i, "rule"] = (f"R10: {ev['equipment']} was flagged at about this time of day on {n} other days; "
                                 "a repeating routine the baseline does not fit, probably normal (tune the model "
                                 "if it keeps appearing).")


def _step_hours(g: pd.DataFrame) -> float:
    step = g["timestamp"].diff().median()
    return step.total_seconds() / 3600 if pd.notna(step) else 0.0


def classify(ep: pd.Series) -> tuple[str, str]:
    """The written triage rules, checked in order. Returns (category, reason)."""
    alone = not ep["neighbors_flagged"]
    unit = ep.get("unit") or "°F"
    unit = "°F" if unit == "degF" else unit
    thr = ep.get("spike_threshold", SPIKE_JUMP_F) or SPIKE_JUMP_F
    scope = ep.get("check_scope", "")
    # R1: a stuck sensor reports nothing about the room, whatever else happened.
    if ep["constant"]:
        return "sensor_stuck", "R1: the constant-window step found identical readings."
    # R0: an equipment check found a command without its result, or running off schedule.
    if scope == "schedule":
        return "operation", f"R0: {ep['check']}."
    if scope == "local":
        return "equipment", f"R0: {ep['check']}."
    # R6a: short episode at this equipment's own start or stop (system data only).
    if ep.get("near_run_change") and ep["duration_h"] <= 2.5 and not scope:
        return "transition", "R6: within 45 min of this equipment starting or stopping, shorter than 2.5 h."
    # R2: a single reading that jumps far from the readings around it.
    if ep["n_flagged"] <= 2 and ep["jump_F"] >= thr:
        return "sensor_spike", (f"R2: {ep['n_flagged']} reading(s), {ep['jump_F']} {unit} away from the readings "
                                "around them.")
    # R3: zone held at its occupied setpoint while in setback, with no calendar entry.
    #     (Within 2 °F of the occupied setpoint. A sensor that reads high around
    #     the clock is not this pattern; see R5.)
    if (ep["kind"] == "zone" and ep["unoccupied_setpoint"] is not None and ep["occupied_setpoint"] is not None
            and ep["unoccupied_h"] >= 3 and ep["unoccupied_share"] >= 0.8 and not ep["calendar"]
            and ep["unoccupied_value_median"] > ep["unoccupied_setpoint"] + 3
            and abs(ep["unoccupied_value_median"] - ep["occupied_setpoint"]) <= 2):
        return "operation", (f"R3: {ep['unoccupied_h']} h in unoccupied mode with a setback setpoint of "
                             f"{ep['unoccupied_setpoint']} °F, but the room stayed near "
                             f"{ep['unoccupied_value_median']} °F, the occupied setpoint ({ep['occupied_setpoint']} °F).")
    # R9: a setpoint not met (performance). Kept for review unless R8 links it to a root cause.
    if scope == "performance":
        return "performance", f"R9: {ep['check']}."
    # R4: a calendar event explains it when the neighbors moved too (or it is the weather sensor).
    if ep["calendar"] and (not alone or ep["kind"] == "outdoor" or ep.get("weather_driven")):
        return "event", f"R4: calendar lists '{ep['calendar']}', and " + (
            f"{ep['neighbors_flagged']} were flagged at the same time." if not alone else "this is the outdoor sensor.")
    # R5: a long episode on one sensor alone, nearly always on one side of its usual value.
    #     (Plant points follow the weather and have no peers, so "alone" says nothing there.)
    if (alone and ep["kind"] != "outdoor" and not ep.get("weather_driven") and ep["duration_h"] >= LONG_EPISODE.total_seconds() / 3600
            and ep["one_sided_share"] >= 0.8):
        side = "above" if ep["value_max"] > (ep["usual_value"] or ep["value_max"]) else "below"
        return "sensor_drift", (f"R5: {ep['duration_h']} h on this sensor alone, {int(ep['one_sided_share'] * 100)} % "
                                f"of readings {side} its usual value; no neighbor in {ep['building']} moved with it.")
    # R6: short episode around a scheduled start-up or shut-down.
    if ep["near_status_change"] and ep["duration_h"] <= 2.5:
        return "transition", "R6: within 90 min of an occupied/unoccupied switch and shorter than 2.5 h."
    # R7: small and isolated.
    if ep["n_flagged"] <= 3 and ep["jump_F"] < thr:
        return "minor", f"R7: {ep['n_flagged']} reading(s), largest jump {ep['jump_F']} {unit}."
    return "unclear", "No rule matched."


RULES = [
    "R1 stuck sensor: the constant-window step found identical readings (sensors only, not commands).",
    "R0 equipment check (system data): a command did not get its result - damper open but no airflow, "
    "cooling valve open but warm supply air, damper command not matching the mixed air, lag boiler not "
    "firing, a box moving far more air than usual while its neighbors do not - or an air handler running "
    "outside its schedule.",
    "R6a start/stop (system data): within 45 min of this equipment starting or stopping, under 2.5 h.",
    "R2 spike: one or two readings far from the readings around them (unit-aware threshold).",
    "R3 setback not happening: a zone held at its occupied setpoint while the building is unoccupied.",
    "R9 setpoint not met (system data): a temperature or pressure away from its setpoint with no root cause.",
    "R4 calendar event: the calendar lists an event and neighbors moved too (or the point follows the weather).",
    "R5 drift: a long episode on one sensor alone, nearly always on one side of its usual value.",
    "R6 transition: near an occupied/unoccupied switch, under 2.5 h.",
    "R7 minor: one to three readings, small change.",
    "R8 linked effect (system data): at the same time as a root cause on the same or connected equipment "
    "(air or water path); listed, not queued.",
    "R11 shared (live building only): unclear episodes on five or more pieces of equipment at the same time.",
    "R10 recurring (system data): an unclear episode at the same time of day on 3+ other days.",
]


def summarize(eps: pd.DataFrame) -> dict:
    if eps.empty:
        return {"episodes": 0}
    by_cat = eps.groupby("category_label").size().sort_values(ascending=False)
    return {"episodes": int(len(eps)), "sensors_with_flags": int(eps["sensor_id"].nunique()),
            "by_category": {k: int(v) for k, v in by_cat.items()},
            "needs_review": int(eps["priority"].notna().sum())}

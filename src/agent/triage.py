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
HIDDEN_COLS = ("label", "extra_anomaly_kind", "injected_anomaly", "anomaly_kind")

GAP = pd.Timedelta("60min")          # flags closer than this form one episode
TRANSITION = pd.Timedelta("90min")   # start-up / shut-down window
SPIKE_JUMP_F = 4.0                   # a reading this far from its neighbors in time is a spike
LONG_EPISODE = pd.Timedelta("4h")

# The categories, in the order a reviewer should look at them.
CATEGORIES = {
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
    "unclear": ("Unclear, needs a person", 3,
                "No rule explains this episode. Look at the trend on sheet 03."),
    "transition": ("Start-up / shut-down transition, probably normal", None,
                   "Happened while the building switched between occupied and unoccupied mode. "
                   "Usually normal; review only if it happens much earlier or later than usual."),
    "event": ("Explained by a calendar event, probably normal", None,
              "The operations calendar lists an event at this time and neighboring sensors "
              "moved too."),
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
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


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


def build_episodes(df: pd.DataFrame, calendar: pd.DataFrame | None = None) -> TriageResult:
    df = visible(df).sort_values(["sensor_id", "timestamp"]).copy()
    flags = df[[c for c in FLAG_COLS if c in df.columns]].fillna(False).astype(bool)
    df["_any"] = flags.any(axis=1)
    cal = calendar_from_data(df) if calendar is None else calendar
    type_col = "extra_sensor_type" if "extra_sensor_type" in df.columns else None

    # Per-building status changes (start-up and shut-down times)
    changes: dict[str, pd.Series] = {}
    if "status" in df.columns:
        for bldg, g in df.groupby("building" if "building" in df.columns else "sensor_id"):
            s = g.drop_duplicates("timestamp").set_index("timestamp")["status"].astype(str).sort_index()
            changes[str(bldg)] = s.index[s.ne(s.shift()) & s.shift().notna()].to_series()

    # Who is flagged when: for the spatial check
    flagged = df[df["_any"]][["sensor_id", "timestamp"]]
    bldg_of = df.drop_duplicates("sensor_id").set_index("sensor_id").get("building")

    rows = []
    for sid, g in df.groupby("sensor_id", sort=True):
        f = g[g["_any"]]
        if f.empty:
            continue
        kind = sensor_kind(str(sid), g[type_col].iloc[0] if type_col else None)
        building = str(bldg_of.get(sid)) if bldg_of is not None else ""
        occ_sp = None
        if "setpoint" in g.columns and "status" in g.columns:
            o = g.loc[g["status"].astype(str) == "occupied", "setpoint"].dropna()
            occ_sp = round(float(o.median()), 1) if len(o) else None
        for _, ep in f.groupby((f["timestamp"].diff() > GAP).cumsum()):
            start, end = ep["timestamp"].min(), ep["timestamp"].max()
            steps = [STEP_NAMES[c] for c in FLAG_COLS if c in ep.columns and ep[c].fillna(False).any()]
            # Spatial check: which other sensors in the same building were flagged
            # during at least 30 % of this episode's flagged readings?
            pad = pd.Timedelta("20min")
            others = flagged[(flagged["timestamp"].between(start - pad, end + pad))
                             & (flagged["sensor_id"] != sid)]
            if bldg_of is not None:
                others = others[others["sensor_id"].map(bldg_of).astype(str) == building]
            neighbors = []
            ep_times = ep["timestamp"].to_numpy()
            for nid, ng in others.groupby("sensor_id"):
                nt = ng["timestamp"].to_numpy()
                near = (np.abs(ep_times[:, None] - nt[None, :]) <= pad.to_timedelta64()).any(axis=1)
                if near.mean() >= 0.3:
                    neighbors.append(str(nid))
            # Spike size: distance of the most extreme reading from its neighbors in time
            ctx = g.set_index("timestamp")["value"]
            jump = 0.0
            for t in ep["timestamp"]:
                around = ctx[(ctx.index >= t - pd.Timedelta("40min")) & (ctx.index <= t + pd.Timedelta("40min"))
                             & (ctx.index != t)]
                if len(around):
                    jump = max(jump, abs(float(ctx.get(t, np.nan)) - float(around.median())))
            sp = ep["setpoint"] if "setpoint" in ep.columns else pd.Series(dtype=float)
            status = ep["status"].astype(str) if "status" in ep.columns else pd.Series(dtype=str)
            unocc = ep[status == "unoccupied"] if len(status) else ep.iloc[0:0]
            resid = ep["seasonal_resid"].dropna() if "seasonal_resid" in ep.columns else pd.Series(dtype=float)
            near_change = False
            if building in changes and len(changes[building]):
                ch = changes[building]
                near_change = bool(((ch >= start - TRANSITION) & (ch <= end + TRANSITION)).any())
            rows.append({
                "sensor_id": str(sid), "kind": kind, "building": building,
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
                "jump_F": round(jump, 1), "near_status_change": near_change,
                "neighbors_flagged": ", ".join(neighbors),
                "calendar": "; ".join(_calendar_hits(cal, building, start, end)),
            })
    eps = pd.DataFrame(rows)
    if eps.empty:
        return TriageResult(eps, cal)
    eps = eps.sort_values("start").reset_index(drop=True)
    eps.insert(0, "episode_id", [f"E{i + 1:03d}" for i in range(len(eps))])
    cats = eps.apply(classify, axis=1, result_type="expand")
    eps["category"], eps["rule"] = cats[0], cats[1]
    eps["category_label"] = eps["category"].map(lambda c: CATEGORIES[c][0])
    eps["priority"] = eps["category"].map(lambda c: CATEGORIES[c][1])
    return TriageResult(eps, cal)


def _step_hours(g: pd.DataFrame) -> float:
    step = g["timestamp"].diff().median()
    return step.total_seconds() / 3600 if pd.notna(step) else 0.0


def classify(ep: pd.Series) -> tuple[str, str]:
    """The written triage rules, checked in order. Returns (category, reason)."""
    alone = not ep["neighbors_flagged"]
    # R1: a stuck sensor reports nothing about the room, whatever else happened.
    if ep["constant"]:
        return "sensor_stuck", "R1: the constant-window step found identical readings."
    # R2: a single reading that jumps far from the readings around it.
    if ep["n_flagged"] <= 2 and ep["jump_F"] >= SPIKE_JUMP_F:
        return "sensor_spike", f"R2: {ep['n_flagged']} reading(s), {ep['jump_F']} °F away from the readings around them."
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
    # R4: a calendar event explains it when the neighbors moved too (or it is the weather sensor).
    if ep["calendar"] and (not alone or ep["kind"] == "outdoor"):
        return "event", f"R4: calendar lists '{ep['calendar']}', and " + (
            f"{ep['neighbors_flagged']} were flagged at the same time." if not alone else "this is the outdoor sensor.")
    # R5: a long episode on one sensor alone, nearly always on one side of its usual value.
    if (alone and ep["kind"] != "outdoor" and ep["duration_h"] >= LONG_EPISODE.total_seconds() / 3600
            and ep["one_sided_share"] >= 0.8):
        side = "above" if ep["value_max"] > (ep["usual_value"] or ep["value_max"]) else "below"
        return "sensor_drift", (f"R5: {ep['duration_h']} h on this sensor alone, {int(ep['one_sided_share'] * 100)} % "
                                f"of readings {side} its usual value; no neighbor in {ep['building']} moved with it.")
    # R6: short episode around a scheduled start-up or shut-down.
    if ep["near_status_change"] and ep["duration_h"] <= 2.5:
        return "transition", "R6: within 90 min of an occupied/unoccupied switch and shorter than 2.5 h."
    # R7: small and isolated.
    if ep["n_flagged"] <= 3 and ep["jump_F"] < SPIKE_JUMP_F:
        return "minor", f"R7: {ep['n_flagged']} reading(s), largest jump {ep['jump_F']} °F."
    return "unclear", "No rule matched."


def summarize(eps: pd.DataFrame) -> dict:
    if eps.empty:
        return {"episodes": 0}
    by_cat = eps.groupby("category_label").size().sort_values(ascending=False)
    return {"episodes": int(len(eps)), "sensors_with_flags": int(eps["sensor_id"].nunique()),
            "by_category": {k: int(v) for k, v in by_cat.items()},
            "needs_review": int(eps["priority"].notna().sum())}

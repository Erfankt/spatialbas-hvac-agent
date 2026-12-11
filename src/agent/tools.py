"""The agent's tools, built on the app's own pipeline output.

OpenAI's guide sorts tools into three types. Here:

* **data tools** (read only): run summary, episode list and detail, readings,
  the spatial neighbor check, the operations calendar, method explanations
  and the triage rules.
* **action tools** (change something, but only inside this app): add an
  episode to the review queue, draft a work request, dismiss an episode as
  expected. Nothing is sent to a BAS, CMMS or person; the queue is exported
  as CSV for the facility team.
* **orchestration**: not used. The guide's advice is to get one agent right
  before splitting the work (see the README).

Each tool has a risk rating and the lowest authority level that may use it.
The authority levels are the review paper's scale; this app stops at
*workflow*, because it analyzes historical data and has no connection to the
building. *Control equipment* is not offered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import triage

AUTHORITY_LEVELS = ["inform", "advise", "workflow"]

METHOD_TEXT = {
    "constant window": (
        "Step 1. Looks for a full trailing window of identical readings (max - min = 0). A real "
        "room never holds a temperature to the hundredth of a degree for hours, so this usually "
        "means a stuck sensor, a frozen controller point or a manual override of the value. Those "
        "readings are kept out of learning in steps 2 and 4."),
    "seasonal baseline": (
        "Step 2. Learns each sensor's usual daily and weekly routine with a Fourier series (sines "
        "and cosines of the time of day and week), fitted robustly. The leftover is how far a "
        "reading is from its usual value for that time of the week; a leftover more than 4 robust "
        "spreads away is flagged. It cannot know about holidays or events unless told, so it flags "
        "them."),
    "rolling z-score": (
        "Step 3. Compares each leftover with the mean and spread of the preceding 48 leftovers (8 h "
        "at 10-minute data). Because the routine is already removed, the morning warm-up no longer "
        "looks like a jump; what is left is sudden change."),
    "isolation forest": (
        "Step 4. An unsupervised machine-learning model, one per sensor. It isolates readings with "
        "random cuts; readings that are isolated in few cuts are unusual. Inputs: leftover, value, "
        "rate of change, rolling statistics, setpoint gap, time of week. `contamination` sets the "
        "share flagged, so its count is a setting, not a fault rate."),
}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]
    kind: str            # "data" | "action"
    risk: str            # "low" | "medium" | "high"
    min_authority: str   # "inform" | "advise" | "workflow"

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class Context:
    """Everything the tools may read or change during one session."""
    df: pd.DataFrame                       # pipeline output (answer key removed)
    episodes: pd.DataFrame
    calendar: pd.DataFrame
    counts: dict = field(default_factory=dict)
    review_queue: list[dict] = field(default_factory=list)
    dismissed: dict[str, str] = field(default_factory=dict)
    topology: dict | None = None

    @classmethod
    def from_pipeline(cls, df: pd.DataFrame, counts: dict | None = None,
                      calendar: pd.DataFrame | None = None, use_calendar: bool = True,
                      review_queue: list | None = None, dismissed: dict | None = None,
                      topology: dict | None = None) -> "Context":
        vis = triage.visible(df)
        if not use_calendar:
            calendar = pd.DataFrame(columns=["start", "end", "building", "note"])
        res = triage.build_episodes(vis, calendar, topology)
        return cls(vis, res.episodes, res.calendar, counts or {},
                   review_queue if review_queue is not None else [],
                   dismissed if dismissed is not None else {}, topology)

    def episode(self, episode_id: str) -> pd.Series:
        hit = self.episodes[self.episodes["episode_id"] == str(episode_id).upper()]
        if hit.empty:
            raise ValueError(f"No episode '{episode_id}'. Use list_episodes to see the ids.")
        return hit.iloc[0]


def _clean(v):
    if v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 2)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _row(r: pd.Series, cols) -> dict:
    out = {c: _clean(r[c]) for c in cols if c in r.index}
    if out.get("priority") is not None:
        out["priority"] = int(out["priority"])
    return out


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


LIST_COLS = ["episode_id", "equipment", "sensor_id", "points", "location", "start", "end", "duration_h",
             "n_flagged", "steps", "category_label", "priority", "linked_to"]


def make_tools(ctx: Context) -> list[Tool]:
    # ------------------------------------------------------------- data
    def get_run_summary() -> dict:
        df, eps = ctx.df, ctx.episodes
        return {
            "period": f"{df['timestamp'].min():%Y-%m-%d %H:%M} to {df['timestamp'].max():%Y-%m-%d %H:%M}",
            "sensors": sorted(df["sensor_id"].astype(str).unique()),
            "readings": int(len(df)),
            "flagged_readings_by_step": {k: v for k, v in ctx.counts.items()
                                         if k in ("constant", "seasonal", "zscore", "iforest")},
            "episodes": triage.summarize(eps),
            "calendar_entries": int(len(ctx.calendar)),
            "already_in_review_queue": [q["episode_id"] for q in ctx.review_queue],
            "dismissed": list(ctx.dismissed),
        }

    def list_episodes(category: str = "", sensor_id: str = "", date: str = "",
                      needs_review_only: bool = False, limit: int = 20) -> dict:
        e = ctx.episodes
        if e.empty:
            return {"episodes": [], "total": 0}
        if category:
            key = category.lower()
            e = e[e["category"].str.contains(key) | e["category_label"].str.lower().str.contains(key)]
        if sensor_id:
            key = sensor_id.upper()
            pts = e["points"].fillna(e["sensor_id"]) if "points" in e.columns else e["sensor_id"]
            eq = e["equipment"] if "equipment" in e.columns else e["sensor_id"]
            e = e[(e["sensor_id"].str.upper() == key) | (eq.astype(str).str.upper() == key)
                  | pts.astype(str).str.upper().str.split(", ").map(lambda xs: key in xs)]
        if date:
            day = pd.Timestamp(date).normalize()
            e = e[(e["start"].dt.normalize() <= day) & (e["end"].dt.normalize() >= day)]
        if needs_review_only:
            e = e[e["priority"].notna()]
        e = e.sort_values(["priority", "start"], na_position="last")
        limit = max(1, min(int(limit), 50))
        return {"total": int(len(e)), "shown": int(min(len(e), limit)),
                "episodes": [_row(r, LIST_COLS) for _, r in e.head(limit).iterrows()]}

    def get_episode(episode_id: str) -> dict:
        r = ctx.episode(episode_id)
        out = _row(r, [c for c in r.index if not c.startswith("_")])
        out["what_to_check"] = triage.CATEGORIES[r["category"]][2]
        out["in_review_queue"] = any(q["episode_id"] == r["episode_id"] for q in ctx.review_queue)
        out["dismissed"] = ctx.dismissed.get(r["episode_id"])
        return out

    def get_readings(sensor_id: str, start: str, end: str, max_points: int = 36) -> dict:
        d = ctx.df[ctx.df["sensor_id"].astype(str).str.upper() == sensor_id.upper()]
        if d.empty:
            raise ValueError(f"Unknown sensor '{sensor_id}'.")
        d = d[d["timestamp"].between(pd.Timestamp(start), pd.Timestamp(end))]
        if d.empty:
            raise ValueError("No readings in that time range.")
        step = max(1, len(d) // max(1, min(int(max_points), 96)))
        cols = [c for c in ("timestamp", "value", "seasonal_expected", "setpoint", "status")
                if c in d.columns]
        flags = d[[c for c in triage.FLAG_COLS if c in d.columns]].fillna(False).astype(bool)
        d = d.assign(flagged_by=flags.apply(
            lambda r: ", ".join(triage.STEP_NAMES[c] for c, v in r.items() if v), axis=1))
        rows = [_row(r, cols + ["flagged_by"]) for _, r in d.iloc[::step].iterrows()]
        for r in rows:
            r["usual_value"] = r.pop("seasonal_expected", None)
        return {"sensor_id": sensor_id.upper(), "unit": str(d["unit"].iloc[0]) if "unit" in d.columns else "",
                "every_nth_reading": step, "readings": rows}

    def compare_neighbors(episode_id: str) -> dict:
        """Spatial check: what did the other sensors do during this episode?"""
        r = ctx.episode(episode_id)
        if ctx.topology and "equipment" in r.index:
            from .system import System
            sysm = System.from_data(ctx.df, ctx.topology)
            eq = r["equipment"]
            pad = pd.Timedelta("1h")
            e = ctx.episodes
            over = e[(e["start"] <= r["end"] + pad) & (e["end"] >= r["start"] - pad) & (e["episode_id"] != r["episode_id"])]
            rel = {**{p: "feeds it" for p in sysm.parents(eq)}, **{c: "fed by it" for c in sysm.children(eq)},
                   **{p: "same type, same air handler" for p in sysm.peers(eq)}}
            rows = [{"equipment": x, "relation": how,
                     "episodes_at_the_same_time": [f"{o['episode_id']} ({o['category_label']})"
                                                   for _, o in over[over["equipment"] == x].iterrows()]}
                    for x, how in sorted(rel.items())]
            moved = [x["equipment"] for x in rows if x["relation"].startswith("same") and x["episodes_at_the_same_time"]]
            up = [x["equipment"] for x in rows if x["relation"] == "feeds it" and x["episodes_at_the_same_time"]]
            hint = []
            if r.get("linked_to"):
                hint.append(f"The triage already links this to {r['linked_to']}: fix that first.")
            if up:
                hint.append(f"Equipment that feeds it ({', '.join(up)}) also had episodes then: look there first.")
            if not sysm.peers(eq):
                hint.append("It has no peers of the same type to compare with.")
            else:
                hint.append(f"Peers that moved too: {', '.join(moved)}, so a shared cause is likely." if moved else
                            "No peer on the same air handler moved with it, so a local cause is more likely.")
            return {"episode_id": r["episode_id"], "equipment": eq, "window": f"{r['start']:%Y-%m-%d %H:%M} to "
                    f"{r['end']:%Y-%m-%d %H:%M}", "connected_equipment": rows, "interpretation_hint": " ".join(hint)}
        pad = pd.Timedelta("20min")
        win = ctx.df[ctx.df["timestamp"].between(r["start"] - pad, r["end"] + pad)]
        flags = win[[c for c in triage.FLAG_COLS if c in win.columns]].fillna(False).astype(bool).any(axis=1)
        win = win.assign(_flag=flags)
        out = []
        for sid, g in win.groupby("sensor_id"):
            b = str(g["building"].iloc[0]) if "building" in g.columns else ""
            same = b == r["building"]
            if not same and triage.sensor_kind(str(sid)) != "outdoor":
                continue
            res = g["seasonal_resid"] if "seasonal_resid" in g.columns else pd.Series(dtype=float)
            out.append({"sensor_id": str(sid), "relation": "this sensor" if sid == r["sensor_id"] else
                        ("same building" if same else "outdoor (whole site)"),
                        "share_of_readings_flagged": round(float(g["_flag"].mean()), 2),
                        "average_distance_from_usual": round(float(res.mean()), 2) if res.notna().any() else None})
        moved = [o["sensor_id"] for o in out if o["relation"] == "same building"
                 and o["share_of_readings_flagged"] >= 0.3]
        return {"episode_id": r["episode_id"], "window": f"{r['start']:%Y-%m-%d %H:%M} to {r['end']:%H:%M}",
                "sensors": out,
                "interpretation_hint": (f"Neighbors that moved too: {', '.join(moved)}. A shared cause "
                                        "(schedule, weather, event, air handler) is more likely than a "
                                        "single bad sensor." if moved else
                                        "No neighbor in the same building moved with it. A local cause "
                                        "(this sensor or this zone) is more likely.")}

    def get_equipment(equipment_id: str) -> dict:
        """What a piece of equipment is, what it serves and what feeds it."""
        info = (ctx.topology or {}).get("equipment", {})
        key = next((k for k in info if k.upper() == equipment_id.upper()), None)
        if key is None:
            raise ValueError(f"Unknown equipment '{equipment_id}'. Known: {', '.join(info) or 'none (no system model)'}.")
        e = ctx.episodes[ctx.episodes["equipment"] == key] if "equipment" in ctx.episodes.columns else ctx.episodes.iloc[0:0]
        pts = sorted(ctx.df.loc[ctx.df.get("extra_equipment", pd.Series(dtype=str)) == key, "sensor_id"].unique()) \
            if "extra_equipment" in ctx.df.columns else []
        return {"equipment": key, **info[key], "points": pts,
                "episodes": int(len(e)), "needing_review": [f"{x['episode_id']} ({x['category_label']})"
                                                            for _, x in e[e["priority"].notna()].iterrows()]}

    def get_calendar() -> dict:
        cal = ctx.calendar
        return {"entries": [_row(r, ["start", "end", "building", "note"]) for _, r in cal.iterrows()],
                "note": "Operations calendar: holidays, events, schedule changes, weather. "
                        "Empty means nobody has entered any context yet."}

    def explain_method(step: str) -> dict:
        key = step.lower().replace("_", " ")
        for k, text in METHOD_TEXT.items():
            if k in key or key in k or (k.startswith("isolation") and "forest" in key) or (
                    k.startswith("seasonal") and ("fourier" in key or "seasonal" in key)) or (
                    k.startswith("constant") and ("stuck" in key or "flat" in key)) or (
                    k.startswith("rolling") and "z" in key):
                return {"step": k, "explanation": text}
        return {"steps": METHOD_TEXT}

    def get_triage_rules() -> dict:
        return {"rules_in_order": triage.RULES, "categories": {k: {"label": v[0], "priority": v[1], "what_to_check": v[2]}
                                                        for k, v in triage.CATEGORIES.items()},
                "caveat": "The rules were written and tuned on the synthetic sample. Check them on real data."}

    # ------------------------------------------------------------- actions
    def add_to_review_queue(episode_id: str, priority: int, note: str) -> dict:
        r = ctx.episode(episode_id)
        if priority not in (1, 2, 3):
            raise ValueError("priority must be 1 (review today), 2 (this week) or 3 (when convenient)")
        if any(q["episode_id"] == r["episode_id"] for q in ctx.review_queue):
            return {"status": "already_in_queue", "episode_id": r["episode_id"]}
        item = {"episode_id": r["episode_id"], "equipment": r.get("equipment", r["sensor_id"]),
                "sensor_id": r["sensor_id"], "location": r["location"],
                "start": _clean(r["start"]), "end": _clean(r["end"]), "category": r["category_label"],
                "priority": priority, "note": note, "work_request": "", "added_by": "agent",
                "added_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
        ctx.review_queue.append(item)
        return {"status": "added", "item": item}

    def draft_work_request(episode_id: str, request_text: str) -> dict:
        r = ctx.episode(episode_id)
        item = next((q for q in ctx.review_queue if q["episode_id"] == r["episode_id"]), None)
        if item is None:
            add_to_review_queue(episode_id, triage.CATEGORIES[r["category"]][1] or 3,
                                "Added with a draft work request.")
            item = ctx.review_queue[-1]
        item["work_request"] = request_text
        return {"status": "drafted", "episode_id": r["episode_id"],
                "note": "Draft only. Nothing was sent; a person reviews and submits it."}

    def dismiss_episode(episode_id: str, reason: str) -> dict:
        r = ctx.episode(episode_id)
        ctx.dismissed[r["episode_id"]] = reason
        ctx.review_queue[:] = [q for q in ctx.review_queue if q["episode_id"] != r["episode_id"]]
        return {"status": "dismissed", "episode_id": r["episode_id"], "reason": reason}

    S, I = {"type": "string"}, {"type": "integer"}
    return [
        Tool("get_run_summary", "Overview of the loaded data and the detection run: period, sensors, "
             "flags per step, episodes per triage category.", _obj({}), get_run_summary, "data", "low", "inform"),
        Tool("list_episodes", "List flagged episodes (groups of flagged readings). Filter by category "
             "(e.g. 'operation', 'drift', 'spike', 'stuck', 'event', 'transition', 'minor', 'unclear'), "
             "sensor_id (a point like 'AHU-1.SAT' or equipment like 'VAV-2-02'), date (YYYY-MM-DD) or "
             "needs_review_only.",
             _obj({"category": S, "sensor_id": S, "date": S, "needs_review_only": {"type": "boolean"},
                   "limit": I}), list_episodes, "data", "low", "inform"),
        Tool("get_episode", "Full detail of one episode: values, usual value, setpoint, occupancy, "
             "calendar, flagged neighbors, triage category and the rule that set it.",
             _obj({"episode_id": S}, ["episode_id"]), get_episode, "data", "low", "inform"),
        Tool("get_readings", "Readings of one sensor between two times (YYYY-MM-DD HH:MM), with usual "
             "value, setpoint, status and which steps flagged each reading.",
             _obj({"sensor_id": S, "start": S, "end": S, "max_points": I}, ["sensor_id", "start", "end"]),
             get_readings, "data", "low", "inform"),
        Tool("compare_neighbors", "Spatial check for one episode: did the other sensors in the same "
             "building (and the outdoor sensor) move at the same time?",
             _obj({"episode_id": S}, ["episode_id"]), compare_neighbors, "data", "low", "inform"),
        Tool("get_equipment", "What one piece of equipment is (e.g. 'AHU-1', 'VAV-2-02', 'HW-PLANT'), what it "
             "serves, what feeds it, its points and its episodes needing review. Only for data with a system model.",
             _obj({"equipment_id": S}, ["equipment_id"]), get_equipment, "data", "low", "inform"),
        Tool("get_calendar", "The operations calendar (holidays, events, schedule changes, weather).",
             _obj({}), get_calendar, "data", "low", "inform"),
        Tool("explain_method", "Plain-language explanation of a detection step: 'constant window', "
             "'seasonal baseline', 'rolling z-score' or 'isolation forest'.",
             _obj({"step": S}, ["step"]), explain_method, "data", "low", "inform"),
        Tool("get_triage_rules", "The written rules R1-R7 that sort episodes into categories.",
             _obj({}), get_triage_rules, "data", "low", "inform"),
        Tool("add_to_review_queue", "Add an episode to the facility team's review queue with a priority "
             "(1 today, 2 this week, 3 when convenient) and a short note.",
             _obj({"episode_id": S, "priority": I, "note": S}, ["episode_id", "priority", "note"]),
             add_to_review_queue, "action", "medium", "workflow"),
        Tool("draft_work_request", "Write a draft work request for a technician for one episode. "
             "Draft only; a person submits it.",
             _obj({"episode_id": S, "request_text": S}, ["episode_id", "request_text"]),
             draft_work_request, "action", "medium", "workflow"),
        Tool("dismiss_episode", "Mark an episode as expected so it leaves the review queue. Hides an "
             "alert, so it needs a person's approval.",
             _obj({"episode_id": S, "reason": S}, ["episode_id", "reason"]),
             dismiss_episode, "action", "high", "workflow"),
    ]


def tools_for_authority(tools: list[Tool], authority: str) -> list[Tool]:
    level = AUTHORITY_LEVELS.index(authority)
    return [t for t in tools if AUTHORITY_LEVELS.index(t.min_authority) <= level]

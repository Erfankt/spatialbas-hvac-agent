"""Sheet 00: the live building, drawn with Streamlit.

``src/live.py`` runs the building and the detection. This module shows it: a
clock, the building with its alarms, the alarm list, a closer look at one
alarm, and the answers when the person asks for them.

Two ways to run it:

* **real time** (``render_record``): the saved record, filled up to the present
  moment when the page opens and once every 15 minutes after that, and
* **fast demo** (``render``): an invented clock, 15 minutes or more per second.
  It redraws once a second, moves only while the sheet is open, and never
  touches the saved record.
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import layout as layout_mod
from . import live, record, ui
from . import world as world_mod
from .simulator import AHUS, ZONES

T = ui.T
SPEEDS = {"15 min per second": 1, "30 min per second": 2, "1 hour per second": 4}
ZONE_OF = {**{f"VAV-{z}": z for z in ZONES}, **{a: a for a in AHUS}, "HW-PLANT": "MECH", "CHW-PLANT": "CHILLER",
           "WEATHER": "OUTDOOR"}
SHORT = {**{f"VAV-{z}": f"{v[1]} (room {z})" for z, v in ZONES.items()}, "AHU-1": "Air handler 1 (floors 1 and 2)",
         "AHU-2": "Air handler 2 (floor 3)", "HW-PLANT": "Boilers and hot water", "CHW-PLANT": "Chiller and chilled "
         "water", "WEATHER": "Weather station", "BLR-2": "Boiler 2"}
MAX_PAID_LOOKS = 20       # automatic looks per run when a paid model is chosen


def place(equipment: str) -> str:
    return SHORT.get(equipment, equipment)


def target_name(target: str) -> str:
    """A problem's place in plain words: a room, a machine, or one sensor."""
    if "." not in target:
        return place(target)
    eq, point = target.split(".", 1)
    names = {"ZoneTemp": "room temperature", "SAT": "supply air temperature", "MAT": "mixed air temperature",
             "RAT": "return air temperature", "HWST": "hot water supply temperature",
             "HWRT": "hot water return temperature", "CHWST": "chilled water supply temperature",
             "CHWRT": "chilled water return temperature"}
    return f"{names.get(point, point)}, {place({'HW': 'HW-PLANT', 'CHW': 'CHW-PLANT'}.get(eq, eq))}"


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def _version() -> float:
    """Changes when the app's files change, so nothing kept from an older version is used."""
    return getattr(sys.modules[__package__], "loaded_stamp", 0.0)


@st.cache_data(show_spinner=False, max_entries=6)
def _first_state(seed: int, version: float) -> bytes:
    """The learned starting point of a run. Kept, so restarting is instant."""
    return pickle.dumps(live.LiveRun(seed))


def get_run() -> live.LiveRun:
    ss = st.session_state
    ss.setdefault("live_seed", 1)
    if "live_run" not in ss:
        with st.spinner("Starting the building: four normal weeks are simulated so the app can learn what "
                        "normal looks like. This takes about 10 seconds."):
            ss["live_run"] = pickle.loads(_first_state(int(ss["live_seed"]), _version()))
        ss["live_tick"], ss["live_answers"], ss["live_looks"] = time.monotonic(), False, 0
        ss.pop("live_pick", None)
    return ss["live_run"]


LOOK_BACK_DAYS = 7        # real time: how many past days are checked for problems on opening


@st.cache_resource(show_spinner=False)
def _shared_record(version: float) -> record.Record:
    return record.Record(record.RUNTIME_DIR, source=record.HISTORY_DIR)


def _record() -> record.Record:
    """One record for everybody who has the app open, so nothing is written twice."""
    return _shared_record(_version())


@st.cache_resource(show_spinner=False)
def _judged(version: float) -> dict[str, bytes]:
    return {}


def _record_state(day: str, table: pd.DataFrame, seed: int, progress) -> bytes:
    """The past week, judged once a day. Later readings of the day are added by each session."""
    kept = _judged(_version())
    if day in kept:
        return kept[day]
    start = pd.Timestamp(day) - pd.Timedelta(days=LOOK_BACK_DAYS)
    progress(0.05, "Learning what is normal from the four weeks before…")
    run = live.RecordRun(seed, table, start)
    run.feed(table)
    run.catch_up(lambda x: progress(0.2 + 0.8 * x, f"Checking the readings of {run.now:%A, %B %d}…"))
    kept.clear()                                       # yesterday's is no longer needed
    kept[day] = pickle.dumps(run)
    return kept[day]


def get_record_run() -> live.RecordRun:
    """Fill the record up to now and judge what is new."""
    ss, rec = st.session_state, _record()
    gap = rec.fill()
    now = record.site_now().floor(f"{live.STEP_MIN}min")
    if gap.steps and "record_run" not in ss:
        ss["record_gap"] = gap                         # shown on the page: what this visit filled in
    ss["record_trouble"] = gap.problem
    now = max(now, rec.basepoint)                      # a computer clock before the basepoint
    if "record_run" not in ss:
        bar = st.progress(0.0, "Opening the record…")
        first = now.normalize() - pd.Timedelta(days=LOOK_BACK_DAYS + live.HISTORY_DAYS)
        ss["record_run"] = pickle.loads(_record_state(f"{now:%Y-%m-%d}", rec.table(first, now), rec.seed,
                                                      lambda x, text: bar.progress(min(1.0, x), text)))
        bar.empty()
        for k in ("live_pick", "live_files"):
            ss.pop(k, None)
        ss["live_looks"] = 0
        ss.setdefault("live_answers", False)
    run = ss["record_run"]
    if run.now < now:
        run.feed(rec.table(run.now + record.STEP, now))
        for a in run.catch_up():
            if a.priority is not None and a.priority <= 2 and a.start >= now - pd.Timedelta("6h"):
                st.toast(f"{a.aid}: {a.label}, {place(a.equipment)}")
    run.set_answers(rec.problems(), world_mod.EPOCH)
    return run


def _restart(seed: int | None = None) -> None:
    ss = st.session_state
    ss["live_seed"] = int(ss["live_seed"] if seed is None else seed)
    ss.pop("live_run", None)
    ss.pop("live_files", None)


def _toggle() -> None:
    ss = st.session_state
    ss["live_playing"] = not ss.get("live_playing", True)
    ss["live_tick"] = time.monotonic()


def _skip(steps: int) -> None:
    st.session_state["live_skip"] = steps


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------
def _latest(run: live.LiveRun, point: str) -> float:
    return float(run.V[run.n - 1, run.col[point]])


def building(run: live.LiveRun, model: dict) -> go.Figure:
    text = {z: f"{z} · {_latest(run, f'VAV-{z}.ZoneTemp'):.0f}°" for z in ZONES}
    for a in AHUS:
        text[a] = f"{a} · {_latest(run, f'{a}.SAT'):.0f}°" if _latest(run, f"{a}.SF") > 1 else f"{a} · off"
    text["MECH"] = f"Boilers · {_latest(run, 'HW.HWST'):.0f}°"
    text["CHILLER"] = (f"Chiller · {_latest(run, 'CHW.CHWST'):.0f}°" if _latest(run, "CHWP-1.Speed") > 1
                       else "Chiller · off")
    text["OUTDOOR"] = f"Outside · {_latest(run, 'OAT'):.0f}°"
    marks: dict[str, tuple[str, int]] = {}
    for a in run.alarms.values():
        zone = ZONE_OF.get(a.equipment)
        if a.state == "active" and zone and (zone not in marks or a.priority < marks[zone][1]):
            marks[zone] = (a.aid, a.priority)
    fig = layout_mod.building_figure(
        model, plain=True, alarms=marks, zone_text=text,
        hot={p for p, k in run.flagged_now().items() if k} or {""},
        colors={"ink": T["ink"], "ink2": T["ink2"], "muted": T["muted"], "ref": T["ref"], "pick": T["cobalt"],
                "alarm": T["alarm"]}, font=ui.SANS, mono=ui.MONO, height=470)
    fig.for_each_annotation(lambda t: t.update(xanchor="left", xshift=4), selector=dict(name="CHILLER"))
    fig.update_layout(uirevision="live")
    return fig


def trend(run: live.LiveRun, point: str, alarm: live.Alarm | None) -> go.Figure:
    """The last two days of one sensor over its usual range."""
    lo = max(run.live_from - 7 * live.STEPS_PER_DAY, run.n - 2 * live.STEPS_PER_DAY)
    at = [run.time(i) for i in range(lo, run.n)]
    c, j = run.col[point], run.scored.index(point)
    usual, band = run.S["expected"][lo:run.n, j], live.SEASONAL_THRESHOLD * run.spread[j]
    fig = go.Figure()
    if np.isfinite(band):
        fig.add_trace(go.Scatter(x=at, y=usual + band, mode="lines", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=at, y=usual - band, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=T["band"], name="Usual range", hoverinfo="skip"))
    sp = run.SP[lo:run.n, c]
    if np.isfinite(sp).any():
        fig.add_trace(go.Scatter(x=at, y=sp, mode="lines", name="Setpoint", connectgaps=False,
                                 line=dict(color=T["ref"], width=1.5, dash="dot")))
    y = run.V[lo:run.n, c]
    fig.add_trace(go.Scatter(x=at, y=y, mode="lines", name="Reading", line=dict(color=T["line"], width=2)))
    flags = np.any([run.F[f][lo:run.n, j] for f in live.FLAGS], axis=0)
    if flags.any():
        fig.add_trace(go.Scatter(x=[t for t, f in zip(at, flags) if f], y=y[flags], mode="markers", name="Flagged",
                                 marker=dict(color="#2A78D6", size=6)))
    ui.style_fig(fig, height=290)
    if alarm is not None:
        fig.add_vline(x=run.time(alarm.raised), line=dict(color=T["alarm"], width=1.5, dash="dash"))
        fig.add_annotation(x=run.time(alarm.raised), y=1, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"{alarm.aid} raised", font=dict(color=T["alarm"], size=12, family=ui.SANS))
    unit = {"degF": "°F"}.get(run.info[point]["unit"], run.info[point]["unit"])
    fig.update_yaxes(title_text=unit)
    fig.update_xaxes(type="date", tickformat="%a %H:%M", range=[at[0], at[-1] + pd.Timedelta("1h")])
    fig.update_layout(uirevision=point, margin=dict(t=26))
    return fig


# ---------------------------------------------------------------------------
# The agent's look at one alarm
# ---------------------------------------------------------------------------
def investigate(run: live.LiveRun, alarm: live.Alarm, make_model, model_label: str, audit) -> None:
    """Let the review agent look at an alarm with its tools. Advice only."""
    from .agent import guardrails
    from .agent.agents import build_agent
    from .agent.models import explain_error
    from .agent.runner import Runner
    from .agent.tools import Context

    if not (run.episodes["episode_id"] == alarm.episode_id).any():
        alarm.finding = dict(text="The readings behind this alarm are no longer in the recent window. Open sheet 05 "
                                  "to ask about it.", steps=[], model=model_label)
        return
    ctx = Context(run.frame(live.TRIAGE_DAYS), run.episodes, run.calendar, {}, [], {}, run.topology)
    agent = build_agent(ctx, "advise", "live building (synthetic)")
    question = (f"Look at episode {alarm.episode_id} on {alarm.equipment}. What probably happened, and what should "
                "a person check first?")
    try:
        res = Runner(make_model(), ctx, guardrails.ApprovalGate("no"), audit_path=audit).run(agent, question)
        alarm.finding = dict(text=res.final_output, steps=[s.tool for s in res.steps], model=model_label)
    except Exception as exc:  # noqa: BLE001 - a missing key or an API error is shown, not raised
        alarm.finding = dict(text=f"The agent could not look at this. {explain_error(exc)}", steps=[], model=model_label)


def telling_point(a: live.Alarm) -> str:
    """The sensor that shows the problem best. The most-flagged point is often a
    side effect (pump pressure, when the hot water is what went cold)."""
    if a.category not in ("equipment", "performance", "operation"):
        return a.sensor_id
    if a.equipment.startswith("VAV-"):
        return f"{a.equipment}.{'Airflow' if 'airflow' in a.rule else 'ZoneTemp'}"
    if a.equipment.startswith("AHU-"):
        return f"{a.equipment}." + ("SupplyFlow" if a.category == "operation" else
                                    "MAT" if "mixed air" in a.rule else "SAT")
    return {"HW-PLANT": "HW.HWST", "CHW-PLANT": "CHW.CHWST"}.get(a.equipment, a.sensor_id)


def _ask(aid: str) -> None:
    st.session_state["live_ask"] = aid


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
def _ranked(run: live.LiveRun) -> list[live.Alarm]:
    """Active alarms first, the most urgent on top, then the newest."""
    order = {"active": 0, "cleared": 1, "explained": 2}
    return sorted(run.alarms.values(), key=lambda a: (order[a.state], (a.priority or 9) if a.state == "active"
                                                      else 0, -a.raised))


def _alarm_items(run: live.LiveRun) -> tuple[list[dict], int]:
    ranked = _ranked(run)
    out = [dict(aid=a.aid, title=a.label.removesuffix(", needs a person"), state=a.state,
                strong=(a.priority or 9) <= 2,
                where=f"**{place(a.equipment)}** · since {a.start:%a %b %d, %H:%M}") for a in ranked]
    return out[:7], max(0, len(out) - 7)


def _closer_look(run, make_model, model_label, paid, audit) -> None:
    ss = st.session_state
    ids = [a.aid for a in _ranked(run)][:8]
    if not ids:
        ui.show(ui.view_title(0, 3, "A closer look", "Opens when there is an alarm"))
        ui.show(ui.note("Nothing to look at yet. While you wait, this is the outdoor temperature.", label="Quiet"))
        st.plotly_chart(trend(run, "OAT", None), key="live_trend", config={"displayModeBar": False})
        return
    picked = ss.get("live_pick")
    if picked not in run.alarms:
        picked = None
    aid = picked or ids[0]
    if aid not in ids:
        ids.append(aid)
    a = run.alarms[aid]
    ui.show(ui.view_title(0, 3, f"A closer look: {aid}, {place(a.equipment)}",
                          "The sensor that shows it best, over the last two days"))
    st.pills("Alarm", ids, key="live_pick", label_visibility="collapsed",
             help="Pick an alarm. With none picked, the page follows the most urgent one.")
    if ss.get("live_auto") and a.finding is None and (not paid or ss["live_looks"] < MAX_PAID_LOOKS):
        ss["live_looks"] += 1
        investigate(run, a, make_model, model_label, audit)
    left, right = st.columns([7, 5])
    point = telling_point(a) if telling_point(a) in run.scored else "OAT"
    with left:
        st.plotly_chart(trend(run, point, a), key="live_trend", config={"displayModeBar": False})
        ui.show(ui.note(f"`{point}`. The grey band is the usual range for this time of the week, learned from the "
                        "previous four weeks.", label="Read"))
    with right:
        why = a.rule.split(": ", 1)[-1]
        why = why[:1].upper() + why[1:]
        check = a.what_to_check
        if a.category == "unclear":
            why, check = "The readings are unusual, but none of the alarm rules explains them.", \
                "Look at the chart. If it does not settle by itself, check this place in person."
        ui.show(ui.notes([f"**What the app thinks:** {a.label}.", f"**Why:** {why}", f"**What to check:** {check}"]))
        if a.finding:
            with st.expander(f"What the agent said ({a.finding['model']})"):
                st.markdown(a.finding["text"])
                if a.finding["steps"]:
                    st.caption("Looked up: " + ", ".join(dict.fromkeys(a.finding["steps"])).replace("_", " "))
        st.button("Ask the agent again" if a.finding else "Ask the agent to look", key="live_ask_btn",
                  on_click=_ask, args=(aid,), help="Uses paid API credit." if paid else
                  "Uses the free scripted agent. Choose a real model on sheet 05.")
        ui.show(ui.note("A possible explanation, not a diagnosis.", label="Note"))


def _answers(run) -> None:
    ss = st.session_state
    if not ss.get("live_answers"):
        ui.show(ui.view_title(0, 4, "What really happened", "Hidden, so you can judge the alarms first"))
        st.toggle("Show the answers", key="live_answers")
        return
    x = run.exam()
    ui.show(ui.view_title(0, 4, "What really happened", "The hidden problems, compared with the app's alarms"))
    st.toggle("Show the answers", key="live_answers")
    ui.show(ui.tiles([
        dict(label="Problems so far", value=str(x["happened"]), sub="things that really went wrong"),
        dict(label="Noticed", value=f"{x['found']} of {x['happened']}", sub="alarm on the right equipment"),
        dict(label="Named correctly", value=f"{x['right_kind']} of {x['happened']}", sub="and the right kind of problem"),
        dict(label="False alarms", value=str(len(x["false_alarms"])), sub="alarms with no problem behind them"),
    ]))
    if x["rows"]:
        words = {"found": "Noticed", "missed": "Missed", "not seen yet": "Not noticed yet",
                 "seen elsewhere": "Only its effects noticed"}
        st.dataframe(pd.DataFrame([{
            "Started": f"{run.time(r['problem'].start):%a %b %d, %H:%M}",
            "What really happened": live.KINDS[r["problem"].kind].label, "Where": target_name(r["problem"].target),
            "Result": words[r["result"]], "Noticed after": "" if r["hours"] is None else f"{r['hours']:g} h",
            "The app said": r["said"], "Alarm": r["alarm"].aid if r["alarm"] else "",
            "Caused by": "You" if r["problem"].by == "you" else "Surprise"} for r in reversed(x["rows"])]),
            hide_index=True, width="stretch")
    else:
        ui.show(ui.note("Nothing has gone wrong yet.", label="So far"))
    if x["false_alarms"]:
        ui.show(ui.note("; ".join(f"{a.aid} {place(a.equipment)} ({a.label.lower()})" for a in x["false_alarms"][-8:]),
                        label="False alarms"))
    ui.show(ui.note("The app and the agent never see this list. The alarm rules were written for a similar simulated "
                    "building, so a good score here does not show how they would do in a real one.", label="Caveat"))


def _cause_a_problem(run) -> None:
    kinds = {k.label: k for k in live.KINDS.values()}
    c1, c2, c3 = st.columns([3, 4, 2], vertical_alignment="bottom")
    k = kinds[c1.selectbox("What breaks", list(kinds), key="live_kind")]
    target = c2.selectbox("Where", k.targets, format_func=target_name, key=f"live_target_{k.key}")
    if c3.button("Break it now", width="stretch"):
        p = run.add_problem(k.key, target)
        st.toast(f"{k.label}: {target_name(target)}. Now watch whether the app notices." if p else
                 "That equipment already has a problem. Pick another place.")
    oat = _latest(run, "OAT")
    hint = {"stuck_valve": oat < 68 and f"It is {oat:.0f} °F outside, so little cooling is needed. This may stay "
            "hidden until it warms up.",
            "boiler_failure": oat > 48 and f"It is {oat:.0f} °F outside, so one boiler can cope. This may stay hidden "
            "until it gets cold.",
            "stuck_damper": "A closed damper shows only while the building is open and the room needs air.",
            "sensor_drift": "This starts tiny, about 0.1 °F per hour. Expect a day or more before it shows.",
            "stuck_sensor": "The app waits for 48 identical readings (12 hours) before it calls a sensor frozen."}
    if hint.get(k.key):
        ui.show(ui.note(hint[k.key], label="Good to know"))


def _save(run) -> None:
    ss = st.session_state
    ui.show(ui.note(f"This is building number **{ss['live_seed']}**. The same number always gives the same weather, "
                    "noise and surprises, so a run can be repeated. Problems you caused yourself are listed in the "
                    "answers file.", label="Repeat"))
    c1, c2, c3 = st.columns([2, 3, 3], vertical_alignment="bottom")
    if c1.button("Prepare the files", width="stretch", disabled=run.live_steps < 1):
        x = run.exam()
        ss["live_files"] = (run.now, run.export_readings().to_csv(index=False).encode(), pd.DataFrame([dict(
            building_number=run.seed, problem=r["problem"].pid, kind=r["problem"].kind, target=r["problem"].target,
            start=run.time(r["problem"].start), end=run.time(r["problem"].end), caused_by=r["problem"].by,
            result=r["result"], hours_to_notice=r["hours"], app_said=r["said"]) for r in x["rows"]]).to_csv(
            index=False).encode())
    if ss.get("live_files"):
        at, readings, answers = ss["live_files"]
        c2.download_button("Readings (CSV)", readings, f"live_building_{run.seed}_readings.csv", "text/csv",
                           width="stretch", help="Can be loaded again with Upload CSV.")
        c3.download_button("Answers (CSV)", answers, f"live_building_{run.seed}_answers.csv", "text/csv",
                           width="stretch")
        ui.show(ui.note(f"Up to {at:%a %b %d, %H:%M}.", label="Files"))


def _answer_request(run, make_model, model_label, audit) -> None:
    """The person pressed "Ask the agent to look"."""
    aid = st.session_state.pop("live_ask", None)
    if aid in run.alarms:
        with st.spinner("The agent is looking…"):
            investigate(run, run.alarms[aid], make_model, model_label, audit)


def _agent_box(model_label: str, paid: bool) -> None:
    with st.expander("The agent", expanded=False):
        st.toggle("The agent looks at the alarm on screen by itself", key="live_auto")
        ui.show(ui.note(f"Model: **{model_label}**, chosen on sheet 05. " + (
            f"Every look uses paid API credit; at most {MAX_PAID_LOOKS} automatic looks per building." if paid else
            "This one is a script that follows fixed steps and is free. It does not understand language."),
            label="Model"))


def _sheet_body(run, model, make_model, model_label, paid, audit,
                quiet="No alarms yet. The first surprise happens within the first day.") -> None:
    """Building, alarms, a closer look and the answers: the same in both modes."""
    with ui.pair("live_a"):
        left, right = st.columns([7, 5])
    with left:
        with ui.card("v01"):
            ui.show(ui.view_title(0, 1, "The building now", "Imaginary three-floor office · temperatures in °F"))
            st.plotly_chart(building(run, model), key="live_building", config={"displayModeBar": False})
            ui.show(ui.note("Red with an alarm number: something may be wrong there. Pale red: look when "
                            "convenient. Blue dot: flagged in the last hour.", label="Read"))
    with right:
        with ui.card("v02"):
            items, more = _alarm_items(run)
            ui.show(ui.view_title(0, 2, "Alarms", "What the app noticed on its own · most urgent first"))
            if items:
                ui.show(ui.alarm_rows(items))
                if more:
                    ui.show(ui.note(f"{more} older alarm(s) not shown.", label="More"))
                ui.show(ui.note("**Quiet now** means no new flags; the problem may still be there. **Explained** "
                                "means a later look found a normal reason.", label="Read"))
            else:
                ui.show(ui.note(quiet, label="Quiet"))
    with ui.card("v03"):
        _closer_look(run, make_model, model_label, paid, audit)
    with ui.card("v04"):
        _answers(run)


def render(make_model, model_label: str, paid: bool, audit) -> None:
    """Draw sheet 00. ``make_model`` returns the agent's model chosen on sheet 05."""
    ss = st.session_state
    _, _, title, purpose = ui.LIVE_SHEET
    # Streamlit fades a part of the page while it redraws; once a second that flickers.
    ui.show('<style>[data-stale="true"]{opacity:1 !important;transition:none !important}</style>'
            + ui.sheet_header(0, title, purpose))
    run = get_run()
    ss.setdefault("live_playing", True)
    ss.setdefault("live_speed", next(iter(SPEEDS)))
    if ss.get("live_paid") != paid:             # never carry automatic looks over to a paid model
        ss["live_paid"], ss["live_auto"] = paid, not paid
    playing = ss["live_playing"]
    if ss.get("live_skip"):
        steps = ss.pop("live_skip")
        bar = st.progress(0.0, "Time is passing…")
        for i in range(steps // 4):
            run.advance(4)
            bar.progress((i + 1) / (steps // 4), f"{run.now:%A %b %d, %H:%M}")
        bar.empty()
    ss["live_tick"] = time.monotonic()

    with ui.keyed("live_controls"):
        c = st.columns([2, 3, 2, 2, 2], vertical_alignment="bottom")
        c[0].button("❚❚ Pause" if playing else "▶ Run", on_click=_toggle, type="primary", width="stretch")
        c[1].select_slider("Speed", list(SPEEDS), key="live_speed")
        c[2].button("Skip 6 hours", on_click=_skip, args=(6 * live.STEPS_PER_HOUR,), width="stretch")
        c[3].button("Skip 1 day", on_click=_skip, args=(live.STEPS_PER_DAY,), width="stretch",
                    help="Takes about 10 seconds.")
        c[4].button("New building", on_click=_restart, args=(int(ss["live_seed"]) + 1,), width="stretch",
                    help="Another building number: other weather, other surprises.")

    model = layout_mod.load_layout(layout_mod.SYSTEM_LAYOUT_PATH)

    def frame() -> None:
        # Time passes with the clock on the wall, not with redraws: picking an
        # alarm redraws the page but does not make the building run faster.
        gap = time.monotonic() - ss["live_tick"]
        if ss["live_playing"] and gap >= 0.9:
            ss["live_tick"] = time.monotonic()
            for a in run.advance(SPEEDS[ss["live_speed"]]):
                if a.priority is not None and a.priority <= 2:
                    st.toast(f"{a.aid}: {a.label}, {place(a.equipment)}")
        _answer_request(run, make_model, model_label, audit)
        active = [a for a in run.alarms.values() if a.state == "active"]
        i = run.n - 1
        days = run.live_steps / live.STEPS_PER_DAY
        ui.show(ui.tiles([
            dict(label="Building clock", value=f"{run.now:%a %H:%M}", sub=f"{run.now:%B %d}. " + (
                "Running." if ss["live_playing"] else "Paused.")),
            dict(label="Building is", value="Open" if run.is_occupied(i) else "Closed",
                 sub=run.note(i)[:1].upper() + run.note(i)[1:] or "Ordinary day"),
            dict(label="Outside", value=f"{_latest(run, 'OAT'):.0f}", unit="°F", sub="Simulated weather"),
            dict(label="Active alarms", value=str(len(active)),
                 sub=f"{sum((a.priority or 9) <= 2 for a in active)} need a look soon"),
            dict(label="Live so far", value=f"{days:.1f}", unit="days",
                 sub=f"{run.live_steps * len(run.points):,} new readings"),
        ]))
        _sheet_body(run, model, make_model, model_label, paid, audit)

    st.fragment(frame, run_every=1.0 if playing else None)()

    with ui.card("v05"):
        ui.show(ui.view_title(0, 5, "Your turn", "Break something yourself, or save this run"))
        with st.expander("Cause a problem", expanded=False):
            _cause_a_problem(run)
        with st.expander("Repeat or save this run", expanded=False):
            _save(run)
            n = st.number_input("Go to building number", 1, 9999, int(ss["live_seed"]), key="live_goto")
            st.button("Start this building from the beginning", on_click=_restart, args=(int(n),))
        _agent_box(model_label, paid)
    ui.show(ui.note("Simulated data. No real building is connected, and time runs faster than a real clock. The "
                    "building waits while you are on another sheet. Nothing here is added to the saved record.",
                    label="Synthetic"))


# ---------------------------------------------------------------------------
# Real time
# ---------------------------------------------------------------------------
def _span(steps: int) -> str:
    hours = steps / live.STEPS_PER_HOUR
    return f"{hours / 24:.1f} days" if hours >= 48 else f"{hours:g} hours" if hours != 1 else "1 hour"


def _record_box(run: live.RecordRun) -> None:
    ss, rec = st.session_state, _record()
    ui.show(ui.view_title(0, 5, "The saved record", "Where the readings are kept"))
    ui.show(ui.notes([
        f"**Kept on GitHub:** once a day GitHub adds the new readings to "
        f"`data/synthetic_history/readings_{run.now:%Y-%m}.csv`. A new month gets a new file.",
        "**On this page:** the newest readings are calculated while the page is open, so they can be ahead "
        "of GitHub by up to a day.",
        "**Excel:** download a copy to look at it. Changing the copy changes nothing in the app."]))
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    if c1.button("Prepare a download of the last 7 days", width="stretch"):
        d = rec.table(run.now - pd.Timedelta(days=7) + record.STEP, run.now)
        ss["record_file"] = (run.now, d.sort_values("timestamp", kind="stable").to_csv(index=False).encode())
    if ss.get("record_file"):
        at, data = ss["record_file"]
        c2.download_button("Readings (CSV)", data, f"building_{at:%Y-%m-%d_%H%M}_last_7_days.csv", "text/csv",
                           width="stretch")


def render_record(make_model, model_label: str, paid: bool, audit) -> None:
    """Draw sheet 00 in real time."""
    ss = st.session_state
    _, _, title, _ = ui.LIVE_SHEET
    ui.show('<style>[data-stale="true"]{opacity:1 !important;transition:none !important}</style>'
            + ui.sheet_header(0, title, "The imaginary building on the real clock: one new reading per point every "
                                        "15 minutes. What was missed while the app was closed is filled in."))
    if ss.get("live_paid") != paid:             # never carry automatic looks over to a paid model
        ss["live_paid"], ss["live_auto"] = paid, not paid
    get_record_run()
    model = layout_mod.load_layout(layout_mod.SYSTEM_LAYOUT_PATH)

    def frame() -> None:
        run = get_record_run()
        _answer_request(run, make_model, model_label, audit)
        if ss.get("record_trouble"):
            st.warning(ss["record_trouble"])
        gap = ss.get("record_gap")
        if gap:
            ui.show(ui.note(f"This visit added **{gap.steps:,} reading{'s' if gap.steps != 1 else ''} per point** "
                            f"({_span(gap.steps)}), from {gap.first:%b %d, %H:%M} to {gap.last:%b %d, %H:%M}"
                            + (f", to `{'`, `'.join(gap.files)}`." if len(gap.files) in (1, 2) else
                               f", to {len(gap.files)} monthly files." if gap.files else "."), label="Filled in"))
        else:
            ui.show(ui.note("The record was already up to date.", label="Filled in"))
        active = [a for a in run.alarms.values() if a.state == "active"]
        i, since = run.n - 1, (run.now - _record().basepoint) / record.STEP + 1
        note = run.note(i)
        ui.show(ui.tiles([
            dict(label="Newest reading", value=f"{run.now:%a %H:%M}",
                 sub=f"{run.now:%B %d, %Y}. Next at {run.now + record.STEP:%H:%M}"),
            dict(label="Building is", value="Open" if run.is_occupied(i) else "Closed",
                 sub=note[:1].upper() + note[1:] or "Ordinary day"),
            dict(label="Outside", value=f"{_latest(run, 'OAT'):.0f}", unit="°F", sub="Simulated weather"),
            dict(label="Active alarms", value=str(len(active)),
                 sub=f"{sum((a.priority or 9) <= 2 for a in active)} need a look soon"),
            dict(label="Since Dec 23, 2026", value=f"{since / live.STEPS_PER_DAY:.1f}", unit="days",
                 sub=f"{int(since) * len(run.points):,} readings added to the saved year"),
        ]))
        _sheet_body(run, model, make_model, model_label, paid, audit, quiet="Nothing unusual in the last seven days.")

    st.fragment(frame, run_every=20.0)()

    with ui.card("v05"):
        _record_box(ss["record_run"])
        _agent_box(model_label, paid)
    ui.show(ui.note(f"Simulated data; no real building is connected. Times are US Central standard time all year. "
                    f"Alarms cover the last {LOOK_BACK_DAYS} days. To watch time fly, choose the fast demo on the "
                    "left.", label="Synthetic"))

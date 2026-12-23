"""Spatially Aware HVAC Anomaly Detection — Streamlit dashboard.

Run from the project root:

    streamlit run app.py

An "anomaly" here is an unusual data pattern — not proof of equipment
failure, and not a diagnosis of its cause (proposal §1, §9).
"""

from __future__ import annotations

import inspect
import io
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# An update can replace the files while the app keeps running (Streamlit Cloud
# does this). Python would go on using the old modules, so drop them when a file
# in src/ has changed.
_stamp = max(p.stat().st_mtime for p in (Path(__file__).parent / "src").rglob("*.py"))
if "src" in sys.modules and getattr(sys.modules["src"], "loaded_stamp", None) != _stamp:
    for _name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[_name]
import src  # noqa: E402

src.loaded_stamp = _stamp

from src import data_loader, explain, preprocessing, validation
from src import diagram, explainers, ui
from src import layout as layout_mod
from src import live as live_mod
from src import live_page
from src import pipeline as pipeline_mod
from src import seasonal as seasonal_mod
from src.agent import guardrails as agent_guard
from src.agent import system as agent_system
from src.agent import triage as agent_triage
from src.agent.agents import AUTHORITY_MEANING, build_agent
from src.agent.runner import Runner as AgentRunner
from src.agent.tools import Context as AgentContext
from src.agent.tools import make_tools as agent_tools

# ---------------------------------------------------------------------------
# Visual tokens. The interface is a "drawing set" (see src/ui.py): neutral
# paper and ink everywhere, and one color per detection step that appears
# only on flagged data. A step keeps its color on every sheet.
# ---------------------------------------------------------------------------
T = ui.T
C = {
    "surface": T["surface"],
    "ink": T["ink"],
    "ink2": T["ink2"],
    "muted": T["muted"],
    "grid": T["grid"],
    "axis": T["rule2"],
    "value": T["line"],                    # measurement trace (ink, not color)
    "ref": T["ref"],                       # setpoints and reference lines
    "flatline": ui.STEP["constant"].color,  # step 1
    "seasonal": ui.STEP["seasonal"].color,  # step 2
    "baseline": ui.STEP["zscore"].color,    # step 3
    "iforest": ui.STEP["iforest"].color,    # step 4
    "both": T["ink2"],                     # agreement between steps: neutral
}
FLAG_COLS = [s.flag for s in ui.STEPS]

PROJECT = "Spatially aware HVAC anomaly detection"
TAGLINE = ("Spot unusual sensor behavior across your buildings and see "
           "exactly where it happened.")
DISCLAIMER = ("Flags point to readings worth a closer look. They don't "
              "confirm an equipment fault or its cause.")

_ICON = Path(__file__).parent / "static" / "favicon.png"
st.set_page_config(page_title="SpatialBAS · HVAC anomaly detection",
                   layout="wide",
                   page_icon=str(_ICON) if _ICON.exists() else None)
ui.inject()

# The title block sits above everything; it is filled in once the data,
# the filters and the open sheet are known.
masthead_slot = st.container()
MAST = {"data": "No data loaded", "period": "—", "sensors": "—",
        "synthetic": False}


def fill_masthead(sheet: int | None = None) -> None:
    ui.show(ui.masthead(PROJECT, MAST["data"], MAST["period"],
                        MAST["sensors"], "**Flag = review recommended.** "
                        "Not a confirmed fault or a diagnosis of its cause.",
                        sheet=sheet, synthetic=MAST["synthetic"]),
            masthead_slot)


def halt() -> None:
    """Stop the run early, still showing the title block."""
    fill_masthead()
    st.stop()


def base_layout(fig: go.Figure, height: int = 360,
                legend: bool = True) -> go.Figure:
    return ui.style_fig(fig, height=height, legend=legend)


def chart(fig: go.Figure, **kwargs) -> None:
    """A static chart (no toolbar); zoomable charts call st.plotly_chart."""
    st.plotly_chart(fig, config={"displayModeBar": False}, **kwargs)


def html_frame(markup: str, fallback_height: int = 700) -> None:
    """Embed a self-contained HTML document (the explainer players)."""
    if hasattr(st, "iframe"):
        try:
            st.iframe(markup, height="content")
            return
        except Exception:  # noqa: BLE001 — older signature: fall through
            pass
    import streamlit.components.v1 as components

    components.html(markup, height=fallback_height, scrolling=False)


# ---------------------------------------------------------------------------
# Cached pipeline
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading dataset…")
def cached_load(file_bytes: bytes | None, mapping_items: tuple | None, sample: str = "system"):
    if file_bytes is None:
        return data_loader.load_system_sample() if sample == "system" else data_loader.load_sample()
    mapping = dict(mapping_items) if mapping_items else None
    return data_loader.load_csv(file_bytes, column_map=mapping)


@st.cache_data(show_spinner="Running anomaly detection…")
def cached_pipeline(df: pd.DataFrame, window: int, min_periods: int,
                    z_threshold: float, contamination: float,
                    n_estimators: int, features: tuple[str, ...],
                    seasonal_threshold: float = 4.0,
                    harmonics_per_day: int = 3):
    # Layered order: constant window -> seasonal baseline -> rolling z-score
    # on the leftovers -> Isolation Forest (see src/pipeline.py).
    res = pipeline_mod.run(
        df, window=window, min_periods=min_periods, z_threshold=z_threshold,
        seasonal_threshold=seasonal_threshold,
        harmonics_per_day=harmonics_per_day, contamination=contamination,
        n_estimators=n_estimators, features=list(features))
    return {
        "df": res.df,
        "prep_log": res.prep_log,
        "notes": res.notes,
        "counts": res.counts,
        "iforest": {"features": res.features},
    }


@st.cache_data(show_spinner="Preparing the explainers…")
def cached_explainers():
    return explainers.build_payloads()


# ---------------------------------------------------------------------------
# Sidebar: data source, mapping, filters, parameters
# ---------------------------------------------------------------------------
ui.show(ui.side_brand(), st.sidebar)
if (st.get_option("theme.primaryColor") or "").upper() != T["cobalt"]:
    st.sidebar.caption("Theme file not loaded. Start the app from the "
                       "project folder (`streamlit run app.py`) so "
                       "`.streamlit/config.toml` is found.")
ui.show(ui.side_label("Data source"), st.sidebar)
RECORD_SOURCE = "Live building (real time)"
LIVE_SOURCE = "Fast demo (simulated clock)"
SYSTEM_SAMPLE = "HVAC system simulation (bundled)"
SIMPLE_SAMPLE = "Simple temperature sample (bundled)"
source = st.sidebar.radio(
    "Data source",
    [RECORD_SOURCE, LIVE_SOURCE, SYSTEM_SAMPLE, SIMPLE_SAMPLE, "Upload CSV"],
    label_visibility="collapsed",
)
SAMPLE_KEY = "system" if source == SYSTEM_SAMPLE else "simple"
LIVE = source in (RECORD_SOURCE, LIVE_SOURCE)
if source == RECORD_SOURCE:
    st.sidebar.caption("An imaginary three-floor office on the real clock: one new "
                       "reading per point every 15 minutes, saved in the app's "
                       "folder. Simulated, not a real building.")
elif source == LIVE_SOURCE:
    st.sidebar.caption("An imaginary three-floor office that keeps running: "
                       "new readings arrive every second and problems happen "
                       "at random. Simulated, not a real building.")
elif source == SYSTEM_SAMPLE:
    st.sidebar.caption("Simulated plant-to-zone HVAC system of an invented "
                       "three-floor office: boilers, chiller, two air "
                       "handlers, nine VAV boxes, 78 points, with planted "
                       "faults. For demonstration only (see data/README.md).")
elif source == SIMPLE_SAMPLE:
    st.sidebar.caption("Synthetic temperature readings with planted "
                       "anomalies, for demonstration only. Not a real "
                       "building (see data/README.md).")

# ---------------------------------------------------------------------------
# Sheets (tabs). Only the open sheet is drawn, so the app stays quick and the
# title block can show which sheet is open. Older Streamlit versions fall
# back to ordinary tabs that draw everything.
# ---------------------------------------------------------------------------
LAZY = "on_change" in inspect.signature(st.tabs).parameters
OPEN_SHEETS = ((ui.LIVE_SHEET,) if LIVE else ()) + (ui.SHEETS if LAZY or not LIVE else ())
LABELS = [f"`{n:02d}` {tab}" for n, tab, _, _ in OPEN_SHEETS]
NUMBER = dict(zip(LABELS, (n for n, _, _, _ in OPEN_SHEETS)))
LABEL_OF = {n: label for label, n in NUMBER.items()}
TITLE = {n: title for n, _, title, _ in ui.SHEETS}
PURPOSE = {n: purpose for n, _, _, purpose in ui.SHEETS}
if st.session_state.get("sheet") not in LABELS:
    st.session_state.pop("sheet", None)        # that sheet belongs to another data source

# ---------------------------------------------------------------------------
# Agent model: chosen on sheet 05, also used by the live building
# ---------------------------------------------------------------------------
AGENT_MODELS = {"Offline (scripted, no key)": "offline", "OpenAI": "openai",
                "Claude (Anthropic)": "anthropic"}
OPENAI_CHOICES = {"gpt-6.2-sol": "GPT-6.2 Sol: lower cost", "gpt-6.3-astra": "GPT-6.3 Astra: strongest, 4 times the price"}
AGENT_AUDIT = Path(__file__).parent / "outputs" / "agent_audit_log.jsonl"
for _key in ("agent_model", "agent_model_name", "agent_openai_model", "agent_authority", "agent_use_cal",
             "agent_key_openai", "agent_key_anthropic", "agent_limit", "live_auto", "live_speed"):
    # A widget on a sheet that is not drawn would forget its value.
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]


def _agent_model(ss):
    from src.agent.models import make_model
    name = AGENT_MODELS[ss.get("agent_model", next(iter(AGENT_MODELS)))]
    key = (ss.get(f"agent_key_{name}") or "").strip() or None      # each company gets only its own key
    chosen = ss.get("agent_openai_model" if name == "openai" else "agent_model_name")
    return make_model(name, key, chosen or None, _ledger(ss), ss.get("agent_limit", 1.0))


def _ledger(ss) -> dict:
    from src.agent.models import new_ledger
    return ss.setdefault("agent_ledger", new_ledger())


def _check_key() -> None:
    from src.agent.models import explain_error
    ss = st.session_state
    try:
        _agent_model(ss).check()
        ss["agent_key_result"] = (True, "The key works. You can ask the agent now.")
    except Exception as exc:  # noqa: BLE001 - shown on the sheet
        ss["agent_key_result"] = (False, explain_error(exc))


if LIVE and st.session_state.get("sheet", LABELS[0]) == LABELS[0]:
    # Sheet 00 runs on its own clock. The batch analysis below is skipped, so
    # the page can redraw every second.
    MAST.update(data="Live building" if source == RECORD_SOURCE else
                f"Fast demo, building {st.session_state.get('live_seed', 1)}", synthetic=True, period="Live",
                sensors="48 of 48")
    if LAZY:
        live_tab = st.tabs(LABELS, key="sheet", on_change="rerun")[0]
    else:
        live_tab = st.container()              # no lazy tabs: this version shows sheet 00 alone
    fill_masthead(0)
    _choice = st.session_state.get("agent_model", next(iter(AGENT_MODELS)))
    with live_tab:
        (live_page.render_record if source == RECORD_SOURCE else live_page.render)(
            lambda: _agent_model(st.session_state), _choice, AGENT_MODELS[_choice] != "offline", AGENT_AUDIT)
    st.stop()

file_bytes = None
mapping_items = None
if source == "Upload CSV":
    uploaded = st.sidebar.file_uploader("CSV file", type=["csv"])
    if uploaded is None:
        ui.show(ui.sheet_header(
            0, "Waiting for a file",
            "Upload a CSV with at least a timestamp, a sensor identifier and "
            "a numeric measurement column, or switch back to the bundled "
            "synthetic sample in the sidebar."))
        halt()
    MAST["data"] = uploaded.name
    file_bytes = uploaded.getvalue()
    try:
        header = pd.read_csv(io.BytesIO(file_bytes), nrows=0)
    except Exception as exc:  # noqa: BLE001 — surfaced to the user
        st.error(f"Could not read that file as CSV: {exc}")
        halt()
    cols = [str(c).strip() for c in header.columns]
    suggested = data_loader.detect_columns(cols)
    NONE = "(not present)"
    with st.sidebar.expander("Column mapping", expanded=True):
        st.caption("Map your file's columns to the fields the app expects. "
                   "Suggestions are pre-selected — correct them if wrong.")
        mapping = {}
        for field in data_loader.CANONICAL_FIELDS:
            required = field in data_loader.REQUIRED_FIELDS
            options = ([*cols] if required else [NONE, *cols])
            default = suggested.get(field)
            index = options.index(default) if default in options else 0
            choice = st.selectbox(
                field + (" *" if required else ""),
                options, index=index, key=f"map_{field}",
            )
            mapping[field] = None if choice == NONE else choice
    mapping_items = tuple(sorted((k, v) for k, v in mapping.items() if v))

if LIVE:
    MAST["synthetic"] = True
    if source == RECORD_SOURCE:
        LIVE_RUN = live_page.get_record_run()
        MAST["data"] = "Live building"
        st.sidebar.caption(f"Newest reading: **{LIVE_RUN.now:%a %b %d, %H:%M}**. "
                           "These sheets show the last seven days of the record.")
    else:
        LIVE_RUN = live_page.get_run()
        MAST["data"] = f"Fast demo, building {LIVE_RUN.seed}"
        st.sidebar.caption(f"Waiting at **{LIVE_RUN.now:%a %b %d, %H:%M}**. These "
                           "sheets show its last seven days; go back to sheet 00 "
                           "to let it run.")
elif source != "Upload CSV":
    MAST["data"] = "HVAC system sample" if source == SYSTEM_SAMPLE else "Sample dataset"
    MAST["synthetic"] = True

try:
    raw = (LIVE_RUN.frame(7).sort_values(["sensor_id", "timestamp"], ignore_index=True) if LIVE
           else cached_load(file_bytes, mapping_items, SAMPLE_KEY))
except FileNotFoundError as exc:
    st.error(str(exc))
    halt()
except ValueError as exc:
    st.error(f"Could not load the dataset: {exc}")
    halt()

report = validation.validate(raw)
if not report.ok:
    st.error("This dataset cannot be analyzed as-is:")
    for issue in report.sorted_issues():
        if issue.severity == "error":
            st.error(f"**{issue.code}** — {issue.message}")
        else:
            st.warning(issue.message)
    halt()

# ---- time & location filters (proposal §7) --------------------------------
filtered = raw.dropna(subset=["timestamp"]).copy()

# Time period: always visible, because the building model cannot choose it.
tmin = filtered["timestamp"].min().date()
tmax = filtered["timestamp"].max().date()
if tmin < tmax:
    ui.show(ui.side_label("Time period"), st.sidebar)
    start, end = st.sidebar.slider(
        "Dates to analyze", min_value=tmin, max_value=tmax,
        value=(tmin, tmax), format="MMM D", key="f_dates",
        label_visibility="collapsed",
    )
    n_days = (end - start).days + 1
    st.sidebar.caption(f"{start:%b %d} – {end:%b %d} · {n_days} day"
                       f"{'s' if n_days != 1 else ''}")
    filtered = filtered[
        (filtered["timestamp"].dt.date >= start)
        & (filtered["timestamp"].dt.date <= end)
    ]

# Location: optional now that sensors are picked on the building model.
# Each row narrows the next; nothing selected in a row means "all".
LOC_FIELDS = (("building", "Building", "{}"), ("floor", "Floor", "Floor {}"),
              ("zone", "Zone / room", "{}"))
LOC_KEYS = [f"f_{f}" for f, _, _ in LOC_FIELDS] + ["f_sensor"]


def _clear_location():
    for k in LOC_KEYS:
        st.session_state[k] = []


all_sensor_count = filtered["sensor_id"].nunique()
active = sum(bool(st.session_state.get(k)) for k in LOC_KEYS)
ui.show(ui.side_label("Location"), st.sidebar)
# The expander's label stays fixed: a changing label would reopen it closed
# after every tap.
loc_box = st.sidebar.expander("Location filters", expanded=False)
with loc_box:
    st.caption("Tap to narrow the analysis. Nothing selected in a row "
               "means all of it. Tip: you can also click a sensor on the "
               "building model on sheet 03.")
    for field, label, fmt in LOC_FIELDS:
        if field not in filtered.columns or not filtered[field].notna().any():
            continue
        values = sorted(filtered[field].dropna().astype(str).unique(),
                        key=lambda v: (not v.replace(".", "").isdigit(), v))
        key = f"f_{field}"
        # Drop choices that an earlier row has ruled out.
        if key in st.session_state:
            st.session_state[key] = [v for v in st.session_state[key]
                                     if v in values]
        if len(values) < 2:
            continue
        chosen = st.pills(label, values, selection_mode="multi", key=key,
                          format_func=fmt.format)
        if chosen:
            filtered = filtered[filtered[field].astype(str).isin(chosen)]

    sensor_values = sorted(filtered["sensor_id"].dropna().astype(str).unique())
    if "f_sensor" in st.session_state:
        st.session_state["f_sensor"] = [v for v in st.session_state["f_sensor"]
                                        if v in sensor_values]
    if len(sensor_values) > 1:
        if len(sensor_values) <= 30:
            chosen = st.pills("Sensors", sensor_values, selection_mode="multi",
                              key="f_sensor")
        else:
            chosen = st.multiselect("Sensors", sensor_values, key="f_sensor",
                                    placeholder="All sensors — type to pick")
        if chosen:
            filtered = filtered[filtered["sensor_id"].astype(str).isin(chosen)]

    st.button("Clear location filters", on_click=_clear_location,
              disabled=not active, width="stretch")

shown = filtered["sensor_id"].nunique()
st.sidebar.caption(
    f"Analyzing **all {all_sensor_count} sensors**." if shown == all_sensor_count
    else f"Analyzing **{shown} of {all_sensor_count} sensors** "
         f"({active} filter{'s' if active != 1 else ''} on).")

MAST["sensors"] = f"{shown} of {all_sensor_count}"
if not filtered.empty:
    _p0, _p1 = filtered["timestamp"].min(), filtered["timestamp"].max()
    MAST["period"] = (f"{_p0:%b %d} – {_p1:%b %d, %Y}" if _p0.year == _p1.year
                      else f"{_p0:%b %d, %Y} – {_p1:%b %d, %Y}")

if LIVE:
    # Each reading was judged once, when it arrived, so there is nothing to
    # re-tune afterwards. These are the settings it was judged with.
    window, min_periods, harmonics_per_day = live_mod.WINDOW, 12, seasonal_mod.DEFAULT_HARMONICS_PER_DAY
    z_threshold, seasonal_threshold = live_mod.Z_THRESHOLD, live_mod.SEASONAL_THRESHOLD
    contamination, n_estimators = live_mod.CONTAMINATION, live_mod.TREES
else:
    ui.show(ui.side_label("Settings"), st.sidebar)
    # ---- method parameters (documented assumptions, proposal §6.4) -------------
    with st.sidebar.expander("Method parameters", expanded=False):
        st.caption("Thresholds are configurable assumptions, not universal HVAC "
                   "fault limits. Try a few values before trusting any single "
                   "setting.")
        window = st.slider("Rolling window (observations)", 12, 288, 48, step=12,
                           help="History each observation is compared against. "
                                "At a 10-minute interval, 48 obs = 8 hours.")
        z_threshold = st.slider("Baseline |z| threshold", 2.0, 6.0, 4.0, step=0.25)
        seasonal_threshold = st.slider(
            "Seasonal |z| threshold", 2.0, 6.0, 4.0, step=0.25,
            help="How far, in robust spreads, a reading must sit from its usual "
                 "value for that time of the week to be flagged.")
        contamination = st.select_slider(
            "Isolation Forest contamination",
            options=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1], value=0.01,
            help="Share of observations the model flags. The true anomaly "
                 "prevalence is unknown — this is not a fault rate.")
        n_estimators = st.select_slider("Trees", options=[100, 200, 300, 500],
                                        value=200)

    # Rarely changed: kept out of the main settings so they stay simple.
    with st.sidebar.expander("Advanced", expanded=False):
        min_periods = st.slider(
            "Minimum history (readings)", 4, 48, 12,
            help="How many earlier readings a sensor needs before the app judges "
                 "a new one. With too few, the average and spread are unreliable "
                 "and normal readings get flagged. Earlier readings are shown but "
                 "not scored (never filled in). 12 readings = 2 hours at 10-minute "
                 "spacing.")
        st.caption("The default works for 10-minute data. Lower starts scoring "
                   "sooner but risks false alarms at the start of each sensor's "
                   "data; higher is safer but leaves more readings unscored.")
        harmonics_per_day = st.slider(
            "Seasonal detail (harmonics per day)", 1, 8, 3,
            help="How sharp a daily shape the routine can draw. 3 means cycles "
                 "down to 8 hours; higher follows sharper schedule switches but "
                 "can start to fit noise.")

if filtered.empty:
    st.warning("No observations match the current filters.")
    halt()

if LIVE:
    features = list(preprocessing.CANDIDATE_FEATURES)
    result = {"df": filtered.reset_index(drop=True), "prep_log": [], "notes": [
        "Live building: every reading was judged when it arrived, using only the four weeks before it."],
        "counts": {k: int(filtered[c].sum()) for k, c in (
            ("constant", "flatline_flag"), ("seasonal", "seasonal_flag"), ("zscore", "baseline_flag"),
            ("iforest", "if_flag"))}, "iforest": {"features": features}}
else:
    # Probe a slice of every stream so per-stream features (e.g. setpoint
    # deviation) are offered whenever any sensor supports them.
    probe_rows = filtered.groupby("sensor_id", sort=False).head(200)
    probe = preprocessing.build_features(
        preprocessing.prepare(probe_rows).df, window=window,
        min_periods=min_periods)
    # The leftover only exists after the seasonal step, so the probe cannot
    # see it; it is always offered.
    _probe_feats = set(preprocessing.available_features(probe)) | {"seasonal_resid"}
    feature_options = [f for f in preprocessing.CANDIDATE_FEATURES
                       if f in _probe_feats]
    default_feats = list(feature_options)
    with st.sidebar.expander("Isolation Forest features", expanded=False):
        features = st.multiselect("Features", feature_options,
                                  default=default_feats,
                                  help="Only features present in this dataset are "
                                       "offered (proposal §6.3).")
    if not features:
        st.warning("Select at least one Isolation Forest feature.")
        halt()

    result = cached_pipeline(filtered, window, min_periods, z_threshold,
                             contamination, n_estimators, tuple(features),
                             seasonal_threshold, harmonics_per_day)
df = result["df"]
unit = ""
if "unit" in df.columns and df["unit"].notna().any():
    units = df["unit"].dropna().astype(str).unique()
    unit = units[0] if len(units) == 1 else ""

# ---------------------------------------------------------------------------
# Facts shared by several sheets
# ---------------------------------------------------------------------------
is_sample = source != "Upload CSV"
sensors = sorted(df["sensor_id"].astype(str).unique())
FLAGS = df[FLAG_COLS].fillna(False).astype(bool)
any_flag = FLAGS.any(axis=1)
steps_per_reading = FLAGS.sum(axis=1)
flags_by_sensor = any_flag.groupby(df["sensor_id"]).sum().astype(int)
step_flags_by_sensor = FLAGS.groupby(df["sensor_id"]).sum().astype(int)


def _locations(frame: pd.DataFrame) -> dict[str, str]:
    """sensor id -> "BLDG-A › Floor 1 › A1-01" from the identifiers in the data."""
    cols = [c for c in ("building", "floor", "zone") if c in frame.columns]
    out: dict[str, str] = {}
    if not cols:
        return out
    first = frame.drop_duplicates("sensor_id").set_index("sensor_id")[cols]
    for sid, row in first.iterrows():
        bits = [(f"Floor {row[c]}" if c == "floor" else str(row[c]))
                for c in cols if pd.notna(row[c]) and str(row[c]).strip()]
        out[str(sid)] = " › ".join(bits)
    return out


LOCS = _locations(df)
# ---------------------------------------------------------------------------
# Sheets (tabs). Only the open sheet is drawn, so the app stays quick and the
# title block can show which sheet is open. Older Streamlit versions fall
# back to ordinary tabs that draw everything.
# ---------------------------------------------------------------------------
# A widget on a sheet that is not drawn would forget its value; writing the
# value back keeps it for the next visit.
for _key in ("plot_sensor", "how_method2", "how_sensor", "flag_methods",
             "agent_model", "agent_model_name", "agent_openai_model", "agent_authority", "agent_use_cal",
             "agent_key_openai", "agent_key_anthropic", "agent_limit", "agent_cats"):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]
for _key in ("plot_sensor", "how_sensor"):
    if st.session_state.get(_key) not in sensors:
        st.session_state.pop(_key, None)
# A zoom left over from other data or another period no longer applies.
if st.session_state.get("trend_focus"):
    try:
        _at = pd.Timestamp(st.session_state["trend_focus"])
        if not df["timestamp"].min() <= _at <= df["timestamp"].max():
            st.session_state.pop("trend_focus", None)
    except (ValueError, TypeError):
        st.session_state.pop("trend_focus", None)


def open_sensor(sensor_id: str, when: str | None = None) -> None:
    """Choose a sensor for sheet 03 and, where possible, open that sheet."""
    st.session_state["plot_sensor"] = sensor_id
    if when:
        st.session_state["trend_focus"] = when
    else:
        st.session_state.pop("trend_focus", None)
    if LAZY:
        st.session_state["sheet"] = LABEL_OF[3]


if LAZY:
    tabs = st.tabs(LABELS, key="sheet", on_change="rerun")
    _open = st.session_state.get("sheet")
    fill_masthead(NUMBER.get(_open, OPEN_SHEETS[0][0]))
else:
    tabs = st.tabs(LABELS)
    fill_masthead()
tab_quality, tab_how, tab_detect, tab_about, tab_agent = tabs[-5:]


def is_open(tab) -> bool:
    return getattr(tab, "open", None) is not False


# ---------------------------------------------------------------------------
# Sheet 01 — Data quality
# ---------------------------------------------------------------------------
def sheet_quality() -> None:
    ui.show(ui.sheet_header(1, TITLE[1], PURPOSE[1]))
    s = report.summary
    has_span = pd.notna(s["start"])
    summary = report.sensor_summary
    step_s = (summary["median_interval_s"].median()
              if summary is not None and len(summary) else float("nan"))
    ui.show(ui.tiles([
        dict(label="Records", value=f"{s['records']:,}",
             sub=f"{s.get('usable_records', s['records']):,} usable"),
        dict(label="Sensors", value=f"{s['sensors']}",
             sub="Streams in the loaded data."),
        dict(label="Coverage",
             value=(f"{(s['end'] - s['start']).days + 1}" if has_span else "—"),
             unit="days" if has_span else None,
             sub=(f"{s['start']:%b %d %H:%M} to {s['end']:%b %d %H:%M}"
                  if has_span else None)),
        dict(label="Typical interval",
             value=(f"{step_s / 60:.0f}" if pd.notna(step_s) else "—"),
             unit="min" if pd.notna(step_s) else None,
             sub="Median time between readings."),
        dict(label="Missing values", value=f"{s['missing_value_share']:.1%}"),
    ]))

    # ---- view 1: the building, for orientation (read-only) -----------------
    bim = load_building_model()
    if bim is not None:
        with ui.card("v20"):
            schematic = bool(bim.get("schematic"))
            ui.show(ui.view_title(
                1, 1, "Where the sensors are",
                ("Schematic drawn from the building, floor and zone names in "
                 "your data · positions are invented" if schematic else
                 "A fictional building drawn for the synthetic sample, not a "
                 "real BIM model · floors lifted apart so every room shows")))
            st.plotly_chart(
                layout_mod.building_figure(
                    bim, available=set(sensors), plain=True,
                    colors={"ink": T["ink"], "ink2": T["ink2"],
                            "muted": T["muted"], "ref": T["ref"],
                            "pick": T["cobalt"]},
                    ramp=ui.FLAG_RAMP, font=ui.SANS, mono=ui.MONO, height=400),
                key="bim_overview",
                config={"displayModeBar": False, "scrollZoom": False})
            ui.show(ui.note(
                "For orientation only: hover a sensor to see where it is. "
                "To inspect a sensor's readings, open sheet 03.", label="Read"))

    with ui.card("v21"):
        issues = [(i.severity, i.message) for i in report.sorted_issues()]
        # Only speak up about removed rows when rows were actually removed.
        issues += [("warning", "Before analysis: " + line[:1].lower() + line[1:])
                   for line in result["prep_log"] if line.startswith("Dropped")]
        ui.show(ui.view_title(
            1, 2, "Quality checks",
            f"{len(issues)} finding{'s' if len(issues) != 1 else ''} to read "
            "before trusting the results" if issues else
            "Missing values, duplicates, sampling regularity, units, stuck streams"))
        if issues:
            ui.show(ui.checks(issues))
        else:
            ui.show(ui.checks([("ok", "All quality checks passed.")]))

    if summary is not None and len(summary):
        with ui.card("v22"):
            ui.show(ui.view_title(
                1, 3, "Sensor schedule",
                "One row per sensor stream, as loaded"))
            table = summary.copy()
            table["median_interval"] = table["median_interval_s"].map(
                lambda v: f"{v / 60:.0f} min" if pd.notna(v) else "—")
            table["irregular_share"] = table["irregular_share"].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "—")
            show = table[["sensor_id", "observations", "start", "end",
                          "median_interval", "irregular_share",
                          "min_value", "max_value"]]
            st.dataframe(
                show, width="stretch", hide_index=True,
                column_config={
                    "sensor_id": "Sensor",
                    "observations": st.column_config.NumberColumn(
                        "Readings", format="%d"),
                    "start": st.column_config.DatetimeColumn(
                        "First reading", format="MMM DD, YYYY HH:mm"),
                    "end": st.column_config.DatetimeColumn(
                        "Last reading", format="MMM DD, YYYY HH:mm"),
                    "median_interval": "Interval",
                    "irregular_share": st.column_config.TextColumn(
                        "Irregular", help="Share of gaps between readings "
                        "that differ from the usual interval"),
                    "min_value": st.column_config.NumberColumn(
                        "Lowest", format="%.2f"),
                    "max_value": st.column_config.NumberColumn(
                        "Highest", format="%.2f"),
                })

# ---------------------------------------------------------------------------
# Sheet 02 — How it works
# ---------------------------------------------------------------------------
def sheet_how() -> None:
    ui.show(ui.sheet_header(2, TITLE[2], PURPOSE[2]))
    with ui.card("v31"):
        ui.show(ui.view_title(
            2, 1, "The pipeline",
            "Sensor readings flow left to right · each step builds on the "
            "one before"))
        ui.show(diagram.pipeline_html())

    HOW_METHODS = {"1 · Constant window": "constant", "2 · Seasonal baseline": "seasonal",
                   "3 · Rolling z-score": "zscore", "4 · Isolation Forest": "iforest"}
    # Behaves like a radio: tapping the open step again keeps it open.
    if st.session_state.get("how_method2") not in HOW_METHODS:
        st.session_state["how_method2"] = st.session_state.get(
            "_how_last", "1 · Constant window")
    st.session_state["_how_last"] = st.session_state["how_method2"]
    approach = st.segmented_control(
        "Pick a step to watch it work", list(HOW_METHODS),
        key="how_method2") or "1 · Constant window"
    mode = HOW_METHODS[approach]
    if mode:
        with ui.card("v32"):
            ui.show(ui.view_title(
                2, 2, f"Step {ui.STEP[mode].n} in motion: {ui.STEP[mode].name}",
                "A fixed example from the bundled synthetic sample at the "
                "default settings, so it looks the same whatever data is "
                "loaded",
                stamps=["Synthetic example"]))
            html_frame(explainers.player_html(mode, cached_explainers()[mode]))
            ui.show(ui.note("Use Play or Next, or press Space and the arrow "
                            "keys after clicking the player.", label="Read"))

    with st.expander("The math, on your data"):
        if mode:
            st.caption("Formulas and worked arithmetic for one sensor of the "
                       "loaded data, using the current sidebar settings.")
            how_sensor = st.selectbox(
                "Sensor for the worked examples", sorted(df["sensor_id"].unique()),
                key="how_sensor")
            s_df = (df[df["sensor_id"] == how_sensor]
                    .sort_values("timestamp").reset_index(drop=True))
            s_unit = f" ({unit})" if unit else ""

        if mode == "zscore":
            st.latex(
                r"r_t=x_t-\hat{x}(t)\qquad"
                r"\mu_t=\frac{1}{W}\sum_{i=1}^{W}r_{t-i}\qquad "
                r"\sigma_t=\sqrt{\frac{1}{W}\sum_{i=1}^{W}\left(r_{t-i}-\mu_t\right)^{2}}"
                r"\qquad z_t=\frac{r_t-\mu_t}{\sigma_t}")
            st.markdown(
                "In the layered pipeline the z-score works on the **leftover** "
                "$r_t$: the reading $x_t$ minus its usual value $\\hat{x}(t)$ from "
                "the seasonal step, so the daily schedule is already removed. "
                "(A sensor with no learned routine uses its raw readings.) ")
            st.markdown(
                f"The current leftover $r_t$ is left out of its own window, so a spike "
                f"cannot hide itself. A reading is flagged when $|z_t| \\ge k$. Here "
                f"**W = {window}** observations and **k = {z_threshold:g}**. The first "
                f"{min_periods} readings of each sensor have too little history and "
                f"are not scored.")

            z_rows = s_df.index[s_df["baseline_flag"].fillna(False).to_numpy()].tolist()
            if not z_rows and s_df["z_score"].notna().any():
                z_rows = [int(s_df["z_score"].abs().idxmax())]
                st.caption("No reading from this sensor crossed the threshold; "
                           "showing the one with the largest |z| instead.")
            if z_rows:
                z_pos = st.selectbox(
                    "Pick a reading to see the arithmetic", z_rows[:300],
                    format_func=lambda i: (
                        f"{s_df.loc[i, 'timestamp']:%b %d %H:%M} · leftover "
                        f"{s_df.loc[i, 'z_input']:+.2f} · z = {s_df.loc[i, 'z_score']:.1f}"),
                    key="how_z_pos")
                ex = explain.zscore_example(s_df.set_index("timestamp")["z_input"],
                                            z_pos, window, z_threshold, min_periods)
                if ex is not None:
                    ui.show(ui.tiles([
                        dict(label="Leftover", sym="rₜ", value=f"{ex.value:+.2f}"),
                        dict(label="Window mean", sym="μₜ", value=f"{ex.window_mean:.2f}"),
                        dict(label="Window spread", sym="σₜ", value=f"{ex.window_std:.2f}"),
                        dict(label="z-score", sym="zₜ", value=f"{ex.z:.2f}"),
                    ]))
                    verdict = (f"|z| ≥ {z_threshold:g}, so it is **flagged**"
                               if ex.flagged else
                               f"|z| < {z_threshold:g}, so it is **not flagged**")
                    st.markdown(
                        f"$z = \\dfrac{{{ex.value:.2f} - {ex.window_mean:.2f}}}"
                        f"{{{ex.window_std:.2f}}} = {ex.z:.2f}$ → {verdict}.")

                    hist = s_df.iloc[max(0, z_pos - window):z_pos]
                    lo = ex.window_mean - z_threshold * ex.window_std
                    hi = ex.window_mean + z_threshold * ex.window_std
                    fig = go.Figure()
                    fig.add_hrect(y0=lo, y1=hi, fillcolor=T["band"], line_width=0)
                    fig.add_hline(y=ex.window_mean,
                                  line=dict(color=C["ref"], dash="dot", width=1.5))
                    fig.add_trace(go.Scatter(
                        x=hist["timestamp"], y=hist["z_input"], mode="lines+markers",
                        name="Previous leftovers (the window)",
                        line=dict(color=C["value"], width=1.5), marker=dict(size=4),
                        hovertemplate="%{x|%b %d %H:%M}<br>%{y:.2f}<extra></extra>"))
                    fig.add_trace(go.Scatter(
                        x=[ex.timestamp], y=[ex.value], mode="markers",
                        name="Leftover being tested",
                        marker=dict(color=C["baseline"], symbol="diamond", size=13,
                                    line=dict(width=2, color=C["surface"])),
                        hovertemplate="%{x|%b %d %H:%M}<br>%{y:.2f}<extra></extra>"))
                    ui.show(ui.view_title(
                        2, 3, "The window behind this z-score",
                        f"Grey band = mean ± {z_threshold:g} spreads of the "
                        f"previous {ex.n_history} leftovers · dotted line = mean"))
                    fig.update_yaxes(title_text=f"Leftover{s_unit}")
                    base_layout(fig, height=340)
                    chart(fig)
            else:
                ui.show(ui.note("This sensor has no scored readings under the "
                                "current settings."))
        elif mode == "seasonal":
            st.markdown(
                "Building sensors follow a routine: cooler at night, warmer once "
                "occupied, different at weekends. This method learns each sensor’s "
                "routine as a sum of waves (a Fourier series), subtracts it, and "
                "flags readings whose leftover is unusually large. A normal morning "
                "warm-up is part of the routine, so it is not flagged.")
            st.latex(
                r"\hat{x}(t)=a_0+\sum_{k=1}^{K}\left[a_k\cos\frac{2\pi k t}{P}"
                r"+b_k\sin\frac{2\pi k t}{P}\right]\qquad "
                r"r_t=x_t-\hat{x}(t)\qquad "
                r"z_t=\frac{r_t}{1.4826\cdot\operatorname{median}|r-\tilde{r}|}")
            st.markdown(
                f"$P$ is one week when a sensor has at least "
                f"{seasonal_mod.WEEKLY_MIN_DAYS:g} days of data (so weekdays and "
                f"weekends can differ), otherwise one day. $K$ = "
                f"**{harmonics_per_day}** harmonics per day (×7 for a weekly period). "
                "The waves are fitted by least squares on the timestamps, so gaps "
                "are fine and nothing is filled in. The fit is repeated without "
                f"readings more than {seasonal_mod.CLIP_MADS:g} robust spreads away, "
                "so anomalies do not bend the routine. The spread uses the median "
                "absolute deviation (MAD), which outliers barely move. Flagged when "
                f"$|z_t| \\ge$ **{seasonal_threshold:g}**.")

            if s_df["seasonal_z"].notna().any():
                seas_rows = s_df.index[s_df["seasonal_flag"].fillna(False).to_numpy()].tolist()
                if not seas_rows:
                    seas_rows = [int(s_df["seasonal_z"].abs().idxmax())]
                    st.caption("No reading from this sensor crossed the threshold; "
                               "showing the one with the largest |z| instead.")
                sp = st.selectbox(
                    "Pick a reading to see the arithmetic", seas_rows[:300],
                    format_func=lambda i: (
                        f"{s_df.loc[i, 'timestamp']:%a %b %d %H:%M} · value "
                        f"{s_df.loc[i, 'value']:.2f} · z = {s_df.loc[i, 'seasonal_z']:.1f}"),
                    key="how_seas_pos")
                x_val = float(s_df.loc[sp, "value"])
                e_val = float(s_df.loc[sp, "seasonal_expected"])
                z_val = float(s_df.loc[sp, "seasonal_z"])
                spread = (x_val - e_val) / z_val if z_val else float("nan")
                ui.show(ui.tiles([
                    dict(label="Reading", sym="xₜ", value=f"{x_val:.2f}"),
                    dict(label="Usual value", sym="x̂(t)", value=f"{e_val:.2f}"),
                    dict(label="Robust spread", value=f"{spread:.2f}"),
                    dict(label="Seasonal z", sym="zₜ", value=f"{z_val:.2f}"),
                ]))
                verdict = (f"|z| ≥ {seasonal_threshold:g}, so it is **flagged**"
                           if abs(z_val) >= seasonal_threshold else
                           f"|z| < {seasonal_threshold:g}, so it is **not flagged**")
                st.markdown(
                    f"$z = \\dfrac{{{x_val:.2f} - {e_val:.2f}}}{{{spread:.2f}}} = "
                    f"{z_val:.2f}$ → {verdict}.")

                t_mid = s_df.loc[sp, "timestamp"]
                view = s_df[(s_df["timestamp"] >= t_mid - pd.Timedelta(days=2))
                            & (s_df["timestamp"] <= t_mid + pd.Timedelta(days=2))]
                band = seasonal_threshold * spread
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=view["timestamp"], y=view["seasonal_expected"] + band,
                    mode="lines", line=dict(width=0), showlegend=False,
                    hoverinfo="skip"))
                fig.add_trace(go.Scatter(
                    x=view["timestamp"], y=view["seasonal_expected"] - band,
                    mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=T["band"],
                    name=f"Usual value ± {seasonal_threshold:g} spreads",
                    hoverinfo="skip"))
                fig.add_trace(go.Scatter(
                    x=view["timestamp"], y=view["seasonal_expected"], mode="lines",
                    name="Usual value (the routine)",
                    line=dict(color=C["ref"], width=1.5, dash="dash"),
                    hovertemplate="%{x|%a %H:%M}<br>Usual: %{y:.2f}<extra></extra>"))
                fig.add_trace(go.Scatter(
                    x=view["timestamp"], y=view["value"], mode="lines",
                    name="Measurement", line=dict(color=C["value"], width=2),
                    hovertemplate="%{x|%a %H:%M}<br>%{y:.2f}<extra></extra>"))
                fig.add_trace(go.Scatter(
                    x=[t_mid], y=[x_val], mode="markers", name="Reading being tested",
                    marker=dict(color=C["seasonal"], symbol="triangle-up", size=14,
                                line=dict(width=2, color=C["surface"]))))
                ui.show(ui.view_title(
                    2, 3, "Two days either side of this reading",
                    "The grey band follows the daily routine; a reading "
                    "outside it is flagged"))
                fig.update_yaxes(title_text=f"Value{s_unit}")
                base_layout(fig, height=360)
                chart(fig)

                spec = seasonal_mod.periodogram(s_df["timestamp"], s_df["value"], top=6)
                if spec is not None:
                    spec = spec.sort_values("share", ascending=True)
                    labels = [f"{p / 24:.1f} days" if p >= 48 else f"{p:.1f} h"
                              for p in spec["period_hours"]]
                    fig = go.Figure(go.Bar(
                        x=spec["share"], y=labels, orientation="h",
                        marker=dict(color=C["value"]),
                        text=[f"{v:.0%}" for v in spec["share"]], textposition="outside",
                        cliponaxis=False, textfont=dict(color=C["ink"], size=12.5),
                        hovertemplate="Cycle of %{y}: %{x:.1%} of the variation"
                                      "<extra></extra>", width=0.5))
                    ui.show(ui.view_title(
                        2, 4, "Which cycles are in this sensor? (FFT)",
                        "Strongest repeating cycles, as a share of all variation"))
                    base_layout(fig, height=280, legend=False)
                    ui.round_bars(fig)
                    fig.update_xaxes(title_text="Share of variation", tickformat=".0%",
                                     range=[0, float(spec["share"].max()) * 1.18])
                    fig.update_yaxes(showgrid=False,
                                     tickfont=dict(color=C["ink"], size=13))
                    chart(fig)
                    ui.show(ui.note(
                        "A Fast Fourier Transform splits the readings into "
                        "waves of different lengths. A tall 24-hour bar means "
                        "a strong daily routine, which is why the seasonal "
                        "baseline works. The FFT needs evenly spaced readings, "
                        "so it is shown only for sensors without gaps; the "
                        "baseline itself does not need that."))
                else:
                    ui.show(ui.note(
                        "This sensor has gaps or uneven spacing, so the FFT "
                        "spectrum is not shown (nothing is filled in). The "
                        "seasonal baseline still works on it."))
            else:
                ui.show(ui.note(
                    "This sensor was not scored by the seasonal baseline (under "
                    f"{seasonal_mod.DAILY_MIN_DAYS:g} days of data, or no "
                    "variation)."))
        elif mode == "iforest":
            st.latex(
                r"s(x,n)=2^{-\frac{E[h(x)]}{c(n)}}\qquad "
                r"c(n)=2H(n-1)-\frac{2(n-1)}{n}\qquad H(i)\approx\ln i+0.5772")
            st.markdown(
                "The model grows many random trees. Each split picks a random feature "
                "and a random cut point, and a reading that is quickly alone in its "
                "own branch is unusual. $h(x)$ is the number of splits needed to "
                "isolate reading $x$, averaged over all trees as $E[h(x)]$. $c(n)$ is "
                "the typical depth for $n$ points, which puts scores on a common "
                "scale. Each tree sees a random sample of up to **n = 256** readings "
                "(scikit-learn’s default), so $c(256) = "
                f"{explain.expected_path_length(256):.2f}$.")
            c256 = explain.expected_path_length(explain.DEFAULT_TREE_SAMPLE_SIZE)
            anchors = [2.0, 4.0, 6.0, 8.0, c256, 12.0]
            st.dataframe(pd.DataFrame({
                "Average splits to isolate, E[h(x)]": [
                    f"{h:.1f}" + ("  (= c(n), a typical point)" if h == c256 else "")
                    for h in anchors],
                "Score s": [f"{explain.isolation_score(h, 256):.2f}" for h in anchors],
                "Reads as": ["very unusual", "unusual", "somewhat unusual",
                             "slightly unusual", "typical", "typical or deeper"],
            }), width="stretch", hide_index=True)
            st.markdown(
                f"The app flags a reading when $s \\ge \\tau$, where $\\tau$ is the "
                f"score at the top **{contamination:.1%}** of this sensor’s scores. "
                "That is a fixed share, so a clean sensor still gets about that many "
                "flags: contamination is a setting, not a fault rate.")

            scored = s_df[s_df["if_scored"]]
            if len(scored) > 0:
                tau = explain.score_cutoff(scored["if_score"], scored["if_flag"])
                fig = go.Figure(go.Histogram(
                    x=scored["if_score"], nbinsx=60,
                    marker=dict(color=C["ref"],
                                line=dict(color=C["surface"], width=1)),
                    name="Readings",
                    hovertemplate="score %{x:.3f}<br>%{y} readings<extra></extra>"))
                if pd.notna(tau):
                    fig.add_vrect(x0=tau, x1=float(scored["if_score"].max()),
                                  fillcolor=C["iforest"], opacity=0.18, line_width=0)
                    fig.add_vline(x=tau, line=dict(color=C["iforest"], width=2),
                                  annotation_text=f"τ = {tau:.3f}",
                                  annotation_position="top left",
                                  annotation_font=dict(color=C["ink2"]))
                ui.show(ui.view_title(
                    2, 3, f"Anomaly scores for {how_sensor}",
                    "The shaded right tail is flagged"))
                fig.update_xaxes(title_text="Anomaly score s (higher = more unusual)")
                fig.update_yaxes(title_text="Readings")
                base_layout(fig, height=300, legend=False)
                chart(fig)

                feats = [f for f in result["iforest"]["features"]
                         if f in scored.columns and scored[f].notna().any()]
                if len(feats) >= 2:
                    fx_col, fy_col = st.columns(2)
                    fx = fx_col.selectbox("Feature on x", feats, key="how_fx",
                                          index=feats.index("value") if "value" in feats else 0)
                    fy = fy_col.selectbox("Feature on y", feats, key="how_fy",
                                          index=feats.index("delta") if "delta" in feats
                                          else min(1, len(feats) - 1))
                    normal = scored[~scored["if_flag"]]
                    flagged_pts = scored[scored["if_flag"]]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=normal[fx], y=normal[fy], mode="markers", name="Not flagged",
                        marker=dict(color=C["ref"], size=5, opacity=0.35)))
                    fig.add_trace(go.Scatter(
                        x=flagged_pts[fx], y=flagged_pts[fy], mode="markers",
                        name="Flagged by Isolation Forest",
                        marker=dict(color=C["iforest"], symbol="circle-open", size=10,
                                    line=dict(width=2, color=C["iforest"]))))
                    ui.show(ui.view_title(
                        2, 4, "Two features at a time",
                        "Flagged readings tend to sit in sparse regions of the "
                        "feature space"))
                    fig.update_xaxes(title_text=fx)
                    fig.update_yaxes(title_text=fy)
                    base_layout(fig, height=360)
                    chart(fig)
                    ui.show(ui.note(
                        "The model uses all of its features together, so a "
                        "reading can look ordinary here and still be isolated "
                        "in the full space."))
                st.markdown("**Features the model can use**")
                st.dataframe(pd.DataFrame({
                    "Feature": feats,
                    "Meaning": [explain.FEATURE_MEANINGS.get(f, "") for f in feats],
                }), width="stretch", hide_index=True)
                ui.show(ui.note(
                    "For a sensor where a feature is mostly undefined (for "
                    "example setpoint gap on an outdoor sensor) the model drops "
                    "that feature for that sensor instead of filling it in."))
            else:
                ui.show(ui.note(
                    "This sensor was not scored by Isolation Forest (too little "
                    "history under the current settings)."))
        elif mode == "constant":
            st.latex(r"\mathrm{range}_t=\max_{1\le i\le W}x_{t-i}-\min_{1\le i\le W}x_{t-i}"
                     r"\qquad \text{flag when } \mathrm{range}_t=0")
            st.markdown(
                f"If all **{window}** previous readings are exactly equal, the spread "
                "$\\sigma_t$ is zero and the z-score is undefined (division by zero), "
                "so the z-score cannot see a frozen sensor. This separate check reports "
                "it. Because it needs a full window of identical readings, it starts "
                "to fire only after a freeze has lasted about one window.")
            flat_rows = s_df.index[s_df["flatline_flag"].fillna(False).to_numpy()].tolist()
            if flat_rows:
                f_pos = flat_rows[0]
                fex = explain.flat_window_example(s_df.set_index("timestamp")["value"],
                                                  f_pos, window, min_periods)
                st.markdown(
                    f"First constant window on **{how_sensor}**: "
                    f"{s_df.loc[f_pos, 'timestamp']:%b %d %H:%M}, "
                    f"range = {fex.value_range:.2f} over {fex.n_history} readings → "
                    "**flagged**." if fex is not None else "")
                lo_i = max(0, f_pos - window - 20)
                view = s_df.iloc[lo_i:f_pos + 40]
                win_start = s_df.loc[max(0, f_pos - window), "timestamp"]
                fig = go.Figure()
                fig.add_vrect(x0=win_start, x1=s_df.loc[f_pos, "timestamp"],
                              fillcolor=C["flatline"], opacity=0.15, line_width=0)
                fig.add_trace(go.Scatter(
                    x=view["timestamp"], y=view["value"], mode="lines", name="Measurement",
                    line=dict(color=C["value"], width=2)))
                fig.add_trace(go.Scatter(
                    x=[s_df.loc[f_pos, "timestamp"]], y=[s_df.loc[f_pos, "value"]],
                    mode="markers", name="First flagged reading",
                    marker=dict(color=C["flatline"], symbol="square", size=12,
                                line=dict(width=2, color=C["surface"]))))
                ui.show(ui.view_title(
                    2, 3, "The window that triggered the first flag",
                    "Shaded: the run of identical readings"))
                fig.update_yaxes(title_text=f"Value{s_unit}")
                base_layout(fig, height=320)
                chart(fig)
            else:
                ui.show(ui.note(
                    f"No constant window found on {how_sensor}. Pick a sensor that "
                    "freezes (in the bundled sample, SAT-AHU-B) to see an example."))

    with st.expander("All four steps at a glance"):
        schema = pd.DataFrame({
            "Approach": ["1 · Constant window", "2 · Seasonal baseline (Fourier)",
                         "3 · Rolling z-score", "4 · Isolation Forest"],
            "Question it asks": [
                "Has this sensor stopped changing?",
                "Is this far from what this sensor usually reads at this time "
                "of the week?",
                "Did the leftover just change suddenly?",
                "In context, does this look unlike the rest of this sensor?",
            ],
            "Input": [
                f"Previous {window} raw readings of the same sensor",
                "All readings of the same sensor except stuck ones, by time of "
                "day and week",
                f"Previous {window} leftovers (reading − usual value)",
                "Up to 9 facts per reading (leftover, value, change, rolling "
                "stats, setpoint gap, time); trained without stuck readings",
            ],
            "Statistic": [
                "range = max − min",
                "z = (x − routine) / robust spread",
                "z = (r − mean) / std",
                "s = 2^(−E[h] / c(n))",
            ],
            "Flagged when": [
                "range = 0 exactly",
                f"|z| ≥ {seasonal_threshold:g}",
                f"|z| ≥ {z_threshold:g}",
                f"s is in the top {contamination:.1%} of this sensor’s scores",
            ],
            "Passes on": [
                "Stuck readings, kept out of learning in steps 2 and 4",
                "The leftover, used by steps 3 and 4",
                "—",
                "—",
            ],
        })
        st.table(schema.set_index("Approach"))

# ---------------------------------------------------------------------------
# Sheet 03 — Detection
# ---------------------------------------------------------------------------
LANE_DETAIL = {
    "constant": ("z_score", "no change over the trailing window"),
    "seasonal": ("seasonal_z", "seasonal z = %{customdata:.1f}"),
    "zscore": ("z_score", "z = %{customdata:.1f}"),
    "iforest": ("if_score", "score = %{customdata:.3f}"),
}


def trend_figure(sub: pd.DataFrame, focus: str | None) -> go.Figure:
    """One sensor's trend over its usual range, with a lane per step below.

    The trend stays in ink. Which step flagged a reading is shown by which
    lane the mark sits in (position first, color second), so the four steps
    never have to be told apart by overlapping symbols. Both panels share
    one time axis, so they zoom together and share one hover label.
    """
    fig = go.Figure()
    fig.update_layout(xaxis=dict(anchor="y2", type="date"),
                      yaxis=dict(domain=[0.25, 1.0]),
                      yaxis2=dict(domain=[0.0, 0.19]))
    x = sub["timestamp"]

    # Usual range = the routine ± the seasonal threshold: exactly the band
    # outside which step 2 flags a reading.
    z, resid = sub["seasonal_z"], sub["seasonal_resid"]
    usable = z.abs() > 1e-9
    spread = (float((resid[usable] / z[usable]).median())
              if usable.any() else float("nan"))
    if pd.notna(spread) and sub["seasonal_expected"].notna().any():
        half = seasonal_threshold * abs(spread)
        fig.add_trace(go.Scatter(
            x=x, y=sub["seasonal_expected"] + half, mode="lines",
            line=dict(width=0), hoverinfo="skip", showlegend=False,
            legendgroup="band"))
        fig.add_trace(go.Scatter(
            x=x, y=sub["seasonal_expected"] - half, mode="lines",
            line=dict(width=0), fill="tonexty", fillcolor=T["band"],
            hoverinfo="skip", legendgroup="band",
            name=f"Usual range (± {seasonal_threshold:g} spreads)"))
        fig.add_trace(go.Scatter(
            x=x, y=sub["seasonal_expected"], name="Usual value", mode="lines",
            line=dict(color=C["ref"], width=1.5, dash="dash"),
            visible="legendonly",
            hovertemplate="Usual value: %{y:.2f}<extra></extra>"))
    # One lane per step, in pipeline order, on the same time axis. (The
    # shared hover label lists traces last-to-first, so the lanes are added
    # in reverse and before the reading: the label then reads reading,
    # setpoint, step 1 to step 4.)
    for i, step in reversed(list(enumerate(ui.STEPS))):
        pts = sub[sub[step.flag].fillna(False)]
        col, detail = LANE_DETAIL[step.key]
        fig.add_trace(go.Scatter(
            x=pts["timestamp"], y=[i] * len(pts), yaxis="y2",
            mode="markers", name=f"{step.n} {step.name}", showlegend=False,
            marker=dict(symbol="line-ns", size=12, color=step.color,
                        line=dict(width=2, color=step.color)),
            customdata=pts[col],
            hovertemplate=f"{step.name}: {detail}<extra></extra>"))
        if i:
            fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2",
                          y0=i - 0.5, y1=i - 0.5, layer="below",
                          line=dict(color=T["grid"], width=1))

    if "setpoint" in sub.columns and sub["setpoint"].notna().any():
        fig.add_trace(go.Scatter(
            x=x, y=sub["setpoint"], name="Setpoint", mode="lines",
            line=dict(color=C["ref"], width=1.5, dash="dot"),
            hovertemplate="Setpoint: %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=sub["value"], name="Reading", mode="lines",
        line=dict(color=C["value"], width=2),
        hovertemplate="Reading: %{y:.2f}<extra></extra>"))

    flagged = sub[sub[FLAG_COLS].fillna(False).any(axis=1)]
    if len(flagged):
        fig.add_trace(go.Scatter(
            x=flagged["timestamp"], y=flagged["value"], mode="markers",
            name="Flagged reading",
            marker=dict(color=C["ink"], size=6,
                        line=dict(width=1, color=C["surface"])),
            hoverinfo="skip"))

    ui.style_fig(fig, height=580)
    fig.update_layout(hovermode="x unified", dragmode="zoom",
                      margin=dict(t=44), uirevision=f"{focus}",
                      legend=dict(yanchor="top", y=-0.16))
    try:   # one hover label across the trend and the lanes (newer Plotly)
        fig.update_layout(hoversubplots="axis")
    except (ValueError, TypeError):
        pass
    fig.update_xaxes(hoverformat="%a %b %d %H:%M")
    # The value axis stays fixed, so zooming only narrows the time window
    # and peaks are never cut off.
    fig.update_layout(
        yaxis=dict(title_text=f"Reading ({unit})" if unit else "Reading",
                   fixedrange=True),
        yaxis2=dict(tickvals=list(range(len(ui.STEPS))),
                    ticktext=[f"{s.n}  {s.name}" for s in ui.STEPS],
                    range=[len(ui.STEPS) - 0.4, -0.6], fixedrange=True,
                    showgrid=False, tickfont=dict(color=T["ink2"], size=12)))
    # Quick ranges; scrolling or dragging also zooms, double-click resets.
    fig.update_xaxes(rangeselector=dict(
        buttons=[dict(count=1, label="1 day", step="day", stepmode="backward"),
                 dict(count=7, label="1 week", step="day", stepmode="backward"),
                 dict(step="all", label="All")],
        x=1, xanchor="right", y=1.012, yanchor="bottom",
        bgcolor=T["tint"], activecolor=T["rule"], bordercolor=T["rule2"],
        borderwidth=1, font=dict(color=T["ink2"], size=12)))
    if focus:
        try:
            mid = pd.Timestamp(focus)
            lo = max(x.min(), mid - pd.Timedelta(hours=36))
            hi = min(x.max(), mid + pd.Timedelta(hours=36))
            if lo < hi:
                fig.update_xaxes(range=[lo, hi])
        except (ValueError, TypeError):
            pass
    return fig


def _clear_focus() -> None:
    st.session_state.pop("trend_focus", None)


def load_building_model():
    """The building model to draw: the fictional campus for the bundled sample,
    else a schematic from the building/floor/zone names, else None."""
    all_ids = raw["sensor_id"].astype(str).unique()
    bim = None
    lay_path = (layout_mod.SYSTEM_LAYOUT_PATH if LIVE or source == SYSTEM_SAMPLE
                else layout_mod.SAMPLE_LAYOUT_PATH)
    if is_sample and lay_path.exists():
        bim = layout_mod.load_layout(lay_path)
        if not layout_mod.covers(bim, all_ids):
            bim = None
    if bim is None and len(all_ids) <= layout_mod.MAX_AUTO_SENSORS:
        bim = layout_mod.auto_layout(raw)
    return bim


def sheet_detection() -> None:
    ui.show(ui.sheet_header(3, TITLE[3], PURPOSE[3]))

    # ---- view 1: building model, pick a sensor by clicking it --------------
    bim = load_building_model()

    # Open on the sensor with the most to review.
    if "plot_sensor" not in st.session_state:
        st.session_state["plot_sensor"] = (
            str(flags_by_sensor.idxmax()) if int(flags_by_sensor.max()) > 0
            else sensors[0])

    # A click on the model (from the previous run) chooses the sensor below.
    picked = layout_mod.clicked_sensor(st.session_state.get("bim_pick"))
    if picked and picked in sensors and picked != st.session_state.get("_bim_last"):
        st.session_state["plot_sensor"] = picked
        _clear_focus()
    st.session_state["_bim_last"] = picked

    if bim is not None:
        with ui.card("v41"):
            schematic = bool(bim.get("schematic"))
            ui.show(ui.view_title(
                3, 1, "Building model",
                ("Schematic drawn from the building, floor and zone names in "
                 "your data · positions are invented" if schematic else
                 "A fictional building drawn for the synthetic sample, not a "
                 "real BIM model · floors lifted apart so every room shows")))
            bim_fig = layout_mod.building_figure(
                bim, flag_counts=flags_by_sensor.to_dict(),
                available=set(sensors),
                selected=st.session_state.get("plot_sensor", sensors[0]),
                colors={"ink": T["ink"], "ink2": T["ink2"], "muted": T["muted"],
                        "ref": T["ref"], "pick": T["cobalt"]},
                ramp=ui.FLAG_RAMP, font=ui.SANS, mono=ui.MONO, height=480)
            st.plotly_chart(bim_fig, key="bim_pick", on_select="rerun",
                            selection_mode="points",
                            config={"displayModeBar": False, "scrollZoom": False})
            ui.show(ui.note(
                "Click a sensor to inspect it. A darker dot means more "
                "flagged readings under the current settings; hollow grey "
                "sensors are hidden by the sidebar filters.", label="Read"))
    else:
        ui.show(ui.note("Too many sensors to draw a building model clearly. "
                        "Choose one from the list below or narrow the "
                        "sidebar filters."))

    # ---- view 2: one sensor's trend ----------------------------------------
    with ui.card("v42"):
        ui.show(ui.view_title(
            3, 2, "Trend of one sensor",
            "Readings in ink over the usual range · the lanes below show "
            "which step flagged each reading"))
        c_pick, c_info = st.columns([2, 5], vertical_alignment="bottom")
        plot_sensor = c_pick.selectbox("Sensor", sensors, key="plot_sensor",
                                       on_change=_clear_focus)
        sub = df[df["sensor_id"] == plot_sensor].sort_values("timestamp")
        parts = [(s, int(sub[s.flag].fillna(False).sum())) for s in ui.STEPS]
        ui.show(ui.sensor_facts(
            LOCS.get(plot_sensor) or "No location identifiers in the data",
            parts), c_info)

        focus = st.session_state.get("trend_focus")
        if focus:
            c_msg, c_all = st.columns([5, 1], vertical_alignment="center")
            try:
                when = f"{pd.Timestamp(focus):%a %b %d, %H:%M}"
            except (ValueError, TypeError):
                when = "the mark you clicked"
            ui.show(ui.note(f"Zoomed to about a day and a half either side of "
                            f"**{when}**, the mark you clicked.",
                            label="View"), c_msg)
            c_all.button("Whole period", on_click=_clear_focus, width="stretch")
        st.plotly_chart(trend_figure(sub, focus), config={
            "scrollZoom": True, "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d",
                                       "toImage"]})
        ui.show(ui.note(
            "Scroll over the chart to zoom in on a period, drag across it to "
            "zoom to those dates, or use 1 day / 1 week. Double-click to "
            "zoom back out. A reading outside the grey band is what step 2 "
            "flags.", label="Read"))

    # ---- view 3: flagged readings ------------------------------------------
    with ui.card("v43"):
        flagged = df[any_flag].copy()
        names = [s.name for s in ui.STEPS]
        st.session_state.setdefault("flag_methods", names)
        ui.show(ui.view_title(
            3, 3, "Flagged readings",
            "Every reading at least one step flagged, for all sensors in the "
            "current filters · each row traces back to the source file "
            "through `source_row`"))
        method_filter = st.multiselect("Show flags from", names,
                                       key="flag_methods")
        mask = pd.Series(False, index=flagged.index)
        for step in ui.STEPS:
            if step.name in method_filter:
                mask |= flagged[step.flag].fillna(False)
        flagged = flagged[mask]

        display_cols = [c for c in (
            "timestamp", "sensor_id", "building", "floor", "zone", "value",
            "unit", "setpoint", "flatline_flag", "seasonal_expected",
            "seasonal_z", "seasonal_flag", "z_score", "baseline_flag",
            "if_score", "if_flag", "source_row") if c in flagged.columns]
        export = flagged[display_cols].sort_values("timestamp")
        st.dataframe(
            export, width="stretch", hide_index=True, height=320,
            column_config={
                "z_score": st.column_config.NumberColumn(format="%.2f"),
                "seasonal_expected": st.column_config.NumberColumn(format="%.2f"),
                "seasonal_z": st.column_config.NumberColumn(format="%.2f"),
                "if_score": st.column_config.NumberColumn(format="%.3f"),
                "value": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        c_dl, c_n = st.columns([2, 5], vertical_alignment="center")
        c_dl.download_button(
            "Download as CSV",
            data=export.to_csv(index=False).encode(),
            file_name=f"flagged_observations_{datetime.now():%Y%m%d_%H%M}.csv",
            mime="text/csv", width="stretch",
        )
        ui.show(ui.note(f"**{len(export):,}** reading(s) flagged for review "
                        "in this list.", label="Count"), c_n)

    for line in result["notes"]:
        ui.show(ui.note(line))


# ---------------------------------------------------------------------------
# Sheet 04 — Notes & limitations
# ---------------------------------------------------------------------------
STEP_NOTES = [
    "**Constant-window check.** A full trailing window of identical readings "
    "is reported as a possible stuck sensor; those readings are kept out of "
    "learning in steps 2 and 4.",
    "**Seasonal baseline (Fourier).** Each sensor's daily and weekly routine "
    "is fitted as a sum of sine and cosine waves; readings far from their "
    "usual value for that time of the week, in robust spreads, are flagged. "
    "Reading minus usual value is the leftover.",
    "**Rolling z-score on the leftovers.** Each leftover is compared with the "
    "mean and standard deviation of the preceding window; |z| at or above the "
    "threshold is flagged. With the routine removed, normal schedule changes "
    "no longer look like jumps.",
    "**Isolation Forest (unsupervised ML).** One model per sensor, using the "
    "leftover plus raw value, recent change, rolling statistics, setpoint gap "
    "and time of week. Higher scores mean readings that are easier to "
    "isolate; the top share is flagged.",
]
GENERAL_NOTES = [
    "**A flag means review recommended.** " + DISCLAIMER,
    "Anomaly scores are **not fault probabilities**; thresholds and "
    "contamination are configurable assumptions, not HVAC fault limits.",
    "A rolling baseline adapts to slow drifts and may flag only their onset; "
    "stuck sensors are invisible to z-scores and are covered by the "
    "constant-window check instead.",
    "The seasonal baseline fits each sensor's routine on the whole selected "
    "period, so it uses readings after the one being judged: it suits looking "
    "back over history. The live building on sheet 00 is different: there the "
    "routine comes only from the four weeks before each reading. Sharp schedule switches are drawn "
    "as smooth curves, so readings right at a switch can be flagged; a "
    "changed schedule (holidays, a new season) also shows up as residuals.",
    "Because the steps are layered, the later steps inherit the seasonal "
    "step's mistakes. On a day that breaks the routine, such as a holiday or "
    "a weekend event, the seasonal step flags many normal readings and the "
    "Isolation Forest, which uses the leftover, flags more there too. The app "
    "does not know about holidays or events unless it is told; a holiday "
    "calendar is future work.",
    "Results depend on sensor calibration, schedule and season, sampling "
    "regularity, and available context; results from one dataset do not "
    "generalize to other buildings.",
    "Without verified labels, precision and recall cannot be computed "
    "honestly; the label-based view appears only when a label column exists, "
    "and synthetic labels only test pipeline behavior.",
    "Missing values are never imputed automatically; unscored rows are "
    "reported instead.",
]
READING_NOTES = [
    "**Sheets.** The four tabs are numbered sheets, from data quality (01) "
    "down to single readings (03) and these notes (04). The title block "
    "shows which sheet is open.",
    "**View tags.** The circle beside each title gives the view number over "
    "the sheet number, so view 3-2 is the second view on sheet 03.",
    "**Color.** Grey and ink mean nothing unusual. Color belongs to the four "
    "steps, one color each, always with the step's number and name (see the "
    "key under the title block). On charts of your data it appears only on "
    "flagged readings; in the step-by-step explainers it also marks that "
    "step's own working, such as its band or window.",
    "**Stamps.** A small outlined stamp marks anything synthetic.",
]


def sheet_notes() -> None:
    ui.show(ui.sheet_header(4, TITLE[4], PURPOSE[4]))
    with ui.pair("notes_a"):
        left, right = st.columns([7, 5])
    with left:
        with ui.card("v61"):
            ui.show(ui.view_title(4, 1, "General notes",
                                  "Read before acting on any flag"))
            ui.show(ui.notes(GENERAL_NOTES + ([
                "The bundled sample is synthetic, with planted anomalies, and "
                "the campus drawn for it is fictional. Results on it show how "
                "the pipeline behaves, not how any real building performs."]
                if is_sample else [])))
    with right:
        with ui.card("v62"):
            ui.show(ui.view_title(4, 2, "What this application does",
                                  "Four steps, in order, on historical readings"))
            st.markdown(
                "It analyzes historical HVAC/BAS sensor measurements, "
                "identifies unusual operating patterns with four steps that "
                "run in order, each building on the one before, and presents "
                "traceable alerts.")
            ui.show(ui.notes(STEP_NOTES))
            st.markdown(
                "Building, floor, zone, and sensor identifiers from the "
                "source data are preserved on every alert, and `source_row` "
                "traces each flagged observation back to the exact row of "
                "the input file.")
        with ui.card("v63"):
            ui.show(ui.view_title(4, 3, "Data handling",
                                  "Your responsibility as the person loading data"))
            st.markdown(
                "Uploaded data stays in this session; use only data you are "
                "authorized to analyze, and follow institutional requirements "
                "for storage, sharing, and demonstration (proposal §5.5).")

    with ui.card("v64"):
        ui.show(ui.view_title(
            4, 4, "Design basis for this interface",
            "Why the screens look the way they do, and where each rule "
            "comes from"))
        ui.show(ui.design_basis())
    with ui.pair("notes_b"):
        left, right = st.columns([7, 5])
    with left:
        with ui.card("v65"):
            ui.show(ui.view_title(4, 5, "How to read this set",
                                  "The drawing conventions used on every sheet"))
            ui.show(ui.notes(READING_NOTES))
    with right:
        with ui.card("v66"):
            ui.show(ui.view_title(4, 6, "Revisions", "Latest first"))
            ui.show(ui.revisions())


# ---------------------------------------------------------------------------
# Sheet 05 — Review agent (src/agent; OpenAI, "A practical guide to building agents")
# ---------------------------------------------------------------------------
AGENT_PROMPTS = (
    ("Triage all flags", "Triage all the flags and put what needs review in the queue."),
    ("False alarms?", "Which flags are probably false alarms?"),
    ("Explain a step", "Explain the seasonal baseline."),
    ("Triage rules", "What are the triage rules?"),
)
CAL_COLS = ["start", "end", "building", "note"]


@st.cache_data(show_spinner="Grouping flags into episodes and checking the equipment…")
def cached_triage(frame: pd.DataFrame, calendar: pd.DataFrame | None, topology: dict | None = None):
    res = agent_triage.build_episodes(frame, calendar, topology)
    return res.episodes, res.calendar


def _agent_state() -> dict:
    """Agent memory for this session; reset when the analyzed data change."""
    sig = (MAST["data"], len(df), str(df["timestamp"].min()), str(df["timestamp"].max()),
           tuple(sensors), round(float(z_threshold), 2), round(float(contamination), 4))
    ss = st.session_state
    if ss.get("agent_sig") != sig:
        ss["agent_sig"] = sig
        ss["agent_chat"], ss["agent_history"] = [], []
        ss["agent_queue"], ss["agent_dismissed"], ss["agent_pending"] = [], {}, []
        ss.setdefault("agent_cal_extra", pd.DataFrame(columns=CAL_COLS))
    ss.setdefault("agent_authority", "workflow")
    ss.setdefault("agent_use_cal", True)
    return ss


def _agent_context(ss) -> AgentContext:
    vis = agent_triage.visible(df)
    base = agent_triage.calendar_from_data(vis) if ss.get("agent_use_cal", True) else \
        pd.DataFrame(columns=CAL_COLS)
    extra = ss["agent_cal_extra"].dropna(subset=["start", "note"]).copy()
    if len(extra):
        extra["start"] = pd.to_datetime(extra["start"])
        extra["end"] = pd.to_datetime(extra["end"].fillna(extra["start"]))
        extra["building"] = extra["building"].fillna("ALL").replace("", "ALL")
    cal = pd.concat([base, extra[CAL_COLS]], ignore_index=True) if len(extra) else base
    topo = agent_system.load_topology() if LIVE or source == SYSTEM_SAMPLE else None
    eps, cal = cached_triage(vis, cal, topo)
    return AgentContext(vis, eps, cal, result["counts"], ss["agent_queue"], ss["agent_dismissed"], topo)


def _ask_agent(prompt: str) -> None:
    st.session_state["agent_prompt"] = prompt


def _run_agent(ss, ctx: AgentContext, prompt: str) -> None:
    from src.agent.models import explain_error
    gate = agent_guard.ApprovalGate("defer")
    try:
        model = _agent_model(ss)
    except Exception as exc:  # noqa: BLE001 - missing package or key
        ss["agent_chat"].append({"role": "user", "text": prompt})
        ss["agent_chat"].append({"role": "assistant", "status": "error", "steps": [],
                                 "text": f"{explain_error(exc)} The offline model needs no key."})
        return
    agent = build_agent(ctx, ss.get("agent_authority", "workflow"),
                        MAST["data"] + (" (synthetic)" if MAST["synthetic"] else ""))
    runner = AgentRunner(model, ctx, gate, audit_path=AGENT_AUDIT)
    with st.spinner("The agent is working…"):
        try:
            res = runner.run(agent, prompt, ss["agent_history"])
            text, status, steps = res.final_output, res.status, res.steps
        except Exception as exc:  # noqa: BLE001 - API errors are shown, not raised
            text, status, steps = explain_error(exc), "error", []
    ss["agent_chat"].append({"role": "user", "text": prompt})
    ss["agent_chat"].append({"role": "assistant", "text": text, "status": status, "steps": [
        {"Tool": s.tool, "Type": f"{s.kind} / {s.risk} risk", "Outcome": s.outcome,
         "Arguments": ", ".join(f"{k}={v}" for k, v in s.args.items())[:160]} for s in steps]})
    ss["agent_pending"].extend(gate.pending)


def _decide_pending(i: int, approve: bool) -> None:
    ss = st.session_state
    item = ss["agent_pending"].pop(i)
    if approve:
        ctx = _agent_context(ss)
        tool = next(t for t in agent_tools(ctx) if t.name == item["tool"])
        try:
            tool.func(**item["args"])
            msg = f"Approved: {item['tool']} {item['args'].get('episode_id', '')}."
        except Exception as exc:  # noqa: BLE001
            msg = f"Approved, but it failed: {exc}"
    else:
        msg = f"Rejected: {item['tool']} {item['args'].get('episode_id', '')}. Nothing changed."
    ss["agent_chat"].append({"role": "assistant", "text": msg, "status": "approval", "steps": []})
    AgentRunner(None, None, None, audit_path=AGENT_AUDIT)._audit(
        event="human_decision", tool=item["tool"], args=item["args"], approved=approve)


def sheet_agent() -> None:
    ui.show(ui.sheet_header(5, TITLE[5], PURPOSE[5]))
    ss = _agent_state()
    ctx = _agent_context(ss)
    eps = ctx.episodes
    if ss.get("agent_prompt"):
        _run_agent(ss, ctx, ss.pop("agent_prompt"))

    summ = agent_triage.summarize(eps)
    ui.show(ui.tiles([
        {"label": "Flagged readings", "value": f"{int(any_flag.sum()):,}", "sub": "from the four steps"},
        {"label": "Episodes", "value": f"{summ.get('episodes', 0):,}",
         "sub": ("flags less than an hour apart, per piece of equipment" if ctx.topology
                 else "flags less than an hour apart, per sensor")},
        {"label": "Need review", "value": f"{summ.get('needs_review', 0):,}",
         "sub": "after the triage rules"},
        {"label": "In review queue", "value": f"{len(ss['agent_queue']):,}",
         "sub": f"{len(ss['agent_pending'])} waiting for approval"},
    ]))

    with ui.pair("agent_a"):
        left, right = st.columns([7, 5])
    with left:
        with ui.card("v71"):
            ui.show(ui.view_title(5, 1, "Ask the agent",
                                  "Questions about this data, its flags and the methods"))
            cols = st.columns(len(AGENT_PROMPTS))
            for c, (label, prompt) in zip(cols, AGENT_PROMPTS):
                c.button(label, on_click=_ask_agent, args=(prompt,), width="stretch",
                         key=f"agent_q_{label}")
            # An example question taken from this data: the first priority-1 episode
            example = next((e for _, e in eps[eps["priority"] == 1].iterrows()), None) \
                if len(eps) else None
            ex_name = None
            if example is not None:
                ex_name = (example["equipment"] if ctx.topology and "equipment" in example.index
                           else example["sensor_id"])
            ex_question = (f"Why is {ex_name} flagged on {example['start']:%b %d}?" if ex_name
                           else "Why is a sensor flagged on a given day?")
            if not ss["agent_chat"]:
                hint = f"For example: “{ex_question}”"
                ui.show(ui.note(f"Start with **Triage all flags**, or type a question. {hint}",
                                label="Start"))
            for m in ss["agent_chat"]:
                with st.chat_message(m["role"]):
                    st.markdown(m["text"])
                    if m.get("steps"):
                        with st.expander(f"{len(m['steps'])} tool call(s): what the agent did"):
                            st.dataframe(pd.DataFrame(m["steps"]), hide_index=True, width="stretch")
                    if m.get("status") == "guardrail_tripped":
                        st.caption("Stopped by an input guardrail before the model was called.")
            with st.form("agent_form", clear_on_submit=True, border=False):
                c_in, c_go = st.columns([6, 1], vertical_alignment="bottom")
                typed = c_in.text_input("Your question", placeholder=ex_question,
                                        label_visibility="collapsed")
                if c_go.form_submit_button("Ask", width="stretch") and typed.strip():
                    ss["agent_prompt"] = typed.strip()
                    st.rerun()
    with right:
        with ui.card("v72"):
            ui.show(ui.view_title(5, 2, "Agent settings", "Model, authority and context"))
            st.selectbox("Model", list(AGENT_MODELS), key="agent_model",
                         help="The offline model is scripted Python that follows the routine; it "
                              "does not understand language. Claude or OpenAI need an API key.")
            _provider = AGENT_MODELS[ss.get("agent_model", next(iter(AGENT_MODELS)))]
            if _provider == "openai":
                ss.setdefault("agent_limit", 1.0)
                if os.getenv("OPENAI_MODEL") in OPENAI_CHOICES:
                    ss.setdefault("agent_openai_model", os.environ["OPENAI_MODEL"])
                st.selectbox("OpenAI model", list(OPENAI_CHOICES), format_func=OPENAI_CHOICES.get,
                             key="agent_openai_model")
                st.text_input("OpenAI API key (kept in this session only)", type="password",
                              key="agent_key_openai", help="Leave empty to use OPENAI_API_KEY from your computer.")
                c_lim, c_chk = st.columns(2, vertical_alignment="bottom")
                c_lim.number_input("Stop after spending ($)", 0.1, 20.0, step=0.5, key="agent_limit",
                                   help="Checked before every model call, so the last call can go slightly over.")
                c_chk.button("Check the key", on_click=_check_key, width="stretch",
                             help="Makes one tiny call that costs less than a cent.")
                if ss.get("agent_key_result"):
                    _ok, _msg = ss.pop("agent_key_result")
                    (st.success if _ok else st.error)(_msg)
                _used = _ledger(ss)
                ui.show(ui.note(f"about **${_used['usd']:.3f}** in {_used['calls']} model calls this session. This is "
                                "an estimate; the exact bill is on OpenAI's website. Your question and the readings "
                                "the agent looks up are sent to OpenAI, so use only data you may share.",
                                label="Used"))
            elif _provider == "anthropic":
                st.text_input("Claude API key (kept in this session only)", type="password",
                              key="agent_key_anthropic", help="Leave empty to use ANTHROPIC_API_KEY.")
                st.text_input("Model name (optional)", key="agent_model_name",
                              placeholder="default from ANTHROPIC_MODEL")
            st.radio("Authority level", ["inform", "advise", "workflow"], horizontal=True,
                     key="agent_authority",
                     help="The review paper's scale. Control equipment is not offered: this app "
                          "has no connection to the building.")
            _means = AUTHORITY_MEANING[ss.get("agent_authority", "workflow")]
            ui.show(ui.note(_means[0].upper() + _means[1:], label="Means"))
            st.toggle("Use the operations calendar", key="agent_use_cal",
                      help="Holidays, events and schedule changes. Without them, normal days that "
                           "break the routine end up in the review queue.")
            with st.expander(f"Operations calendar ({len(ctx.calendar)} entries)"):
                if len(ctx.calendar):
                    st.dataframe(ctx.calendar, hide_index=True, width="stretch")
                st.caption("Add days the data cannot know about (holidays, events, tests).")
                ss["agent_cal_extra"] = st.data_editor(
                    ss["agent_cal_extra"], num_rows="dynamic", hide_index=True, width="stretch",
                    key="agent_cal_editor",
                    column_config={"start": st.column_config.DatetimeColumn("Start"),
                                   "end": st.column_config.DatetimeColumn("End"),
                                   "building": st.column_config.TextColumn("Building (blank = all)"),
                                   "note": st.column_config.TextColumn("What happened")})
            if st.button("Clear conversation and queue", width="stretch"):
                ss.pop("agent_sig", None)
                st.rerun()
        with ui.card("v73"):
            ui.show(ui.view_title(5, 3, "How this agent is built",
                                  "OpenAI, A practical guide to building agents"))
            ui.show(ui.notes([
                "**Model** decides the next step: scripted offline, Claude or OpenAI.",
                "**Tools** are this app's own results: episodes, readings, the neighbor check, "
                "the calendar, the triage rules. Action tools only write to the review queue.",
                "**Instructions** follow the proposal: a flag is not a diagnosis.",
                "**Guardrails:** injection and off-topic checks, no equipment commands, the "
                "answer key hidden, approval before an alert is hidden, wording checked for "
                "over-confident claims. Every step goes to `outputs/agent_audit_log.jsonl`.",
            ]))

    with ui.card("v74"):
        ui.show(ui.view_title(5, 4, "Review queue",
                              "What the agent proposes for a person to look at. Nothing is sent."))
        for i, item in enumerate(ss["agent_pending"]):
            c_t, c_a, c_r = st.columns([6, 1, 1], vertical_alignment="center")
            ui.show(ui.note(f"The agent asks to **{item['tool'].replace('_', ' ')}** "
                            f"`{item['args'].get('episode_id', '')}`: {item['args'].get('reason', '')}",
                            label="Approve?"), c_t)
            c_a.button("Approve", key=f"agent_ok_{i}", on_click=_decide_pending, args=(i, True),
                       width="stretch")
            c_r.button("Reject", key=f"agent_no_{i}", on_click=_decide_pending, args=(i, False),
                       width="stretch")
        if ss["agent_queue"]:
            queue = pd.DataFrame(ss["agent_queue"]).sort_values(["priority", "start"])
            st.dataframe(queue, hide_index=True, width="stretch", column_config={
                "episode_id": "Episode", "sensor_id": "Sensor", "location": "Location",
                "start": "Start", "end": "End", "category": "Category",
                "added_by": "Added by", "added_at": "Added",
                "priority": st.column_config.NumberColumn("P", format="%d", width="small"),
                "work_request": st.column_config.TextColumn("Draft work request", width="large"),
                "note": st.column_config.TextColumn("Why", width="large")})
            st.download_button("Download the review queue as CSV", queue.to_csv(index=False).encode(),
                               file_name=f"review_queue_{datetime.now():%Y%m%d_%H%M}.csv",
                               mime="text/csv")
        else:
            ui.show(ui.note("Empty. At the **workflow** level, *Triage all flags* fills it.",
                            label="Queue"))
        if ss["agent_dismissed"]:
            st.caption("Dismissed (approved by a person): " + "; ".join(
                f"{k}: {v}" for k, v in ss["agent_dismissed"].items()))

    if ctx.topology:
        with ui.card("v76"):
            ui.show(ui.view_title(5, 6, "System model",
                                  "How the equipment connects: the agent follows these links to tell a "
                                  "root cause from its downstream effects"))
            eqs = ctx.topology.get("equipment", {})
            rows = [{"Equipment": k, "Type": v.get("type", ""), "Description": v.get("name", ""),
                     "Fed by": ", ".join(f"{x} ({how.replace('_', ' ')})" for how, x in v.get("fed_by", {}).items()),
                     "Serves": ", ".join(v.get("serves", []))} for k, v in eqs.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            ui.show(ui.note("Invented system for the synthetic sample (data/sample/hvac_system.json). For a "
                            "real building the same links come from its BAS points list or a Brick or "
                            "Project Haystack model.", label="Source"))

    with ui.card("v75"):
        ui.show(ui.view_title(5, 5, "Triage of every episode",
                              "The written triage rules (src/agent/triage.py); a category is a "
                              "hypothesis, not a diagnosis"))
        if eps.empty:
            ui.show(ui.note("No flagged readings with the current settings."))
            return
        labels = [v[0] for v in agent_triage.CATEGORIES.values() if v[0] in set(eps["category_label"])]
        if "agent_cats" not in ss or not set(ss["agent_cats"]) <= set(labels):
            ss["agent_cats"] = [lab for lab in labels if "probably" not in lab and "elsewhere" not in lab]
        picked = st.multiselect("Categories", labels, key="agent_cats")
        view = eps[eps["category_label"].isin(picked)] if picked else eps
        has_eq = "points" in view.columns and (view["points"] != view["sensor_id"]).any()
        cols_show = (["episode_id", "priority", "category_label", "equipment", "points", "location", "start",
                      "end", "duration_h", "n_flagged", "steps", "linked_to", "calendar", "rule"] if has_eq else
                     ["episode_id", "priority", "category_label", "sensor_id", "location", "start", "end",
                      "duration_h", "n_flagged", "steps", "neighbors_flagged", "calendar", "rule"])
        st.dataframe(view[[c for c in cols_show if c in view.columns]],
                     hide_index=True, width="stretch", height=300, column_config={
                         "priority": st.column_config.NumberColumn("P", format="%d", width="small"),
                         "episode_id": "Episode", "sensor_id": "Sensor", "location": "Location",
                         "steps": "Flagged by", "calendar": "Calendar", "equipment": "Equipment",
                         "points": "Points flagged", "linked_to": "Root cause",
                         "category_label": "Category", "duration_h": st.column_config.NumberColumn(
                             "Hours", format="%.1f"), "n_flagged": "Flagged",
                         "neighbors_flagged": "Neighbors flagged too",
                         "start": st.column_config.DatetimeColumn("Start", format="MMM DD HH:mm"),
                         "end": st.column_config.DatetimeColumn("End", format="MMM DD HH:mm"),
                         "rule": st.column_config.TextColumn("Why (rule)", width="large")})
        c_sel, c_open = st.columns([4, 2], vertical_alignment="bottom")
        eid = c_sel.selectbox("Episode", view["episode_id"].tolist(), key="agent_open_ep")
        if eid:
            row = eps.set_index("episode_id").loc[eid]
            c_open.button("Open on sheet 03", width="stretch", on_click=open_sensor,
                          args=(row["sensor_id"], str(row["start"])))
        if ctx.topology:
            n_link = int((eps["category"] == "symptom").sum())
            ui.show(ui.note(f"**{n_link}** episodes are linked to a root cause on connected equipment (R8) "
                            "and are hidden by default: pick *Effect of a problem elsewhere* above to see "
                            "them.", label="Linked"))
        if is_sample:
            ui.show(ui.note("The rules were written while looking at this synthetic sample, so how well "
                            "they sort it is a test of the plumbing, not of real-world performance. "
                            "`python scripts/agent_evals.py` grades the agent against the injected "
                            "anomalies.", label="Caveat"))


# ---------------------------------------------------------------------------
# Draw the open sheet (or every sheet, on a Streamlit without lazy tabs)
# ---------------------------------------------------------------------------
for _tab, _render in ((tab_quality, sheet_quality),
                      (tab_how, sheet_how), (tab_detect, sheet_detection),
                      (tab_about, sheet_notes), (tab_agent, sheet_agent)):
    if is_open(_tab):
        with _tab:
            _render()

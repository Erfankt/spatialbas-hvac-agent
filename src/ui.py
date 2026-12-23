"""The "drawing set" interface: design tokens, CSS and small HTML builders.

The dashboard is laid out like a set of construction drawings: a title
block, a standing key, numbered sheets, numbered views and general notes.
The visual rules come from published guidance (see ``DESIGN_BASIS``):

* neutral paper and ink for everything normal; color only on flagged data
* one color per detection step, the same on every sheet, never color alone
* filter and zoom first, then details on demand

This module has no Streamlit dependency except in ``show``/``inject``/
``card``, so the builders can be unit-tested as plain strings.

Tokens here must match ``.streamlit/config.toml``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
T = {
    "canvas": "#EEF1F5",   # page background (light grey, low glare)
    "surface": "#FFFFFF",  # cards, charts
    "tint": "#F4F6F9",     # table headers, quiet fills
    "ink": "#0F1B2D",      # primary text            15.3:1 on canvas
    "ink2": "#46556A",     # secondary text           6.7:1 on canvas
    "muted": "#5F6C7D",    # labels, axis ticks       4.7:1 on canvas
    "rule": "#D5DBE3",     # hairlines
    "rule2": "#B8C2CE",    # stronger rules, axis lines
    "grid": "#E6EAEF",     # chart gridlines
    "cobalt": "#123A8C",   # brand, controls (never data)
    "link": "#1C4FBF",
    "sky": "#9EC5F4",      # labels on cobalt          5.9:1 on cobalt
    "line": "#2B3A4F",     # the measurement trace
    "ref": "#8794A5",      # setpoints and reference lines
    "alarm": "#B3261E",    # an active alarm on the live sheet, always with its number   6.5:1 on white
    "band": "rgba(70,85,106,0.10)",   # usual range behind a trend
    "shade": "rgba(70,85,106,0.06)",  # context spans
}

SANS = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif'
COND = '"IBM Plex Sans Condensed", "IBM Plex Sans", system-ui, sans-serif'
MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Consolas, monospace'

# Sequential single-hue ramp for "how many flags" (light = few, dark = many).
FLAG_RAMP = ("#86B6EF", "#5598E7", "#2A78D6", "#1C5CAB", "#0D366B")


@dataclass(frozen=True)
class Step:
    """One detection step. Its color is the only color the charts use for it."""

    key: str
    n: int
    name: str
    flag: str       # boolean column in the pipeline output
    color: str
    asks: str


# Pipeline order. Colors validated in this order on a white surface
# (lightness band, chroma, color-vision-deficiency separation, >= 3:1
# contrast). Amber and orange are too close for charts that overlay all
# four at once, so those charts separate the steps by position (lanes).
STEPS = (
    Step("constant", 1, "Constant window", "flatline_flag", "#C98500",
         "Has the sensor stopped changing?"),
    Step("seasonal", 2, "Seasonal baseline", "seasonal_flag", "#C2408F",
         "Far from its usual value for this time?"),
    Step("zscore", 3, "Rolling z-score", "baseline_flag", "#EB6834",
         "Did the leftover jump suddenly?"),
    Step("iforest", 4, "Isolation Forest", "if_flag", "#199E70",
         "An unusual combination of facts?"),
)
STEP = {s.key: s for s in STEPS}
STEP_COLORS = {s.key: s.color for s in STEPS}

# Sheet index: (number, tab label, title, one-line purpose). Tab labels are
# kept short so all six fit on a laptop screen beside the sidebar.
SHEETS = (
    (1, "Data quality", "Data quality",
     "What was loaded and whether it is fit to analyze. Nothing is filled in "
     "or dropped silently."),
    (2, "How it works", "How it works",
     "The four detection steps in order, each shown on a real moment from "
     "the synthetic sample."),
    (3, "Detection", "Detection",
     "Pick a sensor on the model, read its trend, and list every flagged "
     "reading."),
    (4, "Notes", "Notes & limitations",
     "What the application does, what it cannot tell you, and the basis for "
     "this interface."),
    (5, "Agent", "Review agent",
     "An AI agent that sorts the flags into episodes, checks their context and "
     "drafts the review queue. A person approves anything that hides an alert."),
)
SHEET_COUNT = len(SHEETS)
# The cover sheet, shown only while the live building is the data source.
LIVE_SHEET = (0, "Live", "Live building",
              "An imaginary building that keeps running. New readings arrive every second, things break without "
              "warning, and the app has to notice.")

REVISIONS = (
    ("A", "Nov 8, 2026", "First issue: rolling z-score, Isolation Forest, "
                         "constant-window check."),
    ("B", "Nov 16, 2026", "Fourier seasonal baseline added."),
    ("C", "Nov 17, 2026", "Steps layered into one pipeline; building model; "
                          "step-by-step explainers; synthetic sample v2."),
    ("D", "Nov 18, 2026", "Drawing-set interface and Overview sheet."),
    ("E", "Nov 18, 2026", "Overview and Comparison sheets removed; four sheets, 01 to 04."),
    ("F", "Dec 10, 2026", "Sheet 05: review agent (episodes, triage rules, review queue, "
                          "approvals), built on OpenAI's practical guide to agents."),
    ("G", "Dec 11, 2026", "HVAC system simulation (plant to zones, 78 points) as the default sample; "
                          "commands kept as context; equipment checks and root-cause linking in the "
                          "agent's triage; system model view."),
    ("H", "Dec 22, 2026", "Sheet 00: the live building. Simulated readings arrive one after another, problems happen "
                          "at random, and detection uses only the past."),
    ("I", "Dec 23, 2026", "Review agent: new written instructions, OpenAI connection updated, key check, "
                          "cost estimate and spending limit."),
    ("J", "Dec 23, 2026", "The live building runs on the real clock and keeps a record: it continues the saved year and "
                          "fills the time the app was closed. The earlier version stays as the fast demo."),
)
REV = REVISIONS[-1][0]

# What the interface design rests on. Shown on the last sheet.
DESIGN_BASIS = (
    ("Color is reserved for flagged data",
     "Screens stay grey and ink; on charts of your data, color appears only "
     "on readings a step flagged, so the eye goes there first. Each color "
     "means one step and nothing else.",
     "ANSI/ISA-101.01-2015, Human Machine Interfaces for Process Automation "
     "Systems; Hollifield, Oliver, Nimmo & Habibi, The High Performance HMI "
     "Handbook (2008)."),
    ("Never color alone",
     "Every step also has a number, a name and its own lane, so the charts "
     "read correctly in greyscale and with color-vision deficiency. Text "
     "meets a 4.5:1 contrast ratio and chart marks 3:1.",
     "W3C, Web Content Accessibility Guidelines 2.2, success criteria 1.4.1, "
     "1.4.3 and 1.4.11."),
    ("Filter, zoom, then details",
     "Sidebar filters narrow the data; charts zoom into a period; a single "
     "sensor's readings come last, on demand.",
     "Shneiderman, The Eyes Have It: A Task by Data Type Taxonomy for "
     "Information Visualizations, IEEE Symposium on Visual Languages (1996)."),
    ("Position before color",
     "Steps are compared by where a mark sits on a shared time axis, which "
     "people judge more accurately than hue, area or angle.",
     "Cleveland & McGill, Graphical Perception, Journal of the American "
     "Statistical Association 79(387), 1984."),
    ("Ink for data, not decoration",
     "Hairline grids, no chart frames, no 3D effects, no gradients; the "
     "usual range sits behind each trend as a quiet band.",
     "Tufte, The Visual Display of Quantitative Information (1983)."),
    ("Drawing-set conventions",
     "Title block, sheet index, view tags (view number over sheet number), "
     "keynotes, general notes and a revision table are borrowed from "
     "construction documents, so the layout is familiar to the people who "
     "run buildings. Sheet numbers here are simply 01 to 05.",
     "National Institute of Building Sciences, United States National CAD "
     "Standard, Uniform Drawing System."),
)


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
def _root() -> str:
    names = {"canvas", "surface", "tint", "ink", "ink2", "muted", "rule",
             "rule2", "grid", "cobalt", "link", "sky", "line", "ref", "alarm"}
    pairs = [f"--sb-{k}:{v}" for k, v in T.items() if k in names]
    pairs += [f"--sb-s{s.n}:{s.color}" for s in STEPS]
    pairs += [f"--sb-sans:{SANS}", f"--sb-cond:{COND}", f"--sb-mono:{MONO}"]
    return ":root{" + ";".join(pairs) + "}"


_CSS = r"""
/* ---- page ------------------------------------------------------------- */
.stApp{background:var(--sb-canvas)}
[data-testid="stMainBlockContainer"]{max-width:1500px;padding-left:2.25rem;padding-right:2.25rem}
@media (max-width:820px){[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem}}
[data-testid="stSidebar"]{background:var(--sb-surface)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--sb-ink2);opacity:1}
[data-testid="stCaptionContainer"] p{font-size:13px;line-height:1.5}

/* ---- title block ------------------------------------------------------ */
/* One row when there is room; two balanced rows on a laptop beside the
   sidebar; a compact stack on a phone. .sb-mast is the size container. */
.sb-mast{container-type:inline-size}
.sb-tb{display:grid;gap:1px;grid-template-columns:auto minmax(170px,1fr) auto auto auto auto;
  background:#4C68A8;border:1px solid var(--sb-cobalt);border-radius:4px 4px 0 0;overflow:hidden;
  font-family:var(--sb-sans);color:#fff}
.sb-tb>div{background:var(--sb-cobalt);padding:9px 16px 10px;display:flex;flex-direction:column;
  justify-content:center;gap:1px;min-width:0}
.sb-tb .k{font-family:var(--sb-cond);font-weight:500;font-size:10.5px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--sb-sky);white-space:nowrap}
.sb-tb .v{font-size:14px;font-weight:500;line-height:1.3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sb-tb .m{font-family:var(--sb-mono);font-size:13px;font-weight:400}
.sb-tb .sb-brand{flex-direction:row;align-items:center;justify-content:flex-start;gap:10px;padding-right:22px}
.sb-tb .sb-grow .v{white-space:normal;line-height:1.22}
.sb-word{font-size:20px;font-weight:600;letter-spacing:-.01em;white-space:nowrap}
.sb-word span{font-family:var(--sb-mono);font-weight:500;font-size:15px;letter-spacing:.06em;color:var(--sb-sky);margin-left:1px}
.sb-mark{width:17px;height:17px;border:2px solid #fff;position:relative;flex:none;box-sizing:border-box}
.sb-mark::after{content:"";position:absolute;width:5px;height:5px;border-radius:50%;background:var(--sb-sky);right:2px;top:2px}
.sb-tb .sb-sheetno{align-items:flex-end;text-align:right}
.sb-tb .sb-sheetno .v{font-family:var(--sb-mono);font-size:19px;font-weight:500;line-height:1.1;overflow:visible}
.sb-tb .sb-sheetno .v small{font-size:12px;font-weight:400;color:var(--sb-sky)}
.sb-tbstamp{display:inline-block;border:1px solid var(--sb-sky);color:var(--sb-sky);font-family:var(--sb-cond);
  font-weight:600;font-size:10px;letter-spacing:.14em;text-transform:uppercase;padding:0 5px;border-radius:2px;
  margin-left:8px;vertical-align:1px}
@container (max-width:1010px){
  .sb-tb{grid-template-columns:auto minmax(0,1fr) auto}
  .sb-tb .sb-brand{grid-area:1/1}.sb-tb .sb-grow{grid-area:1/2}.sb-tb .sb-sheetno{grid-area:1/3}
  .sb-tb .sb-c-data{grid-area:2/1}.sb-tb .sb-c-period{grid-area:2/2}.sb-tb .sb-c-sensors{grid-area:2/3}
}
@container (max-width:560px){
  .sb-tb{grid-template-columns:minmax(0,1fr) auto}
  .sb-tb .sb-brand{grid-area:1/1}.sb-tb .sb-sheetno{grid-area:1/2}
  .sb-tb .sb-grow{grid-area:2/1/auto/-1}.sb-tb .sb-c-data{grid-area:3/1/auto/-1}
  .sb-tb .sb-c-period{grid-area:4/1}.sb-tb .sb-c-sensors{grid-area:4/2}
}

/* ---- key strip -------------------------------------------------------- */
.sb-key{display:flex;flex-wrap:wrap;align-items:center;gap:5px 18px;background:var(--sb-surface);
  border:1px solid var(--sb-rule);border-top:0;border-radius:0 0 4px 4px;padding:8px 16px;
  font-family:var(--sb-sans);font-size:13px;color:var(--sb-ink2)}
.sb-lab{font-family:var(--sb-cond);font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;
  color:var(--sb-muted);font-weight:600;white-space:nowrap}
.sb-chip{display:inline-flex;align-items:center;gap:6px;color:var(--sb-ink);white-space:nowrap}
.sb-chip i{width:10px;height:10px;border-radius:2px;display:inline-block;flex:none}
.sb-chip .n{font-family:var(--sb-mono);font-size:12px;color:var(--sb-muted)}
.sb-key .sb-gn{margin-left:auto;color:var(--sb-ink2)}
.sb-key .sb-gn b{color:var(--sb-ink);font-weight:600}
@container (max-width:1240px){.sb-key .sb-gn{margin-left:0;flex-basis:100%}}

/* ---- sheet header ----------------------------------------------------- */
.sb-sheet{display:flex;align-items:flex-start;gap:16px;margin:4px 0 0;font-family:var(--sb-sans)}
.sb-sheet .no{font-family:var(--sb-mono);font-weight:500;font-size:34px;line-height:1;color:var(--sb-cobalt);
  padding-top:1px;letter-spacing:-.02em}
.sb-sheet .ti{font-weight:600;font-size:23px;line-height:1.15;color:var(--sb-ink);letter-spacing:-.012em}
.sb-sheet .pu{margin-top:4px;color:var(--sb-ink2);font-size:14.5px;line-height:1.45;max-width:84ch}

/* ---- view title (callout bubble: view number over sheet number) -------- */
.sb-fig{display:flex;align-items:center;gap:12px;font-family:var(--sb-sans);margin:2px 0 0}
.sb-bub{width:36px;height:36px;border:1.5px solid var(--sb-ink);border-radius:50%;flex:none;box-sizing:border-box;
  display:grid;grid-template-rows:1fr 1fr;background:var(--sb-surface);font-family:var(--sb-mono);color:var(--sb-ink);
  line-height:1;text-align:center;overflow:hidden}
.sb-bub span{display:flex;align-items:center;justify-content:center;font-size:10px}
.sb-bub span:first-child{border-bottom:1.5px solid var(--sb-ink);font-size:12.5px;font-weight:500;padding-top:3px}
.sb-bub span:last-child{padding-bottom:3px;color:var(--sb-ink2)}
.sb-figt{flex:1;min-width:0;display:grid;grid-template-rows:auto auto}
.sb-figt .t{font-weight:600;font-size:15.5px;line-height:1.25;color:var(--sb-ink);padding-bottom:3px;
  border-bottom:1.5px solid var(--sb-ink)}
.sb-figt .s{font-size:12.5px;line-height:1.4;color:var(--sb-ink2);padding-top:3px}

/* ---- section rule (a dimension line) ----------------------------------- */
.sb-dim{display:flex;align-items:center;gap:10px;margin:16px 0 0;font-family:var(--sb-cond);font-weight:600;
  font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--sb-ink2);white-space:nowrap}
.sb-dim::after{content:"";flex:1;height:9px;border-left:1.5px solid var(--sb-rule2);border-right:1.5px solid var(--sb-rule2);
  background:linear-gradient(var(--sb-rule2),var(--sb-rule2)) center/100% 1.5px no-repeat}

/* ---- stat tiles ------------------------------------------------------- */
.sb-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(178px,1fr));gap:10px;font-family:var(--sb-sans)}
.sb-tile{background:var(--sb-surface);border:1px solid var(--sb-rule);border-radius:4px;padding:11px 14px 12px;
  display:flex;flex-direction:column;gap:3px;min-width:0}
.sb-tile .k{font-family:var(--sb-cond);font-weight:600;font-size:11px;letter-spacing:.11em;text-transform:uppercase;
  color:var(--sb-muted)}
.sb-tile .k .sym{text-transform:none;letter-spacing:0;font-family:var(--sb-sans);font-weight:500;font-size:12.5px;
  color:var(--sb-ink2);margin-left:5px}
.sb-tile .v{font-weight:600;font-size:26px;line-height:1.15;color:var(--sb-ink);letter-spacing:-.015em;
  font-variant-numeric:proportional-nums;overflow-wrap:anywhere}
.sb-tile .v small{font-size:14px;font-weight:500;color:var(--sb-ink2);margin-left:5px;letter-spacing:0}
.sb-tile .v.id{font-family:var(--sb-mono);font-weight:500;font-size:21px;letter-spacing:-.01em;padding:3px 0 2px}
.sb-tile .s{font-size:12.5px;color:var(--sb-ink2);line-height:1.4}

/* ---- notes ------------------------------------------------------------ */
.sb-note{font-family:var(--sb-sans);font-size:13px;line-height:1.5;color:var(--sb-ink2);margin:0;max-width:110ch}
.sb-note .sb-lab{margin-right:8px;color:var(--sb-ink2)}
.sb-note b{color:var(--sb-ink);font-weight:600}
.sb-notes{font-family:var(--sb-sans)}
.sb-notes ol{margin:0;padding:0;list-style:none;counter-reset:sbn}
.sb-notes li{counter-increment:sbn;display:grid;grid-template-columns:30px 1fr;padding:8px 0;
  border-top:1px solid var(--sb-rule);font-size:14px;color:var(--sb-ink);line-height:1.5}
.sb-notes li:first-child{border-top:0;padding-top:2px}
.sb-notes li::before{content:counter(sbn) ".";font-family:var(--sb-mono);font-size:12.5px;color:var(--sb-muted);padding-top:2px}
.sb-notes li b{font-weight:600}
.sb-notes code,.sb-note code,.sb-sheet code{font-family:var(--sb-mono);font-size:.9em;background:var(--sb-tint);
  border:1px solid var(--sb-rule);border-radius:2px;padding:0 4px;color:var(--sb-ink)}

/* ---- keynotes (lettered tags that match a chart) ------------------------ */
.sb-keys{display:flex;flex-wrap:wrap;gap:6px 22px;font-family:var(--sb-sans);font-size:13px;color:var(--sb-ink2);align-items:center}
.sb-keys .it{display:inline-flex;align-items:baseline;gap:7px;min-width:0}
.sb-keys .it .sb-tag{flex:none;align-self:center}
.sb-keys .d{white-space:nowrap}
.sb-tag{display:inline-flex;align-items:center;justify-content:center;min-width:18px;height:18px;box-sizing:border-box;
  border:1.5px solid var(--sb-ink2);border-radius:2px;font-family:var(--sb-mono);font-size:11px;font-weight:500;
  color:var(--sb-ink);background:var(--sb-surface);padding:0 3px}
.sb-keys .d{font-weight:500;color:var(--sb-ink)}

/* ---- stamps ----------------------------------------------------------- */
.sb-stamp{display:inline-block;border:1.5px solid var(--sb-ink2);color:var(--sb-ink2);font-family:var(--sb-cond);
  font-weight:600;font-size:11px;letter-spacing:.14em;text-transform:uppercase;padding:2px 8px;border-radius:2px;
  transform:rotate(-1.5deg);white-space:nowrap}
.sb-stamps{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;justify-content:flex-end}

/* ---- quality checks ---------------------------------------------------- */
.sb-checks{display:grid;gap:0;font-family:var(--sb-sans)}
.sb-check{display:grid;grid-template-columns:92px 1fr;gap:10px;padding:8px 0;border-top:1px solid var(--sb-rule);
  font-size:14px;line-height:1.5;color:var(--sb-ink)}
.sb-check:first-child{border-top:0;padding-top:2px}
.sb-check .g{font-family:var(--sb-cond);font-weight:600;font-size:11px;letter-spacing:.12em;text-transform:uppercase;
  color:var(--sb-ink2);padding-top:3px;white-space:nowrap}
.sb-check.warn .g{color:var(--sb-ink)}

/* ---- ranked review rows ------------------------------------------------ */
.sb-row{display:grid;grid-template-columns:minmax(150px,1.1fr) minmax(120px,2fr) auto;gap:6px 16px;align-items:center;
  font-family:var(--sb-sans);min-width:0}
.sb-row .id{font-family:var(--sb-mono);font-size:13.5px;font-weight:500;color:var(--sb-ink)}
.sb-row .loc{font-size:12.5px;color:var(--sb-ink2);line-height:1.35}
.sb-row .ct{font-weight:600;font-size:15px;color:var(--sb-ink);text-align:right;white-space:nowrap}
.sb-row .ct small{display:block;font-weight:400;font-size:11.5px;color:var(--sb-muted)}
.sb-seg{display:flex;gap:2px;height:10px;width:100%}
.sb-seg i{display:block;height:100%;border-radius:2px;min-width:3px}
.sb-alarms{display:grid;font-family:var(--sb-sans)}
.sb-alarm{display:grid;grid-template-columns:46px 1fr auto;gap:2px 10px;padding:9px 0 9px 10px;
  border-top:1px solid var(--sb-rule);border-left:4px solid transparent}
.sb-alarm:first-child{border-top:0}
.sb-alarm .a{font-family:var(--sb-mono);font-size:13.5px;font-weight:500;color:var(--sb-ink2)}
.sb-alarm .t{font-weight:600;font-size:14px;color:var(--sb-ink);line-height:1.35}
.sb-alarm .w{grid-column:2 / -1;font-size:12.5px;color:var(--sb-ink2);line-height:1.4}
.sb-alarm .st{font-family:var(--sb-cond);font-weight:600;font-size:11px;letter-spacing:.1em;text-transform:uppercase;
  color:var(--sb-muted);white-space:nowrap;padding-top:2px}
.sb-alarm.on{border-left-color:var(--sb-alarm)}
.sb-alarm.on .a,.sb-alarm.on .st{color:var(--sb-alarm)}
.sb-alarm.low{border-left-color:var(--sb-ref)}
.sb-alarm.past .t{font-weight:500;color:var(--sb-ink2)}
.sb-row .bd{font-size:12px;color:var(--sb-ink2);margin-top:4px;line-height:1.35}
@media (max-width:700px){.sb-row{grid-template-columns:1fr auto}.sb-row .mid{grid-column:1 / -1;grid-row:2}}

/* ---- pipeline diagram -------------------------------------------------- */
.sb-pipe{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;font-family:var(--sb-sans);align-items:stretch}
.sb-pstep{position:relative;padding-right:44px;display:flex;flex-direction:column}
.sb-pstep:last-child{padding-right:0}
.sb-pbox{background:var(--sb-surface);border:1.5px solid var(--sb-ink);border-radius:3px;padding:12px 13px 13px;
  display:flex;flex-direction:column;gap:8px;flex:1}
.sb-phead{display:flex;align-items:center;gap:9px}
.sb-pnum{width:26px;height:26px;border-radius:50%;box-sizing:border-box;border:3px solid var(--c);flex:none;
  display:flex;align-items:center;justify-content:center;font-family:var(--sb-mono);font-size:12.5px;font-weight:500;
  color:var(--sb-ink);background:var(--sb-surface)}
.sb-pname{font-weight:600;font-size:15px;line-height:1.2;color:var(--sb-ink)}
.sb-pask{font-size:13px;line-height:1.4;color:var(--sb-ink2)}
.sb-parrow{position:absolute;right:5px;top:calc(50% - 16px);width:34px;height:0;border-top:1.5px solid var(--sb-ink)}
.sb-parrow::after{content:"";position:absolute;right:-1px;top:-5.5px;border-left:8px solid var(--sb-ink);
  border-top:4.5px solid transparent;border-bottom:4.5px solid transparent}
.sb-ppass{margin-top:8px;font-size:12px;line-height:1.35;color:var(--sb-ink2);min-height:2.7em;padding-left:2px}
.sb-ppass b{font-family:var(--sb-cond);font-weight:600;font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;
  color:var(--sb-muted);display:block}
.sb-pipecap{font-family:var(--sb-sans);font-size:13px;color:var(--sb-ink2);margin:0 0 10px}
@media (max-width:900px){
  .sb-pipe{grid-template-columns:1fr}
  .sb-pstep{padding-right:0;padding-bottom:30px}
  .sb-pstep:last-child{padding-bottom:0}
  .sb-parrow{right:auto;left:24px;top:auto;bottom:4px;width:0;height:20px;border-top:0;border-left:1.5px solid var(--sb-ink)}
  .sb-parrow::after{right:auto;left:-5.5px;top:auto;bottom:-1px;border-left:4.5px solid transparent;
    border-right:4.5px solid transparent;border-top:8px solid var(--sb-ink);border-bottom:0}
  .sb-ppass{min-height:0;position:absolute;left:44px;bottom:6px;margin:0}
  .sb-ppass b{display:inline;margin-right:6px}
}

/* ---- per-step heading line, sensor facts, stamps in a view title ---------- */
.sb-sl{display:flex;flex-wrap:wrap;align-items:center;gap:7px;font-family:var(--sb-sans);font-size:14px;color:var(--sb-ink)}
.sb-sl i{width:10px;height:10px;border-radius:2px;display:inline-block;flex:none}
.sb-sl .n{font-family:var(--sb-mono);font-size:12px;color:var(--sb-muted)}
.sb-sl b{font-weight:600}
.sb-sl .sb-sl-s{color:var(--sb-ink2);font-size:13px;margin-left:4px}
.sb-facts{display:grid;gap:5px;font-family:var(--sb-sans);font-size:13.5px;color:var(--sb-ink);padding-bottom:6px}
.sb-facts>div{display:flex;flex-wrap:wrap;align-items:center;gap:4px 14px}
.sb-facts .sb-lab{min-width:86px}
.sb-facts .loc{font-weight:500}
.sb-facts .sb-chip b{font-weight:600;margin-left:1px}
.sb-figst{display:flex;gap:8px;align-items:center;flex:none;padding-left:6px}
@media (max-width:700px){.sb-figst{display:none}}

/* ---- revision table ---------------------------------------------------- */
.sb-rev{width:100%;border-collapse:collapse;font-family:var(--sb-sans);font-size:13.5px;color:var(--sb-ink)}
.sb-rev th{font-family:var(--sb-cond);font-weight:600;font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;
  color:var(--sb-muted);text-align:left;padding:0 10px 6px 0;border-bottom:1.5px solid var(--sb-ink)}
.sb-rev td{padding:7px 10px 7px 0;border-bottom:1px solid var(--sb-rule);vertical-align:top;line-height:1.45}
.sb-rev td.m{font-family:var(--sb-mono);font-size:12.5px;white-space:nowrap;color:var(--sb-ink)}
.sb-rev tr:last-child td{border-bottom:0}

/* ---- design basis ------------------------------------------------------ */
.sb-basis{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:0 28px;font-family:var(--sb-sans)}
.sb-basis>div{padding:10px 0 11px;border-top:1px solid var(--sb-rule)}
.sb-basis .h{font-weight:600;font-size:14px;color:var(--sb-ink)}
.sb-basis .p{font-size:13.5px;line-height:1.5;color:var(--sb-ink);margin-top:2px}
.sb-basis .r{font-size:12.5px;line-height:1.45;color:var(--sb-ink2);margin-top:5px}

/* ---- sidebar ----------------------------------------------------------- */
.sb-side{font-family:var(--sb-sans);display:flex;align-items:center;gap:9px;color:var(--sb-ink);padding:0 0 4px}
.sb-side .sb-mark{border-color:var(--sb-cobalt);width:15px;height:15px}
.sb-side .sb-mark::after{background:var(--sb-cobalt);width:4px;height:4px}
.sb-side .sb-word{font-size:17px;color:var(--sb-ink)}
.sb-side .sb-word span{font-size:13px;color:var(--sb-cobalt)}
.sb-sidelab{font-family:var(--sb-cond);font-weight:600;font-size:11px;letter-spacing:.14em;text-transform:uppercase;
  color:var(--sb-ink2);border-bottom:1.5px solid var(--sb-ink);padding:8px 0 4px;display:flex;gap:8px;align-items:baseline}
.sb-sidelab span{font-family:var(--sb-mono);font-weight:400;font-size:11px;letter-spacing:0;color:var(--sb-muted)}

/* ---- Streamlit elements ------------------------------------------------ */
/* Sheets (tabs): a drawing index with numbered tags. */
[data-testid="stTabs"] [role="tablist"]{gap:2px}
[data-testid="stTab"]{font-family:var(--sb-cond);padding-left:10px;padding-right:14px;flex-shrink:0}
[data-testid="stTab"] p{font-family:var(--sb-cond);font-weight:600;font-size:13.5px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--sb-ink2);white-space:nowrap}
[data-testid="stTab"][aria-selected="true"] p{color:var(--sb-ink)}
[data-testid="stTab"] code{font-family:var(--sb-mono);font-size:11px;font-weight:500;letter-spacing:0;
  background:var(--sb-surface);color:var(--sb-ink2);border:1px solid var(--sb-rule2);border-radius:2px;
  padding:1px 4px;margin-right:8px;white-space:nowrap}
[data-testid="stTab"][aria-selected="true"] code{background:var(--sb-cobalt);border-color:var(--sb-cobalt);color:#fff}
[data-testid="stTab"]:hover code{border-color:var(--sb-cobalt)}

/* Rows of cards wrap to a single column when they would get too narrow. */
div[class*="st-key-pair_"]>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:min(100%,410px)}
div[class*="st-key-trio_"]>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:min(100%,290px)}
.st-key-review_rows [data-testid="stHorizontalBlock"]{flex-wrap:nowrap;align-items:center}
.st-key-review_rows [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child{flex:1 1 0;min-width:0}
.st-key-review_rows [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child{flex:0 0 94px;min-width:94px}

/* View cards: a keyed container named card_* is a white card. */
div[class*="st-key-card_"]{background:var(--sb-surface);border-color:var(--sb-rule)}
[data-testid="stExpander"] details{background:var(--sb-surface);border-color:var(--sb-rule)}
[data-testid="stExpander"] summary p{font-weight:600}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:var(--sb-tint)}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p{font-weight:500}
iframe[data-testid="stIFrame"]{border:0;background:var(--sb-surface)}
[data-testid="stMarkdownContainer"] :not(pre)>code{font-family:var(--sb-mono);font-size:.88em;color:var(--sb-ink);
  background:var(--sb-tint);border:1px solid var(--sb-rule);border-radius:2px;padding:0 4px}
[data-testid="stTab"] [data-testid="stMarkdownContainer"] code{font-size:11px}
[data-testid="stMetric"]{background:var(--sb-surface);border:1px solid var(--sb-rule);border-radius:4px;padding:10px 14px}
"""


def css() -> str:
    """All custom CSS for the app, as one string."""
    return _root() + _CSS


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------
def esc(text) -> str:
    return escape(str(text), quote=True)


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")


def fmt(text) -> str:
    """Escape ``text``, then allow ``**bold**`` and `` `code` ``."""
    out = esc(text)
    out = _BOLD.sub(r"<b>\1</b>", out)
    return _CODE.sub(r"<code>\1</code>", out)


def step_chip(step: Step) -> str:
    return (f'<span class="sb-chip"><i style="background:{step.color}"></i>'
            f'<span class="n">{step.n}</span>{esc(step.name)}</span>')


# ---------------------------------------------------------------------------
# Builders (each returns an HTML string)
# ---------------------------------------------------------------------------
def wordmark() -> str:
    return ('<span class="sb-mark" aria-hidden="true"></span>'
            '<span class="sb-word">Spatial<span>BAS</span></span>')


def title_block(project: str, data: str, period: str, sensors: str,
                sheet: int | None = None, synthetic: bool = False) -> str:
    """The cobalt band across the top, as on a drawing sheet."""
    stamp_html = ('<span class="sb-tbstamp" title="Synthetic readings with '
                  'planted anomalies, not a real building">Synthetic</span>'
                  if synthetic else "")
    sheet_html = (f'{sheet:02d}<small>/{SHEET_COUNT:02d}</small>' if sheet is not None
                  else f'{SHEET_COUNT:02d}<small> sheets</small>')
    return (
        '<div class="sb-tb" role="banner">'
        f'<div class="sb-brand">{wordmark()}</div>'
        f'<div class="sb-grow"><span class="k">Project</span>'
        f'<span class="v">{esc(project)}</span></div>'
        f'<div class="sb-c-data"><span class="k">Data</span>'
        f'<span class="v">{esc(data)}{stamp_html}</span></div>'
        f'<div class="sb-c-period"><span class="k">Period</span>'
        f'<span class="v m">{esc(period)}</span></div>'
        f'<div class="sb-c-sensors"><span class="k">Sensors</span>'
        f'<span class="v m">{esc(sensors)}</span></div>'
        f'<div class="sb-sheetno"><span class="k">Sheet · Rev {esc(REV)}</span>'
        f'<span class="v">{sheet_html}</span></div>'
        '</div>')


def key_strip(note: str) -> str:
    """The standing legend: step colors always appear with number and name."""
    chips = "".join(step_chip(s) for s in STEPS)
    return (f'<div class="sb-key"><span class="sb-lab">Key · flagged by</span>'
            f'{chips}<span class="sb-gn">{fmt(note)}</span></div>')


def masthead(project: str, data: str, period: str, sensors: str,
             note: str, sheet: int | None = None,
             synthetic: bool = False) -> str:
    return ('<div class="sb-mast">'
            + title_block(project, data, period, sensors, sheet, synthetic)
            + key_strip(note) + "</div>")


def sheet_header(number: int, title: str, purpose: str) -> str:
    return (f'<div class="sb-sheet"><div class="no" aria-hidden="true">{number:02d}</div>'
            f'<div><div class="ti" role="heading" aria-level="2">{esc(title)}</div>'
            f'<div class="pu">{fmt(purpose)}</div></div></div>')


def view_title(sheet: int, number: int, title: str, sub: str = "",
               stamps: list[str] | None = None) -> str:
    """A drawing-style view title: bubble (view over sheet), title, sub line."""
    marks = (f'<div class="sb-figst">{"".join(stamp(t) for t in stamps)}</div>'
             if stamps else "")
    return (
        f'<div class="sb-fig" role="group" aria-label="View {sheet}-{number}: {esc(title)}">'
        f'<div class="sb-bub" title="View {number} on sheet {sheet:02d}" aria-hidden="true">'
        f'<span>{number}</span><span>{sheet:02d}</span></div>'
        f'<div class="sb-figt"><div class="t" role="heading" aria-level="3">{esc(title)}</div>'
        f'<div class="s">{fmt(sub) if sub else "&nbsp;"}</div></div>{marks}</div>')


def section(label: str) -> str:
    return f'<div class="sb-dim" role="heading" aria-level="3">{esc(label)}</div>'


def tiles(items: list[dict]) -> str:
    """Stat tiles.

    Each item: label, value, and optionally unit, sub, mono (an identifier
    rather than a number) and sym (a math symbol shown beside the label in
    its own case, since labels are upper-cased).
    """
    out = ['<div class="sb-tiles">']
    for it in items:
        unit = f'<small>{esc(it["unit"])}</small>' if it.get("unit") else ""
        cls = "v id" if it.get("mono") else "v"
        sub = f'<div class="s">{fmt(it["sub"])}</div>' if it.get("sub") else ""
        sym = f'<span class="sym">{esc(it["sym"])}</span>' if it.get("sym") else ""
        out.append(f'<div class="sb-tile"><div class="k">{esc(it["label"])}{sym}</div>'
                   f'<div class="{cls}">{esc(it["value"])}{unit}</div>{sub}</div>')
    out.append("</div>")
    return "".join(out)


def note(text: str, label: str = "Note") -> str:
    return (f'<p class="sb-note"><span class="sb-lab">{esc(label)}</span>'
            f'{fmt(text)}</p>')


def notes(items: list[str]) -> str:
    """Numbered general notes."""
    lis = "".join(f"<li><span>{fmt(t)}</span></li>" for t in items)
    return f'<div class="sb-notes"><ol>{lis}</ol></div>'


def keynotes(items: list[tuple[str, str, str]]) -> str:
    """Lettered tags matching marks on a chart: (tag, when, what)."""
    its = "".join(
        f'<span class="it"><span class="sb-tag">{esc(tag)}</span>'
        f'<span class="d">{esc(when)}</span>{esc(what)}</span>'
        for tag, when, what in items)
    return f'<div class="sb-keys"><span class="sb-lab">Keynotes</span>{its}</div>'


def stamp(text: str) -> str:
    return f'<span class="sb-stamp">{esc(text)}</span>'


def stamps(texts: list[str]) -> str:
    return '<div class="sb-stamps">' + "".join(stamp(t) for t in texts) + "</div>"


def checks(issues: list[tuple[str, str]]) -> str:
    """Data-quality findings as (severity, message), shown without color."""
    rows = []
    marks = {"warning": ("&#9650;", "Check"), "ok": ("&#10003;", "Pass")}
    for severity, message in issues:
        warn = severity == "warning"
        glyph, word = marks.get(severity, ("&#9679;", "Info"))
        rows.append(f'<div class="sb-check{" warn" if warn else ""}">'
                    f'<span class="g">{glyph}&nbsp; {word}</span>'
                    f'<span>{fmt(message)}</span></div>')
    return '<div class="sb-checks">' + "".join(rows) + "</div>"


def seg_bar(parts: list[tuple[Step, int]], scale_max: int) -> str:
    """A thin bar split by step; widths share ``scale_max`` across rows."""
    total = sum(n for _, n in parts)
    if total <= 0 or scale_max <= 0:
        return '<div class="sb-seg"></div>'
    segs = "".join(
        f'<i style="background:{s.color};flex:{n} 1 0" '
        f'title="{esc(s.name)}: {n:,}"></i>'
        for s, n in parts if n > 0)
    width = max(4.0, 100.0 * total / scale_max)
    return f'<div class="sb-seg" style="width:{width:.1f}%">{segs}</div>'


def review_row(sensor: str, location: str, parts: list[tuple[Step, int]],
               total: int, scale_max: int) -> str:
    """One ranked sensor: id, where it is, a bar by step, and the count."""
    breakdown = " · ".join(f"{s.name} {n:,}" for s, n in parts if n > 0)
    return (
        '<div class="sb-row">'
        f'<div><div class="id">{esc(sensor)}</div><div class="loc">{esc(location)}</div></div>'
        f'<div class="mid">{seg_bar(parts, scale_max)}<div class="bd">{esc(breakdown)}</div></div>'
        f'<div class="ct">{total:,}<small>flagged</small></div>'
        '</div>')


def alarm_rows(items: list[dict]) -> str:
    """The alarm list. Each item: aid, title, where, state ("active", "cleared"
    or "explained") and strong (priority 1 or 2)."""
    words = {"active": "Active", "cleared": "Quiet now", "explained": "Explained"}
    rows = []
    for a in items:
        cls = ("on" if a["strong"] else "low") if a["state"] == "active" else "past"
        rows.append(f'<div class="sb-alarm {cls}"><span class="a">{esc(a["aid"])}</span>'
                    f'<span class="t">{esc(a["title"])}</span><span class="st">{words[a["state"]]}</span>'
                    f'<span class="w">{fmt(a["where"])}</span></div>')
    return f'<div class="sb-alarms" role="list">{"".join(rows)}</div>'


def step_line(step: Step, title: str, sub: str = "") -> str:
    """A small heading for something that belongs to one step."""
    tail = f'<span class="sb-sl-s">{esc(sub)}</span>' if sub else ""
    return (f'<div class="sb-sl"><i style="background:{step.color}"></i>'
            f'<span class="n">{step.n}</span><b>{esc(title)}</b>{tail}</div>')


def sensor_facts(location: str, parts: list[tuple[Step, int]]) -> str:
    """Where a sensor is, and how many of its readings each step flagged."""
    chips = "".join(
        f'<span class="sb-chip"><i style="background:{s.color}"></i>'
        f'<span class="n">{s.n}</span>{esc(s.name)} <b>{n:,}</b></span>'
        for s, n in parts)
    return (f'<div class="sb-facts"><div><span class="sb-lab">Location</span>'
            f'<span class="loc">{esc(location)}</span></div>'
            f'<div><span class="sb-lab">Flagged here</span>{chips}</div></div>')


def revisions() -> str:
    rows = "".join(
        f'<tr><td class="m">{esc(r)}</td><td class="m">{esc(d)}</td><td>{esc(t)}</td></tr>'
        for r, d, t in reversed(REVISIONS))
    return ('<table class="sb-rev"><thead><tr><th>Rev</th><th>Date</th>'
            f'<th>Description</th></tr></thead><tbody>{rows}</tbody></table>')


def design_basis() -> str:
    cells = "".join(
        f'<div><div class="h">{esc(h)}</div><div class="p">{esc(p)}</div>'
        f'<div class="r">{esc(r)}</div></div>'
        for h, p, r in DESIGN_BASIS)
    return f'<div class="sb-basis">{cells}</div>'


def side_brand() -> str:
    return f'<div class="sb-side">{wordmark()}</div>'


def side_label(text: str, tag: str = "") -> str:
    extra = f"<span>{esc(tag)}</span>" if tag else ""
    return f'<div class="sb-sidelab">{esc(text)}{extra}</div>'


# ---------------------------------------------------------------------------
# Streamlit glue
# ---------------------------------------------------------------------------
def show(markup: str, where=None) -> None:
    """Render trusted markup built by this module."""
    import streamlit as st

    target = where if where is not None else st
    if hasattr(target, "html"):
        target.html(markup)
    else:  # Streamlit older than st.html
        target.markdown(markup, unsafe_allow_html=True)


def inject() -> None:
    show(f"<style>{css()}</style>")


def keyed(key: str, where=None, border: bool = False):
    """A container the CSS above can address through its key."""
    import streamlit as st

    target = where if where is not None else st
    try:
        return target.container(border=border, key=key)
    except TypeError:  # no ``key`` on containers in older Streamlit
        return target.container(border=border)


def card(key: str, where=None):
    """A white bordered container for one view (title, chart, note)."""
    return keyed(f"card_{key}", where, border=True)


def pair(key: str, where=None):
    """Holds two columns of cards that stack when the page is narrow."""
    return keyed(f"pair_{key}", where)


def trio(key: str, where=None):
    """Holds three columns that wrap when the page is narrow."""
    return keyed(f"trio_{key}", where)


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style_fig(fig, height: int = 360, legend: bool = True):
    """House style for every chart: white surface, hairline grid, no title.

    Titles live above the chart as a view title, so the plot keeps its ink
    for data.
    """
    fig.update_layout(
        height=height,
        plot_bgcolor=T["surface"],
        paper_bgcolor=T["surface"],
        font=dict(family=SANS, color=T["ink2"], size=13),
        margin=dict(l=8, r=14, t=40 if legend else 14, b=8),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    xanchor="left", font=dict(color=T["ink2"], size=12.5),
                    bgcolor="rgba(0,0,0,0)", itemsizing="constant"),
        hoverlabel=dict(bgcolor=T["surface"], bordercolor=T["rule2"],
                        font=dict(family=SANS, color=T["ink"], size=12.5)),
        title=None,
    )
    axis = dict(gridcolor=T["grid"], gridwidth=1, zeroline=False,
                linecolor=T["rule2"], tickcolor=T["rule2"],
                tickfont=dict(color=T["muted"], size=12),
                title_font=dict(color=T["ink2"], size=12.5), automargin=True)
    fig.update_xaxes(showline=True, ticks="outside", ticklen=4, **axis)
    fig.update_yaxes(showline=False, **axis)
    return fig


def round_bars(fig, radius: int = 4):
    """Rounded data-ends on bars where the installed Plotly supports it."""
    try:
        fig.update_layout(barcornerradius=radius)
    except (ValueError, TypeError):
        pass
    return fig

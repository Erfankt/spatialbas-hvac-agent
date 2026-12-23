# Spatially Aware HVAC Anomaly Detection — with a review agent

> **This version adds two things to `spatialbas_hvac_anomaly`:**
> **(1) sheet 05, a review agent** (`src/agent/`, the `sheet_agent` section of
> `app.py`), and **(2) a plant-to-zone HVAC system simulation** as the default
> sample (`scripts/simulate_hvac_system.py`). See
> [HVAC system simulation](#hvac-system-simulation-sample-v3) and
> [Sheet 05: the review agent](#sheet-05-the-review-agent).

An end-to-end application that analyzes historical HVAC/BAS sensor
measurements, identifies unusual operating patterns, and presents traceable
alerts in a Streamlit dashboard. Four steps run in order, each building on
the one before: a constant-window check for stuck sensors, a Fourier
seasonal baseline that learns each sensor's daily and weekly routine, a
transparent rolling z-score on what is left after removing that routine,
and Isolation Forest, an unsupervised machine-learning method that also
uses the leftover.

> **An anomaly is an unusual data pattern — not proof of equipment failure,
> and not a diagnosis of its cause.** Every flag means "review recommended."

Course: AI in Construction Management (UTSA) · Project 2
Author: Erfan Kefayat

## Quick start

Requires Python 3.10+.

```bash
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens with the bundled **synthetic** HVAC system simulation
(clearly labeled; see `data/README.md` for exactly what was injected into
it). The simpler temperature-only sample is one click away in the sidebar. Switch the sidebar to *Upload CSV* to analyze your own export.

Start it from the project folder, as above: the look of the app comes from
`.streamlit/config.toml` and the fonts in `static/fonts/`, which Streamlit
only finds there. (If it is started from somewhere else the app still
works, in Streamlit's default colors, and the sidebar says so.)

Run the tests with:

```bash
python -m pytest tests/
python scripts/agent_evals.py      # grades the agent against the injected anomalies
python scripts/agent_evals.py --sample system
```

## Sheet 00: the live building

An imaginary three-floor office keeps running, things break at random, and the
app has to notice. There are two ways to watch it:

- **Live building (real time)**, the default. It follows the real clock: one
  new reading for each of the 78 points every 15 minutes. The readings are
  saved in `data/synthetic_history/`, one CSV file per month. When the app was
  closed, it fills in what is missing the next time it opens (`src/record.py`).
  Then it checks the last seven days for problems, which takes up to a minute
  the first time each day.
- **Fast demo (simulated clock)**. Every second brings 15 minutes or more, on
  an invented calendar. Problems can be caused by hand. It never touches the
  saved readings.

In both:

- **It is a simulation.** No real building is connected. "Live" means the
  readings arrive one after another, faster than a real clock.
- **Connected, not random, numbers.** Weather and people drive the rooms, and
  the rooms drive the machines (`src/simulator.py`, the same physics as the
  bundled sample). Only the noise, the weather and the problems are random.
- **Only the past is used.** The app first learns four normal weeks. After that
  every reading is judged once, when it arrives (`src/live.py`). The bundled
  samples are different: they are analyzed looking back.
- **The answers are hidden.** What really broke is kept apart from the readings.
  *Show the answers* compares it with the alarms.
- **Runs can be repeated.** A building number fixes the weather, the noise and
  the surprises. Readings and answers can be saved as CSV.
- **The agent** looks at the alarm on screen. The scripted agent is free; with a
  paid model, automatic looks are off until you switch them on (at most 20).

The fast demo waits while another sheet is open. The other sheets show the last
seven days. The alarm rules were written for a similar simulated building, so
results here say little about a real one.

## A saved year (`data/synthetic_history/`)

The imaginary building also has a past. One year of its readings is saved, up
to the **basepoint, December 23, 2026 at 00:00**: 78 points every 15 minutes
from December 23, 2025, which is 2.7 million readings in 13 monthly files
(13 MB). It is the building's memory, as a *historian* database is in a real
building. `data/synthetic_history/README.md` describes it in plain words.

- **Real dates and seasons.** `src/world.py` ties the building to the calendar:
  mild winters and hot summers (an invented climate), weekends, ten public
  holidays, Saturday events and filter changes.
- **A building that works all year.** For this, `src/simulator.py` has a
  year-round mode: an early start on cold and hot mornings, warm-up on return
  air, and cooling of a closed building once a room passes 80 °F. The bundled
  28-day sample does not use it and is unchanged.
- **Problems with the answers kept apart.** 37 things go wrong during the year.
  They are listed in `answers/problems.csv`, which the detection steps and the
  agent never read.
- **It can be built again.** `python scripts/build_history.py` writes the same
  files from the building number; `--check` compares them with the code.

From the basepoint on the app continues the record in real time (see above):
it learns from the last four weeks of it. Each monthly file is in the app's
upload format. The alarm
rules were tuned on the 28-day late-winter sample and not yet for a whole year.

## What the dashboard does

The app reads like a set of drawings: a title block across the top (data
source, period, sensors, open sheet and revision), a standing key for the four step
colors, and four numbered sheets. It goes from data quality down to
single readings.

1. **01 Data quality.** Record and sensor counts, coverage, typical
   interval, missingness; a read-only picture of the building showing where
   each sensor sits (hover only, no clicking; the clickable version is on
   sheet 03); the quality findings (duplicates, irregular
   sampling, units, rows removed before analysis); and a schedule with one
   row per sensor. Missing values are **never imputed automatically**
   (proposal §5.4).
2. **02 How it works.** The pipeline diagram, then a step-by-step animated
   player for each step with Play/Pause, Back/Next and a scrubber, each
   replaying a fixed moment from the synthetic sample at default settings
   (`src/explainers.py`, `src/explainer_player.html`). Under each player,
   "The math, on your data" shows the formulas and worked arithmetic for any
   sensor of the loaded data with the current settings (`src/explain.py`).
3. **03 Detection.** A clickable building model (an exploded isometric view
   of the campus, floors lifted apart, each sensor shaded by its number of
   flagged readings): click a sensor to inspect it. For the synthetic sample
   the model is a fictional campus from `data/sample/building_layout.json`;
   for an uploaded CSV a schematic is drawn from the building/floor/zone
   names. Below it, the sensor's trend in ink over its usual range, with
   four lanes underneath showing which step flagged each reading, the
   setpoint for context, zoom by scroll or drag, a filterable table of all
   flagged readings, and CSV export. Every alert traces back to the source
   file via `source_row` and keeps its building/floor/zone identifiers
   (proposal §3, §7).
4. **04 Notes & limitations** (tab: *Notes*). General notes to read before acting on any
   flag, what the application does, data handling, the design basis for the
   interface, how to read the sheets, and a revision table.

5. **05 Review agent** (tab: *Agent*). An AI agent that groups the flags
   into episodes, checks their context, sorts them with written rules and
   drafts a review queue. See the next section.

## HVAC system simulation (sample v3)

The first sample has only temperatures, each one on its own. A real building
automation system reports a **connected system**: a hot-water and a
chilled-water plant feed the air handlers' coils, the air handlers feed VAV
boxes, and each piece of equipment has sensors (what is measured) and
commands (what the controller asks for). The default sample is now a
simulation of such a system, kept small and simple:

| Level | Equipment | Points (examples) |
|---|---|---|
| Plants | 2 boilers + pump, chiller + pump | hot/chilled-water supply and return temperatures, loop pressure, firing rates, pump speeds, chiller kW |
| Air handlers | AHU-1 (floors 1-2), AHU-2 (floor 3) | supply/mixed/return air temperatures, duct static pressure, filter pressure drop, supply airflow, fan speed, cooling/preheat valves, outdoor-air damper |
| Zones | 9 VAV boxes with hot-water reheat | zone temperature, airflow, damper, reheat valve, discharge air temperature |
| Site | weather station | outdoor temperature and humidity |

78 points, 28 days at 15-minute intervals, eight injected faults that
**propagate**: a stuck cooling valve on AHU-1 makes six rooms warm. The
complete list and the physics are in `data/README.md`. The design is
generic (VAV reheat with supply-air temperature reset and an economizer, in
the spirit of ASHRAE Guideline 36) and the building is invented.

What changed in the app for it:

- **Commands are context, not anomalies.** A valve at 0 % all night is
  normal, so the four steps score only sensors (`point_class`); commands stay
  visible on the charts and are used by the agent.
- **Building model.** A fictional three-floor office with the plants in a
  mechanical room and on the roof; groups of points are labeled by room or unit.
- **System-aware triage (sheet 05).** Flags are grouped per **equipment**,
  start-ups and shut-downs of each machine are recognized, and new rules
  compare a command with its result (damper open but no airflow, valve open
  but warm supply air, damper command that does not match the mixed air, lag
  boiler not firing, a box moving much more air than usual while its
  neighbors do not) or catch an air handler running off schedule. Episodes on
  connected equipment at the same time are **linked to the root cause**
  instead of queued, using the system model in `data/sample/hvac_system.json`.

Result: 7,000+ flagged readings → 606 equipment episodes → **22 for review**,
including all 8 faults with the right category; 126 downstream effects are
linked to their root cause (`python scripts/agent_evals.py --sample system`).
The same caveat applies: the rules were written on this sample.

## Sheet 05: the review agent

### Why an agent

The pipeline is good at finding unusual readings, which creates the problem
every fault-detection product meets in practice: **too many alerts**. On the
synthetic sample the four steps flag 1,399 readings. Nobody reviews 1,399
readings. Facility teams review *events* and want to know which few matter.
The agent does what an analyst would do with this dashboard:

1. **Groups** flagged readings of one sensor less than an hour apart into
   episodes (1,399 readings → 147 episodes).
2. **Checks the context** a technician checks first: occupancy status,
   setpoint, the operations calendar, and the **spatial check**: did the
   other sensors in the same building move at the same time? One sensor
   alone points to that sensor or zone; many together point to a schedule,
   the weather, an event or the air handler. This is where the building
   model's floor and zone identifiers pay off.
3. **Sorts** every episode with written rules (R1–R7 for the simple sample, plus R0, R8–R10 for the system sample, in
   `src/agent/triage.py`) into a category with a stated reason.
4. **Drafts the review queue** with priorities and work-request text, for a
   person to check and export. Nothing is sent anywhere.

Result on the synthetic sample: 147 episodes → **11 in the review queue**,
containing all 9 injected anomalies with the right category. Without the
operations calendar, the queue grows to 24, because the holiday and the new
opening hours look like problems. That is the point of giving an agent context.

| Category (rule) | Priority | What a person should check |
|---|---|---|
| Possible operation problem (R3: zone held at the occupied setpoint while in setback) | 1 | BAS schedule, overrides, zone conditions |
| Possible stuck sensor (R1: constant window) | 2 | Wiring, controller point, value override |
| Possible sensor drift (R5: long, one-sided, neighbors normal) | 2 | Handheld reference reading, recalibration |
| Possible sensor glitch (R2: one reading far from its neighbors in time) | 3 | Only if it repeats |
| Unclear | 3 | The trend on sheet 03 |
| Calendar event (R4), start-up/shut-down (R6), small isolated flag (R7) | — | Listed, never hidden |

A category is a hypothesis for review, never a diagnosis (proposal §1).

### How it follows OpenAI's *A practical guide to building agents*

| Guide | In this app |
|---|---|
| **Model** | `src/agent/models.py`: offline scripted model (default, no key), Claude, or an OpenAI model, chosen on the sheet |
| **Tools: data** | `get_run_summary`, `list_episodes`, `get_episode`, `get_readings`, `compare_neighbors`, `get_calendar`, `explain_method`, `get_triage_rules` (`src/agent/tools.py`) |
| **Tools: action** | `add_to_review_queue`, `draft_work_request`, `dismiss_episode`, which write only to the app's review queue |
| **Instructions** | A prompt template (`src/agent/agents.py`) in labeled sections: role, authority, how the equipment connects, what counts as evidence, a table of fault candidates, the task, the answer format, limits, stop rules and three invented examples. The facts about the loaded data come last. A flag is never called a diagnosis |
| **Run loop and exit conditions** | `src/agent/runner.py`: final answer, guardrail tripwire, 14 turns or 3 tool errors |
| **Single agent first** | One agent. The guide's advice is to split into several agents only when one agent's tools overlap or its instructions get too complex; that point has not been reached. |
| **Guardrails** | `src/agent/guardrails.py` (next table) |
| **Human intervention** | Dismissing an episode hides an alert, so it waits on the sheet for **Approve / Reject**; failures hand the question back to the user |
| **Evals** | `scripts/agent_evals.py`: triage quality against the answer key, plus 11 behavior checks |

### Authority levels (from the review paper)

Chosen on the sheet. Tools above the level are hidden from the model.

| Level | The agent may | Tools |
|---|---|---|
| inform | read and explain | data tools |
| advise | interpret and recommend what to review first | data tools |
| workflow (default) | also fill the review queue and draft work requests; dismissing needs approval | + action tools |
| ~~control equipment~~ | not offered | this app reads historical data and has no connection to the building |

### Guardrails

| Guardrail | What it does |
|---|---|
| Safety classifier | Refuses prompt injection and requests for the answer key |
| Scope check | Refuses equipment commands ("turn off AHU-B") and says what it can do instead |
| Relevance classifier | Keeps the conversation on this data and these methods |
| Answer key hidden | The sample's `injected_anomaly` / `anomaly_kind` columns are removed before any tool sees the data (`triage.HIDDEN_COLS`), so the evals are honest |
| Tool risk + approval | `dismiss_episode` is high risk: parked for a person to approve |
| Dismiss rule | A priority-1 episode can never be dismissed by the agent, and a dismissal needs a written reason |
| Claim check | Softens diagnosis wording ("is broken", "confirmed fault", "proves") and adds a note |
| PII filter, audit log | Masks e-mail and phone numbers; every step and every human decision goes to `outputs/agent_audit_log.jsonl` |

The classifiers are keyword rules so the app runs offline. They are brittle;
in production a small LLM classifier would sit in front of them.

### Using it

```bash
streamlit run app.py          # open the Agent tab, press "Triage all flags"
```

**With a real OpenAI model:**

1. On sheet 05, under *Agent settings*, choose **OpenAI**.
2. Paste the API key in the key field. It stays in that browser session. On
   your own computer you can set `OPENAI_API_KEY` instead and leave it empty.
3. Press **Check the key**. It makes one tiny call.
4. Ask about one episode first. The sheet shows the estimated cost, and the
   agent stops at the spending limit (1 dollar unless you change it).

The model decides what to look up and explains what it finds. The flags, the
episodes and their categories still come from this app's own code. OpenAI
receives the instructions, the question and the readings the agent looks up,
so use only data you may share. Calls go through the Responses API with
`store=False`. On the live building, automatic looks are off for a paid model
until you switch them on.

To grade a model against the answer key:
`python scripts/agent_evals.py --model openai --sample system --limit 1`.

Claude works the same way (`ANTHROPIC_API_KEY`), without the cost estimate and
the limit. Both connections were tested with simulated replies, not yet with a
real key.

### Online version (Streamlit Community Cloud)

The app can run on Streamlit Community Cloud from this repository with no
local install: entrypoint `app.py`, Python 3.12, `requirements.txt` as is.

- **No API key is stored online.** The offline model works for every
  visitor. Claude or OpenAI work only when a visitor pastes their own key in
  sheet 05; the key stays in that browser session. Do not put a key in the
  app's *Secrets* on Streamlit: every visitor would then spend that credit.
- **The app is public.** Use only the bundled synthetic sample there. Anything
  uploaded to the online app is processed on Streamlit's servers, so UTSA BAS
  data must not be uploaded to it (proposal §5.5, §11).
- The audit log in `outputs/` is temporary online: it is lost when the app
  restarts.

### What to keep in mind

- **The offline model is scripted Python.** It recognizes a few kinds of
  question (triage, a sensor or episode, false alarms, a method, the rules,
  dismiss) and follows the routine. It does not understand language. Use it
  to see the parts; use a real model to see reasoning.
- **The rules were tuned on the synthetic sample** they are graded on, so
  the 9 of 9 result tests the plumbing, not real-world performance. The
  drift's first three hours land in "calendar event" because the new opening
  hours started the same evening, an honest example of a rule being fooled.
- **The calendar matters.** The sample's `operating_note` column stands in for
  a facility's event calendar. For an uploaded CSV, add holidays and events
  on the sheet.
- **Spatial check limits.** "Neighbors" means sensors in the same building;
  the data do not say which air handler serves which zone. With a Brick or
  Haystack model, the check could follow the real air path.

## Interface: the drawing set (`src/ui.py`)

The interface replaces Streamlit's default look with one built for this
job. Each rule has a published basis; the same list is shown on sheet 04.

| Rule in the app | Basis |
|---|---|
| Screens are grey and ink. On charts of your data, color appears only on flagged readings, and each color means one step. | ANSI/ISA-101.01-2015; Hollifield et al., *The High Performance HMI Handbook* (2008) |
| A step is never identified by color alone: it also has a number, a name and its own lane. Text contrast is at least 4.5:1, chart marks 3:1 (checked in `tests/test_ui.py`). | WCAG 2.2, success criteria 1.4.1, 1.4.3, 1.4.11 |
| Filter and zoom first, then one sensor's readings on demand (sheet 03). | Shneiderman, "The Eyes Have It" (1996) |
| Steps are compared by position on a shared time axis rather than by overlapping colored symbols. | Cleveland & McGill, "Graphical Perception" (1984) |
| Hairline grids, no chart frames, titles outside the plot, the usual range as a quiet band behind the trend. | Tufte, *The Visual Display of Quantitative Information* (1983) |
| Title block, numbered sheets, view tags (view number over sheet number), keynotes, general notes, stamps and a revision table. | Construction-document conventions (US National CAD Standard / Uniform Drawing System). Sheet numbers here are simply 01 to 05. |

The four step colors (constant window amber `#C98500`, seasonal baseline
magenta `#C2408F`, rolling z-score orange `#EB6834`, Isolation Forest green
`#199E70`) were checked for separation under the common color-vision
deficiencies in pipeline order. Amber and orange are too close to tell
apart reliably when all four overlap, which is one reason the trend uses
lanes instead of four marker shapes on the line.

How it is put together:

- `.streamlit/config.toml` sets the theme (colors, radii, fonts) and turns
  on static file serving; `src/ui.py` holds the same tokens, the CSS and the
  HTML builders (title block, view titles, tiles, notes, keynotes).
- Fonts are IBM Plex Sans, Sans Condensed and Mono (SIL Open Font License,
  see `static/fonts/OFL-LICENSE.txt`). They ship with the app, so it looks
  the same offline and calls no font service.
- Only the open sheet is drawn, which keeps the app quick. On a Streamlit
  version without that feature the app falls back to ordinary tabs.

## Methods: a layered pipeline (`src/pipeline.py`)

The steps run in this order because each one makes the next more reliable.

**1. Constant-window check.** A full trailing window of identical readings
is reported as a possible stuck sensor (rolling max − min = 0, on the raw
readings). It runs first because a stuck sensor is not reporting the room:
its flagged readings are kept out of *learning* in steps 2 and 4 (they are
still shown and scored).

**2. Seasonal baseline (Fourier).** Added after supervisor feedback. For
each sensor, a Fourier series (sines and cosines of the timestamp) is fitted
by robust least squares to learn its routine: a weekly period with at least
14 days of data, so weekdays and weekends differ, otherwise a daily one. The
fit is repeated without readings more than 5 robust spreads away and without
stuck readings. The *leftover* (reading − usual value) divided by a robust
spread (1.4826 × MAD) is the seasonal z; `|z| >= threshold` flags it. Fitting
on timestamps handles gaps without filling anything in. An FFT spectrum,
shown in *How it works* for evenly spaced sensors, shows which cycles
dominate.

**3. Rolling z-score on the leftovers (baseline, §6.2).** Each leftover is
compared with the mean and standard deviation of the *preceding* `window`
leftovers of the same sensor (the current point is excluded so a spike
cannot mask itself). `|z| >= threshold` flags it. Because the routine is
already removed, normal schedule changes (morning warm-up, evening setback)
no longer look like jumps; what is left is sudden change. A sensor with no
learned routine falls back to its raw readings, and the run notes say so.

**4. Isolation Forest (§6.3–6.4).** One model per sensor stream (streams are
never mixed), on standardized features: the leftover from step 2 plus raw
value, first difference, rolling mean/std, deviation from setpoint, and
time-of-week encodings. It is trained without stuck readings. A feature
mostly undefined for a stream (e.g., setpoint deviation on an outdoor sensor)
is dropped for that stream rather than imputed. `contamination` sets the
share flagged; the true anomaly prevalence is unknown, so it must not be read
as a fault rate. The features are always passed in the same order, whatever
order they are picked in, because the forest draws features at random and a
different order would change which readings it flags.

### Effect of the order (synthetic sample v2, default settings)

Compared with running the same detectors side by side on raw readings
(the app's earlier design):

| | Side by side | Layered pipeline |
|---|---|---|
| Rolling z-score flags | 516 | 124 |
| ... of which on injected anomalies | 7 | 6 |
| Spikes caught by rolling z-score | 3 of 6 | 6 of 6 |
| Rolling z-score flags at the new opening hours / weekend event / cold front | 55 / 5 / 35 | 12 / 3 / 3 |
| Isolation Forest share of the failed setback caught | 39% | 56% |
| Isolation Forest flags on the holiday | 0 | 33 |

The trade-off is visible: removing the routine first cuts the z-score's
false alarms at schedule changes by about three quarters, but the later
steps inherit the seasonal step's blind spot. On the Oct 12 holiday the
seasonal baseline itself flags 565 normal readings, because it expects a
normal Monday. These are injected and documented patterns in synthetic
data; they test the pipeline, not real-world performance.

## Expected data

Any CSV with at least: a timestamp column, a sensor/point identifier, and a
numeric measurement. Optional columns preserved and used when present:
unit, building, floor, zone/room, setpoint, equipment status, and a
label column (for pipeline testing or genuinely verified events, §10.4).
Column names are auto-detected from common BAS export synonyms and can be
remapped by hand in the sidebar.

## Repository layout

```
spatialbas_hvac_anomaly/
├── app.py                     Streamlit dashboard (five sheets)
├── .streamlit/config.toml     theme: colors, fonts, static serving
├── static/                    bundled fonts (OFL) and the page icon
├── src/
│   ├── ui.py                  interface: tokens, CSS, HTML builders, chart style
│   ├── diagram.py             the pipeline diagram on sheet 02
│   ├── data_loader.py         CSV → canonical schema, column mapping
│   ├── validation.py          data-quality checks and report
│   ├── preprocessing.py       documented cleaning + feature construction
│   ├── baseline.py            rolling z-score + constant-window check
│   ├── seasonal.py            Fourier seasonal baseline + FFT spectrum
│   ├── explain.py             worked-example math for "How it works"
│   ├── explainers.py          data for the animated method players
│   ├── explainer_player.html  the step-by-step player (HTML/JS)
│   ├── pipeline.py            the layered order of the four steps
│   ├── simulator.py           the imaginary building's physics (and its year-round mode)
│   ├── live.py                sheet 00: the live building's clock, problems and detection
│   ├── live_page.py           sheet 00: the page
│   ├── world.py               the building on real dates: seasons, holidays, problems
│   ├── history.py             reads the saved year in data/synthetic_history
│   ├── record.py              continues it up to now: fills gaps, one CSV per month
│   ├── layout.py              building model: layouts + isometric drawing
│   ├── isolation_forest.py    per-stream Isolation Forest
│   ├── evaluation.py          agreement, episodes, sensitivity, labels
│   └── agent/                 sheet 05: the review agent
│       ├── triage.py          episodes, context, spatial check, triage rules
│       ├── system.py          system model: equipment links, run times, equipment checks
│       ├── tools.py           the agent's tools (data and action)
│       ├── agents.py          instructions template, authority levels
│       ├── guardrails.py      input, tool and output guardrails, approvals
│       ├── runner.py          the run loop, escalation, audit log
│       ├── models.py          Claude / OpenAI back-ends
│       └── offline.py         scripted offline model
├── scripts/generate_sample_data.py
├── scripts/agent_evals.py     grades the agent against the injected anomalies
├── scripts/simulate_hvac_system.py   builds the HVAC system sample (v3)
├── scripts/build_history.py   builds the saved year (data/synthetic_history)
├── data/                      see data/README.md (no institutional data!)
├── tests/                     pytest suite (175 tests)
├── outputs/                   exports land here (git-ignored)
└── requirements.txt
```

## Evaluation without ground truth (§10.3)

The repository contains no verified fault labels, so the app does not
pretend to measure precision/recall against reality. Instead it supports:
method agreement and disagreement inspection, isolated-vs-sustained episode
review, threshold sensitivity analysis, and injected-anomaly pipeline tests
(`evaluation.inject_anomalies`, plus the labeled synthetic sample). If
verified labels are ever supplied with documented provenance, the
label-based view computes conventional metrics automatically.

## Limitations

Anomaly scores are not fault probabilities. The layered pipeline inherits
the seasonal step's mistakes on days that break the routine (holidays,
events); the app does not know about them unless told. A rolling z-score adapts to
slow drifts; removing the routine first fixes most of its schedule false
alarms on the synthetic sample, which now includes a holiday, new opening
hours, a weekend event and a cold front, but it is still synthetic, so
results need checking on real data. Results depend on calibration,
season, sampling regularity, and available context, and do not generalize
across buildings. Use only data you are authorized to analyze, and never
commit institutional data to this repository (§5.5, §11).

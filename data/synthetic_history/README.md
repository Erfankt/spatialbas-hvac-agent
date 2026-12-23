# The saved year of the imaginary building: SYNTHETIC

One year of readings from the app's imaginary three-floor office, up to the
**basepoint, December 23, 2026 at 00:00**. Think of this folder as the
building's memory: a real building keeps its past readings in a database
called a *historian*, and this is ours.

**Nothing here was measured.** Every number comes from a simulation
(`src/world.py`). No real building is behind it.

| | |
|---|---|
| Period | December 23, 2025 at 00:00 to December 22, 2026 at 23:45 (365 days) |
| How often | one reading every 15 minutes |
| Points | 78 (sensors and commands), the same as in the app's HVAC system sample |
| Readings | 2,733,120 |
| Building number | 1 (the same number always gives the same year) |
| Clock | local standard time all year, no daylight saving |

**After the basepoint the app goes on by itself.** Each time it opens in real
time (*Live building (real time)*), it looks at the last reading, fills in
everything up to now, and then adds one reading per point every 15 minutes.
Every month from December 2026 on is a plain `.csv` file that opens in Excel:

- `readings_2026-12.csv` appears the first time the app runs: the packed
  December file, unpacked, with the new readings at the end. The `.csv.gz`
  stays beside it as the untouched original.
- `readings_2027-01.csv`, `readings_2027-02.csv` and so on follow, one a month
  (about 32 MB each).

Close a file in Excel before the app has to write to it, and do not save it
there: Excel changes the way dates are written. If that happens, the app tells
you and leaves the file alone. The new files stay on your computer (git ignores
them). Online, Streamlit clears them now and then; the app then fills them in
again from the basepoint, with the same numbers.

## The files

| File | What it holds |
|---|---|
| `readings_2025-12.csv.gz` to `readings_2026-12.csv.gz` | the readings, one file per month |
| `points.csv` | the 78 points in plain words |
| `calendar.csv` | days the building was closed, Saturday events, filter changes, cold fronts and warm spells |
| `manifest.json` | what is in this folder, with a checksum for every file |
| `answers/problems.csv` | **the answers:** the 37 things that really went wrong |
| `answers/state_at_basepoint.json` | the building at the basepoint, so time can go on from there |

The detection steps and the agent never read `answers/`. It exists so that
people can check afterwards whether the alarms were right (*Show the answers*).
The app itself uses the state file to go on from the basepoint, and lists later
problems in `answers/problems_after_basepoint.csv`.

## How to open a month

```python
import pandas as pd
july = pd.read_csv("data/synthetic_history/readings_2026-07.csv.gz", parse_dates=["timestamp"])
```

or, from the project folder, `from src import history` and
`history.read("2026-07-01", "2026-07-31")`. Excel cannot open a `.gz` file
directly; unzip it first (a month is about 230,000 rows).

## The columns

| Column | Meaning |
|---|---|
| `timestamp` | when the reading was taken |
| `building`, `floor`, `zone`, `equipment` | where the point is |
| `sensor_id` | the point's name, for example `VAV-2-01.ZoneTemp` (see `points.csv`) |
| `sensor_type`, `unit` | what it measures and in which unit |
| `point_class` | `sensor` (something measured) or `command` (what the equipment was told to do) |
| `value` | the reading |
| `setpoint` | the target for that reading, when it has one |
| `status` | `occupied`, `unoccupied`, or `startup` (the building started early to be ready when people arrive) |
| `operating_note` | the calendar: a holiday, an event, new filters, a cold front or a warm spell. **Not** a fault label |

## What the year contains

- **Seasons.** Mild winters and hot summers (an invented climate): about
  55 °F on an average January day and 83 °F in July, with cold fronts down
  to 20 °F and heat up to 105 °F. The boilers work in winter, the chiller in
  summer, and in spring and autumn the building often cools itself with
  outdoor air.
- **A working calendar.** People are in from 06:00 to 19:00 on working days.
  The building is closed on weekends and on ten public holidays. On some
  Saturdays there is an event on floor 3. Both air handlers get new filters on
  the first Saturday of March, June, September and December.
- **Ordinary variation.** The weather, the sky and the number of people in
  each room differ from day to day.
- **Problems.** 37 things go wrong during the year, about three a month:
  stuck valves and dampers, a boiler that locks out, equipment left running
  after hours, sensors that drift, freeze or send one bad reading. They are
  in the readings only through their effects. Where and when is listed in
  `answers/problems.csv`.

## Good to know

- The building is simple on purpose: each room is one thermal mass and each
  controller follows a simple rule. It is good for trying out detection and
  agents, not for engineering conclusions about real buildings.
- Compared with the 28-day sample in `data/sample/`, this building has a few
  extra controls it needs for a whole year: it starts early on cold and hot
  mornings (`startup`), it warms up on return air, and it cools a closed
  building once a room passes 80 °F.
- The app's alarm rules were tuned on that 28-day late-winter sample. They
  have not been tuned for a whole year yet.

## Building it again

```bash
python scripts/build_history.py            # writes this folder again, identical
python scripts/build_history.py --check    # confirms the saved files match the code
```

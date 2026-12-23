"""The imaginary building on real dates: seasons, public holidays, and a surprise now and then.

``src/live.py`` runs the building on its own short, made-up calendar. This
module ties the same building to the real calendar, so that a whole year of
readings can be saved (``scripts/build_history.py``) and time can later go on
from where the saved year stops.

    world = World(seed=1, start="2025-12-23")
    log = world.run_day()          # one day: 96 readings for each of the 78 points
    readings([log])                # the same day as a table, in the app's upload format
    world.problems                 # what really went wrong (the answer list)

Everything is fixed by one number (the building number) and the date:

* the weather of a day, its sky, and how many people come in,
* the days on which the building is closed, and
* what breaks, where and when. As in the live building, this list is kept
  apart from the readings.

So the same number always gives the same year, reading by reading. A run can
also stop at any midnight and go on later from a small saved state
(``World.state`` and ``World.from_state``).

Simulated, not measured. The climate is invented: mild winters and hot summers.
The clock is local standard time all year, without daylight saving.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .live import KINDS, NOISE, Problem, _equipment_of
from .simulator import AHUS, STEP_MIN, ZONES, Building, Faults, occupied, point_info, sun_gains

EPOCH = pd.Timestamp("2001-01-01")          # a Monday. Day numbers and step numbers count from here.
STEPS_PER_HOUR = 60 // STEP_MIN
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
PROBLEM_RATE = 0.10                         # chance that something breaks on a given day (the live demo: 0.65)
EVENT_HOURS, EVENT_START_HOURS = (8, 14), (6, 8)      # Saturday event on floor 3, and getting ready for it
EVENT_NOTE, FILTER_NOTE = "Saturday event on floor 3", "Filters replaced"
CLEAN_FILTER = {"AHU-1": 0.70, "AHU-2": 0.62}
FACINGS = ("east", "south", "west", "north", "core")
COLUMNS = ["timestamp", "building", "floor", "zone", "equipment", "sensor_id", "sensor_type", "point_class",
           "unit", "value", "setpoint", "status", "operating_note"]


def day_number(date) -> int:
    return int((pd.Timestamp(date).normalize() - EPOCH).days)


def date_of(day: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(days=int(day))


def step_time(i: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(minutes=STEP_MIN * int(i))


def _points() -> list[str]:
    out = Building(np.random.default_rng(0)).step(pd.Timestamp("2026-01-05 12:00"), 60.0, 50.0)
    return list(out)


POINTS = _points()
INFO = {p: point_info(p) for p in POINTS}


# ---------------------------------------------------------------------------
# The calendar
# ---------------------------------------------------------------------------
_FIXED = {(1, 1): "New Year's Day", (6, 19): "Juneteenth", (7, 4): "Independence Day",
          (12, 24): "Christmas Eve", (12, 25): "Christmas Day"}


def holiday_name(date) -> str:
    """The public holiday on which the building is closed, or "" on any other day.

    Ten days a year, as in many offices in the United States. A holiday that
    falls on a Saturday is taken on the Friday before, one on a Sunday on the
    Monday after.
    """
    date = pd.Timestamp(date).normalize()
    month, day, dow = date.month, date.day, date.dayofweek
    for year in (date.year - 1, date.year, date.year + 1):
        for (m, d), name in _FIXED.items():
            real = pd.Timestamp(year, m, d)
            taken = real - pd.Timedelta(days=1) if real.dayofweek == 5 else (
                real + pd.Timedelta(days=1) if real.dayofweek == 6 else real)
            if taken == date:
                return name
    if month == 1 and dow == 0 and 15 <= day <= 21:
        return "Martin Luther King Jr. Day"
    if month == 5 and dow == 0 and day >= 25:
        return "Memorial Day"
    if month == 9 and dow == 0 and day <= 7:
        return "Labor Day"
    if month == 11 and dow == 3 and 22 <= day <= 28:
        return "Thanksgiving Day"
    if month == 11 and dow == 4 and 23 <= day <= 29:
        return "Day after Thanksgiving"
    return ""


def filters_replaced(date) -> bool:
    """Both air handlers get new filters on the first Saturday of March, June, September and December."""
    date = pd.Timestamp(date)
    return date.dayofweek == 5 and date.day <= 7 and date.month in (3, 6, 9, 12)


# ---------------------------------------------------------------------------
# Weather: fixed by the building number and the date
# ---------------------------------------------------------------------------
def _celsius(f):
    return (np.asarray(f, dtype=float) - 32.0) / 1.8


class Climate:
    """Weather for any date. Invented: January days average in the low 50s °F, July days in the mid 80s."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._days: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _rng(self, purpose: int, n: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, purpose, int(n)])

    @staticmethod
    def winter(day: int) -> float:
        """1 in late January, 0 in late July."""
        return float((1 + np.cos(2 * np.pi * (date_of(day).dayofyear - 25) / 365.25)) / 2)

    def spell(self, day: int) -> str:
        """"cold front", "warm spell" or "" for one day. A spell lasts two or three days."""
        week, dow = divmod(int(day), 7)
        rng = self._rng(11, week)
        kind, first, length = rng.random(), int(rng.integers(1, 5)), int(rng.integers(2, 4))
        if not first <= dow < first + length:
            return ""
        return "cold front" if kind < 0.35 else "warm spell" if kind < 0.65 else ""

    def sky(self, day: int) -> float:
        """How clear the day is: 1 for a clear sky, about 0.3 for an overcast one."""
        rng = self._rng(17, day)
        kind, shade = rng.random(), rng.random()
        if self.spell(day) == "cold front":
            return 0.30 + 0.30 * shade
        return 0.85 + 0.15 * shade if kind < 0.60 else 0.55 + 0.30 * shade if kind < 0.85 else 0.30 + 0.25 * shade

    def _mean(self, day: int) -> float:
        w = self.winter(day)
        spell = {"cold front": -(6.0 + 13.0 * w), "warm spell": 5.0 + 7.0 * w}.get(self.spell(day), 0.0)
        week, dow = divmod(int(day), 7)                # some weeks run a little warm, others a little cool
        slow = float(np.interp(dow + 0.5, [-3.5, 3.5, 10.5],
                               [self._rng(18, week + k).normal(0, 2.5) for k in (-1, 0, 1)]))
        return 85.0 - 34.0 * w + spell + slow + self._rng(14, day).normal(0, 1.5)

    def _swing(self, day: int) -> float:
        return 4.0 + 7.5 * self.sky(day) + self._rng(16, day).normal(0, 0.8)

    def _dew(self, day: int) -> float:
        w = self.winter(day)
        spell = {"cold front": -9.0, "warm spell": 3.0}.get(self.spell(day), 0.0)
        return 70.0 - 32.0 * w + spell + self._rng(19, day).normal(0, 3.0)

    def day(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        """Outdoor temperature (°F) and humidity (%) for every step of one day."""
        day = int(day)
        if day not in self._days:
            if len(self._days) > 40:
                self._days.clear()
            rng = self._rng(15, day)
            hour = np.arange(STEPS_PER_DAY) / STEPS_PER_HOUR
            near, knots = (day - 1, day, day + 1), [-12, 12, 36]
            mean = np.interp(hour, knots, [self._mean(d) for d in near])
            amp = np.interp(hour, knots, [self._swing(d) for d in near])
            dew = np.interp(hour, knots, [self._dew(d) for d in near])
            wander = np.cumsum(rng.normal(0, 0.12, STEPS_PER_DAY))
            wander -= np.linspace(wander[0], wander[-1], STEPS_PER_DAY)     # days join without a jump
            oat = mean - amp * np.cos((hour - 4) / 24 * 2 * np.pi) + wander + rng.normal(0, 0.2, STEPS_PER_DAY)
            t, d = _celsius(oat), _celsius(np.minimum(dew, oat - 2.0))
            rh = 100 * np.exp(17.625 * d / (243.04 + d) - 17.625 * t / (243.04 + t))
            self._days[day] = (oat, np.clip(rh + rng.normal(0, 1.5, STEPS_PER_DAY), 10, 99))
        return self._days[day]


# ---------------------------------------------------------------------------
# One day in the building
# ---------------------------------------------------------------------------
@dataclass
class DayLog:
    """The readings of one day and the context to label them."""

    date: pd.Timestamp
    V: np.ndarray               # steps x points: the readings
    SP: np.ndarray              # steps x points: their setpoints (NaN where a point has none)
    started: np.ndarray         # steps: the building had started early to be ready for people
    holiday: str
    spell: str
    event: bool
    filters: bool


class World:
    """One building on real dates. See the module docstring."""

    def __init__(self, seed: int = 1, start="2025-12-23", quiet_before=None, rate: float = PROBLEM_RATE):
        self.seed, self.rate = int(seed), float(rate)
        self.day = day_number(start)                           # the next day to simulate
        self.quiet_before = self.day if quiet_before is None else day_number(quiet_before)
        self.climate = Climate(self.seed)
        self.building = Building(np.random.default_rng([self.seed, 30]), year_round=True)
        self.problems: list[Problem] = []
        self._numbered = 0                                     # problems so far, for their names
        self.col = {p: i for i, p in enumerate(POINTS)}
        self._sigma = np.array([NOISE[INFO[p]["unit"]] for p in POINTS])
        self._digits = np.array([3 if INFO[p]["unit"] == "inH2O" else 2 for p in POINTS])
        self._positive = np.array([INFO[p]["unit"] in ("cfm", "kW", "psi", "inH2O", "%RH") for p in POINTS])
        self._noise = np.zeros(len(POINTS))

    # ------------------------------------------------------------ the calendar
    def _rng(self, purpose: int, n: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, purpose, int(n)])

    def event(self, day: int) -> bool:
        """Some Saturdays there is an event on floor 3, 08:00 to 14:00."""
        week, dow = divmod(int(day), 7)
        return dow == 5 and not filters_replaced(date_of(day)) and bool(self._rng(13, week).random() < 0.35)

    def people(self, day: int) -> dict[str, float]:
        """Share of the usual number of people in each room today."""
        rng = self._rng(22, day)
        usual = 0.85 if int(day) % 7 == 4 else 1.0             # Fridays are quieter
        out = {z: usual * rng.uniform(0.8, 1.1) for z in ZONES}
        out["1-03"] = 1.6 if rng.random() < 0.4 else 0.35      # training room: a full class or nearly empty
        out["2-03"] = float(rng.uniform(0.4, 1.3))             # conference room
        return out

    # ---------------------------------------------------------------- problems
    def acting(self, i: int) -> list[Problem]:
        return [p for p in self.problems if p.start <= i <= p.end]

    def busy(self, equipment: str, a: int, b: int) -> bool:
        return any(p.equipment == equipment and p.start <= b and p.end >= a for p in self.problems)

    def add_problem(self, kind: str, target: str, start: int, hours: float, by: str = "surprise") -> Problem | None:
        """Break something from step ``start`` on. Returns None when that equipment already has a problem."""
        k = KINDS[kind]
        if target not in k.targets:
            raise ValueError(f"{kind} cannot happen at {target}")
        end = int(start) + max(0, int(round(hours * STEPS_PER_HOUR)) - 1)
        if self.busy(_equipment_of(target), start, end):
            return None
        self._numbered += 1
        p = Problem(f"P{self._numbered:03d}", kind, target, _equipment_of(target), int(start), end, by)
        self.problems.append(p)
        return p

    def _plan_day(self, day: int, closed: bool) -> None:
        """Decide, from the building number and the date alone, whether something breaks today."""
        if day < self.quiet_before:
            return
        rng = self._rng(21, day)
        dice, pick, where, at, length = rng.random(), rng.random(), rng.random(), rng.random(), rng.random()
        if dice > self.rate:
            return
        midnight = day * STEPS_PER_DAY
        if sum(p.end >= midnight + 12 * STEPS_PER_HOUR and p.kind != "spike" for p in self.problems) >= 2:
            return                                     # at most two at a time, so each can be told apart
        oat = np.concatenate([self.climate.day(day)[0], self.climate.day(day + 1)[0]])
        # Only problems that this weather and this day can bring out: a stuck
        # cooling valve does nothing on a cold day, and broken equipment shows
        # only while the building is in use.
        can = ["stuck_sensor", "spike", "sensor_drift", "schedule_override"]
        if not closed:
            can.append("stuck_damper")
            if oat.max() > 74:
                can += ["stuck_valve"] * 2
            if oat.min() < 42:
                can += ["boiler_failure"] * 2
            if np.median(oat) < 56 or oat.max() > 88:
                can += ["damper_stuck_open"] * 2
        k = KINDS[can[int(pick * len(can))]]
        target = k.targets[int(where * len(k.targets))]
        hour = 19.0 if k.key == "schedule_override" and not closed else 7.0 + 8.0 * at
        if k.key == "boiler_failure":
            hour = 1.0 + 3.0 * at
        self.add_problem(k.key, target, midnight + int(round(hour * STEPS_PER_HOUR)),
                         k.hours[0] + length * (k.hours[1] - k.hours[0]))

    def _faults(self, i: int) -> Faults:
        f = Faults(set(), set(), set(), set(), {}, False)
        for p in self.acting(i):
            if p.kind == "stuck_valve":
                f.valve_stuck.add(p.target)
            elif p.kind == "stuck_damper":
                f.damper_closed.add(p.target[4:])
            elif p.kind == "boiler_failure":
                f.boiler2_out = True
            elif p.kind == "damper_stuck_open":
                f.oad_open.add(p.target)
            elif p.kind == "schedule_override":
                f.override.add(p.target)
            elif p.kind == "sensor_drift":
                f.drift[p.target[4:]] = 0.10 * (i - p.start) / STEPS_PER_HOUR
        return f

    # ------------------------------------------------------------------ a day
    def run_day(self) -> DayLog:
        """Let one day pass. Returns its readings."""
        day, date = self.day, date_of(self.day)
        holiday, event, filters = holiday_name(date), self.event(self.day), filters_replaced(date)
        if filters:
            fresh = self._rng(23, day).normal(0, 0.01, len(CLEAN_FILTER))
            self.building.filt = {a: v + float(e) for (a, v), e in zip(CLEAN_FILTER.items(), fresh)}
        self._plan_day(day, closed=date.dayofweek >= 5 or bool(holiday))
        oat, rh = self.climate.day(day)
        sky, people, doy = self.climate.sky(day), self.people(day), date.dayofyear
        self.building.rng = self._rng(31, day)                 # the day's small random pushes on the rooms
        jitter = self._rng(32, day).normal(0, 1, (STEPS_PER_DAY, len(POINTS)))
        V, SP = np.empty((STEPS_PER_DAY, len(POINTS))), np.empty((STEPS_PER_DAY, len(POINTS)))
        started = np.zeros(STEPS_PER_DAY, dtype=bool)
        for slot in range(STEPS_PER_DAY):
            i, h = day * STEPS_PER_DAY + slot, slot / STEPS_PER_HOUR
            out = self.building.step(
                date + pd.Timedelta(minutes=STEP_MIN * slot), float(oat[slot]), float(rh[slot]), self._faults(i),
                event=event and EVENT_HOURS[0] <= h < EVENT_HOURS[1], holiday=bool(holiday),
                sun=sun_gains(doy, h, sky), people=people,
                event_start=event and EVENT_START_HOURS[0] <= h < EVENT_START_HOURS[1])
            # Turn the physics into readings: sensor noise, bad sensors, rounding.
            v = np.array([out[p][0] for p in POINTS])
            self._noise = 0.5 * self._noise + 0.5 * jitter[slot] * self._sigma
            v = v + np.where(v == 0, 0.25, 1.0) * self._noise
            v = np.where(self._positive, np.abs(v), v)
            for p in self.acting(i):
                if p.kind == "spike":
                    v[self.col[p.target]] += 9.5
                elif p.kind == "stuck_sensor":
                    if p.frozen is None:
                        p.frozen = float(v[self.col[p.target]])
                    v[self.col[p.target]] = p.frozen
            V[slot] = np.where(self._digits == 3, np.round(v, 3), np.round(v, 2))
            SP[slot] = np.round([out[p][1] for p in POINTS], 2)
            started[slot] = self.building.started
        self.day += 1
        return DayLog(date, V, SP, started, holiday, self.climate.spell(day), event, filters)

    # ------------------------------------------------- stop now, go on later
    def state(self) -> dict:
        """All that is needed to go on from the coming midnight. Holds answers: keep it from the agent."""
        b, first = self.building, self.day * STEPS_PER_DAY
        return {
            "what": "State of the imaginary building at midnight, to go on from. SYNTHETIC. Holds answers.",
            "building_number": self.seed, "next_day": f"{date_of(self.day):%Y-%m-%d}",
            "quiet_before": f"{date_of(self.quiet_before):%Y-%m-%d}", "problem_rate": self.rate,
            "building": {"room_temperature": dict(b.zt), "integrators": dict(b.integ), "filters": dict(b.filt),
                         "hot_water": b.hwst, "started": bool(b.started), "night_cooling": dict(b.night_cool),
                         "reheat_reset": dict(b.heat_integ), "free_air": bool(b.free_air),
                         "boilers_enabled": bool(b.hw_on), "chiller_on": bool(b.chiller)},
            "sensor_noise": [float(x) for x in self._noise],
            "problems_so_far": self._numbered,
            "problems_not_over": [asdict(p) for p in self.problems if p.end >= first],
        }

    @classmethod
    def from_state(cls, s: dict) -> "World":
        w = cls(s["building_number"], s["next_day"], s["quiet_before"], s["problem_rate"])
        b, saved = w.building, s["building"]
        b.zt, b.integ, b.filt = dict(saved["room_temperature"]), dict(saved["integrators"]), dict(saved["filters"])
        b.hwst, b.started, b.night_cool = saved["hot_water"], saved["started"], dict(saved["night_cooling"])
        b.heat_integ = dict(saved["reheat_reset"])
        b.free_air, b.hw_on, b.chiller = saved["free_air"], saved["boilers_enabled"], saved["chiller_on"]
        w._noise = np.array(s["sensor_noise"])
        w.problems = [Problem(**p) for p in s["problems_not_over"]]      # earlier ones are over
        w._numbered = s["problems_so_far"]
        return w


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def readings(logs: list[DayLog]) -> pd.DataFrame:
    """Days of readings as one table in the app's upload format. No answers inside."""
    per_day = STEPS_PER_DAY
    m = per_day * len(logs)
    at = np.concatenate([pd.date_range(g.date, periods=per_day, freq=f"{STEP_MIN}min").to_numpy() for g in logs])
    hour = np.tile(np.arange(per_day) / STEPS_PER_HOUR, len(logs))
    per = lambda values: np.repeat(np.array(values, dtype=object), per_day)       # one value per day -> per step
    stamps = pd.DatetimeIndex(at)
    open_ = np.array([occupied(t) for t in stamps]) & (per([g.holiday for g in logs]) == "")
    status = np.where(open_, "occupied", np.where(np.concatenate([g.started for g in logs]), "startup",
                                                  "unoccupied")).astype(object)
    note = per([f"Holiday, building closed ({g.holiday})" if g.holiday else g.spell for g in logs])
    event = per([g.event for g in logs]).astype(bool)
    during = event & (hour >= EVENT_HOURS[0]) & (hour < EVENT_HOURS[1])
    before = event & (hour >= EVENT_START_HOURS[0]) & (hour < EVENT_START_HOURS[1])
    filters = per([g.filters for g in logs]).astype(bool) & (hour >= 8) & (hour < 10)
    V, SP = np.vstack([g.V for g in logs]), np.vstack([g.SP for g in logs])
    out: dict[str, list] = {c: [] for c in COLUMNS}
    for j, p in enumerate(POINTS):
        x = INFO[p]
        st, nt = status, note
        if x["floor"] == "3":                          # the event concerns floor 3 ...
            st = np.where(during, "occupied", np.where(before, "startup", st))
        if x["floor"] in ("3", "R"):                   # ... and the equipment on the roof that serves it
            nt = np.where(during | before, EVENT_NOTE, nt)
        if x["zone"] in AHUS:
            nt = np.where(filters, FILTER_NOTE, nt)
        for c, v in (("timestamp", at), ("value", V[:, j]), ("setpoint", SP[:, j]), ("status", st),
                     ("operating_note", nt)):
            out[c].append(v)
        for c in ("building", "floor", "zone", "equipment", "sensor_type", "point_class", "unit"):
            out[c].append(np.full(m, x[c], dtype=object))
        out["sensor_id"].append(np.full(m, p, dtype=object))
    return pd.DataFrame({c: np.concatenate(out[c]) for c in COLUMNS})


def calendar(world: World, first, last) -> pd.DataFrame:
    """The operations calendar from ``first`` to ``last`` (both days included): closures, events,
    maintenance and weather spells. This is what a facility's event calendar would hold; no answers."""
    rows, spell = [], None
    for day in range(day_number(first), day_number(last) + 1):
        date, now = date_of(day), world.climate.spell(day)
        if spell and (now != spell["note"] or date - spell["end"].normalize() > pd.Timedelta(days=1)):
            rows.append(spell)
            spell = None
        if now:
            end = date + pd.Timedelta(hours=23, minutes=45)
            spell = {**spell, "end": end} if spell else {"start": date, "end": end, "where": "weather", "note": now}
        if holiday_name(date):
            rows.append({"start": date, "end": date + pd.Timedelta(hours=23, minutes=45), "where": "whole building",
                         "note": f"Holiday, building closed ({holiday_name(date)})"})
        if world.event(day):
            rows.append({"start": date + pd.Timedelta(hours=EVENT_START_HOURS[0]),
                         "end": date + pd.Timedelta(hours=EVENT_HOURS[1]) - pd.Timedelta(minutes=STEP_MIN),
                         "where": "floor 3 and AHU-2", "note": EVENT_NOTE})
        if filters_replaced(date):
            rows.append({"start": date + pd.Timedelta(hours=8), "end": date + pd.Timedelta(hours=9, minutes=45),
                         "where": "AHU-1 and AHU-2", "note": FILTER_NOTE})
    if spell:
        rows.append(spell)
    return pd.DataFrame(rows, columns=["start", "end", "where", "note"]).sort_values("start").reset_index(drop=True)


def answers(world: World) -> pd.DataFrame:
    """What really went wrong, in plain words. Never shown to the agent."""
    return pd.DataFrame([{
        "problem": p.pid, "kind": p.kind, "what": KINDS[p.kind].label, "where": p.target, "equipment": p.equipment,
        "start": step_time(p.start), "end": step_time(p.end),
        "hours": round((p.end - p.start + 1) / STEPS_PER_HOUR, 2), "in_plain_words": p.what,
    } for p in world.problems],
        columns=["problem", "kind", "what", "where", "equipment", "start", "end", "hours", "in_plain_words"])

"""The live building: new readings, surprise problems, and detection as time passes.

    run = LiveRun(seed=1)      # four normal weeks are simulated and learned first
    run.advance(4)             # one hour passes: four new readings per point
    run.alarms                 # what the app noticed
    run.problems               # what really happened (the answer list)

Three rules keep it honest:

* **Only the past is used.** The bundled samples are analyzed looking back, so
  a reading is judged with data from before *and after* it. Here the routine
  and the Isolation Forest are learned from the previous four weeks, and every
  new reading is judged once, when it arrives.
* **The answers stay apart.** Problems are kept in ``LiveRun.problems``. They
  are never written into the readings, so neither the detection steps, the
  triage rules nor the agent can see them.
* **A run can be repeated.** The run number fixes the weather, the noise and
  the surprises. The same number gives the same building, reading by reading.

This is simulated data. "Real time" means the readings arrive one after
another, faster than a real clock; no real building is connected.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import preprocessing, seasonal
from .agent import system as sysmod
from .agent import triage
from .isolation_forest import DEFAULT_RANDOM_STATE, FEATURE_AVAILABILITY_MIN
from .simulator import (AHUS, STEP_MIN, ZONES, Building, Faults, occupied, point_info,
                        topology)

STEPS_PER_HOUR = 60 // STEP_MIN
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
HISTORY_DAYS = 28
FIRST_READING = pd.Timestamp("2026-02-23 06:00")     # a Monday; live time starts four weeks later
WINDOW = 48                                          # the app's default look-back, in readings
Z_THRESHOLD = SEASONAL_THRESHOLD = 4.0
CONTAMINATION = 0.01
TREES = 100
TRIAGE_DAYS = 3                                      # how far back the triage rules look
NOISE = {"degF": 0.12, "%RH": 0.6, "psi": 0.15, "kW": 0.6, "inH2O": 0.01, "cfm": 8.0, "%": 0.0}


# ---------------------------------------------------------------------------
# Weather and calendar: fixed by the run number and the day
# ---------------------------------------------------------------------------
class Outdoors:
    """Weather and the operations calendar. Day 0 is the first day of history."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._days: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _rng(self, purpose: int, n: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, purpose, n + 10])

    def spell(self, day: int) -> str:
        """"cold front", "warm spell" or "" for one day."""
        week, dow = divmod(day, 7)
        rng = self._rng(11, week)
        kind, first, length = rng.random(), int(rng.integers(1, 5)), int(rng.integers(2, 4))
        if not first <= dow < first + length:
            return ""
        return "cold front" if kind < 0.35 else "warm spell" if kind < 0.65 else ""

    def holiday(self, day: int) -> bool:
        """About one weekday in three weeks the building stays closed."""
        week, dow = divmod(day, 7)
        rng = self._rng(12, week)
        return bool(rng.random() < 0.33 and dow == int(rng.integers(0, 5)))

    def event(self, day: int) -> bool:
        """Some Saturdays there is an event on floor 3, 08:00-14:00."""
        week, dow = divmod(day, 7)
        return dow == 5 and bool(self._rng(13, week).random() < 0.35)

    def _mean(self, day: int) -> float:
        rng = self._rng(14, day)
        base = {"cold front": 41.0, "warm spell": 74.0}.get(self.spell(day), 61.0)
        return base + rng.normal(0, 1.8)

    def _swing(self, day: int) -> float:
        return 7.0 if self.spell(day) == "cold front" else 11.5 + self._rng(16, day).normal(0, 1.0)

    def day(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        """Outdoor temperature and humidity for every step of one day."""
        if day not in self._days:
            rng = self._rng(15, day)
            hour = np.arange(STEPS_PER_DAY) / STEPS_PER_HOUR
            mean = np.interp(hour, [-12, 12, 36], [self._mean(day - 1), self._mean(day), self._mean(day + 1)])
            amp = np.interp(hour, [-12, 12, 36], [self._swing(day - 1), self._swing(day), self._swing(day + 1)])
            wander = np.cumsum(rng.normal(0, 0.12, STEPS_PER_DAY))
            wander -= np.linspace(wander[0], wander[-1], STEPS_PER_DAY)     # days join without a jump
            oat = mean - amp * np.cos((hour - 4) / 24 * 2 * np.pi) + wander + rng.normal(0, 0.2, STEPS_PER_DAY)
            rh = np.clip(70 - 1.2 * (oat - 55) + rng.normal(0, 2, STEPS_PER_DAY), 18, 98)
            self._days[day] = (oat, rh)
        return self._days[day]


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProblemKind:
    key: str
    label: str
    what: str                 # {x} is the equipment or the point
    expected: tuple           # triage categories that describe it correctly
    targets: tuple            # where it can happen
    hours: tuple              # shortest and longest duration


_TEMPS = tuple(f"VAV-{z}.ZoneTemp" for z in ZONES) + tuple(f"{a}.{p}" for a in AHUS for p in ("SAT", "MAT", "RAT")) \
    + ("HW.HWST", "HW.HWRT", "CHW.CHWST", "CHW.CHWRT")
KINDS: dict[str, ProblemKind] = {k.key: k for k in (
    ProblemKind("stuck_valve", "Cooling valve stuck", "The cooling valve of {x} is stuck about a quarter open, so it "
                "cannot cool enough.", ("equipment", "performance"), tuple(AHUS), (26, 60)),
    ProblemKind("stuck_damper", "Room air damper failed closed", "The damper of {x} failed closed, so almost no air "
                "reaches the room.", ("equipment",), tuple(f"VAV-{z}" for z in ZONES), (24, 72)),
    ProblemKind("boiler_failure", "Backup boiler locked out", "Boiler 2 is locked out, so one boiler must heat the "
                "whole building.", ("equipment", "performance"), ("BLR-2",), (8, 30)),
    ProblemKind("damper_stuck_open", "Outdoor-air damper stuck open", "The outdoor-air damper of {x} is stuck wide "
                "open, whatever it is told.", ("equipment",), tuple(AHUS), (30, 72)),
    ProblemKind("schedule_override", "Running after hours", "{x} was left running while the building is empty.",
                ("operation",), tuple(AHUS), (9, 10)),
    ProblemKind("sensor_drift", "Room sensor drifting", "The temperature sensor of {x} slowly drifts upward, about "
                "0.1 °F every hour.", ("equipment", "sensor_drift"), tuple(f"VAV-{z}" for z in ZONES), (60, 90)),
    ProblemKind("stuck_sensor", "Sensor frozen", "The sensor {x} is frozen: it repeats its last value.",
                ("sensor_stuck",), _TEMPS, (18, 30)),
    ProblemKind("spike", "One bad reading", "The sensor {x} sent one wrong reading.", ("sensor_spike",), _TEMPS,
                (0, 0)),
)}


@dataclass
class Problem:
    """One thing that really went wrong: the answer list."""

    pid: str
    kind: str
    target: str
    equipment: str            # as the triage names it
    start: int                # first step it acts on
    end: int                  # last step it acts on
    by: str = "surprise"      # "surprise" or "you"
    frozen: float | None = None

    @property
    def what(self) -> str:
        return KINDS[self.kind].what.format(x=self.target)


def _equipment_of(target: str) -> str:
    return point_info(target)["equipment"] if "." in target else {"BLR-2": "HW-PLANT"}.get(target, target)


@dataclass
class Alarm:
    """Something the triage rules marked for review while the building ran."""

    aid: str
    equipment: str
    raised: int               # the step at which the app first showed it
    start: pd.Timestamp       # first flagged reading
    end: pd.Timestamp         # last flagged reading so far
    category: str
    priority: int | None
    rule: str
    points: str
    location: str
    sensor_id: str
    episode_id: str = ""
    steps: str = ""
    what_to_check: str = ""
    state: str = "active"     # "active", "cleared" or "explained"
    log: list = field(default_factory=list)      # (step, category, priority) each time the verdict changed
    finding: dict | None = None

    @property
    def label(self) -> str:
        return triage.CATEGORIES[self.category][0]


# ---------------------------------------------------------------------------
# Detection that only looks back
# ---------------------------------------------------------------------------
def _average_path(n) -> np.ndarray:
    """Average path length of an unsuccessful search among n readings."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return out


class ForestBank:
    """Many scikit-learn Isolation Forests, scored together.

    scikit-learn needs several milliseconds per call and there is one forest
    per sensor, which is too slow for every new reading. The trees are copied
    into arrays once and all sensors walk down them at the same time. The
    scores equal ``-IsolationForest.score_samples`` (see tests/test_live.py).
    """

    def __init__(self, n_sensors: int, n_features: int):
        self.k, self.f = n_sensors, n_features
        self.mean = np.zeros((n_sensors, n_features))
        self.scale = np.ones((n_sensors, n_features))
        self.used = np.zeros((n_sensors, n_features), dtype=bool)
        self.cut = np.full(n_sensors, np.inf)
        self._parts: list[dict | None] = [None] * n_sensors
        self._packed = None

    def fit(self, j: int, X: np.ndarray, train: np.ndarray, seed: int = DEFAULT_RANDOM_STATE) -> None:
        """Learn sensor ``j`` from its past readings (rows with every feature)."""
        used = np.isfinite(X).mean(axis=0) >= FEATURE_AVAILABILITY_MIN
        rows = np.isfinite(X[:, used]).all(axis=1) & train
        self.used[j], self._packed = used, None
        if rows.sum() < 64:
            self._parts[j], self.cut[j] = None, np.inf
            return
        A = X[rows][:, used]
        mean, scale = A.mean(axis=0), A.std(axis=0)
        scale[scale < 1e-12] = 1.0
        self.mean[j], self.scale[j] = 0.0, 1.0
        self.mean[j, used], self.scale[j, used] = mean, scale
        A = (A - mean) / scale
        model = IsolationForest(n_estimators=TREES, contamination=CONTAMINATION, random_state=seed).fit(A)
        self.cut[j] = -float(model.offset_)
        columns, parts = np.flatnonzero(used), []
        for est in model.estimators_:
            t = est.tree_
            depth = np.zeros(t.node_count)
            for node in range(t.node_count):
                if t.children_left[node] != -1:
                    depth[t.children_left[node]] = depth[t.children_right[node]] = depth[node] + 1
            leaf, me = t.children_left == -1, np.arange(t.node_count)
            parts.append(dict(left=np.where(leaf, me, t.children_left), right=np.where(leaf, me, t.children_right),
                              feat=np.where(leaf, 0, columns[np.where(leaf, 0, t.feature)]), thr=t.threshold.copy(),
                              value=depth + _average_path(t.n_node_samples), depth=int(depth.max())))
        self._parts[j] = dict(trees=parts, norm=TREES * float(_average_path(np.array([model.max_samples_]))[0]))

    def _pack(self) -> dict:
        keys, n = ("left", "right", "feat", "thr", "value"), 0
        root = np.zeros((self.k, TREES), dtype=np.int64)
        norm, chunks, depth = np.ones(self.k), {k: [] for k in keys}, 0
        for j, part in enumerate(self._parts):
            if part is None:
                continue
            norm[j] = part["norm"]
            for i, t in enumerate(part["trees"]):
                root[j, i] = n
                for k in keys:
                    chunks[k].append(t[k] + n if k in ("left", "right") else t[k])
                n += len(t["left"])
                depth = max(depth, t["depth"])
        return dict({k: np.concatenate(v) for k, v in chunks.items()}, root=root, norm=norm, depth=depth)

    def score(self, X: np.ndarray) -> np.ndarray:
        """One row of features per sensor. NaN where a used feature is missing."""
        if self._packed is None:
            self._packed = self._pack()
        P = self._packed
        ok = (np.isfinite(X) | ~self.used).all(axis=1) & np.array([p is not None for p in self._parts])
        Z = np.where(self.used, (X - self.mean) / self.scale, 0.0)
        Z = np.nan_to_num(Z).astype(np.float32)
        node, rows = P["root"].copy(), np.arange(self.k)[:, None]
        for _ in range(P["depth"]):
            node = np.where(Z[rows, P["feat"][node]] <= P["thr"][node], P["left"][node], P["right"][node])
        out = 2.0 ** (-P["value"][node].sum(axis=1) / P["norm"])
        return np.where(ok, out, np.nan)


def fit_routines(hours: np.ndarray, V: np.ndarray, keep: np.ndarray,
                 harmonics_per_day: int = seasonal.DEFAULT_HARMONICS_PER_DAY) -> tuple[np.ndarray, np.ndarray]:
    """``seasonal.fit_routine`` for many sensors that share their timestamps.

    Same model and same robust passes, solved with normal equations because
    the design matrix is shared. Returns coefficients (terms x sensors) and
    one spread per sensor (NaN when no routine could be learned).
    """
    harmonics = 7 * harmonics_per_day
    X = seasonal.design_matrix(hours, seasonal.WEEK_HOURS, harmonics)
    n, k = X.shape[1], V.shape[1]
    coef, scale = np.full((n, k), np.nan), np.full(k, np.nan)
    for j in range(k):
        y = V[:, j]
        good = np.isfinite(y) & keep[:, j]
        if good.sum() < 3 * n:
            continue
        use, b, s = good, None, 0.0
        for _ in range(seasonal.ROBUST_PASSES + 1):
            A = X[use]
            b = np.linalg.solve(A.T @ A + 1e-9 * np.eye(n), A.T @ y[use])
            r = y - X @ b
            s = seasonal._mad_scale(r[use])
            if s <= 0:
                break
            new = good & (np.abs(r) <= seasonal.CLIP_MADS * s)
            if new.sum() < 3 * n or (new == use).all():
                break
            use = new
        if s > 0:
            r = y - X @ b
            coef[:, j], scale[j] = b, seasonal._mad_scale(r[use])
    return coef, scale


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
SCORES = ("expected", "resid", "sz", "z_mean", "z_std", "z", "r_mean", "r_std", "delta", "if_score")
FLAGS = ("constant", "seasonal", "zscore", "iforest")


class LiveRun:
    """One building, one clock. See the module docstring."""

    def __init__(self, seed: int = 1, surprises: bool = True):
        self.seed, self.surprises = int(seed), surprises
        self.first, self._offset = FIRST_READING, 6 * STEPS_PER_HOUR
        self.outdoors = Outdoors(seed)
        self.building = Building(np.random.default_rng([self.seed, 1]))
        self._noise_rng = np.random.default_rng([self.seed, 2])
        self._begin()
        first = self._physics(FIRST_READING, 0)
        self._set_points(list(first))
        self._noise = np.zeros(len(self.points))
        self._alloc(HISTORY_DAYS * STEPS_PER_DAY + 14 * STEPS_PER_DAY)

        self._store(first)
        while self.n < HISTORY_DAYS * STEPS_PER_DAY:
            self._store(self._physics(self.time(self.n), self.n))
        self._learn_past()
        self._plan_day(self.n // STEPS_PER_DAY, first_day=True)

    def _begin(self) -> None:
        self.problems: list[Problem] = []
        self.alarms: "OrderedDict[str, Alarm]" = OrderedDict()
        self.episodes = pd.DataFrame()
        self.calendar = pd.DataFrame(columns=["start", "end", "building", "note"])
        self.topology = topology()
        self.n = 0                                     # readings so far, per point
        self.review_hours = 1                          # how often recent flags are sorted into alarms
        self._routine_starts: list[tuple[str, pd.Timestamp]] = []
        self._last_triage = -1

    def _set_points(self, points: list[str]) -> None:
        self.points = points
        self.info = {p: point_info(p) for p in self.points}
        self.col = {p: i for i, p in enumerate(self.points)}
        self.scored = [p for p in self.points if self.info[p]["point_class"] == "sensor"]
        self._sc = np.array([self.col[p] for p in self.scored])
        self._sigma = np.array([NOISE[self.info[p]["unit"]] for p in self.points])
        self._digits = np.array([3 if self.info[p]["unit"] == "inH2O" else 2 for p in self.points])
        self._positive = np.array([self.info[p]["unit"] in ("cfm", "kW", "psi", "inH2O", "%RH") for p in self.points])

    def _learn_past(self) -> None:
        """Four weeks are in: learn what is normal. Live time starts here."""
        self.live_from = self.n
        self.forest = ForestBank(len(self.scored), len(preprocessing.CANDIDATE_FEATURES))
        self._learn(all_forests=True)
        for i in range(self.n - 7 * STEPS_PER_DAY, self.n):
            self._score(i)
        # What the past week looked like, so a repeating routine is recognized
        # as one from the first live day.
        eps = triage.build_episodes(self.frame(7), None, self.topology).episodes
        self._routine_starts = [(e["equipment"], e["start"]) for _, e in eps.iterrows()] if len(eps) else []

    # -------------------------------------------------------------- the clock
    def time(self, i: int) -> pd.Timestamp:
        return self.first + pd.Timedelta(minutes=STEP_MIN * int(i))

    @property
    def now(self) -> pd.Timestamp:
        """Time of the newest reading."""
        return self.time(self.n - 1)

    @property
    def live_steps(self) -> int:
        return self.n - self.live_from

    def _day_slot(self, i: int) -> tuple[int, int]:
        """Calendar day (0 = the first Monday) and step within that day."""
        return divmod(int(i) + self._offset, STEPS_PER_DAY)

    def note(self, i: int) -> str:
        """The operations calendar at one step ("" on an ordinary day)."""
        day, slot = self._day_slot(i)
        if self.outdoors.holiday(day):
            return "Holiday, building closed"
        if self.outdoors.event(day) and 8 <= slot / STEPS_PER_HOUR < 14:
            return "Saturday event on floor 3"
        return self.outdoors.spell(day)

    def is_occupied(self, i: int) -> bool:
        return occupied(self.time(i)) and not self.outdoors.holiday(self._day_slot(i)[0])

    # ----------------------------------------------------------- the building
    def acting(self, i: int) -> list[Problem]:
        return [p for p in self.problems if p.start <= i <= p.end]

    def _physics(self, ts: pd.Timestamp, i: int) -> dict:
        day, slot = self._day_slot(i)
        oat, rh = self.outdoors.day(day)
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
        event = self.outdoors.event(day) and 8 <= slot / STEPS_PER_HOUR < 14
        return self.building.step(ts, float(oat[slot]), float(rh[slot]), f, event=event,
                                  holiday=self.outdoors.holiday(day))

    def _alloc(self, size: int) -> None:
        old = getattr(self, "V", None)
        k, s = len(self.points), len(self.scored)
        self.V, self.SP = np.full((size, k), np.nan), np.full((size, k), np.nan)
        self.S = {c: np.full((size, s), np.nan) for c in SCORES}
        self.F = {c: np.zeros((size, s), dtype=bool) for c in FLAGS}
        if old is not None:
            m = len(old)
            self.V[:m], self.SP[:m] = old, self._old_sp
            for c in SCORES:
                self.S[c][:m] = self._old_s[c]
            for c in FLAGS:
                self.F[c][:m] = self._old_f[c]

    def _grow(self) -> None:
        self._old_sp, self._old_s, self._old_f = self.SP, self.S, self.F
        self._alloc(len(self.V) + 28 * STEPS_PER_DAY)
        del self._old_sp, self._old_s, self._old_f

    def _store(self, out: dict) -> None:
        """Turn the physics into readings: sensor noise, bad sensors, rounding."""
        if self.n >= len(self.V):
            self._grow()
        i = self.n
        v = np.array([out[p][0] for p in self.points])
        self._noise = 0.5 * self._noise + 0.5 * self._noise_rng.normal(0, 1, len(v)) * self._sigma
        v = v + np.where(v == 0, 0.25, 1.0) * self._noise
        v = np.where(self._positive, np.abs(v), v)
        for p in self.acting(i):
            if p.kind == "spike":
                v[self.col[p.target]] += 9.5
            elif p.kind == "stuck_sensor":
                if p.frozen is None:
                    p.frozen = float(v[self.col[p.target]])
                v[self.col[p.target]] = p.frozen
        self.V[i] = np.where(self._digits == 3, np.round(v, 3), np.round(v, 2))
        self.SP[i] = np.round([out[p][1] for p in self.points], 2)
        self.n += 1

    # -------------------------------------------------------------- detection
    def _hours(self, idx) -> np.ndarray:
        base = (self.first - seasonal._EPOCH) / pd.Timedelta(hours=1)
        return base + np.asarray(idx, dtype=float) / STEPS_PER_HOUR

    def _clock_features(self, idx: np.ndarray) -> np.ndarray:
        h = self._hours(idx)                           # hours since a Monday 00:00
        return np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), (h % 168 >= 120) * 1.0])

    def _learn(self, all_forests: bool = False) -> None:
        """Learn "normal" from the last four weeks, up to now and no further."""
        hi, lo = self.n, self.n - HISTORY_DAYS * STEPS_PER_DAY
        V = self.V[lo:hi, self._sc]
        rows = np.arange(lo, hi)
        const = np.zeros(V.shape, dtype=bool)
        win = np.lib.stride_tricks.sliding_window_view(V, WINDOW, axis=0)      # rows-47 x sensors x 48
        const[WINDOW:] = (win.max(axis=2) - win.min(axis=2))[:-1] == 0.0
        hours = self._hours(rows)
        self.coef, self.spread = fit_routines(hours, V, ~const)
        L = V - seasonal.design_matrix(hours, seasonal.WEEK_HOURS, (len(self.coef) - 1) // 2) @ self.coef
        self.S["resid"][hi - WINDOW:hi] = L[-WINDOW:]  # the next z-scores use the same routine
        week_part = self._day_slot(self.n)[0] % 7
        todo = [j for j in range(len(self.scored)) if all_forests or j % 7 == week_part]
        if not todo:
            return
        r_mean, r_std = np.full(V.shape, np.nan), np.full(V.shape, np.nan)
        r_mean[WINDOW - 1:], r_std[WINDOW - 1:] = win.mean(axis=2), win.std(axis=2)
        delta = np.vstack([np.full((1, V.shape[1]), np.nan), np.diff(V, axis=0)])
        gap, clock = V - self.SP[lo:hi, self._sc], self._clock_features(rows)
        for j in todo:
            X = np.column_stack([V[:, j], L[:, j], delta[:, j], r_mean[:, j], r_std[:, j], gap[:, j], clock])
            self.forest.fit(j, X, ~const[:, j])

    def _score(self, i: int) -> None:
        """The four steps for the readings of step ``i``, from earlier readings."""
        sc, S, F = self._sc, self.S, self.F
        v, past = self.V[i, sc], self.V[i - WINDOW:i, sc]
        const = past.max(axis=0) == past.min(axis=0)
        x = seasonal.design_matrix(self._hours([i]), seasonal.WEEK_HOURS, (len(self.coef) - 1) // 2)
        expected = (x @ self.coef)[0]
        resid = v - expected
        sz = resid / self.spread
        left = S["resid"][i - WINDOW:i]
        if np.isnan(left).all():                       # first scored step: rebuild the look-back window
            xs = seasonal.design_matrix(self._hours(np.arange(i - WINDOW, i)), seasonal.WEEK_HOURS,
                                        (len(self.coef) - 1) // 2)
            left = past - xs @ self.coef
            S["resid"][i - WINDOW:i] = left
        # Sensors without a routine are compared on their raw readings.
        base, cur = np.where(np.isnan(expected), past, left), np.where(np.isnan(expected), v, resid)
        z_mean, z_std = base.mean(axis=0), base.std(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where((z_std > 1e-12) & ~const, (cur - z_mean) / z_std, np.nan)
        near = self.V[i - WINDOW + 1:i + 1, sc]
        r_mean, r_std, delta = near.mean(axis=0), near.std(axis=0), v - self.V[i - 1, sc]
        clock = np.repeat(self._clock_features(np.array([i])), len(sc), axis=0)
        X = np.column_stack([v, resid, delta, r_mean, r_std, v - self.SP[i, sc], clock])
        score = self.forest.score(X)
        for name, val in (("expected", expected), ("resid", resid), ("sz", sz), ("z_mean", z_mean), ("z_std", z_std),
                          ("z", z), ("r_mean", r_mean), ("r_std", r_std), ("delta", delta), ("if_score", score)):
            S[name][i] = val
        with np.errstate(invalid="ignore"):
            F["constant"][i] = const
            F["seasonal"][i] = np.abs(sz) >= SEASONAL_THRESHOLD
            F["zscore"][i] = np.abs(z) >= Z_THRESHOLD
            F["iforest"][i] = score > self.forest.cut

    # ------------------------------------------------------------ one step on
    def advance(self, steps: int = 1) -> list[Alarm]:
        """Let ``steps`` x 15 minutes pass. Returns the alarms raised meanwhile."""
        new: list[Alarm] = []
        for _ in range(int(steps)):
            day, slot = self._day_slot(self.n)
            if slot == 0:                              # midnight: learn from the day that ended
                self._learn()
                self._plan_day(day)
            self._next()
            self._score(self.n - 1)
            if self.n % (self.review_hours * STEPS_PER_HOUR) == 0:
                new += self._review()
        return new

    def _next(self) -> None:
        """The next reading of every point."""
        self._store(self._physics(self.time(self.n), self.n))

    # --------------------------------------------------------------- problems
    def busy(self, equipment: str, a: int, b: int) -> bool:
        return any(p.equipment == equipment and p.start <= b and p.end >= a for p in self.problems)

    def add_problem(self, kind: str, target: str, start: int | None = None, hours: float | None = None,
                    by: str = "you") -> Problem | None:
        """Break something. Returns None when that equipment already has a problem."""
        k = KINDS[kind]
        if target not in k.targets:
            raise ValueError(f"{kind} cannot happen at {target}")
        start = self.n if start is None else max(int(start), self.n)
        hours = float(np.mean(k.hours)) if hours is None else hours
        end = start + max(0, int(round(hours * STEPS_PER_HOUR)) - 1)
        if self.busy(_equipment_of(target), start, end):
            return None
        p = Problem(f"P{len(self.problems) + 1:02d}", kind, target, _equipment_of(target), start, end, by)
        self.problems.append(p)
        return p

    def _plan_day(self, day: int, first_day: bool = False) -> None:
        """Decide, from the run number alone, whether something breaks today."""
        if not self.surprises:
            return
        rng = np.random.default_rng([self.seed, 21, day])
        dice, pick, where, at, length = rng.random(), rng.random(), rng.random(), rng.random(), rng.random()
        if not first_day and dice > 0.65:
            return
        midnight = day * STEPS_PER_DAY - 6 * STEPS_PER_HOUR
        if sum(p.end >= midnight + 12 * STEPS_PER_HOUR and p.kind != "spike" for p in self.problems) >= 2:
            return                                     # at most two at a time, so each can be told apart
        dow, oat = day % 7, np.concatenate([self.outdoors.day(day)[0], self.outdoors.day(day + 1)[0]])
        closed = dow >= 5 or self.outdoors.holiday(day)
        # Only problems that this weather and this day can bring out: a stuck
        # cooling valve does nothing on a cold day.
        can = ["stuck_sensor", "spike", "sensor_drift", "schedule_override"]
        if not closed:
            can.append("stuck_damper")
            if oat.max() > 74:
                can += ["stuck_valve"] * 2
        if oat.min() < 42:
            can += ["boiler_failure"] * 2
        if np.median(oat) < 56:
            can += ["damper_stuck_open"] * 2
        k = KINDS[can[int(pick * len(can))]]
        target = k.targets[int(where * len(k.targets))]
        hour = 19.0 if k.key == "schedule_override" and not closed else 7.0 + 8.0 * at
        if k.key == "boiler_failure":
            hour = 1.0 + 3.0 * at if not first_day else 7.0
        start = midnight + int(round(hour * STEPS_PER_HOUR))
        self.add_problem(k.key, target, max(start, self.n + STEPS_PER_HOUR),
                         k.hours[0] + length * (k.hours[1] - k.hours[0]), by="surprise")

    # ----------------------------------------------------------------- alarms
    def _review(self) -> list[Alarm]:
        """Group recent flags into episodes, apply the triage rules, keep the alarms."""
        i, recent = self.n, (1 + self.review_hours) * STEPS_PER_HOUR
        lo = max(self.live_from, i - recent)
        flagged = any(self.F[c][lo:i].any() for c in FLAGS)
        if not flagged and not any(a.state == "active" for a in self.alarms.values()):
            return []
        df = self.frame(TRIAGE_DAYS)
        # Only what is still going on needs sorting: flags older than half a day
        # are left out, except on equipment whose alarm is still active.
        since = {a.equipment: a.start for a in self.alarms.values() if a.state == "active"}
        edge = self.now - pd.Timedelta("12h")
        cut = df["extra_equipment"].map(lambda e: min(edge, since.get(e, edge)))
        old = (df["timestamp"] < cut).to_numpy()
        df.loc[old, list(triage.FLAG_COLS)] = False
        calendar = triage.calendar_from_data(df)
        settle = calendar.copy()                       # rooms take a while to settle after an event
        settle["end"] = settle["end"] + pd.Timedelta("2h")
        self.episodes, self.calendar = triage.build_episodes(df, settle, self.topology).episodes, calendar
        self._last_triage = i
        return self._update_alarms()

    def _still_there(self, a: Alarm) -> bool:
        """Does an equipment check still find the problem in the last two hours?

        A flag marks what is unusual, and an unusual state that lasts can stop
        being flagged. A valve that is open without cooling is still a problem.
        """
        if a.category not in ("equipment", "performance"):
            return False
        lo = self.n - 12 * STEPS_PER_HOUR
        at = pd.date_range(self.time(lo), periods=self.n - lo, freq=f"{STEP_MIN}min")
        V = pd.DataFrame(self.V[lo:self.n], index=at, columns=self.points)
        SP = pd.DataFrame(self.SP[lo:self.n], index=at, columns=self.points)
        sysm = sysmod.System(self.topology, {p: x["equipment"] for p, x in self.info.items()},
                             {p: x["sensor_type"] for p, x in self.info.items()})
        return bool(sysmod.check(sysm, a.equipment, self.now - pd.Timedelta("1h"), self.now, V, SP, None, ""))

    def _is_routine(self, equipment: str, start: pd.Timestamp) -> bool:
        """R10 with a longer memory than the triage window: the same equipment was
        flagged at about this time of day on three or more other days."""
        tod, days = start.hour * 60 + start.minute, set()
        for eq, s in self._routine_starts:
            if eq == equipment and s.normalize() != start.normalize() and abs(s.hour * 60 + s.minute - tod) <= 75:
                days.add(s.normalize())
        return len(days) >= 3

    def _relabel(self, idx, category: str, rule: str) -> None:
        priority = triage.CATEGORIES[category][1]
        self.episodes.loc[idx, ["category", "category_label", "rule"]] = [
            category, triage.CATEGORIES[category][0], rule]
        self.episodes.loc[idx, "priority"] = np.nan if priority is None else priority

    def _sort_unclear(self) -> None:
        """Two looks at what no rule explained: does it repeat, and is it everywhere?"""
        eps = self.episodes
        for idx, e in eps[eps["category"] == "unclear"].iterrows():
            if self._is_routine(e["equipment"], e["start"]):
                self._relabel(idx, "recurring", f"R10: {e['equipment']} was flagged at about this time of day on "
                              "three or more other days; a repeating routine, probably normal.")
        un = self.episodes[self.episodes["category"] == "unclear"]
        pad = pd.Timedelta("2h")
        for idx, e in un.iterrows():
            near = un[(un["start"] <= e["end"] + pad) & (un["end"] >= e["start"] - pad)]["equipment"].nunique()
            if near >= 5:
                self._relabel(idx, "shared", f"R11: {near} pieces of equipment changed at the same time and no rule "
                              "points to one of them; weather or schedule is the likely cause.")

    def _update_alarms(self) -> list[Alarm]:
        new, now, step = [], self.now, self.n - 1
        live = self.time(self.live_from)
        if len(self.episodes):
            self._sort_unclear()
        seen, looks = set(self._routine_starts), {}
        for _, e in self.episodes.iterrows():          # (no rows when nothing is flagged)
            if e["end"] < live:
                continue
            if e["category"] == "sensor_spike" and e["end"] > now - pd.Timedelta("45min"):
                continue                               # wait to see whether the reading comes back
            if (e["equipment"], e["start"]) not in seen:
                self._routine_starts.append((e["equipment"], e["start"]))
            hit = next((a for a in reversed(self.alarms.values()) if a.equipment == e["equipment"]
                        and e["start"] <= a.end + pd.Timedelta("2h")
                        and e["end"] >= a.start - pd.Timedelta("1h")), None)
            if hit is None:
                if pd.isna(e["priority"]) or e["end"] < now - pd.Timedelta(
                        hours=1 + self.review_hours):
                    continue
                hit = Alarm(f"A{len(self.alarms) + 1:02d}", e["equipment"], step, e["start"], e["end"],
                            e["category"], None, "", "", e["location"], e["sensor_id"])
                self.alarms[hit.aid] = hit
                new.append(hit)
            looks.setdefault(hit.aid, []).append(e)
        for aid, found in looks.items():
            a = self.alarms[aid]
            # Several episodes can belong to one alarm: the most serious one speaks.
            best = min(found, key=lambda e: (9 if pd.isna(e["priority"]) else e["priority"], -e["end"].value))
            whole = min(e["start"] for e in found) <= a.start + pd.Timedelta("1h")
            a.start = min(a.start, *(e["start"] for e in found))
            a.end = max(a.end, *(e["end"] for e in found))
            priority = None if pd.isna(best["priority"]) else int(best["priority"])
            if not self._may_revise(a, best["category"], priority, whole):
                continue
            if (best["category"], priority) != (a.category, a.priority) or not a.log:
                a.log.append((step, best["category"], priority))
            a.category, a.priority, a.rule = best["category"], priority, best["rule"]
            a.points, a.location, a.sensor_id = best["points"], best["location"], best["sensor_id"]
            a.episode_id, a.steps = best["episode_id"], best["steps"]
            a.what_to_check = triage.CATEGORIES[a.category][2]
        for a in self.alarms.values():
            if a.state == "active" and a.priority is not None and self._still_there(a):
                a.end = now
            fresh = a.end >= now - pd.Timedelta("2h")
            a.state = "explained" if a.priority is None else "active" if fresh else "cleared"
        return new

    @staticmethod
    def _may_revise(a: Alarm, category: str, priority: int | None, whole: bool) -> bool:
        """May a later look replace the alarm's verdict?

        A more serious verdict always may. A milder one may only when the alarm
        rested on a loose rule (drift, setpoint not met, unclear) and the later
        look covers the alarm from its start; what an equipment check or a
        frozen reading showed is not taken back because it went quiet.
        """
        if not a.log or a.priority is None:
            return True
        if priority is not None and priority <= a.priority:
            return True
        return a.category in ("sensor_drift", "performance", "unclear") and whole

    # ------------------------------------------------------------------- data
    def frame(self, days: float) -> pd.DataFrame:
        """The last ``days`` of readings with their scores, one row per reading,
        in the same layout as ``pipeline.run`` returns. No answers inside."""
        lo = max(0, self.n - int(days * STEPS_PER_DAY))
        idx, m, k = np.arange(lo, self.n), self.n - lo, len(self.points)
        ts = pd.date_range(self.time(lo), periods=m, freq=f"{STEP_MIN}min")
        info = [self.info[p] for p in self.points]

        def per_point(key):
            return pd.Categorical.from_codes(*_codes([x[key] for x in info], m)).astype(object)

        out = {"timestamp": np.tile(ts.to_numpy(), k), "building": per_point("building"),
               "floor": per_point("floor"), "zone": per_point("zone"), "extra_equipment": per_point("equipment"),
               "sensor_id": pd.Categorical.from_codes(*_codes(self.points, m)).astype(object),
               "extra_sensor_type": per_point("sensor_type"), "extra_point_class": per_point("point_class"),
               "unit": per_point("unit"), "value": self.V[lo:self.n].T.ravel(),
               "setpoint": self.SP[lo:self.n].T.ravel()}
        status, notes = self._labels(idx)
        out["status"], out["extra_operating_note"] = status.ravel(), notes.ravel()

        def wide(a, fill):
            w = np.full((m, k), fill, dtype=object if fill is None else np.asarray(fill).dtype)
            w[:, self._sc] = a[lo:self.n]
            return w.T.ravel()

        S, F, nan = self.S, self.F, np.nan
        clock = self._clock_features(idx)
        out.update({"source_row": idx.repeat(1).tolist() * k, "delta": wide(S["delta"], nan),
                    "rolling_mean": wide(S["r_mean"], nan), "rolling_std": wide(S["r_std"], nan)})
        out["setpoint_deviation"] = out["value"] - out["setpoint"]
        for c, name in enumerate(("hour_sin", "hour_cos", "is_weekend")):
            out[name] = np.tile(clock[:, c], k)
        out.update({"seasonal_expected": wide(S["expected"], nan), "seasonal_resid": wide(S["resid"], nan),
                    "seasonal_z": wide(S["sz"], nan), "baseline_mean": wide(S["z_mean"], nan),
                    "baseline_std": wide(S["z_std"], nan), "z_score": wide(S["z"], nan),
                    "if_score": wide(S["if_score"], nan), "flatline_flag": wide(F["constant"], False),
                    "seasonal_flag": wide(F["seasonal"], False), "baseline_flag": wide(F["zscore"], False),
                    "if_flag": wide(F["iforest"], False)})
        df = pd.DataFrame(out)
        df["z_input"] = df["seasonal_resid"].where(df["seasonal_resid"].notna(), df["value"])
        df["if_scored"] = df["if_score"].notna()
        return df

    def _labels(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """Occupancy and calendar note, points x steps."""
        k = len(self.points)
        note = np.array([self.note(i) for i in idx], dtype=object)
        occ = np.array([self.is_occupied(i) for i in idx])
        status = np.tile(np.where(occ, "occupied", "unoccupied"), (k, 1)).astype(object)
        notes = np.tile(note, (k, 1))
        for j, p in enumerate(self.points):            # the event concerns floor 3 and the roof
            ev, floor = note == "Saturday event on floor 3", self.info[p]["floor"]
            if floor == "3":
                status[j][ev] = "occupied"
            elif floor != "R":
                notes[j][ev] = ""
        return status, notes

    def flagged_now(self, steps: int = STEPS_PER_HOUR) -> dict[str, int]:
        """Sensor -> how many of its last ``steps`` readings were flagged."""
        lo = max(self.live_from, self.n - steps)
        hits = np.zeros(len(self.scored), dtype=int)
        for c in FLAGS:
            hits = np.maximum(hits, self.F[c][lo:self.n].sum(axis=0))
        return {p: int(h) for p, h in zip(self.scored, hits)}

    def export_readings(self) -> pd.DataFrame:
        """Every live reading in the app's upload format, without scores or answers."""
        d = self.frame(max(1, self.live_steps) / STEPS_PER_DAY)
        d = d.rename(columns={"extra_equipment": "equipment", "extra_sensor_type": "sensor_type",
                              "extra_point_class": "point_class", "extra_operating_note": "operating_note"})
        return d[["timestamp", "building", "floor", "zone", "equipment", "sensor_id", "sensor_type", "point_class",
                  "unit", "value", "setpoint", "status", "operating_note"]]

    # --------------------------------------------------------------- the exam
    def exam(self) -> dict:
        """Compare the alarms with what really happened.

        A problem is **found** when, after it began and at most six hours after
        it ended, the app raised an alarm (or a new verdict) on the same
        equipment that asks a person to look. It is **seen elsewhere** when only
        connected equipment got one, **missed** when the six hours passed
        without any, and **not seen yet** before that. An alarm that matches no
        problem is a false alarm.
        """
        sysm = sysmod.System(self.topology)
        grace, used, rows = 6 * STEPS_PER_HOUR, set(), []
        for p in self.problems:
            if p.start >= self.n or p.end < self.live_from:
                continue                               # planned, not happened yet
            near = sysm.connected(p.equipment)
            same, other = [], []
            for a in self.alarms.values():
                calls = [(step, cat, a) for step, cat, prio in a.log
                         if prio is not None and p.start <= step <= p.end + grace]
                if calls and a.equipment == p.equipment:
                    same += calls
                elif calls and a.equipment in near:
                    other += calls
            used.update(a.aid for _, _, a in same + other)
            expected = KINDS[p.kind].expected
            right = sorted((c for c in same if c[1] in expected), key=lambda c: c[0])
            first = min(same, key=lambda c: c[0]) if same else None
            result = ("found" if same else "seen elsewhere" if other
                      else "missed" if self.n > p.end + grace else "not seen yet")
            shown = right[0] if right else first or (min(other, key=lambda c: c[0]) if other else None)
            rows.append(dict(problem=p, result=result, alarm=shown[2] if shown else None,
                             said=triage.CATEGORIES[shown[1]][0] if shown else "",
                             hours=(first[0] - p.start) / STEPS_PER_HOUR if first else None,
                             right_kind=bool(right)))
        standing = [a for a in self.alarms.values() if a.priority is not None and a.aid not in used]
        return dict(rows=rows, happened=len(rows), found=sum(r["result"] == "found" for r in rows),
                    right_kind=sum(r["right_kind"] for r in rows), false_alarms=standing)


class RecordRun(LiveRun):
    """Detection on the saved record (``src/record.py``) instead of an invented clock.

    The four weeks before ``live_from`` are what it learns from; after that,
    every saved reading is judged once, in order, from earlier readings only.
    """

    def __init__(self, seed: int, table: pd.DataFrame, live_from: pd.Timestamp):
        self.seed, self.surprises = int(seed), False
        self.first = pd.Timestamp(live_from).normalize() - pd.Timedelta(days=HISTORY_DAYS)
        self._offset = self.first.dayofweek * STEPS_PER_DAY         # day 0 is the Monday of that week
        self._begin()
        self._set_points(list(point for point in table["sensor_id"].drop_duplicates()))
        self._fed: list[tuple] = []
        self.ST, self.NT = np.empty((0, len(self.points)), object), np.empty((0, len(self.points)), object)
        self.feed(table[table["timestamp"] >= self.first])
        steps = HISTORY_DAYS * STEPS_PER_DAY
        self._alloc(steps + 14 * STEPS_PER_DAY)
        while self.n < steps:
            self._next()
        self._learn_past()

    def feed(self, table: pd.DataFrame) -> int:
        """Hand over later readings. Returns how many moments are waiting."""
        at = self.time(self.n + len(self._fed))
        table = table[table["timestamp"] >= at]
        if len(table):
            wide = table.pivot(index="timestamp", columns="sensor_id", values=["value", "setpoint", "status",
                                                                               "operating_note"])
            if wide.index[0] != at or (len(wide) > 1 and (np.diff(wide.index.to_numpy())
                                                          != np.timedelta64(STEP_MIN, "m")).any()):
                raise ValueError("The saved record has a hole in it.")
            V, SP = (wide[c][self.points].to_numpy(dtype=float) for c in ("value", "setpoint"))
            self._fed += list(zip(V, SP))
            self.ST = np.vstack([self.ST, wide["status"][self.points].to_numpy(dtype=object)])
            self.NT = np.vstack([self.NT, wide["operating_note"][self.points].to_numpy(dtype=object)])
        return len(self._fed)

    def _next(self) -> None:
        if self.n >= len(self.V):
            self._grow()
        self.V[self.n], self.SP[self.n] = self._fed.pop(0)
        self.n += 1

    def _plan_day(self, day: int, first_day: bool = False) -> None:
        """Nothing is invented here: problems come with the record."""

    def catch_up(self, progress=None) -> list[Alarm]:
        """Judge all waiting readings. Over a long gap the flags are sorted into
        alarms every four hours instead of every hour, which is much faster."""
        new, total, done = [], len(self._fed), 0
        while self._fed:
            left = len(self._fed)
            self.review_hours = 4 if left > 6 * STEPS_PER_HOUR else 1
            step = min(left, STEPS_PER_HOUR - self.n % STEPS_PER_HOUR)
            new += self.advance(step)
            done += step
            if progress:
                progress(done / total)
        self.review_hours = 1
        if total and self.n % STEPS_PER_HOUR:
            new += self._review()
        return new

    def set_answers(self, problems: list, epoch: pd.Timestamp) -> None:
        """The answer list for ``exam``, in this run's own steps. Detection never reads it."""
        shift = int((self.first - epoch) / pd.Timedelta(minutes=STEP_MIN))
        self.problems = [replace(p, start=p.start - shift, end=p.end - shift) for p in problems]

    def note(self, i: int) -> str:
        return next((x for x in self.NT[i][::-1] if x), "")

    def is_occupied(self, i: int) -> bool:
        return bool((self.ST[i] == "occupied").any())

    def _labels(self, idx) -> tuple[np.ndarray, np.ndarray]:
        return self.ST[idx].T.copy(), self.NT[idx].T.copy()


def _codes(values: list, repeat: int) -> tuple[np.ndarray, list]:
    """Codes and categories for a column where each value is repeated in a block."""
    cats = list(dict.fromkeys(values))
    where = {v: i for i, v in enumerate(cats)}
    return np.repeat([where[v] for v in values], repeat), cats

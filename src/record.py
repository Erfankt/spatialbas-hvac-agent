"""The building's growing record: readings are added up to the present moment.

The saved year in ``data/synthetic_history/`` stops at the basepoint,
December 23, 2026 at 00:00. From there on this module continues it:

    record = Record()
    gap = record.fill()        # adds everything between the last saved reading and now

It looks at the last line of the newest file, creates what is missing, one
reading per point every 15 minutes, and adds it at the end. A new month gets a
new file, ``readings_YYYY-MM.csv``. These are plain CSV files. December 2026
comes from the repository as ``.csv.gz``; it is unpacked to ``.csv`` the first
time.

Two places write readings, and they never share a file. Once a day GitHub runs
``scripts/save_readings.py``, which adds to the files in the repository. The app
keeps its own working copy in ``data/live_record/`` (``Record(RUNTIME_DIR,
source=HISTORY_DIR)``) and takes over whatever the daily save has added.

Earlier lines are never changed. If the app was cut off while writing, the
unfinished last moment is removed and written again.

The readings follow from the building number and the date alone, so filling a
gap later gives what would have been recorded meanwhile. SYNTHETIC data.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import world as W
from .history import HISTORY_DIR, month_files, read
from .simulator import STEP_MIN

STEP = pd.Timedelta(minutes=STEP_MIN)
RUNTIME_DIR = HISTORY_DIR.parent / "live_record"   # the app's working copy, not in git
SITE_CLOCK = timezone(timedelta(hours=-6))       # US Central standard time, all year
HEADER = (",".join(W.COLUMNS) + "\n").encode()
_LINE = re.compile(rb"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),")


class RecordChanged(RuntimeError):
    """The newest file is no longer in the form the app writes."""


@dataclass
class Gap:
    """What one call of ``fill`` added."""

    first: pd.Timestamp | None = None      # first new reading
    last: pd.Timestamp | None = None       # last new reading
    steps: int = 0                         # new readings per point
    files: list = field(default_factory=list)
    problem: str = ""                      # why saving failed; the readings are kept in memory


def site_now() -> pd.Timestamp:
    """The present moment on the building's clock, wherever the app runs."""
    return pd.Timestamp(datetime.now(SITE_CLOCK).replace(tzinfo=None))


def _end_of(path: Path) -> tuple[pd.Timestamp | None, int]:
    """(last complete moment, length of the file up to there). A moment has one line per point."""
    k, size = len(W.POINTS), path.stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(len(HEADER) + 1).replace(b"\r\n", b"\n")
        start = max(0, size - 400 * (2 * k + 2))
        fh.seek(start)
        block = fh.read()
    changed = RecordChanged(f"{path.name} was changed by another program (Excel does this when it saves the file), "
                            "so nothing was added to it. Rename or delete that file; the app then makes it again.")
    if not head.startswith(HEADER):
        raise changed
    if start:
        cut = block.index(b"\n") + 1
        start, block = start + cut, block[cut:]
    else:
        start, block = block.index(b"\n") + 1, block[block.index(b"\n") + 1:]
    lines = block.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        lines.pop()                                    # cut off in the middle of a line
    if not lines:
        return None, start
    stamps = [_LINE.match(x) for x in lines]
    if not all(stamps):
        raise changed
    stamps = [m.group(1) for m in stamps]
    while stamps:
        n = next((i for i, s in enumerate(reversed(stamps)) if s != stamps[-1]), len(stamps))
        if n == k:
            return pd.Timestamp(stamps[-1].decode()), start + sum(map(len, lines))
        if n > k:
            raise changed
        del stamps[-n:], lines[-n:]
    return None, start


class Record:
    """The files in one folder, and the building that continues them."""

    def __init__(self, folder: Path = HISTORY_DIR, source: Path | None = None):
        self.folder, self.lock = Path(folder), threading.RLock()
        self.source = None if source is None else Path(source)
        self._take()
        state = json.loads((self.folder / "answers" / "state_at_basepoint.json").read_text(encoding="utf-8"))
        self.world = W.World.from_state(state)
        self.basepoint = W.date_of(self.world.day)
        self.seed = self.world.seed
        self._logs: dict[int, W.DayLog] = {}           # days that are not completely saved yet
        self._unsaved = pd.DataFrame(columns=W.COLUMNS)

    # ------------------------------------------------------------- the files
    def _take(self) -> None:
        """Copy from ``source`` what the working folder lacks. A longer month file holds later readings."""
        if self.source is None:
            return
        mine = month_files(self.folder)
        wanted = [self.source / "manifest.json", self.source / "answers" / "state_at_basepoint.json"]
        wanted = [p for p in wanted if not (self.folder / p.relative_to(self.source)).exists()]
        for month, path in month_files(self.source).items():
            have = mine.get(month)
            if have is None or (path.suffix == ".csv"
                                and (have.suffix == ".gz" or have.stat().st_size < path.stat().st_size)):
                wanted.append(path)
        for path in wanted:
            out = self.folder / path.relative_to(self.source)
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(out.name + ".part")
            part.write_bytes(path.read_bytes())
            os.replace(part, out)

    def _unpack(self, month: str) -> Path:
        """readings_YYYY-MM.csv.gz -> .csv, sorted by time so that new lines belong at the end."""
        packed, plain = self.folder / f"readings_{month}.csv.gz", self.folder / f"readings_{month}.csv"
        with gzip.open(packed, "rb") as fh:
            d = pd.read_csv(io.BytesIO(fh.read()), dtype=str, keep_default_na=False)
        d = d.sort_values("timestamp", kind="stable")
        part = plain.with_suffix(".part")
        part.write_bytes(d.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        os.replace(part, plain)
        return plain

    def last_saved(self) -> pd.Timestamp:
        """The last complete moment in the files. Repairs an unfinished ending."""
        for month, path in sorted(month_files(self.folder).items(), reverse=True):
            if path.suffix == ".gz":
                path = self._unpack(month)
            last, length = _end_of(path)
            if length < path.stat().st_size:
                with open(path, "r+b") as fh:
                    fh.truncate(length)
            if last is not None:
                return last
        raise RecordChanged("The saved year is missing from data/synthetic_history. Download the app again.")

    def _append(self, table: pd.DataFrame) -> list[str]:
        names = []
        for month, part in table.groupby(table["timestamp"].dt.strftime("%Y-%m")):
            path = self.folder / f"readings_{month}.csv"
            # Spell the format out: a write at midnight alone would otherwise drop the "00:00:00".
            data = part.to_csv(index=False, header=False, lineterminator="\n",
                               date_format="%Y-%m-%d %H:%M:%S").encode("utf-8")
            new = not path.exists()
            with open(path, "ab") as fh:
                fh.write((HEADER if new else b"") + data)
                fh.flush()
                os.fsync(fh.fileno())
            names.append(path.name)
        return names

    # -------------------------------------------------------------- the time
    def _between(self, after: pd.Timestamp, upto: pd.Timestamp) -> pd.DataFrame:
        """Readings later than ``after`` and not later than ``upto``, sorted by time."""
        first, last = W.day_number(after + STEP), W.day_number(upto)
        if first < self.world.day and first not in self._logs:      # an earlier day is needed again
            fresh = Record(self.folder)
            self.world, self._logs = fresh.world, {}
        while self.world.day <= last:
            day, log = self.world.day, self.world.run_day()
            if day >= first:
                self._logs[day] = log
        self._logs = {d: g for d, g in self._logs.items() if d >= first}
        d = W.readings([self._logs[i] for i in range(first, last + 1)])
        d = d[(d["timestamp"] > after) & (d["timestamp"] <= upto)]
        return d.sort_values("timestamp", kind="stable", ignore_index=True)

    def fill(self, now: pd.Timestamp | None = None) -> Gap:
        """Add everything between the last saved reading and ``now``."""
        with self.lock:
            now = pd.Timestamp(site_now() if now is None else now).floor(STEP)
            try:
                self._take()
                last = self.last_saved()
            except (RecordChanged, OSError) as exc:
                last, trouble = self.basepoint - STEP, self._explain(exc)
            else:
                trouble = ""
            if now <= last:
                self._unsaved = self._unsaved.iloc[0:0]
                return Gap(problem=trouble)
            new = self._between(last, now)
            gap = Gap(new["timestamp"].iloc[0], new["timestamp"].iloc[-1], len(new) // len(W.POINTS), [], trouble)
            if not trouble:
                try:
                    gap.files = self._append(new)
                except OSError as exc:
                    gap.problem = self._explain(exc)
            self._unsaved = new if gap.problem else new.iloc[0:0]
            self._save_answers(now)
            return gap

    @staticmethod
    def _explain(exc: Exception) -> str:
        if isinstance(exc, RecordChanged):
            return str(exc)
        if isinstance(exc, PermissionError):
            return ("The file could not be written. If it is open in Excel, close it there; the app tries again by "
                    "itself and nothing is lost.")
        return f"The file could not be written ({type(exc).__name__}). The app tries again by itself."

    def table(self, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        """Readings from ``first`` to ``last``, from the files and from what could not be saved yet."""
        with self.lock:
            if len(self._unsaved):
                edge = self._unsaved["timestamp"].iloc[0]
                # From the basepoint on nothing could be saved: do not trust the plain file at all.
                old = [read(first, edge - STEP, self.folder,
                            packed=edge <= self.basepoint and any(self.folder.glob("readings_2026-12.csv.gz")))] if first < edge else []
                d = pd.concat([*(x[x["timestamp"] < edge] for x in old), self._unsaved], ignore_index=True)
            else:
                d = read(first, last, self.folder)
            return d[(d["timestamp"] >= first) & (d["timestamp"] <= last)]

    # ------------------------------------------------------------ the answers
    def problems(self) -> list:
        """What really went wrong since the basepoint, and what is planned for today. For grading only."""
        return list(self.world.problems)

    def _save_answers(self, now: pd.Timestamp) -> None:
        d = W.answers(self.world)
        d = d[(d["start"] <= now) & (d["start"] >= self.basepoint)]
        try:
            (self.folder / "answers" / "problems_after_basepoint.csv").write_bytes(
                d.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        except OSError:
            pass                                       # written again with the next reading

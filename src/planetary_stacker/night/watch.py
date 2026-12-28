"""N7: the imager's folder watched: what is new is processed as soon as it is finished, slowly while the next one is recorded.

    watch("D:/captures", Options(), on_text=print)      # until job.stop() or Ctrl + C

The folder is simply looked at every few seconds. That also works on network drives, and needs no other library."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ..jobs import Job, Stopped
from .items import Item, Mosaic, Night, plural
from .plan import Options, Piece, Plan, Row, make_plan
from .quick import is_part
from .scan import SKIP, scan_folder
from .speed import Speeds

EVERY_S = 4.0  # between two looks
SETTLED_S = 10.0  # a file without a .txt is taken when nobody has changed it for so long
FRESH_S = 15.0  # a file that was written to so recently is being recorded
WAITING = "Waiting for the next recording"  # what the job says while nothing is to be done (no share of it is done then)
QUIET_S = 600.0  # so long after the last recording of an object its animation is made (or 2.5 steps of the sequence)


# --- is the imager recording? -------------------------------------------------------------------------------------------------


class Recorder:
    """`recorder()` is True while a recording grows in the folder, or in the folder the imager on this computer records to.
    Looks at the disk now and then only: more rarely when that takes long."""

    def __init__(self, folder: Path, every: float = 3.0, also_imager: bool = True) -> None:
        self.folders = [Path(folder)]
        own = imager_folder() if also_imager else None
        if own is not None and not _inside(own, self.folders[0]):
            self.folders.append(own)
        self.every = every
        self._next = 0.0
        self._sizes: dict[Path, int] = {}
        self._was = False

    def __call__(self) -> bool:
        t = time.monotonic()
        if t >= self._next:
            self._was = self._look()
            self._next = time.monotonic() + max(self.every, 50 * (time.monotonic() - t))
        return self._was

    def _look(self) -> bool:
        sizes, grows = {}, False
        for path in (p for f in self.folders for p in _being_written(f)):
            try:
                st = os.stat(path)
            except OSError:
                continue
            sizes[path] = st.st_size
            before = self._sizes.get(path)
            grows |= time.time() - st.st_mtime < FRESH_S if before is None else st.st_size > before
        self._sizes = sizes
        return grows


def _being_written(folder: Path) -> Iterator[Path]:
    """The imager's .recording-….ser.part, and the .ser of other programs that changed a moment ago."""
    for at, folders, files in os.walk(folder):
        folders[:] = [f for f in folders if f not in SKIP]
        for f in files:
            low = f.lower()
            if is_part(low):
                yield Path(at) / f
            elif low.endswith((".ser", ".avi")):
                p = Path(at) / f
                try:
                    if time.time() - os.stat(p).st_mtime < FRESH_S and not p.with_suffix(".txt").exists():
                        yield p
                except OSError:
                    continue


def imager_folder() -> Path | None:
    """Where Planetary Imager on this computer puts its recordings, by its settings."""
    from planetary_imager.config import SETTINGS_FILE, resolve_out_dir
    try:
        folder = resolve_out_dir(str(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")).get("out_dir", "")))
        return folder if folder.is_dir() else None
    except (OSError, ValueError, AttributeError):
        return None


def _inside(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


# --- which recordings are finished --------------------------------------------------------------------------------------------


class Watcher:
    """Looks at a folder again and again. `look()` gives the night, and says which recordings may be used and which groups are
    complete."""

    def __init__(self, folder: str | Path, options: Options | None = None, store=None, speeds: Speeds | None = None,
                 clock: Callable[[], float] = time.time, site: tuple[float, float] | None = None) -> None:
        self.folder, self.options, self.store, self.speeds = Path(folder), options or Options(), store, speeds
        self.clock, self.site = clock, site
        self.night: Night | None = None
        self.arrived: dict[Path, float] = {}  # when a recording was there for the first time
        self._stamps: dict[Path, tuple[tuple, float]] = {}  # what it looked like, and since when
        # works that failed, with the stamps of their recordings: not tried again until those change
        self.gave_up: dict[tuple, tuple] = {}

    def look(self, job: Job | None = None) -> tuple[Plan, list[Item]]:
        """(the plan with `piece.waits` filled in, the recordings that are new since the last look)."""
        first = self.night is None
        self.night = night = scan_folder(self.folder, job, self.night, site=self.site, results=self.options.results or None)
        now, new = self.clock(), []
        for i in night.recordings:
            if self._stamps.get(i.path, ((), 0.0))[0] != i.stamp or not i.stamp:
                self._stamps[i.path] = i.stamp, now
            if i.path not in self.arrived and self.settled(i, first):
                self.arrived[i.path] = min(now, i.end or now) if first else now
                new.append(i)
        plan = make_plan(night, self.options, self.store, self.speeds)
        for r in plan.rows:
            why = self._incomplete(r, plan.night)
            for p in r.pieces:
                if any(i.path not in self.arrived for i in p.sources):
                    p.waits = "It is still being written"
                elif (p.needs or p.cut) and p.what != "pieces" and why:  # (those need nothing but their one recording)
                    p.waits = why
                elif self.gave_up.get(_name(p)) == _stamps(p):
                    p.on = False
        return plan, new

    def settled(self, i: Item, first: bool) -> bool:
        """The recording is finished: the imager has written its .txt, or nobody has touched the file for a while."""
        if not i.stamp:
            return False
        if i.path.with_suffix(".txt").exists() and not is_part(i.path):
            return True
        if first or is_part(i.path):  # (scan_folder has waited two minutes for a broken-off recording)
            return self.clock() - i.stamp[0][2] / 1e9 > SETTLED_S
        return self.clock() - self._stamps[i.path][1] >= SETTLED_S

    def _incomplete(self, r: Row, night: Night) -> str:
        """Why more recordings may still belong to this object, "" when they do not."""
        if night.now:
            return "Something is being recorded"
        last = max((self.arrived.get(i.path, 0.0) for i in r.items), default=0.0)
        if r.mosaic is not None:
            return "" if _whole(r.mosaic) or self.clock() - last > QUIET_S else "The mosaic is not complete yet"
        mine = {id(i) for i in r.items}
        wait = QUIET_S
        for s in night.sequences:
            if id(s.items[-1]) in mine:
                if s.planned and (s.items[-1].meta.get_value("sequence_index")
                                  or 0) >= s.planned and s.items[-1] is r.items[-1]:
                    return ""
                wait = max(wait, 2.5 * (s.interval_s or 0.0))
        return "" if self.clock() - last > wait else "More recordings of it may come"

    def failed(self, pieces: list[Piece]) -> None:
        for p in pieces:
            self.gave_up[_name(p)] = _stamps(p)


def _whole(m: Mosaic) -> bool:
    return m.file is not None and not m.missing and not any(t.status == "missing" for t in m.tiles)


def _name(p: Piece) -> tuple:
    return (p.what, *(i.name for i in p.sources))


def _stamps(p: Piece) -> tuple:
    return tuple(i.stamp for i in p.sources)


# --- the watching -------------------------------------------------------------------------------------------------------------


def watch(folder: str | Path, options: Options | None = None, on_text: Callable[[str], None] | None = print,
          job: Job | None = None,
          store=None, on_event=None, every: float = EVERY_S, watcher: Watcher | None = None,
          on_plan: Callable[[Plan, list[Item]], None] | None = None) -> int:
    """Processes what is there and then what comes, until `job.stop()` (then it returns 0) or Ctrl + C. on_text gets the lines
    worth telling, on_event the batch's events. While nothing is to be done `job` shows that it waits (`WAITING`).

    on_plan(plan, new recordings) is called at the first look, when recordings have come, and before work begins: the plan
    (with its night, `plan.night`) is the one whose pieces the events then tell about. For a window that shows the night."""
    from .batch import run_plan
    job, w = job or Job(), watcher or Watcher(folder, options, store)
    say = on_text or (lambda _: None)
    first, lost, told = True, False, None
    try:
        while True:
            t0 = time.monotonic()
            try:
                plan, new = w.look()
            except OSError as e:
                if not lost:
                    say(f"{w.folder} cannot be read ({e.strerror or e}). Waiting until it is there again")
                lost = True
                _wait(job, 5 * every)
                continue
            lost = False
            if first:
                say(f"Watching {w.folder}: {plural(len(w.night.recordings), 'recording')} there now")
                first = False
            elif new:
                say("New: " + ", ".join(i.path.name for i in new))
            work = any(not p.waits and not p.ended for p in plan.pieces)
            if on_plan is not None and (told is None or new or work):
                on_plan(plan, new)
                told = plan
            if work:
                def tell(e) -> None:
                    if on_event is not None:
                        on_event(e)
                    if e.kind in ("done", "failed", "left out", "note"):
                        say(str(e))
                report = run_plan(plan, job, tell, store, w.speeds)
                w.failed(report.failed + report.left_out)
                if report.stopped:
                    return 0
                if report.halted:
                    say(report.halted)
                if report.halted and not report.away:  # (when the disk is gone the next look waits for it)
                    return 1
            _wait(job, max(every, 0.0 if any(p.state == "done" for p in plan.pieces) else 20 * (time.monotonic() - t0)))
    except Stopped:
        return 0


def _wait(job: Job, seconds: float) -> None:
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        job.step(0.0, WAITING)
        time.sleep(min(0.2, left))

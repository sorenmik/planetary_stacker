"""Long work beside the window, so that it never freezes: `Work.start` for what takes a while (one thing after the other),
`Work.preview` for what a slider wants to see at once (only the newest counts: older ones that wait are dropped, one that runs
is stopped).

Both have a thread of their own, so a slider stays live while a recording is stacked. `Work.beside` is for the live picture,
which goes on for hours and must not keep the others waiting. The results come back on the window's thread."""
from __future__ import annotations

import dis
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ..io import save
from ..io.recording import RecordingError
from ..jobs import Job, Stopped

log = logging.getLogger(__name__)

POLL_MS = 100  # how often the window looks how far the work is
AHEAD = 4  # threads for what is made ready beside everything else


class PlainError(Exception):
    """What went wrong, in words for the user (what happened and what to do)."""


def plain(e: BaseException, title: str = "") -> str:
    """An error as a message for the user. `title`: what was being done ("Stacking 0621")."""
    head = f"{title}: " if title else ""
    if isinstance(e, MemoryError):
        return head + "there is not enough memory. Close other programs, or enlarge less, and try again."
    if isinstance(e, PermissionError):
        return head + f"no permission to read or write {e.filename or 'a file'}. Is it open in another program?"
    if isinstance(e, FileNotFoundError):
        return head + f"{e.filename or 'a file'} is not there. Was the disk taken out, or the file moved?"
    if save.is_full(e):
        text = save.full_text()
        return head + (text[0].lower() + text[1:] if head else text) + " (Save tab)."
    if isinstance(e, OSError):
        return head + (e.strerror or str(e))
    if isinstance(e, (PlainError, RecordingError)) or is_plain(e) or isinstance(e, ValueError) and raised_by_us(e):
        return head + str(e)
    return (head + f"an error inside the program ({type(e).__name__}: {e}). “Report a problem”, at the bottom right, has "
                   "the details.")


def is_plain(e: BaseException) -> bool:
    """The other parts' own errors are written for the user: every class made in this program whose name ends in Error."""
    return type(e).__module__.startswith("planetary_stacker") and type(e).__name__.endswith("Error")


def raised_by_us(e: BaseException) -> bool:
    """A `raise` in this program's own code, not an error of Python or of a library in it: its words are for the user."""
    t = e.__traceback__
    while t is not None and t.tb_next is not None:
        t = t.tb_next
    if t is None or not str(t.tb_frame.f_globals.get("__name__", "")).startswith("planetary_stacker"):
        return False
    return t.tb_frame.f_code.co_code[t.tb_lasti] == dis.opmap["RAISE_VARARGS"]


@dataclass(eq=False)
class Task:
    title: str  # what the line under the picture says: "Stacking 06:21"
    run: Callable[[Job], Any]
    done: Callable[[Any], None] | None = None  # on the window's thread, with the result
    failed: Callable[[str], None] | None = None  # the same, with the message
    ended: Callable[[], None] | None = None  # the same, always last (also when stopped)
    key: str = ""  # previews: which one this replaces. Long work: something to find it by
    quiet: bool = False  # not worth a line under the picture
    right: str = ""  # at the right end of the line
    beside: bool = False  # goes on beside everything else: nobody waits for it
    job: Job = field(default_factory=Job)
    at: float = 0.0  # 0..1, written by the thread
    text: str = ""
    began: float = 0.0
    state: str = "waiting"  # "waiting" | "running" | "done" | "failed" | "stopped"
    way: list[tuple[float, float]] = field(default_factory=list)  # (when, how far) from time to time

    def reached(self, at: float, text: str) -> None:
        self.at, self.text = at, text
        if not self.way or at - self.way[-1][1] >= 0.002:
            self.way.append((time.monotonic(), at))

    def time_left(self) -> float | None:
        """Seconds, from the pace of the last third of the time: the steps of a work are not all as quick as the first one.
        None while that says nothing yet."""
        now = time.monotonic()
        gone = now - self.began
        if self.state != "running" or self.at < 0.02 or gone < 4:
            return None
        t0, at0 = next((w for w in reversed(self.way[:]) if now - w[0] >= max(8.0, gone / 3) and w[1] < self.at),
                       (self.began, 0.0))
        return (now - t0) * (1 - self.at) / (self.at - at0)


class _Lane:
    """One thread and what waits for it."""

    def __init__(self, owner: Work, name: str) -> None:
        self.owner, self.name = owner, name
        self.waiting: deque[Task] = deque()
        self.now: Task | None = None
        self.lock = threading.Condition()
        self.closed = False
        self.thread: threading.Thread | None = None

    def put(self, t: Task, instead: bool = False, patience_s: float = 0.0) -> None:
        """instead: of the ones with the same key. One that runs already is stopped, unless it began less than patience_s
        ago."""
        with self.lock:
            if self.closed:
                return
            if instead:
                for old in [w for w in self.waiting if w.key == t.key]:
                    self.waiting.remove(old)
                    old.state = "stopped"
                    self.owner.hand_over(old, "stopped", None)
                if self.now is not None and self.now.key == t.key and time.monotonic() - self.now.began >= patience_s:
                    self.now.job.stop()
            self.waiting.append(t)
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
                self.thread.start()
            self.lock.notify()

    def _loop(self) -> None:
        while True:
            with self.lock:
                while not self.waiting and not self.closed:
                    self.lock.wait()
                if self.closed:
                    return
                t = self.now = self.waiting.popleft()
                t.state, t.began = "running", time.monotonic()
            self.owner.hand_over(t, "started", None)
            out: tuple[str, Any]
            try:
                t.job.step(0.0)
                out = "done", t.run(t.job)
            except Stopped:
                out = "stopped", None
            except Exception as e:  # noqa: BLE001  (whatever it is, the window goes on and says so)
                log.log(logging.INFO if is_plain(e) or isinstance(e, (PlainError, OSError)) else logging.ERROR,
                        "%s failed", t.title, exc_info=e)
                out = "failed", plain(e, t.title)
            with self.lock:
                self.now = None
                t.state = out[0]
                if out[0] == "done":
                    t.at = 1.0
            self.owner.hand_over(t, *out)
            del t, out  # (a stack is large: do not hold it while waiting for the next)

    def stop(self, which: Callable[[Task], bool]) -> None:
        with self.lock:
            for t in [w for w in self.waiting if which(w)]:
                self.waiting.remove(t)
                t.state = "stopped"
                self.owner.hand_over(t, "stopped", None)
            if self.now is not None and which(self.now):
                self.now.job.stop()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.waiting.clear()
            if self.now is not None:
                self.now.job.stop()
            self.lock.notify_all()

    def tasks(self) -> list[Task]:
        with self.lock:
            return ([self.now] if self.now is not None else []) + list(self.waiting)


class Work(QObject):
    """All background work of one window."""

    changed = Signal()  # something began, ended or came further: look at `now()`
    finished = Signal(object)  # a Task (its state says how it ended)
    _hand = Signal(object, str, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._long, self._quick, self._beside = (_Lane(self, name) for name in ("work", "preview", "live"))
        self._ahead = [_Lane(self, "ahead") for _ in range(AHEAD)]
        self._hand.connect(self._take, Qt.ConnectionType.QueuedConnection)  # (never in the middle of a click)
        self._closed = False
        self._open = 0  # begun or waiting, and their results not taken yet
        self._poll = QTimer(self)
        self._poll.setInterval(POLL_MS)
        self._poll.timeout.connect(self.changed)

    # -- from the window ----------------------------------------------------------------
    def start(self, title: str, run: Callable[[Job], Any], done=None, failed=None, ended=None, key: str = "",
              quiet: bool = False,
              right: str = "") -> Task:
        """Long work: after what waits already."""
        t = self._task(title, run, done, failed, ended, key, quiet, right)
        self._long.put(t)
        return t

    def preview(self, key: str, run: Callable[[Job], Any], done=None, failed=None, title: str = "",
                patience_s: float = 0.0) -> Task:
        """Quick work: instead of an older one with the same key. patience_s: one that has run for less than this may finish
        first, so that the picture follows a slider while it is dragged."""
        t = self._task(title, run, done, failed, None, key, True, "")
        self._quick.put(t, instead=True, patience_s=patience_s)
        return t

    def ahead(self, key: str, run: Callable[[Job], Any], done=None, failed=None, ended=None) -> bool:
        """Something that will be wanted soon, made ready beside everything else, several at a time. False: there is no room now.
        One that runs is not stopped when something else is wanted."""
        lane = next((x for x in self._ahead if not x.tasks()), None)
        if lane is None:
            return False
        lane.put(self._task("", run, done, failed, ended, key, True, ""))
        return True

    def stop_ahead(self, which: Callable[[str], bool] = lambda _key: True) -> None:
        for lane in self._ahead:
            lane.stop(lambda t: which(t.key))

    def beside(self, title: str, run: Callable[[Job], Any], done=None, failed=None, ended=None) -> Task:
        """What goes on for hours beside everything else, until `stop_beside`: the live picture. One at a time."""
        t = Task(title, run, done, failed, ended, quiet=True, beside=True)
        t.job = Job(t.reached)
        self._beside.put(t)
        return t

    def stop_beside(self) -> None:
        self._beside.stop(lambda _t: True)

    def drop(self, key: str) -> None:
        """This preview is not wanted any more."""
        self._quick.stop(lambda t: t.key == key)

    def _task(self, title, run, done, failed, ended, key, quiet, right) -> Task:
        t = Task(title, run, done, failed, ended, key, quiet, right)
        t.job = Job(t.reached)
        self._open += 1
        return t

    def now(self) -> Task | None:
        """The long work that runs (or waits first), None: nothing to tell."""
        return next((t for t in self._long.tasks() if not t.quiet), None)

    def waiting(self) -> int:
        """How many pieces of long work wait behind the one that runs."""
        return max(0, sum(not t.quiet for t in self._long.tasks()) - 1)

    def long_tasks(self) -> list[Task]:
        return self._long.tasks()

    def busy(self, key: str = "") -> bool:
        return any(not key or t.key == key for t in self._long.tasks())

    def stop(self, key: str = "", quiet_too: bool = True) -> None:
        """Stop the long work (all of it, or what has this key). Previews go on."""
        self._long.stop(lambda t: (not key or t.key == key) and (quiet_too or not t.quiet))

    def close(self, wait_s: float = 10.0) -> None:
        """The window closes: stop everything, and wait for the threads to end."""
        self._closed = True
        self._poll.stop()
        lanes = self._long, self._quick, self._beside, *self._ahead
        for lane in lanes:
            lane.close()
        end = time.monotonic() + wait_s
        for lane in lanes:
            if lane.thread is not None:
                lane.thread.join(max(0.1, end - time.monotonic()))

    def idle(self) -> bool:
        """Nothing runs or waits, and the window has got every result. (The live picture does not count.)"""
        return self._open == 0

    # -- from the threads ---------------------------------------------------------------
    def hand_over(self, t: Task, what: str, value: Any) -> None:
        if self._closed:
            return
        try:
            self._hand.emit(t, what, value)
        except RuntimeError:  # (Qt has deleted it: the program is ending)
            pass

    def _take(self, t: Task, what: str, value: Any) -> None:
        if self._closed:
            return
        if what == "started":
            if t.beside:
                return
            if not self._poll.isActive():
                self._poll.start()
            self.changed.emit()
            return
        self._open -= not t.beside
        try:
            if what == "done" and t.done is not None:
                t.done(value)
            elif what == "failed" and t.failed is not None:
                t.failed(value)
        finally:
            if t.ended is not None:
                t.ended()
            t.run = None  # (what it holds, a stack perhaps, may go)
            if not self._long.tasks():
                self._poll.stop()
            self.finished.emit(t)
            self.changed.emit()

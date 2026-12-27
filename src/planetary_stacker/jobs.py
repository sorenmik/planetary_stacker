"""Work that takes a while: how far it is, and stopping it. No Qt: the window and the command line both listen to it."""
from __future__ import annotations

import threading
from collections.abc import Callable


class Stopped(Exception):
    """The user stopped the work. Not an error: whoever catches it cleans up and says nothing."""


class Job:
    """Given to every long function. The function calls `step` often (a few times a second); that is also where it is stopped.

    A long function divides itself with `part`: `job.part(0.2, 0.7)` is a Job whose 0..1 is 20..70 % of this one."""

    def __init__(self, on_progress: Callable[[float, str], None] | None = None) -> None:
        self._on = on_progress
        self._stop = threading.Event()
        self._lo, self._hi = 0.0, 1.0
        self.text = ""

    def step(self, done: float, text: str | None = None) -> None:
        """done: 0..1 of this job (or part). text: what it is doing, for the user ("Aligning"); None: as before."""
        if self._stop.is_set():
            raise Stopped
        if text is not None:
            self.text = text
        if self._on is not None:
            self._on(self._lo + (self._hi - self._lo) * min(1.0, max(0.0, done)), self.text)

    def part(self, lo: float, hi: float) -> Job:
        p = Job(self._on)
        p._stop, p.text = self._stop, self.text
        p._lo, p._hi = self._lo + (self._hi - self._lo) * lo, self._lo + (self._hi - self._lo) * hi
        return p

    def stop(self) -> None:
        """From any thread."""
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

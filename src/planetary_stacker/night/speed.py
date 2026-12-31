"""How fast this computer is: measured on the work it did, remembered for the next estimate.

Each kind of work takes some seconds whatever its size, and some for each unit (plan.units_of). Both are found from the last
pieces of work of that kind: one number for each unit, learnt on short recordings, would say hours for a long one. Stacking on
the graphics card is remembered apart from stacking on the processor."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

from ..files import put

log = logging.getLogger(__name__)

CARD = ", graphics card"  # behind the name of the work
THREADS = 16  # FIRST was measured with so many on the processor
# (seconds that always pass, seconds for each unit) until something was measured. The units: see plan.units_of
FIRST = {"picture": (2.0, 0.065), "colour": (3.0, 2.0), "derotated": (3.0, 1.0), "animation": (3.0, 4.0), "mosaic": (5.0, 2.2),
         "film": (10.0, 0.04), "pieces": (1.0, 1.2),  # ("film": an animation of one long recording, whose pieces are stacked)
         "again": (2.0, 1.0),  # a stack that is kept, sharpened again; the units: state.again_units
         "picture" + CARD: (20.0, 0.01), "film" + CARD: (25.0, 0.012)}
AGAIN = "again"
AS = {"film": "picture", "film" + CARD: "picture" + CARD}  # until it was measured itself: as this one was faster or slower
KEEP = 30  # pieces of work of each kind
OLDER = 0.85  # each counts so much of the next newer one: the computer can be busier, or have become another one
HOLD = 0.1  # a line ten times as steep has to be so much better: all that was measured may have had one size
IN_USE = 0.45  # of a recording's pixels, about: the frames that are good enough for one of the shares that are tried


def speed_file() -> Path:
    from ..report import user_dir
    return user_dir() / "data" / "speed.json"


class Speeds:
    """Seconds for each kind of work. `file` None: in the user's folder. A file that cannot be read or written is no reason to
    stop."""

    def __init__(self, file: Path | None = None) -> None:
        self.file = file or speed_file()
        self.done: dict[str, list[tuple[float, float]]] = {}  # (units, seconds), the oldest first
        self.card_works = True  # as far as is known
        try:
            d = json.loads(self.file.read_text(encoding="utf-8"))
            self.card_works = d.get("card_works") is not False
            for k in FIRST:
                if isinstance(d.get(k), list):  # (the first version kept one number: nobody knows for which size and with what)
                    some = [(float(u), float(s)) for u, s in d[k][-KEEP:]]
                    self.done[k] = [(u, s) for u, s in some if 0 < u < 1e9 and 0 < s < 1e7]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log.info("the measured speeds cannot be read: %s", e)

    def name(self, what: str, units: float, passes: int = 1) -> str:
        """With the graphics card, or without: as the settings say, and only where the card is worth starting. passes: in so many
        pieces is it stacked."""
        from ..core import gpu
        if what + CARD not in FIRST or not self.card_works or gpu.asked_for() == "off" or not gpu.installed():
            return what
        return what + CARD if IN_USE * units / max(passes, 1) * 1e6 >= gpu.WORTH else what

    def knows(self, name: str) -> bool:
        return bool(self.done.get(name) or self.done.get(AS.get(name, "")))

    def seconds(self, name: str, units: float) -> float:
        fixed, each = self._line(name)
        return fixed + units * each

    def _line(self, name: str) -> tuple[float, float]:
        """(seconds that always pass, seconds for each unit)."""
        fixed, each = _first(name)
        some = self.done.get(name)
        if not some:
            if self.done.get(AS.get(name, "")):
                (f, e), (f0, e0) = self._line(AS[name]), _first(AS[name])
                return fixed * f / f0, each * e / e0
            return fixed, each
        units, took = np.array(some, float).T
        weight = OLDER ** np.arange(len(some))[::-1]
        weight /= weight.sum()
        # a straight line whose errors are counted as factors, and none for more than it is: a recording for which the
        # computer was asleep says little
        found = []
        for apart in np.linspace(-2.5, 2.5, 51):  # (powers of ten, from the one of FIRST)
            size = fixed / each * 10.0 ** apart + units
            factor = _middle(took / size, weight)
            off = float((weight * np.abs(np.log(took / (factor * size)))).sum()) + HOLD * abs(apart)
            found.append((off, factor * (size[0] - units[0]), factor))
        _, always, each = min(found)
        return float(always), float(each)

    def learn(self, name: str, units: float, seconds: float) -> None:
        if units <= 0 or seconds <= 0 or not math.isfinite(units + seconds):
            return
        self.done[name] = [*self.done.get(name, []), (round(units, 3), round(seconds, 2) or 0.01)][-KEEP:]
        self._write()

    def card(self, works: bool) -> None:
        """What became of the graphics card when it was asked for."""
        if works != self.card_works:
            self.card_works = works
            self._write()

    def _write(self) -> None:
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            part = self.file.with_suffix(".part")
            part.write_text(json.dumps({**self.done, "card_works": self.card_works}), encoding="utf-8")
            put(part, self.file)
        except OSError as e:
            log.info("the measured speeds cannot be kept: %s", e)


def _first(name: str) -> tuple[float, float]:
    from ..core.frames import threads
    fixed, each = FIRST[name]
    return fixed, each if name.endswith(CARD) else each * min(THREADS / max(1, threads()), 8.0)


def _middle(v: np.ndarray, weight: np.ndarray) -> float:
    """The weighted median."""
    order = np.argsort(v)
    return float(v[order][np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())])

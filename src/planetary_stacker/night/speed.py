"""How fast this computer is: measured on the work it did, remembered for the next estimate."""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# (seconds that always pass, seconds for each unit) until something was measured. The units: see plan.units_of
FIRST = {"picture": (5.0, 0.1), "colour": (3.0, 4.0), "derotated": (3.0, 4.0), "animation": (3.0, 3.0), "mosaic": (5.0, 3.0),
         "film": (10.0, 0.13), "pieces": (1.0, 1.0)}  # ("film": an animation of one long recording, whose pieces are stacked for it)
AS = {"film": ("picture", 1.3)}  # until it was measured itself: so many times what the other needs for each unit
TRUST = 0.3  # how much the newest measurement counts against the older ones


def speed_file() -> Path:
    from ..report import user_dir
    return user_dir() / "data" / "speed.json"


class Speeds:
    """Seconds for each kind of work. `file` None: in the user's folder. A file that cannot be read or written is no reason to
    stop."""

    def __init__(self, file: Path | None = None) -> None:
        self.file = file or speed_file()
        self.per_unit: dict[str, float] = {}
        try:
            d = json.loads(self.file.read_text(encoding="utf-8"))
            self.per_unit = {k: float(v) for k, v in d.items() if k in FIRST and 0 < float(v) < 1e6}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log.info("the measured speeds cannot be read: %s", e)

    @property
    def measured(self) -> bool:
        return "picture" in self.per_unit

    def seconds(self, what: str, units: float) -> float:
        fixed, each = FIRST[what]
        if what in AS and AS[what][0] in self.per_unit:
            each = AS[what][1] * self.per_unit[AS[what][0]]
        return fixed + units * self.per_unit.get(what, each)

    def learn(self, what: str, units: float, seconds: float) -> None:
        if units <= 0:
            return
        now = max(1e-6, (seconds - min(FIRST[what][0], 0.5 * seconds)) / units)
        old = self.per_unit.get(what)
        self.per_unit[what] = now if old is None else old + TRUST * (now - old)
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            part = self.file.with_suffix(".part")
            part.write_text(json.dumps(self.per_unit), encoding="utf-8")
            part.replace(self.file)
        except OSError as e:
            log.info("the measured speeds cannot be kept: %s", e)

"""Some frames in a row of a recording, as a recording of their own: for films from one long recording (animate/pieces.py), and
for planets that turn too far while they are recorded (long.py)."""
from __future__ import annotations

import numpy as np

from .recording import Recording


class Part(Recording):
    """Some frames of a recording, as if they were a recording of their own. Frames are read from the same open file."""

    def __init__(self, whole: Recording, start: int, stop: int) -> None:
        self.whole, self.start = whole, max(0, start)
        stop = min(stop, whole.n)
        self.n = max(0, stop - self.start)
        self.path, self.width, self.height = whole.path, whole.width, whole.height
        self.bayer, self.colour, self.full = whole.bayer, whole.colour, whole.full
        at = slice(self.start, stop)
        self.times = whole.times[at] if whole.times is not None else None
        self.log = {k: v[at] for k, v in getattr(whole, "log", {}).items() if len(v) == whole.n}
        self.meta = type(whole.meta)(whole.meta)
        if self.times is not None and self.n:
            source = whole.meta.source("mid") or "file"  # (also when the time was typed in, or worked out)
            for name, t in (("start", self.times[0]), ("mid", float(np.median(self.times))), ("end", self.times[-1])):
                self.meta.pop(name, None)
                self.meta.put(name, float(t), source)
        north, end = whole.meta.get_value("north_deg"), whole.meta.get_value("north_end_deg")
        if north is not None and end is not None and whole.n > 1:  # the field turns while an alt-az mount follows
            turn = (end - north + 180.0) % 360.0 - 180.0
            for name, i in (("north_deg", self.start), ("north_end_deg", stop - 1)):
                source = whole.meta.source(name)
                self.meta.pop(name)
                self.meta.put(name, (north + turn * i / (whole.n - 1)) % 360.0, source)
        flip = self.meta.get_value("turned_over_s")
        if flip is not None and self.times is not None and self.n:
            source, flip = self.meta.source("turned_over_s"), flip - float(self.times[0] - whole.times[0])
            if flip <= 0:
                self.meta.after_flip()
            else:
                self.meta.pop("turned_over_s")
                if flip <= self.times[-1] - self.times[0]:
                    self.meta.put("turned_over_s", flip, source)

    def raw(self, i: int) -> np.ndarray:
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self.whole.raw(self.start + i)

    def __getattr__(self, name: str):
        # what a reader has beyond the agreed things (notes, black level...) is that of the whole file
        if name.startswith("__") or name == "whole":
            raise AttributeError(name)
        return getattr(self.whole, name)

    def close(self) -> None:
        """The whole recording stays open: other parts use it."""

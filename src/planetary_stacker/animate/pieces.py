"""One long recording cut into overlapping pieces, for a smooth film from a single file (task M4).

A piece of 60 s every 15 s: each picture shares three quarters of its frames with the next, so the noise changes slowly and the
seeing evens out, and every piece still has frames enough to choose the sharp ones from. Files that follow each other at once
are taken as one recording, so that the pieces go across from one to the next."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..io.recording import Recording, RecordingError
from ..jobs import Job
from ..model import Stack

VIDEOS = (".ser", ".avi")
FEWEST = 30  # frames in a piece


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
            for name, t in (("start", self.times[0]), ("mid", float(np.median(self.times))), ("end", self.times[-1])):
                self.meta.pop(name, None)
                self.meta.put(name, float(t), "file")
        north, end = whole.meta.get_value("north_deg"), whole.meta.get_value("north_end_deg")
        if north is not None and end is not None and whole.n > 1:  # the field turns while an alt-az mount follows
            turn = (end - north + 180.0) % 360.0 - 180.0
            for name, i in (("north_deg", self.start), ("north_end_deg", stop - 1)):
                source = whole.meta.source(name)
                self.meta.pop(name)
                self.meta.put(name, (north + turn * i / (whole.n - 1)) % 360.0, source)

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


def cut(rec: Recording, piece: float, every: float) -> list[Part]:
    """The recording in pieces of `piece` seconds, a new one every `every` seconds. Shorter than one piece and a half: whole."""
    if rec.times is None or rec.n < 2:
        raise RecordingError(f"{rec.path.name} has no frame times, so it cannot be cut into pieces")
    t = np.maximum.accumulate(np.asarray(rec.times, np.float64))
    span = float(t[-1] - t[0])
    if span < piece + 0.5 * every:
        return [Part(rec, 0, rec.n)]
    count = int((span - piece) / every + 1e-6) + 1
    # so that the first starts at the start and the last ends at the end
    starts = t[0] + np.linspace(0.0, span - piece, count)
    out = [Part(rec, int(np.searchsorted(t, a, "left")), int(np.searchsorted(t, a + piece, "right"))) for a in starts]
    return [p for p in out if p.n >= FEWEST]


class Joined(Recording):
    """Recordings that follow each other at once, as one."""

    def __init__(self, parts: Sequence[Recording]) -> None:
        self.parts, first = list(parts), parts[0]
        self.path, self.width, self.height = first.path, first.width, first.height
        self.bayer, self.colour, self.full = first.bayer, first.colour, first.full
        self.ends = np.cumsum([p.n for p in self.parts])
        self.n = int(self.ends[-1])
        self.times = np.concatenate([p.times for p in self.parts])
        same = set.intersection(*(set(p.log) for p in self.parts))
        self.log = {k: np.concatenate([p.log[k] for p in self.parts]) for k in same}
        self.meta = type(first.meta)(first.meta)
        end = self.parts[-1].meta.get("north_end_deg")
        if end is not None:
            self.meta["north_end_deg"] = end
        self.notes = [n for p in self.parts for n in getattr(p, "notes", [])]

    def raw(self, i: int) -> np.ndarray:
        if not 0 <= i < self.n:
            raise IndexError(i)
        k = int(np.searchsorted(self.ends, i, "right"))
        return self.parts[k].raw(i - (int(self.ends[k - 1]) if k else 0))

    def close(self) -> None:
        for p in self.parts:
            p.close()


def join(recs: Sequence[Recording], longest_gap: float) -> list[Recording]:
    """Recordings that go on where the one before ended (within `longest_gap` seconds), with the same picture size and exposure,
    are put together: a capture program cuts a long recording into files."""
    def kind(r: Recording) -> tuple:
        return r.width, r.height, r.bayer, r.colour, r.full, *(r.meta.get_value(k) for k in ("exposure_ms", "gain", "filter"))
    recs = [r for r in recs if r.n]
    timed = sorted((r for r in recs if r.times is not None), key=lambda r: float(r.times[0]))
    groups: list[list[Recording]] = []
    for r in timed:
        last = groups[-1][-1] if groups else None
        if last is not None and kind(last) == kind(r) and -1.0 < float(r.times[0] - last.times[-1]) <= longest_gap:
            groups[-1].append(r)
        else:
            groups.append([r])
    return [g[0] if len(g) == 1 else Joined(g) for g in groups] + [r for r in recs if r.times is None]


def stack_pieces(files: Sequence[Path], settings, folder: Path, job: Job | None = None):
    """(items, look): the stacks of all the pieces of these recordings, as make.Item, and how to finish them. The stacks are
    kept in `folder` (a temporary one), as together they may be larger than the memory. settings: make.AnimationSettings.

    The recipe is the one for the object; how many frames are used is found on the first piece and then kept."""
    from ..core.stacker import stack_recording
    from ..io.recording import open_recording
    from ..pipeline import place, recipe_for
    from .make import Item
    job, items = job or Job(), []
    recs = [open_recording(f) for f in files]
    try:
        recipe = recipe_for(files[0])
        choice = recipe.stack
        parts = []
        for r in join(recs, 0.25 * settings.piece):
            alone = len(files) > 1 and r.times is None  # several without times: one picture of each
            parts += [Part(r, 0, r.n)] if alone else cut(r, settings.piece, settings.every)
        for k, p in enumerate(parts):
            now = job.part(k / len(parts), (k + 1) / len(parts))
            now.step(0.0, f"Stacking piece {k + 1} of {len(parts)}")
            st = stack_recording(p, choice, now)
            if choice.percent is None and st.settings.percent:
                choice = replace(choice, percent=st.settings.percent)
            place(st)
            name = f"{p.path.stem} +{p.times[0] - p.whole.times[0]:.0f} s" if p.times is not None else p.path.stem
            file = st.save(folder / f"{k:05d}.npz")
            items.append(Item(name, lambda file=file: (Stack.load(file), None, recipe.finish)))
    finally:
        for r in recs:
            r.close()
    return items, recipe.finish

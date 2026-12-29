"""One long recording cut into pieces, for a smooth film from a single file (task M4).

They may overlap. With a piece of 60 s every 15 s each picture shares three quarters of its frames with the next, so the noise
changes slowly and the seeing evens out, and every piece still has frames enough to choose the sharp ones from. Files that
follow each other at once are taken as one recording, so that the pieces go across from one to the next."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..io.parts import Part
from ..io.recording import Recording, RecordingError
from ..jobs import Job
from ..model import Stack, StackSettings
from .choose import why_not_one

log = logging.getLogger(__name__)

VIDEOS = (".ser", ".avi")
FEWEST = 30  # frames in a piece


def count_of(seconds: float, piece: float, every: float) -> int:
    """How many pieces a recording of this length gives; 1: it is too short to be cut."""
    return max(1, int((seconds - piece) / max(every, 0.1) + 0.5) + 1)


def cut(rec: Recording, piece: float, every: float) -> list[Part]:
    """The recording in pieces of `piece` seconds, a new one every `every` seconds or nearly so: the last ends where the
    recording ends."""
    if rec.times is None or rec.n < 2:
        raise RecordingError(f"{rec.path.name} has no frame times, so it cannot be cut into pieces")
    t = np.maximum.accumulate(np.asarray(rec.times, np.float64))
    span = float(t[-1] - t[0])
    if (count := count_of(span, piece, every)) < 2:
        return [Part(rec, 0, rec.n)]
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


@dataclass
class Cut:
    """The stacks of the pieces, in files: together they may be larger than the memory."""

    names: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # plain sentences for the user

    def items(self, finish) -> list:
        """For make.make_frames: each stack is read when it is needed, and finished like this."""
        from .make import Item
        return [Item(n, lambda f=f: (Stack.load(f), None, finish)) for n, f in zip(self.names, self.files)]


def stack_pieces(files: Sequence[Path], settings, folder: Path, job: Job | None = None, choice: StackSettings | None = None,
                 known: dict[Path, dict] | None = None) -> Cut:
    """All the pieces of these recordings, stacked. The stacks are kept in `folder`, a temporary one.

    settings: make.AnimationSettings. choice: how they are stacked (None: as the recipe for the object says); how many frames
    are used is found on the first piece and then kept. known: for each file what it does not say itself, as for
    pipeline.stack_file."""
    from ..core.stacker import stack_recording
    from ..io.calibrate import find_calibration
    from ..io.recording import open_recording
    from ..pipeline import place, recipe_for, tell
    job, out, recs = job or Job(), Cut(), []
    try:
        for f in files:
            recs.append(open_recording(f))
            tell(recs[-1], (known or {}).get(f, {}))
        choice = replace(choice or recipe_for(files[0]).stack, derotate="off")
        parts = []
        for r in join(recs, 0.25 * settings.piece):
            alone = len(files) > 1 and r.times is None  # several without times: one picture of each
            flat_dark, why = find_calibration(r.path, flat=choice.use_flat, dark=choice.use_dark)
            out.notes += [n for n in why if n not in out.notes]
            some = [Part(r, 0, r.n)] if alone else cut(r, settings.piece, settings.every)
            parts += [(p, flat_dark) for p in some]
        about = [[p.meta.get_value(k) for p, _ in parts] for k in ("object", "filter")]
        if why := why_not_one(*about, [p.bayer is None and not p.colour for p, _ in parts]):
            raise ValueError(why)
        empty, unplaced = 0, []
        for k, (p, flat_dark) in enumerate(parts):
            now = job.part(k / len(parts), (k + 1) / len(parts))
            now.step(0.0, f"Stacking piece {k + 1} of {len(parts)}")
            try:
                st = stack_recording(p, choice, now, calibration=flat_dark)
            except ValueError as e:  # (clouds all through it: no frame can be used)
                if len(parts) == 1:
                    raise
                log.info("%s, piece %d: %s", p.path.name, k + 1, e)
                empty += 1
                continue
            if choice.percent is None and st.settings.percent:
                choice = replace(choice, percent=st.settings.percent)
            place(st)
            if st.outline is None:
                unplaced.append(len(out.files))
            out.names.append(f"{p.path.stem} +{p.times[0] - p.whole.times[0]:.0f} s" if p.times is not None else p.path.stem)
            out.files.append(st.save(folder / f"{k:05d}.npz"))
        if len(out.files) - len(unplaced) >= 2:  # (one without the planet's outline would keep all from being turned)
            for k in reversed(unplaced):
                del out.names[k], out.files[k]
            empty += len(unplaced)
        if empty:
            out.notes.append(f"{empty} of {len(parts)} pieces could not be used: too few good frames, or no planet to be found")
    finally:
        for r in recs:
            r.close()
    return out

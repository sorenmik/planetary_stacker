"""Which flat and which dark belong to each recording: found by the rules of `io.calibrate`, but from what the scan has read
already, so without opening a file.

The batch puts them into the key of every work: a flat that is taken or copied there later makes the older results of its
recordings out of date, and of no others."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .items import DARK, FLAT, Item, Night
from .quick import read_item, stamp_of


class _Facts:
    """As much of an open recording as `io.calibrate.why_not` asks for."""

    def __init__(self, i: Item) -> None:
        self.meta, self.colour = i.meta, i.sensor == "RGB"
        self.height, self.width = i.shape or (0, 0)
        self._pixel = np.zeros(1, np.uint16 if i.bits > 8 else np.uint8)
        roi = i.meta.get_value("roi")
        # (where the image area went is in the frame log, which is not read here: as if it had stayed)
        self.log = {}
        if roi and i.path.with_suffix(".csv").exists():
            self.log = {"roi_x": np.array([roi[0]]), "roi_y": np.array([roi[1]])}

    def raw(self, _: int) -> np.ndarray:
        return self._pixel


def find(night: Night, previous: Night | None = None) -> None:
    """Fills in `Item.uses` of every recording."""
    from ..io.calibrate import _folders
    here: dict[Path, list[Item]] = {}
    for i in night.calibration:
        if i.usable:
            here.setdefault(i.path.parent, []).append(i)
    folders: dict[Path, list[Path]] = {}
    old = previous.beside if previous is not None else {}
    facts: dict[int, _Facts] = {}

    def fact(i: Item) -> _Facts:
        return facts.setdefault(id(i), _Facts(i))

    for i in night.recordings:
        i.uses = {}
        if not i.light or not i.usable:
            continue
        if i.path.parent not in folders:
            try:
                folders[i.path.parent] = _folders(i.path)
            except OSError:
                folders[i.path.parent] = []
            for f in folders[i.path.parent]:
                if f not in here and not f.is_relative_to(night.folder):
                    here[f] = _outside(f, night, old)
        masters = [m for f in folders[i.path.parent] for m in here.get(f, [])]
        for kind in (FLAT, DARK):
            m = _best(i, [m for m in masters if m.kind == kind], fact)
            if m is not None:
                i.uses[kind] = m.path


def _best(i: Item, masters: list[Item], fact) -> Item | None:
    from ..io.calibrate import why_not
    when = i.mid or 0.0
    masters = sorted(masters, key=lambda m: (m.meta.get_value("made_for") != i.path.name, abs((m.mid or 0.0) - when)))
    return next((m for m in masters if why_not(fact(i), fact(m), m.kind) is None), None)


def _outside(folder: Path, night: Night, old: dict) -> list[Item]:
    """The flats and darks in a folder that is not part of the night but close to it (that of the day before, for example)."""
    from ..io.calibrate import is_recording, kind_of
    out = []
    try:
        near = [p for p in sorted(folder.iterdir()) if is_recording(p) and p.is_file()]
    except OSError:
        return []
    for p in near:
        try:
            stamp = stamp_of(p)
            known = old.get(p)
            if known is None or known[0] != stamp:
                known = stamp, read_item(p, p.name) if kind_of(p) in (FLAT, DARK) else None
        except OSError:
            continue
        night.beside[p] = known
        if known[1] is not None and known[1].usable:
            out.append(known[1])
    return out

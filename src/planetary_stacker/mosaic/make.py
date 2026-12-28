"""From the recordings of a Moon mosaic to one linear picture.

`make_mosaic` does all of it: it reads the imager's list (`mosaic-...-tiles.json`) or a few recordings, stacks each and joins
them. `join` does the second part alone, from stacks. A mosaic of the Sun in several tiles goes the same way (without the Moon's
map).

What comes out is a `Stack` as any other: linear, with its two halves (joined with the same places, light and seams, so that the
check of what is real still works) and the weight, which is 0 where no tile was. Its sky is 0.
"""
from __future__ import annotations

import glob
import json
import logging
import math
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from ..core.frames import free_memory
from ..jobs import Job
from ..model import Meta, Stack, StackSettings, Value
from .blend import SeamCheck, Seams, Source, blend, check_seams, lay_seams
from .light import Evened, even_out
from .place import Hint, Look, Place, Placing, _features, _overlap, _recognise, look_at, place_tiles

log = logging.getLogger(__name__)
LIST = re.compile(r"mosaic-.*-tiles\.json$", re.I)
TILE_TAG = re.compile(r"mosaic-r(\d+)c(\d+)", re.I)
RETRY_S = 12 * 3600.0  # recordings of the same tile up to so long after the mosaic began are tries of it
CLOUDED = 0.6  # a tile with less than this part of the usual light was behind clouds
SHARED_META = ("object", "target", "camera", "telescope", "observer", "software", "filter", "pixel_um", "binning", "focal_mm",
               "aperture_mm",
               "obstruction", "exposure_ms", "gain", "offset", "mirrored", "north_from", "mount", "clock_error_s")


@dataclass
class MosaicOptions:
    even_light: bool = True  # "Match the brightness of the tiles"
    best_seams: bool = True  # "Hide the seams in dark or empty places"
    on_map: bool = True  # "Fit the mosaic to the map of the Moon" (only when the imager's maps are on this computer)
    bend: bool = True  # tiles bent softly so that craters lie on each other everywhere
    north_up: bool = False  # turned (and mirrored back) in the same step, so that no second resampling is needed
    use: dict = field(default_factory=dict)  # tile number -> which recording of it to use (1: the first); else the better one
    memory_gb: float | None = None  # the finished picture is kept on the disk when it would need more than this; None: what is free
    workers: int = 6
    keep_tiles: bool = True  # each tile's stack is saved, so that the mosaic can be joined again without stacking
    stack: StackSettings | None = None  # for the tiles; None: the Moon's recipe
    ai: bool = False  # the AI sets the controls (finish/ai.py), where it can

    def to_json(self) -> dict:
        d = asdict(self)
        d["stack"] = self.stack.to_json() if self.stack else None
        return d

    @classmethod
    def from_json(cls, d: dict) -> MosaicOptions:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("stack"):
            d["stack"] = StackSettings.from_json(d["stack"])
        d["use"] = {int(k): int(v) for k, v in (d.get("use") or {}).items()}
        return cls(**d)


@dataclass
class PlacedTile:
    """For the window: where a tile lies on the finished picture."""

    number: int  # 1, 2, 3...: as on the imager's plan
    outline: list | None  # [[x, y] * 4] in px of the mosaic, None when it is not in it
    state: str  # "placed" | "by the list" | "not placed" | "missing" | "other try"
    source: int | None = None  # its place in the list given to join()
    used: float = 0.0  # which part of the mosaic comes from it
    clear: float = 1.0  # its light against the usual tile: 0.4 is behind clouds
    sharper: float = 0.0  # its fine detail against the usual tile: 0.1 is 10 % stronger
    turn_deg: float = 0.0
    note: str = ""


@dataclass
class Mosaic:
    stack: Stack
    placed: list[PlacedTile]
    notes: list[str]
    apart_px: float = 0.0  # the same crater in two tiles: how far apart, usually
    seams: list = field(default_factory=list)  # lines, [[x, y], ...]
    check: SeamCheck | None = None
    frame: object | None = None  # planetary_imager.lunar.frame.MoonFrame, when it was found on the Moon's map
    places: list[Place | None] = field(default_factory=list)


# --- how much memory ----------------------------------------------------------------------------------------------------------


def _block_gb(colour: bool, levels: int = 7) -> float:
    """What one worker needs while it joins a block where three tiles meet (0.3 GB, grey, with the largest margins)."""
    side = 1024 + 4 * 2**levels
    return side * side * 4 * (22 + 12 * (3 if colour else 1)) / 2**30


def memory_need(shape: tuple[int, int], colour: bool, tiles: int = 0, tile_px: int = 0, workers: int = 6) -> dict[str, float]:
    """GB: "result" (the picture, its two halves and the weight), "tiles" (all stacks at once) and "work" (with all workers;
    `join` takes fewer of them when it would be more than the options allow)."""
    c = 3 if colour else 1
    gb = 1 / 2**30
    result = shape[0] * shape[1] * 4 * (3 * c + 1) * gb
    held = tiles * tile_px * (4 * (3 * c + 1) + 4 + 2) * gb
    return {"result": result, "tiles": held, "work": workers * _block_gb(colour) + 0.3}


def _may_use_gb(opt: MosaicOptions, tiles: Sequence[Stack] = ()) -> float:
    """How much memory the mosaic may take, with the tiles that are in it already: 8 GB, or less when less is free."""
    if opt.memory_gb is not None:
        return opt.memory_gb
    free = free_memory()
    held = sum(a.nbytes for s in tiles for a in (s.image, s.half_a, s.half_b, s.weight) if not isinstance(a, np.memmap))
    return 8.0 if free is None else min(8.0, (0.8 * free + held) / 2**30)


def _arrays(big: bool, folder: Path | None):
    """Where the finished picture is put: in the memory, or in files that vanish by themselves when nobody uses them any
    more."""
    def make(name: str, shape: tuple) -> np.ndarray:
        if not big:
            return np.zeros(shape, np.float32)
        with tempfile.TemporaryFile(prefix=f"mosaic-{name}-", dir=folder) as f:
            return np.memmap(f, np.float32, "w+", shape=shape)
    return make


# --- joining ------------------------------------------------------------------------------------------------------------------


def join(tiles: Sequence[Stack], hints: dict | None = None, options: MosaicOptions | None = None, job: Job | None = None,
         folder: Path | None = None) -> Mosaic:
    """tiles: stacks in any order. hints: what the imager wrote into tiles.json (the tiles are told apart by their
    "mosaic_tile", "3/17"). folder: for the temporary files of a picture too large for the memory."""
    opt, job = options or MosaicOptions(), job or Job()
    if not tiles:
        raise ValueError("No tiles to join")
    if len({s.image.ndim for s in tiles}) > 1:
        raise ValueError("Some of the tiles are in colour and some are not: join them separately")
    notes: list[str] = []
    may_use = _may_use_gb(opt, tiles)
    numbers, plans = [_number(s) for s in tiles], [_plan(s) for s in tiles]
    listed = {int(t["index"]) + 1: t for t in (hints or {}).get("tiles", []) if t.get("index") is not None}
    job.step(0.0, "Looking at the tiles")
    looks = [look_at(s) for s in tiles]
    chosen, tries = _choose_tries(tiles, looks, numbers, plans, opt, notes)
    grow = _grown(tiles, hints)
    # (the list says nothing about the tiles of another plan)
    in_list = [n if p in (None, len(listed)) else None for n, p in zip(numbers, plans)]
    near = [_hint(listed.get(in_list[k]), grow) if listed else None for k in chosen]
    placing = place_tiles([looks[k] for k in chosen], near, job.part(0.02, 0.35), opt.bend, opt.workers)
    names = [str(numbers[k] or k + 1) for k in chosen]
    frame = None
    if opt.on_map:
        frame = _onto_the_map([tiles[k] for k in chosen], [looks[k] for k in chosen], placing, names, notes,
                              job.part(0.35, 0.5))
    turned = _north_up(placing, [tiles[k] for k in chosen], frame, notes) if opt.north_up else None
    if turned is not None and frame is not None:
        frame = _moved_frame(frame, turned[:, :2], turned[:, 2])
    move, shape = _frame_all(placing.places)
    placing.places = [p.moved(move) if p is not None else None for p in placing.places]
    if frame is not None:
        lin = move[:, :2]
        frame = _moved_frame(frame, lin, move[:, 2])
    on = [k for k, p in enumerate(placing.places) if p is not None]
    light = even_out([tiles[k].image for k in chosen], [tiles[k].black for k in chosen], placing.places,
                     [tiles[k].weight for k in chosen],
                     job.part(0.5, 0.56), opt.even_light)
    colour = tiles[0].image.ndim == 3
    halves = ("half_a", "half_b") if all(s.info.get("halves", True) for s in tiles) else ("image", "image")
    sources = [Source(tiles[chosen[k]].image, tuple(getattr(tiles[chosen[k]], n) for n in halves), tiles[chosen[k]].weight,
                      placing.places[k],
                      light.lights[k], _liking(light.clear[k], placing.how[k]), looks[chosen[k]].noise) for k in on]
    looks = []
    seams = lay_seams(sources, shape, job.part(0.56, 0.68), opt.best_seams, opt.workers)
    need = memory_need(shape, colour)
    big = need["result"] > may_use - 1.5
    if big:
        notes.append(f"The picture is {shape[1]} × {shape[0]} px and needs {need['result']:.1f} GB: it is kept on the disk "
                     "while it is worked on.")
    levels = _levels(sources)
    held = sum(a.nbytes for s in sources for a in (s.image, *s.halves, s.weight) if not isinstance(a, np.memmap)) / 2**30
    left = may_use - held - (0 if big else need["result"]) - 0.5
    workers = int(np.clip(left / _block_gb(colour, levels), 1, opt.workers))
    done = blend(sources, seams, shape, levels, job.part(0.68, 0.97), workers, _arrays(big, folder))
    job.step(0.97, "Checking the seams")
    check = check_seams(done.image, done.weight, seams)
    placed = _report([tiles[k] for k in chosen], chosen, names, placing, light, seams, on, notes)
    placed += [PlacedTile(numbers[k] or k + 1, None, "other try", k, note="Another recording of this tile was better")
               for k in tries]
    placed += _gaps(listed, in_list, placing, chosen, done.weight, notes, grow)
    placed.sort(key=lambda t: (t.number, t.state == "other try"))
    stack = _as_stack(tiles, [chosen[k] for k in on], done, placing, sources, seams)
    if turned is not None:  # (north is up now, and a mirrored picture is mirrored back)
        source = "measured" if frame is not None else tiles[chosen[placing.ref]].meta.source("north_deg")
        for name, value in (("north_deg", 0.0), ("north_end_deg", 0.0), ("mirrored", False)):
            stack.meta[name] = Value(value, source)
    if frame is not None:
        from .moonmap import frame_to_json
        stack.info["moon"] = frame_to_json(frame)
        stack.meta.put("scale", float(frame.arcsec_per_px), "measured")
    if len(on) > 1:
        notes.append(f"{len(on)} tiles joined: the same crater in two tiles is {placing.apart_px:.2f} px apart, "
                     f"the brightness differed by {100 * light.before:.1f} %, now by {100 * light.after:.1f} %.")
    lines = [np.round(p, 1).tolist() for p in seams.lines()]
    stack.info["mosaic"] = {"tiles": [asdict(t) for t in placed], "seams": lines, "apart_px": placing.apart_px,
                            "bent": placing.bent,
                            "light_before": light.before, "light_after": light.after, "check": asdict(check), "notes": notes}
    job.step(1.0)
    return Mosaic(stack, placed, notes, placing.apart_px, lines, check, frame, placing.places)


def _number(s: Stack) -> int | None:
    v = s.meta.get_value("mosaic_tile")
    try:
        return int(str(v).split("/")[0]) if v else None
    except ValueError:
        return None


def _plan(s: Stack) -> int | None:
    """How many tiles its plan has: 17 of "3/17"."""
    n = str(s.meta.get_value("mosaic_tile") or "").partition("/")[2]
    return int(n) if n.isdecimal() else None


def _grown(tiles: Sequence[Stack], hints: dict | None) -> float:
    """How many px of the stacks one px of the list is (the list counts the camera's px; the stacks may be enlarged)."""
    w, h = (hints or {}).get("tile_w"), (hints or {}).get("tile_h")
    if not w or not h:
        return 1.0
    kx, ky = (float(np.median([s.weight.shape[1 - i] for s in tiles])) / float(v) for i, v in enumerate((w, h)))
    return kx if abs(kx / ky - 1) < 0.02 else 1.0


def _hint(t: dict | None, grow: float = 1.0) -> Hint | None:
    if t is None:
        return None
    x, y = t.get("mx"), t.get("my")
    if x is None or y is None:
        x, y = t.get("x"), t.get("y")
    if x is None or y is None:
        return None
    return Hint(grow * float(x), grow * float(y), float(t.get("rotation_deg") or 0.0), t.get("status") in ("done", "missing"))


def _choose_tries(tiles, looks: list[Look], numbers, plans, opt: MosaicOptions,
                  notes: list[str]) -> tuple[list[int], list[int]]:
    """Of a tile that was recorded more than once, the better one: (in use, left out)."""
    groups: dict[tuple, list[int]] = {}
    for k, n in enumerate(numbers):
        if n is not None:
            groups.setdefault((n, plans[k]), []).append(k)
    out: list[int] = []
    for n, ks in [(n, ks) for (n, _), same in groups.items() if len(same) > 1 for ks in _same_ground(same, looks)]:
        if len(ks) < 2:
            continue
        ks.sort(key=lambda k: tiles[k].time or 0)
        if n in opt.use and 1 <= opt.use[n] <= len(ks):
            best = ks[opt.use[n] - 1]
            why = "as you chose"
        else:
            q = [_quality(tiles[k], looks[k]) for k in ks]
            light = [v[0] for v in q]
            clear = [i for i in range(len(ks)) if light[i] >= 0.7 * max(light)]
            i = max(clear, key=lambda i: q[i][1])
            best = ks[i]
            why = "the others were behind clouds" if len(clear) == 1 else "it is the sharpest"
        order = ("first", "second", "third", "fourth", "fifth")
        name = order[ks.index(best)] if ks.index(best) < 5 else f"{ks.index(best) + 1}th"
        times = {2: "twice", 3: "three times"}.get(len(ks), f"{len(ks)} times")
        if len(ks) == 2 and why.startswith("the others"):
            why = "the other was behind clouds"
        elif len(ks) == 2 and why.startswith("it is"):
            why = "it is sharper"
        notes.append(f"Tile {n} was recorded {times}: the {name} is used, {why}.")
        out += [k for k in ks if k != best]
    return [k for k in range(len(tiles)) if k not in out], out


def _same_ground(ks: list[int], looks: list[Look]) -> list[list[int]]:
    """Recordings with the same number, by what they show: those of two mosaics are not tries of the same tile."""
    craters = {k: _features(looks[k]) for k in ks}
    light = {k: float(np.percentile(looks[k].lum, 95)) for k in ks}

    def tries(a: int, b: int) -> bool:
        found = _recognise(craters[a], craters[b])
        if found is None:  # behind clouds, or hardly anything on it: then the number counts
            return min(len(craters[a][0]), len(craters[b][0])) < 100 or min(light[a], light[b]) < 0.7 * max(light[a], light[b])
        return _overlap(Place(np.eye(2, 3), looks[a].size), Place(found[2], looks[b].size)) > 0.7
    out: list[list[int]] = []
    for k in ks:
        there = next((some for some in out if any(tries(a, k) for a in some)), None)
        if there is None:
            out.append([k])
        else:
            there.append(k)
    return out


def _quality(s: Stack, v: Look) -> tuple[float, float]:
    """(brightness, fine detail for that brightness) of a tile."""
    from .place import bandpass
    on = v.valid > 0
    top = float(np.percentile(v.lum[on], 95)) if on.any() else 0.0
    lit = on & (v.lum > 0.2 * top)
    if top <= 0 or lit.sum() < 100:
        return 0.0, 0.0
    fine = float((bandpass(v.lum)[lit] ** 2).mean()) - v.noise**2
    return top, math.sqrt(max(0.0, fine)) / float(v.lum[lit].mean())


def _liking(clear: float, how: str) -> float:
    """How much a tile is preferred to the others where they overlap."""
    return (-3.0 if clear < CLOUDED else 0.0) + (-2.0 if how == "list" else 0.0)


def _levels(sources: Sequence[Source]) -> int:
    """How wide the slow changes of the brightness are spread: 2^levels px, at most about a third of the usual overlap."""
    wide = []
    for i, a in enumerate(sources):
        best = 0
        for j, b in enumerate(sources):
            if i != j:
                p, q = a.place.box(), b.place.box()
                w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
                if w > 0 and h > 0:
                    best = max(best, min(w, h))
        if best:
            wide.append(best)
    return int(np.clip(math.log2(max(8.0, float(np.median(wide)) / 3)), 3, 7)) if wide else 4


def _frame_all(places: Sequence[Place | None]) -> tuple[np.ndarray, tuple[int, int]]:
    """The move (whole px) that puts all tiles into a picture, and its (h, w)."""
    b = np.array([p.box() for p in places if p is not None])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return np.array([[1.0, 0, -x0], [0, 1, -y0]]), (int(y1 - y0), int(x1 - x0))


def _moved_frame(frame, lin: np.ndarray, t: np.ndarray):
    return replace(frame, px_to_sky=frame.px_to_sky @ np.linalg.inv(lin),
                   centre=tuple(float(v) for v in lin @ np.asarray(frame.centre) + t))


def _onto_the_map(tiles, looks, placing: Placing, names, notes: list[str], job: Job):
    """The mosaic on NASA's map of the Moon; the whole of it bent back where it does not agree. None: no maps, no Moon, no
    match."""
    body = tiles[0].meta.get_value("object")
    if body not in (None, "moon"):
        return None
    from .moonmap import moon_maps, straighten
    maps = moon_maps()
    if maps is None:
        if body == "moon":
            notes.append("The Moon's maps are not on this computer (Planetary Imager gets them): the tiles are placed by their "
                         "neighbours alone.")
        return None
    r = straighten(tiles, looks, placing, maps, job)
    notes += r.notes
    return r.frame


def _north_up(placing: Placing, tiles, frame, notes: list[str]) -> np.ndarray | None:
    """Turns the mosaic. Returns how (2x3, mosaic px before -> after), or None when north is not known."""
    if frame is not None:
        inv = np.linalg.inv(frame.px_to_sky)
        north, east = inv @ (0.0, 1.0), inv @ (1.0, 0.0)
    else:
        ref = tiles[placing.ref].meta
        deg = ref.get_value("north_deg")
        if deg is None or ref.get_value("north_from") == "assumed":
            notes.append("Which way is north is not known, so the mosaic lies as the camera saw it.")
            return None
        a = math.radians(deg)
        north = np.array([math.sin(a), -math.cos(a)])
        east = np.array([-north[1], north[0]]) if ref.get_value("mirrored") else np.array([north[1], -north[0]])
    m = np.column_stack([east, north])
    turn = np.array([[-1.0, 0], [0, -1.0]]) @ np.linalg.inv(m)  # (north up, east to the left)
    turn /= math.sqrt(abs(float(np.linalg.det(turn))))
    g = np.hstack([turn, np.zeros((2, 1))])
    placing.places = [p.moved(g) if p is not None else None for p in placing.places]
    return g


def _report(tiles, chosen, names, placing: Placing, light: Evened, seams: Seams, on: list[int],
            notes: list[str]) -> list[PlacedTile]:
    used = np.bincount(seams.labels[seams.labels >= 0].astype(int), minlength=len(on)) / max(1, int((seams.labels >= 0).sum()))
    out = []
    for k, s in enumerate(tiles):
        p = placing.places[k]
        number = int(names[k])
        if p is None:
            out.append(PlacedTile(number, None, "not placed", chosen[k], note="No crater of it was found in the other tiles"))
            notes.append(f"Tile {number} is left out: nothing in it was recognised in the other tiles, and the imager's list "
                         "is not there to tell where it belongs.")
            continue
        i = on.index(k)
        t = PlacedTile(number, np.round(p.outline(), 1).tolist(), "by the list" if placing.how[k] == "list" else "placed",
                       chosen[k],
                       float(used[i]), light.clear[k], math.exp(seams.sharper[i]) - 1, p.turn_deg)
        if placing.how[k] == "list":
            t.note = "Placed by the imager's list only"
            notes.append(f"Tile {number} shows no crater that a neighbour shows too: it lies where the imager's list has it, a "
                         "few px off perhaps.")
        elif placing.how[k] == "map":
            t.note = "Placed by the Moon's map only"
            notes.append(f"Tile {number} shows no crater that a neighbour shows too: it was placed on the Moon's map.")
        if light.clear[k] < CLOUDED:
            short = _shorter(tiles, k, light.clear[k])
            t.note = f"{'Shorter exposure' if short else 'Behind clouds'}: used only where no other tile is"
            notes.append(f"Tile {number} was {short or 'behind clouds'} ({100 * light.clear[k]:.0f} % of the light): used only "
                         "where no other tile shows the ground.")
        out.append(t)
    return out


def _shorter(tiles, k: int, clear: float) -> str:
    """"recorded with 2 ms instead of 10 ms", when that explains why tile k has only this part of the usual light. "": it does
    not, or the exposure times are not known."""
    ms = [s.meta.get_value("exposure_ms") for s in tiles]
    if any(not v or v <= 0 for v in ms):
        return ""
    usual = float(sorted(ms)[len(ms) // 2])  # (one that a tile really had: the median of 4 and 10 ms would be 7)
    if ms[k] >= CLOUDED / 0.9 * usual or clear < 0.7 * ms[k] / usual:  # (darker than the shorter time makes it: clouds)
        return ""
    return f"recorded with {ms[k]:g} ms instead of {usual:g} ms"


def _gaps(listed: dict, numbers, placing: Placing, chosen, weight: np.ndarray, notes: list[str],
          grow: float = 1.0) -> list[PlacedTile]:
    """Tiles of the imager's plan that are not in the mosaic, and how much of them is empty."""
    left = [n for n, t in sorted(listed.items()) if n not in numbers and t.get("status") != "skipped"
            and t.get("x") is not None and t.get("y") is not None]
    done = [(listed[numbers[c]], placing.places[k]) for k, c in enumerate(chosen)
            if placing.places[k] is not None and numbers[c] in listed and _hint(listed[numbers[c]]) is not None]
    if not left or len(done) < 2:
        return []
    src = np.array([[_hint(t, grow).x, _hint(t, grow).y] for t, _ in done])
    dst = np.array([np.array(p.to_mosaic((p.size[0] - 1) / 2, (p.size[1] - 1) / 2)).ravel() for _, p in done])
    g, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if g is None:
        return []
    w, h = done[0][1].size
    out, others = [], []
    for n in left:
        x, y = grow * float(listed[n]["x"]), grow * float(listed[n]["y"])
        c = np.array([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]])
        o = c @ g[:, :2].T + g[:, 2]
        k = max(1, max(weight.shape) // 2000)
        m = np.zeros((weight.shape[0] // k + 1, weight.shape[1] // k + 1), np.uint8)
        cv2.fillConvexPoly(m, np.rint(o / k).astype(np.int32), 1)
        small = (np.asarray(weight[::k, ::k]) > 0)
        m = m[:small.shape[0], :small.shape[1]] > 0
        full = abs(cv2.contourArea(o.astype(np.float32))) / k**2
        empty = float((m & ~small).sum() + max(0.0, full - m.sum())) / max(1.0, full)
        there = bool(listed[n].get("file"))  # (recorded, but not among those that were given)
        out.append(PlacedTile(n, np.round(o, 1).tolist(), "missing",
                              note=f"{'Not chosen' if there else 'Not recorded'}: {100 * empty:.0f} % of it is empty"))
        if there:
            others.append(str(n))
            continue
        notes.append(f"Tile {n} is missing: {100 * empty:.0f} % of its place is empty (black), the rest is on its "
                     "neighbours." if empty > 0.005
                     else f"Tile {n} is missing, but its neighbours show all of its place.")
    if others:
        notes.append(f"The list has more tiles that were not chosen: {', '.join(others)}.")
    return out


def _as_stack(tiles: Sequence[Stack], on: list[int], done, placing: Placing, sources, seams: Seams) -> Stack:
    used = [tiles[k] for k in on]
    meta = Meta()
    for name in SHARED_META:
        vals = [s.meta[name] for s in used if name in s.meta]  # (a tile that does not say it does not speak against it)
        if vals and all(v.value == vals[0].value for v in vals):
            meta[name] = vals[0]
    share = np.bincount(seams.labels[seams.labels >= 0].ravel(), minlength=len(used))[:len(used)].astype(float)
    for name in ("seeing", "seeing_best"):  # finishing takes the blur from it: the tiles' mean, each by its part of the picture
        vals = [(float(s.meta.get_value(name)), n) for s, n in zip(used, share) if s.meta.get_value(name)]
        if vals:
            v, n = np.array(vals).T
            meta.put(name, float(v @ n / n.sum()) if n.sum() > 0 else float(v.mean()), "measured")
    times = [s.time for s in used if s.time is not None]
    first = [s.first for s in used if s.first is not None]
    last = [s.last for s in used if s.last is not None]
    if first and last:
        meta.put("start", min(first), "measured")
        meta.put("end", max(last), "measured")
    ref = used[0] if used else tiles[0]
    zoom = float(np.median([p.zoom for p in (s.place for s in sources)]))
    scales = [s.scale for s in used if s.scale]
    scale = float(np.median(scales)) / zoom if scales else None
    if scale is not None:
        meta.put("scale", scale, next((s.meta.source("scale") for s in used if s.meta.source("scale")), "assumed"))
    north = [(s.meta.get_value("north_deg"), s.meta.source("north_deg"), p) for s, p in zip(used, (s.place for s in sources))]
    north = [(d + p.turn_deg, src) for d, src, p in north if d is not None and np.linalg.det(p.matrix[:, :2]) > 0]
    if north:
        a = np.radians([d for d, _ in north])
        deg = math.degrees(math.atan2(np.median(np.sin(a)), np.median(np.cos(a)))) % 360
        meta.put("north_deg", deg, north[0][1])
        meta.put("north_end_deg", deg, north[0][1])
    return Stack(done.image, done.halves[0], done.halves[1], done.weight, float(np.mean(times)) if times else None,
                 min(first) if first else None,
                 max(last) if last else None, int(sum(s.frames_used for s in used)), int(sum(s.frames_total for s in used)),
                 [0.0] * 3 if done.image.ndim == 3 else 0.0, scale, None, True, meta, ref.settings, {})


# --- from files ---------------------------------------------------------------------------------------------------------------


@dataclass
class _Found:
    """What the files given stand for."""

    hints: dict | None = None
    name: str = ""
    recordings: list[tuple[int | None, Path]] = field(default_factory=list)  # (tile number, file)
    projects: list[tuple[int | None, Path]] = field(default_factory=list)  # (finished stacks: ours, or pictures)
    notes: list[str] = field(default_factory=list)


def make_mosaic(files: Sequence[str | Path], out_dir: str | Path | None = None, job: Job | None = None,
                options: MosaicOptions | None = None, store=None):
    """The whole way, with nobody watching. files: the imager's list (mosaic-...-tiles.json), or recordings, or stacks made
    earlier (.stacker), or the list together with stacks of its tiles. store: the user's recipes (finish.recipe.Store). Returns a
    pipeline.Made: the joined stack, the finished picture, the files written into out_dir (else a folder "stacked" beside the
    first file), and notes."""
    from .. import pipeline
    from ..finish import ai
    from ..io.ready import UNTESTED
    from .large import finish_mosaic
    t0 = time.perf_counter()
    opt, job = options or MosaicOptions(), job or Job()
    job.step(0.0, "Reading the list of tiles")
    found = _find(files, job)
    sources = [f for _, f in found.projects + found.recordings]
    if not sources:
        raise ValueError(" ".join(["There is no recording of a tile to make a mosaic from.", *found.notes]))
    folder = Path(out_dir) if out_dir else pipeline.results_folder(Path(files[0]))
    notes = list(found.notes)
    may_use = _may_use_gb(opt)
    need = _need(found, opt.workers, may_use)
    if need is not None:
        notes.append(need)
        job.step(0.0, need)
    stacks: list[Stack] = []
    recipe = None
    room = _Room(may_use, folder)
    count = len(sources)
    for k, (number, f) in enumerate(found.projects + found.recordings):
        part = _named(job.part(0.8 * k / count, 0.8 * (k + 1) / count), f"Tile {k + 1} of {count}")
        try:
            if k < len(found.projects):
                s, r, _ = pipeline.open_stack(f, store)
                if not s.info.get("halves", True):  # (a tile of the Moon or the Sun, whatever its brightness looked like)
                    s.surface, s.outline = True, None
                    notes += [n for n in (UNTESTED,) if n not in notes]
            else:
                s, r, more = _stack_tile(f, folder / f"{found.name}-tiles" if opt.keep_tiles else None, opt, part, store)
                notes += [n for n in more if n not in notes]
        except (OSError, ValueError, KeyError) as e:
            log.exception("a tile of the mosaic")
            notes.append(f"{f.name} is left out: {e}")
            continue
        recipe = recipe or r
        if number is not None and s.meta.get_value("mosaic_tile") is None:
            s.meta.put("mosaic_tile", f"{number}/{len((found.hints or {}).get('tiles', [])) or count}", "file")
        if s.scale is None and (found.hints or {}).get("arcsec_per_px"):
            s.meta.put("scale", float(found.hints["arcsec_per_px"]), "imager")
            s.scale = s.meta.get_value("scale") / (s.settings.enlarge or 1.0)  # (the list has the recording's scale)
        stacks.append(room.take(s))
    if not stacks:
        raise ValueError(" ".join(["None of the tiles could be stacked.", *notes]))
    done = join(stacks, found.hints, replace(opt, memory_gb=may_use), job.part(0.8, 0.93), folder if folder.exists() else None)
    stacks.clear()
    job.step(0.93, "Sharpening the mosaic")
    if opt.ai and not ai.can_say(done.stack):
        picture, advice = pipeline.finish_with_ai(done.stack, recipe.finish, job.part(0.93, 0.98))
        recipe = replace(recipe, name=ai.NAME, finish=advice.settings)
        notes += [ai.told(advice.settings, done.stack), *([advice.note] if advice.note else [])]
    else:
        if opt.ai:
            notes.append(f"{ai.can_say(done.stack)} Finished as the recipe says.")
        picture = finish_mosaic(done.stack, recipe.finish, job.part(0.93, 0.98), opt.workers)
    made = pipeline.Made(sources, done.stack, picture, notes=notes + done.notes + picture.info.get("notes", []))
    job.step(0.98, "Saving")
    pipeline.write_results(made, recipe, folder, found.name, extra={"mosaic": opt.to_json(), "notes": made.notes})
    made.seconds = time.perf_counter() - t0
    job.step(1.0, "Done")
    return made


def _named(job: Job, name: str) -> Job:
    """The job, with the tile's name before everything it says it is doing."""
    tell = job._on
    if tell is not None:
        job._on = lambda done, text: tell(done, f"{name}: {text}" if text and not text.startswith(name) else name)
    return job


def _find(files: Sequence[str | Path], job: Job) -> _Found:
    from .. import pipeline
    from ..io.ready import is_ready
    paths = [Path(f) for f in files]
    lists = [p for p in paths if p.suffix.lower() == ".json"]
    others = [p for p in paths if p.suffix.lower() != ".json"]
    out = _Found()
    if len(lists) > 1:
        raise ValueError("Give one list of tiles at a time: each belongs to a mosaic of its own.")
    if not lists and others:
        lists = _list_beside(others)
    if lists:
        try:
            d = json.loads(lists[0].read_text("utf-8"))
            tiles = {int(t["index"]) + 1: t for t in d["tiles"]}
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{lists[0].name} cannot be read as a list of mosaic tiles: {e}") from e
        out.hints, out.name = d, re.sub(r"-tiles$", "", lists[0].stem)
        if not others:
            _listed(lists[0], d, tiles, out, job)
            return out
    if not out.name:
        out.name = f"{others[0].stem}-mosaic" if others else "mosaic"
    for p in others:
        is_project = p.suffix.lower() == pipeline.PROJECT or is_ready(p)
        (out.projects if is_project else out.recordings).append((_number_of(p, out.hints), p))
    return out


def _slots(hints: dict | None) -> dict[tuple[int, int], int]:
    return {(int(t["row"]), int(t["col"])): int(t["index"]) + 1 for t in (hints or {}).get("tiles", []) if "row" in t
            and "col" in t}


def _number_of(p: Path, hints: dict | None) -> int | None:
    """Which tile a file shows, by its name."""
    for t in (hints or {}).get("tiles", []):
        if t.get("file") and PureWindowsPath(t["file"]).stem == p.stem:
            return int(t["index"]) + 1
    m = TILE_TAG.search(p.name)
    return _slots(hints).get((int(m[1]), int(m[2]))) if m else None


def _list_beside(files: Sequence[Path]) -> list[Path]:
    """The imager's list that names one of these recordings, in the same folder."""
    names = {f.stem for f in files}
    for p in sorted(files[0].parent.glob("mosaic-*-tiles.json")) + sorted(files[0].parent.parent.glob("mosaic-*-tiles.json")):
        try:
            tiles = json.loads(p.read_text("utf-8")).get("tiles", [])
        except (OSError, ValueError, AttributeError):
            continue
        if any(t.get("file") and PureWindowsPath(t["file"]).stem in names for t in tiles):
            return [p]
    return []


def _listed(path: Path, d: dict, tiles: dict[int, dict], out: _Found, job: Job) -> None:
    """The recordings of a list: those it names (they may have moved together with it), and earlier tries of the same tiles,
    which it has forgotten: a tile taken again has a new file, and the list only names the last."""
    from ..io.recording import is_recording, open_recording
    have: set[Path] = set()
    for n, t in tiles.items():
        if not t.get("file"):
            continue
        near = path.parent / PureWindowsPath(t["file"]).name
        f = near if near.exists() else Path(t["file"])
        if f.exists():
            out.recordings.append((n, f))
            have.add(f.resolve())
        else:
            out.notes.append(f"The recording of tile {n}, {f.name}, is not beside the list any more.")
    slots, started = _slots(d), d.get("started_utc")
    if started is not None:
        for f in sorted(path.parent.glob("*mosaic-r*c*")):
            m = TILE_TAG.search(f.name)
            n = slots.get((int(m[1]), int(m[2]))) if m else None
            if n is None or f.resolve() in have or not is_recording(f):
                continue
            job.step(0.0)
            try:
                rec = open_recording(f)
            except (OSError, ValueError):
                continue
            told, start = str(rec.meta.get_value("mosaic_tile") or ""), rec.meta.get_value("start")
            rec.close()
            if told and told.partition("/")[2] != str(len(tiles)):
                continue  # of another plan
            if start is not None and -60 <= start - started <= RETRY_S:
                out.recordings.append((n, f))
    out.recordings.sort(key=lambda t: (t[0], t[1].name))


def _need(found: _Found, workers: int, may_use: float) -> str | None:
    """How much the mosaic will need, before anything is worked out: from the list, when there is one."""
    d = found.hints
    tiles = [t for t in (d or {}).get("tiles", []) if t.get("x") is not None]
    if not tiles or not d.get("tile_w") or not d.get("tile_h"):
        return None
    w = max(t["x"] for t in tiles) - min(t["x"] for t in tiles) + d["tile_w"]
    h = max(t["y"] for t in tiles) - min(t["y"] for t in tiles) + d["tile_h"]
    n = memory_need((int(h), int(w)), False, len(found.recordings) + len(found.projects), int(d["tile_w"] * d["tile_h"]),
                    workers)
    text = f"The mosaic will be about {w:.0f} × {h:.0f} px. With its two halves it needs {n['result']:.1f} GB "
    text += "(three times that in colour)"
    return text + (", and the disk is used for what does not fit into the memory."
                   if n["result"] + n["tiles"] > may_use - 1.5 else ".")


class _Room:
    """Keeps the tiles' stacks in the memory while they fit into about half of what may be used, the others in temporary
    files."""

    def __init__(self, memory_gb: float, folder: Path) -> None:
        self.left = 0.4 * memory_gb * 2**30
        self.folder = folder

    def take(self, s: Stack) -> Stack:
        size = s.image.nbytes + s.half_a.nbytes + s.half_b.nbytes + s.weight.nbytes
        if size <= self.left:
            self.left -= size
            return s
        self.folder.mkdir(parents=True, exist_ok=True)
        make = _arrays(True, self.folder)
        for name in ("image", "half_a", "half_b", "weight"):
            a = getattr(s, name)
            m = make("tile", a.shape)
            m[...] = a
            setattr(s, name, m)
        return s


def _stack_tile(f: Path, keep: Path | None, opt: MosaicOptions, job: Job, store=None):
    """(stack, recipe, notes) of one tile; taken from `keep` when it was made there earlier with the same settings."""
    from .. import pipeline
    recipe = pipeline.recipe_for(f, store)
    settings = replace(opt.stack or recipe.stack, surface=True)
    recipe.stack = settings
    key = pipeline.work_key([f], settings.to_json())
    if keep is not None:
        for old in sorted(keep.glob(f"{glob.escape(f.stem)}*{pipeline.PROJECT}")):
            try:
                if pipeline.read_project_head(old).get("tile_key") == key:
                    s, _, head = pipeline.open_project(old)
                    return s, recipe, list(head.get("notes", []))
            except (OSError, ValueError, KeyError):
                continue
    s, notes = pipeline.stack_file(f, settings, job)
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        name = pipeline.free_stem(keep, f.stem)
        pipeline.save_project(keep / f"{name}{pipeline.PROJECT}", s, recipe, [f], extra={"tile_key": key, "notes": notes})
    return s, recipe, notes

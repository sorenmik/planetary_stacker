"""Spots and craters held still over a series of pictures of the Sun or the Moon (task M8).

`register_series` tells for every picture where each px of the steady picture is in it. The steady picture is one of them (the
middle one).

* The Sun with its edge in the picture: the disk is laid on the disk, and the surface is turned back as the Sun turns
  (rotation.py), so that a spot stays where it is although it moves by some px an hour. Where the axis lies comes from the time
  and from where north is. When north is not known it is found from the way the spots move, if the series is long enough to show
  it.
* The Moon, or a part of the Sun: neighbours in time are laid on each other by what they show.
* Then, for both: small patches of every picture are compared with those of its neighbours in time, near and far, and with the
  steady picture. One solution for all of them (shift, turn, scale) keeps small errors from adding up. What is left and changes
  slowly over the picture (the air, the Moon's slow wobble) is bent away.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..jobs import Job
from ..model import Stack
from ..mosaic.place import Bend, Look, Pair, Place, _agree, _bends, _features, _helps, _recognise, apart, compare, look_at
from . import light
from .limb import Circle, find_circle
from .rotation import Axis, axis_at, degrees_a_day, turned

SIDE = 1100  # px: the pictures are compared at most this large
STEPS = (1, 2, 4, 8, 16)  # each picture is compared with those so many after it
SHOWS_AXIS = 2.5  # px: the middle of the disk must have moved so far before the axis is looked for in the pictures
EVERY = 16  # px: the mapping is worked out at every so manyth px, and drawn out between them


@dataclass
class DiskView:
    """How a picture looks at the Sun's disk (as rotation.py wants it)."""

    cx: float
    cy: float
    radius: float
    axis: Axis
    days: float


@dataclass
class Warp:
    """Where the px of the steady picture are in one picture of the series."""

    size: tuple[int, int]  # (w, h) of that picture
    fix: np.ndarray  # 2x3: px of the steady picture -> px of the steady picture as the model below has it
    model: tuple[DiskView, DiskView] | np.ndarray  # the Sun turned from the first view to the second, or a 2x3
    bend: Bend | None = None
    how: str = "patches"  # "rotation" (the Sun turned back), "patches", "" (it could not be placed: leave it out)
    apart_px: float = 0.0  # the same place in this picture and its neighbours: how far apart, usually
    note: str = ""

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if self.bend is not None:
            dx, dy = self.bend.at(x, y)
            x, y = x - dx, y - dy
        m = self.fix
        x, y = m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        if isinstance(self.model, np.ndarray):
            m = self.model
            return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        x, y, _ = turned(x, y, *self.model)
        return x, y

    def maps(self, x0: int, y0: int, w: int, h: int, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """For cv2.remap: a piece of the steady picture (w x h px, each `step` px of it) taken from this one."""
        k = EVERY if step == 1 and min(w, h) > 4 * EVERY and isinstance(self.model, np.ndarray) else 1
        gx, gy = np.meshgrid(np.arange(-1, (w - 1) // k + 3), np.arange(-1, (h - 1) // k + 3))
        mx, my = self.at(x0 + gx * k * step, y0 + gy * k * step)
        if k == 1:
            return mx[1:h + 1, 1:w + 1].astype(np.float32), my[1:h + 1, 1:w + 1].astype(np.float32)
        m = np.array([[1 / k, 0, 1], [0, 1 / k, 1]])
        return tuple(cv2.warpAffine(a.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                     for a in (mx, my))

    def apply(self, image: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
        """The picture as the steady one would show it; black where it does not reach. size: (w, h), if not that of this
        picture."""
        w, h = size or self.size
        mx, my = self.maps(0, 0, w, h)
        return cv2.remap(np.asarray(image, np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class Series(list):
    """The warps, one for each stack in the order given, and what was found on the way."""

    ref: int = 0
    axis: Axis | None = None  # of the steady picture, when the Sun was turned back
    axis_from: str = ""  # "north" | "spots" | ""
    apart_px: float = 0.0
    notes: list[str]

    def __init__(self, warps=()):
        super().__init__(warps)
        self.notes = []


def register_series(stacks: Sequence[Stack], job: Job | None = None, ref: int | None = None, bend: bool = True,
                    workers: int = 4) -> Series:
    """stacks: any order. ref: the one the others are laid on; None: the one in the middle of the time. Where the Sun's edge is
    measured wrong on it, the nearest one takes its place."""
    job, n = job or Job(), len(stacks)
    if n == 0:
        return Series()
    time = np.array([s.time if s.time is not None else np.nan for s in stacks], float)
    if not np.isfinite(time).all():
        time = np.arange(n, dtype=float)
        timed = False
    else:
        timed = n > 1 and float(np.ptp(time)) > 0
    order = np.argsort(time, kind="stable")
    if ref is None:
        ref = int(order[n // 2])
    job.step(0.0, "Looking at the pictures")
    looks = [look_at(s) for s in stacks]
    sun = stacks[ref].meta.get_value("object") == "sun"
    circles: list[Circle | None] = [None] * n
    if sun:
        with ThreadPoolExecutor(workers) as pool:
            for k, c in enumerate(pool.map(lambda v: find_circle(v.lum), looks)):
                circles[k] = c
                job.step(0.2 * (k + 1) / n)
    out = Series()
    disks = sum(c is not None for c in circles)
    by_disk = sun and circles[ref] is not None and disks >= max(2, 0.7 * n)
    if by_disk:  # (one telescope: a radius far from the others is a wrong fit)
        radius = float(np.median([c.radius for c in circles if c is not None]))
        circles = [c if c is not None and abs(c.radius / radius - 1) <= 0.02 else None for c in circles]
        right = [int(k) for k in order if circles[k] is not None]
        if circles[ref] is None and right:
            ref = min(right, key=lambda k: abs(time[k] - time[ref]))
        by_disk = bool(right)
    size = looks[ref].size
    if by_disk:
        warps = _by_the_disk(stacks, looks, circles, time, timed, order, ref, out, job.part(0.2, 0.55), workers)
    else:
        circles = [None] * n
        warps = _by_neighbours(looks, order, ref, out, job.part(0.2, 0.55), workers)
    if n > 1:
        _exact(warps, looks, circles, order, ref, size, bend, out, job.part(0.55, 1.0), workers)
    lost = [w for w in warps if not w.how]
    if no_edge := sum(bool(w.note) for w in lost):
        out.notes.append(f"{no_edge} of {n} pictures are left out: the Sun's edge was not found on them, or measured wrong.")
    if len(lost) > no_edge:
        out.notes.append(f"{len(lost) - no_edge} of {n} pictures could not be laid on the others: they show nothing that is in "
                         "both.")
    out.ref = ref
    out.extend(warps)
    job.step(1.0)
    return out


# --- first places -------------------------------------------------------------------------------------------------------------


def _by_the_disk(stacks, looks, circles, time, timed, order, ref, out: Series, job: Job, workers: int) -> list[Warp]:
    n = len(stacks)
    c0 = circles[ref]
    days = (time - time[ref]) / 86400 if timed else np.zeros(n)
    mirrored = bool(stacks[ref].meta.get_value("mirrored"))
    north = [s.meta.get_value("north_deg") if s.meta.source("north_deg") not in (None, "assumed") else None for s in stacks]
    # how far each picture is turned against the steady one: told, or seen on the disk
    turns = np.zeros(n)
    if all(v is not None for v in north):
        turns = np.array([_near(north[k] - north[ref]) for k in range(n)])
    else:
        strips = [None if c is None else _strip(v, c) for v, c in zip(looks, circles)]
        at = {int(order[0]): 0.0}
        for a, b in zip(order[:-1], order[1:]):
            at[int(b)] = at[int(a)] + _turn_between(strips[a], strips[b])
        turns = np.array([at[k] - at[ref] for k in range(n)])
    job.step(0.4)
    axis, b0 = None, 0.0
    if timed:
        pa, b0 = axis_at(float(time[ref]))
        if north[ref] is not None:
            axis = Axis((north[ref] + (pa if mirrored else -pa)) % 360, b0, mirrored)
            out.axis_from = "north"
    still = Axis(0.0, 0.0, mirrored)

    def warps(axis: Axis | None) -> list[Warp]:
        w = []
        for k, c in enumerate(circles):
            if c is None:
                w.append(Warp(looks[k].size, np.eye(2, 3), np.eye(2, 3), how="", note="The Sun's edge was not found"))
                continue
            a = axis or still
            here = DiskView(c0.cx, c0.cy, c0.radius, a, 0.0)
            there = DiskView(c.cx, c.cy, c.radius, replace(a, pole_deg=a.pole_deg + float(turns[k])),
                             float(days[k]) if axis else 0.0)
            w.append(Warp(looks[k].size, np.eye(2, 3), (here, there), how="rotation"))
        return w
    moved = math.radians(float(np.ptp(days)) * degrees_a_day(0.2)) * c0.radius
    if axis is None and timed and moved > SHOWS_AXIS:
        axis = _axis_from_spots(warps(None), looks, circles, days, order, ref, b0, mirrored, moved, workers)
        out.axis_from = "spots" if axis is not None else ""
    if axis is None and timed and moved > 1:
        out.notes.append("Where the Sun's axis points is not known (north is missing), so its turning is only followed as far "
                         "as the patches show it.")
    out.axis = axis
    job.step(1.0)
    return warps(axis)


def _near(deg: float) -> float:
    return (deg + 180) % 360 - 180


def _strip(v: Look, c: Circle, wide: int = 2048, rows: int = 160) -> np.ndarray:
    """The disk unrolled around its centre: a turn becomes a shift along x."""
    t = np.arange(wide) * 2 * math.pi / wide
    r = np.linspace(0.25, 0.93, rows)[:, None] * c.radius
    k = max(1.0, c.radius / 330)
    lum = cv2.GaussianBlur(v.lum, (0, 0), 0.6 * k)
    s = cv2.remap(lum, (c.cx + r * np.cos(t)).astype(np.float32), (c.cy + r * np.sin(t)).astype(np.float32), cv2.INTER_LINEAR,
                  borderValue=0)
    s = s / np.maximum(np.median(s, axis=1, keepdims=True), 1e-6)
    s = np.hstack([s[:, -100:], s, s[:, :100]])
    s = (cv2.GaussianBlur(s, (0, 0), 1.5) - cv2.GaussianBlur(s, (0, 0), 20))[:, 100:-100]
    return np.clip(s, *np.percentile(s, [0.5, 99.5]))


def _turn_between(a: np.ndarray | None, b: np.ndarray | None, most: float = 25.0) -> float:
    """How far b is turned clockwise against a, degrees."""
    if a is None or b is None:
        return 0.0
    n = a.shape[1]
    f = np.fft.irfft((np.conj(np.fft.rfft(a, axis=1)) * np.fft.rfft(b, axis=1)).sum(axis=0), n)
    lag = np.arange(n)
    lag = np.where(lag > n // 2, lag - n, lag)
    f = np.where(np.abs(lag) * 360 / n <= most, f, -np.inf)
    i = int(np.argmax(f))
    p, q, r = f[i - 1], f[i], f[(i + 1) % n]
    d = 0.5 * (p - r) / (p - 2 * q + r) if np.isfinite(p + r) and p - 2 * q + r < 0 else 0.0
    if q < 0.08 * math.sqrt(float((a * a).sum()) * float((b * b).sum())):  # nothing on the disk that both show
        return 0.0
    return float((lag[i] + d) * 360 / n)


def _axis_from_spots(warps, looks, circles, days, order, ref, b0: float, mirrored: bool, moved: float,
                     workers: int) -> Axis | None:
    """The axis from the way the surface moves between pictures some time apart: every place of a turning ball moves by (axis x
    place), so the axis follows from many patches by least squares. Good to about 1 degree (0.9 rms, 2.1 at most on 15 made-up
    series of 2 to 6 hours); the patches compared afterwards take up what that leaves."""
    n = len(order)
    apart_ = [(int(order[i]), int(order[j])) for i in range(n) for j in range(i + 1, n)
              if 0.45 * moved <= abs(days[order[j]] - days[order[i]]) / max(np.ptp(days), 1e-9) * moved
              <= max(12.0, 0.5 * moved)]
    if not apart_:
        return None
    pick = [apart_[i] for i in np.unique(np.linspace(0, len(apart_) - 1, min(12, len(apart_))).astype(int))]
    c0 = circles[ref]
    k = min(1.0, SIDE / (2 * c0.radius))
    seen: dict[int, Look] = {}
    for i in {i for p in pick for i in p}:
        seen[i] = _laid(warps[i], looks[i], circles[ref], looks[ref].size, k)
    whole = Place(np.array([[1.0, 0, 0], [0, 1, 0]]), next(iter(seen.values())).size)
    with ThreadPoolExecutor(workers) as pool:
        pairs = list(pool.map(lambda t: compare(seen[t[0]], seen[t[1]], whole, whole, *t, 14.0), pick))
    rows, rhs = [], []
    pairs = [p for p in pairs if p is not None and len(p.p) >= 12]
    m = len(pairs)
    if not m:
        return None
    for c, p in enumerate(pairs):
        x, y = (p.p[:, 0] / k - c0.cx) / c0.radius, (p.p[:, 1] / k - c0.cy) / c0.radius
        q = np.hypot(x, y)
        on = q < 0.9
        z = np.sqrt(np.clip(1 - q**2, 0, 1))[on]
        rate = np.radians(degrees_a_day(np.zeros(1)))[0] * (days[p.j] - days[p.i]) * np.sqrt(np.clip(1 - 0.25 * z**2, 0.9, 1))
        d = (p.q - p.p)[on] / k / c0.radius
        x, y = x[on], y[on]
        # unknown: the west direction (2 numbers, the same for all pairs), and for each pair a shift and a turn
        own = np.zeros((len(x), 2, 3 * m))
        own[:, 0, 3 * c], own[:, 1, 3 * c + 1] = 1, 1
        own[:, 0, 3 * c + 2], own[:, 1, 3 * c + 2] = -y, x
        west = np.zeros((len(x), 2, 2))
        west[:, 0, 0] = west[:, 1, 1] = rate * z
        rows.append(np.concatenate([west, own], axis=2).reshape(-1, 2 + 3 * m))
        rhs.append(d.reshape(-1))
    a, b = np.vstack(rows), np.concatenate(rhs)
    w = np.ones(len(b))
    for _ in range(15):
        s = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        r = (b - a @ s).reshape(-1, 2)
        e = np.hypot(*r.T)
        w = np.repeat(1 / (1 + (e / max(1e-6, 1.5 * float(np.median(e)))) ** 2), 2)
    size = float(np.hypot(*s[:2]))
    if not 0.6 < size / math.cos(math.radians(b0)) < 1.5:  # it does not move as the Sun turns
        return None
    west = math.degrees(math.atan2(s[1], s[0]))  # clockwise from right
    return Axis((west + 180 if mirrored else west) % 360, b0, mirrored)


def _by_neighbours(looks, order, ref, out: Series, job: Job, workers: int) -> list[Warp]:
    """Each picture on the one before it by what both show (craters, spots); where nothing is recognised, by their best match as
    a whole."""
    n = len(looks)
    with ThreadPoolExecutor(workers) as pool:
        feats = list(pool.map(_features, looks))
        job.step(0.6)
        near = list(zip(order[:-1], order[1:]))
        got = list(pool.map(lambda t: _recognise(feats[t[0]], feats[t[1]]), near))
        got = [r[2] if r is not None else _as_a_whole(looks[a], looks[b]) for r, (a, b) in zip(got, near)]
    place: dict[int, np.ndarray] = {int(order[0]): np.eye(3)}  # px of a picture -> px of the first one; a gap starts anew
    group = {int(order[0]): 0}
    for (a, b), m in zip(near, got):
        a, b = int(a), int(b)
        if m is None:  # tried against one more before giving up
            place[b], group[b] = np.eye(3), group[a] + 1
        else:
            place[b], group[b] = place[a] @ np.vstack([m, [0, 0, 1]]), group[a]
    warps = []
    for k in range(n):
        m = np.linalg.inv(place[k]) @ place[ref]
        same = group[k] == group[ref]
        warps.append(Warp(looks[k].size, np.eye(2, 3), m[:2], how="patches" if same else "",
                          note="" if same else "It shows nothing that the others show"))
    job.step(1.0)
    return warps


def _as_a_whole(a: Look, b: Look) -> np.ndarray | None:
    if a.size != b.size:
        return None
    w, h = a.size
    k = min(1.0, 512 / max(w, h))
    p, q = (cv2.resize(v.lum, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for v in (a, b))
    p, q = (cv2.GaussianBlur(v, (0, 0), 1.0) - cv2.GaussianBlur(v, (0, 0), 10) for v in (p, q))
    (dx, dy), sure = cv2.phaseCorrelate(p, q, cv2.createHanningWindow((p.shape[1], p.shape[0]), cv2.CV_32F))
    return np.array([[1, 0, -dx / k], [0, 1, -dy / k]]) if sure > 0.12 else None


# --- the exact ones -----------------------------------------------------------------------------------------------------------


def _laid(w: Warp, v: Look, disk: Circle | None, size: tuple[int, int], k: float) -> Look:
    """The picture as the steady one shows it, made k times as large, without the disk's own shading."""
    n = (max(8, round(size[0] * k)), max(8, round(size[1] * k)))
    lum = v.lum
    mx, my = w.maps(0, 0, n[0], n[1], 1 / k) if k < 1 else w.maps(0, 0, *n)
    if k < 1:
        lum = cv2.GaussianBlur(lum, (0, 0), 0.45 / k)
    lum = cv2.remap(lum, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ok = cv2.remap(v.valid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if disk is not None:
        c = Circle(disk.cx * k, disk.cy * k, disk.radius * k, disk.arc_deg)
        d = c.distance(lum.shape)
        lum = np.where(d < 1, lum / np.maximum(light.profile(lum, c, d).at(np.minimum(d, 0.97)), 1e-6), 1).astype(np.float32)
        ok = np.where(d < 0.95, ok, 0).astype(np.uint8)
        noise = v.noise * max(k, 0.3) / max(1e-6, float(np.percentile(v.lum, 90)))
    else:
        noise = v.noise * max(k, 0.3)
    return Look(lum, ok, noise)


def _exact(warps: list[Warp], looks, circles, order, ref, size, bend: bool, out: Series, job: Job, workers: int) -> None:
    n = len(warps)
    k = min(1.0, SIDE / max(size))
    disk = circles[ref]
    on = [int(i) for i in order if warps[i].how]
    todo = {(on[a], on[a + s]) for s in STEPS for a in range(len(on) - s)}
    todo |= {(min(i, ref, key=on.index), max(i, ref, key=on.index)) for i in on if i != ref}
    todo = sorted(todo)
    if not todo:
        return
    rounds = (6.0, 2.0)
    pairs: list[Pair] = []
    places: list[Place | None] = []
    with ThreadPoolExecutor(workers) as pool:
        for r, search in enumerate(rounds):
            laid = dict(zip(on, pool.map(lambda i: _laid(warps[i], looks[i], disk, size, k), on)))
            whole = Place(np.array([[1.0, 0, 0], [0, 1, 0]]), laid[ref].size)
            pairs = []
            for c, p in enumerate(pool.map(lambda t: compare(laid[t[0]], laid[t[1]], whole, whole, *t, search, most=200),
                                           todo)):
                if p is not None and len(p.p) >= 6:
                    pairs.append(p)
                job.step(0.95 * (r + (c + 1) / len(todo)) / len(rounds), "Comparing the pictures")
            linked = {ref}
            for _ in range(n):
                linked |= {i for p in pairs if p.i in linked or p.j in linked for i in (p.i, p.j)}
            start = [np.array([[1.0, 0, 0], [0, 1, 0]]) if i in linked else None for i in range(n)]
            m = _agree(pairs, [whole.size] * n, start, ref, spread=(1.0, 0.3)[r], limit=(4.0, 2.0)[r])
            for i in on:
                if m[i] is None:
                    if warps[i].how == "patches":
                        warps[i].note = "Only roughly placed: too little detail to compare"
                    continue
                # (m: px of the small laid picture -> px of the small steady one)
                g = np.vstack([m[i], [0, 0, 1]])
                s = np.diag([k, k, 1.0])
                back = np.linalg.inv(s) @ np.linalg.inv(g) @ s
                warps[i].fix = (np.vstack([warps[i].fix, [0, 0, 1]]) @ back)[:2]
            places = [Place(m[i], whole.size) if m[i] is not None else None for i in range(n)]
        if bend and sum(len(p.p) for p in pairs if p.used) >= 60 and _helps(pairs, places):
            for i, b in enumerate(_bends(pairs, places)):
                if b is not None and places[i] is not None:
                    warps[i].bend = Bend(b.x0 / k, b.y0 / k, b.grid / k, b.cell / k)
                    places[i] = Place(places[i].matrix, places[i].size, b)
            held = warps[ref].bend  # the steady picture stays as it is: the others take over its part of the bending
            if held is not None:
                for i in on:
                    if i != ref and warps[i].bend is not None:
                        warps[i].bend = _less(warps[i].bend, held)
                warps[ref].bend = None
    d = {i: [] for i in on}
    for p in pairs:
        if p.used and places[p.i] is not None and places[p.j] is not None:
            a = float(np.median(apart(p, places))) / k
            d[p.i].append(a)
            d[p.j].append(a)
    for i, v in d.items():
        warps[i].apart_px = float(np.median(v)) if v else 0.0
    every = [a for v in d.values() for a in v]
    out.apart_px = float(np.median(every)) if every else 0.0


def _less(b: Bend, held: Bend) -> Bend:
    gh, gw = b.grid.shape[:2]
    x, y = np.meshgrid(b.x0 + np.arange(gw) * b.cell, b.y0 + np.arange(gh) * b.cell)
    dx, dy = held.at(x, y)
    return Bend(b.x0, b.y0, (b.grid - np.stack([dx, dy], axis=-1)).astype(np.float32), b.cell)

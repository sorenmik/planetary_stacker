"""The same ground equally bright in every tile: clouds and haze, stray light and uneven light evened out.

What two tiles show of the same ground must be equal. Each tile gets a factor (thin cloud, the Moon's height) with a slope
across the tile, and a stray light with a slope, added; and all tiles share one pattern that is fixed to the camera (what the
flat left over: darker corners). All of them are found together from all the overlaps, on the picture made much smaller. What
the overlaps cannot tell (all tiles brighter toward the same side, say) stays as it is: every correction is held at "none"
unless the overlaps ask for it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..jobs import Job
from .place import Place

# How far a correction is likely to be from none (one sigma), as part of the brightness; stray light as part of the brightest
# ground. A slope that all tiles share looks in the overlaps exactly like tiles that get brighter step by step: these numbers
# decide between the two, so the slopes are held much tighter than the factors. Measured on five made-up mosaics: the slow error
# over the whole Moon is 1.6 % (rms) with these, 6.4 % with 0.15 and 0.01; the seams are the same.
FACTOR, SLOPE, STRAY, STRAY_SLOPE = 0.06, 0.003, 0.01, 0.005
SHARED = (0.003, 0.003, 0.04, 0.04, 0.04, 0.01, 0.01, 0.04)

SKY = 0.04  # what is darker than this part of the brightest ground can be the sky
# A tile with less than this part of its neighbour's light on the same ground shows nothing (thick cloud, the cap): no factor
# makes the two equal, and asked to, the fit darkens all the other tiles instead. It is left out of the comparison.
NOTHING = 0.08


def _slopes(u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    return [u, v]


def _shared(u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    """The pattern fixed to the camera: smooth, up to the 4th degree."""
    r2 = u * u + v * v
    return [u, v, u * u, u * v, v * v, u * r2, v * r2, r2 * r2]


@dataclass
class Light:
    """The correction of one tile and colour: light = (picture - black) * factor + stray, both smooth over the tile."""

    factor: np.ndarray  # 1, u, v, then the shared pattern
    stray: np.ndarray  # 1, u, v
    black: float = 0.0

    def apply(self, pic: np.ndarray, mx: np.ndarray, my: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """pic: what was sampled at the tile px (mx, my)."""
        f, s = self.at(mx, my, size)
        return (pic - np.float32(self.black)) * f + s

    def at(self, mx: np.ndarray, my: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        w, h = size
        u, v = mx * np.float32(2 / (w - 1)) - 1, my * np.float32(2 / (h - 1)) - 1
        r2 = u * u + v * v
        a, c = [np.float32(t) for t in self.factor], [np.float32(t) for t in self.stray]
        f = (a[0] + (a[1] + a[3] + a[8] * r2) * u + (a[2] + a[4] + a[9] * r2) * v + a[5] * u * u + a[6] * u * v + a[7] * v * v
             + a[10] * r2 * r2)
        return f, c[0] + c[1] * u + c[2] * v

    def to_json(self) -> dict:
        return {"factor": np.round(self.factor, 5).tolist(), "stray": np.round(self.stray, 6).tolist(), "black": self.black}

    @classmethod
    def none(cls, black: float = 0.0) -> Light:
        return cls(np.r_[1.0, np.zeros(10)], np.zeros(3), black)


@dataclass
class Evened:
    lights: list[list[Light]]  # of each tile, of each colour
    before: float  # how much overlapping tiles differed in brightness (median, part of the brightness)
    after: float
    clear: list[float]  # each tile's brightness against the usual one (1): thin cloud


def even_out(pictures: Sequence[np.ndarray], blacks: Sequence, places: Sequence[Place | None], valids: Sequence[np.ndarray],
             job: Job | None = None, enabled: bool = True, cell: int | None = None) -> Evened:
    """pictures: linear, (h, w) or (h, w, 3); blacks: the sky's level of each. The sky is taken out in any case (it becomes
    0)."""
    job = job or Job()
    n = len(pictures)
    colours = pictures[0].shape[2] if pictures[0].ndim == 3 else 1
    level = [np.broadcast_to(np.asarray(b, np.float64), (colours,)) for b in blacks]
    none = [[Light.none(float(level[k][c])) for c in range(colours)] for k in range(n)]
    on = [k for k in range(n) if places[k] is not None]
    if len(on) < 2:
        return Evened(none, 0.0, 0.0, [1.0] * n)
    boxes = {k: places[k].box() for k in on}
    x0, y0 = min(b[0] for b in boxes.values()), min(b[1] for b in boxes.values())
    side = max(max(b[2] for b in boxes.values()) - x0, max(b[3] for b in boxes.values()) - y0)
    cell = cell or int(np.clip(min(min(places[k].size) for k in on) // 40, 8, 32))
    job.step(0.0, "Comparing the light of the tiles")
    seen = {}
    for c, k in enumerate(on):
        seen[k] = _small(pictures[k], valids[k], places[k], cell, x0, y0)
        job.step(0.7 * (c + 1) / len(on))
    lights = [list(row) for row in none]
    before, after = [], []
    clear = np.ones((n, colours))
    dark: dict[int, float] = {}
    for c in range(colours):
        eqs = _equations(seen, on, places, [lv[c] for lv in level], c, cell, dark)
        if not eqs:
            continue
        before += [e.apart(None) for e in eqs]
        if enabled:
            groups = _groups(eqs, len(on))
            x = _solve(eqs, on, [_sky(seen[k], c, level[k][c], eqs[0].top) for k in on], groups)
            usual = _as_usual(x, groups)
            for a, k in enumerate(on):
                lights[k][c] = Light(usual[a] * np.r_[1 + x[a, 0], x[a, 1:3], x[-1, :8]], usual[a] * x[a, 8:11] * eqs[0].top,
                                     float(level[k][c]))
                clear[k, c] = 1 / max(0.05, usual[a] * (1 + x[a, 0]))
            after += [usual[e.a] * e.apart(x) for e in eqs]
        else:
            after = before
    job.step(1.0)
    med = lambda a: float(np.median(np.concatenate(a))) if a else 0.0  # noqa: E731
    cl = clear.mean(axis=1)
    cl = cl / np.median(cl[on])
    for k, part in dark.items():
        cl[k] = min(cl[k], part)
    return Evened(lights, med(before), med(after), [float(v) for v in cl])


def _small(pic: np.ndarray, valid: np.ndarray, place: Place, cell: int, x0: int, y0: int) -> tuple:
    """The tile on a grid of `cell` px: (values, spread within the cell, u, v, column, row of the grid's corner), nan where not
    valid."""
    bx0, by0, bx1, by1 = place.box()
    c0, r0 = (bx0 - x0) // cell, (by0 - y0) // cell
    c1, r1 = -((x0 - bx1) // cell), -((y0 - by1) // cell)
    w, h = c1 - c0, r1 - r0
    mx, my = place.maps(x0 + c0 * cell, y0 + r0 * cell, w, h, cell)  # (the middle of each cell)
    ok = cv2.erode((valid > 0).astype(np.uint8), np.ones((cell + 5, cell + 5), np.uint8), borderValue=0)
    ok = cv2.remap(ok, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    p = np.ascontiguousarray(pic, np.float32)
    mean = cv2.blur(p, (cell, cell))
    slow = cv2.blur(mean, (cell, cell))
    rough = cv2.blur(np.abs(mean - slow), (cell, cell))  # how steeply the brightness changes here
    a, s = (cv2.remap(t, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t in (mean, rough))
    pw, ph = place.size
    return a, s, ok, mx * (2 / (pw - 1)) - 1, my * (2 / (ph - 1)) - 1, c0, r0


@dataclass
class _Equations:
    a: int  # place in the list of tiles that are on
    b: int
    pa: np.ndarray  # brightness, sky taken out
    pb: np.ndarray
    ca: np.ndarray  # u, v
    cb: np.ndarray
    sure: np.ndarray  # 1 / sigma
    top: float

    def rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """d(light a - light b) / d(own corrections of a, of b: factor, slopes / stray and slopes) and of the shared pattern."""
        def own(p, uv):
            u, v = uv
            o = np.ones_like(p) * self.top
            return np.column_stack([p, p * u, p * v, o, o * u, o * v])
        sh = np.column_stack([self.pa * f - self.pb * g for f, g in zip(_shared(*self.ca), _shared(*self.cb))])
        return own(self.pa, self.ca), -own(self.pb, self.cb), sh

    def apart(self, x: np.ndarray | None) -> np.ndarray:
        d, m = self.pa - self.pb, 0.5 * (self.pa + self.pb)
        if x is not None:
            ra, rb, sh = self.rows()
            pick = [0, 1, 2, 8, 9, 10]
            d = d + ra @ x[self.a, pick] + rb @ x[self.b, pick] + sh @ x[-1, :8]
        on = m > 0.1 * self.top
        return np.abs(d[on]) / m[on]


def _equations(seen: dict, on: list[int], places, blacks: list[float], c: int, cell: int,
               dark: dict[int, float] | None = None) -> list[_Equations]:
    """dark: filled with the tiles that show nothing where a neighbour shows lit ground (tile -> its part of the light)."""
    tops = [np.percentile(seen[k][0][..., c][seen[k][2]] if seen[k][0].ndim == 3 else seen[k][0][seen[k][2]], 99)
            for k in on if seen[k][2].any()]
    if not tops:
        return []
    top = max(1e-6, float(np.median(tops)) - float(np.median(blacks)))
    out = []
    for a in range(len(on)):
        for b in range(a + 1, len(on)):
            sa, sb = seen[on[a]], seen[on[b]]
            c0, r0 = max(sa[5], sb[5]), max(sa[6], sb[6])
            c1 = min(sa[5] + sa[2].shape[1], sb[5] + sb[2].shape[1])
            r1 = min(sa[6] + sa[2].shape[0], sb[6] + sb[2].shape[0])
            if c1 <= c0 or r1 <= r0:
                continue
            ia = (slice(r0 - sa[6], r1 - sa[6]), slice(c0 - sa[5], c1 - sa[5]))
            ib = (slice(r0 - sb[6], r1 - sb[6]), slice(c0 - sb[5], c1 - sb[5]))
            both = sa[2][ia] & sb[2][ib]
            if both.sum() < 6:
                continue
            get = lambda s, i, k: (s[k][i][..., c] if s[k].ndim == 3 else s[k][i])[both].astype(np.float64)  # noqa: E731
            pa, pb = get(sa, ia, 0) - blacks[on[a]], get(sb, ib, 0) - blacks[on[b]]
            lit = np.maximum(pa, pb) > 0.1 * top
            la, lb = (max(0.0, float(p[lit].sum())) for p in (pa, pb)) if lit.sum() >= 6 else (1.0, 1.0)
            if min(la, lb) < NOTHING * max(la, lb):
                if dark is not None:
                    k = on[a] if la < lb else on[b]
                    dark[k] = min(dark.get(k, 1.0), min(la, lb) / max(la, lb))
                continue
            steep = np.maximum(get(sa, ia, 1), get(sb, ib, 1))
            sigma = np.sqrt((0.004 * 0.5 * np.abs(pa + pb)) ** 2 + (0.0015 * top) ** 2 + (0.1 * steep) ** 2)
            out.append(_Equations(a, b, pa, pb, (sa[3][ia][both].astype(float), sa[4][ia][both].astype(float)),
                                  (sb[3][ib][both].astype(float), sb[4][ib][both].astype(float)), 1 / sigma, top))
    return out


def _sky(s: tuple, c: int, black: float, top: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(brightness, u, v) where a tile shows the sky or the night side: dark, even, and not just a few places. None: it does
    not."""
    v = (s[0][..., c] if s[0].ndim == 3 else s[0]) - black
    on = s[2]
    if on.sum() < 30:
        return None
    low = float(np.percentile(v[on], 1.5))
    if low > SKY * top:
        return None
    dark = on & (v < low + 0.01 * top)
    if dark.sum() < 0.03 * on.sum():
        return None
    return v[dark].astype(np.float64), s[3][dark].astype(np.float64), s[4][dark].astype(np.float64)


def _groups(eqs: list[_Equations], n: int) -> list[np.ndarray]:
    """The tiles that lit ground joins to each other. A row that was not recorded leaves two groups, and nothing tells how bright
    one is against the other."""
    of = np.arange(n)
    for e in eqs:
        if (np.maximum(e.pa, e.pb) > 0.1 * e.top).sum() >= 6:
            of[of == of[e.b]] = of[e.a]
    return [np.flatnonzero(of == g) for g in np.unique(of)]


def _solve(eqs: list[_Equations], on: list[int], skies: list, groups: list[np.ndarray], rounds: int = 8) -> np.ndarray:
    """x[a] = (factor - 1, slopes, -, stray, slopes) of each tile; the last row: the shared pattern. skies: what must become
    0."""
    n = len(on)
    size = 6 * n + 8
    prior = np.r_[np.tile(1 / np.array([FACTOR, SLOPE, SLOPE, STRAY, STRAY_SLOPE, STRAY_SLOPE]) ** 2, n),
                  1 / np.array(SHARED) ** 2]
    x = np.zeros(size)
    data = [(e, *e.rows()) for e in eqs]
    for _ in range(rounds):
        # (a tile behind clouds is far from the others and is not held)
        own = x[:6 * n:6] - np.median(x[:6 * n:6])
        hold = prior.copy()
        hold[:6 * n:6] /= (1 + (own / (2.5 * FACTOR)) ** 2) ** 2
        a, b = np.diag(hold), np.zeros(size)
        # the mean factor of each group is 1: else darker tiles would always fit a little better (with one mean for all, one group
        # became black and the other made up for it)
        for g in groups:
            a[np.ix_(6 * g, 6 * g)] += 1e6 / len(g)
        for e, ra, rb, sh in data:
            ia, ib, isx = np.arange(6 * e.a, 6 * e.a + 6), np.arange(6 * e.b, 6 * e.b + 6), np.arange(6 * n, size)
            idx = np.concatenate([ia, ib, isx])
            j = np.concatenate([ra, rb, sh], axis=1)
            d0 = e.pa - e.pb
            res = (d0 + j @ x[idx]) * e.sure
            # cells next to each other tell nearly the same: 200 of an overlap count in full
            w = e.sure**2 / (1 + (res / 2.5) ** 2) * min(1.0, 200 / len(d0))
            a[np.ix_(idx, idx)] += (j * w[:, None]).T @ j
            b[idx] -= (j * w[:, None]).T @ d0
        for k, sky in enumerate(skies):
            if sky is None:
                continue
            p, u, v = sky
            o = np.full_like(p, eqs[0].top)
            j = np.column_stack([p, p * u, p * v, o, o * u, o * v])
            idx = np.arange(6 * k, 6 * k + 6)
            res = (p + j @ x[idx]) / (0.002 * eqs[0].top)
            w = 1 / (0.002 * eqs[0].top) ** 2 / (1 + (res / 2.5) ** 2) * min(1.0, 100 / len(p))
            a[np.ix_(idx, idx)] += (j * w[:, None]).T @ j
            b[idx] -= (j * w[:, None]).T @ p
        x = np.linalg.solve(a, b)
    out = np.zeros((n + 1, 11))
    own = x[:6 * n].reshape(n, 6)
    out[:n, 0:3], out[:n, 8:11], out[-1, :8] = own[:, :3], own[:, 3:], x[6 * n:]
    return out


def _as_usual(x: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """What each tile's light is taken times, so that the usual tile of its group keeps its brightness (one behind thick clouds has
    pulled the mean)."""
    out = np.ones(len(x) - 1)
    for g in groups:
        out[g] = 1 / max(0.1, 1 + float(np.median(x[g, 0])))
    return out

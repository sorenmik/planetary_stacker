"""One picture out of the placed tiles: where each tile is used, and the soft change from one to the next.

**Seams.** Each new tile takes over from the others along the line where the two pictures differ least: the smallest cut, found
as in Chan, Esedoglu and Nikolova 2006, "Algorithms for finding global minimizers of image segmentation and denoising models"
(SIAM J. Appl. Math. 66, 1632), with the steps of Chambolle and Pock 2011 (J. Math. Imaging Vis. 40, 120). The sharper tile of
two gets more of the overlap.

**Blending** by detail size (Burt and Adelson 1983, "A multiresolution spline with application to image mosaics", ACM Trans.
Graphics 2, 217): slow changes of the brightness are spread wide, fine detail changes within a few px.

Everything is done in blocks of the finished picture, so that a whole Moon fits into the memory; the two halves of the stacks go
exactly the same way as the stack.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from ..jobs import Job
from .light import Light
from .place import Place, bandpass

SEAM_CELL = 8  # px of the mosaic: how finely the seams are laid
SOFT = 10.0  # px (sigma): how fast the finest detail changes from one tile to the next
BLOCK = 1024
ROOM = 7  # steps of a px, for distances kept in a byte


@dataclass
class Source:
    """A placed tile: its pictures, all of one shape, and what to do with them."""

    image: np.ndarray
    halves: tuple[np.ndarray, np.ndarray]
    weight: np.ndarray
    place: Place
    lights: list[Light]
    prefer: float = 0.0  # more: used rather than the others (in units of `sharper`)
    noise: float = 0.0  # of the band-passed brightness

    def cut(self, pic: np.ndarray, mx: np.ndarray, my: np.ndarray, light: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """`pic` (one of the pictures) sampled at the tile px (mx, my), its light evened out."""
        out = cv2.remap(np.asarray(pic), mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if out.ndim == 2:
            return (out - np.float32(self.lights[0].black)) * light[0][0] + light[0][1]
        for c in range(out.shape[2]):
            out[..., c] = (out[..., c] - np.float32(self.lights[c].black)) * light[c][0] + light[c][1]
        return out

    def light_at(self, mx: np.ndarray, my: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        return [t.at(mx, my, self.place.size) for t in self.lights]

    def valid_at(self, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
        """0..: how far (px, at most 36) inside the tile's good part a place is. 0: not in it."""
        return (cv2.remap(self.room(), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                / np.float32(ROOM))

    def room(self) -> np.ndarray:
        if getattr(self, "_room", None) is None:
            ok = (np.asarray(self.weight) > 0).astype(np.uint8)
            ok[[0, -1]] = 0
            ok[:, [0, -1]] = 0
            d = cv2.distanceTransform(ok, cv2.DIST_L2, 3) - 2.0  # (the sampling needs a few px around it)
            self._room = np.clip(d * ROOM, 0, 255).astype(np.uint8)
        return self._room


# --- seams --------------------------------------------------------------------------------------------------------------------


@dataclass
class Seams:
    labels: np.ndarray  # (gh, gw) int16: which source is used in each cell, -1: none
    cell: int
    sharper: list[float]  # how sharp each tile is against the usual one (natural logarithm of the fine detail's strength)

    def lines(self) -> list[np.ndarray]:
        """The seams as lines in mosaic px, for the window. (Where a tile ends without a neighbour is no seam.)"""
        out = []
        for k in np.unique(self.labels):
            if k < 0:
                continue
            m = (self.labels == k).astype(np.uint8)
            big = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            for c in cv2.findContours(big, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                p = c[:, 0]
                around = [self.labels[np.clip((p[:, 1] + dy) // 2, 0, m.shape[0] - 1),
                                      np.clip((p[:, 0] + dx) // 2, 0, m.shape[1] - 1)]
                          for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                on = np.any([a > k for a in around], axis=0)  # (each seam once: from the tile with the smaller number)
                run: list[np.ndarray] = []
                for q, o in zip(p, on):
                    if o:
                        run.append(q)
                    elif run:
                        _line(run, self.cell, out)
                        run = []
                _line(run, self.cell, out)
        return out


def _line(run: list, cell: int, out: list) -> None:
    if len(run) >= 3:
        p = cv2.approxPolyDP(np.array(run, np.int32)[:, None], 1.0, False)[:, 0]
        out.append((p + 0.5) * cell / 2 - 0.5)


def lay_seams(sources: Sequence[Source], shape: tuple[int, int], job: Job | None = None, best: bool = True,
              workers: int = 6) -> Seams:
    """best False: simply the tile whose edge is furthest away."""
    job = job or Job()
    cell = SEAM_CELL if max(shape) <= 16000 else 2 * SEAM_CELL
    gh, gw = -(-shape[0] // cell), -(-shape[1] // cell)
    n = len(sources)
    rooms, spans = [], []
    for s in sources:  # each tile's own part of the grid
        x0, y0, x1, y1 = s.place.box()
        c0, r0, c1, r1 = max(0, x0 // cell), max(0, y0 // cell), min(gw, -(-x1 // cell)), min(gh, -(-y1 // cell))
        mx, my = s.place.maps(c0 * cell, r0 * cell, c1 - c0, r1 - r0, cell)
        ok = cv2.remap(cv2.erode((s.room() > 0).astype(np.uint8), np.ones((cell + 1, cell + 1), np.uint8)), mx, my,
                       cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w = cv2.remap(np.asarray(s.weight, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = np.pad(ok, 1)
        d = cv2.distanceTransform(ok, cv2.DIST_L2, 5)[1:-1, 1:-1]
        rooms.append((d, w / max(1e-6, float(np.percentile(w, 90)))))
        spans.append((r0, r1, c0, c1))
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if _common(spans[a], spans[b]) is not None]
    costs, ratios = {}, []
    if best:
        with ThreadPoolExecutor(workers) as pool:
            for c, ((a, b), r) in enumerate(zip(pairs, pool.map(lambda t: _differ(sources[t[0]], sources[t[1]],
                                                                                  _common(spans[t[0]], spans[t[1]]),
                                                                                  cell), pairs))):
                job.step(0.7 * (c + 1) / len(pairs), "Looking for the best seams")
                if r is not None:
                    costs[a, b] = r[0]
                    if r[1] is not None:
                        ratios.append((a, b, *r[1]))
    sharper = _sharpness(ratios, n)
    labels = np.full((gh, gw), -1, np.int16)
    order = _order(spans, n)
    for c, k in enumerate(order):
        _insert(labels, k, spans, rooms, costs, [s + src.prefer for s, src in zip(sharper, sources)], best)
        job.step(0.7 + 0.3 * (c + 1) / n)
    return Seams(labels, cell, sharper)


def _common(a: tuple, b: tuple) -> tuple[int, int, int, int] | None:
    r0, r1, c0, c1 = max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


def _order(spans: list, n: int) -> list[int]:
    """From the largest tile on, always one that touches those before."""
    left = set(range(n))
    out = [max(left, key=lambda k: (spans[k][1] - spans[k][0]) * (spans[k][3] - spans[k][2]))]
    left.discard(out[0])
    while left:
        def shared(k):
            return max(((c[1] - c[0]) * (c[3] - c[2]) for o in out if (c := _common(spans[k], spans[o]))), default=0)
        k = max(left, key=shared)
        out.append(k)
        left.discard(k)
    return out


def _differ(a: Source, b: Source, span: tuple[int, int, int, int],
            cell: int) -> tuple[np.ndarray, tuple[float, float] | None] | None:
    """(how much the two differ in each cell of the span, 1: as much as shows; (log of the fine detail in a against b,
    weight))."""
    r0, r1, c0, c1 = span
    w, h = (c1 - c0) * cell, (r1 - r0) * cell
    pics, ok = [], None
    for s in (a, b):
        mx, my = s.place.maps(c0 * cell, r0 * cell, w, h)
        o = s.valid_at(mx, my) > 0
        ok = o if ok is None else ok & o
        p = cv2.remap(np.asarray(s.image), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        li = s.light_at(mx, my)
        if p.ndim == 3:
            p = np.mean([(p[..., c] - np.float32(s.lights[c].black)) * li[c][0] + li[c][1] for c in range(p.shape[2])], axis=0)
        else:
            p = (p - np.float32(s.lights[0].black)) * li[0][0] + li[0][1]
        pics.append(p.astype(np.float32))
    if not ok.any():
        return None
    f, g = pics
    top = max(1e-6, float(np.percentile(0.5 * (f + g)[ok], 99)))
    d = np.abs(cv2.GaussianBlur(f - g, (0, 0), 1.0))
    m = 0.5 * (f + g)
    d = np.where(ok, d / (0.02 * np.maximum(m, 0.1 * top)), 0)  # (2 % shows)
    cost = cv2.resize(d.astype(np.float32), (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA)
    fine = []
    inside = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0
    if inside.sum() < 2000:
        return cost, None
    for s, p in zip((a, b), pics):
        e = float((bandpass(p, 0.8, 2.5)[inside] ** 2).mean())
        fine.append(e - (1.5 * s.noise * s.lights[0].factor[0]) ** 2)
    if min(fine) <= 0.1 * max(fine) * 0.1 or min(fine) <= 0:
        return cost, None
    return cost, (0.5 * float(np.log(fine[0] / fine[1])), float(np.sqrt(inside.sum())))


def _sharpness(ratios: list, n: int) -> list[float]:
    """From how two tiles compare where they show the same ground to one number for each: least squares."""
    if not ratios:
        return [0.0] * n
    a = np.eye(n) * 1.0
    b = np.zeros(n)
    for i, j, r, w in ratios:
        a[i, i] += w
        a[j, j] += w
        a[i, j] -= w
        a[j, i] -= w
        b[i] += w * r
        b[j] -= w * r
    x = np.linalg.solve(a, b)
    return [float(v) for v in x - np.median(x)]


def _insert(labels: np.ndarray, k: int, spans: list, rooms: list, costs: dict, sharper: list[float], best: bool) -> None:
    """Tile k added to the others: it takes the cells that only it has, and in the overlap those on its side of the best
    seam."""
    r0, r1, c0, c1 = spans[k]
    lab = labels[r0:r1, c0:c1]
    dk, wk = rooms[k]
    mine = dk > 0
    other = lab >= 0
    both = mine & other
    if not both.any():
        lab[mine] = k
        return
    d_other, w_other, s_other = np.zeros_like(dk), np.zeros_like(dk), np.zeros_like(dk)
    cost = np.zeros_like(dk)
    for o in np.unique(lab[both]):
        a, b, c, d = spans[o]
        span = _common(spans[k], spans[o])
        here = (slice(span[0] - r0, span[1] - r0), slice(span[2] - c0, span[3] - c0))
        there = (slice(span[0] - a, span[1] - a), slice(span[2] - c, span[3] - c))
        on = lab[here] == o
        d_other[here][on] = rooms[o][0][there][on]
        w_other[here][on] = rooms[o][1][there][on]
        s_other[here][on] = sharper[o]
        q = costs.get((min(k, o), max(k, o)))
        if q is not None:
            cost[here][on] = q[on]
    if not best:
        lab[mine & (~other | (dk > d_other))] = k
        return
    # what it costs to use k rather than the others in a cell: blurred, near its edge (no room to blend), few frames there
    edge = lambda d: 2.0 * np.exp(-d / 3.0)  # noqa: E731
    rate = 0.06 * (s_other - sharper[k]) + edge(dk) - edge(d_other) + 0.2 * (np.clip(w_other, 0, 1) - np.clip(wk, 0, 1))
    c = (0.15 + np.minimum(cost, 6.0)).astype(np.float32)
    c = cv2.GaussianBlur(c, (0, 0), 0.7)
    u = _cut(c, np.where(both, rate, 0).astype(np.float32), mine & ~other, ~mine)
    lab[mine & (~other | (u > 0.5))] = k


def _cut(c: np.ndarray, rate: np.ndarray, one: np.ndarray, zero: np.ndarray, rounds: int = 160) -> np.ndarray:
    """u: 1 in `one`, 0 in `zero`, and between them where the sum of c along the border and of rate over the area with 1 is
    smallest. Found on a coarser grid first."""
    h, w = c.shape
    if min(h, w) >= 24:
        def down(a):
            return cv2.resize(a.astype(np.float32), ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
        u = _cut(down(c) * 2, down(rate) * 4, down(one) > 0.5, down(zero) > 0.5, rounds + 80)
        u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        u = np.full((h, w), 0.5, np.float32)
    lo, hi = one.astype(np.float32), 1 - zero.astype(np.float32)
    hi = np.maximum(hi, lo)
    u = np.clip(u, lo, hi)
    bar = u.copy()
    px, py = np.zeros_like(u), np.zeros_like(u)
    size = max(0.2, float(np.median(c)))
    ts, sg = np.float32(0.35 / size), np.float32(0.35 * size)  # (steps that suit the size of the costs)
    for _ in range(rounds):
        px[:, :-1] += sg * (bar[:, 1:] - bar[:, :-1])
        py[:-1] += sg * (bar[1:] - bar[:-1])
        scale = np.maximum(1.0, np.sqrt(px * px + py * py) / c)
        px /= scale
        py /= scale
        div = px + py
        div[:, 1:] -= px[:, :-1]
        div[1:] -= py[:-1]
        new = np.clip(u + ts * (div - rate), lo, hi)
        bar = 2 * new - u
        u = new
    return u


# --- blending -----------------------------------------------------------------------------------------------------------------


@dataclass
class Joined:
    image: np.ndarray
    halves: tuple[np.ndarray, np.ndarray]
    weight: np.ndarray


def blend(sources: Sequence[Source], seams: Seams, shape: tuple[int, int], levels: int = 6, job: Job | None = None,
          workers: int = 6,
          make: Callable[[str, tuple], np.ndarray] | None = None, soft: float = SOFT) -> Joined:
    """make(name, shape): where the results go (a new float32 array full of zeros, or a file mapped into the memory)."""
    job = job or Job()
    make = make or (lambda name, s: np.zeros(s, np.float32))
    colour = sources[0].image.shape[2:] if sources[0].image.ndim == 3 else ()
    out = Joined(make("image", (*shape, *colour)), (make("half_a", (*shape, *colour)), make("half_b", (*shape, *colour))),
                 make("weight", shape))
    unit = 2**levels
    # (measured: with two units no px differs by more than 0.0001 from a picture blended in one piece)
    margin = max(2 * unit, int(np.ceil(4 * soft / unit)) * unit)
    size = max(BLOCK // unit, 1) * unit
    blocks = [(x, y) for y in range(0, shape[0], size) for x in range(0, shape[1], size)]
    boxes = [s.place.box() for s in sources]
    for s in sources:
        s.room()  # (made once, before the threads need it)

    def one(at: tuple[int, int]) -> None:
        if not job.stopped:
            _block(sources, boxes, seams, shape, out, at, size, margin, levels, soft)

    with ThreadPoolExecutor(workers) as pool:
        for c, _ in enumerate(pool.map(one, blocks)):
            job.step((c + 1) / len(blocks), "Joining the tiles")
    return out


def _block(sources, boxes, seams: Seams, shape, out: Joined, at: tuple[int, int], size: int, margin: int, levels: int,
           soft: float) -> None:
    bx, by = at
    cw, ch = min(size, shape[1] - bx), min(size, shape[0] - by)
    x0, y0, w, h = bx - margin, by - margin, size + 2 * margin, size + 2 * margin
    cell = seams.cell
    # the cells this block needs, and one more around for drawing them out
    c0, r0 = x0 // cell - 1, y0 // cell - 1
    nc, nr = -(-w // cell) + 3, -(-h // cell) + 3
    ys, xs = (np.clip(np.arange(r0, r0 + nr), 0, seams.labels.shape[0] - 1),
              np.clip(np.arange(c0, c0 + nc), 0, seams.labels.shape[1] - 1))
    lab = seams.labels[np.ix_(ys, xs)]
    here = [k for k in np.unique(lab) if k >= 0]
    # (cells at the very edge of a tile belong to none: any tile that reaches in may fill them)
    here += [k for k, b in enumerate(boxes) if k not in here and b[0] < x0 + w and b[2] > x0 and b[1] < y0 + h and b[3] > y0
             and (lab < 0).any()]
    if not here:
        return
    core = (slice(by, by + ch), slice(bx, bx + cw))
    inner = (slice(margin, margin + ch), slice(margin, margin + cw))
    if len(here) == 1:  # nothing to blend: only the block itself, without the margin
        s = sources[here[0]]
        mx, my = s.place.maps(bx, by, cw, ch)
        ok = s.valid_at(mx, my) > 0
        if not ok.any():
            return
        li = s.light_at(mx, my)
        for a, o in zip((s.image, *s.halves), (out.image, *out.halves)):
            p = s.cut(a, mx, my, li)
            p[~ok] = 0
            o[core] = p
        out.weight[core] = np.where(ok, cv2.remap(np.asarray(s.weight, np.float32), mx, my, cv2.INTER_LINEAR), 0)
        return
    masks, maps, oks = [], [], []
    grow = np.array([[1 / cell, 0, (x0 + 0.5) / cell - 0.5 - c0], [0, 1 / cell, (y0 + 0.5) / cell - 0.5 - r0]])
    for k in here:
        s = sources[k]
        mx, my = s.place.maps(x0, y0, w, h)
        room = s.valid_at(mx, my)
        m = cv2.warpAffine((lab == k).astype(np.float32), grow, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        m = cv2.GaussianBlur(m, (0, 0), soft)
        masks.append((m + 1e-6) * np.minimum(room / (2 * soft), 1.0))
        maps.append((mx, my))
        oks.append(room > 0)
    total = np.sum(masks, axis=0)
    gap = total <= 0
    for m in masks:
        np.divide(m, total, out=m, where=~gap)
    keep = [i for i, m in enumerate(masks) if m.max() > 1e-3]
    here, masks, maps, oks = ([t[i] for i in keep] for t in (here, masks, maps, oks))
    if not here:
        return
    pyr = []
    for m in masks:
        g = [m]
        for _ in range(levels):
            g.append(cv2.pyrDown(g[-1]))
        pyr.append(g)
    hole = gap[inner]
    lights = [sources[k].light_at(*m) for k, m in zip(here, maps)]
    for name, o in enumerate((out.image, *out.halves)):
        cuts = [sources[k].cut((sources[k].image, *sources[k].halves)[name], *m, li) for k, m, li in zip(here, maps, lights)]
        plus = (lambda a: a[..., None]) if cuts[0].ndim == 3 else (lambda a: a)
        if len(cuts) == 1 and not gap.any():
            res = cuts[0]
        else:
            # beyond its own edge each tile goes on as the others, so that its edge does not show in the coarse detail
            base = np.sum([c * plus(m) for c, m in zip(cuts, masks)], axis=0)
            sums, norm = None, None
            for c, ok, g in zip(cuts, oks, pyr):
                c = np.where(plus(ok), c, base).astype(np.float32)
                lap = _laplacian(c, levels)
                if sums is None:
                    sums, norm = [q * plus(m) for q, m in zip(lap, g)], [m.copy() for m in g]
                else:
                    for q, m, t, v in zip(lap, g, sums, norm):
                        t += q * plus(m)
                        v += m
            if gap.any():  # the empty part is a picture of its own (black): its share where a tile ends
                lap = _laplacian(base.astype(np.float32), levels)
                for q, t, v in zip(lap, sums, norm):
                    t += q * plus(1 - v)
                    v[:] = 1
            res = sums[-1] / plus(np.maximum(norm[-1], 1e-6))
            for q, v in zip(sums[-2::-1], norm[-2::-1]):
                res = cv2.pyrUp(res, dstsize=(q.shape[1], q.shape[0])) + q / plus(np.maximum(v, 1e-6))
        res = res[inner]
        if hole.any():
            res = np.where(plus(hole), 0, res)
        o[core] = res
    wt = np.zeros((ch, cw), np.float32)
    for k, m, (mx, my) in zip(here, masks, maps):
        wt += m[inner] * cv2.remap(np.asarray(sources[k].weight, np.float32), mx[inner].copy(), my[inner].copy(),
                                   cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
    wt[hole] = 0
    out.weight[core] = wt


def _laplacian(a: np.ndarray, levels: int) -> list[np.ndarray]:
    out = []
    for _ in range(levels):
        small = cv2.pyrDown(a)
        out.append(a - cv2.pyrUp(small, dstsize=(a.shape[1], a.shape[0])))
        a = small
    return [*out, a]


# --- do the seams show? -------------------------------------------------------------------------------------------------------


@dataclass
class SeamCheck:
    """What the finished picture shows at the seams, beyond what it shows a little beside them. Parts of the brightness (0.01 is
    1 %)."""

    brightness: float  # the usual (rms) step of the brightness across a seam
    texture: float  # the same measured beside the seams, where there is none: what the ground itself does
    sharpness: float  # the usual step of the fine detail's strength
    sharpness_beside: float
    cells: int  # places looked at


def check_seams(image: np.ndarray, weight: np.ndarray, seams: Seams, black: float | np.ndarray = 0.0) -> SeamCheck:
    cell = seams.cell
    gh, gw = image.shape[0] // cell, image.shape[1] // cell
    mean, fine = np.zeros((gh, gw), np.float32), np.zeros((gh, gw), np.float32)
    for r in range(0, gh, 64):  # (in strips: the picture may be large)
        y0, y1 = max(0, r * cell - 8), min(image.shape[0], (r + 64) * cell + 8)
        p = np.asarray(image[y0:y1], np.float32)
        p = p.mean(axis=2) if p.ndim == 3 else p
        n = min(64, gh - r)
        top = r * cell - y0
        cut = (slice(top, top + n * cell), slice(0, gw * cell))
        mean[r:r + n] = cv2.resize(p[cut], (gw, n), interpolation=cv2.INTER_AREA)
        b = bandpass(p, 0.8, 2.5)
        fine[r:r + n] = cv2.resize((b * b)[cut], (gw, n), interpolation=cv2.INTER_AREA)
    mean -= float(np.mean(black))
    lab = seams.labels[:gh, :gw]
    seen = cv2.resize((np.asarray(weight[:gh * cell, :gw * cell]) > 0).astype(np.uint8), (gw, gh),
                      interpolation=cv2.INTER_NEAREST) > 0
    level = float(np.percentile(mean[seen], 95)) if seen.any() else 1.0
    lit = seen & (mean > 0.15 * level)
    lb, lf = np.log(np.maximum(mean, 0.02 * level)), 0.5 * np.log(np.maximum(cv2.blur(fine, (5, 5)), 1e-12))
    got = {"b": ([], []), "f": ([], [])}
    for axis in (0, 1):
        li, ok, a, f = (np.moveaxis(t, axis, 0) for t in (lab, lit, lb, lf))
        # averaged along the seam (9 cells), so that single craters count less
        a, f = cv2.blur(a.copy(), (9, 1)), cv2.blur(f.copy(), (9, 1))
        ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0
        edge = (li[1:] != li[:-1]) & (li[1:] >= 0) & (li[:-1] >= 0)
        rows, cols = np.nonzero(edge)
        m = li.shape[0]
        for name, t, near, far in (("b", a, 1, 3), ("f", f, 4, 4)):
            for shift, to in ((0, 0), (12, 1), (-12, 1)):
                r = rows + shift
                on = (r - far >= 0) & (r + 1 + far < m)
                r, c = r[on], cols[on]
                on = ok[r, c] & ok[r + 1, c]
                r, c = r[on], c[on]
                if name == "b":  # the step across, less the slope on both sides
                    step = (t[r + 2, c] - t[r - 1, c]) - 0.5 * ((t[r + 4, c] - t[r + 1, c]) + (t[r, c] - t[r - 3, c]))
                else:
                    step = t[r + 1 + near, c] - t[r - near, c]
                got[name][to].append(step)
    rms = lambda s: float(np.sqrt(np.median(np.concatenate(s) ** 2)) * 1.4826) if s and sum(map(len, s)) else 0.0  # noqa: E731
    return SeamCheck(rms(got["b"][0]), rms(got["b"][1]), rms(got["f"][0]), rms(got["f"][1]), int(sum(map(len, got["b"][0]))))

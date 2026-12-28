"""Where every tile of a mosaic belongs: found by the craters that two neighbours both show.

1. Rough: craters of two tiles are recognised in each other (SIFT, Lowe 2004, "Distinctive image features from scale-invariant
   keypoints", IJCV 60, 91; wrong pairs thrown out with RANSAC). Works in any order, turned by any angle (a meridian flip). With
   the imager's list only tiles that can touch are compared, and where too few craters are recognised the place in the list is
   tried.
2. Exact: some hundred small patches in every overlap are compared (normalised correlation, to a small part of a pixel).
3. All tiles are placed at once, so that all the pairs fit as well as they can together: each tile may be moved, turned and
   scaled (field rotation, focus). Pairs and patches that do not fit the others are left out.
4. What still differs is smooth (the air, the lens, the Moon's slow wobble): the tiles are bent softly, each half of the way.

Coordinates: "mosaic px" are those of the reference tile, moved by whole px; pixel centres at whole numbers.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..jobs import Job

CELL = 32  # px of the mosaic between the points where a tile's bending is kept
FEATURES = 2500  # craters looked for in each tile
ROUGH_SIDE = 1400  # a tile is made this small (longest side) to find them
PATCH = 64
# patches of one overlap that count in full: what bends one patch bends its neighbours too, more of them tell nothing new
ENOUGH = 40
# how firmly the tiles are held to one common scale. Measured on made-up mosaics (scales up to 0.15 % apart): no error added
# where only the scale differs, and a quarter less bending of the whole picture where the air bends each tile (1e6: worse again)
SAME_SCALE = 1e5
FEW = 14  # so many recognised craters must agree before two tiles are taken as neighbours


def sample(a: np.ndarray, x, y, outside: float | None = None) -> np.ndarray:
    """The values of a picture at single places (any number, any shape). outside: the value beyond the edge; None: as at the
    edge."""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    n = x.size
    wide = 4096
    rows = max(1, -(-n // wide)) if n > wide else 1
    full = rows * wide if n > wide else n
    if n == 0:
        return np.zeros((*x.shape, *a.shape[2:]), a.dtype)
    mx, my = (np.concatenate([t.ravel(), np.zeros(full - n, np.float32)]).reshape(rows, -1) for t in (x, y))
    mode, val = (cv2.BORDER_REPLICATE, 0) if outside is None else (cv2.BORDER_CONSTANT, outside)
    out = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=mode, borderValue=val)
    return out.reshape(full, *a.shape[2:])[:n].reshape(*x.shape, *a.shape[2:])


@dataclass
class Bend:
    """A slow displacement, in mosaic px, given at every `cell` px of the mosaic from (x0, y0) on."""

    x0: float
    y0: float
    grid: np.ndarray  # (gh, gw, 2)
    cell: float = CELL

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        out = sample(self.grid, (np.asarray(x, float) - self.x0) / self.cell, (np.asarray(y, float) - self.y0) / self.cell)
        return out[..., 0], out[..., 1]


@dataclass
class Place:
    """Where one tile lies: tile px -> mosaic px is matrix @ (x, y, 1), moved by `bend`."""

    matrix: np.ndarray  # 2x3
    size: tuple[int, int]  # w, h of the tile
    bend: Bend | None = None

    def inverse(self) -> np.ndarray:
        return cv2.invertAffineTransform(self.matrix)

    def to_mosaic(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        m = self.matrix
        u, v = m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        if self.bend is not None:
            bx, by = self.bend.at(u, v)
            bx, by = self.bend.at(u + bx, v + by)  # (the bend is given at the place it leads to)
            u, v = u + bx, v + by
        return u, v

    def to_tile(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.bend is not None:
            bx, by = self.bend.at(x, y)
            x, y = x - bx, y - by
        m = self.inverse()
        return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]

    def maps(self, x0: int, y0: int, w: int, h: int, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """For cv2.remap: the tile px shown by each pixel of a window of the mosaic (every `step` px)."""
        xs = np.arange(w, dtype=np.float32) * np.float32(step) + np.float32(x0 + (step - 1) / 2)
        ys = (np.arange(h, dtype=np.float32) * np.float32(step) + np.float32(y0 + (step - 1) / 2))[:, None]
        m = self.inverse()
        if self.bend is None:
            mx = (m[0, 0] * xs + m[0, 1] * ys + m[0, 2]).astype(np.float32)
            my = (m[1, 0] * xs + m[1, 1] * ys + m[1, 2]).astype(np.float32)
            return np.broadcast_to(mx, (h, w)).copy(), np.broadcast_to(my, (h, w)).copy()
        b = self.bend
        # the slow part is worked out at the bend's own points, and then drawn out to every px
        a = np.array([[step / b.cell, 0, (x0 + (step - 1) / 2 - b.x0) / b.cell],
                      [0, step / b.cell, (y0 + (step - 1) / 2 - b.y0) / b.cell]])
        d = cv2.warpAffine(b.grid, a, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) \
            if step >= b.cell / 8 else _drawn_out(b, x0, y0, w, h, step)
        u, v = xs - d[..., 0], ys - d[..., 1]
        return ((m[0, 0] * u + m[0, 1] * v + m[0, 2]).astype(np.float32),
                (m[1, 0] * u + m[1, 1] * v + m[1, 2]).astype(np.float32))

    def outline(self) -> np.ndarray:
        """Its four corners on the mosaic (4, 2): upper left, upper right, lower right, lower left (of the tile)."""
        w, h = self.size
        x, y = self.to_mosaic([-0.5, w - 0.5, w - 0.5, -0.5], [-0.5, -0.5, h - 0.5, h - 0.5])
        return np.column_stack([x, y])

    def box(self) -> tuple[int, int, int, int]:
        """x0, y0, x1, y1 on the mosaic (whole px, the end not included)."""
        o = self.outline()
        near = 1e-6  # (px whose middle is on the tile)
        return (int(math.ceil(o[:, 0].min() - near)), int(math.ceil(o[:, 1].min() - near)),
                int(math.floor(o[:, 0].max() + near)) + 1,
                int(math.floor(o[:, 1].max() + near)) + 1)

    @property
    def turn_deg(self) -> float:
        return math.degrees(math.atan2(self.matrix[1, 0], self.matrix[0, 0]))

    @property
    def zoom(self) -> float:
        return math.sqrt(abs(float(np.linalg.det(self.matrix[:, :2]))))

    def moved(self, g: np.ndarray) -> Place:
        """After the whole mosaic was moved, turned or scaled by g (2x3)."""
        lin = g[:, :2]
        m = np.hstack([lin @ self.matrix[:, :2], (lin @ self.matrix[:, 2] + g[:, 2])[:, None]])
        b = self.bend
        if b is None:
            return Place(m, self.size)
        if np.allclose(lin, np.eye(2)):
            return Place(m, self.size, Bend(b.x0 + g[0, 2], b.y0 + g[1, 2], b.grid, b.cell))
        out = Place(m, self.size)
        x0, y0, x1, y1 = out.box()
        gx, gy = _grid_points(x0, y0, x1, y1)
        inv = cv2.invertAffineTransform(g)
        bx, by = b.at(inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2], inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2])
        grid = np.stack([lin[0, 0] * bx + lin[0, 1] * by, lin[1, 0] * bx + lin[1, 1] * by], axis=-1).astype(np.float32)
        out.bend = Bend(float(gx[0, 0]), float(gy[0, 0]), grid)
        return out

    def bent_by(self, shift: Callable) -> Place:
        """shift(x, y) -> (dx, dy): a slow displacement of the whole mosaic, added to this tile's own."""
        x0, y0, x1, y1 = self.box()
        gx, gy = _grid_points(x0, y0, x1, y1)
        dx, dy = shift(gx, gy)
        if self.bend is not None:
            bx, by = self.bend.at(gx - dx, gy - dy)
            dx, dy = dx + bx, dy + by
        return Place(self.matrix, self.size,
                     Bend(float(gx[0, 0]), float(gy[0, 0]), np.stack([dx, dy], axis=-1).astype(np.float32)))

    def to_json(self) -> dict:
        d = {"matrix": np.round(self.matrix, 9).tolist(), "size": list(self.size)}
        if self.bend is not None:
            d["bend"] = {"x0": self.bend.x0, "y0": self.bend.y0, "cell": self.bend.cell,
                         "grid": np.round(self.bend.grid, 3).tolist()}
        return d


def _drawn_out(b: Bend, x0: int, y0: int, w: int, h: int, step: float) -> np.ndarray:
    """The bend at every px: cv2 rounds places between grid points to 1/32 of a cell (a px here), so this is done by hand."""
    gx = (np.arange(w) * step + x0 + (step - 1) / 2 - b.x0) / b.cell
    gy = (np.arange(h) * step + y0 + (step - 1) / 2 - b.y0) / b.cell
    gh, gw = b.grid.shape[:2]
    gx, gy = np.clip(gx, 0, gw - 1), np.clip(gy, 0, gh - 1)
    ix, iy = np.minimum(gx.astype(int), max(0, gw - 2)), np.minimum(gy.astype(int), max(0, gh - 2))
    fx, fy = (gx - ix).astype(np.float32)[None, :, None], (gy - iy).astype(np.float32)[:, None, None]
    jx, jy = np.minimum(ix + 1, gw - 1), np.minimum(iy + 1, gh - 1)
    rows = b.grid[:, ix] * (1 - fx) + b.grid[:, jx] * fx  # (gh, w, 2)
    return rows[iy] * (1 - fy) + rows[jy] * fy


def _grid_points(x0: float, y0: float, x1: float, y1: float, cell: float = CELL) -> tuple[np.ndarray, np.ndarray]:
    gx = np.arange(math.floor(x0 / cell), math.ceil(x1 / cell) + 2) * cell
    gy = np.arange(math.floor(y0 / cell), math.ceil(y1 / cell) + 2) * cell
    return np.meshgrid(gx.astype(float), gy.astype(float))


# --- what two tiles both show -------------------------------------------------------------------------------------------------


@dataclass
class Look:
    """A tile as the placing sees it: its brightness (sky taken out), where it is valid, and how noisy its fine detail is."""

    lum: np.ndarray  # float32 (h, w)
    valid: np.ndarray  # uint8 0/1
    noise: float = 0.0  # of the band-passed picture

    @property
    def size(self) -> tuple[int, int]:
        return self.lum.shape[1], self.lum.shape[0]


def bandpass(a: np.ndarray, fine: float = 1.3, coarse: float = 7.0) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), fine) - cv2.GaussianBlur(a, (0, 0), coarse)


def luminance(a: np.ndarray, black=0.0) -> np.ndarray:
    a = a - np.asarray(black, np.float32)
    return (a.mean(axis=2) if a.ndim == 3 else a).astype(np.float32)


def look_at(stack) -> Look:
    """From a Stack."""
    a, b = luminance(stack.half_a), luminance(stack.half_b)
    if not stack.has_halves:
        from ..finish.detail import made_up_halves
        a, b = made_up_halves(a, np.asarray(stack.weight) > 0)
    diff = a - b
    noise = 0.5 * float(np.median(np.abs(bandpass(diff)))) * 1.4826
    return Look(luminance(stack.image, stack.black), (np.asarray(stack.weight) > 0).astype(np.uint8), noise)


@dataclass
class Pair:
    """Places that two tiles both show: px p of tile i is px q of tile j."""

    i: int
    j: int
    p: np.ndarray  # (n, 2)
    q: np.ndarray
    w: np.ndarray  # (n,) weight
    rough: np.ndarray | None = None  # 2x3: px of j -> px of i
    left: float = 0.0  # median distance left after the joint solution, px
    used: bool = True


def _features(v: Look) -> tuple[np.ndarray, np.ndarray]:
    """(places in tile px, descriptors)."""
    w, h = v.size
    k = min(1.0, ROUGH_SIDE / max(w, h))
    small = cv2.resize(v.lum, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else v.lum
    kx, ky = small.shape[1] / w, small.shape[0] / h
    # evened out, so that craters near the terminator count as much as those in the bright highlands
    mean = cv2.GaussianBlur(small, (0, 0), 12)
    d = small - mean
    spread = cv2.GaussianBlur(d * d, (0, 0), 24)
    floor = (0.004 * float(np.percentile(small, 99.5)) + 2 * v.noise * k) ** 2
    img = np.clip(128 + 45 * d / np.sqrt(spread + floor), 0, 255).astype(np.uint8)
    lit = cv2.resize(v.valid, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    lit &= (mean > 0.02 * float(np.percentile(small, 99.5))).astype(np.uint8)
    lit = cv2.erode(lit, np.ones((9, 9), np.uint8), borderValue=0)
    kp, desc = cv2.SIFT_create(nfeatures=FEATURES, contrastThreshold=0.02, sigma=1.4).detectAndCompute(img, lit)
    if desc is None or len(kp) < 4:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = np.array([p.pt for p in kp], float)
    return (pts + 0.5) / (kx, ky) - 0.5, np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _recognise(a: tuple, b: tuple, scale_tol: float = 0.08) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(px of a, px of b, 2x3 b -> a) of the craters that are in both, or None."""
    (pa, da), (pb, db) = a, b
    if len(pa) < FEW or len(pb) < FEW:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [(x[0].queryIdx, x[0].trainIdx) for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < FEW:
        return None
    ib, ia = np.array(good).T
    model, inl = cv2.estimateAffinePartial2D(pb[ib], pa[ia], method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000,
                                             confidence=0.999)
    if model is None:
        return None
    on = inl.ravel() > 0
    z = math.sqrt(abs(np.linalg.det(model[:, :2])))
    if on.sum() < FEW or abs(z - 1) > scale_tol:
        return None
    return pa[ia][on], pb[ib][on], model


# --- all tiles at once --------------------------------------------------------------------------------------------------------


def _rows(p: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """(n, 2, 4): d(place on the mosaic) / d(a, b, tx, ty) of a tile whose px are counted from its middle."""
    x, y = (p - mid).T
    o, l = np.zeros_like(x), np.ones_like(x)
    return np.stack([np.stack([x, -y, l, o], -1), np.stack([y, x, o, l], -1)], axis=1)


def solve(pairs: Sequence[Pair], sizes: Sequence[tuple[int, int]], start: Sequence[np.ndarray | None], ref: int,
          spread: float = 1.0,
          rounds: int = 12) -> list[np.ndarray | None]:
    """The places (2x3) of all tiles that fit all the pairs best: least squares, with places that do not fit counting less and
    less (Geman-McClure). start: first places (None: tile not in it). spread: px, about what counts as a good fit."""
    n = len(sizes)
    mids = [np.array([(w - 1) / 2, (h - 1) / 2]) for w, h in sizes]
    x = np.zeros((n, 4))
    for k, m in enumerate(start):
        if m is not None:
            x[k] = [m[0, 0], m[1, 0], *(m[:, :2] @ mids[k] + m[:, 2])]
    active = [k for k in range(n) if start[k] is not None]
    use = [p for p in pairs if p.used and start[p.i] is not None and start[p.j] is not None and len(p.p)]
    if not use:
        return list(start)
    jac = [(_rows(p.p, mids[p.i]), _rows(p.q, mids[p.j])) for p in use]
    x0 = x.copy()
    for r in range(rounds):
        c = spread * max(1.0, 8.0 / (r + 1))  # (strict only when the places are nearly right)
        a, b = np.zeros((4 * n, 4 * n)), np.zeros(4 * n)
        for p, (ji, jj) in zip(use, jac):
            share = min(1.0, ENOUGH / len(p.p))
            res = ji @ x[p.i] - jj @ x[p.j]
            w = p.w * (c * c / (c * c + (res**2).sum(axis=1))) ** 2 * share
            si, sj = slice(4 * p.i, 4 * p.i + 4), slice(4 * p.j, 4 * p.j + 4)
            wi, wj = ji * w[:, None, None], jj * w[:, None, None]
            a[si, si] += np.einsum("nki,nkj->ij", wi, ji)
            a[sj, sj] += np.einsum("nki,nkj->ij", wj, jj)
            cross = np.einsum("nki,nkj->ij", wi, jj)
            a[si, sj] -= cross
            a[sj, si] -= cross.T
        # a weak hold on the first place, for a tile that hangs by a few patches only
        hold = np.tile([1 / 0.02**2, 1 / 0.02**2, 1 / 100.0**2, 1 / 100.0**2], n) * 1e-2
        a[np.diag_indices(4 * n)] += hold
        b += hold * x0.reshape(-1)
        # the same telescope made all the tiles: their scales differ only as far as the craters insist on it
        usual = float(np.median([np.hypot(*x[k, :2]) for k in active]))
        for k in active:
            u = x[k, :2] / np.hypot(*x[k, :2])
            s = slice(4 * k, 4 * k + 2)
            a[s, s] += np.outer(u, u) * SAME_SCALE
            b[s] += u * usual * SAME_SCALE
        fix = np.zeros(4 * n, bool)
        fix[4 * ref:4 * ref + 4] = True
        for k in range(n):
            if start[k] is None:
                fix[4 * k:4 * k + 4] = True
        free = ~fix
        rhs = b[free] - a[np.ix_(free, fix)] @ x.reshape(-1)[fix]
        x.reshape(-1)[free] = np.linalg.solve(a[np.ix_(free, free)], rhs)
    out: list[np.ndarray | None] = [None] * n
    for k in active:
        lin = np.array([[x[k, 0], -x[k, 1]], [x[k, 1], x[k, 0]]])
        out[k] = np.hstack([lin, (x[k, 2:] - lin @ mids[k])[:, None]])
    for p, (ji, jj) in zip(use, jac):
        p.left = float(np.median(np.hypot(*(ji @ x[p.i] - jj @ x[p.j]).T)))
    return out


def _tree(pairs: Sequence[Pair], n: int, ref: int | None = None) -> tuple[list[np.ndarray | None], int, list[list[int]]]:
    """First places, going from tile to tile over the surest pairs. Returns (places, reference, groups of joined tiles, the
    largest first)."""
    links: dict[int, list[Pair]] = {k: [] for k in range(n)}
    for p in pairs:
        if p.used:
            links[p.i].append(p)
            links[p.j].append(p)
    seen, groups = set(), []
    for k in range(n):
        if k in seen:
            continue
        g, todo = [], [k]
        seen.add(k)
        while todo:
            t = todo.pop()
            g.append(t)
            for p in links[t]:
                o = p.j if p.i == t else p.i
                if o not in seen:
                    seen.add(o)
                    todo.append(o)
        groups.append(sorted(g))
    groups.sort(key=len, reverse=True)
    start: list[np.ndarray | None] = [None] * n
    main = groups[0]
    if ref is None or ref not in main:
        ref = max(main, key=lambda k: sum(len(p.p) for p in links[k]))
    start[ref] = np.array([[1.0, 0, 0], [0, 1, 0]])
    inside = {ref}
    while True:
        edge = [p for p in pairs if p.used and (p.i in inside) != (p.j in inside)]
        if not edge:
            break
        p = max(edge, key=lambda e: len(e.p))
        ji = np.vstack([p.rough, [0, 0, 1]])  # j -> i
        if p.i in inside:
            start[p.j] = (np.vstack([start[p.i], [0, 0, 1]]) @ ji)[:2]
            inside.add(p.j)
        else:
            start[p.i] = (np.vstack([start[p.j], [0, 0, 1]]) @ np.linalg.inv(ji))[:2]
            inside.add(p.i)
    return start, ref, groups


# --- the exact comparison -----------------------------------------------------------------------------------------------------


def compare(a: Look, b: Look, pa: Place, pb: Place, i: int, j: int, search: float, patch: int = PATCH, most: int = 320,
            least_score: float = 0.55) -> Pair | None:
    """Patches in the overlap of two tiles, compared. Returns the places in the px of both."""
    ax0, ay0, ax1, ay1 = pa.box()
    bx0, by0, bx1, by1 = pb.box()
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    w, h = x1 - x0, y1 - y0
    s = int(math.ceil(search)) + 1
    size = min(patch, (min(w, h) - 2 * s) // 2 * 2)
    if size < 24:
        return None
    pics, oks = [], []
    for v, pl in ((a, pa), (b, pb)):
        mx, my = pl.maps(x0, y0, w, h)
        pics.append(bandpass(cv2.remap(v.lum, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)))
        ok = cv2.remap(v.valid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        oks.append(ok)
    ok = cv2.erode(oks[0] & oks[1], np.ones((5, 5), np.uint8), borderValue=0)
    f, g = pics
    # how much there is to hold on to, in the direction where there is least of it (a straight edge can slide along itself)
    half = size // 2
    box = (size, size)
    ex, ey = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8
    sxx, syy, sxy = (cv2.boxFilter(t, -1, box) for t in (ex * ex, ey * ey, ex * ey))
    low = 0.5 * (sxx + syy) - np.sqrt(0.25 * (sxx - syy) ** 2 + sxy * sxy)
    var = cv2.boxFilter(f * f, -1, box)
    full = cv2.erode(ok, np.ones((size + 1, size + 1), np.uint8), borderValue=0)
    need = max(4 * (a.noise**2 + b.noise**2), 1e-12)
    m = half + s
    if w - 2 * m < 1 or h - 2 * m < 1:
        return None
    step = max(size // 2, int(math.sqrt((w - 2 * m) * (h - 2 * m) / (2.0 * most))))
    ys, xs = np.meshgrid(np.arange(m, h - m, step), np.arange(m, w - m, step), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    good = (full[ys, xs] > 0) & (var[ys, xs] > need) & (low[ys, xs] > 0.03 * (sxx + syy)[ys, xs])
    ys, xs = ys[good], xs[good]
    if len(xs) > most:
        keep = np.argsort(-low[ys, xs])[:most]
        ys, xs = ys[keep], xs[keep]
    p, q, wt = [], [], []
    for x, y in zip(xs, ys):
        t = f[y - half:y + half, x - half:x + half]
        r = cv2.matchTemplate(g[y - half - s:y + half + s, x - half - s:x + half + s], t, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(r)
        if best < least_score or not (0 < u < 2 * s and 0 < v < 2 * s):
            continue
        dx, dy = _top(r[v - 1:v + 2, u - 1:u + 2])
        p.append((x - 0.5, y - 0.5))
        q.append((x - 0.5 + u - s + dx, y - 0.5 + v - s + dy))
        wt.append(best**4)
    if len(p) < 4:
        return None
    p, q = np.array(p) + (x0, y0), np.array(q) + (x0, y0)
    return Pair(i, j, np.column_stack(pa.to_tile(p[:, 0], p[:, 1])), np.column_stack(pb.to_tile(q[:, 0], q[:, 1])),
                np.array(wt))


def _top(r: np.ndarray) -> tuple[float, float]:
    """The highest point of a surface of second degree through 3 x 3 values (least squares), from the middle."""
    a = (r[:, 0] + r[:, 2] - 2 * r[:, 1]).sum() / 6
    b = (r[0] + r[2] - 2 * r[1]).sum() / 6
    c = (r[2, 2] + r[0, 0] - r[0, 2] - r[2, 0]) / 4
    d, e = (r[:, 2] - r[:, 0]).sum() / 6, (r[2] - r[0]).sum() / 6
    det = 4 * a * b - c * c
    if a >= 0 or b >= 0 or det <= 0:
        return 0.0, 0.0
    return float(np.clip((c * e - 2 * b * d) / det, -1, 1)), float(np.clip((c * d - 2 * a * e) / det, -1, 1))


# --- soft bending -------------------------------------------------------------------------------------------------------------


def _bends(pairs: Sequence[Pair], places: list[Place | None], reach: float = 90.0, rounds: int = 5) -> list[Bend | None]:
    """Each tile's slow displacement that takes out half of what is left between it and its neighbours."""
    grids: dict[int, tuple] = {}
    for k, pl in enumerate(places):
        if pl is not None:
            gx, gy = _grid_points(*Place(pl.matrix, pl.size).box())
            grids[k] = (gx, gy, np.zeros((*gx.shape, 2), np.float32))
    plain = {k: Place(places[k].matrix, places[k].size) for k in grids}
    spots = []
    for p in pairs:
        if p.used and p.i in grids and p.j in grids:
            u, v = np.column_stack(plain[p.i].to_mosaic(*p.p.T)), np.column_stack(plain[p.j].to_mosaic(*p.q.T))
            far = np.hypot(*(u - v).T)
            keep = far < max(1.0, 4 * np.median(far))
            spots.append((p.i, p.j, u[keep], v[keep], p.w[keep]))
    sigma = reach / CELL
    for _ in range(rounds):
        add = {k: np.zeros((*g[0].shape, 3), np.float64) for k, g in grids.items()}
        for i, j, u, v, w in spots:
            du = np.column_stack(Bend(grids[i][0][0, 0], grids[i][1][0, 0], grids[i][2]).at(u[:, 0], u[:, 1]))
            dv = np.column_stack(Bend(grids[j][0][0, 0], grids[j][1][0, 0], grids[j][2]).at(v[:, 0], v[:, 1]))
            r = (v + dv) - (u + du)
            for k, at, sign in ((i, u, 0.5), (j, v, -0.5)):
                gx = np.rint((at[:, 0] - grids[k][0][0, 0]) / CELL).astype(int).clip(0, grids[k][0].shape[1] - 1)
                gy = np.rint((at[:, 1] - grids[k][1][0, 0]) / CELL).astype(int).clip(0, grids[k][0].shape[0] - 1)
                np.add.at(add[k], (gy, gx), np.column_stack([sign * r[:, 0] * w, sign * r[:, 1] * w, w]))
        for k, a in add.items():
            s = cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
            # (where there are few patches the bend fades out: 0.02 is about one patch at a distance of `reach`)
            grids[k][2][:] += (s[..., :2] / (s[..., 2:] + 0.02)).astype(np.float32)
    return [Bend(float(grids[k][0][0, 0]), float(grids[k][1][0, 0]), grids[k][2]) if k in grids else None
            for k in range(len(places))]


# --- the whole of it ----------------------------------------------------------------------------------------------------------


@dataclass
class Placing:
    places: list[Place | None]  # None: the tile could not be placed
    ref: int
    pairs: list[Pair]
    apart_px: float  # what is left between neighbours in the end: the median distance of the same crater in two tiles
    how: list[str]  # of each tile: "craters", "list" (only the imager's list), "map", "" (not placed)
    bent: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Hint:
    """What the imager's list says about a tile. x, y: its middle, in px of the camera from the Moon's centre."""

    x: float
    y: float
    turn_deg: float = 0.0
    sure: bool = True  # matched to its neighbours by the imager


def place_tiles(looks: Sequence[Look], hints: Sequence[Hint | None] | None = None, job: Job | None = None, bend: bool = True,
                workers: int = 6, ref: int | None = None) -> Placing:
    job = job or Job()
    n = len(looks)
    sizes = [v.size for v in looks]
    hints = list(hints) if hints is not None else [None] * n
    if n == 1:
        return Placing([Place(np.array([[1.0, 0, 0], [0, 1, 0]]), sizes[0])], 0, [], 0.0, ["craters"])
    job.step(0.0, "Looking for craters")
    with ThreadPoolExecutor(workers) as pool:
        feats = []
        for k, f in enumerate(pool.map(_features, looks)):
            feats.append(f)
            job.step(0.15 * (k + 1) / n)
        todo = [(i, j) for i in range(n) for j in range(i + 1, n) if _may_touch(hints[i], hints[j], sizes[i], sizes[j])]
        job.step(0.15, "Finding neighbours")
        pairs = []
        for c, ((i, j), r) in enumerate(zip(todo, pool.map(lambda t: _recognise(feats[t[0]], feats[t[1]]), todo))):
            if r is not None:
                pa, pb, m = r
                pairs.append(Pair(i, j, pa, pb, np.ones(len(pa)), m))
            job.step(0.15 + 0.25 * (c + 1) / len(todo))
        pairs += _beyond_the_list(feats, pairs, todo, n, pool)
        pairs += _from_hints(looks, hints, pairs, todo, pool)
        if not pairs:
            pairs = []
        rough, ref, groups = _tree(pairs, n, ref)
        rough = _agree(pairs, sizes, rough, ref, spread=2.0, limit=8.0)
        job.step(0.45, "Comparing craters in the overlaps")
        places = [Place(m, s) if m is not None else None for m, s in zip(rough, sizes)]
        known = {(p.i, p.j): p for p in pairs}
        exact: list[Pair] = []
        for r, search in enumerate((6.0, 2.5, 1.5)):
            near = [(i, j) for i in range(n) for j in range(i + 1, n) if places[i] is not None and places[j] is not None
                    and _overlap(places[i], places[j]) > 0.004]
            exact = []
            for c, p in enumerate(pool.map(lambda t: compare(looks[t[0]], looks[t[1]], places[t[0]], places[t[1]], *t, search),
                                           near)):
                if p is not None and (len(p.p) >= 6 or (p.i, p.j) in known):
                    exact.append(p)
                job.step(0.45 + 0.15 * (r + (c + 1) / len(near)))
            linked = {ref}  # (tiles that lost every exact pair keep their rough place)
            for _ in range(n):
                linked |= {k for p in exact if p.i in linked or p.j in linked for k in (p.i, p.j)}
            m = _agree(exact, sizes, [pl.matrix if pl is not None and k in linked else None for k, pl in enumerate(places)],
                       ref,
                       spread=(1.0, 0.4, 0.3)[r], limit=(4.0, 2.0, 1.5)[r])
            places = [Place(m[k], sizes[k]) if m[k] is not None else pl for k, pl in enumerate(places)]
        bent = False
        if bend and sum(len(p.p) for p in exact if p.used) >= 30:
            bends = _bends(exact, places)
            if _helps(exact, places):
                places = [Place(pl.matrix, pl.size, b) if pl is not None else None for pl, b in zip(places, bends)]
                bent = True
        # looked at once more, as they lie now
        last = [p for p in pool.map(lambda t: compare(looks[t.i], looks[t.j], places[t.i], places[t.j], t.i, t.j, 1.5),
                                    [p for p in exact if p.used]) if p is not None]
    how = ["craters" if pl is not None else "" for pl in places]
    out = Placing(places, ref, last, 0.0, how, bent)
    d = [apart(p, places) for p in last]
    out.apart_px = float(np.median(np.concatenate(d))) if d else 0.0
    for p, r in zip(last, d):
        p.left = float(np.median(r))
    _place_the_rest(out, hints, sizes)
    job.step(1.0)
    return out


def apart(p: Pair, places: Sequence[Place | None]) -> np.ndarray:
    """How far the same crater is from itself in two tiles, for each patch, mosaic px."""
    u, v = np.column_stack(places[p.i].to_mosaic(*p.p.T)), np.column_stack(places[p.j].to_mosaic(*p.q.T))
    return np.hypot(*(u - v).T)


def _overlap(a: Place, b: Place) -> float:
    """The part of the smaller tile that both show."""
    s, _ = cv2.intersectConvexConvex(a.outline().astype(np.float32), b.outline().astype(np.float32))
    return s / min(a.size[0] * a.size[1], b.size[0] * b.size[1])


def _may_touch(a: Hint | None, b: Hint | None, sa: tuple[int, int], sb: tuple[int, int]) -> bool:
    if a is None or b is None:
        return True
    room = 1.0 if a.sure and b.sure else 1.25  # (one that the imager could not match may be further off)
    reach = [(sa[c] + sb[c]) / 2 for c in (0, 1)]
    turned = abs(math.sin(math.radians(a.turn_deg))) > 0.3 or abs(math.sin(math.radians(b.turn_deg))) > 0.3
    if turned:
        reach = [max(math.hypot(*sa), math.hypot(*sb))] * 2
    return abs(a.x - b.x) < room * reach[0] and abs(a.y - b.y) < room * reach[1]


def _agree(pairs: list[Pair], sizes, start, ref: int, spread: float, limit: float) -> list[np.ndarray | None]:
    """solve(), leaving out one after the other the pairs that contradict the rest (a wrongly recognised neighbour)."""
    while True:
        m = solve(pairs, sizes, start, ref, spread)
        on = [p for p in pairs if p.used and m[p.i] is not None and m[p.j] is not None]
        worst = max(on, key=lambda p: p.left, default=None)
        if worst is None or worst.left <= limit:
            return m
        worst.used = False
        held = {ref}
        for _ in range(len(sizes)):
            held |= {k for p in pairs if p.used and (p.i in held or p.j in held) for k in (p.i, p.j)}
        if any(start[k] is not None and k not in held for k in (worst.i, worst.j)):
            start = [s if k in held else None for k, s in enumerate(start)]


def _helps(pairs: Sequence[Pair], places: list[Place]) -> bool:
    """Whether bending brings patches closer together that it was not made from (every third one is kept back)."""
    rng = np.random.default_rng(0)
    made, kept = [], []
    for p in pairs:
        if p.used and len(p.p) >= 6:
            out = rng.random(len(p.p)) < 0.33
            made.append(Pair(p.i, p.j, p.p[~out], p.q[~out], p.w[~out]))
            kept.append(Pair(p.i, p.j, p.p[out], p.q[out], p.w[out]))
    if not kept:
        return False
    bends = _bends(made, places)
    bent = [Place(pl.matrix, pl.size, b) if pl is not None else None for pl, b in zip(places, bends)]
    before, after = (np.concatenate([apart(p, pl) for p in kept if len(p.p)]) for pl in (places, bent))
    return float(np.median(after)) < 0.97 * float(np.median(before))


def _beyond_the_list(feats, pairs: list[Pair], todo: list[tuple[int, int]], n: int, pool) -> list[Pair]:
    """Tiles whose craters none of their neighbours in the list shows, compared with all the other tiles: the list may be
    wrong (of another mosaic, or its tiles mixed up)."""
    if len(todo) == n * (n - 1) // 2:
        return []
    main = set(_tree(pairs, n)[2][0])
    asked = set(todo)
    more = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in asked and (i not in main or j not in main)]
    out = []
    for (i, j), r in zip(more, pool.map(lambda t: _recognise(feats[t[0]], feats[t[1]]), more)):
        if r is not None:
            out.append(Pair(i, j, r[0], r[1], np.ones(len(r[0])), r[2]))
    return out


def _from_hints(looks, hints, pairs: list[Pair], todo: list[tuple[int, int]], pool) -> list[Pair]:
    """Neighbours in the list whose craters were not recognised (too few, too dim): the whole overlap compared near the place
    given."""
    have = {(p.i, p.j) for p in pairs}
    left = [t for t in todo if t not in have and hints[t[0]] is not None and hints[t[1]] is not None]
    if not left:
        return []
    # the list tells how far the field had turned, but not which way round that is on the picture: the pairs found tell
    votes = [(hints[p.j].turn_deg - hints[p.i].turn_deg, math.degrees(math.atan2(p.rough[1, 0], p.rough[0, 0]))) for p in pairs
             if hints[p.i] is not None and hints[p.j] is not None]
    way = 1.0 if sum(a * b for a, b in votes) >= 0 else -1.0
    return [p for p in pool.map(lambda t: _slide(looks[t[0]], looks[t[1]], hints[t[0]], hints[t[1]], way, *t), left)
            if p is not None]


def _slide(a: Look, b: Look, ha: Hint, hb: Hint, way: float, i: int, j: int, k: float = 0.25) -> Pair | None:
    """j -> i from the list, corrected by the best match of the overlap (made 4 times smaller)."""
    t = math.radians(way * (hb.turn_deg - ha.turn_deg))
    ta = math.radians(way * ha.turn_deg)
    lin = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    back = np.array([[math.cos(ta), math.sin(ta)], [-math.sin(ta), math.cos(ta)]])
    mid_a, mid_b = (np.array([(s - 1) / 2 for s in v.size]) for v in (a, b))
    at = mid_a + back @ np.array([hb.x - ha.x, hb.y - ha.y])
    m = np.hstack([lin, (at - lin @ mid_b)[:, None]])
    pa, pb = Place(np.array([[1.0, 0, 0], [0, 1, 0]]), a.size), Place(m, b.size)
    ax0, ay0, ax1, ay1 = pa.box()
    bx0, by0, bx1, by1 = pb.box()
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    w, h = int((x1 - x0) * k), int((y1 - y0) * k)
    s = int(min(12, min(w, h) // 5))
    if s < 3:
        return None
    pics = []
    for v, pl in ((a, pa), (b, pb)):
        mx, my = pl.maps(x0, y0, w, h, 1 / k)
        small = cv2.remap(cv2.blur(v.lum, (int(1 / k),) * 2), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pics.append(bandpass(small, 1.0, 5.0))
    f, g = pics
    if float(f.std()) < 1.5 * a.noise * k:
        return None
    r = cv2.matchTemplate(g, f[s:h - s, s:w - s], cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(r)
    if not (0 < u < 2 * s and 0 < v < 2 * s) or best < 0.45:
        return None
    rest = r.copy()
    cv2.circle(rest, (u, v), 4, -1.0, -1)
    if best - float(rest.max()) < 0.1:
        return None
    dx, dy = _top(r[v - 1:v + 2, u - 1:u + 2])
    m[:, 2] -= np.array([u + dx - s, v + dy - s]) / k
    # a few made-up places stand for the match (the exact comparison follows)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    inv = cv2.invertAffineTransform(m)
    return Pair(i, j, p, p @ inv[:, :2].T + inv[:, 2], np.full(len(p), 0.3), m)


def _place_the_rest(out: Placing, hints, sizes) -> None:
    """Tiles that no crater ties to the others: where the imager's list has them, as seen from the tiles that are placed."""
    done = [k for k, pl in enumerate(out.places) if pl is not None and hints[k] is not None]
    left = [k for k, pl in enumerate(out.places) if pl is None]
    if not left or not done:
        return
    mid = {k: np.array([(sizes[k][0] - 1) / 2, (sizes[k][1] - 1) / 2]) for k in range(len(sizes))}
    src = np.array([[hints[k].x, hints[k].y] for k in done], float)
    dst = np.array([np.array(out.places[k].to_mosaic(*mid[k])).ravel() for k in done])
    if len(done) == 1:  # one tile to go by: the list's px are taken as this tile's own, turned as it is
        t = math.radians(out.places[done[0]].turn_deg - hints[done[0]].turn_deg)
        lin = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        g = np.hstack([lin, (dst[0] - lin @ src[0])[:, None]])
    else:
        g, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if g is None:
        return
    off = np.hypot(*(src @ g[:, :2].T + g[:, 2] - dst).T)
    if len(done) > 2 and float(np.median(off)) > 0.25 * min(min(s) for s in sizes):
        return  # the list does not fit the tiles that the craters placed: it tells nothing about the others
    votes = [(hints[k].turn_deg, out.places[k].turn_deg) for k in done]
    way = 1.0 if sum((a - votes[0][0]) * (b - votes[0][1]) for a, b in votes) >= 0 else -1.0
    base = float(np.median([b - way * a for a, b in votes]))
    for k in left:
        if hints[k] is None:
            continue
        t = math.radians(base + way * hints[k].turn_deg)
        lin = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        at = g[:, :2] @ np.array([hints[k].x, hints[k].y]) + g[:, 2]
        out.places[k] = Place(np.hstack([lin, (at - lin @ mid[k])[:, None]]), sizes[k])
        out.how[k] = "list"

"""The edge of the Sun (or the Moon) as a circle, also when only a piece of it is in the picture.

Points where the picture gets dark outward are looked for, the circle that most of them agree on is found (RANSAC, Fischler and
Bolles 1981), and then fitted exactly to where the brightness falls fastest along lines from its centre."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..mosaic.place import sample


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    radius: float
    arc_deg: float = 360.0  # how much of the edge is in the picture
    rms: float = 0.0  # px: how far the edge is from the circle, usually
    width: float = 0.0  # px: over how much the brightness falls (sigma of the blur)

    def distance(self, shape: tuple[int, int], x0: int = 0, y0: int = 0) -> np.ndarray:
        """Of every px from the centre, in radii."""
        y, x = np.ogrid[y0:y0 + shape[0], x0:x0 + shape[1]]
        return (np.hypot(x - np.float32(self.cx), y - np.float32(self.cy)) / np.float32(self.radius)).astype(np.float32)

    def moved(self, dx: float, dy: float) -> Circle:
        return replace(self, cx=self.cx + dx, cy=self.cy + dy)

    def to_json(self) -> dict:
        return {k: round(float(getattr(self, k)), 3) for k in ("cx", "cy", "radius", "arc_deg", "rms", "width")}


def find_circle(lum: np.ndarray, radius: float | None = None, radius_tol: float = 0.05,
                least_arc_deg: float = 12.0) -> Circle | None:
    """lum: the brightness, sky about 0. radius: px, when it is known (from the image scale): then a short piece of the edge is
    enough. None: no edge in the picture."""
    h, w = lum.shape
    k = min(1.0, 700 / max(h, w))
    small = cv2.resize(lum, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else np.asarray(lum, np.float32)
    small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.6)
    start = _guess(small, radius * k if radius else None, radius_tol)
    if start is None:
        return None
    cx, cy, r = start
    c = Circle((cx + 0.5) / k - 0.5, (cy + 0.5) / k - 0.5, r / k)
    c = _exact(lum, c, radius, max(6.0, 6 / k))
    if c is None:
        return None
    c = _exact(lum, c, radius, max(4.0, 3 / k, 3 * c.rms))
    if c is None or c.arc_deg < least_arc_deg or c.rms > max(3.0, 0.02 * c.radius):
        return None
    if radius is None and c.arc_deg < 25 and c.rms > 0.2 * _sagitta(c):  # (nearly straight: any radius would do)
        return None
    return c


def _sagitta(c: Circle) -> float:
    return c.radius * (1 - math.cos(math.radians(min(180.0, c.arc_deg / 2))))


def _guess(a: np.ndarray, radius: float | None, tol: float) -> tuple[float, float, float] | None:
    h, w = a.shape
    top = float(np.percentile(a, 98))
    if top <= 0:
        return None
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8
    g = np.hypot(gx, gy)
    # the edge lies between dark and bright: a few px outward it is dark, inward it is bright
    ux, uy = gx / np.maximum(g, 1e-9), gy / np.maximum(g, 1e-9)
    ys, xs = np.nonzero(g > max(0.012 * top, float(np.percentile(g, 80))))
    if len(xs) < 30:
        return None
    n = 5.0

    def at(d):
        return sample(a, xs + d * ux[ys, xs], ys + d * uy[ys, xs], -1)
    out, inn = at(-n), at(n)
    peak = (g[ys, xs] >= _shifted(g, xs, ys, ux, uy, 1) - 1e-12) & (g[ys, xs] >= _shifted(g, xs, ys, ux, uy, -1) - 1e-12)
    on = peak & (out >= -0.5) & (inn > 1.6 * np.maximum(out, 0)) & (inn > 0.05 * top) & (out < 0.35 * top)
    xs, ys = xs[on].astype(float), ys[on].astype(float)
    if len(xs) < 20:
        return None
    at_px = ys.astype(int), xs.astype(int)
    dx, dy, wt = ux[at_px], uy[at_px], np.sqrt(g[at_px])
    rng = np.random.default_rng(0)
    p = wt / wt.sum()
    best, score = None, 0.0
    lim = 0.2 * min(h, w), 30.0 * max(h, w)
    for _ in range(1500):
        if radius is not None:
            i = int(rng.choice(len(xs), p=p))
            r = radius * float(rng.uniform(1 - tol, 1 + tol))
            cx, cy = xs[i] + r * dx[i], ys[i] + r * dy[i]
        else:
            i = rng.choice(len(xs), 3, p=p)
            c = _through(xs[i], ys[i])
            if c is None:
                continue
            cx, cy, r = c
        if not lim[0] < r < lim[1]:
            continue
        ex, ey = cx - xs, cy - ys
        d = np.hypot(ex, ey)
        fit = (np.abs(d - r) < 1.5) & ((ex * dx + ey * dy) > 0.93 * d)
        s = float(wt[fit].sum())
        if s > score:
            best, score = (cx, cy, r, fit), s
    if best is None or best[3].sum() < 20:
        return None
    cx, cy, r, fit = best
    if radius is None:
        for _ in range(3):
            c = _circle(xs[fit], ys[fit], wt[fit])
            if c is None:
                break
            cx, cy, r = c
            fit = np.abs(np.hypot(xs - cx, ys - cy) - r) < 1.5
    return float(cx), float(cy), float(r)


def _shifted(g, xs, ys, ux, uy, d):
    return sample(g, xs + d * ux[ys, xs], ys + d * uy[ys, xs])


def _through(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
    a = 2 * np.array([[x[1] - x[0], y[1] - y[0]], [x[2] - x[0], y[2] - y[0]]])
    b = np.array([x[1] ** 2 - x[0] ** 2 + y[1] ** 2 - y[0] ** 2, x[2] ** 2 - x[0] ** 2 + y[2] ** 2 - y[0] ** 2])
    if abs(np.linalg.det(a)) < 1e-3:
        return None
    c = np.linalg.solve(a, b)
    return float(c[0]), float(c[1]), float(math.hypot(x[0] - c[0], y[0] - c[1]))


def _circle(x: np.ndarray, y: np.ndarray, w: np.ndarray, start: tuple[float, float, float] | None = None,
            radius: float | None = None,
            rounds: int = 20) -> tuple[float, float, float] | None:
    """The circle whose distance from the points is smallest (Gauss-Newton). radius: held."""
    if start is None:
        m = np.array([np.average(x, weights=w), np.average(y, weights=w)])
        u, v = x - m[0], y - m[1]
        a = np.column_stack([u, v, np.ones_like(u)]) * w[:, None]
        try:
            s = np.linalg.lstsq(a, (u * u + v * v) * w, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        rr = s[2] + (s[0] ** 2 + s[1] ** 2) / 4
        if rr <= 0:
            return None
        start = (s[0] / 2 + m[0], s[1] / 2 + m[1], math.sqrt(rr))
    cx, cy, r = start
    if radius is not None:
        r = radius
    for _ in range(rounds):
        ex, ey = x - cx, y - cy
        d = np.maximum(np.hypot(ex, ey), 1e-9)
        res = d - r
        s = max(0.05, 1.5 * float(np.median(np.abs(res))))
        ww = w / (1 + (res / s) ** 2)
        j = np.column_stack([-ex / d, -ey / d, -np.ones_like(d)])
        if radius is not None:
            j = j[:, :2]
        try:
            step = np.linalg.solve((j * ww[:, None]).T @ j + 1e-12 * np.eye(j.shape[1]), -(j * ww[:, None]).T @ res)
        except np.linalg.LinAlgError:
            return None
        cx, cy = cx + step[0], cy + step[1]
        if radius is None:
            r += step[2]
        if np.abs(step).max() < 1e-4:
            break
    return (cx, cy, r) if r > 0 and math.isfinite(cx + cy + r) else None


def _exact(lum: np.ndarray, c: Circle, radius: float | None, reach: float) -> Circle | None:
    h, w = lum.shape
    n = int(np.clip(2 * math.pi * c.radius / 3, 360, 3600))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    d = np.arange(-reach, reach + 0.01, 0.5)
    ct, st = np.cos(t)[:, None], np.sin(t)[:, None]
    px, py = c.cx + (c.radius + d) * ct, c.cy + (c.radius + d) * st
    inside = ((px > 1) & (px < w - 2) & (py > 1) & (py < h - 2)).all(axis=1)
    if inside.sum() < 12:
        return None
    t, px, py = t[inside], px[inside].astype(np.float32), py[inside].astype(np.float32)
    f = np.asarray(lum, np.float32)
    p = np.empty(px.shape, np.float32)
    for i in range(0, len(px), 4000):
        p[i:i + 4000] = cv2.remap(f, px[i:i + 4000], py[i:i + 4000], cv2.INTER_LINEAR)
    # smoothed along the edge and across it, then the steepest fall
    p = cv2.GaussianBlur(p, (0, 0), 2.0, sigmaY=1.5)
    fall = p[:, :-1] - p[:, 1:]
    i = np.argmax(fall, axis=1)
    top = np.median(np.percentile(p, 95, axis=1))
    rows = np.arange(len(i))
    ok = ((i > 1) & (i < fall.shape[1] - 2) & (fall[rows, i] > 0.15 * np.median(np.max(fall, axis=1)))
          & (p.max(axis=1) > 0.2 * top))
    if ok.sum() < 12:
        return None
    rows, i = rows[ok], i[ok]
    a, b, e = fall[rows, i - 1], fall[rows, i], fall[rows, i + 1]
    den = a - 2 * b + e
    sub = np.where(den < 0, 0.5 * (a - e) / np.where(den < 0, den, -1), 0)
    at = c.radius + d[0] + 0.25 + 0.5 * (i + np.clip(sub, -1, 1))
    x, y = c.cx + at * np.cos(t[ok]), c.cy + at * np.sin(t[ok])
    wt = np.minimum(b, np.percentile(b, 80))
    got = _circle(x, y, wt, (c.cx, c.cy, c.radius), radius)
    if got is None:
        return None
    res = np.hypot(x - got[0], y - got[1]) - got[2]
    s = 1.4826 * float(np.median(np.abs(res)))
    good = np.abs(res) < max(1.0, 4 * s)
    if s > max(2.0, 0.004 * got[2]) or good.sum() < 12 or np.median(p[rows[good], -1]) > 0.5 * np.median(p[rows[good], 0]):
        return None  # a chance row of spots, or an edge with no dark sky behind it
    drop = np.median(p[rows[good], 0] - p[rows[good], -1]) if good.any() else 1.0
    width = float(drop / max(1e-9, 2 * np.median(b[good])) / math.sqrt(2 * math.pi)) if good.any() else 0.0
    arc = 360.0 * good.sum() / n
    return Circle(float(got[0]), float(got[1]), float(got[2]), float(arc), s, width)

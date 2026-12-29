"""The Sun's light made even: what belongs to the Sun (darker toward the limb), to the filter and telescope (one side brighter)
and to the camera (Newton's rings) told apart.

* `profile`: how the brightness falls from the middle to the limb: the usual value on each circle.
* `uneven`: what is left over and is not the same all around: slow changes only, so that no real structure can get into it.
* `rings`: Newton's rings, light and dark stripes from reflections in front of the sensor. They are regular over a large area,
  which nothing on the Sun is: only a pattern of one size and direction that goes on from place to place is taken out.
* `flat_from_frames`: a real flat, from frames in which the Sun moved over the sensor (Kuhn, Lin and Loranz 1991, "Gain
  calibrating nonuniform image-array data using only the image data", PASP 103, 1097): what moves is the Sun, what stays is the
  camera.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..finish.together import by_rows, together
from .limb import Circle


# --- from the middle to the limb ----------------------------------------------------------------------------------------------


@dataclass
class Profile:
    """The usual brightness at each distance from the centre (radii), sky taken out."""

    r: np.ndarray
    value: np.ndarray

    def at(self, dist: np.ndarray) -> np.ndarray:
        return by_rows(lambda d: np.interp(d, self.r, self.value).astype(np.float32), dist)

    @property
    def middle(self) -> float:
        """The brightness of the middle of the disk (or as near to it as the picture goes)."""
        ok = np.isfinite(self.value) & (self.r < 1)
        return float(self.value[ok][:max(3, int(0.05 * ok.sum()))].mean()) if ok.any() else 1.0


@dataclass
class Circles:
    """The px of a picture sorted by the circle around the centre that they lie on."""

    step: float  # from one circle to the next, radii
    px: np.ndarray  # where they are in the picture as one row, circle by circle
    edge: np.ndarray  # where each circle begins among them


def circles(circle: Circle, dist: np.ndarray, reach: float = 1.6) -> Circles:
    step = max(1.0 / circle.radius, 1 / 4000)  # one px
    n = int(reach / step)
    idx = (dist / step).astype(np.int32).ravel()
    px = np.flatnonzero(idx < n)
    idx = idx[px].astype(np.uint16)  # (at most 6400: numbers of 16 bit are sorted many times quicker)
    return Circles(step, px[np.argsort(idx, kind="stable")], np.append(0, np.cumsum(np.bincount(idx, minlength=n))))


def median(v: np.ndarray) -> float:
    """np.median of a row of numbers, without its checks: here it is asked thousands of times."""
    k = len(v) // 2
    if len(v) % 2:
        return np.partition(v, k)[k]
    v = np.partition(v, (k - 1, k))
    return (v[k - 1] + v[k]) / 2


def profile(lum: np.ndarray, circle: Circle, dist: np.ndarray | None = None, reach: float = 1.6,
            on: Circles | None = None) -> Profile:
    """The middle value on each circle (spots, bright areas and prominences are the smaller part of every circle). on: what
    `circles` gives, when several pictures of the same place are looked at."""
    on = on or circles(circle, circle.distance(lum.shape) if dist is None else dist, reach)
    step, edge, v = on.step, on.edge, lum.ravel()[on.px]
    n = len(edge) - 1
    out = np.full(n, np.nan)
    for k in range(n):
        a, b = edge[k], edge[k + 1]
        if b - a >= 24:
            out[k] = median(v[a:b])
        elif b > a and k > 3:
            a = edge[max(0, k - 4)]  # (few px near the centre: a few circles together)
            out[k] = median(v[a:b]) if b - a >= 24 else np.nan
    r = (np.arange(n) + 0.5) * step
    good = np.isfinite(out)
    if good.sum() < 5:
        raise ValueError("Too little of the Sun is in the picture")
    out = np.interp(r, r[good], out[good])
    # smooth where the Sun is smooth, as it is at the limb
    s = cv2.GaussianBlur(out[None, :].astype(np.float64), (0, 0), max(1.0, 0.012 / step), borderType=cv2.BORDER_REPLICATE)[0]
    w = np.clip((0.955 - r) / 0.03, 0, 1)
    return Profile(r, w * s + (1 - w) * out)


def even_factor(p: Profile, dist: np.ndarray, amount: float, edge: bool = False) -> np.ndarray:
    """What to divide by so that the disk is as bright at the limb as in the middle (amount 1), or part of the way. The very
    edge, where the blur lets the brightness fall to nothing, is only lifted with edge=True: the disk then keeps its brightness
    up to the limb and a little beyond, for whoever cuts it off there."""
    v = np.maximum(p.value / max(p.middle, 1e-9), 0.02)
    k = min(int(np.searchsorted(p.r, 0.985)), len(v) - 1)
    out = np.power(np.where(p.r > 0.985, v[k], v), amount)
    if edge:
        out = np.where(p.r > 0.985, out * np.clip(v / v[k], 0.12, 1), out)
    return Profile(p.r, out).at(dist)


# --- one side brighter --------------------------------------------------------------------------------------------------------


def uneven(lum: np.ndarray, circle: Circle | None, p: Profile | None, weight: np.ndarray | None = None) -> np.ndarray:
    """The slow unevenness of the light, 1 where there is none (divide by it).

    With the limb known only changes that differ around the circle are taken (those that do not are the Sun's own darkening), up
    to the third degree. Without it: a tilted and slightly curved plane. Spots and bright areas count little."""
    h, w = lum.shape
    k = max(1, max(h, w) // 300)
    small = cv2.resize(lum, (w // k, h // k), interpolation=cv2.INTER_AREA)
    ys, xs = np.mgrid[0:h // k, 0:w // k]
    x, y = (xs + 0.5) * w / (w // k) - 0.5, (ys + 0.5) * h / (h // k) - 0.5
    ok = (np.ones(small.shape, bool) if weight is None
          else cv2.resize((weight > 0).astype(np.float32), small.shape[::-1], interpolation=cv2.INTER_AREA) > 0.99)
    if circle is not None and p is not None:
        u, v = (x - circle.cx) / circle.radius, (y - circle.cy) / circle.radius
        d = np.hypot(u, v)
        ok &= d < 0.94
        base = p.at(d.astype(np.float32))
        full = circle.arc_deg > 200

        def basis(u, v):
            r2 = u * u + v * v
            out = [u, v, u * u - v * v, 2 * u * v]
            if full:
                out += [u * r2, v * r2, u**3 - 3 * u * v * v, 3 * u * u * v - v**3]
            return np.stack(out, axis=-1)
        where = (circle.cx, circle.cy, circle.radius)
    else:
        where = ((w - 1) / 2, (h - 1) / 2, max(w, h) / 2)
        u, v = (x - where[0]) / where[2], (y - where[1]) / where[2]
        ok &= small > 0.2 * np.percentile(small, 90)
        base = np.full(small.shape, float(np.median(small[ok])) if ok.any() else 1.0)

        def basis(u, v):
            return np.stack([u, v, u * u, u * v, v * v], axis=-1)
    if ok.sum() < 200:
        return np.ones((h, w), np.float32)
    b = basis(u[ok], v[ok])
    b = np.column_stack([b, np.ones(len(b))])
    t = np.log(np.maximum(small[ok] / np.maximum(base[ok], 1e-9), 1e-3))
    ww = np.ones(len(t))
    for _ in range(10):
        c = np.linalg.solve(b.T @ (b * ww[:, None]) + 1e-6 * len(t) * np.eye(b.shape[1]), b.T @ (t * ww))
        res = t - b @ c
        s = max(1e-4, 1.4826 * float(np.median(np.abs(res))))
        ww = 1 / (1 + (res / (1.5 * s)) ** 2) ** 2
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 65), np.linspace(0, h - 1, 65))
    u, v = (gx - where[0]) / where[2], (gy - where[1]) / where[2]
    r = np.hypot(u, v)
    lim = 1.02 if circle is not None else 9.0  # (outside the disk it goes on as at its edge)
    s = np.where(r > lim, lim / np.maximum(r, 1e-9), 1)
    field = np.exp(np.clip(basis(u * s, v * s) @ c[:-1], -0.7, 0.7)).astype(np.float32)
    m = np.array([[64 / max(1, w - 1), 0, 0], [0, 64 / max(1, h - 1), 0]])
    return cv2.warpAffine(field, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# --- Newton's rings -----------------------------------------------------------------------------------------------------------


@dataclass
class Rings:
    pattern: np.ndarray  # to be taken from the evened picture (which is about 1)
    strength: float  # its usual height (rms), part of the brightness, where it is
    period_px: float  # from one light stripe to the next, usually
    share: float  # of the disk


def rings(flat: np.ndarray, inside: np.ndarray, size: int = 192, least: float = 12.0, most: float = 0.12) -> Rings | None:
    """flat: the Sun divided by its usual brightness (about 1); inside: where it is the Sun, well inside the limb. None: no
    regular pattern.

    The picture is looked at in overlapping windows. In each the strongest regular stripes are looked for: a peak in the
    spectrum that stands `least` times (power) above what the Sun has at that size of detail in all other directions. They are
    taken out only where the windows around show nearly the same stripes, and only as much of them as stands above the rest."""
    h, w = flat.shape
    if inside.sum() < math.pi * 350**2:
        size = min(size, 128)
    size = min(size, h // 2 * 2, w // 2 * 2)
    if size < 64:
        return None
    step = size // 2
    # spots and bright areas tell nothing about stripes
    a = flat - 1
    a = a - cv2.GaussianBlur(np.where(inside, a, 0).astype(np.float32), (0, 0), size / 6)
    spread = 1.4826 * float(np.median(np.abs(a[inside]))) if inside.any() else 1.0
    known = inside & (np.abs(a) < 3.5 * spread)
    a = np.where(known, a, 0).astype(np.float32)
    win = np.sqrt(np.outer(*[np.hanning(size + 1)[:-1]] * 2)).astype(np.float32)  # (used twice: the squares add up to 1)
    ky, kx = np.fft.fftfreq(size)[:, None] * size, np.fft.rfftfreq(size)[None, :] * size
    kr = np.hypot(ky, kx)
    ring = np.rint(kr).astype(int)
    lo, hi = 3.5, size / 7.0  # (stripes from 7 px to a third of the window)
    ys = list(range(-step, h - step // 2, step))
    xs = list(range(-step, w - step // 2, step))
    padded = cv2.copyMakeBorder(a, step, size, step, size, cv2.BORDER_REFLECT)
    cover = cv2.copyMakeBorder(known.astype(np.float32), step, size, step, size, cv2.BORDER_CONSTANT, value=0)
    spec, peak, height = {}, {}, {}
    zone = (kr >= lo) & (kr <= hi)
    # the places of each size of detail, one size to a row; the rows are filled up with a last place, which is larger than all
    of = [np.flatnonzero(ring == q) for q in range(1, int(hi) + 3)]
    many = np.array([len(v) for v in of])
    table = np.array([np.pad(v, (0, many.max() - len(v)), constant_values=ring.size) for v in of])
    rows = np.arange(len(of))

    def look(y: int, x: int) -> tuple | None:
        if cover[y + step:y + step + size, x + step:x + step + size].mean() < 0.4:
            return None
        t = padded[y + step:y + step + size, x + step:x + step + size]
        f = np.fft.rfft2((t - t.mean()) * win)
        p = np.abs(f) ** 2
        # what is usual at each size of detail, whatever the direction (the mean of noise is 1.44 times its middle value)
        v = np.sort(np.append(p, np.float32(np.inf))[table], axis=1)
        med = np.append(0.0, (v[rows, (many - 1) // 2] + v[rows, many // 2]) / 2) * 1.44
        med = np.convolve(np.pad(med, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        usual = np.interp(kr, np.arange(len(med)), med)
        soft = cv2.blur(p.astype(np.float32), (2, 2))
        q = np.where(zone, soft / np.maximum(usual, 1e-12), 0)
        i = np.unravel_index(int(np.argmax(q)), q.shape)
        return (f, usual), np.array([ky[i[0], 0], kx[0, i[1]]]), float(q[i])

    for r, seen in enumerate(together([lambda y=y: [look(y, x) for x in xs] for y in ys])):
        for c, v in enumerate(seen):
            if v is not None:
                spec[r, c], peak[r, c], height[r, c] = v
    strong = {}
    for (r, c), k in peak.items():
        if height[r, c] < least:
            continue
        same = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                o = peak.get((r + dr, c + dc))
                if (dr or dc) and o is not None and height[r + dr, c + dc] > 0.4 * least:
                    near = min(np.hypot(*(o - k)), np.hypot(*(o + k)))
                    same += near < max(2.0, 0.3 * np.hypot(*k))
        if same >= 3:
            strong[r, c] = k
    if len(strong) < max(4, 0.12 * len(peak)):
        return None
    # a place between striped ones has the same stripes, even where a spot hides them
    filled, first = {}, next(iter(strong.values()))
    for r, c in peak.keys() - strong.keys():
        around = [strong.get((r + dr, c + dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        around = [k if k @ first > 0 else -k for k in around if k is not None]
        if len(around) >= 3 and np.ptp(around, axis=0).max() < 6:
            filled[r, c] = np.mean(around, axis=0)
    share = len(strong) / len(peak)
    strong.update(filled)
    out = np.zeros_like(padded)
    # what the soft window around a peak has missed is found in the next turn; and past the limb, where nothing is known, the
    # stripes may go on as they like (Papoulis 1975, "A new algorithm in spectral analysis and band-limited extrapolation")
    def stripes(at: tuple[int, int], k: np.ndarray, turn: int) -> np.ndarray:
        y, x = ys[at[0]] + step, xs[at[1]] + step
        f, usual = spec[at]
        if turn:
            t = (padded[y:y + size, x:x + size] - out[y:y + size, x:x + size]) * cover[y:y + size, x:x + size]
            f = np.fft.rfft2((t - t.mean()) * win)
        d = np.minimum(np.hypot(ky - k[0], kx - k[1]), np.hypot(ky + k[0], kx + k[1]))
        near = np.exp(-0.5 * (d / 2.2) ** 2)
        part = near * np.sqrt(np.clip(1 - 2.0 * usual / np.maximum(np.abs(f) ** 2, 1e-12), 0, 1))
        return np.fft.irfft2(f * part, s=(size, size)).astype(np.float32) * win

    windows = list(strong.items())
    for turn in range(5):
        more = np.zeros_like(padded)
        for i in range(0, len(windows), 60):  # (not all at once: on a very large picture they would fill the memory)
            some = windows[i:i + 60]
            for ((r, c), _), v in zip(some, together([lambda at=at, k=k: stripes(at, k, turn) for at, k in some])):
                more[ys[r] + step:ys[r] + step + size, xs[c] + step:xs[c] + step + size] += v
        out += more
    periods = [size / np.hypot(*k) for k in strong.values()]
    pattern = out[step:step + h, step:step + w]
    on = inside & (np.abs(pattern) > 0)
    strength = float(pattern[on].std()) if on.any() else 0.0
    if strength > most or strength < 2e-4:  # (more than that is no reflection)
        return None
    return Rings(np.clip(pattern, -2.5 * most, 2.5 * most), strength, float(np.median(periods)), share)


# --- a flat from the recording itself -----------------------------------------------------------------------------------------


@dataclass
class OwnFlat:
    flat: np.ndarray  # about 1: divide the frames by it
    moved_px: float  # how far the Sun moved between the frames
    why: str = ""


def flat_from_frames(frames: Sequence[np.ndarray], shifts: np.ndarray, black: float = 0.0, rounds: int = 30,
                     coarse: int = 1) -> OwnFlat | None:
    """frames: single frames (or short stacks) as recorded; shifts: (n, 2), where the same place of the Sun is in each frame
    against the first (dx, dy). None when the Sun stood still: then the camera's pattern cannot be told from the Sun.

    What is seen is (Sun moved by the shift) times (flat). Both are looked for in turn, in logarithms: the Sun as the mean of
    all frames laid on each other and freed from the flat, the flat as the mean of what every frame has more than the Sun."""
    sh = np.asarray(shifts, float).reshape(-1, 2)
    moved = float(np.hypot(*np.ptp(sh, axis=0)))
    if len(frames) < 3 or moved < 4:
        return None
    logs, oks = [], []
    top = float(np.percentile(np.asarray(frames[0], np.float32), 95)) - black
    for f in frames:
        v = np.asarray(f, np.float32) - np.float32(black)
        if coarse > 1:
            v = cv2.resize(v, None, fx=1 / coarse, fy=1 / coarse, interpolation=cv2.INTER_AREA)
        ok = cv2.erode((v > 0.15 * top).astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1).astype(np.float32)
        logs.append(np.log(np.maximum(v, 0.05 * top)))
        oks.append(ok)
    sh = sh / coarse
    h, w = logs[0].shape
    flat = np.zeros((h, w), np.float32)

    def shifted(a, dx, dy):
        return cv2.warpAffine(a, np.array([[1, 0, dx], [0, 1, dy]], np.float64), (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    for _ in range(rounds):
        total, count = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for a, ok, (dx, dy) in zip(logs, oks, sh):
            total += shifted((a - flat) * ok, -dx, -dy)
            count += shifted(ok, -dx, -dy)
        sun = np.where(count > 0.5, total / np.maximum(count, 1e-6), 0)
        seen = (count > 0.5).astype(np.float32)
        up, dn = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for a, ok, (dx, dy) in zip(logs, oks, sh):
            o = ok * (shifted(seen, dx, dy) > 0.99)
            up += (a - shifted(sun, dx, dy)) * o
            dn += o
        new = np.where(dn > 0.5, up / np.maximum(dn, 1e-6), 0)
        new -= float(np.mean(new[dn > 0.5])) if (dn > 0.5).any() else 0
        flat = new
    flat = np.exp(flat)
    if coarse > 1:
        flat = cv2.resize(flat, (np.asarray(frames[0]).shape[1], np.asarray(frames[0]).shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    return OwnFlat(flat.astype(np.float32), moved * coarse if coarse > 1 else moved)


def flat_from_recording(rec, frames: int = 80, job=None) -> OwnFlat | None:
    """From a recording of the Sun (io.recording.Recording) that drifted over the sensor. For a camera without colour. None: it
    did not move enough, or there is nothing to follow."""
    from ..jobs import Job
    job = job or Job()
    if rec.colour or rec.bayer:
        return None
    pick = np.unique(np.linspace(0, rec.n - 1, min(frames, rec.n)).astype(int))
    pics, shifts = [], []
    first = None
    k = max(1, max(rec.width, rec.height) // 640)
    for c, i in enumerate(pick):
        job.step(0.6 * c / len(pick), "Making a flat from the recording")
        f = np.asarray(rec.raw(int(i)), np.float32) / rec.full
        s = cv2.resize(f, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        d = cv2.GaussianBlur(s, (0, 0), 1.2) - cv2.GaussianBlur(s, (0, 0), 12)
        if first is None:
            first = d
            hann = cv2.createHanningWindow((d.shape[1], d.shape[0]), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(first, d, hann)
        pics.append(f)
        shifts.append((dx * k, dy * k))
    sh = np.array(shifts)
    sh -= np.median(sh, axis=0)
    # several frames at nearly the same place are averaged first: less noise, and fewer to go through
    if float(np.hypot(*np.ptp(sh, axis=0))) < 4:
        return None
    job.step(0.6)
    out = flat_from_frames(pics, sh, rounds=15, coarse=max(1, k // 2))
    job.step(1.0)
    return out

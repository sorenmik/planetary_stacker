"""Moons beside the planet, followed by themselves.

The air moves a moon otherwise than the planet beside it: their light comes through different air (measured on two real
recordings: 0.1 to 0.2 arcsec, another way every two or three frames of 17 ms). And the moon goes round the planet: Io moves by
its own width in two minutes. A stack in which every frame is laid on the planet therefore blurs the moon twice, and no patch
holds it, as patches sit on the planet.

So each moon gets a small stack of its own, when the stack of the planet is done:

1. Its place is looked for on the stack: a small bright spot that stands apart from the planet.
2. Its path against the planet is found from groups of frames (a line, or a slight bow in a long recording).
3. In every frame that counts, the moon is found by itself. How much of what is found is the air and how much is only the noise of
   one frame is measured: the place is found twice, from two sets of the sensor's pixels that share no noise. What both say
   alike is real; the place is believed by that share (0 for a moon too faint for this: it then follows its path only).
4. The frames are added up with the moon laid on itself, each half of the frames by itself, with the weights they have in the
   planet's stack, and the small picture takes the moon's place in the stack, at the moon's middle place. It is only taken when
   the moon is sharper in it.

No orbit is needed for this, so it works for the moons of every planet, and for a star.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..jobs import Job
from ..model import Stack
from .frames import each_frame

STANDS_OUT = 12.0  # times the noise of the sky's own patterns: a fainter spot is left as it is
MOST = 8  # so many moons at most
OBJECT = 0.04  # of the planet's brightness: what is brighter than this and hangs together with the planet is the planet
ROOM = 10  # px of the recording: how far the moon may go along its path, each way, in one stack
GROUP = 40  # frames that are added up to see the path
HOLDS = 0.5  # the share of groups that must show the moon on its path
LEAST_FRAMES = 20
MOST_BYTES = 1.5e9  # for the pieces of the frames of one moon


@dataclass
class Spot:
    """A moon on a stack, px of the stack."""

    x: float
    y: float
    sigma: float  # how wide its light is
    reach: float  # as far as its light is replaced
    room: float = 1e9  # as far as there is nothing else: neither the planet nor another moon


def find_spots(stack: Stack) -> list[Spot]:
    """Small bright spots that stand apart from the planet, the brightest first."""
    o = stack.outline
    if stack.surface or o is None:
        return []
    k = float(stack.settings.enlarge or 1.0)

    def light(a: np.ndarray) -> np.ndarray:
        return a.mean(axis=2) if a.ndim == 3 else a

    lum = light(stack.image).astype(np.float32)
    h, w = lum.shape
    smooth = cv2.GaussianBlur(lum, (0, 0), 1.5 * k)
    sky = float(np.percentile(smooth, 20))
    yy, xx = np.ogrid[:h, :w]
    disk = (xx - o.cx) ** 2 + (yy - o.cy) ** 2 < (0.7 * o.radius) ** 2
    if not disk.any():
        return []
    level = float(np.median(smooth[disk])) - sky
    if level <= 0:
        return []
    _, labels = cv2.connectedComponents((smooth > sky + OBJECT * level).astype(np.uint8), connectivity=8)
    mine = np.bincount(labels[disk & (labels > 0)]) if (disk & (labels > 0)).any() else None
    if mine is None:
        return []
    planet = labels == int(np.argmax(mine))
    away = cv2.distanceTransform((~planet).astype(np.uint8), cv2.DIST_L2, 5)
    stands = np.zeros_like(lum)
    seen = stack.weight > 0.3 * float(stack.weight.max() or 1)
    seen = cv2.erode(seen.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    for size in (1.5 * k, 3.0 * k):
        def fine(v: np.ndarray, size: float = size) -> np.ndarray:
            return cv2.GaussianBlur(v, (0, 0), size) - cv2.GaussianBlur(v, (0, 0), 2.0 * size)

        d = fine(lum)
        around = (away > 4 * size) & seen
        if around.sum() < 200:
            continue
        noise = fine(0.5 * (light(stack.half_a) - light(stack.half_b)).astype(np.float32))[around]
        own = d[around]
        usual = 1.4826 * max(float(np.median(np.abs(own - np.median(own)))), float(np.median(np.abs(noise))))
        stands = np.maximum(stands, np.where(around, d, 0) / max(usual, 1e-9))
    r = int(np.ceil(4 * k))
    top = cv2.dilate(stands, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    y, x = np.nonzero((stands >= top) & (stands > STANDS_OUT))
    order = np.argsort(-stands[y, x], kind="stable")
    found: list[Spot] = []
    for j in order[:4 * MOST]:
        spot = _measured(lum, int(x[j]), int(y[j]), k)
        if spot is None or len(found) >= MOST:
            continue
        room = float(away[int(round(spot.y)), int(round(spot.x))]) - 1.0
        room = min(room, spot.x - 1, spot.y - 1, w - 2 - spot.x, h - 2 - spot.y)
        for other in found:
            room = min(room, 0.5 * float(np.hypot(other.x - spot.x, other.y - spot.y)))
        spot.reach, spot.room = min(3.3 * spot.sigma + 2 * k, room), room
        if spot.reach > 2.0 * spot.sigma:
            found.append(spot)
    return found


def _measured(lum: np.ndarray, x: int, y: int, k: float) -> Spot | None:
    """The spot at (x, y): its middle and how wide it is, from the pixels above half its height. None: not a spot."""
    h, w = lum.shape
    half = int(np.ceil(14 * k))
    x0, y0, x1, y1 = max(0, x - half), max(0, y - half), min(w, x + half + 1), min(h, y + half + 1)
    sub = cv2.GaussianBlur(lum[y0:y1, x0:x1], (0, 0), 0.7 * k)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    far = np.hypot(xx - x, yy - y)
    ring = far > 0.75 * half
    if ring.sum() < 20:
        return None
    base, peak = float(np.median(sub[ring])), float(sub[y - y0, x - x0])
    if peak <= base:
        return None
    _, labels = cv2.connectedComponents((sub > 0.5 * (base + peak)).astype(np.uint8), connectivity=4)
    body = labels == labels[y - y0, x - x0]
    if (body & ring).any():
        return None  # (it goes on and on: a ring, a wisp of light, an edge)
    v = (sub - base) * body
    total = float(v.sum())
    return Spot(float((v * xx).sum() / total), float((v * yy).sum() / total),
                max(0.8 * k, float(np.sqrt(body.sum() / np.pi)) / 1.1774), 0.0)


# ------------------------------------------------------------------------------------------------- one moon in all the frames
class _Pieces:
    """The piece of every frame with one moon in it."""

    def __init__(self, run, frames: np.ndarray, at: tuple[float, float], half: int, core: float) -> None:
        """at: the moon's place on the reference; half: of the pieces' side, px; core: so far round the moon a frame must
        reach (what is missing further out is filled in from what is there)."""
        step = 2 if run.src.bayer else 1
        self.run, self.size = run, 2 * half + step
        x0 = (np.round(at[0] + run.ox[frames] - half) // step * step).astype(np.int64)
        y0 = (np.round(at[1] + run.oy[frames] - half) // step * step).astype(np.int64)
        x, y = at[0] + run.ox[frames], at[1] + run.oy[frames]
        whole = (x >= core) & (y >= core) & (x <= run.w - 1 - core) & (y <= run.h - 1 - core)
        self.frames, self.x0, self.y0 = frames[whole], x0[whole], y0[whole]
        # a place p of the reference lies in frame i's piece at p + off[i]
        self.off = np.stack([run.ox[self.frames] - self.x0, run.oy[self.frames] - self.y0], 1)
        self.data: np.ndarray | None = None

    def read(self, job: Job) -> None:
        n, w, h = self.size, self.run.w, self.run.h

        def piece(j: int) -> np.ndarray:
            x, y = int(self.x0[j]), int(self.y0[j])
            a = self.run.src.part(int(self.frames[j]), max(x, 0), max(y, 0), min(x + n, w), min(y + n, h))
            if a.shape[:2] == (n, n):
                return a
            # (mirrored at the last pixel, the colours of a sensor's pattern stay in their places)
            return cv2.copyMakeBorder(a, max(-y, 0), max(y + n - h, 0), max(-x, 0), max(x + n - w, 0), cv2.BORDER_REFLECT_101)

        def one(j: int) -> None:
            self.data[j] = piece(j)

        first = piece(0)
        self.data = np.empty((len(self.frames), *first.shape), first.dtype)
        for _ in each_frame(range(len(self.frames)), one, job, workers=self.run.workers):
            pass

    def light(self, part: slice) -> np.ndarray:
        """(m, n, n) float32: the brightness, 1.0 = full scale."""
        a = self.data[part].astype(np.float32)
        if a.ndim == 4:
            a = a.mean(axis=3)
        return a if self.data.dtype == np.float32 else a * np.float32(1.0 / self.run.rec.full)


def _windows(at: np.ndarray, n: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """For places `at` (m, or m x q) in pieces of n pixels: how far each pixel is from it, and its weight in the match."""
    far = np.arange(n, dtype=np.float32) - at[..., None].astype(np.float32)
    return far, np.exp(-0.5 * (far / np.float32(sigma)) ** 2)


def _look(light: np.ndarray, at: np.ndarray, reach: int, sigma: float) -> np.ndarray:
    """In each piece the place, near `at` (m, 2), where a spot of this width fits best: tried pixel by pixel."""
    n = light.shape[1]
    steps = np.arange(-reach, reach + 1)
    wx, wy = (_windows(at[:, c, None] + steps[None], n, sigma)[1] for c in (0, 1))  # (m, q, n)
    fit = np.einsum("mqy,myp->mqp", wy, np.einsum("myx,mpx->myp", light, wx, optimize=True), optimize=True)
    best = fit.reshape(len(fit), -1).argmax(1)
    return at + np.stack([steps[best % len(steps)], steps[best // len(steps)]], 1)


def _centred(light: np.ndarray, at: np.ndarray, sigma: float, rounds: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """The spot's middle in each piece, between pixels, beginning at `at`; and how much light the match found. The light's middle
    under a window as wide as the spot, which is moved along until it stays (for a Gaussian spot that is the best there is)."""
    n, at = light.shape[1], at.astype(np.float64)
    for _ in range(rounds):
        fx, wx = _windows(at[:, 0], n, sigma)
        fy, wy = _windows(at[:, 1], n, sigma)
        rows = np.einsum("myx,mx->my", light, wx, optimize=True)
        total = (rows * wy).sum(1)
        dx = (np.einsum("myx,mx->my", light, wx * fx, optimize=True) * wy).sum(1)
        dy = (rows * wy * fy).sum(1)
        safe = np.where(total > 0, total, 1.0)
        move = np.where((total > 0)[:, None], 2.0 * np.stack([dx, dy], 1) / safe[:, None], 0.0)
        at = at + np.clip(move, -1.5, 1.5)
    return at, total


def _path(t: np.ndarray, p: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """The smooth path through places p (m, 2) at times t: (coefficients, which places lie on it)."""
    on = np.ones(len(t), bool)
    coeff = np.zeros((degree + 1, 2))
    for _ in range(6):
        coeff = np.polynomial.polynomial.polyfit(t[on], p[on], degree)
        off = np.hypot(*(p - np.polynomial.polynomial.polyval(t, coeff).T).T)
        now = off <= max(0.3, 3.0 * 1.2 * float(np.median(off[on])))
        if now.sum() < degree + 2 or (now == on).all():
            break
        on = now
    return coeff, on


def _along(t: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    return np.polynomial.polynomial.polyval(t, coeff).T


def _follow_one(run, weight: np.ndarray, spot: Spot, raw: bool, job: Job) -> dict | None:
    """One moon in every frame with a weight: where it is and its small stack for each half. None: it cannot be followed."""
    k = run.k
    at = ((spot.x + 0.5) / k - 0.5, (spot.y + 0.5) / k - 0.5)  # on the reference, px of the recording
    sigma, reach = spot.sigma / k, spot.reach / k
    # (a match nearer to the planet than two widths would be drawn to its light)
    free = int(max(3, spot.room / k - 2.0 * sigma))
    search = min(int(np.clip(np.ceil(2.5 * sigma), 4, 15)), free)
    half = int(np.ceil(max(reach + 3, 3.0 * sigma + search) + ROOM))
    frames = np.nonzero(weight > 0)[0]
    if len(frames) < LEAST_FRAMES:
        return None
    pieces = _Pieces(run, frames, at, half, reach + 0.5 * search)
    m, n = len(pieces.frames), pieces.size
    if m < max(LEAST_FRAMES, 0.7 * len(frames)) or m * n * n * 2.0 * (3 if run.src.colour else 1) > MOST_BYTES:
        return None
    pieces.read(job.part(0.0, 0.4))
    frames = pieces.frames
    times = run.rec.times
    t = np.asarray(times, np.float64)[frames] if times is not None else frames.astype(np.float64)
    span = float(t[-1] - t[0]) or 1.0
    t = (t - t.mean()) / span
    # the sky, of each colour of the sensor by itself, taken from the rim of all the pieces
    yy, xx = np.mgrid[:n, :n]
    rim = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) > 0.92 * (n - 1) / 2
    some = pieces.light(slice(0, None, max(1, m // 400)))
    sky = np.zeros((n, n), np.float32)
    places = [(yy % 2 == a) & (xx % 2 == b) for a in (0, 1) for b in (0, 1)]
    for q in (places if run.src.bayer else [np.ones((n, n), bool)]):
        sky[q] = np.median(some[:, rim & q]) if (rim & q).any() else 0.0
    # two sets of pixels that share no noise: the two greens of a colour sensor, else the two colours of a chessboard
    if run.src.bayer:
        from .frames import cfa_colours
        greens = [places[2 * a + b] for a in (0, 1) for b in (0, 1) if cfa_colours(run.src.bayer)[a, b] == 1]
        sets = [g.astype(np.float32) for g in greens[:2]]
    else:
        sets = [((yy + xx) % 2 == a).astype(np.float32) for a in (0, 1)]
    gain = run.gain[frames].astype(np.float32)[:, None, None]

    def batch(part: slice) -> np.ndarray:
        return (pieces.light(part) - sky) * gain[part]

    # the path: from groups of frames
    groups = [g for g in np.array_split(np.arange(m), int(np.clip(m // GROUP, 1, 120))) if len(g)]
    where, when = [], []
    for g in groups:
        mean = batch(slice(int(g[0]), int(g[-1]) + 1)).mean(0)[None]
        begin = (np.array(at) + pieces.off[g].mean(0))[None]
        found, _ = _centred(mean, _look(mean, begin, min(ROOM + search, free), 1.2 * sigma), 1.2 * sigma)
        where.append(found[0] - pieces.off[g].mean(0))
        when.append(float(t[g].mean()))
    where, when = np.array(where), np.array(when)
    degree = 0 if len(groups) < 4 else 2 if span > 600 and len(groups) >= 10 and times is not None else 1
    path, on = _path(when, where, degree)
    if len(groups) >= 4 and on.mean() < HOLDS:
        return None
    # each frame by itself
    size = 256
    parts = [slice(a, min(a + size, m)) for a in range(0, m, size)]
    found, both, light = np.zeros((m, 2)), [np.zeros((m, 2)), np.zeros((m, 2))], np.zeros(m)

    def one(part: slice) -> None:
        v = batch(part)
        begin = _along(t[part], path) + pieces.off[part]
        whole, light[part] = _centred(v, _look(v, begin, search, sigma), sigma)
        found[part] = whole - pieces.off[part]
        for s, into in zip(sets, both):  # (from the same place, so that they do not go to different specks)
            into[part] = _centred(v * s, whole, sigma)[0] - pieces.off[part]

    for _ in each_frame(parts, one, job.part(0.4, 0.75), workers=run.workers):
        pass
    fine_path, _ = _path(t, found, degree)
    if np.abs(_along(t, fine_path) - _along(t, path)).max() < 1.5:
        path = fine_path
    line = _along(t, path)
    off = found - line
    usual = float(np.median(light[light > 0])) if (light > 0).any() else 0.0
    good = (np.hypot(*off.T) < search) & (light > 0.35 * usual) & (light < 3.0 * usual)
    trust = wobble = 0.0
    if good.sum() >= LEAST_FRAMES:
        a, b = ((p - line)[good] for p in both)
        a, b = a - np.median(a, 0), b - np.median(b, 0)
        limit = 3.5 * 1.4826 * np.median(np.abs(off[good] - np.median(off[good], 0)))
        calm = (np.abs(a) < 2 * limit).all(1) & (np.abs(b) < 2 * limit).all(1)
        if calm.sum() >= LEAST_FRAMES:
            real = float(np.mean(a[calm] * b[calm]))
            all_ = float(np.mean((off[good][calm] - off[good][calm].mean(0)) ** 2))
            trust = float(np.clip(real / max(all_, 1e-9), 0.0, 1.0))
            wobble = float(np.sqrt(max(real, 0.0)))
    place = line + np.where(good[:, None], trust * off, 0.0)
    # what stays at one place of the sensor while the planet wanders is no moon: a hot pixel, a speck of dust
    on_sensor = place + np.stack([run.ox[frames], run.oy[frames]], 1)
    log = getattr(run.rec, "log", None) or {}
    if "roi_x" in log and "roi_y" in log and len(log["roi_x"]) >= run.rec.n:
        on_sensor = on_sensor + np.stack([np.asarray(log[c], np.float64)[frames] for c in ("roi_x", "roi_y")], 1)
    if on_sensor.std(0).max() < 0.5 * place.std(0).max():
        return None
    w = weight[frames].astype(np.float64)
    middle = (place * w[:, None]).sum(0) / w.sum()
    sums = _added(run, pieces, place, w, middle, reach, raw, job.part(0.75, 1.0))
    return {"middle": middle, "sums": sums, "trust": trust, "wobble": wobble, "frames": m,
            "path": float(np.hypot(*(_along(t[-1:], path) - _along(t[:1], path))[0]))}


def _added(run, pieces: _Pieces, place: np.ndarray, w: np.ndarray, middle: np.ndarray, reach: float, raw: bool, job: Job) -> tuple:
    """The frames added up with the moon at `middle`: (x0, y0 on the stack, for each half its sums of light and of weight)."""
    from .stacker import _Sum
    k, src, ch = run.k, run.src, run.src.channels
    px, py = (middle[0] + 0.5) * k - 0.5, (middle[1] + 0.5) * k - 0.5
    r = int(np.ceil(reach * k)) + 1
    x0, y0 = int(np.floor(px)) - r, int(np.floor(py)) - r
    size = 2 * r + 2
    masks = [m[:pieces.size, :pieces.size] for m in src.colour_masks()] if raw else None  # (every piece begins at an even place)
    # the pixel u of the small picture is found in a frame's piece at u / k + start
    start = np.array([(x0 + 0.5) / k - 0.5, (y0 + 0.5) / k - 0.5]) - middle + place + pieces.off
    halves = [_Sum(size, size, ch, raw) for _ in range(2)]

    def one(js: np.ndarray) -> tuple:
        hf = int(run.half[pieces.frames[js[0]]])
        s = _Sum(size, size, ch, raw)
        for j in js:
            gain, weight = float(run.gain[pieces.frames[j]]), float(w[j])
            f = pieces.data[j]
            pic = src.as_float(f, gain) if raw else np.asarray(src.planes(f, gain), np.float32)
            for c in range(ch):
                a = np.array([[1 / k, 0, start[j, 0] + run.shift[c, 0]], [0, 1 / k, start[j, 1] + run.shift[c, 1]]])
                if ch == 1:
                    a = np.array([[1 / k, 0, start[j, 0]], [0, 1 / k, start[j, 1]]])
                how = (cv2.INTER_LINEAR if raw else cv2.INTER_CUBIC) | cv2.WARP_INVERSE_MAP
                one_colour = pic * masks[c] if raw else pic if ch == 1 else np.ascontiguousarray(pic[..., c])
                s.num[c] += weight * cv2.warpAffine(one_colour, a, (size, size), flags=how, borderMode=cv2.BORDER_REPLICATE)
                if raw:
                    s.den[c] += weight * cv2.warpAffine(masks[c], a, (size, size), flags=how, borderMode=cv2.BORDER_REPLICATE)
            if not raw:
                s.den[0] += weight
        return hf, s

    work = []
    for hf in (0, 1):
        mine = np.nonzero(run.half[pieces.frames] == hf)[0]
        work += [g for g in np.array_split(mine, max(1, len(mine) // 100)) if len(g)]
    for hf, s in each_frame(work, one, job, workers=run.workers):
        halves[hf].num += s.num
        halves[hf].den += s.den
    return x0, y0, halves


def _height(img: np.ndarray, x: float, y: float, sigma: float, reach: float) -> float:
    """How much of the spot's light lies close together: the light under a narrow window at its middle, of all its light."""
    lum = (img.mean(axis=2) if img.ndim == 3 else img).astype(np.float32)
    yy, xx = np.mgrid[:lum.shape[0], :lum.shape[1]]
    far = np.hypot(xx - x, yy - y)
    ring = (far > 0.85 * reach) & (far <= reach)
    base = float(np.median(lum[ring])) if ring.any() else 0.0
    at, _ = _centred((lum - base)[None], np.array([[x, y]]), sigma)
    far = np.hypot(xx - at[0, 0], yy - at[0, 1])
    total = float(((lum - base) * (far < 0.85 * reach)).sum())
    return float(((lum - base) * np.exp(-0.5 * (far / (0.6 * sigma)) ** 2)).sum()) / max(total, 1e-12)


def follow(run, plan: tuple[np.ndarray, np.ndarray | None], raw: bool, stack: Stack, job: Job | None = None) -> None:
    """The moons beside the planet in `stack` (picture and halves) replaced by stacks in which each is followed by itself.
    run, plan, raw: the stacking pass that made it (stacker.py). `stack.info["moons_followed"]` says what was done."""
    from .stacker import _divide
    job = job or Job()
    if not stack.has_halves:
        return
    spots = find_spots(stack)
    whole, cells = plan
    a = run.analysis
    done = []
    for number, spot in enumerate(spots):
        weight = np.asarray(whole, np.float32)
        if cells is not None:
            gy, gx = cells.shape[1:]
            cy, cx = (int(np.clip(v / run.k / a.cell, 0, m - 1)) for v, m in ((spot.y, gy), (spot.x, gx)))
            weight = cells[:, cy, cx].astype(np.float32) / 255
        weight = np.where(run.half >= 0, weight, 0)
        got = _follow_one(run, weight, spot, raw, job.part(number / len(spots), (number + 1) / len(spots)))
        if got is None:
            continue
        x0, y0, (one, two) = got["sums"]
        n = one.num.shape[1]
        if min(float(s.den.min()) for s in (one, two)) <= 0 or x0 < 0 or y0 < 0 or x0 + n > stack.weight.shape[1] \
                or y0 + n > stack.weight.shape[0]:
            continue
        new = {"image": _divide(one.num + two.num, one.den + two.den), "half_a": _divide(one.num, one.den),
               "half_b": _divide(two.num, two.den)}
        here = np.s_[y0:y0 + n, x0:x0 + n]
        x, y = ((v + 0.5) * run.k - 0.5 for v in got["middle"])
        if not stack.colour:
            new = {name: v[..., 0] for name, v in new.items()}
        before, after = (min(_height(v[name], x - x0, y - y0, spot.sigma, spot.reach) for name in ("half_a", "half_b"))
                         for v in ({name: getattr(stack, name)[here] for name in new}, new))
        if after <= before:
            continue
        yy, xx = np.mgrid[y0:y0 + n, x0:x0 + n]
        mix = np.clip((spot.reach - np.hypot(xx - x, yy - y)) / (0.3 * spot.reach), 0, 1).astype(np.float32)
        mix = mix * mix * (3 - 2 * mix)
        mix = mix[..., None] if stack.colour else mix
        for name, v in new.items():
            pic = getattr(stack, name)
            pic[here] = pic[here] * (1 - mix) + v * mix
        done.append({"x": round(float(x), 2), "y": round(float(y), 2), "wobble_px": round(got["wobble"], 3),
                     "trust": round(got["trust"], 3), "path_px": round(got["path"], 2),
                     "sharper": round(after / max(before, 1e-12), 3), "frames": got["frames"]})
    if done:
        stack.info["moons_followed"] = done
    job.step(1.0)

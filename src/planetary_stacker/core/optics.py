"""The telescope's own fixed errors, read from the average picture of a star or of a small moon.

Two errors are looked for. Both come from mirrors or lenses that are not in line or are squeezed, and both make light lopsided:

* **coma**: a tail to one side. It is what collimating takes out;
* **trefoil**: three corners. A squeezed mirror makes it, and collimating does not take it out.

There are two ways, and neither has to know the seeing:

**A star out of focus** (`from_ring`) is a bright ring: the picture of the opening, with the shadow of the secondary mirror in the
middle. Light from a place r (0..1, from the middle of the opening) and the angle a lands where the slope of the wave sends it.
With defocus D and coma C (path differences at the edge) that is a circle of radius 2 D r whose points are moved outwards by
3 C r^2 cos a. So the ring's outer edge is moved by 3 C towards the tail and the edge of the shadow by 3 C o^2 (o: the
obstruction). **The shadow stands off the middle by 3 C (1 - o^2), however far the star is out of focus**, and the air, which blurs
both edges alike to all sides, does not change that. Trefoil T gives the outer edge three corners, 3 T high. The whole ring is
worked out, blurred and fitted: the edges alone say too little once the air has softened them.

**A star in focus, or a moon** (`from_spot`): the model is the opening with coma and trefoil, seen through round, random air, and
for a moon a disk of its known size. What is blurred to all sides alike (seeing, focus, frames laid on each other not quite
exactly) is fitted along with it, so only what is lopsided is taken for an error of the telescope.

Directions are degrees on the picture: 0 to the right, 90 down. Coma points to where its tail points. Trefoil has three corners;
the angle is that of the first. Amounts are path differences in nm, rms over the opening.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

ARCSEC = math.pi / 180 / 3600
SPREAD = 0.35  # px: each pixel of a frame is added to the average picture as a small Gaussian of this width
KEYS = ("coma x", "coma y", "trefoil x", "trefoil y")
RAYS = 90  # directions in which a ring's edges are looked for
CLEAREST = 0.75  # of the ring's light at most is left in the middle of its shadow, else it is not taken for a ring


@dataclass(frozen=True)
class Errors:
    """What was found on one picture. x to the right, y down; nm rms."""

    coma: tuple[float, float]
    trefoil: tuple[float, float]  # (its angle is three times that of a corner)
    misfit: float = 0.0  # what the model leaves over, of the brightest place

    @property
    def coma_nm(self) -> float:
        return math.hypot(*self.coma)

    @property
    def coma_deg(self) -> float:
        return math.degrees(math.atan2(self.coma[1], self.coma[0])) % 360.0

    @property
    def trefoil_nm(self) -> float:
        return math.hypot(*self.trefoil)

    @property
    def trefoil_deg(self) -> float:
        """Of a corner, 0..120."""
        return math.degrees(math.atan2(self.trefoil[1], self.trefoil[0])) / 3.0 % 120.0


class Opening:
    """The telescope's opening on a grid, and what it makes of a point of light."""

    def __init__(self, aperture_m: float, obstruction: float, nm: float, scale: float, n: int = 48) -> None:
        """scale: arcsec per px of the recording."""
        over = 6
        c = ((np.arange(n * over) + 0.5) / over - n / 2) * 2.0 / n
        r = np.hypot(c[None, :], c[:, None])
        fine = ((r <= 1.0) & (r >= obstruction)).astype(np.float32)
        self.mask = cv2.resize(fine, (n, n), interpolation=cv2.INTER_AREA).astype(np.float64)
        self.nm, self.n, self.size = nm, n, 2 * n
        x = (np.arange(n) - (n - 1) / 2) * 2.0 / n
        xx, yy = np.meshgrid(x, x)
        r2 = np.minimum(xx * xx + yy * yy, 1.0)
        self.shapes = {k: self._pure(v) for k, v in (
            ("coma x", r2 * xx), ("coma y", r2 * yy), ("trefoil x", xx ** 3 - 3 * xx * yy ** 2),
            ("trefoil y", 3 * xx ** 2 * yy - yy ** 3))}
        # the frequencies of the transfer function, cycles per px of the recording
        self.f = (np.arange(self.size) - n) * (aperture_m / n) / (nm * 1e-9) * ARCSEC * scale
        self.cutoff = aperture_m / (nm * 1e-9) * ARCSEC * scale
        self.fx, self.fy = np.meshgrid(self.f, self.f)

    def _pure(self, v: np.ndarray) -> np.ndarray:
        """Without its mean and its tilt (they only move the picture), 1 rms over the opening."""
        w = self.mask
        x = np.arange(self.n) - (self.n - 1) / 2
        plane = np.stack([np.ones(self.n ** 2), np.tile(x, self.n), np.repeat(x, self.n)], 1)
        s = np.sqrt(w.ravel())[:, None]
        v = v - (plane @ np.linalg.lstsq(plane * s, v.ravel() * s[:, 0], rcond=None)[0]).reshape(v.shape)
        return v / math.sqrt((v * v * w).sum() / w.sum())

    def transfer(self, errors: np.ndarray) -> np.ndarray:
        """The transfer function with these errors (as KEYS, nm rms) on the grid (fy, fx)."""
        path = sum(e * self.shapes[k] for e, k in zip(errors, KEYS))
        p = self.mask * np.exp(2j * math.pi / self.nm * path)
        light = np.abs(np.fft.fft2(p, (self.size, self.size))) ** 2
        t = np.fft.fftshift(np.fft.fft2(light))
        return t / t[self.n, self.n]


def disk_transfer(k: np.ndarray, radius: float) -> np.ndarray:
    """Of an even disk of this radius, px, at the frequencies k (cycles per px); a point for radius 0."""
    z = 2 * math.pi * radius * k
    u = (np.arange(64) + 0.5) * math.pi / 64
    # 2 J1(z) / z, as the mean of cos(z cos u) with the weight 2 sin^2 u
    return (np.cos(z[..., None] * np.cos(u)) * (2 * np.sin(u) ** 2)).mean(axis=-1)


def _air(k: np.ndarray, cutoff: float) -> np.ndarray:
    """-log of what the air leaves of a pattern, for D/r0 = 1 (Fried 1966: frames laid on each other)."""
    u = np.minimum(k / cutoff, 1.0)
    return 3.44 * u ** (5 / 3) * (1.0 - u ** (1 / 3))


# ---------------------------------------------------------------------------------------------------- a star in focus, a moon
def from_spot(light: np.ndarray, step: float, opening: Opening, radius: float = 0.0, rounds: int = 14) -> Errors:
    """light: the average picture, its middle in the middle of an odd grid of `step` px of the recording; radius: of the moon's
    disk, px of the recording (0: a star)."""
    n = light.shape[0]
    at = (np.arange(n) - n // 2) * step
    X, Y = np.meshgrid(at, at)
    use = np.hypot(X, Y) < at[-1] - step
    wave = np.exp(2j * math.pi * at[:, None] * opening.f[None])
    fx, fy = opening.fx, opening.fy
    k = np.hypot(fx, fy)
    fixed = disk_transfer(k, radius) * np.sinc(fx) * np.sinc(fy) * np.exp(-2 * (math.pi * SPREAD) ** 2 * k ** 2)
    air = _air(k, opening.cutoff)
    sky = np.stack([np.ones(int(use.sum())), X[use], Y[use]], 1)
    y = light[use].astype(np.float64)

    def picture(transfer: np.ndarray, q: np.ndarray) -> np.ndarray:
        """q: place x, y; D/r0 of the air ^ (5/3); an even blur, wider along one direction (three numbers, px^2)."""
        t = transfer * fixed * np.exp(-2j * math.pi * (fx * q[0] + fy * q[1]) - q[2] * air
                                      - 2 * math.pi ** 2 * (q[3] * fx ** 2 + q[4] * fy ** 2 + 2 * q[5] * fx * fy))
        return (wave @ t @ wave.T).real[use]

    def left(model: np.ndarray) -> tuple[np.ndarray, float]:
        a = np.column_stack([model, sky])
        s = np.linalg.lstsq(a, y, rcond=None)[0]
        return y - a @ s, float(s[0])

    e = np.zeros(4)
    # to start with: the air that makes the picture as wide as it is
    q = min((np.array([0.0, 0.0, d ** (5 / 3), 0.0, 0.0, 0.0]) for d in (1.0, 2.0, 3.0, 4.5, 7.0, 10.0, 15.0)),
            key=lambda v: float((left(picture(opening.transfer(e), v))[0] ** 2).sum()))
    # (the last three are held a little: a round blur and more air look nearly the same)
    steps_e, steps_q = 4.0, np.array([0.05, 0.05, 0.05 * q[2] + 0.05, 0.05, 0.05, 0.05])
    hold = np.array([0.0] * 6 + [0.0, 0.02, 0.02, 0.02])
    damp = 1e-3
    transfer = opening.transfer(e)
    now = picture(transfer, q)
    rest, height = left(now)
    cost = float((rest ** 2).sum())
    for _ in range(rounds):
        cols = []
        for i in range(4):
            d = e.copy()
            d[i] += steps_e
            cols.append((picture(opening.transfer(d), q) - now) * height / steps_e)
        for i in range(6):
            d = q.copy()
            d[i] += steps_q[i]
            cols.append((picture(transfer, d) - now) * height / steps_q[i])
        a = np.column_stack([*cols, now, sky])
        ata, atb = a.T @ a, a.T @ rest
        size = np.diag(ata).copy()
        hold_all = np.concatenate([hold * size[:10].mean(), np.zeros(4)])
        better = False
        for _try in range(5):
            move = np.linalg.solve(ata + np.diag(damp * size + hold_all + 1e-12 * size.max()), atb)
            de = np.clip(move[:4], -30, 30)
            e2 = e + de
            q2 = q + np.clip(move[4:10], -np.array([1, 1, 0.5 * q[2] + 1, 1, 1, 1]), np.array([1, 1, 0.5 * q[2] + 1, 1, 1, 1]))
            q2[2] = max(q2[2], 0.0)
            # an even blur is never less than none
            q2[3:5] = np.maximum(q2[3:5], 0.0)
            most = math.sqrt(q2[3] * q2[4])
            q2[5] = float(np.clip(q2[5], -most, most))
            t2 = opening.transfer(e2)
            p2 = picture(t2, q2)
            r2, h2 = left(p2)
            c2 = float((r2 ** 2).sum())
            if c2 < cost:
                better = True
                break
            damp *= 8
        if not better:
            break
        done = cost - c2 < 1e-5 * cost
        e, q, transfer, now, rest, height, cost = e2, q2, t2, p2, r2, h2, c2
        damp = max(damp / 5, 1e-6)
        if done:
            break
    top = float(light[use].max() - np.median(light[~use])) if (~use).any() else float(light.max())
    return Errors((float(e[0]), float(e[1])), (float(e[2]), float(e[3])), float(np.sqrt((rest ** 2).mean())) / max(top, 1e-12))


# ------------------------------------------------------------------------------------------------------- a star out of focus
@dataclass(frozen=True)
class Ring:
    """A star out of focus, px of the picture it was found on."""

    x: float  # the middle of the outer edge
    y: float
    radius: float
    inner: float  # radius of the shadow in the middle
    hole: tuple[float, float]  # the middle of the shadow, from the middle of the outer edge
    corners: tuple[float, float]  # how far the outer edge goes out with three corners (cos, sin of three times the angle)
    oval: tuple[float, float]  # ... and as an oval (cos, sin of twice the angle)


def find_ring(light: np.ndarray) -> Ring | None:
    """The ring of a star out of focus on a picture with nothing else on it. None: no ring with a clear shadow in its middle."""
    a = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 1.0)
    sky = float(np.median(np.concatenate([a[:3].ravel(), a[-3:].ravel(), a[:, :3].ravel(), a[:, -3:].ravel()])))
    a = a - sky
    top = float(np.percentile(a, 99.5))
    if top <= 0:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats((a > 0.35 * top).astype(np.uint8), connectivity=4)
    if count < 2:
        return None
    body = (labels == 1 + int(np.argmax(stats[1:, 4]))).astype(np.uint8)
    edges, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(body), [max(edges, key=cv2.contourArea)], -1, 1, -1)
    m = cv2.moments(filled, True)
    if m["m00"] < 60:
        return None
    x, y, r = m["m10"] / m["m00"], m["m01"] / m["m00"], math.sqrt(m["m00"] / math.pi)
    inside = np.hypot(*np.meshgrid(np.arange(a.shape[1]) - x, np.arange(a.shape[0]) - y)) < 0.8 * r
    # the shadow: the darkest place well inside
    calm = cv2.GaussianBlur(a, (0, 0), max(1.0, 0.05 * r))
    low = float(np.min(np.where(inside, calm, np.inf)))
    angle = np.arange(RAYS) * 2 * math.pi / RAYS
    cos, sin = np.cos(angle), np.sin(angle)
    far = np.arange(0.0, 1.6 * r + 4, 0.25)
    got = None
    for _ in range(4):
        rays = cv2.remap(a, (x + far[None] * cos[:, None]).astype(np.float32), (y + far[None] * sin[:, None]).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        on = (far > 0.2 * r) & (far < 1.1 * r)
        level = np.sort(rays[:, on], axis=1)[:, -max(3, on.sum() // 3):].mean(axis=1)  # of the bright part in this direction
        if low > CLEAREST * float(np.median(level)):
            return None
        outer, inner = np.empty(RAYS), np.empty(RAYS)
        for i in range(RAYS):
            line, half_out, half_in = rays[i], 0.5 * level[i], 0.5 * (level[i] + low)
            dark = int(np.argmin(np.where(far < 0.75 * r, line, np.inf)))  # (in the very middle light bends to a bright dot)
            bright = dark + np.nonzero(line[dark:] > 0.8 * level[i])[0]
            if not len(bright):
                return None
            first, last = bright[0], bright[-1]
            j = last + int(np.argmax(line[last:] < half_out))
            outer[i] = _between(far, line, j, half_out) if j > last else np.nan
            back = line[dark:first + 1][::-1]
            j = first - int(np.argmax(back < half_in))
            inner[i] = _between(far, line, j + 1, half_in) if j < first and line[dark] < half_in else np.nan
        if np.isnan(outer).mean() > 0.1 or np.isnan(inner).mean() > 0.25:
            return None
        o, q = _waves(angle, outer), _waves(angle, inner)
        got = o, q
        x, y = x + o[1], y + o[2]
        if math.hypot(o[1], o[2]) < 0.005:
            break
    o, q = got
    return Ring(float(x), float(y), float(o[0]), float(q[0]), (float(q[1] - o[1]), float(q[2] - o[2])),
                (float(o[5]), float(o[6])), (float(o[3]), float(o[4])))


def _between(far: np.ndarray, line: np.ndarray, j: int, level: float) -> float:
    """Where the line crosses the level between the samples j - 1 and j."""
    j = int(np.clip(j, 1, len(far) - 1))
    d = float(line[j] - line[j - 1])
    return float(far[j - 1] + (np.clip((level - line[j - 1]) / d, 0, 1) if d else 0.5) * (far[j] - far[j - 1]))


def _waves(angle: np.ndarray, r: np.ndarray) -> np.ndarray:
    """An edge's distance over the angle as: mean; cos, sin of once, twice and three times the angle. Outliers do not count."""
    a = np.stack([np.ones_like(angle)] + [f(k * angle) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
    ok = np.isfinite(r)
    for _ in range(4):
        s = np.linalg.lstsq(a[ok], r[ok], rcond=None)[0]
        off = np.abs(np.where(np.isfinite(r), r, np.inf) - a @ s)
        ok = off < max(4 * 1.4826 * float(np.median(off[np.isfinite(off)])), 0.05)
    return s


class _Waves:
    """The ring as the waves make it, seen through round, random air: the opening's light with a large defocus, for a few of the
    colours in the filter, blurred. The edges of such a ring have bright lines along them, which rays alone do not give."""

    COLOURS = (-0.75, 0.0, 0.75)  # of half the filter's width

    def __init__(self, light: np.ndarray, ring: Ring, aperture_m: float, scale: float, nm: float, band_nm: float) -> None:
        self.cell = nm * 1e-9 / (2 * aperture_m) / ARCSEC / scale  # of the grid, px of the picture
        widest = ring.radius / self.cell  # in cells
        self.n = n = 2 * int(math.ceil(max(1.3 * widest / 2 + 12, 28)) + 4) if widest < MOST_CELLS else 0
        if not n:
            raise ValueError("The star is too far out of focus")
        self.half = min(int(1.45 * widest + 6), n - 2)
        at = np.arange(-self.half, self.half + 1)
        # each cell is a mean over its own size, when it is larger than a pixel
        soft = 0.4 * math.sqrt(max(self.cell ** 2 - 1, 0.0))
        a = light.astype(np.float32)
        a = cv2.GaussianBlur(a, (0, 0), soft) if soft > 0.3 else a
        x, y = (ring.x + at * self.cell).astype(np.float32), (ring.y + at * self.cell).astype(np.float32)
        a = cv2.remap(a, *np.meshgrid(x, y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        self.light = a / a.max()
        self.own = (soft ** 2 + 1 / 6) / self.cell ** 2  # its blur by the pixels and by this
        X, Y = np.meshgrid(at, at)
        self.use = np.hypot(X, Y) <= self.half
        self.sky = np.stack([np.ones(int(self.use.sum())), X[self.use] / self.half, Y[self.use] / self.half], 1)
        u = (np.arange(n) - (n - 1) / 2) * 2 / n
        x, y = np.meshgrid(u, u)
        self.r = np.hypot(x, y)
        r2 = np.minimum(self.r ** 2, 1.02)
        # lengths of the wave are counted in nm at the edge; the place in cells is a slope too
        self.shapes = np.stack([x, y, r2, r2 * r2, r2 * x, r2 * y, x ** 3 - 3 * x * y * y, 3 * x * x * y - y ** 3, x * x - y * y,
                                2 * x * y])
        self.per_cell = nm / 4  # a slope of so many nm from the middle to the edge moves the light by one cell
        self.waves = [(nm + c * band_nm / 2) for c in self.COLOURS]
        self.sizes = [int(round(2 * n * w / nm)) for w in self.waves]
        k = np.hypot(np.fft.fftfreq(2 * n)[:, None], np.fft.rfftfreq(2 * n)[None])
        self.k, self.fan = k, 2 * n

    def picture(self, q: np.ndarray) -> np.ndarray:
        """q: the factors of the shapes, nm; obstruction; the air, (D/r0)^(5/3); an even blur, cells^2."""
        path = np.tensordot(q[:10], self.shapes, 1)
        soft = self.n / 2
        opening = np.clip((1 - self.r) * soft + 0.5, 0, 1) * np.clip((self.r - q[10]) * soft + 0.5, 0, 1)
        out = 0.0
        h, m = self.half, self.fan
        for w, size in zip(self.waves, self.sizes):
            p = np.abs(np.fft.fft2(opening * np.exp(2j * math.pi / w * path), (size, size))) ** 2
            at = np.arange(-h, h + 1) % size
            out = out + p[np.ix_(at, at)] / p.sum()
        big = np.zeros((m, m))
        big[:2 * h + 1, :2 * h + 1] = out
        u = 2 * self.k  # (the finest pattern of the opening has two cells)
        blur = np.exp(-3.44 * q[11] * u ** (5 / 3) - 2 * math.pi ** 2 * (q[12] + self.own) * self.k ** 2)
        return np.fft.irfft2(np.fft.rfft2(big) * blur, (m, m))[:2 * h + 1, :2 * h + 1][self.use]

    STEP = np.array([20.0, 20, 20, 10, 10, 10, 6, 6, 8, 8, 0.01, 0.3, 0.3])
    MOST = np.array([300.0, 300, 400, 200, 200, 200, 100, 100, 100, 100, 0.05, 4, 4])

    def solve(self, q: np.ndarray, rounds: int = 16) -> tuple[np.ndarray, float]:
        """The numbers that come closest, beginning at q; and what is left, of the ring's brightness."""
        y = self.light[self.use]
        many = len(self.STEP)

        def left(v: np.ndarray) -> tuple:
            m = self.picture(v)
            m = m / m.max()
            a = np.column_stack([m, self.sky])
            s = np.linalg.lstsq(a, y, rcond=None)[0]
            rest = y - a @ s
            return m, rest, float(s[0]), float(rest @ rest)

        now, rest, height, cost = left(q)
        damp = 1e-2
        for _ in range(rounds):
            cols = [(self._scaled(q + self.STEP * (np.arange(many) == i)) - now) * height for i in range(many)]  # (each step is 1)
            a = np.column_stack([*cols, now, self.sky])
            ata, atb = a.T @ a, a.T @ rest
            size = np.diag(ata) + 1e-6 * np.diag(ata)[:many].max()
            for _try in range(6):
                d = np.linalg.solve(ata + np.diag(size * damp), atb)[:many] * self.STEP
                new = q + np.clip(d, -self.MOST, self.MOST)
                new[10], new[11], new[12] = float(np.clip(new[10], 0.02, 0.75)), max(new[11], 0.0), max(new[12], 0.0)
                got = left(new)
                if got[3] < cost:
                    break
                damp *= 6
            else:
                break
            done = cost - got[3] < 1e-3 * cost
            q, (now, rest, height, cost), damp = new, got, max(damp / 6, 1e-6)
            if done:
                break
        return q, math.sqrt(cost / len(y))

    def _scaled(self, q: np.ndarray) -> np.ndarray:
        m = self.picture(q)
        return m / m.max()


MOST_CELLS = 230  # half a wavelength over the aperture each: the largest ring's radius that is worked out


def from_ring(light: np.ndarray, ring: Ring, aperture_m: float, scale: float, nm: float = 535.0, band_nm: float = 90.0,
              start: np.ndarray | None = None) -> tuple[Errors, Ring, np.ndarray]:
    """light: the picture on which `ring` was found; scale: its arcsec per px; nm, band_nm: the middle and the width of the
    colours it was taken in. start: what an earlier fit of the same star gave (quicker). Also the ring as the fit has it: its
    size and its shadow, without the air; and the fit's numbers, to start another one with."""
    w = _Waves(light, ring, aperture_m, scale, nm, band_nm)
    o = float(np.clip(ring.inner / ring.radius, 0.1, 0.6))
    if start is None:
        coma = [-v / w.cell * w.per_cell / (3 * (1 - o * o)) for v in ring.hole]
        radius = ring.radius / w.cell * w.per_cell
        first = np.array([0, 0, radius / 2, 0, *coma, 0, 0, 0, 0, o, 4.0, 0.5])
        first[:2] = -3 * first[4:6]  # (the outer edge's middle was found, the fit wants the light's own)
        start, _ = w.solve(first, 6)
        q, misfit = w.solve(start, 14)
    else:
        q, misfit = w.solve(start, 8)
    o = float(q[10])
    c, t = q[4:6] * _coma_rms(o), q[6:8] * _trefoil_rms(o)

    def far(r: float) -> float:  # where a place of the opening sends its light, px
        return abs(2 * q[2] * r + 4 * q[3] * r ** 3) / w.per_cell * w.cell

    px = w.cell / w.per_cell
    found = Ring(ring.x + float(q[0] + 3 * q[4]) * px, ring.y + float(q[1] + 3 * q[5]) * px, far(1.0), far(o),
                 (float(-3 * (1 - o * o) * q[4]) * px, float(-3 * (1 - o * o) * q[5]) * px), ring.corners, ring.oval)
    return Errors((float(c[0]), float(c[1])), (float(t[0]), float(t[1])), misfit), found, q


def _coma_rms(o: float) -> float:
    """What r^3 cos a is over a ring-shaped opening, rms, when the tilt that is in it is taken out."""
    def mean(p: int) -> float:  # of r^p
        return 2 / (p + 2) * (1 - o ** (p + 2)) / (1 - o * o)
    return math.sqrt(0.5 * (mean(6) - mean(4) ** 2 / mean(2)))


def _trefoil_rms(o: float) -> float:
    return math.sqrt(0.5 * 2 / 8 * (1 - o ** 8) / (1 - o * o))

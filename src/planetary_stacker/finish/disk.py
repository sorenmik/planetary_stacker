"""The planet's disk as a smooth model: a darker-towards-the-limb ellipse seen through the blur.

Sharpening a bright disk on a black sky makes rings along the limb: the edge holds detail of every size, and the sizes that the
noise has swallowed are missing afterwards. So the edge is taken out before sharpening and put back clean after it:

    picture = model seen through the blur + rest          (the rest has no edge left)
    result  = model with a clean edge + sharpened rest

The model is fitted to the picture: outline (an ellipse), how fast it darkens towards the limb (brightness ~ mu ** q, mu the
cosine of the angle to the line of sight: Minnaert's law at full phase), a brightness and a small shift of the edge for each
direction, and the width of the blur. The blur found here is what the sharpening takes out (the edge of a planet is the one
place where the truth is known: it is sharp).

Away from opposition the Sun shines on the planet a little from the side (Jupiter: up to 11.6 degrees). One side of the disk
then ends sharply and the other fades out within a few px. A model that is the same all the way round takes that for more blur
and for a limb in another place, and sharpening makes a dark and a bright line of the difference, along the limb. So the model
is lit from where the Sun stood (`Limb.sun`, `fit_disk`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np

from ..model import Outline
from .blur import Blur, _j0, freq_grid, nelder_mead

N_ANGLES = 180
STEP = 0.5  # px between samples along a ray


def luminance(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else img.mean(axis=2)


def lit_mask(lum: np.ndarray, part: float = 0.12) -> tuple[np.ndarray, float]:
    """(where the object is, its typical bright level). Sky, faint moons and the night side are outside."""
    soft = cv2.GaussianBlur(lum, (0, 0), 2.0)
    level = float(np.percentile(soft, 99.5))
    return soft > part * level, level


def main_part(mask: np.ndarray, outline: Outline | None = None) -> np.ndarray:
    """The mask without what does not belong to the object: only the piece that holds the outline's centre (without an
    outline: the largest piece) stays. Moons, and writing burnt into the frames (a date), are other pieces."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask
    keep = 0
    if outline is not None:
        x, y = int(round(outline.cx)), int(round(outline.cy))
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
            keep = int(labels[y, x])
    if keep == 0:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == keep


def soft_window(mask: np.ndarray, margin: float, taper: float) -> np.ndarray:
    """0..1: 1 well inside the mask, falling smoothly to 0 at `margin` px from its edge (and at the picture's edge)."""
    m = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    m[1:-1, 1:-1] = mask
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1]
    t = np.clip((d - margin) / max(taper, 1e-6), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _axes(o: Outline) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors on the picture: across the pole, and towards the pole."""
    a = math.radians(o.pole_deg)
    return np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)])


def _rays(o: Outline, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample places along N_ANGLES rays: x px from the limb (negative: inside). Gives map_x, map_y, each ray's length."""
    t = np.arange(N_ANGLES) * (2 * math.pi / N_ANGLES)
    a, b = o.radius, o.radius * o.ratio
    ray = np.hypot(a * np.cos(t), b * np.sin(t))
    rho = 1 + x[None, :] / ray[:, None]
    p1, p2 = a * rho * np.cos(t)[:, None], b * rho * np.sin(t)[:, None]
    e1, e2 = _axes(o)
    return (o.cx + p1 * e1[0] + p2 * e2[0]).astype(np.float32), (o.cy + p1 * e1[1] + p2 * e2[1]).astype(np.float32), ray


def unwrap(img: np.ndarray, o: Outline, x: np.ndarray) -> np.ndarray:
    """The picture along the rays: (N_ANGLES, len(x))."""
    mx, my, _ = _rays(o, x)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _conic(px: np.ndarray, py: np.ndarray, w: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Ellipse through weighted points: centre, half axes (long, short), angle of the long axis (radians, picture x to y)."""
    mx, my = float(np.average(px, weights=w)), float(np.average(py, weights=w))
    s = float(np.sqrt(np.average((px - mx) ** 2 + (py - my) ** 2, weights=w))) or 1.0
    x, y = (px - mx) / s, (py - my) / s
    m = np.stack([x * x, x * y, y * y, x, y], axis=1) * w[:, None]
    try:
        A, B, C, D, E = np.linalg.lstsq(m, w, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    den = 4 * A * C - B * B
    if den <= 1e-9:
        return None
    x0, y0 = (B * E - 2 * C * D) / den, (B * D - 2 * A * E) / den
    f = 1 + A * x0 * x0 + B * x0 * y0 + C * y0 * y0  # A(x-x0)^2 + ... = f
    q = np.array([[A, B / 2], [B / 2, C]]) / f
    ev, evec = np.linalg.eigh(q)
    if ev[0] <= 0:
        return None
    long_, short = 1 / math.sqrt(ev[0]), 1 / math.sqrt(ev[1])
    ang = math.atan2(evec[1, 0], evec[0, 0])
    return mx + x0 * s, my + y0 * s, long_ * s, short * s, ang


def find_outline(lum: np.ndarray, start: Outline | None = None, rounds: int = 3) -> Outline | None:
    """The disk's edge as an ellipse, from where the brightness falls fastest along rays from the centre. None when the picture
    has no disk in it (a surface, or the disk is cut off)."""
    found = _outline(lum, start, rounds, 90, N_ANGLES // 4)
    # when a tenth of the edge and more is far steeper than the rest (a large polar cap on Mars), the rest seems to be none.
    # Then the usual steepness is what counts, and most of the way round has to lie on the ellipse
    if found is None:
        found = _outline(lum, start, rounds, 50, N_ANGLES * 2 // 3)
    if found is None and start is not None and start.radius < NEAR_DISK:
        # (round a planet of a few pixels the start holds all of its blurred light, and can be twice too large)
        found = _outline(lum, replace(start, radius=0.65 * start.radius), rounds, 90, N_ANGLES // 4)
    return found


def _outline(lum: np.ndarray, start: Outline | None, rounds: int, steep: float, enough: int) -> Outline | None:
    """steep: the percentile of the steepness round the edge that counts as usual; enough: directions that have to agree."""
    h, w = lum.shape
    if start is None:
        mask, _ = lit_mask(lum)
        if mask.sum() < 50 or mask.sum() > 0.85 * mask.size:
            return None
        ys, xs = np.nonzero(mask)
        start = Outline(float(xs.mean()), float(ys.mean()), float(math.sqrt(mask.sum() / math.pi)))
    o = start
    soft = cv2.GaussianBlur(lum, (0, 0), 1.0)
    for _ in range(rounds):
        reach = max(6.0, 0.3 * o.radius)
        x = np.arange(-reach, reach + STEP, STEP)
        mx, my, _ = _rays(o, x)
        p = cv2.remap(soft, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g = -(p[:, 2:] - p[:, :-2])
        g = cv2.GaussianBlur(g, (0, 0), sigmaX=1.5, sigmaY=0.01)
        i = np.argmax(g, axis=1)
        ok = (i > 0) & (i < g.shape[1] - 1)
        ii = np.clip(i, 1, g.shape[1] - 2)
        r = np.arange(len(i))
        g0, g1, g2 = g[r, ii - 1], g[r, ii], g[r, ii + 1]
        sub = 0.5 * (g0 - g2) / np.minimum(g0 - 2 * g1 + g2, -1e-12)
        pos = ii + 1 + np.clip(sub, -1, 1)  # index into x (g is shifted by one)
        wgt = np.where(ok, g1, 0.0)
        inside_pic = (mx[r, ii] > 1) & (mx[r, ii] < w - 2) & (my[r, ii] > 1) & (my[r, ii] < h - 2)
        wgt = np.where(inside_pic & (wgt > 0.35 * np.percentile(wgt, steep)), wgt, 0.0)
        if (wgt > 0).sum() < N_ANGLES // 3:
            return None
        frac = pos - np.floor(pos)
        j = np.clip(np.floor(pos).astype(int), 0, len(x) - 2)
        ex = mx[r, j] * (1 - frac) + mx[r, j + 1] * frac
        ey = my[r, j] * (1 - frac) + my[r, j + 1] * frac
        keep = wgt > 0
        fit = None
        for _ in range(3):  # drop what lies off the ellipse (a moon, a shadow, Saturn's rings crossing)
            fit = _conic(ex[keep], ey[keep], np.sqrt(wgt[keep]))
            if fit is None:
                return None
            cx, cy, a, b, ang = fit
            dx, dy = ex - cx, ey - cy
            u, v = dx * math.cos(ang) + dy * math.sin(ang), -dx * math.sin(ang) + dy * math.cos(ang)
            off = (np.hypot(u / a, v / b) - 1) * math.sqrt(a * b)
            spread = 1.5 * float(np.median(np.abs(off[keep]))) + 0.3
            keep = (wgt > 0) & (np.abs(off) < 3 * spread)
            if keep.sum() < enough:
                return None
        cx, cy, a, b, ang = fit
        if not (0.5 * o.radius < a < 2 * o.radius) or b / a < 0.6:
            return None
        # the pole lies along the short axis; of its two ends the one nearer to where it was
        pole = math.degrees(ang) % 180  # the long axis from x towards y is the pole clockwise from up
        if b / a > 0.985:
            pole = o.pole_deg
        elif abs(((pole - o.pole_deg + 180) % 360) - 180) > 90:
            pole = (pole + 180) % 360
        o = Outline(cx, cy, a, b / a, pole, o.mirrored)
    return o


@lru_cache(maxsize=1)
def _hankel() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tables for blurring a round disk exactly (Hankel transform, there and back), in units of the disk's radius."""
    rho_in = (np.arange(1000) + 0.5) / 1000
    kap = (np.arange(1500) + 0.5) * 0.2
    rho_out = np.linspace(0.4, 1.6, 601)
    fwd = (_j0(2 * math.pi * kap[:, None] * rho_in[None, :]) * rho_in[None, :] * (2 * math.pi / 1000)).astype(np.float32)
    back = (_j0(2 * math.pi * rho_out[:, None] * kap[None, :]) * kap[None, :] * (2 * math.pi * 0.2)).astype(np.float32)
    return rho_in, kap, rho_out, fwd, back


NEAR_DISK = 60.0  # px: up to this radius the sky beside the disk is near in radii, and `_hankel_far` is used


@lru_cache(maxsize=1)
def _hankel_far() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same for a small disk, from its middle to ten radii out: where the sky beside a planet of a few pixels is measured is
    many of its radii away."""
    rho_in = (np.arange(1000) + 0.5) / 1000
    kap = (np.arange(1200) + 0.5) * 0.05
    rho_out = np.concatenate([np.arange(0, 0.4, 0.01), np.arange(0.4, 1.6, 0.0025), np.arange(1.6, 3.0, 0.02), np.arange(3.0, 10.05, 0.1)])
    fwd = (_j0(2 * math.pi * kap[:, None] * rho_in[None, :]) * rho_in[None, :] * (2 * math.pi / 1000)).astype(np.float32)
    back = (_j0(2 * math.pi * rho_out[:, None] * kap[None, :]) * kap[None, :] * (2 * math.pi * 0.05)).astype(np.float32)
    return rho_in, kap, rho_out, fwd, back


def _side_light(rho: np.ndarray, mu: np.ndarray, cosine: np.ndarray | float, angle: float, q: float) -> np.ndarray:
    """How much brighter or darker a place of the disk is than with the Sun right behind us, when it shines from `angle`
    (radians) beside that; cosine: of the direction on the disk from the Sun's side to the place's. Minnaert's law is
    mu0 ** k * mu ** (k - 1), mu0 the cosine of the Sun's angle at the place; with the Sun behind us that is mu ** q with
    q = 2 k - 1, so what is left is (mu0 / mu) ** k."""
    mu0 = mu * math.cos(angle) + rho * cosine * math.sin(angle)
    # (right at the limb mu is 0 and the law has no end there; a pixel's mean does)
    return np.power(np.clip(mu0 / np.maximum(mu, 1e-3), 0.0, 8.0), 0.5 * (1.0 + q))


SIDES = np.linspace(-1.0, 1.0, 21)  # cosines of the direction from the Sun's side, for which profiles are worked out


def profile_model(x: np.ndarray, radius: float, q: float, blur: Blur, channel: int = 0,
                  side: tuple[float, float] | None = None) -> np.ndarray:
    """Brightness across the limb of a round disk seen through `blur`, at x px from the limb (negative: inside). Two rows:
    a disk that darkens as mu ** q, and the same times (1 - r / radius), with which the fit lets the brightness rise or fall
    towards the centre.

    Exact for a round disk up to 400 px radius (the blur of a round picture is a Hankel transform). For larger ones in one
    dimension: the blur along the ray is the blur's line spread, whose transform is a cut through the blur's own (the
    projection-slice theorem); that neglects the limb's curvature, which is right when the blur is small beside the disk.

    side: (phase angle, slope): instead, for each of `SIDES`, what is added when the Sun shines from the side: how that changes
    from one direction to the next is so slow that each is worked out as if it were the same all the way round."""

    def rows(rho: np.ndarray, mu: np.ndarray, s: np.ndarray) -> list[np.ndarray]:
        if side is None:
            return [s, s * (1 - rho).astype(s.dtype)]
        s = s * np.maximum(1 + side[1] * (1 - rho), 0.05)
        return [(s * (_side_light(rho, mu, c, side[0], q) - 1)).astype(s.dtype) for c in SIDES]
    if radius <= 400:
        rho_in, kap, rho_out, fwd, back = _hankel_far() if radius <= NEAR_DISK else _hankel()
        kink = 2 * math.pi * (kap[1] - kap[0]) ** 2 / 24
        mu = np.sqrt(1 - rho_in * rho_in)
        otf = blur.otf((kap / radius).astype(np.float32), channel)
        out = []
        if side is not None:  # (the same as below for all rows at once)
            ft = fwd @ np.stack(rows(rho_in, mu, np.power(mu, q).astype(np.float32)), axis=1)
            g = back @ (ft * otf[:, None]) - kink * ft[0]
            return np.array([np.interp(1 + x / radius, rho_out, g[:, i]) for i in range(g.shape[1])])
        for f in rows(rho_in, mu, np.power(mu, q).astype(np.float32)):
            ft = fwd @ f
            # summing k * F(k) in steps, from half a step on, is off by a constant (the kink of |k| at 0): taken out
            g = back @ (ft * otf) - kink * float(ft[0])
            out.append(np.interp(1 + x / radius, rho_out, g))
        return np.array(out)
    n, dx = 4096, 0.25
    while n * dx < 2.4 * radius + 200:
        n *= 2
    g = (np.arange(n) - n // 2) * dx
    r = np.abs(radius + g) / radius
    mu = np.sqrt(np.clip(1 - r * r, 0, 1))
    s = np.power(mu, q) if q > 1e-3 else (r < 1).astype(np.float64)
    otf = blur.otf(np.fft.rfftfreq(n, dx).astype(np.float32), channel)
    return np.array([np.interp(x, g, np.fft.irfft(np.fft.rfft(f) * otf, n)) for f in rows(np.minimum(r, 1), mu, s)])


@dataclass
class Limb:
    """The fitted disk. amp and shift: for each of N_ANGLES directions (and each colour for amp) the brightness of the model and
    how far the edge lies outside the outline there, px."""

    outline: Outline
    q: list[float]  # for each colour
    amp: np.ndarray  # (colours, N_ANGLES)
    shift: np.ndarray  # (N_ANGLES,)
    blur: Blur
    seeing: list[float]  # the air's part of the blur for each colour, px
    slope: list[float] | None = None  # for each colour: how the brightness changes towards the centre (see profile_model)
    misfit: float = 0.0  # what the model leaves at the limb, as a part of the disk's brightness
    grow: list[float] | None = None  # for each colour: how far its limb lies outside the outline, px (a planet with haze,
    # or a lens that draws blue larger, has a disk of another size in each colour)
    lost: list[float] | None = None  # for each colour: the disk's light that was taken away with the sky's level (the blur's
    # wide wings reach to where that is measured, and haze reaches far)
    lit: np.ndarray | None = None  # for a disk lit from the side: how much of a limb there is in each direction, 1..0
    # (0: it ends in the dark there). None: the limb is lit all the way round
    sun: tuple[float, float] | None = None  # the Sun's light: how far from behind us it comes (the phase angle) and from which
    # direction on the disk (from the right of the pole towards the pole), radians. None: from right behind us

    def _size(self, channel: int) -> float:
        """The disk of this colour is this many times the outline."""
        if not self.grow:
            return 1.0
        o = self.outline
        return 1.0 + self.grow[min(channel, len(self.grow) - 1)] / (o.radius * math.sqrt(o.ratio))

    def blur_of(self, channel: int) -> Blur:
        return self.blur.with_seeing(self.seeing[min(channel, len(self.seeing) - 1)])

    def beyond(self, shape: tuple[int, int], channel: int = 0) -> np.ndarray:
        """How far outside this colour's disk each place lies, px (negative: inside)."""
        rho, _, ray = self._grid(shape, 1)
        return ((rho / self._size(channel) - 1.0) * ray).astype(np.float32)

    def darkening(self, shape: tuple[int, int], channel: int = 0, floor: float = 0.25) -> np.ndarray:
        """mu ** q inside the disk (not below `floor`), 1 outside: for evening the limb darkening out."""
        rho, _, _ = self._grid(shape, 1)
        rho = rho / self._size(channel)
        mu = np.sqrt(np.clip(1 - rho * rho, 0, 1))
        dark = np.power(mu, self.q[min(channel, len(self.q) - 1)]) * self._from_side(rho, mu, self._grid(shape, 1)[1], channel)
        return np.where(rho < 1, np.maximum(dark, floor), 1.0).astype(np.float32)

    def _from_side(self, rho: np.ndarray, mu: np.ndarray, ti: np.ndarray, channel: int) -> np.ndarray | float:
        """How much brighter or darker each place is for the Sun's shining from the side (see `sun`)."""
        if self.sun is None:
            return 1.0
        cosine = np.cos(ti * (2 * math.pi / N_ANGLES) - self.sun[1])
        return _side_light(rho, mu, cosine, self.sun[0], self.q[min(channel, len(self.q) - 1)])

    def _grid(self, shape: tuple[int, int], ss: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (tuple(shape), ss)
        if ss == 1 and getattr(self, "_kept", (None,))[0] == key:
            return self._kept[1]
        out = self._grid_made(shape, ss)
        if ss == 1:
            self._kept = (key, out)
        return out

    def _grid_made(self, shape: tuple[int, int], ss: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = shape
        o = self.outline
        e1, e2 = _axes(o)
        y, x = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32)
        x, y = (x + 0.5) / ss - 0.5 - o.cx, (y + 0.5) / ss - 0.5 - o.cy
        p1, p2 = (x * e1[0] + y * e1[1]) / o.radius, (x * e2[0] + y * e2[1]) / (o.radius * o.ratio)
        t = np.arctan2(p2, p1) % (2 * math.pi)
        ti = t * (N_ANGLES / (2 * math.pi))
        ray = np.hypot(o.radius * np.cos(t), o.radius * o.ratio * np.sin(t))
        ang = np.arange(N_ANGLES + 1, dtype=np.float32)
        d = np.interp(ti, ang, np.append(self.shift, self.shift[0])).astype(np.float32)
        rho = np.hypot(p1, p2) * ray / (ray + d)
        return rho.astype(np.float32), ti.astype(np.float32), ray

    def lit_at(self, shape: tuple[int, int]) -> np.ndarray:
        """How much of a limb there is in each place's direction, 0..1 (see `lit`)."""
        if self.lit is None:
            return np.ones(shape, np.float32)
        ang = np.arange(N_ANGLES + 1, dtype=np.float32)
        return np.interp(self._grid(shape, 1)[1], ang, np.append(self.lit, self.lit[0])).astype(np.float32)

    def sharp(self, shape: tuple[int, int], supersample: int = 2) -> np.ndarray:
        """The model without blur: (h, w, colours)."""
        ss = supersample
        rho, ti, _ = self._grid(shape, ss)
        blend = np.clip((rho - 0.45) / 0.4, 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        ang = np.arange(N_ANGLES + 1, dtype=np.float32)
        out, whole = [], rho
        for c in range(self.amp.shape[0]):
            rho = whole / self._size(c)
            mu = np.sqrt(np.clip(1 - rho * rho, 0, 1))
            amp = np.interp(ti, ang, np.append(self.amp[c], self.amp[c, 0]))
            amp = self.amp[c].mean() + (amp - self.amp[c].mean()) * blend
            if self.slope:
                amp = amp * np.maximum(1 + self.slope[c] * (1 - np.minimum(rho, 1)), 0.05)
            s = (amp * np.power(mu, self.q[c]) * self._from_side(rho, mu, ti, c)).astype(np.float32)
            out.append(cv2.resize(s, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) if ss > 1 else s)
        return np.dstack(out)

    def along_limb(self, res: np.ndarray, inner: float, outer: float, smooth_deg: float = 20.0,
                   finer: float = 0.0) -> np.ndarray:
        """The part of a sharpened picture (h, w, colours; the model already taken out) that runs along the limb: its
        average over about `smooth_deg` of the limb's direction, from `inner` px inside to `outer` px outside. Nothing real
        follows the limb all the way round (the darkening is in the model, the sky is empty), so this is what sharpening
        made of the model's small misfit: rings and rinds. Take it away. finer: only what is finer than so many px (a sigma)
        across the limb; there a moon or a shadow close to the limb, which stands out of all other directions, is left alone."""
        h, w = res.shape[:2]
        x = np.arange(-inner, outer + STEP, STEP)
        mx, my, _ = _rays(self.outline, x)
        ux, uy = mx - self.outline.cx, my - self.outline.cy
        n = np.hypot(ux, uy) + 1e-9
        mx, my = (mx + self.shift[:, None] * ux / n).astype(np.float32), (my + self.shift[:, None] * uy / n).astype(np.float32)
        t = np.clip((x + inner) / max(0.5 * inner, 1e-6), 0, 1) * np.clip((outer - x) / max(0.3 * outer, 1e-6), 0, 1)
        taper = (t * t * (3 - 2 * t)).astype(np.float32)
        sigma = smooth_deg / (360.0 / N_ANGLES)
        pad = int(3 * sigma) + 1
        rho, ti, ray = self._grid((h, w), 1)
        px = (((rho - 1) * ray + inner) / STEP).astype(np.float32)
        out = np.zeros_like(res)
        for c in range(res.shape[2]):
            pol = cv2.remap(np.ascontiguousarray(res[..., c]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if finer > 0:
                pol = pol - cv2.GaussianBlur(pol, (0, 0), sigmaX=finer / STEP, sigmaY=0.01, borderType=cv2.BORDER_REPLICATE)
                usual = 4.0 * np.median(np.abs(pol), axis=0)
                pol = np.clip(pol, -usual, usual)
            wide = np.concatenate([pol[-pad:], pol, pol[:pad]], axis=0)
            wide = cv2.GaussianBlur(wide, (0, 0), sigmaX=0.01, sigmaY=sigma)[pad:-pad] * taper[None, :]
            wide = np.concatenate([wide, wide[:1]], axis=0)
            out[..., c] = cv2.remap(wide, px, ti, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    def through(self, sharp: np.ndarray, blurs: list[Blur] | None = None) -> np.ndarray:
        """The model as the telescope shows it: each colour through its blur, and less what is lost with the sky's level."""
        halo = blurs[0] if blurs else self.blur
        # (room for the halo's light that leaves the picture; of a very wide one the far end is nearly even, and is in `lost`)
        pad = 24 + min(int(3 * halo.halo_reach), max(sharp.shape[:2]))
        o, (h, w) = self.outline, sharp.shape[:2]
        if min(o.cx, o.cy, w - 1 - o.cx, h - 1 - o.cy) < o.radius + 4.0:
            # the disk is cut off by the frame: its light goes on outside, and comes back in through the blur
            whole = replace(self, outline=replace(o, cx=o.cx + pad, cy=o.cy + pad)).sharp((h + 2 * pad, w + 2 * pad))
            whole[pad:-pad, pad:-pad] = sharp
        else:
            whole = cv2.copyMakeBorder(sharp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            whole = whole.reshape(h + 2 * pad, w + 2 * pad, -1)
        out = []
        for c in range(sharp.shape[2]):
            a = whole[..., c]
            b = blurs[c] if blurs else self.blur_of(c)
            out.append(np.fft.irfft2(np.fft.rfft2(a) * b.otf(freq_grid(a.shape), c), s=a.shape)[pad:-pad, pad:-pad]
                       - (self.lost[c] if self.lost else 0.0))
        return np.dstack(out).astype(np.float32)


def _smooth_round(v: np.ndarray, wgt: np.ndarray, sigma: float) -> np.ndarray:
    """Smoothed around the circle, weighted (directions with weight 0 are filled in from their neighbours)."""
    n = len(v)
    k = np.exp(-0.5 * (np.arange(-3 * int(sigma) - 1, 3 * int(sigma) + 2) / sigma) ** 2)
    pad = len(k) // 2
    def conv(a):
        return np.convolve(np.concatenate([a[-pad:], a, a[:pad]]), k, mode="valid")
    return conv(v * wgt) / np.maximum(conv(wgt), 1e-9) if n else v


def _slow_round(v: np.ndarray, wgt: np.ndarray, waves: int = 4) -> np.ndarray:
    """The part of v (one value for each direction round the disk) that changes slowly: up to `waves` waves round the circle,
    fitted with weights. A limb that is off its ellipse is so in this way (the centre, the flattening, a slight warp); what
    changes faster is a belt or a zone meeting the limb, and following it would make the limb many-sided. In the directions
    without weight it goes at most `GAP` px beyond what it is in the others: nothing holds the waves there, and on a very blurred
    Mars they ran 1,800 px away."""
    t = np.arange(len(v)) * (2 * math.pi / len(v))
    basis = np.stack([np.ones(len(v))] + [f(m * t) for m in range(1, waves + 1) for f in (np.cos, np.sin)], axis=1)
    w = np.sqrt(np.maximum(wgt, 0.0))
    sol, *_ = np.linalg.lstsq(basis * w[:, None], v * w, rcond=None)
    got = basis @ sol
    seen = got[w > 0]
    return np.clip(got, seen.min() - GAP, seen.max() + GAP) if seen.size else got


def _centred(limb: Limb) -> Limb:
    """The same edge with its outline in the middle of it: what the directions' shifts have in common (the centre lies
    elsewhere, the disk is wider or flatter) goes into the outline."""
    o, t = limb.outline, np.arange(N_ANGLES) * (2 * math.pi / N_ANGLES)
    c0 = float(limb.shift.mean())
    c1, s1, c2 = (2 * float(np.mean(limb.shift * wave)) for wave in (np.cos(t), np.sin(t), np.cos(2 * t)))
    e1, e2 = _axes(o)
    wide, high = o.radius + c0 + c2, o.radius * o.ratio + c0 - c2
    new = replace(o, cx=float(o.cx + c1 * e1[0] + s1 * e2[0]), cy=float(o.cy + c1 * e1[1] + s1 * e2[1]), radius=float(wide),
                  ratio=float(high / wide))
    ray = np.hypot(o.radius * np.cos(t), o.radius * o.ratio * np.sin(t))
    p1, p2 = o.radius * np.cos(t) * (1 + limb.shift / ray) - c1, o.radius * o.ratio * np.sin(t) * (1 + limb.shift / ray) - s1
    at = np.unwrap(np.arctan2(p2 / high, p1 / wide))  # the direction in the new outline in which each point of the edge lies
    far = np.hypot(p1, p2) - np.hypot(wide * np.cos(at), high * np.sin(at))

    def again(v: np.ndarray) -> np.ndarray:
        return np.interp(t, np.concatenate([at - 2 * math.pi, at, at + 2 * math.pi]), np.tile(v, 3)).astype(np.float32)
    return replace(limb, outline=new, shift=again(far), amp=np.array([again(a) for a in limb.amp], np.float32))


GAP = 1.0
BRIGHTER = 1.8  # times the limb's middle brightness: such directions are no plain limb (dark belts and bright zones reach from
# 0.7 to 1.5 times, the polar cap of Mars twice)
EDGE = 2.0  # times the seeing: how far inside the limb still counts fully when the limb is fitted
GLOW_NEAR = 3.5  # times the blur's width: the narrowest glow (the sigma of a Gaussian). Narrower ones are the blur's own wings
GLOW_FAR = 0.6  # times the disk's radius: the widest. What a wider one lays beside the limb, this one can stand for
HALO_LEAST = 0.03  # of the light: less glow than this is left to the blur's wings, as it is without haze
HALO_PART = 0.2  # the same where only a part of the limb is free (Saturn in its rings, whose light lies beside the limb too)
HALO_BETTER = 0.8  # times the misfit without a glow: only a fit that is so much better is taken
HALO_DISK = 10.0  # times the blur's width: on a disk with a smaller radius no glow is taken
GLOW_FROM = 1.2  # times the blur's width: from so far outside the limb on, the light there tells how much glow there is
FARTHEST = 0.4  # of the radius: an edge fitted so far from the outline lies where the look at it ends, and is none (Saturn's rings taken
# for a disk). On blurred planets of a few pixels it was 0.31 at most
# On a disk that is small beside its blur many limbs look the same, and the one that fits best by chance can have a dark middle or
# another size in each colour. There the limb may be only what the limbs of large planets were found to be (each: on a small disk, on
# a large one):
SMALL = (3.0, 6.0)  # the disk's radius in widths of the blur: small up to the first, large from the second on
SLOPES = ((-0.35, 0.7), (-0.8, 3.0))  # how the brightness changes towards the middle (see `profile_model`)
APART = ((0.2, 0.35, 0.015), (1.0, 4.0, 0.15))  # how far one colour can be from all together: darkening, slope, size (of the radius)
SHAPES = (0.8, 2.0)  # of the blur's wings: from wide ones (haze, a stack of sharp and less sharp frames) to a Gaussian's


def _clip_params(q: float, see: float, shp: float) -> tuple[float, float, float]:
    # q between a flat disk (the Moon) and a matt ball lit from the front (mu ** 1)
    return min(max(q, 0.0), 1.0), min(max(abs(see), 0.05), 60.0), min(max(shp, SHAPES[0]), SHAPES[1])


def _glow_rows(radius: float, q: float, blur: Blur, channel: int, reach: tuple[float, float]) -> tuple:
    """What a glow around the disk can be made of: the limb's profile of a disk mu ** q seen through Gaussians, from
    `GLOW_NEAR` times the blur's width to `GLOW_FAR` times the disk's radius. (their sigmas in px, places from the limb in px,
    the profile of each at these places, from how far outside the limb the glow is read)."""
    wide = blur.fwhm(channel)
    near, far = GLOW_NEAR * wide, GLOW_FAR * radius
    sigmas = np.geomspace(near, far, 3) if far > 2.0 * near else np.array([far])
    at = np.arange(reach[0] - 6.0, reach[1] + 6.0 + STEP, STEP)
    rows = [profile_model(at, radius, q, Blur(0.0, halo=1.0, halo_px=float(sg)))[0] for sg in sigmas]
    return sigmas, at, np.array(rows), GLOW_FROM * wide


def _between(small: tuple, large: tuple, blurs: float) -> tuple:
    """What holds on a disk with a radius of so many blurs, from what holds on a small one and on a large one (see `SMALL`)."""
    return tuple(float(np.interp(blurs, SMALL, v)) for v in zip(small, large))


def _fit_profile(x: np.ndarray, target: np.ndarray, wx: np.ndarray, radius: float, blur: Blur, channel: int, q: float,
                 dr: float = 0.0, sky_at: float | None = None,
                 glow: tuple | None = None,
                 slopes: tuple[float, float] | None = None) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """The model profile with the best brightness and slope: (profile, brightness, slope, light lost with the sky's level,
    brightness of each part of the glow).

    sky_at: how far from the limb the sky's level was measured, px. The blur's wings reach there, and what they hold was
    taken from the whole picture as if it were sky. Left out of the fit, this makes the blur of every stack come out too
    wide and its wings too short: by a fifth in a clear night, and by more than twice in haze.

    glow: from `_glow_rows`. Thin cloud, dew and dust spread a part of the light far around the planet. That light is wide
    and weak, the blur narrow: with the glow fitted beside it (as much of each width as the profile wants, never less than
    none) the blur stays what the edge itself says. Left to the blur's own wings, haze made it come out up to twice too
    wide, and a little haze a quarter too narrow."""
    xs = x - dr if sky_at is None else np.append(x, sky_at) - dr
    b = profile_model(xs, radius, q, blur, channel)
    there = np.zeros(2)
    if sky_at is not None:
        b, there = b[:, :-1] - b[:, -1:], b[:, -1]

    least, most = slopes or _between(*SLOPES, radius / max(blur.seeing, 1e-3))

    def disk(of: np.ndarray) -> tuple[float, float]:
        sol, *_ = np.linalg.lstsq((b * wx).T, of * wx, rcond=None)
        amp = float(sol[0]) if abs(sol[0]) > 1e-12 else 1e-12
        slope = float(np.clip(sol[1] / amp, least, most))
        if slope != sol[1] / amp and least > SLOPES[1][0]:  # (held back: the brightness that goes with this slope)
            m = (b[0] + slope * b[1]) * wx
            amp = float(m @ (of * wx)) / max(float(m @ m), 1e-20) or 1e-12
        return amp, slope

    amp, slope = disk(target)
    parts, lost = np.zeros(0), 0.0
    if glow is not None:
        g = np.array([np.interp(xs, glow[1], row) for row in glow[2]])
        g, g_there = g[:, :-1] - g[:, -1:], g[:, -1]
        # how much glow there is, is read outside the disk alone, beyond the blur's own reach: inside, a glow, the darkening
        # towards the limb and the brightness of the middle all look alike, and each could stand for the others
        out = wx * (x - dr > glow[3])
        for _ in range(2):  # (the disk's brightness and the glow hang on each other a little)
            parts = _not_negative((g * out).T, (target - amp * (b[0] + slope * b[1])) * out)
            amp, slope = disk(target - parts @ g)
        lost = float(parts @ g_there)
        return amp * (b[0] + slope * b[1]) + parts @ g, amp, slope, amp * float(there[0] + slope * there[1]) + lost, parts
    return amp * (b[0] + slope * b[1]), amp, slope, amp * float(there[0] + slope * there[1]), parts


def _not_negative(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The amounts of the columns of `a` that come closest to y, none of them below 0 (the one that wants to be is left out, and
    the rest fitted again)."""
    use, sol = np.ones(a.shape[1], bool), np.zeros(a.shape[1])
    while use.any():
        sol[:] = 0.0
        sol[use], *_ = np.linalg.lstsq(a[:, use], y, rcond=None)
        if sol.min() >= 0:
            break
        use[int(np.argmin(sol))] = False
    return sol


def _more_light(q: float, slope: float) -> float:
    """So many times the light of a disk mu ** q has the model's disk, whose brightness changes towards the centre by `slope`."""
    rho = (np.arange(400) + 0.5) / 400
    plain = np.power(np.sqrt(1 - rho * rho), q) * rho
    return float(1.0 + slope * np.sum(plain * (1 - rho)) / np.sum(plain))


def free_limb(lum: np.ndarray, outline: Outline, level: float) -> np.ndarray:
    """For each of N_ANGLES directions: is the limb there seen against the empty sky? (Not where Saturn's rings pass.)"""
    r = outline.radius
    mx, my, _ = _rays(outline, np.arange(0.15 * r, 0.5 * r, 1.0))
    beyond = cv2.remap(cv2.GaussianBlur(lum, (0, 0), 1.5), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    free = (beyond.max(axis=1) < 0.12 * level).astype(np.uint8)
    # not right beside a ring either
    n = max(1, N_ANGLES // 36)
    return np.array([free[np.arange(i - n, i + n + 1) % N_ANGLES].all() for i in range(N_ANGLES)])


RINGS = 2.27  # how far the outer edge of Saturn's ring A lies out, in radii of the globe (136,775 km of 60,268 km)
GLOBE_DARKENS = 0.8  # Saturn's brightness falls towards the limb about as mu ** this


def globe_in_rings(lit: np.ndarray, pole_deg: float) -> Outline | None:
    """Saturn's globe, found from its rings: their outer edge lies at a known distance, and the globe in their middle. lit:
    where the planet and its rings are; pole_deg: of the short axis of that. For a recording without a time, whose rings
    nobody can work out. None: this is not as high and wide as Saturn is."""
    ys, xs = np.nonzero(lit)
    if len(xs) < 200:
        return None
    a = math.radians(pole_deg)
    ex, ey = math.cos(a), math.sin(a)
    (u0, u1), (v0, v1) = (np.percentile(w, (0.05, 99.95)) for w in (xs * ex + ys * ey, xs * ey - ys * ex))
    r = 0.5 * (u1 - u0) / RINGS
    if not 0.8 < 0.5 * (v1 - v0) / max(r, 1e-6) < 1.4:  # (wide open rings are a little higher than the globe)
        return None
    u, v = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    return Outline(float(u * ex + v * ey), float(u * ey - v * ex), float(r), 0.92, pole_deg)


def _edge_width(p: np.ndarray, x: np.ndarray, near: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of each row (brightness at x px from the limb, outwards): (where the light falls fastest, how fast, over how many px
    outwards of there the slope drops to one half). nan: it does not, or the light falls and rises again inside (a ring)."""
    p = cv2.GaussianBlur(np.ascontiguousarray(p, np.float32), (0, 0), sigmaX=1.0 / (x[1] - x[0]), sigmaY=0.01)
    d = cv2.GaussianBlur(p[:, :-2] - p[:, 2:], (0, 0), sigmaX=0.5 / (x[1] - x[0]), sigmaY=0.01)
    at, rows = x[1:-1], np.arange(len(d))
    i = np.argmax(np.where(np.abs(at) < near, d, -np.inf), axis=1)
    top, wide = d[rows, i], np.full(len(d), np.nan)
    for q in rows[top > 0]:
        if i[q] and d[q, :i[q]].min() < -0.06 * top[q]:
            continue
        v = d[q, i[q]:]
        j = int(np.argmax(v < 0.5 * top[q]))
        if j:
            wide[q] = (x[1] - x[0]) * (j - 1 + (v[j - 1] - 0.5 * top[q]) / (v[j - 1] - v[j]))
    return at[i], top, wide


def globe_blur(lum: np.ndarray, globe: Outline, base: Blur, channel: int = 0) -> Blur | None:
    """The blur of a Saturn with open rings, from the part of the globe's limb that no ring crosses. Open rings leave too
    little of the limb for `fit_limb`, and they disturb what lies inside it. So only the outer side of the edge is measured:
    over how many px the slope drops to one half, against that of a globe seen through a known blur.

    On simulated Saturns with a blur of 3 to 8 px and rings from 9 to 27 degrees open: right on average, 5 % off from one to
    the next. None: there is no such part."""
    r = globe.radius
    x = np.arange(-0.45 * r, 0.45 * r + 0.25, 0.25)
    at, top, wide = _edge_width(unwrap(lum, globe, x), x, 0.35 * r)
    strong = top > 0.5 * np.percentile(top, 80)
    ok = strong & (np.abs(at - np.median(at[strong])) < 0.08 * r) & np.isfinite(wide) if strong.any() else strong
    if ok.sum() < N_ANGLES // 20:
        return None
    want, lo, hi = float(np.median(wide[ok])), 0.05, 0.4 * r
    for _ in range(18):
        see = 0.5 * (lo + hi)
        got = _edge_width(profile_model(x, r, GLOBE_DARKENS, base.with_seeing(see), channel)[:1], x, 0.35 * r)[2][0]
        lo, hi = (see, hi) if got < want else (lo, see)  # (nan: far too wide)
    return replace(base.with_seeing(see), source="limb") if 0.06 < see < 0.38 * r else None


def sharp_limb(lum: np.ndarray, outline: Outline, seeing: float) -> np.ndarray:
    """For each of N_ANGLES directions: does the light end there as it does at a limb? (Not where the night begins: Venus,
    Mercury and the Moon most of the time, Mars away from opposition.) Told by over how many px the light falls: on a disk
    lit from the front that differs by a third at most from one direction to another (dark belts), at the edge of night it is
    wider by six tenths and more. seeing: of the blur, px."""
    r = outline.radius * math.sqrt(outline.ratio)
    # (as far in as the brightness beside the edge is looked for: on a small, blurred disk that is most of the way to its middle)
    reach_in = max(min(0.45 * r, 60.0), min(3.0 * seeing + 2.0, r, 60.0))
    x = np.arange(-reach_in, min(max(0.5 * r, 2.5 * seeing), 40.0), STEP)
    pol = unwrap(cv2.GaussianBlur(lum, (0, 0), 0.7), outline, x)
    n = N_ANGLES // 24
    pol = cv2.blur(np.concatenate([pol[-n:], pol, pol[:n]]), (1, 2 * n + 1))[n:-n]
    fall = -np.gradient(pol, STEP, axis=1)
    at = np.argmax(np.where(np.abs(x) < max(2.5 * seeing, 5.0), fall, -np.inf), axis=1)
    rel = x[None, :] - x[at][:, None]
    inside = (rel < -seeing) & (rel > -2 * seeing - 2)  # just inside the edge: how bright it is there
    inside[:, 0] |= ~inside.any(axis=1)  # (a disk no larger than its blur: in its middle)
    top = (pol * inside).sum(axis=1) / np.maximum(inside.sum(axis=1), 1)
    steep = fall[np.arange(N_ANGLES), at]
    ok = (steep > 0) & (top > 0.3 * np.percentile(top, 80))
    width = np.where(ok, top / np.maximum(steep, 1e-20), np.inf)
    return np.isfinite(width) & (width <= 1.5 * np.percentile(width, 20, method="lower"))


def fit_disk(img: np.ndarray, outline: Outline, base: Blur, sky: np.ndarray | None = None,
             sun: tuple[float, float] | None = None) -> Limb | None:
    """`fit_limb`, also for a disk that is lit from the side. A little from the side (Jupiter, Mars near opposition): the model
    is lit from there, when `sun` says how far (see `Limb.sun`; which of the directions that mirror each other it is, the
    picture tells). So far that a part of the limb is in the dark: there the limb's own directions say how blurred the picture
    is, and how bright the model is in the others is left to the picture. None when the fit fails, or when half of the limb and
    more is in the dark: that is no disk."""
    limb = fit_limb(img, outline, base, sky=sky, sun=sun)
    lum = luminance(img)
    seeing = limb.blur.seeing if limb is not None else base.seeing if base.seeing > 0.2 else 3.0
    lit = sharp_limb(lum, limb.outline if limb is not None else outline, seeing)
    if lit.mean() > PHASED:
        return limb
    return fit_limb(img, outline, base, use=lit, phased=True, sky=sky) if lit.mean() > HALF_LIT else None


PHASED = 0.92  # of the directions: with fewer sharp ones the disk is taken to be lit from the side
HALF_LIT = 0.5
SIDE_LEAST = math.radians(1.0)  # with the Sun nearer to right behind us than this, nothing of it is seen


def fit_limb(img: np.ndarray, outline: Outline, base: Blur, fit_shape: bool = True, use: np.ndarray | None = None,
             phased: bool = False, sky: np.ndarray | None = None, sun: tuple[float, float] | None = None) -> Limb | None:
    """Fit the disk model to a picture (h, w) or (h, w, colours) with the sky's level taken out. `base` says what is known of
    the telescope; its air part is the start value. use: the directions (N_ANGLES of them) in which the limb counts; None:
    all. phased: in the other directions the disk ends in the dark (otherwise: something else is in the way there, and the
    limb is filled in from beside it). sky: where the sky's level was measured (a mask), when it was taken from the picture
    itself. sun: from where the Sun shone (see `Limb.sun`). Which way north is on the picture, and whether it is mirrored, is
    not known for sure, so the direction can be one of four; the limb says which, or that nothing of it is to be seen (then
    the recording's time is wrong). None when the fit fails."""
    chans = img[..., None] if img.ndim == 2 else img
    lum = chans.mean(axis=2)
    nc = chans.shape[2]
    o = outline
    R = o.radius * math.sqrt(o.ratio)
    reach_in, reach_out = min(0.45 * R, 60.0), min(0.5 * R, 40.0)
    x = np.arange(-reach_in, reach_out + STEP, STEP)
    seeing0 = base.seeing if base.seeing > 0.2 else 3.0

    def near_limb(see: float, at: float = 0.0) -> np.ndarray:
        # what counts most in the fit is the edge itself: deep inside, belts bend the profile
        win = max(EDGE * see, 8.0)
        return np.sqrt(np.where(x - at > -win, 1.0, np.exp(-((x - at + win) / win) ** 2)))

    def rays_of(o_: Outline, shift_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mx, my, _ = _rays(o_, x)
        ux, uy = mx - o_.cx, my - o_.cy
        n = np.hypot(ux, uy) + 1e-9
        return (mx + shift_[:, None] * ux / n).astype(np.float32), (my + shift_[:, None] * uy / n).astype(np.float32)

    sky_at = None
    if sky is not None and sky.any():
        yy, xx = np.nonzero(sky)
        e1, e2 = _axes(o)
        across, up = (xx - o.cx) * e1[0] + (yy - o.cy) * e1[1], (xx - o.cx) * e2[0] + (yy - o.cy) * e2[1]
        sky_at = float(np.median(np.hypot(across, up / o.ratio) - o.radius))

    def in_frame(mxs: np.ndarray, mys: np.ndarray) -> np.ndarray:
        # how much each place of each ray counts: nothing outside the picture
        return ((mxs >= 0) & (mxs <= lum.shape[1] - 1) & (mys >= 0) & (mys <= lum.shape[0] - 1)).astype(float)

    def along(pol: np.ndarray, there: np.ndarray, wgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # the mean profile, and how much of it is known at each distance (a square root: it goes with `near_limb`)
        got = wgt @ there
        return (wgt @ (pol * there)) / np.maximum(got, 1e-9), np.sqrt(got / max(float(wgt.sum()), 1e-9))

    if phased or sun is not None and sun[0] < SIDE_LEAST:
        sun = None

    def from_side(way: float, rows: np.ndarray) -> np.ndarray:
        # what the Sun's shining from the side adds in each direction (rows: for each of `SIDES`)
        i = (np.cos(np.arange(N_ANGLES) * (2 * math.pi / N_ANGLES) - way) + 1) * (0.5 * (len(SIDES) - 1))
        j = np.minimum(i.astype(int), len(SIDES) - 2)
        return rows[j] + (i - j)[:, None] * (rows[j + 1] - rows[j])

    def each_way(want: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # each direction's own brightness, its own small shift of the edge (times that), and what is left. m: the model in
        # each direction, near the edge
        dm = np.gradient(m, STEP, axis=1)  # a shift outwards by d changes the profile by -d * dm
        mm, md, dd = (m * m).sum(axis=1), -(m * dm).sum(axis=1), (dm * dm).sum(axis=1)
        mp, dp = (m * want).sum(axis=1), -(dm * want).sum(axis=1)
        det = np.maximum(mm * dd - md * md, 1e-12 * mm * dd + 1e-300)
        a_, c_ = (mp * dd - dp * md) / det, (dp * mm - mp * md) / det
        return a_, c_, a_[:, None] * m - c_[:, None] * dm - want

    # (a direction in which the picture ends right beside the limb, or before it, says nothing)
    whole = in_frame(*rays_of(o, np.zeros(N_ANGLES)))[:, np.abs(x) < max(3 * seeing0, 8.0)].all(axis=1).astype(float)
    wgt = whole if use is None else np.asarray(use, float) * whole
    enough = N_ANGLES // 4 if use is None else max(N_ANGLES // 12, int(0.5 * wgt.sum()))
    if wgt.sum() < N_ANGLES // 12:
        return None
    first = wgt

    def left_over(rest: np.ndarray, wgt: np.ndarray) -> float:
        # what a model leaves near the limb, without what is no longer than some degrees of it (belts)
        pad = N_ANGLES // 12
        rest = rest * wgt[:, None]
        rest = cv2.GaussianBlur(np.concatenate([rest[-pad:], rest, rest[:pad]]), (0, 0), sigmaX=0.01, sigmaY=5.0)[pad:-pad]
        return float(np.sqrt(np.mean(rest ** 2)))

    def fitted(hazy: bool, way: float | None = None, start: tuple | None = None) -> tuple | None:
        """The limb fitted in three rounds, lit from `way` (None: from right behind us), with a glow beside the blur or without:
        (edge further out, darkening, seeing, shape; each direction's shift; each direction's weight; the misfit; the glow as a
        part of the blur: part, mix; what is left near the limb; from which side this says that the Sun shone, and the shifts
        to start from with that). start: (edge ... shape; shifts) of a fit before."""
        shift, wgt = np.zeros(N_ANGLES) if start is None else start[1], first
        lit, a_i = np.zeros((N_ANGLES, len(x))), np.ones(N_ANGLES)  # what the light from the side adds
        best = np.array([0.0, 0.7, seeing0, 1.3 if fit_shape else base.shape]) if start is None else np.array(start[0])
        wx = near_limb(seeing0) if start is None else near_limb(start[0][2], start[0][0])
        for rnd in range(3):
            mxs, mys = rays_of(o, shift)  # each ray moved by its own shift, so that the average is not smeared
            pol = cv2.remap(lum, mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mean, known = along(pol - a_i[:, None] * lit, in_frame(mxs, mys), wgt)
            wx = wx * known
            scale = float(mean[x < -0.2 * reach_in].mean()) or 1.0
            glow = None
            if hazy:
                glow = _glow_rows(R, float(np.clip(best[1], 0.0, 1.0)), replace(base, seeing=float(best[2]), shape=float(
                    np.clip(best[3], *SHAPES))), 0 if nc == 1 else 1, (x[0] - 3.0, max(x[-1], sky_at) + 3.0))

            def model(p):
                q, see, shp = _clip_params(p[1], p[2], p[3] if fit_shape else base.shape)
                tried = replace(base, seeing=see, shape=shp)
                return _fit_profile(x, mean, wx, R, tried, 0 if nc == 1 else 1, q, p[0], sky_at, glow), (q, see, shp)

            def cost(p):
                (m, *_), _ = model(p)
                pen = 10 * ((max(0, SHAPES[0] - p[3]) + max(0, p[3] - SHAPES[1]) if fit_shape else 0.0)
                            + max(0, -p[1]) + max(0, p[1] - 1.0))
                return float(np.mean((wx * (m - mean)) ** 2)) / scale ** 2 + pen

            best, left = nelder_mead(cost, list(best), [0.5, 0.2, 0.3 * best[2], 0.15], iters=140 if rnd == 2 else 60, tol=1e-7)
            (m, amp, slope, _, parts), (q, see, shp) = model(best)
            wx = near_limb(see, best[0])
            near = np.abs(x - best[0]) < max(2.5 * see, 4.0)
            tried, chan = replace(base, seeing=see, shape=shp), 0 if nc == 1 else 1
            if way is not None:
                lit = amp * from_side(way, profile_model(x - best[0], R, q, tried, chan, (sun[0], slope)))
            if rnd == 2:
                break
            # each direction: its own brightness and its own small shift of the edge
            if way is None:
                dm = np.gradient(m, x)  # a shift outwards by d changes the profile by -d * dm
                basis = np.stack([m[near], -dm[near]], axis=1)
                sol, *_ = np.linalg.lstsq(basis, pol[:, near].T, rcond=None)
                a_i, c_i = sol[0], sol[1]
                resid = np.sqrt(np.mean((basis @ sol - pol[:, near].T) ** 2, axis=0)) / max(scale, 1e-9)
            else:
                a_i, c_i, rest = each_way(pol[:, near], (m + lit)[:, near])
                resid = np.sqrt(np.mean(rest ** 2, axis=1)) / max(scale, 1e-9)
            d_i = np.clip(c_i / np.maximum(a_i, 0.2), -3, 3)
            # (nor where something much brighter than the rest of the limb lies on it: Mars's polar cap)
            wgt = ((a_i > 0.3) & (a_i < BRIGHTER * np.median(a_i)) & (resid < 3 * np.median(resid) + 0.01)).astype(float)
            wgt *= whole if use is None else np.asarray(use, float) * whole
            if wgt.sum() < enough:
                return None
            shift = shift + _slow_round(d_i, wgt)
            shift -= np.average(shift, weights=wgt)
            if phased:  # (nothing says where the edge is on the dark side: no further off than it is anywhere on the lit one)
                shift = np.clip(shift, shift[wgt > 0].min(), shift[wgt > 0].max())
        halo, mix = 0.0, ()
        if hazy and parts.sum() > 0:
            light = parts / _more_light(q, slope)  # the glow as a part of the blur: so much of the disk's light, spread so wide
            halo = float(light.sum() / max(amp + light.sum(), 1e-12))
            mix = tuple((float(v / light.sum()), float(sg)) for v, sg in zip(light, glow[0]) if v > 0)
        rough, side = 0.0, None
        if sun is not None:
            whole_m = m + lit
            a_i = (pol * whole_m)[:, near].sum(axis=1) / np.maximum((whole_m ** 2)[:, near].sum(axis=1), 1e-20)
            rough = left_over((pol - a_i[:, None] * whole_m)[:, near], wgt)
            if way is None:
                # which way north is on the picture, and whether it is mirrored: four directions are possible (on Jupiter they
                # are nearly two). The right one is what this fit leaves over
                alone = np.broadcast_to(m[near], (N_ANGLES, int(near.sum())))
                rest, like = each_way(pol[:, near], alone)[2], []
                rows = amp * profile_model(x - best[0], R, q, tried, chan, (sun[0], slope))
                for w in (sun[1], math.pi - sun[1], -sun[1], math.pi + sun[1]):
                    adds = from_side(w, rows)
                    _, moved, adds = each_way(adds[:, near], alone)
                    alike = float(wgt @ (adds * rest).sum(axis=1)) / math.sqrt(max(float((adds ** 2).sum()), 1e-20))
                    like.append((alike, w, moved))
                # (this fit took the side that fades out for a limb further in: there the fit with that light starts from)
                _, w, moved = max(like, key=lambda v: v[0])
                side = w, shift - _slow_round(moved, wgt)
        return (best, q, see, shp), shift, wgt, left, (halo, mix), rough, side, slope

    plain = fitted(False)
    if plain is None:
        return None
    way = None
    if sun is not None:
        # (where the recording's time is wrong, that light is not there, and the model without it fits better)
        beside = fitted(False, plain[6][0], (plain[0][0], plain[6][1]))
        if beside is not None and beside[5] < 1.05 * plain[5]:
            plain, way = beside, plain[6][0]
    (best, q, see, shp), shift, wgt, left, *_, slope_all = plain
    # thin cloud, dew and dust spread a part of the light far around the planet. Fitted as blur, that glow makes the blur come
    # out up to twice too wide, and a little of it a quarter too narrow (the wings take it, and the middle gets thin). So the
    # limb is fitted once more with a glow beside the blur, and where there is glow and that fits clearly better, it counts.
    # (Not on a disk lit from the side: there a glow has another form. Nor in a picture without sky: nothing tells it there)
    hazy = (fitted(True, way, (plain[0][0], plain[1]) if way is not None else None)
            if fit_shape and sky_at is not None and not phased else None)
    if hazy is not None and hazy[4][0] > (HALO_LEAST if use is None else HALO_PART) and hazy[3] < HALO_BETTER * left:
        # (on a disk that is small beside its blur the two cannot be told apart)
        if R > HALO_DISK * replace(base, seeing=hazy[0][2], shape=hazy[0][3]).fwhm(0 if nc == 1 else 1):
            (best, q, see, shp), shift, wgt, left, (halo, mix), *_, slope_all = hazy
            base = replace(base, halo=min(halo, 0.9), halo_px=max(sg for _, sg in mix), halo_mix=mix)
    if abs(best[0]) > FARTHEST * R:
        return None
    blur = replace(base, seeing=see, shape=shp, source="limb")
    o_fit = replace(o, radius=o.radius * (1 + best[0] / R))
    R2 = o_fit.radius * math.sqrt(o_fit.ratio)
    # each colour: its own darkening, blur, size and brightness around the limb; the outline's shape is the same for all
    mxs, mys = rays_of(o_fit, shift)
    there = in_frame(mxs, mys)
    wx = near_limb(see) * along(there, there, wgt)[1]
    qs, sees, amps, slopes, grows, losses = [], [], [], [], [], []
    room_q, room_slope, room_size = _between(*APART, R2 / blur.fwhm(0 if nc == 1 else 1))
    ends = np.ones(N_ANGLES)
    if phased:  # the model's limb ends some degrees past the last direction that has one
        t = np.nonzero(use)[0]
        past = np.abs((np.arange(N_ANGLES)[:, None] - t[None, :] + N_ANGLES // 2) % N_ANGLES - N_ANGLES // 2).min(axis=1)
        ends = np.clip(1.0 - past / (N_ANGLES / 36), 0, 1)
    for c in range(nc):
        pol = cv2.remap(np.ascontiguousarray(chans[..., c]), mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mean = along(pol, there, wgt)[0]
        qc, sc, dr, among = q, see, 0.0, None
        if way is not None:  # (the light from the side as all colours together have it; each colour's own follows below)
            m, amp, slope, *_ = _fit_profile(x, mean, wx, R2, blur, c, q, 0.0, sky_at)
            lit = amp * from_side(way, profile_model(x, R2, q, blur, c, (sun[0], slope)))
            near = np.abs(x) < max(2.5 * see, 4.0)
            mean = along(pol - each_way(pol[:, near], (m + lit)[:, near])[0][:, None] * lit, there, wgt)[0]
        if nc > 1:
            far = room_size * R2
            among = (max(slope_all - room_slope, SLOPES[1][0]), min(slope_all + room_slope, SLOPES[1][1]))

            def near_all(v: float) -> float:
                return min(max(v, q - room_q), q + room_q)

            def cost_c(p, mean=mean, c=c):
                qq, ss, _ = _clip_params(p[0], p[1], shp)
                mm = _fit_profile(x, mean, wx, R2, replace(blur, seeing=ss), c, near_all(qq), float(np.clip(p[2], -far, far)), sky_at,
                                  slopes=among)[0]
                return float(np.mean((wx * (mm - mean)) ** 2)) + 10 * (max(0, -p[0]) + max(0, p[0] - 1.0))
            pc, _ = nelder_mead(cost_c, [q, see, 0.0], [0.1, 0.2 * see, 0.5], iters=80, tol=1e-7)
            qc, sc, _ = _clip_params(pc[0], pc[1], shp)
            qc, dr = near_all(qc), float(np.clip(pc[2], -far, far))
        m, amp, slope, lost, _ = _fit_profile(x, mean, wx, R2, replace(blur, seeing=sc), c, qc, dr, sky_at, slopes=among)
        grows.append(dr)
        losses.append(lost)
        near = np.abs(x - dr) < max(2.5 * sc, 4.0)
        if way is None:
            a_i = amp * (pol[:, near] @ m[near]) / max(float(m[near] @ m[near]), 1e-20)
        else:
            lit = m + amp * from_side(way, profile_model(x - dr, R2, qc, replace(blur, seeing=sc), c, (sun[0], slope)))
            a_i = amp * (pol * lit)[:, near].sum(axis=1) / np.maximum((lit * lit)[:, near].sum(axis=1), 1e-20)
        qs.append(float(qc)); sees.append(float(sc)); amps.append(_smooth_round(a_i, wgt, 4.0) * ends); slopes.append(slope)
    limb = Limb(o_fit, qs, np.array(amps, np.float32), shift.astype(np.float32), replace(blur, seeing=float(np.mean(sees))),
                sees, slopes, grow=grows if nc > 1 else None, lost=losses if sky_at is not None else None,
                lit=ends.astype(np.float32) if phased else None, sun=(sun[0], way) if way is not None else None)
    return limb if way is None else _centred(limb)

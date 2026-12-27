"""The planet's disk as a smooth model: a darker-towards-the-limb ellipse seen through the blur.

Sharpening a bright disk on a black sky makes rings along the limb: the edge holds detail of every size, and the sizes that the
noise has swallowed are missing afterwards. So the edge is taken out before sharpening and put back clean after it:

    picture = model seen through the blur + rest          (the rest has no edge left)
    result  = model with a clean edge + sharpened rest

The model is fitted to the picture: outline (an ellipse), how fast it darkens towards the limb (brightness ~ mu ** q, mu the
cosine of the angle to the line of sight: Minnaert's law at full phase), a brightness and a small shift of the edge for each
direction, and the width of the blur. The blur found here is what the sharpening takes out (the edge of a planet is the one
place where the truth is known: it is sharp).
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
        wgt = np.where(inside_pic & (wgt > 0.35 * np.percentile(wgt, 90)), wgt, 0.0)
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
            if keep.sum() < N_ANGLES // 4:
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


def profile_model(x: np.ndarray, radius: float, q: float, blur: Blur, channel: int = 0) -> np.ndarray:
    """Brightness across the limb of a round disk seen through `blur`, at x px from the limb (negative: inside). Two rows:
    a disk that darkens as mu ** q, and the same times (1 - r / radius), with which the fit lets the brightness rise or fall
    towards the centre.

    Exact for a round disk up to 400 px radius (the blur of a round picture is a Hankel transform). For larger ones in one
    dimension: the blur along the ray is the blur's line spread, whose transform is a cut through the blur's own (the
    projection-slice theorem); that neglects the limb's curvature, which is right when the blur is small beside the disk."""
    if radius <= 400:
        rho_in, kap, rho_out, fwd, back = _hankel()
        s = np.power(np.sqrt(1 - rho_in * rho_in), q).astype(np.float32)
        otf = blur.otf((kap / radius).astype(np.float32), channel)
        out = []
        for f in (s, s * (1 - rho_in).astype(np.float32)):
            ft = fwd @ f
            # summing k * F(k) in steps of 0.2 from 0.1 on is off by a constant (the kink of |k| at 0): taken out
            g = back @ (ft * otf) - (2 * math.pi * 0.2 ** 2 / 24) * float(ft[0])
            out.append(np.interp(1 + x / radius, rho_out, g))
        return np.array(out)
    n, dx = 4096, 0.25
    while n * dx < 2.4 * radius + 200:
        n *= 2
    g = (np.arange(n) - n // 2) * dx
    r = np.abs(radius + g) / radius
    s = np.power(np.sqrt(np.clip(1 - r * r, 0, 1)), q) if q > 1e-3 else (r < 1).astype(np.float64)
    otf = blur.otf(np.fft.rfftfreq(n, dx).astype(np.float32), channel)
    return np.array([np.interp(x, g, np.fft.irfft(np.fft.rfft(f) * otf, n)) for f in (s, s * np.clip(1 - r, 0, 1))])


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

    def _size(self, channel: int) -> float:
        """The disk of this colour is this many times the outline."""
        if not self.grow:
            return 1.0
        o = self.outline
        return 1.0 + self.grow[min(channel, len(self.grow) - 1)] / (o.radius * math.sqrt(o.ratio))

    def blur_of(self, channel: int) -> Blur:
        return self.blur.with_seeing(self.seeing[min(channel, len(self.seeing) - 1)])

    def darkening(self, shape: tuple[int, int], channel: int = 0, floor: float = 0.25) -> np.ndarray:
        """mu ** q inside the disk (not below `floor`), 1 outside: for evening the limb darkening out."""
        rho, _, _ = self._grid(shape, 1)
        rho = rho / self._size(channel)
        mu = np.sqrt(np.clip(1 - rho * rho, 0, 1))
        return np.where(rho < 1, np.maximum(np.power(mu, self.q[min(channel, len(self.q) - 1)]), floor), 1.0).astype(np.float32)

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
            s = (amp * np.power(mu, self.q[c])).astype(np.float32)
            out.append(cv2.resize(s, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) if ss > 1 else s)
        return np.dstack(out)

    def along_limb(self, res: np.ndarray, inner: float, outer: float, smooth_deg: float = 20.0) -> np.ndarray:
        """The part of a sharpened picture (h, w, colours; the model already taken out) that runs along the limb: its
        average over about `smooth_deg` of the limb's direction, from `inner` px inside to `outer` px outside. Nothing real
        follows the limb all the way round (the darkening is in the model, the sky is empty), so this is what sharpening
        made of the model's small misfit: rings and rinds. Take it away."""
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
            wide = np.concatenate([pol[-pad:], pol, pol[:pad]], axis=0)
            wide = cv2.GaussianBlur(wide, (0, 0), sigmaX=0.01, sigmaY=sigma)[pad:-pad] * taper[None, :]
            wide = np.concatenate([wide, wide[:1]], axis=0)
            out[..., c] = cv2.remap(wide, px, ti, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    def through(self, sharp: np.ndarray, blurs: list[Blur] | None = None) -> np.ndarray:
        """The model as the telescope shows it: each colour through its blur."""
        pad = 24
        out = []
        for c in range(sharp.shape[2]):
            a = cv2.copyMakeBorder(sharp[..., c], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            b = blurs[c] if blurs else self.blur_of(c)
            out.append(np.fft.irfft2(np.fft.rfft2(a) * b.otf(freq_grid(a.shape), c), s=a.shape)[pad:-pad, pad:-pad])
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
    changes faster is a belt or a zone meeting the limb, and following it would make the limb many-sided."""
    t = np.arange(len(v)) * (2 * math.pi / len(v))
    basis = np.stack([np.ones(len(v))] + [f(m * t) for m in range(1, waves + 1) for f in (np.cos, np.sin)], axis=1)
    w = np.sqrt(np.maximum(wgt, 0.0))
    sol, *_ = np.linalg.lstsq(basis * w[:, None], v * w, rcond=None)
    return basis @ sol


def _clip_params(q: float, see: float, shp: float) -> tuple[float, float, float]:
    # q between a flat disk (the Moon) and a matt ball lit from the front (mu ** 1)
    return min(max(q, 0.0), 1.0), min(max(abs(see), 0.05), 60.0), min(max(shp, 1.0), 2.0)


def _fit_profile(x: np.ndarray, target: np.ndarray, wx: np.ndarray, radius: float, blur: Blur, channel: int, q: float,
                 dr: float = 0.0) -> tuple[np.ndarray, float, float]:
    """The model profile with the best brightness and slope: (profile, brightness, slope)."""
    b = profile_model(x - dr, radius, q, blur, channel)
    sol, *_ = np.linalg.lstsq((b * wx).T, target * wx, rcond=None)
    amp = float(sol[0]) if abs(sol[0]) > 1e-12 else 1e-12
    slope = float(np.clip(sol[1] / amp, -0.8, 3.0))
    return amp * (b[0] + slope * b[1]), amp, slope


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


def fit_limb(img: np.ndarray, outline: Outline, base: Blur, fit_shape: bool = True, use: np.ndarray | None = None,
             ) -> Limb | None:
    """Fit the disk model to a picture (h, w) or (h, w, colours) with the sky's level taken out. `base` says what is known of
    the telescope; its air part is the start value. use: the directions (N_ANGLES of them) in which the limb counts; None:
    all. None when the fit fails."""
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
        win = max(4.0 * see, 8.0)
        return np.sqrt(np.where(x - at > -win, 1.0, np.exp(-((x - at + win) / win) ** 2)))

    def rays_of(o_: Outline, shift_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mx, my, _ = _rays(o_, x)
        ux, uy = mx - o_.cx, my - o_.cy
        n = np.hypot(ux, uy) + 1e-9
        return (mx + shift_[:, None] * ux / n).astype(np.float32), (my + shift_[:, None] * uy / n).astype(np.float32)

    shift = np.zeros(N_ANGLES)
    wgt = np.ones(N_ANGLES) if use is None else np.asarray(use, float)
    enough = N_ANGLES // 4 if use is None else max(N_ANGLES // 12, int(0.5 * wgt.sum()))
    if wgt.sum() < N_ANGLES // 12:
        return None
    best = np.array([0.0, 0.7, seeing0, base.shape])
    wx = near_limb(seeing0)
    for rnd in range(3):
        mxs, mys = rays_of(o, shift)  # each ray moved by its own shift, so that the average is not smeared
        pol = cv2.remap(lum, mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mean = np.average(pol, axis=0, weights=wgt)
        scale = float(mean[x < -0.2 * reach_in].mean()) or 1.0

        def model(p):
            q, see, shp = _clip_params(p[1], p[2], p[3] if fit_shape else base.shape)
            tried = replace(base, seeing=see, shape=shp)
            return _fit_profile(x, mean, wx, R, tried, 0 if nc == 1 else 1, q, p[0]), (q, see, shp)

        def cost(p):
            (m, _, _), _ = model(p)
            pen = 10 * ((max(0, 1.0 - p[3]) + max(0, p[3] - 2.0) if fit_shape else 0.0) + max(0, -p[1]) + max(0, p[1] - 1.0))
            return float(np.mean((wx * (m - mean)) ** 2)) / scale ** 2 + pen

        best, _ = nelder_mead(cost, list(best), [0.5, 0.2, 0.3 * best[2], 0.15], iters=140 if rnd == 2 else 60, tol=1e-7)
        (m, amp, slope), (q, see, shp) = model(best)
        wx = near_limb(see, best[0])
        if rnd == 2:
            break
        # each direction: its own brightness and its own small shift of the edge
        dm = np.gradient(m, x)  # a shift outwards by d changes the profile by -d * dm
        near = np.abs(x - best[0]) < max(2.5 * see, 4.0)
        basis = np.stack([m[near], -dm[near]], axis=1)
        sol, *_ = np.linalg.lstsq(basis, pol[:, near].T, rcond=None)
        a_i, c_i = sol[0], sol[1]
        resid = np.sqrt(np.mean((basis @ sol - pol[:, near].T) ** 2, axis=0)) / max(scale, 1e-9)
        d_i = np.clip(c_i / np.maximum(a_i, 0.2), -3, 3)
        wgt = ((a_i > 0.3) & (resid < 3 * np.median(resid) + 0.01)).astype(float)
        if use is not None:
            wgt *= np.asarray(use, float)
        if wgt.sum() < enough:
            return None
        shift = shift + _slow_round(d_i, wgt)
        shift -= np.average(shift, weights=wgt)
    blur = replace(base, seeing=see, shape=shp, source="limb")
    o_fit = replace(o, radius=o.radius * (1 + best[0] / R))
    R2 = o_fit.radius * math.sqrt(o_fit.ratio)
    # each colour: its own darkening, blur, size and brightness around the limb; the outline's shape is the same for all
    mxs, mys = rays_of(o_fit, shift)
    wx = near_limb(see)
    qs, sees, amps, slopes, grows = [], [], [], [], []
    for c in range(nc):
        pol = cv2.remap(np.ascontiguousarray(chans[..., c]), mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mean = np.average(pol, axis=0, weights=wgt)
        qc, sc, dr = q, see, 0.0
        if nc > 1:
            far = 0.15 * R2

            def cost_c(p, mean=mean, c=c):
                qq, ss, _ = _clip_params(p[0], p[1], shp)
                mm, _, _ = _fit_profile(x, mean, wx, R2, replace(blur, seeing=ss), c, qq, float(np.clip(p[2], -far, far)))
                return float(np.mean((wx * (mm - mean)) ** 2)) + 10 * (max(0, -p[0]) + max(0, p[0] - 1.0))
            pc, _ = nelder_mead(cost_c, [q, see, 0.0], [0.1, 0.2 * see, 0.5], iters=80, tol=1e-7)
            qc, sc, _ = _clip_params(pc[0], pc[1], shp)
            dr = float(np.clip(pc[2], -far, far))
        m, amp, slope = _fit_profile(x, mean, wx, R2, replace(blur, seeing=sc), c, qc, dr)
        grows.append(dr)
        near = np.abs(x - dr) < max(2.5 * sc, 4.0)
        a_i = amp * (pol[:, near] @ m[near]) / max(float(m[near] @ m[near]), 1e-20)
        qs.append(float(qc)); sees.append(float(sc)); amps.append(_smooth_round(a_i, wgt, 4.0)); slopes.append(slope)
    limb = Limb(o_fit, qs, np.array(amps, np.float32), shift.astype(np.float32), replace(blur, seeing=float(np.mean(sees))),
                sees, slopes, grow=grows if nc > 1 else None)
    return limb

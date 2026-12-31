"""Moons beside the planet, finished by themselves.

A moon is a disk of 3 to 10 px, about as wide as the blur, so the planet's sharpening does not suit it: made for the detail in
the clouds, it lifts what a moon is made of up to twelve times, and any small difference between the colours comes out as a
coloured blob with a ring. But of a moon more is known than of the clouds: where it is and how large (from the orbits, see
geometry/moons.py). So each moon that stands free of the planet

1. is found, and taken out of the stack before the planet is sharpened;
2. gives its own blur: that which makes a round disk of the known size look like the moon in the stack, for each colour (a fit
   of the middle, the width and the shape of the blur; Gauss-Newton). The colours' middles are laid on each other;
3. is drawn as that disk with a clean edge, as soft as the planet's, and lit as such a moon is: how much darker it gets
   towards its edge is known for each of Jupiter's large moons, and the Sun's place gives the side that is a little brighter.
   How bright and of what colour is measured: all of its light in the stack, spread over the disk, and what the blur has
   scattered further out made up for (7 to 14 %; the planet's limb tells how much). It is not taken from the moon's own fit:
   blur with wide wings and a brighter moon look the same to that, and it made real moons 1.6 to 2.3 times too bright;
4. gets its dark and bright regions, as far as the stack holds them. They are a few smooth shapes on the disk, as many as the
   moon is wide in blurs, and none of them round (a round one and another blur look the same). They are fitted together with
   what else the blur can be: a little wider or narrower, drawn out one way, heavier on one side. What the two halves of the
   stack then still show alike beside the disk, where no moon is, is the measure of the false signal: a telescope out of
   collimation makes the same lopsided light in both halves. Each shape is shown by how far it stands above that, and all of
   them not at all when together they are no more than the false signal makes.

The edge and the shading are therefore worked out and not seen, as the planet's own clean limb is; the picture's notes say so,
and `FinishSettings.clean_moons` switches it off. What it brings, measured: docs/how-it-works.md, chapter 6.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..model import Stack
from .blur import Blur

# How a moon near full is lit, as the part of its light that falls like the Moon's (the same to the very edge), the rest like
# chalk (darker to the edge). Io: the coefficient of the U.S. Geological Survey's mosaic, and Minnaert 0.6 (Simonelli and
# Veverka 1986). Europa: Minnaert 0.58 (Hipparcos; Buratti and Veverka 1983: "not lunar-like"). Ganymede and Callisto: fitted
# with the Moon's law (Squyres and Veverka 1981). Others: as Europa.
LIKE_THE_MOON = {"Io": 0.7, "Europa": 0.8, "Ganymede": 1.0, "Callisto": 1.0}
USUAL_LIGHT = 0.8
SMALLEST = 0.7  # px: the radius below which a moon is a point, and is left as it is
SHAPES = (0.7, 1.9)  # of the blur (blur.py)
WINGS = 4.0  # blurs: as far beyond its edge as a moon's light is looked for
LEAST_WITHIN = 0.75  # a moon is never made brighter than by this for the light that is scattered further out
MISFIT = 0.25  # a moon whose light is this far from a blurred disk (smeared, cut off, two in one) is left as it is
SHAPES_PER_BLUR = 1.5  # markings: shapes up to this order for each blur that the moon is wide
LEAST_WIDE = 1.2  # blurs: a narrower moon shows no markings at all
MOST_SHAPES = 6  # the highest order
USUAL_MARKING = 0.05  # of the moon's brightness: how strong one shape usually is
BLUR_TERMS = 5  # the blur may differ from the fitted round one by a polynomial of this order in the detail's size and direction
FALSE_COUNTS = 10.0  # what the halves share beside the disk counts as noise this many times as strong: it hangs together
NOISE_COUNTS = 3.0  # and so does the noise of a stack, less
LOPSIDED = 0.15  # of the lopsided light beside the disk that the fit of the blur explains, this part is taken to be false still
SURE = 3.0  # times what the false signal makes of the shapes of one order: only what is above that is shown
MOST_MARKING = 0.6  # no place is made darker or brighter than by this part


@dataclass
class Moon:
    """One moon of a stack, taken out of it."""

    name: str
    x: float  # px, where it is drawn: its middle in green
    y: float
    radius: float
    box: tuple[slice, slice]  # its piece of the picture
    was: np.ndarray  # (h, w, colours): what was taken out
    disk: np.ndarray  # (h, w, colours): the clean one with its markings, sky 0, before the edge is made soft: finer by FINER
    blur_px: float
    info: dict


FINER = 5  # the clean disk is drawn on a grid so many times finer


def _j1(x: np.ndarray) -> np.ndarray:
    """Bessel function J1 for x >= 0 (Abramowitz & Stegun 9.4.4 and 9.4.6)."""
    x = np.asarray(x, np.float64)
    t = (np.minimum(x, 3.0) / 3) ** 2
    a = x * (0.5 + t * (-0.56249997 + t * (0.21093573 + t * (-0.03954289 + t * (0.00443319 + t * (-0.00031761
                                                                                                 + t * 0.00001109))))))
    xs = np.maximum(x, 3.0)
    u = 3 / xs
    f = 0.79788456 + u * (0.00000156 + u * (0.01659667 + u * (0.00017105 + u * (-0.00249511 + u * (0.00113653
                                                                                                 - u * 0.00020033)))))
    th = xs - 2.35619449 + u * (0.12499612 + u * (0.0000565 + u * (-0.00637879 + u * (0.00074348 + u * (0.00079824
                                                                                                     - u * 0.00029166)))))
    return np.where(x < 3, a, f * np.cos(th) / np.sqrt(xs))


class _Tile:
    """A square piece of the picture and its detail sizes, for blurring a disk that is described by numbers only."""

    def __init__(self, n: int, radius: float, like_moon: float = USUAL_LIGHT) -> None:
        self.n = n
        self.fy, self.fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]
        self.k = np.hypot(self.fy, self.fx).astype(np.float32)
        z = 2 * math.pi * radius * np.maximum(self.k.astype(np.float64), 1e-9)
        plain = 2 * _j1(z) / z  # a disk of brightness 1, its light 1
        small = z < 0.05  # the half ball 3/2 * sqrt(1 - (distance from the middle)^2), its light 1
        ball = np.where(small, 1 - z ** 2 / 10, 3 * (np.sin(z) - z * np.cos(z)) / np.where(small, 1.0, z) ** 3)
        light = like_moon, (1 - like_moon) * 2 / 3
        self.disk = (plain * light[0] + ball * light[1]) * math.pi * radius ** 2
        self.disk[0, 0] = (light[0] + light[1]) * math.pi * radius ** 2

    def through(self, x: float, y: float, blur: Blur, channel: int) -> np.ndarray:
        """The disk of brightness 1 in its middle, with that at (x, y), blurred."""
        move = np.exp(-2j * math.pi * (self.fy * y + self.fx * x))
        return np.fft.irfft2(self.disk * move * blur.otf(self.k, channel), s=(self.n, self.n))

    def moved(self, a: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """What lay at (x + dx, y + dy) comes to (x, y)."""
        return np.fft.irfft2(np.fft.rfft2(a) * np.exp(2j * math.pi * (self.fy * dy + self.fx * dx)), s=a.shape)

    def blurred(self, a: np.ndarray, otf: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(a) * otf, s=a.shape)


@dataclass
class _Fit:
    x: float
    y: float
    blur: Blur
    model: np.ndarray  # the moon's light alone
    misfit: float
    height: float = 1.0  # of the model: the brightness of the disk's middle, as this blur would have it


def _fit(tile: _Tile, img: np.ndarray, use: np.ndarray, start: tuple[float, float], blur: Blur, channel: int,
         shape: float | None = None) -> _Fit | None:
    """The disk's middle and blur that come closest to the picture where `use` is 1; its brightness and a sloping sky are solved
    for on the way. shape: that of the blur, when it is known."""
    n = tile.n
    yy, xx = np.mgrid[:n, :n]
    basis = np.stack([use, use * (xx / n - 0.5), use * (yy / n - 0.5)], 0).reshape(3, -1)
    data = (img * use).ravel()

    def blur_of(q: np.ndarray) -> Blur:
        return replace(blur, seeing=float(q[2]), shape=float(q[3] if shape is None else shape), halo=0.0, source="moon")

    def solve(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = tile.through(q[0], q[1], blur_of(q), channel)
        a = np.concatenate([(m * use).reshape(1, -1), basis])
        h = a @ a.T
        h[np.diag_indices(4)] *= 1 + 1e-9
        c = np.linalg.solve(h, a @ data)
        return c, data - c @ a, m

    def within(q: np.ndarray) -> np.ndarray:
        return np.array([np.clip(q[0], start[0] - 4, start[0] + 4), np.clip(q[1], start[1] - 4, start[1] + 4),
                         np.clip(q[2], 0.3, 60.0), np.clip(q[3], *SHAPES)])

    free = 4 if shape is None else 3
    q = within(np.array([*start, max(blur.seeing, 1.5), np.clip(shape or 1.2, SHAPES[0] + 0.05, SHAPES[1] - 0.05)], float))
    step, damp = np.array([0.05, 0.05, 0.1, 0.02]), 1e-2
    c, e, m = solve(q)
    for _ in range(30):
        j = np.stack([(solve(q + np.eye(4)[i] * step[i])[1] - e) / step[i] for i in range(free)], 1)
        h, g = j.T @ j, j.T @ e
        t = q.copy()
        t[:free] -= np.linalg.solve(h + np.diag(damp * np.diag(h) + 1e-9 * np.trace(h) + 1e-30), g)
        if not np.isfinite(t).all():
            return None
        t = within(t)
        c2, e2, m2 = solve(t)
        if e2 @ e2 < e @ e:
            small = (e @ e - e2 @ e2) < 1e-6 * (e @ e)
            q, c, e, m, damp = t, c2, e2, m2, damp / 5
            if small:
                break
        else:
            damp *= 8
            if damp > 1e8:
                break
    if c[0] <= 0:
        return None
    model = c[0] * m
    return _Fit(float(q[0]), float(q[1]), blur_of(q), model,
                float(np.sqrt((e @ e) / max(float(((model * use) ** 2).sum()), 1e-30))), float(c[0]))


def places(stack: Stack, img: np.ndarray, blur_px: float) -> tuple[list, tuple[float, float, float] | None]:
    """The moons that stand free of the planet on the picture (sky at 0), found near where their orbits say they are; and where
    the Sun stands for them: (to the right, down, towards us) on the picture, of length 1."""
    from ..geometry.derotate import view_of
    from ..geometry.moons import find_on_picture, moons_at
    if stack.surface or stack.outline is None or stack.time is None:
        return [], None
    if stack.meta.get_value("time_from") == "file's date":  # (the time is not known: nor are the moons' places)
        return [], None
    try:
        view = view_of(stack)
        there = moons_at(view)
    except (ValueError, KeyError, TypeError, AttributeError):
        return [], None
    out = []
    for p in there:
        if p.kind != "moon" or not p.visible or p.on_disk or p.radius < SMALLEST:
            continue
        if not (0 <= p.x < img.shape[1] and 0 <= p.y < img.shape[0]):
            continue
        found, _ = find_on_picture(img, p, view, max(1.0, blur_px / 2.355))
        if found is not None:
            out.append(found)
    return out, _sun(view)


def _sun(view) -> tuple[float, float, float] | None:
    try:
        east, north, towards = (float(v) for v in view.bv.to_sky @ view.bv.sun_body)
        at = np.array(view.sky_to_pixel(0.0, 0.0), float)
        e, n = (np.array(view.sky_to_pixel(*d), float) - at for d in ((1.0, 0.0), (0.0, 1.0)))
    except (AttributeError, TypeError, ValueError):
        return None
    x, y = (east * e + north * n) / max(float(view.outline.radius), 1e-9)
    size = math.sqrt(x * x + y * y + towards * towards)
    return (x / size, y / size, towards / size) if size > 0 and towards > 0 else None


def take_out(stack: Stack, img: np.ndarray, a: np.ndarray, b: np.ndarray, blurs: list[Blur], lit: np.ndarray) -> tuple:
    """(img, a, b without the moons, the moons). img, a, b: the stack and its halves, (h, w, colours), the sky at 0, the colours
    laid on each other; blurs: the planet's, for each colour (for a start); lit: where the planet is."""
    nc = img.shape[2]
    mid = min(1, nc - 1)
    fwhm = blurs[mid].fwhm(mid)
    there, sun = places(stack, img.mean(axis=2), fwhm)
    if not there:
        return img, a, b, []
    h, w = img.shape[:2]
    away = cv2.distanceTransform((~lit).astype(np.uint8), cv2.DIST_L2, 5)
    img, a, b, moons = img.copy(), a.copy(), b.copy(), []
    for p in there:
        others = [q for q in there if q is not p]
        moon = _one(p, others, img, a, b, blurs, away, fwhm, sun)
        if moon is None:
            continue
        noise = 0.5 * (a[moon.box] - b[moon.box])
        img[moon.box] -= moon.was
        # what is left is the sky and its noise; the halves keep their difference, so the noise is measured as before
        a[moon.box], b[moon.box] = img[moon.box] + noise, img[moon.box] - noise
        moons.append(moon)
    return (img, a, b, moons) if moons else (img, a, b, [])


def _one(p, others: list, img: np.ndarray, a: np.ndarray, b: np.ndarray, blurs: list[Blur], away: np.ndarray,
         fwhm: float, sun: tuple[float, float, float] | None = None) -> Moon | None:
    h, w, nc = img.shape
    mid = min(1, nc - 1)
    near = min((math.hypot(q.x - p.x, q.y - p.y) - q.radius for q in others), default=1e9)
    room = min(float(away[int(round(p.y)), int(round(p.x))]), near)
    if room < p.radius + 1.3 * fwhm:
        return None  # in the light of the planet, or of another moon
    core = p.radius + 1.6 * fwhm + 1.0  # the light that the blur is fitted to
    # as far as its light is taken out: the wings of the blur are faint, but the planet's sharpening makes arcs of them
    reach = max(core, min(p.radius + WINGS * fwhm + 2.0, room - 0.7 * fwhm))
    n = 2 * int(math.ceil(1.35 * reach + 2))
    x0, y0 = int(round(p.x)) - n // 2, int(round(p.y)) - n // 2
    if min(p.x, p.y, w - 1 - p.x, h - 1 - p.y) < p.radius + 0.8 * fwhm:
        return None  # cut off by the picture's edge

    def tile_of(v: np.ndarray) -> np.ndarray:
        x1, y1 = max(0, -x0), max(0, -y0)
        x2, y2 = max(0, x0 + n - w), max(0, y0 + n - h)
        return cv2.copyMakeBorder(v[max(0, y0):y0 + n, max(0, x0):x0 + n], y1, y2, x1, x2, cv2.BORDER_REPLICATE
                                  ).reshape(n, n, -1)

    yy, xx = np.mgrid[y0:y0 + n, x0:x0 + n]
    far = np.hypot(xx - p.x, yy - p.y)
    inside = (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
    free = inside & (tile_of(away)[..., 0] > 1.0 * fwhm)
    for q in others:
        free &= np.hypot(xx - q.x, yy - q.y) > q.radius + 1.0 * fwhm
    ring = free & (far > reach) & (far < 1.35 * reach + 2)
    if ring.sum() < 40:
        return None
    here, ha, hb = tile_of(img).astype(np.float64), tile_of(a).astype(np.float64), tile_of(b).astype(np.float64)
    use = (free & (far < core)).astype(np.float64)
    like = LIKE_THE_MOON.get(p.name, USUAL_LIGHT)
    tile = _Tile(n, p.radius, like)
    slope = np.stack([np.ones(int(ring.sum())), xx[ring] - p.x, yy[ring] - p.y], 1)
    sky = np.zeros_like(here)
    for c in range(nc):  # the sky round it, with the slope of the planet's glow
        v, ok = here[..., c][ring], np.ones(int(ring.sum()), bool)
        for _ in range(3):
            q = np.linalg.lstsq(slope[ok], v[ok], rcond=None)[0]
            off = np.abs(v - slope @ q)
            ok = off <= max(2.5 * 1.4826 * float(np.median(off)), 1e-12)
            if ok.sum() < 20:
                return None
        sky[..., c] = q[0] + q[1] * (xx - p.x) + q[2] * (yy - p.y)
    light = here - sky
    first = _fit(tile, light[..., mid], use, (p.x - x0, p.y - y0), blurs[mid], mid)
    if first is None or first.misfit > MISFIT:
        return None
    fits = [first if c == mid else _fit(tile, light[..., c], use, (first.x, first.y), blurs[c], c, first.blur.shape)
            for c in range(nc)]
    if any(f is None or f.misfit > 1.6 * MISFIT for f in fits):
        return None
    x, y = x0 + first.x, y0 + first.y
    far = np.hypot(xx - x, yy - y)
    # its light: all of it, spread over the disk as that is lit
    disk = _drawn(x - x0, y - y0, p.radius, n, like, sun)
    disk_light = float(disk.sum()) / FINER ** 2
    level = np.array([float(light[..., c][free & (far < reach)].sum()) / disk_light / _within(p.radius, reach, blurs[c], c)
                      for c in range(nc)])
    if (level <= 0).any():
        return None
    marks, told = _markings(tile, [ha - sky, hb - sky], fits, first, p.radius, use, like, sun)
    if marks is not None:
        disk = disk * (1 + marks)
    # taken out: everything within reach, fading into the sky round it
    fade = np.clip((reach - far) / (0.25 * reach), 0, 1)
    fade = (fade * fade * (3 - 2 * fade) * free)[..., None]
    cut = np.s_[max(0, -y0):n - max(0, y0 + n - h), max(0, -x0):n - max(0, x0 + n - w)]
    noise = 0.5 * (ha - hb)
    box = (slice(max(0, y0), min(h, y0 + n)), slice(max(0, x0), min(w, x0 + n)))
    wide = [f.blur.fwhm(c) for c, f in enumerate(fits)]
    fine = np.s_[cut[0].start * FINER:cut[0].stop * FINER, cut[1].start * FINER:cut[1].stop * FINER]
    return Moon(p.name, x, y, p.radius, box, ((light - noise) * fade)[cut].astype(np.float32),
                (disk[fine][..., None] * level).astype(np.float32), wide[mid],
                {"name": p.name, "x": round(x, 2), "y": round(y, 2), "radius_px": round(p.radius, 2),
                 "blur_px": [round(v, 2) for v in wide], "blur_shape": round(first.blur.shape, 2),
                 "colours_apart_px": [[round(f.x - first.x, 2), round(f.y - first.y, 2)] for f in fits],
                 "misfit": round(first.misfit, 3), **told, "level": [round(float(v), 5) for v in level]})


def _within(radius: float, reach: float, blur: Blur, channel: int) -> float:
    """The part of a moon's light that this blur leaves within `reach` of its middle."""
    n = max(128, 2 ** math.ceil(math.log2(6 * reach)))
    tile = _Tile(n, radius)
    far = np.hypot(*(np.mgrid[:n, :n] - n // 2))
    return float(np.clip(tile.through(n // 2, n // 2, blur, channel)[far < reach].sum() / tile.disk[0, 0], LEAST_WITHIN, 1.0))


def _drawn(x: float, y: float, radius: float, n: int, like_moon: float = USUAL_LIGHT,
           sun: tuple[float, float, float] | None = None) -> np.ndarray:
    """The disk as it is lit, 1 in its middle at full phase, on a grid FINER times as fine: (n * FINER, n * FINER)."""
    at = (np.arange(n * FINER) + 0.5) / FINER - 0.5
    u, v = (at[None] - x) / radius, (at[:, None] - y) / radius
    d = np.hypot(u, v)
    edge = np.clip((1 - d) * radius * FINER + 0.5, 0, 1)
    up = np.sqrt(np.clip(1 - d * d, 0, 1))  # how steeply we look at the ground, and the Sun shines on it
    lit = up if sun is None else np.clip(u * sun[0] + v * sun[1] + up * sun[2], 0, None)
    both = lit + up
    # (the law makes the very rim on the Sun's side twice as bright; rough ground does not)
    as_moon = np.where(both > 1e-6, np.minimum(2 * lit / np.maximum(both, 1e-6), 1.2), 1.0 if sun is None else 0.0)
    return (edge * (like_moon * as_moon + (1 - like_moon) * lit)).astype(np.float32)


def _shapes(order: int, u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    """The smooth shapes on the disk of radius 1 up to this order that are not round (Zernike's polynomials, each of mean
    square 1): one side against the other, a band against the two caps beside it, and so on to finer ones."""
    far, angle = np.hypot(u, v), np.arctan2(v, u)
    out = []
    for n in range(1, order + 1):
        for m in range(n % 2 or 2, n + 1, 2):
            along = sum((-1) ** k * math.factorial(n - k) / (math.factorial(k) * math.factorial((n + m) // 2 - k)
                                                             * math.factorial((n - m) // 2 - k)) * far ** (n - 2 * k)
                        for k in range((n - m) // 2 + 1)) * math.sqrt(2 * (n + 1))
            out += [along * np.cos(m * angle), along * np.sin(m * angle)]
    return out


def _coarse(a: np.ndarray) -> np.ndarray:
    return a.reshape(a.shape[0] // FINER, FINER, a.shape[1] // FINER, FINER).mean(axis=(1, 3))


def _markings(tile: _Tile, halves: list[np.ndarray], fits: list[_Fit], first: _Fit, radius: float, use: np.ndarray,
              like_moon: float = USUAL_LIGHT, sun: tuple[float, float, float] | None = None) -> tuple[np.ndarray | None, dict]:
    """The moon's dark and bright regions: (by how much each place of the disk is brighter than the plain one, on the grid that
    is FINER times as fine, or None when nothing is shown; for the picture's file: "markings", how much of what was found is
    shown, 0..1, "markings_rms", how strong that is, and "false", what the halves share beside the disk, both in parts of
    the moon's brightness)."""
    n, nc = tile.n, len(fits)
    width = first.blur.fwhm(min(1, nc - 1))
    wide = 2 * radius / width
    nothing = {"markings": 0.0, "markings_rms": 0.0}
    if wide < LEAST_WIDE:
        return None, nothing
    order = int(np.clip(round(SHAPES_PER_BLUR * wide), 1, MOST_SHAPES))
    yy, xx = np.mgrid[:n, :n]
    far = np.hypot(xx - first.x, yy - first.y)
    counts = (far < radius + 1.6 * width + 1) & (use > 0)
    at = (np.arange(n * FINER) + 0.5) / FINER - 0.5
    shapes = _shapes(order, (at[None] - first.x) / radius, (at[:, None] - first.y) / radius)
    lit = _drawn(first.x, first.y, radius, n, like_moon, sun)
    full = _drawn(first.x, first.y, radius, n, like_moon)  # as the fit took it
    powers = [(i, p - i) for p in range(BLUR_TERMS + 1) for i in range(p + 1)]
    mine, marks = len(powers) + 3, len(shapes)
    if counts.sum() < 4 * (mine + marks):
        return None, nothing
    sky = np.stack([np.ones(int(counts.sum())), (xx[counts] - first.x) / n, (yy[counts] - first.y) / n], 1)
    plain, phase = np.fft.rfft2(_coarse(full)), _coarse(lit - full)
    kx, ky = tile.fx * width, tile.fy * width
    columns, left = [], [[], []]
    for c, f in enumerate(fits):
        otf = f.blur.otf(tile.k, c)
        # what else the blur can be: brighter, moved, wider, drawn out, lopsided
        k = [np.fft.irfft2(plain * otf * 1j ** (i + j) * kx ** i * ky ** j, s=(n, n))[counts] for i, j in powers]
        k = np.stack(k, 1)
        a = np.zeros((int(counts.sum()), nc * mine + marks))
        a[:, c * mine:(c + 1) * mine] = np.concatenate([k / np.sqrt((k ** 2).sum(axis=0)), sky], 1)
        a[:, nc * mine:] = np.stack([tile.blurred(_coarse(lit * z), otf)[counts] for z in shapes], 1)
        columns.append(a)
        known = tile.blurred(phase, otf)
        for half, into in zip(halves, left):
            into.append((tile.moved(half[..., c] - f.model, f.x - first.x, f.y - first.y) / f.height - known)[counts])
    data = [0.5 * (u + v) for u, v in zip(*left)]
    noise = [float(np.std(0.5 * (u - v))) for u, v in zip(*left)]
    usual = np.zeros(nc * mine + marks)
    usual[nc * mine:] = 1 / USUAL_MARKING ** 2
    beside = far[counts] > radius + 0.25 * width + 0.5
    rings = np.clip(((far[counts] - radius) / max(0.25 * width, 1.0)).astype(int) + 50, 0, 99)
    in_ring = np.maximum(np.bincount(rings, minlength=100), 1)

    def not_round(v: np.ndarray) -> np.ndarray:  # (a blur that is round, but otherwise than the fitted one, makes no marking)
        return v - (np.bincount(rings, v, 100) / in_ring)[rings]

    lopsided = math.sqrt(max(float(np.mean(np.prod([not_round(np.mean(part, axis=0))[beside] for part in left], axis=0))), 0.0))
    false = 0.0
    for _ in range(3):
        weights = [1 / ((NOISE_COUNTS * v) ** 2 + (FALSE_COUNTS * false) ** 2 + 1e-12) for v in noise]
        seen = sum(a.T @ a * w for a, w in zip(columns, weights))
        seen[np.diag_indices(len(usual))] += 1e-9 * np.trace(seen) / len(usual) * (usual == 0)
        spread = np.linalg.inv(seen + np.diag(usual))
        found = spread @ sum(a.T @ d * w for a, d, w in zip(columns, data, weights))
        one, two = (not_round(np.mean([v - a @ found for a, v in zip(columns, part)], axis=0)) for part in left)
        false = math.sqrt(max(float(np.mean(one[beside] * two[beside])), 0.0) + (LOPSIDED * lopsided) ** 2)
    found = found[nc * mine:]
    by_chance = np.diag(spread @ seen @ spread)[nc * mine:]  # what noise so strong makes of each shape
    # each order by itself: the coarse shapes are known much better than the fine ones
    of_order = np.concatenate([np.full(2 * len(range(k % 2 or 2, k + 1, 2)), k) for k in range(1, order + 1)])
    shown = np.zeros(marks)
    for k in range(1, order + 1):
        mine_ = of_order == k
        shown[mine_] = np.clip(1 - SURE * by_chance[mine_].sum() / max(float(found[mine_] @ found[mine_]), 1e-30), 0, 1)
    strength = math.sqrt(float(found @ found))
    found = found * shown
    told = {"markings": round(math.sqrt(float(found @ found)) / max(strength, 1e-30), 2),
            "markings_rms": round(math.sqrt(float(found @ found)), 4), "false": round(false, 5), "shapes": order,
            "shapes_shown": [round(float(shown[of_order == k][0]), 2) for k in range(1, order + 1)]}
    if not shown.any():
        return None, told
    return np.clip(sum(a * z for a, z in zip(found, shapes)), -MOST_MARKING, MOST_MARKING), told


def put_in(x: np.ndarray, moons: list[Moon], balance: np.ndarray, edge_px: float, part: float = 1.0) -> np.ndarray:
    """The finished picture (linear, balanced) with the moons back. part: 1 the clean ones, 0 as they were in the stack.
    edge_px: how soft (sigma) their edges are."""
    x = x.copy()
    for m in moons:
        h, w = m.was.shape[:2]
        add = np.zeros_like(m.was)
        if part > 0:
            soft = cv2.GaussianBlur(m.disk, (0, 0), max(0.3, edge_px) * FINER)
            clean = soft.reshape(h, FINER, w, FINER, -1).mean(axis=(1, 3))
            add += np.float32(part) * clean
        if part < 1:
            add += np.float32(1 - part) * m.was
        x[m.box] += add * balance
    return x


SWITCH = "\"Clean moons beside the planet\" on the Sharpen tab switches it off"


def note(moons: list[Moon]) -> str:
    """For the picture's notes: what is worked out and not seen."""
    names = [m.name for m in moons]
    if not names:
        return ""

    def listed(names: list[str]) -> str:
        return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]

    many = len(names) > 1
    marked = [m.name for m in moons if m.info.get("markings", 0) > 0]
    regions = f", and the dark and bright regions of {listed(marked)}" if marked else ""
    return (f"{listed(names)} {'are' if many else 'is'} drawn with a clean edge at {'their' if many else 'its'} known size: "
            "the edge and the shading towards it are worked out, the brightness and the colours are measured"
            f"{regions}. {SWITCH}")

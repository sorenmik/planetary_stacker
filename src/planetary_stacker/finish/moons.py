"""Moons beside the planet, finished by themselves.

A moon is a disk of 3 to 10 px, about as wide as the blur, so the planet's sharpening does not suit it: made for the detail in
the clouds, it lifts what a moon is made of up to twelve times, and any small difference between the colours comes out as a
coloured blob with a ring. But of a moon more is known than of the clouds: where it is and how large (from the orbits, see
geometry/moons.py). So each moon that stands free of the planet

1. is found, and taken out of the stack before the planet is sharpened;
2. gives its own blur: that which makes a round disk of the known size look like the moon in the stack, for each colour (a fit
   of the middle, the width and the shape of the blur; Gauss-Newton). The colours' middles are laid on each other;
3. is drawn as that disk with a clean edge, as soft as the planet's. How bright and of what colour is measured: all of its light in
   the stack, spread over the disk, and what the blur has scattered further out made up for (7 to 14 %; the planet's limb tells
   how much). It is not taken from the moon's own fit: blur with wide wings and a brighter moon look the same to that, and it
   made real moons 1.6 to 2.3 times too bright;
4. gets what the two halves of the stack show alike beyond the plain disk (dark poles, bright plains), sharpened with its own
   blur. Only where that is clearly more than what the halves show alike just outside the disk, where nothing can be: a telescope
   out of line makes the same lopsided light in both halves, and on a moon it looks like a marking.

The edge is therefore worked out and not seen, as the planet's own clean limb is; the picture's notes say so, and
`FinishSettings.clean_moons` switches it off. What it brings, measured: docs/how-it-works.md, chapter 6.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..model import Stack
from .blur import Blur

DARKER_RIM = 0.12  # a moon near full is this much darker at its edge than in its middle
SMALLEST = 0.7  # px: the radius below which a moon is a point, and is left as it is
SHAPES = (0.7, 1.9)  # of the blur (blur.py)
WINGS = 4.0  # blurs: as far beyond its edge as a moon's light is looked for
LEAST_WITHIN = 0.75  # a moon is never made brighter than by this for the light that is scattered further out
MISFIT = 0.25  # a moon whose light is this far from a blurred disk (smeared, cut off, two in one) is left as it is
MARKINGS = (1.5, 3.0)  # times what is shared outside the disk: from the first on markings are shown, from the second in full


@dataclass
class Moon:
    """One moon of a stack, taken out of it."""

    name: str
    x: float  # px, where it is drawn: its middle in green
    y: float
    radius: float
    box: tuple[slice, slice]  # its piece of the picture
    was: np.ndarray  # (h, w, colours): what was taken out
    disk: np.ndarray  # (h, w, colours): the clean one, sky 0, before the edge is made soft: finer by FINER
    rest: np.ndarray  # (h, w, colours): what both halves show beyond the plain disk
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

    def __init__(self, n: int, radius: float) -> None:
        from .blur import _j0
        self.n = n
        self.fy, self.fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]
        self.k = np.hypot(self.fy, self.fx).astype(np.float32)
        z = 2 * math.pi * radius * np.maximum(self.k.astype(np.float64), 1e-9)
        j1 = _j1(z)
        plain = 2 * j1 / z  # a disk of brightness 1, its light 1
        bowl = 4 * (2 * j1 / z - _j0(z)) / z ** 2 * 2  # 1 - (distance from the middle)^2, its light 1
        light = 1 - DARKER_RIM, DARKER_RIM / 2
        self.disk = (plain * light[0] + bowl * light[1]) * math.pi * radius ** 2
        self.disk[0, 0] = (light[0] + light[1]) * math.pi * radius ** 2

    def through(self, x: float, y: float, blur: Blur, channel: int) -> np.ndarray:
        """The disk of brightness 1 with its middle at (x, y), blurred."""
        move = np.exp(-2j * math.pi * (self.fy * y + self.fx * x))
        return np.fft.irfft2(self.disk * move * blur.otf(self.k, channel), s=(self.n, self.n))

    def moved(self, a: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """What lay at (x + dx, y + dy) comes to (x, y)."""
        return np.fft.irfft2(np.fft.rfft2(a) * np.exp(2j * math.pi * (self.fy * dy + self.fx * dx)), s=a.shape)


@dataclass
class _Fit:
    x: float
    y: float
    blur: Blur
    model: np.ndarray  # the moon's light alone
    misfit: float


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
                float(np.sqrt((e @ e) / max(float(((model * use) ** 2).sum()), 1e-30))))


def places(stack: Stack, img: np.ndarray, blur_px: float) -> list:
    """The moons that stand free of the planet on the picture (sky at 0), found near where their orbits say they are."""
    from ..geometry.derotate import view_of
    from ..geometry.moons import find_on_picture, moons_at
    if stack.surface or stack.outline is None or stack.time is None:
        return []
    if stack.meta.get_value("time_from") == "file's date":  # (the time is not known: nor are the moons' places)
        return []
    try:
        view = view_of(stack)
        there = moons_at(view)
    except (ValueError, KeyError, TypeError, AttributeError):
        return []
    out = []
    for p in there:
        if p.kind != "moon" or not p.visible or p.on_disk or p.radius < SMALLEST:
            continue
        if not (0 <= p.x < img.shape[1] and 0 <= p.y < img.shape[0]):
            continue
        found, _ = find_on_picture(img, p, view, max(1.0, blur_px / 2.355))
        if found is not None:
            out.append(found)
    return out


def take_out(stack: Stack, img: np.ndarray, a: np.ndarray, b: np.ndarray, blurs: list[Blur], lit: np.ndarray) -> tuple:
    """(img, a, b without the moons, the moons). img, a, b: the stack and its halves, (h, w, colours), the sky at 0, the colours
    laid on each other; blurs: the planet's, for each colour (for a start); lit: where the planet is."""
    nc = img.shape[2]
    mid = min(1, nc - 1)
    fwhm = blurs[mid].fwhm(mid)
    there = places(stack, img.mean(axis=2), fwhm)
    if not there:
        return img, a, b, []
    h, w = img.shape[:2]
    away = cv2.distanceTransform((~lit).astype(np.uint8), cv2.DIST_L2, 5)
    img, a, b, moons = img.copy(), a.copy(), b.copy(), []
    for p in there:
        others = [q for q in there if q is not p]
        moon = _one(p, others, img, a, b, blurs, away, fwhm)
        if moon is None:
            continue
        noise = 0.5 * (a[moon.box] - b[moon.box])
        img[moon.box] -= moon.was
        # what is left is the sky and its noise; the halves keep their difference, so the noise is measured as before
        a[moon.box], b[moon.box] = img[moon.box] + noise, img[moon.box] - noise
        moons.append(moon)
    return (img, a, b, moons) if moons else (img, a, b, [])


def _one(p, others: list, img: np.ndarray, a: np.ndarray, b: np.ndarray, blurs: list[Blur], away: np.ndarray,
         fwhm: float) -> Moon | None:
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
    tile = _Tile(n, p.radius)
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
    # its light: all of it, spread over the disk
    disk_light = math.pi * p.radius ** 2 * (1 - DARKER_RIM / 2)
    level = np.array([float(light[..., c][free & (far < reach)].sum()) / disk_light / _within(p.radius, reach, blurs[c], c)
                      for c in range(nc)])
    if (level <= 0).any():
        return None
    disk = _drawn(x - x0, y - y0, p.radius, n)
    rest, marked = _markings(tile, [ha - sky, hb - sky], fits, first, p.radius, use, level)
    # taken out: everything within reach, fading into the sky round it
    fade = np.clip((reach - far) / (0.25 * reach), 0, 1)
    fade = (fade * fade * (3 - 2 * fade) * free)[..., None]
    cut = np.s_[max(0, -y0):n - max(0, y0 + n - h), max(0, -x0):n - max(0, x0 + n - w)]
    noise = 0.5 * (ha - hb)
    box = (slice(max(0, y0), min(h, y0 + n)), slice(max(0, x0), min(w, x0 + n)))
    wide = [f.blur.fwhm(c) for c, f in enumerate(fits)]
    fine = np.s_[cut[0].start * FINER:cut[0].stop * FINER, cut[1].start * FINER:cut[1].stop * FINER]
    return Moon(p.name, x, y, p.radius, box, ((light - noise) * fade)[cut].astype(np.float32),
                (disk[fine][..., None] * level).astype(np.float32), rest[cut].astype(np.float32), wide[mid],
                {"name": p.name, "x": round(x, 2), "y": round(y, 2), "radius_px": round(p.radius, 2),
                 "blur_px": [round(v, 2) for v in wide], "blur_shape": round(first.blur.shape, 2),
                 "colours_apart_px": [[round(f.x - first.x, 2), round(f.y - first.y, 2)] for f in fits],
                 "misfit": round(first.misfit, 3), "markings": round(marked, 2),
                 "level": [round(float(v), 5) for v in level]})


def _within(radius: float, reach: float, blur: Blur, channel: int) -> float:
    """The part of a moon's light that this blur leaves within `reach` of its middle."""
    n = max(128, 2 ** math.ceil(math.log2(6 * reach)))
    tile = _Tile(n, radius)
    far = np.hypot(*(np.mgrid[:n, :n] - n // 2))
    return float(np.clip(tile.through(n // 2, n // 2, blur, channel)[far < reach].sum() / tile.disk[0, 0], LEAST_WITHIN, 1.0))


def _drawn(x: float, y: float, radius: float, n: int) -> np.ndarray:
    """The disk on a grid FINER times as fine, (n * FINER, n * FINER)."""
    at = (np.arange(n * FINER) + 0.5) / FINER - 0.5
    d = np.hypot(at[None] - x, at[:, None] - y)
    edge = np.clip((radius - d) * FINER + 0.5, 0, 1)
    return (edge * (1 - DARKER_RIM * np.minimum(d / radius, 1) ** 2)).astype(np.float32)


def _markings(tile: _Tile, halves: list[np.ndarray], fits: list[_Fit], first: _Fit, radius: float, use: np.ndarray,
              level: np.ndarray) -> tuple[np.ndarray, float]:
    """What both halves show beyond a plain disk, sharpened, in parts of the stack's light; and how much of it is shown, 0..1."""
    n, nc = tile.n, len(fits)
    yy, xx = np.mgrid[:n, :n]
    far = np.hypot(xx - first.x, yy - first.y)
    out = np.zeros((n, n, nc))
    # is there more alike inside than just outside, where there can be nothing?
    within = (far < 0.9 * radius) & (use > 0)
    beside = (far > 1.15 * radius) & (far < max(2.2 * radius, radius + 1.0 * first.blur.fwhm(0))) & (use > 0)
    if within.sum() < 12 or beside.sum() < 12:
        return out, 0.0
    parts = [np.mean([(half[..., c] - f.model) / level[c] for c, f in enumerate(fits)], axis=0) for half in halves]
    fine = max(0.8, 0.25 * first.blur.fwhm(min(1, nc - 1)))
    one, two = (cv2.GaussianBlur(v, (0, 0), fine) for v in parts)

    def alike(q: np.ndarray) -> float:
        u, v = one[q], two[q]
        if q is within:  # (a plain disk a little brighter or darker is no marking)
            u, v = u - u.mean(), v - v.mean()
        return math.sqrt(max(float((u * v).mean()), 0.0))

    ratio = alike(within) / max(alike(beside), 1e-9)
    shown = float(np.clip((ratio - MARKINGS[0]) / (MARKINGS[1] - MARKINGS[0]), 0, 1))
    if shown <= 0:
        return out, 0.0
    window = np.clip(radius + 1.0 - far, 0, 1)
    ring = np.minimum((tile.k * n + 0.5).astype(int), n)
    count = np.maximum(np.bincount(ring.ravel()), 1)

    def by_size(power: np.ndarray) -> np.ndarray:
        v = np.bincount(ring.ravel(), power.ravel()) / count
        return np.convolve(np.pad(v, 1, "edge"), [0.25, 0.5, 0.25], "valid")

    for c, f in enumerate(fits):
        u, v = (tile.moved(half[..., c] - f.model, f.x - first.x, f.y - first.y) * window for half in halves)
        both, apart = np.fft.rfft2(0.5 * (u + v)), np.fft.rfft2(0.5 * (u - v))
        keep = np.clip(1 - by_size(np.abs(apart) ** 2) / np.maximum(by_size(np.abs(both) ** 2), 1e-30), 0, 1)[ring]
        otf = f.blur.otf(tile.k, c)
        soft = np.exp(-2 * (math.pi * tile.k * 0.45 * max(1.0, f.blur.fwhm(c) / 4)) ** 2)
        v = np.fft.irfft2(both * keep * otf / (otf ** 2 + 0.08 ** 2) * soft, s=(n, n)) * window
        disk = far < radius
        v = v - float(v[disk].mean()) * window  # (its brightness is measured already)
        out[..., c] = shown * np.clip(v, -0.6 * level[c], 0.6 * level[c])
    return out, shown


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
            add += np.float32(part) * np.maximum(clean + m.rest, 0)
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
    many = len(names) > 1
    listed = ", ".join(names[:-1]) + " and " + names[-1] if many else names[0]
    return (f"{listed} {'are' if many else 'is'} drawn with a clean edge at {'their' if many else 'its'} known size: the edge is "
            f"worked out, the brightness and the colours are measured. {SWITCH}")

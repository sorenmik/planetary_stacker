"""The ground of the AI's lessons (teach.py): invented, but as strong as the real one, and another one every time.

The AI judges the blur of a stack by how strong the detail is at each size. So it has to learn from surfaces whose detail is as
strong as on the real planets. Those of the test bench (scenes.py) were drawn to look rich: their clouds are twice as strong as
Jupiter's and five times as strong as Saturn's, and there is only one of each.

Here the same drawings are brought to the strength that was measured on maps of the real surfaces (`REAL`): Jupiter, Saturn,
Uranus and Neptune from the Hubble telescope (OPAL), Mars from Mars Global Surveyor, Mercury from MESSENGER, Venus from Akatsuki.
Only these few numbers come from there. No real map is drawn in a lesson, so the real maps are an honest examination. Each
number of a ground (a whole number) gives another surface, a little stronger or weaker, as the real ones change from year to year.

The Moon stays the bench's own: its detail is as strong as the real one. Craters that are less steep, with less black shadow, are
nearer to most photographs, but what the AI learned from them won less on real ground (docs/design.md, section 15).
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from planetary_imager.bodies import textures

from . import scenes

WIDE = 2048  # px around the globe: more than twice as fine as the largest planet of a lesson
SIZES = (0.35, 0.7, 1.5, 3.0, 6.0, 12.0)  # degrees on the globe: between two neighbours lies one band of sizes
# How strong the detail of each band is, in percent of the brightness (root mean square, green light, up to 50 degrees from the
# equator): what changes along a circle of latitude (clouds, ground), and what is the same all around (belts).
REAL = {
    "jupiter": ((0.75, 1.25, 1.55, 1.75, 1.65), (0.1, 0.4, 1.2, 2.3, 3.4)),
    "saturn": ((0.20, 0.20, 0.20, 0.20, 0.20), (0.05, 0.22, 0.67, 1.40, 2.40)),
    "mars": ((0.60, 1.20, 1.60, 2.20, 2.80), (0.0, 0.1, 0.2, 0.3, 1.0)),
    "mercury": ((2.60, 2.90, 2.90, 3.10, 3.30), (0.0, 0.1, 0.2, 0.3, 0.8)),
    "venus": ((0.10, 0.20, 0.40, 0.80, 1.20), (0.0, 0.05, 0.1, 0.4, 0.9)),  # (in ultraviolet; in the light we see: almost nothing)
    "uranus": ((0.03, 0.06, 0.09, 0.15, 0.17), (0.0, 0.02, 0.04, 0.1, 0.12)),
    "neptune": ((0.03, 0.08, 0.10, 0.17, 0.18), (0.0, 0.02, 0.04, 0.1, 0.12)),
}
# ... and what is larger than the last size, where the drawing has too little of it
BROAD = {"mercury": (10.0, 3.5), "venus": (4.0, 6.0)}
# By how much one ground may be stronger or weaker than that (the spread of the logarithm): the clouds, the belts
SPREAD = {"jupiter": (0.30, 0.20), "saturn": (0.45, 0.25), "mars": (0.30, 0.30), "mercury": (0.30, 0.30), "venus": (0.5, 0.5),
          "uranus": (0.5, 0.5), "neptune": (0.5, 0.5)}


def _bands(log: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The logarithm of a map, taken apart by size: [finer than the first, each band of `SIZES`], and what is coarser."""
    w = log.shape[1]
    deg, side = w / 360.0, w // 8
    around = np.hstack([log[:, -side:], log, log[:, :side]])  # (it goes on on the other side)
    levels = [around]
    for s in SIZES:
        sigma = s * deg / 2.3548
        k = max(1, int(sigma / 4))  # (coarse ones on a smaller copy)
        small = around if k == 1 else cv2.resize(around, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / k)
        levels.append(small if k == 1 else cv2.resize(small, around.shape[1::-1], interpolation=cv2.INTER_CUBIC))
    levels = [v[:, side:side + w] for v in levels]
    return [a - b for a, b in zip(levels[:-1], levels[1:])], levels[-1]


def _near_equator(a: np.ndarray) -> np.ndarray:
    h = a.shape[0]
    return a[int(h * 40 / 180):int(h * 140 / 180)]


def strength(m: np.ndarray) -> tuple[list[float], list[float]]:
    """How strong the detail of a map is in each band, percent: (along the circles of latitude, the same all around)."""
    bands, _ = _bands(np.log(np.maximum(m[..., 1], 1e-3)).astype(np.float32))
    along, belts = [], []
    for b in bands[1:]:
        b = _near_equator(b)
        row = b.mean(axis=1, keepdims=True)
        along.append(100 * float((b - row).std()))
        belts.append(100 * float(row.std()))
    return along, belts


def as_strong(m: np.ndarray, along: np.ndarray, belts: np.ndarray, broad: tuple | None = None) -> np.ndarray:
    """The map m with its detail of each band made so strong (percent: along the circles of latitude, the belts). broad: the same
    two numbers for what is coarser than all bands; None: as it is."""
    def changed(part: np.ndarray, goal: tuple | None, factor: tuple = (1.0, 1.0)) -> tuple[np.ndarray, tuple]:
        row = part.mean(axis=1, keepdims=True)
        rest = part - row
        if goal is not None:
            has = 100 * float(_near_equator(rest[..., 1]).std()), 100 * float(_near_equator(row[..., 1]).std())
            factor = min(goal[0] / max(has[0], 1e-3), 40.0), min(goal[1] / max(has[1], 1e-3), 4.0)
        return factor[0] * rest + factor[1] * row, factor
    parts, coarse = _bands(np.log(np.maximum(m, 1e-3)).astype(np.float32))
    middle = coarse.mean(axis=(0, 1))
    out, factor = middle + changed(coarse - middle, broad)[0], (1.0, 1.0)
    for i in reversed(range(len(parts))):  # (finer than the first band: changed as the first band is)
        part, factor = changed(parts[i], (along[i - 1], belts[i - 1]) if i else None, factor)
        out = out + part
    return np.clip(np.exp(out), 0.02, 1).astype(np.float32)


def _craters(rng: np.random.Generator, h: int, w: int, count: int = 1500) -> np.ndarray:
    """Dark floors, bright rims, and around the young ones bright rays: a change of brightness."""
    out = np.zeros((h, w), np.float32)
    deg = w / 360.0
    for _ in range(count):
        size = float(min(0.3 * rng.random() ** -0.55, 6.0))  # radius, degrees
        lat, lon = math.degrees(math.asin(float(rng.uniform(-0.98, 0.98)))), float(rng.uniform(0, 360))
        young = rng.random() < 0.12
        reach = size * (7.0 if young else 2.2)
        near = max(math.cos(math.radians(lat)), 0.15)
        ry, rx = int(reach * deg) + 2, min(int(reach * deg / near) + 2, w // 2 - 1)
        y0, x0 = int((90 - lat) * deg), int(lon * deg)
        ys = np.arange(max(y0 - ry, 0), min(y0 + ry + 1, h))
        xs = np.arange(x0 - rx, x0 + rx + 1)
        dy, dx = (ys - y0)[:, None] / deg / size, (xs - x0)[None] / deg * near / size
        q = np.hypot(dx, dy).astype(np.float32)
        tone = -0.5 * np.exp(-(q / 0.8) ** 4) + 0.6 * np.exp(-((q - 1) / 0.3) ** 2)
        if young:
            rays = np.cos(np.arctan2(dy, dx) * int(rng.integers(5, 12)) + float(rng.uniform(0, 6.3))) ** 4
            tone = tone + 1.6 * np.exp(-q / 2.2) * (0.3 + 0.7 * rays)
        out[np.ix_(ys, xs % w)] += float(rng.uniform(0.3, 1.0)) * tone
    return out


def _dark_areas(rng: np.random.Generator, seed: int, h: int, w: int) -> np.ndarray:
    """Mars: large dark areas with sharp, ragged edges in calm deserts. 0 (bright) to 1."""
    deg = w / 360.0
    n = scenes.noise(h, w, seed, 1.9, 0.5 * deg, 90 * deg)
    level = float(np.quantile(n, rng.uniform(0.55, 0.8)))
    return 1 / (1 + np.exp(-(n - level) / (float(rng.uniform(0.08, 0.35)) * n.std())))


def _drawn(key: str, seed: int, season: float) -> np.ndarray:
    """What is then brought to the right strength."""
    h, w, deg = WIDE // 2, WIDE, WIDE / 360.0
    if key == "jupiter":
        return scenes.jupiter_map.__wrapped__(seed, w, float(np.random.default_rng(seed).uniform(0, 360)))
    if key == "saturn":
        return scenes.saturn_map.__wrapped__(seed, w)
    if key == "mars":
        out, rng = scenes.mars_map.__wrapped__(season, seed, w), np.random.default_rng(seed + 4)
        ground = out[..., 0] < 0.6  # (not the white caps)
        dark = float(rng.uniform(0.25, 0.6)) * _dark_areas(rng, seed + 5, h, w) * ground
        return out * (1 - dark[..., None] * np.array([0.5, 0.8, 1.0], np.float32))
    base = cv2.resize(textures.plain(key, int(season)), (w, h), interpolation=cv2.INTER_LINEAR)
    vx, vy = scenes._flow(h, w, seed + 1, 30 * deg, 4 * deg, 0.4 * deg)
    fine = scenes.noise(h, w, seed + 2, 1.2, 0.35 * deg, 120 * deg)
    if key == "mercury":
        fine = 0.5 * fine + _craters(np.random.default_rng(seed + 3), h, w)
    else:
        lat = (90 - (np.arange(h) + 0.5) * 180 / h)[:, None]
        fine = fine + scenes.noise(h, 2, seed + 4, 1.0, 1.0 * deg, 80 * deg)[:, :1]  # (belts)
        fine = scenes.stirred([fine], vx + (0.5 * deg * np.sin(np.radians(lat) * 9)).astype(np.float32), vy, 10)[0]
        fine = fine * np.clip((88 - np.abs(lat)) / 25, 0, 1).astype(np.float32)  # (all columns of the map meet at the pole)
    return np.clip(base * np.exp(0.02 * fine)[..., None], 0.02, 1).astype(np.float32)


@lru_cache(maxsize=4)
def planet_map(key: str, seed: int, season: float = 0.0) -> np.ndarray:
    """A map of the planet for the lessons. seed: which ground. season: on Mars the Sun's longitude, degrees; on Uranus which
    pole is bright, 1 or -1."""
    rng = np.random.default_rng(seed + 91)
    along, belts = (np.array(v) for v in REAL[key])
    slope = np.linspace(-0.5, 0.5, len(along))
    spread, broad = SPREAD[key], np.array(BROAD.get(key, (0.0, 0.0)))
    if key == "venus":  # (from the light that we see to ultraviolet)
        part = float(np.exp(rng.uniform(math.log(0.06), 0)))
        along, belts, broad = along * part, belts * part, broad * part
    along = along * np.exp(rng.normal(0, spread[0]) + slope * rng.normal(0, 0.4))
    belts = belts * np.exp(rng.normal(0, spread[1]) + slope * rng.normal(0, 0.3))
    out = as_strong(_drawn(key, seed, season), along, belts, tuple(broad) if broad.any() else None)
    if key in ("uranus", "neptune"):  # (now and then a few white clouds)
        h, w = out.shape[:2]
        lat, lon = textures._grid(h, w)
        for _ in range(int(rng.poisson(1.5))):
            la, lo, s = float(rng.uniform(-60, 60)), float(rng.uniform(0, 360)), float(rng.uniform(1.0, 5.0))
            k = float(rng.uniform(0.05, 0.35))
            textures._local(out, lat, lon, la, lo, 4 * s, 8 * s, (0.95, 0.97, 0.98),
                            lambda a, b, la=la, lo=lo, s=s, k=k: k * textures._blob(a, b, la, lo, s * 0.5, s))
    return np.clip(out, 0.02, 1).astype(np.float32)


@lru_cache(maxsize=4)
def rings(seed: int) -> np.ndarray:
    """As `scenes.ringlets`, with the contrast of the real ones (twice as strong), and brighter or darker beside the globe: near
    opposition the rings shine brightly."""
    rng = np.random.default_rng(seed + 92)
    fine = scenes.ringlets.__wrapped__(seed) * float(np.exp(rng.normal(math.log(1.7), 0.35)))
    return ((1 + np.clip(fine, -0.6, 0.6)) * float(np.exp(rng.normal(0, 0.12))) - 1).astype(np.float32)

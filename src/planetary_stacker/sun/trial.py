"""Made-up pictures of the Sun with known truth, for tests: a surface that turns, spots, dark filaments, prominences, a disk
darker toward the limb, light from one side, Newton's rings, air and noise."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..model import Meta, Stack
from .rotation import Axis, axis_at, to_sphere, turned


@dataclass
class SunView:
    """How one picture looks at the Sun."""

    cx: float
    cy: float
    radius: float
    axis: Axis
    days: float = 0.0  # since the map's own moment


@dataclass
class SunTrial:
    stacks: list[Stack]
    views: list[SunView]
    clean: list[np.ndarray] = field(default_factory=list)  # without rings, uneven light, blur and noise

    def place(self, i: int, j: int, x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where a spot at (x, y) of picture i is in picture j, and whether it is on the near side in both."""
        return turned(x, y, self.views[i], self.views[j])


def surface(seed: int = 1, height: int = 900, halpha: bool = True) -> np.ndarray:
    """A map of the whole Sun (latitude down, longitude to the right), about 1."""
    rng = np.random.default_rng(seed)
    h, w = height, 2 * height

    def noise(s):
        n = rng.standard_normal((h, w)).astype(np.float32)
        n = cv2.GaussianBlur(np.hstack([n[:, -200:], n, n[:, :200]]), (0, 0), s)[:, 200:-200]
        return n / n.std()
    out = 1 + 0.025 * noise(1.3) + 0.025 * noise(3) + 0.01 * noise(20)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    patchy = np.clip(noise(4), 0, 2)
    for _ in range(26):  # spots (and in H-alpha bright areas around them, and filaments) between 40 degrees north and south
        lat, lon = float(rng.uniform(-38, 38)), float(rng.uniform(0, 360))
        cx, cy, r = lon / 360 * w, (90 - lat) / 180 * h, float(rng.uniform(3, 9)) * h / 900
        d2 = ((xx - cx + w / 2) % w - w / 2) ** 2 + (yy - cy) ** 2
        if halpha:
            out += 0.35 * np.exp(-d2 / (2 * (4 * r) ** 2)) * patchy
        out *= 1 - 0.65 * np.exp(-((d2 / r**2) ** 2))
        if halpha:
            a, n = float(rng.uniform(0, math.pi)), int(rng.integers(40, 90))
            px = cx + 60 + np.cumsum(np.cos(a + 0.3 * np.sin(np.arange(n) / 11)))
            py = cy + 30 + np.cumsum(np.sin(a + 0.3 * np.sin(np.arange(n) / 11)))
            line = np.zeros((h, w), np.float32)
            for turn in (-w, 0, w):  # (what goes over one edge of the map comes in at the other)
                cv2.polylines(line, [np.column_stack([px + turn, np.clip(py, 0, h - 1)]).astype(np.int32)], False, 1.0, 3)
            out *= 1 - 0.3 * np.minimum(1, 2 * cv2.GaussianBlur(line, (0, 0), 1.2))
    return np.clip(out, 0.1, 2.2)


def draw(sun: np.ndarray, view: SunView, shape: tuple[int, int], halpha: bool = True, darkening: float = 0.45,
         prominences: float = 0.08,
         seed: int = 5) -> np.ndarray:
    """What a perfect camera would see, the middle of the disk about 0.6, the sky 0."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    lat, lon, z = to_sphere(x, y, view)
    mh, mw = sun.shape
    wrap = np.hstack([sun, sun[:, :2]])
    v = cv2.remap(wrap, (np.degrees(lon) % 360 / 360 * mw).astype(np.float32),
                  ((90 - np.degrees(lat)) / 180 * mh).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = np.hypot(x - view.cx, y - view.cy) / view.radius
    disk = 0.6 * v * (1 - darkening * (1 - np.sqrt(np.clip(1 - d * d, 0, 1))))
    # the edge falls within the px it goes through
    on = np.clip((1 - d) * view.radius + 0.5, 0, 1)
    out = disk * on
    if halpha and prominences:
        rng = np.random.default_rng(seed)
        a = np.arctan2(y - view.cy, x - view.cx) - math.radians(view.axis.pole_deg)
        rise = np.maximum(d - 1, 0)
        p = 0.25 * np.exp(-rise / 0.006)
        for _ in range(7):
            at, wide, high = (float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.02, 0.05)),
                              float(rng.uniform(0.03, 0.10)))
            da = (a - at + math.pi) % (2 * math.pi) - math.pi
            p += np.exp(-((da / wide) ** 2)) * np.exp(-((rise / high) ** 2)) * (0.6 + 0.4 * np.sin(rise * 160 + da * 90))
        out += 0.6 * prominences * p * (1 - on)
        out += 0.6 * 0.01 * np.exp(-rise / 0.15) * (1 - on)  # the glow around the disk
    return out.astype(np.float32)


def newton(shape: tuple[int, int], period: float, height: float) -> np.ndarray:
    """Rings that get closer from one corner to the other, 1 +- height."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - w * 1.7, y + h * 0.6)
    return (1 + height * np.sin(2 * math.pi * (r / period + (r / (2.2 * w)) ** 2 * w / period * 0.25))).astype(np.float32)


def stack_of(clean: np.ndarray, blur: float = 1.2, noise: float = 0.0015, tilt: float = 0.0,
             rings: tuple[float, float] | None = None,
             seed: int = 0, time: float | None = None, scale: float | None = None, halpha: bool = True) -> Stack:
    """A stack as the stacker would make it from what a perfect camera would see. tilt: how much brighter the right side is than
    the left."""
    h, w = clean.shape
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(clean, (0, 0), blur) if blur else clean.copy()
    a *= 1 + tilt * (np.arange(w, dtype=np.float32) / w - 0.5)
    if rings:
        a *= newton(clean.shape, *rings)
    halves = [(a + math.sqrt(2) * noise * rng.standard_normal((h, w)).astype(np.float32) + 0.01).astype(np.float32)
              for _ in range(2)]
    meta = Meta()
    meta.put("object", "sun", "file")
    if halpha:
        meta.put("filter", "H-alpha", "file")
    if scale:
        meta.put("scale", scale, "measured")
    return Stack(0.5 * (halves[0] + halves[1]), halves[0], halves[1], np.ones((h, w), np.float32), time, black=0.01,
                 scale=scale, surface=True, meta=meta)


def make_series(count: int = 6, hours: float = 3.0, size: int = 640, radius: float = 230.0, seed: int = 1,
                field_deg: float = 0.0,
                wander: float = 6.0, pole_deg: float = 25.0, tell_north: bool = True, time0: float = 1.7e9,
                noise: float = 0.0015) -> SunTrial:
    """The Sun over some hours: it turns, the picture wanders and (field_deg) turns. tell_north: the stacks know where north
    is."""
    from planetary_imager.bodies.ephemeris import view as sky_view
    rng = np.random.default_rng(seed)
    sun = surface(seed)
    out = SunTrial([], [])
    for k in range(count):
        t = k / max(1, count - 1)
        time = time0 + 3600 * hours * t
        v = SunView(size / 2 + float(rng.normal(0, wander)), size / 2 + float(rng.normal(0, wander)), radius,
                    Axis(pole_deg + field_deg * t, axis_at(time)[1]), hours * t / 24)
        clean = draw(sun, v, (size, size))
        s = stack_of(clean, noise=noise, seed=seed * 100 + k, time=time)
        if tell_north:
            p = float(sky_view("sun", _when(time)).pole_pa)
            s.meta.put("north_deg", (v.axis.pole_deg + p) % 360, "measured")
        out.stacks.append(s)
        out.views.append(v)
        out.clean.append(clean)
    return out


def _when(time: float):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(time, timezone.utc)

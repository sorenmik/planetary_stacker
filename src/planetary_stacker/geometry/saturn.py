"""Saturn's rings on a picture (task E7): where they are, what they hide, and where shadows fall.

The globe turns in ten hours; the rings look the same all night. So when Saturn is turned to another moment only the globe's
clouds move: the rings, the part of the globe behind them, and the rings' shadow on the globe stay where they are.
`static_mask` marks those places.

The rings lie in the equator's plane. Their radii are facts (in Saturn's equatorial radii of 60,268 km; NASA Saturnian Rings
Fact Sheet): C 1.239 to 1.527, B to 1.951, Cassini division to 2.027, A to 2.269. How bright and how see-through each is,
is coarse and only used to fit the outline and to say where the rings hide the globe.
"""
from __future__ import annotations

import cv2
import numpy as np

from .planet import PlanetView

# (inner radius, outer radius, brightness against the B ring, how much it hides seen from straight above: 0..1)
RINGS = (("C", 1.239, 1.527, 0.12, 0.10), ("B", 1.527, 1.951, 1.00, 0.85), ("Cassini division", 1.951, 2.027, 0.08, 0.10),
         ("A", 2.027, 2.269, 0.65, 0.45))
RING_INNER, RING_OUTER = RINGS[0][1], RINGS[-1][2]


def ring_profile(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(brightness, opacity seen from straight above) at the distance rho from Saturn's axis, in equatorial radii."""
    bright = np.zeros(np.shape(rho), np.float32)
    opaque = np.zeros(np.shape(rho), np.float32)
    for _, r0, r1, b, o in RINGS:
        inside = (rho >= r0) & (rho < r1)
        bright[inside], opaque[inside] = b, o
    return bright, opaque


def _slanted(opaque: np.ndarray, sine: float) -> np.ndarray:
    """What a ring hides when looked through at a slant: the thinner the angle, the more."""
    return 1.0 - np.power(1.0 - np.clip(opaque, 0.0, 0.999), 1.0 / max(abs(sine), 0.02))


def rings(view: PlanetView, shape: tuple[int, int], supersample: int = 1) -> dict[str, np.ndarray]:
    """The rings on a picture of `shape`, each float32 (h, w):

    rho       distance from the axis of the place where the line of sight crosses the ring plane, equatorial radii
    front     0..1: how much the rings hide at this pixel of what is behind them (0 where the globe is in front)
    light     how bright the rings are here, 1 = the B ring in full sunlight (0 in the globe's shadow or behind the globe)
    shadow    0..1: how much of the sunlight the rings take from the globe's surface seen here
    globe     the pixel shows the globe (it may be seen through the rings)"""
    s = max(1, int(supersample))
    h, w = shape
    xs = (np.arange(w * s, dtype=np.float64) + 0.5) / s - 0.5
    ys = ((np.arange(h * s, dtype=np.float64) + 0.5) / s - 0.5)[:, None]
    q, p = view._disk_coords(xs, ys)
    bt = view._to_disk.T
    v, sun, k2 = bt[:, 2], view.bv.sun_body, view._k2
    p0 = [bt[i, 0] * q + bt[i, 1] * p for i in range(3)]
    out = {}
    vz = v[2] if abs(v[2]) > 1e-4 else 1e-4
    tr = -p0[2] / vz  # along the line of sight (toward us is positive) to the ring plane
    rx, ry = p0[0] + tr * v[0], p0[1] + tr * v[1]
    rho = np.hypot(rx, ry)
    bright, opaque = ring_profile(rho)
    pts, on, _ = view.body_points(xs, ys)
    with np.errstate(invalid="ignore"):
        tg = (pts[..., 0] - p0[0]) * v[0] + (pts[..., 1] - p0[1]) * v[1] + (pts[..., 2] - p0[2]) * v[2]
        before = ~on | (tr > tg)  # the rings are nearer than the globe's surface, or there is no globe
    front = np.where(before, _slanted(opaque, v[2]), 0.0)
    # the globe's shadow on the rings: from the ring point toward the Sun, does the line meet the globe?
    a = sun[0] ** 2 + sun[1] ** 2 + k2 * sun[2] ** 2
    b = rx * sun[0] + ry * sun[1]
    c = rx * rx + ry * ry - 1.0
    disc = b * b - a * c
    shadowed = (disc > 0) & (-b + np.sqrt(np.maximum(disc, 0.0)) > 0)
    lit_face = (v[2] > 0) == (sun[2] > 0)
    light = np.where(before & ~shadowed, bright * (1.0 if lit_face else 0.1), 0.0) * (front > 0)
    # the rings' shadow on the globe: from the surface toward the Sun through the ring plane
    sz = sun[2] if abs(sun[2]) > 1e-4 else 1e-4
    with np.errstate(invalid="ignore"):
        ts = -pts[..., 2] / sz
        sx, sy = pts[..., 0] + ts * sun[0], pts[..., 1] + ts * sun[1]
        _, op = ring_profile(np.nan_to_num(np.hypot(sx, sy)))
        shadow = np.where(on & (ts > 0), _slanted(op, sun[2]), 0.0)
    for name, arr in (("rho", rho), ("front", front), ("light", light), ("shadow", shadow), ("globe", on.astype(np.float32))):
        arr = np.asarray(arr, np.float32)
        out[name] = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA) if s > 1 else arr
    return out


def static_mask(view: PlanetView, shape: tuple[int, int], blur: float = 1.0) -> np.ndarray:
    """0..1 (h, w): 1 where the picture shows something that does not turn with Saturn's clouds: the rings (also in front of
    the globe) and their shadow on the globe. Widened by the picture's blur."""
    r = rings(view, shape)
    still = np.maximum(r["front"] > 0.02, r["shadow"] > 0.05).astype(np.float32)
    grow = max(1, int(round(2.0 * blur + 1.0)))
    still = cv2.dilate(still, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return cv2.GaussianBlur(still, (0, 0), max(0.7, 0.6 * blur))


def ring_layer(view: PlanetView, shape: tuple[int, int], blur: float = 0.0, supersample: int = 1,
               apart: bool = False) -> tuple[np.ndarray | list[np.ndarray], np.ndarray]:
    """(light, through): the rings' own light (1 = B ring), and how much of the globe's light comes through at each pixel
    (1 - what the rings hide, times 1 - their shadow). Blurred by `blur` px. A plain picture of Saturn is then
    globe * through + level * light. apart: the light of each ring (C, B, Cassini division, A) as its own picture, each 1
    where lit, for fitting how bright each is."""
    r = rings(view, shape, supersample)
    light, through = r["light"], (1.0 - r["front"]) * (1.0 - 0.9 * r["shadow"])
    if apart:
        light = [((light > 0) & (r["rho"] >= r0) & (r["rho"] < r1)).astype(np.float32) for _, r0, r1, _, _ in RINGS]
        if blur > 0.05:
            light = [cv2.GaussianBlur(x, (0, 0), float(blur)) for x in light]
        return light, through
    if blur > 0.05:
        light = cv2.GaussianBlur(light, (0, 0), float(blur))
    return light, through

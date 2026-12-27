"""How the Sun's surface moves across a picture: it turns once in about 27 days, faster at the equator than near the poles.

The turning is that of Snodgrass (1983), "Magnetic rotation of the solar photosphere", ApJ 270, 288: 14.37 - 2.30 sin^2(B) -
1.62 sin^4(B) degrees a day against the stars; seen from the Earth, which goes round the same way, 0.9856 less. At the middle of
the disk that is half a degree an hour: 7 px an hour on a disk of 1450 px.

Directions on the picture are degrees clockwise from up, as everywhere in this program.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

EARTH = 0.9856  # degrees a day


@dataclass
class Axis:
    """How the Sun's axis lies in the picture."""

    pole_deg: float  # where its north pole points, clockwise from up
    b0_deg: float  # how far the north pole leans toward us
    mirrored: bool = False


def degrees_a_day(latitude):
    """Seen from the Earth. latitude: radians."""
    s = np.sin(latitude) ** 2
    return 14.37 - 2.30 * s - 1.62 * s * s - EARTH


def _basis(a: Axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(to the pole, to the west along the equator, out of the middle of the disk) in x right, y down, z toward us."""
    t, b = math.radians(a.pole_deg), math.radians(a.b0_deg)
    u = np.array([math.sin(t), -math.cos(t)])
    west = np.array([math.cos(t), math.sin(t)]) * (-1 if a.mirrored else 1)
    return (np.array([*(u * math.cos(b)), math.sin(b)]), np.array([*west, 0.0]), np.array([*(-u * math.sin(b)), math.cos(b)]))


def to_sphere(x, y, view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(latitude, longitude west of the middle at day 0, how far toward us) of the places on a picture. view: cx, cy, radius,
    axis, days. Places off the disk are taken as on its edge."""
    pole, west, out = _basis(view.axis)
    u, v = (np.asarray(x, np.float64) - view.cx) / view.radius, (np.asarray(y, np.float64) - view.cy) / view.radius
    q = np.hypot(u, v)
    k = np.where(q > 1, 1 / np.maximum(q, 1e-12), 1)
    u, v = u * k, v * k
    z = np.sqrt(np.clip(1 - u * u - v * v, 0, 1))
    lat = np.arcsin(np.clip(u * pole[0] + v * pole[1] + z * pole[2], -1, 1))
    lon = np.arctan2(u * west[0] + v * west[1], u * out[0] + v * out[1] + z * out[2])
    return lat, lon - np.radians(degrees_a_day(lat)) * view.days, z


def to_picture(lat, lon, view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The other way: (x, y, how far toward us; below 0 it is behind the limb)."""
    pole, west, out = _basis(view.axis)
    lon = lon + np.radians(degrees_a_day(lat)) * view.days
    p, w, o = np.sin(lat), np.cos(lat) * np.sin(lon), np.cos(lat) * np.cos(lon)
    n = [p * pole[k] + w * west[k] + o * out[k] for k in range(3)]
    return view.cx + view.radius * n[0], view.cy + view.radius * n[1], n[2]


def turned(x, y, a, b) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the places of view a are in view b, and whether they can be seen in both. What is off the disk (prominences) goes
    with the limb."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    lat, lon, _ = to_sphere(x, y, a)
    bx, by, z = to_picture(lat, lon, b)
    q = np.hypot(x - a.cx, y - a.cy) / a.radius
    on = (q < 1) & (z > 0)
    # behind the limb or off the disk: the same place beside the other disk, turned with it
    t = math.radians(b.axis.pole_deg - a.axis.pole_deg)
    k = b.radius / a.radius
    ox = b.cx + k * (math.cos(t) * (x - a.cx) - math.sin(t) * (y - a.cy))
    oy = b.cy + k * (math.sin(t) * (x - a.cx) + math.cos(t) * (y - a.cy))
    if a.axis.mirrored != b.axis.mirrored:
        raise ValueError("One picture is mirrored and the other is not")
    return np.where(on, bx, ox), np.where(on, by, oy), on


def axis_at(time: float) -> tuple[float, float]:
    """(position angle of the Sun's north pole on the sky, from north to the east; B0), degrees."""
    from planetary_imager.bodies.ephemeris import view
    v = view("sun", datetime.fromtimestamp(time, timezone.utc))
    return float(v.pole_pa), float(v.extras.get("b0", v.sub_obs_lat if hasattr(v, "sub_obs_lat") else 0.0))

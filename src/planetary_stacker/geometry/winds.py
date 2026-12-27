"""How fast the clouds turn at each latitude (task E8). Only matters over more than about half an hour.

A planet of gas has no single day: each latitude has its own. `Rotation` says how fast a cloud at a latitude moves in
longitude against the planet's System III (the radio rotation that the ephemeris uses), in degrees a day. Three kinds:

* `Rotation.rigid(body, system)`: one speed everywhere. For Jupiter in System II: most of what is seen (belts, ovals, the
  Great Red Spot) nearly stands still in it. System I is for the equatorial zone.
* `Rotation.systems("jupiter")`: System I within about 9 degrees of the equator, System II elsewhere, with a soft change
  between. The classic visual observer's rule.
* `Rotation.winds(body)`: the zonal wind at each latitude from the table below. The default.

The wind tables are measured: Jupiter from Hubble pictures of 1995 to 1998 (Garcia-Melendo & Sanchez-Lavega 2001, "A study of
the stability of Jovian zonal winds from HST images: 1995-2000", Icarus 152, 316), Saturn from Voyager 1 and 2
(Sanchez-Lavega, Rojas & Sada 2000, "Saturn's zonal winds at cloud level", Icarus 147, 405). Both as published by NASA's
Planetary Data System, Atmospheres Node (atmos.nmsu.edu/planetary_datasets/indexwinds.html), averaged here in steps of 1 and
2 degrees: 2 and 7 m/s (rms) from the single points. Speeds are eastward, in m/s, against System III; latitudes
planetographic. The jets keep their places for decades, their speeds change a little, most of all Jupiter's at 24 degrees north
and Saturn's at the equator. An error of 20 m/s moves a cloud by 0.05 percent of Jupiter's radius in half an hour: a tenth of
a pixel on a disk 400 px across.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from planetary_imager.bodies.catalog import Body

from .planet import as_body, system_drift

# (planetographic latitude, eastward wind m/s against System III), south to north
JUPITER_WINDS = (
    (-90, 0), (-67, 25), (-66, 24), (-65, 13), (-64, 9), (-63, 9), (-62, 17), (-61, 22), (-60, 15), (-59, 6), (-58, 2),
    (-57, 0), (-56, 1), (-55, 8), (-54, 15), (-53, 40), (-52, 41), (-51, 22), (-50, 7), (-49, 1), (-48, -5), (-47, 1),
    (-46, 9), (-45, 21), (-44, 34), (-43, 43), (-42, 33), (-41, 16), (-40, 7), (-39, 0), (-38, 14), (-37, 36), (-36, 39),
    (-35, 34), (-34, 16), (-33, 1), (-32, -10), (-31, 2), (-30, 18), (-29, 31), (-28, 35), (-27, 47), (-26, 41), (-25, 26),
    (-24, 11), (-23, 0), (-22, -14), (-21, -31), (-20, -47), (-19, -49), (-18, -37), (-17, -20), (-16, 0), (-15, 12),
    (-14, 31), (-13, 35), (-12, 40), (-11, 43), (-10, 50), (-9, 80), (-8, 139), (-7, 151), (-6, 137), (-5, 114), (-4, 97),
    (-3, 88), (-2, 81), (-1, 77), (0, 77), (1, 78), (2, 81), (3, 84), (4, 95), (5, 101), (6, 103), (7, 104), (8, 103),
    (9, 95), (10, 80), (11, 65), (12, 46), (13, 31), (14, 15), (15, -2), (16, -12), (17, -14), (18, -7), (19, 10), (20, 37),
    (21, 73), (22, 110), (23, 128), (24, 130), (25, 99), (26, 73), (27, 33), (28, 17), (29, 6), (30, -11), (31, -13),
    (32, -5), (33, 17), (34, 36), (35, 39), (36, 29), (37, 8), (38, -10), (39, -15), (40, -4), (41, 8), (42, 23), (43, 15),
    (44, 6), (45, 8), (46, 16), (47, 16), (48, 6), (49, 4), (50, 4), (51, 0), (52, 0), (53, 3), (54, 15), (55, 23), (56, 18),
    (57, 8), (58, 3), (59, 1), (60, 2), (61, 2), (62, 10), (63, 20), (64, 16), (65, 8), (66, 12), (67, 21), (68, 34),
    (69, 27), (70, 12), (71, 8), (72, 8), (73, 6), (74, 7), (75, 8), (76, 11), (90, 0),
)
SATURN_WINDS = (
    (-90, 0), (-66, -12), (-64, -11), (-62, -8), (-60, 13), (-58, 28), (-56, 77), (-54, 99), (-52, 87), (-50, 31), (-48, 21),
    (-46, 42), (-44, 115), (-42, 127), (-40, 47), (-38, 3), (-36, -4), (-34, 3), (-32, 41), (-30, 68), (-28, 79), (-26, 74),
    (-24, 82), (-22, 105), (-20, 127), (-18, 159), (-16, 217), (-14, 240), (-12, 298), (-10, 347), (-8, 373), (-2, 436),
    (0, 432), (2, 449), (4, 465), (6, 458), (8, 425), (10, 392), (12, 284), (14, 227), (16, 203), (18, 169), (20, 105),
    (22, 84), (24, 70), (26, 63), (28, 61), (30, 29), (32, -1), (34, -16), (36, -9), (38, 51), (40, 120), (42, 138), (44, 74),
    (46, 33), (48, 7), (50, 0), (52, 13), (54, 75), (56, 87), (58, 68), (60, 71), (62, 72), (64, 22), (66, -1), (68, -8),
    (70, -8), (72, 2), (74, 79), (76, 39), (78, 12), (90, 0),
)
TABLES = {"jupiter": JUPITER_WINDS, "saturn": SATURN_WINDS}
SYSTEM_I_HALF_WIDTH = 9.0  # degrees of latitude either side of Jupiter's equator
DEFAULT_SYSTEM = {"jupiter": "II"}


@dataclass(frozen=True)
class Rotation:
    """How fast clouds move in the ephemeris's longitude (System III for Jupiter and Saturn), by latitude."""

    body: Body
    base: float = 0.0  # degrees a day, everywhere
    table: tuple | None = None  # ((latitude, eastward m/s), ...)
    equator: tuple[float, float] | None = None  # (half width degrees, degrees a day there): Jupiter's System I
    name: str = "rigid"

    @classmethod
    def rigid(cls, body: Body | str, system: str | None = None) -> Rotation:
        b = as_body(body)
        system = system or DEFAULT_SYSTEM.get(b.key)
        return cls(b, system_drift(b, system), name=f"System {system}" if system else "the body's own rotation")

    @classmethod
    def systems(cls, body: Body | str = "jupiter") -> Rotation:
        b = as_body(body)
        if b.key != "jupiter":
            return cls.rigid(b)
        return cls(b, system_drift(b, "II"), equator=(SYSTEM_I_HALF_WIDTH, system_drift(b, "I")), name="Systems I and II")

    @classmethod
    def winds(cls, body: Body | str) -> Rotation:
        b = as_body(body)
        if b.key not in TABLES:
            return cls.rigid(b)
        return cls(b, 0.0, TABLES[b.key], name="winds by latitude")

    @classmethod
    def of(cls, body: Body | str, what) -> Rotation:
        """From what a caller gives: a Rotation, "winds" (the default, None), "rigid", "systems", or "I", "II", "III". Bodies
        without a table of winds turn rigidly.

        Why winds: two real Jupiter stacks 34 minutes apart lie on each other with them, and half a pixel apart (on a disk 480
        px across) when turned rigidly in System II or III."""
        if isinstance(what, Rotation):
            return what
        if what in (False, "rigid"):
            return cls.rigid(body)
        if what in (None, True, "winds"):
            return cls.winds(body)
        if what == "systems":
            return cls.systems(body)
        return cls.rigid(body, str(what))

    @property
    def uniform(self) -> bool:
        return self.table is None and self.equator is None

    def drift(self, lat) -> np.ndarray:
        """Degrees a day by which the longitude of a cloud at planetographic latitude `lat` grows."""
        lat = np.asarray(lat, np.float64)
        out = np.full(lat.shape, self.base)
        if self.equator is not None:
            half, rate = self.equator
            t = np.clip((half + 1.5 - np.abs(lat)) / 3.0, 0.0, 1.0)  # a soft step, 3 degrees wide
            t = t * t * (3 - 2 * t)
            out = out + t * (rate - self.base)
        if self.table is not None:
            tl, tu = np.array(self.table, np.float64).T
            u = np.interp(lat, tl, tu)
            out = out + self.wind_to_drift(u, lat)
        return out

    def wind_to_drift(self, u, lat) -> np.ndarray:
        """Eastward wind (m/s) at a latitude -> degrees a day of longitude (west longitudes grow with a westward wind)."""
        f = self.body.flattening
        e2 = 1.0 - (1.0 - f) ** 2
        la = np.radians(np.clip(np.asarray(lat, np.float64), -89.0, 89.0))
        rho_km = self.body.radius_km * np.cos(la) / np.sqrt(1.0 - e2 * np.sin(la) ** 2)  # distance from the axis
        east = np.degrees(np.asarray(u, np.float64) * 86.4 / rho_km)  # degrees a day eastward
        return east if _east_longitudes(self.body) else -east

    def moved_km(self, lat: float, seconds: float) -> float:
        """How far a cloud at `lat` moves against a rigid System III globe in that time, km eastward."""
        d = float(self.drift(lat)) * seconds / 86400.0
        f = self.body.flattening
        la = math.radians(lat)
        rho = self.body.radius_km * math.cos(la) / math.sqrt(1.0 - (1.0 - (1.0 - f) ** 2) * math.sin(la) ** 2)
        return math.radians(d if _east_longitudes(self.body) else -d) * rho


def _east_longitudes(body: Body) -> bool:
    return (not body.prograde) or body.key in ("sun", "moon")

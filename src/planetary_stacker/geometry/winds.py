"""How fast the clouds turn at each latitude (task E8). Only matters over more than about half an hour.

A planet of gas has no single day: each latitude has its own. `Rotation` says how fast a cloud at a latitude moves in
longitude against the planet's System III (the radio rotation that the ephemeris uses), in degrees a day. Three kinds:

* `Rotation.rigid(body, system)`: one speed everywhere. Jupiter's System II is the default: most of what is seen
  (belts, ovals, the Great Red Spot) nearly stands still in it. System I is for the equatorial zone.
* `Rotation.systems("jupiter")`: System I within about 9 degrees of the equator, System II elsewhere, with a soft change
  between. The classic visual observer's rule.
* `Rotation.winds(body)`: the zonal wind at each latitude from the table below.

The wind tables are coarse: jet peaks and the places between them, typed in from the published profiles, rounded to
5 m/s. Jupiter: Porco et al. 2003, "Cassini imaging of Jupiter's atmosphere, satellites, and rings", Science 299, 1541
(figure 1), which agrees with the Hubble OPAL profiles (Tollefson et al. 2017, Icarus 296, 163) to about 10 m/s outside
the 24 degrees north jet, whose speed changes over the years (135 to 180 m/s). Saturn: Garcia-Melendo et al. 2011,
"Saturn's zonal wind profile in 2004-2009 from Cassini ISS images", Icarus 215, 62. Speeds are eastward, in m/s, against
System III; latitudes planetographic. An error of 20 m/s moves a cloud by 0.05 percent of Jupiter's radius in half an hour:
a tenth of a pixel on a disk 400 px across. THE NUMBERS WERE TYPED FROM MEMORY OF THE FIGURES AND MUST BE CHECKED AGAINST
THE PAPERS BEFORE THE OPTION IS OFFERED TO USERS (see the report); that is why winds are off unless asked for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from planetary_imager.bodies.catalog import Body

from .planet import as_body, system_drift

# (planetographic latitude, eastward wind m/s against System III), south to north
JUPITER_WINDS = (
    (-90, 0), (-55, 0), (-50, 25), (-46, 0), (-43, 40), (-39.5, -5), (-36, 35), (-32, -20), (-29.5, 0), (-26.5, 45),
    (-23, 0), (-20, -40), (-17, -55), (-13, 0), (-10, 70), (-6.5, 140), (-3, 100), (0, 85), (3, 95), (7, 105), (10, 60),
    (14, 0), (17.5, -25), (21, 50), (23.8, 150), (26.5, 20), (28, 0), (32, -30), (36, 35), (40, -15), (43, 30), (45, 20),
    (50, 0), (90, 0),
)
SATURN_WINDS = (
    (-90, 0), (-75, 0), (-70, 80), (-65, 0), (-60, 90), (-55, 0), (-48, 100), (-42, 140), (-36, 0), (-30, 100), (-20, 280),
    (-10, 400), (0, 420), (10, 400), (20, 280), (30, 100), (36, 0), (42, 140), (48, 100), (55, 0), (60, 90), (65, 0),
    (70, 80), (75, 0), (90, 0),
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
        """From what a caller gives: None (the default: rigid), a Rotation, "winds", "systems", or "I", "II", "III"."""
        if isinstance(what, Rotation):
            return what
        if what in (None, False, "rigid"):
            return cls.rigid(body)
        if what in (True, "winds"):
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

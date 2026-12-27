"""A planet on a picture at one moment: which pixel shows which place of the globe, and back.

`PlanetView` joins three things: the body, the time, and the outline of the disk on the picture (model.Outline: centre,
equatorial radius in px, where the planet's north pole points, mirrored or not). The planet's own geometry (tilt, central
meridian, where the Sun stands, flattening) comes from the imager's ephemeris, which gives what is seen at that time (light
time is in it).

Conventions:

* Pictures: x to the right, y down, pixel centres at whole numbers. Angles on the picture: degrees clockwise from up.
* The disk's own axes: `q` to the planet's right-hand side, `p` along the projected north pole, `t` toward the observer,
  all in equatorial radii. On a picture that is not mirrored, `q` is a quarter turn counter-clockwise from `p` (sky east
  is left when north is up); on a mirrored picture it is clockwise.
* Latitudes are planetographic (the angle of the surface's normal), as maps and WinJUPOS use them. Longitudes are the
  ephemeris's: they grow with time at the central meridian (west longitudes for Jupiter, Saturn and Mars), System III for
  Jupiter unless another system is asked for.
* `Outline.ratio` is not used here: the flattening and the tilt of the day say how flat the disk looks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np
from planetary_imager.bodies.catalog import BODIES, JUPITER_SYSTEM_I, JUPITER_SYSTEM_II, Body
from planetary_imager.bodies.ephemeris import BodyView, view as body_view

from ..model import Outline

LIMB_INSIDE = 0.9995  # points off the disk are pulled to this part of the limb's radius when `clamp` is asked for


def as_body(body: Body | str) -> Body:
    return body if isinstance(body, Body) else BODIES[str(body).lower()]


def as_datetime(time: float) -> datetime:
    return datetime.fromtimestamp(float(time), timezone.utc)


def body_view_at(body: Body | str, time: float) -> BodyView:
    """The imager's view of the body at `time` (UTC seconds)."""
    return body_view(as_body(body).key, as_datetime(time))


def system_offset(bv: BodyView, system: str | None) -> float:
    """What to add to a System III longitude to get the longitude in `system` ("I", "II", "III"; Jupiter only)."""
    if bv.body.key != "jupiter" or system in (None, "III"):
        return 0.0
    return float(bv.extras[{"I": "cm1", "II": "cm2"}[system]] - bv.extras["cm3"])


def system_drift(body: Body | str, system: str | None) -> float:
    """How fast a place that stands still in `system` moves in System III longitude, degrees a day."""
    if as_body(body).key != "jupiter" or system in (None, "III"):
        return 0.0
    rate = {"I": JUPITER_SYSTEM_I, "II": JUPITER_SYSTEM_II}[system][1]
    return BODIES["jupiter"].w_rate() - rate


def apparent_ratio(bv: BodyView) -> float:
    """Polar over equatorial diameter of the disk as it is seen (1 for a round one)."""
    return bv.polar_diameter_arcsec / bv.diameter_arcsec


def pole_deg_for(bv: BodyView, north_deg: float, mirrored: bool) -> float:
    """Where the planet's north pole points on a picture with celestial north at `north_deg`."""
    return (north_deg + (bv.pole_pa if mirrored else -bv.pole_pa)) % 360.0


def north_deg_for(bv: BodyView, pole_deg: float, mirrored: bool) -> float:
    """The inverse of pole_deg_for: where celestial north is, from the planet's pole on the picture."""
    return (pole_deg - (bv.pole_pa if mirrored else -bv.pole_pa)) % 360.0


def outline_for(body: Body | str, time: float, scale: float, north_deg: float = 0.0, mirrored: bool = False,
                centre: tuple[float, float] = (0.0, 0.0)) -> Outline:
    """The outline the ephemeris expects: `scale` in arcseconds per pixel, celestial north at `north_deg` (clockwise
    from up), the disk's centre at `centre`."""
    bv = body_view_at(body, time)
    return Outline(float(centre[0]), float(centre[1]), bv.radius_arcsec / scale, apparent_ratio(bv),
                   pole_deg_for(bv, north_deg, mirrored), bool(mirrored))


@dataclass(frozen=True)
class PlanetView:
    """A body at a time with its outline on a picture. Everything is vectorised: xs, ys, lon, lat are arrays of any
    (equal) shape, or numbers."""

    body: Body
    time: float  # UTC seconds
    outline: Outline
    bv: BodyView
    system: str | None = None  # Jupiter: "I", "II" or "III" (None: III) for the longitudes given and taken

    @classmethod
    def for_time(cls, body: Body | str, time: float, outline: Outline | None = None, system: str | None = None) -> PlanetView:
        """The view at `time`. Without an outline: radius 1 at (0, 0), north pole up, not mirrored."""
        b = as_body(body)
        bv = body_view_at(b, time)
        if outline is None:
            outline = Outline(0.0, 0.0, 1.0, apparent_ratio(bv), 0.0, False)
        return cls(b, float(time), outline, bv, system)

    def with_outline(self, outline: Outline) -> PlanetView:
        return replace(self, outline=outline)

    def at(self, time: float, outline: Outline | None = None) -> PlanetView:
        """The same body and outline at another time (the radius follows the distance)."""
        other = PlanetView.for_time(self.body, time, outline or self.outline, self.system)
        if outline is None:
            k = other.bv.radius_arcsec / self.bv.radius_arcsec
            other = replace(other, outline=replace(self.outline, radius=self.outline.radius * k))
        return other

    # ------------------------------------------------------------------ what the ephemeris says
    @property
    def tilt(self) -> float:
        """Planetographic latitude of the disk's centre, degrees (positive: the north pole leans toward us)."""
        return self.bv.sub_obs_lat

    @property
    def central_meridian(self) -> float:
        """Longitude of the disk's centre in this view's system."""
        return (self.bv.sub_obs_lon + system_offset(self.bv, self.system)) % 360.0

    def central_meridians(self) -> dict[str, float]:
        """Jupiter: {"I": ..., "II": ..., "III": ...}; the others: {"III": ...}."""
        e = self.bv.extras
        if self.body.key == "jupiter":
            return {"I": e["cm1"], "II": e["cm2"], "III": e["cm3"]}
        return {"III": self.bv.sub_obs_lon}

    @property
    def ratio(self) -> float:
        return apparent_ratio(self.bv)

    @property
    def phase_angle(self) -> float:
        return self.bv.phase_angle

    @property
    def scale(self) -> float:
        """Arcseconds per pixel that this outline means."""
        return self.bv.radius_arcsec / self.outline.radius

    @property
    def north_deg(self) -> float:
        """Where celestial north is on the picture."""
        return north_deg_for(self.bv, self.outline.pole_deg, self.outline.mirrored)

    @property
    def sun_deg(self) -> float:
        """Direction on the picture (clockwise from up) from the disk's centre toward the Sun's side."""
        s = self._to_disk @ self.bv.sun_body
        px = self._axes @ np.array([s[0], s[1]])
        return math.degrees(math.atan2(px[0], -px[1])) % 360.0

    # ------------------------------------------------------------------ matrices
    @property
    def _to_disk(self) -> np.ndarray:
        """3x3: body-fixed vector -> (q, p, toward the observer)."""
        pa = math.radians(self.bv.pole_pa)
        c, s = math.cos(pa), math.sin(pa)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self.bv.to_sky

    @property
    def _axes(self) -> np.ndarray:
        """2x2: columns are the picture directions (x, y) of q and p, unit length."""
        th = math.radians(self.outline.pole_deg)
        p = np.array([math.sin(th), -math.cos(th)])
        q = np.array([-p[1], p[0]]) if self.outline.mirrored else np.array([p[1], -p[0]])
        return np.column_stack([q, p])

    @property
    def _k2(self) -> float:
        return 1.0 / (1.0 - self.body.flattening) ** 2

    def _disk_coords(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        o, a = self.outline, self._axes
        dx = (np.asarray(xs, np.float64) - o.cx) / o.radius
        dy = (np.asarray(ys, np.float64) - o.cy) / o.radius
        return a[0, 0] * dx + a[1, 0] * dy, a[0, 1] * dx + a[1, 1] * dy

    # ------------------------------------------------------------------ picture -> globe
    def body_points(self, xs, ys, clamp: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, on, rho): the place of the globe seen at each pixel, as body-fixed vectors (..., 3) in equatorial
        radii; `on`: the pixel is on the disk; `rho`: its distance from the centre as a part of the limb's (1 on the
        limb, also outside). Off the disk the points are NaN, or with `clamp` those of the nearest place just inside
        the limb along the line from the centre."""
        q, p = self._disk_coords(xs, ys)
        bt = self._to_disk.T  # disk -> body
        k2 = self._k2
        v = bt[:, 2]
        px0 = bt[0, 0] * q + bt[0, 1] * p
        py0 = bt[1, 0] * q + bt[1, 1] * p
        pz0 = bt[2, 0] * q + bt[2, 1] * p
        a = v[0] * v[0] + v[1] * v[1] + k2 * v[2] * v[2]
        b = px0 * v[0] + py0 * v[1] + k2 * pz0 * v[2]
        pp = px0 * px0 + py0 * py0 + k2 * pz0 * pz0
        # disc = b^2 - a (pp - 1); the limb is where it is 0: rho^2 (a pp - b^2) = a
        rho = np.sqrt(np.maximum(a * pp - b * b, 0.0) / a)
        on = rho <= 1.0
        if clamp:
            s = np.where(rho > LIMB_INSIDE, LIMB_INSIDE / np.maximum(rho, 1e-12), 1.0)
            px0, py0, pz0, b, pp = px0 * s, py0 * s, pz0 * s, b * s, pp * s * s
        disc = b * b - a * (pp - 1.0)
        with np.errstate(invalid="ignore"):
            t = (-b + np.sqrt(disc)) / a
        pts = np.stack([px0 + t * v[0], py0 + t * v[1], pz0 + t * v[2]], axis=-1)
        return pts, on, rho

    def _normals(self, pts: np.ndarray) -> np.ndarray:
        n = pts * np.array([1.0, 1.0, self._k2])
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def lonlat_of_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self._normals(pts)
        lat = np.degrees(np.arcsin(np.clip(n[..., 2], -1.0, 1.0)))
        lon_e = np.degrees(np.arctan2(pts[..., 1], pts[..., 0]))
        lon = (lon_e if self._east else -lon_e) + system_offset(self.bv, self.system)
        return lon % 360.0, lat

    @property
    def _east(self) -> bool:
        """The ephemeris counts this body's longitudes eastward in the body's frame."""
        return (not self.body.prograde) or self.body.key in ("sun", "moon")

    def lonlat(self, xs, ys, clamp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Planetographic longitude and latitude (degrees) seen at each pixel; NaN off the disk."""
        pts, _, _ = self.body_points(xs, ys, clamp)
        return self.lonlat_of_points(pts)

    def cosines_of_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self._normals(pts)
        v = self._to_disk.T[:, 2]
        return n @ v, n @ self.bv.sun_body

    def cosines(self, xs, ys, clamp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(mu, mu0): cosine of the angle between the surface's normal and the line of sight (1 at the disk's centre,
        0 on the limb), and between the normal and the Sun (0 on the terminator, below 0 in the night). NaN off the disk."""
        pts, _, _ = self.body_points(xs, ys, clamp)
        return self.cosines_of_points(pts)

    # ------------------------------------------------------------------ globe -> picture
    def points_of_lonlat(self, lon, lat) -> np.ndarray:
        """Body-fixed vectors (..., 3) of places given by planetographic longitude and latitude."""
        q = 1.0 - self.body.flattening
        la = np.radians(np.asarray(lat, np.float64))
        lc = np.arctan(q * q * np.tan(np.clip(la, -math.pi / 2 + 1e-12, math.pi / 2 - 1e-12)))  # planetocentric
        lo = np.radians(np.asarray(lon, np.float64) - system_offset(self.bv, self.system))
        lo = lo if self._east else -lo
        r = 1.0 / np.sqrt(np.cos(lc) ** 2 + (np.sin(lc) / q) ** 2)
        return np.stack([r * np.cos(lc) * np.cos(lo), r * np.cos(lc) * np.sin(lo), r * np.sin(lc) + 0.0 * lo], axis=-1)

    def pixels_of_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(xs, ys, mu) of body-fixed points: where they are on the picture, and the cosine of the viewing angle there
        (0 or less: on the far side, hidden)."""
        d = pts @ self._to_disk.T
        a, o = self._axes, self.outline
        xs = o.cx + o.radius * (a[0, 0] * d[..., 0] + a[0, 1] * d[..., 1])
        ys = o.cy + o.radius * (a[1, 0] * d[..., 0] + a[1, 1] * d[..., 1])
        mu, _ = self.cosines_of_points(pts)
        return xs, ys, mu

    def pixel(self, lon, lat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(xs, ys, mu): where the place (lon, lat) is on the picture; mu <= 0: it is on the far side."""
        return self.pixels_of_points(self.points_of_lonlat(lon, lat))

    def sky_to_pixel(self, east, north) -> tuple[np.ndarray, np.ndarray]:
        """Picture position of a point given on the sky, east and north of the disk's centre in equatorial radii
        (as the imager's moons are)."""
        pa = math.radians(self.bv.pole_pa)
        e, n = np.asarray(east, np.float64), np.asarray(north, np.float64)
        q, p = math.cos(pa) * e - math.sin(pa) * n, math.sin(pa) * e + math.cos(pa) * n
        a, o = self._axes, self.outline
        return o.cx + o.radius * (a[0, 0] * q + a[0, 1] * p), o.cy + o.radius * (a[1, 0] * q + a[1, 1] * p)

    def pixel_to_sky(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """(east, north) of the disk's centre, in equatorial radii, of picture positions."""
        q, p = self._disk_coords(xs, ys)
        pa = math.radians(self.bv.pole_pa)
        return math.cos(pa) * q + math.sin(pa) * p, -math.sin(pa) * q + math.cos(pa) * p

    # ------------------------------------------------------------------ lines on the picture
    def _curve(self, against: np.ndarray, n: int) -> np.ndarray:
        """Points of the globe whose normal is at right angles to `against` (body frame): (n, 3)."""
        k2 = self._k2
        u1 = np.cross(against, [0.0, 0.0, 1.0])
        if np.linalg.norm(u1) < 1e-9:
            u1 = np.array([1.0, 0.0, 0.0])
        u1 = u1 / np.linalg.norm(u1)
        u2 = np.cross(against, u1)
        u2 = u2 / np.linalg.norm(u2)
        a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)[:, None]
        nrm = np.cos(a) * u1 + np.sin(a) * u2
        x = nrm / np.array([1.0, 1.0, k2])
        return x / np.sqrt(np.sum(nrm * x, axis=1, keepdims=True))

    def limb(self, n: int = 360) -> tuple[np.ndarray, np.ndarray]:
        """The outline of the globe on the picture: (xs, ys) of n points."""
        xs, ys, _ = self.pixels_of_points(self._curve(self._to_disk.T[:, 2], n))
        return xs, ys

    def terminator(self, n: int = 360) -> tuple[np.ndarray, np.ndarray]:
        """The line between day and night on the side we see: (xs, ys), in order along the line."""
        pts = self._curve(self.bv.sun_body, n)
        xs, ys, mu = self.pixels_of_points(pts)
        seen = mu > 0
        if seen.all() or not seen.any():
            return xs[seen], ys[seen]
        start = int(np.flatnonzero(seen & ~np.roll(seen, 1))[0])  # the first seen point after a hidden one
        order = (np.arange(n) + start) % n
        return xs[order][seen[order]], ys[order][seen[order]]

    def lit(self, xs, ys) -> np.ndarray:
        """True where the pixel shows a place in sunlight."""
        mu, mu0 = self.cosines(xs, ys)
        with np.errstate(invalid="ignore"):
            return (mu > 0) & (mu0 > 0)

    def grid(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(xs, ys) of every pixel of a picture of this shape (h, w)."""
        h, w = shape[:2]
        return np.broadcast_to(np.arange(w, dtype=np.float64), (h, w)), np.broadcast_to(np.arange(h, dtype=np.float64)[:, None],
                                                                                        (h, w))

    def px_to_sky(self) -> np.ndarray:
        """The imager's 2x2 matrix for its renderer: picture px -> sky (east, north) in arcseconds."""
        e0, n0 = self.pixel_to_sky(self.outline.cx, self.outline.cy)
        ex, nx = self.pixel_to_sky(self.outline.cx + 1.0, self.outline.cy)
        ey, ny = self.pixel_to_sky(self.outline.cx, self.outline.cy + 1.0)
        return np.array([[ex - e0, ey - e0], [nx - n0, ny - n0]]) * self.bv.radius_arcsec

"""Where a spot of the planet is in each single frame (tasks E4 and E9): for turning inside the stack.

The stacking core holds the planet's centre still and warps each frame onto the reference. Over a long recording the planet
turns under that: a cloud at the disk's middle moves on while the limb stays. `FrameGeometry.displacement` says, for points of
the reference picture, where the same spot of the planet is in a frame taken at another time. The core adds this to its warp,
so every frame is drawn as the planet looked at the stack's own time.

On an alt-az mount the sky also turns about the planet (field rotation); a meridian flip of an equatorial mount turns it by
half a turn at once. Both are a turn of the whole picture about the disk's centre and are part of the displacement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from planetary_imager.control.field import parallactic_angle
from planetary_imager.lunar.ephemeris import gmst_hours, julian_day

from ..model import Meta, Stack
from .derotate import source_positions
from .planet import LIMB_INSIDE, PlanetView, as_datetime
from .winds import Rotation


@dataclass(frozen=True)
class FieldRotation:
    """Where celestial north is on the frames as time goes: degrees clockwise from up."""

    t0: float
    north0: float
    t1: float | None = None  # with north1: north turns evenly from t0 to t1 (as the imager writes it for a recording)
    north1: float | None = None
    site: tuple[float, float] | None = None  # (latitude, longitude east) degrees: alt-az, worked out from the sky
    radec: tuple[float, float] | None = None  # of the object, degrees
    mirrored: bool = False
    flips: tuple[float, ...] = ()  # times of meridian flips: half a turn at each

    @classmethod
    def from_meta(cls, meta: Meta, first: float | None, last: float | None) -> FieldRotation | None:
        """From what the imager wrote for a recording: north at its first and at its last frame. None: not written."""
        a, b = meta.get_value("north_deg"), meta.get_value("north_end_deg")
        if a is None or first is None:
            return None
        if b is None or last is None or last <= first:
            return cls(first, float(a), mirrored=bool(meta.get_value("mirrored", False)))
        return cls(first, float(a), last, float(b), mirrored=bool(meta.get_value("mirrored", False)))

    @classmethod
    def altaz(cls, latitude: float, longitude: float, ra: float, dec: float, t0: float, north0: float,
              mirrored: bool = False) -> FieldRotation:
        """An alt-az mount at a site (degrees, longitude east), looking at ra, dec (degrees, of date): the field turns as
        the parallactic angle does. north0: where north was at t0."""
        return cls(t0, north0, site=(latitude, longitude), radec=(ra, dec), mirrored=mirrored)

    def _parallactic(self, time: float) -> float:
        lat, lon = self.site
        ha = (gmst_hours(julian_day(as_datetime(time))) + (lon - self.radec[0]) / 15.0 + 12.0) % 24.0 - 12.0
        return parallactic_angle(ha, self.radec[1], lat)

    def north_deg(self, time: float) -> float:
        n = self.north0
        if self.site is not None and self.radec is not None:
            d = (self._parallactic(time) - self._parallactic(self.t0) + 180.0) % 360.0 - 180.0
            n += -d if self.mirrored else d
        elif self.t1 is not None and self.north1 is not None:
            d = (self.north1 - self.north0 + 180.0) % 360.0 - 180.0
            n += d * (time - self.t0) / (self.t1 - self.t0)
        for f in self.flips:
            if (f - self.t0) * (f - time) < 0:  # a flip between t0 and this time
                n += 180.0
        return n % 360.0

    def turned(self, time: float, since: float) -> float:
        """Degrees (clockwise on the picture) by which the sky has turned between `since` and `time`."""
        return (self.north_deg(time) - self.north_deg(since) + 180.0) % 360.0 - 180.0

    @property
    def turns(self) -> bool:
        return self.site is not None or self.t1 is not None or bool(self.flips)


class FrameGeometry:
    """view: the planet on the reference picture (its outline in the recording's px) at the stack's time; stack_time: the
    moment the finished stack shows (UTC seconds); field_rotation: a FieldRotation or None (the sky does not turn on the
    frames); winds: see winds.Rotation.of (None: the measured winds)."""

    def __init__(self, view: PlanetView, stack_time: float, field_rotation: FieldRotation | None = None, winds=None) -> None:
        self.view = view if abs(view.time - stack_time) < 1e-3 else view.at(stack_time)
        self.stack_time = float(stack_time)
        self.field_rotation = field_rotation
        self.rotation = Rotation.of(view.body, winds)
        self._blur = 1.5
        self._kept: tuple | None = None

    def view_at(self, time: float) -> PlanetView:
        """The planet as a frame taken at `time` shows it, its centre held where the reference has it."""
        v = self.view.at(time)
        if self.field_rotation is not None:
            d = self.field_rotation.turned(time, self.stack_time)
            v = v.with_outline(replace(v.outline, pole_deg=(v.outline.pole_deg + d) % 360.0))
        return v

    def displacement(self, time: float, xs, ys) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(dx, dy, weight) for the points (xs, ys) of the reference picture: the spot of the planet shown there at the
        stack's time is at (xs + dx, ys + dy) in a frame taken at `time`. weight 0..1: how well that frame sees the spot
        (0 when it is behind the limb then; such a frame must not count there). Off the disk the sky's own turn is given,
        with weight 1."""
        then = self.view_at(time)
        xs, ys, pts, rho, mu_to, lat, east, north = self._reference(xs, ys)
        # the clouds' place on the globe at the frame's time (as derotate.source_positions does it)
        days = (time - self.stack_time) / 86400.0
        ang = self.rotation.base * days if self.rotation.uniform else self.rotation.drift(lat) * days
        ang = np.radians(ang if self.view._east else -ang)
        c, sn = np.cos(ang), np.sin(ang)
        moved = np.stack([c * pts[..., 0] - sn * pts[..., 1], sn * pts[..., 0] + c * pts[..., 1], pts[..., 2]], axis=-1)
        sx, sy, mu_from = then.pixels_of_points(moved)
        k = self.view.bv.radius_arcsec / then.bv.radius_arcsec
        kx, ky = then.sky_to_pixel(east * k, north * k)
        on = rho <= LIMB_INSIDE
        # as good as the reference where the frame sees the spot no more slanted than the reference does; less where it is
        # nearer to the frame's limb; nothing within a few blurs of that limb or behind it
        edge = math.sqrt(min(0.5, 2.0 * (2.0 * self._blur + 1.0) / max(self.view.outline.radius, 4.0)))
        t = np.clip((mu_from - 0.6 * edge) / (0.9 * edge), 0.0, 1.0)
        worse = mu_from < mu_to - 1e-9
        weight = np.where(on, np.clip(mu_from / np.maximum(mu_to, 0.02), 0.0, 1.0) * np.where(worse, t * t * (3 - 2 * t), 1.0),
                          1.0)
        return np.where(on, sx, kx) - xs, np.where(on, sy, ky) - ys, weight.astype(np.float32)

    def _reference(self, xs, ys) -> tuple:
        """What does not change from frame to frame, for the points given: kept while the same arrays are asked for again."""
        if self._kept is not None and self._kept[0] is xs and self._kept[1] is ys:
            return self._kept[2]
        x, y = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
        pts, _, rho = self.view.body_points(x, y, clamp=True)
        mu_to, _ = self.view.cosines_of_points(pts)
        lat = None if self.rotation.uniform else self.view.lonlat_of_points(pts)[1]
        east, north = self.view.pixel_to_sky(x, y)
        made = (x, y, pts, rho, mu_to, lat, east, north)
        self._kept = (xs, ys, made)
        return made

    def light(self, time: float, xs, ys, k: float = 0.9) -> np.ndarray:
        """What to multiply a warped frame by so that the light on the globe is that of the stack's time and not the
        frame's moved along with the clouds (limb darkening by Minnaert's law with exponent k; 1 off the disk and where the
        frame does not see the spot). Around the stack's middle time the error cancels between earlier and later frames, so
        this only matters when the stack's time is not the middle of the frames used."""
        xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
        then = self.view_at(time)
        pts, _, rho = self.view.body_points(xs, ys, clamp=True)
        mu_to, mu0_to = self.view.cosines_of_points(pts)
        sx, sy, mu_from, _, _ = source_positions(then, self.view, xs, ys, self.rotation)
        mu0_from = then.cosines(sx, sy, clamp=True)[1]

        def law(mu, mu0):
            return np.power(np.clip(mu0, 0.05, None), k) * np.power(np.clip(mu, 0.05, None), k - 1.0)

        ratio = np.clip(law(mu_to, mu0_to) / law(mu_from, mu0_from), 0.5, 2.0)
        return np.where((rho <= 1.0) & (mu_from > 0.05), ratio, 1.0).astype(np.float32)

    def velocity(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """(vx, vy) in px per second at the stack's time: for short recordings displacement is this times the time."""
        dx, dy, _ = self.displacement(self.stack_time + 30.0, xs, ys)
        ex, ey, _ = self.displacement(self.stack_time - 30.0, xs, ys)
        return (dx - ex) / 60.0, (dy - ey) / 60.0

    def largest_move(self, first: float, last: float) -> float:
        """px: how far the middle of the disk moves between two times. Below about half a pixel turning the frames gains
        nothing."""
        o = self.view.outline
        a = self.displacement(first, o.cx, o.cy)
        b = self.displacement(last, o.cx, o.cy)
        return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def geometry_for(first_stack: Stack, recording) -> tuple[FrameGeometry | None, list[str]]:
    """Everything needed to turn each frame of a recording to the stack's middle time: (geometry, notes for the user).

    first_stack: a stack of the recording made without turning, with its outline found (fit.find_outline) and at the
    recording's own size. None with the reason when the frames cannot be turned: the object is not a planet, its outline or
    time is missing, or nobody knows which way it turns on the picture (north and mirroring)."""
    notes: list[str] = []
    body = first_stack.meta.get_value("object") or recording.meta.get_value("object")
    if body in (None, "sun", "moon") or first_stack.surface:
        return None, notes
    if first_stack.outline is None or first_stack.time is None:
        return None, ["The frames were not turned: the planet's outline or the recording's time is not known."]
    found = first_stack.info.get("outline") or {}
    if found and not found.get("turn_known"):
        return None, ["The frames were not turned: which way the planet turns on the picture is not known (where north is, and "
                      "whether the picture is mirrored). The imager writes both; for other recordings, two stacks of the night tell it."]
    times = getattr(recording, "times", None)
    first = float(times[0]) if times is not None and len(times) else first_stack.first
    last = float(times[-1]) if times is not None and len(times) else first_stack.last
    field = FieldRotation.from_meta(recording.meta, first, last)
    if recording.meta.get_value("mount") == "altaz" and (field is None or not field.turns):
        notes.append("The mount is alt-az but how far the field turned was not written: the frames are turned for the planet's "
                     "rotation only.")
    view = PlanetView.for_time(body, first_stack.time, first_stack.outline)
    geo = FrameGeometry(view, first_stack.time, field if field is not None and field.turns else None)
    blur = found.get("blur")
    if blur:
        geo._blur = float(blur)
    if first is not None and last is not None:
        move = geo.largest_move(first, last)
        notes.append(f"The planet turned by {move:.1f} px at the middle of the disk during the recording"
                     + (": each frame is turned to the middle time." if move >= 0.5
                        else ": too little for turning the frames to matter."))
    return geo, notes

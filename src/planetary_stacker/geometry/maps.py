"""Maps of a whole planet from pictures taken over hours, and a globe drawn from a map (task M10).

A map here is cylindrical: longitude 0 to 360 from left to right, planetographic latitude +90 to -90 from top to bottom, the
same layout as the imager's drawn maps. Longitudes are those of the ephemeris (west longitudes for Jupiter, Saturn and Mars)
in the system the map names; for Jupiter that is System II unless asked otherwise. Clouds drift, so a map belongs to a
moment (`epoch`): a picture taken at another time is laid in where its clouds were at the epoch (winds.Rotation).

Each picture is flattened first (the light on the globe divided out, limb.py), resampled once from the picture straight to the
map, and counts by how well it saw each place: not near its limb, not in the night. `globe` goes the other way: the map drawn
as the planet looked at any time, with the light of that time put on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..jobs import Job
from ..model import Stack
from .derotate import INTERPOLATION, _black, _body_of, _channels, _join, measure_detail, seen_weight, view_of
from .limb import FLOOR, LimbModel, fit_limb_model
from .planet import PlanetView, as_body, system_offset
from .winds import DEFAULT_SYSTEM, Rotation


@dataclass
class PlanetMap:
    image: np.ndarray  # (h, w) or (h, w, 3) float32: the flat surface (no limb darkening), about the stacks' brightness
    weight: np.ndarray  # (h, w): how well each place was seen, summed over the pictures; 0: never
    body: str
    epoch: float  # UTC seconds: the moment the map shows
    system: str | None  # the longitude system ("I", "II", "III" for Jupiter; None: the body's own)
    rotation: str = "rigid"  # how clouds were taken to drift (winds.Rotation.name)
    limb: dict = field(default_factory=dict)  # k and blur to draw a globe with (LimbModel.to_json)

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[:2]

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """(lon (w,), lat (h,)): the longitude of each column and the latitude of each row, degrees."""
        h, w = self.shape
        return (np.arange(w) + 0.5) * 360.0 / w, 90.0 - (np.arange(h) + 0.5) * 180.0 / h

    def coverage(self) -> float:
        """The part of the globe's surface that was seen, 0..1."""
        _, lat = self.lonlat()
        area = np.cos(np.radians(lat))[:, None] * np.ones(self.shape)
        return float((area * (self.weight > 0)).sum() / area.sum())


def _epoch_shift(view: PlanetView, rot: Rotation, lat: np.ndarray, epoch: float) -> np.ndarray:
    """Degrees to add to a longitude (System III) of the epoch to get where those clouds are at the view's time."""
    return rot.drift(lat) * (view.time - epoch) / 86400.0


def _map_positions(view: PlanetView, shape: tuple[int, int], system: str | None, rot: Rotation, epoch: float):
    """For every map pixel: (xs, ys, mu, mu0) on the picture of `view`."""
    h, w = shape
    lon = ((np.arange(w) + 0.5) * 360.0 / w)[None, :]
    lat = (90.0 - (np.arange(h) + 0.5) * 180.0 / h)[:, None]
    # map longitudes are in `system` at the epoch; the view wants its own system at its own time
    epoch_view = PlanetView.for_time(view.body, epoch)
    lon3 = lon - system_offset(epoch_view.bv, system)
    lon_then = lon3 + _epoch_shift(view, rot, lat, epoch) + system_offset(view.bv, view.system)
    pts = view.points_of_lonlat(lon_then + 0.0 * lat, lat + 0.0 * lon)
    xs, ys, mu = view.pixels_of_points(pts)
    _, mu0 = view.cosines_of_points(pts)
    return xs, ys, mu, mu0


def to_map(stack_or_image, view: PlanetView, width: int = 1440, limb: LimbModel | bool | None = True, black: float | list = 0.0,
           system: str | None = "default", rotation=None, epoch: float | None = None,
           interpolation: int = INTERPOLATION) -> PlanetMap:
    """One picture laid out as a map (width x width/2). The weight says how well each place was seen (0: not at all).
    limb: True fits the light on the globe and divides it out; a LimbModel is used as given; None leaves the picture as it
    is."""
    image = stack_or_image.image if isinstance(stack_or_image, Stack) else np.asarray(stack_or_image)
    if isinstance(stack_or_image, Stack):
        black = stack_or_image.black
    image = image.astype(np.float32, copy=False)
    body = view.body
    system = DEFAULT_SYSTEM.get(body.key) if system == "default" else system
    rot = Rotation.of(body, rotation if rotation is not None else system)
    epoch = view.time if epoch is None else epoch
    shape = (width // 2, width)
    xs, ys, mu, mu0 = _map_positions(view, shape, system, rot, epoch)
    if limb is True:
        limb = fit_limb_model(image, view, black)
    chs = _channels(image)
    blk = _black(black, len(chs))
    mx, my = xs.astype(np.float32), ys.astype(np.float32)
    out = []
    for c, ch in enumerate(chs):
        if limb:  # (a plain division: places too near the limb for it get no weight below)
            shade = limb.shade(view, ch.shape, c)
            flat = (ch - blk[c]) / np.maximum(shade, FLOOR * float(shade.max()))
        else:
            flat = ch - blk[c]
        out.append(cv2.remap(flat, mx, my, interpolation, borderMode=cv2.BORDER_REPLICATE))
    blur = limb.blur if limb else 1.0
    weight = seen_weight(mu, view.outline.radius, blur) * np.clip(mu0 * 8.0, 0.0, 1.0)  # (nothing from the night side)
    inside = (xs >= 0) & (ys >= 0) & (xs <= image.shape[1] - 1) & (ys <= image.shape[0] - 1)
    return PlanetMap(_join(out), (weight * inside).astype(np.float32), body.key, float(epoch), system, rot.name, limb.to_json()
                     if limb else {})


def make_map(stacks: list[Stack], body=None, width: int = 1440, epoch: float | None = None, system: str | None = "default",
             rotation=None, weights: list[float] | None = None, job: Job | None = None) -> PlanetMap:
    """A map from several stacks (each with its time and outline): the mean of what they show of each place, weighted by
    how well each saw it and by the stack's quality. epoch: None is the middle of the stacks' times."""
    job = job or Job()
    key = _body_of(stacks, body)
    times = [s.time for s in stacks]
    epoch = 0.5 * (min(times) + max(times)) if epoch is None else epoch
    acc = None
    wsum = np.zeros((width // 2, width), np.float64)
    ks, blurs = [], []
    level0 = None
    for i, s in enumerate(stacks):
        job.step(i / len(stacks), "Making the map")
        v = view_of(s, key)
        d = measure_detail(s.half_a, s.half_b, v, s.black)
        level0 = level0 or d.level
        gain = level0 / max(d.level, 1e-12)
        q = float(weights[i]) if weights is not None else max(d.quality / gain, 1e-12)
        m = to_map(s, v, width, True, system=system, rotation=rotation, epoch=epoch)
        w = q * m.weight.astype(np.float64)
        img = m.image.astype(np.float64) * gain
        acc = (img * (w if img.ndim == 2 else w[..., None])) if acc is None else acc + img * (w if img.ndim == 2
                                                                                              else w[..., None])
        wsum += w
        ks.append(m.limb["k"])
        blurs.append(m.limb["blur"])
    have = wsum > 0
    scale = np.where(have, 1.0 / np.maximum(wsum, 1e-30), 0.0)
    image = (acc * (scale if acc.ndim == 2 else scale[..., None])).astype(np.float32)
    seen = (wsum / max(float(wsum.max()), 1e-30)).astype(np.float32)
    job.step(1.0)
    return PlanetMap(image, seen, key, float(epoch), m.system, m.rotation,
                     {"k": list(np.mean(ks, axis=0)), "blur": float(np.mean(blurs)),
                                                                              "level": [1.0]})


def polar_map(planet_map: PlanetMap, pole: str = "north", size: int = 720, to_latitude: float = 0.0) -> tuple[np.ndarray,
                                                                                                              np.ndarray]:
    """(image, weight) of size x size: the map seen from above a pole, down to `to_latitude` at the edge of the circle.
    Latitude circles are evenly spaced (azimuthal equidistant). Longitude 0 is at the bottom, and longitudes run the way
    they do on the planet seen from above that pole."""
    h, w = planet_map.shape
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dx, dy = (xx - c) / c, (yy - c) / c
    r = np.hypot(dx, dy)
    north = pole == "north"
    span = 90.0 - abs(to_latitude)
    lat = (90.0 - r * span) * (1.0 if north else -1.0)
    east = as_body(planet_map.body)
    east_lon = (not east.prograde) or east.key in ("sun", "moon")
    ang = np.degrees(np.arctan2(dx, dy))  # 0 at the bottom, counter-clockwise on the picture
    # seen from above the north pole, east longitudes grow counter-clockwise
    lon = (ang if (east_lon == north) else -ang) % 360.0
    mx = (lon * w / 360.0 - 0.5).astype(np.float32)
    my = np.clip((90.0 - lat) * h / 180.0 - 0.5, 0.0, h - 1.0).astype(np.float32)  # (not round the pole into the other one)
    img = cv2.remap(planet_map.image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    wgt = cv2.remap(planet_map.weight, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    inside = r <= 1.0
    return np.where(inside if img.ndim == 2 else inside[..., None], img,
                    0.0).astype(np.float32), (wgt * inside).astype(np.float32)


def globe(planet_map: PlanetMap, view: PlanetView, shape: tuple[int, int], limb: LimbModel | None = None, rotation=None,
          missing: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(image, weight): the planet drawn from the map as `view` sees it (any time, any outline), with the light of that
    moment. weight (h, w): how well the map knows what each pixel shows (0: never seen; drawn in the map's mean brightness
    times `missing`). limb: the limb darkening and blur to draw with; None: those the map was made with."""
    body = view.body
    rot = Rotation.of(body, rotation if rotation is not None else planet_map.system)
    if limb is None:
        k = planet_map.limb.get("k", [0.9])
        limb = LimbModel(tuple(k), float(planet_map.limb.get("blur", 1.0)), (1.0,))
    h, w = planet_map.shape
    xs, ys = view.grid(shape)
    pts, on, _ = view.body_points(xs, ys, clamp=True)
    lon, lat = view.lonlat_of_points(pts)  # in the view's system at the view's time
    epoch_view = PlanetView.for_time(body, planet_map.epoch)
    lon3 = lon - system_offset(view.bv, view.system) - _epoch_shift(view, rot, lat, planet_map.epoch)
    lon_map = (lon3 + system_offset(epoch_view.bv, planet_map.system)) % 360.0
    mx = (lon_map * w / 360.0 - 0.5).astype(np.float32)
    my = np.clip((90.0 - lat) * h / 180.0 - 0.5, 0.0, h - 1.0).astype(np.float32)  # (not round the pole into the other one)
    known = planet_map.weight > 0
    fill = float(np.median(planet_map.image[known])) * missing if known.any() else 0.0
    src = np.where(known if planet_map.image.ndim == 2 else known[..., None], planet_map.image, fill).astype(np.float32)
    # (round the seam at 0 and 360, but not over a pole into the other one: two rows more at each pole)
    flat = cv2.remap(cv2.copyMakeBorder(src, 2, 2, 0, 0, cv2.BORDER_REPLICATE), mx, my + np.float32(2.0), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_WRAP)
    wgt = cv2.remap(planet_map.weight, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * on
    out = [ch * limb.shade(view, shape, c) for c, ch in enumerate(_channels(flat))]
    return _join(out), wgt.astype(np.float32)

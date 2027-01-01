"""What is really there: the planets, the Moon and the Sun in finer detail than any telescope of the test bench can show.

The planets are drawn by the imager's renderer (bodies.render: the right size, turn, light, rings, moons and shadows for the
moment), but with maps of our own on them: the imager's maps are smooth, and a test must tell a sharp picture from a blurred
one. So its Jupiter, Saturn and Mars get invented fine detail down to about 0.1 arcsec: clouds drawn out by winds, small ovals,
sharper edges, ringlets. Nothing here is a picture of the real surface at that size.

Every scene gives linear light, float32, red-green-blue (planets) or one plane (Moon, Sun). `picture(t, look)` draws it as it is
at a moment.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache

import cv2
import numpy as np
from planetary_imager.bodies import render as imager_render
from planetary_imager.bodies import textures
from planetary_imager.bodies.ephemeris import BodyView
from planetary_imager.bodies.ephemeris import view as body_view
from planetary_imager.bodies.moons import satellites

# --- our maps on the imager's globes --------------------------------------------------------------------------------
# The renderer asks its own module for the map. A view that carries a map of ours gets that one; every other caller sees no
# difference.
_their_texture_for = imager_render.texture_for
_their_ring_profile = textures.ring_profile
_drawing = threading.local()


def _texture_for(bv: BodyView, grs_l2: float):
    own = bv.extras.get("bench_map")
    if own is None:
        return _their_texture_for(bv, grs_l2)
    return own, (bv.extras["cm2"] - bv.extras["cm3"] if bv.body.key == "jupiter" else 0.0)


def _ring_profile(rho: np.ndarray):
    tau, bright = _their_ring_profile(rho)
    fine = getattr(_drawing, "ringlets", None)
    if fine is None:
        return tau, bright
    at = np.clip((rho - 1.2) / 1.1 * len(fine), 0, len(fine) - 1).astype(np.int32)
    return tau * (1 + 0.5 * fine[at]), bright * (1 + fine[at])


imager_render.texture_for = _texture_for
textures.ring_profile = _ring_profile


@dataclass(frozen=True)
class Look:
    """How a picture lies on the sky: pixel (x, y) shows px_to_sky @ (x - cx, y - cy) arcsec east and north of the object's
    middle."""

    px_to_sky: np.ndarray
    centre: tuple[float, float]
    shape: tuple[int, int]

    @property
    def scale(self) -> float:
        return math.sqrt(abs(float(np.linalg.det(self.px_to_sky))))

    def finer(self, k: int) -> Look:
        if k == 1:
            return self
        return Look(self.px_to_sky / k, ((self.centre[0] + 0.5) * k - 0.5, (self.centre[1] + 0.5) * k - 0.5),
                    (self.shape[0] * k, self.shape[1] * k))


def moment(t: float) -> datetime:
    return datetime.fromtimestamp(t, timezone.utc)


# --- noise with a chosen spectrum -----------------------------------------------------------------------------------


def noise(h: int, w: int, seed: int, slope: float, finest: float, coarsest: float) -> np.ndarray:
    """Random structure (mean 0, standard deviation 1) that wraps around; the amplitude falls with the frequency to the power
    -slope between the sizes coarsest and finest (px of a full wave)."""
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((h, w), np.float32)
    fx, fy = np.fft.fftfreq(w).astype(np.float32), np.fft.fftfreq(h).astype(np.float32)
    f = np.hypot(fx[None, :], fy[:, None])
    f[0, 0] = 1.0
    amp = f ** np.float32(-slope) * np.exp(-(f * finest) ** 4) * (1 - np.exp(-(f * coarsest) ** 4))
    s = cv2.dft(n, flags=cv2.DFT_COMPLEX_OUTPUT) * amp[..., None]
    out = cv2.dft(s, flags=cv2.DFT_INVERSE | cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    out -= out.mean()
    return out / out.std()


def stirred(field: list[np.ndarray], vx: np.ndarray, vy: np.ndarray, steps: int) -> list[np.ndarray]:
    """The fields carried along by a flow (px per step) that does not change: drawn out to threads, as clouds are."""
    h, w = vx.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx, dy = np.zeros_like(vx), np.zeros_like(vy)
    for _ in range(steps):
        px, py = x - vx, y - vy
        dx, dy = (cv2.remap(d, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) - v for d, v in ((dx, vx), (dy, vy)))
    return [cv2.remap(f, x + dx, y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP) for f in field]


def _flow(h: int, w: int, seed: int, coarsest: float, finest: float, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Eddies: (vx, vy), rms `speed` px per step, nothing piles up anywhere."""
    psi = noise(h, w, seed, 3.0, finest, coarsest)
    vx = -(np.roll(psi, -1, 0) - np.roll(psi, 1, 0))
    vy = np.roll(psi, -1, 1) - np.roll(psi, 1, 1)
    k = speed / math.sqrt(float((vx * vx + vy * vy).mean()) / 2)
    return vx * k, vy * k


# --- the maps (linear light, BGR as in the imager; longitude 0..360 to the right, latitude 90..-90 downwards) -------


@lru_cache(maxsize=2)
def jupiter_map(seed: int = 5, w: int = 4096, grs_l2: float = 60.0) -> np.ndarray:
    h = w // 2
    deg = w / 360.0
    base = textures.jupiter(grs_l2, w)
    lat, lon = textures._grid(h, w)
    vx, vy = _flow(h, w, seed + 1, 26 * deg, 3.0 * deg, 0.30 * deg)
    # jets: neighbouring bands blow against each other
    jets = 0.28 * deg * np.sin(np.radians(lat) * 13.0) * np.exp(-(lat / 45.0) ** 2)
    base_moved = stirred([base], 0.3 * vx, 0.3 * vy, 4)[0]  # the belts' edges get waves
    threads, puffs = stirred([noise(h, w, seed + 2, 1.35, 0.35 * deg, 14 * deg),
                             noise(h, w, seed + 3, 1.0, 0.45 * deg, 5 * deg)],
                             vx + jets.astype(np.float32), vy, 7)
    belt = np.clip((0.86 - base_moved[..., 0]) / 0.45, 0, 1)  # dark in blue
    polar = textures._smooth(48.0, 64.0, np.abs(lat))
    amount = (0.045 + 0.105 * belt) * (1 - 0.45 * polar)
    detail = np.tanh(0.8 * threads) + 0.45 * np.tanh(puffs)
    out = base_moved * (1 + (amount * detail)[..., None] * np.array([1.35, 1.0, 0.65], np.float32))
    rng = np.random.default_rng(seed + 4)
    for _ in range(170):  # small ovals and spots, white and dark, down to 0.3 degrees across
        la, lo = float(rng.uniform(-62, 62)), float(rng.uniform(0, 360))
        size = float(np.clip(0.35 * rng.pareto(1.6) + 0.3, 0.3, 2.2))
        white = rng.random() < 0.6
        col = (0.95, 0.97, 0.98) if white else (0.30, 0.38, 0.52)
        k = float(rng.uniform(0.25, 0.75)) * (0.6 if white else 1.0)
        textures._local(out, lat, lon, la, lo, 4 * size, 7 * size, col,
                        lambda a, b, la=la, lo=lo, s=size, k=k: k * textures._blob(a, b, la, lo, s * 0.55, s * 0.95))
    return np.clip(out, 0.02, 1).astype(np.float32)


@lru_cache(maxsize=2)
def mars_map(ls: float, seed: int = 15, w: int = 4096) -> np.ndarray:
    h = w // 2
    deg = w / 360.0
    base = textures.mars(ls, w)
    vx, vy = _flow(h, w, seed + 1, 24 * deg, 4 * deg, 0.4 * deg)
    fine = noise(h, w, seed + 2, 1.3, 0.8 * deg, 16 * deg)
    base, fine = stirred([base, fine], vx, vy, 3)
    dark = np.clip((0.75 - base[..., 2]) / 0.4, 0, 1)
    land = (base[..., 0] < 0.6)
    k = np.where(land, 0.05 + 0.13 * dark, 0.02).astype(np.float32) * np.tanh(fine)
    # the edges of the dark areas break up into patches
    broken = np.clip(4 * dark * (1 - dark), 0, 1) * land * 0.10 * np.tanh(2.5 * fine)
    out = base * (1 + (k + broken)[..., None] * np.array([0.7, 1.0, 1.15], np.float32))
    return np.clip(out, 0.02, 1).astype(np.float32)


@lru_cache(maxsize=1)
def saturn_map(seed: int = 25, w: int = 4096) -> np.ndarray:
    h = w // 2
    deg = w / 360.0
    base = textures.saturn(w)
    lat, lon = textures._grid(h, w)
    lines = cv2.resize(noise(256, 2, seed, 0.6, 3.0, 40.0)[:, :1], (w, h), interpolation=cv2.INTER_CUBIC)  # thin bands
    vx, vy = _flow(h, w, seed + 1, 20 * deg, 3 * deg, 0.2 * deg)
    fine = stirred([noise(h, w, seed + 2, 1.3, 0.8 * deg, 10 * deg)],
                   vx + (0.4 * deg * np.sin(np.radians(lat) * 17)).astype(np.float32), vy, 10)[0]
    out = base * (1 + (0.05 * np.tanh(lines) + 0.03 * np.tanh(fine))[..., None] * np.array([1.4, 1.0, 0.6], np.float32))
    rng = np.random.default_rng(seed + 3)
    for _ in range(26):
        la, lo, s = float(rng.uniform(-60, 60)), float(rng.uniform(0, 360)), float(rng.uniform(0.8, 2.2))
        textures._local(out, lat, lon, la, lo, 4 * s, 8 * s, (0.86, 0.93, 0.97),
                        lambda a, b, la=la, lo=lo, s=s: 0.4 * textures._blob(a, b, la, lo, s * 0.6, s))
    return np.clip(out, 0.02, 1).astype(np.float32)


@lru_cache(maxsize=1)
def ringlets(seed: int = 35) -> np.ndarray:
    """Relative brightness changes of Saturn's rings from 1.2 to 2.3 equatorial radii."""
    n = 2200  # 0.0005 radii
    a = noise(4, n, seed, 0.9, 16.0, 300.0)[0]
    return (0.13 * np.tanh(a)).astype(np.float32)


# --- the scenes -----------------------------------------------------------------------------------------------------


class Planet:
    """A planet as it is at any moment: it turns, its moons and their shadows move."""

    surface = False
    channels = 3

    def __init__(self, key: str, moons: bool = True, plain: bool = False, supersample: int = 1, marked: bool = False,
                 soft_edge: float = 0.0, ground: int | None = None) -> None:
        """plain: the globe has no markings at all (what a program finds there it has invented). marked: the moons beside the
        planet have dark and bright regions (invented ones: they are for telling right detail on a moon from wrong).
        soft_edge: the planet's own edge is this soft (arcsec, width at half height), the detail on it is not, as on real
        recordings of Mars. Why it is so there is not known; here it is the edge of a thick air. For round planets only.
        ground: one of the surfaces that are as strong as the real ones (teach_ground.py), instead of the bench's own."""
        self.key, self.moons, self.plain, self.supersample, self.marked = key, moons, plain, supersample, marked
        self.soft_edge, self.ground = soft_edge, ground

    def view(self, t: float) -> BodyView:
        return body_view(self.key, moment(t))

    def _with_map(self, bv: BodyView) -> BodyView:
        if self.plain:
            own = np.full((8, 16, 3), (0.72, 0.80, 0.86), np.float32)
        elif self.ground is not None:
            from .teach_ground import planet_map
            season = {"mars": round(bv.extras.get("ls", 0.0) / 5) * 5.0, "uranus": 1.0 if bv.sub_sun_lat > 0 else -1.0}
            own = planet_map(self.key, self.ground, season.get(self.key, 0.0))
        elif self.key == "jupiter":
            own = jupiter_map()
        elif self.key == "mars":
            own = mars_map(round(bv.extras.get("ls", 0.0) / 5) * 5.0)
        elif self.key == "saturn":
            own = saturn_map()
        else:
            return bv
        return replace(bv, extras=bv.extras | {"bench_map": own})

    def picture(self, t: float, look: Look) -> np.ndarray:
        bv = self._with_map(self.view(t))
        _drawing.ringlets = None
        if self.key == "saturn" and not self.plain:
            from .teach_ground import rings
            _drawing.ringlets = ringlets() if self.ground is None else rings(self.ground)
        try:
            sats = satellites(bv) if self.moons and not self.plain else []
            img = imager_render.render(bv, look.px_to_sky, look.centre, look.shape, sats=sats, draw_moons=bool(sats),
                                       supersample=self.supersample)
        finally:
            _drawing.ringlets = None
        if self.marked:
            _mark_moons(img, sats, bv, look)
        if self.soft_edge:
            to_sky = np.asarray(look.px_to_sky, np.float32) / bv.radius_arcsec
            y, x = np.mgrid[:look.shape[0], :look.shape[1]].astype(np.float32)
            x, y = x - np.float32(look.centre[0]), y - np.float32(look.centre[1])
            far = np.hypot(to_sky[0, 0] * x + to_sky[0, 1] * y, to_sky[1, 0] * x + to_sky[1, 1] * y)
            part = np.clip((far - 0.80) / 0.12, 0, 1)[..., None]
            img = (1 - part) * img + part * cv2.GaussianBlur(img, (0, 0), self.soft_edge / look.scale / 2.3548)
        return img[..., ::-1].copy()


MOON_MARKS = 0.12  # of a moon's brightness: how strong its invented regions are (root mean square)


def moon_marks(name: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """By how much the moon `name` is brighter than a plain one at (u, v), in its radii east and north of its middle: a few
    wide soft patches, the same ones every time, with no light added or taken in all."""
    rng = np.random.default_rng(sum(name.encode()))
    patches = [(rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(0.3, 0.7), rng.normal()) for _ in range(6)]

    def at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return sum(a * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * size ** 2)) for px, py, size, a in patches)

    y, x = (np.mgrid[:64, :64] + 0.5) / 32 - 1
    whole = at(x, y)[x * x + y * y < 1]
    return (at(u, v) - whole.mean()) * (MOON_MARKS / whole.std())


def _mark_moons(img: np.ndarray, sats: list, bv: BodyView, look: Look) -> None:
    to_sky = np.asarray(look.px_to_sky, np.float64) / bv.radius_arcsec
    ys, xs = np.mgrid[:look.shape[0], :look.shape[1]]
    east, north = (to_sky[i, 0] * (xs - look.centre[0]) + to_sky[i, 1] * (ys - look.centre[1]) for i in (0, 1))
    for sat in sats:
        if sat.occulted or sat.transit:
            continue
        u, v = (east - sat.pos[0]) / sat.radius, (north - sat.pos[1]) / sat.radius
        on = u * u + v * v < 1.5 ** 2  # (as far as the renderer's soft edge goes)
        img[on] *= (1 + moon_marks(sat.name, u[on], v[on]))[:, None].astype(np.float32)


class Moon:
    """A part of the Moon: NASA's maps (the imager's, if they are on this computer) with small invented craters and rough
    ground, as the maps end at about 1.3 km. Lit as the Sun stands at the moment. It is drawn once: over a minute nothing
    changes."""

    surface = True
    channels = 1

    def __init__(self, lat: float, lon: float, seed: int = 45, use_maps: bool = True) -> None:
        self.lat, self.lon, self.seed, self.use_maps = lat, lon, seed, use_maps

    def view(self, t: float) -> BodyView:
        return body_view("moon", moment(t))

    def picture(self, t: float, look: Look) -> np.ndarray:
        """look.centre: where the place (lat, lon) is on the picture, not the Moon's middle."""
        from planetary_imager.lunar import maps
        from planetary_imager.lunar.ephemeris import body_to_sky, moon_view, selen_vector

        v = moon_view(moment(t))
        r = v.radius_arcsec
        at = body_to_sky(selen_vector(self.lat, self.lon)[None, :], v.l, v.b, v.p)[0]  # (east, north, toward) of the place
        h, w = look.shape
        m = look.px_to_sky / r
        x, y = np.meshgrid(np.arange(w, dtype=np.float32) - np.float32(look.centre[0]),
                           np.arange(h, dtype=np.float32) - np.float32(look.centre[1]))
        e = np.float32(at[0]) + np.float32(m[0, 0]) * x + np.float32(m[0, 1]) * y
        n = np.float32(at[1]) + np.float32(m[1, 0]) * x + np.float32(m[1, 1]) * y
        z = np.sqrt(np.maximum(1 - e * e - n * n, 1e-4))
        to_body = body_to_sky(np.eye(3), v.l, v.b, v.p)  # rows: the body's axes on the sky
        up = np.stack([e, n, z], axis=-1)
        b = up @ to_body.T.astype(np.float32)  # the same in the body's frame
        lat, lon = np.arcsin(np.clip(b[..., 2], -1, 1)), np.arctan2(b[..., 1], b[..., 0])
        lunar = maps.get() if self.use_maps and maps.available() else None
        if lunar is not None:
            mx, my = lunar.to_px(np.degrees(lat), np.degrees(lon))
            mx, my = mx.astype(np.float32), my.astype(np.float32)
            albedo, se, sn = (cv2.remap(a, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                              for a in (lunar.albedo.astype(np.float32), lunar.slope_e, lunar.slope_n))
        else:
            albedo, se, sn = np.full((h, w), 0.35, np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        # small craters and rough ground, made on a flat piece of ground (km) around the place and laid under the picture
        km = 1737.4
        gx = (lon - math.radians(self.lon)) * np.cos(lat) * km
        gy = (lat - math.radians(self.lat)) * km
        he, hn, tone = small_craters(self.seed)
        side = he.shape[0]
        mx, my = ((g / GROUND_KM_PX + side / 2).astype(np.float32) for g in (gx, -gy))
        ge, gn, gt = (cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for a in (he, hn, tone))
        near = np.cos(lat)
        east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
        north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), near], axis=-1)
        se, sn = np.clip(se, -1.2, 1.2) + ge, np.clip(sn, -1.2, 1.2) + gn
        normal = b - se[..., None] * east - sn[..., None] * north
        sun, me = v.sun_vector().astype(np.float32), v.observer_vector().astype(np.float32)
        mu0, mu = np.maximum(normal @ sun, 0), np.maximum(normal @ me, 1e-3)
        out = albedo * (1 + gt) * mu0 / (mu0 + mu)
        out[(b @ sun) <= -0.01] = 0
        return out.astype(np.float32)


GROUND_KM_PX = 0.12


@lru_cache(maxsize=1)
def small_craters(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(slope to the east, to the north, change of tone) of a piece of ground that wraps around, GROUND_KM_PX km per pixel:
    craters of 0.5 to 9 km, the small ones many (their number falls with the square of the size), and rough ground."""
    n = 3072
    rng = np.random.default_rng(seed)
    height = np.zeros((n, n), np.float32)
    tone = 0.10 * noise(n, n, seed + 1, 1.2, 5.0, 300.0)
    count = 9000
    size = np.minimum(0.5 * rng.random(count) ** (-1 / 2.0), 9.0)  # diameter, km
    for d, x, y, age in zip(size, rng.uniform(0, n, count), rng.uniform(0, n, count), rng.random(count)):
        r = d / 2 / GROUND_KM_PX
        reach = int(math.ceil(2.2 * r)) + 1
        c = np.arange(-reach, reach + 1, dtype=np.float32)
        q = np.hypot((c - np.float32(x % 1))[None, :], (c - np.float32(y % 1))[:, None]) / np.float32(r)
        depth = 0.17 * d * (0.25 + 0.75 * age)
        rim = 0.24 * depth
        bowl = np.where(q < 1, (depth + rim) * (q * q - 1) + rim, rim * np.exp(-((q - 1) / 0.35) ** 2 * 1.2))
        ix, iy = (int(x) + np.arange(-reach, reach + 1)) % n, (int(y) + np.arange(-reach, reach + 1)) % n
        at = np.ix_(iy, ix)
        height[at] += bowl.astype(np.float32)
        if age > 0.9:  # a fresh one is brighter around
            tone[at] += 0.35 * np.exp(-(q / 1.5) ** 2)
    height += 0.018 * noise(n, n, seed + 2, 1.9, 4.0, 200.0)
    height = cv2.GaussianBlur(height, (0, 0), 0.8, borderType=cv2.BORDER_REFLECT)
    east = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * GROUND_KM_PX)
    north = -(np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * GROUND_KM_PX)
    return np.clip(east, -1, 1), np.clip(north, -1, 1), np.clip(tone, -0.4, 0.6)


class Sun:
    """A part of the Sun in white light: granules about 1.4 arcsec across, a group of spots with darker and lighter parts, faint
    bright points. Drawn once: granules live for some minutes, and a recording is shorter."""

    surface = True
    channels = 1

    def __init__(self, seed: int = 55) -> None:
        self.seed = seed

    def view(self, t: float) -> BodyView:
        return body_view("sun", moment(t))

    def picture(self, t: float, look: Look) -> np.ndarray:
        """look.centre: where the middle of the piece of Sun is on the picture."""
        tile = sun_surface(self.seed)
        n = tile.shape[0]
        h, w = look.shape
        m = look.px_to_sky / SUN_ARCSEC_PX
        x, y = np.meshgrid(np.arange(w, dtype=np.float32) - np.float32(look.centre[0]),
                           np.arange(h, dtype=np.float32) - np.float32(look.centre[1]))
        mx = np.float32(m[0, 0]) * x + np.float32(m[0, 1]) * y + n / 2
        my = -(np.float32(m[1, 0]) * x + np.float32(m[1, 1]) * y) + n / 2
        shrink = look.scale / SUN_ARCSEC_PX
        src = cv2.GaussianBlur(tile, (0, 0), 0.4 * shrink) if shrink > 1.3 else tile
        return cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


SUN_ARCSEC_PX = 0.12


@lru_cache(maxsize=1)
def sun_surface(seed: int, n: int = 3072) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cell = 1.4 / SUN_ARCSEC_PX
    k = int(round(n / cell))
    gx, gy = np.meshgrid(np.arange(k), np.arange(k))
    px = ((gx + 0.5 + rng.uniform(-0.45, 0.45, gx.shape)) * n / k).ravel()
    py = ((gy + 0.5 + rng.uniform(-0.45, 0.45, gy.shape)) * n / k).ravel()
    b = 64  # (a border, so that it wraps around)
    seeds = np.ones((n + 2 * b, n + 2 * b), np.uint8)
    for ox in (-n, 0, n):
        for oy in (-n, 0, n):
            x, y = (px + ox + b).astype(int), (py + oy + b).astype(int)
            ok = (x >= 0) & (y >= 0) & (x < n + 2 * b) & (y < n + 2 * b)
            seeds[y[ok], x[ok]] = 0
    _, label = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    edge = ((label != np.roll(label, 1, 0)) | (label != np.roll(label, 1, 1))).astype(np.uint8)
    lane = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5) * SUN_ARCSEC_PX  # arcsec from the nearest dark lane
    label = label[b:b + n, b:b + n]
    tone = rng.normal(0, 0.045, int(label.max()) + 1).astype(np.float32)
    own = tone[label % len(tone)]
    g = 1 - np.exp(-(lane[b:b + n, b:b + n] / 0.22) ** 1.4)
    out = 0.80 + 0.24 * g + own * g + 0.02 * noise(n, n, seed + 1, 1.0, 4.0, 60.0)
    # spots: a dark middle, a ring of threads around it
    x, y = np.meshgrid((np.arange(n) - n / 2) * SUN_ARCSEC_PX, (np.arange(n) - n / 2) * SUN_ARCSEC_PX)
    rough = noise(n, n, seed + 2, 1.6, 10.0, 260.0) * 0.10
    for cx, cy, r in ((-22, 8, 15.0), (24, -12, 9.0), (9, 3, 4.0), (15, 10, 2.6), (-2, -14, 3.0), (44, 30, 5.0),
                      (-55, -35, 3.5)):
        d = np.hypot(x - cx, y - cy) / r + rough
        a = np.arctan2(y - cy, x - cx)
        threads = np.interp(a.ravel(), np.linspace(-np.pi, np.pi, 4096),
                            _ring_noise(seed + int(7 * r), max(8, int(6 * r)))).reshape(a.shape)
        pen = 0.70 + 0.16 * threads * np.clip((d - 0.42) * 4, 0, 1)
        umb = 0.16 + 0.05 * rough
        spot = np.where(d < 0.45, umb, pen)
        soft = np.clip((d - 0.42) / 0.08, 0, 1)
        spot = umb + (pen - umb) * soft
        k_out = np.clip((1.0 + 0.10 * threads - d) / 0.05, 0, 1)
        out = out * (1 - k_out) + spot * k_out if r > 3.2 else out * (1 - k_out) + (0.35 + 0.4 * np.clip(d, 0, 1)) * k_out
    return (np.clip(out, 0.05, 1.3) / 1.1).astype(np.float32)


def _ring_noise(seed: int, waves: int) -> np.ndarray:
    """4096 values around a circle, -1..1, about `waves` ups and downs."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    s = sum(np.cos(k * a + p) for k, p in zip(rng.integers(max(2, waves // 2), waves * 2, 24), rng.uniform(0, 7, 24)))
    return np.tanh(s / 3.5)

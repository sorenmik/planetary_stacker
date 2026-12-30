"""Recordings whose true picture is known: the scene, the telescope's movements, the air, the camera; written as Planetary
Imager writes them.

Frame by frame: the scene as it is at that moment (the planet turns) is shifted and bent by the air, blurred part by part
(seeing.py), put on the sensor's pixels behind their colour filters, dimmed by dust and clouds, and turned into numbers with
photon noise, read noise, hot pixels and the camera's bit depth. The imager's own code writes the `.ser`, `.csv` and `.txt`.

Beside each recording, with the same name:

* `….truth.npz`: `perfect` (what is there), `diffraction` (the same through a perfect telescope of this aperture, without air),
  both linear, in the units of the stack (1.0 = the sensor's full scale, black level taken off), `enlarge` times finer than the
  recording (pixel centres as in `Outline.scaled`), for the recording's middle time. And a table of the frames: `time` (middle
  of the exposure, UTC s), `x`, `y` (where the planet's middle is, px, the air's shift included; of the Moon and the Sun: the
  middle of the true picture), `strehl` (how sharp the air let it be, 1 = perfect), `light` (what clouds let through), `kind`
  (KINDS), `shift` (n, gy, gx, 2: how far the air moved each place of the frame, px; `shift_x`, `shift_y` say where).
* `….truth.json`: the outline, the times and every number that was used.

Everything follows from the seed: the same recipe gives the same files.
"""
from __future__ import annotations

import contextlib
import json
import math
import multiprocessing
import os
import shutil
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np
from planetary_imager.capture.recording import RecordingFile, RecordSpec
from planetary_imager.control.field import (Orientation, altitude, manual_px_to_sky, north_angle_of, north_lines,
                                            parallactic_angle, rotate_sky)
from planetary_imager.hardware.camera import CameraError, CameraInfo, ControlRange, Frame, Roi, shift_bayer
from planetary_imager.imaging.tracking import locate_disk
from planetary_imager.lunar.ephemeris import gmst_hours, julian_day

from ..jobs import Job
from ..model import Outline
from . import seeing
from .scenes import Look, moment

VERSION = 2  # of what is written: a change makes the recordings anew
KINDS = ("good", "cloud", "torn", "doubled", "cut off", "empty", "streak")
SCREEN = 4096  # points along the side of a turbulent layer (about 28 m before it repeats itself)
ZOOM = 2  # the scenes are drawn this much finer than the recording, and so is the truth
WORKERS = 6

# the light of the colours, nm: every channel is worked out in two halves
BANDS = {"B": ((420, 462), (462, 505)), "G": ((490, 532), (532, 575)), "R": ((585, 637), (637, 690)),
         "L": ((420, 510), (510, 600), (600, 690)), "IR": ((690, 750), (750, 820)), "continuum": ((536, 544),)}


@dataclass(frozen=True)
class Sensor:
    name: str = "Simulated colour camera"
    pixel_um: float = 2.9
    width: int = 3840
    height: int = 2160
    bayer: str | None = "RGGB"  # at the sensor's corner
    bits: int = 12  # of the converter
    file_bits: int = 8
    full_e: float = 900.0  # electrons at full scale (at the gain used)
    read_e: float = 1.3
    black: float = 0.012  # of full scale
    level: float = 0.72  # the scene's 1.0 in the green channel, of full scale
    colour: tuple[float, float, float] = (0.90, 1.0, 0.82)  # red, green, blue as recorded, against each other
    hot: int = 0  # hot pixels in the image area (about)
    dust: int = 0  # specks in the image area (about)
    vignette: float = 0.0  # how much darker the frame's corners are
    gain: int = 300


@dataclass(frozen=True)
class Flash:
    """Something hits the planet: a point of light that comes quickly and goes a little slower."""

    at: float  # s from the beginning: its brightest moment
    peak: float  # how bright, 1.0 = as bright again as the disk, when blurred to the seeing's FWHM
    seconds: float = 1.2  # how long it is brighter than half of that
    x: float = 0.0  # arcsec from the planet's middle on the picture, to the right ...
    y: float = 0.0  # ... and down

    def light(self, t: float) -> float:
        """0..1, t seconds after the recording's beginning."""
        rise, fall = 0.42 * self.seconds, 0.95 * self.seconds
        u = t - self.at
        return math.exp(-(u / rise) ** 2) if u < 0 else math.exp(-(u / fall) ** 1.4)


@dataclass(frozen=True)
class Shot:
    """One recording (cut into files if `segment_s` says so)."""

    scene: Callable[[], object]  # (to be sent to other processes: a class or functools.partial, no lambda)
    key: str  # the object, as bodies.catalog calls it
    target: str
    start: str  # UTC, "2026-12-20T03:30:00"
    seconds: float
    fps: float
    exposure_ms: float
    size: tuple[int, int]
    scale: float  # arcsec per pixel
    seeing: float  # arcsec, FWHM at 500 nm
    tag: str = ""
    light: str = "colour"  # "colour" or a key of BANDS (mono camera with this filter)
    telescope: seeing.Telescope = seeing.Telescope()
    layers: tuple[seeing.Layer, ...] = seeing.LAYERS
    sensor: Sensor = Sensor()
    mount: str = "eq"
    latitude: float = 50.0  # of a made-up site
    longitude: float = 0.0
    north_deg: float = 20.0  # where north is in the middle of the recording
    mirrored: bool = False
    dispersion: float = 0.25  # what an ADC left of it (1: no ADC)
    drift: tuple[float, float] = (6.0, -3.0)  # px per minute: the mount
    wander: float = 5.0  # px: its periodic error, over some 40 s
    shake: float = 0.15  # px rms, each frame: wind
    follow: bool = True  # the image area follows the planet over the sensor
    offset: tuple[float, float] = (0.0, 0.0)  # arcsec east and north: where a surface recording looks
    segment_s: float | None = None
    flare: float = 0.015  # light scattered far around
    trouble: bool = False
    flashes: tuple[Flash, ...] = ()
    dropped: float = 0.0  # share of the frames lost on the way
    moments: int = 2  # of each exposure
    every: float = 4.0  # s between drawings of the turning planet
    seed: int = 1

    def times(self) -> tuple[float, float]:
        t = datetime.fromisoformat(self.start).replace(tzinfo=timezone.utc).timestamp()
        return t, t + self.seconds


class Geometry:
    """How the sky lies on the sensor through the recording, and where the object is on it."""

    def __init__(self, shot: Shot, bv) -> None:
        self.shot = shot
        self.first, self.last = shot.times()
        self.mid = (self.first + self.last) / 2
        self.ra, self.dec = bv.ra, bv.dec
        self.mount_type = shot.mount
        self._middle = np.linalg.inv(manual_px_to_sky(shot.north_deg, shot.mirrored))

    def hour_angle(self, t: float) -> float:
        lst = gmst_hours(julian_day(moment(t))) + self.shot.longitude / 15
        return (lst - self.ra / 15 + 12) % 24 - 12

    def zenith_pa(self, t: float) -> float:
        return parallactic_angle(self.hour_angle(t), self.dec, self.shot.latitude)

    def altitude(self, t: float) -> float:
        return altitude(self.hour_angle(t), self.dec, self.shot.latitude)

    def at(self, t: float) -> float:
        """What the imager's SkyAngle answers: how the sky has turned against the camera, degrees."""
        return self.zenith_pa(t) if self.mount_type == "altaz" else 0.0

    def turned_over(self, first: float, last: float) -> float | None:
        """... and when the telescope went to the other side of the pier: never here."""
        return None

    def px_to_sky(self, t: float) -> np.ndarray:
        """Unit scale: (east, north) = this @ (x, y)."""
        return np.linalg.inv(rotate_sky(self._middle, self.at(t) - self.at(self.mid)))

    def zenith_on_picture(self, t: float) -> np.ndarray:
        q = math.radians(self.zenith_pa(t))
        v = np.linalg.inv(self.px_to_sky(t)) @ np.array([math.sin(q), math.cos(q)])
        return v / np.hypot(*v)


def refraction(nm: float, altitude_deg: float) -> float:
    """How far the air lifts light of this wavelength, arcsec (Filippenko 1982, at sea level)."""
    s2 = (1000.0 / nm) ** 2
    n = (64.328 + 29498.1 / (146 - s2) + 255.4 / (41 - s2)) * 1e-6
    return n * math.tan(math.radians(90 - altitude_deg)) / seeing.ARCSEC


def waves_of(shot: Shot, geometry: Geometry) -> tuple[list[seeing.Wave], int]:
    """The light of each channel with its place on the picture (green stays where it is), and how many channels."""
    names = ("R", "G", "B") if shot.light == "colour" else (shot.light,)
    up = geometry.zenith_on_picture(geometry.mid)
    alt = geometry.altitude(geometry.mid)
    ref = refraction(540.0 if shot.light == "colour" else float(np.mean(BANDS[shot.light])), alt)
    out = []
    for c, name in enumerate(names):
        for lo, hi in BANDS[name]:
            a, b = (tuple(((refraction(nm, alt) - ref) * shot.dispersion * up).tolist()) for nm in (lo, hi))
            out.append(seeing.Wave((lo + hi) / 2, 1 / len(BANDS[name]), c, a, b))
    return out, len(names)


class Pointing:
    """Where the object's middle is on the sensor (px), and which part of the sensor is recorded, for every frame."""

    def __init__(self, shot: Shot, times: np.ndarray, scene_offset: np.ndarray) -> None:
        w, h = shot.size
        s = shot.sensor
        rng = np.random.default_rng([shot.seed, 3])
        t = times - times[0]
        n = len(t)
        xy = np.outer(t / 60, shot.drift)
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        xy[:, 0] += shot.wander * (np.sin(2 * np.pi * t / 41 + p1) - np.sin(p1))
        xy[:, 1] += 0.4 * shot.wander * (np.sin(2 * np.pi * t / 29 + p2) - np.sin(p2))
        xy += rng.normal(0, shot.shake, (n, 2))
        self.kind = np.zeros(n, np.int8)
        if shot.trouble:
            self._trouble(xy, t, w, h)
        corner = np.array([(s.width - w) // 2 & ~1, (s.height - h) // 2 & ~1])
        aim = rng.uniform(-8, 8, 2) * (0 if shot.offset != (0.0, 0.0) else 1)
        middle = corner + np.array([(w - 1) / 2, (h - 1) / 2]) + scene_offset + aim
        self.xy = middle + xy
        self.corner = np.empty((n, 2), int)
        at, moved = corner.copy(), -1e9
        for i in range(n):
            self.corner[i] = at
            off = self.xy[i] - scene_offset - at - np.array([(w - 1) / 2, (h - 1) / 2])
            # (as the imager: when the planet leaves the middle, at most every second; seen a few frames later)
            if shot.follow and not shot.trouble and np.any(np.abs(off) > 0.06 * np.array([w, h])) and t[i] - moved > 1.0:
                at, moved = (at + np.round(off).astype(int)) & ~1, t[i]

    def _trouble(self, xy: np.ndarray, t: np.ndarray, w: int, h: int) -> None:
        u = t / max(t[-1], 1e-6)
        xy[u > 0.22] += (31, 12)  # the mount jumps
        xy[u > 0.61] += (-44, 17)
        away = np.exp(-(((u - 0.80) / 0.018) ** 4))  # it wanders off the edge and comes back
        xy[:, 0] += away * 0.40 * w
        self.kind[away > 0.35] = KINDS.index("cut off")


def _clouds(shot: Shot, u: np.ndarray) -> np.ndarray:
    """What the clouds let through at u (0..1 of the recording)."""
    if not shot.trouble:
        return np.ones_like(u)
    rng = np.random.default_rng([shot.seed, 4])
    rough = np.interp(u, np.linspace(0, 1, 160), cv2.GaussianBlur(rng.standard_normal((160, 1)), (1, 0), 0.01,
                                                                  sigmaY=2.0).ravel())
    out = 0.96 + 0.05 * np.tanh(rough)
    for mid, wide, deep in ((0.13, 0.045, 0.55), (0.42, 0.06, 0.75), (0.47, 0.012, 0.985), (0.91, 0.05, 0.4)):
        out = out * (1 - deep * np.exp(-(((u - mid) / wide) ** 4)) * np.clip(1 + 0.25 * rough, 0.6, 1))
    return np.clip(out, 0.003, 1.0)


def smooth_to(img: np.ndarray, cutoff: float) -> np.ndarray:
    """Without the detail finer than cutoff (cycles per pixel), so that it can be put on coarser pixels."""
    h, w = img.shape[:2]
    pad = 16
    H, W = cv2.getOptimalDFTSize(h + 2 * pad), cv2.getOptimalDFTSize(w + 2 * pad)
    f = np.hypot(np.fft.fftfreq(W)[None, :], np.fft.fftfreq(H)[:, None]) / cutoff
    k = np.where(f < 0.9, 1.0, np.where(f > 1.1, 0.0, 0.5 + 0.5 * np.cos((f - 0.9) / 0.2 * np.pi)))
    kernel = cv2.dft(np.fft.ifft2(k).real.astype(np.float32))
    out = []
    for p in cv2.split(img):
        big = cv2.copyMakeBorder(p, pad, H - h - pad, pad, W - w - pad, cv2.BORDER_REFLECT)
        s = cv2.mulSpectrums(cv2.dft(big), kernel, 0)
        out.append(cv2.dft(s, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)[pad:pad + h, pad:pad + w])
    return cv2.merge(out) if len(out) > 1 else out[0].copy()


class Chip:
    """The sensor: from light to numbers."""

    def __init__(self, shot: Shot, corners: np.ndarray) -> None:
        self.s = s = shot.sensor
        w, h = shot.size
        self.size = shot.size
        rng = np.random.default_rng([shot.seed, 5])
        # dust and hot pixels for all the parts of the sensor that are used
        self.x0, self.y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0) + np.array([w, h])
        W, H = int(x1 - self.x0), int(y1 - self.y0)
        share = W * H / (w * h)
        self.flat = np.ones((H, W), np.float32)
        x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        if s.vignette:
            self.flat -= s.vignette * ((x - W / 2) ** 2 + (y - H / 2) ** 2) / (W * W / 4 + H * H / 4)
        for _ in range(round(s.dust * share)):  # a soft ring-shaped shadow each
            cx, cy, r, k = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(5, 14), rng.uniform(0.04, 0.14)
            d = np.hypot(x - cx, y - cy) / r
            self.flat *= 1 - np.float32(k) * np.clip((1 - d) * r / 3 + 0.5, 0, 1) * (0.55 + 0.45 * np.clip(d * 1.5, 0, 1))
        self.warm = np.zeros((H, W), np.float32)
        n = round(s.hot * share)
        if n:
            at = rng.integers(0, H, n), rng.integers(0, W, n)
            # of full scale: many weak ones, a few that are white
            self.warm[at] = np.clip(0.02 * (rng.pareto(1.1, n) + 1), 0.02, 0.9)
        self.dtype = np.uint8 if s.file_bits == 8 else np.uint16

    def mosaic(self, light: np.ndarray, corner: np.ndarray) -> np.ndarray:
        if light.ndim == 2:
            return light
        pattern = shift_bayer(self.s.bayer, int(corner[0]), int(corner[1]))
        out = np.empty(light.shape[:2], np.float32)
        for i, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            out[dy::2, dx::2] = light[dy::2, dx::2, "RGB".index(pattern[i])]
        return out

    def expose(self, light: np.ndarray, corner: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """light: of full scale. The numbers as they are in the file."""
        s = self.s
        w, h = self.size
        x, y = int(corner[0] - self.x0), int(corner[1] - self.y0)
        e = self.mosaic(light, corner) * self.flat[y:y + h, x:x + w] + self.warm[y:y + h, x:x + w]
        cv2.multiply(cv2.max(e, 0.0), s.full_e, dst=e)
        sd = cv2.sqrt(cv2.add(e, s.read_e ** 2))
        e = cv2.scaleAdd(cv2.multiply(sd, rng.standard_normal((h, w), np.float32)), 1.0, e)
        top = 2 ** s.bits - 1
        adc = np.clip(np.rint(e * np.float32(top / s.full_e) + np.float32(s.black * top)), 0, top)
        if s.file_bits == 8:
            return (adc.astype(np.uint16) >> (s.bits - 8)).astype(np.uint8)
        return adc.astype(np.uint16) << (16 - s.bits)


class _Camera:
    """What the imager's writer asks a camera."""

    def __init__(self, sensor: Sensor, colour: bool) -> None:
        self.info = CameraInfo(sensor.name, sensor.width, sensor.height, sensor.pixel_um, colour,
                               sensor.bayer if colour else None, sensor.bits)
        self._values = {"offset": round(sensor.black * 2 ** sensor.bits / 4), "gain": sensor.gain, "bandwidth": 80,
                        "high_speed": 0, "temperature": 184}
        if colour:
            self._values |= {"wb_r": 52, "wb_b": 95}

    def controls(self) -> dict:
        return {k: ControlRange(k, 0, 10_000, v) for k, v in self._values.items()}

    def get_control(self, name: str) -> int:
        if name not in self._values:
            raise CameraError(name)
        return self._values[name]


class Drawings:
    """The scene at evenly spaced moments, drawn when needed; a frame is a mixture of its two neighbours. (Turning moves
    Jupiter's middle 0.004 arcsec a second.) The pictures lie in memory that the working processes share: SLOTS of them, used in
    turn."""

    SLOTS = 6

    def __init__(self, frames: Frames, pool: ThreadPoolExecutor, shared: bool) -> None:
        self.f, self.pool = frames, pool
        self.every = frames.every
        self.kept: dict[int, object] = {}
        shape = frames.scene_shape
        size = int(np.prod(shape)) * 4
        slots = 1 if math.isinf(self.every) else self.SLOTS
        self.memory = [shared_memory.SharedMemory(create=True, size=size) for _ in range(slots)] if shared else []
        if shared:
            self.slots = [np.ndarray(shape, np.float32, m.buf) for m in self.memory]
        else:
            self.slots = [np.empty(shape, np.float32) for _ in range(slots)]

    def number(self, t: float) -> tuple[int, float]:
        """(the drawing before this time, how far on to the next one)."""
        if math.isinf(self.every):
            return 0, 0.0
        x = (t - self.f.first) / self.every
        return int(x), x - int(x)

    def ready(self, k: int) -> int:
        """Waits until drawing k is there; its slot."""
        if math.isinf(self.every):
            k = 0
        for j in (k,) if math.isinf(self.every) else (k, k + 1):
            if j not in self.kept:
                self.kept[j] = self.pool.submit(self._draw, j)
        self.kept[k].result()
        for old in [j for j in self.kept if j < k - self.SLOTS]:
            del self.kept[old]
        return k % len(self.slots)

    def _draw(self, k: int) -> None:
        self.slots[k % len(self.slots)][:] = self.f.draw(self.f.mid if math.isinf(self.every)
                                                         else self.f.first + k * self.every)

    def close(self) -> None:
        self.slots = []
        for m in self.memory:
            m.close()
            m.unlink()
        self.memory = []


class Frames:
    """Everything that decides what frame i looks like; made anew from the shot in every working process."""

    def __init__(self, shot: Shot, screens: bool = True) -> None:
        """screens=False: without the air, for the one who only writes the files."""
        self.shot = shot
        scene = shot.scene()
        self.first, self.last = first, last = shot.times()
        self.mid = (first + last) / 2
        self.geometry = geometry = Geometry(shot, scene.view(self.mid))
        self.waves, self.channels = waves_of(shot, geometry)
        w, h = shot.size
        n = max(2, int(round(shot.seconds * shot.fps)))
        rng = np.random.default_rng([shot.seed, 6])
        times = first + np.arange(n) / shot.fps
        if shot.dropped:
            times = times[(rng.random(n) >= shot.dropped) | (np.arange(n) == 0)]
        if shot.trouble:  # half a second is missing where the mount jumped
            u = (times - first) / shot.seconds
            times = times[~((u > 0.22) & (u < 0.22 + 0.5 / shot.seconds))]
        self.times, self.n = times, len(times)
        u = (times - first) / shot.seconds
        self.middle = np.array([(w - 1) / 2, (h - 1) / 2])
        to_px = np.linalg.inv(geometry.px_to_sky(self.mid) * shot.scale)
        # where the scene's middle is, from the frame's middle
        self.scene_offset = -(to_px @ np.array(shot.offset)) if scene.surface else np.zeros(2)
        self.point = point = Pointing(shot, times, self.scene_offset)
        # where the middle of the true picture is in each frame, without the air
        self.xy = point.xy - point.corner - self.scene_offset
        # a surface scene is larger than the frame: the mount drifts
        border = int(np.ceil(np.abs(self.xy - self.middle).max())) + 8 if scene.surface else 0
        self.canvas = w + 2 * border, h + 2 * border
        colours = np.array(shot.sensor.colour, np.float32) if self.channels == 3 else np.float32(1.0)
        self.gains = np.float32(shot.sensor.level) * colours
        if self.channels == 1 and scene.channels == 3:
            scene = _OnePlane(scene, 0 if shot.light in ("R", "IR") else 2 if shot.light == "B" else 1)
        elif self.channels == 3 and scene.channels == 1:
            scene = _ThreePlanes(scene)
        self.scene = scene
        self.scene_shape = (self.canvas[1] * ZOOM, self.canvas[0] * ZOOM) + ((3,) if self.channels == 3 else ())
        self.every = math.inf if scene.surface and shot.mount == "eq" else shot.every
        self.air = seeing.Air(shot.seeing, shot.telescope, shot.scale, shot.seed, shot.layers, points=80, n=SCREEN,
                              screens=screens)
        self.coarse = seeing.Nodes((h, w), step=max(w, h) // 8)
        self.light = _clouds(shot, u)
        self.kind = point.kind
        self.kind[(self.light < 0.8) & (self.kind == 0)] = KINDS.index("cloud")
        self.kind[self.light < 0.03] = KINDS.index("empty")
        self.broken = _broken_frames(shot, self.n) if shot.trouble else {}
        for i, k in self.broken.items():
            self.kind[i] = KINDS.index(k)
        self.exposure = shot.exposure_ms / 1000
        if screens:
            self.blur = seeing.Blur(self.air, (h, w), self.waves, self.channels)
            self.nodes = seeing.Nodes((h, w))
            self.chip = Chip(shot, point.corner)

    def look(self, t: float) -> Look:
        middle = (np.array(self.canvas) - 1) / 2 + self.scene_offset
        return Look(self.geometry.px_to_sky(t) * self.shot.scale, tuple(middle), (self.canvas[1], self.canvas[0])).finer(ZOOM)

    def draw(self, t: float) -> np.ndarray:
        """The scene as the camera's channels see it without air and telescope, ZOOM times finer; no detail finer than the
        frame's pixels can show."""
        img = np.ascontiguousarray(self.scene.picture(t, self.look(t)) * self.gains, np.float32)
        flare = np.float32(self.shot.flare)
        if flare:
            h, w = img.shape[:2]
            small = cv2.resize(img, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
            wide = cv2.GaussianBlur(small, (0, 0), 7.0 / self.shot.scale * ZOOM / 8,
                                    borderType=cv2.BORDER_REFLECT if self.scene.surface else cv2.BORDER_CONSTANT)
            img = (1 - flare) * img + flare * cv2.resize(wide, (w, h), interpolation=cv2.INTER_LINEAR)
        return smooth_to(img, 0.5 / ZOOM)

    def make(self, i: int, before: np.ndarray, after: np.ndarray, mix: float) -> tuple:
        """(the numbers of frame i, strehl, where the middle of the true picture is, the air's shifts at the coarse places).
        before, after: drawings."""
        shot, air = self.shot, self.air
        w, h = shot.size
        t = self.times[i] - self.first
        moments = [t + self.exposure * (m + 0.5) / shot.moments for m in range(shot.moments)]
        img = before if mix == 0 else cv2.addWeighted(before, 1 - mix, after, mix, 0)
        for flash in shot.flashes:
            img = self.lit(img, flash, float(np.mean(moments)))
        shift = np.mean([air.shift(m, self.nodes.field) for m in moments], axis=0)
        bent = seeing.bend(img, self.nodes.dense(shift), ZOOM, tuple(self.xy[i] - (np.array(self.canvas) - 1) / 2))
        top = shot.sensor.level
        light, strehl = self.blur.apply(bent, moments, None if self.scene.surface else self.blur.active(bent, 0.03 * top))
        if self.light[i] < 1:
            light = light * np.float32(self.light[i]) + np.float32(0.01 * top * (1 - self.light[i]))
        r = np.random.Generator(np.random.SFC64([shot.seed, 7, i]))
        what = self.broken.get(i)
        if what == "streak":  # a satellite
            y0, y1 = r.uniform(0, h, 2)
            line = np.zeros((h, w), np.uint8)
            cv2.line(line, (0, int(y0)), (w, int(y1)), 255, 2, cv2.LINE_AA)
            add = line.astype(np.float32) / 255 * 0.6
            light = light + (add[..., None] if light.ndim == 3 else add)
        data = self.chip.expose(light, self.point.corner[i], r)
        if what == "torn":  # the rest of the frame came too late
            row = int(r.uniform(0.25, 0.75) * h)
            data[row:] = np.roll(data[row:], int(r.integers(12, 60)) * 2, axis=1)
        return data, strehl, *self.moved(i)

    def lit(self, img: np.ndarray, flash: Flash, t: float) -> np.ndarray:
        """The scene (a drawing, ZOOM times finer) with the light of an impact at this moment."""
        now = flash.light(t)
        if now < 1e-4:
            return img
        shot = self.shot
        middle = (np.array(self.canvas) - 1) / 2 + self.scene_offset + np.array([flash.x, flash.y]) / shot.scale
        x, y = (middle + 0.5) * ZOOM - 0.5
        top = np.percentile(img[::8, ::8].reshape(-1, self.channels), 90, axis=0) if self.channels == 3 \
            else np.percentile(img[::8, ::8], 90)
        light = flash.peak * now * 1.133 * (shot.seeing / shot.scale * ZOOM) ** 2  # all of it, in pixels as bright as the disk
        sigma = 0.6 * ZOOM
        r = int(4 * sigma) + 1
        x0, y0 = int(round(x)) - r, int(round(y)) - r
        yy, xx = np.mgrid[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
        spot = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
        spot = (spot * light / spot.sum()).astype(np.float32)
        img = img.copy()
        img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1] += spot[..., None] * top.astype(np.float32) if self.channels == 3 \
            else spot * np.float32(top)
        return img

    def moved(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(where the middle of the true picture is seen in frame i, how far the air moves the coarse places), px."""
        t = self.times[i] - self.first
        places = np.concatenate([self.coarse.field.reshape(-1, 2), (self.xy[i] - self.middle)[None]])
        moments = [t + self.exposure * (m + 0.5) / self.shot.moments for m in range(self.shot.moments)]
        shift = np.mean([self.air.shift(m, places) for m in moments], axis=0)
        return self.xy[i] + shift[-1], shift[:-1].reshape(self.coarse.field.shape)


_worker: tuple | None = None  # in a working process: (Frames, the shared drawings, their memory)


def _begin_work(shot: Shot, names: list[str], shape: tuple) -> None:
    global _worker
    cv2.setNumThreads(1)
    memory = [shared_memory.SharedMemory(name=n) for n in names]
    _worker = Frames(shot), [np.ndarray(shape, np.float32, m.buf) for m in memory], memory


def _work(i: int, a: int, b: int, mix: float) -> tuple:
    frames, slots, _ = _worker
    return frames.make(i, slots[a], slots[b], mix)


@contextlib.contextmanager
def _one_thread_each():
    """For the processes started inside: their matrix products do not start threads of their own."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def make_recording(shot: Shot, folder: Path, job: Job | None = None, workers: int = WORKERS, quick: bool = False,
                   about: dict | None = None) -> list[dict]:
    """Write the shot's files into folder (made if needed). A dict for each file: "ser", "truth", "json" (names), "frames",
    "time".
    workers: processes (1: everything in this one). quick: only the first 200 frames. about: goes into the truth's JSON."""
    job = job or Job()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if quick:
        shot = _shorter(shot, 200)
    many = workers > 1
    frames = Frames(shot, screens=not many)
    drawings = None
    writer = _Writer(frames, folder, about or {})
    job.step(0.0, "Drawing the scene")
    try:
        with ThreadPoolExecutor(2 if many else 1) as artists, _one_thread_each():
            drawings = Drawings(frames, artists, many)
            if not many:
                for i, t in enumerate(frames.times):
                    k, mix = drawings.number(t)
                    a, b = drawings.ready(k), drawings.ready(k + 1)
                    writer.add(i, *frames.make(i, drawings.slots[a], drawings.slots[b], mix))
                    job.step(0.95 * i / frames.n, "Making frames")
            else:
                with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _begin_work,
                                         (shot, [m.name for m in drawings.memory], frames.scene_shape)) as pool:
                    try:
                        _run(frames, drawings, pool, writer, job, 3 * workers)
                    except BaseException:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
            writer.finish()
    finally:
        if drawings is not None:
            drawings.close()
        writer.clean_up()
    return writer.made


def _run(frames: Frames, drawings: Drawings, pool: ProcessPoolExecutor, writer: _Writer, job: Job, ahead: int) -> None:
    waiting: deque = deque()  # (frame, drawing, result)

    def take() -> None:
        i, _, result = waiting.popleft()
        writer.add(i, *result.result())
        job.step(0.95 * (i + 1) / frames.n, "Making frames")

    for i, t in enumerate(frames.times):
        k, mix = drawings.number(t)
        # (a slot is drawn over only when no frame needs the old drawing any more: k + 2 is begun now)
        while waiting and (len(waiting) >= ahead or waiting[0][1] <= k + 2 - drawings.SLOTS):
            take()
        a, b = drawings.ready(k), drawings.ready(k + 1)
        waiting.append((i, k, pool.submit(_work, i, a, b, mix)))
    while waiting:
        take()


class _Writer:
    """Takes the finished frames in their order and writes the files, with the imager's own code."""

    def __init__(self, frames: Frames, folder: Path, about: dict) -> None:
        self.f, self.folder, self.about = frames, folder, about
        shot = frames.shot
        self.camera = _Camera(shot.sensor, frames.channels == 3)
        self.truths = Truths(shot, frames.scene, frames.geometry, frames.waves, frames.channels, frames.gains)
        part = np.zeros(frames.n, int)
        if shot.segment_s:
            part = np.minimum(((frames.times - frames.first) / shot.segment_s).astype(int),
                              max(0, int(round(shot.seconds / shot.segment_s)) - 1))
        self.part = part
        self.file: RecordingFile | None = None
        self.table: list = []
        self.made: list[dict] = []
        self.previous: np.ndarray | None = None

    def add(self, i: int, data: np.ndarray, strehl: float, xy: np.ndarray, moved: np.ndarray) -> None:
        f, shot = self.f, self.f.shot
        if self.file is not None and self.part[i] != self.part[i - 1]:
            self.finish()
        if f.broken.get(i) == "doubled" and self.previous is not None:
            data = self.previous
        self.previous = data
        corner = f.point.corner[i]
        roi = Roi(int(corner[0]), int(corner[1]), *shot.size)
        stamp = f.times[i] + f.exposure  # (the frame is there when the exposure is over)
        meta = {}
        if not f.scene.surface:
            disk = locate_disk(data, coarse=256)
            if disk is not None and disk.fill < 0.5:
                meta = {"object": (roi.x + disk.cx, roi.y + disk.cy), "disk_r": disk.radius}
        bayer = shift_bayer(shot.sensor.bayer, roi.x, roi.y) if f.channels == 3 else None
        frame = Frame(data, roi, bayer, stamp, i + 1, int(shot.exposure_ms * 1000), shot.sensor.gain,
                      16 if data.dtype == np.uint16 else 8, meta)
        if self.file is None:
            self.file = RecordingFile(_spec(shot, self.folder), self.camera, frame, data, stamp, f.first)
        self.file.write(frame, data, stamp)
        self.table.append((f.times[i] + f.exposure / 2, *xy, strehl, f.light[i], f.kind[i], moved))
        self.number = int(self.part[i])

    def finish(self) -> None:
        file, table = self.file, self.table
        self.file, self.table = None, []
        self.made.append(_finish(file, self.f, self.number, table, self.folder, self.truths, self.about))

    def clean_up(self) -> None:
        if self.file is not None:
            self.file.abort()
        shutil.rmtree(self.folder / ".work", ignore_errors=True)


def _shorter(shot: Shot, frames: int) -> Shot:
    if shot.segment_s:  # two short files
        return replace(shot, seconds=2 * frames / shot.fps, segment_s=frames / shot.fps)
    return replace(shot, seconds=min(shot.seconds, frames / shot.fps))


class _OnePlane:
    """A planet through one filter."""

    channels = 1

    def __init__(self, scene, plane: int) -> None:
        self.scene, self.plane, self.surface = scene, plane, scene.surface

    def picture(self, t: float, look: Look) -> np.ndarray:
        return self.scene.picture(t, look)[..., self.plane].copy()

    def view(self, t: float):
        return self.scene.view(t)


class _ThreePlanes:
    """The grey Moon with a colour camera."""

    channels = 3

    def __init__(self, scene) -> None:
        self.scene, self.surface = scene, scene.surface

    def picture(self, t: float, look: Look) -> np.ndarray:
        return np.repeat(self.scene.picture(t, look)[..., None], 3, axis=2)

    def view(self, t: float):
        return self.scene.view(t)


def _broken_frames(shot: Shot, n: int) -> dict[int, str]:
    rng = np.random.default_rng([shot.seed, 8])
    at = rng.choice(np.arange(5, n - 5), 24, replace=False)
    return {int(i): k for i, k in zip(at, ["torn"] * 10 + ["doubled"] * 10 + ["streak"] * 4)}


def _spec(shot: Shot, folder: Path) -> RecordSpec:
    d = shot.telescope.aperture * 1000
    focal = 206.265 * shot.sensor.pixel_um / shot.scale
    return RecordSpec(out_dir=str(folder / ".work"), target=shot.target, tag=shot.tag, max_frames=None,
                      telescope=f"{d:.0f} mm, simulated",
                      aperture_mm=d, focal_mm=round(focal, 1), body=shot.key, segment_s=shot.segment_s)


def _finish(file: RecordingFile, frames: Frames, part: int, table: list, folder: Path, truths: Truths, about: dict) -> dict:
    """The imager's lines about this file, the three files moved to `folder`, and the truth beside them."""
    shot, geometry, air, coarse = frames.shot, frames.geometry, frames.air, frames.coarse
    first, last = file.first, file.last
    file.settings |= north_lines(Orientation(geometry.px_to_sky(first), "calibration", first), geometry, first, last)
    rng = np.random.default_rng([shot.seed, 9, part])
    if shot.seeing > 0:  # (as the imager measures it: not exactly)
        file.settings |= {"Seeing_arcsec": f"{shot.seeing * rng.uniform(0.92, 1.1):.2f}",
                          "SeeingBest_arcsec": f"{shot.seeing * rng.uniform(0.7, 0.85):.2f}"}
    if shot.dropped:
        file.lost = int(round(shot.dropped * file.frames))
    res = file.finish(None, part + 1 if shot.segment_s else None)
    if res.error:
        raise OSError(res.error)
    names = {}
    for suffix in (".ser", ".csv", ".txt"):
        src = res.path.with_suffix(suffix)
        src.replace(folder / src.name)
        names[suffix] = src.name
    stem = res.path.stem
    cols = list(zip(*table))
    kind = np.array(cols[5], np.int8)
    time = np.array(cols[0])
    mid = float((time[0] + time[-1]) / 2)
    perfect, diffraction, outline = truths.at(mid)
    np.savez(folder / f"{stem}.truth.npz", perfect=perfect, diffraction=diffraction, enlarge=ZOOM, time=time,
             x=np.array(cols[1], np.float32), y=np.array(cols[2], np.float32), strehl=np.array(cols[3], np.float32),
             light=np.array(cols[4], np.float32), kind=kind, shift=np.array(cols[6], np.float32),
             shift_x=(coarse.field[0, :, 0] + (shot.size[0] - 1) / 2).astype(np.float32),
             shift_y=(coarse.field[:, 0, 1] + (shot.size[1] - 1) / 2).astype(np.float32))
    good = np.array(cols[3])[kind == 0]
    up = geometry.zenith_on_picture(mid)
    info = {"version": VERSION, "ser": names[".ser"], "frames": len(time), "time": mid, "first": float(time[0]),
            "last": float(time[-1]),
            "times_in_the_file": "the end of each exposure, as the imager writes them; those here: its middle",
            "scale": shot.scale, "enlarge": ZOOM, "outline": None if outline is None else asdict(outline),
            "surface": truths.scene.surface, "empty": bool(getattr(truths.scene, "plain", False)), "black": shot.sensor.black,
            "channel_gain": np.atleast_1d(truths.gains).tolist(),
            "north_deg": north_angle_of(geometry.px_to_sky(mid)),
            "north_first_deg": north_angle_of(geometry.px_to_sky(float(time[0]))),
            "north_last_deg": north_angle_of(geometry.px_to_sky(float(time[-1]))),
            "zenith_deg": math.degrees(math.atan2(up[0], -up[1])) % 360, "altitude_deg": geometry.altitude(mid),
            "strehl": {"median": float(np.median(good)), "best 10 %": float(np.percentile(good, 90))} if len(good) else None,
            "kinds": {k: int((kind == i).sum()) for i, k in enumerate(KINDS)}, "air": air.to_json(),
            "waves": [asdict(w) for w in truths.waves],
            "shot": {k: v for k, v in asdict(shot).items() if k not in ("scene", "layers", "telescope")}} | about
    (folder / f"{stem}.truth.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return {"ser": names[".ser"], "truth": f"{stem}.truth.npz", "json": f"{stem}.truth.json", "frames": len(time), "time": mid}


@dataclass
class Truths:
    """The true pictures of a shot at any moment."""

    shot: Shot
    scene: object
    geometry: Geometry
    waves: list
    channels: int
    gains: np.ndarray

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, Outline | None]:
        """(what is there, the same through a perfect telescope, the outline in px of the recording)."""
        shot = self.shot
        w, h = shot.size
        margin = 0
        if self.scene.surface:  # what the drifting frame saw, too
            margin = 40
        w, h = w + 2 * margin, h + 2 * margin
        middle = np.array([(w - 1) / 2, (h - 1) / 2])
        m = self.geometry.px_to_sky(t) * shot.scale
        if self.scene.surface:
            middle = middle - np.linalg.inv(m) @ np.array(shot.offset)
        look = Look(m, tuple(middle), (h, w))
        # drawn finer still, so that edges are where they are and not on the nearest pixel
        fine = look.finer(ZOOM * 2)
        img = self.scene.picture(t, fine).astype(np.float32)
        img = cv2.resize(img, (w * ZOOM, h * ZOOM), interpolation=cv2.INTER_AREA) * self.gains
        out = through_perfect_telescope(img, shot, self.waves, self.channels, shot.scale / ZOOM)
        return img.astype(np.float32), out, None if self.scene.surface else outline_of(self.scene.view(t), m, middle)


def through_perfect_telescope(img: np.ndarray, shot: Shot, waves: list, channels: int, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    n = cv2.getOptimalDFTSize(max(h, w) + 64)
    planes = []
    for c, p in enumerate(cv2.split(img)):
        kernel = sum(wv.weight * seeing.perfect_psf(shot.telescope, wv.nm, scale,
                                                    n) for wv in waves if wv.channel == c).astype(np.float32)
        y, x = (n - h) // 2, (n - w) // 2
        big = cv2.copyMakeBorder(p, y, n - h - y, x, n - w - x, cv2.BORDER_REFLECT)
        s = cv2.mulSpectrums(cv2.dft(big), kernel, 0)
        planes.append(cv2.dft(s, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)[y:y + h, x:x + w])
    return cv2.merge(planes) if channels > 1 else planes[0].copy()


def outline_of(bv, px_to_sky: np.ndarray, centre) -> Outline:
    """The body's outline on a picture: px_to_sky in arcsec per px."""
    inv = np.linalg.inv(px_to_sky)
    pole = inv @ bv.pole_sky()[:2]
    scale = math.sqrt(abs(float(np.linalg.det(px_to_sky))))
    return Outline(float(centre[0]), float(centre[1]), bv.radius_arcsec / scale, bv.polar_diameter_arcsec / bv.diameter_arcsec,
                   math.degrees(math.atan2(pole[0], -pole[1])) % 360, bool(np.linalg.det(px_to_sky) < 0))

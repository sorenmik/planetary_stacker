"""Z2, "Try it": a small simulated night, so that somebody without recordings can see what the program does.

    folder = make_night(job=job)      # in the user's own folder, about 280 MB; what is there already is kept
    planetary-stacker try [FOLDER]    # the same from the command line

It is the evening of 13 September 2021 with everything drawn: the half Moon as a mosaic of overlapping pictures, one of them
behind a cloud and recorded again; Jupiter every six minutes for an hour, with the Great Red Spot in the middle, Io and its
shadow in front, and one recording spoilt by clouds; Saturn at the end. The imager's own code draws the planets where they were
that evening and writes the files, so they are like real ones: the .ser, the frame log (.csv) and the settings (.txt).

This is no measuring instrument (that is the bench, which works out the waves in the air and needs minutes for one
recording). The air is imitated: every frame is blurred more or less, not the same everywhere, and bent a little; then come the
camera's colour filters, its noise and its 8 bits. The blur is that of a telescope with a short exposure through the air (Fried,
"Optical resolution through a randomly inhomogeneous medium for very long and very short exposures", JOSA 56, 1372, 1966).

Nothing is ever deleted here but the unfinished file of a recording that was stopped.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import cv2
import numpy as np

from . import report
from .jobs import Job, Stopped

NAME = "Simulated night"  # the folder
SIZE_MB, TILES, JUPITERS = 280, 7, 10  # for the texts (the tests compare them with what is made)
README = "What is this.txt"
WORK = ".being-made"  # inside it, while it is made
SPARE = 300e6  # bytes that must stay free on the disk
MOST_WORKERS = 4

MEASURED_NM = 500.0  # the wavelength the seeing is given for
COLOURS_NM = (620.0, 535.0, 460.0)
LEVELS = (0.65, 1.0, 1.4, 1.95)  # how bad the air can be in a frame, as a part of the recording's seeing
NOISE_SEED = 2021


@dataclass(frozen=True)
class Scope:
    """What it was "taken" with."""

    camera: str
    telescope: str
    aperture_mm: float
    obstruction: float
    focal_mm: float
    pixel_um: float
    bayer: str  # "": a mono camera
    gain: int
    full: float  # electrons at the brightest value of a pixel
    read: float  # noise of reading, electrons

    @property
    def scale(self) -> float:
        """Arcseconds per pixel."""
        return 206.265 * self.pixel_um / self.focal_mm


PLANETS = Scope("ZWO ASI462MC", "Newton 250/1200, Barlow", 250, 0.25, 2650, 2.9, "RGGB", 180, 5200.0, 2.0)
MOON = Scope("ZWO ASI120MM", "Refractor 80/450", 80, 0.0, 450, 3.75, "", 20, 6500.0, 5.0)


@dataclass(frozen=True)
class Shot:
    """One recording."""

    body: str  # "jupiter" | "saturn" | "moon"
    start: float  # UTC, seconds
    frames: int
    fps: float
    size: tuple[int, int]  # width, height
    seeing: float  # arcseconds
    light: float = 1.0  # how much of it comes through the clouds, on average
    scope: Scope = PLANETS
    number: int = 0  # of its series, from 1
    of: int = 0
    tile: int = -1  # of the Moon's mosaic

    @property
    def target(self) -> str:
        return self.body.capitalize()

    def time(self, k: int) -> float:
        return self.start + k / self.fps

    @property
    def middle(self) -> float:
        return (self.time(0) + self.time(self.frames - 1)) / 2

    @property
    def bytes(self) -> int:
        """Of the .ser file: a header, the frames, a time for each."""
        return 178 + self.frames * (self.size[0] * self.size[1] + 8)

    def path(self, root: Path) -> Path:
        """Where the imager would have put it."""
        from planetary_imager.capture.naming import safe, winjupos_stem
        day = datetime.fromtimestamp(self.start, timezone.utc).strftime("%Y-%m-%d")
        return root / safe(self.target) / day / f"{winjupos_stem(self.target, self.middle, self.tag)}.ser"

    @property
    def tag(self) -> str:
        if self.tile < 0:
            return ""
        t = moon_plan().tiles[self.tile]
        return f"mosaic-r{t.row:02d}c{t.col:02d}"

    def there(self, root: Path) -> bool:
        p = self.path(root)
        try:
            return p.stat().st_size == self.bytes and p.with_suffix(".txt").is_file() and p.with_suffix(".csv").is_file()
        except OSError:
            return False


def _utc(hour: int, minute: int, second: float = 0.0) -> float:
    return datetime(2021, 9, 13, hour, minute, tzinfo=timezone.utc).timestamp() + second


SPOT_L2 = 3.0  # the Great Red Spot's longitude (System II) in that month
JUPITER_START, JUPITER_EVERY_S = _utc(20, 33), 360.0
JUPITER_SEEING = (1.35, 1.25, 1.1, 1.3, 1.0, 1.15, 1.4, 1.25, 1.1, 1.3)  # one for each recording
CLOUDED = 6  # that one of them (from 0) is behind clouds
SATURN_START = _utc(21, 48)
MOON_START, MOON_EVERY_S = _utc(19, 24), 50.0
TILE = (480, 360)
MOON_AGAIN = 2  # the tile that is behind a cloud the first time


def _once(make):
    """Worked out the first time it is asked for, and kept. The threads that ask meanwhile wait for it."""
    lock, kept = threading.Lock(), []

    @wraps(make)
    def get():
        with lock:
            if not kept:
                kept.append(make())
            return kept[0]
    get.forget = kept.clear
    return get


@_once
def moon_plan():
    """The mosaic's tiles, planned by the imager for that evening's Moon."""
    from planetary_imager.control.mosaic import plan_mosaic
    from planetary_imager.imaging.moon import moon_phase
    phase = moon_phase(datetime.fromtimestamp(MOON_START, timezone.utc))
    return plan_mosaic(phase.diameter_arcsec, MOON.scale, *TILE, 0.2, phase, limb_margin=0.05)


@_once
def shots() -> tuple[Shot, ...]:
    """Every recording of the night, in the order of time."""
    tiles = moon_plan().tiles
    order = [*range(len(tiles)), MOON_AGAIN]  # (taken again at the end, as the imager does)
    moon = [Shot("moon", MOON_START + k * MOON_EVERY_S, 60, 6.0, TILE, 1.5 + 0.2 * math.sin(2.0 * k),
                 0.3 if i == MOON_AGAIN and k < len(tiles) else 1.0, MOON, i + 1, len(tiles), i) for k, i in enumerate(order)]
    n = len(JUPITER_SEEING)
    jupiter = [Shot("jupiter", JUPITER_START + k * JUPITER_EVERY_S, 320, 8.0, (248, 232), s, 0.3 if k == CLOUDED else 1.0,
                    number=k + 1, of=n) for k, s in enumerate(JUPITER_SEEING)]
    saturn = [Shot("saturn", SATURN_START, 420, 6.0, (300, 176), 1.1)]
    return (*moon, *jupiter, *saturn)


# ------------------------------------------------------------------ the folder


def night_folder(where: str | Path | None = None) -> Path:
    """The night's own folder inside `where` (None: the user's folder of this program, where the settings are too)."""
    return (Path(where).expanduser().absolute() if where else report.user_dir()) / NAME


def _tiles_file(root: Path) -> Path:
    stamp = datetime.fromtimestamp(MOON_START - 20, timezone.utc).strftime("%Y%m%d-%H%M%S")
    return shots()[0].path(root).with_name(f"mosaic-{stamp}-tiles.json")


def ready(where: str | Path | None = None) -> bool:
    """Everything is there: it can be opened at once."""
    root = night_folder(where)
    return root.is_dir() and _tiles_file(root).is_file() and all(s.there(root) for s in shots())


def make_night(where: str | Path | None = None, job: Job | None = None, workers: int | None = None) -> Path:
    """Make the night, or what is missing of it, and return its folder. Stopping leaves the finished recordings; the next time
    goes on from there. Raises OSError with a message for the user when the disk is full or cannot be written."""
    job, root = job or Job(), night_folder(where)
    todo = [s for s in shots() if not s.there(root)]
    job.step(0.0, "Looking for the simulated night")
    if todo:
        need = sum(s.bytes for s in todo)
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise OSError(f"The folder {root} cannot be made: {e.strerror or e}") from e
        free = shutil.disk_usage(root).free
        if free < need + SPARE:
            raise OSError(f"The simulated night needs {need / 1e6:.0f} MB, and there are only {free / 1e6:.0f} MB free on the "
                          f"disk with {root}. Make room and try again.")
        work = root / WORK
        shutil.rmtree(work, ignore_errors=True)  # (left behind by a crash)
        try:
            _make_all(todo, root, work, job, workers)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    if not _tiles_file(root).is_file():
        _write_tiles(root)
    if not (root / README).is_file():
        (root / README).write_text(_about(root), encoding="utf-8")
    job.step(1.0, "The simulated night is ready")
    return root


def _make_all(todo: list[Shot], root: Path, work: Path, job: Job, workers: int | None) -> None:
    from .core.frames import threads
    workers = workers or min(MOST_WORKERS, threads(), max(1, (os.cpu_count() or 4) - 1))
    total, done, lock, over = sum(s.bytes for s in todo), 0, threading.Lock(), threading.Event()
    names = {"moon": "the Moon", "jupiter": "Jupiter", "saturn": "Saturn"}

    def tell(shot: Shot, frames: int) -> None:
        nonlocal done
        if over.is_set() or job.stopped:
            raise Stopped
        with lock:
            done += frames * (shot.size[0] * shot.size[1] + 8)

    with ThreadPoolExecutor(workers, thread_name_prefix="simulate") as pool:
        # (the long ones first, so that all threads are busy until the end)
        jobs = {pool.submit(_make, s, root, work / str(k), tell): s
                for k, s in sorted(enumerate(todo), key=lambda x: -x[1].bytes)}
        left = set(jobs)
        try:
            while left:
                finished, left = wait(left, 0.15, FIRST_COMPLETED)
                for f in finished:
                    f.result()
                busy = {names[jobs[f].body] for f in left if f.running()}
                job.step(0.98 * done / total, "Making a simulated night" + (": " + ", ".join(sorted(busy)) if busy else ""))
        except BaseException:
            over.set()
            pool.shutdown(cancel_futures=True)
            raise


def _about(root: Path) -> str:
    return (f"A simulated night, made by Planetary Stacker to try the program with.\n\n"
            f"Nothing in this folder is a real recording. The planets, their moons and the Moon stand where they were on the\n"
            f"evening of 13 September 2021; the clouds, the air and the camera's noise are made up.\n\n"
            f"Pictures that you make from it are in the folders called \"stacked\" beside the recordings.\n"
            f"Delete the whole folder when you no longer need it ({root}).\n"
            f"\"Try it\" makes it again.\n")


# ------------------------------------------------------------------ what is in front of the telescope


def _mtf(shape: tuple[int, int], scope: Scope, seeing: float, nm: float) -> np.ndarray:
    """How much contrast is left at every spatial frequency (as np.fft.rfft2 orders them): the telescope's opening and one
    short exposure through the air (Fried 1966: without the shift, which the frames get on their own)."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    f = np.hypot(fx, fy) / scope.scale * (180 * 3600 / math.pi)  # cycles per radian
    cut = scope.aperture_mm * 1e-3 / (nm * 1e-9)
    s = np.clip(f / cut, 0.0, 1.0)
    out = 2 / math.pi * (np.arccos(s) - s * np.sqrt(1 - s * s))
    if scope.obstruction:
        e = scope.obstruction
        out = _annulus(s, e)
    r0 = 0.98 * MEASURED_NM * 1e-9 / (seeing * math.pi / 180 / 3600) * (nm / MEASURED_NM) ** 1.2
    air = np.exp(-3.44 * (nm * 1e-9 * f / r0) ** (5 / 3) * (1 - s ** (1 / 3)))
    return (out * air * np.sinc(fx) * np.sinc(fy)).astype(np.float32)


def _annulus(s: np.ndarray, e: float) -> np.ndarray:
    """Contrast of an opening with a round obstruction of e of its diameter (O'Neill, JOSA 46, 285, 1956)."""
    a = 2 / math.pi * (np.arccos(s) - s * np.sqrt(1 - s * s))
    x = np.clip(s / e, 0.0, 1.0)
    b = 2 * e * e / math.pi * (np.arccos(x) - x * np.sqrt(1 - x * x))
    lo, hi = (1 - e) / 2, (1 + e) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c1 = np.clip((1 + e * e - 4 * s * s) / (2 * e), -1.0, 1.0)
        phi = np.arccos(c1)
        t = np.arctan((1 + e) / (1 - e) * np.tan(phi / 2))
        mid = -2 * e * e + 2 * e / math.pi * np.sin(phi) + (1 + e * e) / math.pi * phi - 2 * (1 - e * e) / math.pi * t
    c = np.where(s <= lo, -2 * e * e, np.where(s < hi, np.nan_to_num(mid), 0.0))
    return np.clip((a + b + c) / (1 - e * e), 0.0, 1.0)


@_once
def _clouds_of_jupiter() -> np.ndarray:
    """Small clouds that the imager's drawing does not have: brightness (mean 1) on a map 1024 x 512, longitude System II.
    Noise, drawn out along the belts and stirred by other noise; brighter ovals in the south, dark bars in the north."""
    h, w = 512, 1024
    rng = np.random.default_rng(NOISE_SEED)

    def noise(rows: int, cols: int, octaves: int = 4) -> np.ndarray:
        out = np.zeros((h, w + 32), np.float32)
        for o in range(octaves):
            n = rng.standard_normal((rows << o, cols << o)).astype(np.float32)
            n = np.hstack([n, n[:, :max(4, (cols << o) * 32 // w + 3)]])  # (it goes on around the globe)
            big = cv2.resize(n, None, fx=w / (cols << o), fy=h / (rows << o), interpolation=cv2.INTER_CUBIC)
            out += big[:h, :w + 32] * 0.6 ** o
        return out[:, :w] / 1.3

    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    lat, lon = 90 - (y + 0.5) * 180 / h, (x + 0.5) * 360 / w
    sway_x, sway_y = noise(24, 24, 3) * 13, noise(24, 40, 3) * 3.5
    streaks = cv2.remap(noise(60, 36, 3), x + sway_x, y + sway_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    belt = np.exp(-((np.abs(lat + 1) - 13) / 7) ** 2)  # the two broad belts are the most disturbed places
    out = 1 + (0.045 + 0.05 * belt) * streaks

    def spot(at_lat: float, at_lon: float, high: float, wide: float, by: float) -> None:
        d = (lon - at_lon + 180) % 360 - 180
        out[:] *= 1 + by * np.exp(-(((lat - at_lat) / high) ** 2 + (d / wide) ** 2) ** 1.5)

    for k in range(8):  # white ovals
        spot(-33.5 + rng.normal(0, 0.6), (k * 45 + rng.normal(0, 9) + 20) % 360, 1.7, 2.9, 0.16)
    for at in (341, 18, 39, 130, 215, 290):  # dark bars in the northern belt
        spot(15.5 + rng.normal(0, 0.8), at, 1.1, 3.6, -0.24)
    for k in range(12):  # what the Great Red Spot leaves behind it
        spot(-15.5 + rng.normal(0, 2.0), SPOT_L2 + 14 + 3.4 * k + rng.normal(0, 1), 1.3, 2.2, 0.17 * (-1) ** k)
    return out


def _planet(shot: Shot, t: float, turned: float) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The planet at time t without any blur, red-green-blue, brightest value about 1; and its middle and radius in pixels."""
    from planetary_imager.bodies.ephemeris import view
    from planetary_imager.bodies.moons import satellites
    from planetary_imager.bodies.render import render
    from planetary_imager.control.field import manual_px_to_sky

    from .geometry.planet import PlanetView, outline_for
    w, h = shot.size
    centre = ((w - 1) / 2, (h - 1) / 2)
    bv = view(shot.body, datetime.fromtimestamp(t, timezone.utc))
    to_sky = manual_px_to_sky(turned, False) * shot.scope.scale
    img = render(bv, to_sky, centre, (h, w), satellites(bv), SPOT_L2, True, supersample=2)[..., ::-1].astype(np.float32)
    if shot.body == "jupiter":
        outline = replace(outline_for("jupiter", t, shot.scope.scale, turned), cx=centre[0], cy=centre[1])
        lon, lat = PlanetView.for_time("jupiter", t, outline, "II").lonlat(*np.meshgrid(np.arange(w), np.arange(h)), clamp=True)
        clouds = _clouds_of_jupiter()
        mh, mw = clouds.shape
        img *= cv2.remap(clouds, (lon * mw / 360 - 0.5).astype(np.float32), ((90 - lat) * mh / 180 - 0.5).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
    img = img ** 1.25  # (drawn for the eye: a real one has more contrast before it is brightened)
    return img / float(np.percentile(img, 99.7)), (*centre, bv.radius_arcsec / shot.scope.scale)


def camera_turn(body: str) -> float:
    """Where celestial north is on the picture (degrees, clockwise from up). The camera was turned so that the belts lie nearly
    level."""
    from planetary_imager.bodies.ephemeris import view
    if body == "moon":
        return 0.0
    return round(view(body, datetime.fromtimestamp(JUPITER_START, timezone.utc)).pole_pa + 5.0, 1) % 360


@_once
def _moon() -> tuple[np.ndarray, float, float]:
    """(the whole Moon of that evening without any blur, x and y of its middle); north up, east to the left."""
    from planetary_imager.lunar.ephemeris import moon_view
    from planetary_imager.lunar.render import north_up, render
    from planetary_imager.hardware.sim import scenes

    from .mosaic.moonmap import moon_maps
    plan = moon_plan()
    w, h = plan.tile_w, plan.tile_h
    x = max(abs(t.x) for t in plan.tiles) + w / 2 + 24
    y = max(abs(t.y) for t in plan.tiles) + h / 2 + 24
    shape, middle = (int(2 * y), int(2 * x)), (float(int(x)), float(int(y)))
    when = moon_view(datetime.fromtimestamp(MOON_START, timezone.utc))
    maps = moon_maps()
    if maps is not None:
        big = render(when, maps, north_up(MOON.scale / 2), (2 * middle[0] + 0.5, 2 * middle[1] + 0.5),
                     (2 * shape[0], 2 * shape[1]))
        img = cv2.resize(big, shape[::-1], interpolation=cv2.INTER_AREA)
    else:  # without NASA's maps: the made-up Moon of the imager's simulator (its picture has east on the right)
        from planetary_imager.imaging.moon import moon_phase
        phase = moon_phase(datetime.fromtimestamp(MOON_START, timezone.utc))
        scene = scenes.moon(phase.illuminated, phase.bright_limb_pa_deg, phase.diameter_arcsec)
        k, n = scene.arcsec_per_px / MOON.scale, scene.image.shape[0]
        m = np.array([[k, 0, middle[0] - k * (n - 1) / 2], [0, k, middle[1] - k * (n - 1) / 2]])
        img = cv2.warpAffine(cv2.flip(scene.image, 1), m, shape[::-1], flags=cv2.INTER_AREA)
    img = np.maximum(img, 0).astype(np.float32)
    return img / float(np.percentile(img[img > 0], 99.8)), *middle


# ------------------------------------------------------------------ one recording


def _blurred(img: np.ndarray, scope: Scope, seeing: float) -> list[np.ndarray]:
    """A picture (h, w, colours) or (h, w) through the telescope and air of that seeing, as one picture for each colour."""
    pad = 24
    a = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    a = a[..., None] if a.ndim == 2 else a
    out = []
    for c in range(a.shape[2]):
        nm = COLOURS_NM[c] if a.shape[2] == 3 else 540.0
        f = np.fft.rfft2(a[..., c]) * _mtf(a.shape[:2], scope, seeing, nm)
        out.append(np.maximum(np.fft.irfft2(f, a.shape[:2])[pad:-pad, pad:-pad], 0).astype(np.float32))
    return out


def _smooth_noise(rng: np.random.Generator, size: tuple[int, int], step: float) -> np.ndarray:
    """(h, w) noise of about unit strength that changes over `step` pixels."""
    w, h = size
    small = rng.standard_normal((int(h / step) + 3, int(w / step) + 3), np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * 1.25


class _Wander:
    """A value that wanders around 0 with the given strength and does not change much within `slow` frames."""

    def __init__(self, rng: np.random.Generator, n: int, slow: float, strength: float) -> None:
        a = cv2.GaussianBlur(rng.standard_normal((1, n)).astype(np.float32), (0, 0), sigmaX=slow, sigmaY=1e-3,
                             borderType=cv2.BORDER_REFLECT)[0]
        self.values = (a - a.mean()) / max(float(a.std()), 1e-6) * strength

    def __getitem__(self, k: int) -> float:
        return float(self.values[k])


class _Camera:
    """What the imager's writer asks a camera."""

    def __init__(self, scope: Scope) -> None:
        from planetary_imager.hardware.camera import CameraInfo
        self.info = CameraInfo(scope.camera, 1936, 1096, scope.pixel_um, bool(scope.bayer), scope.bayer or None, 12)
        self.values = {"offset": 10, "gain": scope.gain, "bandwidth": 80, "high_speed": 0, "temperature": 142}
        if scope.bayer:
            self.values |= {"wb_r": 52, "wb_b": 95}

    def controls(self) -> dict:
        return self.values

    def get_control(self, name: str) -> int:
        return self.values[name]


BLACK = 6.0  # the darkest value of the 0..255


def _make(shot: Shot, root: Path, work: Path, tell: Callable[[Shot, int], None]) -> None:
    """Make one recording in `work` and move it to its place. tell: called every few frames; raises Stopped to stop."""
    from planetary_imager.capture.recording import RecordingFile, RecordSpec
    from planetary_imager.control.field import Orientation, manual_px_to_sky, north_lines
    from planetary_imager.hardware.camera import Frame, Roi
    rng = np.random.default_rng([NOISE_SEED, int(shot.start)])
    scope, (w, h), n = shot.scope, shot.size, shot.frames
    turned = camera_turn(shot.body)
    spec = RecordSpec(str(work), shot.target, shot.tag, max_frames=n, telescope=scope.telescope, aperture_mm=scope.aperture_mm,
                      focal_mm=scope.focal_mm, body=shot.body, extra=_extra(shot))
    camera, roi, exposure = _Camera(scope), Roi(600, 400, w, h, 1), round(1e6 / shot.fps * 0.08)
    scenes = _Scenes(shot, turned)
    tell(shot, 0)
    # how the air was: better and worse within a second or two, and a little different across the picture
    bad = np.clip(_Wander(rng, n, 1.0, 0.55).values + _Wander(rng, n, 9.0, 0.35).values + 1.15, 0.0, len(LEVELS) - 1.2)
    shift = 0.33 * (shot.seeing / 1.2) ** (5 / 6) / scope.scale  # px, in each direction, of the whole picture
    drift = _Wander(rng, n, n / 9, 4.0), _Wander(rng, n, n / 9, 3.0)
    veil = _Wander(rng, n, n / 14, 0.45)
    step = max(18.0, 6.0 / scope.scale)  # px over which the air changes
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    file: RecordingFile | None = None
    try:
        for k in range(n):
            at_x, at_y = drift[0][k] + shift * rng.standard_normal(), drift[1][k] + shift * rng.standard_normal()
            bend = 0.55 * shift
            mx = gx - at_x + bend * _smooth_noise(rng, (w, h), step)
            my = gy - at_y + bend * _smooth_noise(rng, (w, h), step)
            img = scenes.seen(k, np.clip(bad[k] + 0.3 * _smooth_noise(rng, (w, h), step), 0, len(LEVELS) - 1), mx, my)
            light = 1.0 if shot.light == 1.0 else float(np.clip(shot.light * math.exp(veil[k]), 0.08, 0.6))
            if light < 1.0:  # a cloud also spreads the light
                img = light * (0.8 * img + 0.2 * cv2.GaussianBlur(img, (0, 0), 14)) + 0.02
            electrons = img * (0.72 * scope.full)
            electrons += np.sqrt(electrons + scope.read ** 2) * rng.standard_normal((h, w), np.float32)
            data = np.clip(electrons * (255 / scope.full) + BLACK + 0.5, 0, 255).astype(np.uint8)
            t = shot.time(k)
            meta = {}
            if shot.body != "moon":
                meta = {"object": (roi.x + scenes.middle[0] + at_x, roi.y + scenes.middle[1] + at_y),
                        "disk_r": scenes.middle[2] * (2.3 if shot.body == "saturn" else 1.0)}
            frame = Frame(data, roi, scope.bayer or None, t, k, exposure, scope.gain, 8, meta)
            if file is None:
                file = RecordingFile(spec, camera, frame, data, t, t)
            file.write(frame, data, t)
            if k % 10 == 9:
                tell(shot, 10)
        file.settings |= north_lines(Orientation(manual_px_to_sky(turned, False), "calibration", shot.start), _Mount(),
                                     shot.start, shot.time(n - 1))
        file.settings |= {"Seeing_arcsec": f"{shot.seeing * rng.uniform(0.95, 1.06):.2f}",
                          "SeeingBest_arcsec": f"{shot.seeing * rng.uniform(0.72, 0.8):.2f}"}
        made = file.finish()
        file = None
        if made.error:
            raise OSError(f"A simulated recording could not be written: {made.error}")
    finally:
        if file is not None:
            file.abort()
    to = shot.path(root)
    to.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".csv", ".txt", ".ser"):  # (the .ser last: when it is there, all of it is)
        os.replace(made.path.with_suffix(suffix), to.with_suffix(suffix))


class _Mount:
    """An equatorial mount, for the imager's lines about north."""

    mount_type = "eq"

    def at(self, _t: float) -> float:
        return 0.0

    def turned_over(self, _first: float, _last: float) -> None:
        """It never goes to the other side of the pier."""


def _extra(shot: Shot) -> dict:
    """Lines of the .txt about a series or a mosaic, as the imager writes them."""
    if shot.tile >= 0:
        return {"MosaicTile": f"{shot.number}/{shot.of}"}
    if shot.of:
        start = datetime.fromtimestamp(JUPITER_START, timezone.utc).isoformat(timespec="milliseconds")
        return {"Sequence": f"{shot.number}/{shot.of}", "SequenceStart_UTC": start,
                "SequenceInterval_s": f"{JUPITER_EVERY_S:g}"}
    return {}


class _Scenes:
    """What the telescope shows during a recording, for every state of the air."""

    def __init__(self, shot: Shot, turned: float) -> None:
        self.shot = shot
        if shot.body == "moon":
            whole, x, y = _moon()
            tile = moon_plan().tiles[shot.tile]
            w, h = shot.size
            pad = 24
            x0, y0 = round(x + tile.x - (w - 1) / 2) - pad, round(y + tile.y - (h - 1) / 2) - pad
            wide = cv2.copyMakeBorder(whole, 2 * pad, 2 * pad, 2 * pad, 2 * pad, cv2.BORDER_CONSTANT)
            sharp = [wide[y0 + 2 * pad:y0 + h + 4 * pad, x0 + 2 * pad:x0 + w + 4 * pad]]
            self.pad, self.middle, self.every = pad, (0.0, 0.0, 0.0), math.inf
        else:
            # a planet turns within a recording: drawn at its beginning, middle and end
            half = (shot.frames - 1) / 2
            drawn = [_planet(shot, shot.time(round(half * i)), turned) for i in range(3)]
            sharp = [_dispersed(d[0], turned, shot.scope.scale) for d in drawn]
            self.pad, self.middle, self.every = 0, drawn[1][1], half
        self.bank = [[_blurred(img, shot.scope, shot.seeing * k) for k in LEVELS] for img in sharp]

    def seen(self, k: int, bad: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
        """(h, w): frame k as the sensor gets it, bent by (mx, my); bad: 0..len(LEVELS) - 1 at every pixel."""
        if self.pad:
            bad = cv2.copyMakeBorder(bad, self.pad, self.pad, self.pad, self.pad, cv2.BORDER_REPLICATE)
        at = 0.0 if math.isinf(self.every) else k / self.every
        i = min(int(at), max(0, len(self.bank) - 2))
        part = at - i
        parts = [(self.bank[i], 1 - part)] + ([(self.bank[i + 1], part)] if part > 0 else [])
        lo, hi = int(bad.min()), int(math.ceil(float(bad.max())))
        shares = [(np.maximum(0.0, 1.0 - np.abs(bad - level)) * np.float32(weight), bank[level])
                  for level in range(lo, hi + 1) for bank, weight in parts]
        # (blended first and bent afterwards: bending is the slow part)
        mixed = [sum(share * colours[c] for share, colours in shares) for c in range(len(shares[0][1]))]
        if len(mixed) == 1:
            out = cv2.remap(mixed[0], mx + self.pad, my + self.pad, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        else:  # through the colour filters: one colour in each pixel (RGGB)
            out = np.empty(mx.shape, np.float32)
            for y, x, colour in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
                out[y::2, x::2] = cv2.remap(mixed[colour], mx[y::2, x::2].copy(), my[y::2, x::2].copy(), cv2.INTER_CUBIC,
                                            borderMode=cv2.BORDER_REPLICATE)
        return np.maximum(out, 0.0, out=out)


def _dispersed(rgb: np.ndarray, turned: float, scale: float) -> np.ndarray:
    """The air is a weak prism: red and blue lie a little apart, along the line to the zenith (here: 30 degrees from north)."""
    a = math.radians(turned + 30)
    out = []
    for c, arcsec in enumerate((-0.28, 0.0, 0.42)):
        m = np.array([[1, 0, arcsec / scale * math.sin(a)], [0, 1, -arcsec / scale * math.cos(a)]], np.float32)
        out.append(cv2.warpAffine(rgb[..., c], m, rgb.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return np.maximum(cv2.merge(out), 0)


def _write_tiles(root: Path) -> None:
    """The mosaic's list of tiles, as the imager writes it."""
    plan = moon_plan()
    last = {s.tile: s for s in shots() if s.tile >= 0}  # (a tile taken again: the later one)
    rng = np.random.default_rng(NOISE_SEED)
    tiles = [asdict(replace(t, status="done", mx=round(t.x + rng.normal(0, 0.6), 2), my=round(t.y + rng.normal(0, 0.6), 2),
                            score=0.9, clear=1.0, file=str(last[t.index].path(root)))) for t in plan.tiles]
    out = {"started_utc": MOON_START - 20, "arcsec_per_px": MOON.scale, "tile_w": plan.tile_w, "tile_h": plan.tile_h,
           "settings": {}, "exposure_us": 13000, "gain": MOON.gain, "brightest_tile": 0, "tiles": tiles, "solved_track": []}
    path = _tiles_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

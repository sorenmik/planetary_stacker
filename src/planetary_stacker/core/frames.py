"""Frames made ready for measuring and stacking: read, cleaned, turned into pictures. And the work shared out over threads."""
from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import cv2
import numpy as np

from ..io.recording import Recording
from ..jobs import Job

# How many threads the core uses. Change it here, or set the environment variable PLANETARY_STACKER_THREADS.
THREADS = min(16, os.cpu_count() or 4)

_DEBAYER = {"RGGB": cv2.COLOR_BayerRGGB2RGB, "BGGR": cv2.COLOR_BayerBGGR2RGB,
            "GRBG": cv2.COLOR_BayerGRBG2RGB, "GBRG": cv2.COLOR_BayerGBRG2RGB}
_SMOOTH = np.array([0.25, 0.5, 0.25], np.float32)


def threads() -> int:
    try:
        return max(1, int(os.environ.get("PLANETARY_STACKER_THREADS", THREADS)))
    except ValueError:
        return THREADS


def free_memory() -> float | None:
    """How many bytes of the computer's memory can be used without swapping: what is free now, or less when the environment
    variable PLANETARY_STACKER_MEMORY_GB says so. None: not known."""
    free = None
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in (
                    "total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "free_extended")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                free = float(status.free)
        else:
            free = float(os.sysconf("SC_AVPHYS_PAGES")) * float(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        free = None
    try:
        limit = float(os.environ["PLANETARY_STACKER_MEMORY_GB"]) * 1e9
        return limit if free is None else min(free, limit)
    except (KeyError, ValueError):
        return free


_cv_lock = threading.Lock()
_cv_alone = [0, 1]  # how many works keep OpenCV on one thread now, and how many threads it had before the first of them


@contextmanager
def one_cv_thread() -> Iterator[None]:
    """OpenCV works on one thread while the program shares out the pictures over its own. Two such works can overlap (an animation
    beside the batch, Live beside a stack): the last one to end gives OpenCV its threads back."""
    with _cv_lock:
        if _cv_alone[0] == 0:
            _cv_alone[1] = cv2.getNumThreads()
        _cv_alone[0] += 1
        cv2.setNumThreads(1)
    try:
        yield
    finally:
        with _cv_lock:
            _cv_alone[0] -= 1
            if _cv_alone[0] == 0:
                cv2.setNumThreads(_cv_alone[1])


def each_frame(items: Iterable, work: Callable, job: Job | None = None, text: str | None = None, total: int | None = None,
               workers: int | None = None) -> Iterator:
    """work(item) for every item on all threads; the results come back in the order of the items, a few at a time.

    Calls job.step as results arrive, so the work stops there when the user stops it. workers: no more threads than this."""
    items = list(items)
    total = total or len(items)
    n = threads() if workers is None else max(1, min(threads(), int(workers)))
    if job is not None:
        job.step(0.0, text)
    if n == 1 or len(items) < 2:
        for k, it in enumerate(items):
            yield work(it)
            if job is not None:
                job.step((k + 1) / total)
        return
    with one_cv_thread():
        pool = ThreadPoolExecutor(n, initializer=lambda: cv2.setNumThreads(1))
        try:
            ahead, pending, k, it = 3 * n, [], 0, iter(items)
            for item in it:
                pending.append(pool.submit(work, item))
                if len(pending) >= ahead:
                    yield pending.pop(0).result()
                    k += 1
                    if job is not None:
                        job.step(k / total)
            for f in pending:
                yield f.result()
                k += 1
                if job is not None:
                    job.step(k / total)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


BRIGHT_SHARE = 0.005  # the object's brightness is what this share of a picture reaches ...
BRIGHT_LEAST = 50  # ... or, for a planet that covers less than that, a part of what this many px of the recording reach.
# On 33 real recordings the share's level was 0.83 to 0.99 of it (planets) and 0.61 to 0.94 (Moon, Sun): there nothing changes
BRIGHT_PART = 0.6
_RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def bright_level(a: np.ndarray, low: float, surface: bool = False, size: float = 1.0) -> float:
    """How bright the object on a picture is. low: how bright the sky is. size: how many px of the recording a px of `a` is wide.

    The share alone would be the sky's noise when a small planet stands in a large frame."""
    v = a.ravel()
    k = int((1 - BRIGHT_SHARE) * (v.size - 1))
    level = float(np.partition(v, k)[k])
    least = max(1, round(BRIGHT_LEAST / size ** 2))
    if surface or least >= v.size - k or level >= low + BRIGHT_PART * (float(v.max()) - low):  # (the last: only quicker)
        return level
    # a px counts no more than the brightest one beside it: a sensor pixel that is always bright stands alone
    v = np.minimum(a, cv2.dilate(a, _RING)).ravel()
    return max(level, low + BRIGHT_PART * (float(np.partition(v, v.size - least)[v.size - least]) - low))


class Some(Recording):
    """Some of the frames of a recording, as a recording of its own. Nothing is copied: the frames are read from the first."""

    def __init__(self, rec: Recording, frames) -> None:
        self.rec, self.frames = rec, np.asarray(frames, np.int64)
        self.path, self.meta, self.notes = rec.path, rec.meta, list(getattr(rec, "notes", None) or [])
        self.said = dict(getattr(rec, "said", None) or {})
        self.width, self.height, self.bayer, self.colour, self.full = rec.width, rec.height, rec.bayer, rec.colour, rec.full
        self.n = len(self.frames)
        self.times = None if rec.times is None else np.asarray(rec.times)[self.frames]
        self.log = {k: np.asarray(v)[self.frames] for k, v in (getattr(rec, "log", None) or {}).items() if len(v) >= rec.n}

    def raw(self, i: int) -> np.ndarray:
        return self.rec.raw(int(self.frames[self._index(i)]))


def cfa_colours(bayer: str) -> np.ndarray:
    """(2, 2) of 0, 1, 2: which of red, green, blue each place of the pattern is."""
    return np.array(["RGB".index(c) for c in bayer.upper()]).reshape(2, 2)


class Source:
    """The frames of a recording as float pictures (1.0 = full scale), with the flat and dark applied and hot pixels repaired.

    Never writes to the recording."""

    def __init__(self, rec: Recording, calibration=None, hot: np.ndarray | None = None) -> None:
        self.rec, self.calibration = rec, calibration
        self.bayer = rec.bayer.upper() if rec.bayer else None
        self.colour = bool(rec.colour)
        self.channels = 3 if (self.colour or self.bayer) else 1
        self.height, self.width = rec.height, rec.width
        self._roi = None
        log = getattr(rec, "log", None) or {}
        if "roi_x" in log and "roi_y" in log and len(log["roi_x"]) >= rec.n:
            self._roi = (np.asarray(log["roi_x"]), np.asarray(log["roi_y"]))
        self.set_hot(hot)

    def set_hot(self, hot: np.ndarray | None) -> None:
        """hot: (k, 2) of y, x: sensor pixels that are always wrong. They are replaced by their neighbours of the same
        colour."""
        self._hot = None
        if hot is None or len(hot) == 0 or self.colour:
            return
        hot = np.asarray(hot, np.int64).reshape(-1, 2)
        step = 2 if self.bayer else 1
        y, x = hot[:, 0], hot[:, 1]
        bad = np.zeros((self.height, self.width), bool)
        bad[y, x] = True
        ny = np.stack([y - step, y + step, y, y])
        nx = np.stack([x, x, x - step, x + step])
        ok = (ny >= 0) & (ny < self.height) & (nx >= 0) & (nx < self.width)
        nyc, nxc = np.clip(ny, 0, self.height - 1), np.clip(nx, 0, self.width - 1)
        ok &= ~bad[nyc, nxc]
        self._hot = (y, x, nyc, nxc, ok.astype(np.float32), np.maximum(ok.sum(0), 1).astype(np.float32), ok.any(0))

    def time(self, i: int) -> float | None:
        t = self.rec.times
        return None if t is None else float(t[i])

    def raw(self, i: int) -> np.ndarray:
        """Frame i as float32, 1.0 = full scale: (h, w) as on the sensor, or (h, w, 3). A new array each time."""
        a = np.asarray(self.rec.raw(i))
        f = a.astype(np.float32)
        f *= np.float32(1.0 / self.rec.full)
        if self.calibration is not None:
            roi = None if self._roi is None else (int(self._roi[0][i]), int(self._roi[1][i]))
            f = np.asarray(self.calibration.apply(f, roi), np.float32)
        if self._hot is not None:
            y, x, ny, nx, ok, count, some = self._hot
            v = (f[ny, nx] * ok).sum(0) / count
            f[y[some], x[some]] = v[some]
        return f

    def frame(self, i: int) -> np.ndarray:
        """Frame i for luma(), planes() and as_float(): the file's own whole numbers when nothing has to be done to them but
        repairing hot pixels (quicker: most frames are only looked at), else as raw() gives it. Not to be written to."""
        a = np.asarray(self.rec.raw(i))
        if self.calibration is not None or a.dtype not in (np.uint8, np.uint16):
            return self.raw(i)
        if self._hot is not None:
            y, x, ny, nx, ok, count, some = self._hot
            a = a.copy()
            v = (a[ny, nx] * ok).sum(0) / count
            a[y[some], x[some]] = np.round(v[some])
        return a

    def part(self, i: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """A piece of frame(i), for work on small places: of a file of plain frames only that piece is read. Not to be written
        to. x0 and y0 even for a colour sensor, so that the piece begins with the same colour."""
        if self.calibration is not None:
            return self.raw(i)[y0:y1, x0:x1]
        whole = np.asarray(self.rec.raw(i))
        a = whole[y0:y1, x0:x1]
        if self._hot is not None:
            y, x, ny, nx, ok, count, some = self._hot
            here = np.nonzero(some & (y >= y0) & (y < y1) & (x >= x0) & (x < x1))[0]
            if len(here):
                a = a.copy()
                v = (whole[ny[:, here], nx[:, here]] * ok[:, here]).sum(0) / count[here]
                a[y[here] - y0, x[here] - x0] = np.round(v) if a.dtype != np.float32 else v
        return a

    def as_float(self, f: np.ndarray, scale: float = 1.0, out: np.ndarray | None = None) -> np.ndarray:
        """What frame() gave as float32, 1.0 = full scale, times `scale`. A new array, or `out` (float32, of the frame's
        shape) filled."""
        if f.dtype == np.float32:
            return np.multiply(f, np.float32(scale), out=out)
        return np.multiply(f, np.float32(scale / self.rec.full), dtype=np.float32, out=out)

    def luma(self, f: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """One brightness picture of the frame's own size, float32, 1.0 = full scale. For a colour sensor every pixel gets a
        quarter red, a half green and a quarter blue, so the pattern of the colour filters is gone. f: from raw() or frame()."""
        whole = f.dtype != np.float32
        if f.ndim == 3:
            return cv2.transform(self.as_float(f) if whole else f, np.full((1, 3), 1 / 3, np.float32))
        if self.bayer:
            across = _SMOOTH * np.float32(1.0 / self.rec.full) if whole else _SMOOTH
            return cv2.sepFilter2D(f, cv2.CV_32F, across, _SMOOTH, dst=out, borderType=cv2.BORDER_REFLECT_101)
        return self.as_float(f, 1.0, out) if whole else f

    def planes(self, f: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """The frame as a picture, times `scale`: (h, w) for a mono camera, (h, w, 3) red, green, blue (colour filters filled in
        between). f: from raw() or frame()."""
        whole = f.dtype != np.float32
        if f.ndim == 3 or not self.bayer:
            return self.as_float(f, scale) if whole or scale != 1.0 else f
        if whole:  # filled in on whole numbers, made larger first so that halves and quarters are not rounded away
            up = max(1, int(65535 // self.rec.full))
            q = f if up == 1 and f.dtype == np.uint16 else cv2.multiply(f, float(up), dtype=cv2.CV_16U)
            to_one = np.float32(scale / (up * self.rec.full))
            return np.multiply(cv2.cvtColor(q, _DEBAYER[self.bayer]), to_one, dtype=np.float32)
        q = np.clip(f * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        return cv2.cvtColor(q, _DEBAYER[self.bayer]).astype(np.float32) * np.float32(scale / 65535.0)

    def colour_masks(self) -> list[np.ndarray]:
        """For a colour sensor, for red, green and blue: (h, w) with 1 where the sensor has a pixel of that colour."""
        c = cfa_colours(self.bayer)
        out = [np.zeros((self.height, self.width), np.float32) for _ in range(3)]
        for dy in (0, 1):
            for dx in (0, 1):
                out[c[dy, dx]][dy::2, dx::2] = 1
        return out


def band(lum: np.ndarray, sigma: float, wide: int) -> np.ndarray:
    """The detail between about 3 x sigma and `wide` pixels: smoothed, minus the average over a square of `wide`."""
    g = cv2.GaussianBlur(lum, (0, 0), sigma) if sigma > 0 else lum
    k = int(wide) | 1
    return g - cv2.blur(g, (k, k), borderType=cv2.BORDER_REFLECT_101)


def noise_gain(bayer: bool, sigma: float, wide: int) -> float:
    """How much of the pixel noise's power is left after luma() and band(): measured on made-up noise."""
    rng = np.random.default_rng(1)
    f = rng.standard_normal((256, 256)).astype(np.float32)
    if bayer:
        f = cv2.sepFilter2D(f, cv2.CV_32F, _SMOOTH, _SMOOTH)
    b = band(f, sigma, wide)
    return float(np.mean(b[32:-32, 32:-32] ** 2))

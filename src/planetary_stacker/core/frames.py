"""Frames made ready for measuring and stacking: read, cleaned, turned into pictures. And the work shared out over threads."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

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


def each_frame(items: Iterable, work: Callable, job: Job | None = None, text: str | None = None, total: int | None = None) -> Iterator:
    """work(item) for every item on all threads; the results come back in the order of the items, a few at a time.

    Calls job.step as results arrive, so the work stops there when the user stops it."""
    items = list(items)
    total = total or len(items)
    n = threads()
    if job is not None:
        job.step(0.0, text)
    if n == 1 or len(items) < 2:
        for k, it in enumerate(items):
            yield work(it)
            if job is not None:
                job.step((k + 1) / total)
        return
    before = cv2.getNumThreads()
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
        cv2.setNumThreads(before)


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
        """hot: (k, 2) of y, x: sensor pixels that are always wrong. They are replaced by their neighbours of the same colour."""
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

    def luma(self, f: np.ndarray) -> np.ndarray:
        """One brightness picture of the frame's own size. For a colour sensor every pixel gets a quarter red, a half green and
        a quarter blue, so the pattern of the colour filters is gone."""
        if f.ndim == 3:
            return cv2.transform(f, np.full((1, 3), 1 / 3, np.float32))
        if self.bayer:
            return cv2.sepFilter2D(f, cv2.CV_32F, _SMOOTH, _SMOOTH, borderType=cv2.BORDER_REFLECT_101)
        return f

    def planes(self, f: np.ndarray) -> np.ndarray:
        """The frame as a picture: (h, w) for a mono camera, (h, w, 3) red, green, blue (colour filters filled in between)."""
        if f.ndim == 3 or not self.bayer:
            return f
        q = np.clip(f * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        return cv2.cvtColor(q, _DEBAYER[self.bayer]).astype(np.float32) * np.float32(1 / 65535.0)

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

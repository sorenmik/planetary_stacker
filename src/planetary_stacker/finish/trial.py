"""Test pictures with a known truth for the finishing, and the scores that say how close a result is to it.

A planet is drawn by the imager, blurred as a telescope and the air would, and given noise twice: two halves, as a stacker hands
them over. This is no simulated recording (the bench makes those): it tests the finishing alone.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import cv2
import numpy as np

from ..model import Meta, Outline, Stack
from .blur import Blur, freq_grid

WHEN = datetime(2026, 1, 10, 22, 0, tzinfo=timezone.utc)  # Jupiter at opposition


def planet(key: str = "jupiter", radius_px: float = 100.0, shape: tuple[int, int] = (300, 320), when: datetime = WHEN,
           level: float = 0.6) -> tuple[np.ndarray, Outline, float]:
    """(truth, outline, arcsec per pixel): the planet drawn sharp, linear, red-green-blue, brightest value `level`. North is
    up."""
    from planetary_imager.bodies.ephemeris import view
    from planetary_imager.bodies.render import render
    bv = view(key, when)
    scale = bv.radius_arcsec / radius_px
    h, w = shape
    cx, cy = (w - 1) / 2 + 3.3, (h - 1) / 2 - 2.7
    px_to_sky = np.array([[-scale, 0.0], [0.0, -scale]])  # east to the left, north up
    bgr = render(bv, px_to_sky, (cx, cy), shape, supersample=3)
    rgb = np.ascontiguousarray(bgr[..., ::-1]).astype(np.float32)
    rgb *= level / float(rgb.max())
    pole = (-bv.pole_pa) % 360  # position angle is counted through east (left here), the outline's angle clockwise
    return rgb, Outline(cx, cy, radius_px, 1.0 - bv.flattening * math.cos(math.radians(bv.sub_obs_lat)) ** 2, pole), scale


def blurred(img: np.ndarray, blur: Blur) -> np.ndarray:
    """The picture as seen through `blur` (each colour through its own)."""
    pad = 32
    out = []
    chans = img[..., None] if img.ndim == 2 else img
    for c in range(chans.shape[2]):
        a = cv2.copyMakeBorder(chans[..., c], pad, pad, pad, pad, cv2.BORDER_REFLECT)
        f = np.fft.rfft2(a) * blur.otf(freq_grid(a.shape), c)
        out.append(np.fft.irfft2(f, s=a.shape)[pad:-pad, pad:-pad].astype(np.float32))
    return out[0] if img.ndim == 2 else np.dstack(out)


def observed(truth: np.ndarray, blur: Blur, noise: float = 0.004, seed: int = 1, outline: Outline | None = None,
             scale: float | None = None, black: float = 0.02, meta: Meta | None = None, shot: float = 0.5) -> Stack:
    """A stack of `truth` as a stacker would hand it over: blurred, on a sky of level `black`, with two halves that each have
    `noise` * sqrt(2) of noise (so the whole has `noise`). shot: how much of the noise grows with the brightness."""
    rng = np.random.default_rng(seed)
    clean = blurred(truth, blur) + black
    sigma = noise * math.sqrt(2) * np.sqrt((1 - shot) + shot * np.clip(clean / max(float(clean.max()), 1e-9), 0, 1) * 2)
    a = (clean + sigma * rng.standard_normal(clean.shape)).astype(np.float32)
    b = (clean + sigma * rng.standard_normal(clean.shape)).astype(np.float32)
    return Stack(image=(a + b) / 2, half_a=a, half_b=b, weight=np.full(clean.shape[:2], 1000, np.float32), frames_used=1000,
                 frames_total=5000, black=black, scale=scale, outline=outline, meta=meta or Meta())


def bands(img: np.ndarray, count: int = 5) -> list[np.ndarray]:
    """The picture split by detail size: differences of Gaussian blurs of 1, 2, 4 ... px; finest first."""
    out, prev = [], img
    for j in range(count):
        nxt = cv2.GaussianBlur(img, (0, 0), 2.0 ** j)
        out.append(prev - nxt)
        prev = nxt
    return out


def inside(outline: Outline, shape: tuple[int, int], lo: float = 0.0, hi: float = 0.9) -> np.ndarray:
    """True where the distance from the centre is lo..hi of the limb's (the outline's own ellipse)."""
    h, w = shape[:2]
    a = math.radians(outline.pole_deg)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = x - outline.cx, y - outline.cy
    along = dx * math.sin(a) - dy * math.cos(a)  # towards the pole
    across = dx * math.cos(a) + dy * math.sin(a)
    rho = np.hypot(across, along / outline.ratio) / outline.radius
    return (rho >= lo) & (rho < hi)


def error_by_size(result: np.ndarray, truth: np.ndarray, where: np.ndarray, count: int = 5) -> list[float]:
    """For each detail size (1, 2, 4 ... px): the error of `result` as a part of the truth's own detail there. 0 is perfect,
    1 as bad as showing nothing. The result may have another brightness: it is fitted first."""
    k = float(np.sum(result[where] * truth[where]) / max(np.sum(result[where] ** 2), 1e-20))
    out = []
    for r, t in zip(bands(result * k, count), bands(truth, count)):
        out.append(float(np.sqrt(np.sum((r - t)[where] ** 2) / max(np.sum(t[where] ** 2), 1e-20))))
    return out


def limb_ringing(result: np.ndarray, truth: np.ndarray, outline: Outline, soften: float = 1.2) -> float:
    """The largest error near the limb (0.9 to 1.15 of the radius), averaged along the limb, as a part of the disk's brightness.
    Rings and rinds run along the limb, so averaging along it keeps them and drops the noise. Compared with the truth blurred
    by `soften` px, as no picture has an edge sharper than its pixels."""
    if result.ndim == 3:
        result, truth = result.mean(axis=2), truth.mean(axis=2)
    where = inside(outline, result.shape, 0.0, 0.85)
    k = float(np.sum(result[where] * truth[where]) / max(np.sum(result[where] ** 2), 1e-20))
    diff = result * k - cv2.GaussianBlur(truth, (0, 0), soften)
    level = float(np.median(truth[inside(outline, result.shape, 0.0, 0.5)]))
    worst = 0.0
    for lo in np.arange(0.90, 1.15, 0.01):
        ring = inside(outline, result.shape, lo, lo + 0.01)
        if ring.sum() > 20:
            worst = max(worst, abs(float(diff[ring].mean())))
    return worst / level

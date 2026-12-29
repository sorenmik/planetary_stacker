"""A noise remover that has learned what is noise. An option that is off (FinishSettings.trained_noise).

It works where the usual one works (finish._denoised): the sharpened picture is split into layers by the size of the detail, and at
each place a layer is multiplied by a number from 0 (it is all noise) to 1 (keep it all). The usual remover takes this number
from one formula, the local strength against the noise measured between the two halves. Here a small network gives it. It is told
the same strengths and some more: those of the finer and the coarser layer at the place, in a narrower and a wider
neighbourhood, whether the pattern has a direction as an edge has, how large the detail is beside the blur and beside the finest
size on which the halves agree.

So it can only take away. It never sees the picture itself, only these numbers, and it has nothing to draw with: a pattern that
is not in the stack cannot appear. What it has learned comes from simulated planets (bench/teach_noise.py).
"""
from __future__ import annotations

import math
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np

from . import wavelets
from .together import together

FILE = Path(__file__).with_name("trained_noise.npz")
LAYERS = 4  # the finest ones; coarser noise is taken out by the sharpening's filter already
FEATURES = 14
ROWS = 400_000  # so many places at a time


def _log(a: np.ndarray, b: np.ndarray, lo: float = -3.0, hi: float = 8.0) -> np.ndarray:
    return np.clip(np.log(cv2.max(a, 1e-30)) - np.log(cv2.max(b, 1e-30)), lo, hi)


def _smaller(a: np.ndarray, step: int) -> np.ndarray:
    return a if step == 1 else cv2.resize(a, (max(1, a.shape[1] // step), max(1, a.shape[0] // step)),
                                         interpolation=cv2.INTER_AREA)


def step_of(level: int) -> int:
    """The number changes slowly in the coarser layers: there it is worked out on every second, or fourth, place."""
    return max(1, 2 ** (level - 1))


def powers(layers: list[np.ndarray]) -> list[np.ndarray]:
    return [wavelets.local_power(v, j) for j, v in enumerate(layers)]


def describe(layers: list[np.ndarray], power: list[np.ndarray], quiet: list[np.ndarray], level: int, blur_px: float,
             detail_px: float, bright: np.ndarray | None = None, surface: bool = False, whole: float | None = None) -> np.ndarray:
    """What the network is told about each place of one layer (one colour): (height, width, FEATURES), on the smaller grid of
    `step_of`. layers: those of the picture, finest first; power: their local strength (`powers`), quiet: that of the noise's
    layers. bright: the same number 0 of the brightness, when this is a layer of the colours. surface: a piece of the Moon.
    whole: the number before the last, when this is only a block of the picture."""
    lay, step = layers[level], step_of(level)
    size = 2.0 ** level
    square = lay * lay
    mine = _log(power[level], quiet[level])
    out = [mine,
           _log(power[level + 1], quiet[level + 1]) if level + 1 < len(layers) else mine,
           _log(power[level - 1], quiet[level - 1]) if level > 0 else mine,
           _log(cv2.GaussianBlur(square, (0, 0), 0.6 * size + 0.3), quiet[level], -5.0),
           _log(cv2.GaussianBlur(square, (0, 0), 4.0 * size + 2.0), quiet[level])]
    # does it run in one direction (an edge, a belt, a ring), or in none?
    gx, gy = cv2.Sobel(lay, cv2.CV_32F, 1, 0), cv2.Sobel(lay, cv2.CV_32F, 0, 1)
    wide = 1.5 * size + 1.0
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), wide) for v in (gx * gx, gy * gy, gx * gy))
    out.append(np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / cv2.max(xx + yy, 1e-30))
    out.append(np.clip(square / cv2.max(quiet[level], 1e-30), 0, 60) ** 0.25)
    out = [_smaller(np.ascontiguousarray(v, np.float32), step) for v in out]
    same = np.ones_like(out[0])
    out += [same * math.log(size / max(blur_px, 0.3)), same * math.log(size / max(detail_px, 0.5)), same * level,
            same * (0.0 if bright is None else 1.0), out[0] if bright is None else bright]
    if whole is None:
        whole = float(np.mean(out[0][out[0] > 0.7])) if (out[0] > 0.7).any() else 0.7
    out += [same * whole, same * float(surface)]
    return np.dstack(out)


class Net:
    """Numbers in, two hidden layers, one number from 0 to 1 out."""

    def __init__(self, middle: np.ndarray, spread: np.ndarray, weights: list[np.ndarray], about: str = "") -> None:
        self.middle, self.spread, self.weights, self.about = middle, spread, weights, about

    def __call__(self, f: np.ndarray) -> np.ndarray:
        rows, out = f.reshape(-1, f.shape[-1]), np.empty(f.shape[0] * f.shape[1], np.float32)
        for i in range(0, len(rows), ROWS):
            x = np.clip((rows[i:i + ROWS] - self.middle) / self.spread, -4, 4).astype(np.float32)
            out[i:i + ROWS] = forward(self.weights, x)[-1][:, 0]
        return out.reshape(f.shape[:2])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, middle=self.middle, spread=self.spread, about=self.about,
                            **{f"w{i}": v.astype(np.float16) for i, v in enumerate(self.weights)})

    @classmethod
    def load(cls, path: Path) -> Net:
        with np.load(path, allow_pickle=False) as d:
            return cls(d["middle"], d["spread"], [d[f"w{i}"].astype(np.float32) for i in range(6)], str(d["about"]))


def forward(w: list[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    a = np.tanh(x @ w[0] + w[1])
    b = np.tanh(a @ w[2] + w[3])
    return [a, b, 1.0 / (1.0 + np.exp(-np.clip(b @ w[4] + w[5], -30, 30)))]


@lru_cache(maxsize=1)
def net() -> Net | None:
    return Net.load(FILE) if FILE.exists() else None


def clean(x: np.ndarray, noise: np.ndarray, amount: float, blur_px: float, detail_px: float, surface: bool = False,
          use: Net | None = None, whole: dict | None = None) -> np.ndarray:
    """x: the sharpened picture (h, w) or (h, w, 3), linear and balanced; noise: the noise alone, treated in the same way.
    amount 1: as learned; 0: nothing is taken out; 2: twice (the kept part squared). whole: what the network is told about
    each layer as a whole. An empty one is filled in; given for the blocks of a large picture, it makes them all alike."""
    use = use or net()
    if amount <= 0 or use is None:
        return x
    parts = [(x, noise)]
    if x.ndim == 3 and x.shape[2] == 3:
        lum, nlum = x.mean(axis=2), noise.mean(axis=2)
        parts = [(lum, nlum)] + [(x[..., c] - lum, noise[..., c] - nlum) for c in range(3)]
    elif x.ndim == 3:
        parts = [(x[..., 0], noise[..., 0])]
    bright: dict[int, np.ndarray] = {}
    whole = {} if whole is None else whole

    def one(v: np.ndarray, n: np.ndarray, part: int) -> np.ndarray:
        lay, rest = wavelets.split(np.ascontiguousarray(v), LAYERS)
        power, quiet = powers(lay), powers(wavelets.split(np.ascontiguousarray(n), LAYERS)[0])
        out = rest.copy()
        for j in range(LAYERS):
            f = describe(lay, power, quiet, j, blur_px, detail_px, bright[j] if part else None, surface, whole.get((part, j)))
            whole[part, j] = float(f[0, 0, -2])
            if not part:
                bright[j] = f[..., 0]
            keep = use(f)
            if amount != 1:
                keep = keep ** amount
            if step_of(j) > 1:
                keep = cv2.resize(keep, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)
            out += lay[j] * np.clip(keep, 0, 1)
        return out
    lum = one(*parts[0], 0)
    if len(parts) == 1:
        return lum.reshape(x.shape)
    return np.dstack([lum + v for v in together([partial(one, *v, k) for k, v in enumerate(parts[1:], 1)])])

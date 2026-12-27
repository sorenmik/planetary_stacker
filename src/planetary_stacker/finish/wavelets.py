"""Six layers of detail, as in RegiStax: the picture split by the size of its detail, about 1, 2, 4, 8, 16 and 32 px.

The "a trous" transform with the B3 spline (Starck & Murtagh, "Astronomical Image and Data Analysis"; Holschneider et al.
1989): the picture is smoothed again and again with the same five weights spread ever wider; a layer is what one smoothing
took away. The layers and the last smooth picture add up to the picture exactly.
"""
from __future__ import annotations

import cv2
import numpy as np

LAYERS = 6
_B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16


def _kernel(level: int) -> np.ndarray:
    step = 2 ** level
    k = np.zeros(4 * step + 1, np.float32)
    k[::step] = _B3
    return k


def split(img: np.ndarray, count: int = LAYERS) -> tuple[list[np.ndarray], np.ndarray]:
    """(layers, rest): layers finest first; sum(layers) + rest is the picture. Works on (h, w) and (h, w, colours)."""
    layers, cur = [], np.asarray(img, np.float32)
    for j in range(count):
        k = _kernel(j)
        border = cv2.BORDER_REFLECT_101 if len(k) < 2 * min(cur.shape[:2]) - 1 else cv2.BORDER_REPLICATE
        nxt = cv2.sepFilter2D(cur, cv2.CV_32F, k, k, borderType=border).reshape(cur.shape)
        layers.append(cur - nxt)
        cur = nxt
    return layers, cur


def response(shape: tuple[int, int], count: int = LAYERS) -> list[np.ndarray]:
    """How much of each pattern each layer holds, in the half-plane layout of numpy.fft.rfft2 for pictures of `shape`:
    count + 1 arrays, the last for the rest. They add up to 1."""
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]
    out, low = [], np.ones((shape[0], shape[1] // 2 + 1), np.float32)
    for j in range(count):
        wy, wx = 2 * np.pi * ky * 2 ** j, 2 * np.pi * kx * 2 ** j
        h = ((6 + 8 * np.cos(wy) + 2 * np.cos(2 * wy)) / 16) * ((6 + 8 * np.cos(wx) + 2 * np.cos(2 * wx)) / 16)
        nxt = (low * h).astype(np.float32)
        out.append(low - nxt)
        low = nxt
    out.append(low)
    return out


def local_power(layer: np.ndarray, level: int) -> np.ndarray:
    """The layer's strength around each pixel (mean square in a neighbourhood that grows with the layer). For the coarser
    layers worked out on a smaller picture: a wide average needs no more."""
    sq = layer * layer
    sigma, step = 1.5 * 2 ** level + 1.0, 2 ** level
    h, w = layer.shape[:2]
    if step > 1 and min(h, w) >= 8 * step:
        small = cv2.resize(sq, (w // step, h // step), interpolation=cv2.INTER_AREA)
        out = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / step), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out = cv2.GaussianBlur(sq, (0, 0), sigma)
    return out.reshape(layer.shape)


def shrink_gain(power: np.ndarray, noise_power: np.ndarray, amount: float) -> np.ndarray:
    """How much of a layer to keep at each place, 0..1: the part of its local strength that is not noise (a Wiener filter by
    neighbourhood, as Lee 1980). amount 1: as measured; 0: keep everything; 2: as if the noise were four times as strong."""
    if amount <= 0:
        return np.ones_like(power)
    return np.clip(1.0 - (amount * amount) * noise_power / np.maximum(power, 1e-30), 0.0, 1.0)

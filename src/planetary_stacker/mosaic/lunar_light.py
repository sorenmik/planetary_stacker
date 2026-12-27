"""The Moon's light for the screen (task L6): the ground near the edge of night lifted, bright craters and rays left as white as
they are.

A curve for the whole picture that shows the dark side of the terminator also turns the white rays grey, as everything above the
dark is pressed together. Here the picture is split instead into the slow light (how high the Sun stands there) and the ground
itself; only the slow light is lifted, and only where it is dim. Shadows inside craters stay black, as they are no slow light,
and so do the night side and the sky. (The idea of lightness and surface apart: Land & McCann 1971, "Lightness and retinex
theory", JOSA 61, 1.)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

SIDE = 900  # px: the slow light is worked out on a picture this large
MIDDLE = 0.6  # of the brightest usual ground: from here on nothing is changed


@dataclass
class LunarLight:
    lift: float = 0.5  # 0: as it is .. 1: the ground at the edge of night nearly as bright as the rest
    calm: float = 0.0  # 0..1: very bright ground (a full Moon's rays) held back a little, its detail kept
    night: float = 0.02  # part of the brightest ground: what is darker as a whole is night and stays dark

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> LunarLight:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def lunar_gain(image: np.ndarray, settings: LunarLight | None = None) -> tuple[np.ndarray, float]:
    """(what to multiply by, on a small picture; how many px of the image one of its px is). For who works on the image in
    pieces."""
    s = settings or LunarLight()
    h, w = image.shape[:2]
    k = max(1, round(max(h, w) / SIDE))
    if k > 1:
        from .large import _small
        small = _small(image, k)
    else:
        small = np.asarray(image, np.float32)
        small = small if small.ndim == 2 else small.mean(axis=2)
    top = float(np.percentile(small[small > 0], 99)) if (small > 0).any() else 1.0
    if s.lift <= 0 and s.calm <= 0 or top <= 0:
        return np.ones(small.shape, np.float32), float(k)
    v = np.maximum(small, 0) / top
    side = min(v.shape)
    fine, wide = max(1.0, side / 200), max(3.0, side / 40)
    # only lit ground counts, so that the light does not seem to fade toward the black sky beside the limb
    near = cv2.GaussianBlur(v, (0, 0), fine)
    lit = np.clip((near - s.night) / (2 * s.night), 0, 1)
    part = cv2.GaussianBlur(lit, (0, 0), wide)
    slow = cv2.GaussianBlur(v * lit, (0, 0), wide) / np.maximum(part, 1e-4)
    slow = np.clip(slow, 1e-4, None)
    log = np.zeros_like(slow)
    dim = slow < MIDDLE
    log[dim] = -0.8 * s.lift * np.log(slow[dim] / MIDDLE)
    log[dim] = np.minimum(log[dim], 1.4 * s.lift)
    # the last ground before the night is lifted less and less, and the night not at all
    log *= cv2.GaussianBlur(np.clip(part / 0.25, 0, 1), (0, 0), fine)
    if s.calm > 0:
        very = np.clip((slow - 0.7) / 0.3, 0, 1)
        log -= 0.25 * s.calm * very * very * (3 - 2 * very)
    return np.exp(cv2.GaussianBlur(log, (0, 0), fine)).astype(np.float32), float(k)


def lunar_light(image: np.ndarray, settings: LunarLight | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """image: a finished picture of the Moon, 0..1, grey or colour (linear pictures work too). Returns the same with the
    terminator lifted. out: where to write it (may be the image itself, may be on the disk)."""
    gain, k = lunar_gain(image, settings)
    h, w = image.shape[:2]
    out = np.empty(image.shape, np.float32) if out is None else out
    gx = (np.arange(w, dtype=np.float32) + 0.5) / k - 0.5
    for y in range(0, h, 1024):
        n = min(1024, h - y)
        gy = (np.arange(y, y + n, dtype=np.float32) + 0.5) / k - 0.5
        g = cv2.remap(gain, np.repeat(gx[None], n, 0), np.repeat(gy[:, None], w, 1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        v = np.asarray(image[y:y + n], np.float32)
        out[y:y + n] = np.minimum(v * (g if v.ndim == 2 else g[..., None]), np.maximum(v, 1.0))
    return out

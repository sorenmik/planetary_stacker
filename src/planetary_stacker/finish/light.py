"""Light: black point from the sky, white point from the object without clipping, gamma, local contrast without halos."""
from __future__ import annotations

import cv2
import numpy as np

# A stack is linear: twice the light, twice the number. A screen wants about gamma 2.2 for a true-to-life brightness, and
# planetary pictures are by custom shown harder than that, nearly as the numbers are (the look of AutoStakkert and RegiStax,
# which do nothing to the tones): belts stand out and the limb darkens visibly. 1.6 lies between and suits both.
GAMMA = 1.6
GAMMA_SURFACE = 1.6


def sky_area(lit: np.ndarray) -> np.ndarray | None:
    """Where the sky's level is measured (a mask): well away from the object. None when the picture has no sky (a surface)."""
    h, w = lit.shape
    far = max(6, int(0.04 * max(h, w)))
    sky = cv2.distanceTransform(1 - lit.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > far  # (px from the object)
    return None if sky.sum() < max(200, 0.02 * sky.size) else sky


def is_flat(lum: np.ndarray, sky: np.ndarray, noise: np.ndarray, lit: np.ndarray) -> bool:
    """Whether the darkest part of a surface is empty sky or full shadow and not ground: its dark end changes by the noise
    alone. (Real pictures of the Moon's edge and of shadows: up to 0.2 % of the bright ground; ground in haze: 1 % and more.)"""
    soft = cv2.GaussianBlur(lum, (0, 0), 2.0)
    low, more, middle = np.percentile(soft[sky], (2, 25, 50))
    bright = float(np.percentile(soft[lit], 99)) - float(middle) if lit.any() else 0.0
    return float(more - low) < 0.003 * bright + 4.0 * float(np.std(cv2.GaussianBlur(noise, (0, 0), 2.0)[sky]))


def below_ground(img: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """A black for ground without any sky or full shadow, of each colour: as far below its darkest part (`dark`, a mask) as half
    the way from there to its middle."""
    low = np.array([np.percentile(img[..., c][dark], 2) for c in range(img.shape[2])], np.float32)
    return np.maximum(low - 0.5 * (np.median(img, axis=(0, 1)) - low), 0.0).astype(np.float32)


def sky_level(img: np.ndarray, lit: np.ndarray) -> np.ndarray | None:
    """The sky's level for each colour: the median well away from the object. None when the picture has no sky (a surface)."""
    sky = sky_area(lit)
    if sky is None:
        return None
    chans = img[..., None] if img.ndim == 2 else img
    return np.array([float(np.median(chans[..., c][sky])) for c in range(chans.shape[2])], np.float32)


def white_level(img: np.ndarray, lit: np.ndarray, headroom: float = 0.92) -> float:
    """The level that becomes white: the brightest small area of the object (single pixels do not count), a little below
    full white so that nothing is clipped."""
    v = img if img.ndim == 2 else cv2.max(cv2.max(img[..., 0], img[..., 1]), img[..., 2])
    v = cv2.GaussianBlur(v, (0, 0), 1.0)
    vals = v[lit] if lit.any() else v.ravel()
    return max(float(np.percentile(vals, 99.97)), 1e-9) / headroom


def gamma_of(asked: float | None, surface: bool) -> float:
    """The gamma of the picture: the one asked for, or the usual one."""
    return float(asked) if asked else (GAMMA_SURFACE if surface else GAMMA)


def tone(img: np.ndarray, white: float, gamma: float) -> np.ndarray:
    """Linear light to screen values 0..1."""
    # (as one colour: OpenCV would take a plain number for the first colour only)
    flat = np.ascontiguousarray(img, np.float32).reshape(np.shape(img)[0], -1)
    part = cv2.min(cv2.max(cv2.multiply(flat, 1.0 / white), 0.0), 1.0)
    return cv2.pow(part, 1.0 / gamma).reshape(np.shape(img))


def _box(a: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(a, cv2.CV_32F, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_smooth(img: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """An edge-keeping blur (He, Sun & Tang 2010, "Guided Image Filtering", the picture guiding itself): flat where the picture
    changes by less than about sqrt(eps), following it across stronger edges, so nothing spills over the limb."""
    mean = _box(img, radius)
    var = _box(img * img, radius) - mean * mean
    a = var / (var + eps)
    b = mean - a * mean
    return _box(a, radius) * img + _box(b, radius)


def local_contrast(screen: np.ndarray, amount: float, radius: float, lit: np.ndarray | None = None) -> np.ndarray:
    """Differences between neighbouring areas made stronger (amount 0..1; 1 doubles them), on screen values 0..1. The limb and
    other strong edges are left as they are: that is where halos would come from."""
    if amount <= 0:
        return screen
    lum = screen if screen.ndim == 2 else cv2.transform(screen, np.full((1, 3), 1 / 3, np.float32))
    r = max(2, int(round(radius)))
    step = max(1, r // 8)  # the areas are large: found on a smaller picture
    h, w = lum.shape
    small = cv2.resize(lum, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA) if step > 1 else lum
    base = guided_smooth(small, max(2, r // step), 0.04 ** 2 * 4)
    if step > 1:
        base = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    fine = cv2.GaussianBlur(lum, (0, 0), max(1.0, step / 2))  # pixel noise is not "contrast between areas"
    gain_map = amount * (fine - base)
    if lit is not None:
        gain_map = gain_map * lit
    out_lum = np.clip(lum + gain_map, 0.0, 1.0)
    if screen.ndim == 2:
        return out_lum.astype(np.float32)
    ratio = out_lum / np.maximum(lum, 1e-4)
    return np.clip(screen * ratio[..., None], 0.0, 1.0).astype(np.float32)

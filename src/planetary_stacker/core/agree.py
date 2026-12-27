"""How well two pictures of the same thing agree, at each size of detail (Fourier ring correlation).

Two stacks of different frames agree where the detail is real and differ where it is noise: van Heel 1982; Scheres & Chen 2012,
"Prevention of overfitting in cryo-EM structure determination"."""
from __future__ import annotations

import cv2
import numpy as np






PASSES = 2  # how often the slow light is taken out
CHANCE = 3.5  # agreement below this many times its spread by chance counts as none (3, and 0.5 that centring the halves adds)


def _mono(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=2) if a.ndim == 3 else a


def window_for(mask: np.ndarray, soft: float | None = None) -> tuple[slice, slice, np.ndarray]:
    """A soft-edged window inside `mask` (bool), cut to the mask's box: rows, columns, window."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("the mask is empty")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    soft = soft or max(4.0, 0.2 * min(y1 - y0, x1 - x0))
    w = np.clip(d / soft, 0, 1)
    return slice(y0, y1), slice(x0, x1), (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)


def _without_slow(a: np.ndarray, inside: np.ndarray, sigma: float) -> np.ndarray:
    """The picture minus its slow changes (its average over about 2.5 x sigma around, counted inside the mask only)."""
    m = inside.astype(np.float32)
    cover = np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)
    for _ in range(PASSES):  # more than once: what is much slower than sigma is taken out almost completely
        a = (a - cv2.GaussianBlur(a * m, (0, 0), sigma) / cover) * m
    return a


def ring_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, rings: int | None = None,
                     slow: float | None = 6.0
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """frequency (cycles per pixel, ring middles), agreement (-1..1) and number of Fourier values in each ring.

    mask: where to compare (inside the disk); None: everywhere, with soft edges.
    slow: the slow changes of brightness (the darker limb, the belts) are taken out of both pictures first, over this many
    pixels (sigma). They are thousands of times stronger than the noise, and what the window's edge spreads of them over all
    sizes of detail would be counted as agreement where there is only noise. None: not taken out."""
    a, b = _mono(np.asarray(a, np.float32)), _mono(np.asarray(b, np.float32))
    if mask is None:
        mask = np.ones(a.shape, bool)
    rows, cols, win = window_for(mask)
    a, b = a[rows, cols], b[rows, cols]
    if slow:
        inside = mask[rows, cols]
        a, b = _without_slow(a, inside, slow), _without_slow(b, inside, slow)
    s = max(float(win.sum()), 1.0)
    fa = np.fft.rfft2((a - float((a * win).sum()) / s) * win)
    fb = np.fft.rfft2((b - float((b * win).sum()) / s) * win)
    h, w = a.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    f = np.sqrt(fy * fy + fx * fx)
    rings = rings or max(8, min(h, w) // 4)
    idx = np.minimum((f / 0.5 * rings).astype(np.int64), rings).ravel()  # ring `rings` collects the corners beyond 0.5
    cross = np.bincount(idx, (fa * np.conj(fb)).real.ravel(), rings + 1)[:rings]
    pa = np.bincount(idx, (np.abs(fa) ** 2).ravel(), rings + 1)[:rings]
    pb = np.bincount(idx, (np.abs(fb) ** 2).ravel(), rings + 1)[:rings]
    count = np.bincount(idx, minlength=rings + 1)[:rings]
    frc = cross / np.maximum(np.sqrt(pa * pb), 1e-30)
    freq = (np.arange(rings) + 0.5) * 0.5 / rings
    return freq, frc, count


STEPS = (1.0, 1.4, 2.0, 2.8, 4.0, 5.7, 8.0)  # sizes of detail, in units of the finest the telescope can show


def band_powers(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, scale: float = 1.0, finest: float = 3.0
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each size of detail (STEPS, finest first): how much of it both halves show (signal), how much each half has on its
    own on top of that (noise of one half), and how many independent Fourier values were counted. Powers, per Fourier value.

    The signal is the product of the two halves: their noise is independent and falls out of it on average."""
    a, b = _mono(np.asarray(a, np.float32)), _mono(np.asarray(b, np.float32))
    finest = max(2.0, finest) * scale
    if mask is None:
        mask = np.ones(a.shape, bool)
    rows, cols, win = window_for(mask)
    inside = mask[rows, cols]
    a, b = (_without_slow(p[rows, cols], inside, STEPS[-1] * finest / 2.5) * win for p in (a, b))
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    h, w = a.shape
    w2 = win.astype(np.float64) ** 2
    free = float(w2.sum() ** 2 / max((w2 * w2).sum(), 1e-30)) / win.size  # the window ties neighbouring Fourier values together
    f = np.sqrt(np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2)
    cross, own = (fa * np.conj(fb)).real, 0.5 * (np.abs(fa) ** 2 + np.abs(fb) ** 2)
    signal, noise, count = [], [], []
    for small, large in zip(STEPS[:-1], STEPS[1:]):
        use = (f <= 1 / (small * finest)) & (f > 1 / (large * finest))
        n = max(int(use.sum()), 1)
        c = float(cross[use].sum()) / n
        signal.append(c)
        noise.append(max(float(own[use].sum()) / n - c, 1e-30))
        count.append(max(n * free, 1.0))
    return np.array(signal), np.array(noise), np.array(count)


def detail_score(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, scale: float = 1.0,
                 finest: float = 3.0) -> float:
    """One number, 0..1, for how much real detail the sum of two half stacks holds: how like the truth it is expected to be
    (correlation squared), averaged over the sizes of detail from the finest the telescope shows to eight times that. Each
    step of size counts the same, as the eye sees it. Higher is better; 0 for pure noise.

    The sum of the halves has the halves' signal and half the noise of one. scale: how much the pictures are enlarged against
    the recording. finest: wavelength / aperture, in pixels of the recording (a full wave)."""
    signal, noise, count = band_powers(a, b, mask, scale, finest)
    return float(np.mean(likeness(signal, noise, count)))


def likeness(signal: np.ndarray, noise: np.ndarray, count: np.ndarray, lost: np.ndarray | float = 0.0) -> np.ndarray:
    """For each size of detail: the share of what the sum of the two halves shows that is true. lost: power of detail that
    is not there any more (blurred away), counted like noise."""
    # so little comes about by chance
    s = np.where(signal / (signal + noise) < CHANCE / np.sqrt(count), 0.0, np.maximum(signal, 0))
    return s / (s + 0.5 * noise + lost)


def best_of(powers: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[int, list[float]]:
    """Which of several stacks of the same recording (of different shares of the frames) to keep, and each one's score.

    More frames take away noise and add blur. The detail a stack has lost against the sharpest of them counts as an error,
    like its noise: (height of the sharpest - own height) squared. The stack with the least of both wins."""
    signal = np.array([np.maximum(p[0], 0) for p in powers])
    top = np.sqrt(signal.max(axis=0))
    scores = [float(np.mean(likeness(p[0], p[1], p[2], (top - np.sqrt(sg)) ** 2))) for p, sg in zip(powers, signal)]
    return int(np.argmax(scores)), scores


def limit(freq: np.ndarray, frc: np.ndarray, level: float = 0.5) -> float:
    """The finest detail the halves agree on: the period in pixels where the agreement first falls below `level`."""
    smooth = np.convolve(frc, np.ones(3) / 3, mode="same")
    below = np.nonzero(smooth[1:] < level)[0]
    if len(below) == 0:
        return float(1 / freq[-1])
    return float(1 / freq[below[0] + 1])

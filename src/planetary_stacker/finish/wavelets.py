"""Six layers of detail, as in RegiStax: the picture split by the size of its detail, about 1, 2, 4, 8, 16 and 32 px.

The "a trous" transform with the B3 spline (Starck & Murtagh, "Astronomical Image and Data Analysis"; Holschneider et al.
1989): the picture is smoothed again and again with the same five weights spread ever wider; a layer is what one smoothing
took away. The layers and the last smooth picture add up to the picture exactly.
"""
from __future__ import annotations

import cv2
import numpy as np

LAYERS = 6
MOST = 6.0  # no amount found for the user is larger
SMOOTH = 0.05  # what a jump between neighbouring amounts costs, see Closest.amounts
_B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16


def _kernel(level: int) -> np.ndarray:
    step = 2 ** level
    k = np.zeros(4 * step + 1, np.float32)
    k[::step] = _B3
    return k


def smooth(img: np.ndarray, level: int) -> np.ndarray:
    """The smoothing of one level: what it takes away is that level's layer."""
    k = _kernel(level)
    border = cv2.BORDER_REFLECT_101 if len(k) < 2 * min(img.shape[:2]) - 1 else cv2.BORDER_REPLICATE
    return cv2.sepFilter2D(img, cv2.CV_32F, k, k, borderType=border).reshape(img.shape)


def split(img: np.ndarray, count: int = LAYERS) -> tuple[list[np.ndarray], np.ndarray]:
    """(layers, rest): layers finest first; sum(layers) + rest is the picture. Works on (h, w) and (h, w, colours)."""
    layers, cur = [], np.asarray(img, np.float32)
    for j in range(count):
        nxt = smooth(cur, j)
        layers.append(cur - nxt)
        cur = nxt
    return layers, cur


def by_hand(img: np.ndarray, noise: np.ndarray, layers: list[tuple[float, float]], linked: bool = False,
            ) -> tuple[np.ndarray, np.ndarray]:
    """The picture with each layer multiplied by its amount, after the layer's noise was taken out place by place (amount of
    that 0..1; `noise` is a picture of the noise alone, it gets the same treatment and comes back too).

    linked: each coarser layer is taken from the picture with the finer layers already sharpened, as "linked wavelets" in
    RegiStax: the amounts work on top of each other, and the same numbers sharpen more."""
    cur, ncur = np.asarray(img, np.float32), np.asarray(noise, np.float32)
    out, nout = np.zeros_like(cur), np.zeros_like(ncur)
    for j, (amount, den) in enumerate(layers):
        nxt, nnxt = smooth(cur, j), smooth(ncur, j)
        lay, nlay = cur - nxt, ncur - nnxt
        if den > 0:
            g = shrink_gain(local_power(lay, j), local_power(nlay, j), 2.0 * den)
            lay, nlay = lay * g, nlay * g
        lay *= amount
        nlay *= amount
        out += lay
        nout += nlay
        if linked:  # the next level starts from the sharpened picture: (cur - lay_before + lay_now), smoothed
            nxt, nnxt = smooth(nxt + lay, j), smooth(nnxt + nlay, j)
        cur, ncur = nxt, nnxt
    return out + cur, nout + ncur


class Closest:
    """Which six amounts make the layers come closest to a filter, for one picture. Closest: the smallest mean square
    difference between the picture through the filter and the picture with its layers multiplied. The amounts are kept
    between 0 and MOST and are not let jump much from one layer to the next: the very closest six numbers are often like
    0, 11, 0, which nobody can go on working with by hand.

    powers: for each colour the picture's power for every pattern, in the half-plane layout of numpy.fft.rfft2. Large
    pictures are looked at on every `step`-th pattern."""

    def __init__(self, powers: list[np.ndarray]) -> None:
        full = powers[0].shape
        self.step = step = max(1, -(-min(full[0], 2 * (full[1] - 1)) // 768))
        ky = np.fft.fftfreq(full[0])[::step, None]
        kx = np.fft.rfftfreq(2 * (full[1] - 1))[None, ::step]
        self.smoothings = _smoothings(ky, kx)
        parts = [np.asarray(v[::step, ::step], np.float64) for v in powers]
        weight = np.sum(parts, axis=0)
        self.share = [(v / np.maximum(weight, 1e-300)).astype(np.float32) for v in parts]
        weight[:, 1:-1] *= 2.0  # the half-plane holds these patterns once, the picture twice
        weight[0, 0] = 0.0
        self.weight = weight
        low, bands = 1.0, []
        for h in self.smoothings:
            bands.append(low * (1.0 - h))
            low = low * h
        self.rest = low
        self.weighted = [(b * weight).astype(np.float32) for b in bands]
        self.a = np.array([[float(np.sum(self.weighted[i] * bands[j])) for j in range(LAYERS)] for i in range(LAYERS)])
        self.a = 0.5 * (self.a + self.a.T)

    def amounts(self, wants: list[np.ndarray], linked: bool = False, start: list[float] | None = None) -> list[float]:
        """wants: the filter of each colour for every pattern looked at (every `step`-th)."""
        want = np.sum([w * s for w, s in zip(wants, self.share)], axis=0)
        if linked:
            return self._linked(want, start)
        aim = want - self.rest
        b = np.array([float(np.sum(w * aim, dtype=np.float64)) for w in self.weighted])
        # jumps from one layer to the next cost a little, so that the six numbers can be worked with by hand
        step = np.diff(np.eye(LAYERS), axis=0)
        a = self.a + SMOOTH * np.trace(self.a) / LAYERS * (step.T @ step)
        x = np.ones(LAYERS)
        for _ in range(300):  # one amount at a time, each kept between 0 and MOST, until nothing moves
            before = x.copy()
            for i in np.flatnonzero(np.diag(a) > 0):  # (a black picture has nothing in any layer)
                x[i] = np.clip((b[i] - a[i] @ x + a[i, i] * x[i]) / a[i, i], 0.0, MOST)
            if np.abs(x - before).max() < 1e-5:
                break
        return [float(v) for v in x]

    def miss(self, wants: list[np.ndarray], amounts: list[float], linked: bool = False) -> float:
        """How far the layers with these amounts are from the filter: the root mean square difference of the two results,
        as a part of the root mean square of what the filter changes in the picture."""
        want = np.sum([w * s for w, s in zip(wants, self.share)], axis=0)
        if linked:
            have = _linked(self.smoothings, amounts)
        else:
            have, low = 0.0, 1.0
            for h, amount in zip(self.smoothings, amounts):
                have = have + amount * low * (1.0 - h)
                low = low * h
            have = have + low
        change = max(float(np.sum(self.weight * (want - 1.0) ** 2)), 1e-300)
        return float(np.sqrt(np.sum(self.weight * (have - want) ** 2) / change))

    def _linked(self, want: np.ndarray, start: list[float] | None) -> list[float]:
        """The amounts work on each other, so there is no direct answer: searched from a start, on a part of the patterns."""
        from .blur import nelder_mead
        n = max(1, min(want.shape) // 96)
        w, g, hs = self.weight[::n, ::n], want[::n, ::n], [h[::n, ::n] for h in self.smoothings]
        total = max(float(np.sum(w * g * g)), 1e-300)
        jump = float(np.sum(w)) / LAYERS / total

        def miss(x: np.ndarray) -> float:
            x = np.clip(np.abs(x), 0.0, MOST)
            return float(np.sum(w * (_linked(hs, x) - g) ** 2)) / total + SMOOTH * float(np.sum(np.diff(x) ** 2)) * jump

        x0 = [float(v) for v in (start if start is not None else [1.0] * LAYERS)]
        best, _ = nelder_mead(miss, x0, [max(0.3 * abs(v), 0.3) for v in x0], 400, 1e-6)
        return [float(min(abs(v), MOST)) for v in best]


def linked_response(shape: tuple[int, int], amounts: list[float]) -> np.ndarray:
    """What `by_hand(..., linked=True)` does to each pattern (without noise removal), as numpy.fft.rfft2 lays them out."""
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]
    return _linked(_smoothings(ky, kx), amounts)


def _smoothings(ky: np.ndarray, kx: np.ndarray) -> list[np.ndarray]:
    out = []
    for j in range(LAYERS):
        wy, wx = 2 * np.pi * ky * 2 ** j, 2 * np.pi * kx * 2 ** j
        out.append(((6 + 8 * np.cos(wy) + 2 * np.cos(2 * wy)) / 16) * ((6 + 8 * np.cos(wx) + 2 * np.cos(2 * wx)) / 16))
    return out


def _linked(smoothings: list[np.ndarray], amounts) -> np.ndarray:
    cur, out = 1.0, 0.0
    for h, amount in zip(smoothings, amounts):
        lay = amount * (1.0 - h) * cur
        out = out + lay
        cur = h * (h * cur + lay)
    return out + cur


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
    # (OpenCV: several times quicker here. As one colour: a plain number would count for the first colour only)
    flat = (power.shape[0], -1)
    have = np.ascontiguousarray(power, np.float32).reshape(flat)
    noise = np.ascontiguousarray(noise_power, np.float32).reshape(flat)
    part = cv2.divide(noise, cv2.max(have, 1e-30), scale=amount * amount)
    return cv2.max(cv2.subtract(1.0, part, dtype=cv2.CV_32F), 0.0).reshape(power.shape)

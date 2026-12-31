"""Is this detail real? The two halves of a stack compared at each detail size.

A stack is made twice, from different frames. What both halves show is real; where they differ, it is noise. Here that is
measured for each size of detail by the Fourier ring correlation (Saxton & Baumeister 1982; van Heel & Schatz 2005), the
standard of electron microscopy for exactly this question (Scheres 2012):

    agreement(k) = sum over the ring |k| of A * conj(B)  /  sqrt(sum |A|^2 * sum |B|^2)

1 means both halves show the same at that size, 0 nothing in common. Each half has half the light; the whole stack is better
than either. With equal halves, agreement = S / (S + N) where S is the power of the real detail and N of one half's noise, so
the whole stack has S / (S + N/2), which is 2 * agreement / (1 + agreement) (Rosenthal & Henderson 2003). The usual limit of
0.143 between the halves is where the whole stack agrees with the (unknown) truth by one half.

Only the inside of the disk (or the lit surface) is compared, under a window that fades out softly: the limb is a strong edge
that both halves share whatever the seeing was, and a hard window edge would do the same.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LIMIT = 0.143
# What the halves share falsely, a camera's pattern above all, is about as strong at every size. So it is measured at the finest
# sizes, from FLOOR_FROM cycles per px on, where the blur leaves nothing (its transfer below FLOOR_OTF), and so many times that
# much is taken off everywhere
FLOOR_FROM, FLOOR_OTF, FLOOR_TAKEN = 0.35, 0.02, 1.5
MODEL_HOLDS = 0.2  # where the blur leaves less than this its model gets doubtful, and such a size counts for less
MOST_THROUGH = 8.0  # so many times more contrast than the blur's model says may have come through it, see `trust`


@dataclass
class Detail:
    """The comparison, one value for each ring of detail sizes (coarse first)."""

    freq: np.ndarray  # cycles per pixel, the ring's middle
    agreement: np.ndarray  # of the two halves as measured, -1..1 (noisy where there is little signal)
    signal: np.ndarray  # power of what both halves show, as it is in the whole stack (per pixel of the transform)
    noise: np.ndarray  # power of the whole stack's noise
    modes: np.ndarray  # how many independent values the ring holds
    limit: float = LIMIT
    cut: float | None = None  # cycles per pixel where the agreement falls below the limit; None: it never does
    scale: float | None = None  # arcsec per pixel
    shape: tuple[int, int] = (0, 0)  # of the pictures compared (after padding)
    window_power: float = 1.0  # mean of window ** 2: brings powers back to "as if the window were the whole picture"
    info: dict = field(default_factory=dict)
    real: np.ndarray | None = None  # `signal` without what the halves share falsely, see `trust`
    cut_halves: float | None = None  # `cut` before `trust`: where the halves stop agreeing, false agreement included
    more: np.ndarray | None = None  # so many times more contrast came through the blur than its model says, see `trust`
    known: float = 0.0  # 0..1: how well `trust` could find `more`. 0: too few sizes are sure enough to say anything

    @property
    def period_px(self) -> np.ndarray:
        return 1.0 / self.freq

    @property
    def agreement_whole(self) -> np.ndarray:
        """What the sum of both halves has: 2a / (1 + a)."""
        a = np.clip(self.agreement, 0, 1)
        return 2 * a / (1 + a)

    @property
    def detail_px(self) -> float:
        """The finest detail both halves agree on: the distance from one bright stripe to the next of the finest pattern, px.
        Nothing ever falls below the limit: two pixels, the finest a picture can hold."""
        return 1.0 / self.cut if self.cut else 2.0

    @property
    def detail_arcsec(self) -> float | None:
        return self.detail_px * self.scale if self.scale else None

    @property
    def agreement_real(self) -> np.ndarray:
        """The agreement of the halves that is real detail (after `trust`; before it, the same as `agreement`)."""
        if self.real is None:
            return self.agreement
        return np.clip(self.real / np.maximum(self.signal + 2 * self.noise, 1e-30), 0, 1)

    def through(self, k: np.ndarray, otf: np.ndarray) -> np.ndarray:
        """The blur's transfer at the frequencies k (otf: by its model), with what `trust` found to have come through too."""
        return otf if self.more is None else otf * np.interp(k, self.freq, self.more).astype(np.float32)

    def trust(self, otf: np.ndarray, most: float = 3.0, sure: float = 30.0, halo: float = 0.0) -> None:
        """Mark what the halves share but cannot be real detail. otf: the blur's transfer at each ring; halo: the part of the
        light that haze spreads wide, which makes `otf` lower by as much at every size.

        Two halves of one recording share more than the planet: the camera's fixed pattern and the pattern of the colour
        filter. These agree perfectly and are no detail. They show as a floor: the signal does not fall any more towards the
        finest sizes, where the blur cannot have left anything. That floor is measured there and taken off.

        The power of the real detail follows a power law seen through the blur, C * k ** -a * otf ** 2, fitted where the
        signal is `sure` times above the noise (no floor matters there), and mostly where the blur left much. What is within
        `most` times that is real, floor or no floor. And where more is real than that, the blur let more through than its
        model says (a stack of sharp and less sharp frames has a narrow core in a wide blur, and the limb shows the wide
        one): `more` says how much, for the sharpening.

        (Until 2026 nothing beyond `most` times the model was trusted. Stacks of the first and the second half in time of
        seven real recordings showed that this was wrong: they agreed there as well as the halves did.)"""
        k, s, n = self.freq.astype(np.float64), np.asarray(self.signal, np.float64), np.asarray(self.noise, np.float64)
        o2 = np.maximum(np.asarray(otf, np.float64), 1e-8) ** 2
        # (how sure a ring is goes from 0 to 1 without a step: a stack that differs a little gives a picture that differs
        # a little)
        t = sureness(s, n, sure) * (o2 > 1e-5)
        t[0] = 0.0  # the slow changes were taken out of the first ring
        t[1:] = np.minimum.accumulate(t[1:])
        self.cut_halves, self.more, self.known = self.cut, None, 0.0
        ok = t > 0
        if t.sum() < 3.5:
            self.real = np.maximum(s, 0)
            return
        x, y, w = np.log(k[ok]), np.log(s[ok] / o2[ok]), np.sqrt(self.modes[ok]) * t[ok]
        left = np.asarray(otf, np.float64) / max(1.0 - halo, 0.1)  # by the blur alone, without the haze
        w = w * np.clip(left[ok] / MODEL_HOLDS, 0, 1)
        slope, const = np.polyfit(x, y, 1, w=w)
        slope = float(np.clip(slope, -4.5, -2.0))
        const = float(np.sum(w * (y - slope * x)) / w.sum())
        model = np.exp(const + slope * np.log(k)) * o2
        s0 = np.maximum(s, 0)
        far = (k > FLOOR_FROM) & (np.asarray(otf) < FLOOR_OTF)
        floor = max(float(np.median(s[far])), 0.0) if far.sum() >= 4 else 0.0
        self.real = t * s0 + (1 - t) * np.maximum(np.minimum(s0, most * model), s0 - FLOOR_TAKEN * floor)
        self.info["object_slope"], self.info["floor"] = -slope, floor
        self.cut = _cut(self)
        smooth = np.convolve(np.concatenate([self.real[:1], self.real, self.real[-1:]]), [0.25, 0.5, 0.25], mode="valid")
        more = np.clip(np.sqrt(np.maximum(smooth, 1e-30) / np.maximum(model, 1e-30)), 1.0, MOST_THROUGH)
        # (where the blur leaves much its model is right; and beyond the finest real detail nothing says how much came through)
        more = 1.0 + (more - 1.0) * np.clip((0.3 - left) / 0.2, 0, 1)
        if self.cut:
            more[k > self.cut] = 1.0
        self.known = float(np.clip((t.sum() - 3.5) / 2.5, 0, 1))
        self.more = np.maximum.accumulate(more) ** self.known

    @property
    def snr(self) -> np.ndarray:
        """Signal over noise (power) of the whole stack at each ring, not below 0."""
        return np.maximum(self.signal, 0) / np.maximum(self.noise, 1e-30)

    def curve(self) -> dict:
        """For the graph in the Sharpen tab. JSON only."""
        real = np.clip(self.agreement_real, 0, 1) if self.real is not None else self.agreement
        return {"period_px": [float(v) for v in self.period_px], "agreement": [float(v) for v in real],
                "agreement_halves": [float(v) for v in self.agreement],
                "agreement_whole": [float(v) for v in 2 * np.clip(real, 0, 1) / (1 + np.clip(real, 0, 1))],
                "limit": self.limit, "detail_px": self.detail_px, "detail_arcsec": self.detail_arcsec,
                "detail_px_halves": 1.0 / self.cut_halves if self.cut_halves else (2.0 if self.real is not None else None),
                "limit_from": self.limit_from, "agreement_real": [float(v) for v in real],
                "noise": [float(v) for v in self.noise], "signal": [float(max(v, 0.0)) for v in self.signal]}

    @property
    def limit_from(self) -> str:
        """What sets the finest real detail: "halves" (the two halves stop agreeing there) or "blur" (the halves agree on
        finer detail still, but the blur let none of it through and it is as strong at every size, as a camera's pattern is,
        see `trust`)."""
        if self.real is None or not self.cut:
            return "halves"
        return "blur" if self.cut_halves is None or self.cut < 0.9 * self.cut_halves else "halves"


def smooth_base(img: np.ndarray, window: np.ndarray, sigma: float) -> np.ndarray:
    """The picture's slow changes under the window: a blur that does not look outside it (normalised by the blurred window),
    so the dark sky does not pull the edge down. Worked out on a smaller picture: slow changes need no more."""
    step = max(1, int(sigma / 4))
    h, w = img.shape
    if step > 1:
        size = (max(1, w // step), max(1, h // step))
        num = cv2.resize(img * window, size, interpolation=cv2.INTER_AREA)
        den = cv2.resize(window, size, interpolation=cv2.INTER_AREA)
        num, den = cv2.GaussianBlur(num, (0, 0), sigma / step), cv2.GaussianBlur(den, (0, 0), sigma / step)
        num = cv2.resize(num, (w, h), interpolation=cv2.INTER_LINEAR)
        den = cv2.resize(den, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        num, den = cv2.GaussianBlur(img * window, (0, 0), sigma), cv2.GaussianBlur(window, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)


def _rings(shape: tuple[int, int], count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape
    k = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    edges = np.linspace(0, 0.5, count + 1)
    idx = np.minimum((k / 0.5 * count).astype(np.int32), count)  # the corners beyond 0.5 fall into a last bin that is dropped
    # in the half-plane layout every value but those on the first and last column stands for two
    twice = np.full(k.shape, 2.0)
    twice[:, 0] = 1.0
    if w % 2 == 0:
        twice[:, -1] = 1.0
    return idx.ravel(), twice.ravel(), 0.5 * (edges[:-1] + edges[1:])


def compare(half_a: np.ndarray, half_b: np.ndarray, window: np.ndarray, scale: float | None = None,
            base_sigma: float | None = None,
            rings: int | None = None) -> Detail:
    """Compare two halves (h, w), both with the same level taken out, under `window` (0..1, soft).

    base_sigma: slow changes larger than this many px are taken out first (the disk's shading), None: a tenth of the window's
    width. The powers come back for the whole stack (the mean of both halves)."""
    a, b = np.asarray(half_a, np.float32), np.asarray(half_b, np.float32)
    area = float(window.sum())
    if base_sigma is None:
        base_sigma = max(6.0, 0.1 * np.sqrt(max(area, 1.0)))
    wide = cv2.GaussianBlur(window, (0, 0), 1.0)
    base = smooth_base(0.5 * (a + b), wide, base_sigma)
    # cut to the window's box: smaller transforms, and rings of the right size
    ys, xs = np.nonzero(window > 1e-4)
    if len(ys) < 64:
        z = np.zeros(1)
        return Detail(np.array([0.25]), z, z, z + 1e-12, z + 1, scale=scale)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    win = window[y0:y1, x0:x1]
    from .together import rfft2
    fa, fb = (rfft2((v - base)[y0:y1, x0:x1] * win) for v in (a, b))
    shape = win.shape
    count = rings or int(np.clip(min(shape) // 6, 12, 96))
    idx, twice, mid = _rings(shape, count)
    norm = 1.0 / (shape[0] * shape[1] * max(float((win * win).sum()), 1e-9))  # per pixel, as if the window were everything

    def ring(v: np.ndarray) -> np.ndarray:
        return np.bincount(idx, weights=v.ravel() * twice, minlength=count + 1)[:count]

    cross = ring((fa * np.conj(fb)).real)
    pa, pb = ring(np.abs(fa) ** 2), ring(np.abs(fb) ** 2)
    diff = ring(np.abs(fa - fb) ** 2)
    modes = np.maximum(ring(np.ones(idx.shape).reshape(fa.shape)) * float((win * win).sum()) ** 2 /
                       max(float((win ** 4).sum()) * shape[0] * shape[1], 1e-9) / 2, 1.0)
    n = np.maximum(ring(np.ones(idx.shape).reshape(fa.shape)), 1.0)
    agreement = cross / np.maximum(np.sqrt(pa * pb), 1e-30)
    d = Detail(mid, agreement, cross / n * norm * shape[0] * shape[1], diff / 4 / n * norm * shape[0] * shape[1], modes,
               scale=scale, shape=shape, window_power=float((win * win).mean()))
    d.cut = _cut(d)
    return d


def single(img: np.ndarray, window: np.ndarray, scale: float | None = None) -> Detail:
    """The same for a picture that came without halves (a stack from another program). There is nothing to compare, so the
    noise is taken to be what the finest sizes hold (the same at every size: true for a plain stack, too low for one that
    was enlarged or smoothed), and everything above it to be real. A guess, not a measurement: `info["halves"]` is False."""
    d = compare(img, img, window, scale)
    k = d.freq
    power = np.maximum(d.signal, 0)  # of identical halves: the picture's whole power
    floor = float(np.median(power[k > 0.4])) if (k > 0.4).sum() >= 3 else float(power[-1])
    d.noise = np.full_like(power, max(floor, 1e-30))
    d.signal = np.maximum(power - floor, 0)
    d.agreement = d.signal / (d.signal + 2 * d.noise)  # what two halves of it would show
    d.info["halves"] = False
    d.cut = _cut(d)
    return d


def made_up_halves(img: np.ndarray, where: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two halves for a (grey) picture that came without: made-up noise added for the one, taken away for the other, as strong
    as the picture's finest grain. For what compares halves only to know how much noise there is. where: the px to look at."""
    grain = cv2.filter2D(np.asarray(img, np.float32), -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6)
    noise = 1.4826 * float(np.median(np.abs(grain if where is None or not where.any() else grain[where])))
    made = noise * np.random.default_rng(1).standard_normal(img.shape, np.float32)
    return img + made, img - made


def sureness(signal: np.ndarray, noise: np.ndarray, sure: float) -> np.ndarray:
    """0..1 for each ring: 0 where the signal is less than half of `sure` times the noise, 1 from twice that on."""
    snr = np.maximum(np.asarray(signal, np.float64), 0) / np.maximum(np.asarray(noise, np.float64), 1e-30)
    return np.clip(np.log(np.maximum(snr, 1e-9) / (0.5 * sure)) / float(np.log(4.0)), 0.0, 1.0)


def _cut(d: Detail) -> float | None:
    """Where the agreement first falls below the limit and stays there for the next rings too (one low ring between good ones
    is chance). Interpolated between the rings."""
    a = d.agreement_real if d.real is not None else d.agreement
    # a ring of few values is noisy by itself: the limit is not below what chance gives (two sigma)
    floor = np.maximum(d.limit, 2.0 / np.sqrt(d.modes))
    below = a < floor
    start = 1  # the first ring holds the slow changes that were taken out
    for i in range(start, len(a)):
        if below[i] and below[i:i + 3].all():
            if i == start:
                return float(d.freq[i])
            a0, a1 = a[i - 1] - floor[i - 1], a[i] - floor[i]
            t = a0 / max(a0 - a1, 1e-12)
            return float(d.freq[i - 1] + t * (d.freq[i] - d.freq[i - 1]))
    return None


def certainty(half_a: np.ndarray, half_b: np.ndarray, lit: np.ndarray, detail_px: float) -> np.ndarray:
    """A map 0..1 of how sure the fine detail is, place by place: the agreement of the two halves (as above, for the whole
    stack) in the neighbourhood of each pixel, for detail between the finest that is real and a few times that."""
    a, b = np.asarray(half_a, np.float32), np.asarray(half_b, np.float32)
    lo, hi = max(0.6, detail_px / 4), max(2.0, detail_px)
    fa = cv2.GaussianBlur(a, (0, 0), lo) - cv2.GaussianBlur(a, (0, 0), hi)
    fb = cv2.GaussianBlur(b, (0, 0), lo) - cv2.GaussianBlur(b, (0, 0), hi)
    near = max(6.0, 3 * hi)
    ab = cv2.GaussianBlur(fa * fb, (0, 0), near)
    aa = cv2.GaussianBlur(fa * fa, (0, 0), near)
    bb = cv2.GaussianBlur(fb * fb, (0, 0), near)
    r = np.clip(ab / np.maximum(np.sqrt(aa * bb), 1e-20), 0, 1)
    return (2 * r / (1 + r) * np.clip(lit, 0, 1)).astype(np.float32)

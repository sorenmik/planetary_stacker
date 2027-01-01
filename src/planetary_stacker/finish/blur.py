"""The blur of a stack: what the telescope and the air did to the fine detail, as a function of the detail size.

The blur is described by its transfer function (how much of the contrast of a pattern is left, for each pattern size):

* the telescope: a round opening with a round shadow in the middle (the secondary mirror). Its transfer function follows from
  the aperture, the obstruction and the wavelength (the autocorrelation of the opening; Goodman, "Introduction to Fourier
  Optics");
* the air and what is left of the frames' movement: exp(-(k / k0) ** shape). shape 5/3 is the long-exposure blur of Kolmogorov
  turbulence (Fried 1966), 2 a Gaussian; stacks of chosen frames lie in between and below (a sharp core with a wide skirt).

`Blur.fwhm` is the width of the whole blur at half its height, in pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

WAVELENGTH_UM = {"R": 0.62, "G": 0.53, "B": 0.46, "L": 0.55, "IR": 0.80, "CH4": 0.889, "Ha": 0.656, "UV": 0.36}
ARCSEC = math.pi / 180 / 3600
# How fast the power of the real detail falls with its fineness, k ** -this: of a planet's clouds and ground, and of the Moon,
# whose craters and shadows have more fine detail. (NASA's maps of the Moon give 2.2 to 3.3 from place to place and light to
# light; seven stacks of the Moon gave 2.4 when blur and fall were searched together. With less than 2.4, simulated Moons come
# still nearer to the truth, but in real ones the shadows next to bright ground become darker than black)
FALLS, MOON_FALLS = 3.0, 2.4


def freq_grid(shape: tuple[int, int]) -> np.ndarray:
    """|k| in cycles per pixel for the half-plane layout of numpy.fft.rfft2."""
    h, w = shape
    return np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]).astype(np.float32)


@lru_cache(maxsize=16)
def _aperture_table(obstruction: float) -> np.ndarray:
    """Transfer function of a ring-shaped opening at 0..1 of its cut-off, 513 values, by autocorrelating the opening."""
    n, d = 1024, 400
    y, x = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
    r = np.hypot(x, y) / (d / 2)
    # a soft edge of one sample keeps the table smooth
    pupil = np.clip((1 - r) * d / 2 + 0.5, 0, 1) - np.clip((obstruction - r) * d / 2 + 0.5, 0, 1)
    ac = np.fft.irfft2(np.abs(np.fft.rfft2(pupil)) ** 2, s=pupil.shape)
    line = ac[0, :d + 1] / ac[0, 0]
    return np.interp(np.linspace(0, 1, 513), np.arange(d + 1) / d, np.maximum(line, 0)).astype(np.float32)


def aperture_otf(k_over_cutoff: np.ndarray, obstruction: float = 0.0) -> np.ndarray:
    t = _aperture_table(round(float(np.clip(obstruction, 0.0, 0.9)), 2))
    return np.interp(k_over_cutoff, np.linspace(0, 1, 513), t, right=0.0).astype(np.float32)


def _k0_times_fwhm(shape: float) -> float:
    """exp(-(k/k0)**shape) has the width `fwhm` when k0 = this / fwhm. Exact at shape 1, 5/3 and 2, a parabola between."""
    pts = ((1.0, 0.2440), (5 / 3, 0.4651), (2.0, 0.5300))
    out = 0.0
    for i, (xi, yi) in enumerate(pts):
        li = 1.0
        for j, (xj, _) in enumerate(pts):
            if i != j:
                li *= (shape - xj) / (xi - xj)
        out += yi * li
    return out


@dataclass(frozen=True)
class Blur:
    """seeing: width of the air's part in px (0: none). shape: see the module's text. cutoff: the telescope's finest pattern in
    cycles per pixel for each colour (None: the telescope is not known, `seeing` stands for everything)."""

    seeing: float
    shape: float = 5 / 3
    cutoff: tuple[float, ...] | None = None
    obstruction: float = 0.0
    source: str = "assumed"  # "limb" | "detail" | "seeing" | "telescope" | "typed in" | "assumed"
    halo: float = 0.0  # so much of the light is spread wide (thin cloud, dew, dust), 0..1
    halo_px: float = 10.0  # over so many px (the sigma of a Gaussian)
    halo_mix: tuple[tuple[float, float], ...] = ()  # a glow that is no Gaussian, as several of them: (share of `halo`, sigma
    # in px) of each. Empty: all of it is spread over `halo_px`

    def otf(self, k: np.ndarray, channel: int = 0) -> np.ndarray:
        """How much contrast is left at |k| cycles per pixel."""
        out = np.ones_like(k, dtype=np.float32)
        if self.seeing > 1e-6:
            k0 = _k0_times_fwhm(self.shape) / self.seeing
            out = np.exp(-np.power(k / k0, self.shape)).astype(np.float32)
        if self.cutoff:
            out = out * aperture_otf(k / self.cutoff[min(channel, len(self.cutoff) - 1)], self.obstruction)
        if self.halo > 0:
            wide = sum(share * np.exp(-2 * (math.pi * px * k) ** 2) for share, px in self.halo_mix or ((1.0, self.halo_px),))
            out = out * ((1 - self.halo) + self.halo * wide).astype(np.float32)
        return out

    @property
    def halo_reach(self) -> float:
        """The sigma of the widest part of the halo, px (0 without one)."""
        return max(px for _, px in self.halo_mix or ((1.0, self.halo_px),)) if self.halo > 0 else 0.0

    def with_seeing(self, seeing: float) -> Blur:
        return replace(self, seeing=max(0.0, seeing))

    def with_width(self, want: float, channel: int = 0) -> Blur:
        """With the seeing that makes the whole blur so wide at half height, px (never narrower than the telescope's own)."""
        lo, hi = 0.0, 80.0
        for _ in range(24):
            m = 0.5 * (lo + hi)
            if self.with_seeing(m).fwhm(channel) < want:
                lo = m
            else:
                hi = m
        return self.with_seeing(0.5 * (lo + hi))

    def psf(self, size: int = 65, channel: int = 0) -> np.ndarray:
        """The blur as a small picture (sum 1), for Richardson-Lucy and for tests."""
        n = 4 * size
        p = np.fft.fftshift(np.fft.irfft2(self.otf(freq_grid((n, n)), channel), s=(n, n)))
        c, r = n // 2, size // 2
        p = np.maximum(p[c - r:c + r + 1, c - r:c + r + 1], 0)
        return (p / p.sum()).astype(np.float32)

    def fwhm(self, channel: int = 0) -> float:
        """Width of the whole blur at half height, px."""
        return _fwhm(self, channel)

    def _fwhm(self, channel: int) -> float:
        n = 2048
        k = np.fft.rfftfreq(n, d=0.125)  # eight samples per pixel
        # the profile through the centre of a round blur: Hankel transform, here by summing rings
        r = np.arange(0, 400) * 0.125
        otf = self.otf(k.astype(np.float32), channel).astype(np.float64)
        prof = np.zeros(0)
        for i in range(0, len(r), 40):  # (outwards only as far as needed)
            prof = np.append(prof, _j0(2 * math.pi * r[i:i + 40, None] * k[None, :]) @ (otf * k))
            if (prof < 0.5 * prof[0]).any():
                break
        prof /= prof[0]
        below = np.nonzero(prof < 0.5)[0]
        if not len(below):
            return float(2 * r[-1])
        i = below[0]
        return float(2 * (r[i - 1] + (prof[i - 1] - 0.5) / (prof[i - 1] - prof[i]) * 0.125))


@lru_cache(maxsize=512)
def _fwhm(blur: Blur, channel: int) -> float:
    return blur._fwhm(channel)


def _j0(x: np.ndarray) -> np.ndarray:
    """Bessel function J0 (Abramowitz & Stegun 9.4.1 and 9.4.3)."""
    x = np.abs(np.asarray(x, np.float64))
    small = x < 3
    t = (x / 3) ** 2
    a = 1 - 2.2499997 * t + 1.2656208 * t ** 2 - 0.3163866 * t ** 3 + 0.0444479 * t ** 4 - 0.0039444 * t ** 5 + 0.00021 * t ** 6
    xs = np.where(small, 3.0, x)
    u = 3 / xs
    f0 = (0.79788456 - 0.00000077 * u - 0.0055274 * u ** 2 - 0.00009512 * u ** 3 + 0.00137237 * u ** 4 - 0.00072805 * u ** 5
          + 0.00014476 * u ** 6)
    th = (xs - 0.78539816 - 0.04166397 * u - 0.00003954 * u ** 2 + 0.00262573 * u ** 3 - 0.00054125 * u ** 4
          - 0.00029333 * u ** 5 + 0.00013558 * u ** 6)
    return np.where(small, a, f0 * np.cos(th) / np.sqrt(xs))


def telescope_cutoff(aperture_mm: float, scale_arcsec: float, wavelengths_um: tuple[float, ...]) -> tuple[float, ...]:
    """The finest pattern the opening lets through, in cycles per pixel, for each wavelength."""
    return tuple(aperture_mm * 1e-3 / (w * 1e-6) * scale_arcsec * ARCSEC for w in wavelengths_um)


def wavelengths(colour: bool, filter_name: str | None = None) -> tuple[float, ...]:
    if colour:
        return (WAVELENGTH_UM["R"], WAVELENGTH_UM["G"], WAVELENGTH_UM["B"])
    return (WAVELENGTH_UM.get(filter_name or "L", WAVELENGTH_UM["L"]),)


def from_telescope(aperture_mm: float | None, obstruction: float | None, scale_arcsec: float | None, colour: bool,
                   filter_name: str | None = None, seeing_px: float = 0.0, shape: float = 5 / 3) -> Blur:
    """The blur expected from what is known of the telescope; without aperture or scale only the air's part."""
    if aperture_mm and scale_arcsec:
        cut = telescope_cutoff(aperture_mm, scale_arcsec, wavelengths(colour, filter_name))
        return Blur(seeing_px, shape, cut, float(obstruction or 0.0), "telescope")
    return Blur(seeing_px, shape, None, 0.0, "assumed")


STACKED = 0.42  # the air's blur left in a stack, of the seeing of its frames, when the telescope is not known
STACKED_PER = 0.09  # the same for each time that the seeing is wider than the telescope's own blur
STACKED_SHAPE = 1.0


def from_frames(base: Blur, seeing_arcsec: float | None, scale_arcsec: float | None) -> Blur | None:
    """The air's blur left in a stack, from the seeing that Planetary Imager measured while recording; None when it is not
    known.

    A stack is made of the better frames, laid on each other piece by piece, which takes out the part of the seeing that
    moves the picture: a sharp core is left, with wide wings. How much is left depends on how many times wider the seeing
    is than the telescope's own blur (Fried 1966: with a small telescope most of the seeing is movement). For where
    there is no limb to measure (surfaces, Saturn with open rings): there the detail alone cannot say how wide the blur is.
    The numbers are set on the test bench's recordings against the truth: the true pictures, blurred until they are the
    stacks, say wings of 0.9 to 1.0 (`shape`) for the Moon and Saturn with 280 mm, and a quarter of the seeing left (it is 3
    times the telescope's blur there); the Sun with 150 mm (1.8 times) has a fifth left. That is three recordings, and one
    way of making them: a rule of thumb. (A quarter more than that costs the Moon and Saturn 1 to 4 points of 100, half
    more 6 to 12.)"""
    if not seeing_arcsec or not scale_arcsec:
        return None
    seeing = float(seeing_arcsec) / float(scale_arcsec)
    part = STACKED
    if base.cutoff:
        middle = base.cutoff[min(1, len(base.cutoff) - 1)]
        part = float(np.clip(STACKED_PER * seeing * middle / 1.03, 0.2, 0.6))
    return replace(base, seeing=part * seeing, shape=STACKED_SHAPE, source="seeing")


def nelder_mead(f, x0: list[float], step: list[float], iters: int = 200, tol: float = 1e-5) -> tuple[np.ndarray, float]:
    """A small downhill simplex search (Nelder & Mead 1965): the lowest point of f near x0."""
    n = len(x0)
    pts = [np.array(x0, float)]
    for i in range(n):
        p = np.array(x0, float)
        p[i] += step[i]
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-12):
            break
        centre = np.mean(pts[:-1], axis=0)
        refl = centre + (centre - pts[-1])
        fr = f(refl)
        if fr < vals[0]:
            exp = centre + 2 * (centre - pts[-1])
            fe = f(exp)
            pts[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = refl, fr
        else:
            con = centre + 0.5 * (pts[-1] - centre)
            fc = f(con)
            if fc < vals[-1]:
                pts[-1], vals[-1] = con, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], float(vals[i])


def sure_sizes(freq: np.ndarray, signal: np.ndarray, noise: np.ndarray, sure: float = 30.0) -> np.ndarray:
    """How sure the real detail of each size is, 0..1 without a step, and only up to the first size without any: 1 where the
    signal is twice `sure` times above the noise, 0 where it is less than half of `sure`."""
    snr = np.maximum(signal, 0).astype(np.float64) / np.maximum(noise, 1e-30)
    t = np.clip(np.log(np.maximum(snr, 1e-9) / (0.5 * sure)) / math.log(4.0), 0.0, 1.0) * (freq > 0.01)
    far = freq > 0.02
    t[far] = np.minimum.accumulate(t[far])
    return t


def from_spectrum(freq: np.ndarray, signal: np.ndarray, noise: np.ndarray, modes: np.ndarray, base: Blur,
                  slope: float = FALLS, sure: float = 30.0) -> Blur | None:
    """The air's part of the blur from how fast the real detail (what both halves show) fades towards small sizes.

    Pictures of surfaces and cloud bands have a power that falls about as k ** -slope (slope near 3: Ruderman 1994 for natural
    scenes; the Moon's is MOON_FALLS); what falls faster than that is taken to be the blur. Rough (it rests on the assumed
    slope), so it is the last resort where there is no limb, and a check on the limb's answer where there is one. Only sizes
    where the signal is `sure` times above the noise are used: what two halves share falsely (see detail.Detail.trust) is weak
    and does not count there. None when too few sizes carry that much detail, or when no width of the blur explains it."""
    t = sure_sizes(freq, signal, noise, sure)
    ok = t > 0
    if t.sum() < 4.0:
        return None
    k, s = freq[ok].astype(np.float64), np.log(signal[ok].astype(np.float64))
    wgt = np.sqrt(modes[ok]) * t[ok]

    def cost(p):
        fw = abs(p[0])
        m = 2 * np.log(np.maximum(base.with_seeing(fw).otf(k.astype(np.float32)).astype(np.float64), 1e-12)) - slope * np.log(k)
        c = np.sum(wgt * (s - m)) / wgt.sum()
        return float(np.sum(wgt * (s - m - c) ** 2))

    best, _ = nelder_mead(cost, [3.0], [1.5], iters=60)
    width = float(abs(best[0]))
    if np.median(Blur(width, base.shape).otf(k.astype(np.float32))) < 1e-6:
        # so wide that nothing would be left of the detail that is there. Out there the model no longer changes, so the search ran
        # off to its end (on small, very blurred disks: the disk's own edge was taken for detail)
        return None
    return replace(base.with_seeing(width), source="detail")

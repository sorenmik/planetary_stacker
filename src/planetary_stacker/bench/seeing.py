"""The air above the telescope, and what it does to the picture of a planet.

The turbulence is a few thin layers at different heights, each blown along by its own wind without changing ("frozen flow").
Every layer is one large random screen of path differences with the von Karman spectrum, made by FFT; the slow waves that are
longer than the screen are added one by one (subharmonics: Lane, Glindemann & Dainty 1992; Schmidt, "Numerical Simulation of
Optical Wave Propagation", 2010, ch. 9). A screen wraps around, and the wind blows across it at a slant, so that it does not
repeat soon.

Rays from different parts of the planet meet in the telescope but pass a high layer at different places. So every part of the
picture has its own blur and its own shift, and parts more than a few arcseconds apart move independently. This is worked out in
two steps:

* **The shift** (the tilt of the wave over the telescope's opening) is needed at every pixel. It is a filtered copy of the
  screen, made once; for a frame it is only looked up. The scene is bent by it.
* **The blur** (what is left without the tilt: a changing pattern of speckles) is worked out at a grid of places: the wave in
  the opening, its Fourier transform, squared. The scene is cut into overlapping parts, each is blurred with the blur at its
  middle, and the parts are blended. As the shifts are taken out before, blending does not make double pictures.

Left out: the change of brightness by the air (scintillation, small for a planet in a telescope of more than 10 cm) and
diffraction between the layers. The light of a surface is therefore spread and bent, but not made brighter or darker.

Lengths in metres, angles on the sky in radians unless the name says otherwise, times in seconds.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

ARCSEC = math.pi / 180 / 3600
SEEING_NM = 500.0  # the wavelength for which the seeing is given
KOLMOGOROV = 0.0229  # of the phase spectrum: 0.0229 r0^(-5/3) f^(-11/3), f in cycles per metre
SUBHARMONICS = 3  # levels


@dataclass(frozen=True)
class Layer:
    height: float  # metres above the telescope, along the line of sight
    share: float  # of the turbulence (all layers together: 1)
    wind: float  # m/s
    direction: float  # degrees on the picture, clockwise from right


# near the ground, the middle of the air, the jet stream
LAYERS = (Layer(150.0, 0.55, 4.0, 17.0), Layer(3500.0, 0.25, 11.0, 71.0), Layer(9500.0, 0.20, 27.0, 38.0))


@dataclass(frozen=True)
class Telescope:
    aperture: float = 0.28  # m
    obstruction: float = 0.34  # of the diameter
    coma_nm: float = 0.0  # errors of the optics, rms path difference
    spherical_nm: float = 0.0
    defocus_nm: float = 0.0


@dataclass(frozen=True)
class Wave:
    """A part of the light a colour channel sees."""

    nm: float
    weight: float
    channel: int
    # where the air puts it on the picture (arcsec; dispersion): from `low` to `high`, evenly spread along that line
    low: tuple[float, float] = (0.0, 0.0)
    high: tuple[float, float] = (0.0, 0.0)


def r0_of(seeing_arcsec: float, nm: float = SEEING_NM) -> float:
    """Fried's parameter at nm, from the seeing (FWHM at 500 nm of a long exposure through a large telescope)."""
    return 0.98 * SEEING_NM * 1e-9 / (seeing_arcsec * ARCSEC) * (nm / SEEING_NM) ** 1.2


def spectrum(f2: np.ndarray, r0: float, outer: float) -> np.ndarray:
    """Von Karman's spectrum of the path difference (m^2 per (cycle/m)^2) at the squared frequency f2; r0 at 500 nm."""
    f0 = 0.0 if math.isinf(outer) else 1.0 / outer
    with np.errstate(divide="ignore"):
        phase = KOLMOGOROV * r0 ** (-5 / 3) * (f2 + f0 * f0) ** (-11 / 6)
    return phase * (SEEING_NM * 1e-9 / (2 * math.pi)) ** 2


def pupil(telescope: Telescope, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """(the opening on a grid of step dx, 0..1 with soft edges; the path difference by the optics' own errors, m)."""
    n = int(math.ceil(telescope.aperture / dx)) + 2
    over = 8
    c = (np.arange(n * over, dtype=np.float32) + 0.5) / over - n / 2
    r = np.hypot(c[None, :], c[:, None]) * dx * 2 / telescope.aperture
    fine = ((r <= 1.0) & (r >= telescope.obstruction)).astype(np.float32)
    mask = cv2.resize(fine, (n, n), interpolation=cv2.INTER_AREA)
    x = (np.arange(n) - (n - 1) / 2) * dx * 2 / telescope.aperture
    xx, yy = np.meshgrid(x, x)
    r2 = np.minimum(xx * xx + yy * yy, 1.0)
    opd = np.zeros((n, n))
    for rms, shape in ((telescope.coma_nm, (3 * r2 - 2) * xx), (telescope.spherical_nm, 6 * r2 * r2 - 6 * r2 + 1),
                       (telescope.defocus_nm, 2 * r2 - 1)):
        if rms:
            shape = shape - (shape * mask).sum() / mask.sum()
            opd += rms * 1e-9 * shape / math.sqrt((shape * shape * mask).sum() / mask.sum())
    return mask, opd.astype(np.float32)


class Screen:
    """One layer: path differences (m) on a grid that wraps around, and the tilt a telescope sees at every place of it."""

    def __init__(self, layer: Layer, r0: float, outer: float, n: int, dx: float, mask: np.ndarray, rng: np.random.Generator,
                 waves: np.ndarray | None = None) -> None:
        """waves: complex white noise (n, n) to make it from (so that two screens can share one drawing)."""
        self.layer, self.n, self.dx = layer, n, dx
        self.size = n * dx
        df = 1.0 / self.size
        f = np.fft.fftfreq(n, dx).astype(np.float32)
        f2 = f[None, :] ** 2 + f[:, None] ** 2
        f2[0, 0] = 1.0
        # layer strengths add up as r0^(-5/3)
        r0_layer = r0 * layer.share ** (-3 / 5)
        amp = np.sqrt(spectrum(f2, r0_layer, outer)).astype(np.float32) * df
        amp[0, 0] = 0.0
        if waves is None:
            waves = _white(rng, n)
        spec = cv2.merge([waves[0] * amp, waves[1] * amp])
        path = cv2.dft(spec, flags=cv2.DFT_INVERSE)[..., 0]  # (not divided by n^2: the sum over the waves, as wanted)
        m = mask.shape[0]
        self.path = cv2.copyMakeBorder(path, 0, m, 0, m, cv2.BORDER_WRAP)
        # the tilt of the best plane through the opening: sum(x path) / sum(x^2), for the opening at every place (every `step`)
        x = (np.arange(m, dtype=np.float32) - (m - 1) / 2) * dx
        gx = mask * x[None, :]
        norm = float((gx * x[None, :]).sum())
        self.step = 4 if m >= 48 else 2 if m >= 24 else 1  # (n is a multiple of it)
        tilts = []
        for kernel in (gx / norm, gx.T / norm):
            t = cv2.filter2D(path, cv2.CV_32F, kernel, anchor=(0, 0),
                             borderType=cv2.BORDER_WRAP) if m < 12 else _correlate(path, kernel)
            tilts.append(t[::self.step, ::self.step])
        self.tilt = cv2.merge(tilts)  # (rad)
        # the slow waves
        self.f_slow, self.c_slow = _slow_waves(r0_layer, outer, df, rng)
        a = math.radians(layer.direction)
        self.velocity = np.array([math.cos(a), math.sin(a)]) * layer.wind
        self.start = rng.uniform(0, self.size, 2)

    def place(self, t: float) -> np.ndarray:
        """Where on the screen the opening's corner is for the middle of the field, at time t (m; not wrapped)."""
        return self.start + self.velocity * t

    def tilt_at(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) tilt in x and y (rad) for the opening's corner at xy (..., 2) metres."""
        xy = np.asarray(xy)
        p = (xy / self.dx % self.n) / self.step
        shape = p.shape[:-1]
        q = p.reshape(-1, 1, 2).astype(np.float32)
        # (one row and column more for the wrap)
        t = cv2.remap(self._wrapped(), q[..., 0], q[..., 1], cv2.INTER_LINEAR).reshape(*shape, 2)
        return t + self._slow_tilt(xy)

    def _wrapped(self) -> np.ndarray:
        w = self.__dict__.get("_tilt_wrapped")
        if w is None:
            w = self._tilt_wrapped = cv2.copyMakeBorder(self.tilt, 0, 2, 0, 2, cv2.BORDER_WRAP)
        return w

    def _slow_tilt(self, xy: np.ndarray) -> np.ndarray:
        """These waves are longer than the screen: over the opening they are planes."""
        ph = 2 * math.pi * (np.asarray(xy, np.float64) @ self.f_slow.T)  # (..., waves)
        slope = -(self.c_slow.real * np.sin(ph) + self.c_slow.imag * np.cos(ph)) * 2 * math.pi
        return (slope @ self.f_slow).astype(np.float32)


def _white(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.standard_normal((n, n), np.float32), rng.standard_normal((n, n), np.float32)


def _correlate(path: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """sum over (i, j) of kernel[i, j] path[y + i, x + j], wrapping around."""
    k = np.zeros_like(path)
    k[:kernel.shape[0], :kernel.shape[1]] = kernel
    s = cv2.mulSpectrums(cv2.dft(path), cv2.dft(k), 0, conjB=True)
    return cv2.dft(s, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE)


def _slow_waves(r0: float, outer: float, df: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    f, c = [], []
    for level in range(1, SUBHARMONICS + 1):
        d = df / 3 ** level
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                a, b = rng.standard_normal(2)
                if i or j:
                    f.append((i * d, j * d))
                    c.append(complex(a, b) * math.sqrt(float(spectrum(np.float64((i * i + j * j) * d * d), r0, outer))) * d)
    return np.array(f), np.array(c)


class Air:
    """All layers together, for one telescope and one picture scale.

    Only this class and `Blur` know how the pupil's grid and the picture's pixels belong together: a Fourier transform of n
    points of the pupil's grid gives pixels of nm / (n dx). So each wavelength has its own n for the same pixel (`sizes`)."""

    REF_NM = 540.0

    def __init__(self, seeing: float, telescope: Telescope, scale: float, seed: int, layers: tuple[Layer, ...] = LAYERS,
                 outer: float = 25.0, points: int = 72, n: int = 4096, screens: bool = True) -> None:
        """scale: arcsec per pixel of the picture; points: n for 540 nm (the blur is then worked out on a field of points x
        scale);
        screens=False: only the numbers, no air."""
        self.seeing, self.telescope, self.scale, self.outer, self.layers = seeing, telescope, scale, outer, layers
        self.points = max(points,
                          cv2.getOptimalDFTSize(int(math.ceil(2.3 * telescope.aperture * scale * ARCSEC
                                                              / (self.REF_NM * 0.8e-9)))))
        self.dx = self.REF_NM * 1e-9 / (self.points * scale * ARCSEC)
        self.r0 = r0_of(seeing) if seeing > 0 else math.inf
        self.mask, self.optics = pupil(telescope, self.dx)
        rng = np.random.default_rng([seed, 1])
        self.screens = [Screen(la, self.r0, outer, n, self.dx, self.mask,
                               rng) for la in layers] if seeing > 0 and screens else []

    def size_for(self, nm: float) -> int:
        """The points of the Fourier transform for this wavelength: the nearest that is fast."""
        want = self.points * nm / self.REF_NM
        return min((cv2.getOptimalDFTSize(k) for k in range(8, int(2 * want))), key=lambda k: abs(k - want))

    def places(self, screen: Screen, t: float, field_px: np.ndarray) -> np.ndarray:
        """Where the rays from these places of the picture (..., 2; px from the middle) pass a layer, m."""
        return screen.place(t) + screen.layer.height * self.scale * ARCSEC * np.asarray(field_px)

    def shift(self, t: float, field_px: np.ndarray) -> np.ndarray:
        """How far the air moves these places of the picture at time t: (..., 2) px, x and y. This is the slope of the best
        plane through the wavefront. The centre of light lies up to a pixel beside it (coma); stacks made with the plane's slope
        keep more fine detail (measured)."""
        field_px = np.asarray(field_px, np.float64)
        out = np.zeros(field_px.shape, np.float32)
        for s in self.screens:
            out += s.tilt_at(self.places(s, t, field_px))
        return out / np.float32(self.scale * ARCSEC)

    def wavefronts(self, t: float, field_px: np.ndarray) -> np.ndarray:
        """(k, m, m) path differences (m) over the opening for k places of the picture, their planes taken out, with the optics'
        errors."""
        m = self.mask.shape[0]
        out = np.empty((len(field_px), m, m), np.float32)
        out[:] = self.optics
        for s in self.screens:
            at = np.floor(self.places(s, t, field_px) / self.dx + 0.5).astype(np.int64) % s.n
            p = s.path
            for o, (x, y) in zip(out, at.tolist()):
                cv2.add(o, p[y:y + m, x:x + m], dst=o)
        flat = out.reshape(len(out), -1)
        flat -= (flat @ self._plane[0]) @ self._plane[1]
        return out

    @property
    def _plane(self) -> tuple[np.ndarray, np.ndarray]:
        """(to measure mean, slope x and slope y of the opening; to rebuild them)."""
        p = self.__dict__.get("_plane_")
        if p is None:
            m = self.mask.shape[0]
            x = (np.arange(m, dtype=np.float32) - (m - 1) / 2) * self.dx
            w = self.mask.ravel()
            basis = np.stack([np.ones(m * m, np.float32), np.tile(x, m), np.repeat(x, m)])
            p = self._plane_ = ((basis * w / (basis * basis * w).sum(axis=1, keepdims=True)).T.astype(np.float32), basis)
        return p

    def to_json(self) -> dict:
        return {"seeing_arcsec_500nm": self.seeing, "r0_m_500nm": None if math.isinf(self.r0) else round(self.r0, 4),
                "outer_scale_m": self.outer, "layers": [asdict(la) for la in self.layers], "pupil_step_m": self.dx,
                "telescope": asdict(self.telescope)}


class Blur:
    """Blurs pictures of one size with the air's blur of a moment. Parts that hold nothing are left alone.

    waves: what each channel sees (one PSF each); pixel: also the averaging over a square pixel; step: distance of the places
    where the blur is worked out, px (None: about 3.6 arcsec)."""

    def __init__(self, air: Air, shape: tuple[int, int], waves: list[Wave], channels: int, pixel: float = 1.0,
                 step: int | None = None, margin: int | None = None) -> None:
        self.air, self.shape, self.waves, self.channels = air, shape, waves, channels
        fwhm = math.hypot(air.seeing, 0.25 / air.telescope.aperture * 0.4) / air.scale
        self.margin = margin or max(12, int(math.ceil(1.5 * fwhm)))
        want = step or max(12, int(round(3.6 / air.scale)))
        self.f = cv2.getOptimalDFTSize(2 * want + 2 * self.margin)
        self.f += self.f & 1
        self.step = step or (self.f - 2 * self.margin) // 2
        h, w = shape
        self.nodes_y, self.nodes_x = (self._nodes(k) for k in (h, w))
        d = self.step
        # adds up to 1 with its neighbours
        ramp = np.sin(np.pi / 2 * (np.arange(2 * d, dtype=np.float32) + 0.5) / (2 * d) * 2) ** 2
        self.window = np.outer(ramp, ramp).astype(np.float32)
        self.tiles = [(y, x) for y in self.nodes_y for x in self.nodes_x]
        # the middle of each part, from the middle of the picture
        self.field = np.array([(x - 0.5 - (w - 1) / 2, y - 0.5 - (h - 1) / 2) for y, x in self.tiles])
        self.sizes = [air.size_for(wv.nm) for wv in waves]
        self.real_nm = [air.REF_NM * n / air.points for n in self.sizes]
        self.kernels = [self._extra(wv, pixel) for wv in waves]
        self.norm = [1.0 / (n * n * float((air.mask ** 2).sum())) for n in self.sizes]
        self.best = float(air.mask.sum()) ** 2

    def _nodes(self, k: int) -> list[int]:
        """Middles of the parts, so that every pixel has two neighbours in each direction."""
        d = self.step
        n = int(math.ceil(k / d)) + 1
        first = (k - (n - 1) * d) // 2
        return [first + i * d for i in range(n)]

    def _extra(self, wv: Wave, pixel: float) -> np.ndarray:
        """The spectrum of what does not change: the pixel's square, the atmosphere's dispersion."""
        f = self.f
        u = np.fft.fftfreq(f)
        ux, uy = np.meshgrid(u, u)
        s = self.air.scale
        lo, hi = np.array(wv.low) / s, np.array(wv.high) / s
        mid, half = (lo + hi) / 2, hi - lo
        k = np.sinc(ux * pixel) * np.sinc(uy * pixel) * np.sinc(ux * half[0] + uy * half[1])
        k = k * np.exp(-2j * np.pi * (ux * mid[0] + uy * mid[1]))
        # the opening's sharp edge throws some light far out, which its coarse grid does not have: it only lowers the contrast a
        # little
        m = self.air.mask
        k *= float((m * m).sum() / m.sum())
        k[0, 0] = 1.0
        kernel = np.fft.ifft2(k).real.astype(np.float32)  # (the highest frequency of an even size has no phase: real part)
        return cv2.dft(kernel)

    def active(self, scene: np.ndarray, threshold: float) -> np.ndarray:
        """Which parts hold (or are near) something brighter than threshold."""
        lum = scene if scene.ndim == 2 else scene.max(axis=2)
        r = self.step + self.margin
        big = cv2.copyMakeBorder((lum > threshold).astype(np.float32), r, r, r, r, cv2.BORDER_CONSTANT)
        total = cv2.integral(big)
        out = []
        for y, x in self.tiles:
            (h, w), box = big.shape[:2], ((y, 0), (x, 1), (y + 2 * r, 0), (x + 2 * r, 1))
            y0, x0, y1, x1 = (int(np.clip(v, 0, (h, w)[axis])) for v, axis in box)
            out.append(total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] > 0)
        return np.array(out)

    def psf(self, wave: int, re: np.ndarray, im: np.ndarray, buf: np.ndarray) -> np.ndarray:
        """The blur's picture (n, n) for one wavelength, its middle at (0, 0), wrapping around. Sum 1."""
        m = re.shape[0]
        buf[:m, :m, 0], buf[:m, :m, 1] = re, im
        g = cv2.dft(buf, nonzeroRows=m)
        cv2.multiply(g, g, dst=g, scale=self.norm[wave])
        return cv2.transform(g, _SUM)

    def apply(self, scene: np.ndarray, moments: list[float], active: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """The scene (h, w) or (h, w, c), already bent by the mean shift of these moments, blurred: every moment gives one part
        of the exposure. Also how good the air was: the height of the green blur's peak against that of a perfect telescope
        (Strehl).

        With several moments the waves are dealt out to them in turn, so that more moments do not cost more."""
        air, f, d, mg = self.air, self.f, self.step, self.margin
        planes = [scene] if scene.ndim == 2 else [scene[..., c] for c in range(scene.shape[2])]
        some = active is not None and active.any()  # (no planet in the picture at this moment: all parts are made)
        idx = np.flatnonzero(active) if some else np.arange(len(self.tiles))
        field = self.field[idx]
        fronts = [air.wavefronts(t, field) for t in moments]
        if len(moments) > 1:  # how each moment's shift differs from the mean one
            shifts = np.stack([air.shift(t, field) for t in moments])
            shifts = (shifts - shifts.mean(axis=0)) * (air.scale * ARCSEC)
            for w, s in zip(fronts, shifts):
                w.reshape(len(w), -1)[:] += s @ air._plane[1][1:]
        m = air.mask.shape[0]
        amp = np.broadcast_to(air.mask, (len(idx), m, m)).reshape(-1, m).copy()
        jobs = []  # (wave, weight, cos, sin)
        for k, wv in enumerate(self.waves):
            jobs_of = [t for t in range(len(moments)) if len(self.waves) < 2 * self.channels
                       or (t + k) % 2 == 0] or [k % len(moments)]
            for t in jobs_of:
                re, im = cv2.polarToCart(amp, fronts[t].reshape(-1, m) * np.float32(2 * math.pi / (self.real_nm[k] * 1e-9)))
                jobs.append((k, wv.weight / len(jobs_of), re.reshape(-1, m, m), im.reshape(-1, m, m)))
        h, w = self.shape
        r = 2 * d + mg
        padded = [cv2.copyMakeBorder(p, r, r, r, r, cv2.BORDER_REPLICATE) for p in planes]
        out = [np.zeros((h + 4 * d, w + 4 * d), np.float32) for _ in planes]
        bufs = {n: np.zeros((n, n, 2), np.float32) for n in self.sizes}
        q = np.zeros((f, f), np.float32)
        still = np.ones(len(self.tiles), bool)
        still[idx] = False
        peak = peaks = 0.0
        for j, i in enumerate(idx):
            y, x = self.tiles[i][0] + d, self.tiles[i][1] + d
            otf = [None] * self.channels
            for k, weight, re, im in jobs:
                n = self.sizes[k]
                p = self.psf(k, re[j], im[j], bufs[n])
                if self.waves[k].channel == self.channels // 2:
                    peak += weight * float(p[0, 0]) / (self.best * self.norm[k])
                    peaks += weight
                o = cv2.dft(_wrap(p, f, q))
                o = cv2.mulSpectrums(o, self.kernels[k], 0)
                c = self.waves[k].channel
                otf[c] = cv2.multiply(o, weight) if otf[c] is None else cv2.scaleAdd(o, weight, otf[c])
            for c, o in enumerate(otf):
                # the part's corner in the padded picture; its middle 2 d are used
                part = padded[c][y:y + f, x:x + f]
                if part.shape != (f, f):
                    part = cv2.copyMakeBorder(part, 0, f - part.shape[0], 0, f - part.shape[1], cv2.BORDER_REPLICATE)
                g = cv2.dft(cv2.mulSpectrums(cv2.dft(part), o, 0), flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
                to = out[c][y:y + 2 * d, x:x + 2 * d]
                cv2.accumulateProduct(g[mg:mg + 2 * d, mg:mg + 2 * d], self.window, to)
        if still.any():
            for i in np.flatnonzero(still):
                y, x = self.tiles[i][0] + d, self.tiles[i][1] + d
                for c in range(len(planes)):
                    to = out[c][y:y + 2 * d, x:x + 2 * d]
                    cv2.accumulateProduct(padded[c][y + mg:y + mg + 2 * d, x + mg:x + mg + 2 * d], self.window, to)
        out = [o[2 * d:2 * d + h, 2 * d:2 * d + w] for o in out]
        return (out[0].copy() if scene.ndim == 2 else cv2.merge(out)), peak / peaks if peaks else 1.0


_SUM = np.ones((1, 2), np.float32)


def _wrap(p: np.ndarray, f: int, q: np.ndarray) -> np.ndarray:
    """p (n, n) with its middle at (0, 0), wrapping around, as (f, f) in the same way. q: to work in."""
    n = p.shape[0]
    if n == f:
        return p
    a = min(n, f)
    lo, hi = (a + 1) // 2, a // 2
    if n < f:
        q[:] = 0
    q[:lo, :lo], q[:lo, f - hi:] = p[:lo, :lo], p[:lo, n - hi:]
    q[f - hi:, :lo], q[f - hi:, f - hi:] = p[n - hi:, :lo], p[n - hi:, n - hi:]
    return q


def perfect_psf(telescope: Telescope, nm: float, scale: float, n: int, pixel: float = 0.0) -> np.ndarray:
    """The spectrum (cv2's packed form) of a perfect telescope's blur for pictures of n x n px: only diffraction. For any
    scale."""
    f = np.fft.fftfreq(n) / (scale * ARCSEC)  # cycles per radian
    ux, uy = np.meshgrid(f, f)
    otf = annulus_otf(np.hypot(ux, uy) * nm * 1e-9 / telescope.aperture, telescope.obstruction)
    if pixel:
        otf = otf * np.sinc(ux * scale * ARCSEC * pixel) * np.sinc(uy * scale * ARCSEC * pixel)
    return cv2.dft(np.fft.ifft2(otf).real.astype(np.float32))


def annulus_otf(v: np.ndarray, eps: float) -> np.ndarray:
    """How much contrast an opening with a central obstruction passes at frequency v (1 = the limit D / wavelength). O'Neill
    1956."""
    v = np.abs(np.asarray(v, np.float64))

    def lens(r1: float, r2: float) -> np.ndarray:
        """The common area of two circles whose middles are 2 v apart (radius 1 = the opening's)."""
        d = 2 * v
        out = np.zeros_like(d)
        inside = d <= abs(r1 - r2)
        out[inside] = math.pi * min(r1, r2) ** 2
        m = ~inside & (d < r1 + r2)
        dm = d[m]
        a = np.arccos(np.clip((dm * dm + r1 * r1 - r2 * r2) / (2 * dm * r1), -1, 1))
        b = np.arccos(np.clip((dm * dm + r2 * r2 - r1 * r1) / (2 * dm * r2), -1, 1))
        k = 0.5 * np.sqrt(np.maximum((-dm + r1 + r2) * (dm + r1 - r2) * (dm - r1 + r2) * (dm + r1 + r2), 0))
        out[m] = r1 * r1 * a + r2 * r2 * b - k
        return out

    if eps <= 0:
        return lens(1.0, 1.0) / math.pi
    return (lens(1.0, 1.0) - 2 * lens(1.0, eps) + lens(eps, eps)) / (math.pi * (1 - eps * eps))


def bend(scene: np.ndarray, shift: np.ndarray, zoom: int = 1, offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """The scene as the bent light shows it: what belongs at x is seen at x + shift(x). scene: `zoom` times finer than the
    result; shift (h, w, 2): px of the result; offset: a shift of everything on top."""
    h, w = shift.shape[:2]
    x = np.arange(w, dtype=np.float32) - np.float32(offset[0])
    y = (np.arange(h, dtype=np.float32) - np.float32(offset[1]))[:, None]
    mx, my = x - shift[..., 0], y - shift[..., 1]
    if zoom != 1:
        mx, my = mx * zoom + (zoom - 1) / 2, my * zoom + (zoom - 1) / 2
    return cv2.remap(scene, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class Nodes:
    """The places where the shift is looked up; between them it is smooth."""

    def __init__(self, shape: tuple[int, int], step: int = 8) -> None:
        h, w = shape
        self.shape = shape
        ny, nx = max(2, int(math.ceil(h / step)) + 1), max(2, int(math.ceil(w / step)) + 1)
        x, y = np.linspace(0, w - 1, nx), np.linspace(0, h - 1, ny)
        self.field = np.stack(np.meshgrid(x - (w - 1) / 2, y - (h - 1) / 2), axis=-1)
        sx, sy = np.float32((nx - 1) / max(1, w - 1)), np.float32((ny - 1) / max(1, h - 1))
        self._m = np.meshgrid(np.arange(w, dtype=np.float32) * sx, np.arange(h, dtype=np.float32) * sy)

    def dense(self, values: np.ndarray) -> np.ndarray:
        """(h, w, 2) from the values at the nodes."""
        return cv2.remap(values, self._m[0], self._m[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --- the theory, to check against -----------------------------------------------------------------------------------


def tilt_variance(aperture: float, r0: float, outer: float, obstruction: float = 0.0, apart: float | None = None) -> float:
    """The variance (rad^2, one axis) of the tilt of the best plane through the opening, by summing up the spectrum. r0 at 500
    nm.
    apart: the variance of the difference of two openings so many metres apart instead (the mean of both axes)."""
    f = np.logspace(-6, math.log10(200.0 / aperture), 40000)
    df = np.gradient(f)
    x, y = np.meshgrid(*[(np.arange(201) - 100) / 100 * aperture / 2] * 2)
    r = np.hypot(x, y)
    on = (r <= aperture / 2) & (r >= obstruction * aperture / 2)
    xs = x[on]
    # the filter's response along x to a wave along x: sum x sin(2 pi f x) / sum x^2; averaged over directions by the wave along
    # r
    hist, edges = np.histogram(xs, 200)
    mid = (edges[1:] + edges[:-1]) / 2
    resp = np.array([(hist * mid * np.sin(2 * math.pi * k * mid)).sum() for k in f]) / (xs ** 2).sum()
    # a wave along angle a tilts the plane along itself; one axis gets half of the squared length
    both = 1.0 if apart is None else 2 * (1 - _j0(2 * math.pi * f * apart))
    return float((spectrum(f * f, r0, outer) * resp ** 2 * both * 2 * math.pi * f * df).sum() / 2)


def long_exposure_otf(seeing: float, nm: float, telescope: Telescope, outer: float, sep: np.ndarray) -> np.ndarray:
    """The contrast of a long exposure for waves of nm / sep radians (sep: metres in the opening): the air's structure function
    by summing up the spectrum, and the opening's own contrast."""
    f = np.logspace(-5, 3, 30000)
    g = spectrum(f * f, r0_of(seeing), outer) * 2 * math.pi * f * np.gradient(f)
    d = np.array([2 * (g * (1 - _j0(2 * math.pi * f * s))).sum() for s in sep]) * (2 * math.pi / (nm * 1e-9)) ** 2
    return np.exp(-d / 2) * annulus_otf(sep / telescope.aperture, telescope.obstruction)


def long_exposure_fwhm(seeing: float, nm: float, telescope: Telescope, outer: float) -> float:
    """FWHM (arcsec) of the long exposure."""
    sep = np.linspace(1e-4, telescope.aperture, 300)
    otf = long_exposure_otf(seeing, nm, telescope, outer, sep)
    a = np.linspace(0, 6 * max(seeing, 0.3), 1200) * ARCSEC
    psf = np.array([(otf * _j0(2 * math.pi * sep / (nm * 1e-9) * v) * sep).sum() for v in a])
    k = int(np.argmax(psf < psf[0] / 2))
    x = a[k - 1] + (a[k] - a[k - 1]) * (psf[k - 1] - psf[0] / 2) / (psf[k - 1] - psf[k])
    return float(2 * x / ARCSEC)


def _j0(x: np.ndarray) -> np.ndarray:
    """The Bessel function J0 (Abramowitz & Stegun 9.4.1 and 9.4.3)."""
    x = np.abs(np.asarray(x, np.float64))
    t = np.minimum(x, 3.0) / 3
    t2 = t * t
    small = 1 + t2 * (-2.2499997 + t2 * (1.2656208 + t2 * (-0.3163866 + t2 * (0.0444479 + t2 * (-0.0039444 + t2 * 0.00021)))))
    y = 3 / np.maximum(x, 3.0)
    f0 = 0.79788456 + y * (-0.00000077 + y
                           * (-0.0055274 + y * (-0.00009512 + y * (0.00137237 + y * (-0.00054125 + y * 0.00013558)))))
    th = np.maximum(x, 3.0) - 0.78539816 + y * (-0.04166397 + y * (-0.00003954 + y * (0.00262573 + y * (-0.00054125 + y * (
        -0.00029333 + y * 0.00013558)))))
    return np.where(x <= 3, small, f0 * np.cos(th) / np.sqrt(np.maximum(x, 3.0)))

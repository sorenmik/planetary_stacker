"""From a stack to a finished picture: sharpened as far as its two halves agree, a clean limb, noise out, colour, light.

The way, each step measured rather than set by taste:

1. The sky's level is taken out, the colours are laid on each other, the disk and its limb are fitted (disk.py). The limb's
   softness gives the blur (blur.py).
2. The two halves are compared at each detail size (detail.py): that gives the power of the real detail S(k) and of the noise
   N(k) of the stack.
3. Sharpening is a Wiener filter (Wiener 1949): each detail size is brought back by 1 / blur(k) and then kept by
   S / (S + N), the part of it that is real. Nothing is set by hand: where the halves stop agreeing, the filter stops. That
   this is the right amount is checked the direct way: one half is filtered and compared with the *other* half's data
   (cross-validation); the error is smallest at the strength the filter chose (`Finisher.cross_validation`).
   Richardson-Lucy (Richardson 1972, Lucy 1974) is the second method; its number of rounds is found the same way.
4. The limb is not sharpened: the fitted disk is taken out before and put back with a clean edge after (disk.py).
5. Noise that is left is taken out place by place, layer by layer (wavelets.py), by what the halves' difference says the
   noise is there; colour noise more firmly than brightness noise.
6. Colour from the object's known colour (colour.py), then light (light.py).

`Finisher` keeps every step's result and repeats only what a changed setting needs, so sliders are live.
"""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from ..jobs import Job
from ..model import FinishSettings, Picture, Stack
from . import colour as colour_
from . import detail as detail_
from . import disk, light, wavelets
from .blur import Blur, freq_grid, from_spectrum, from_telescope

# The blur is known only roughly, and worst where it has left least. With `doubt` the filter is otf / (otf^2 + doubt^2)
# instead of 1 / otf: the same where much is left, at most 1 / (2 * doubt) where the blur left `doubt` of the contrast, and
# falling again beyond. Without it, whatever a stack holds that is sharper than its blur (dust shadows, fixed pattern,
# seams) is made a hundred times stronger.
DOUBT = 0.04
# The sharpening filter has already weighed every detail size by how much of it is noise. What is left to do place by place
# is mostly in the finest layers; in the coarser ones a second weighing costs real detail (measured against the truth).
NOISE_BY_LAYER = (1.0, 0.7, 0.3)
STRENGTH_BASE = 16.0  # strength +1: the noise counted as 16 times weaker than measured; -1: 16 times stronger
PAD = 32
TABLE = 4097


def _chans(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return a[..., None] if a.ndim == 2 else a


def _padded(a: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = a.shape
    H, W = cv2.getOptimalDFTSize(h + 2 * PAD), cv2.getOptimalDFTSize(w + 2 * PAD)
    W += W % 2
    return cv2.copyMakeBorder(a, PAD, H - h - PAD, PAD, W - w - PAD, cv2.BORDER_REFLECT), (H, W)


def _filtered(a: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """One colour through a filter given for the padded picture's transform."""
    p, shape = _padded(a)
    return np.fft.irfft2(np.fft.rfft2(p) * gain, s=shape)[PAD:PAD + a.shape[0], PAD:PAD + a.shape[1]].astype(np.float32)


def _padded_shape(shape: tuple[int, int]) -> tuple[int, int]:
    H, W = cv2.getOptimalDFTSize(shape[0] + 2 * PAD), cv2.getOptimalDFTSize(shape[1] + 2 * PAD)
    return H, W + W % 2


def keep_weight(d: detail_.Detail, k: np.ndarray, strength: float = 0.0, half: bool = False) -> np.ndarray:
    """The part of each detail size that is real, 0..1, at the frequencies k: S / (S + N) from the two halves.

    strength: -1 .. +1, the noise counted as stronger or weaker than measured (0: as measured).
    half: for one half alone (twice the noise) instead of the whole stack."""
    s = np.maximum(d.signal if d.real is None else d.real, 0.0).astype(np.float64)
    n = np.maximum(d.noise, 1e-30).astype(np.float64) * (2.0 if half else 1.0)
    if d.real is not None:  # what the halves share falsely is noise too, and adding the halves does not lessen it
        n = n + np.maximum(np.asarray(d.signal, np.float64) - s, 0.0)
    if len(s) > 4:
        s = np.convolve(np.concatenate([s[:1], s, s[-1:]]), [0.25, 0.5, 0.25], mode="valid")
    # what the cross power of pure noise would give by chance is not signal
    chance = 2.0 * d.noise * 2.0 / np.sqrt(2.0 * np.maximum(d.modes, 1.0))
    s = np.where(s > chance, s, 0.0)
    snr = s / n * STRENGTH_BASE ** strength
    w = snr / (snr + 1.0)
    w[0] = max(w[0], w[1]) if len(w) > 1 else w[0]  # the first ring lost its slow changes to the base
    out = np.interp(k, d.freq, w, left=1.0, right=float(w[-1])).astype(np.float32)
    lo = d.freq[0]
    out = np.where(k < lo, 1.0 - (1.0 - w[0]) * (k / lo) ** 2, out)
    if d.cut:
        cut = d.cut * (1.0 + 0.5 * max(0.0, strength))
        out = out * np.where(k > cut, np.exp(-((k - cut) / (0.3 * cut)) ** 2), 1.0)
    return out.astype(np.float32)


class Finisher:
    """One stack, finished again and again with other settings. Only what a changed setting needs is done anew."""

    def __init__(self, stack: Stack) -> None:
        self.stack = stack
        self._prep: dict[bool, dict] = {}
        self._cache: dict[str, tuple[tuple, object]] = {}

    # ------------------------------------------------------------------ step 1: what does not depend on a slider
    def prepared(self, align_colours: bool = True, job: Job | None = None) -> dict:
        """The stack measured: sky, colour shift, outline, limb, blur, the halves compared. Done once."""
        if align_colours in self._prep:
            return self._prep[align_colours]
        job = job or Job()
        st = self.stack
        job.step(0.0, "Measuring the stack")
        img, a, b = _chans(st.image).copy(), _chans(st.half_a).copy(), _chans(st.half_b).copy()
        nc = img.shape[2]
        lum0 = img.mean(axis=2)
        lit0, _ = disk.lit_mask(lum0 - float(np.percentile(lum0, 0.5)))
        sky = light.sky_level(img, lit0)
        given = np.broadcast_to(np.asarray(st.black, np.float32).ravel(), (nc,)) if np.ndim(st.black) <= 1 else np.zeros(nc, np.float32)
        black = sky if sky is not None else given.copy()
        for x in (img, a, b):
            x -= black
        p: dict = {"black": black, "has_sky": sky is not None, "nc": nc}
        shifts = [(0.0, 0.0)] * nc
        if nc == 3 and align_colours:
            lit1, _ = disk.lit_mask(img.mean(axis=2))
            outlines = None
            if sky is not None and not st.surface:
                first = disk.find_outline(img.mean(axis=2), st.outline)
                outlines = [disk.find_outline(np.ascontiguousarray(img[..., c]), first) if first is not None else None for c in range(3)]
            shifts = colour_.channel_shifts(img, disk.soft_window(lit1, 0.06 * math.sqrt(max(float(lit1.sum()), 1.0)), 8.0), outlines)
            shifts = [v if math.hypot(*v) > 0.15 else (0.0, 0.0) for v in shifts]  # not worth resampling the picture for
            for x in (img, a, b):
                for c in (0, 2):
                    x[..., c] = colour_.shift_channel(np.ascontiguousarray(x[..., c]), *shifts[c])
        p["shifts"] = shifts
        lum = img.mean(axis=2)
        lit, level = disk.lit_mask(lum)
        p["lit"], p["level"] = lit, level
        job.step(0.15)
        scale = st.scale or st.meta.get_value("scale")
        p["scale"] = scale
        base = from_telescope(st.meta.get_value("aperture_mm"), st.meta.get_value("obstruction"), scale, nc == 3,
                              st.meta.get_value("filter"))
        seeing = st.meta.get_value("seeing_best") or st.meta.get_value("seeing")
        base = base.with_seeing(float(seeing) / scale if seeing and scale else 3.0)
        surface = bool(st.surface) or sky is None
        outline = None if surface else disk.find_outline(lum, st.outline)
        limb = disk.fit_limb(img, outline, base) if outline is not None else None
        job.step(0.5)
        p["outline"], p["limb"], p["surface"] = (limb.outline if limb else outline), limb, surface
        if limb is not None:
            sharp = limb.sharp(lum.shape)
            p["model_sharp"], p["model_blur"] = sharp, limb.through(sharp)
            guess = limb.blur.fwhm(min(1, nc - 1))
        else:
            guess = base.fwhm(min(1, nc - 1))
        # the halves compared inside the lit part, well away from its edge
        margin = float(np.clip(1.5 * guess, 3.0, 0.2 * math.sqrt(max(lit.sum(), 1.0))))
        window = disk.soft_window(lit, margin, 2 * margin)
        if window.sum() < 150:
            window = disk.soft_window(lit, 1.0, 3.0)
        p["window"] = window
        model = p.get("model_blur")
        ra, rb = (a - model, b - model) if model is not None else (a, b)
        p["halves"] = not (st.half_a is st.half_b or np.array_equal(st.half_a, st.half_b))
        if p["halves"]:
            p["detail"] = detail_.compare(ra.mean(axis=2), rb.mean(axis=2), window, scale)
            p["detail_c"] = [detail_.compare(ra[..., c], rb[..., c], window, scale) for c in range(nc)] if nc > 1 else [p["detail"]]
        else:
            # a picture without halves (from another program): the noise is guessed, and made up for the noise removal
            p["detail"] = detail_.single(ra.mean(axis=2), window, scale)
            p["detail_c"] = [detail_.single(ra[..., c], window, scale) for c in range(nc)] if nc > 1 else [p["detail"]]
            rng = np.random.default_rng(1)
            for c in range(nc):
                made = float(np.sqrt(p["detail_c"][c].noise[0])) * rng.standard_normal(lum.shape).astype(np.float32)
                a[..., c], b[..., c] = img[..., c] + made, img[..., c] - made
        job.step(0.8)
        d = p["detail"]
        mid = min(1, nc - 1)
        spec = from_spectrum(d.freq, d.signal, d.noise, d.modes, base)
        p["blur_spectrum"] = spec
        if limb is not None:
            blurs = [limb.blur_of(c) for c in range(nc)]
            # a stack aligned in patches can have a limb softer than its inside (no patch sits on the limb): when the detail
            # inside says clearly less blur than the limb, the inside counts
            if spec is not None:
                most = 1.25 * spec.fwhm(mid)
                have = blurs[mid].fwhm(mid)
                if have > most:
                    blurs = [replace(b.with_seeing(b.seeing * most / have), source="limb and detail") for b in blurs]
        else:
            blurs = [spec or base] * nc
        p["blurs"] = blurs
        ring_k = d.freq.astype(np.float32)
        d.trust(blurs[mid].otf(ring_k, mid))
        for c, dc in enumerate(p["detail_c"]):
            if dc is not d:
                dc.trust(blurs[c].otf(ring_k[:len(dc.freq)], c))
        p["img"], p["a"], p["b"] = img, a, b
        p["certainty"] = detail_.certainty(ra.mean(axis=2), rb.mean(axis=2), window, d.detail_px)
        p["means"] = np.array([float(img[..., c][lit].sum()) for c in range(nc)])
        # where sharpening is done: the object and a little around it, not the empty sky (it holds only noise)
        grow = int(max(4, 2 * guess))
        near = cv2.dilate(lit.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        p["near"] = cv2.GaussianBlur(near.astype(np.float32), (0, 0), max(2.0, grow / 2))
        job.step(1.0)
        self._prep[align_colours] = p
        return p

    def _blurs(self, p: dict, s: FinishSettings) -> list[Blur]:
        """The blur of each colour; with a width typed in, the measured ones made wider or narrower to that width."""
        blurs = p["blurs"]
        if s.psf_fwhm is None:
            return blurs
        want = float(s.psf_fwhm) / (p["scale"] or 1.0)
        mid = min(1, p["nc"] - 1)
        lo, hi = 0.0, 80.0
        ratio = [max(b.seeing, 0.05) / max(blurs[mid].seeing, 0.05) for b in blurs]
        for _ in range(24):
            m = 0.5 * (lo + hi)
            if blurs[mid].with_seeing(m).fwhm(mid) < want:
                lo = m
            else:
                hi = m
        return [replace(b.with_seeing(0.5 * (lo + hi) * r), source="typed in") for b, r in zip(blurs, ratio)]

    def _step(self, name: str, key: tuple, make):
        old = self._cache.get(name)
        if old is not None and old[0] == key:
            return old[1]
        value = make()
        self._cache[name] = (key, value)
        return value

    # ------------------------------------------------------------------ step 2: sharpening
    def cross_validation(self, align_colours: bool = True) -> dict:
        """The check of the automatic strength: one half is filtered with each strength and compared with the other half's
        data, inside the disk. {"strength": [...], "error": [...], "best": strength with the smallest error}. The error is
        the mean square difference between the filtered half, seen through the blur again, and the other half."""
        p = self.prepared(align_colours)
        return self._step("cv", (align_colours,), lambda: _cross_validation(p["detail"]))

    def _sharpen(self, p: dict, s: FinishSettings) -> dict:
        blurs = self._blurs(p, s)
        img, a, b, nc = p["img"], p["a"], p["b"], p["nc"]
        d = p["detail"]
        # the disk model where a disk was fitted; for Saturn (its rings have edges too), for a Moon or a crescent against the
        # sky and wherever no disk was found: the model of plain edges
        by_limb = p.get("model_sharp") is not None and self.stack.meta.get_value("object") != "saturn"
        edges = None
        if s.clean_limb and not by_limb and p["has_sky"]:
            edges = self._step("edges", (s.align_colours, s.psf_fwhm), lambda: _edge_model(p, blurs))
        use_model = s.clean_limb and (by_limb or edges is not None)
        if use_model:
            model_sharp = p["model_sharp"] if by_limb else edges[0]
            if not by_limb:
                model_blur = edges[1]
            else:
                model_blur = p["model_blur"] if s.psf_fwhm is None else p["limb"].through(model_sharp, blurs)
            # the clean edge: as soft as the finest detail that is real, and never sharper than the pixels can show
            soft = float(np.clip(d.detail_px / 2.27, 1.0, 6.0)) / 2.355
            model_clean = cv2.GaussianBlur(model_sharp, (0, 0), soft)
            if model_clean.ndim == 2:
                model_clean = model_clean[..., None]
            res = img - model_blur
        else:
            res, model_clean = img, None
        noise = 0.5 * (a - b)
        out: dict = {"blurs": blurs, "past": False}
        shape = _padded_shape(img.shape[:2])
        mid = min(1, nc - 1)
        if not s.auto or s.method == "none":
            layers = _six(s.layers) if not s.auto else [(1.0, 0.0)] * wavelets.LAYERS
            lay, rest = wavelets.split(res)
            nlay, nrest = wavelets.split(noise)
            sharp, nz = rest.copy(), nrest.copy()
            for j, (amount, den) in enumerate(layers):
                g = 1.0
                if den > 0:
                    g = wavelets.shrink_gain(wavelets.local_power(lay[j], j), wavelets.local_power(nlay[j], j), 2.0 * den)
                    g = _chans(g)
                sharp += amount * g * _chans(lay[j])
                nz += amount * g * _chans(nlay[j])
            sharp, nz = _chans(sharp), _chans(nz)
            out["layers"] = layers
            out["past"] = False
        else:
            cv = self.cross_validation(s.align_colours)
            strength = float(s.strength) + float(np.clip(cv["best"], -0.5, 0.5))
            # the filter depends on the detail size alone: worked out for 4097 sizes and looked up for every place
            table_k = np.linspace(0.0, 0.7072, TABLE, dtype=np.float32)
            keep = keep_weight(d, table_k, strength)
            index = self._step("index", (shape,), lambda: np.minimum(freq_grid(shape) * ((TABLE - 1) / 0.7072) + 0.5, TABLE - 1).astype(np.uint16))
            # the transforms of the pictures do not change with the strength: kept
            fwd = self._step("transforms", (s.align_colours, use_model, by_limb, s.psf_fwhm if use_model else None),
                             lambda: [(np.fft.rfft2(_padded(np.ascontiguousarray(res[..., c]))[0]),
                                       np.fft.rfft2(_padded(np.ascontiguousarray(noise[..., c]))[0])) for c in range(nc)])
            sharp, nz = np.empty_like(img), np.empty_like(img)
            h, w = img.shape[:2]
            gains = []
            for c in range(nc):
                otf = blurs[c].otf(table_k, c)
                doubt = DOUBT * 2.0 ** (-2.0 * min(s.strength, 1.0)) if s.strength > 0 else DOUBT
                gains.append(keep * otf / (otf * otf + doubt * doubt))
                gain = gains[-1][index]
                nz[..., c] = np.fft.irfft2(fwd[c][1] * gain, s=shape)[PAD:PAD + h, PAD:PAD + w]
                if s.method != "richardson-lucy":
                    sharp[..., c] = np.fft.irfft2(fwd[c][0] * gain, s=shape)[PAD:PAD + h, PAD:PAD + w]
            if s.method == "richardson-lucy":
                rounds = self._step("rl_rounds", (s.align_colours, s.psf_fwhm, use_model, by_limb),
                                    lambda: _rl_rounds(p, blurs[mid], mid, model_clean, res))
                n = int(np.clip(round(max(rounds["best"], 1) * 1.5 * 3.0 ** s.strength), 1, 120))
                for c in range(nc):
                    start = np.maximum((model_clean[..., c] if use_model else 0.0) + res[..., c], 1e-6)
                    x = richardson_lucy(np.maximum(img[..., c], 0.0), blurs[c], c, start, n)
                    sharp[..., c] = x - (model_clean[..., c] if use_model else 0.0)
                out["rounds"], out["rounds_found"] = n, rounds
            out["layers"] = _equivalent_layers(table_k, gains[mid], d, s.denoise)
            out["past"] = s.strength > 0.05
            out["strength_used"] = strength
        if use_model and not by_limb:
            sharp = sharp + model_clean
        if use_model and by_limb:
            width = max(2.0, blurs[mid].fwhm(mid))
            radius = p["limb"].outline.radius
            # what runs along the limb in the rest is the model's small misfit: it stays as it was, unsharpened
            sharp = sharp - p["limb"].along_limb(sharp - res, min(2.5 * width, 0.3 * radius), min(8.0 * width, 0.6 * radius))
            sharp = sharp + model_clean
        out["sharp"], out["noise"] = sharp, nz
        out["clean"] = ("disk" if by_limb else "edges") if use_model else "none"
        return out

    # ------------------------------------------------------------------ step 3: noise, place by place
    def _layers_for_noise(self, sh: dict, bal: np.ndarray, p: dict) -> dict:
        x, n = sh["sharp"] * bal, sh["noise"] * bal
        if p["has_sky"] and not p["surface"]:  # on a surface the dark side is no empty sky: the terminator fades into it
            x = x * _sky_kept(x.mean(axis=2), n.mean(axis=2), p["level"], sh["blurs"][min(1, p["nc"] - 1)].fwhm(min(1, p["nc"] - 1)))[..., None]
        count = len(NOISE_BY_LAYER)
        if x.shape[2] == 1:
            lay, rest = wavelets.split(x[..., 0], count)
            nlay, _ = wavelets.split(n[..., 0], count)
            return {"x": x, "lum": (lay, rest, [wavelets.local_power(v, j) for j, v in enumerate(lay)],
                                    [wavelets.local_power(v, j) for j, v in enumerate(nlay)])}
        lum, nlum = x.mean(axis=2), n.mean(axis=2)
        lay, rest = wavelets.split(lum, count)
        nlay, _ = wavelets.split(nlum, count)
        clay, crest = wavelets.split(x - lum[..., None], count)
        cnlay, _ = wavelets.split(n - nlum[..., None], count)
        return {"x": x,
                "lum": (lay, rest, [wavelets.local_power(v, j) for j, v in enumerate(lay)],
                        [wavelets.local_power(v, j) for j, v in enumerate(nlay)]),
                "chroma": (clay, crest, [wavelets.local_power(v, j) for j, v in enumerate(clay)],
                           [wavelets.local_power(v, j) for j, v in enumerate(cnlay)])}

    @staticmethod
    def _denoised(parts: dict, amount: float) -> np.ndarray:
        if amount <= 0:
            return parts["x"]
        lay, rest, power, npower = parts["lum"]
        lum = rest.copy()
        for j in range(len(lay)):
            lum += lay[j] * wavelets.shrink_gain(power[j], npower[j], amount * NOISE_BY_LAYER[j])
        if "chroma" not in parts:
            return lum[..., None]
        clay, crest, cpower, cnpower = parts["chroma"]
        chroma = crest.copy()
        for j in range(len(clay)):
            # colour noise shows as blotches long before brightness noise does: taken out more firmly
            chroma += clay[j] * wavelets.shrink_gain(cpower[j], cnpower[j], 1.6 * amount * NOISE_BY_LAYER[j])
        return lum[..., None] + chroma

    # ------------------------------------------------------------------ all of it
    def linear(self, settings: FinishSettings | None = None, job: Job | None = None) -> tuple[np.ndarray, FinishSettings, dict]:
        """The picture sharpened, noise taken out and balanced, still linear and with the sky at 0 (the shape of the stack's
        image); the settings as used; and the notes. For the bench and for parts that go on working with it."""
        s = settings or FinishSettings()
        job = job or Job()
        p = self.prepared(s.align_colours, job.part(0.0, 0.6))
        job.step(0.6, "Sharpening")
        layers_key = tuple(map(tuple, _six(s.layers))) if not s.auto else None
        key1 = (s.align_colours, s.auto, round(float(s.strength), 4), s.psf_fwhm, s.method, s.clean_limb, layers_key)
        sh = self._step("sharpen", key1, lambda: self._sharpen(p, s))
        job.step(0.8, "Taking out noise")
        nc = p["nc"]
        if nc == 3:
            if s.balance is not None:
                bal, bal_from = [float(v) for v in s.balance], "typed in"
            else:
                bal, bal_from = colour_.balance(p["means"], self.stack.meta.get_value("object"))
        else:
            bal, bal_from = [1.0], "one colour"
        balv = np.array(bal, np.float32)
        key2 = key1 + (tuple(round(v, 5) for v in bal),)
        if s.auto and s.method != "none":
            parts = self._step("noise_layers", key2, lambda: self._layers_for_noise(sh, balv, p))
            x = self._step("denoised", key2 + (round(float(s.denoise), 4),), lambda: self._denoised(parts, float(s.denoise)))
        else:
            x = sh["sharp"] * balv
        d = p["detail"]
        blur_mid = sh["blurs"][min(1, nc - 1)]
        fwhm_px = blur_mid.fwhm(min(1, nc - 1))
        used = replace(s, psf_fwhm=fwhm_px * (p["scale"] or 1.0), layers=[list(v) for v in sh["layers"]],
                       balance=bal if nc == 3 else None)
        info = {
            "blur_px": fwhm_px, "blur_from": blur_mid.source, "blur_shape": blur_mid.shape,
            "detail_px": d.detail_px, "detail_arcsec": d.detail_arcsec, "scale": p["scale"],
            "outline": None if p["outline"] is None else {k_: float(getattr(p["outline"], k_)) for k_ in ("cx", "cy", "radius", "ratio", "pole_deg")},
            "limb_model": p["limb"] is not None, "clean_edges": sh["clean"], "surface": p["surface"], "halves": p["halves"],
            "colour_shift_px": [list(map(float, v)) for v in p["shifts"]], "balance_from": bal_from,
            "black": [float(v) for v in p["black"]], "past_agreement": bool(sh["past"]),
            "noise": float(np.sqrt(np.mean(sh["noise"][p["window"] > 0.5] ** 2))) if (p["window"] > 0.5).any() else 0.0,
        }
        if "rounds" in sh:
            info["richardson_lucy_rounds"] = sh["rounds"]
        if "strength_used" in sh:
            info["cross_validation"] = self.cross_validation(s.align_colours)
        out = x[..., 0] if nc == 1 else x
        return out, used, info

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        """The finished picture for these settings."""
        s = settings or FinishSettings()
        job = job or Job()
        x, used, info = self.linear(s, job.part(0.0, 0.85))
        job.step(0.85, "Colour and light")
        p = self.prepared(s.align_colours)
        lit, limb = p["lit"], p["limb"]
        if s.black is not None:  # a level of the stack, as its `black`: what is below becomes black
            x = x - (float(s.black) - float(np.mean(p["black"])))
        if s.even_limb > 0 and limb is not None:
            dark = np.dstack([limb.darkening(lit.shape, c) for c in range(p["nc"])])
            x = x / np.power(dark if x.ndim == 3 else dark[..., 0], float(s.even_limb))
        x = colour_.saturate(x, float(s.saturation)) if x.ndim == 3 else x
        white = float(s.white) if s.white else light.white_level(x, lit)
        gamma = float(s.gamma) if s.gamma else (light.GAMMA_SURFACE if p["surface"] else light.GAMMA)
        screen = light.tone(x, white, gamma)
        if s.local_contrast > 0:
            size = p["outline"].radius if p["outline"] is not None else 0.25 * min(lit.shape)
            screen = light.local_contrast(screen, float(s.local_contrast), max(8.0, size / 6), p["near"])
        used = replace(used, black=float(s.black) if s.black is not None else float(np.mean(p["black"])), white=white, gamma=gamma)
        d = p["detail"]
        job.step(1.0)
        return Picture(np.ascontiguousarray(screen, np.float32), used, d.detail_arcsec if d.detail_arcsec else d.detail_px,
                       d.curve(), p["certainty"], info)

    # ------------------------------------------------------------------ choose by eye
    def versions(self, what: str, around: FinishSettings | None = None, spread: float = 1.0) -> list[tuple[str, FinishSettings, Picture]]:
        """Six versions of the picture that differ in one thing, for choosing by eye: `what` is "sharpness", "noise",
        "contrast" or "colour"; `around` the settings to vary; `spread` how far apart they are (1: far, for the first click;
        0.4: close, for the second). Each has a label in plain words; the label and `picture.info["past_agreement"]` say
        when a version shows more than the two halves agree on."""
        s = around or FinishSettings()
        steps = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
        out = []
        for i, t in enumerate(steps):
            if what == "sharpness":
                v = replace(s, strength=float(np.clip(s.strength + 0.5 * spread * t, -1.5, 1.5)))
                label = ("Softest", "Softer", "As it is", "Sharper", "Much sharper", "Sharpest")[i]
                if s.auto and abs(v.strength) < 0.02:
                    label = "As far as the two halves agree"
            elif what == "noise":
                v = replace(s, denoise=float(np.clip(s.denoise * 2.0 ** (-spread * t), 0.0, 4.0)) if s.denoise > 0 else max(0.0, 0.5 * spread * -t))
                label = ("Smoothest", "Smoother", "As it is", "Grainier", "Much grainier", "No noise taken out")[i]
                if i == 5:
                    v = replace(s, denoise=0.0)
            elif what == "contrast":
                v = replace(s, local_contrast=float(np.clip(s.local_contrast + 0.3 * spread * t, 0.0, 1.0)),
                            gamma=float(np.clip((s.gamma or light.GAMMA) * (1 - 0.12 * spread * t), 1.0, 3.2)))
                label = ("Flattest", "Flatter", "As it is", "More contrast", "Much more contrast", "Strongest contrast")[i]
            elif what == "colour":
                v = replace(s, saturation=float(np.clip(s.saturation * (1 + 0.3 * spread * t), 0.0, 3.0)))
                label = ("Palest", "Paler", "As it is", "More colour", "Much more colour", "Strongest colour")[i]
            else:
                raise ValueError(f"versions of what? {what!r}: sharpness, noise, contrast or colour")
            pic = self.finish(v)
            if pic.info.get("past_agreement"):
                label += ": past what the two halves agree on"
            out.append((label, v, pic))
        return out


def finish(stack: Stack, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
    """A stack finished once. For sliders keep a `Finisher`: it does not measure the stack again each time."""
    return Finisher(stack).finish(settings, job)


# ---------------------------------------------------------------------- helpers
def _edge_model(p: dict, blurs: list[Blur]) -> tuple[np.ndarray, np.ndarray] | None:
    """A model of the picture's sharp edges against the sky, for objects that are no plain disk: (sharp, seen through the
    blur), each (h, w, colours). None when there is nothing to model.

    The object is taken to be a shape with a sharp outline and a smooth brightness inside. The outline is found on a first,
    plain sharpening: where the brightness passes half of what it is just inside (that is where a blurred edge has its
    middle, whatever the blur). The brightness inside is the picture itself, smoothed without looking across the outline.
    Sharpening then works on what the model leaves, and the model's clean edge is put back: the same idea as the disk
    model (disk.py), without knowing the shape beforehand. Small errors of the outline are mended by the sharpening itself."""
    img, nc, d = p["img"], p["nc"], p["detail"]
    mid = min(1, nc - 1)
    h, w = img.shape[:2]
    shape = _padded_shape((h, w))
    k = freq_grid(shape)
    keep = keep_weight(d, k, 0.0)
    width = max(2.0, blurs[mid].fwhm(mid))
    first = np.empty_like(img)
    for c in range(nc):
        otf = blurs[c].otf(k, c)
        first[..., c] = _filtered(np.ascontiguousarray(img[..., c]), keep * otf / (otf * otf + DOUBT * DOUBT))
    lum = cv2.GaussianBlur(first.mean(axis=2), (0, 0), 0.8)
    reach = int(max(2, round(width)))
    inside_level = cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
    inside_level = cv2.GaussianBlur(inside_level, (0, 0), reach / 2)
    floor = 0.06 * p["level"]
    edge_px = max(1.0, d.detail_px / 4)  # over how many px the first sharpening's edges rise
    gx, gy = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, scale=0.125), cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    slope = np.maximum(cv2.magnitude(gx, gy), inside_level / (4 * edge_px) + 1e-12)
    mask = np.clip(0.5 + (lum - 0.5 * inside_level) / slope, 0, 1)  # the outline with soft steps of about a pixel
    mask = np.where(inside_level > floor, mask, 0.0).astype(np.float32)
    # specks are no object: what the first sharpening left beside an edge
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0.5).astype(np.uint8), connectivity=8)
    small = np.nonzero(stats[:, cv2.CC_STAT_AREA] < max(12.0, 2 * width * width))[0]
    if len(small):
        speck = np.isin(labels, small[small > 0])
        mask[cv2.dilate(speck.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0.0
    if mask.sum() < 30 or mask.mean() > 0.97:
        return None
    sigma = 1.5 * width
    den = np.maximum(cv2.GaussianBlur(mask, (0, 0), sigma), 1e-4)
    sharp = np.empty_like(img)
    for c in range(nc):
        sharp[..., c] = mask * cv2.GaussianBlur(np.ascontiguousarray(first[..., c]) * mask, (0, 0), sigma) / den
    seen = np.empty_like(img)
    for c in range(nc):
        seen[..., c] = _filtered(np.ascontiguousarray(sharp[..., c]), blurs[c].otf(k, c))
    return sharp, seen


def _sky_kept(lum: np.ndarray, noise: np.ndarray, level: float, blur_px: float) -> np.ndarray:
    """How much of the sharpened picture to keep at each place, 0..1: all of the object; nothing in the sky right beside it
    (there the sky is known to be empty, and sharpening leaves faint arcs along any bright edge: the limb, Saturn's rings, a
    crescent); further out only what stands five times above the noise (moons stay, grain goes)."""
    obj = (cv2.GaussianBlur(lum, (0, 0), 1.0) > 0.06 * level).astype(np.uint8)
    pad = np.ones((obj.shape[0] + 2, obj.shape[1] + 2), np.uint8)
    pad[1:-1, 1:-1] = 1 - obj
    away = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]  # px from the object, 0 inside it
    t = np.clip((away - 0.5) / 2.0, 0, 1)
    beside = t * t * (3 - 2 * t)
    have = cv2.GaussianBlur(lum * lum, (0, 0), 2.5)
    chance = cv2.GaussianBlur(noise * noise, (0, 0), 8.0)
    sure = np.clip((have - 25.0 * chance) / np.maximum(have, 1e-30), 0, 1)
    reach = max(3.0, 2.5 * blur_px)
    far = np.clip((away - reach) / max(reach / 2, 1.0), 0, 1)
    return (1.0 - beside * (1.0 - sure * far)).astype(np.float32)


def _six(layers: list | None) -> list[tuple[float, float]]:
    out = [(1.0, 0.0)] * wavelets.LAYERS
    for i, v in enumerate(layers or []):
        if i < wavelets.LAYERS:
            out[i] = (float(v[0]), float(v[1])) if isinstance(v, (list, tuple)) else (float(v), 0.0)
    return out


def _equivalent_layers(k: np.ndarray, gain: np.ndarray, d: detail_.Detail, denoise: float) -> list[tuple[float, float]]:
    """What the automatic filter does, said as six layers: for each layer the filter's gain (given at the sizes k) averaged
    over the detail the picture has in that layer. Setting the layers to these by hand gives a similar picture, not the same
    one: six numbers cannot follow the filter at every detail size."""
    power = np.interp(k, d.freq, np.maximum(d.signal, 0) + d.noise, left=0.0) * k  # rings grow with k
    den = round(float(np.clip(0.5 * denoise, 0, 1)), 2)
    out, low = [], np.ones_like(k, dtype=np.float64)
    for j in range(wavelets.LAYERS):
        # the layer's smoothing along an axis and along the diagonal, the mean of both
        w1, w2 = 2 * np.pi * k * 2 ** j, 2 * np.pi * k * 2 ** j / np.sqrt(2)
        h = 0.5 * ((6 + 8 * np.cos(w1) + 2 * np.cos(2 * w1)) / 16 + ((6 + 8 * np.cos(w2) + 2 * np.cos(2 * w2)) / 16) ** 2)
        nxt = low * np.where(k * 2 ** j < 0.5, h, 0.0)
        band = low - nxt
        low = nxt
        wgt = band * band * power
        amount = float((gain * wgt).sum() / max(float(wgt.sum()), 1e-30))
        out.append((round(amount, 2), den if j < len(NOISE_BY_LAYER) else 0.0))
    return out


def _cross_validation(d: detail_.Detail) -> dict:
    """See Finisher.cross_validation. In the transform's rings: filtering half A with `keep / blur` and looking through the
    blur again leaves keep * A; its mean square distance from B is, ring by ring, keep^2 P - 2 keep S + P with P the power of
    a half and S of what both show."""
    s = np.asarray(d.signal if d.real is None else d.real, np.float64)
    half_power = np.asarray(d.signal, np.float64) + 2.0 * np.asarray(d.noise, np.float64)
    weight = d.modes * d.freq  # every ring by how many values it holds
    strengths = np.linspace(-1.0, 1.0, 41)
    errors = []
    for t in strengths:
        w = keep_weight(d, d.freq.astype(np.float32), float(t), half=True).astype(np.float64)
        errors.append(float(np.sum(weight * (w * w * half_power - 2 * w * s + half_power)) / np.sum(weight)))
    return {"strength": [float(v) for v in strengths], "error": errors, "best": float(strengths[int(np.argmin(errors))])}


def richardson_lucy(data: np.ndarray, blur: Blur, channel: int, start: np.ndarray, rounds: int, watch=None) -> np.ndarray:
    """Richardson-Lucy deconvolution of one colour (not negative), from `start`. watch(round, estimate seen through the blur)
    is called after each round and may return True to stop."""
    p, shape = _padded(np.ascontiguousarray(data, np.float32))
    x, _ = _padded(np.ascontiguousarray(start, np.float32))
    otf = blur.otf(freq_grid(shape), channel)
    h, w = data.shape

    def through(v: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(v) * otf, s=shape)

    for i in range(rounds):
        seen = np.maximum(through(x), 1e-7)
        if watch is not None and watch(i, seen[PAD:PAD + h, PAD:PAD + w]):
            break
        x = x * through(p / seen)  # the blur is symmetric: its mirror image is itself
    return x[PAD:PAD + h, PAD:PAD + w].astype(np.float32)


def _rl_rounds(p: dict, blur: Blur, channel: int, model_clean: np.ndarray | None, res: np.ndarray) -> dict:
    """How many rounds of Richardson-Lucy: half A is sharpened round by round, and after each round compared, seen through the
    blur again, with half B inside the disk. The rounds stop where that error grows."""
    a, b, window = p["a"][..., channel], p["b"][..., channel], p["window"]
    model = model_clean[..., channel] if model_clean is not None else 0.0
    start = np.maximum(model + res[..., channel], 1e-6)
    errors: list[float] = []

    def watch(i: int, seen: np.ndarray) -> bool:
        errors.append(float(np.sum(window * (seen - b) ** 2) / max(float(window.sum()), 1e-9)))
        return len(errors) > 3 and errors[-1] > errors[-2] > errors[-3]

    richardson_lucy(np.maximum(a, 0.0), blur, channel, start, 60, watch)
    return {"error": errors, "best": int(np.argmin(errors))}

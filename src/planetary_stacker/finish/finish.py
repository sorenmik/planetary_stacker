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

Moons beside the planet are taken out before step 3, finished by themselves and put back after step 5 (moons.py).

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
from . import disk, light, moons as moons_, smear as smear_, trained_noise, wavelets
from .blur import FALLS, MOON_FALLS, Blur, freq_grid, from_frames, from_spectrum, from_telescope, sure_sizes
from .together import irfft2, rfft2
from .together import together as _together

# The blur is known only roughly, and worst where it has left least. With `doubt` the filter is otf / (otf^2 + doubt^2)
# instead of 1 / otf: the same where much is left, at most 1 / (2 * doubt) where the blur left `doubt` of the contrast, and
# falling again beyond. Without it, whatever a stack holds that is sharper than its blur (dust shadows, fixed pattern,
# seams) is made a hundred times stronger. DOUBT holds where the detail itself has shown how much came through the blur
# (`Detail.known` 1), DOUBT_ROUGH where only the blur's model says it (0).
DOUBT, DOUBT_ROUGH = 0.02, 0.04
# The sharpening filter has already weighed every detail size by how much of it is noise. What is left to do place by place
# is mostly in the finest layers; in the coarser ones a second weighing costs real detail (measured against the truth).
NOISE_BY_LAYER = (1.0, 0.7, 0.3)
COLOUR_BLUR = 4.0  # px: up to this blur the same layers do for the noise of the colours, see _colour_by_layer
STRENGTH_BASE = 16.0  # strength +1: the noise counted as 16 times weaker than measured; -1: 16 times stronger
PAD = 32
TABLE = 4097
LAYER_SIZES = (1, 2, 4, 8, 16, 32)  # px: the detail each of the six layers holds
# Saturn's globe looks 0.90 to 0.93 as high as wide. An outline flatter than this is that of the rings as well
GLOBE = 0.85
LIMB_BLUR = 0.95  # of the blur that the limb says is taken: on the bench that brings the pictures nearest to the truth, in haze too
# the detail inside the disk as a check on the limb: so many sizes must stand clear of the noise, and its power is taken to fall
# so much less steeply than usual. On 30 drawn planets with 8 sizes or more, most of them with a glow, the blur found that way
# was never below the true one; with fewer than 7 it was on many
SIZES_TO_TELL, FLATTER = 7.5, 1.0
LEAST_OF_LIMB = 0.75  # of the limb's blur is taken at least, whatever the detail says
# With fewer sizes, down to SIZES_FOR_ROOM: ROOM_ABOVE times the blur that the detail says, with its usual slope, is the most, and
# LEAST_FROM_FEW of the limb's the least. With 5 sizes or fewer that made small noisy disks worse
SIZES_FOR_ROOM, ROOM_ABOVE, LEAST_FROM_FEW = 5.5, 1.25, 0.85
RIND_DEG, RIND_FINE = 10.0, 0.4  # degrees along the limb, blurs across it: so long and so thin a line there is no detail
NO_GROUND = ("jupiter", "uranus", "neptune")  # (on Mars the edge of a dark plain can run along the limb; Saturn has its rings)
AIRY = ("mars",)  # its thin air and the haze in it end softly and bluish at the limb: no hard edge, and that colour is real
AIRY_EDGE = 0.6  # of the blur: so soft such an edge is made
# A planet whose name is not known has such an edge too when its limb says a blur so near to a Gaussian (`Blur.shape`): the air
# leaves wide wings, a soft edge of the planet's own has none. Of 26 simulated Mars above this, 25 had one. (Not on a disk whose
# radius is less than a blur: that is a dot, and its limb says nothing of the kind)
AIRY_SHAPE = 1.2
# On a small disk a part of the blur that such a limb says is the planet's own softness: this much of it is taken where the detail
# cannot tell. Small: its radius is less than so many blurs. (On a larger one the blur's wings are seen beside the soft edge, and
# the limb is right: of ten simulated Mars of 30 px and more the seven below 3.5 blurs gained by this, the three above 5 lost.)
# And a radius of at least so many px: the limb of a smaller one does not tell the blur's shape
AIRY_BLUR, AIRY_SMALL, AIRY_LEAST = 0.7, 4.0, 14.0
# of the edge's blur: so far from the middle one of the three a colour's edge may lie there (further off it is believed less and
# less, at twice as far not at all), and from so far on the rim's own colour is not shown. (At most 0.09 on 14 simulated
# recordings and a real one; 1.6 on one whose colours do not fit each other)
RIM_APART, RIM_LOST = 0.09, 0.5
MARGIN = 2.0  # blurs: how far inside a fitted limb the halves are compared (nearer, its misfit is taken for detail)
FAINT_IN_GAP = 0.15  # of the object's brightness: fainter pieces in a gap that the object encloses are no part of it
SKY_LEAST = 2e-3  # of the object's brightness: what is fainter in the sky far from the object is taken for sky


def _chans(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return a[..., None] if a.ndim == 2 else a


def _mean(a: np.ndarray) -> np.ndarray:
    """The mean of the colours, (h, w): as a.mean(axis=2), several times quicker for three."""
    if a.shape[2] == 1:
        return a[..., 0]
    if a.shape[2] == 3 and a.dtype == np.float32:
        return cv2.transform(a, _THIRDS)
    return a.mean(axis=2)


_THIRDS = np.full((1, 3), 1.0 / 3.0, np.float32)


def _padded(a: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = a.shape
    H, W = cv2.getOptimalDFTSize(h + 2 * PAD), cv2.getOptimalDFTSize(w + 2 * PAD)
    W += W % 2
    return cv2.copyMakeBorder(a, PAD, H - h - PAD, PAD, W - w - PAD, cv2.BORDER_REFLECT), (H, W)


def _filtered(a: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """One colour through a filter given for the padded picture's transform."""
    p, shape = _padded(a)
    return irfft2(rfft2(p) * gain, shape)[PAD:PAD + a.shape[0], PAD:PAD + a.shape[1]].astype(np.float32)


def _pairs(v: list) -> list[tuple]:
    return [(v[i], v[i + 1]) for i in range(0, len(v), 2)]


def _padded_shape(shape: tuple[int, int]) -> tuple[int, int]:
    H, W = cv2.getOptimalDFTSize(shape[0] + 2 * PAD), cv2.getOptimalDFTSize(shape[1] + 2 * PAD)
    return H, W + W % 2


def doubt_of(d: detail_.Detail, strength: float = 0.0) -> float:
    """How far the blur is trusted in the sharpening, see DOUBT. strength: above 0 it is trusted further."""
    doubt = DOUBT_ROUGH * (DOUBT / DOUBT_ROUGH) ** d.known
    return doubt * 2.0 ** (-2.0 * min(strength, 1.0)) if strength > 0 else doubt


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


def _sun_of(stack: Stack) -> tuple[float, float] | None:
    """How far from the side the Sun shone on the planet, and from where, for the disk model (`disk.Limb.sun`). None: that is
    not known (no time, or no planet)."""
    body = stack.meta.get_value("object")
    if not stack.time or stack.surface or body not in ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"):
        return None
    from ..geometry.planet import PlanetView
    try:
        view = PlanetView.for_time(body, stack.time, stack.outline)
    except (ValueError, OverflowError, OSError):  # (a file with an impossible date)
        return None
    right, up = (view._to_disk @ view.bv.sun_body)[:2]
    return math.radians(view.phase_angle), math.atan2(up, right if view.outline.mirrored else -right)


def _as_wide(blurs: list[Blur], want: float, mid: int) -> list[Blur]:
    """The blur of each colour, all made wider or narrower alike so that colour `mid` is `want` px wide at half height."""
    ratio = [max(b.seeing, 0.05) / max(blurs[mid].seeing, 0.05) for b in blurs]
    seeing = blurs[mid].with_width(want, mid).seeing
    return [b.with_seeing(seeing * r) for b, r in zip(blurs, ratio)]


def _colour_by_layer(blur_px: float) -> list[float]:
    """NOISE_BY_LAYER for the colours. Sharpening brings up the noise of about the size of the blur. On a picture with many px
    to the blur (small pixels, an enlarged stack) that lies in coarser layers than the first three, and noise of that size in
    the colours shows as blotches: the layers move along with the blur. (The brightness gains nothing by it on the bench.)"""
    move = max(0.0, math.log2(max(blur_px, 1e-3) / COLOUR_BLUR))
    have = (1.0, *NOISE_BY_LAYER, 0.0)
    count = min(len(NOISE_BY_LAYER) + math.ceil(move), wavelets.LAYERS)
    return [float(np.interp(j - move + 1, range(len(have)), have)) for j in range(count)]


class Finisher:
    """One stack, finished again and again with other settings. Only what a changed setting needs is done anew."""

    def __init__(self, stack: Stack) -> None:
        self.stack = stack
        self._prep: dict[tuple[bool, ...], dict] = {}
        self._cache: dict[str, tuple[tuple, object]] = {}

    # ------------------------------------------------------------------ step 1: what does not depend on a slider
    def prepared(self, align_colours: bool = True, job: Job | None = None, smear: bool = True) -> dict:
        """The stack measured: sky, colour shift, smear, outline, limb, blur, the halves compared. Done once."""
        if (align_colours, smear) in self._prep:
            return self._prep[(align_colours, smear)]
        job = job or Job()
        st = self.stack
        job.step(0.0, "Measuring the stack")
        img, a, b = _chans(st.image).copy(), _chans(st.half_a).copy(), _chans(st.half_b).copy()
        nc = img.shape[2]
        lum0 = img.mean(axis=2)
        lit0, _ = disk.lit_mask(lum0 - float(np.percentile(lum0, 0.5)))
        alone = not st.surface  # an object in the sky: what lies apart from it (a moon, a date burnt in) is not counted
        sky, sky_at = light.sky_level(img, lit0), light.sky_area(lit0)
        given = (np.broadcast_to(np.asarray(st.black, np.float32).ravel(), (nc,)) if np.ndim(st.black) <= 1
                 else np.zeros(nc, np.float32))
        if st.surface and sky is not None and not light.is_flat(lum0, sky_at, _mean(a - b) / 2, lit0):
            # the darkest ground of a piece of the Moon, in haze: it must not become black
            sky, sky_at, given = None, None, np.minimum(given, light.below_ground(img, sky_at))
        black = sky if sky is not None else given.copy()
        for x in (img, a, b):
            x -= black
        p: dict = {"black": black, "has_sky": sky is not None, "nc": nc}
        shifts = [(0.0, 0.0)] * nc
        if nc == 3 and align_colours:
            lit1, _ = disk.lit_mask(img.mean(axis=2))
            lit1 = disk.main_part(lit1, st.outline) if alone and sky is not None else lit1
            outlines = None
            if sky is not None and not st.surface and st.meta.get_value("object") != "saturn":
                first = disk.find_outline(img.mean(axis=2), st.outline)
                outlines = [disk.find_outline(np.ascontiguousarray(img[..., c]), first) if first is not None else None
                            for c in range(3)]
            took = st.info.get("colour_shift_px") or {}
            k = float(st.settings.enlarge or 1.0)
            taken = [tuple(k * float(v) for v in (took.get(name) or (0.0, 0.0))[:2]) for name in ("red", "green", "blue")]
            inside = disk.soft_window(lit1, 0.06 * math.sqrt(max(float(lit1.sum()), 1.0)), 8.0)
            shifts = colour_.channel_shifts(img, inside, outlines, taken)
            shifts = [v if math.hypot(*v) > 0.15 else (0.0, 0.0) for v in shifts]  # not worth resampling the picture for
            for x in (img, a, b):
                for c in (0, 2):
                    x[..., c] = colour_.shift_channel(np.ascontiguousarray(x[..., c]), *shifts[c])
        p["shifts"] = shifts
        # the smear inside each colour, before anything is measured: the same filter for the picture and both halves
        p["smear"] = smear_.of_stack(st, shifts) if smear else [(0.0, 0.0)] * nc
        for x in (img, a, b):
            for c, v in enumerate(p["smear"]):
                x[..., c] = smear_.take_out(np.ascontiguousarray(x[..., c]), v)
        lum = img.mean(axis=2)
        lit, level = disk.lit_mask(lum)
        if alone and sky is not None:
            lit = disk.main_part(lit, st.outline)
            level = float(np.percentile(cv2.GaussianBlur(lum, (0, 0), 2.0)[lit], 99.5)) if lit.any() else level
        p["lit"], p["level"] = lit, level
        job.step(0.15)
        scale = st.scale or st.meta.get_value("scale")
        p["scale"] = scale
        base = from_telescope(st.meta.get_value("aperture_mm"), st.meta.get_value("obstruction"), scale, nc == 3,
                              st.meta.get_value("filter"))
        stacked = from_frames(base, st.meta.get_value("seeing"), scale)
        seeing = st.meta.get_value("seeing_best") or st.meta.get_value("seeing")
        base = base.with_seeing(float(seeing) / scale if seeing and scale else 3.0)
        surface = bool(st.surface) or sky is None
        # Saturn's edges are modelled as they are found (_edge_model)
        ringed = st.meta.get_value("object") == "saturn"
        if ringed:
            # the globe's outline as the stacker worked it out. Its limb gives the blur where no ring passes, when that is
            # most of the way round: open rings cross the globe just inside its limb too, and leave no clean piece of it
            globe = st.outline
            if globe is not None and globe.ratio < GLOBE and not surface:
                globe = disk.globe_in_rings(lit, globe.pole_deg)
            outline, limb = (None if surface else globe), None
            if outline is not None:
                free = disk.free_limb(lum, outline, level)
                limb = disk.fit_limb(img, outline, base, use=free, sky=sky_at) if free.mean() > 0.6 else None
        else:
            outline = None if surface else disk.find_outline(lum, st.outline)
            limb = disk.fit_disk(img, outline, base, sky_at, _sun_of(st)) if outline is not None else None
        job.step(0.5)
        p["ringed"] = ringed
        p["airy"] = st.meta.get_value("object") in AIRY
        p["outline"], p["limb"], p["surface"] = (limb.outline if limb else globe if ringed else outline), limb, surface
        if limb is not None:
            sharp = limb.sharp(lum.shape)
            p["model_sharp"], p["model_blur"] = sharp, limb.through(sharp)
            guess = limb.blur.fwhm(min(1, nc - 1))
            p["clean_limb"] = limb
            if st.meta.get_value("object") is None:
                p["airy"] = limb.blur.shape > AIRY_SHAPE and limb.outline.radius > guess
            if p["airy"] and limb.grow:
                # (the rim keeps its own colour: then the colours' edges must lie at nearly one place. One that a lens draws
                # larger would stand out as a ring. Where they lie far apart the colours cannot be told at the rim)
                usual = float(np.median(limb.grow))
                apart = max(abs(v - usual) for v in limb.grow) / guess
                p["airy"] = apart < RIM_LOST
                if p["airy"] and apart > RIM_APART:
                    believed = max(0.0, 2.0 - apart / RIM_APART)
                    p["clean_limb"] = replace(limb, grow=[usual + believed * (v - usual) for v in limb.grow])
                    p["model_sharp"] = p["clean_limb"].sharp(lum.shape)
            if st.meta.get_value("object") in NO_GROUND:
                # the telescope's true blur is never quite the model's: a thin line along the limb is left, of which sharpening
                # would make a second rim. Nothing in the clouds follows the limb so finely, so it is the model's
                p["model_blur"] += limb.along_limb(img - p["model_blur"], min(3.0 * guess, 0.4 * limb.outline.radius),
                                                   2.0 * guess, RIND_DEG, RIND_FINE * guess)
        else:
            guess = base.fwhm(min(1, nc - 1))
        # the halves compared inside the lit part, well away from its edge
        margin = float(np.clip((MARGIN if limb is not None else 1.5) * guess, 3.0, 0.2 * math.sqrt(max(lit.sum(), 1.0))))
        window = disk.soft_window(lit, margin, 2 * margin)
        if window.sum() < 150:
            window = disk.soft_window(lit, 1.0, 3.0)
        p["window"] = window
        model = p.get("model_blur")
        ra, rb = (a - model, b - model) if model is not None else (a, b)
        p["halves"] = not (st.half_a is st.half_b or np.array_equal(st.half_a, st.half_b))
        if p["halves"]:
            got = _together([lambda: detail_.compare(ra.mean(axis=2), rb.mean(axis=2), window, scale)]
                            + [lambda c=c: detail_.compare(ra[..., c], rb[..., c], window, scale) for c in range(nc) if nc > 1])
            p["detail"], p["detail_c"] = got[0], got[1:] or [got[0]]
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
        # (a surface that nothing is said about is the Moon: the Sun is finished in its own way, planets are told by their disk)
        moon = st.meta.get_value("object") == "moon" or (surface and st.meta.get_value("object") is None)
        falls = MOON_FALLS if moon else FALLS
        spec = from_spectrum(d.freq, d.signal, d.noise, d.modes, base, slope=falls)
        p["blur_spectrum"] = spec
        # Saturn with open rings: the part of the globe's limb that no ring crosses. Not where the recording has the seeing: on
        # the bench that comes closer
        rim = None
        if ringed and limb is None and stacked is None and globe is not None:
            rim = disk.globe_blur(lum, globe, base, mid)
        if limb is not None:
            blurs = [limb.blur_of(c) for c in range(nc)]
            # The limb can be softer than the inside: no patch of the alignment sits on it, and it was so on the three real
            # recordings of Mars and Jupiter looked at. How fast the detail inside fades says how wide the blur is at most, when
            # as flat a slope is assumed as real detail can have: where that is less than the limb says, it counts. That takes
            # many sizes that stand clear of the noise: from fewer the answer can be "no blur at all". There the usual slope is
            # assumed and room left above it; not in haze, which takes its part of the detail's contrast. From very few (a small or
            # noisy disk) nothing can be told. And never by more than a quarter: on ground rougher than usual the answer can be
            # "no blur" from many, too
            have, most, least = blurs[mid].fwhm(mid), None, LEAST_OF_LIMB
            sizes = float(sure_sizes(d.freq, d.signal, d.noise).sum())
            if sizes >= SIZES_TO_TELL:
                found = from_spectrum(d.freq, d.signal, d.noise, d.modes, blurs[mid], slope=falls - FLATTER)
                most = found.fwhm(mid) if found is not None else None
            elif sizes >= SIZES_FOR_ROOM and spec is not None and not blurs[mid].halo:
                most, least = ROOM_ABOVE * spec.fwhm(mid), LEAST_FROM_FEW
            if most is not None and most < have:
                blurs = [replace(b, source="limb and detail") for b in _as_wide(blurs, max(most, least * have), mid)]
            blurs = _as_wide(blurs, LIMB_BLUR * blurs[mid].fwhm(mid), mid)
            if p["airy"]:
                p["soft_rim"] = AIRY_EDGE * blurs[mid].fwhm(mid)
                small = AIRY_LEAST < limb.outline.radius < AIRY_SMALL * have
                if small and limb.blur.shape > AIRY_SHAPE and sizes < SIZES_TO_TELL:
                    least = min(AIRY_BLUR * LIMB_BLUR * have, blurs[mid].fwhm(mid))
                    blurs = [replace(b, source="soft limb") for b in _as_wide(blurs, least, mid)]
        elif rim is not None:
            blurs = [rim] * nc
        else:
            # without a limb the detail says little about the blur (how fast a surface's own detail fades is not known):
            # the seeing of the frames, when the recording has it, says more
            blurs = [stacked or spec or base] * nc
            # an object in the sky without a limb to measure (Saturn with open rings). The detail inside it says too little
            # blur (few sizes of sure detail); the seeing of the frames says too much (the stack is made of the best, laid
            # on each other piece by piece). Taken between the two (measured on the bench's Saturn: either alone is
            # clearly worse)
            if stacked is None and spec is not None and not surface and spec.seeing < base.seeing:
                blurs = [replace(base, seeing=math.sqrt(max(spec.seeing, 0.5) * base.seeing), source="detail and seeing")] * nc
        p["blurs"] = blurs
        ring_k = d.freq.astype(np.float32)
        d.trust(blurs[mid].otf(ring_k, mid), halo=blurs[mid].halo)
        for c, dc in enumerate(p["detail_c"]):
            if dc is not d:
                dc.trust(blurs[c].otf(ring_k[:len(dc.freq)], c), halo=blurs[c].halo)
        few = np.asarray(st.weight) < 0.7 * float(np.median(st.weight))
        p["few"] = few if few.any() else None
        p["img"], p["a"], p["b"] = img, a, b
        p["certainty"] = detail_.certainty(ra.mean(axis=2), rb.mean(axis=2), window, d.detail_px)
        p["means"] = np.array([float(img[..., c][lit].sum()) for c in range(nc)])
        p["means_noise"] = (np.array([0.5 * float((a[..., c][lit] - b[..., c][lit]).std()) * lit.sum() for c in range(nc)])
                            if lit.any() else np.zeros(nc))  # (a black picture)
        # where sharpening is done: the object and a little around it, not the empty sky (it holds only noise)
        grow = int(max(4, 2 * guess))
        near = cv2.dilate(lit.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        p["near"] = cv2.GaussianBlur(near.astype(np.float32), (0, 0), max(2.0, grow / 2))
        job.step(1.0)
        self._prep[(align_colours, smear)] = p
        return p

    def _without_moons(self, align_colours: bool, smear: bool, job: Job | None = None) -> dict:
        """As `prepared`, with the moons beside the planet taken out of the picture and its halves: they are in "moons"."""
        key = (align_colours, smear, True)
        if key not in self._prep:
            p = self.prepared(align_colours, job, smear)
            img, a, b, found = p["img"], p["a"], p["b"], []
            if p["has_sky"] and not p["surface"]:
                img, a, b, found = moons_.take_out(self.stack, img, a, b, p["blurs"], p["lit"])
            self._prep[key] = {**p, "img": img, "a": a, "b": b, "moons": found} if found else p
        return self._prep[key]

    def _blurs(self, p: dict, s: FinishSettings) -> list[Blur]:
        """The blur of each colour; with a width typed in, the measured ones made wider or narrower to that width."""
        blurs = p["blurs"]
        if s.psf_fwhm is None:
            return blurs
        wide = _as_wide(blurs, float(s.psf_fwhm) / (p["scale"] or 1.0), min(1, p["nc"] - 1))
        return [replace(b, source="typed in") for b in wide]

    def _step(self, name: str, key: tuple, make):
        old = self._cache.get(name)
        if old is not None and old[0] == key:
            return old[1]
        value = make()
        self._cache[name] = (key, value)
        return value

    # ------------------------------------------------------------------ step 2: sharpening
    def cross_validation(self, align_colours: bool = True, smear: bool = True) -> dict:
        """The check of the automatic strength: one half is filtered with each strength and compared with the other half's
        data, inside the disk. {"strength": [...], "error": [...], "best": strength with the smallest error}. The error is
        the mean square difference between the filtered half, seen through the blur again, and the other half."""
        p = self.prepared(align_colours, None, smear)
        return self._step("cv", (align_colours, smear), lambda: _cross_validation(p["detail"]))

    def _sharpen(self, p: dict, s: FinishSettings, layers: list[tuple[float, float]] | None = None,
                 job: Job | None = None) -> dict:
        """Everything up to the sky and the noise. layers: these six and nothing else (None: by the method of `s`)."""
        job = job or Job()
        blurs = self._blurs(p, s)
        img, a, b, nc = p["img"], p["a"], p["b"], p["nc"]
        d = p["detail"]
        # the disk model where a disk was fitted (Saturn's globe too, when its limb is free of the rings most of the way round:
        # the rings are then sharpened as they are); for Saturn with open rings, for a Moon or a crescent against the sky and
        # wherever no disk was found: the model of plain edges
        by_limb = p.get("model_sharp") is not None
        edges, plain = None, layers is None and s.method == "none"
        measured = (s.align_colours, s.smear, s.clean_moons)
        if s.clean_limb and not by_limb and p["has_sky"] and not plain:
            edges = self._step("edges", (*measured, s.psf_fwhm), lambda: _edge_model(p, blurs))
        use_model = s.clean_limb and (by_limb or edges is not None) and not plain
        if use_model:
            model_sharp = p["model_sharp"] if by_limb else edges[0]
            # (the disk as it is in the stack: through the blur measured on it, also when another blur is typed in for the
            # detail. Through a wrong one it would leave a ring)
            model_blur = p["model_blur"] if by_limb else edges[1]
            # the clean edge: as soft as the finest detail that is real, and never sharper than the pixels can show
            soft = _clean_edge(d, blurs[min(1, nc - 1)].fwhm(min(1, nc - 1)), p.get("soft_rim"))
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
        res_key = (*measured, use_model, by_limb, s.psf_fwhm if use_model and not by_limb else None)  # what `res` hangs on
        if layers is not None or s.method == "none":
            layers = layers or [(1.0, 0.0)] * wavelets.LAYERS
            if all(v == (1.0, 0.0) for v in layers):
                sharp, nz = res.copy(), noise
            else:
                sharp, nz = wavelets.by_hand(res, noise, layers, bool(s.linked))
            out["layers"] = layers
            out["past"] = False
        else:
            cv = self.cross_validation(s.align_colours, s.smear)
            strength = float(s.strength) + float(np.clip(cv["best"], -0.5, 0.5))
            # the filter depends on the detail size alone: worked out for 4097 sizes and looked up for every place
            table_k = np.linspace(0.0, 0.7072, TABLE, dtype=np.float32)
            keep = keep_weight(d, table_k, strength)
            index = self._step("index", (shape,), lambda: np.minimum(freq_grid(shape) * ((TABLE - 1) / 0.7072) + 0.5,
                                                                    TABLE - 1).astype(np.uint16))
            # the transforms of the pictures do not change with the strength: kept
            fwd = self._step("transforms", res_key,
                             lambda: _pairs(_together([
                                 lambda v=v, c=c: np.fft.rfft2(_padded(np.ascontiguousarray(v[..., c]))[0])
                                 for c in range(nc) for v in (res, noise)])))
            sharp, nz = np.empty_like(img), np.empty_like(img)
            h, w = img.shape[:2]
            gains = []
            doubt = doubt_of(d, s.strength)

            def back(c: int, which: int, into: np.ndarray) -> None:
                into[..., c] = np.fft.irfft2(fwd[c][which] * gains[c][index], s=shape)[PAD:PAD + h, PAD:PAD + w]

            for c in range(nc):
                otf = d.through(table_k, blurs[c].otf(table_k, c))
                gains.append(keep * otf / (otf * otf + doubt * doubt))
            _together([lambda c=c: back(c, 1, nz) for c in range(nc)]
                      + ([] if s.method == "richardson-lucy" else [lambda c=c: back(c, 0, sharp) for c in range(nc)]))
            if s.method == "richardson-lucy":
                rounds = self._step("rl_rounds", (res_key, s.psf_fwhm),
                                    lambda: _rl_rounds(p, blurs[mid], mid, model_clean, res, job.part(0.0, 0.4)))
                n = int(np.clip(round(max(rounds["best"], 1) * 1.5 * 3.0 ** s.strength), 1, 120))
                for c in range(nc):
                    start = np.maximum((model_clean[..., c] if use_model else 0.0) + res[..., c], 1e-6)
                    x = richardson_lucy(np.maximum(img[..., c], 0.0), blurs[c], c, start, n,
                                        lambda i, _seen, c=c: job.step(0.4 + 0.6 * (c + i / n) / nc))
                    sharp[..., c] = x - (model_clean[..., c] if use_model else 0.0)
                out["rounds"], out["rounds_found"] = n, rounds
            fit = self._step("closest", res_key,
                             lambda: wavelets.Closest([f[0].real ** 2 + f[0].imag ** 2 for f in fwd]))
            some = index[::fit.step, ::fit.step]
            wants = [g[some] for g in gains]
            amounts = fit.amounts(wants)
            if s.linked:  # (searched from the plain ones: the answer hangs on the start a little, so it is always the same)
                amounts = fit.amounts(wants, True, amounts)
            out["layers"] = [(round(v, 3), round(0.5 * NOISE_BY_LAYER[j], 3) if j < len(NOISE_BY_LAYER) else 0.0)
                             for j, v in enumerate(amounts)]
            out["past"] = s.strength > 0.05
            out["strength_used"] = strength
            # (who asks for more than the data allow gets it; and not on a surface: craters and shadows are strong edges
            # all over, and holding them costs the bench's Moon 5 to 7 points of 100)
            if s.strength <= 0.05 and not p["surface"]:
                sharp = _held(sharp, res, max(2.0, blurs[mid].fwhm(mid)), p["window"] > 0.5)
        if use_model and not by_limb:
            sharp = sharp + model_clean
        if use_model and by_limb:
            width = max(2.0, blurs[mid].fwhm(mid))
            radius = p["limb"].outline.radius
            # what runs along the limb in the rest is the model's small misfit: it stays as it was, unsharpened
            sharp = sharp - p["limb"].along_limb(sharp - res, min(2.5 * width, 0.3 * radius), min(8.0 * width, 0.6 * radius))
            sharp = sharp + model_clean
        out["sharp"], out["noise"], out["model"] = sharp, nz, model_clean
        inside = p["window"] > 0.5
        out["noise_rms"] = float(np.sqrt(np.mean(nz[inside] ** 2))) if inside.any() else 0.0
        out["clean"] = ("disk" if by_limb else "edges") if use_model else "none"
        out["mask"] = edges[2] if use_model and not by_limb else None
        return out

    # ------------------------------------------------------------------ step 3: noise, place by place
    @staticmethod
    def _sky_emptied(x: np.ndarray, n: np.ndarray, sh: dict, bal: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray | None]:
        """The sharpened picture (balanced; n: its noise) with the sky empty beside the object, and how much of it was kept
        at each place, 0..1 (None: all of it). Where a model of the object's edge was taken out before sharpening, the light
        falls off as the model's clean edge does, and only what the sharpening made of the rest is faded out: cut off itself,
        the edge would end in a row of specks."""
        if not p["has_sky"] or p["surface"]:  # on a surface the dark side is no empty sky: the terminator fades into it
            return x, None
        mid = min(1, p["nc"] - 1)
        model, blur_px = sh.get("model"), sh["blurs"][mid].fwhm(mid)
        if model is None:
            kept = _sky_kept(_mean(x), _mean(n), p["level"], blur_px, few=p["few"])
            return x * kept, kept
        lost = 0.0
        if sh["clean"] == "disk":  # (along the outline, not along a level of brightness: that lies further in where a dark
            # belt meets the limb, and the limb would look many-sided. Each colour's disk has its own size)
            limb = p["clean_limb"]
            beyond = np.dstack([limb.beyond(x.shape[:2], c) for c in range(p["nc"])])
            outside = beyond > 0
            if limb.lit is not None:  # the dark side of the disk is as empty as the sky
                day = cv2.GaussianBlur(_mean(x), (0, 0), 1.0) > 0.06 * p["level"]
                beyond = np.maximum(beyond, _away(day & ~outside.all(axis=2))[..., None])
            lost = float(np.max(limb.lost)) if limb.lost else 0.0
        else:
            beyond = _away(sh["mask"])[..., None] - 0.5
            outside = beyond > 0
        rest = _mean(x - model * bal)
        if sh["clean"] == "edges":  # (the disk model knows how far the blur's light reaches; here it is measured)
            rest = rest - _glow(rest, beyond[..., 0])
            rest = rest - _lines_beside(rest, beyond[..., 0], blur_px)
        elif p["blurs"][mid].halo > 0:
            # (in haze the model takes the glow as wide as the limb can tell it. What reaches further is glow still, and no
            # thing in the sky)
            far = beyond.min(axis=2)
            rest = rest - _glow(rest, far, int(max(float(far.max()), 1.0)) + 1, falling=False)
        kept = _sky_kept(rest, _mean(n), p["level"], blur_px, beyond,
                         max(1.5, 2.5 * _clean_edge(p["detail"], blur_px, p.get("soft_rim"))), 2.0 * lost, p["few"])
        return x * kept + model * bal * ((1.0 - kept) * outside), kept

    @staticmethod
    def _plain_rim(x: np.ndarray, sh: dict, p: dict) -> np.ndarray:
        """The rim of a disk in the colour of the disk just inside it: brightness only.

        One colour's disk is often more blurred than the others' (or a little larger, or not quite on them); sharpening
        then ends each colour's edge at another place and leaves a coloured rim, which no planet has. From about one width
        of the blur inside the limb outwards, every place takes its colour from the same direction a little further in, and
        the brightness that two of the three colours agree on. Where the colours agree this changes nothing. Not for
        Saturn (rings cross the rim), not for Mars (haze colours its rim, see AIRY) and not where no disk was fitted; a
        terminator keeps its shading, as that is brightness."""
        if x.shape[2] != 3 or sh.get("clean") != "disk" or p["limb"] is None:
            return x
        if p.get("ringed") or p.get("airy"):
            return x
        limb = p["limb"]
        o = limb.outline
        mid_r = o.radius * math.sqrt(o.ratio)
        depth = float(np.clip(sh["blurs"][1].fwhm(1) / mid_r, 0.03, 0.12))  # of the radius
        rho = limb._grid(x.shape[:2], 1)[0]
        start = 1.0 - depth
        t = np.clip((rho - (start - 0.5 * depth)) / (0.5 * depth), 0, 1)
        u = np.clip((rho - (1.0 + 2.0 * depth)) / depth, 0, 1)
        w = (t * t * (3 - 2 * t)) * (1 - u * u * (3 - 2 * u))
        if limb.lit is not None:
            w = w * limb.lit_at(x.shape[:2])
        if not (w > 0).any():
            return x
        # the same direction, three quarters of a depth inside the rim's start
        to = (start - 0.75 * depth) / np.maximum(rho, 1e-3)
        yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]].astype(np.float32)
        mx, my = (o.cx + (xx - o.cx) * to).astype(np.float32), (o.cy + (yy - o.cy) * to).astype(np.float32)
        ref = cv2.remap(cv2.GaussianBlur(x, (0, 0), max(1.0, 0.35 * depth * mid_r)), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        part = np.clip(ref / np.maximum(ref.mean(axis=2, keepdims=True), 1e-3 * p["level"]), 0.05, 3.0)
        # the brightness that each colour by itself says the place has, and of the three the middle one: the colour whose
        # edge lies elsewhere is outvoted, so the rim ends where the other two end
        plain = np.median(x / part, axis=2, keepdims=True) * part
        return (x + w[..., None] * (plain - x)).astype(np.float32)

    def _layers_for_noise(self, sh: dict, bal: np.ndarray, p: dict) -> dict:
        n = sh["noise"] * bal
        x, sky = self._sky_emptied(sh["sharp"] * bal, n, sh, bal, p)
        x = self._plain_rim(x, sh, p)
        n = n if sky is None else n * sky
        count = len(NOISE_BY_LAYER)
        if x.shape[2] == 1:
            lay, rest = wavelets.split(x[..., 0], count)
            nlay, nrest = wavelets.split(n[..., 0], count)
            return {"x": x, "sky": sky, "lum": (lay, rest, [wavelets.local_power(v, j) for j, v in enumerate(lay)],
                                    [wavelets.local_power(v, j) for j, v in enumerate(nlay)]), "noise_rest": (nrest,)}
        lum, nlum = _mean(x), _mean(n)
        mid = min(1, p["nc"] - 1)
        by_layer = _colour_by_layer(sh["blurs"][mid].fwhm(mid))

        def layers(v: np.ndarray, rest: bool, count: int = count) -> tuple:
            lay, last = wavelets.split(v, count)
            return (lay if rest else None, last, [wavelets.local_power(u, j) for j, u in enumerate(lay)])

        (lay, rest, power), (_, nrest, npower), (clay, crest, cpower), (_, cnrest, cnpower) = _together([
            lambda: layers(lum, True), lambda: layers(nlum, False),
            lambda: layers(x - lum[..., None], True, len(by_layer)), lambda: layers(n - nlum[..., None], False, len(by_layer))])
        # (noise_rest: what is left of the noise below its layers. The trained remover splits it one layer further)
        return {"x": x, "sky": sky, "lum": (lay, rest, power, npower), "chroma": (clay, crest, cpower, cnpower),
                "chroma_by_layer": by_layer, "noise_rest": (nrest, cnrest)}

    @staticmethod
    def _denoised(parts: dict, amount: float) -> np.ndarray:
        if amount <= 0:
            return parts["x"]
        def kept(part: tuple, firm: float, by_layer=NOISE_BY_LAYER) -> np.ndarray:
            lay, rest, power, npower = part
            out = rest.copy()
            for j in range(len(lay)):
                out += cv2.multiply(lay[j], wavelets.shrink_gain(power[j], npower[j], firm * amount * by_layer[j])
                                    ).reshape(out.shape)
            return out

        if "chroma" not in parts:
            out = kept(parts["lum"], 1.0)[..., None]
        else:
            # colour noise shows as blotches long before brightness noise does: taken out more firmly
            lum, out = _together([lambda: kept(parts["lum"], 1.0),
                                  lambda: kept(parts["chroma"], 1.6, parts["chroma_by_layer"])])
            out += lum[..., None]
        if parts["sky"] is None:
            return out
        # (the emptied sky has no noise left; layers taken out beside the limb would leave a glow there)
        return parts["x"] + (out - parts["x"]) * parts["sky"]

    @staticmethod
    def _denoised_by_net(parts: dict, sh: dict, bal: np.ndarray, p: dict, amount: float, whole: dict | None = None,
                         needed: np.ndarray | None = None) -> np.ndarray:
        """The same by the trained remover: another number for how much of a layer stays at each place. whole, needed: see
        `trained_noise.measure`; `whole` stays in `sh` for the blocks of a large picture. What the network said stays in
        `parts`: another amount of it needs no new answer."""
        x, sky = parts["x"], parts["sky"]
        if "kept" not in parts:
            if whole is None:
                whole = sh["whole"] = {}
            if sky is not None:  # (nothing is taken out of the emptied sky, see below)
                left = sky > 0 if sky.ndim == 2 else (sky > 0).any(axis=2)
                needed = left if needed is None else needed & left
            mid = min(1, p["nc"] - 1)
            given = [(*parts[k][:3], rest, parts[k][3]) for k, rest in zip(("lum", "chroma"), parts["noise_rest"])]
            parts["kept"] = trained_noise.measure(given, sh["blurs"][mid].fwhm(mid), p["detail"].detail_px, bool(p["surface"]),
                                                  whole=whole, needed=needed)
        out = trained_noise.taken(x, parts["kept"], amount)
        return out if sky is None else x + (out - x) * sky

    # ------------------------------------------------------------------ all of it
    def linear(self, settings: FinishSettings | None = None, job: Job | None = None) -> tuple[np.ndarray, FinishSettings, dict]:
        """The picture sharpened, noise taken out and balanced, still linear and with the sky at 0 (the shape of the stack's
        image); the settings as used; and the notes. For the bench and for parts that go on working with it."""
        return self._linear(settings, job)[:3]

    def _linear(self, settings: FinishSettings | None, job: Job | None) -> tuple[np.ndarray, FinishSettings, dict, tuple]:
        """`linear`, and a key that says which picture it is."""
        s = settings or FinishSettings()
        job = job or Job()
        p = self.prepared(s.align_colours, job.part(0.0, 0.6), s.smear)
        if s.clean_moons:
            p = self._without_moons(s.align_colours, s.smear)
        job.step(0.6, "Sharpening")
        nc = p["nc"]
        if nc == 3:
            if s.balance is not None:
                bal, bal_from = [float(v) for v in s.balance], "typed in"
            else:
                bal, bal_from = colour_.balance(p["means"], self.stack.meta.get_value("object"), p["means_noise"],
                                                light.gamma_of(s.gamma, p["surface"]))
        else:
            bal, bal_from = [1.0], "one colour"
        balv = np.array(bal, np.float32)
        if s.auto or s.method != "none":
            x, sh, key = self._found(p, s, balv, job)
        layers, past = _six(s.layers), False
        sharpened = 1.0  # how far from the plain stack (0) to the picture that Auto makes: the moons go the same way
        if s.auto:
            layers, past = sh["layers"], sh["past"]
            sharpened = float(s.method != "none")
        elif s.method == "none":
            x, sh, key = self._by_layers("sharpen", p, s, layers, balv)
            sharpened = float(any(v[0] != 1.0 for v in layers))
        else:
            # By hand begins where Auto ends. Six numbers cannot follow Auto's filter at every size of detail, so what the
            # six that come closest leave of Auto's picture is added: all of it at the start, less the nearer the amounts
            # are to 1 (nothing sharpened), and none there. Without it the picture would jump when Auto is switched off
            job.step(0.9)
            begin = sh["layers"]
            if s.layers is None:
                layers = begin
            if _as_shown(layers) == _as_shown(begin):  # (exactly Auto's picture, also from the numbers in the boxes)
                past = sh["past"]
            else:
                a0, a1 = (np.array([v[0] for v in w]) - 1.0 for w in (begin, layers))
                part = sharpened = float(np.clip((a0 @ a1) / max(float(a0 @ a0), 1e-9), 0, 1))
                found = x
                x, _, hand_key = self._by_layers("hand", p, s, layers, balv)
                if part > 0:
                    x = x + part * (found - self._by_layers("hand_begin", p, s, begin, balv)[0])
                key = (key, hand_key)
        d = p["detail"]
        blur_mid = sh["blurs"][min(1, nc - 1)]
        fwhm_px = blur_mid.fwhm(min(1, nc - 1))
        if p.get("moons"):
            x = moons_.put_in(x, p["moons"], balv, _clean_edge(d, fwhm_px), sharpened)
        used = replace(s, psf_fwhm=fwhm_px * (p["scale"] or 1.0), layers=[list(v) for v in layers],
                       balance=bal if nc == 3 else None,
                       trained_noise=bool(s.trained_noise and s.denoise > 0 and s.method != "none" and sharpened > 0
                                          and trained_noise.net() is not None))  # (the file says so, and only then)
        info = {
            "blur_px": fwhm_px, "blur_from": blur_mid.source, "blur_shape": blur_mid.shape,
            "detail_px": d.detail_px, "detail_arcsec": d.detail_arcsec, "scale": p["scale"],
            "detail_limit_from": d.limit_from,
            "detail_px_halves": 1.0 / d.cut_halves if d.cut_halves else 2.0,
            "outline": None if p["outline"] is None else {k_: float(getattr(p["outline"], k_))
                                                           for k_ in ("cx", "cy", "radius", "ratio", "pole_deg")},
            "limb_model": p["limb"] is not None, "clean_edges": sh["clean"], "surface": p["surface"], "halves": p["halves"],
            "colour_shift_px": [list(map(float, v)) for v in p["shifts"]], "balance_from": bal_from,
            "smear_px": [list(map(float, v)) for v in p["smear"]],
            "black": [float(v) for v in p["black"]], "past_agreement": bool(past),
            "noise": sh["noise_rms"],
        }
        if p.get("moons") and sharpened > 0:
            info["moons"] = [m.info for m in p["moons"]]
            info["notes"] = [moons_.note(p["moons"])]
        if "rounds" in sh:
            info["richardson_lucy_rounds"] = sh["rounds"]
        if "strength_used" in sh:
            info["cross_validation"] = self.cross_validation(s.align_colours, s.smear)
        out = x[..., 0] if nc == 1 else x
        return out, used, info, key

    def _found(self, p: dict, s: FinishSettings, bal: np.ndarray, job: Job) -> tuple[np.ndarray, dict, tuple]:
        """The picture as Auto makes it: (balanced and without noise, what `_sharpen` gave, its key)."""
        key = (s.align_colours, s.smear, s.clean_moons, round(float(s.strength), 4), s.psf_fwhm, s.method, s.clean_limb,
               bool(s.linked))
        sh = self._step("sharpen", key, lambda: self._sharpen(p, s, job=job.part(0.6, 0.8)))
        job.step(0.8, "Taking out noise")
        key = (*key, *(round(float(v), 5) for v in bal))
        if s.method == "none":  # (nothing was sharpened: there is nothing to clean)
            return sh["sharp"] * bal, sh, key
        parts = self._step("noise_layers", key, lambda: self._layers_for_noise(sh, bal, p))
        key = (*key, round(float(s.denoise), 4))
        if s.trained_noise and trained_noise.net() is not None:
            key = (*key, "trained")
            return self._step("trained", key, lambda: self._denoised_by_net(parts, sh, bal, p, float(s.denoise))), sh, key
        return self._step("denoised", key, lambda: self._denoised(parts, float(s.denoise))), sh, key

    def _by_layers(self, name: str, p: dict, s: FinishSettings, layers: list[tuple[float, float]],
                   bal: np.ndarray) -> tuple[np.ndarray, dict, tuple]:
        """The same made with six layers and nothing else. `denoise` lessens or strengthens the noise removal of all six."""
        six = [(a, d * float(s.denoise)) for a, d in layers]
        key = ("layers", s.align_colours, s.smear, s.clean_moons, s.psf_fwhm, s.clean_limb, bool(s.linked), *six)
        sh = self._step(name, key, lambda: self._sharpen(p, s, six))
        key = (*key, *(round(float(v), 5) for v in bal))

        def make() -> np.ndarray:
            if not s.clean_limb:  # the sky is emptied with "clean limb" only: without it the layers are all that is done
                return sh["sharp"] * bal
            return self._plain_rim(self._sky_emptied(sh["sharp"] * bal, sh["noise"] * bal, sh, bal, p)[0], sh, p)

        return self._step(name + "_done", key, make), sh, key

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        """The finished picture for these settings."""
        s = settings or FinishSettings()
        job = job or Job()
        x, used, info, key = self._linear(s, job.part(0.0, 0.85))
        job.step(0.85, "Colour and light")
        p = self.prepared(s.align_colours, None, s.smear)
        lit, limb = p["lit"], p["limb"]
        if s.black is not None:  # a level of the stack, as its `black`: what is below becomes black
            x = x - (float(s.black) - float(np.mean(p["black"])))
        if s.even_limb > 0 and limb is not None:
            dark = np.dstack([limb.darkening(lit.shape, c) for c in range(p["nc"])])
            x = x / np.power(dark if x.ndim == 3 else dark[..., 0], float(s.even_limb))
        gamma, amount = light.gamma_of(s.gamma, p["surface"]), float(s.saturation)
        size = p["outline"].radius if p["outline"] is not None else 0.25 * min(lit.shape)
        if x.ndim == 3:
            body = self.stack.meta.get_value("object")
            places = colour_.deserts(x, amount, p["means"], used.balance, body, size)
            amount *= colour_.eased(body, gamma)
            x = colour_.saturate(x, amount if places is None else amount * places,
                                 colour_.average(p["means"], used.balance, body))
        key = (key, s.black, s.even_limb, float(s.saturation), amount)
        white = float(s.white) if s.white else self._step("white", key, lambda: light.white_level(x, lit))
        screen = light.tone(x, white, gamma)
        if s.local_contrast > 0:
            screen = light.local_contrast(screen, float(s.local_contrast), max(8.0, size / 6), p["near"])
        if s.terminator > 0 and self.stack.meta.get_value("object") == "moon":
            from ..mosaic.lunar_light import LunarLight, lunar_light
            screen = lunar_light(screen, LunarLight(lift=float(s.terminator)))
        used = replace(used, black=float(s.black) if s.black is not None else float(np.mean(p["black"])), white=white,
                       gamma=gamma)
        d = p["detail"]
        job.step(1.0)
        if "curve" not in p:
            p["curve"] = d.curve()
        return Picture(np.ascontiguousarray(screen, np.float32), used, d.detail_arcsec if d.detail_arcsec else d.detail_px,
                       dict(p["curve"]), p["certainty"], info)

    def before(self, used: FinishSettings) -> np.ndarray:
        """The picture without sharpening, 0..1, with the light and colour of a finished picture. used: that picture's
        `settings` (its black, white, gamma and colour balance are in them)."""
        return self.finish(replace(used, auto=True, method="none", denoise=0.0)).image

    def by_hand(self, settings: FinishSettings | None = None) -> tuple[FinishSettings, float]:
        """For switching Auto off: (the settings with `auto` off and the six layers that come closest to what Auto does with
        these settings, how far the two pictures are apart). The distance is the root mean square difference of the finished
        pictures on the object, as a part of the root mean square of what the sharpening changed there: 0, the same picture
        (1 would be as far from Auto as the unsharpened picture is). `linked` of the settings is kept."""
        s = replace(settings or FinishSettings(), auto=True)
        auto = self.finish(s)
        hand_s = replace(s, auto=False, layers=[list(v) for v in auto.settings.layers])
        plain = self.finish(replace(s, method="none", denoise=0.0, white=auto.settings.white)).image
        hand = self.finish(replace(hand_s, white=auto.settings.white)).image
        lit = self.prepared(s.align_colours, None, s.smear)["lit"]
        change = float(np.sqrt(np.mean((auto.image[lit] - plain[lit]) ** 2)))
        return hand_s, float(np.sqrt(np.mean((auto.image[lit] - hand[lit]) ** 2))) / max(change, 1e-9)

    # ------------------------------------------------------------------ choose by eye
    def versions(self, what: str, around: FinishSettings | None = None,
                 spread: float = 1.0) -> list[tuple[str, FinishSettings, Picture]]:
        """Six versions of the picture that differ in one thing, for choosing by eye: `what` is "sharpness", "noise",
        "contrast" or "colour"; `around` the settings to vary; `spread` how far apart they are (1: far, for the first click;
        0.4: close, for the second). Each has a label in plain words; the label and `picture.info["past_agreement"]` say
        when a version shows more than the two halves agree on. Every number is one that its control can show. Where a control
        stands at its end there are fewer than six: nothing goes further."""
        from .ai import _shown
        s = around or FinishSettings()
        here = self.finish(s)  # (its gamma: "auto" is another one on the Sun)
        steps = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
        out = []

        def fit(name: str, value: float, lo: float, hi: float) -> float:
            return _shown(name, float(np.clip(value, lo, hi)))

        for i, t in enumerate(steps):
            if what == "sharpness":
                v = replace(s, strength=fit("strength", s.strength + 0.5 * spread * t, -1, 1))
                label = ("Softest", "Softer", "As it is", "Sharper", "Much sharper", "Sharpest")[i]
                if s.auto and abs(v.strength) < 0.02:
                    label = "As far as the two halves agree"
            elif what == "noise":
                v = replace(s, denoise=fit("denoise", s.denoise * 2.0 ** (-spread * t) if s.denoise > 0 else -0.5 * spread * t,
                                           0, 2))
                label = ("Smoothest", "Smoother", "As it is", "Grainier", "Much grainier", "No noise taken out")[i]
                if i == 5:
                    v = replace(s, denoise=0.0)
            elif what == "contrast":
                v = replace(s, local_contrast=fit("local_contrast", s.local_contrast + 0.3 * spread * t, 0, 1),
                            gamma=fit("gamma", here.settings.gamma * (1 - 0.12 * spread * t), 0.4, 5))
                label = ("Flattest", "Flatter", "As it is", "More contrast", "Much more contrast", "Strongest contrast")[i]
            elif what == "colour":
                v = replace(s, saturation=fit("saturation", s.saturation * (1 + 0.3 * spread * t), 0, 2.5))
                label = ("Palest", "Paler", "As it is", "More colour", "Much more colour", "Strongest colour")[i]
            else:
                raise ValueError(f"versions of what? {what!r}: sharpness, noise, contrast or colour")
            if t != 0 and (v == s or any(v == w for _, w, _ in out)):
                continue
            v, pic = (s, here) if t == 0 else (v, self.finish(v))
            if pic.info.get("past_agreement"):
                label += ": past what the two halves agree on"
            out.append((label, v, pic))
        return out


def finish(stack: Stack, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
    """A stack finished once. For sliders keep a `Finisher`: it does not measure the stack again each time."""
    return Finisher(stack).finish(settings, job)


# ---------------------------------------------------------------------- helpers
def _clean_edge(d: detail_.Detail, blur_px: float, own: float | None = None) -> float:
    """How soft (sigma, px) a model's clean edge is made: as the finest detail that is real. A disk of a few pixels has no
    detail to go by; its edge is made at least twice as sharp as the blur left it. own: so soft (px at half height) the
    planet's own edge is (see AIRY); a harder one would be wrong however fine the detail is."""
    if own is not None:
        return max(1.0, own) / 2.355
    return float(np.clip(d.detail_px / 2.27, 1.0, max(1.0, min(6.0, 0.5 * blur_px)))) / 2.355


def _away(obj: np.ndarray) -> np.ndarray:
    """How far each place is from the object (a mask), px; 0 inside it."""
    pad = np.ones((obj.shape[0] + 2, obj.shape[1] + 2), np.uint8)
    pad[1:-1, 1:-1] = ~obj
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _glow(lum: np.ndarray, beyond: np.ndarray, reach: int = 60, falling: bool = True) -> np.ndarray:
    """The light of the blur's wings round an object, (h, w): the middle value at each distance from it, falling outwards. A
    moon or a ring is only a small part of the places at its distance and does not count. falling: False for what is left
    of a glow after a model of it was taken away, which can rise again further out."""
    y, x = np.nonzero((beyond > 0) & (beyond < reach))
    if not len(y):
        return np.zeros_like(lum)
    at = beyond[y, x].astype(np.int32)
    order = np.argsort(at, kind="stable")
    ends = np.searchsorted(at[order], np.arange(reach + 1))
    v = lum[y, x][order]
    middle = np.array([np.median(v[a:b]) if b > a else np.nan for a, b in zip(ends[:-1], ends[1:])])
    middle = np.where(np.isfinite(middle), middle, 0.0)
    middle = np.maximum(middle, 0.0)
    middle = np.append(np.minimum.accumulate(middle) if falling else middle, 0.0)
    return np.where(beyond > 0, np.interp(beyond, np.arange(reach + 1) + 0.5, middle), 0.0).astype(np.float32)


def _lines_beside(lum: np.ndarray, beyond: np.ndarray, blur_px: float) -> np.ndarray:
    """Lines that run along an object's edge in the sky outside it, (h, w): what is left where the air drew the colours apart,
    or where one side is more blurred than the other, so that it is not the same all the way round (`_glow`). Told by their
    length: a moon is round and no longer than the blur. Not in a gap that the object encloses: Saturn's faint inner ring is
    in there."""
    out = np.zeros_like(lum)
    sky = beyond > 0
    near = sky & (beyond < 5.0 * blur_px)
    if not near.any():
        return out
    n = int(math.ceil(max(4.0, 1.75 * blur_px)))
    # (the globe's shadow cuts through the rings: narrow openings are closed before a gap is looked for, and from there the gap
    # grows back into its narrow ends)
    m = 2 * n
    wide = cv2.copyMakeBorder((~sky).astype(np.uint8), m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    for r in (n, (2 * n + 2) // 3, (n + 2) // 3):  # (a gap that is narrow itself closes as well: then with less)
        ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        closed = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, ball)
        _, labels = cv2.connectedComponents(1 - closed, connectivity=4)
        gap = ((labels != labels[0, 0]) & (closed == 0)).astype(np.uint8)
        if gap.any():
            break
    if gap.any():
        for _ in range(3 * n):
            gap = cv2.dilate(gap, np.ones((3, 3), np.uint8)) & (1 - wide)
    open_sky = sky & (gap[m:-m, m:-m] == 0)
    ys, xs = np.nonzero(near & open_sky)
    if not len(ys):
        return out
    part = np.s_[max(0, ys.min() - 2 * n):ys.max() + 2 * n + 1, max(0, xs.min() - 2 * n):xs.max() + 2 * n + 1]
    a = np.where(open_sky[part], np.maximum(lum[part], 0.0), 0.0).astype(np.float32)
    found = np.zeros_like(a)
    for k in range(16):  # an opening with a short straight line in each direction: only what is as long as that stays
        line = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
        dx, dy = n * math.cos(math.pi * k / 16), n * math.sin(math.pi * k / 16)
        cv2.line(line, (round(n - dx), round(n - dy)), (round(n + dx), round(n + dy)), 1)
        found = cv2.max(found, cv2.morphologyEx(a, cv2.MORPH_OPEN, line, borderType=cv2.BORDER_CONSTANT, borderValue=0))
    far = np.clip((5.0 * blur_px - beyond[part]) / blur_px, 0.0, 1.0)
    out[part] = np.where(open_sky[part], cv2.GaussianBlur(found, (0, 0), 0.7) * far, 0.0)
    return out


def _edge_start(p: dict, blurs: list[Blur]) -> dict:
    """What the model of edges is made from: a first, plain sharpening, and the brightness just inside every place."""
    img, nc, d = p["img"], p["nc"], p["detail"]
    mid = min(1, nc - 1)
    shape = _padded_shape(img.shape[:2])
    k = freq_grid(shape)
    keep = keep_weight(d, k, 0.0)
    width = max(2.0, blurs[mid].fwhm(mid))
    first = np.empty_like(img)
    for c in range(nc):
        otf = d.through(k, blurs[c].otf(k, c))
        first[..., c] = _filtered(np.ascontiguousarray(img[..., c]), keep * otf / (otf * otf + doubt_of(d) ** 2))
    lum = cv2.GaussianBlur(first.mean(axis=2), (0, 0), 0.8)
    reach = int(max(2, round(width)))
    inside_level = cv2.dilate(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
    inside_level = cv2.GaussianBlur(inside_level, (0, 0), reach / 2)
    edge_px = max(1.0, d.detail_px / 4)  # over how many px the first sharpening's edges rise
    gx, gy = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, scale=0.125), cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    slope = np.maximum(np.maximum(cv2.magnitude(gx, gy), inside_level / (4 * edge_px)), 1e-6 * abs(p["level"]) + 1e-20)
    return {"first": first, "lum": lum, "inside": inside_level, "slope": slope, "width": width, "k": k,
            "floor": 0.06 * p["level"]}


def _edge_mask(e: dict, part: float = 0.5) -> np.ndarray | None:
    """The object's outline with soft steps of about a pixel: where the brightness passes `part` of what it is just inside.
    None when there is nothing to model."""
    mask = np.clip(0.5 + (e["lum"] - part * e["inside"]) / e["slope"], 0, 1)
    mask = np.where(e["inside"] > e["floor"], mask, 0.0).astype(np.float32)
    # specks are no object: what the first sharpening left beside an edge. Nor are places that are half an object and do not
    # border on a whole one: they would come out as dots in the sky
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0.5).astype(np.uint8), connectivity=8)
    large = stats[:, cv2.CC_STAT_AREA] >= max(12.0, 2 * e["width"] ** 2)
    large[0] = False
    mask[cv2.dilate(large[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) == 0] = 0.0
    if mask.sum() < 30 or mask.mean() > 0.97:
        return None
    return mask


def _edge_model(p: dict, blurs: list[Blur], part: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """A model of the picture's sharp edges against the sky, for objects that are no plain disk: (sharp, seen through the
    blur), each (h, w, colours), and where the object is (h, w). None when there is nothing to model.

    The object is taken to be a shape with a sharp outline and a smooth brightness inside. The outline is found on a first,
    plain sharpening: where the brightness passes half of what it is just inside. The
    brightness inside is the picture itself, smoothed without looking across the outline. Sharpening then works on what the
    model leaves, and the model's clean edge is put back: the same idea as the disk model (disk.py), without knowing the
    shape beforehand. Small errors of the outline are mended by the sharpening itself."""
    e = _edge_start(p, blurs)
    mask = _edge_mask(e, part)
    if mask is None:
        return None
    img, nc = p["img"], p["nc"]
    sigma = 1.5 * e["width"]
    den = np.maximum(cv2.GaussianBlur(mask, (0, 0), sigma), 1e-4)
    sharp = np.empty_like(img)
    for c in range(nc):
        sharp[..., c] = mask * cv2.GaussianBlur(np.ascontiguousarray(e["first"][..., c]) * mask, (0, 0), sigma) / den
    seen = np.empty_like(img)
    for c in range(nc):
        seen[..., c] = _filtered(np.ascontiguousarray(sharp[..., c]), blurs[c].otf(e["k"], c))
    return sharp, seen, mask > 0.5


HELD = 0.1  # how far past a strong edge's two sides the sharpened picture may go, of the step between them
HIDDEN = 2.0  # how much deeper than it looks a dark spot narrower than the blur may be, in times of the depth that is seen


def _held(sharp: np.ndarray, plain: np.ndarray, width: float, inside: np.ndarray) -> np.ndarray:
    """The sharpened picture without the bright and dark lines that sharpening draws along a very strong edge inside the
    object (a polar cap, a shadow): the overshoot.

    plain: the same picture before sharpening; width: of the blur, px. Around each place the unsharpened picture has a
    darkest and a brightest value within one width. Ordinary detail goes well past them when it is sharpened, and may: by
    three times what the sharpening changes on average, or twice the usual step between darkest and brightest, whichever
    is more. Beside a strong edge that allowance is small against the step,
    and what goes further past the edge's own two sides than that and a tenth of the step is bent back (softly: nothing
    is cut off flat).

    A dark spot narrower than the blur, such as a moon's shadow, is no overshoot: the blur has filled it with light from all
    around, and it is really darker than it looks. It may go deeper by twice the depth that is seen. Beside a straight or a
    bulging edge there is no such spot, so the lines there are held as before."""
    out = np.empty_like(sharp)
    r = int(max(2, round(width)))
    box = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for c in range(sharp.shape[2]):
        v, was = sharp[..., c], cv2.GaussianBlur(np.ascontiguousarray(plain[..., c]), (0, 0), 0.8)
        top, low = cv2.dilate(was, box), cv2.erode(was, box)
        spot = cv2.erode(top, box) - was  # how far each place lies below what is around a spot no wider than the box
        where = inside if inside.any() else np.ones(inside.shape, bool)
        # (on a surface that is all edges, craters and shadows, these are the ordinary detail: twice their usual step)
        usual = max(3.0 * 1.4826 * float(np.median(np.abs(v - plain[..., c])[where])),
                    2.0 * float(np.median((top - low)[where]))) + 1e-12
        room = usual + HELD * (top - low)
        over, under = np.maximum(v - top - room, 0), np.maximum(low - room - HIDDEN * spot - v, 0)
        out[..., c] = v - (over - over / (1 + over / room)) + (under - under / (1 + under / room))
    return out


def _sky_kept(lum: np.ndarray, noise: np.ndarray, level: float, blur_px: float,
              beyond: np.ndarray | None = None, width: float = 2.0, least: float = 0.0,
              few: np.ndarray | None = None) -> np.ndarray:
    """How much of the sharpened picture to keep at each place and in each colour, 0..1 (h, w, colours or 1): all of the
    object; nothing in the sky right beside it (there the sky is known to be empty, and sharpening leaves faint arcs along any
    bright edge: the limb, Saturn's rings, a crescent). Further out only what stands five times above the noise, and is
    neither fainter than a five-hundredth of the object nor lost in the unevenness of the sky (moons stay, grain, a camera's
    pattern and the last glow go).

    beyond: (h, w, colours or 1) how far each place is outside the object, px, where that is known better than by its
    brightness; `width` px outside nothing of it is left. `lum` is then what the picture has besides that object (rings,
    moons). least: what is fainter than this is sky. few: where only few frames lie on each other (the stack's border): the
    sky has another level there when haze drifted through, and only what stands out from that is kept."""
    soft = cv2.GaussianBlur(lum, (0, 0), 1.0)
    border = np.float32(0.0)  # what is not above this there is the border's sky
    if few is not None:
        there = soft[few] if beyond is None else soft[few & (beyond.min(axis=2) > 2.0 * width)]
        there = there[there < 0.3 * level]
        if there.size > 50:
            usual = float(np.median(there))
            border = np.where(few, usual + 5.0 * 1.4826 * float(np.median(np.abs(there - usual))), 0.0).astype(np.float32)
    bright = soft > np.maximum(0.06 * level, border)
    if beyond is not None and bright.any():  # (what lies along the object's edge only is no thing of its own)
        _, labels = cv2.connectedComponents(bright.astype(np.uint8), connectivity=8)
        apart = np.bincount(labels.ravel(), weights=(beyond.min(axis=2) > 2.0 * width).ravel()) > 0
        apart[0] = False
        bright = apart[labels]
        in_gap = bright & _gaps(beyond.min(axis=2), bright, max(3.0, 2.5 * blur_px))
        if in_gap.any():
            _, labels = cv2.connectedComponents(in_gap.astype(np.uint8), connectivity=8)
            peak = np.zeros(labels.max() + 1, np.float32)
            np.maximum.at(peak, labels[in_gap], soft[in_gap])
            bright &= ~in_gap | (peak > FAINT_IN_GAP * level)[labels]
    away = _away(bright)  # px from the object, 0 inside it
    t = np.clip((away - 0.5) / 2.0, 0, 1)
    beside = (t * t * (3 - 2 * t))[..., None]
    if beyond is not None:
        t = np.clip(beyond / width, 0, 1)
        beside = np.minimum(beside, t * t * (3 - 2 * t))
        away = np.minimum(away, np.maximum(beyond.min(axis=2), 0))
    have = cv2.GaussianBlur(lum * lum, (0, 0), 2.5)
    chance = cv2.GaussianBlur(noise * noise, (0, 0), 8.0)
    sure = np.clip((have - 25.0 * chance) / np.maximum(have, 1e-30), 0, 1)
    # and a five-hundredth of the planet's brightness: the last of the planet's own glow is fainter, and would stay as a ring
    # of specks where the emptied sky beside the planet ends. And five times what the sky itself varies by from place to
    # place: a camera's pattern of columns is the same in both halves, so the halves do not call it noise
    reach = max(3.0, 2.5 * blur_px)
    least = max(least, SKY_LEAST * level, 1e-12)
    out = soft[away > 3.0 * reach]
    if out.size > 500:
        least = max(least, 5.0 * 1.4826 * float(np.median(np.abs(out - np.median(out)))))
    least = np.maximum(least, border)
    sure = sure * np.clip((cv2.dilate(soft, np.ones((5, 5), np.uint8)) - least) / least, 0, 1)
    far = np.clip((away - reach) / max(reach / 2, 1.0), 0, 1)
    return (1.0 - beside * (1.0 - sure * far)[..., None]).astype(np.float32)


def _gaps(beyond: np.ndarray, bright: np.ndarray, reach: float) -> np.ndarray:
    """The gaps that the object encloses, as Saturn's globe and rings do (True there): sky that does not reach the picture's
    edge, goes further than `reach` px from the object and is nearly empty. A faint piece in one is no part of the object: the
    faint inner ring, and what sharpening leaves beside the bright one, would stay as a short arc on one side. It has to stand
    out as things in the open sky do. beyond: px outside the object; bright: what counts as object so far."""
    # (a crack of a px or two, where globe and ring meet, does not open a gap: so not from the very edge on)
    count, sky = cv2.connectedComponents((beyond > 1.5).astype(np.uint8), connectivity=4)
    size = np.maximum(np.bincount(sky.ravel(), minlength=count), 1)
    gap = np.bincount(sky.ravel(), weights=bright.ravel(), minlength=count) < 0.25 * size
    gap &= np.bincount(sky.ravel(), weights=(beyond > reach).ravel(), minlength=count) > 0
    gap[np.concatenate([sky[0], sky[-1], sky[:, 0], sky[:, -1]])] = False
    gap[0] = False
    return (cv2.dilate(gap[sky].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (beyond > 0)


def _as_shown(layers: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The layers as the boxes in the window show them."""
    return [(round(float(a), 2), round(float(d), 2)) for a, d in layers]


def _six(layers: list | None) -> list[tuple[float, float]]:
    out = [(1.0, 0.0)] * wavelets.LAYERS
    for i, v in enumerate(layers or []):
        if i < wavelets.LAYERS:
            out[i] = (float(v[0]), float(v[1])) if isinstance(v, (list, tuple)) else (float(v), 0.0)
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
    # the lowest point between the strengths tried (a parabola through it and its neighbours): without steps from one stack
    # to a nearly equal one
    i = int(np.argmin(errors))
    best = float(strengths[i])
    if 0 < i < len(errors) - 1:
        e0, e1, e2 = errors[i - 1], errors[i], errors[i + 1]
        bend = e0 - 2 * e1 + e2
        if bend > 1e-30:
            best += 0.5 * (e0 - e2) / bend * float(strengths[i + 1] - strengths[i])
    return {"strength": [float(v) for v in strengths], "error": errors, "best": best}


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


def _rl_rounds(p: dict, blur: Blur, channel: int, model_clean: np.ndarray | None, res: np.ndarray, job: Job) -> dict:
    """How many rounds of Richardson-Lucy: half A is sharpened round by round, and after each round compared, seen through the
    blur again, with half B inside the disk. The rounds stop where that error grows."""
    a, b, window = p["a"][..., channel], p["b"][..., channel], p["window"]
    model = model_clean[..., channel] if model_clean is not None else 0.0
    start = np.maximum(model + res[..., channel], 1e-6)
    errors: list[float] = []

    def watch(i: int, seen: np.ndarray) -> bool:
        job.step(i / 60)
        errors.append(float(np.sum(window * (seen - b) ** 2) / max(float(window.sum()), 1e-9)))
        return len(errors) > 3 and errors[-1] > errors[-2] > errors[-3]

    richardson_lucy(np.maximum(a, 0.0), blur, channel, start, 60, watch)
    return {"error": errors, "best": int(np.argmin(errors))}

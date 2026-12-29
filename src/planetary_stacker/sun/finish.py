"""From a stack of the Sun to a picture: white light or H-alpha, the whole disk or a part of it.

1. The limb is found, also when only a piece of it is in the picture (limb.py).
2. Uneven light and Newton's rings are taken out (light.py).
3. The picture is sharpened as far as its two halves agree (the measuring is that of finish/), without the steep edge of the
   disk: that is taken out before and put back after, so that no bright or dark line grows along the limb.
4. The disk's darkening toward the limb is evened out as far as wanted.
5. Prominences are a hundred times fainter than the disk. They get a brightness curve of their own, and the two are joined
   softly at the limb.
6. One colour becomes gold, red or yellow by a table.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from ..finish.together import by_rows, together
from ..jobs import Job
from ..model import FinishSettings, Meta, Picture, Stack
from . import light
from .limb import Circle, find_circle

# red, green, blue at the brightnesses 0, 1/4, 1/2, 3/4, 1
COLOURS = {
    "gold": ((0, 0, 0), (0.42, 0.13, 0.0), (0.83, 0.40, 0.03), (1.0, 0.73, 0.20), (1.0, 0.97, 0.72)),
    "red": ((0, 0, 0), (0.45, 0.03, 0.01), (0.86, 0.14, 0.05), (1.0, 0.45, 0.22), (1.0, 0.90, 0.78)),
    "yellow": ((0, 0, 0), (0.32, 0.22, 0.05), (0.62, 0.48, 0.17), (0.90, 0.76, 0.42), (1.0, 0.98, 0.86)),
}
COLOUR_NAMES = ("auto", "none", *COLOURS)
EDGE_KEPT = 4.0  # widths of the limb: over so much the disk's own soft edge fades away outside, in H-alpha
LEAST = 0.25  # of the prominences' slider: up to here the glow around the disk fades out
LOCAL = 2.0  # px: light beside the disk is judged over so much
SURE = (3.5, 7.0)  # times the empty sky's own unrest: below, light beside the disk is taken for noise; above, for a prominence
SLOPE = 1.7  # how fast the power of the Sun's real detail falls with its fineness
_HALPHA = re.compile(r"h[\s_-]?(alpha|α)|\bha\b|\blunt\b|\bquark\b|coronado|solarmax|\bpst\b|daystar|656", re.I)


@dataclass
class SunSettings:
    """What the user can choose. None: found by itself."""

    halpha: bool | None = None
    even_light: bool = True  # one side brighter than the other: taken out
    rings: bool = True  # Newton's rings taken out, if there are any
    even_limb: float | None = None  # 0..1: the darkening toward the limb evened out; None: 0.8 in H-alpha, 0.35 in white light
    prominences: float = 1.0  # 0: as faint as they are .. 1: brought up .. 2: very bright
    contrast: float = 1.0  # of the disk's own detail
    invert: bool = False  # the disk as a negative, as some like it for H-alpha
    colour: str = "auto"  # "auto" (gold for H-alpha, yellow for white light) | "none" | "gold" | "red" | "yellow"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> SunSettings:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def is_sun_halpha(meta: Meta, name: str = "") -> bool:
    """Whether a recording shows the Sun in H-alpha, by its filter, its telescope, the name the user gave, or the file's
    name."""
    if meta.get_value("object") not in ("sun", None):
        return False
    f = str(meta.get_value("filter") or "")
    if f:
        return bool(_HALPHA.search(f.replace("_", " ")))
    text = " ".join(str(meta.get_value(k) or "") for k in ("target", "telescope")) + " " + name.replace("_", " ")
    return meta.get_value("object") == "sun" and bool(_HALPHA.search(text))


def false_colour(screen: np.ndarray, name: str) -> np.ndarray:
    """(h, w) 0..1 to (h, w, 3) red, green, blue."""
    if name == "none":
        return screen
    table = np.array(COLOURS[name])
    x = np.linspace(0, 1, len(table))
    v = np.linspace(0, 1, 1024)
    # a smooth curve through the points (Catmull-Rom)
    m = np.gradient(table, x, axis=0)
    i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(x) - 2)
    t = ((v - x[i]) / (x[i + 1] - x[i]))[:, None]
    d = (x[1] - x[0])
    lut = ((2 * t**3 - 3 * t**2 + 1) * table[i] + (t**3 - 2 * t**2 + t) * m[i] * d + (3 * t**2 - 2 * t**3) * table[i + 1]
           + (t**3 - t**2) * m[i + 1] * d)
    lut = np.clip(lut, 0, 1).astype(np.float32)
    k = np.clip(screen, 0, 1) * 1023
    lo = np.minimum(k.astype(np.int32), 1022)
    f = (k - lo)[..., None].astype(np.float32)
    return np.take(lut, lo, axis=0) * (1 - f) + np.take(lut, lo + 1, axis=0) * f


@dataclass
class Look:
    """The levels of one finished picture, each against the brightness of the quiet Sun (the median of the disk, its limb
    evened out), so that they can be given to the other pictures of a film: thin clouds dim the disk and the prominences
    alike, and left to itself each picture would bring its own brightest place to the same brightness. None: found in the
    picture itself. `finish_sun` puts the look that a picture got into Picture.info["look"] (as JSON, with "quiet": the
    quiet Sun's brightness in that stack)."""

    white: float | None = None  # the brightest place of the disk's curve (1.2: a fifth brighter than the quiet Sun)
    dark: float | None = None  # the dark end of the disk's curve, below the quiet Sun (0.6: at 0.4 of its brightness)
    top: float | None = None  # the brightest prominences
    noise: float | None = None  # the noise beside the disk: what is below it stays dark

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Look:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Outside:
    """What is beside the disk, without the glow around it."""

    light: np.ndarray  # linear
    top: float  # the brightest prominences
    noise: float
    middle: float  # the middle of the disk


IN_HALPHA = ("Faint light beside the Sun's disk looks like prominences, but the files do not say that this is H-alpha. So it "
             "is finished as white light, with a black sky. To see them, choose H-alpha on the Colour tab, or move Prominences "
             "there (command line: --set sun_light=halpha)")


@dataclass
class Steps:
    """What was found on the way, for the window and for whoever goes on working with it."""

    circle: Circle | None
    profile: light.Profile | None
    even: np.ndarray  # the light's unevenness, 1 where there is none
    rings: light.Rings | None
    linear: np.ndarray  # sharpened, light evened, still linear, the sky at 0 (h, w)
    blur_px: float
    detail_px: float
    dist: np.ndarray | None = None  # from the disk's centre, radii
    outside: Outside | None = None
    black: float = 0.0  # the sky's level in the stack


def _mono(a: np.ndarray, halpha: bool) -> np.ndarray:
    if a.ndim == 2:
        return np.asarray(a, np.float32)
    # a colour camera sees H-alpha in its red pixels only
    return np.asarray(a[..., 0] if halpha else a.mean(axis=2), np.float32)


@dataclass
class Evened:
    """The stack with its light made even, before the sharpening: this does not hang on the FinishSettings."""

    circle: Circle | None
    profile: light.Profile | None
    even: np.ndarray
    rings: light.Rings | None
    dist: np.ndarray | None
    black: float
    img: np.ndarray  # the sky at 0, the light evened
    a: np.ndarray  # the halves, the same way
    b: np.ndarray
    base: np.ndarray  # the smooth disk
    inside: np.ndarray  # where it is the Sun, well inside the limb
    detail: object = None  # the two halves compared (finish.detail.Detail), once that has been done


def evened(stack: Stack, settings: SunSettings | None = None, job: Job | None = None) -> Evened:
    """Steps 1 and 2."""
    s, job = settings or SunSettings(), job or Job()
    halpha = is_sun_halpha(stack.meta) if s.halpha is None else s.halpha
    img, a, b = (_mono(x, halpha) for x in (stack.image, stack.half_a, stack.half_b))
    black = float(np.atleast_1d(np.asarray(stack.black, float))[0 if halpha else slice(None)].mean())
    job.step(0.0, "Looking for the Sun's edge")
    c = find_circle(img - black) or find_circle(img)
    if c is None:
        black = 0.0  # (no sky in the picture: what the stacker took for it is the darkest place of the Sun)
    else:  # the sky far from the limb tells the black better than anything
        d = c.distance(img.shape)
        far = (d > 1.25) & (np.asarray(stack.weight) > 0)
        if far.sum() < 500:
            far = (d > min(1.12, float(np.percentile(d, 99.5)))) & (np.asarray(stack.weight) > 0)
        if far.sum() > 500:
            black = float(np.median(img[far]))
    if not stack.has_halves:
        from ..finish.detail import made_up_halves
        a, b = made_up_halves(img, np.asarray(stack.weight) > 0)
    img, a, b = img - black, a - black, b - black
    job.step(0.2, "Evening out the light")
    p, d = None, None
    even = np.ones(img.shape, np.float32)
    if c is not None:
        d = c.distance(img.shape)
        on = light.circles(c, d)
        for _ in range(3 if s.even_light else 1):  # (the darkening and the unevenness are found in turn)
            p = light.profile(img / even, c, d, on=on)
            if s.even_light:
                even = light.uneven(img, c, p, stack.weight)
        p = light.profile(img / even, c, d, on=on)
        base = p.at(d)
    else:
        if s.even_light:
            even = light.uneven(img, None, None, stack.weight)
        base = np.full(img.shape, float(np.median(img / even)), np.float32)
    img, a, b = img / even, a / even, b / even
    inside = (d < 0.95) if d is not None else np.ones(img.shape, bool)
    inside &= np.asarray(stack.weight) > 0
    found = None
    if s.rings:
        job.step(0.35, "Looking for Newton's rings")
        flat = img / np.maximum(base, 1e-6)
        found = light.rings(flat, inside)
        if found is not None:
            take = 1 / np.clip(1 + found.pattern, 0.7, 1.3)
            img, a, b = img * take, a * take, b * take
    return Evened(c, p, even, found, d, black, img, a, b, base, inside)


def prepare(stack: Stack, settings: SunSettings | None = None, finish: FinishSettings | None = None,
            job: Job | None = None, lit: Evened | None = None) -> Steps:
    """Steps 1 to 3. lit: from `evened` with the same settings for the light, when only the sharpening was changed."""
    fs, job = finish or FinishSettings(), job or Job()
    e = lit or evened(stack, settings, job)
    job.step(0.5, "Sharpening")
    sharp, blur_px, detail_px = _sharpened(stack, e, fs)
    seen = np.asarray(stack.weight) > 0
    outside = None
    if e.circle is not None and (e.dist[seen] > 1.02).any():
        job.step(0.8, "Looking for prominences")
        outside = _outside(sharp, e.circle, e.dist, seen, e.img, 0.5 * (e.a - e.b))
    job.step(1.0)
    return Steps(e.circle, e.profile, e.even, e.rings, sharp, blur_px, detail_px, e.dist, outside, e.black)


def _sharpened(stack: Stack, e: Evened, fs: FinishSettings) -> tuple[np.ndarray, float, float]:
    """The picture less its smooth disk, filtered as the halves allow (see finish/finish.py), and the disk put back."""
    from ..finish import blur as blur_
    from ..finish import detail as detail_
    from ..finish import finish as finish_
    from ..finish import wavelets
    scale = stack.scale or stack.meta.get_value("scale")
    if e.detail is None:
        window = cv2.GaussianBlur(cv2.erode(e.inside.astype(np.uint8), np.ones((25, 25), np.uint8),
                                            borderValue=0).astype(np.float32), (0, 0), 8)
        h, w = e.img.shape
        edge = np.minimum(np.minimum(np.arange(w), np.arange(w)[::-1])[None, :],
                          np.minimum(np.arange(h), np.arange(h)[::-1])[:, None])
        window *= np.clip(edge / 24, 0, 1).astype(np.float32)
        e.detail = detail_.compare(e.a - e.base, e.b - e.base, window, scale)
    d = deepcopy(e.detail)  # (what is trusted of it hangs on the blur)
    tel = blur_.from_telescope(stack.meta.get_value("aperture_mm"), stack.meta.get_value("obstruction"), scale, False,
                               stack.meta.get_value("filter"))
    guess = tel.with_seeing(3.0)
    # (the limb is no help: the Sun's own edge is a few thousand km deep. Its surface has as much detail at every size down to
    # the granules, so its power falls more slowly toward small sizes than a planet's)
    found = (blur_.from_frames(guess, stack.meta.get_value("seeing"), scale)
             or blur_.from_spectrum(d.freq, d.signal, d.noise, d.modes, guess, slope=SLOPE, sure=5.0) or guess)
    if fs.psf_fwhm:  # (the width that is shown: of the telescope's blur and the air's together)
        found = found.with_width(float(fs.psf_fwhm) / (scale or 1.0))
    ring_k = d.freq.astype(np.float32)
    d.trust(found.otf(ring_k))
    if fs.method == "none":
        return e.img, found.fwhm(), d.detail_px
    res = e.img - e.base
    shape = finish_._padded_shape(res.shape)
    k = blur_.freq_grid(shape)
    # (all of the blur is not known: more than four times is never added)
    gain = by_rows(lambda k: finish_.keep_weight(d, k, float(fs.strength)) / np.maximum(found.otf(k), 1 / 4.0), k)
    out, nz = (finish_._filtered(np.ascontiguousarray(v), gain) for v in (res, 0.5 * (e.a - e.b)))
    if fs.denoise > 0:
        lay, rest = wavelets.split(out, 4)
        nlay, _ = wavelets.split(nz, 4)
        out = rest + sum(together([
            lambda j=j, v=v, n=n: v * wavelets.shrink_gain(wavelets.local_power(v, j), wavelets.local_power(n, j),
                                                           float(fs.denoise))
            for j, (v, n) in enumerate(zip(lay, nlay))]))
    if (c := e.circle) is not None:
        # right at the limb the spicules and what is left of the edge are only sharpened by half
        q = by_rows(lambda d: np.exp(-0.5 * ((d - 1) * c.radius / max(2.0, 1.5 * c.width)) ** 2), e.dist) * 0.6
        out = out * (1 - q) + res * q
    return (out + e.base).astype(np.float32), found.fwhm(), d.detail_px


def finish_sun(stack: Stack, settings: SunSettings | None = None, finish: FinishSettings | None = None, job: Job | None = None,
               steps: Steps | None = None, look: Look | None = None) -> Picture:
    """A finished picture of the Sun. steps: from `prepare` with the same settings for the light and the sharpening, when only
    the rest was changed (then it is quick). look: the levels of another picture, for a film (see Look)."""
    look = look or Look()
    s, fs, job = settings or SunSettings(), finish or FinishSettings(), job or Job()
    halpha = is_sun_halpha(stack.meta) if s.halpha is None else s.halpha
    st = steps or prepare(stack, s, fs, job.part(0.0, 0.85))
    job.step(0.85, "Disk and prominences")
    amount = s.even_limb if s.even_limb is not None else (0.8 if halpha else 0.35)
    c, x = st.circle, st.linear
    if fs.black is not None:
        x = x - (float(fs.black) - st.black)
    seen = np.asarray(stack.weight) > 0
    if c is not None:
        d = st.dist
        disk = x / light.even_factor(st.profile, d, amount, edge=True)
        inner = (d < 0.97) & seen
    else:
        disk, d, inner = x, None, seen
    screen, white, quiet, dark = _disk_curve(disk, inner, s.contrast, halpha, fs, look)
    got = Look(white / quiet, dark)
    if s.invert:
        screen = np.where(d < 1.0 if d is not None else True, 0.98 - 0.9 * screen, screen)
    info = {"sun": s.to_json(), "halpha": halpha, "blur_px": st.blur_px, "detail_px": st.detail_px,
            "circle": c.to_json() if c else None}
    if st.rings is not None:
        info["rings"] = {"strength": st.rings.strength, "period_px": st.rings.period_px, "share": st.rings.share}
    least, most = np.percentile(st.even[inner], [2, 98]) if inner.any() else (1.0, 1.0)
    info["uneven"] = float(most / least - 1)
    if st.outside is not None:
        o = st.outside
        if look.top is not None:
            o = replace(o, top=look.top * quiet, noise=(look.noise if look.noise is not None else o.noise / quiet) * quiet)
        got.top, got.noise = o.top / quiet, o.noise / quiet
        # in white light there is nothing to see beside the disk: lifting it would only show the noise
        outside = np.zeros_like(screen)
        if halpha:
            # (right beside the disk its own soft edge stays as it is. It goes away with the glow otherwise, and what is left
            # there is torn: a limb with notches in it)
            beside = np.clip((d - 1) * c.radius / (EDGE_KEPT * max(1.5, c.width)), 0, 1)
            beside = 1 - beside * beside * (3 - 2 * beside)
            outside = by_rows(lambda x, y, beside: np.maximum(_prominences(x, replace(o, light=y), s.prominences),
                                                              beside * _prominences(x, o, 0.0)), x, o.light, beside)
        soft = max(1.5, c.width) / c.radius
        t = np.clip((d - 1) / soft, 0, 1)
        t = t * t * (3 - 2 * t)
        screen = screen * (1 - t) + outside * t
        info["prominences_top"] = o.top / max(o.middle, 1e-9)  # against the middle of the disk
        if not halpha and not stack.meta.get_value("filter") and _like_prominences(o, d, c, seen):
            info["notes"] = [IN_HALPHA]
    info["look"] = {**got.to_json(), "quiet": quiet}
    screen = np.where(seen, np.clip(screen, 0, 1), 0).astype(np.float32)
    colour = s.colour if s.colour != "auto" else ("gold" if halpha else "yellow")
    out = by_rows(lambda v: false_colour(v, colour).astype(np.float32), screen)
    if out.ndim == 3 and fs.saturation != 1:
        grey = out.mean(axis=2, keepdims=True)
        out = np.clip(grey + float(fs.saturation) * (out - grey), 0, 1)
    scale = stack.scale or stack.meta.get_value("scale")
    job.step(1.0)
    used = replace(fs, even_limb=float(amount), white=white, gamma=float(fs.gamma) if fs.gamma else 2.2,
                   black=float(fs.black) if fs.black is not None else st.black, psf_fwhm=st.blur_px * (scale or 1.0),
                   trained_noise=False)
    return Picture(out, used, st.detail_px * scale if scale else st.detail_px, {}, None, info)


def _disk_curve(disk: np.ndarray, inner: np.ndarray, contrast: float, halpha: bool, fs: FinishSettings,
                look: Look | None = None) -> tuple[np.ndarray, float, float, float]:
    """The disk on the screen: the quiet Sun at a middle brightness, spots dark, bright areas not burnt out. And the white
    level, the quiet Sun's brightness and the dark end of the curve (below the quiet Sun, as a part of it)."""
    v = disk[inner]
    v = v[:: max(1, v.size // 400000)]
    quiet = max(float(np.median(v)) if v.size else 0.0, 1e-9)  # (0: a black stack)
    lo, hi = np.percentile(v, [0.05, 99.95]) if v.size else (0.0, 0.0)
    mid = 0.56 if halpha else 0.70
    # steep around the quiet Sun, bending toward the brightest and the darkest places
    slope = contrast * (1.6 if halpha else 1.1)
    top, low = 0.97 - mid, mid - 0.02
    # (white is never below where this slope gets there by itself: a disk without bright areas is not stretched until its noise
    # shows. Only a white that is typed in makes the curve steeper)
    up, dn = max(top / slope, hi / quiet - 1), max(0.03, 1 - lo / quiet)
    if fs.white:
        up = max(0.01, float(fs.white) / quiet - 1)
    if look is not None and look.white is not None:
        up = max(0.01, float(look.white) - 1)
    if look is not None and look.dark is not None:
        dn = max(0.03, float(look.dark))

    def bend(z, room, reach, slope):  # from 0 with the slope wanted to `room` at `reach`
        k = max(1e-3, slope / room - 1 / reach)
        return room * z * (1 + k * reach) / (reach * (1 + k * z)) if slope * reach > room else slope * z

    def held(v, room):
        # the last part of the way to black or white is never reached: the middle of a pore or a spot, and what the
        # sharpening made darker than it was, keeps its shades and soft edges and is not cut off flat
        start = 0.8 * room
        return np.where(v > start, start + (room - start) * (1 - np.exp(-(v - start) / (room - start))), v)

    def curve(disk):
        q = disk / quiet - 1
        out = np.where(q >= 0, mid + held(bend(np.minimum(np.maximum(q, 0), 3 * up), top, up, max(slope, top / up)), top),
                       mid - held(bend(np.minimum(np.maximum(-q, 0), 1.5), low, max(dn, 0.35), slope), low))
        if fs.gamma:
            out = np.power(np.clip(out, 0, 1), 2.2 / float(fs.gamma))
        return np.clip(out, 0, 1).astype(np.float32)

    return by_rows(curve, disk), quiet * (1 + up), quiet, dn


def _outside(x: np.ndarray, c: Circle, d: np.ndarray, seen: np.ndarray, plain: np.ndarray, unsure: np.ndarray) -> Outside:
    """The glow around the disk is taken out (the lower part of the brightness at each distance, in wide sectors, so that a
    prominence does not count as glow). plain: the picture before the sharpening; unsure: half the difference of its two
    halves, which is its noise."""
    h, w = x.shape
    yy, xx = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)
    a = by_rows(lambda y: np.arctan2(y - np.float32(c.cy), xx - np.float32(c.cx)), yy)
    out = (d > 0.985) & seen
    reach = float(np.percentile(d[seen], 99.9))
    nr, na = int(np.clip((min(reach, 1.6) - 0.985) * c.radius / 1.5, 8, 700)), 48
    r_i = np.clip(((d[out] - 0.985) * c.radius / 1.5).astype(np.int32), 0, nr - 1)
    a_i = ((a[out] + np.pi) / (2 * np.pi) * na).astype(np.int32) % na
    glow = np.full((nr, na), np.nan)
    key = (r_i * na + a_i).astype(np.uint16)  # (at most 33,600: numbers of 16 bit are sorted many times quicker)
    v = x[out][np.argsort(key, kind="stable")]
    edges = np.append(0, np.cumsum(np.bincount(key, minlength=nr * na)))
    for k in np.nonzero(np.diff(edges) >= 8)[0]:
        glow[k // na, k % na] = np.partition(v[edges[k]:edges[k + 1]],
                                             (edges[k + 1] - edges[k]) * 35 // 100)[(edges[k + 1] - edges[k]) * 35 // 100]
    # the lower third of the neighbouring sectors, then smooth around and outward
    wide = np.stack([np.roll(glow, s, axis=1) for s in range(-4, 5)])
    glow = _low(wide, 0.35)
    for col in range(na):
        ok = np.isfinite(glow[:, col])
        glow[:, col] = np.interp(np.arange(nr), np.nonzero(ok)[0], glow[ok, col]) if ok.any() else np.nan
    row = np.nanmedian(glow, axis=1)
    glow = np.where(np.isfinite(glow), glow, row[:, None])
    glow = np.nan_to_num(glow).astype(np.float32)
    glow = cv2.GaussianBlur(np.concatenate([glow[:, -8:], glow, glow[:, :8]], axis=1), (0, 0), 2.0, sigmaY=1.0)
    gx, gy = ((a + np.float32(np.pi)) * np.float32(na / (2 * np.pi)) - 0.5 + 8,
              (d - np.float32(0.985)) * np.float32(c.radius / 1.5) - 0.5)
    bg = cv2.remap(glow, gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = np.maximum(x - bg, 0)
    ring = (d > 1.006) & (d < 1.5) & seen
    middle = float(np.median(x[(d < 0.5) & seen])) if ((d < 0.5) & seen).any() else float(np.percentile(x[seen], 90))
    vals = cv2.GaussianBlur(p, (0, 0), 1.0)[ring]
    top = float(np.percentile(vals, 99.8)) if vals.size else 0.0
    noise = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) if vals.size else 0.0
    return Outside(p * _plainly_there(plain - bg, unsure, ring, seen), max(top, 12 * noise, 0.01 * middle), noise, middle)


def _low(v: np.ndarray, part: float) -> np.ndarray:
    """np.nanpercentile along the first axis, which looks at every place by itself and takes seconds."""
    many = np.count_nonzero(~np.isnan(v), axis=0)
    v = np.sort(v, axis=0)  # (what is missing comes last)
    at = np.maximum(many - 1, 0) * part
    i = np.floor(at).astype(int)
    a, b = (np.take_along_axis(v, k[None], axis=0)[0] for k in (i, np.minimum(i + 1, np.maximum(many - 1, 0))))
    t = at - i
    return np.where(t < 0.5, a + (b - a) * t, b - (b - a) * (1 - t))


def _like_prominences(o: Outside, d: np.ndarray, c: Circle, seen: np.ndarray) -> bool:
    """Whether something stands beside the disk that is as bright and as large as a prominence: a hundredth of the disk's
    brightness, over a few hundredths of its radius each way. A white-light picture with an even glow has nothing like it."""
    ring = (d > 1.006 + 1.5 * c.width / c.radius) & (d < 1.5) & seen
    _, _, found, _ = cv2.connectedComponentsWithStats(((o.light > 0.01 * o.middle) & ring).astype(np.uint8), connectivity=8)
    return len(found) > 1 and float(found[1:, cv2.CC_STAT_AREA].max()) > 3.0 * (0.01 * c.radius) ** 2


def _plainly_there(left: np.ndarray, unsure: np.ndarray, ring: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """How sure the light beside the disk is, place by place, 0..1: a prominence is brighter than the sky over some px in each
    direction, noise is not. Without this the curve that brings up the faint prominences fills the sky with specks. left: what
    is left without the glow, unsure: its noise; ring: where to look what the empty sky is like."""
    if not ring.any():
        return np.ones_like(left)
    local = cv2.GaussianBlur(np.where(seen, left, 0).astype(np.float32), (0, 0), LOCAL)
    noise = cv2.GaussianBlur(np.where(seen, unsure, 0).astype(np.float32), (0, 0), LOCAL)
    level = float(np.median(local[ring]))
    spread = 1.4826 * float(np.median(np.abs(noise[ring] - np.median(noise[ring]))))
    if spread <= 1e-6 * max(float(np.max(local)), 1e-12):  # (one frame, or a picture from elsewhere: there are no two halves)
        spread = 1.4826 * float(np.median(np.abs(local[ring] - level)))
    t = np.clip(((local - level) / max(spread, 1e-12) - SURE[0]) / (SURE[1] - SURE[0]), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _prominences(x: np.ndarray, o: Outside, amount: float) -> np.ndarray:
    """Prominences for the screen. amount 0: as faint as they are beside the disk, with the glow around it."""
    if amount < LEAST:  # (from there on the glow is gone: on the way it fades, so that the slider does not jump)
        faint = np.clip(np.power(np.maximum(x, 0) / max(o.middle, 1e-9), 1 / 2.2) * 0.75, 0, 1).astype(np.float32)
        t = max(amount, 0.0) / LEAST
        return faint if t == 0 else (1 - t) * faint + t * _prominences(x, o, LEAST)
    # below the noise it stays dark; the exponent brings up the faint outer parts, and what is brighter than usual is bent, not
    # cut
    more = float(np.clip(amount - 1, 0, 1))
    y = np.power(np.minimum(np.maximum(o.light - o.noise, 0) / max(o.top - o.noise, 1e-9), 4.0), 0.62 - 0.05 * more)
    y = 0.80 * (0.35 + 0.65 * min(amount, 1.0) + 0.45 * more) * y / (1 + 0.72 * np.maximum(y - 1, 0))
    return np.clip(y, 0, 1).astype(np.float32)

"""Finishing a picture that is too large to be worked on in one piece (a whole Moon of 12,000 x 12,000 px).

The same steps as finish/finish.py. What has to be measured (how blurred it is, which detail both halves agree on, how strong
the noise is) is measured on a good piece of the picture, 2048 px wide; then the picture is filtered block by block with these
same numbers, so that no block looks different from the next. The blocks overlap, and are faded into each other.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

import cv2
import numpy as np

from ..jobs import Job
from ..model import FinishSettings, Picture, Stack

LARGE = 24e6  # px: from here on a picture is finished in blocks
SAMPLE = 2048
BLOCK = 1024
MARGIN = 128  # six layers of detail reach 126 px


def is_large(stack: Stack) -> bool:
    return stack.image.shape[0] * stack.image.shape[1] > LARGE


def finish_mosaic(stack: Stack, settings: FinishSettings | None = None, job: Job | None = None, workers: int = 4) -> Picture:
    """As finish.finish.finish, for a stack of any size, and for one with empty places (missing tiles, steps along the outside):
    these are black in the result, and no lines from the sharpening run along them."""
    if is_large(stack):
        return finish_large(stack, settings, job, workers)
    from ..finish.which import finisher_for
    return finisher_for(stack).finish(settings or FinishSettings(), job)


def filled(image: np.ndarray, on: np.ndarray) -> np.ndarray:
    """The picture with its empty places filled in smoothly from what lies beside them (the "pull-push" of Gortler et al. 1996:
    averages of what is there, coarser and coarser, and back)."""
    image = np.asarray(image, np.float32)
    if min(on.shape) < 2 or on.all():
        return image.copy()
    m = on.astype(np.float32)
    v = image * (m if image.ndim == 2 else m[..., None])
    size = ((on.shape[1] + 1) // 2, (on.shape[0] + 1) // 2)
    few = cv2.resize(m, size, interpolation=cv2.INTER_AREA)
    less = cv2.resize(v, size, interpolation=cv2.INTER_AREA)
    there = few > 0
    div = np.where(there, few, 1)
    less = less / (div if less.ndim == 2 else div[..., None])
    if not there.all() and min(size) >= 2:
        less = filled(less, there)
    wide = cv2.resize(less, (on.shape[1], on.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.where(on if image.ndim == 2 else on[..., None], image, wide)


def best_piece(stack: Stack, side: int = SAMPLE) -> tuple[slice, slice]:
    """Where the picture shows the most: lit, whole, and full of detail."""
    h, w = stack.image.shape[:2]
    if h <= side and w <= side:
        return slice(0, h), slice(0, w)
    k = 8
    small = _small(stack.image, k)
    seen = _small(np.asarray(stack.weight[::1]), k) > 0 if stack.weight.ndim == 2 else np.ones(small.shape, bool)
    top = float(np.percentile(small[seen], 99)) if seen.any() else 1.0
    fine = np.abs(small - cv2.GaussianBlur(small, (0, 0), 2))
    good = (np.minimum(fine, 0.05 * top) * (small > 0.12 * top) * seen).astype(np.float32)
    n = min(side // k, small.shape[0]), min(side // k, small.shape[1])
    total = cv2.boxFilter(good, -1, (n[1], n[0]), normalize=True, borderType=cv2.BORDER_CONSTANT)
    total = total[n[0] // 2:small.shape[0] - (n[0] - 1) // 2, n[1] // 2:small.shape[1] - (n[1] - 1) // 2]
    y, x = np.unravel_index(int(np.argmax(total)), total.shape)
    y, x = min(int(y) * k, max(0, h - side)), min(int(x) * k, max(0, w - side))
    return slice(y, min(h, y + side)), slice(x, min(w, x + side))


def _small(a: np.ndarray, k: int) -> np.ndarray:
    """The brightness, k times smaller, read in stripes."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    out = np.empty((h // k, w // k), np.float32)
    for y in range(0, h, 64 * k):
        s = np.asarray(a[y:min(h, y + 64 * k), :w], np.float32)
        s = s if s.ndim == 2 else s.mean(axis=2)
        out[y // k:(y + s.shape[0]) // k] = cv2.resize(s, (w // k, s.shape[0] // k), interpolation=cv2.INTER_AREA)
    return out


def finish_large(stack: Stack, settings: FinishSettings | None = None, job: Job | None = None, workers: int = 4,
                 block: int = BLOCK,
                 make: Callable | None = None) -> Picture:
    """make(shape) -> an array for the result (a memory-mapped one, when it should not stay in the memory)."""
    from ..finish import colour as colour_
    from ..finish import light, wavelets
    from ..finish import finish as f_
    s, job = settings or FinishSettings(), job or Job()
    job.step(0.0, "Measuring the picture")
    piece = best_piece(stack)
    cut = replace(stack, image=np.asarray(stack.image[piece]), half_a=np.asarray(stack.half_a[piece]),
                  half_b=np.asarray(stack.half_b[piece]),
                  weight=np.asarray(stack.weight[piece]), outline=None, info={})
    one = f_.Finisher(cut)
    _, used, info = one.linear(s)
    p = one.prepared(s.align_colours, None, s.smear)
    sh = one._cache["sharpen"][1]
    nc, d, blurs = p["nc"], p["detail"], sh["blurs"]
    black = (np.asarray(p["black"], np.float32) if not np.any(stack.black) and p["has_sky"]
             else np.broadcast_to(np.asarray(stack.black, np.float32).ravel(), (nc,)))
    small = _small(stack.image, 8) - float(black.mean())
    level = (float(np.percentile(small[_small(stack.weight, 8) > 0], 99.5)) if (np.asarray(stack.weight[::64, ::64]) > 0).any()
             else p["level"])
    seen = _small(stack.weight, 8) > 0
    lit = small > 0.12 * level
    beside = _beside_the_limb(np.where(seen, small, 0).astype(np.float32))
    balance = np.asarray(used.balance if nc == 3 and used.balance is not None else [1.0] * nc, np.float32)
    auto = s.auto and s.method != "none"
    k = np.linspace(0.0, 0.7072, f_.TABLE, dtype=np.float32)
    table = []
    if auto:
        keep = f_.keep_weight(d, k, float(sh["strength_used"]))
        for c in range(nc):
            otf = blurs[c].otf(k, c)
            doubt = f_.DOUBT * 2.0 ** (-2.0 * min(s.strength, 1.0)) if s.strength > 0 else f_.DOUBT
            table.append(keep * otf / (otf * otf + doubt * doubt))
    layers = f_._six(s.layers) if not s.auto else [(1.0, 0.0)] * wavelets.LAYERS
    gains: dict[tuple, list] = {}

    def gain_for(shape: tuple[int, int]) -> list:
        full = f_._padded_shape(shape)
        if full not in gains:
            i = np.minimum(f_.freq_grid(full) * ((f_.TABLE - 1) / 0.7072) + 0.5, f_.TABLE - 1).astype(np.int32)
            gains[full] = [t[i] for t in table]
        return gains[full]

    def one_block(img, a, b, dark, limb) -> np.ndarray:
        """(h, w, colours) in, the same out: sharpened, noise taken out, balanced, linear."""
        for v in (img, a, b):
            v -= black
        if nc == 3 and s.align_colours:
            for v in (img, a, b):
                for c in (0, 2):
                    v[..., c] = colour_.shift_channel(np.ascontiguousarray(v[..., c]), *p["shifts"][c])
        noise = 0.5 * (a - b)
        if not auto:
            lay, rest = wavelets.split(img)
            nlay, _ = wavelets.split(noise)
            for j, (amount, den) in enumerate(layers):
                g = (wavelets.shrink_gain(wavelets.local_power(lay[j], j), wavelets.local_power(nlay[j], j), 2.0 * den)
                     if den > 0 else 1.0)
                rest = rest + amount * g * lay[j]
            return rest.reshape(img.shape) * balance
        gain = gain_for(img.shape[:2])
        if s.method == "richardson-lucy":
            sharp = np.dstack([f_.richardson_lucy(np.maximum(img[..., c], 0), blurs[c], c, np.maximum(img[..., c], 1e-6),
                                                  int(sh["rounds"]))
                               for c in range(nc)])
        else:
            sharp = np.dstack([f_._filtered(np.ascontiguousarray(img[..., c]), gain[c]) for c in range(nc)])
            # beside the sky, where sharpening leaves lines along the limb: with the model of clean edges
            if s.clean_limb and limb is not None:
                # (no model comes back for a block that is all ground, so a strip of the margin is made dark)
                cv2.copyTo(np.zeros_like(img), dark, img)
                with np.errstate(divide="ignore", invalid="ignore"):
                    edges = f_._edge_model({"img": img, "nc": nc, "detail": d, "level": level}, blurs)
                if edges is not None:
                    res = img - edges[1]
                    soft = float(np.clip(d.detail_px / 2.27, 1.0, 6.0)) / 2.355
                    clean = cv2.GaussianBlur(edges[0], (0, 0), soft).reshape(img.shape)
                    with_model = (np.dstack([f_._filtered(np.ascontiguousarray(res[..., c]), gain[c]) for c in range(nc)])
                                  + clean)
                    sharp += (with_model - sharp) * limb[..., None]
        nz = np.dstack([f_._filtered(np.ascontiguousarray(noise[..., c]), gain[c]) for c in range(nc)])
        parts = one._layers_for_noise({"sharp": sharp, "noise": nz, "blurs": blurs}, balance,
                                      {**p, "has_sky": False, "level": level})
        return one._denoised(parts, float(s.denoise))

    h, w = stack.image.shape[:2]
    shape = (h, w) if nc == 1 else (h, w, nc)
    out = make(shape) if make else np.zeros(shape, np.float32)
    fade = 32
    ys, xs = _cuts(h, block), _cuts(w, block)

    def work(y0, y1, x0, x1):
        # each block is worked out `fade` px further than its place, and `MARGIN` more that are thrown away
        ya, yb, xa, xb = max(0, y0 - fade), min(h, y1 + fade), max(0, x0 - fade), min(w, x1 + fade)
        yy, xx = (max(0, ya - MARGIN), min(h, yb + MARGIN)), (max(0, xa - MARGIN), min(w, xb + MARGIN))
        area = (slice(*yy), slice(*xx))
        on = np.asarray(stack.weight[area]) > 0
        if not on.any():
            return None
        img, a, b = (f_._chans(filled(v[area], on)) for v in (stack.image, stack.half_a, stack.half_b))
        dark, n = np.zeros(on.shape, np.uint8), 48
        side = [i for i, free in enumerate((ya - yy[0], yy[1] - yb, xa - xx[0], xx[1] - xb)) if free == MARGIN]
        if side:
            dark[(slice(0, n), slice(-n, None), (slice(None), slice(0, n)), (slice(None), slice(-n, None)))[side[0]]] = 1
        gy, gx = np.mgrid[yy[0]:yy[1], xx[0]:xx[1]].astype(np.float32)
        limb = _wide(beside, (gx + 0.5) / 8 - 0.5, (gy + 0.5) / 8 - 0.5)
        r = one_block(img, a, b, dark, limb if limb.max() > 0.01 else None) * on[..., None]
        return ya, yb, xa, xb, r[ya - yy[0]:yb - yy[0], xa - xx[0]:xb - xx[0]]

    def ramp(n0, n1, lo, hi, end):
        v = np.ones(hi - lo, np.float32)
        t = (np.arange(2 * fade) + 0.5) / (2 * fade)
        if lo > 0:
            v[:2 * fade] = t[:len(v)]
        if hi < end:
            v[-2 * fade:] = np.minimum(v[-2 * fade:], t[::-1][-len(v):])
        return v
    todo = [(y0, y1, x0, x1) for y0, y1 in ys for x0, x1 in xs]
    if auto:
        gain_for((block + 2 * MARGIN + 2 * fade,) * 2)
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        running = {pool.submit(work, *t): t for t in todo}
        for r in as_completed(running):
            got, (y0, y1, x0, x1) = r.result(), running.pop(r)
            done += 1
            try:
                job.step(0.1 + 0.75 * done / len(todo), "Sharpening")
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            if got is not None:
                ya, yb, xa, xb, v = got
                m = np.outer(ramp(y0, y1, ya, yb, h), ramp(x0, x1, xa, xb, w))
                out[ya:yb, xa:xb] += v[..., 0] * m if nc == 1 else v * m[..., None]
    job.step(0.87, "Light")
    if s.black is not None:
        used = replace(used, black=float(s.black))
    lift = float(s.black) - float(black.mean()) if s.black is not None else 0.0
    white = float(s.white) if s.white else _white(out, level, light)
    gamma = float(s.gamma) if s.gamma else light.GAMMA_SURFACE
    base, step = None, 8
    if s.local_contrast > 0:
        r = max(8.0, 0.25 * min(h, w) / 6) / step
        base = light.guided_smooth(light.tone(_small(out, step), white, gamma), max(2, int(round(r))), 0.04**2 * 4)
        near = cv2.GaussianBlur(cv2.dilate(lit.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
    for y in range(0, h, 512):
        job.step(0.87 + 0.12 * y / h)
        v = np.asarray(out[y:y + 512])
        if v.ndim == 3 and s.saturation != 1:
            v = colour_.saturate(v, float(s.saturation))
        v = light.tone(v - lift, white, gamma)
        if base is not None:
            lum = np.asarray(out[max(0, y - 16):y + 528])
            lum = light.tone((lum if lum.ndim == 2 else lum.mean(axis=2)) - lift, white, gamma)
            lum = cv2.GaussianBlur(lum, (0, 0), step / 2)[min(y, 16):][:v.shape[0]]
            gy, gx = np.mgrid[y:y + v.shape[0], 0:w].astype(np.float32)
            gx, gy = (gx + 0.5) / step - 0.5, (gy + 0.5) / step - 0.5
            more = float(s.local_contrast) * (lum - _wide(base, gx, gy)) * _wide(near, gx, gy)
            old = v if v.ndim == 2 else v.mean(axis=2)
            new = np.clip(old + more, 0, 1)
            v = new if v.ndim == 2 else np.clip(v * (new / np.maximum(old, 1e-4))[..., None], 0, 1)
        on = np.asarray(stack.weight[y:y + 512]) > 0
        out[y:y + 512] = v * (on if v.ndim == 2 else on[..., None])
    if s.terminator > 0 and stack.meta.get_value("object") == "moon":
        from .lunar_light import LunarLight, lunar_light
        lunar_light(out, LunarLight(lift=float(s.terminator)), out)
    used = replace(used, black=float(s.black) if s.black is not None else float(black.mean()), white=white, gamma=gamma)
    info = {**info, "in_blocks": len(todo), "measured_on": [piece[1].start, piece[0].start, piece[1].stop, piece[0].stop],
            "black": [float(v) for v in black]}
    job.step(1.0)
    return Picture(out, used, d.detail_arcsec if d.detail_arcsec else d.detail_px, d.curve(), None, info)


def _beside_the_limb(small: np.ndarray) -> np.ndarray:
    """1 near the limb (on the 8 times smaller picture), 0 elsewhere: the edge of night and the shadows in craters are no sharp
    edges of the Moon."""
    from ..sun.limb import find_circle
    c = find_circle(small)
    if c is None:
        return np.zeros(small.shape, np.float32)
    return np.clip((10 - np.abs(c.distance(small.shape) - 1) * c.radius) / 4, 0, 1).astype(np.float32)


def _wide(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _cuts(n: int, block: int) -> list[tuple[int, int]]:
    count = max(1, round(n / block))
    at = np.linspace(0, n, count + 1).astype(int)
    return list(zip(at[:-1].tolist(), at[1:].tolist()))


def _white(a: np.ndarray, level: float, light) -> float:
    """light.white_level from every fourth stripe of the picture: a sample is enough."""
    best = []
    for y in range(0, a.shape[0], 256):
        v = np.asarray(a[y:y + 64], np.float32)
        v = v if v.ndim == 2 else v.max(axis=2)
        v = cv2.GaussianBlur(v, (0, 0), 1.0)
        best.append(v[v > 0.12 * level][::3])
    v = np.concatenate(best) if best else np.zeros(0)
    return max(float(np.percentile(v, 99.97)), 1e-9) / 0.92 if v.size else 1.0

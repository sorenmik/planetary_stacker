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
    if on.all():
        return image.copy()
    image = np.where(on if image.ndim == 2 else on[..., None], image, np.float32(0))  # (what is there may be no number)
    if min(on.shape) < 2:
        return image
    m, v = on.astype(np.float32), image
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


def there(stack: Stack) -> np.ndarray:
    """Where the picture has something: some frames, and a number in every colour of the picture and of both halves."""
    on = np.empty(stack.image.shape[:2], bool)
    for y in range(0, on.shape[0], 512):
        part = slice(y, y + 512)
        on[part] = np.asarray(stack.weight[part]) > 0
        for a in (stack.image, stack.half_a, stack.half_b):
            v = np.asarray(a[part])
            if not np.isfinite(np.sum(v, dtype=np.float64)):
                on[part] &= np.isfinite(v) if v.ndim == 2 else np.isfinite(v).all(axis=2)
    return on


def best_piece(stack: Stack, side: int = SAMPLE, on: np.ndarray | None = None) -> tuple[slice, slice]:
    """Where the picture shows the most: lit, whole, and full of detail. on: see `there`."""
    h, w = stack.image.shape[:2]
    if h <= side and w <= side:
        return slice(0, h), slice(0, w)
    k = 8
    on = there(stack) if on is None else on
    small, seen = _small(stack.image, k, on), _small(on, k) > 0
    top = float(np.percentile(small[seen], 99)) if seen.any() else 1.0
    fine = np.abs(small - cv2.GaussianBlur(small, (0, 0), 2))
    good = (np.minimum(fine, 0.05 * top) * (small > 0.12 * top) * seen).astype(np.float32)
    n = min(side // k, small.shape[0]), min(side // k, small.shape[1])
    total = cv2.boxFilter(good, -1, (n[1], n[0]), normalize=True, borderType=cv2.BORDER_CONSTANT)
    total = total[n[0] // 2:small.shape[0] - (n[0] - 1) // 2, n[1] // 2:small.shape[1] - (n[1] - 1) // 2]
    y, x = np.unravel_index(int(np.argmax(total)), total.shape)
    y, x = min(int(y) * k, max(0, h - side)), min(int(x) * k, max(0, w - side))
    return slice(y, min(h, y + side)), slice(x, min(w, x + side))


def _small(a: np.ndarray, k: int, on: np.ndarray | None = None, colours: bool = False,
           change: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """The brightness (colours: each colour), k times smaller, read in stripes. on: 0 where it is False. change: done to every
    stripe before it is made smaller."""
    k = max(1, min(k, *a.shape[:2]))
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    out = np.empty((h // k, w // k, *(a.shape[2:] if colours else ())), np.float32)
    high = max(1, 512 // k) * k
    for y in range(0, h, high):
        s = np.asarray(a[y:min(h, y + high), :w], np.float32)
        if on is not None:
            s = np.where(on[y:y + s.shape[0], :w] if s.ndim == 2 else on[y:y + s.shape[0], :w, None], s, np.float32(0))
        s = change(s) if change is not None else s
        s = s if s.ndim == 2 or colours else s.mean(axis=2)
        out[y // k:(y + s.shape[0]) // k] = cv2.resize(s, (w // k, s.shape[0] // k), interpolation=cv2.INTER_AREA
                                                       ).reshape(-1, *out.shape[1:])
    return out


def _lit(image: np.ndarray, k: int, on: np.ndarray, small: np.ndarray) -> np.ndarray:
    """disk.lit_mask of the whole picture, k times smaller: where any place is lit. (Asked of the smaller picture itself, the
    specks of light in the dark are gone, and a dark piece of ground passes for sky.) small: the picture k times smaller, its
    empty places filled in; it counts where something is empty."""
    h, w = small.shape
    most, some, plain = np.empty_like(small), [], []
    high = max(1, 512 // k)
    for y in range(0, h, high):
        y0, y1 = max(0, y * k - 8), min(image.shape[0], (y + high) * k + 8)
        v = np.where(on[y0:y1] if image.ndim == 2 else on[y0:y1, :, None], image[y0:y1], 0).astype(np.float32)
        v = v if v.ndim == 2 else v.mean(axis=2)
        n = min(high, h - y)
        rows = slice(y * k - y0, y * k - y0 + n * k)
        soft = cv2.GaussianBlur(v, (0, 0), 2.0)[rows, :w * k]
        most[y:y + n] = soft.reshape(n, k, w, k).max(axis=(1, 3))
        full = on[y0:y1][rows, :w * k][::3, ::3]
        some.append(soft[::3, ::3][full])
        plain.append(v[rows, :w * k][::3, ::3][full])
    some, plain = np.concatenate(some), np.concatenate(plain)
    if not some.size:
        return np.zeros(small.shape, bool)
    most = np.where(_small(on, k) > 0.999, most, small)
    low = float(np.percentile(plain, 0.5))
    return most - low > 0.12 * (float(np.percentile(some, 99.5)) - low)


def finish_large(stack: Stack, settings: FinishSettings | None = None, job: Job | None = None, workers: int = 4,
                 block: int = BLOCK,
                 make: Callable | None = None) -> Picture:
    """make(shape) -> an array for the result (a memory-mapped one, when it should not stay in the memory)."""
    from ..finish import colour as colour_
    from ..finish import disk, light, wavelets
    from ..finish import finish as f_
    from ..finish import smear as smear_
    s, job = settings or FinishSettings(), job or Job()
    job.step(0.0, "Measuring the picture")
    h, w = stack.image.shape[:2]
    nc = 1 if stack.image.ndim == 2 else stack.image.shape[2]
    on = there(stack)
    # the sky's level and the colour: of the whole picture, as where it is finished in one piece
    coarse = max(1, min(8, min(h, w) // 256))
    whole = f_._chans(filled(_small(stack.image, coarse, on, True), _small(on, coarse) > 0.999))
    sky = light.sky_level(whole, _lit(stack.image, coarse, on, whole.mean(axis=2)))
    black = sky if sky is not None else np.broadcast_to(np.asarray(stack.black, np.float32).ravel(), (nc,))
    asked, bal_from = s, None
    piece = best_piece(stack, on=on)
    here = on[piece]
    cut = replace(stack, image=filled(stack.image[piece], here), half_a=filled(stack.half_a[piece], here),
                  half_b=filled(stack.half_b[piece], here),
                  weight=np.where(here, stack.weight[piece], 0).astype(np.float32), outline=None)
    gamma = light.gamma_of(s.gamma, bool(stack.surface) or sky is None)  # (as Finisher.prepared tells a surface)
    if nc == 3:
        bright = disk.lit_mask((whole - black).mean(axis=2))[0]
        means = np.array([float((whole[..., c] - black[c])[bright].sum()) for c in range(nc)])
        if s.balance is None:
            noise = 0.5 * (cut.half_a - cut.half_b)[here].std(axis=0) * bright.sum()
            bal, bal_from = colour_.balance(means, stack.meta.get_value("object"), noise, gamma)
            asked = replace(s, balance=bal)
    one = f_.Finisher(cut)
    _, used, info = one.linear(asked, job.part(0.0, 0.1))
    if bal_from is not None:
        info["balance_from"] = bal_from
    p = one.prepared(s.align_colours, None, s.smear)
    sh = one._cache["sharpen"][1]
    d, blurs = p["detail"], sh["blurs"]
    small, seen = _small(stack.image, 8, on) - float(black.mean()), _small(on, 8) > 0
    level = float(np.percentile(small[seen], 99.5)) if seen.any() else p["level"]
    lit = small > 0.12 * level
    beside = _beside_the_limb(np.where(seen, small, 0).astype(np.float32))
    balance = np.asarray(used.balance if nc == 3 and used.balance is not None else [1.0] * nc, np.float32)
    # as Finisher._linear: By hand begins with Auto's picture, and what Auto's six layers leave of it stays, the less the
    # further the amounts are from Auto's
    plain = s.method == "none"
    layers = [(float(a), float(n)) for a, n in used.layers]
    begin, part = None if plain else [(float(a), float(n)) for a, n in sh["layers"]], 0.0
    auto = not plain and (s.auto or layers == begin)  # Auto's picture and nothing else
    if not plain and not auto:
        a0, a1 = (np.array([v[0] for v in six]) - 1.0 for six in (begin, layers))
        part = float(np.clip((a0 @ a1) / max(float(a0 @ a0), 1e-9), 0, 1))
    # a picture without halves: the noise that was guessed for it, made up the same way
    made = None if p["halves"] else [float(np.sqrt(v.noise[0])) for v in p["detail_c"]]
    grain = np.random.default_rng(1).standard_normal((BLOCK, BLOCK)).astype(np.float32) if made else None
    k = np.linspace(0.0, 0.7072, f_.TABLE, dtype=np.float32)
    table = []
    if auto or part > 0:
        keep = f_.keep_weight(d, k, float(sh["strength_used"]))
        for c in range(nc):
            otf = d.through(k, blurs[c].otf(k, c))
            doubt = f_.doubt_of(d, s.strength)
            table.append(keep * otf / (otf * otf + doubt * doubt))
    gains: dict[tuple, list] = {}

    def gain_for(shape: tuple[int, int]) -> list:
        full = f_._padded_shape(shape)
        if full not in gains:
            i = np.minimum(f_.freq_grid(full) * ((f_.TABLE - 1) / 0.7072) + 0.5, f_.TABLE - 1).astype(np.int32)
            gains[full] = [t[i] for t in table]
        return gains[full]

    def one_block(img, a, b, dark, limb, at, kept) -> np.ndarray:
        """(h, w, colours) in, the same out: sharpened, noise taken out, balanced, linear. at: the block's first row and
        column; kept: the rows and columns of it that are not thrown away."""
        for v in (img, a, b):
            v -= black
            for c in range(nc):
                if s.align_colours and p["shifts"][c] != (0.0, 0.0):
                    v[..., c] = colour_.shift_channel(np.ascontiguousarray(v[..., c]), *p["shifts"][c])
                v[..., c] = smear_.take_out(np.ascontiguousarray(v[..., c]), p["smear"][c])
        if s.auto and plain:
            return img * balance
        noise = 0.5 * (a - b)
        if made:
            rows, columns = (np.arange(n) + first for n, first in zip(img.shape[:2], at))
            noise = np.dstack([m * grain[np.ix_(rows % BLOCK, (columns + 97 * c) % BLOCK)] for c, m in enumerate(made)])
        rest = clean = None
        if s.clean_limb and (limb is not None or (sky is not None and not auto)):
            # where sharpening leaves lines along an edge: with the model of clean edges. For Auto beside the sky only (the
            # edge of night and the shadows in craters come out truer without it), for the six layers everywhere: strong
            # ones draw bright rims round every shadow
            # (no model comes back for a block that is all ground, so a strip of the margin is made dark)
            shaded = img.copy()
            cv2.copyTo(np.zeros_like(img), dark, shaded)
            with np.errstate(divide="ignore", invalid="ignore"):
                edges = f_._edge_model({"img": shaded, "nc": nc, "detail": d, "level": level}, blurs)
            if edges is not None:
                rest = shaded - edges[1]
                mid = min(1, nc - 1)
                clean = cv2.GaussianBlur(edges[0], (0, 0), f_._clean_edge(d, blurs[mid].fwhm(mid))).reshape(img.shape)

        def sharpened(way: Callable[[np.ndarray], np.ndarray], everywhere: bool = False) -> np.ndarray:
            if rest is None or (limb is None and not everywhere):
                return way(img)
            if everywhere:
                return way(rest) + clean
            x = way(img)
            return x + (way(rest) + clean - x) * limb[..., None]

        def by_layers(six: list[tuple[float, float]]) -> np.ndarray:
            six = [(amount, n * float(s.denoise)) for amount, n in six]
            return sharpened(lambda v: wavelets.by_hand(v, noise, six, bool(s.linked))[0], sky is not None) * balance

        x = None if auto else by_layers(layers)
        if not auto and part == 0:
            return x
        gain = gain_for(img.shape[:2])

        def by_filter(v: np.ndarray) -> np.ndarray:
            return np.dstack([f_._filtered(np.ascontiguousarray(v[..., c]), gain[c]) for c in range(nc)])
        if s.method == "richardson-lucy":
            sharp = np.dstack([f_.richardson_lucy(np.maximum(img[..., c], 0), blurs[c], c, np.maximum(img[..., c], 1e-6),
                                                  int(sh["rounds"]))
                               for c in range(nc)])
        else:
            sharp = sharpened(by_filter)
        block_sh, block_p = {"sharp": sharp, "noise": by_filter(noise), "blurs": blurs}, {**p, "has_sky": False, "level": level}
        parts = one._layers_for_noise(block_sh, balance, block_p)
        if used.trained_noise:
            needed = np.zeros(img.shape[:2], bool)
            needed[kept] = True
            found = one._denoised_by_net(parts, block_sh, balance, block_p, float(s.denoise), sh["whole"], needed)
        else:
            found = one._denoised(parts, float(s.denoise))
        return found if auto else x + part * (found - by_layers(begin))

    shape = (h, w) if nc == 1 else (h, w, nc)
    out = make(shape) if make else np.zeros(shape, np.float32)
    fade = 32
    ys, xs = _cuts(h, block), _cuts(w, block)

    def work(y0, y1, x0, x1):
        # each block is worked out `fade` px further than its place, and `MARGIN` more that are thrown away
        ya, yb, xa, xb = max(0, y0 - fade), min(h, y1 + fade), max(0, x0 - fade), min(w, x1 + fade)
        yy, xx = (max(0, ya - MARGIN), min(h, yb + MARGIN)), (max(0, xa - MARGIN), min(w, xb + MARGIN))
        area = (slice(*yy), slice(*xx))
        full = on[area]
        if not full.any():
            return None
        img, a, b = (f_._chans(filled(v[area], full)) for v in (stack.image, stack.half_a, stack.half_b))
        dark, n = np.zeros(full.shape, np.uint8), 48
        side = [i for i, free in enumerate((ya - yy[0], yy[1] - yb, xa - xx[0], xx[1] - xb)) if free == MARGIN]
        if side:
            dark[(slice(0, n), slice(-n, None), (slice(None), slice(0, n)), (slice(None), slice(-n, None)))[side[0]]] = 1
        gy, gx = np.mgrid[yy[0]:yy[1], xx[0]:xx[1]].astype(np.float32)
        limb = _wide(beside, (gx + 0.5) / 8 - 0.5, (gy + 0.5) / 8 - 0.5)
        kept = (slice(ya - yy[0], yb - yy[0]), slice(xa - xx[0], xb - xx[0]))
        r = one_block(img, a, b, dark, limb if limb.max() > 0.01 else None, (yy[0], xx[0]), kept) * full[..., None]
        return ya, yb, xa, xb, r[kept]

    def ramp(n0, n1, lo, hi, end):
        v = np.ones(hi - lo, np.float32)
        t = (np.arange(2 * fade) + 0.5) / (2 * fade)
        if lo > 0:
            v[:2 * fade] = t[:len(v)]
        if hi < end:
            v[-2 * fade:] = np.minimum(v[-2 * fade:], t[::-1][-len(v):])
        return v
    todo = [(y0, y1, x0, x1) for y0, y1 in ys for x0, x1 in xs]
    if table:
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
    lift = float(s.black) - float(black.mean()) if s.black is not None else 0.0
    stays = colour_.average(means, used.balance, stack.meta.get_value("object")) if nc == 3 else None
    amount = float(s.saturation) * colour_.eased(stack.meta.get_value("object"), gamma)

    def coloured(v: np.ndarray) -> np.ndarray:
        # (the order of Finisher.finish: black, the colours, and only then what is white)
        v = np.asarray(v, np.float32) - np.float32(lift)
        return colour_.saturate(v, amount, stays) if v.ndim == 3 else v

    white = float(s.white) if s.white else _white(out, level - lift, light, coloured)

    def toned(v: np.ndarray) -> np.ndarray:
        return light.tone(coloured(v), white, gamma)

    base = None
    if s.local_contrast > 0:  # (light.local_contrast in stripes, with the same sizes)
        r = max(2, int(round(max(8.0, 0.25 * min(h, w) / 6))))
        step = max(1, r // 8)
        reach = 3 * step // 2 + 2
        # (the empty places filled in: as black ones they would darken what lies beside them)
        base = light.guided_smooth(filled(_small(out, step, change=toned), _small(on, step) > 0.999), max(2, r // step),
                                   0.04 ** 2 * 4)
        near = cv2.GaussianBlur(cv2.dilate(lit.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
        above = np.zeros((0, *shape[1:]), np.float32)  # the last rows of the stripe before, still linear
    for y in range(0, h, 512):
        job.step(0.87 + 0.12 * y / h)
        raw = np.array(out[y:y + 512])
        v = toned(raw)
        if base is not None:
            lum = toned(np.concatenate([above, raw, np.asarray(out[y + 512:y + 512 + reach])]))
            lum = filled(lum if lum.ndim == 2 else lum.mean(axis=2), on[y - len(above):y + 512 + reach])
            lum = cv2.GaussianBlur(lum, (0, 0), max(1.0, step / 2))[len(above):][:len(raw)]
            above = raw[-reach:]
            gy, gx = np.mgrid[y:y + v.shape[0], 0:w].astype(np.float32) + 0.5
            more = float(s.local_contrast) * (lum - _wide(base, gx / step - 0.5, gy / step - 0.5))
            more *= _wide(near, gx / 8 - 0.5, gy / 8 - 0.5)
            old = v if v.ndim == 2 else v.mean(axis=2)
            new = np.clip(old + more, 0, 1)
            v = new if v.ndim == 2 else np.clip(v * (new / np.maximum(old, 1e-4))[..., None], 0, 1)
        out[y:y + 512] = v * (on[y:y + 512] if v.ndim == 2 else on[y:y + 512, :, None])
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


def _white(a: np.ndarray, level: float, light, change: Callable[[np.ndarray], np.ndarray]) -> float:
    """light.white_level, read in stripes. Of a picture of several times LARGE only every second, third ... stripe: a sample is
    enough, but not a small one (the brightest places are few). change: done to each stripe first."""
    best = []
    for y in range(0, a.shape[0], 256 * max(1, round(a.shape[0] * a.shape[1] / LARGE))):
        v = change(a[y:y + 256])
        v = v if v.ndim == 2 else v.max(axis=2)
        v = cv2.GaussianBlur(v, (0, 0), 1.0)
        best.append(v[v > 0.12 * level])
    v = np.concatenate(best) if best else np.zeros(0)
    return max(float(np.percentile(v, 99.97)), 1e-9) / 0.92 if v.size else 1.0

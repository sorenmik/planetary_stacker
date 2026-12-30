"""A first quick pass over a recording: where the planet is in every frame, how sharp each frame is, which frames are
unusable, which sensor pixels are always wrong, and a first reference picture with the alignment patches on it."""
from __future__ import annotations

import json
import math
import threading
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..files import put
from ..io.recording import Recording
from ..jobs import Job
from ..model import Outline, StackSettings
from . import align, impact, turned
from .frames import Source, bright_level, each_frame

SMALL = 160  # the long side of the small picture used to find the planet
FINE, COARSE = 1.0, 2.0  # the sharpness is the detail between these two smoothings (sigma, px)
GRID = 28  # the sharpness is also kept place by place, on about this many cells along the long side
SURFACE_OBJECTS = ("moon", "sun")


@dataclass
class Analysis:
    """What the first pass found. Arrays have one value for each frame.

    A point (cx, cy) of the reference picture (and of the stack) is at (cx + x[i] - x0, cy + y[i] - y0) in frame i."""

    n: int
    width: int
    height: int
    quality: np.ndarray  # 0..1-ish: fine detail, the noise taken out, the brightness divided out. Higher is sharper
    brightness: np.ndarray  # of the object above the sky, 1.0 = full scale
    x: np.ndarray  # the planet's centre in the frame; for a surface: how far the picture has moved
    y: np.ndarray
    good: np.ndarray  # bool
    why: list[str]  # "" for a good frame, else "planet cut off", "torn", "empty", "double", "clouds", "another place",
    # "another exposure", "upside down"
    surface: bool
    x0: float
    y0: float
    outline: Outline | None
    patch: int  # side of an alignment patch
    patches: np.ndarray  # (m, 3) float32: centre x, centre y, side; on the reference picture
    suggested_percent: float
    reference: np.ndarray  # (h, w) the best frames added up, moved as a whole only
    noise: np.ndarray  # the noise of one raw pixel in each frame (standard deviation, 1.0 = full scale)
    noise_level: float  # its median
    background: float  # the sky's level
    cell: int  # the local sharpness is known on squares of this side
    local: np.ndarray  # (n, gy, gx) float16: sharpness place by place, on the reference picture's coordinates
    hot: np.ndarray  # (k, 2) y, x of sensor pixels that are always wrong
    info: dict = field(default_factory=dict)
    crossed: np.ndarray | None = None  # (n, gy, gx) bool: something flew through this cell in this frame (None: not looked for)

    ARRAYS = ("quality", "brightness", "x", "y", "good", "patches", "reference", "noise", "local", "hot")

    def to_json(self) -> dict:
        """The small things, for the window's graph (no pictures)."""
        d = {k: getattr(self, k) for k in ("n", "width", "height", "why", "surface", "x0", "y0", "patch", "suggested_percent",
                                             "noise_level", "background", "cell", "info")}
        d["outline"] = asdict(self.outline) if self.outline else None
        for k in ("quality", "brightness", "x", "y", "good", "patches"):
            d[k] = np.asarray(getattr(self, k)).tolist()
        return d

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        head = self.to_json()
        for k in ("quality", "brightness", "x", "y", "good", "patches"):
            head.pop(k)
        part = path.with_name(path.name + ".part")
        try:
            with open(part, "wb") as f:
                more = {} if self.crossed is None else {"crossed": np.packbits(self.crossed, axis=None)}
                np.savez_compressed(f, head=np.array(json.dumps(head)), **{k: getattr(self, k) for k in self.ARRAYS}, **more)
            put(part, path)
        finally:
            part.unlink(missing_ok=True)  # (the disk is full: half a file would keep it so)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Analysis:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            arrays = {k: z[k] for k in cls.ARRAYS}
            if "crossed" in z:
                shape = arrays["local"].shape
                arrays["crossed"] = np.unpackbits(z["crossed"], count=int(np.prod(shape))).astype(bool).reshape(shape)
        o = head.pop("outline")
        return cls(**head, **arrays, outline=Outline(**o) if o else None)

    def offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """How far each frame is moved against the reference picture."""
        return self.x - self.x0, self.y - self.y0


def _levels(small: np.ndarray, surface: bool, size: float = 1.0) -> tuple[float, float]:
    """The sky's brightness and the object's. size: how many px of the recording a px of the picture is wide."""
    v = small.ravel()
    k = int((0.01 if surface else 0.2) * (v.size - 1))
    low = float(np.partition(v, k)[k])
    return low, bright_level(small, low, surface, size)


def _border_share(mask: np.ndarray) -> float:
    ring = np.concatenate([mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]])
    return float(ring.mean())


def _biggest(mask: np.ndarray) -> tuple[int, int, int, int, int] | None:
    """Box (x0, y0, x1, y1) and area of the largest connected part of the mask."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = (int(v) for v in stats[k])
    return x, y, x + w, y + h, a


WHITE = 0.97  # of full scale: a frame whose object is this bright has white parts
RIVAL = 0.5  # another bright thing counts as a second object from this share of the largest one's area


def _followed(mask: np.ndarray, near: tuple[float, float] | None
              ) -> tuple[tuple[int, int, int, int, int] | None, tuple[float, float] | None, tuple[float, float] | None]:
    """`_biggest`, but of several parts of about the same size (two planets, a double star) the one nearest to `near` (x,
    y; None: the largest). Also its middle, and where the other one is from it (x, y; None: there is no other)."""
    count, _, stats, mids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return None, None, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas))
    other = None
    if count > 2:
        rivals = np.nonzero(areas >= RIVAL * areas[k])[0]
        if len(rivals) > 1:
            if near is not None:
                k = int(rivals[np.argmin(np.hypot(mids[1 + rivals, 0] - near[0], mids[1 + rivals, 1] - near[1]))])
            rest = rivals[rivals != k]
            o = int(rest[np.argmax(areas[rest])])
            other = (float(mids[1 + o, 0] - mids[1 + k, 0]), float(mids[1 + o, 1] - mids[1 + k, 1]))
    x, y, w, h, a = (int(v) for v in stats[1 + k])
    return (x, y, x + w, y + h, a), (float(mids[1 + k, 0]), float(mids[1 + k, 1])), other


def _ramp(g: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0 below lo, 1 above hi, straight in between."""
    k = 1.0 / max(hi - lo, 1e-9)
    r = cv2.addWeighted(g, k, g, 0.0, -lo * k)
    cv2.threshold(r, 1.0, 0, cv2.THRESH_TRUNC, dst=r)
    cv2.threshold(r, 0.0, 0, cv2.THRESH_TOZERO, dst=r)
    return r


def _tear(lum: np.ndarray) -> float:
    """How much one row stands out as a break across the picture (a frame put together from two)."""
    if lum.shape[0] < 10:
        return 0.0
    d = cv2.reduce(cv2.absdiff(lum[1:], lum[:-1]), 1, cv2.REDUCE_AVG).ravel()
    spike = d[1:-1] - np.maximum(d[:-2], d[2:])
    return float(spike.max() / (np.median(d) + 1e-6))


NOISE_SAMPLES = 40000  # the noise of a frame is measured on about this many pixels


def _middle(v: np.ndarray, step: float) -> float:
    """The median of values that were rounded to whole multiples of `step` (0: not rounded), as it would be without the
    rounding: found inside the step it falls on. Without this the noise of an 8 bit recording comes out in jumps of several
    per cent from frame to frame."""
    m = float(np.median(v))
    if step <= 0:
        return m
    below, same = int(np.count_nonzero(v < m - 0.25 * step)), int(np.count_nonzero(np.abs(v - m) <= 0.25 * step))
    if same == 0:
        return m
    if m < 0.25 * step:  # the values are absolute: the step at 0 is half as wide
        return 0.5 * step * (0.5 * v.size - below) / same
    return m - 0.5 * step + step * (0.5 * v.size - below) / same


def _noise_by_brightness(noise: np.ndarray, brightness: np.ndarray, good: np.ndarray) -> np.ndarray:
    """The noise power of each frame, from all frames together: a part that is always there and a part that grows with the
    brightness (the light's own noise), fitted to what was measured in the good frames. One frame's own measurement is less
    sure than the difference between frames is large."""
    ok = good & np.isfinite(noise) & (brightness > 0)
    if ok.sum() < 8:
        level = float(np.nanmedian(noise[good])) if good.any() and np.isfinite(noise[good]).any() else 0.0
        return np.full(len(noise), level ** 2)
    x, y = brightness[ok].astype(np.float64), noise[ok].astype(np.float64) ** 2
    slope, base = 0.0, float(np.median(y))
    for _ in range(2):
        rest = y - (base + slope * x)
        keep = np.abs(rest) <= 4 * 1.4826 * float(np.median(np.abs(rest))) + 1e-30
        if keep.sum() < 8 or float(np.var(x[keep])) <= 0:
            break
        xm, ym = float(np.mean(x[keep])), float(np.mean(y[keep]))
        slope = float(np.mean((x[keep] - xm) * (y[keep] - ym)) / np.var(x[keep]))
        slope = min(max(slope, 0.0), ym / max(xm, 1e-12))  # not less than none, not more than if all the noise were the light's
        base = ym - slope * xm
    return np.maximum(base + slope * np.maximum(brightness.astype(np.float64), 0.0), 0.0)


FAR = 0.2  # of the picture: a surface that moved further may have moved the other way


def _right_way(anchor: np.ndarray, small: np.ndarray, dx: float, dy: float) -> tuple[float, float]:
    """The shift between two pictures of a surface is only found up to whole widths and heights: 0.4 of the picture to the
    right looks like 0.6 to the left. The one with which the pictures are alike where they overlap."""
    h, w = small.shape
    best = -2.0, dx, dy
    for x in (dx, dx - math.copysign(w, dx)):
        for y in (dy, dy - math.copysign(h, dy)):
            i, j = int(round(x)), int(round(y))
            a = anchor[max(0, -j):h - max(0, j), max(0, -i):w - max(0, i)]
            b = small[max(0, j):h - max(0, -j), max(0, i):w - max(0, -i)]
            if a.size < 0.05 * w * h:
                continue
            like = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
            if np.isfinite(like) and like > best[0]:
                best = like, x, y
    return best[1:]


class _Measure:
    """The work for one frame."""

    def __init__(self, src: Source, surface: bool, x0: float, y0: float, cell: int, anchor: np.ndarray | None) -> None:
        self.src, self.surface, self.x0, self.y0, self.cell, self.anchor = src, surface, x0, y0, cell, anchor
        h, w = src.height, src.width
        self.f = max(1, -(-max(h, w) // SMALL))
        self.sw, self.sh = max(8, w // self.f), max(8, h // self.f)
        self.gx, self.gy = -(-w // cell), -(-h // cell)
        self.hann = cv2.createHanningWindow((self.sw, self.sh), cv2.CV_32F)
        self.step = 2 if src.bayer else 1
        self.sum = np.zeros((h, w), np.float64) if not src.colour else None
        self.count, self.unit = 0, 1.0
        self.lock = threading.Lock()
        self.near: tuple[float, float] | None = None  # of two objects of about the same size, the one nearest to here
        self.watch: impact.Watch | None = None  # looks for flashes on the planet

    def small(self, lum: np.ndarray) -> np.ndarray:
        return cv2.resize(lum[:self.sh * self.f, :self.sw * self.f], (self.sw, self.sh), interpolation=cv2.INTER_AREA)

    def __call__(self, job: tuple[int, bool]) -> tuple:
        i, add = job
        src = self.src
        f = src.frame(i)
        lum = src.luma(f)
        mono = f if f.ndim == 2 else np.ascontiguousarray(f[..., 1])
        unit = self.unit = 1.0 if mono.dtype == np.float32 else 1.0 / src.rec.full  # frame() may give the file's whole numbers
        if add and self.sum is not None:
            with self.lock:
                cv2.accumulate(mono, self.sum)
                self.count += 1
        crc = zlib.adler32(np.ascontiguousarray(mono[::3, ::3]).tobytes())
        small = self.small(lum)
        lo, hi = _levels(small, self.surface, self.f)
        span = hi - lo
        bad = (i, np.nan, 0.0, np.nan, np.nan, span, 0, 0.0, np.nan, crc, None, 0.0, lo, None, None, None, None)
        if span <= 1e-6:
            return bad
        h, w = lum.shape
        cut, share, answer, mid, other = 0, 0.0, 1.0, None, None  # (cut: one bit for each of SIDES)
        if self.surface:
            box = (0, 0, w, h)
            if self.anchor is not None:
                (dx, dy), answer = cv2.phaseCorrelate(self.anchor, small, self.hann)
                if abs(dx) > FAR * self.sw or abs(dy) > FAR * self.sh:
                    dx, dy = _right_way(self.anchor, small, dx, dy)
                cx, cy = dx * self.f, dy * self.f
            else:
                cx = cy = 0.0
        else:
            mask = small > lo + 0.25 * span
            share = _border_share(mask)
            b, mid, other = _followed(mask, self.near)
            if b is None:
                return bad
            cut = sum(1 << k for k, over in enumerate((b[0] <= 0, b[2] >= self.sw, b[1] <= 0, b[3] >= self.sh)) if over)
            m = 3 * self.f
            box = (max(0, b[0] * self.f - m), max(0, b[1] * self.f - m), min(w, b[2] * self.f + m), min(h, b[3] * self.f + m))
        x0, y0, x1, y1 = box
        part = lum[y0:y1, x0:x1]
        g1 = cv2.GaussianBlur(part, (0, 0), FINE)
        g2 = cv2.GaussianBlur(g1, (0, 0), (COARSE ** 2 - FINE ** 2) ** 0.5)
        bp = cv2.subtract(g1, g2)
        e = cv2.multiply(bp, bp)
        if not self.surface:
            wp = _ramp(g2, lo + 0.15 * span, lo + 0.35 * span)
            mo = cv2.moments(wp)
            if mo["m00"] <= 0:
                return bad
            cx, cy = x0 + mo["m10"] / mo["m00"], y0 + mo["m01"] / mo["m00"]
            wq = _ramp(g2, lo + 0.35 * span, lo + 0.5 * span)
        else:
            wq = _ramp(g2, lo + 0.15 * span, lo + 0.3 * span)
        s = float(cv2.sumElems(wq)[0])
        if s < 16:
            return bad
        brightness = float(wq.ravel() @ g2.ravel()) / s - lo
        energy = float(wq.ravel() @ e.ravel()) / s
        # the noise: what differs between neighbours of the same colour, on some of the rows
        st = self.step
        rows = max(1, int(round((y1 - y0) * (x1 - x0) / NOISE_SAMPLES)))
        ma, mb = mono[y0:y1 - st:rows, x0:x1].astype(np.float32), mono[y0 + st:y1:rows, x0:x1].astype(np.float32)
        d = ma[:, :-st] - ma[:, st:] - mb[:, :-st] + mb[:, st:]
        sel = np.abs(d[wq[:y1 - y0 - st:rows, :-st] > 0.5])
        if sel.size <= 50:  # a disk of a few px: the sky around it tells more
            sel = np.abs(d.ravel())
        sigma = 1.4826 * _middle(sel, 0.0 if mono.dtype == np.float32 else 1.0) / 2 * unit if sel.size > 50 else np.nan
        if sigma == 0.0 and sel.size:  # coarse steps (8 bit, low gain): the median falls on 0
            sigma = float(np.sqrt(np.mean(np.minimum(sel, np.quantile(sel, 0.9)) ** 2)) / 2) * unit
        # the sharpness place by place: averaged over squares of twice a cell, on a smaller picture first (quicker)
        c = self.cell
        q = max(1, c // 4)
        sh, sw = (y1 - y0) // q, (x1 - x0) // q
        if q > 1 and sh >= 4 and sw >= 4:
            es = cv2.resize(e[:sh * q, :sw * q], (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            es, q = e, 1
        k = max(1, (2 * c + 1) // q) | 1
        eb = cv2.blur(es, (k, k), borderType=cv2.BORDER_REFLECT_101)
        at_x, at_y = (c - 1) / 2 + (cx - self.x0) - x0, (c - 1) / 2 + (cy - self.y0) - y0
        to_frame = np.array([[c / q, 0, (at_x + 0.5) / q - 0.5], [0, c / q, (at_y + 0.5) / q - 0.5]], np.float32)
        local = cv2.warpAffine(eb, to_frame, (self.gx, self.gy), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # and the brightness of each cell, for what flies through the picture (crossings): of the whole frame, not of the
        # box around the planet. The box ends on another pixel when the planet moves a little, and what lies beyond it was
        # filled in from its edge: the cells at the limb then jumped in brightness, and were taken for crossings
        q = max(1, c // 4)
        sh, sw = h // q, w // q
        everything = g2 if (x1 - x0, y1 - y0) == (w, h) else lum
        if q > 1 and sh >= 4 and sw >= 4:
            gs = cv2.resize(everything[:sh * q, :sw * q], (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            gs, q = everything, 1
        at_x, at_y = (c - 1) / 2 + (cx - self.x0), (c - 1) / 2 + (cy - self.y0)
        to_frame = np.array([[c / q, 0, (at_x + 0.5) / q - 0.5], [0, c / q, (at_y + 0.5) / q - 0.5]], np.float32)
        k = max(1, c // q) | 1
        light = cv2.warpAffine(cv2.blur(gs, (k, k), borderType=cv2.BORDER_REPLICATE), to_frame, (self.gx, self.gy),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        planet = self.watch.small(lum, cx, cy, lo, brightness) if self.watch is not None and not cut else None
        return (i, energy, brightness, cx, cy, span, cut, _tear(part), sigma, crc, local, answer, lo, light, mid, other,
                planet)


HOT_SHARE = 0.05  # a pixel that is always wrong stands out from its neighbours by at least this share of their brightness


def _hot_pixels(mean: np.ndarray, bayer: bool, noise: float) -> np.ndarray:
    """Sensor pixels that stand out alone from their neighbours of the same colour in the average of all frames.

    noise: the noise left in that average. A pixel must stand out by HOT_SHARE of the brightness around it: on a bright
    surface that the telescope follows well (the Sun in H-alpha), thousands of pixels differ from their neighbours by a
    per cent, up and down alike, and other ones in the next recording: the sensor's uneven response and the surface's own
    fine detail, not faults. Those are left alone."""
    step = 2 if bayer else 1
    diff, level = np.zeros_like(mean, dtype=np.float32), np.zeros_like(mean, dtype=np.float32)
    alone = np.zeros(mean.shape, bool)
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    for dy in range(step):
        for dx in range(step):
            p = np.ascontiguousarray(mean[dy::step, dx::step], np.float32)
            level[dy::step, dx::step] = cv2.medianBlur(p, 3)
            diff[dy::step, dx::step] = p - level[dy::step, dx::step]
            # above or below every one of its neighbours: a steep, curved slope of real detail is not
            alone[dy::step, dx::step] = (p > cv2.dilate(p, ring)) | (p < cv2.erode(p, ring))
    a = np.abs(diff)
    scale = 1.4826 * float(np.median(a)) + 1e-7
    around = np.zeros_like(a)
    for dy in range(step):
        for dx in range(step):
            p = np.ascontiguousarray(a[dy::step, dx::step])
            around[dy::step, dx::step] = (cv2.blur(p, (5, 5)) * 25 - p) / 24
    hot = alone & (a > 8 * scale) & (a > 6 * around) & (a > np.maximum(max(0.004, 10 * noise), HOT_SHARE * level))
    ys, xs = np.nonzero(hot)
    if len(ys) > 0.002 * mean.size:  # so many cannot be pixel faults: leave the picture alone
        return np.zeros((0, 2), np.int32)
    return np.stack([ys, xs], 1).astype(np.int32)


CROSS_BLOCK = 16  # frames: a cell's usual brightness is its median over stretches of this length
CROSS_SIGMA = 8.0  # a cell is crossed when its brightness is this many times its usual flicker off ...
CROSS_LEAST = 0.03  # ... and at least this share of its brightness
CROSS_MOST = 0.3  # more of the object's cells than this share at once: that is no crossing but the whole frame (clouds, a jump)
CROSS_LONGEST = 6  # frames: what stays longer in a cell is no crossing (a shadow, the terminator moving on)


def crossings(light: np.ndarray, brightness: np.ndarray, good: np.ndarray, moved: np.ndarray | None = None
              ) -> np.ndarray:
    """Where something flew through the picture (a satellite, a bird, an aeroplane: common at the Moon and the Sun): (n, gy,
    gx) bool, True for the cells of a frame that it touched.

    light: (n, gy, gx) the brightness of each cell in each frame, on the reference picture's coordinates. Each cell is
    compared with itself only: its brightness, the frame's overall brightness divided out, against its own median over the
    frames around (which follows what changes slowly: a moon's shadow, the terminator, drifting cloud), in units of its own
    usual flicker (the median of what it is off, so that the seeing at the limb does not count). No pixel is compared with
    the reference picture.

    moved: (n, 2) how far the picture had moved in each frame, when the cells stay where they are on the sensor (a surface).
    What a cell's brightness owes to that (strong detail sliding in and out of it) is fitted and taken off first."""
    n, gy, gx = light.shape
    out = np.zeros((n, gy, gx), bool)
    idx = np.nonzero(good & (brightness > 0))[0]
    m, size = len(idx), CROSS_BLOCK
    if m < 3 * size:
        return out
    r = light[idx].astype(np.float32) / np.maximum(brightness[idx], 1e-6).astype(np.float32)[:, None, None]
    level = np.median(r, axis=0)
    on = level > 0.05 * float(level.max() or 1.0)
    if on.sum() >= 8:  # the frame's light once more, from its cells: what crosses a few of them does not change their median
        r /= np.maximum(np.median(r[:, on] / level[on], axis=1), 1e-6)[:, None, None]
        level = np.median(r, axis=0)
    count = m // size
    blocks = np.median(r[:count * size].reshape(count, size, gy, gx), axis=1)
    at = (np.arange(m) - (size - 1) / 2) / size  # between the middles of the stretches, and on beyond the first and last
    lower = np.clip(np.floor(at).astype(np.int64), 0, count - 2)
    part = (at - lower).astype(np.float32)[:, None, None]
    off = r - (blocks[lower] * (1 - part) + blocks[lower + 1] * part)
    if moved is not None and m >= 40:
        d = np.asarray(moved, np.float64)[idx]
        mid = np.median(d[:count * size].reshape(count, size, 2), axis=1)
        d = d - (mid[lower] * (1 - part[:, 0]) + mid[lower + 1] * part[:, 0])
        d /= max(float(np.abs(d).max()), 1e-6)
        terms = np.stack([d[:, 0], d[:, 1], d[:, 0] ** 2, d[:, 1] ** 2, d[:, 0] * d[:, 1]], 1)
        terms -= np.median(terms, axis=0)
        fit = np.linalg.lstsq(terms, off.reshape(m, -1).astype(np.float64), rcond=None)[0]
        off = off - (terms @ fit).reshape(off.shape).astype(np.float32)
    off = np.abs(off)
    flicker = 1.4826 * np.median(off, axis=0)
    hit = (off > np.maximum(CROSS_SIGMA * flicker, CROSS_LEAST * level)[None]) & on[None]
    if not hit.any():
        return out
    hit[hit.reshape(m, -1).sum(1) > CROSS_MOST * max(int(on.sum()), 1)] = False
    # what stays in a cell for longer than a crossing takes
    for y, x in zip(*np.nonzero(hit.sum(0) > CROSS_LONGEST)):
        v = hit[:, y, x]
        edge = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
        for first, after in zip(np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0]):
            if after - first > CROSS_LONGEST:
                v[first:after] = False
    kernel = np.ones((3, 3), np.uint8)
    for j in np.nonzero(hit.reshape(m, -1).any(1))[0]:  # and the cells around: it reaches over their edges
        out[idx[j]] = cv2.dilate(hit[j].astype(np.uint8), kernel) > 0
    return out


SUGGEST_MORE = 1.0  # times what the reckoning says; 2 was tried on the test bench, see suggest_percent


def suggest_percent(quality: np.ndarray, good: np.ndarray, noise: float = 0.0) -> float:
    """How many of the frames to use, before anything is stacked: where more frames would add more blur than they take away
    noise, in the fine detail.

    A frame's fine detail has the height sqrt(quality). The N best frames together show the average of their heights; what
    that lacks against the best frames is lost, and counts like noise. noise: the noise power of one frame in the same
    measure as `quality`; N frames have 1/N of it.

    That reckons with whole frames. On ten simulated recordings the share with the best stack was 2.2 times this reckoning
    in the middle, but between 0.1 times (much noise, poor seeing) and 8 times (the Sun's surface). Saying twice as much was
    tried: three recordings lost 0.9 to 1.0 points and the finished pictures 0.4 on average, so it stays as reckoned."""
    q = np.sort(np.clip(quality[good], 0, None))[::-1]
    if len(q) < 8:
        return 100.0
    a = np.sqrt(q)
    count = np.arange(1, len(a) + 1)
    height = np.cumsum(a) / count
    top = height[max(0, int(0.03 * len(a)) - 1)]
    score = height ** 2 / (height ** 2 + noise / count + (top - height) ** 2 + 1e-12)
    k = max(int(round(SUGGEST_MORE * (int(np.argmax(score)) + 1))), min(len(q), 30))
    return float(np.clip(round(100.0 * k / len(q)), 2, 100))


def _outline(ref: np.ndarray, background: float) -> Outline | None:
    small_f = max(1, max(ref.shape) // 400)
    s = cv2.resize(ref, (ref.shape[1] // small_f, ref.shape[0] // small_f), interpolation=cv2.INTER_AREA)
    hi = bright_level(s, background, size=small_f)
    mask = s > background + 0.2 * (hi - background)
    b = _biggest(mask)
    if b is None:
        return None
    m = np.zeros(mask.shape, np.uint8)
    m[b[1]:b[3], b[0]:b[2]] = mask[b[1]:b[3], b[0]:b[2]]
    mo = cv2.moments(m, binaryImage=True)
    if mo["m00"] < 9:
        return None
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    cov = np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]]) / mo["m00"]
    val, vec = np.linalg.eigh(cov)
    major, minor = 2 * np.sqrt(max(val[1], 1e-9)), 2 * np.sqrt(max(val[0], 1e-9))
    px, py = vec[:, 0]  # the short axis: where a flattened planet's pole points (or the opposite way)
    pole = float(np.degrees(np.arctan2(px, -py)) % 180.0)
    return Outline((cx + 0.5) * small_f - 0.5, (cy + 0.5) * small_f - 0.5, float(major * small_f), float(minor / major), pole)


SIDES = ("left", "right", "top", "bottom")
ENOUGH = 30  # whole frames of a planet: from so many on, only they are stacked
MANY = 4  # with fewer, those in which it is cut off are taken too, when there are this many times more of them


def _mostly_cut(why: list[str], cut: np.ndarray) -> str:
    """A planet that reaches over the edge nearly all the time: what the user should know. "": enough whole frames, or it is
    something else that is wrong. Such a recording is stacked like the Moon close up, which needs no whole disk."""
    n, whole, partly = len(why), why.count(""), why.count("planet cut off")
    if partly < 2 or whole >= ENOUGH or partly < MANY * whole:
        return ""
    over = [s for k, s in enumerate(SIDES) if ((cut >> k) & 1).sum() > 0.1 * partly]
    often = "every frame" if partly == n else "nearly every frame" if partly >= 0.95 * n else f"{partly:,} of {n:,} frames"
    few = f", and the {whole} whole one{'s are' if whole > 1 else ' is'} too few" if whole else ""
    return (f"The planet is cut off at the {' and '.join(over)} edge{'s' if len(over) > 1 else ''} of the picture in {often}{few}: the picture shows only the part "
            "that was recorded, without a clean edge, and cannot be derotated")


def _told_flip(rec: Recording) -> int | None:
    """The first frame after the meridian flip that the capture program wrote down."""
    after = rec.meta.get_value("turned_over_s")
    if after is None or rec.times is None:
        return None
    return int(np.searchsorted(rec.times, rec.times[0] + after))


def _flip_note(rec: Recording, over: turned.Turned) -> str:
    from planetary_imager.bodies.info import fmt_duration
    whole = getattr(rec, "whole", rec)  # (this can be a piece of it)
    when = f" {fmt_duration(float(rec.times[over.frame] - whole.times[0]))} into the recording" if rec.times is not None else ""
    n = int(over.bad.sum())
    return (f"The telescope turned over to the other side of the pier (meridian flip){when}: the {n} "
            f"frame{'s' if n > 1 else ''} {'after' if over.kept == 'before' else 'before'} that {'are' if n > 1 else 'is'} "
            "upside down against the others, and left out")


def _place_of_most(x: np.ndarray, y: np.ndarray, seen: np.ndarray, w: int, h: int) -> np.ndarray:
    """Which frames of a surface show the same place, or one not far from it. After a jump of the mount there are two places:
    the one that more frames show."""
    def near(cx: float, cy: float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return (np.abs(x - cx) <= 0.4 * w) & (np.abs(y - cy) <= 0.4 * h)
    if not seen.any():
        return seen
    middle = near(float(np.nanmedian(x)), float(np.nanmedian(y)))
    some = np.nonzero(seen)[0]
    others = [near(x[i], y[i]) for i in some[:: max(1, len(some) // 50)]]
    best = max(others, key=lambda m: int((m & seen).sum()))
    return best if (best & seen).sum() > 1.2 * (middle & seen).sum() else middle


def _exposure_of_most(brightness: np.ndarray, white: np.ndarray, some: np.ndarray) -> np.ndarray | None:
    """The frames of one exposure, when it was changed during the recording (some programs allow that): the one that more frames
    have, and not one that is white. None: the brightness did not jump to less than half, or it is not steady before and after
    the jump. Then it was the air. white: frames in which the brightest part is at the end of the scale. some: frames to look at."""
    at, k = np.nonzero(some)[0], 10
    if len(at) < 4 * k:
        return None
    b = np.log(brightness[at].astype(np.float64))
    mid = np.median(np.lib.stride_tricks.sliding_window_view(b, k), axis=1)
    step, jumps = np.abs(mid[k:] - mid[:-k]), []  # (step[i]: the k frames from i + k on against the k before them)
    while step.max() > np.log(1.25) and len(jumps) < 20:
        i = int(step.argmax())
        jumps.append(i + 1 + int(np.abs(np.diff(b[i:i + 2 * k])).argmax()))
        step[max(0, i - k):i + k] = 0
    levels = []
    for p in np.split(np.arange(len(b)), sorted(jumps)):
        p = p[1:-1]  # (one frame can have some of both)
        if len(p) < k:
            continue
        level, third = float(np.median(b[p])), len(p) // 3
        if np.quantile(np.abs(b[p] - level), 0.9) > 0.1 or abs(np.median(b[p[:third]]) - np.median(b[p[-third:]])) > 0.05:
            return None
        levels.append((level, white[at[p]].mean() < 0.5))
    if len(levels) < 2 or max(levels)[0] - min(levels)[0] < np.log(2) or not any(fit for _, fit in levels):
        return None
    of = [np.abs(np.log(np.maximum(brightness, 1e-9)) - v) < np.log(2) for v, fit in levels if fit]
    return max(of, key=lambda m: int((m & some).sum()))


def _exposure_note(brightness: np.ndarray, mine: np.ndarray, other: np.ndarray) -> str:
    n = int(other.sum())
    darker = np.median(brightness[other]) < np.median(brightness[mine])
    return (f"The brightness jumped during the recording, as when the exposure or the gain is changed: the {n:,} "
            f"frame{'s that are' if n > 1 else ' that is'} much {'darker' if darker else 'brighter'} than the others "
            f"{'were' if n > 1 else 'was'} left out")


def _few_note(why: list[str]) -> str:
    """Told when fewer than half of the frames could be used, and why. "": more."""
    n, good = len(why), why.count("")
    if not good or 2 * good >= n:
        return ""
    left = sorted(((why.count(t), t) for t in set(why) if t), reverse=True)
    return f"Only {good:,} of {n:,} frames could be used. Left out: " + ", ".join(f"{k:,} {'of ' * t.startswith('another')}{t}" for k, t in left)


def analyse(rec: Recording, settings: StackSettings | None = None, job: Job | None = None, calibration=None,
            anchor_frame: int = -1) -> Analysis:
    """Look at every frame once. Quick: a few milliseconds a frame. anchor_frame: of a surface, the frame that the others are
    compared with to find how far they moved; -1: a sharp one."""
    settings, job = settings or StackSettings(), job or Job()
    n, h, w = rec.n, rec.height, rec.width
    if n < 1:
        raise ValueError(f"{rec.path.name} has no frames")
    src = Source(rec, calibration)

    # a few frames first: planet or surface, and where about it is
    probe = _Measure(src, False, 0.0, 0.0, 16, None)
    some = np.unique(np.linspace(0, n - 1, min(n, 32)).astype(int))
    first = list(each_frame([(int(i), False) for i in some], probe, job.part(0, 0.03), "Looking at the recording"))
    spans = np.array([r[5] for r in first])
    typical = float(np.median(spans[spans >= 0.2 * spans.max()]))  # (without the empty ones: they may be most of them)
    shares, sizes = [], []
    for i in some[spans > 0.3 * typical][:16]:
        s = probe.small(src.luma(src.frame(int(i))))
        lo, hi = _levels(s, False, probe.f)
        mask = s > lo + 0.25 * (hi - lo)
        shares.append(_border_share(mask))
        if (b := _biggest(mask)) is not None:
            sizes.append(max(b[2] - b[0], b[3] - b[1]) * probe.f)
    share = float(np.median(shares)) if shares else 0.0
    known = str(rec.meta.get_value("object", "") or "").lower()
    surface = settings.surface if settings.surface is not None else share > (0.1 if known in SURFACE_OBJECTS else 0.2)

    cell = max(8, -(-max(h, w) // GRID))
    anchor, near, given = None, None, anchor_frame >= 0
    if surface:
        x0 = y0 = 0.0
        ok = [r for r in first if np.isfinite(r[1]) and r[5] > 0.5 * typical]
        if ok and not given:
            anchor_frame = max(ok, key=lambda r: r[1] / max(r[2], 1e-9) ** 2)[0]
        if anchor_frame >= 0:
            anchor = probe.small(src.luma(src.frame(anchor_frame)))
    else:
        ok = [r for r in first if np.isfinite(r[3]) and not r[6]] or [r for r in first if np.isfinite(r[3])]
        x0 = float(round(np.median([r[3] for r in ok]))) if ok else (w - 1) / 2
        y0 = float(round(np.median([r[4] for r in ok]))) if ok else (h - 1) / 2
        two = [r for r in ok if r[15] is not None]
        if two:
            # Two objects of about the same size: now one is the larger, now the other. The one that is the larger in most
            # of these first frames is followed through all frames, and the picture is laid around it.
            side = 0.25 * float(np.median([np.hypot(*r[15]) for r in two]))
            mids = np.array([r[14] for r in ok])
            apart = np.hypot(mids[:, None, 0] - mids[None, :, 0], mids[:, None, 1] - mids[None, :, 1])
            most = int(np.argmax((apart < side).sum(1)))
            same = [r for r, d in zip(ok, apart[most]) if d < side]
            near = (float(np.median([r[14][0] for r in same])), float(np.median([r[14][1] for r in same])))
            x0, y0 = float(round(np.median([r[3] for r in same]))), float(round(np.median([r[4] for r in same])))

    measure = _Measure(src, surface, x0, y0, cell, anchor)
    measure.near = near
    if impact.LOOK and not surface and sizes:
        measure.watch = impact.Watch(x0, y0, float(np.median(sizes)), rec.times, n, rec.meta.get_value("fps"))
    every = max(1, n // 2000)
    energy, brightness = np.full(n, np.nan, np.float32), np.zeros(n, np.float32)
    x, y = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    span, cut, tear = np.zeros(n, np.float32), np.zeros(n, np.uint8), np.zeros(n, np.float32)
    noise, crc = np.full(n, np.nan, np.float32), np.zeros(n, np.int64)
    answer, low = np.zeros(n, np.float32), np.zeros(n, np.float32)
    local = np.zeros((n, measure.gy, measure.gx), np.float32)
    light = np.zeros((n, measure.gy, measure.gx), np.float16)
    others: list[tuple[float, float]] = []
    for r in each_frame([(i, i % every == 0) for i in range(n)], measure, job.part(0.03, 0.92), "Measuring the frames"):
        i = r[0]
        energy[i], brightness[i], x[i], y[i], span[i], cut[i], tear[i], noise[i], crc[i] = r[1:10]
        answer[i], low[i] = r[11], r[12]
        if r[10] is not None:
            local[i], light[i] = r[10], r[13]
        if r[15] is not None:
            others.append(r[15])
        if r[16] is not None:
            measure.watch.add(i, r[16], r[2])

    # which frames cannot be used
    why = [""] * n
    seen = np.isfinite(energy) & np.isfinite(x) & (brightness > 0)
    typical_span = float(np.median(span[seen])) if seen.any() else 0.0
    # (another place on the Moon is brighter or darker: only frames of the same place are compared)
    here = _place_of_most(x, y, seen & (span >= 0.2 * typical_span), w, h) if surface else np.ones(n, bool)
    shown = seen & here & (cut == 0)
    shown &= span >= 0.1 * (float(np.quantile(span[shown], 0.9)) if shown.any() else 0.0)
    mine = _exposure_of_most(brightness, low + span >= WHITE, shown)
    if mine is not None:
        typical_span = float(np.median(span[shown & mine]))
    b = brightness[seen & here & (mine if mine is not None else True)]
    bright = float(np.median(b[b >= np.median(b)])) if b.size else 0.0
    tear_mid = float(np.median(tear[seen])) if seen.any() else 0.0
    tear_mad = float(np.median(np.abs(tear[seen] - tear_mid))) if seen.any() else 0.0
    tear_limit = max(tear_mid + 12 * 1.4826 * tear_mad, 2.5 * tear_mid, 0.5)
    for i in range(n):
        if mine is not None and shown[i] and not mine[i]:
            why[i] = "another exposure"
        elif not seen[i] or span[i] < 0.2 * typical_span:
            why[i] = "empty"
        elif i > 0 and crc[i] == crc[i - 1]:
            why[i] = "double"
        elif cut[i]:
            why[i] = "planet cut off"
        elif not here[i]:
            why[i] = "another place"
        elif brightness[i] < 0.5 * bright:
            why[i] = "clouds"
        elif tear[i] > tear_limit:
            why[i] = "torn"
    if settings.surface is None and not surface and (told := _mostly_cut(why, cut)):
        found = analyse(rec, replace(settings, surface=True), job.part(0.92, 1.0), calibration)
        found.info["cut_off"] = told
        return found
    good = np.array([t == "" for t in why])
    if surface and not given and good.any() and anchor_frame >= 0 and not here[anchor_frame]:
        # they were compared with a frame that shows the other place: how far they moved is not well known
        best = int(np.argmax(np.where(good, energy / np.maximum(brightness, 1e-6) ** 2, -1.0)))
        return analyse(rec, settings, job.part(0.92, 1.0), calibration, best)
    over = None
    if not surface and sizes:
        over = turned.find(src, x, y, good, energy / np.maximum(brightness, 1e-6) ** 2, 0.5 * float(np.median(sizes)),
                           _told_flip(rec))
    if over is not None:
        for i in np.nonzero(over.bad)[0]:
            why[i] = "upside down"
        good &= ~over.bad
    if surface and good.any():
        x0, y0 = float(round(np.median(x[good]))), float(round(np.median(y[good])))
        measure.x0, measure.y0 = x0, y0  # the cells were measured around (0, 0): moved below

    noise_level = float(np.nanmedian(noise[good])) if np.isfinite(noise[good]).any() else 0.0
    gain = _band_noise(bool(src.bayer))
    b2 = np.maximum(brightness.astype(np.float64), 1e-6) ** 2
    sig2 = _noise_by_brightness(noise, brightness, good)
    q = (energy - gain * sig2) / b2
    q[~np.isfinite(q)] = 0.0
    top = float(np.quantile(q[good], 0.99)) if good.any() else 1.0
    quality = np.clip(q / max(top, 1e-12), 0, None).astype(np.float32)
    band_noise = float(np.median((gain * sig2 / b2)[good])) / max(top, 1e-12) if good.any() else 0.0
    quality[~seen] = 0.0
    local /= b2[:, None, None].astype(np.float32)
    local /= max(float(np.quantile(local[good], 0.999)) if good.any() else 1.0, 1e-20)
    if surface and (x0 or y0):
        sx, sy = int(round(x0 / cell)), int(round(y0 / cell))
        local = np.roll(local, (sy, sx), (1, 2))  # coarse on purpose: cells are large and only rank the frames
        light = np.roll(light, (sy, sx), (1, 2))
    crossed = crossings(light, brightness, good, np.stack([x, y], 1) if surface else None)
    del light
    local16 = np.clip(local, 0, 60000).astype(np.float16)

    job.step(0.93, "Making the reference")
    hot = np.zeros((0, 2), np.int32)
    if measure.sum is not None and measure.count >= 30:
        hot = _hot_pixels((measure.sum * (measure.unit / measure.count)).astype(np.float32), bool(src.bayer),
                          noise_level / measure.count ** 0.5)
        src.set_hot(hot)

    impacts = impact.find(src, measure.watch, x, y, good, brightness, low) if measure.watch is not None else None

    order = np.argsort(-quality * good)
    use = order[: int(np.clip(round(0.05 * good.sum()), 8, 48))]
    use = use[good[use]]
    ref, cover = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ones = np.ones((h, w), np.float32)
    for i in use:
        m = np.array([[1, 0, x[i] - x0], [0, 1, y[i] - y0]], np.float32)
        ref += cv2.warpAffine(src.luma(src.frame(int(i))), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        cover += cv2.warpAffine(ones, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ref /= np.maximum(cover, 1e-3)
    background = float(np.median(low[good])) if good.any() else 0.0

    outline = None if surface else _outline(ref, background)
    patch = int(settings.patch) if settings.patch else align.auto_patch(surface, outline, h, w)
    high = bright_level(ref, background, bool(surface))
    patches = align.place_patches(ref, patch, noise_level, max(len(use), 1), bool(src.bayer),
                                  background + 0.15 * (high - background), surface=bool(surface)
                                  ) if len(use) else np.zeros((0, 3), np.float32)
    info = {"border_share": round(share, 3), "anchor_frame": int(anchor_frame), "hot_pixels": int(len(hot)),
            "reference_frames": int(len(use)), "left_out": {t: why.count(t) for t in sorted(set(why)) if t},
            "tear_limit": round(tear_limit, 3), "noise_to_detail": round(band_noise, 4),
            "crossed_frames": int(crossed.reshape(n, -1).any(1).sum())}
    if over is not None:
        info["turned_over"] = {"frame": over.frame, "kept": over.kept,
                               "time": None if rec.times is None else float(rec.times[over.frame])}
        info["notes"] = [_flip_note(rec, over)]
    if mine is not None and (other := shown & ~mine).any():
        info["notes"] = [*info.get("notes", []), _exposure_note(brightness, shown & mine, other)]
    if few := _few_note(why):
        info["notes"] = [*info.get("notes", []), few]
    if impacts is not None:  # (no entry: not looked for)
        info["impacts"] = impacts if rec.times is not None else [{**e, "time": None} for e in impacts]
    if len(others) > 0.1 * n:
        dx, dy = float(np.median([o[0] for o in others])), float(np.median([o[1] for o in others]))
        which = ("left" if dx > 0 else "right") if abs(dx) >= abs(dy) else ("upper" if dy > 0 else "lower")
        info["two_objects"] = which
        info["notes"] = [*info.get("notes", []), f"Two objects of about the same size: the {which} one was followed"]
    job.step(1.0)
    return Analysis(n=n, width=w, height=h, quality=quality, brightness=brightness, x=x, y=y, good=good, why=why,
                    surface=bool(surface), x0=x0, y0=y0, outline=outline, patch=patch, patches=patches,
                    suggested_percent=suggest_percent(quality, good, band_noise), reference=ref, noise=noise,
                    noise_level=noise_level, background=background, cell=cell, local=local16, hot=hot,
                    info=info, crossed=crossed if crossed.any() else None)


def _band_noise(bayer: bool) -> float:
    """How much of the raw pixel noise's power is left in the sharpness band."""
    rng = np.random.default_rng(1)
    f = rng.standard_normal((256, 256)).astype(np.float32)
    if bayer:
        k = np.array([0.25, 0.5, 0.25], np.float32)
        f = cv2.sepFilter2D(f, cv2.CV_32F, k, k)
    g1 = cv2.GaussianBlur(f, (0, 0), FINE)
    g2 = cv2.GaussianBlur(g1, (0, 0), (COARSE ** 2 - FINE ** 2) ** 0.5)
    return float(np.mean((g1 - g2)[32:-32, 32:-32] ** 2))

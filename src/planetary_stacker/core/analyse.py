"""A first quick pass over a recording: where the planet is in every frame, how sharp each frame is, which frames are
unusable, which sensor pixels are always wrong, and a first reference picture with the alignment patches on it."""
from __future__ import annotations

import json
import threading
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..io.recording import Recording
from ..jobs import Job
from ..model import Outline, StackSettings
from . import align
from .frames import Source, each_frame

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
    why: list[str]  # "" for a good frame, else "planet cut off", "torn", "empty", "double", "clouds", "out of the picture"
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
        with open(part, "wb") as f:
            np.savez_compressed(f, head=np.array(json.dumps(head)), **{k: getattr(self, k) for k in self.ARRAYS})
        part.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Analysis:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            arrays = {k: z[k] for k in cls.ARRAYS}
        o = head.pop("outline")
        return cls(**head, **arrays, outline=Outline(**o) if o else None)

    def offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """How far each frame is moved against the reference picture."""
        return self.x - self.x0, self.y - self.y0


def _levels(small: np.ndarray, surface: bool) -> tuple[float, float]:
    v = small.ravel()
    k_lo, k_hi = int((0.01 if surface else 0.2) * (v.size - 1)), int(0.995 * (v.size - 1))
    p = np.partition(v, (k_lo, k_hi))
    return float(p[k_lo]), float(p[k_hi])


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


def _ramp(g: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((g - np.float32(lo)) * np.float32(1.0 / max(hi - lo, 1e-9)), 0, 1)


def _tear(lum: np.ndarray) -> float:
    """How much one row stands out as a break across the picture (a frame put together from two)."""
    d = cv2.reduce(cv2.absdiff(lum[1:, ::2], lum[:-1, ::2]), 1, cv2.REDUCE_AVG).ravel()
    if d.size < 8:
        return 0.0
    spike = d[1:-1] - np.maximum(d[:-2], d[2:])
    return float(spike.max() / (np.median(d) + 1e-6))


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
        self.count = 0
        self.lock = threading.Lock()

    def small(self, lum: np.ndarray) -> np.ndarray:
        return cv2.resize(lum, (self.sw, self.sh), interpolation=cv2.INTER_AREA)

    def __call__(self, job: tuple[int, bool]) -> tuple:
        i, add = job
        src, f = self.src, self.src.raw(job[0])
        lum = src.luma(f)
        mono = f if f.ndim == 2 else np.ascontiguousarray(f[..., 1])
        if add and self.sum is not None:
            with self.lock:
                self.sum += mono
                self.count += 1
        crc = zlib.adler32(np.ascontiguousarray(mono[::3, ::3]).tobytes())
        small = self.small(lum)
        lo, hi = _levels(small, self.surface)
        span = hi - lo
        bad = (i, np.nan, 0.0, np.nan, np.nan, span, False, 0.0, np.nan, crc, None, 0.0, lo)
        if span <= 1e-6:
            return bad
        h, w = lum.shape
        cut, share, answer = False, 0.0, 1.0
        if self.surface:
            box = (0, 0, w, h)
            if self.anchor is not None:
                (dx, dy), answer = cv2.phaseCorrelate(self.anchor, small, self.hann)
                cx, cy = dx * self.f, dy * self.f
            else:
                cx = cy = 0.0
        else:
            mask = small > lo + 0.25 * span
            share = _border_share(mask)
            b = _biggest(mask)
            if b is None:
                return bad
            cut = b[0] <= 0 or b[1] <= 0 or b[2] >= self.sw or b[3] >= self.sh
            m = 3 * self.f
            box = (max(0, b[0] * self.f - m), max(0, b[1] * self.f - m), min(w, b[2] * self.f + m), min(h, b[3] * self.f + m))
        x0, y0, x1, y1 = box
        part = lum[y0:y1, x0:x1]
        g1 = cv2.GaussianBlur(part, (0, 0), FINE)
        g2 = cv2.GaussianBlur(g1, (0, 0), (COARSE ** 2 - FINE ** 2) ** 0.5)
        bp = g1 - g2
        e = bp * bp
        if not self.surface:
            wp = _ramp(g2, lo + 0.15 * span, lo + 0.35 * span)
            s = float(wp.sum())
            if s <= 0:
                return bad
            cx = x0 + float(wp.sum(0) @ np.arange(wp.shape[1], dtype=np.float32)) / s
            cy = y0 + float(wp.sum(1) @ np.arange(wp.shape[0], dtype=np.float32)) / s
            wq = _ramp(g2, lo + 0.35 * span, lo + 0.5 * span)
        else:
            wq = _ramp(g2, lo + 0.15 * span, lo + 0.3 * span)
        s = float(wq.sum())
        if s < 16:
            return bad
        brightness = float((wq * (g2 - lo)).sum()) / s
        energy = float((wq * e).sum()) / s
        st = self.step
        mp = mono[y0:y1, x0:x1]
        d = mp[:-st, :-st] - mp[:-st, st:] - mp[st:, :-st] + mp[st:, st:]
        sel = np.abs(d[wq[:-st, :-st] > 0.5])
        if sel.size > 200000:
            sel = sel[:: sel.size // 100000]
        sigma = float(1.4826 * np.median(sel) / 2) if sel.size > 50 else np.nan
        if sigma == 0.0 and sel.size:  # coarse steps (8 bit, low gain): the median falls on 0
            sigma = float(np.sqrt(np.mean(np.minimum(sel, np.quantile(sel, 0.9)) ** 2)) / 2)
        k = 2 * self.cell + 1
        eb = cv2.blur(e, (k, k), borderType=cv2.BORDER_REFLECT_101)
        c = self.cell
        to_frame = np.array([[c, 0, (c - 1) / 2 + (cx - self.x0) - x0], [0, c, (c - 1) / 2 + (cy - self.y0) - y0]], np.float32)
        local = cv2.warpAffine(eb, to_frame, (self.gx, self.gy), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return i, energy, brightness, cx, cy, span, cut, _tear(part), sigma, crc, local, answer, lo


def _hot_pixels(mean: np.ndarray, bayer: bool, noise: float) -> np.ndarray:
    """Sensor pixels that stand out alone from their neighbours of the same colour in the average of all frames.

    noise: the noise left in that average."""
    step = 2 if bayer else 1
    diff = np.zeros_like(mean, dtype=np.float32)
    for dy in range(step):
        for dx in range(step):
            p = np.ascontiguousarray(mean[dy::step, dx::step], np.float32)
            diff[dy::step, dx::step] = p - cv2.medianBlur(p, 3)
    a = np.abs(diff)
    scale = 1.4826 * float(np.median(a)) + 1e-7
    around = np.zeros_like(a)
    for dy in range(step):
        for dx in range(step):
            p = np.ascontiguousarray(a[dy::step, dx::step])
            around[dy::step, dx::step] = (cv2.blur(p, (5, 5)) * 25 - p) / 24
    hot = (a > 8 * scale) & (a > 6 * around) & (a > max(0.004, 10 * noise))
    ys, xs = np.nonzero(hot)
    if len(ys) > 0.002 * mean.size:  # so many cannot be pixel faults: leave the picture alone
        return np.zeros((0, 2), np.int32)
    return np.stack([ys, xs], 1).astype(np.int32)


def suggest_percent(quality: np.ndarray, good: np.ndarray, noise: float = 0.0) -> float:
    """How many of the frames to use, before anything is stacked: where more frames would add more blur than they take away
    noise, in the fine detail.

    A frame's fine detail has the height sqrt(quality). The N best frames together show the average of their heights; what
    that lacks against the best frames is lost, and counts like noise. noise: the noise power of one frame in the same
    measure as `quality`; N frames have 1/N of it."""
    q = np.sort(np.clip(quality[good], 0, None))[::-1]
    if len(q) < 8:
        return 100.0
    a = np.sqrt(q)
    count = np.arange(1, len(a) + 1)
    height = np.cumsum(a) / count
    top = height[max(0, int(0.03 * len(a)) - 1)]
    score = height ** 2 / (height ** 2 + noise / count + (top - height) ** 2 + 1e-12)
    k = max(int(np.argmax(score)) + 1, min(len(q), 30))
    return float(np.clip(round(100.0 * k / len(q)), 2, 100))


def _outline(ref: np.ndarray, background: float) -> Outline | None:
    small_f = max(1, max(ref.shape) // 400)
    s = cv2.resize(ref, (ref.shape[1] // small_f, ref.shape[0] // small_f), interpolation=cv2.INTER_AREA)
    hi = float(np.quantile(s, 0.995))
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


def analyse(rec: Recording, settings: StackSettings | None = None, job: Job | None = None, calibration=None) -> Analysis:
    """Look at every frame once. Quick: a few milliseconds a frame."""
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
    typical = float(np.median(spans))
    shares = []
    for i in some[spans > 0.3 * typical][:16]:
        s = probe.small(src.luma(src.raw(int(i))))
        lo, hi = _levels(s, False)
        shares.append(_border_share(s > lo + 0.25 * (hi - lo)))
    share = float(np.median(shares)) if shares else 0.0
    known = str(rec.meta.get_value("object", "") or "").lower()
    surface = settings.surface if settings.surface is not None else share > (0.1 if known in SURFACE_OBJECTS else 0.2)

    cell = max(8, -(-max(h, w) // GRID))
    anchor, anchor_frame = None, -1
    if surface:
        x0 = y0 = 0.0
        ok = [r for r in first if np.isfinite(r[1]) and r[5] > 0.5 * typical]
        if ok:
            anchor_frame = max(ok, key=lambda r: r[1] / max(r[2], 1e-9) ** 2)[0]
            anchor = probe.small(src.luma(src.raw(anchor_frame)))
    else:
        ok = [r for r in first if np.isfinite(r[3]) and not r[6]] or [r for r in first if np.isfinite(r[3])]
        x0 = float(round(np.median([r[3] for r in ok]))) if ok else (w - 1) / 2
        y0 = float(round(np.median([r[4] for r in ok]))) if ok else (h - 1) / 2

    measure = _Measure(src, surface, x0, y0, cell, anchor)
    every = max(1, n // 2000)
    energy, brightness = np.full(n, np.nan, np.float32), np.zeros(n, np.float32)
    x, y = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    span, cut, tear = np.zeros(n, np.float32), np.zeros(n, bool), np.zeros(n, np.float32)
    noise, crc, answer, low = np.full(n, np.nan, np.float32), np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32)
    local = np.zeros((n, measure.gy, measure.gx), np.float32)
    for r in each_frame([(i, i % every == 0) for i in range(n)], measure, job.part(0.03, 0.92), "Measuring the frames"):
        i = r[0]
        energy[i], brightness[i], x[i], y[i], span[i], cut[i], tear[i], noise[i], crc[i] = r[1:10]
        answer[i], low[i] = r[11], r[12]
        if r[10] is not None:
            local[i] = r[10]

    # which frames cannot be used
    why = [""] * n
    seen = np.isfinite(energy) & np.isfinite(x) & (brightness > 0)
    typical_span = float(np.median(span[seen])) if seen.any() else 0.0
    bright = float(np.median(brightness[seen][brightness[seen] >= np.median(brightness[seen])])) if seen.any() else 0.0
    tear_mid = float(np.median(tear[seen])) if seen.any() else 0.0
    tear_mad = float(np.median(np.abs(tear[seen] - tear_mid))) if seen.any() else 0.0
    tear_limit = max(tear_mid + 12 * 1.4826 * tear_mad, 2.5 * tear_mid, 0.5)
    for i in range(n):
        if not seen[i] or span[i] < 0.2 * typical_span:
            why[i] = "empty"
        elif i > 0 and crc[i] == crc[i - 1]:
            why[i] = "double"
        elif cut[i]:
            why[i] = "planet cut off"
        elif surface and (abs(x[i] - np.nanmedian(x)) > 0.4 * w or abs(y[i] - np.nanmedian(y)) > 0.4 * h):
            why[i] = "out of the picture"
        elif brightness[i] < 0.5 * bright:
            why[i] = "clouds"
        elif tear[i] > tear_limit:
            why[i] = "torn"
    good = np.array([t == "" for t in why])
    if surface and good.any():
        x0, y0 = float(round(np.median(x[good]))), float(round(np.median(y[good])))
        measure.x0, measure.y0 = x0, y0  # the cells were measured around (0, 0): moved below

    noise_level = float(np.nanmedian(noise[good])) if good.any() else 0.0
    gain = _band_noise(bool(src.bayer))
    b2 = np.maximum(brightness.astype(np.float64), 1e-6) ** 2
    sig2 = np.where(np.isfinite(noise), noise, noise_level).astype(np.float64) ** 2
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
    local16 = np.clip(local, 0, 60000).astype(np.float16)

    job.step(0.93, "Making the reference")
    hot = np.zeros((0, 2), np.int32)
    if measure.sum is not None and measure.count >= 30:
        hot = _hot_pixels((measure.sum / measure.count).astype(np.float32), bool(src.bayer), noise_level / measure.count ** 0.5)
        src.set_hot(hot)

    order = np.argsort(-quality * good)
    use = order[: int(np.clip(round(0.05 * good.sum()), 8, 48))]
    use = use[good[use]]
    ref, cover = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ones = np.ones((h, w), np.float32)
    for i in use:
        m = np.array([[1, 0, x[i] - x0], [0, 1, y[i] - y0]], np.float32)
        ref += cv2.warpAffine(src.luma(src.raw(int(i))), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        cover += cv2.warpAffine(ones, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    ref /= np.maximum(cover, 1e-3)
    background = float(np.median(low[good])) if good.any() else 0.0

    outline = None if surface else _outline(ref, background)
    patch = int(settings.patch) if settings.patch else align.auto_patch(surface, outline, h, w)
    high = float(np.quantile(ref, 0.995))
    patches = align.place_patches(ref, patch, noise_level, max(len(use), 1), bool(src.bayer),
                                  background + 0.15 * (high - background)) if len(use) else np.zeros((0, 3), np.float32)
    info = {"border_share": round(share, 3), "anchor_frame": int(anchor_frame), "hot_pixels": int(len(hot)),
            "reference_frames": int(len(use)), "left_out": {t: why.count(t) for t in sorted(set(why)) if t},
            "tear_limit": round(tear_limit, 3), "noise_to_detail": round(band_noise, 4)}
    job.step(1.0)
    return Analysis(n=n, width=w, height=h, quality=quality, brightness=brightness, x=x, y=y, good=good, why=why, surface=bool(surface),
                    x0=x0, y0=y0, outline=outline, patch=patch, patches=patches, suggested_percent=suggest_percent(quality, good, band_noise),
                    reference=ref, noise=noise, noise_level=noise_level, background=background, cell=cell, local=local16, hot=hot,
                    info=info)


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

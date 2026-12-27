"""From a recording to a stack: the best frames of each part of the picture, bent into place and added up, as two halves
of different frames that never see each other.

Every frame is moved once: the move of the whole frame, the bending by the seeing, the planet's rotation or the field's
(from `geometry`), the colour shift and the enlargement are added up into one map for cv2.remap.

Colour "raw": each raw pixel of a colour sensor is put where it belongs and counts for its own colour only, with a fixed
footprint and the frame's weight (Fruchter & Hook 2002, "Drizzle"); nothing is filled in between the colours first."""
from __future__ import annotations

import threading
import time
from dataclasses import replace

import cv2
import numpy as np

from ..io.recording import Recording
from ..jobs import Job
from ..model import Outline, Stack, StackSettings
from . import align
from .agree import band_powers, best_of, likeness
from .analyse import Analysis, analyse
from .frames import Source, each_frame

BLOCK_SECONDS = 0.5  # the two halves take turns in stretches of this length
BLOCK_FRAMES = 25  # ... or of this many frames, when the times are not known
MIN_BLOCKS = 6  # each half gets at least this many stretches
FIRST_FRAMES = (8, 32)  # the first reference is made of 2 % of a half's frames, within these limits
ROUND_FRAMES = (30, 200)  # the next ones of 10 %
BY_DETAIL = True  # frames weigh by the height of their fine detail
LOCAL_SHARE = 0.5  # how much a place's own sharpness counts in the choice of its frames, against the whole frame's
DROP_ABOVE = 0.75  # px: a patch that is this far off its neighbours on average is not used
RAW_MIN_FRAMES = 100  # colour "raw" needs at least this many frames, well spread over the colour pattern
TRY_BYTES = 1.5e9  # memory for the sums when several shares of the frames are tried in one pass
LUMA = np.array([[0.25, 0.5, 0.25]], np.float32)


def halves(analysis: Analysis, times: np.ndarray | None = None) -> np.ndarray:
    """Which half each frame belongs to: 0 or 1, -1 for frames that are not used at all.

    The halves take turns in stretches of half a second (of some frames in a row when the times are not known). The seeing
    bends the picture the same way for many frames in a row: frames taken in the same moment must be in the same half, or
    both halves would agree on what the air did and not only on what is there."""
    out = np.full(analysis.n, -1, np.int8)
    idx = np.nonzero(analysis.good)[0]
    if len(idx) == 0:
        return out
    blocks = None
    if times is not None and np.all(np.isfinite(times[idx])) and times[idx].max() > times[idx].min():
        blocks = np.floor((times[idx] - times[idx].min()) / BLOCK_SECONDS).astype(int)
        if blocks.max() < 2 * MIN_BLOCKS - 1:
            blocks = None
    if blocks is None:
        size = int(np.clip(len(idx) // (2 * MIN_BLOCKS), 1, BLOCK_FRAMES))
        blocks = np.arange(len(idx)) // size
    # the blocks are given to the halves so that both get the same number of frames and the same share of sharp ones
    first, counts = np.unique(blocks, return_index=True)[1], np.bincount(blocks)
    counts = counts[counts > 0]
    load = [0.0, 0.0]
    for b, start in enumerate(first):
        part = idx[start:start + counts[b]]
        hf = int(load[1] < load[0]) if abs(load[0] - load[1]) > counts[b] else b & 1
        out[part] = hf
        load[hf] += len(part)
    return out


def frame_weights(analysis: Analysis, percent: float, same_frames: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """How much each frame counts: one number for each frame (0..1), and, unless the same frames are used everywhere,
    (n, gy, gx) uint8 0..255 for each cell of the picture.

    The best 3/4 of `percent` count, then the weight falls smoothly to nothing at 5/4 of it. Among those that count, a frame
    weighs as much as its fine detail is high (sqrt of the sharpness): with equal noise in all frames that gives the fine
    detail of the stack the most signal against noise (a matched filter)."""
    good = analysis.good
    n_good = int(good.sum())
    whole = np.zeros(analysis.n, np.float32)
    if n_good == 0:
        return whole, None
    p = float(np.clip(percent, 100.0 / n_good, 100)) / 100
    top, bottom = 1 - 0.75 * p, max(0.0, 1 - 1.25 * p)

    def ramp(v: np.ndarray, axis: int | None = None) -> np.ndarray:
        if p >= 1:
            return np.ones(v.shape, np.float32)
        hi, lo = np.quantile(v, [top, bottom], axis=axis)
        return np.clip((v - lo) / np.maximum(hi - lo, 1e-9), 0, 1).astype(np.float32)

    def height(v: np.ndarray, axis: int | None = None) -> np.ndarray:
        if not BY_DETAIL:
            return np.ones(v.shape, np.float32)
        return np.sqrt(np.clip(v / np.maximum(np.quantile(v, 0.9, axis=axis), 1e-12), 0.01, 1)).astype(np.float32)

    def spread(v: np.ndarray, axis: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        lo_, mid, hi_ = np.quantile(v, [0.25, 0.5, 0.75], axis=axis)
        return mid, np.maximum(hi_ - lo_, 1e-9)

    q = analysis.quality[good].astype(np.float32)
    whole[good] = ramp(q) * height(q)
    if same_frames or LOCAL_SHARE <= 0:
        return whole, None
    # a cell's own sharpness is noisy: it counts for a part, the whole frame's for the rest
    local = analysis.local[good].astype(np.float32)
    middle, width = spread(local, 0)
    on_object = middle > 0.05 * float(middle.max() or 1.0)
    q_mid, q_width = spread(q)
    score = LOCAL_SHARE * (local - middle[None]) / width[None] + ((1 - LOCAL_SHARE) * (q - q_mid) / q_width)[:, None, None]
    w = ramp(score, 0)
    if BY_DETAIL:
        w *= LOCAL_SHARE * height(local, 0) + (1 - LOCAL_SHARE) * height(q)[:, None, None]
    w[:, ~on_object] = whole[good][:, None]
    cells = np.zeros(analysis.local.shape, np.uint8)
    cells[good] = np.round(w * 255)
    return whole, cells


class _Sum:
    """What one half adds up: for each colour the light and how much it counts."""

    def __init__(self, h: int, w: int, channels: int, per_colour: bool) -> None:
        self.num = np.zeros((channels, h, w), np.float32)
        self.den = np.zeros((channels if per_colour else 1, h, w), np.float32)
        self.frames = 0
        self.time = 0.0
        self.time_weight = 0.0


class _Run:
    """One stacking job: what all its passes share."""

    def __init__(self, rec: Recording, settings: StackSettings, analysis: Analysis, calibration, geometry) -> None:
        self.rec, self.settings, self.analysis, self.geometry = rec, settings, analysis, geometry
        self.src = Source(rec, calibration, analysis.hot)
        self.h, self.w = rec.height, rec.width
        self.k = float(settings.enlarge or 1.0)
        self.out_h, self.out_w = int(round(self.h * self.k)), int(round(self.w * self.k))
        self.size = align.whole_size(settings.patch or analysis.patch)
        self.patches = analysis.patches
        if self.size != align.whole_size(analysis.patch):
            high = float(np.quantile(analysis.reference, 0.995))
            self.patches = align.place_patches(analysis.reference, self.size, analysis.noise_level, int(analysis.info.get("reference_frames", 8)),
                                               bool(self.src.bayer), analysis.background + 0.15 * (high - analysis.background))
        self.field = align.Field(self.h, self.w, self.size, self.patches)
        self.half = halves(analysis, rec.times)
        self.ox, self.oy = (a.astype(np.float64) for a in analysis.offsets())
        self.reach = int(np.clip(self.size // 4, 5, 12))
        o = analysis.outline
        self.box = None
        if o is not None:
            m = 0.15 * o.radius + 4
            self.box = (int(o.cx - o.radius - m), int(o.cy - o.radius - m), int(o.cx + o.radius + m) + 1, int(o.cy + o.radius + m) + 1)
        bright = analysis.brightness[analysis.good]
        mid = float(np.median(bright)) if len(bright) else 1.0
        self.gain = np.clip(mid / np.maximum(analysis.brightness, 1e-6), 0.5, 2.0).astype(np.float32)
        xs = (np.arange(self.out_w, dtype=np.float32) + 0.5) / self.k - 0.5
        ys = (np.arange(self.out_h, dtype=np.float32) + 0.5) / self.k - 0.5
        self.base_x, self.base_y = np.meshgrid(xs, ys)
        xs1, ys1 = np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32)
        self.base1_x, self.base1_y = (self.base_x, self.base_y) if self.k == 1 else np.meshgrid(xs1, ys1)
        self.in_box = np.ones((self.field.ny, self.field.nx), np.float32)
        if self.box is not None:
            b = self.box
            self.in_box = ((self.field.xs >= b[0]) & (self.field.xs < b[2]) & (self.field.ys >= b[1]) & (self.field.ys < b[3])).astype(np.float32)
            if not self.in_box.any():
                self.in_box[:] = 1
        self.shift = np.zeros((3, 2), np.float32)  # where red, green, blue are found against green
        self.locks = (threading.Lock(), threading.Lock())
        self.ms: dict[str, float] = {}
        self.ms_lock = threading.Lock()
        self.match, self.bend, self.far = [], [], []
        self.mean_bend: list | None = None  # for each half: the average bending of its frames (x, y on the grid)
        self.bend_sum: list | None = None
        self.patch_rms = self.patch_rate = None
        self.dropped = 0

    def clock(self, name: str, t0: float) -> float:
        t = time.perf_counter()
        with self.ms_lock:
            self.ms[name] = self.ms.get(name, 0.0) + (t - t0) * 1e3
        return t

    def expected(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """What `geometry` says for frame i, on the grid: dx, dy, weight."""
        t = self.src.time(i)
        if self.geometry is None or t is None:
            return None
        dx, dy, wt = self.geometry.displacement(t, self.field.xs, self.field.ys)
        dx, dy = np.asarray(dx, np.float32), np.asarray(dy, np.float32)
        wt = np.ones_like(dx) if wt is None else np.broadcast_to(np.asarray(wt, np.float32), dx.shape)
        return dx, dy, wt

    def maps(self, i: int, lum: np.ndarray, ref: align.Reference | None, local: bool, out: bool
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Where every pixel of the stack (out) or of the reference (not out) is found in frame i: x, y, and geometry's weight."""
        t0 = time.perf_counter()
        ex = self.expected(i)
        ox, oy = float(self.ox[i]), float(self.oy[i])
        if ref is not None:
            gx = gy = 0.0
            if ex is not None:  # the whole-frame match sees the expected move too, on average: it is not counted twice
                wsum = float((ex[2] * self.in_box).sum()) or 1.0
                gx, gy = float((ex[0] * ex[2] * self.in_box).sum()) / wsum, float((ex[1] * ex[2] * self.in_box).sum()) / wsum
            ox, oy, _ = ref.whole(lum, ox + gx, oy + gy, fine=len(ref.tpl) < 4 or not local)
            ox, oy = ox - gx, oy - gy
            self.ox[i], self.oy[i] = ox, oy
        t0 = self.clock("whole frame", t0)
        k, oh, ow = (self.k, self.out_h, self.out_w) if out else (1.0, self.h, self.w)
        bx, by = (self.base_x, self.base_y) if out else (self.base1_x, self.base1_y)
        vx = vy = None
        if ref is not None and local and len(ref.tpl):
            pdx = pdy = None
            if ex is not None:
                pdx, pdy = self.field.at_patches(ex[0]), self.field.at_patches(ex[1])
            dx, dy, conf = ref.local(lum, ox, oy, self.reach, pdx, pdy)
            vx, vy, _ = self.field.nodes(dx, dy, conf, ref.hold)
            hf = int(self.half[i])
            if self.bend_sum is not None:
                ex_, ey_ = dx - self.field.at_patches(vx), dy - self.field.at_patches(vy)
                hold = ref.hold
                off = (hold[:, 0] * ex_ * ex_ + 2 * hold[:, 1] * ex_ * ey_ + hold[:, 2] * ey_ * ey_) * (conf > 0)
                with self.locks[hf]:
                    self.bend_sum[hf][0] += vx
                    self.bend_sum[hf][1] += vy
                    self.bend_sum[hf][2] += 1
                    self.patch_off += off
                    self.patch_found += conf > 0
            if out and self.mean_bend is not None:
                # The seeing bends every frame another way, and on average not at all. The reference is made of few frames
                # and keeps a little of their bending: taken out here, so that the stack has the true shape.
                vx, vy = vx - self.mean_bend[hf][0], vy - self.mean_bend[hf][1]
            used = conf > 0
            self.match.append(float(np.sqrt(conf[used]).mean()) if used.any() else 0.0)
            self.bend.append(float(np.sqrt(np.mean(dx[used] ** 2 + dy[used] ** 2))) if used.any() else 0.0)
            self.far.append(float(max(np.abs(dx[used]).max(), np.abs(dy[used]).max())) if used.any() else 0.0)
            t0 = self.clock("patches", t0)
        weight = None
        if ex is not None:
            vx, vy = (ex[0] if vx is None else vx + ex[0]), (ex[1] if vy is None else vy + ex[1])
            weight = self.field.dense(ex[2], k, oh, ow, smooth=False)
        if vx is None:
            mx, my = bx + np.float32(ox), by + np.float32(oy)
        else:
            mx = self.field.dense(vx, k, oh, ow) + bx
            my = self.field.dense(vy, k, oh, ow) + by
            mx += np.float32(ox)
            my += np.float32(oy)
        self.clock("map", t0)
        return mx, my, weight

    def valid(self, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
        """1.0 where the frame has something to give, 0.0 beyond its edge."""
        m = cv2.bitwise_and(cv2.inRange(mx, 1.0, self.w - 2.0), cv2.inRange(my, 1.0, self.h - 2.0))
        return m.astype(np.float32) * np.float32(1 / 255)

    # the passes that make the references -----------------------------------------------------------------------------------

    def luma_pass(self, frames: np.ndarray, refs: list[align.Reference], local: bool, colour: bool, job: Job, text: str
                  ) -> list[np.ndarray]:
        """The given frames added up at the recording's own size, each half against its own reference. Gives the two sums as
        pictures: brightness only, or with colour."""
        ch = self.src.channels if colour else 1
        num = [np.zeros((self.h, self.w, ch), np.float32) for _ in range(2)]
        den = [np.zeros((self.h, self.w), np.float32) for _ in range(2)]

        def work(i: int) -> None:
            hf = int(self.half[i])
            f = self.src.raw(i)
            lum = self.src.luma(f)
            mx, my, wt = self.maps(i, lum, refs[hf], local, out=False)
            pic = self.src.planes(f) if colour else lum
            warped = cv2.remap(pic, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            v = self.valid(mx, my)
            if wt is not None:
                v *= wt
            warped = warped.reshape(self.h, self.w, ch) * (v * self.gain[i])[..., None]
            with self.locks[hf]:
                num[hf] += warped
                den[hf] += v

        self.far = []
        self.patch_off, self.patch_found = np.zeros(len(self.patches), np.float64), np.zeros(len(self.patches), np.int64)
        self.bend_sum = [[np.zeros((self.field.ny, self.field.nx), np.float32), np.zeros((self.field.ny, self.field.nx), np.float32), 0]
                         for _ in range(2)] if local else None
        try:
            for _ in each_frame([int(i) for i in frames], work, job, text):
                pass
            if local and all(b[2] >= 10 for b in self.bend_sum):
                self.mean_bend = [(b[0] / b[2], b[1] / b[2]) for b in self.bend_sum]
                self.patch_rms = np.sqrt(self.patch_off / np.maximum(self.patch_found, 1))
                self.patch_rate = self.patch_found / max(1, len(frames))
        finally:
            self.bend_sum = None
        if local and len(self.far) >= 10:  # how far the seeing really bends the picture: no need to look further than that
            self.reach = int(np.clip(np.ceil(np.quantile(self.far, 0.98)) + 2, 4, self.reach))
        return [n / np.maximum(d, 1e-6)[..., None] for n, d in zip(num, den)]

    def to_luma(self, pic: np.ndarray) -> np.ndarray:
        if pic.shape[2] == 1:
            return np.ascontiguousarray(pic[..., 0])
        return cv2.transform(pic, LUMA if self.src.bayer else np.full((1, 3), 1 / 3, np.float32))

    def centre(self, pics: list[np.ndarray]) -> list[np.ndarray]:
        """Both halves' references on the same coordinates: each is moved by half of what they are apart."""
        a, b = (align.band(self.to_luma(p), align.SIGMA, align.wide_for(self.size)) for p in pics)
        box = self.box or (int(0.15 * self.w), int(0.15 * self.h), int(0.85 * self.w), int(0.85 * self.h))
        dx, dy, c = align.shift_between(a, b, box)
        if c < 0.3 or (abs(dx) < 0.02 and abs(dy) < 0.02):
            return pics
        out = []
        for hf, p in enumerate(pics):
            s = 0.5 if hf == 0 else -0.5  # a's content is found in b at +d: a moves by +d/2, b by -d/2
            m = np.array([[1, 0, s * dx], [0, 1, s * dy]], np.float32)
            q = cv2.warpAffine(p, m, (self.w, self.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out.append(q.reshape(p.shape))
            mine = self.half == hf
            self.ox[mine] -= s * dx
            self.oy[mine] -= s * dy
        return out

    def drop_patches(self) -> None:
        """Patches that did not hold in the first stack are left out: found in fewer than half of the frames, or jumping about
        against their neighbours (a place without detail, where only the noise was matched)."""
        if self.patch_rms is None or len(self.patches) == 0:
            return
        limit = max(DROP_ABOVE, 2.0 * float(np.quantile(self.patch_rms, 0.25)))
        keep = (self.patch_rate >= 0.5) & (self.patch_rms <= limit)
        self.dropped += int((~keep).sum())
        if not keep.all():
            self.patches = self.patches[keep]
            self.field = align.Field(self.h, self.w, self.size, self.patches)
        self.patch_stats = [round(float(v), 3) for v in np.quantile(self.patch_rms, [0.1, 0.5, 0.9, 1.0])]
        self.patch_rms = None

    def colour_shift(self, pic: np.ndarray) -> None:
        """Where red and blue are against green (the air spreads the colours): measured on a first colour stack."""
        if pic.shape[2] != 3:
            return
        wide = align.wide_for(self.size)
        g = align.band(np.ascontiguousarray(pic[..., 1]), align.SIGMA, wide)
        box = self.box or (int(0.2 * self.w), int(0.2 * self.h), int(0.8 * self.w), int(0.8 * self.h))
        for c in (0, 2):
            dx, dy, match = align.shift_between(g, align.band(np.ascontiguousarray(pic[..., c]), align.SIGMA, wide), box, reach=6)
            if match >= 0.3:
                self.shift[c] = (dx, dy)

    def references(self, weights: np.ndarray, job: Job) -> list[align.Reference]:
        """Each half's reference: from its best frames moved as a whole, then again from a first stack with the bending."""
        a, s = self.analysis, self.settings
        order = np.argsort(-a.quality * (weights > 0), kind="stable")
        best = [order[(self.half[order] == hf) & (weights[order] > 0)] for hf in (0, 1)]
        if min(len(b) for b in best) == 0:
            raise ValueError("There are not enough usable frames to stack: " + (", ".join(f"{v} {k}" for k, v in a.info.get("left_out", {}).items()) or "none"))
        none = np.zeros((0, 3), np.float32)
        refs = []
        for hf in (0, 1):
            i = int(best[hf][0])
            lum = self.src.luma(self.src.raw(i))
            mx, my, _ = self.maps(i, lum, None, False, out=False)
            first = cv2.remap(lum, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            refs.append(align.Reference(first, none, self.size, self.box))
        rounds = max(1, int(s.rounds))
        want_colour = self.src.channels == 3 and s.align_colours
        count = [int(np.clip(round(0.02 * len(b)), *FIRST_FRAMES)) for b in best]
        frames = np.sort(np.concatenate([b[:c] for b, c in zip(best, count)]))
        pics = self.luma_pass(frames, refs, False, want_colour and rounds == 1, job.part(0, 0.3 if rounds > 1 else 1), "Making the reference")
        pics = self.centre(pics)
        for r in range(1, rounds):
            refs = [align.Reference(self.to_luma(p), self.patches, self.size, self.box) for p in pics]
            count = [int(np.clip(round(0.1 * len(b)), *ROUND_FRAMES)) for b in best]
            frames = np.sort(np.concatenate([b[:c] for b, c in zip(best, count)]))
            last = r == rounds - 1
            lo = 0.3 + 0.7 * (r - 1) / (rounds - 1)
            pics = self.luma_pass(frames, refs, True, want_colour and last, job.part(lo, lo + 0.7 / (rounds - 1)), "Making the reference")
            pics = self.centre(pics)
            self.drop_patches()
        if want_colour:
            self.colour_shift(0.5 * (pics[0] + pics[1]))
        self.reference_pictures = [self.to_luma(p) for p in pics]
        return [align.Reference(p, self.patches, self.size, self.box) for p in self.reference_pictures]

    # the stack itself ------------------------------------------------------------------------------------------------------

    def raw_colour(self, used: np.ndarray) -> bool:
        """Colour "raw" works when the frames' positions cover all four places of the colour pattern about evenly."""
        s = self.settings
        if not self.src.bayer or s.colour == "debayer":
            return False
        if s.colour == "raw":
            return True
        idx = np.nonzero(used)[0]
        if len(idx) < RAW_MIN_FRAMES:
            return False
        px = np.floor(np.mod(self.ox[idx], 2) * 2).astype(int) + 4 * np.floor(np.mod(self.oy[idx], 2) * 2).astype(int)
        share = np.bincount(px, minlength=16) / len(idx)
        return bool(share.min() > 0.25 / 16)

    def stack_pass(self, refs: list[align.Reference], plans: list[tuple[np.ndarray, np.ndarray | None]], raw: bool, job: Job
                   ) -> list[list[_Sum]]:
        ch = self.src.channels
        sums = [[_Sum(self.out_h, self.out_w, ch, raw) for _ in range(2)] for _ in plans]
        used = np.zeros(self.analysis.n, bool)
        for whole, cells in plans:
            used |= (whole > 0) if cells is None else (cells.reshape(len(cells), -1).max(1) > 0)
        used &= self.half >= 0
        masks = self.src.colour_masks() if raw else None
        shifted = bool(np.any(self.shift != 0)) and ch == 3
        a = self.analysis
        cw, chh = int(round(a.local.shape[2] * a.cell * self.k)), int(round(a.local.shape[1] * a.cell * self.k))
        local = len(self.patches) > 0
        edge = cv2.BORDER_REPLICATE

        def work(i: int) -> None:
            hf = int(self.half[i])
            t0 = time.perf_counter()
            f = self.src.raw(i)
            lum = self.src.luma(f)
            t0 = self.clock("read", t0)
            mx, my, wt = self.maps(i, lum, refs[hf], local, out=True)
            t0 = time.perf_counter()
            v = self.valid(mx, my)
            if wt is not None:
                v *= wt
            cover = None
            if shifted:
                where = [(mx, my) if c == 1 else (cv2.add(mx, float(self.shift[c, 0])), cv2.add(my, float(self.shift[c, 1]))) for c in range(3)]
            if raw:
                where = where if shifted else [(mx, my)] * 3
                warped = [cv2.remap(cv2.multiply(f, masks[c]), *where[c], cv2.INTER_LINEAR, borderMode=edge) for c in range(3)]
                cover = [cv2.remap(masks[c], *where[c], cv2.INTER_LINEAR, borderMode=edge) for c in range(3)]
            elif ch == 1:
                warped = [cv2.remap(f, mx, my, cv2.INTER_CUBIC, borderMode=edge)]
            elif shifted:
                planes = cv2.split(self.src.planes(f))
                warped = [cv2.remap(planes[c], *where[c], cv2.INTER_CUBIC, borderMode=edge) for c in range(3)]
            else:
                warped = cv2.split(cv2.remap(self.src.planes(f), mx, my, cv2.INTER_CUBIC, borderMode=edge))
            t0 = self.clock("move", t0)
            for p, (whole, cells) in enumerate(plans):
                if cells is None or cells[i].min() == cells[i].max():
                    scalar = float(whole[i]) if cells is None else float(cells[i, 0, 0]) / 255
                    if scalar <= 0:
                        continue
                    wv = v * np.float32(scalar)
                else:
                    wc = cv2.resize(cells[i], (cw, chh), interpolation=cv2.INTER_LINEAR)
                    if wc.shape[0] < self.out_h or wc.shape[1] < self.out_w:
                        wc = cv2.copyMakeBorder(wc, 0, max(0, self.out_h - wc.shape[0]), 0, max(0, self.out_w - wc.shape[1]), cv2.BORDER_REPLICATE)
                    wv = cv2.multiply(v, wc[:self.out_h, :self.out_w], scale=1 / 255, dtype=cv2.CV_32F)
                share = float(cv2.mean(wv)[0])
                if share <= 0:
                    continue
                wg = wv * self.gain[i]
                s = sums[p][hf]
                dens = [cv2.multiply(cover[c], wv) for c in range(3)] if raw else [wv]
                light = [cv2.multiply(warped[c], wg) for c in range(ch)]  # outside the lock: the threads wait for each other less
                with self.locks[hf]:
                    for c in range(ch):
                        cv2.accumulate(light[c], s.num[c])
                    for c, d in enumerate(dens):
                        cv2.accumulate(d, s.den[c])
                    s.frames += 1
                    t = self.src.time(i)
                    if t is not None:
                        s.time += share * t
                        s.time_weight += share
            self.clock("add", t0)

        for _ in each_frame([int(i) for i in np.nonzero(used)[0]], work, job, "Stacking"):
            pass
        return sums


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Sums (c, h, w) to a picture (h, w, c). den has one layer for all colours, or one for each (colour "raw")."""
    out = np.zeros((*num.shape[1:], num.shape[0]), np.float32)
    for c in range(num.shape[0]):
        d, v = den[c if den.shape[0] > 1 else 0], num[c]
        if den.shape[0] > 1:
            level = float(np.median(d[d > 0])) if (d > 0).any() else 0.0
            thin = d < 0.05 * level
            if thin.any():  # hardly any raw pixel of this colour fell here: take the neighbours' too
                d2, v2 = cv2.GaussianBlur(d, (0, 0), 1.0), cv2.GaussianBlur(v, (0, 0), 1.0)
                d, v = np.where(thin, d2, d), np.where(thin, v2, v)
        out[..., c] = np.where(d > 1e-6, v / np.maximum(d, 1e-6), 0)
    return out


def _black(image: np.ndarray, weight: np.ndarray, analysis: Analysis) -> float | list:
    lum = image.mean(axis=2) if image.ndim == 3 else image
    lum = cv2.GaussianBlur(lum, (0, 0), 2)
    high = float(np.quantile(lum, 0.995))
    sky = (weight > 0.5 * float(weight.max() or 1)) & (lum < analysis.background + 0.08 * (high - analysis.background))
    if sky.mean() < 0.01:
        return 0.0
    if image.ndim == 3:
        return [float(np.median(image[..., c][sky])) for c in range(3)]
    return float(np.median(image[sky]))


def finest_detail(rec: Recording) -> float:
    """The finest detail the telescope can show, as a full wave in pixels of the recording: wavelength / aperture. 3 when the
    aperture or the scale is not known (a usual value for planets)."""
    aperture, scale = rec.meta.get_value("aperture_mm"), rec.meta.get_value("scale")
    if not aperture or not scale:
        return 3.0
    nm = {"R": 630, "G": 530, "B": 460, "IR": 800, "CH4": 889, "Ha": 656, "UV": 380}.get(str(rec.meta.get_value("filter", "")), 550)
    return float(np.clip(np.degrees(nm * 1e-9 / (aperture * 1e-3)) * 3600 / scale, 2.0, 12.0))


def agreement_mask(stack: Stack) -> np.ndarray:
    """Where the two halves are compared: inside the planet's disk, or wherever a surface picture is well covered."""
    h, w = stack.weight.shape
    o = stack.outline
    if o is not None and not stack.surface:
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        t = np.radians(o.pole_deg)
        u = (xx - o.cx) * np.cos(t) + (yy - o.cy) * np.sin(t)  # along the equator
        v = -(xx - o.cx) * np.sin(t) + (yy - o.cy) * np.cos(t)
        r = 0.85 * o.radius
        return (u / r) ** 2 + (v / (r * max(o.ratio, 0.3))) ** 2 < 1
    return stack.weight > 0.6 * float(stack.weight.max() or 1)


def stack_percentages(rec: Recording, settings: StackSettings, percents: list[float], job: Job | None = None,
                      analysis: Analysis | None = None, calibration=None, geometry=None) -> list[Stack]:
    """Several stacks, of different shares of the frames, in one pass over the file. In the order of `percents`."""
    job = job or Job()
    settings = replace(settings)
    if analysis is None:
        analysis = analyse(rec, settings, job.part(0, 0.2), calibration)
        job = job.part(0.2, 1)
    t_start = time.perf_counter()
    if settings.derotate == "off":
        geometry = None
    run = _Run(rec, settings, analysis, calibration, geometry)
    plans = [frame_weights(analysis, p, settings.same_frames) for p in percents]
    widest = plans[int(np.argmax(percents))][0]
    refs = run.references(widest, job.part(0, 0.15))
    used_any = np.zeros(analysis.n, bool)
    for whole, cells in plans:
        used_any |= (whole > 0) if cells is None else (cells.reshape(len(cells), -1).max(1) > 0)
    raw = run.raw_colour(used_any & (run.half >= 0))
    sums = run.stack_pass(refs, plans, raw, job.part(0.15, 0.98))
    job.step(0.98, "Finishing")

    out = []
    k = run.k
    scale = rec.meta.get_value("scale")
    times = rec.times
    good = analysis.good
    frames = max(1, sum(s.frames for s in sums[int(np.argmax(percents))]))
    finest = finest_detail(rec)
    for percent, pair in zip(percents, sums):
        a, b = pair
        image = _divide(a.num + b.num, a.den + b.den)
        half_a, half_b = _divide(a.num, a.den), _divide(b.num, b.den)
        weight = (a.den + b.den).sum(axis=0)
        if image.shape[2] == 1:
            image, half_a, half_b = image[..., 0], half_a[..., 0], half_b[..., 0]
        tw = a.time_weight + b.time_weight
        used = replace(settings, percent=float(percent), surface=analysis.surface, patch=run.size, colour="raw" if raw else "debayer")
        info = {
            "patches": int(len(run.patches)), "patches_dropped": run.dropped, "patch_off_px": getattr(run, "patch_stats", None), "patch": run.size, "frames_good": int(good.sum()), "left_out": analysis.info.get("left_out", {}),
            "hot_pixels": int(len(analysis.hot)), "colour": "raw" if raw else ("debayer" if run.src.bayer else "as recorded"),
            "colour_shift_px": {"red": [round(float(v), 3) for v in run.shift[0]], "blue": [round(float(v), 3) for v in run.shift[2]]},
            "match": round(float(np.mean(run.match)), 3) if run.match else None,
            "bend_px": round(float(np.median(run.bend)), 3) if run.bend else None, "reach": run.reach,
            "frames_in_a": a.frames, "frames_in_b": b.frames, "noise": analysis.noise_level,
            "ms_per_frame": {name: round(v / frames, 3) for name, v in run.ms.items()},
            "seconds": round(time.perf_counter() - t_start, 2),
            "derotated": geometry is not None and times is not None,
        }
        st = Stack(image=image, half_a=half_a, half_b=half_b, weight=weight,
                   time=(a.time + b.time) / tw if tw > 0 else None,
                   first=float(times[good].min()) if times is not None and good.any() else None,
                   last=float(times[good].max()) if times is not None and good.any() else None,
                   frames_used=a.frames + b.frames, frames_total=rec.n, black=0.0, scale=scale / k if scale else None,
                   outline=analysis.outline.scaled(k) if analysis.outline else None, surface=analysis.surface,
                   meta=rec.meta, settings=used, info=info)
        st.black = _black(image, weight, analysis)
        signal, noise, count = band_powers(half_a, half_b, agreement_mask(st), k, finest)
        st.info["agreement"] = round(float(np.mean(likeness(signal, noise, count))), 4)
        st.info["finest_px"] = round(finest, 2)
        st.info["bands"] = {"signal": signal.tolist(), "noise": noise.tolist(), "count": count.tolist()}
        out.append(st)
    job.step(1.0)
    return out


def stack_recording(rec: Recording, settings: StackSettings | None = None, job: Job | None = None, analysis: Analysis | None = None,
                    calibration=None, geometry=None) -> Stack:
    """One stack of a recording. With settings.percent None the share of frames is chosen: a few are tried in the same pass
    and the one whose two halves agree on the most detail is kept."""
    settings, job = settings or StackSettings(), job or Job()
    if analysis is None:
        analysis = analyse(rec, settings, job.part(0, 0.2), calibration)
        job = job.part(0.2, 1)
    if settings.percent is not None:
        return stack_percentages(rec, settings, [float(settings.percent)], job, analysis, calibration, geometry)[0]
    s = analysis.suggested_percent
    tries = sorted({float(np.clip(round(v), 2, 100)) for v in (s / 4, s / 2, s / 1.4, s, 1.4 * s, 2 * s)})
    tries = [t for t in tries if t * analysis.good.sum() / 100 >= min(20, analysis.good.sum())] or [100.0]
    each = 2 * ((3 if rec.bayer else 1) + 1) * 4 * rec.width * rec.height * float(settings.enlarge) ** 2  # sums of two halves
    keep = int(max(2, min(len(tries), TRY_BYTES // each)))
    if keep < len(tries):  # a large picture: fewer tries, those around the suggestion
        tries = sorted(sorted(tries, key=lambda t: abs(np.log(t / max(s, 1.0))))[:keep])
    stacks = stack_percentages(rec, settings, tries, job, analysis, calibration, geometry)
    which, scores = choose(stacks)
    best = stacks[which]
    best.info["percent_tried"] = {str(p): round(sc, 4) for p, sc in zip(tries, scores)}
    return best


def choose(stacks: list[Stack]) -> tuple[int, list[float]]:
    """Which of the stacks made by stack_percentages to keep (the one where more frames would add more blur than they take
    away noise), and each one's score."""
    return best_of([tuple(np.array(st.info["bands"][k]) for k in ("signal", "noise", "count")) for st in stacks])

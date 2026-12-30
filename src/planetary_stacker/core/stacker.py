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
from ..model import Meta, Stack, StackSettings, Value
from . import align, gpu
from .agree import band_powers, best_of, likeness
from .analyse import Analysis, analyse
from .frames import Some, Source, bright_level, each_frame, free_memory, threads
from .moons import follow as follow_moons

BLOCK_SECONDS = 0.5  # the two halves take turns in stretches of this length
BLOCK_FRAMES = 25  # ... or of this many frames, when the times are not known
MIN_BLOCKS = 6  # each half gets at least this many stretches
FEWEST_IN_HALF = 3  # frames: a smaller share than gives this many is made larger
FIRST_FRAMES = (8, 32)  # the first reference is made of 2 % of a half's frames, within these limits
ROUND_FRAMES = (30, 200)  # the next ones of 10 %
BY_DETAIL = True  # frames weigh by the height of their fine detail
LEAVE_OUT_CROSSED = True  # the cells of a frame that something flew through (analyse.crossings) are not used
LOCAL_SHARE = 0.5  # how much a place's own sharpness counts in the choice of its frames, against the whole frame's
# a frame of a surface whose patches are found this many times worse than usual shows another place: it is left out
ELSEWHERE = 0.4
DROP_ABOVE = 0.75  # px: a patch that is this far off its neighbours on average is not used
RAW_MIN_FRAMES = 100  # colour "raw" needs at least this many frames, well spread over the colour pattern
TRY_BYTES = 1.5e9  # memory for the sums when several shares of the frames are tried in one pass
# a frame is moved in strips of at most this many pixels of the stack, so that a thread needs little memory
WORK_PIXELS = 4_000_000
MEMORY_SHARE = 0.8  # of the memory that is free, this much may be used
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


def enough_frames(analysis: Analysis, half: np.ndarray, percent: float, same_frames: bool) -> tuple[float, tuple]:
    """(the share, its `frame_weights`). It is a larger share when a half of the stack would have less than FEWEST_IN_HALF
    frames: the best ones of a short recording, or of one short steady moment, can all be in the same half."""
    need = [min(FEWEST_IN_HALF, int((half == hf).sum())) for hf in (0, 1)]
    while True:
        plan = frame_weights(analysis, percent, same_frames)
        if percent >= 100 or all(int(((plan[0] > 0) & (half == hf)).sum()) >= n for hf, n in enumerate(need)):
            return percent, plan
        percent = min(100.0, round(1.2 * max(percent, 100 / analysis.n) + 0.05, 1))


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
    crossed = analysis.crossed if LEAVE_OUT_CROSSED else None
    if same_frames or LOCAL_SHARE <= 0:
        if crossed is not None:  # one weight for the whole frame: a frame that something flew through is not used at all
            whole[crossed.reshape(analysis.n, -1).any(1)] = 0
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
    if crossed is not None:
        cells[crossed] = 0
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

    def __init__(self, rec: Recording, settings: StackSettings, analysis: Analysis, calibration, geometry,
                 quick: bool = False) -> None:
        self.rec, self.settings, self.analysis, self.geometry, self.quick = rec, settings, analysis, geometry, quick
        self.workers: int | None = None  # no more threads than this (memory)
        self.src = Source(rec, calibration, analysis.hot)
        self.h, self.w = rec.height, rec.width
        self.k = float(settings.enlarge or 1.0)
        self.out_h, self.out_w = int(round(self.h * self.k)), int(round(self.w * self.k))
        self.size = align.whole_size(settings.patch or analysis.patch)
        self.patches = analysis.patches
        if self.size != align.whole_size(analysis.patch):
            high = bright_level(analysis.reference, analysis.background, analysis.surface)
            made_of = int(analysis.info.get("reference_frames", 8))
            self.patches = align.place_patches(analysis.reference, self.size, analysis.noise_level, made_of,
                                               bool(self.src.bayer), analysis.background + 0.15 * (high - analysis.background),
                                               surface=analysis.surface)
        self.field = align.Field(self.h, self.w, self.size, self.patches)
        self.half = halves(analysis, rec.times)
        self.ox, self.oy = (a.astype(np.float64) for a in analysis.offsets())
        self.reach = int(np.clip(self.size // 4, 5, 12))
        o = analysis.outline
        self.box = None
        if o is not None:
            m = 0.15 * o.radius + 4
            self.box = (int(o.cx - o.radius - m), int(o.cy - o.radius - m),
                        int(o.cx + o.radius + m) + 1, int(o.cy + o.radius + m) + 1)
        bright = analysis.brightness[analysis.good]
        mid = float(np.median(bright)) if len(bright) else 1.0
        self.gain = np.clip(mid / np.maximum(analysis.brightness, 1e-6), 0.5, 2.0).astype(np.float32)
        # where the stack's pixels are on the recording
        self.xs = (np.arange(self.out_w, dtype=np.float32) + 0.5) / self.k - 0.5
        self.ys = (np.arange(self.out_h, dtype=np.float32) + 0.5) / self.k - 0.5
        self.in_box = np.ones((self.field.ny, self.field.nx), np.float32)
        if self.box is not None:
            b = self.box
            fx, fy = self.field.xs, self.field.ys
            self.in_box = ((fx >= b[0]) & (fx < b[2]) & (fy >= b[1]) & (fy < b[3])).astype(np.float32)
            if not self.in_box.any():
                self.in_box[:] = 1
        self.shift = np.zeros((3, 2), np.float32)  # where red, green, blue are found against green
        self.locks = (threading.Lock(), threading.Lock())
        self.patch_lock = threading.Lock()
        # how well each frame's patches were found (0: none of them .. 1: all, exactly), and how well frames usually are
        self.found = np.full(analysis.n, np.nan, np.float32)
        self.found_usual: float | None = None
        self.found_now: list[float] = []
        self.elsewhere = 0  # frames left out because they show another place
        self.ms: dict[str, float] = {}
        self.card = self.card_said = None  # the graphics card that made the stack; why it was not used (gpu.py)
        self.ms_lock = threading.Lock()
        self.match, self.bend, self.far = [], [], []
        self.mean_bend: list | None = None  # for each half: the average bending of its frames (x, y on the grid)
        self.bend_sum: list | None = None
        self.patch_rms = self.patch_rate = None
        self.dropped = 0

    def clock(self, name: str, t0: float) -> float:
        """Adds the time since t0 to the step `name`. The time this thread worked: other threads and programs do not count."""
        t = time.thread_time()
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

    def place(self, i: int, lum: np.ndarray, ref: align.Reference | None, local: bool, final: bool = False
              ) -> tuple[float, float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Where frame i belongs on the reference: the move of the whole frame, the bending on the grid (x and y; None:
        none) and geometry's weight on the grid (None: 1). final: for the stack itself, with the references' own bending
        taken out."""
        t0 = time.thread_time()
        ex = self.expected(i)
        ox, oy = float(self.ox[i]), float(self.oy[i])
        if ref is not None:
            gx = gy = 0.0
            if ex is not None:  # the whole-frame match sees the expected move too, on average: it is not counted twice
                wsum = float((ex[2] * self.in_box).sum()) or 1.0
                gx, gy = float((ex[0] * ex[2] * self.in_box).sum()) / wsum, float((ex[1] * ex[2] * self.in_box).sum()) / wsum
            ox, oy, _ = ref.whole(lum, ox + gx, oy + gy, fine=len(ref.patches) < 4 or not local)
            ox, oy = ox - gx, oy - gy
            self.ox[i], self.oy[i] = ox, oy
        t0 = self.clock("whole frame", t0)
        vx = vy = None
        if ref is not None and local and len(ref.patches):
            pdx = pdy = None
            if ex is not None:
                pdx, pdy = self.field.at_patches(ex[0]), self.field.at_patches(ex[1])
            dx, dy, conf = ref.local(lum, ox, oy, self.reach, pdx, pdy)
            vx, vy, _ = self.field.nodes(dx, dy, conf, ref.hold)
            hf = int(self.half[i])
            self.found[i] = float(np.sqrt(conf).sum()) / len(conf)
            if self.bend_sum is not None:
                self.found_now.append(float(self.found[i]))
                ex_, ey_ = dx - self.field.at_patches(vx), dy - self.field.at_patches(vy)
                hold = ref.hold
                off = (hold[:, 0] * ex_ * ex_ + 2 * hold[:, 1] * ex_ * ey_ + hold[:, 2] * ey_ * ey_) * (conf > 0)
                with self.locks[hf]:
                    self.bend_sum[hf][0] += vx
                    self.bend_sum[hf][1] += vy
                    self.bend_sum[hf][2] += 1
                with self.patch_lock:  # both halves add to these: one lock for both
                    self.patch_off += off
                    self.patch_found += conf > 0
            if final and self.mean_bend is not None:
                # The seeing bends every frame another way, and on average not at all. The reference is made of few frames
                # and keeps a little of their bending: taken out here, so that the stack has the true shape.
                vx, vy = vx - self.mean_bend[hf][0], vy - self.mean_bend[hf][1]
            used = conf > 0
            self.match.append(float(np.sqrt(conf[used]).mean()) if used.any() else 0.0)
            self.bend.append(float(np.sqrt(np.mean(dx[used] ** 2 + dy[used] ** 2))) if used.any() else 0.0)
            self.far.append(float(max(np.abs(dx[used]).max(), np.abs(dy[used]).max())) if used.any() else 0.0)
            self.clock("patches", t0)
        weight = None
        if ex is not None:
            vx, vy = (ex[0] if vx is None else vx + ex[0]), (ex[1] if vy is None else vy + ex[1])
            weight = ex[2]
        return ox, oy, vx, vy, weight

    def maps_at(self, box: tuple[int, int, int, int], k: float, where: tuple, room=None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """For the pixels inside box (x0, y0, x1, y1) of a picture k times the recording's size: where each is found in the
        frame (x, y), and geometry's weight. where: what `place` gave for the frame."""
        t0 = time.thread_time()
        ox, oy, vx, vy, weight = where
        x0, y0, x1, y1 = box
        if k == self.k:
            xs, ys = self.xs[x0:x1] + np.float32(ox), self.ys[y0:y1] + np.float32(oy)
        else:
            xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) / np.float32(k) - 0.5 + np.float32(ox)
            ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / np.float32(k) - 0.5 + np.float32(oy)
        if vx is None:
            mx, my = np.empty((y1 - y0, x1 - x0), np.float32), np.empty((y1 - y0, x1 - x0), np.float32)
            mx[:], my[:] = xs, ys[:, None]
        else:
            if room is None:
                mx, my = self.field.dense_part(vx, k, box), self.field.dense_part(vy, k, box)
            else:
                mx = self.field.dense_part(vx, k, box, room=lambda high, wide: room("x", high, wide))
                my = self.field.dense_part(vy, k, box, room=lambda high, wide: room("y", high, wide))
            np.add(mx, xs, out=mx)
            np.add(my, ys[:, None], out=my)
        wt = None if weight is None else self.field.dense_part(weight, k, box, smooth=False)
        self.clock("map", t0)
        return mx, my, wt

    def valid(self, mx: np.ndarray, my: np.ndarray) -> np.ndarray | None:
        """1.0 where the frame has something to give, 0.0 beyond its edge. None: it has everywhere."""
        x_lo, x_hi, _, _ = cv2.minMaxLoc(mx)
        y_lo, y_hi, _, _ = cv2.minMaxLoc(my)
        if x_lo >= 1.0 and y_lo >= 1.0 and x_hi <= self.w - 2.0 and y_hi <= self.h - 2.0:
            return None
        m = cv2.bitwise_and(cv2.inRange(mx, 1.0, self.w - 2.0), cv2.inRange(my, 1.0, self.h - 2.0))
        return m.astype(np.float32) * np.float32(1 / 255)

    def read(self, i: int, what: str, room=None) -> tuple[np.ndarray, np.ndarray]:
        """Frame i: its brightness picture for matching, and the picture to add up, times the frame's gain. what: "luma" (the
        brightness again), "colour" (the colours filled in between) or "sensor" (as the sensor has it)."""
        src, gain = self.src, float(self.gain[i])
        f = src.frame(i)
        if f.ndim == 2 and not src.bayer:
            # the gain does not matter for matching
            pic = src.as_float(f, gain, None if room is None else room("frame", *f.shape))
            return pic, pic
        lum = src.luma(f, None if room is None or f.ndim != 2 else room("light", *f.shape))
        if what == "luma":
            return lum, lum * np.float32(gain)
        if what == "colour":
            return lum, src.planes(f, gain)
        return lum, src.as_float(f, gain, None if room is None or f.ndim != 2 else room("frame", *f.shape))

    # the passes that make the references -----------------------------------------------------------------------------------

    def luma_pass(self, frames: np.ndarray, refs: list[align.Reference], local: bool, colour: bool, job: Job, text: str
                  ) -> list[np.ndarray]:
        """The given frames added up at the recording's own size, each half against its own reference. Gives the two sums as
        pictures: brightness only, or with colour."""
        ch = self.src.channels if colour else 1
        num = [np.zeros((self.h, self.w, ch), np.float32) for _ in range(2)]
        den = [np.zeros((self.h, self.w), np.float32) for _ in range(2)]

        whole = (0, 0, self.w, self.h)

        def work(i: int) -> None:
            hf = int(self.half[i])
            lum, pic = self.read(i, "colour" if colour else "luma")
            mx, my, wt = self.maps_at(whole, 1.0, self.place(i, lum, refs[hf], local))
            warped = cv2.remap(pic, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            v = self.valid(mx, my)
            if wt is not None:
                v = wt if v is None else v * wt
            if v is not None:
                warped = warped.reshape(self.h, self.w, ch) * v[..., None]
            with self.locks[hf]:
                num[hf] += warped.reshape(self.h, self.w, ch)
                den[hf] += 1.0 if v is None else v

        self.watch_bending(local)
        try:
            for _ in each_frame([int(i) for i in frames], work, job, text, workers=self.workers):
                pass
        finally:
            self.bending_watched(local, len(frames))
        return [n / np.maximum(d, 1e-6)[..., None] for n, d in zip(num, den)]

    def watch_bending(self, local: bool) -> None:
        """From now on `place` keeps how the frames are bent and how well each patch holds."""
        grid = (self.field.ny, self.field.nx)
        self.far, self.found_now = [], []
        self.patch_off, self.patch_found = np.zeros(len(self.patches), np.float64), np.zeros(len(self.patches), np.int64)
        self.bend_sum = [[np.zeros(grid, np.float32), np.zeros(grid, np.float32), 0] for _ in range(2)] if local else None

    def bending_watched(self, local: bool, frames: int) -> None:
        """... until here: the average bending of each half's frames, each patch's steadiness, and how far the seeing bends."""
        sums, self.bend_sum = self.bend_sum, None
        if local and sums is not None and all(b[2] >= 10 for b in sums):
            self.mean_bend = [(b[0] / b[2], b[1] / b[2]) for b in sums]
            self.patch_rms = np.sqrt(self.patch_off / np.maximum(self.patch_found, 1))
            self.patch_rate = self.patch_found / max(1, frames)
        if local and len(self.found_now) >= 10:
            self.found_usual = float(np.median(self.found_now))
        if local and len(self.far) >= 10:  # how far the seeing really bends the picture: no need to look further than that
            self.reach = int(np.clip(np.ceil(np.quantile(self.far, 0.98)) + 2, 4, self.reach))

    def bend_pass(self, frames: np.ndarray, refs: list[align.Reference], job: Job) -> None:
        """The given frames are only placed, not added up: for the references' own bending (see `place`), when no round with
        bending has been made that tells it."""

        def work(i: int) -> None:
            self.place(i, self.src.luma(self.src.frame(i)), refs[int(self.half[i])], True)

        self.watch_bending(True)
        try:
            for _ in each_frame([int(i) for i in frames], work, job, "Making the reference", workers=self.workers):
                pass
        finally:
            self.bending_watched(True, len(frames))
            self.match, self.bend = [], []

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
        # low in the sky the air puts red and blue up to some 3 arcsec apart: green to either is within 2
        scale = self.rec.meta.get_value("scale") if getattr(self.rec, "meta", None) is not None else None
        reach = COLOUR_REACH
        if scale:
            reach = int(np.clip(np.ceil(COLOUR_ARCSEC / float(scale)), COLOUR_REACH, 3 * COLOUR_REACH))
        reach = max(6, min(reach, (box[2] - box[0]) // 4, (box[3] - box[1]) // 4))
        found = {}
        for c in (0, 2):
            other = align.band(np.ascontiguousarray(pic[..., c]), align.SIGMA, wide)
            dx, dy, match = align.shift_between(g, other, box, reach=reach)
            if match >= 0.3:
                found[c] = (dx, dy, match)
        far = [c for c, v in found.items() if np.hypot(v[0], v[1]) > 6]
        if far:  # a long way: only believed when it looks like the air's doing, red and blue on opposite sides of green
            red, blue = found.get(0), found.get(2)
            along = red is not None and blue is not None and min(red[2], blue[2]) >= 0.5
            if along:
                cos = -(red[0] * blue[0] + red[1] * blue[1]) / max(np.hypot(*red[:2]) * np.hypot(*blue[:2]), 1e-9)
                along = cos > 0.8 and 0.3 < np.hypot(*red[:2]) / max(np.hypot(*blue[:2]), 1e-9) < 2.0
            if not along:
                for c in far:
                    del found[c]
        for c, v in found.items():
            self.shift[c] = (v[0], v[1])

    def references(self, weights: np.ndarray, job: Job) -> list[align.Reference]:
        """Each half's reference: from its best frames moved as a whole, then again from a first stack with the bending."""
        a, s = self.analysis, self.settings
        order = np.argsort(-a.quality * (weights > 0), kind="stable")
        best = [order[(self.half[order] == hf) & (weights[order] > 0)] for hf in (0, 1)]
        if min(len(b) for b in best) == 0:
            left_out = ", ".join(f"{v} {k}" for k, v in a.info.get("left_out", {}).items())
            if int((weights > 0).sum()) == 1:
                raise ValueError("Only one frame can be used, and a stack needs at least two"
                                 + (f" ({left_out} left out)" if left_out else ""))
            raise ValueError("There are not enough usable frames to stack: " + (left_out or "none"))
        none = np.zeros((0, 3), np.float32)
        refs = []
        for hf in (0, 1):
            i = int(best[hf][0])
            lum = self.src.luma(self.src.frame(i))
            mx, my, _ = self.maps_at((0, 0, self.w, self.h), 1.0, self.place(i, lum, None, False))
            first = cv2.remap(lum, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            refs.append(align.Reference(first, none, self.size, self.box))
        rounds = max(1, int(s.rounds))
        want_colour = self.src.channels == 3 and s.align_colours
        count = [int(np.clip(round(0.02 * len(b)), *FIRST_FRAMES)) for b in best]
        frames = np.sort(np.concatenate([b[:c] for b, c in zip(best, count)]))
        pics = self.luma_pass(frames, refs, False, want_colour and rounds == 1, job.part(0, 0.3 if rounds > 1 else 0.6),
                              "Making the reference")
        pics = self.centre(pics)
        for r in range(1, rounds):
            refs = [align.Reference(self.to_luma(p), self.patches, self.size, self.box) for p in pics]
            count = [int(np.clip(round(0.1 * len(b)), *ROUND_FRAMES)) for b in best]
            frames = np.sort(np.concatenate([b[:c] for b, c in zip(best, count)]))
            last = r == rounds - 1
            lo = 0.3 + 0.7 * (r - 1) / (rounds - 1)
            pics = self.luma_pass(frames, refs, True, want_colour and last, job.part(lo, lo + 0.7 / (rounds - 1)),
                                  "Making the reference")
            pics = self.centre(pics)
            self.drop_patches()
        if want_colour:
            self.colour_shift(0.5 * (pics[0] + pics[1]))
        self.reference_pictures = [self.to_luma(p) for p in pics]
        refs = [align.Reference(p, self.patches, self.size, self.box) for p in self.reference_pictures]
        if rounds == 1 and len(self.patches) and not self.quick:
            count = [int(np.clip(round(0.1 * len(b)), *ROUND_FRAMES)) for b in best]
            self.bend_pass(np.sort(np.concatenate([b[:c] for b, c in zip(best, count)])), refs, job.part(0.6, 1))
        return refs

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
        """All frames that count in any of the plans (what frame_weights gave for each share of the frames), moved and added up:
        for each plan the sums of the two halves. A frame is only moved where it counts."""
        ch = self.src.channels
        sums = [[_Sum(self.out_h, self.out_w, ch, raw) for _ in range(2)] for _ in plans]
        a = self.analysis
        gy, gx = a.local.shape[1:]
        everywhere, some = np.zeros(a.n, bool), None  # frames that count in the whole picture; the cells where the others count
        for whole, cells in plans:
            if cells is None:
                everywhere |= whole > 0
            else:
                some = cells if some is None else np.maximum(some, cells)
        used = everywhere.copy()
        if some is not None:
            used |= some.reshape(a.n, -1).max(1) > 0
        used &= self.half >= 0
        masks = self.src.colour_masks() if raw else None
        shifted = bool(np.any(self.shift != 0)) and ch == 3
        cw, chh = int(round(gx * a.cell * self.k)), int(round(gy * a.cell * self.k))
        px, py = [int(round(c * cw / gx)) for c in range(gx + 1)], [int(round(c * chh / gy)) for c in range(gy + 1)]
        local = len(self.patches) > 0
        edge = cv2.BORDER_REPLICATE
        tile = int(np.clip(TILE_PIXELS // max(self.out_w, 1), 4, 256))  # rows that are moved and added at once
        locks = [[threading.Lock() for _ in range(-(-self.out_h // tile))] for _ in range(2)]
        counts = [[threading.Lock(), threading.Lock()] for _ in plans]
        area = float(self.out_h * self.out_w)

        rooms: dict = {}

        def room(p: int | str, high: int, wide: int) -> np.ndarray:
            """This thread's own memory for one thing (the weights of plan p, a colour of the frame, ...): used again for
            every frame. New memory for every large picture costs much more than the reckoning with it."""
            key = (threading.get_ident(), p)
            have = rooms.get(key)
            if have is None or have.shape[0] < high or have.shape[1] < wide:
                have = rooms[key] = np.empty((max(high, 0 if have is None else have.shape[0]),
                                              max(wide, 0 if have is None else have.shape[1])), np.float32)
            return have[:high, :wide]

        def work(i: int) -> None:
            hf = int(self.half[i])
            t0 = time.thread_time()
            lum, f = self.read(i, "sensor" if raw else "colour", room)
            t0 = self.clock("read", t0)
            where = self.place(i, lum, refs[hf], local, final=True)
            if a.surface and local and self.found_usual and self.found[i] < ELSEWHERE * self.found_usual:
                with self.ms_lock:  # hardly a patch is found where the others have nearly all: this is another place
                    self.elsewhere += 1
                return
            boxes = _strips([(0, 0, gx, gy)] if everywhere[i] else _boxes(some[i] > 0), px, py, WORK_PIXELS)
            if raw:
                # the sensor's pixels of each colour, nothing between
                parts = [cv2.multiply(f, masks[c], dst=room(-1 - c, f.shape[0], f.shape[1])) for c in range(3)]
            elif shifted:
                parts = cv2.split(f)
            share = [0.0] * len(plans)
            for cx0, cy0, cx1, cy1 in boxes:
                box = (px[cx0], py[cy0], min(px[cx1], self.out_w), min(py[cy1], self.out_h))
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw <= 0 or bh <= 0:
                    continue
                mx, my, wt = self.maps_at(box, self.k, where, room)
                t0 = time.thread_time()
                v = self.valid(mx, my)
                if wt is not None:
                    v = wt if v is None else v * wt
                todo = []  # for each plan that this box counts in: the weight of each pixel, or one weight for all
                for p, (whole, cells) in enumerate(plans):
                    # with the cells around the box: its weights then go on smoothly into the next box's
                    hx0, hy0 = max(cx0 - 1, 0), max(cy0 - 1, 0)
                    part = None if cells is None else cells[i, hy0:min(cy1 + 1, gy), hx0:min(cx1 + 1, gx)]
                    if part is None or part.min() == part.max():
                        scalar = float(whole[i]) if part is None else float(part.flat[0]) / 255
                        if scalar <= 0:
                            continue
                        wv = None if v is None else cv2.multiply(v, scalar, dst=room(p, bh, bw))
                        share[p] += scalar * bw * bh / area if v is None else float(cv2.sumElems(wv)[0]) / area
                    else:
                        wide, high = px[hx0 + part.shape[1]] - px[hx0], py[hy0 + part.shape[0]] - py[hy0]
                        wv = cv2.resize(part.astype(np.float32) * np.float32(1 / 255), (wide, high), dst=room(p, high, wide),
                                        interpolation=cv2.INTER_LINEAR)
                        top, left = py[cy0] - py[hy0], px[cx0] - px[hx0]
                        wv = wv[top:top + bh, left:left + bw]
                        if v is not None:
                            wv = cv2.multiply(wv, v, dst=wv)
                        scalar = 0.0
                        share[p] += float(cv2.sumElems(wv)[0]) / area
                    todo.append((sums[p][hf], wv, scalar))
                t0 = self.clock("add", t0)
                cols = slice(box[0], box[2])
                # A few rows at a time, moved and added at once: what is worked on then stays in the processor's own memory,
                # and two threads only wait for each other when they are at the same rows of the same half.
                first = box[1] // tile
                count = -(-box[3] // tile) - first
                for n in range(count):
                    band = first + (n + i) % count  # every frame begins elsewhere
                    y0, y1 = max(band * tile, box[1]), min((band + 1) * tile, box[3])
                    here = slice(y0 - box[1], y1 - box[1])
                    mxt, myt = mx[here], my[here]
                    cover = None
                    if shifted:
                        at = [(mxt, myt) if c == 1 else
                              (cv2.add(mxt, float(self.shift[c, 0])), cv2.add(myt, float(self.shift[c, 1]))) for c in range(3)]
                    if raw:
                        at = at if shifted else [(mxt, myt)] * 3
                        warped = [cv2.remap(parts[c], *at[c], cv2.INTER_LINEAR, borderMode=edge) for c in range(3)]
                        cover = [cv2.remap(masks[c], *at[c], cv2.INTER_LINEAR, borderMode=edge) for c in (0, 2)]
                        if shifted:
                            cover.insert(1, cv2.remap(masks[1], *at[1], cv2.INTER_LINEAR, borderMode=edge))
                        else:  # every pixel of the sensor has one of the three colours
                            cover.insert(1, cv2.addWeighted(cover[0], -1.0, cover[1], -1.0, 1.0))
                    elif ch == 1:
                        warped = [cv2.remap(f, mxt, myt, cv2.INTER_CUBIC, borderMode=edge)]
                    elif shifted:
                        warped = [cv2.remap(parts[c], *at[c], cv2.INTER_CUBIC, borderMode=edge) for c in range(3)]
                    else:
                        warped = cv2.split(cv2.remap(f, mxt, myt, cv2.INTER_CUBIC, borderMode=edge))
                    t0 = self.clock("move", t0)
                    rows = slice(y0, y1)
                    with locks[hf][band]:
                        for s, wv, scalar in todo:
                            if wv is None:  # the same weight everywhere
                                for c in range(ch):
                                    cv2.scaleAdd(warped[c], scalar, s.num[c][rows, cols], dst=s.num[c][rows, cols])
                                if raw:
                                    for c in range(3):
                                        cv2.scaleAdd(cover[c], scalar, s.den[c][rows, cols], dst=s.den[c][rows, cols])
                                else:
                                    s.den[0][rows, cols] += np.float32(scalar)
                            else:
                                wvt = wv[here]
                                for c in range(ch):
                                    cv2.accumulateProduct(warped[c], wvt, s.num[c][rows, cols])
                                if raw:
                                    for c in range(3):
                                        cv2.accumulateProduct(cover[c], wvt, s.den[c][rows, cols])
                                else:
                                    cv2.accumulate(wvt, s.den[0][rows, cols])
                    t0 = self.clock("add", t0)
            t = self.src.time(i)
            for p, part in enumerate(share):
                if part > 0:
                    with counts[p][hf]:
                        s = sums[p][hf]
                        s.frames += 1
                        if t is not None:
                            s.time += part * t
                            s.time_weight += part

        for _ in each_frame([int(i) for i in np.nonzero(used)[0]], work, job, "Stacking", workers=self.workers):
            pass
        return sums


TILE_PIXELS = 131072  # about so many pixels of a frame are moved and added at once
MANY_BOXES = 12  # a frame that counts in more places than this, or in more than BOX_SHARE of the picture, is moved as a whole
BOX_SHARE = 0.7


def _strips(boxes: list[tuple[int, int, int, int]], px: list[int], py: list[int], most: int) -> list[tuple[int, int, int, int]]:
    """The boxes of cells cut across into strips of at most `most` pixels each (px, py: where each cell begins on the
    picture)."""
    out = []
    for x0, y0, x1, y1 in boxes:
        wide = max(1, px[x1] - px[x0])
        if wide * (py[y1] - py[y0]) <= most:
            out.append((x0, y0, x1, y1))
            continue
        y = y0
        while y < y1:
            end = y + 1
            while end < y1 and wide * (py[end + 1] - py[y]) <= most:
                end += 1
            out.append((x0, y, x1, end))
            y = end
    return out


def _boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes of cells (x0, y0, x1, y1) that together hold every cell of the mask and the cells around them. No two overlap. A
    frame's weight falls to nothing within one cell around the cells where it counts."""
    gy, gx = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return []
    boxes = [[max(0, x - 1), max(0, y - 1), min(gx, x + w + 1), min(gy, y + h + 1)] for x, y, w, h, _ in stats[1:].tolist()]
    again = 1 < len(boxes) <= MANY_BOXES
    while again:
        again, p = False, 0
        while p < len(boxes):
            q = p + 1
            while q < len(boxes):
                a, b = boxes[p], boxes[q]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[p] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[q]
                    again = True
                else:
                    q += 1
            p += 1
    if len(boxes) > MANY_BOXES or sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) > BOX_SHARE * gx * gy:
        return [(0, 0, gx, gy)]
    return [tuple(b) for b in boxes]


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


FAR_DARKER = 0.2  # of the bright ground: no plain on the Moon in full sunlight is as dark as this beside the bright highlands


def _has_shadow(lum: np.ndarray) -> bool:
    """Whether a part of the ground lies in full shadow, or is sky: there every pixel has the same level, so the darkest level
    is more frequent than the next ones. Dark ground is only the thin end of all that is brighter."""
    low, high = np.quantile(lum, (0.001, 0.995))
    step = 0.03 * float(high - low)
    first, second = (float(np.mean((lum > low + k * step) & (lum <= low + (k + 1) * step))) for k in (0, 1))
    return first > 0.005 and first > second


def _meta_of(rec: Recording, analysis: Analysis) -> Meta:
    """What is known about the recording, for its stack: after a meridian flip north is that of the frames that were kept."""
    over = analysis.info.get("turned_over")
    if over is None:
        return rec.meta
    meta = Meta(rec.meta)
    if meta.get_value("turned_over_s") is None:  # (nobody wrote it down: north may be that of either part)
        for name in ("north_deg", "north_end_deg"):
            if (v := meta.get(name)) is not None and v.source != "typed in":
                meta[name] = Value(v.value, "assumed")
    elif over["kept"] == "after":
        meta.after_flip()
    meta.pop("turned_over_s", None)
    return meta


def _black(image: np.ndarray, weight: np.ndarray, analysis: Analysis, size: float = 1.0) -> float | list:
    """The sky's level, for each colour. size: how many px of the recording a px of the stack is wide."""
    lum = image.mean(axis=2) if image.ndim == 3 else image
    lum = cv2.GaussianBlur(lum, (0, 0), 2)
    high = bright_level(lum, analysis.background, analysis.surface, size)
    good = weight > 0.5 * float(weight.max() or 1)
    sky = good & (lum < analysis.background + 0.08 * (high - analysis.background))
    if analysis.surface and good.any() and not _has_shadow(lum[good]):
        # sunlit ground everywhere. Its darkest part is no black: taken for it, plains without shadows became black blotches.
        # Only where one place is far darker than the rest is that a shadow, too small or too soft for its level to show
        dark = float(np.quantile(lum[good], 0.005))
        if dark > FAR_DARKER * high:
            return 0.0
        sky = good & (lum <= dark)
        return [float(np.median(image[..., c][sky])) for c in range(3)] if image.ndim == 3 else float(np.median(image[sky]))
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
    waves = {"R": 630, "G": 530, "B": 460, "IR": 800, "CH4": 889, "Ha": 656, "UV": 380}
    nm = waves.get(str(rec.meta.get_value("filter", "")), 550)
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


class _Made:
    """A stacking pass that has been made: its sums, and how to turn them into stacks."""

    def __init__(self, rec: Recording, settings: StackSettings, percents: list[float], job: Job, analysis: Analysis,
                 calibration,
                 geometry, quick: bool, workers: int | None = None) -> None:
        self.rec, self.settings, self.analysis = rec, replace(settings), analysis
        self.began = time.perf_counter()
        self.geometry = geometry if settings.derotate == "frames" else None
        run = self.run = _Run(rec, self.settings, analysis, calibration, self.geometry, quick)
        run.workers = workers
        gpu.wake(run)
        found = [enough_frames(analysis, run.half, p, settings.same_frames) for p in percents]
        self.asked, percents, plans = percents, [p for p, _ in found], [plan for _, plan in found]
        self.percents, self.plans = percents, plans
        widest = plans[int(np.argmax(percents))][0]
        refs = run.references(widest, job.part(0, 0.15))
        used_any = np.zeros(analysis.n, bool)
        for whole, cells in plans:
            used_any |= (whole > 0) if cells is None else (cells.reshape(len(cells), -1).max(1) > 0)
        self.raw = run.raw_colour(used_any & (run.half >= 0))
        part = job.part(0.15, 0.98)
        self.sums = gpu.stack_pass(run, refs, plans, self.raw, part) or run.stack_pass(refs, plans, self.raw, part)
        job.step(0.98, "Finishing")
        self.frames = max(1, sum(s.frames for s in self.sums[int(np.argmax(percents))]))
        self.finest = finest_detail(rec)
        self.seconds = round(time.perf_counter() - self.began, 2)

    def stack(self, which: int, free: bool = False, job: Job | None = None) -> Stack:
        """The stack of share number `which`. free: its sums are given up (they are large), and it is made ready: the moons
        beside the planet followed by themselves (moons.py). job: where it can be stopped (a large picture takes seconds)."""
        job = job or Job()
        job.step(0.0)
        run, rec, analysis, settings, raw = self.run, self.rec, self.analysis, self.settings, self.raw
        a, b = self.sums[which]
        if free:
            self.sums[which] = None
        k, scale, times, good = run.k, rec.meta.get_value("scale"), rec.times, analysis.good
        half_a, half_b = _divide(a.num, a.den), _divide(b.num, b.den)
        if free:  # the halves' sums become the whole's
            a.num += b.num
            a.den += b.den
            num, den = a.num, a.den
            b.num = b.den = None
        else:
            num, den = a.num + b.num, a.den + b.den
        job.step(0.3)
        image, weight = _divide(num, den), den.sum(axis=0) if den.shape[0] > 1 else den[0].copy()
        job.step(0.5)
        del num, den
        if image.shape[2] == 1:
            image, half_a, half_b = image[..., 0], half_a[..., 0], half_b[..., 0]
        tw = a.time_weight + b.time_weight
        used = replace(settings, percent=float(self.percents[which]), surface=analysis.surface, patch=run.size,
                       colour="raw" if raw else "debayer")
        left_out, notes = dict(analysis.info.get("left_out", {})), list(analysis.info.get("notes", []))
        if away := run.elsewhere + left_out.get("another place", 0):
            left_out["another place"] = away
            notes.append(f"{away:,} frame{'s show' if away > 1 else ' shows'} another place than the others "
                         f"and {'were' if away > 1 else 'was'} left out")
        if self.percents[which] > self.asked[which]:
            notes.append(f"{self.asked[which]:g} % of the frames is too few for a stack, so more were used")
        if run.card_said:
            notes.append(run.card_said)
        info = {
            "patches": int(len(run.patches)), "patches_dropped": run.dropped, "patch_off_px": getattr(run, "patch_stats", None),
            "patch": run.size, "frames_good": int(good.sum()), "left_out": left_out, "notes": notes,
            "hot_pixels": int(len(analysis.hot)), "colour": "raw" if raw else ("debayer" if run.src.bayer else "as recorded"),
            "colour_shift_px": {"red": [round(float(v), 3) for v in run.shift[0]],
                                "blue": [round(float(v), 3) for v in run.shift[2]]},
            "match": round(float(np.mean(run.match)), 3) if run.match else None,
            "bend_px": round(float(np.median(run.bend)), 3) if run.bend else None, "reach": run.reach,
            "frames_in_a": a.frames, "frames_in_b": b.frames, "noise": analysis.noise_level,
            "ms_per_frame": {name: round(v / self.frames, 3) for name, v in run.ms.items()},
            "seconds": self.seconds, "threads": threads() if run.workers is None else min(threads(), run.workers),
            "derotated": self.geometry is not None and times is not None, "graphics_card": run.card,
        }
        if analysis.info.get("turned_over"):
            info["turned_over"] = analysis.info["turned_over"]
        if analysis.info.get("cut_off"):
            info["cut_off"] = analysis.info["cut_off"]
        if analysis.info.get("impacts"):
            # (the frames may have been measured before the recording's time was corrected)
            info["impacts"] = [{**e, "time": None if times is None else float(times[e["frame"]])} for e in analysis.info["impacts"]]
        st = Stack(image=image, half_a=half_a, half_b=half_b, weight=weight,
                   time=(a.time + b.time) / tw if tw > 0 else None,
                   first=float(times[good].min()) if times is not None and good.any() else None,
                   last=float(times[good].max()) if times is not None and good.any() else None,
                   frames_used=a.frames + b.frames, frames_total=rec.n, black=0.0, scale=scale / k if scale else None,
                   outline=analysis.outline.scaled(k) if analysis.outline else None, surface=analysis.surface,
                   meta=_meta_of(rec, analysis), settings=used, info=info)
        st.black = _black(image, weight, analysis, 1 / k)
        job.step(0.7)
        signal, noise, count = band_powers(half_a, half_b, agreement_mask(st), k, self.finest)
        st.info["agreement"] = round(float(np.mean(likeness(signal, noise, count))), 4)
        st.info["finest_px"] = round(self.finest, 2)
        st.info["bands"] = {"signal": signal.tolist(), "noise": noise.tolist(), "count": count.tolist()}
        if free and not run.quick:
            follow_moons(run, self.plans[which], raw, st, job.part(0.8, 1.0))
        return st


def memory_needed(rec: Recording, settings: StackSettings, tries: int, workers: int, frames: int = 0) -> float:
    """About how many bytes stacking needs at its largest: the sums of `tries` shares of the frames, one finished stack and
    what `workers` threads hold while they move frames. frames: how many the recording has (for what is known of each)."""
    ch = 3 if (rec.bayer or rec.colour) else 1
    frame = float(rec.width * rec.height)
    out = frame * float(settings.enlarge or 1.0) ** 2
    raw = bool(rec.bayer) and settings.colour != "debayer"
    sums = tries * 2 * (ch + (3 if raw else 1)) * 4 * out
    finished = (3 * ch + 1) * 4 * out + (3 * ch + 8) * 4 * out  # the stack, and what comparing its halves holds for a moment
    strip = min(out, float(WORK_PIXELS)) * 4 * (8 + 2 * ch + (6 if raw else 0))
    worker = frame * (16 + 8 * ch) + strip
    known = frames * 800.0 * (3 + tries) + 40 * frame
    return sums + finished + workers * worker + known


def fit_in_memory(rec: Recording, settings: StackSettings, tries: int, frames: int = 0) -> tuple[int, int | None]:
    """How many shares of the frames can be tried in one pass, and how many threads may work at once (None: all), so that the
    work stays in the memory that is free. ValueError, with a sentence for the user, when not even one share on one thread
    fits."""
    free = free_memory()
    if free is None:
        each = 2 * ((3 if rec.bayer else 1) + 1) * 4 * rec.width * rec.height * float(settings.enlarge or 1.0) ** 2
        return int(max(min(tries, 2), min(tries, TRY_BYTES // each))), None
    budget, workers = MEMORY_SHARE * free, threads()
    each = memory_needed(rec, settings, 1, 0) - memory_needed(rec, settings, 0, 0)
    tries = int(max(min(tries, 2), min(tries, TRY_BYTES // each))) if each * tries > TRY_BYTES else tries
    least = min(tries, 2)
    steps = [(t, workers) for t in range(tries, least - 1, -1)] + [(least, w) for w in range(workers - 1, 1, -1)]
    steps += [(1, min(workers, 2)), (1, 1)]
    for t, w in steps:
        if memory_needed(rec, settings, t, w, frames) <= budget:
            return t, (None if w == workers else w)
    need = memory_needed(rec, settings, 1, 1, frames)
    k = float(settings.enlarge or 1.0)
    larger = f", enlarged {k:g} times," if k != 1 else ""
    raise ValueError("There is not enough free memory to stack this recording: "
                     f"its picture of {rec.width} x {rec.height} pixels{larger} "
                     f"needs about {need / 1e9:.1f} GB and {budget / 1e9:.1f} GB can be used. "
                     + ("Enlarge it less, or close other programs first." if k > 1 else "Close other programs first."))


def stack_percentages(rec: Recording, settings: StackSettings, percents: list[float], job: Job | None = None,
                      analysis: Analysis | None = None, calibration=None, geometry=None, quick: bool = False) -> list[Stack]:
    """Several stacks, of different shares of the frames, in one pass over the file. In the order of `percents`.

    quick: what costs time and shows little is left out (for `preview`). ValueError when the memory that is free does not
    hold them all."""
    job = job or Job()
    kept, workers = fit_in_memory(rec, settings, len(percents), rec.n)
    if kept < len(percents):
        raise ValueError(f"There is not enough free memory for {len(percents)} stacks of this recording at once: "
                         f"{kept} can be made.")
    if analysis is None:
        analysis = analyse(rec, settings, job.part(0, 0.2), calibration)
        job = job.part(0.2, 1)
    made = _Made(rec, settings, percents, job, analysis, calibration, geometry, quick, workers)
    out = [made.stack(k, free=True, job=job.part(0.98 + 0.02 * k / len(percents), 0.98 + 0.02 * (k + 1) / len(percents)))
           for k in range(len(percents))]
    job.step(1.0)
    return out


def shares_to_try(suggested: float, good: int) -> list[float]:
    """The shares of the frames, in percent, that are tried when none is asked for: from a quarter of the suggested one to twice
    as many. good: how many frames there are to take from."""
    s = suggested
    tries = sorted({float(np.clip(round(v), 2, 100)) for v in (s / 4, s / 2, s / 1.4, s, 1.4 * s, 2 * s)})
    return [t for t in tries if t * good / 100 >= min(20, good)] or [100.0]


def stack_recording(rec: Recording, settings: StackSettings | None = None, job: Job | None = None,
                    analysis: Analysis | None = None,
                    calibration=None, geometry=None) -> Stack:
    """One stack of a recording. With settings.percent None the share of frames is chosen: a few are tried in the same pass
    and the one whose two halves agree on the most detail is kept. A very large picture gets fewer tries and fewer threads,
    so that it stays in the memory that is free; ValueError, with a sentence for the user, when it cannot."""
    settings, job = settings or StackSettings(), job or Job()
    fit_in_memory(rec, settings, 1, rec.n)  # said before the frames are measured, not after
    if analysis is None:
        analysis = analyse(rec, settings, job.part(0, 0.2), calibration)
        job = job.part(0.2, 1)
    if settings.percent is not None:
        return stack_percentages(rec, settings, [float(settings.percent)], job, analysis, calibration, geometry)[0]
    s = analysis.suggested_percent
    tries = shares_to_try(s, analysis.good.sum())
    keep, workers = fit_in_memory(rec, settings, len(tries), rec.n)
    if keep < len(tries):  # a large picture: fewer tries, those around the suggestion
        tries = sorted(sorted(tries, key=lambda t: abs(np.log(t / max(s, 1.0))))[:keep])
    made = _Made(rec, settings, tries, job, analysis, calibration, geometry, False, workers)
    # each share's stack is made to see how well its halves agree, and let go again: only the best one is kept
    last = len(tries) + 1
    parts = [job.part(0.98 + 0.02 * k / last, 0.98 + 0.02 * (k + 1) / last) for k in range(last)]
    bands = [made.stack(k, job=parts[k]).info["bands"] for k in range(len(tries))] if len(tries) > 1 else []
    which, scores = best_of([tuple(np.array(b[k]) for k in ("signal", "noise", "count")) for b in bands]) if bands else (0, [])
    best = made.stack(which, free=True, job=parts[-1])
    if not scores:
        scores = choose([best])[1]
    best.info["percent_tried"] = {str(p): round(sc, 4) for p, sc in zip(tries, scores)}
    job.step(1.0)
    return best


def choose(stacks: list[Stack]) -> tuple[int, list[float]]:
    """Which of the stacks made by stack_percentages to keep (the one where more frames would add more blur than they take
    away noise), and each one's score."""
    return best_of([tuple(np.array(st.info["bands"][k]) for k in ("signal", "noise", "count")) for st in stacks])


COLOUR_REACH = 14  # px: red and blue are looked for this far from green at least ...
COLOUR_ARCSEC = 2.0  # ... and this far when the scale is known (at most three times as many px)
PREVIEW_FRAMES = 120  # the quick preview is made of about this many of the best frames
PREVIEW_MEASURED = 400  # ... of this many, spread over the recording, when it has not been analysed yet


def preview(rec: Recording, settings: StackSettings | None = None, job: Job | None = None, analysis: Analysis | None = None,
            calibration=None) -> Stack:
    """A first stack within a few seconds, to look at while the full one is made: about 120 of the best frames, the same
    frames for the whole picture, one round, the colours filled in the simple way, not enlarged and not derotated.

    Without an analysis every so-manyth frame is measured first, 400 in all. `info["preview"]` is True; frames_total is the
    recording's."""
    settings, job = settings or StackSettings(), job or Job()
    quick = replace(settings, rounds=1, colour="debayer", same_frames=True, enlarge=1.0, derotate="off")
    source = rec
    if analysis is None:
        every = -(-rec.n // PREVIEW_MEASURED)
        if every > 1:
            source = Some(rec, np.arange(0, rec.n, every))
        analysis = analyse(source, quick, job.part(0, 0.4), calibration)
        job = job.part(0.4, 1)
    good = max(1, int(analysis.good.sum()))
    quick.percent = float(np.clip(100.0 * PREVIEW_FRAMES / good, 100.0 / good, 100.0))
    stack = stack_percentages(source, quick, [quick.percent], job, analysis, calibration, quick=True)[0]
    stack.frames_total = rec.n
    stack.info["preview"] = True
    return stack

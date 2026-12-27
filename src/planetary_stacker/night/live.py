"""X5: a picture of the recording that is being made right now, while the imager writes it.

    live("D:/captures", on_picture=show)             # goes from recording to recording until job.stop()

The imager comes first. Its file is opened only to be read, in a way that lets it be renamed or deleted at any moment, and only
for the short time a few frames are read. The work is done on two threads that give way to everything else on the computer, and
for at most a part of the time: when frames come faster than that allows, fewer of them are looked at.

It is a quick picture, not the result: whole frames are moved, not patches of them, and every frame is read once only. The
finished recording is stacked properly by the batch.

How it keeps "the best so far" without reading anything again: the sharper frames of every few seconds are added up on their
own, in a sharper and a less sharp group. A picture is the sharpest of these groups together."""
from __future__ import annotations

import contextlib
import os
import struct
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..core.align import peak
from ..core.frames import Source, band, noise_gain
from ..io.names import object_of
from ..jobs import Job
from ..model import FinishSettings, Meta, Picture, Stack
from .items import body_name, plural
from .scan import PART
from .watch import _being_written

EVERY_S = 2.0  # between two looks at the growing file
PICTURE_S = 10.0  # between two pictures, at least
SHARE = 0.5  # so much of the time one thread takes in frames, at most
REST = 2.0  # after a picture the finishing thread rests this many times as long as the picture took
BLOCK = 8 << 20  # bytes read at once
HOLD = 96 << 20  # bytes of frames in memory at once
LARGE = 1.5e6  # frames of more pixels than this are taken in at half size, of four times as many at a quarter
KEEP = 0.25  # the share of the frames that a picture is made of
TAKE = 0.36  # the share that is added up in case it is among the best: half of it in the sharper group
HALF_FROM = 300  # frames of at least so many pixels across are measured at half size: four times as quick, and as good
FEW = 60  # ... but at least so many frames
GROUPS = 300 << 20  # bytes for the groups of added-up frames
SIDE = 256  # the area that is matched is about this large
REACH = 3  # ... within so many pixels of the first guess
MATCH = 0.2  # a match below this says nothing
SILENT_S = 12.0  # a file nobody has written to for so long is not being recorded any more
SILENT_PART_S = 60.0  # ... the imager's own, which gets another name at the end: only when the imager has crashed
AWAY = 0.3  # a surface that has drifted further than this share of the picture gets a new picture
AGE_S = {"jupiter": 180.0, "saturn": 360.0, "mars": 480.0}  # older frames are left out: the planet has turned since
SURFACES = ("moon", "sun")
TREND_S = 10.0  # the air "now" is that of so many seconds, compared with three times as long before
CHANGE = 0.08  # so much sharper or less sharp is a change


@dataclass
class LivePicture:
    """What `live` hands over. `image` is None when there is nothing to show; `words` always says how it is going."""

    recording: Path  # the growing file; when `ended`, the finished recording with its own name (if there is one)
    number: int  # the how manieth recording since `live` began: 1, 2, ...
    object: str | None = None
    picture: Picture | None = None  # as from any finisher
    stack: Stack | None = None  # what it was made of (the planet and a little around it)
    frames: int = 0  # in the file
    seen: int = 0  # looked at
    used: int = 0  # in the picture
    fps: float | None = None  # how fast the file grows
    late_s: float = 0.0  # how old the newest frame that the picture knows about is
    air: float | None = None  # how sharp the last frames are: 1 = as sharp as the best ones since `live` began
    trend: int = 0  # +1 the air is getting better, -1 worse, 0 neither
    curve: list = field(default_factory=list)  # for a graph: (seconds since the recording began, sharpness 0..1 as `air`)
    words: str = ""
    ended: bool = False  # the last picture of this recording
    kept: bool = True  # False: the recording was thrown away or broken off

    @property
    def image(self) -> np.ndarray | None:
        return None if self.picture is None else self.picture.image


# --- reading a file that somebody else is writing -----------------------------------------------------------------------------


def open_shared(path: str | os.PathLike):
    """Open for reading so that others can go on writing, and can rename or delete the file meanwhile.

    On Windows a file opened in the usual way cannot be renamed until it is closed, and that is what the imager does with its
    file when a recording ends."""
    if os.name != "nt":
        return open(path, "rb", buffering=0)
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                              wintypes.HANDLE]
    read, share_all, existing = 0x80000000, 0x1 | 0x2 | 0x4, 3
    h = k.CreateFileW(str(path), read, share_all, None, existing, 0, None)
    if h is None or h == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY), "rb", buffering=0)


class GrowingSer:
    """A .ser that is being written. `look()` finds out how many whole frames it has; `raw(i)` reads one. Between two calls the
    file is not open. Has what core.frames.Source needs of a recording."""

    def __init__(self, path: str | os.PathLike) -> None:
        from planetary_imager.imaging.ser import COLOR_NAMES, HEADER_FMT, HEADER_SIZE
        self.path, self._fmt, self.head_bytes = Path(path), HEADER_FMT, HEADER_SIZE
        self.n = 0
        self.log, self.times, self.meta = None, None, Meta()
        with open_shared(self.path) as f:
            h = self._header(f)
        if h[0] != b"LUCAM-RECORDER" or not (0 < h[4] < 65536 and 0 < h[5] < 65536) or not 1 <= h[6] <= 16:
            raise ValueError("This is not a recording in the SER format")
        name = COLOR_NAMES.get(h[2], "MONO")
        self.width, self.height, self.bits = h[4], h[5], h[6]
        self.colour, self.swap = name in ("RGB", "BGR"), name == "BGR"
        self.bayer = name if name in ("RGGB", "GRBG", "GBRG", "BGGR") else None
        self.dtype = np.dtype(np.uint8 if self.bits <= 8 else "<u2")
        self.shape = (self.height, self.width, 3) if self.colour else (self.height, self.width)
        self.frame_bytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.full = 255.0 if self.bits <= 8 else 65535.0  # (the imager shifts 10..14 bits up; see also low_bits)
        self.camera = h[8].rstrip(b"\0 ").decode(errors="replace")
        self.stamp = h[12]  # when it began, as written in the file: the same after the renaming
        self.size, self.complete = 0, False

    def _header(self, f) -> tuple:
        b = f.read(self.head_bytes)
        if len(b) < self.head_bytes:
            raise ValueError("The recording has not begun yet")
        return struct.unpack(self._fmt, b)

    def look(self) -> int:
        """How many whole frames there are now. Raises OSError when the file is gone (renamed or deleted)."""
        with open_shared(self.path) as f:
            h, self.size = self._header(f), f.seek(0, os.SEEK_END)
        self.stamp = h[12]
        there, said = max(0, self.size - self.head_bytes) // self.frame_bytes, h[7]
        # The imager keeps the number in the header up to date to a second. Others write it at the end, when also the frames'
        # times follow the frames, which must not be taken for one more frame.
        self.complete = said > 0 and self.size == self.head_bytes + said * (self.frame_bytes + 8)
        behind = there - said
        n = said if 0 < said <= there and (self.complete or said > self.n or behind * self.frame_bytes <= 8 * there) else there
        self.n = max(self.n, min(n, there))
        return self.n

    def raw(self, i: int) -> np.ndarray:
        return self.read([i])[0]

    def read(self, wanted) -> list[np.ndarray]:
        """These frames, in rising order. Those that cannot be read (any more) are left out."""
        out = []
        with open_shared(self.path) as f:
            for i in wanted:
                f.seek(self.head_bytes + int(i) * self.frame_bytes)
                b = bytearray(self.frame_bytes)
                view, got = memoryview(b), 0
                while got < len(b) and (k := f.readinto(view[got:got + BLOCK])):
                    got += k
                if got < len(b):
                    break
                a = np.frombuffer(b, self.dtype).reshape(self.shape)
                out.append(a[..., ::-1] if self.swap else a)
        return out

    def low_bits(self, frames: list[np.ndarray]) -> None:
        """Other programs leave the camera's 10 to 14 bits as they are: what full scale is follows from the first frames."""
        if self.dtype != np.uint8 and self.bits < 16 and frames and max(int(a.max()) for a in frames) < 1 << self.bits:
            self.full = float((1 << self.bits) - 1)


def _renamed(g: GrowingSer) -> Path | None:
    """The finished recording that the growing file has become: the one in the same folder that began at the same moment."""
    try:
        near = [p for p in g.path.parent.iterdir() if p.suffix.lower() == ".ser"]
    except OSError:
        return None
    found = []
    for p in sorted(near, key=_mtime, reverse=True)[:20]:
        try:
            o = GrowingSer(p)
        except (OSError, ValueError):
            continue
        # (a file that was never looked at after its first second still has the moment it was opened, not of its first frame)
        apart = abs(o.stamp - g.stamp) / 1e7
        if apart < 3 and (o.width, o.height, o.bayer, o.colour) == (g.width, g.height, g.bayer, g.colour):
            found.append((apart, p))
    return min(found)[1] if found else None


def _mtime(p: Path) -> float:
    try:
        return os.stat(p).st_mtime
    except OSError:
        return 0.0


class _Finder:
    """Which file grows? Looks through the folder now and then, more rarely when that takes long."""

    def __init__(self, where: Path) -> None:
        self.where, self.done, self._next = where, {}, 0.0
        self._sizes: dict[Path, int] = {}

    def __call__(self) -> Path | None:
        t = time.monotonic()
        if t < self._next:
            return None
        found = []
        for p in ([self.where] if self.where.is_file() else _being_written(self.where)):
            try:
                st = os.stat(p)
            except OSError:
                continue
            before = self.done.get(p, self._sizes.get(p))
            self._sizes[p] = st.st_size
            if p in self.done and st.st_size <= self.done[p]:
                continue
            fresh = time.time() - st.st_mtime < SILENT_S
            if (st.st_size > before if before is not None else fresh) or (self.where == p and p not in self.done):
                found.append((p.name.lower().endswith(PART), st.st_mtime, p))
        self._next = time.monotonic() + max(1.0, 30 * (time.monotonic() - t))
        return max(found)[2] if found else None


# --- frames to a picture ------------------------------------------------------------------------------------------------------


@dataclass
class _Group:
    """Some frames of about the same sharpness, added up; every other half second goes to the other half."""

    quality: float
    time: float  # when they were taken in
    halves: list  # two sums
    weights: list  # two: how many frames each pixel has
    frames: int


@dataclass
class _Seen:
    """One frame, measured."""

    raw: np.ndarray
    lum: np.ndarray  # small, see LiveStack.q
    quality: float
    x: float  # how far it is moved against the reference, roughly, in pixels of `lum`
    y: float
    half: int


class LiveStack:
    """The running stack of one recording.

    Three sizes: the frame's own; the stack's, `f` times smaller (1 but for large frames); and that of the small pictures on
    which frames are measured and matched, another `q` times smaller."""

    def __init__(self, g: GrowingSer, body: str | None, scale: float | None = None) -> None:
        self.g, self.body, self.scale = g, body, scale
        px = g.width * g.height
        self.f = 1 if px <= LARGE else 2 if px <= 4 * LARGE else 4
        self.source = Source(g)
        self.h, self.w = g.height // self.f, g.width // self.f
        self.q = 2 if min(self.h, self.w) >= HALF_FROM else 1
        self.mh, self.mw = self.h // self.q, self.w // self.q
        self.surface: bool | None = None if body is None else body in SURFACES  # (None: the first frame tells)
        self.groups: list[_Group] = []
        self.area: tuple[int, int, int, int] | None = None  # the part of the reference picture that is stacked
        self.anchor = self.small = None  # the reference's detail inside `box`, and a very small picture of all of it
        self.box: tuple[int, int, int, int] | None = None  # the part of it that is matched, in small pixels
        self.bf = 1  # ... at another so many times smaller size
        self.centre = (0.0, 0.0)
        self.seen = self.turns = 0
        self.raw_colour = bool(g.bayer) and self.f * self.q == 1  # (else every small pixel is a whole pattern)
        self.gain = noise_gain(self.raw_colour, 1.2, 11)
        self.restarts = 0
        self.last_shift = (0.0, 0.0)

    # ---------------------------------------------------------------- one frame
    def lum(self, raw: np.ndarray) -> np.ndarray:
        """Its brightness, 1 = full scale, as a small picture."""
        k = self.f * self.q
        if k == 1:
            return self.source.luma(raw)
        up = 65535 // int(self.g.full)
        if up > 1:  # (so that the averages of whole numbers are not rounded away)
            raw = cv2.multiply(raw, float(up), dtype=cv2.CV_16U)
        if raw.ndim == 3:
            raw = cv2.transform(raw, np.full((1, 3), 1 / 3, np.float32))
        a = cv2.resize(raw[:self.mh * k, :self.mw * k], (self.mw, self.mh), interpolation=cv2.INTER_AREA)
        return np.multiply(a, np.float32(1 / (up * self.g.full)), dtype=np.float32)

    def _cut(self, raw: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """A part of the frame as a picture (float32, red, green, blue), given in the stack's pixels."""
        f = self.f
        part = raw[y0 * f:y1 * f, x0 * f:x1 * f]
        if f == 1 or raw.ndim == 3 or not self.g.bayer:
            if f > 1:
                part = cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            return self.source.planes(np.ascontiguousarray(part))
        layers = {"R": [], "G": [], "B": []}
        for k, name in enumerate(self.g.bayer):  # every colour from its own pixels only
            layers[name].append(part[k // 2::2, k % 2::2].astype(np.float32))
        out = cv2.merge([sum(v) / len(v) for v in (layers["R"], layers["G"], layers["B"])])
        if f > 2:
            out = cv2.resize(out, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        return out * np.float32(1 / self.g.full)

    def measure(self, raw: np.ndarray, half: int) -> _Seen | None:
        """How sharp a frame is and where it is; None when nothing is on it, or the planet is cut off."""
        lum = self.lum(raw)
        h, w = lum.shape
        k = max(1, -(-max(h, w) // 160))
        small = cv2.resize(lum[:h // k * k, :w // k * k], (w // k, h // k), interpolation=cv2.INTER_AREA)
        flat = np.sort(small, axis=None)
        lo, hi = float(flat[int(0.05 * flat.size)]), float(flat[int(0.995 * (flat.size - 1))])
        span = hi - lo
        if span < 0.004:
            return None
        lit = small > lo + 0.25 * span
        if self.surface is None:
            rim = np.concatenate([lit[0], lit[-1], lit[:, 0], lit[:, -1]])
            self.surface = bool(rim.mean() > 0.1)
        if self.surface:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            n, _, stats, _ = cv2.connectedComponentsWithStats(lit.astype(np.uint8), connectivity=8)
            if n < 2:
                return None
            sx, sy, sw, sh = (int(v) for v in stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4])
            if sx <= 0 or sy <= 0 or sx + sw >= small.shape[1] or sy + sh >= small.shape[0]:
                return None
            x0, y0 = max(0, (sx - 2) * k), max(0, (sy - 2) * k)
            x1, y1 = min(w, (sx + sw + 2) * k), min(h, (sy + sh + 2) * k)
        part = lum[y0:y1, x0:x1]
        g1 = cv2.GaussianBlur(part, (0, 0), 1.2)
        wide = cv2.blur(g1, (11, 11), borderType=cv2.BORDER_REFLECT_101)
        inside = (wide > lo + 0.4 * span).astype(np.uint8)
        area = cv2.countNonZero(inside)
        if area < 30:
            return None
        bright = cv2.mean(wide, inside)[0] - lo
        energy = float(cv2.norm(g1, wide, cv2.NORM_L2, mask=inside)) ** 2 / area
        fine = part[1:-1:2, 1:-1:2] - 0.5 * (part[1:-1:2, :-2:2] + part[1:-1:2, 2::2])  # what neighbours do not share
        noise = float(np.median(np.abs(fine[inside[1:-1:2, 1:-1:2] > 0]))) / 0.6745 / 1.5 ** 0.5
        if self.raw_colour:
            noise *= 2.0  # (neighbours share much of their noise there: see core.frames.Source.luma)
        quality = max(energy - self.gain * noise ** 2, 0.0) ** 0.5 / bright
        if self.surface:
            x, y = self.last_shift
            if self.small is not None:
                if small.shape != self.small.shape:
                    return None
                (dx, dy), _ = cv2.phaseCorrelate(self.small, small, cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F))
                x, y = dx * k, dy * k
        else:
            m = cv2.moments(cv2.threshold(wide, lo + 0.25 * span, 0, cv2.THRESH_TOZERO)[1])
            x, y = x0 + m["m10"] / m["m00"] - self.centre[0], y0 + m["m01"] / m["m00"] - self.centre[1]
        return _Seen(raw, lum, quality, x, y, half)

    def _match(self, lum: np.ndarray, x: float, y: float) -> tuple[float, float]:
        """A better place, from the detail in self.box; the first guess when the detail cannot be found again."""
        x0, y0, x1, y1 = self.box
        f, r = self.bf, REACH * self.bf
        nx, ny = round(x), round(y)
        a, b, c, d = x0 + nx - r, y0 + ny - r, x1 + nx + r, y1 + ny + r
        if a < 0 or b < 0 or c > self.mw or d > self.mh:
            return x, y
        res = cv2.matchTemplate(_detail(lum, a, b, c, d, f), self.anchor, cv2.TM_CCOEFF_NORMED)
        px, py, good, inside = peak(res)
        if not inside or good < MATCH:
            return x, y
        return nx + (px - REACH) * f, ny + (py - REACH) * f

    # ---------------------------------------------------------------- the reference
    def _begin(self, seen: list[_Seen]) -> None:
        """The first frames: which one the others are laid on, what part of the picture is matched, and what part is stacked."""
        best, q = max(seen, key=lambda s: s.quality), self.q
        lum, (h, w) = best.lum, best.lum.shape
        if self.surface:
            self.area = (0, 0, self.w, self.h)
            k = max(1, -(-max(h, w) // 160))
            self.small = cv2.resize(lum[:h // k * k, :w // k * k], (w // k, h // k), interpolation=cv2.INTER_AREA)
            side = min(SIDE, h // 2, w // 2) // 2 * 2
            e = cv2.blur(band(lum, 1.5, 31) ** 2, (side, side))
            my, mx = max(side // 2 + 1, h // 5), max(side // 2 + 1, w // 5)
            _, _, _, (cx, cy) = cv2.minMaxLoc(e[my:h - my, mx:w - mx])  # where most is to be seen
            cx, cy = cx + mx, cy + my
            self.box, self.bf = (cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2), 1
        else:
            self.centre = (best.x, best.y)
            for s in seen:
                s.x, s.y = s.x - self.centre[0], s.y - self.centre[1]
            g = cv2.GaussianBlur(lum, (0, 0), 3 / q)
            lo, hi = float(np.quantile(g[::4, ::4], 0.2)), float(g.max())
            ys, xs = np.nonzero(g > lo + 0.1 * (hi - lo))
            near = max(6, int(0.05 * max(np.ptp(xs), np.ptp(ys))))
            x0, y0 = max(0, int(xs.min()) - near), max(0, int(ys.min()) - near)
            x1, y1 = min(w, int(xs.max()) + near), min(h, int(ys.max()) + near)
            m = int(0.2 * max(x1 - x0, y1 - y0)) + 12
            self.area = (q * (x0 - m), q * (y0 - m), q * (x1 + m), q * (y1 + m))
            self.bf = f = max(1, round(max(x1 - x0, y1 - y0) / SIDE))
            self.box = (x0, y0, x0 + (x1 - x0) // f * f, y0 + (y1 - y0) // f * f)
        self.anchor = _detail(lum, *self.box, self.bf)

    # ---------------------------------------------------------------- many frames
    def take(self, raws: list[np.ndarray], fps: float | None, pause: Callable[[], None] = lambda: None) -> list[float]:
        """Take in some frames that follow each other. Gives how sharp each was. pause() is called between two frames."""
        run = max(1, round((fps or 60) / 2 * len(raws) / max(len(raws), (fps or 60) * EVERY_S)))
        seen = []
        for k, raw in enumerate(raws):
            s = self.measure(raw, (k // run + self.turns) % 2)
            if s is not None:
                seen.append(s)
            pause()
        self.turns += 1
        self.seen += len(raws)
        if not seen:
            return []
        if self.area is None:
            self._begin(seen)
            if self.surface:  # only now there is something to compare them with
                seen = [again for s in seen if (again := self.measure(s.raw, s.half)) is not None]
        x, y = float(np.median([s.x for s in seen])), float(np.median([s.y for s in seen]))
        if self.surface:
            self.last_shift = x, y
            if abs(x) > AWAY * self.mw or abs(y) > AWAY * self.mh:  # hardly anything of the old picture is in view any more
                self.groups, self.area, self.anchor, self.small, self.last_shift = [], None, None, None, (0.0, 0.0)
                self.restarts += 1
                return [s.quality for s in seen]
        seen.sort(key=lambda s: -s.quality)
        now, half = time.monotonic(), max(1, round(TAKE / 2 * len(seen)))
        for part in (seen[:half], seen[half:2 * half]):
            if part:
                self._add(part, now, pause)
        self._tidy(now)
        return [s.quality for s in seen]

    def _add(self, frames: list[_Seen], now: float, pause) -> None:
        x0, y0, x1, y1 = self.area
        h, w = y1 - y0, x1 - x0
        shape = (h, w, 3) if self.source.channels == 3 else (h, w)
        g = _Group(float(np.mean([s.quality for s in frames])), now, [np.zeros(shape, np.float32) for _ in range(2)],
                   [np.zeros((h, w), np.float32) for _ in range(2)], len(frames))
        for s in frames:
            x, y = (self.q * v for v in self._match(s.lum, s.x, s.y))
            # the part of the frame that is wanted, and two pixels around it
            a, b = max(0, int(np.floor(x0 + x)) - 2) // 2 * 2, max(0, int(np.floor(y0 + y)) - 2) // 2 * 2
            c, d = min(self.w, int(np.ceil(x1 + x)) + 3), min(self.h, int(np.ceil(y1 + y)) + 3)
            if c - a < 8 or d - b < 8:
                continue
            pic = self._cut(s.raw, a, b, c, d)
            sx, sy = x0 + x - a, y0 + y - b
            nx, ny = int(np.floor(sx)), int(np.floor(sy))
            moved = cv2.sepFilter2D(pic, -1, _between(sx - nx), _between(sy - ny), anchor=(1, 1),
                                    borderType=cv2.BORDER_REPLICATE)
            # pixel (i, j) of the stack is pixel (i + nx, j + ny) of `moved`, where the frame has it
            i0, i1 = max(0, 1 - nx), min(w, pic.shape[1] - 2 - nx)
            j0, j1 = max(0, 1 - ny), min(h, pic.shape[0] - 2 - ny)
            if i1 <= i0 or j1 <= j0:
                continue
            part = g.halves[s.half][j0:j1, i0:i1]
            cv2.add(part, moved[j0 + ny:j1 + ny, i0 + nx:i1 + nx], dst=part)
            g.weights[s.half][j0:j1, i0:i1] += 1
            pause()
        self.groups.append(g)

    def _tidy(self, now: float) -> None:
        """Old groups go when the planet has turned since; when there are too many the two most alike are put together."""
        age = AGE_S.get(self.body or "")
        if age is not None:
            self.groups = [g for g in self.groups if now - g.time <= age]
        if not self.groups:
            return
        most = max(8, GROUPS // sum(a.nbytes for a in (*self.groups[0].halves, *self.groups[0].weights)))
        while len(self.groups) > most:
            self.groups.sort(key=lambda g: -g.quality)
            q = np.array([g.quality for g in self.groups])
            k = int(np.argmin((q[:-1] - q[1:]) / np.maximum(q[1:], 1e-9)))
            a, b = self.groups[k], self.groups.pop(k + 1)
            n = a.frames + b.frames
            for i in range(2):
                a.halves[i] += b.halves[i]
                a.weights[i] += b.weights[i]
            a.quality, a.time = ((u * a.frames + v * b.frames) / n for u, v in ((a.quality, b.quality), (a.time, b.time)))
            a.frames = n

    def stack(self) -> Stack | None:
        """The sharpest frames so far as a stack; None while there are none. The groups are only read: it may be used by another
        thread afterwards."""
        have = sum(g.frames for g in self.groups)
        if not have:
            return None
        want = max(FEW, KEEP / TAKE * have)
        halves, weights, used = None, None, 0
        for g in sorted(self.groups, key=lambda g: -g.quality):
            if used >= want and min(float(v.max()) for v in weights) > 0:
                break
            if halves is None:
                halves, weights = [a.copy() for a in g.halves], [a.copy() for a in g.weights]
            else:
                for i in range(2):
                    halves[i] += g.halves[i]
                    weights[i] += g.weights[i]
            used += g.frames
        both = weights[0] + weights[1]
        if min(float(v.max()) for v in weights) <= 0:  # so few frames that all are in one half
            halves, weights = [halves[0] + halves[1]] * 2, [both] * 2
        # an even rim: only where a good part of the frames of both halves are
        on = (weights[0] >= 0.3 * weights[0].max()) & (weights[1] >= 0.3 * weights[1].max())
        ys, xs = np.nonzero(on.any(1))[0], np.nonzero(on.any(0))[0]
        if len(ys) < 16 or len(xs) < 16:
            return None
        cut = (slice(int(ys[0]), int(ys[-1]) + 1), slice(int(xs[0]), int(xs[-1]) + 1))

        def mean(total: np.ndarray, weight: np.ndarray) -> np.ndarray:
            v = np.maximum(weight[cut], 1)
            return total[cut] / (v if total.ndim == 2 else v[..., None])

        a, b = mean(halves[0], weights[0]), mean(halves[1], weights[1])
        img = a if halves[0] is halves[1] else mean(halves[0] + halves[1], both)
        meta = Meta(self.g.meta)
        meta.put("object", self.body, "file")
        scale = self.scale * self.f if self.scale else None
        meta.put("scale", scale, "file")
        st = Stack(img, a, b, np.maximum(both[cut], 1), time=time.time(), frames_used=used, frames_total=self.seen, scale=scale,
                   surface=bool(self.surface), meta=meta)
        self._better_reference(img, self.area[0] + cut[1].start, self.area[1] + cut[0].start)
        return st

    def _better_reference(self, img: np.ndarray, x0: int, y0: int) -> None:
        """The stack takes the place of the single frame that the others are laid on: it has less noise, and is in the same
        place. x0, y0: where in the reference picture its first pixel is."""
        lum = img.mean(axis=2) if img.ndim == 3 else img
        a, b, c, d = (self.q * v - o for v, o in zip(self.box, (x0, y0, x0, y0)))
        if a >= 0 and b >= 0 and c <= lum.shape[1] and d <= lum.shape[0]:
            self.anchor = _detail(lum, a, b, c, d, self.q * self.bf)


def _detail(lum: np.ndarray, x0: int, y0: int, x1: int, y1: int, f: int) -> np.ndarray:
    """The detail in a part of a picture, f times smaller; made on a little more than the part so that its edges are right."""
    h, w = lum.shape
    a, b = min(16, x0 // f), min(16, y0 // f)
    c, d = min(16, (w - x1) // f), min(16, (h - y1) // f)
    part = lum[y0 - b * f:y1 + d * f, x0 - a * f:x1 + c * f]
    if f > 1:
        part = cv2.resize(part, (part.shape[1] // f, part.shape[0] // f), interpolation=cv2.INTER_AREA)
    e = band(part, 1.2, 31)
    return e[b:e.shape[0] - d, a:e.shape[1] - c]


def _between(t: float) -> np.ndarray:
    """What the four pixels at -1, 0, 1, 2 count for a value at t (0..1), so that detail stays sharp: Keys 1981, "Cubic
    convolution interpolation for digital image processing". """
    w = -t * (1 - t) ** 2, 2 - 5 * t ** 2 + 3 * t ** 3, t * (1 + 4 * t - 3 * t ** 2), -t ** 2 * (1 - t)
    return np.array(w, np.float32) / 2


# --- how the air is -----------------------------------------------------------------------------------------------------------


class Air:
    """How sharp the frames are, over time."""

    def __init__(self) -> None:
        self.points: list[tuple[float, float]] = []  # seconds, middle sharpness of the frames of one look
        self.best = 0.0  # over all recordings of the same object with frames of the same size

    def add(self, t: float, quality: list[float]) -> None:
        if quality:
            self.points.append((t, float(np.median(quality))))
            last = [q for u, q in self.points if u > t - TREND_S / 2]
            self.best = max(self.best, float(np.median(last)))

    def _mean(self, lo: float, hi: float) -> float | None:
        v = [q for t, q in self.points if lo < t <= hi]
        return float(np.mean(v)) if v else None

    @property
    def now(self) -> float | None:
        """0..1: the last frames against the best ones."""
        if not self.points or self.best <= 0:
            return None
        t = self.points[-1][0]
        return min(1.0, self._mean(t - TREND_S / 2, t) / self.best)

    @property
    def change(self) -> float:
        """The last 10 seconds against the half minute before: 0.1 = a tenth sharper."""
        if not self.points:
            return 0.0
        t = self.points[-1][0]
        new, old = self._mean(t - TREND_S, t), self._mean(t - 4 * TREND_S, t - TREND_S)
        return new / old - 1 if new and old else 0.0

    @property
    def trend(self) -> int:
        return 1 if self.change > CHANGE else -1 if self.change < -CHANGE else 0

    def words(self) -> str:
        now, trend = self.now, self.trend
        if now is None:
            return ""
        level = "the last frames are as sharp as the best ones" if now > 0.93 else \
            f"the last frames have {100 * now:.0f} % of the sharpness of the best ones"
        return {1: "The air is getting better: ", -1: "The air is getting worse: ", 0: "The air is steady: "}[trend] + level

    def curve(self) -> list[tuple[float, float]]:
        t0 = self.points[0][0] if self.points else 0.0
        return [(round(t - t0, 1), round(min(1.0, q / self.best), 3)) for t, q in self.points] if self.best > 0 else []


# --- the whole of it ----------------------------------------------------------------------------------------------------------


def _give_way() -> None:
    """For a thread of ours: everything else on the computer goes first."""
    cv2.setNumThreads(1)
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentThread.restype = ctypes.c_void_p
            k.SetThreadPriority(ctypes.c_void_p(k.GetCurrentThread()), -2)  # THREAD_PRIORITY_LOWEST
        elif hasattr(os, "setpriority") and hasattr(threading, "get_native_id"):
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except (OSError, AttributeError):
        pass  # (it works without, too)


def _earlier(g: GrowingSer) -> Meta:
    """What the newest finished recording beside it says about telescope and camera; the growing one has no .txt yet."""
    from .quick import read_item
    out = Meta()
    try:
        near = sorted((p for p in g.path.parent.glob("*.txt") if p.with_suffix(".ser").exists()), key=_mtime, reverse=True)
        for t in near[:3]:
            i = read_item(t.with_suffix(".ser"), t.stem, [p.name for p in g.path.parents][:3])
            if i.shape and tuple(i.shape[:2]) == (g.height, g.width):
                for k in ("object", "target", "camera", "telescope", "scale", "aperture_mm", "obstruction", "focal_mm"):
                    if k in i.meta:
                        out[k] = i.meta[k]
                if i.object:
                    out.put("object", i.object, "file")
                return out
    except OSError:
        pass
    return out


def _object_from(path: Path) -> str | None:
    return next((o for o in (object_of(p.name) for p in list(path.parents)[:3]) if o), None)


class _Recording:
    """Everything about the recording that is growing now."""

    def __init__(self, path: Path, number: int, airs: dict, settings: FinishSettings | None, store) -> None:
        self.g = g = GrowingSer(path)
        self.number, self.path = number, path
        g.meta = _earlier(g)
        self.body = _object_from(path) or g.meta.get_value("object")
        if self.body:
            g.meta.put("object", self.body, "file")
        self.live = LiveStack(g, self.body, g.meta.get_value("scale"))
        key = (self.body, g.width, g.height)
        self.air: Air = airs.setdefault(key, Air())
        self.air.points = []  # (the best of the earlier recordings stays)
        self.settings = settings or self._recipe(store)
        self.done = 0
        self.cost = 0.02  # seconds a frame takes, with the rests
        self.t0 = self.grew = time.monotonic()
        self.fps: float | None = None
        self._sizes: list[tuple[float, int]] = []
        self.newest = time.monotonic()  # when the newest frame in the picture being made was seen in the file
        self.next_stack: Stack | None = None
        self.job = Job()  # stops what the two threads are doing

    def _recipe(self, store) -> FinishSettings:
        from ..finish.recipe import built_in
        from ..pipeline import object_key
        m = self.g.meta
        key = object_key(m, self.g.path.parent.name) or self.body
        return (built_in(key) if store is None else store.best(key, m.get_value("telescope"), m.get_value("camera"))).finish

    def look(self) -> int:
        n, t = self.g.look(), time.monotonic()
        if not self._sizes or self._sizes[-1][1] != n:
            self.grew = t
            self._sizes = [*self._sizes, (t, n)][-8:]
            (t1, n1), (t2, n2) = self._sizes[0], self._sizes[-1]
            if t2 - t1 > 0.8:
                self.fps = (n2 - n1) / (t2 - t1)
        return n

    def choose(self, seconds: float) -> np.ndarray:
        """Which of the new frames are looked at: all, or as many as can be done in that time, evenly spread."""
        n = self.g.n
        most = max(8, min(int(seconds / self.cost), HOLD // self.g.frame_bytes))
        if n - self.done <= most:
            return np.arange(self.done, n)
        return np.unique(np.linspace(self.done, n - 1, most).round().astype(np.int64))

    def work(self, wanted: np.ndarray, share: float) -> None:
        """On the first thread: read and take in these frames, resting after every bit of work."""
        t0, last = time.perf_counter(), time.thread_time()

        def pause() -> None:
            nonlocal last
            self.job.step(0.0)
            busy = time.thread_time() - last  # (the processor's time: waiting for others who go first is no work)
            if busy > 0.015:
                time.sleep(busy * (1 / share - 1))
                last += busy

        raws = self.g.read(wanted)
        if raws and self.live.seen == 0:
            self.g.low_bits(raws)
        self.air.add(time.monotonic(), self.live.take(raws, self.fps, pause))
        if raws:
            self.cost = 0.5 * self.cost + 0.5 * (time.perf_counter() - t0) / len(raws)

    def finish(self) -> tuple[Stack | None, Picture | None, str]:
        """On the second thread: the stack as it is made into a picture."""
        from ..finish.which import finisher_for
        st = self.next_stack
        if st is None:
            return None, None, "Nothing to stack in the frames so far: too dark, empty, or the planet is cut off"
        try:
            return st, finisher_for(st).finish(self.settings, self.job), ""
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as e:
            return st, None, f"No picture of these frames yet: {e}"

    def tell(self, st: Stack | None, pic: Picture | None, trouble: str, newest: float, ended: bool = False,
             name: Path | None = None) -> LivePicture:
        n, live = self.g.n, self.live
        words = trouble or self.air.words()
        if ended:
            words = ("The recording was broken off or thrown away" if self.path.parent.exists() else
                     f"{self.path.parent} is not there any more: was the disk taken out?") if name is None else \
                f"The recording is finished: {plural(n, 'frame')}. The best {st.frames_used if st else 0} are in this picture"
        return LivePicture(name or self.path, self.number, self.body, pic, st, n, live.seen, st.frames_used if st else 0,
                           self.fps, max(0.0, time.monotonic() - newest), self.air.now, self.air.trend, self.air.curve(), words,
                           ended, name is not None or not ended)


def live(where: str | Path, job: Job | None = None, on_picture: Callable[[LivePicture], None] | None = None, *,
         every: float = EVERY_S, picture_every: float = PICTURE_S, share: float = SHARE,
         settings: FinishSettings | None = None, store=None) -> int:
    """Show the recording that is being made in this folder (or this one file) as a stack that gets better and better.

    Runs until `job.stop()` (raises jobs.Stopped, as every long function); for a single file until it is finished. on_picture
    gets a LivePicture every ~10 seconds, and one with `ended` at the end of each recording; it is called on the thread `live`
    runs on. every: seconds between two looks at the file. picture_every: seconds between two pictures, at least. share: how
    much of the time one thread may take in frames, 0..1. settings: how to finish; None: by the recipe for the object.
    Returns the number of recordings that were shown."""
    where, job = Path(where), job or Job()
    show = on_picture or (lambda _: None)
    finder, airs, number = _Finder(where), {}, 0
    before = cv2.getNumThreads()
    r: _Recording | None = None
    with (ThreadPoolExecutor(1, "live frames", _give_way) as frames,
          ThreadPoolExecutor(1, "live picture", _give_way) as pictures):
        try:
            while True:
                path = finder()
                if path is None:
                    if where.is_file() is False and not where.exists():
                        job.step(0.0, f"{where} is not there")
                    elif where in finder.done:
                        return number
                    _rest(job, 0.5, "Waiting for a recording to begin")
                    continue
                try:
                    r = _Recording(path, number + 1, airs, settings, store)
                except (OSError, ValueError):  # just begun, just gone, or not a recording
                    finder.done[path] = _size(path) if where != path else -1
                    _rest(job, 0.3, "Waiting for a recording to begin")
                    if where == path and _size(path) == 0:
                        finder.done.pop(path)
                    continue
                number += 1
                name = _follow(r, job, show, frames, pictures, every, picture_every, share)
                for p in {path, name} - {None}:  # (it is not taken for a new one because it has just been written to)
                    finder.done[p] = _size(p)
                if where == path:
                    return number
        finally:
            if r is not None:
                r.job.stop()
            cv2.setNumThreads(before)


def _size(path: Path) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _rest(job: Job, seconds: float, text: str | None = None) -> None:
    end = time.monotonic() + seconds
    while True:
        job.step(0.0, text)
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.1, left))


def _wait_for(f: Future, job: Job) -> object:
    while not f.done():
        job.step(0.0)
        time.sleep(0.02)
    return f.result()


def _follow(r: _Recording, job: Job, show, frames, pictures, every: float, picture_every: float, share: float) -> Path | None:
    """One recording from the first frames to its last picture. Gives the finished recording, None if there is none."""
    making: Future | None = None
    begun, next_picture, newest, fresh = 0.0, 0.0, time.monotonic(), 0
    text = f"Live: {body_name(r.body) if r.body else r.path.parent.name}"
    ended, name = False, None
    while not ended:
        t = time.monotonic()
        try:
            r.look()
        except (OSError, ValueError):  # it has got its name, or it was thrown away
            for _ in range(5):  # (a slow disk may show the new name a moment later)
                _rest(job, 0.2)
                name = _renamed(r.g)
                if name is not None:
                    break
            if name is not None:
                r.g.path = name
                with contextlib.suppress(OSError, ValueError):
                    r.look()
            ended = True
        part = r.g.path.name.lower().endswith(PART)  # (whole, but not renamed yet: the imager is about to do it)
        if (r.g.complete and not part) or t - r.grew > (SILENT_PART_S if part else SILENT_S):
            ended, name = True, name or r.g.path
        wanted = r.choose(0.9 * every if not ended else max(2 * every, 4.0))
        if len(wanted) and (not ended or name is not None):
            try:
                _wait_for(frames.submit(r.work, wanted, share), job)
                r.done, newest, fresh = r.g.n, t, fresh + len(wanted)
            except OSError:
                pass  # renamed in between: the next look finds out
        if making is not None and (making.done() or ended):
            st, pic, trouble = _wait_for(making, job)
            took = time.monotonic() - begun
            next_picture = max(begun + picture_every, time.monotonic() + REST * took)
            making = None
            if not ended:
                show(r.tell(st, pic, trouble, r.newest))
        if making is None and fresh and not ended and time.monotonic() >= next_picture:
            r.next_stack, r.newest, begun, fresh = r.live.stack(), newest, time.monotonic(), 0
            making = pictures.submit(r.finish)
        few = r.live.seen / max(1, r.g.n)
        job.step(0.0, f"{text}, {plural(r.g.n, 'frame')}" + (f" (looks at {100 * few:.0f} % of them)" if few < 0.9 else ""))
        if not ended:
            _rest(job, max(0.05, every - (time.monotonic() - t)))
    if name is None:
        show(r.tell(None, None, "", newest, True))
        return None
    r.next_stack = r.live.stack()
    st, pic, trouble = _wait_for(pictures.submit(r.finish), job)
    e = r.tell(st, pic, trouble, newest, True, name)
    if trouble:
        e.words = f"The recording is finished: {plural(r.g.n, 'frame')}. {trouble}"
    show(e)
    return name

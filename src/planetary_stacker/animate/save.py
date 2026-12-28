"""Animations as files: WebP, GIF, APNG, video, or a folder of single pictures.

The pictures are asked for one at a time and written at once, so the memory needed does not grow with their number. OpenCV
packs each single picture; the containers around them are written here, because `cv2.imwriteanimation` wants all pictures in
memory, rounds every GIF time down (24 a second becomes 25) and turns a GIF's colours into visible bands.

What the formats can do, as measured on Jupiter (640 x 640, 12 pictures, likeness to the original as PSNR):

    webp   46 dB   17 kB a picture    all browsers and phones; the best choice for the web
    apng   exact  200 kB a picture    all browsers; nothing lost
    gif    35 dB   70 kB a picture    everything can show it, but it has 256 colours only
    webm   42 dB    4 kB a picture    video (VP9): browsers, VLC
    mp4    42 dB    4 kB a picture    the same video in an MP4 file; some phone apps only take H.264, which this program
                                      cannot write: the free encoder (x264) is GPL, and OpenH264 is not part of OpenCV

VP9 (libvpx, BSD licence, free of patent fees) comes with OpenCV's FFmpeg, which is built without GPL parts.

An existing file is never replaced, and a file has its real name only when it is complete (`.part` until then).
"""
from __future__ import annotations

import json
import logging
import mmap
import os
import shutil
import struct
import tempfile
import threading
import zlib
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job

log = logging.getLogger(__name__)

WORKERS = 4
GIF_FASTEST = 0.02  # seconds: browsers show anything faster than this at 0.1 s a picture
Play = Sequence[tuple[int, float]]  # what is shown one after another: (number of the picture, seconds)


@dataclass(frozen=True)
class Format:
    key: str
    name: str  # for the user
    ending: str  # of the file; "" for a folder
    note: str  # one line for the user
    kb_per_mpx: float  # a coarse guess of the size, for `make.estimate`: kB for a million pixels of planet


FORMATS: dict[str, Format] = {f.key: f for f in (
    Format("webp", "WebP, for the web", ".webp", "Small and good; every browser and phone shows it.", 60.0),
    Format("gif", "GIF, shown everywhere", ".gif", "Only 256 colours, and large files.", 420.0),
    Format("apng", "APNG, nothing lost", ".png", "Every pixel as it is; large files.", 900.0),
    Format("mp4", "Video (MP4)", ".mp4", "Very small. Browsers, VLC, new phones; some apps want another kind (H.264).", 14.0),
    Format("webm", "Video (WebM)", ".webm", "Very small. Browsers and VLC.", 14.0),
    Format("png", "Single pictures (PNG, 16 bit)", "", "A folder with every picture, for other programs.", 2800.0),
)}


def available() -> list[Format]:
    """The formats that can be written on this computer."""
    return [f for f in FORMATS.values() if f.key not in ("mp4", "webm") or can_write_video()]


@lru_cache(maxsize=1)
def can_write_video() -> bool:
    """Whether this OpenCV has the VP9 encoder. Tried once, with a tiny film."""
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "try.mp4")
        w = cv2.VideoWriter(path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"vp09"), 10.0, (64, 64))
        ok = w.isOpened()
        if ok:
            w.write(np.zeros((64, 64, 3), np.uint8))
        w.release()
        return ok and os.path.getsize(path) > 0


def free_path(path: Path) -> Path:
    """The path, or with _2, _3...: nothing is there yet."""
    k, p = 1, path
    while p.exists() or p.with_name(p.name + ".part").exists():
        k += 1
        p = path.with_name(f"{path.stem}_{k}{path.suffix}")
    return p


def save_animation(path: str | Path, pictures: Sequence[np.ndarray], play: Play, format: str | None = None, quality: int = 90,
                   loops: int = 0, job: Job | None = None, info: dict | None = None,
                   deep: Callable[[int], np.ndarray] | None = None, workers: int = WORKERS) -> Path:
    """Write the animation and return the path of the file (a free name near `path`).

    pictures: pictures[i] gives uint8 red, green, blue (h, w, 3) or grey (h, w), all of one size; it is called from several
    threads, about once for each picture. play: what is shown and for how long; a picture may come up several times. format: a
    key of FORMATS (None: from the ending of `path`). quality: 1..100, for WebP and video (100: WebP without loss). loops: how
    often it plays, 0 for ever. info: written beside it as `<name>.json`. deep(i): float 0..1, for the 16-bit pictures of
    "png"."""
    job, path = job or Job(), Path(path)
    if format is None:
        format = {f.ending: f.key for f in FORMATS.values() if f.ending}.get(path.suffix.lower())
    if format not in FORMATS:
        raise ValueError(f"Animations can be saved as {', '.join(FORMATS)}, not as {format or path.suffix or 'this'}")
    if not play:
        raise ValueError("There are no pictures to save")
    if format in ("mp4", "webm") and not can_write_video():
        raise ValueError("Video cannot be written on this computer. Choose WebP, GIF or APNG.")
    f = FORMATS[format]
    if f.ending and path.suffix.lower() != f.ending:
        path = path.with_name(path.name + f.ending)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = free_path(path)
    # (video: FFmpeg chooses the kind of file from the ending, so it has to stay the last part of the name)
    part = path.with_name(f"{path.stem}.part{path.suffix}" if format in ("mp4", "webm") else path.name + ".part")
    try:
        if format == "png":
            _write_pictures(part, deep or (lambda i: _unit(pictures[i])), play, job, path.stem, workers)
        elif format == "mp4":
            _write_video(part, pictures, play, quality, job, workers)
            _say_colours(part)
        elif format == "webm":
            _write_webm(part, pictures, play, quality, job, workers)
            _say_colours(part)
        else:
            kind = {"webp": _Webp, "gif": _Gif, "apng": _Apng}[format]
            with open(part, "w+b") as out:
                _write_container(kind(out, play, quality, loops), pictures, play, job, workers)
        job.step(1.0)  # (stopped during the last picture: nothing is left, as at any other moment)
        path = _give_name(part, path)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True) if part.is_dir() else part.unlink(missing_ok=True)
        raise
    if info is not None:
        note = path.with_name(path.name + ".json")
        about = json.dumps(info, indent=1, ensure_ascii=False, default=_plain)
        note.with_name(note.name + ".part").write_text(about, encoding="utf-8")
        note.with_name(note.name + ".part").replace(note)
    job.step(1.0)
    return path


def first_picture(path: str | Path) -> np.ndarray | None:
    """The first picture of a saved animation, uint8 red, green, blue; None when it cannot be read."""
    path = Path(path)
    try:
        if path.is_dir():  # (single pictures)
            path = min(path.glob("*.png"))
        if path.suffix.lower() in (".mp4", ".webm"):
            film = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            img = film.read()[1]
            film.release()
        else:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _give_name(part: Path, path: Path) -> Path:
    path = free_path(path) if path.exists() else path  # (somebody else may have made one meanwhile)
    part.rename(path)
    return path


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v.tolist() if isinstance(v, np.ndarray) else str(v)


def _unit(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img


def _bgr(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR if img.ndim == 2 else cv2.COLOR_RGB2BGR)


def ticks(seconds: Sequence[float], unit: float, least: int = 1) -> list[int]:
    """Durations as whole numbers of `unit` seconds. The rounding does not add up: the end stays where it was."""
    out, t, done = [], 0.0, 0
    for s in seconds:
        t += s / unit
        n = max(least, round(t) - done)
        done += n
        out.append(n)
    return out


def _in_order(make: Callable[[int], object], numbers: Sequence[int], workers: int):
    """make(i) for each number, worked out by several threads, given out in order; never more than a few wait."""
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="save") as pool:
        waiting: deque = deque()
        try:
            for i in numbers:
                waiting.append(pool.submit(make, i))
                if len(waiting) > workers:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for w in waiting:
                w.cancel()


def _encode(ending: str, img: np.ndarray, params: Sequence[int] = ()) -> bytes:
    ok, buf = cv2.imencode(ending, img, list(params))
    if not ok:
        raise ValueError(f"A picture of {img.shape[1]} x {img.shape[0]} could not be packed as {ending[1:]}")
    return buf.tobytes()


def _same_size(size: tuple[int, int] | None, img: np.ndarray) -> tuple[int, int]:
    now = (img.shape[1], img.shape[0])
    if size not in (None, now):
        raise ValueError(f"The pictures of an animation must be of one size, not {size[0]} x {size[1]} and {now[0]} x {now[1]}")
    return now


def _write_container(kind, pictures: Sequence[np.ndarray], play: Play, job: Job, workers: int) -> None:
    """Each picture is packed once. When it comes up again (there and back) its packed form is copied from the file."""
    kind.prepare(pictures)
    first: dict[int, int] = {}
    for n, (i, _) in enumerate(play):
        first.setdefault(i, n)
    fresh = _in_order(lambda i: kind.pack(_bgr(pictures[i])), list(first), workers)
    where: dict[int, tuple[int, int]] = {}
    for n, (i, _) in enumerate(play):
        job.step(n / len(play), "Saving")
        if i in where:
            pos, size = where[i]
            kind.out.seek(pos)
            packed = kind.out.read(size)
            kind.out.seek(0, os.SEEK_END)
        else:
            packed = next(fresh)
        where.setdefault(i, kind.add(n, packed))
    kind.finish()


# --- WebP: https://developers.google.com/speed/webp/docs/riff_container -------------------------------------------------------


def _u24(v: int) -> bytes:
    return struct.pack("<I", v)[:3]


class _Webp:
    def __init__(self, out, play: Play, quality: int, loops: int) -> None:
        self.out, self.loops = out, loops
        self.ms = ticks([s for _, s in play], 1e-3)
        self.params = [cv2.IMWRITE_WEBP_QUALITY, 101 if quality >= 100 else int(max(1, quality))]  # (above 100: without loss)
        self.size: tuple[int, int] | None = None

    def prepare(self, pictures) -> None:
        pass

    def pack(self, bgr: np.ndarray) -> bytes:
        data = _encode(".webp", bgr, self.params)
        pos, keep = 12, b""
        while pos + 8 <= len(data):  # the picture itself, without what belongs to a single file
            name, n = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
            if name in (b"VP8 ", b"VP8L", b"ALPH"):
                keep += data[pos:pos + 8 + n + (n & 1)]
            pos += 8 + n + (n & 1)
        self.size = _same_size(self.size, bgr)
        return keep

    def add(self, n: int, packed: bytes) -> tuple[int, int]:
        w, h = self.size
        if n == 0:
            self.out.write(b"RIFF\0\0\0\0WEBP" + b"VP8X" + struct.pack("<I", 10) + b"\x02\0\0\0" + _u24(w - 1) + _u24(h - 1)
                           + b"ANIM" + struct.pack("<IIH", 6, 0xFF000000, self.loops))
        body = b"\0" * 6 + _u24(w - 1) + _u24(h - 1) + _u24(min(self.ms[n], 0xFFFFFF)) + b"\x02"  # (2: do not mix)
        self.out.write(b"ANMF" + struct.pack("<I", len(body) + len(packed)) + body)
        pos = self.out.tell()
        self.out.write(packed)
        return pos, len(packed)

    def finish(self) -> None:
        size = self.out.tell()
        if size > 0xFFFFFFF0:
            raise ValueError("The animation is too large for one WebP file. Choose a smaller size or lower quality.")
        self.out.seek(4)
        self.out.write(struct.pack("<I", size - 8))


# --- APNG: https://www.w3.org/TR/png-3/#apng-frame-based-animation ------------------------------------------------------------


def _chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


class _Apng:
    def __init__(self, out, play: Play, quality: int, loops: int) -> None:
        self.out, self.loops, self.count = out, loops, len(play)
        self.ms = ticks([s for _, s in play], 1e-3)
        self.head = b""
        self.size: tuple[int, int] | None = None
        self.seq = 0

    def prepare(self, pictures) -> None:
        pass

    def pack(self, bgr: np.ndarray) -> bytes:
        data, pos, keep, head = _encode(".png", bgr), 8, [], b""
        while pos + 8 <= len(data):
            n = struct.unpack(">I", data[pos:pos + 4])[0]
            name, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
            if name == b"IHDR":
                head = body
            elif name == b"IDAT":
                keep.append(body)
            pos += 12 + n
        self.size, self.head = _same_size(self.size, bgr), head
        return b"".join(keep)

    def add(self, n: int, packed: bytes) -> tuple[int, int]:
        if n == 0:
            self.out.write(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", self.head))
            self.out.write(_chunk(b"acTL", struct.pack(">II", self.count, self.loops)))
        ms = self.ms[n]
        # (both numbers are 16 bits: above 65.535 s in hundredths, above 655 s in whole seconds)
        delay = (ms, 1000) if ms <= 65535 else (round(ms / 10), 100) if ms < 655350 else (min(65535, round(ms / 1000)), 1)
        shown = struct.pack(">I", self.seq) + self.head[:8] + struct.pack(">IIHHBB", 0, 0, *delay, 0, 0)
        self.out.write(_chunk(b"fcTL", shown))
        self.seq += 1
        if n == 0:
            self.out.write(_chunk(b"IDAT", packed))
        else:
            self.out.write(_chunk(b"fdAT", struct.pack(">I", self.seq) + packed))
            self.seq += 1
        end = self.out.tell()
        return end - 4 - len(packed), len(packed)

    def finish(self) -> None:
        self.out.write(_chunk(b"IEND", b""))


# --- GIF: 256 colours, chosen once for the whole animation --------------------------------------------------------------------

# Threshold pattern for mixing two colours: Bayer's 8 x 8 matrix (B. E. Bayer 1973). It stands still while the planet turns, so
# the mixing does not crawl about as it does when each picture's rounding errors are passed on from pixel to pixel.
_BAYER = np.array([[0, 2], [3, 1]])
for _ in range(2):
    _BAYER = np.block([[4 * _BAYER, 4 * _BAYER + 2], [4 * _BAYER + 3, 4 * _BAYER + 1]])
BAYER = ((_BAYER + 0.5) / 64.0).astype(np.float32)
_GIF_EXACT = [cv2.IMWRITE_GIF_QUALITY, 8, cv2.IMWRITE_GIF_DITHER, 3] if hasattr(cv2, "IMWRITE_GIF_QUALITY") else []


class Palette:
    """256 colours for the whole animation, and for every colour the two of them that are mixed to come close to it."""

    BITS = 6

    def __init__(self, sample_bgr: np.ndarray) -> None:
        """sample_bgr: uint8 (n, 3), pixels from all through the animation."""
        s = sample_bgr.reshape(-1, 3).astype(np.float32)
        s = s[s.max(axis=1) > 3]  # black has its own place
        rng = np.random.default_rng(7)
        s = s[rng.permutation(len(s))[:60000]] if len(s) else np.zeros((1, 3), np.float32)
        # brightness weighs more than colour: that is where the eye sees steps (the axes of Y'CbCr, stretched)
        greys = np.linspace(0, 255, 8, dtype=np.float32)[:, None] * np.ones(3, np.float32)
        want = 256 - len(greys)
        seen = np.unique(s.astype(np.uint8), axis=0)
        if len(seen) <= want:
            chosen = seen.astype(np.float32)
        else:
            x = s @ self._axes().T
            cv2.setRNGSeed(7)
            until = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 25, 0.2)
            _, _, c = cv2.kmeans(x, want, None, until, 1, cv2.KMEANS_PP_CENTERS)
            chosen = c @ np.linalg.inv(self._axes()).T
        self.colours = np.unique(np.clip(np.round(np.vstack([greys, chosen])), 0, 255).astype(np.uint8), axis=0)
        self._tables()

    @staticmethod
    def _axes() -> np.ndarray:
        """Blue, green, red -> brightness (x 1.5), blue and red difference."""
        y = np.array([0.114, 0.587, 0.299], np.float32)
        return np.stack([1.5 * y, 0.564 * (np.array([1, 0, 0], np.float32) - y), 0.713 * (np.array([0, 0, 1], np.float32) - y)])

    def _tables(self) -> None:
        n = 1 << self.BITS
        axes = self._axes()
        g = (np.arange(n, dtype=np.float32) + 0.5) * (256 / n) - 0.5
        cube = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) @ axes.T
        p = self.colours.astype(np.float32) @ axes.T
        self.a = np.empty(len(cube), np.uint8)
        self.b = np.empty(len(cube), np.uint8)
        self.part = np.empty(len(cube), np.float32)
        pp = (p * p).sum(1)
        gap2 = np.maximum(pp[:, None] + pp[None] - 2 * p @ p.T, 1e-6)  # between any two of the colours
        for k in range(0, len(cube), 16384):
            c = cube[k:k + 16384]
            d2 = (c * c).sum(1)[:, None] + pp[None] - 2 * c @ p.T
            a = d2.argmin(1)
            rows = np.arange(len(c))
            da = d2[rows, a]
            # the share of b in the mix that comes closest to c, and how far off that mix is; far colours show as dots: a small
            # charge for them
            t = np.clip((da[:, None] + gap2[a] - d2) / (2 * gap2[a]), 0.0, 0.5)
            off = da[:, None] - 2 * t * (0.5 * (da[:, None] + gap2[a] - d2)) + t * t * gap2[a] + 0.12 * t * (1 - t) * gap2[a]
            b = off.argmin(1)
            self.a[k:k + len(c)], self.b[k:k + len(c)], self.part[k:k + len(c)] = a, b, t[rows, b]
        self.a[0], self.part[0] = 0, 0.0  # the empty sky stays black (the first colour), without dots

    def reduce(self, bgr: np.ndarray) -> np.ndarray:
        """The picture in the palette's colours."""
        s = 8 - self.BITS
        q = (bgr >> s).astype(np.int32)
        cell = (((q[..., 0] << self.BITS) | q[..., 1]) << self.BITS) | q[..., 2]
        h, w = cell.shape
        limit = np.tile(BAYER, (h // 8 + 1, w // 8 + 1))[:h, :w]
        idx = np.where(self.part[cell] > limit, self.b[cell], self.a[cell])
        return self.colours[idx]


class _Gif:
    def __init__(self, out, play: Play, quality: int, loops: int) -> None:
        self.out, self.loops = out, loops
        self.cs = ticks([s for _, s in play], 0.01, round(GIF_FASTEST * 100))
        self.palette: Palette | None = None
        self.size: tuple[int, int] | None = None
        self._numbers = sorted({i for i, _ in play})

    def prepare(self, pictures) -> None:
        n = self._numbers
        some = [n[round(k)] for k in np.linspace(0, len(n) - 1, min(6, len(n)))]
        sample = []
        for i in dict.fromkeys(some):
            img = _bgr(pictures[i])
            step = max(1, int(np.sqrt(img.shape[0] * img.shape[1] / 40000)))
            sample.append(img[::step, ::step].reshape(-1, 3))
        self.palette = Palette(np.concatenate(sample))

    def pack(self, bgr: np.ndarray) -> bytes:
        data = _encode(".gif", self.palette.reduce(bgr), _GIF_EXACT)
        flags = data[10]
        pos, table = 13, b""
        if flags & 0x80:
            n = 3 << ((flags & 7) + 1)
            table, pos = data[pos:pos + n], pos + n
        while data[pos] == 0x21:  # extensions: what they say (time, transparency) is said anew
            pos += 2
            while data[pos]:
                pos += data[pos] + 1
            pos += 1
        assert data[pos] == 0x2C, "not a GIF picture"
        where, own = data[pos + 1:pos + 9], data[pos + 9]
        pos += 10
        if own & 0x80:
            n = 3 << ((own & 7) + 1)
            table, pos, bits = data[pos:pos + n], pos + n, own & 7
        else:
            bits = flags & 7
        start = pos
        pos += 1
        while data[pos]:
            pos += data[pos] + 1
        self.size = _same_size(self.size, bgr)
        return b"\x2C" + where + bytes([0x80 | (own & 0x40) | bits]) + table + data[start:pos + 1]

    def add(self, n: int, packed: bytes) -> tuple[int, int]:
        if n == 0:
            self.out.write(b"GIF89a" + struct.pack("<HH", *self.size) + b"\x70\0\0")
            self.out.write(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01" + struct.pack("<H", self.loops) + b"\0")
        self.out.write(b"\x21\xF9\x04\x04" + struct.pack("<H", min(self.cs[n], 65535)) + b"\0\0")
        pos = self.out.tell()
        self.out.write(packed)
        return pos, len(packed)

    def finish(self) -> None:
        self.out.write(b"\x3B")


# --- video --------------------------------------------------------------------------------------------------------------------


def _write_video(part: Path, pictures: Sequence[np.ndarray], play: Play, quality: int, job: Job, workers: int) -> None:
    """VP9, in the kind of file that the name says. Every picture of a video lasts equally long, so longer ones are repeated.
    Pictures that come up again are kept meanwhile in a temporary file, packed without loss."""
    shortest = min(s for _, s in play)
    counts = [max(1, round(s / shortest)) for _, s in play]
    uses: dict[int, int] = {}
    for i, _ in play:
        uses[i] = uses.get(i, 0) + 1
    # libvpx's scale: 0 (best) .. 63; 90 -> 20, which looks the same as the original on planets
    crf = int(np.clip(round(60 - 0.445 * quality), 4, 60))
    params = [cv2.VIDEOWRITER_PROP_CRF, crf] if hasattr(cv2, "VIDEOWRITER_PROP_CRF") else []
    fresh = _in_order(lambda i: _bgr(pictures[i]), list(dict.fromkeys(i for i, _ in play)), workers)
    writer, size = None, (0, 0)
    try:
        with tempfile.TemporaryFile() as store:
            kept: dict[int, tuple[int, int]] = {}
            for n, (i, _) in enumerate(play):
                job.step(n / len(play), "Saving")
                if i in kept:
                    store.seek(kept[i][0])
                    img = cv2.imdecode(np.frombuffer(store.read(kept[i][1]), np.uint8), cv2.IMREAD_COLOR)
                else:
                    img = next(fresh)
                    img = img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]  # (4:2:0 needs even sides)
                    if uses[i] > 1:
                        data = _encode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        store.seek(0, os.SEEK_END)
                        kept[i] = (store.tell(), len(data))
                        store.write(data)
                if writer is None:
                    size = (img.shape[1], img.shape[0])
                    kind = cv2.VideoWriter_fourcc(*("VP90" if part.suffix == ".ivf" else "vp09"))
                    writer = cv2.VideoWriter(str(part), cv2.CAP_FFMPEG, kind, 1.0 / shortest, size, params)
                    if not writer.isOpened():
                        raise ValueError("The video could not be started. Choose WebP, GIF or APNG.")
                for _ in range(counts[n]):
                    writer.write(img)
    finally:
        fresh.close()
        if writer is not None:
            writer.release()
    if not part.exists() or part.stat().st_size == 0:
        raise OSError(f"The video could not be written to {part.parent}")


def _write_webm(part: Path, pictures: Sequence[np.ndarray], play: Play, quality: int, job: Job, workers: int) -> None:
    """OpenCV cannot name VP9 in a WebM file without a complaint on the user's screen. So it writes the plainest kind of file
    (IVF), and the packed pictures are put into a WebM here: Matroska, RFC 9559, as far as WebM uses it. Here each picture has a
    time of its own, so none is repeated."""
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "film.ivf"
        _write_video(raw, pictures, [(i, 1.0 / 24) for i, _ in play], quality, job, workers)
        ms = ticks([s for _, s in play], 1e-3)
        with open(raw, "rb") as f:
            size = struct.unpack("<HH", f.read(32)[12:16])
            at: list[tuple[int, int, bool]] = []  # (where it is, its length, can be shown without those before it)
            while len(head := f.read(12)) == 12:
                n = struct.unpack("<I", head[:4])[0]
                at.append((f.tell(), n, f.read(1)[0] & 0x0C == 0))
                f.seek(n - 1, os.SEEK_CUR)
            if len(at) != len(play):
                raise OSError("The video was not written completely")
            with open(part, "wb") as out:
                _put_into_webm(out, f, size, at, ms)


def _ebml(name: int, body: bytes | int | float | str) -> bytes:
    if isinstance(body, str):
        body = body.encode()
    elif isinstance(body, float):
        body = struct.pack(">d", body)
    elif isinstance(body, int):
        body = body.to_bytes(max(1, (body.bit_length() + 7) // 8), "big")
    return name.to_bytes((name.bit_length() + 7) // 8, "big") + _length(len(body)) + body


def _length(n: int) -> bytes:
    return (n | 1 << 56).to_bytes(8, "big")


def _put_into_webm(out, raw, size: tuple[int, int], at: list[tuple[int, int, bool]], ms: list[int]) -> None:
    starts = np.concatenate([[0], np.cumsum(ms)]).tolist()
    groups: list[list[int]] = []  # each begins with a key picture, or after half a minute (the times inside are 16 bits)
    for n, (_, _, key) in enumerate(at):
        if key or starts[n] - starts[groups[-1][0]] > 30000:
            groups.append([])
        groups[-1].append(n)
    colour = _ebml(0x55B1, 6) + _ebml(0x55B9, 1) + _ebml(0x55BA, 13) + _ebml(0x55BB, 1)  # BT.601 out of sRGB, 16..235
    video = _ebml(0xB0, size[0]) + _ebml(0xBA, size[1]) + _ebml(0x55B0, colour)
    track = _ebml(0xD7, 1) + _ebml(0x73C5, 1) + _ebml(0x83, 1) + _ebml(0x9C, 0) + _ebml(0x86, "V_VP9") + _ebml(0xE0, video)
    info = _ebml(0x2AD7B1, 1000000) + _ebml(0x4489, float(starts[-1])) + _ebml(0x4D80, "Planetary Stacker") \
        + _ebml(0x5741, "Planetary Stacker")
    before = _ebml(0x1549A966, info) + _ebml(0x1654AE6B, _ebml(0xAE, track))
    heads = [_ebml(0xE7, starts[g[0]]) for g in groups]
    sizes = [len(h) + sum(1 + 8 + 4 + at[n][1] for n in g) for h, g in zip(heads, groups)]

    def cues(first: int) -> bytes:
        body, pos = b"", first
        for g, s in zip(groups, sizes):
            place = _ebml(0xF7, 1) + _ebml(0xF1, pos.to_bytes(8, "big"))
            body += _ebml(0xBB, _ebml(0xB3, starts[g[0]]) + _ebml(0xB7, place)) if at[g[0]][2] else b""
            pos += 12 + s
        return _ebml(0x1C53BB6B, body)
    before += cues(len(before) + len(cues(0)))
    kind = _ebml(0x4286, 1) + _ebml(0x42F7, 1) + _ebml(0x42F2, 4) + _ebml(0x42F3, 8)
    kind += _ebml(0x4282, "webm") + _ebml(0x4287, 4) + _ebml(0x4285, 2)
    out.write(_ebml(0x1A45DFA3, kind) + b"\x18\x53\x80\x67" + _length(len(before) + sum(12 + s for s in sizes)) + before)
    for head, g, s in zip(heads, groups, sizes):
        out.write(b"\x1F\x43\xB6\x75" + _length(s) + head)
        for n in g:
            pos, length, key = at[n]
            raw.seek(pos)
            when = struct.pack(">hB", starts[n] - starts[g[0]], 0x80 if key else 0)
            out.write(b"\xA3" + _length(4 + length) + b"\x81" + when)
            out.write(raw.read(length))


def _say_colours(path: Path) -> None:
    """OpenCV turns red, green, blue into the film's colours by the rule of BT.601 but does not write that down, and players
    then guess (BT.709 for large films: reds and greens come out a little wrong). Here it is written into the start of every key
    picture (VP9 bitstream specification, 6.2: uncompressed header, color_config), and into the MP4 file's `vpcC` box."""
    with open(path, "r+b") as f, mmap.mmap(f.fileno(), 0) as m:
        pos, size = 0, None
        while (pos := m.find(b"\x49\x83\x42", pos)) > 0:  # the sync code of a key picture
            if m[pos - 1] & 0xF4 == 0x80 and m[pos + 3] >> 5 == 0:  # profile 0, colour space not said
                # the picture's size comes next, the same in every key picture: the same bytes inside a packed picture, where
                # they turn up by chance once in 4 GB, are left alone
                here = (m[pos + 3] & 0x1F, bytes(m[pos + 4:pos + 7]))
                size = here if size is None else size
                if here == size:
                    m[pos + 3] = m[pos + 3] | 0x20  # 1: BT.601
            pos += 3
        box = m.find(b"vpcC", 0, min(len(m), 1 << 16))
        box = box if box > 0 else m.rfind(b"vpcC")
        if box > 0 and m[box + 11:box + 14] == b"\x02\x02\x02":
            m[box + 11:box + 14] = b"\x01\x0d\x06"  # sRGB's primaries and curve, BT.601's matrix


# --- single pictures ----------------------------------------------------------------------------------------------------------


def _write_pictures(part: Path, deep: Callable[[int], np.ndarray], play: Play, job: Job, stem: str, workers: int) -> None:
    """A folder of 16-bit PNG, each picture once, in order."""
    part.mkdir()
    numbers = sorted({i for i, _ in play})
    done = [0]
    lock = threading.Lock()

    def one(i: int) -> None:
        img = (np.clip(deep(i), 0, 1) * 65535 + 0.5).astype(np.uint16)
        data = _encode(".png", img if img.ndim == 2 else img[..., ::-1])
        (part / f"{stem}-{numbers.index(i) + 1:04d}.png").write_bytes(data)
        with lock:
            done[0] += 1

    for _ in _in_order(one, numbers, workers):
        job.step(done[0] / len(numbers), "Saving")

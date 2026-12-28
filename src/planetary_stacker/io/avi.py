"""AVI files. Those that are not compressed are read by a reader of our own, straight from the disk and in any order: OpenCV 5.1
crashes on them when the rows are stored bottom-up (the usual way), and believes frame counts that are wrong.

An AVI file is a row of chunks (four letters, a length, the data), some of them inside lists. This reader walks along all chunks
from the beginning to the end and does not trust the lengths of the lists, the index or the frame counts: a recording that was
cut off, or one in several pieces of a gigabyte (OpenDML), is read as far as it goes.

A few compressed kinds are given to OpenCV, whole and at once (see COMPRESSED).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .recording import MAX_SIDE, FrameFile, Recording, RecordingError, looks_like_bayer, not_empty

MOST_CHUNKS = 20_000_000
MOST_DECODED = 1_500_000_000  # bytes of a compressed video's frames, which are all kept in memory


@dataclass(frozen=True)
class Pixels:
    """How a frame lies in the file."""

    kind: str  # "mono" | "bgr" | "bgrx" | "yuv"
    bits: int  # of one pixel in the file
    bayer: str | None = None
    yuv: int = 0  # OpenCV's conversion


_MONO8 = Pixels("mono", 8)
FORMATS = {
    b"Y800": _MONO8, b"Y8  ": _MONO8, b"Y8\0\0": _MONO8, b"GREY": _MONO8, b"GRAY": _MONO8,
    b"Y16 ": Pixels("mono", 16), b"Y16\0": Pixels("mono", 16), b"Y160": Pixels("mono", 16),
    b"RGGB": Pixels("mono", 8, "RGGB"), b"GRBG": Pixels("mono", 8, "GRBG"), b"GBRG": Pixels("mono", 8, "GBRG"),
    b"BGGR": Pixels("mono", 8, "BGGR"), b"BA81": Pixels("mono", 8, "BGGR"),
    b"RG16": Pixels("mono", 16, "RGGB"), b"GR16": Pixels("mono", 16, "GRBG"), b"GB16": Pixels("mono", 16, "GBRG"),
    b"BYR2": Pixels("mono", 16, "BGGR"),
    b"BY8 ": Pixels("mono", 8, "?"), b"BY16": Pixels("mono", 16, "?"),  # (raw colour, but no pattern is told)
    b"YUY2": Pixels("yuv", 16, yuv=cv2.COLOR_YUV2RGB_YUY2), b"YUYV": Pixels("yuv", 16, yuv=cv2.COLOR_YUV2RGB_YUY2),
    b"UYVY": Pixels("yuv", 16, yuv=cv2.COLOR_YUV2RGB_UYVY), b"I420": Pixels("yuv", 12, yuv=cv2.COLOR_YUV2RGB_I420),
    b"IYUV": Pixels("yuv", 12, yuv=cv2.COLOR_YUV2RGB_I420), b"YV12": Pixels("yuv", 12, yuv=cv2.COLOR_YUV2RGB_YV12),
}
# Compressed kinds that were tried with OpenCV (written and read back in the tests). True: without loss
COMPRESSED = {b"HFYU": True, b"FFV1": True, b"FFVH": True, b"MJPG": False}


@dataclass
class _Video:
    """What the walk along the chunks found."""

    width: int = 0
    height: int = 0  # negative: the first row is the top one
    bits: int = 0
    codec: bytes = b""
    palette: bytes = b""
    fps: float | None = None
    first: int = 0  # frames, as the main header says: in a file of several pieces often only those of the first one
    said: tuple[int, ...] = ()  # ... and as the stream's own headers say (strh, and dmlh of large files): of the whole file
    offsets: np.ndarray | None = None
    sizes: np.ndarray | None = None


def _walk(path: Path) -> _Video:
    not_empty(path)
    size, v = path.stat().st_size, _Video()
    streams, video = 0, None  # so many streams so far; the number of the first one with pictures
    at, count, offsets, sizes = 0, 0, [], []
    wanted: tuple[bytes, ...] = ()
    with open(path, "rb", buffering=0) as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:] not in (b"AVI ", b"AVIX"):
            raise RecordingError(f"{path.name} is not an AVI file, or its beginning is damaged")
        while at + 8 <= size:
            count += 1
            if count > MOST_CHUNKS:
                raise RecordingError(f"{path.name} is damaged: it is chopped into millions of pieces")
            f.seek(at)
            name, n = struct.unpack("<4sI", f.read(8))
            if name in (b"RIFF", b"LIST"):
                at += 12  # (into it)
                continue
            if name in wanted:
                if at + 8 + n > size:  # (the last frame was cut off)
                    break
                offsets.append(at + 8)
                sizes.append(n)
            elif name == b"avih":
                data = f.read(min(n, 56))
                if len(data) >= 20:
                    v.first = struct.unpack("<I", data[16:20])[0]
            elif name == b"dmlh":
                data = f.read(min(n, 4))
                if len(data) == 4:
                    v.said += struct.unpack("<I", data)
            elif name == b"strh":
                data = f.read(min(n, 56))
                if video is None and data[:4] == b"vids" and len(data) >= 28:
                    video = streams
                    wanted = tuple(b"%02d" % video + k for k in (b"db", b"dc"))
                    scale, rate = struct.unpack("<II", data[20:28])
                    v.fps = rate / scale if scale and 0.001 < rate / scale < 100_000 else None
                    if len(data) >= 36:
                        v.said += struct.unpack("<I", data[32:36])
                streams += 1
            elif name == b"strf" and video == streams - 1 and not v.width:
                data = f.read(min(n, 40 + 1024))
                if len(data) < 40:
                    raise RecordingError(f"{path.name}: its header is damaged")
                _, v.width, v.height, _, v.bits, v.codec = struct.unpack("<IiiHH4s", data[:20])
                v.palette = data[40:]
            elif name == b"\0\0\0\0" or not all(32 <= c < 127 or c == 0 for c in name):
                break  # (nothing sensible from here on: space that was never written)
            at += 8 + n + (n & 1)
    if video is None or not v.width:
        raise RecordingError(f"{path.name} holds no video, or its header is damaged")
    v.offsets, v.sizes = np.array(offsets, np.int64), np.array(sizes, np.int64)
    return v


class AviRecording(Recording):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        name, v = self.path.name, _walk(self.path)
        self.width, self.height = v.width, abs(v.height)
        if not (0 < self.width <= MAX_SIDE and 0 < self.height <= MAX_SIDE):
            raise RecordingError(f"{name}: its header is damaged (it says frames of {v.width} × {self.height} pixels)")
        self.said["fps"] = v.fps
        self._file: FrameFile | None = None
        self._frames: np.ndarray | None = None
        codec = v.codec.upper()
        if codec in COMPRESSED:
            self._decode(v, codec)
        else:
            self._plain(v, codec)
        said = [k for k in v.said if k] or [v.first] * bool(v.first)
        if said and self.n not in said:
            self.notes.append(f"The header says {max(said)} frames, the file holds {self.n}. All of them are used")
        if not self.colour and self.bayer is None and self.full == 255.0 and looks_like_bayer(self.raw(self.n // 2)):
            self.notes.append("This video has the fine grid of a colour camera, but it does not say which. If the picture "
                              "shows a grid, choose the colour pattern (usually RGGB)")

    def _plain(self, v: _Video, codec: bytes) -> None:
        name, w, h = self.path.name, self.width, self.height
        self._up = v.height > 0  # the first row in the file is the bottom one
        if codec in (b"\0\0\0\0", b"DIB ", b"RGB ", b"RAW "):
            kinds = {8: _MONO8, 24: Pixels("bgr", 24), 32: Pixels("bgrx", 32)}
            if v.bits not in kinds:
                raise RecordingError(f"{name}: a video of this kind with {v.bits} bits a pixel cannot be read: save it as SER")
            p = kinds[v.bits]
        elif codec in FORMATS:
            p, self._up = FORMATS[codec], False  # (these are always stored from the top)
        else:
            kind = codec.decode("latin-1").strip() or "unknown"
            raise RecordingError(f"{name} is compressed ({kind!r}), and compressed videos of this kind cannot be read. Turn "
                                 f"it into SER with another program (PIPP does it), and record in SER next time: compression "
                                 f"loses fine detail")
        if p.kind == "yuv" and (w % 2 or p.bits == 12 and h % 2):
            raise RecordingError(f"{name}: its header is damaged (this kind of video cannot be {w} × {h} pixels)")
        self._pixels = p
        least = (w * p.bits + 7) // 8 * h if p.kind != "yuv" else w * h * p.bits // 8
        whole = v.sizes >= least
        if not whole.any():
            raise RecordingError(f"{name} holds not one complete frame of {w} × {h} pixels")
        if not whole.all():
            self.notes.append(f"{int((~whole).sum())} frames are empty or incomplete and are left out")
        self._offsets = v.offsets[whole]
        self.n = len(self._offsets)
        # rows are filled up to a multiple of 4 bytes, but not in every program's files: the frames' size tells
        size, row = int(np.median(v.sizes[whole])), (w * p.bits + 7) // 8
        padded = (row + 3) & ~3
        self._row = padded if size >= padded * h else size // h if p.kind != "yuv" else row
        self.colour = p.kind != "mono"
        self.bayer = p.bayer if p.bayer != "?" else None
        if p.bayer == "?":
            self.notes.append("This video has raw colour, but it does not say in which pattern: choose the colour pattern "
                              "(usually RGGB)")
        self._table = self._grey_table(v.palette) if p is _MONO8 and codec not in FORMATS else None
        self._file = FrameFile(self.path)
        self._swap = False
        self.full = 255.0
        if p.bits == 16 and p.kind == "mono":
            from .recording import LOOK_FRAMES, look_at_numbers
            look = look_at_numbers([self._stored(i).view("<u2") for i in self.spread(LOOK_FRAMES)], 16)
            self._swap, self.full = look.big_endian, look.full
            self.meta.put("bits", look.bits, "measured" if look.sure else "assumed")
        else:
            self.meta.put("bits", 8, "file")

    def _grey_table(self, palette: bytes) -> np.ndarray | None:
        """8-bit frames may go through a table of 256 colours. None: it is the plain grey one."""
        t = np.frombuffer(palette[:len(palette) // 4 * 4], np.uint8).reshape(-1, 4)[:, :3]
        if len(t) < 2 or not t.any() or np.array_equal(t, np.arange(len(t), dtype=np.uint8)[:, None].repeat(3, 1)):
            return None
        if (t != t[:, :1]).any():
            raise RecordingError(f"{self.path.name} has false colours (a colour table). Save it as SER")
        table = np.zeros(256, np.uint8)
        table[:len(t)] = t[:256, 0]
        return table

    def _stored(self, i: int) -> np.ndarray:
        """The bytes of frame i, one row of the file in a row, without what fills them up."""
        p, w, h = self._pixels, self.width, self.height
        if p.kind == "yuv":
            rows, row = (h, w * 2) if p.bits == 16 else (h * 3 // 2, w)
            return self._file.read(int(self._offsets[i]), (rows, row), np.uint8)
        a = self._file.read(int(self._offsets[i]), (h, self._row), np.uint8)
        row = w * p.bits // 8
        return a if row == self._row else np.ascontiguousarray(a[:, :row])

    def raw(self, i: int) -> np.ndarray:
        i = self._index(i)
        if self._frames is not None:
            return self._frames[i]
        p, h, w, a = self._pixels, self.height, self.width, self._stored(i)
        if p.kind == "yuv":
            a = cv2.cvtColor(a.reshape(h, w, 2) if p.bits == 16 else a, p.yuv)
        elif p.kind == "bgr":
            a = cv2.cvtColor(a.reshape(h, w, 3), cv2.COLOR_BGR2RGB)
        elif p.kind == "bgrx":
            a = cv2.cvtColor(a.reshape(h, w, 4), cv2.COLOR_BGRA2RGB)
        elif p.bits == 16:
            a = a.view("<u2")
            if self._swap:
                a = a.byteswap()
        elif self._table is not None:
            a = cv2.LUT(a, self._table)
        if self._up:
            a = np.ascontiguousarray(a[::-1])
        a.flags.writeable = False
        return a

    def _decode(self, v: _Video, codec: bytes) -> None:
        """A compressed video, unpacked into memory at once. Only what our own walk found in order is given to OpenCV."""
        name, n, kind = self.path.name, int((v.sizes > 0).sum()), codec.decode()
        size = n * self.width * self.height * 3
        if not n:
            raise RecordingError(f"{name} holds not one complete frame")
        if size > MOST_DECODED:
            raise RecordingError(f"{name} is compressed ({kind}) and too long to be unpacked in memory ({size / 1e9:.1f} "
                                 f"GB). Turn it into SER with another program (PIPP does it)")
        frames, k = np.empty((n, self.height, self.width, 3), np.uint8), 0
        video = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        try:
            while k < n:
                ok, a = video.read()
                if not ok or a is None or a.shape != frames.shape[1:] or a.dtype != np.uint8:
                    break
                cv2.cvtColor(a, cv2.COLOR_BGR2RGB, dst=frames[k])
                k += 1
        except cv2.error as e:
            raise RecordingError(f"{name} is compressed ({kind}) and could not be unpacked") from e
        finally:
            video.release()
        if not k:
            raise RecordingError(f"{name} is compressed ({kind}) and could not be unpacked. Turn it into SER with another "
                                 f"program (PIPP does it)")
        if k < n:
            self.notes.append(f"Only the first {k} of {n} frames could be unpacked")
        self.n, self.colour = k, True
        some = frames[:k:max(1, k // 8)]
        if np.array_equal(some[..., 0], some[..., 1]) and np.array_equal(some[..., 0], some[..., 2]) and all(
                np.array_equal(f[..., 0], f[..., 1]) and np.array_equal(f[..., 0], f[..., 2]) for f in frames[:k]):
            frames, self.colour = frames[..., 0].copy(), False
        self._frames = frames[:k]
        self._frames.flags.writeable = False
        self.full = 255.0
        self.meta.put("bits", 8, "file")
        if not COMPRESSED[codec]:
            self.notes.append(f"This video is compressed with loss ({kind}): fine detail is gone, and blocks may show when "
                              f"it is sharpened. Record in SER next time")

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
        self._frames = None

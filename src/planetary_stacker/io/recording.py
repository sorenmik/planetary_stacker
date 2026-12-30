"""A recording to read frames from, whatever file it is in. `open_recording(path)` chooses the reader.

    recording.py   the base class, SER files, and what the numbers in a file really are (byte order, bit depth)
    avi.py         AVI files that are not compressed (a reader of our own), and a few compressed kinds
    pictures.py    a folder or a list of single pictures, FITS cubes
    sidecar.py     the settings files beside a recording: Planetary Imager, FireCapture, SharpCap, ASIAIR
    times.py       the frames' times: checked, put right, or worked out when the file has none

Files are read with plain reads, not mapped into memory: 2 to 3 times faster when the file is not in the computer's cache yet
(measured on Windows), and a drive that is unplugged gives an error instead of ending the program.
"""
from __future__ import annotations

import re
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..model import SOURCES, Meta
from .names import kind_in_name, object_of, sensor_of

SER_HEADER = 178
SER_COLOURS = {0: None, 8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR", 100: "RGB", 101: "BGR"}
SER_CMYG = {16: "CYYM", 17: "YCMY", 18: "YMCY", 19: "MYYC"}
TICKS_TO_UNIX = 62135596800.0  # seconds from the year 1 to 1970: SER counts 100 ns from the year 1
BAYER = ("RGGB", "GRBG", "GBRG", "BGGR")

MAX_SIDE = 100_000  # px: a header that says more is damaged
LOOK_FRAMES = 8  # so many frames, spread over the file, tell what the numbers in it are
LOOK_BYTES = 4_000_000  # ... and so much of each


class RecordingError(ValueError):
    """The file cannot be used; the text says why, for the user."""


class Recording:
    """Frames of one recording, read from the disk when asked for. Safe to read from several threads.

    path; n, width, height; bayer: "RGGB", "GRBG", "GBRG", "BGGR" or None; colour: the frames are red, green, blue already;
    full: the number that is 1.0 (the largest the data can have, by its real bit depth); times: UTC seconds of each frame
    or None; meta: what is known about it (model.Meta); log: the imager's frame log (.csv), name -> array of n, or {}
    ("sharpness", "x", "y", "level", "t_s", "roi_x", "roi_y"; NaN where nothing was measured); notes: plain sentences for the
    user.

    `times` is also there when the file has none and they had to be worked out: then `meta.source("mid")` is "assumed"."""

    path: Path
    n: int
    width: int
    height: int
    bayer: str | None = None
    colour: bool = False
    full: float = 255.0
    times: np.ndarray | None = None
    meta: Meta
    log: dict[str, np.ndarray]
    notes: list[str]

    def __init__(self, path: str | Path) -> None:
        self.path, self.meta, self.log, self.notes = Path(path), Meta(), {}, []
        self.said: dict = {}  # what the file itself says about its times: "start", "local", "fps"

    def raw(self, i: int) -> np.ndarray:
        """Frame i as it was recorded: uint8 or uint16, (h, w), or (h, w, 3) red, green, blue. Not to be written to."""
        raise NotImplementedError

    def close(self) -> None:
        pass

    def _index(self, i: int) -> int:
        i = int(i)
        if not 0 <= i < self.n:
            raise IndexError(f"frame {i} of {self.n}")
        return i

    def spread(self, count: int) -> list[int]:
        """The numbers of so many frames, spread evenly over the recording."""
        return sorted({int(i) for i in np.linspace(0, self.n - 1, min(count, self.n)).round()})

    def __len__(self) -> int:
        return self.n

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FrameFile:
    """Reads pieces of one file from several threads at the same time: each uses a file handle of its own."""

    def __init__(self, path: Path) -> None:
        self.path, self._free, self._lock, self._closed = path, [], threading.Lock(), False

    def read(self, offset: int, shape: tuple[int, ...], dtype) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise RecordingError(f"{self.path.name} is closed")
            f = self._free.pop() if self._free else None
        a = np.empty(shape, dtype)
        left, ok = memoryview(a).cast("B") if a.size else memoryview(b""), False
        try:
            f = f or open(self.path, "rb", buffering=0)
            f.seek(offset)
            while left:
                got = f.readinto(left)
                if not got:
                    raise RecordingError(f"{self.path.name} ends in the middle of a frame")
                left = left[got:]
            ok = True
        except OSError as e:
            raise RecordingError(f"{self.path.name} could not be read ({e}). Is the drive still connected?") from e
        finally:
            if f is not None:
                with self._lock:
                    if ok and not self._closed:
                        self._free.append(f)
                        f = None
                if f is not None:
                    f.close()
        return a

    def close(self) -> None:
        with self._lock:
            self._closed, files, self._free = True, self._free, []
        for f in files:
            f.close()


# --- what the numbers are --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Numbers:
    """How 16-bit data is to be read. `bits`: how many of the 16 are used; `shifted`: they are the upper ones."""

    big_endian: bool
    bits: int
    shifted: bool
    sure: bool  # found in the data, not guessed

    @property
    def full(self) -> float:
        return float(65536 - (1 << (16 - self.bits)) if self.shifted else (1 << self.bits) - 1)


def _roughness(a: np.ndarray) -> float:
    """How much neighbours of the same colour differ, on average."""
    a = a.astype(np.float32)
    return float(np.abs(a[:, 2:] - a[:, :-2]).mean()) if a.shape[1] > 2 else 0.0


def look_at_numbers(samples: Sequence[np.ndarray], said: int, camera_bits: int | None = None) -> Numbers:
    """Byte order and real bit depth of 16-bit data, from the data itself: headers are often wrong about both.

    samples: 2-D arrays of the file's bytes read as little-endian; said: the bit depth in the header; camera_bits: of the
    camera's converter, when the camera is known.

    Byte order: in the wrong one the noisy low byte counts 256 times, so neighbouring pixels differ far more. Bit depth: lowest
    bits that are never used mean that the numbers were shifted up; numbers that never pass 1023, 4095 or 16383 were not."""
    little, big = (float(np.mean([_roughness(s) for s in v])) for v in (samples, [s.byteswap() for s in samples]))
    used = 0
    for s in samples:
        used |= int(np.bitwise_or.reduce(s, axis=None))
    # (the low byte is never used: 8-bit data in either order, the same picture; only a header that says more bits tells which)
    big_endian = big < 0.5 * little and (used & 0xFF != 0 or 8 < said < 16)
    if big_endian:
        samples = [s.byteswap() for s in samples]
        used = ((used & 0xFF) << 8) | (used >> 8)
    top = max(int(s.max()) for s in samples)
    if not used:
        return Numbers(False, said if 8 < said <= 16 else camera_bits or 16, False, False)
    unused = (used & -used).bit_length() - 1
    if unused:
        return Numbers(big_endian, 16 - unused, True, True) if top >= 256 else Numbers(big_endian, 8, False, True)
    if top >= 16384:
        return Numbers(big_endian, 16, False, True)
    for bits in (10, 12, 14):  # a crowd of pixels at the very end of the range: full
        end = (1 << bits) - 1
        if top == end and sum(int(np.count_nonzero(s == end)) for s in samples) >= 20:
            return Numbers(big_endian, bits, False, True)
    if 8 < said < 16 and top < 1 << said:
        return Numbers(big_endian, said, False, True)
    if camera_bits and camera_bits < 16:  # (such a camera cannot give single steps in shifted numbers)
        return Numbers(big_endian, camera_bits if top < 1 << camera_bits else 16, False, True)
    return Numbers(big_endian, 12 if top < 4096 and camera_bits is None else 16, False, False)


def looks_like_bayer(frame: np.ndarray) -> bool:
    """A frame called mono has the fine grid of a colour sensor: its four kinds of pixels are not equally bright."""
    h, w = (s & ~1 for s in frame.shape[:2])
    if frame.ndim != 2 or min(h, w) < 16:
        return False
    p = np.array([float(frame[y:h:2, x:w:2].mean()) for y in (0, 1) for x in (0, 1)])
    dark = min(float(np.percentile(frame[y:h:16, x:w:16], 2)) for y in (0, 1) for x in (0, 1))
    light = p.mean() - dark
    if light <= 2.0:
        return False
    # two pixels of the four, across a corner, are green in every pattern: they agree, and the others differ from them
    pairs = ((p[0], p[3], p[1], p[2]), (p[1], p[2], p[0], p[3]))
    return any(abs(a - b) < 0.02 * light and max(abs(c - a), abs(d - a)) > 0.08 * light for a, b, c, d in pairs)


# --- SER ---------------------------------------------------------------------------------------------------------------------


def _text(b: bytes) -> str:
    b = b.split(b"\0")[0]
    try:
        return b.decode("utf-8").strip()
    except UnicodeDecodeError:
        return b.decode("latin-1").strip()


def _seconds(ticks: int) -> float | None:
    """SER ticks as UTC seconds; None when that cannot be a recording's time."""
    from .times import plausible
    t = ticks / 1e7 - TICKS_TO_UNIX
    return t if plausible(t) else None


def not_empty(path: Path) -> None:
    if path.stat().st_size == 0:
        raise RecordingError(f"{path.name} is empty: nothing was recorded, or the file was not copied")


def without_name(text: str, name: str) -> str:
    """What is wrong with a file, for a place where its name stands already: "It is not a SER file"."""
    if not text.startswith(name):
        return text
    rest = text[len(name):]
    return rest[2:3].upper() + rest[3:] if rest.startswith(": ") else f"It{rest}"


class SerRecording(Recording):
    """SER, version 2 and 3. The header is checked against the file's size and the data, and the file is believed."""

    def __init__(self, path: str | Path, camera: str | None = None) -> None:
        super().__init__(path)
        name = self.path.name
        not_empty(self.path)
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            h = f.read(SER_HEADER)
        if len(h) < SER_HEADER or h[:14] not in (b"LUCAM-RECORDER", b"LUCAM-RECORDE\0"):
            raise RecordingError(f"{name} is not a SER file, or its beginning is damaged")
        _, colour, _, self.width, self.height, depth, n, *texts, local, utc = struct.unpack("<7i40s40s40sqq", h[14:])
        if not (0 < self.width <= MAX_SIDE and 0 < self.height <= MAX_SIDE):
            raise RecordingError(f"{name}: its header is damaged (it says frames of {self.width} × {self.height} pixels)")
        self._read_texts(*(t for t in texts))
        self._layout(size, colour, depth, n)
        self._file = FrameFile(self.path)
        self._numbers(depth, camera or self.meta.get_value("camera"))
        self.said |= {"start": _seconds(utc), "local": _seconds(local)}
        if self.bayer is None and not self.colour and colour not in SER_CMYG and looks_like_bayer(self.raw(self.n // 2)):
            self.notes.append("The file says it is mono, but it has the fine grid of a colour camera. If the picture shows a "
                              "grid, choose the colour pattern (usually RGGB)")

    def _layout(self, size: int, colour: int, depth: int, n: int) -> None:
        """How the frames lie in the file: what the header says if the file's size agrees, else what does fit."""
        name, there = self.path.name, size - SER_HEADER
        if colour in SER_CMYG:
            self.notes.append(f"This camera has a cyan, magenta and yellow pattern ({SER_CMYG[colour]}). It is treated as mono")
        elif colour not in SER_COLOURS:
            self.notes.append(f"The file's colour type ({colour}) is not known. It is treated as mono")
        pixels = self.width * self.height
        planes = 3 if colour in (100, 101) else 1
        said = (planes, 1 if 1 <= depth <= 8 else 2 if 8 < depth <= 16 else 0)

        def fits(kind: tuple[int, int]) -> bool:
            frame = pixels * kind[0] * kind[1]
            rest = there - n * frame
            if frame <= 0 or n <= 0 or rest < 0:
                return False
            return rest in (0, 8 * n) or self._has_times(SER_HEADER + n * frame, n, size)

        kind = said
        if not fits(said):
            other = [k for k in ((1, 1), (1, 2), (3, 1), (3, 2)) if k != said and fits(k)]
            if other:
                kind = other[0]
                self.notes.append(f"The header says {'colour' if planes == 3 else 'one value per pixel'} at {depth} bits, "
                                  f"but the file's size fits {'colour' if kind[0] == 3 else 'one value per pixel'} at "
                                  f"{8 * kind[1]} bits: that is used")
            elif not said[1]:
                raise RecordingError(f"{name}: its header is damaged (it says {depth} bits per pixel)")
        frame = pixels * kind[0] * kind[1]
        times_at = SER_HEADER + n * frame
        if not fits(kind):
            whole = there // frame
            # (the frames' times at the end, although the frame count was never written)
            k = there // (frame + 8)
            if k and there == k * (frame + 8) and self._has_times(SER_HEADER + k * frame, k, size):
                whole, times_at = k, SER_HEADER + k * frame
            # (else only a piece of the times, or of one more frame, is left)
            elif not (n > 0 and 0 <= there - n * frame < frame):
                times_at = size
            else:
                whole = n
            if not whole:
                raise RecordingError(f"{name} holds not one complete frame: the recording was cut off at its beginning, or "
                                     f"the file was not copied to the end")
            if whole != n:
                self.notes.append(f"The header says {max(n, 0)} frames, the file holds {whole}: the recording was cut off, "
                                  f"or the file was not copied to the end. All complete frames are used")
            n = whole
        self.n = n
        self.colour, self._bgr = kind[0] == 3, colour != 100
        self.bayer = None if self.colour or colour in (100, 101) else SER_COLOURS.get(colour)
        self._shape = (self.height, self.width, 3) if self.colour else (self.height, self.width)
        self._type, self._frame = np.dtype("u1") if kind[1] == 1 else np.dtype("<u2"), frame
        self._swap = False
        k = min(n, max(0, size - times_at) // 8)
        if k and self._has_times(times_at, 1, size):
            ticks = np.fromfile(self.path, "<i8", k, offset=times_at)
            self.times = np.full(n, np.nan)
            self.times[:k] = ticks / 1e7 - TICKS_TO_UNIX

    def _has_times(self, at: int, n: int, size: int) -> bool:
        """There are n frame times at this place: most of the first few and of the last few make sense. (One of them can by
        chance, in the middle of a picture.)"""
        if at + 8 * n > size:
            return False
        k = min(n, 16)
        with open(self.path, "rb") as f:
            for start in (at, at + 8 * (n - k)):
                f.seek(start)
                if 2 * sum(_seconds(t) is not None for t in struct.unpack(f"<{k}q", f.read(8 * k))) < k:
                    return False
        return True

    def _numbers(self, said: int, camera: str | None) -> None:
        if self._type.itemsize == 1:
            self.full = 255.0
            self.meta.put("bits", 8, "file")
            return
        samples = []
        rows = max(1, min(self.height, LOOK_BYTES * self.height // self._frame))
        for i in self.spread(LOOK_FRAMES):
            if rows == self.height:
                samples.append(self._read(i).reshape(-1, self.width * (3 if self.colour else 1)))
                continue
            for part in np.linspace(0, self.height - rows // 8 - 1, 8).astype(int):  # (eight bands of a large frame)
                line = self._frame // self.height
                samples.append(self._file.read(SER_HEADER + i * self._frame + int(part) * line, (max(1, rows // 8), line // 2),
                                               "<u2"))
        sensor = sensor_of(camera)
        look = look_at_numbers(samples, said, sensor.bits if sensor else None)
        self._swap, self.full = look.big_endian, look.full
        self.meta.put("bits", look.bits, "measured" if look.sure else "assumed")

    def _read_texts(self, observer: bytes, instrument: bytes, telescope: bytes) -> None:
        """The header's three texts. ASICap writes the camera's settings there."""
        observer, instrument, telescope = _text(observer), _text(instrument), _text(telescope)
        put = lambda k, v: self.meta.put(k, v, "file")  # noqa: E731
        if instrument.startswith("ASI="):
            put("software", "ASICap")
            if m := re.match(r"ASI=(.*?)(?:temp=(-?[\d.]+))?$", instrument):
                put("camera", m[1].strip() or None)
                put("temperature_c", float(m[2]) if m[2] else None)
            values = dict(re.findall(r"(fps|gain|exp)=(\d+(?:\.\d+)?)", telescope))
            put("gain", int(float(values["gain"])) if "gain" in values else None)
            put("exposure_ms", float(values["exp"]) if "exp" in values else None)
            self.said["fps"] = float(values.get("fps", 0)) or None
            return
        # (SharpCap writes "Observer" and "Telescope" when nobody typed anything)
        put("observer", observer if observer.lower() not in ("", "observer") else None)
        put("camera", instrument if instrument.lower() not in ("", "instrument", "camera") else None)
        put("telescope", telescope if telescope.lower() not in ("", "telescope", "scope") else None)

    def _read(self, i: int) -> np.ndarray:
        return self._file.read(SER_HEADER + i * self._frame, self._shape, self._type)

    def raw(self, i: int) -> np.ndarray:
        a = self._read(self._index(i))
        if self._swap:
            a.byteswap(inplace=True)
        if self.colour and self._bgr:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        a.flags.writeable = False
        return a

    def close(self) -> None:
        self._file.close()


# --- opening ------------------------------------------------------------------------------------------------------------------

PICTURES = (".fit", ".fits", ".fts", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
VIDEOS = (".ser", ".avi")


def is_recording(path: str | Path) -> bool:
    """A video file that open_recording may be able to read, by its name. (Not ".recording-….ser.part": it is still written.)"""
    p = Path(path)
    return p.suffix.lower() in VIDEOS and not p.name.startswith(".")


def open_recording(path: str | Path | Sequence[str | Path], bayer: str | None = None) -> Recording:
    """Open a recording: a SER or AVI file, a folder or a list of single pictures, a FITS cube. Everything the file and the
    settings files beside it say is in `meta`, `times` and `log`, and what is odd about it in `notes`. RecordingError: why it
    cannot be used.

    bayer: the colour pattern the user chose ("RGGB", ...), or "mono", for a file that says it wrongly."""
    from .sidecar import read_side_files
    several = not isinstance(path, (str, Path))
    p = Path(path[0] if several and len(path) else "" if several else path)
    if several and not path:
        raise RecordingError("There are no pictures in the list")
    if not p.exists():
        raise RecordingError(f"{p.name or p} is not there. Was it moved, or is its drive not connected?")
    side = read_side_files(p) if p.is_file() else None
    camera = side.meta.get_value("camera") if side else None
    end = p.suffix.lower()
    try:
        if several or p.is_dir() or end in PICTURES:
            from .pictures import open_pictures
            rec = open_pictures(list(map(Path, path)) if several else p)
        elif end == ".ser" or p.name.lower().endswith(".ser.part"):
            rec = SerRecording(p, camera)
        elif end == ".avi":
            from .avi import AviRecording
            rec = AviRecording(p)
        else:
            raise RecordingError(f"{p.name}: this kind of file cannot be read. SER, AVI that is not compressed, FITS, TIFF "
                                 f"and PNG can")
    except OSError as e:
        raise RecordingError(f"{p.name} could not be opened ({e.strerror or e})") from e
    _describe(rec, side)
    if bayer is not None:
        rec.bayer = None if bayer == "mono" or rec.colour else bayer
        if rec.bayer not in (None, *BAYER):
            raise RecordingError(f"{bayer} is no colour pattern: {', '.join(BAYER)} are")
    return rec


def _describe(rec: Recording, side) -> None:
    """Put together what the file, the settings files, the names and the tables say."""
    from . import times
    if side is not None:
        for k, v in side.meta.items():
            rec.meta.put(k, v.value, v.source)
        rec.notes += side.notes
        rec.log = side.log_for(rec.n)
        if side.bayer and rec.bayer is None and not rec.colour:
            rec.bayer = side.bayer
            rec.notes = [x for x in rec.notes if "colour pattern" not in x]
    meta = rec.meta
    _complete(rec)
    said = times.Said(start=rec.said.get("start"), local=rec.said.get("local"), fps=rec.said.get("fps"),
                      exposure_ms=meta.get_value("exposure_ms"), name=times.time_in_name(rec.path.absolute()),
                      file_date=times.file_date(rec.path))
    if side is not None:
        said.side, said.side_source = side.when, side.source
        said.fps = side.fps or said.fps
        said.clock_error_s, said.corrected = meta.get_value("clock_error_s"), meta.get_value("time_correction_s") is not None
        said.simulated = bool(meta.get_value("simulated_date"))
        # (a full disk or a crash: the imager's frame log has the times the video lost)
        if rec.times is None and side.utc is not None and (len(side.utc) >= rec.n or "end" not in side.when):
            rec.times, note = times.continued(side.utc, rec.n)
            rec.notes += [note] if note else []
    found = times.settle(rec.times, rec.n, said)
    rec.times, own = found.times, found.source
    if found.times is not None and side is not None and side.program == "imager" and own == "file":
        own = "imager"
    rec.notes += found.notes
    meta.put("time_from", found.where, "file")
    if found.correction_s is not None:
        meta.put("time_correction_s", found.correction_s, "measured")
    if rec.times is not None:
        first, last = float(rec.times[0]), float(rec.times[-1])
        for k, v in (("start", first), ("mid", (first + last) / 2), ("end", last)):
            meta.put(k, v, own)
        if last > first:
            meta.put("fps", round((rec.n - 1) / (last - first), 3), own)
    elif found.about is not None:
        meta.put("mid", found.about, "assumed")


def worst(*sources: str) -> str:
    """The least trusted of these: what a value worked out from several others is worth."""
    return max(sources, key=SOURCES.index)


def _complete(rec: Recording) -> None:
    """What follows from what is known: the pixel size from the camera, the scale from the focal length, the object from the
    names."""
    m = rec.meta
    sensor = sensor_of(m.get_value("camera"))
    if sensor and "pixel_um" not in m:
        m.put("pixel_um", sensor.pixel_um, "file")
    if "focal_mm" not in m and (f := re.search(r"\bf\s*=\s*(\d+(?:\.\d+)?)\s*mm", m.get_value("telescope", ""))):
        if float(f[1]) > 0:  # ("C11 f=6250mm (2500mm x2.5)": older recordings of the imager have it only there)
            m.put("focal_mm", float(f[1]), m.source("telescope"))
    px, focal = m.get("pixel_um"), m.get("focal_mm")
    if "scale" not in m and px and focal:
        m.put("scale", 206.265 * px.value * (m.get_value("binning") or 1) / focal.value, worst(px.source, focal.source))
    if "object" not in m:
        m.put("object", object_of(m.get_value("target")), m.source("target") or "file")
        m.put("object", object_of(rec.path.stem), "file")
        for folder in rec.path.absolute().parts[-2:-4:-1]:  # (also when it was opened from inside its folder)
            if "object" not in m:
                m.put("object", object_of(folder), "assumed")
    if "kind" not in m:
        m.put("kind", kind_in_name(rec.path.stem) or "light", "assumed")


def utc_text(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

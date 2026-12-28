"""Single pictures as a recording: a folder or a list of FITS, TIFF or PNG files, one frame each, or a FITS cube."""
from __future__ import annotations

import re
import struct
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .fits import Fits, FitsError, read_fits, read_header, true_values
from .names import filter_of, object_of
from .recording import BAYER, PICTURES, VIDEOS, FrameFile, Recording, RecordingError, look_at_numbers, sensor_of
from .times import plausible, time_in_name

MOST_PIXELS = 1_000_000_000  # of one picture
_FITS = (".fit", ".fits", ".fts")


def _natural(p: Path) -> list:
    """Sorts frame_2 before frame_10."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)]


def picture_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from the file's header, without unpacking it; None: this cannot be told or the file is damaged."""
    try:
        if path.suffix.lower() in _FITS:
            s = read_header(path).shape
            return (s[2], s[1]) if len(s) == 3 and s[2] != 3 else (s[1], s[0])
        with open(path, "rb") as f:
            head = f.read(26)
            if head.startswith(b"\x89PNG") and len(head) >= 24:
                return struct.unpack(">II", head[16:24])
            if head[:4] in (b"II*\0", b"MM\0*"):
                order = "<" if head[:1] == b"I" else ">"
                f.seek(struct.unpack(order + "I", head[4:8])[0])
                tags = {}
                for _ in range(min(500, struct.unpack(order + "H", f.read(2))[0])):
                    tag, kind, _, value = struct.unpack(order + "HHI4s", f.read(12))
                    if tag in (256, 257):
                        tags[tag] = struct.unpack(order + ("H" if kind == 3 else "I"), value[:2] if kind == 3 else value)[0]
                return tags[256], tags[257]
            if head[:2] == b"BM" and len(head) >= 26:
                w, h = struct.unpack("<ii", head[18:26])
                return w, abs(h)
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                for _ in range(1000):
                    mark, n = struct.unpack(">2sH", f.read(4))
                    if mark[0] != 0xFF:
                        return None
                    if mark[1] in (0xC0, 0xC1, 0xC2):
                        h, w = struct.unpack(">xHH", f.read(5))
                        return w, h
                    f.seek(n - 2, 1)
    except (OSError, struct.error, KeyError, FitsError):
        pass
    return None


def read_stored(path: str | Path) -> tuple[np.ndarray, Fits | None]:
    """A picture as it is stored: uint8, uint16 or float32, (h, w) or (h, w, 3) red, green, blue. FITS: with its header."""
    path = Path(path)
    size = picture_size(path)
    if size is None:
        try:
            if path.suffix.lower() in _FITS:
                read_header(path)  # (it says why)
        except (FitsError, OSError) as e:
            raise RecordingError(str(e)) from e
        raise RecordingError(f"{path.name} is not a picture this program can read, or it is damaged")
    if not 0 < size[0] * size[1] <= MOST_PIXELS:
        raise RecordingError(f"{path.name} is damaged, or too large ({size[0]} × {size[1]} pixels)")
    if path.suffix.lower() in _FITS:
        try:
            return read_fits(path)
        except (FitsError, OSError) as e:
            raise RecordingError(str(e)) from e
    level = cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # (no lines about tags it does not know)
    try:
        a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    except (cv2.error, OSError) as e:
        raise RecordingError(f"{path.name} could not be read: it is damaged") from e
    finally:
        cv2.utils.logging.setLogLevel(level)
    if a is None:
        raise RecordingError(f"{path.name} could not be read: it is damaged, or of a kind this program does not know")
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] <= 2 else cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB)  # (without transparency)
    if a.dtype not in (np.uint8, np.uint16):
        a = a.astype(np.float32)
    return a, None


def open_pictures(where: Path | list[Path]) -> Recording:
    """The folder's pictures of the kind it has most of, or those in the list, in the order of their names."""
    if isinstance(where, list):
        files = where
    elif where.is_dir():
        all_files = [p for p in where.iterdir() if p.is_file() and not p.name.startswith(".")]
        ends = Counter(p.suffix.lower() for p in all_files if p.suffix.lower() in PICTURES)
        if not ends:
            videos = sum(p.suffix.lower() in VIDEOS for p in all_files)
            raise RecordingError(f"The folder {where.name} holds {videos} recordings: open one of them, or the night" if videos
                                 else f"The folder {where.name} holds no pictures and no recordings")
        kind = ends.most_common(1)[0][0]
        files = sorted((p for p in all_files if p.suffix.lower() == kind), key=_natural)
    else:
        files = [where]
    for p in files:
        if not p.is_file():
            raise RecordingError(f"{p.name} is not there")
    if len(files) == 1 and files[0].suffix.lower() in _FITS:
        try:
            fits = read_header(files[0])
        except (FitsError, OSError) as e:
            raise RecordingError(str(e)) from e
        if len(fits.shape) == 3 and fits.shape[0] != 3 and fits.shape[2] != 3:
            return FitsCube(files[0], fits)
    return PictureRecording(files, where if isinstance(where, Path) else files[0])


def _from_cards(rec: Recording, c: dict) -> None:
    """What a FITS header says about the recording. The names are those the common capture programs use."""
    put = lambda k, v: rec.meta.put(k, v, "file")  # noqa: E731

    def number(*keys: str) -> float | None:
        for k in keys:
            if isinstance(c.get(k), (int, float)) and not isinstance(c.get(k), bool):
                return float(c[k])
        return None

    exposure = number("EXPTIME", "EXPOSURE")
    put("exposure_ms", exposure * 1000 if exposure else None)
    for name, *keys in (("gain", "GAIN"), ("offset", "OFFSET"), ("temperature_c", "CCD-TEMP"), ("focal_mm", "FOCALLEN"),
                        ("aperture_mm", "APTDIA")):
        put(name, number(*keys) or None)
    binning, pixel = number("XBINNING") or 1, number("XPIXSZ")
    put("binning", int(binning))
    put("pixel_um", pixel / binning if pixel else None)  # (XPIXSZ is that of the binned pixel)
    for name, key in (("camera", "INSTRUME"), ("telescope", "TELESCOP"), ("target", "OBJECT"), ("observer", "OBSERVER")):
        put(name, str(c[key]) if c.get(key) else None)
    put("filter", filter_of(str(c.get("FILTER") or "")))
    put("object", object_of(str(c.get("OBJECT") or "")))
    kind = re.search(r"flat|dark", str(c.get("IMAGETYP") or "").lower())
    put("kind", kind[0] if kind else None)


def _date(c: dict) -> float | None:
    text = re.sub(r"(\.\d{6})\d+", r"\1", str(c.get("DATE-OBS") or "")).replace("Z", "")
    try:
        d = datetime.fromisoformat(text)
    except ValueError:
        return None
    t = d.replace(tzinfo=d.tzinfo or timezone.utc).timestamp()
    return t if plausible(t) else None


def _pattern(c: dict, upside_down: bool, rows: int) -> str | None:
    p = str(c.get("BAYERPAT") or "").strip().upper()
    if p not in BAYER:
        return None
    return p[2:] + p[:2] if upside_down and rows % 2 == 0 else p


class PictureRecording(Recording):
    def __init__(self, files: list[Path], path: Path) -> None:
        super().__init__(path)
        first, fits = read_stored(files[len(files) // 2])
        self.height, self.width = first.shape[:2]
        fit = [p for p in files if picture_size(p) == (self.width, self.height)]
        if len(fit) < len(files):
            self.notes.append(f"{len(files) - len(fit)} of {len(files)} pictures have another size than the rest, or are "
                              f"damaged, and are left out")
        self.files, self.n = fit, len(fit)
        if not fit:
            raise RecordingError(f"{path.name} cannot be read: it is damaged")
        self.colour, self._type = first.ndim == 3, first.dtype
        if fits is not None:
            _from_cards(self, fits.cards)
            self.bayer = None if self.colour else _pattern(fits.cards, fits.upside_down, self.height)
        self._range = 1.0
        if self._type == np.uint8:
            self.full = 255.0
        else:
            some = [first if i == len(fit) // 2 else read_stored(fit[i])[0] for i in self.spread(5)]
            if self._type == np.uint16:
                sensor = sensor_of(self.meta.get_value("camera"))
                self.full = look_at_numbers([s.reshape(len(s), -1) for s in some if s.dtype == np.uint16], 16,
                                            sensor.bits if sensor else None).full
            else:  # (numbers with a decimal point: from 0 to 1, or of any size: made into 16 bit)
                self.full = 65535.0
                top = max(float(np.nanmax(s)) for s in some)
                self._range = 1.0 if top <= 1.0 else 65535.0 if top <= 65535 else top
                self.notes.append("These pictures have numbers with a decimal point: they are read as 16 bit")
        found = [_date(read_header(p).cards) if p.suffix.lower() in _FITS else None for p in fit]
        if not any(found):
            named = [time_in_name(p) for p in fit]
            found = [x.t if x else None for x in named] if len({x.t for x in named if x}) > 1 else found
        if any(found):
            self.times = np.array([np.nan if t is None else t for t in found])

    def raw(self, i: int) -> np.ndarray:
        p = self.files[self._index(i)]
        a, _ = read_stored(p)
        if a.shape != ((self.height, self.width, 3) if self.colour else (self.height, self.width)) or a.dtype != self._type:
            raise RecordingError(f"{p.name} is another kind of picture than the rest: take it out of the folder")
        if a.dtype == np.float32:
            a = (np.clip(np.nan_to_num(a), 0, self._range) * (65535.0 / self._range) + 0.5).astype(np.uint16)
        a.flags.writeable = False
        return a


class FitsCube(Recording):
    """One FITS file with many frames in it."""

    def __init__(self, path: Path, fits: Fits) -> None:
        super().__init__(path)
        self.n, self.height, self.width = fits.shape
        self._fits, self._file = fits, FrameFile(path)
        if fits.type not in ("u1", ">i2"):
            raise RecordingError(f"{path.name}: a FITS cube must have 8 or 16 bits per pixel")
        _from_cards(self, fits.cards)
        self.bayer = _pattern(fits.cards, fits.upside_down, self.height)
        self.full = 255.0
        if fits.type == ">i2":
            sensor = sensor_of(self.meta.get_value("camera"))
            self.full = look_at_numbers([self.raw(i) for i in self.spread(8)], 16, sensor.bits if sensor else None).full
        self.said["start"] = _date(fits.cards)

    def raw(self, i: int) -> np.ndarray:
        size = np.dtype(self._fits.type).itemsize * self.width * self.height
        a = true_values(self._file.read(self._fits.offset + self._index(i) * size, (self.height, self.width), self._fits.type),
                        self._fits)
        if a.dtype == np.float32:
            a = np.clip(a + 0.5, 0, 65535).astype(np.uint16)
        if self._fits.upside_down:
            a = np.ascontiguousarray(a[::-1])
        a.flags.writeable = False
        return a

    def close(self) -> None:
        self._file.close()

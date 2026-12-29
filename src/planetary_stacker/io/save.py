"""Saving pictures, linear stacks and settings, and reading them back.

Three rules: an existing file is never replaced (a free name is found: "name_2.png"), a file is complete or not there at all (it
is written under another name first), and what comes out can be read by other programs.
"""
from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import struct
import threading
import time
import zlib
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np

from .. import __version__
from ..files import put
from ..model import FinishSettings, Meta

PROGRAM = f"Planetary Stacker {__version__}"
JPEG_QUALITY = 95


class SaveError(ValueError):
    """Why nothing was saved, for the user."""


def below(e: BaseException | None) -> OSError | None:
    """The system's own error in or under an error of ours."""
    while e is not None and not isinstance(e, OSError):
        e = e.__cause__
    return e


def is_full(e: BaseException) -> bool:
    """The disk is full, or what the user may use of it."""
    o = below(e)
    full = errno.ENOSPC, getattr(errno, "EDQUOT", -1)
    return o is not None and (o.errno in full or getattr(o, "winerror", 0) in (39, 112, 1295))


def full_text(folder: str | Path | None = None) -> str:
    """The one sentence for a full disk, wherever it is noticed."""
    return f"The disk{f' with {folder}' if folder else ''} is full. Make room, or choose another folder for the results"


# --- names and safe writing ---------------------------------------------------------------------------------------------------


def free_name(path: str | Path) -> Path:
    """This name, or the first of name_2, name_3 ... that no file has."""
    path = Path(path)
    p, k = path, 1
    while p.exists():
        k += 1
        p = path.with_name(f"{path.stem}_{k}{path.suffix}")
    return p


def _give_name(part: Path, path: Path) -> Path:
    """Rename a finished file to its name, or to a free one: another program may take the name in this moment."""
    waits = [0.2, 0.5, 1.0, 2.0]  # (a virus scanner or a sync program may hold a new file for a moment)
    while True:
        p = free_name(path)
        try:
            if os.name == "nt":
                os.rename(part, p)  # (fails when it exists)
            else:
                try:
                    os.link(part, p)
                except FileExistsError:
                    raise
                except OSError:  # (a USB stick knows no links)
                    if p.exists():
                        raise FileExistsError(p) from None
                    os.rename(part, p)
                else:
                    part.unlink()
            return p
        except FileExistsError:
            continue
        except PermissionError:
            if not waits:
                raise
            time.sleep(waits.pop(0))


def write_new(path: str | Path, write: Callable[[BinaryIO], object], replace: bool = False) -> Path:
    """Make a file without ever leaving half of one: `write` gets the open file. Returns the name it got in the end.
    replace: an existing file of this name is replaced, in one go."""
    path = Path(path)
    part = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            put(part, path)
            return path
        return _give_name(part, path)
    except OSError as e:
        why = f". {full_text(path.parent)}" if is_full(e) else f" in {path.parent}: {e.strerror or e}"
        raise SaveError(f"{path.name} could not be saved{why}") from e
    finally:
        with contextlib.suppress(NotADirectoryError):  # (a file lies where the folder should be)
            part.unlink(missing_ok=True)


def winjupos_name(time: float, object: str, tag: str = "") -> str:  # noqa: A002
    """A name WinJUPOS understands, without the ending: "2026-12-16-2134_5-Jupiter-derotated". time: UTC seconds of the middle;
    object: the imager's key or free text. The same as the imager's own names."""
    from planetary_imager.capture.naming import winjupos_stem
    return winjupos_stem(object.capitalize() if object.islower() else object, time, tag)


# --- pictures to look at ------------------------------------------------------------------------------------------------------


def _whole_numbers(image: np.ndarray, bits: int) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim not in (2, 3) or a.ndim == 3 and a.shape[2] != 3 or not a.size:
        raise SaveError(f"This is no picture (its shape is {a.shape})")
    if bits not in (8, 16):
        raise SaveError(f"{bits} bits: a picture is saved with 8 or 16")
    top = (1 << bits) - 1
    a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(a, 0.0, 1.0) * top + 0.5).astype(np.uint8 if bits == 8 else np.uint16)


def describe(meta: Meta | None) -> str:
    """One line about a picture for the file itself. (No observer and no place: pictures are passed on.)"""
    if not meta:
        return ""
    get = meta.get_value
    mid = get("mid")
    when = datetime.fromtimestamp(mid, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if mid else None
    if when and meta.source("mid") == "assumed":
        when += " (assumed)"
    scale = get("scale")
    parts = [(get("object") or "").capitalize() or get("target"), when, get("telescope"), get("camera"),
             f"filter {get('filter')}" if get("filter") else None,
             f"{scale:.4g} arcsec per pixel of the recording" if scale else None]
    return ", ".join(str(p) for p in parts if p)


def _png(a: np.ndarray, texts: dict[str, str]) -> bytes:
    ok, data = cv2.imencode(".png", a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise SaveError("The PNG picture could not be made")
    b = data.tobytes()
    chunks = b""
    for k, v in texts.items():
        if v:
            body = b"iTXt" + k.encode("latin-1") + b"\0\0\0\0\0" + v.encode("utf-8")
            chunks += struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
    return b[:33] + chunks + b[33:]  # (behind the first chunk, which must be the header)


def _write_tiff(f: BinaryIO, a: np.ndarray, description: str = "") -> None:
    """A plain TIFF that every program reads: not compressed, colours side by side. 8, 16 bit, or 32 bit with a decimal
    point."""
    h, w = a.shape[:2]
    planes = a.shape[2] if a.ndim == 3 else 1
    a = np.ascontiguousarray(a, a.dtype.newbyteorder("<"))
    if a.nbytes > 4_200_000_000:
        raise SaveError("This picture is too large for TIFF (4 GB). Save it as FITS")
    rows = max(1, min(h, 1_000_000 // max(1, a.nbytes // h)))
    strips = (h + rows - 1) // rows
    line = a.nbytes // h
    text = {270: description, 305: PROGRAM, 306: datetime.now().strftime("%Y:%m:%d %H:%M:%S")}
    short, long, asc, ratio = 3, 4, 2, 5
    entries: list[tuple[int, int, int, bytes]] = []

    def add(tag: int, kind: int, *values) -> None:
        data = struct.pack({short: f"<{len(values)}H", long: f"<{len(values)}I", ratio: f"<{len(values)}I"}[kind], *values)
        entries.append((tag, kind, len(values) // (2 if kind == ratio else 1), data))

    add(256, long, w)
    add(257, long, h)
    add(258, short, *[a.itemsize * 8] * planes)
    add(259, short, 1)
    add(262, short, 2 if planes == 3 else 1)
    add(273, long, *[8 + i * rows * line for i in range(strips)])
    add(274, short, 1)
    add(277, short, planes)
    add(278, long, rows)
    add(279, long, *[min(rows, h - i * rows) * line for i in range(strips)])
    add(282, ratio, 72, 1)
    add(283, ratio, 72, 1)
    add(284, short, 1)
    add(296, short, 2)
    add(339, short, *[3 if a.dtype.kind == "f" else 1] * planes)
    for tag, t in text.items():
        if t:
            b = t.encode("ascii", "replace") + b"\0"
            entries.append((tag, asc, len(b), b))
    entries.sort()
    at = 8 + a.nbytes + (a.nbytes & 1)
    extra, extra_at, table = b"", at + 2 + 12 * len(entries) + 4, b""
    for tag, kind, n, data in entries:
        if len(data) <= 4:
            value = data.ljust(4, b"\0")
        else:
            value = struct.pack("<I", extra_at + len(extra))
            extra += data + b"\0" * (len(data) & 1)
        table += struct.pack("<HHI", tag, kind, n) + value
    f.write(b"II*\0" + struct.pack("<I", at))
    f.write(a.data)
    f.write(b"\0" * (a.nbytes & 1) + struct.pack("<H", len(entries)) + table + b"\0\0\0\0" + extra)


def save_picture(path: str | Path, image: np.ndarray, bits: int = 16, meta: Meta | None = None,
                 made: FinishSettings | None = None) -> Path:
    """Save a finished picture (0..1, (h, w) or (h, w, 3) red, green, blue) as PNG, TIFF (8 or 16 bit) or JPEG, by the name's
    ending. Returns the file really written: an existing one is left alone and the new one gets another name.
    made: the settings that the picture was made with. A PNG keeps them all, and every kind says when a trained network took
    out the noise."""
    path = Path(path)
    end, about, settings = path.suffix.lower(), describe(meta), ""
    if made is not None:
        from ..finish.numbers import as_options
        from ..finish.recipe import built_in
        usual = built_in(meta.get_value("object") if meta else None).finish
        settings = "Settings: " + (as_options(made, usual).replace("--set ", "") or "as usual")
        if made.trained_noise:
            about += f"{', ' if about else ''}noise taken out by a trained network"
    if end == ".png":
        data = _png(_whole_numbers(image, bits), {"Description": about, "Software": PROGRAM, "Comment": settings})
        return write_new(path, lambda f: f.write(data))
    if end in (".tif", ".tiff"):
        a = _whole_numbers(image, bits)
        return write_new(path, lambda f: _write_tiff(f, a, about))
    if end in (".jpg", ".jpeg"):
        a = _whole_numbers(image, 8)
        ok, jpeg = cv2.imencode(".jpg", a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [
            cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        if not ok:
            raise SaveError("The JPEG picture could not be made (it may be larger than 65535 pixels)")
        return write_new(path, lambda f: f.write(jpeg.tobytes()))
    raise SaveError(f"{path.name}: pictures are saved as .png, .tif or .jpg")


# --- linear pictures ----------------------------------------------------------------------------------------------------------


def _iso(t: float | None) -> str | None:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] if t else None


def fits_cards(meta: Meta | None) -> list[tuple]:
    """What is known, under the names that FITS and the common programs use."""
    get = (meta or Meta()).get_value
    binning, pixel, exposure = get("binning") or 1, get("pixel_um"), get("exposure_ms")
    mid = _iso(get("mid"))
    pixel = pixel * binning if pixel else None
    assumed = "worked out, not recorded" if meta and meta.source("mid") == "assumed" else "UTC"
    return [
        ("OBJECT", (get("object") or "").capitalize() or get("target"), ""),
        ("DATE-OBS", _iso(get("start")) or mid, f"start, {assumed}"), ("DATE-AVG", mid, f"middle, {assumed}"),
        ("DATE-END", _iso(get("end")), f"end, {assumed}"), ("TIMESYS", "UTC" if mid else None, ""),
        ("INSTRUME", get("camera"), "camera"), ("TELESCOP", get("telescope"), ""), ("FILTER", get("filter"), ""),
        ("EXPTIME", exposure / 1000 if exposure else None, "s, of one frame"), ("GAIN", get("gain"), ""),
        ("OFFSET", get("offset"), ""),
        ("CCD-TEMP", get("temperature_c"), "degrees C"), ("FOCALLEN", get("focal_mm"), "mm"),
        ("APTDIA", get("aperture_mm"), "mm"),
        ("XBINNING", binning if pixel else None, ""), ("YBINNING", binning if pixel else None, ""),
        ("XPIXSZ", pixel, "um, binned"), ("YPIXSZ", pixel, "um, binned"),
        ("SCALE", get("scale"), "arcsec per pixel"), ("SWCREATE", PROGRAM, ""),
    ]


def save_linear(path: str | Path, image: np.ndarray, meta: Meta | None = None) -> Path:
    """Save a linear picture as it is, nothing clipped or stretched, with 32-bit numbers: .fits (with everything known in its
    header) or .tif. meta's "scale" must be that of this picture. Returns the file really written."""
    path = Path(path)
    a = np.asarray(image, np.float32)
    if a.ndim not in (2, 3) or a.ndim == 3 and a.shape[2] != 3 or not a.size:
        raise SaveError(f"This is no picture (its shape is {a.shape})")
    end = path.suffix.lower()
    if end in (".fit", ".fits", ".fts"):
        from .fits import BLOCK, fits_bytes
        head, data = fits_bytes(a, fits_cards(meta))

        def write(f: BinaryIO) -> None:
            f.write(head)
            f.write(data.data)
            f.write(b"\0" * (-data.nbytes % BLOCK))
        return write_new(path, write)
    if end in (".tif", ".tiff"):
        return write_new(path, lambda f: _write_tiff(f, a, describe(meta)))
    raise SaveError(f"{path.name}: linear pictures are saved as .fits or .tif")


def load_picture(path: str | Path) -> tuple[np.ndarray, Meta]:
    """A picture from a file as float32, (h, w) or (h, w, 3) red, green, blue, and what its file says about it. 8 and 16 bit
    become 0..1; numbers with a decimal point stay as they are."""
    from .pictures import read_stored
    from .recording import RecordingError
    a, fits = read_stored(path)
    if a.ndim == 3 and a.shape[2] != 3:
        raise RecordingError(f"{Path(path).name} holds {a.shape[0]} pictures: open it as a recording")
    if a.dtype != np.float32:
        a = a.astype(np.float32) / (255.0 if a.dtype == np.uint8 else 65535.0)
    return a, header_says(path, fits)


def header_says(path: str | Path, fits) -> Meta:
    """What the header of a picture's file says about it. fits: its header (fits.Fits); None: a file that has none."""
    from .pictures import _from_cards
    from .recording import Recording
    holder = Recording(path)
    if fits is not None:
        _from_cards(holder, fits.cards)
        for name, key in (("start", "DATE-OBS"), ("mid", "DATE-AVG"), ("end", "DATE-END")):
            try:
                t = datetime.fromisoformat(str(fits.cards.get(key))).replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                continue
            holder.meta.put(name, t, "file")
        scale = fits.cards.get("SCALE")
        holder.meta.put("scale", float(scale) if isinstance(scale, (int, float)) and scale > 0 else None, "file")
    return holder.meta


# --- settings beside a result -------------------------------------------------------------------------------------------------


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return v.name  # (no folders: the file may be passed on)
    if isinstance(v, (set, tuple)):
        return list(v)
    raise TypeError(f"{type(v).__name__} cannot be saved as JSON")


def _no_nan(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {str(k): _no_nan(x) for k, x in v.items()}
    return [_no_nan(x) for x in v] if isinstance(v, (list, tuple)) else v


def save_settings(path: str | Path, settings: dict, replace: bool = False) -> Path:
    """Keep settings as a small JSON text beside a result. Returns the file really written; replace: the same file again."""
    data = json.dumps(_no_nan({"program": PROGRAM, **settings}), default=_plain, indent=1, ensure_ascii=False).encode("utf-8")
    return write_new(path, lambda f: f.write(data + b"\n"), replace)


def load_settings(path: str | Path) -> dict:
    """What save_settings kept. SaveError: why it cannot be read."""
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise SaveError(f"{path.name} could not be read: {e.strerror or e}") from e
    except ValueError as e:
        raise SaveError(f"{path.name} is damaged, or not a settings file of this program") from e
    if not isinstance(d, dict):
        raise SaveError(f"{path.name} is not a settings file of this program")
    return d

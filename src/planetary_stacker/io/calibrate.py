"""Flats and darks: made into masters, found by themselves when they belong to a recording, and taken out of its frames.

A dark holds what the camera shows without light (hot pixels, glow), a flat what telescope and camera do to even light (dust,
darker corners). Both belong to places on the sensor, so they are only used when they show the same pixels, taken in the same
way.

The masters are kept in the user's cache folder ($PLANETARY_STACKER_CACHE chooses another one), never beside the recordings.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job
from .names import kind_in_name
from .recording import Recording, RecordingError, is_recording, looks_like_bayer, open_recording
from .sidecar import _read_text, candidates, parse_settings

log = logging.getLogger(__name__)

MOST_FRAMES = 300  # of a flat or dark: more change nothing that can be seen
CLIP = 3.0  # values further from the mean than so many sigma are left out
DARKEST = 0.2  # a part of a flat darker than this share of its mean is not brightened further
HIGHEST_BLACK = 0.06  # a black level above this share of full scale is no black level
CACHE_BYTES = 1_000_000_000
VERSION = 1  # of the masters in the cache


# --- the calibration ----------------------------------------------------------------------------------------------------------


@dataclass
class Calibration:
    """What is taken out of every raw frame, before anything else is done with it.

    `flat`: the light each pixel gets, 1 on average (of each colour of a raw frame apart); `dark`: what it shows without light,
    1.0 = full scale. Each with the place of its top left corner on the sensor, or None when nobody knows it (then it is that of
    the frames). `black`: the black level. It is still in the frames afterwards: only its unevenness is gone."""

    flat: np.ndarray | None = None
    dark: np.ndarray | None = None
    black: float = 0.0
    flat_at: tuple[int, int] | None = None
    dark_at: tuple[int, int] | None = None
    at: tuple[int, int] | None = None  # the recording's own place, where a frame does not say another
    flat_file: str | None = None
    dark_file: str | None = None
    _ready: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def apply(self, frame: np.ndarray, roi_xy: tuple[float, float] | None = None) -> np.ndarray:
        """A new, corrected frame. frame: float32, 1.0 = full scale (raw / Recording.full), (h, w) raw or mono, or (h, w, 3).
        roi_xy: where its top left corner was on the sensor, when that moves (`log["roi_x"][i], log["roi_y"][i]`)."""
        gain, add = self._maps(frame.shape, roi_xy)
        out = frame
        if gain is not None:
            out = cv2.multiply(out, gain)
        if add is not None:
            out = cv2.add(out, add)
        return out.copy() if out is frame else out

    def _maps(self, shape: tuple[int, ...], roi_xy) -> tuple[np.ndarray | None, np.ndarray | None]:
        """frame * gain + add does it all in one go."""
        at = self.at
        if roi_xy is not None and all(v is not None and math.isfinite(v) for v in roi_xy):
            at = int(roi_xy[0]), int(roi_xy[1])
        key = at, shape
        with self._lock:
            if key in self._ready:
                return self._ready[key]
        gain = add = None
        if self.flat is not None:
            gain = 1.0 / np.maximum(_window(self.flat, self.flat_at, at, shape, 1.0), DARKEST)
            add = self.black * (1.0 - gain)
        if self.dark is not None:
            dark = _window(self.dark, self.dark_at, at, shape, self.black)
            add = self.black - (dark if gain is None else dark * gain)
        done = tuple(None if m is None else m.astype(np.float32) for m in (gain, add))
        with self._lock:
            if len(self._ready) >= 16:
                self._ready.pop(next(iter(self._ready)))
            self._ready[key] = done
        return done


def _window(master: np.ndarray, its: tuple[int, int] | None, at: tuple[int, int] | None, shape: tuple[int, ...],
            other: float) -> np.ndarray:
    """The part of a master that a frame shows; `other` where the master does not reach."""
    x, y = (at[0] - its[0], at[1] - its[1]) if at is not None and its is not None else (0, 0)
    h, w = shape[:2]
    if master.ndim != len(shape):
        raise ValueError("raw frames cannot be corrected with a flat or dark in colour, or the other way round")
    if x >= 0 and y >= 0 and x + w <= master.shape[1] and y + h <= master.shape[0]:
        return master[y:y + h, x:x + w]
    out = np.full(shape, other, np.float32)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(master.shape[1], x + w), min(master.shape[0], y + h)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = master[y0:y1, x0:x1]
    return out


# --- masters ------------------------------------------------------------------------------------------------------------------


def make_master(rec: Recording, kind: str, job: Job | None = None) -> np.ndarray:
    """The mean of a flat's or dark's frames in the file's own numbers, without values that stray from the others at the same
    pixel (a satellite, a cosmic ray). kind "flat": a lamp that flickers is evened out."""
    job, which = job or Job(), rec.spread(MOST_FRAMES)
    n = len(which)
    total = square = None
    levels = []
    for k, i in enumerate(which):
        job.step(0.5 * k / n, f"Reading the {kind}")
        a = rec.raw(i).astype(np.float32)
        if total is None:
            total, square = np.zeros(a.shape, np.float64), np.zeros(a.shape, np.float64)
        levels.append(cv2.mean(a)[0] or 1.0)
        if kind == "flat":
            a *= levels[0] / levels[-1]
        cv2.accumulate(a, total)
        cv2.accumulateSquare(a, square)
    mean = total / n
    if n < 5:
        return mean.astype(np.float32)
    sigma = np.sqrt(np.maximum(square / n - mean * mean, 0.0)) * CLIP
    low, high = (mean - np.maximum(sigma, 1.5)).astype(np.float32), (mean + np.maximum(sigma, 1.5)).astype(np.float32)
    total[:] = 0.0
    count = np.zeros(mean.shape, np.float32)
    for k, i in enumerate(which):
        job.step(0.5 + 0.5 * k / n)
        a = rec.raw(i).astype(np.float32)
        if kind == "flat":
            a *= levels[0] / levels[k]
        ok = (a >= low) & (a <= high)
        total += np.where(ok, a, 0.0)
        count += ok
    return np.where(count > 0, total / np.maximum(count, 1), mean).astype(np.float32)


def even_light(master: np.ndarray, black: float | np.ndarray, raw_colour: bool) -> np.ndarray:
    """A flat's master as shares of its mean light, each colour by itself: the lamp's colour is not to change the picture's.
    black: what it shows without light, one number or one for each pixel."""
    out = (master - black).astype(np.float32)
    parts = [out[y::2, x::2] for y in (0, 1) for x in (0, 1)] if raw_colour and out.ndim == 2 else (
        [out[..., c] for c in range(3)] if out.ndim == 3 else [out])
    for p in parts:  # (views: written in place)
        p /= max(float(p.mean()), 1e-6)
    return out


def cache_folder() -> Path:
    if own := os.environ.get("PLANETARY_STACKER_CACHE"):
        return Path(own)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "Planetary Stacker" / "cache"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "planetary-stacker"


def master_of(rec: Recording, kind: str, job: Job | None = None) -> np.ndarray:
    """make_master, kept in the cache folder: the next recording of the night has it at once."""
    st = rec.path.stat()
    key = hashlib.sha256(f"{VERSION}|{rec.path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{kind}".encode()).hexdigest()[:24]
    file = cache_folder() / f"{kind}-{key}.npy"
    try:
        a = np.load(file, allow_pickle=False)
        if a.shape[:2] == (rec.height, rec.width) and a.dtype == np.float32:
            os.utime(file)  # (used: it stays longer)
            return a
    except (OSError, ValueError, EOFError):
        pass
    a = make_master(rec, kind, job)
    part = file.with_name(f"{file.name}.{os.getpid()}-{threading.get_ident()}.part")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "wb") as f:
            np.save(f, a)
        part.replace(file)
        _tidy(file.parent)
    except OSError:  # (a full disk: it is made again the next time)
        log.info("the %s could not be kept in %s", kind, file.parent)
        part.unlink(missing_ok=True)
    return a


def _tidy(folder: Path) -> None:
    """The longest unused masters go when there are too many."""
    files = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in folder.glob("*.npy")), reverse=True)
    size = 0
    for _, n, p in files:
        size += n
        if size > CACHE_BYTES:
            p.unlink(missing_ok=True)
    for p in folder.glob("*.part"):  # (left behind by a crash)
        if time.time() - p.stat().st_mtime > 86400:
            p.unlink(missing_ok=True)


# --- finding them -------------------------------------------------------------------------------------------------------------


def kind_of(path: Path) -> str:
    """"flat", "dark" or "light": from the settings file, else from the file's name."""
    for p in candidates(path):
        if p.is_file() and (text := _read_text(p)) is not None and (side := parse_settings(text)) is not None:
            if kind := side.meta.get_value("kind"):
                return kind
            break
    return kind_in_name(path.stem) or "light"


def _folders(path: Path) -> list[Path]:
    """Where flats and darks of a recording may be: beside it, in a folder of their own there, and in the folders of the days
    before and after (the imager makes one for each day, and a night has two)."""
    here = path.parent
    out = [here] + [p for base in (here, here.parent) if base.is_dir() for p in sorted(base.iterdir())
                    if p.is_dir() and re.fullmatch(r"(master)?_?(flats?|darks?|calibration)", p.name, re.IGNORECASE)]
    try:
        day = date.fromisoformat(here.name)
        out += [p for d in (-1, 1) if (p := here.with_name((day + timedelta(days=d)).isoformat())).is_dir()]
    except (ValueError, OverflowError):
        pass
    return out


def _area(rec: Recording) -> tuple[int, int] | None:
    roi = rec.meta.get_value("roi")
    return (int(roi[0]), int(roi[1])) if roi else None


def _reach(light: Recording, master: Recording) -> float:
    """How much of what the recording shows the flat or dark shows too, 0..1; the places on the sensor are known."""
    at, its = _area(light), _area(master)
    xs, ys = light.log.get("roi_x"), light.log.get("roi_y")
    places = {at}
    if light.meta.get_value("roi_moves") and xs is not None and ys is not None:
        places = {(int(x), int(y)) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)} or places
    shares = []
    for x, y in places:
        w = min(x + light.width, its[0] + master.width) - max(x, its[0])
        h = min(y + light.height, its[1] + master.height) - max(y, its[1])
        shares.append(max(0, w) * max(0, h) / (light.width * light.height))
    return float(np.mean(shares))


def why_not(light: Recording, master: Recording, kind: str) -> str | None:
    """Why a flat or dark does not belong to a recording, as the end of a sentence; None: it fits."""
    a, b = light.meta, master.meta

    def differ(name: str) -> bool:
        return name in a and name in b and a.get_value(name) != b.get_value(name)

    if differ("camera"):
        return f"it was taken with another camera ({b.get_value('camera')})"
    if light.colour != master.colour:
        return "one of the two is raw, the other in colour already"
    if light.raw(0).dtype != master.raw(0).dtype:
        return "one of the two has 8 bits, the other 16"
    if (a.get_value("binning") or 1) != (b.get_value("binning") or 1):
        return "it was taken with another binning"
    if differ("gain"):
        return f"it was taken at gain {b.get_value('gain')}, the recording at {a.get_value('gain')}"
    if kind == "dark":
        if differ("offset"):
            return f"it was taken at offset {b.get_value('offset')}, the recording at {a.get_value('offset')}"
        here, there = a.get_value("exposure_ms"), b.get_value("exposure_ms")
        if here and there and abs(there / here - 1) > 0.02:
            return f"it was exposed for {there:.4g} ms, the recording for {here:.4g} ms"
    else:
        here, there = a.get_value("focal_mm"), b.get_value("focal_mm")
        if here and there and abs(there / here - 1) > 0.02:
            return f"it was taken at a focal length of {there:.0f} mm, the recording at {here:.0f} mm"
        if differ("filter"):  # (the dust on it; one that does not say its filter may be the right one)
            return f"it was taken through the filter {b.get_value('filter')}, the recording through {a.get_value('filter')}"
    if b.get_value("roi_moves"):
        return "the image area moved on the sensor while it was recorded"
    if a.get_value("roi_moves") and "roi_x" not in light.log:
        return "the image area moved on the sensor during the recording, and there is no frame log (.csv) to say where it was"
    if _area(light) is not None and _area(master) is not None:
        reach = _reach(light, master)
        if a.get_value("roi_moves") and reach < 0.9:
            return "the image area moved on the sensor during the recording, further than it reaches"
        if not a.get_value("roi_moves") and reach < 1.0:
            return "it shows another part of the sensor"
    elif (light.width, light.height) != (master.width, master.height):
        return f"its pictures have {master.width} × {master.height} pixels, the recording's {light.width} × {light.height}"
    return None


def _black_of(rec: Recording) -> float:
    """The black level as a share of full scale: the darkest part of the recording's frames, if that is dark enough. (Of small
    areas, not of pixels: the darkest pixels are only the noisiest ones.)"""
    a = np.mean([rec.raw(i).astype(np.float32) for i in rec.spread(5)], axis=0) / rec.full
    a = cv2.resize(a, (max(1, rec.width // 8), max(1, rec.height // 8)), interpolation=cv2.INTER_AREA)
    low = float(np.percentile(a, 2))
    return low if low <= HIGHEST_BLACK else 0.0


def find_calibration(path: str | Path, flat: bool = True, dark: bool = True,
                     job: Job | None = None) -> tuple[Calibration | None, list[str]]:
    """The flat and the dark that belong to a recording, ready to use, or None; and plain sentences about those that were found
    but are not used, with the reason. Nothing is said when there are none."""
    path, notes, job = Path(path), [], job or Job()
    wanted = [k for k, on in (("flat", flat), ("dark", dark)) if on]
    found: dict[str, list[Path]] = {k: [] for k in wanted}
    if not path.is_file():
        return None, []
    try:
        for folder in _folders(path):
            for p in sorted(folder.iterdir()):
                if p != path and is_recording(p) and p.is_file() and (kind := kind_of(p)) in found:
                    found[kind].append(p)
    except OSError as e:  # (a folder that may not be read, a drive that is gone)
        log.info("looking for flats and darks: %s", e)
    if not any(found.values()) or kind_of(path) != "light":
        return None, []
    masters: dict[str, tuple[np.ndarray, Recording]] = {}
    with open_recording(path) as light:
        when = light.meta.get_value("mid") or 0.0
        for kind in wanted:
            opened: list[tuple[tuple, Recording]] = []
            for p in found[kind]:
                try:
                    rec = open_recording(p)
                except RecordingError as e:
                    notes.append(f"The {kind} {p.name} is not used: {e}")
                    continue
                m = rec.meta
                opened.append(((m.get_value("made_for") != path.name, abs((m.get_value("mid") or 0.0) - when)), rec))
            opened.sort(key=lambda x: x[0])
            why = None
            for _, rec in opened:
                reason = why_not(light, rec, kind)
                if reason is None:
                    master = master_of(rec, kind, job)
                    reason = _useless(master / rec.full, kind)
                if reason is None:
                    masters[kind] = master, rec
                    why = None
                    break
                why = why or f"The {kind} {rec.path.name} is not used: {reason}"
            if why:
                notes.append(why)
            for _, rec in opened:
                rec.close()
        if not masters:
            return None, notes
        out = Calibration(at=_area(light))
        if "dark" in masters:
            master, rec = masters["dark"]
            out.dark, out.dark_at, out.dark_file = master / np.float32(light.full), _area(rec), rec.path.name
            out.black = float(np.median(out.dark))
            warm, cold = rec.meta.get_value("temperature_c"), light.meta.get_value("temperature_c")
            if warm is not None and cold is not None and abs(warm - cold) > 8:
                notes.append(f"The dark {rec.path.name} was taken at {warm:.0f} °C, the recording at {cold:.0f} °C: some hot "
                             f"pixels may stay")
        else:
            out.black = _black_of(light)
        if "flat" in masters:
            master, rec = masters["flat"]
            raw_colour = rec.bayer is not None or light.bayer is not None or looks_like_bayer(master)
            out.flat_at, out.flat_file = _area(rec), rec.path.name
            # (the pattern of the black level is in the flat too; hot pixels as well, if its exposure is not much longer)
            black = out.black if out.dark is None else _window(out.dark, out.dark_at, out.flat_at, master.shape, out.black)
            out.flat = even_light(master / np.float32(light.full), black, raw_colour)
        return out, notes


def _useless(master: np.ndarray, kind: str) -> str | None:
    """A look at the master itself (1.0 = full scale)."""
    level = float(np.median(master))
    if kind == "dark" and level > 0.25:
        return "it is not dark: was the telescope covered?"
    if kind == "dark":  # (even all over, but for single hot pixels and columns: they are gone in the median of small areas)
        h, w = master.shape[:2]
        grey = np.asarray(master if master.ndim == 2 else master.mean(axis=2), np.float32)
        areas = cv2.medianBlur(cv2.resize(grey, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA), 3)
        if float(areas.max()) > level + 0.1:
            return "it shows a picture and not the dark"
    if kind == "flat" and level < 0.05:
        return "it is too dark"
    if kind == "flat" and float((master > 0.98).mean()) > 0.01:
        return "it is over-exposed"
    return None

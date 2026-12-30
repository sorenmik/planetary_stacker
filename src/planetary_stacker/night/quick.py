"""The facts about one recording without looking at its pictures: header, frame times, .txt and .csv. A few milliseconds each,
so that a night of hundreds of recordings is there at once.

The facts are those of `io.recording.open_recording`, found by the same code; only what needs the pictures (the real bit depth)
is left out, and of the frame log only some lines are read."""
from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..io import recording as reader
from ..io import sidecar
from ..io.names import filter_in, object_of
from .items import BROKEN, CLOUDS, CUT, DROPPED, LIGHT, OTHER, OVER, PARTLY, TIMES, WHITE, Curve, Item, Problem

ROWS = 600  # so many lines of a frame log are looked at, evenly spread
POINTS = 60  # so many points has the curve made from them
DIM = 0.7  # less light than this share of the brightest frames': something is in front of the planet
BLURRED = 0.4  # of the sharpness before or after: the air alone hardly does that for long
MAYBE_WHITE = 0.25  # of full scale: with less light than this in the box around the planet, not much of it can be white
MUCH_WHITE = 0.1  # of the disk
PART = ".ser.part"  # the imager's file while it records: .recording-….ser.part
# (... and .recording-….ser_1.part beside a file that was left behind from the same second)
_PART = re.compile(r"\.ser(_\d+)?\.part$", re.IGNORECASE)


def is_part(path: str | Path) -> bool:
    """The imager's name for a recording that is being made, or was broken off."""
    return _PART.search(Path(path).name) is not None

# what the reader says about a file, told as a problem when it has these words in it
SERIOUS_NOTES = (
    ("name says", TIMES), ("clock was set back", TIMES), ("make no sense", TIMES), ("in the future", TIMES),
    ("have the same time", TIMES),
    ("type the time in", TIMES), ("date of the file itself", TIMES), ("Frames are missing", DROPPED), ("was cut off", OTHER))
HARMLESS_NOTES = ("probably local time",)  # (a name in local time is usual)


def stem_of(path: Path) -> str:
    name = path.name
    return _PART.sub("", name) if is_part(name) else path.stem


def files_of(path: Path) -> list[Path]:
    """The recording with the files that tell about it."""
    log = path.with_name(path.name.replace(".ser", ".csv")) if is_part(path) else path.with_suffix(".csv")
    return [path, *(p for p in sidecar.candidates(path) if p != path), log]


def stamp_of(path: Path) -> tuple:
    """Sizes and dates of the recording and the files that tell about it. Raises OSError when the recording is not there."""
    out = []
    for k, p in enumerate(files_of(path)):
        try:
            st = os.stat(p)
        except OSError:
            if k == 0:
                raise
            continue
        out.append((p.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


def read_item(path: Path, name: str, places: Iterable[str] = ()) -> Item:
    """What the files of one recording say. places: names of the folders it is in, the nearest first: they may tell the object.
    Never raises for a bad file: that is a problem of the item. OSError when it is not there any more."""
    path = Path(path)
    item = Item(path, name, stamp=stamp_of(path))
    item.size = sum(s[1] for s in item.stamp)
    found: list[Problem] = []
    rec = None
    try:
        rec = _open(path)
    except reader.RecordingError as e:
        found.append(Problem(reader.without_name(str(e), path.name), BROKEN))  # (it is told beside the name)
        if isinstance(e.__cause__, OSError):  # (another program holds it, or the disk hiccups: nothing is wrong with the file)
            item.stamp = ()
    if rec is not None:
        with rec:
            _facts(item, rec, found)
        item.curve = _curve(item, found)
    _names(item, places)
    item.found = tuple(found)
    item.problems = list(found)
    return item


class _Headers(reader.SerRecording):
    """A SER file of which only the header and the times are read."""

    def _numbers(self, said: int, camera: str | None) -> None:
        self.full = 255.0 if self._type.itemsize == 1 else 65535.0

    def raw(self, i: int) -> np.ndarray:
        return np.zeros((2, 2), np.uint8)


def _open(path: Path) -> reader.Recording:
    if not path.name.lower().endswith(".ser") and not is_part(path):
        return reader.open_recording(path)
    side = None
    for p in sidecar.candidates(path):
        if p != path and p.is_file() and (text := sidecar._read_text(p)) is not None and (side := sidecar.parse_settings(text)):
            break
    if side is None and _is_log(files_of(path)[-1]):  # (the imager's .txt was lost)
        side = sidecar.SideFiles(program="imager", source="imager")
    if side is not None and is_part(path):  # (nobody wrote down when it ended, and its frames have no times of their own)
        side.utc = sidecar.read_frame_log(files_of(path)[-1])[1]
    try:
        rec = _Headers(path, side.meta.get_value("camera") if side else None)
    except OSError as e:
        raise reader.RecordingError(f"{path.name} could not be opened ({e.strerror or e}). Is it open in another "
                                    f"program?") from e
    reader._describe(rec, side)
    return rec


def _is_log(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(13) == b"frame,utc,t_s"
    except OSError:
        return False


def _facts(item: Item, rec: reader.Recording, found: list[Problem]) -> None:
    item.meta, m = rec.meta, rec.meta.get_value
    item.frames, item.shape = rec.n, (rec.height, rec.width)
    item.sensor = "RGB" if rec.colour else rec.bayer or "mono"
    item.bits = 16 if rec.full > 255 else 8
    item.start, item.mid, item.end = m("start"), m("mid"), m("end")
    if item.start is None:
        item.start = item.end = item.mid  # (roughly when it was, and nobody knows how long)
    item.kind, item.object, item.target = m("kind") or LIGHT, m("object"), str(m("target") or "")
    item.seeing, item.filter = m("seeing"), m("filter")
    for note in rec.notes:
        kind = next((k for words, k in SERIOUS_NOTES if words in note), None)
        if kind is None or any(words in note for words in HARMLESS_NOTES):
            item.notes.append(note)
        else:
            found.append(Problem(note, kind))
    if is_part(item.path):
        lost = [what for key, what in (("exposure_ms", "exposure"), ("gain", "gain"), ("start", "frame times"))
                if key not in rec.meta]
        found.insert(0, Problem(f"The recording was broken off before it was finished; {item.frames:,} frames can still be read"
                                + (f". Not known: its {', '.join(lost)}" if lost else ""), OTHER))
    dropped = m("dropped")
    if dropped and dropped > 0.02 * (item.frames + dropped):
        found.append(Problem(f"{dropped:,} frames were lost while recording ({100 * dropped / (item.frames + dropped):.0f} %): "
                             "the disk or the USB connection was too slow", DROPPED))


# --- names --------------------------------------------------------------------------------------------------------------------


def _names(item: Item, places: Iterable[str]) -> None:
    """Object and filter from the names of the file and its folders, when nothing better is known."""
    stem, places = stem_of(item.path), list(places)
    if item.object is None:
        item.object = next((b for b in map(object_of, (stem, *places)) if b), None)
        item.meta.put("object", item.object, "assumed")
    if item.object is None and not item.target:
        item.target = next((p for p in places if re.search(r"[^\W\d_]{3}", p)), "")
    if item.filter is None and item.sensor == "mono":
        item.filter = filter_in(stem)
        item.meta.put("filter", item.filter, "file")


# --- the frame log ------------------------------------------------------------------------------------------------------------


def _curve(item: Item, found: list[Problem]) -> Curve | None:
    """The .csv in short, and what it shows: clouds, a planet that left the picture."""
    log = files_of(item.path)[-1]
    try:
        names, rows = _sample(log.read_bytes())
    except (OSError, ValueError):  # (there is none, or it is somebody else's)
        return None
    col = {n: rows[:, k] for k, n in enumerate(names)}
    if len(rows) < 3 or not np.isfinite(col["sharpness"]).any():
        return None
    t = col["t_s"]
    if item.start is not None and np.isfinite(t).all():
        t = item.start + t
    elif item.start is not None and item.end is not None:
        t = np.linspace(item.start, item.end, len(rows))
    sharp, level = col["sharpness"], col.get("level", np.full(len(rows), np.nan))
    x, y = col.get("x"), col.get("y")
    lost, places, seen = 0.0, None, np.isfinite(level)
    if x is not None and y is not None:
        there = np.isfinite(x) & np.isfinite(y)
        if there.any():  # (never any: the Moon, the Sun, or no planet was looked for)
            lost = float(1 - there[np.isfinite(sharp)].mean())
            places = np.where(there[:, None], np.stack([x, y], 1), np.nan)
            seen &= there  # (without a planet the level is that of the empty sky: dark, but no clouds)
    bright = float(np.percentile(level[seen], 90)) if seen.any() else 0.0
    dark = seen & (level < DIM * bright)
    dim = float(dark[seen].mean()) if seen.any() else 0.0
    good = sharp[np.isfinite(sharp)]
    parts = [p for p in np.array_split(np.arange(len(rows)), min(POINTS, len(rows))) if len(p)]
    c = Curve([float(np.mean(t[p])) for p in parts], [_mid(sharp[p]) for p in parts], [_mid(level[p]) for p in parts],
              float(np.median(good)), float(np.percentile(good, 90)), bright, dim, lost, places, dark, col.get("cut"))
    if dim > 0.1:
        what = "Clouds" if places is not None or item.object not in ("moon", "sun") else (
            f"Clouds, or the {item.object.capitalize()} left the picture")
        found.append(Problem(f"{what}: {100 * dim:.0f} % of the recording is much darker than the rest", CLOUDS))
    if bright > MAYBE_WHITE * (65535.0 if item.bits > 8 else 255.0):
        bright_frames = col["frame"][seen & ~dark]
        white = _white(item.path, bright_frames[np.linspace(0, len(bright_frames) - 1, 5).astype(int)])
        if white > MUCH_WHITE:
            what = "surface" if item.object in ("moon", "sun") else "disk"
            found.append(Problem(f"{100 * white:.0f} % of the {what} is over-exposed. There is no detail in the white part", OVER))
    if places is not None and (told := _blurred(sharp, t, seen & ~dark)):  # (the sharpness of the Moon depends on the place)
        found.append(Problem(told, PARTLY))
    if lost > 0.1:
        found.append(Problem(f"The planet was not in the picture, or not seen, for {100 * lost:.0f} % of the recording", CUT))
    return c


def _blurred(sharp: np.ndarray, t: np.ndarray, some: np.ndarray) -> str:
    """Told when a recording is much less sharp up to a moment, or from it on. "": it is not."""
    some = some & np.isfinite(sharp) & (sharp > 0)
    v, at, least = np.log(sharp[some]), t[some], max(10, int(some.sum()) // 10)
    if len(v) < 4 * least:
        return ""
    k = np.arange(least, len(v) - least)
    before = np.cumsum(v)[k - 1]
    cut = int(k[np.argmax((before / k - (v.sum() - before) / (len(v) - k)) ** 2 * k * (len(v) - k))])  # (the two parts fit best)
    change = float(np.median(v[cut:]) - np.median(v[:cut]))
    share = math.exp(-abs(change))
    if share > BLURRED:
        return ""
    from planetary_imager.bodies.info import fmt_duration
    when, share = f"{fmt_duration(float(at[cut] - t[0]))} after the start", f"{100 * share:.0f} % of the sharpness"
    return (f"Much less sharp from {when} on ({share} before)" if change < 0 else
            f"Much less sharp until {when} ({share} after that)") + ": out of focus, or a spell of bad air"


def _white(path: Path, frames: np.ndarray) -> float:
    """How much of what is lit in some frames is at the end of the scale. The log has only the mean of a box with sky in it."""
    lit = white = 0
    try:
        with reader.open_recording(path) as rec:
            for k in frames:
                img = np.asarray(rec.raw(min(int(k), rec.n) - 1))
                img = img.max(axis=2) if img.ndim == 3 else img
                lit += int((img > 0.2 * rec.full).sum())
                white += int((img >= WHITE * rec.full).sum())
    except (OSError, ValueError, reader.RecordingError):  # (stacking it will tell what is wrong with it)
        return 0.0
    return white / max(1, lit)


def _mid(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else math.nan


EDGES = {b"left": 1, b"right": 2, b"top": 4, b"bottom": 8}


def _edges(text: bytes) -> float:
    """The imager's "no" or "left+top" as a number, see `Curve.cut`."""
    return 0.0 if text == b"no" else float(sum(EDGES[s] for s in text.split(b"+")))


def _sample(data: bytes) -> tuple[list[str], np.ndarray]:
    """The columns' names, and some 600 lines as numbers (text and empty fields: NaN)."""
    lines = data.splitlines()
    names = lines[0].decode("utf-8-sig", "replace").strip().split(",") if lines else []
    if names[:3] != ["frame", "utc", "t_s"] or "sharpness" not in names:
        raise ValueError("not a frame log of the imager")
    body = lines[1:]
    picked = [body[int(k)] for k in np.linspace(0, len(body) - 1, min(ROWS, len(body)))] if body else []
    picked = [s for s in picked if s.count(b",") == len(names) - 1]  # (the last one is cut off when the program was killed)
    out = np.full((len(picked), len(names)), np.nan)
    for r, line in enumerate(picked):
        for c, text in enumerate(line.split(b",")):
            if text and c != 1:
                try:
                    out[r, c] = _edges(text) if names[c] == "cut" else float(text)
                except (KeyError, ValueError):
                    pass
    return names, out

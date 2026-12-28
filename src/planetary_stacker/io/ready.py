"""Finished stacks of other programs (AutoStakkert, Siril, RegiStax ...): one picture in a file, read as a model.Stack.

What is wanted is the plain stack: linear, not sharpened, 16 bit or more. Whether a file is one cannot be seen for certain.

Such a stack has no halves (two stacks of different frames), so nobody can say which of its detail is real: `half_a` and
`half_b` are the picture itself, and `info["halves"]` is False. Everything that compares halves guesses the noise from the
finest detail then (finish.detail.single and made_up_halves), and the user is told (`UNTESTED`).
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..model import Meta, Stack
from .fits import FitsError, read_header
from .names import filter_of
from .recording import Recording, RecordingError, _complete, utc_text
from .times import file_date, time_in_name

FITS = (".fit", ".fits", ".fts")
ENDS = (".tif", ".tiff", ".png", *FITS)

UNTESTED = ("A finished stack from another program: its frames are not here, so what is real detail could not be tested. The "
            "noise is guessed. The file should be linear and not sharpened yet")

FULL = (1.0, 255.0, 1023.0, 4095.0, 16383.0, 65535.0)  # what the brightest number of a file can mean
SKY = 0.08  # of the brightness: what is fainter than this above the darkest part is sky
BRIGHT = 0.3  # of the brightest: nothing darker than this in the picture, and it has no sky
FILTERS = ("R", "G", "B", "L", "IR", "UV", "CH4", "Ha", "CaK", "RGB")


def is_ready(path: str | Path) -> bool:
    """A file that holds one picture, by its kind (FITS: by its header; it can hold a whole recording)."""
    path = Path(path)
    end = path.suffix.lower()
    if end not in ENDS or path.name.startswith(".") or not path.is_file():
        return False
    if end not in FITS:
        return True
    try:
        shape = read_header(path).shape
    except (FitsError, OSError):
        return True  # (reading it says what is wrong)
    return len(shape) == 2 or 3 in (shape[0], shape[2])


def read_ready(path: str | Path) -> tuple[Stack, list[str]]:
    """(the stack, what the user should know: `UNTESTED` first). The planet's outline is not looked for: pipeline.place does it.
    RecordingError: why it cannot be used."""
    from .pictures import read_stored
    from .save import header_says
    path = Path(path)
    a, fits = read_stored(path)
    if a.ndim == 3 and a.shape[2] != 3:
        raise RecordingError(f"{path.name} holds {a.shape[0]} pictures: open it as a recording")
    kind = a.dtype
    if a.ndim == 3 and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]):
        a = a[..., 0]  # (grey, written as a colour picture)
    good = np.isfinite(a) if a.ndim == 2 else np.isfinite(a).all(axis=2)
    if not good.any() or min(a.shape[:2]) < 16:
        raise RecordingError(f"{path.name} holds no picture that can be used")
    a = np.where(good if a.ndim == 2 else good[..., None], a, 0).astype(np.float32)
    top = float(a.max())
    if top <= 0 or top == float(a[good].min()):
        raise RecordingError(f"{path.name} is empty: all of it has the same brightness")
    a /= next((f for f in (FULL if kind == np.float32 else FULL[1:]) if top <= f), top)

    rec = Recording(path)
    rec.meta = meta = header_says(path, fits)
    _complete(rec)
    if "filter" not in meta:
        meta.put("filter", _filter_in(path.stem), "file")
    notes = [UNTESTED]
    if kind == np.uint8:
        notes.append("It has only 8 bits, 256 steps from black to white: they show soon when it is sharpened. Save it with 16 "
                     "bits in the other program")
    lum = a if a.ndim == 2 else a.mean(axis=2)
    surface, black = _what(lum, good, a, str(meta.get_value("object") or ""))
    if surface or np.min(black) > 0:  # (a sky at 0 is only dark)
        good &= ~_never_reached(lum)
    time, first, last, more = _time(path, meta)
    notes += more
    scale = meta.get_value("scale")
    stack = Stack(a, a, a, good.astype(np.float32), time=time, first=first, last=last, black=black, scale=scale,
                  surface=surface, meta=meta, info={"halves": False, "notes": notes, "colour": "as recorded"})
    if not surface:  # (lines without light along the edge would be steps in the sky; the tiles of a mosaic are better without)
        from ..finish.which import edges_filled
        stack = edges_filled(stack)
        stack.half_a = stack.half_b = stack.image
    return stack, notes


def _filter_in(name: str) -> str | None:
    """The filter that a name tells ("2026-03-21-1108_6-U-IR-Jup_pipp_lapl3"); None when it tells two."""
    found = {f for w in re.split(r"[^A-Za-z0-9]+", name) if (f := filter_of(w)) in FILTERS and w in (f, f.upper())}
    return found.pop() if len(found) == 1 else None


def _what(lum: np.ndarray, good: np.ndarray, a: np.ndarray, body: str) -> tuple[bool, float | list]:
    """(is it a surface that goes on beyond the picture, the sky's level), judged as core.analyse does it for a recording."""
    from ..core.analyse import SURFACE_OBJECTS, _border_share, _levels
    k = max(1, max(lum.shape) // 512)
    small = cv2.resize(lum, (lum.shape[1] // k, lum.shape[0] // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    edge = 2 if min(small.shape) > 64 else 0  # (the outermost px can be empty)
    small = small[edge:small.shape[0] - edge, edge:small.shape[1] - edge]
    lo, hi = _levels(small, False)
    surface = _border_share(small > lo + 0.25 * (hi - lo)) > (0.1 if body in SURFACE_OBJECTS else 0.2)
    surface |= body in ("", *SURFACE_OBJECTS) and lo > BRIGHT * hi  # (light everywhere: no sky that a planet could stand in)
    soft = cv2.GaussianBlur(lum, (0, 0), 2.0)
    low, high = np.quantile(soft[good], (0.01 if surface else 0.2, 0.995))
    sky = good & (soft < low + SKY * (high - low))
    if surface and low > 0.05 * high or sky.mean() < 0.01:  # (the darkest ground is not the sky)
        return surface, 0.0
    return surface, float(np.median(a[sky])) if a.ndim == 2 else [float(np.median(a[..., c][sky])) for c in range(3)]


def _never_reached(lum: np.ndarray) -> np.ndarray:
    """The px along the edge that no frame reached: exactly 0, and joined to the picture's edge."""
    none = (lum == 0).astype(np.uint8)
    out = np.zeros(lum.shape, bool)
    if not none.any():
        return out
    _, labels = cv2.connectedComponents(none, connectivity=4)
    at_edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    keep = np.zeros(labels.max() + 1, bool)
    keep[at_edge] = True
    keep[0] = False
    return keep[labels]


def _time(path: Path, meta: Meta) -> tuple[float | None, float | None, float | None, list[str]]:
    """(the middle, the start, the end, what to tell). From the header, else from the name. The file's own date is not used: it
    is that of the stacking, or of a copy."""
    get, named = meta.get_value, time_in_name(path.absolute())
    start, mid, end = get("start"), get("mid"), get("end")
    where, notes = "file's header", []
    if mid is None and start is not None and end is not None:
        mid = (start + end) / 2
    if mid is None and named is not None and (named.middle or start is None):
        mid, where = named.t, "file's name"
        if not named.winjupos:
            notes.append(f"It was recorded at {utc_text(mid)} UTC, by its file's name. Such a name often has the start of the "
                         f"recording, or local time. Turning a planet needs the middle, in UTC: a name like "
                         f"2026-12-26-2134_5-Jupiter.tif has it, in tenths of a minute")
    elif mid is None and start is not None:
        mid = start
        notes.append(f"It was recorded at {utc_text(mid)} UTC, by its file's header, which has only the start")
    if mid is None:
        date = file_date(path)
        meta.put("time_from", "file's date", "file")
        at = f" (only that the file was written on {datetime.fromtimestamp(date, timezone.utc):%Y-%m-%d})" if date else ""
        notes.append(f"Nothing says when it was recorded{at}. For turning a planet the time is needed: a name like "
                     f"2026-12-26-2134_5-Jupiter.tif has it (UTC, the middle, in tenths of a minute)")
        return None, None, None, notes
    meta.put("mid", mid, "file")
    meta.put("time_from", where, "file")
    return mid, start, end, notes

"""Words on the pictures of an animation (task M7): time, central meridian, the moons' names, a scale bar, the telescope, a line
of one's own. Small, in the corners, with an outline font (Rubik, SIL Open Font Licence, which comes inside OpenCV 5).

Nothing is written unless it is asked for."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache

import cv2
import numpy as np

KINDS = {"time": "Date and time", "meridian": "Central meridian", "moons": "Moons' names", "scale": "Scale",
         "telescope": "Telescope and camera"}
CORNERS = ("bottom left", "bottom right", "top left", "top right")
INK = 0.86  # of white: quieter than the planet
_INSTEAD = str.maketrans({"″": '"', "′": "'", "\u2009": " ", "\u00a0": " ", "\u202f": " "})  # signs the font does not have


@dataclass
class Words:
    """What is to be written on one picture."""

    lines: list[str] = field(default_factory=list)  # in the corner, one under the other
    names: list[tuple[float, float, str]] = field(default_factory=list)  # (x, y, name): beside this place
    bar: tuple[float, str] | None = None  # (length in px, what it stands for), in the other lower corner

    def __bool__(self) -> bool:
        return bool(self.lines or self.names or self.bar)


@lru_cache(maxsize=256)
def _mask(text: str, height: int, weight: int = 400) -> np.ndarray:
    """The text as 0..1, capitals about 0.7 x `height` px high; the line's own box with a little room around it."""
    text = text.translate(_INSTEAD)
    if hasattr(cv2, "FontFace"):
        font = cv2.FontFace("sans")
        x, y, w, h = cv2.getTextSize((0, 0), text, (0, 0), font, height, weight)
        img = np.zeros((round(height * 1.45), x + w + 6), np.uint8)
        cv2.putText(img, text, (3, height + 1), (255,), font, height, weight, cv2.PUT_TEXT_ALIGN_LEFT)
        return img.astype(np.float32) / 255
    # OpenCV 4 only has line-drawn letters: drawn large and made smaller they are at least smooth
    k, scale = 8, 8 * height / 30.0
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    img = np.zeros((round(height * 1.45) * k, w + 6 * k), np.uint8)
    thick = max(1, round(0.09 * height * k))
    cv2.putText(img, text, (3 * k, (height + 1) * k), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
    return cv2.resize(img, (img.shape[1] // k, img.shape[0] // k), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def letter_height(side: int) -> int:
    return int(max(11, round(0.0175 * side)))


def draw(img: np.ndarray, words: Words, corner: str = "bottom left", height: int | None = None) -> np.ndarray:
    """A copy of the picture (float 0..1 or uint8, colour or grey) with the words on it."""
    if not words:
        return img
    h, w = img.shape[:2]
    size = height or letter_height(min(h, w))
    ink = np.zeros((h, w), np.float32)
    edge = max(6, round(0.9 * size))
    down, side = corner.split() if corner in CORNERS else CORNERS[0].split()
    step = round(1.4 * size)
    y = edge if down == "top" else h - edge - step * len(words.lines)
    for line in words.lines:
        m = _mask(line, size)
        _put(ink, m, edge - 3 if side == "left" else w - edge - m.shape[1] + 3, y)
        y += step
    small = max(10, round(0.85 * size))
    for nx, ny, name in words.names:
        m = _mask(name, small)
        x0 = nx - m.shape[1] / 2
        if -m.shape[1] / 2 < x0 < w - m.shape[1] / 2 and ny > -m.shape[0]:
            _put(ink, m, min(max(x0, 2), w - m.shape[1] - 2), min(ny, h - m.shape[0] - 1))
    if words.bar:
        length, text = words.bar
        m = _mask(text, size)
        x1 = w - edge if side == "left" or down == "top" else edge + length
        base = h - edge - (step * len(words.lines) if (down, side) == ("bottom", "right") and x1 > w - edge - 1 else 0)
        _line(ink, x1 - length, x1, base - 1, max(1.0, size / 12))
        _put(ink, m, x1 - length / 2 - m.shape[1] / 2, base - step - size * 0.12)
    # a soft dark edge, so that the words can be read on the planet too
    shade = np.clip(1.6 * cv2.GaussianBlur(ink, (0, 0), max(1.0, size / 9)), 0, 0.75)
    top = 255.0 if img.dtype == np.uint8 else 1.0
    out = img.astype(np.float32)
    a, s = (ink[..., None], shade[..., None]) if img.ndim == 3 else (ink, shade)
    out = out * (1 - s) * (1 - a) + INK * top * a
    return (out + 0.5).astype(np.uint8) if img.dtype == np.uint8 else out


def _put(ink: np.ndarray, m: np.ndarray, x: float, y: float) -> None:
    """At a place between the pixels, so that a moon's name glides along with it instead of jumping."""
    x0, y0 = math.floor(x), math.floor(y)
    fx, fy = x - x0, y - y0
    if fx or fy:
        m = cv2.warpAffine(cv2.copyMakeBorder(m, 0, 1, 0, 1, cv2.BORDER_CONSTANT), np.float32([[1, 0, fx], [0, 1, fy]]),
                           (m.shape[1] + 1, m.shape[0] + 1), flags=cv2.INTER_LINEAR)
    h, w = ink.shape
    a, b, c, d = max(0, x0), max(0, y0), min(w, x0 + m.shape[1]), min(h, y0 + m.shape[0])
    if c > a and d > b:
        np.maximum(ink[b:d, a:c], m[b - y0:d - y0, a - x0:c - x0], out=ink[b:d, a:c])


def _line(ink: np.ndarray, x0: float, x1: float, y: float, thick: float) -> None:
    """A level line with small ends, smooth at its edges."""
    h, w = ink.shape
    xs, ys = np.arange(w) + 0.5, np.arange(h) + 0.5
    tall = 3.5 * thick
    along = np.clip(np.minimum(xs - x0, x1 - xs) + 0.5, 0, 1)
    bar = np.outer(np.clip(np.minimum(ys - (y - thick), y - ys) + 0.5, 0, 1), along)
    ends = np.clip(np.minimum(xs - x0, x0 + thick - xs) + 0.5, 0, 1)
    ends = ends + np.clip(np.minimum(xs - (x1 - thick), x1 - xs) + 0.5, 0, 1)
    ticks = np.outer(np.clip(np.minimum(ys - (y - tall), y - ys) + 0.5, 0, 1), np.clip(ends, 0, 1))
    np.maximum(ink, np.maximum(bar, ticks).astype(np.float32), out=ink)


# --- what the words say -------------------------------------------------------------------------------------------------------


def time_text(t: float, clock: str = "utc", seconds: bool = False) -> str:
    """clock: "utc" or "local" (the time zone this computer is set to)."""
    f = "%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M"
    if clock != "local":
        return datetime.fromtimestamp(t, timezone.utc).strftime(f) + " UTC"
    d = datetime.fromtimestamp(t).astimezone()
    off = round(d.utcoffset().total_seconds() / 60)
    zone = f"{'+' if off >= 0 else '-'}{abs(off) // 60}" + (f":{abs(off) % 60:02d}" if off % 60 else "")
    return f"{d.strftime(f)} (UTC{zone})"


def meridian_text(cms: dict[str, float]) -> str:
    """cms: PlanetView.central_meridians()."""
    if len(cms) > 1:
        return "CM " + "  ".join(f"{k} {v % 360:.0f}°".replace("360°", "0°") for k, v in cms.items())
    return "CM " + f"{next(iter(cms.values())) % 360:.0f}°".replace("360°", "0°")


def bar_for(side: int, arcsec_px: float) -> tuple[float, str]:
    """A round number of arcseconds, about a sixth of the picture's width."""
    unit, sign = (60.0, "′") if side * arcsec_px / 6 >= 60 else (1.0, "″")
    want = side * arcsec_px / 6 / unit
    p = 10.0 ** math.floor(math.log10(want))
    n = max((v for v in (1, 2, 5, 10) if v * p <= want * 1.0001), default=1) * p
    return n * unit / arcsec_px, f"{n:g}{sign}"

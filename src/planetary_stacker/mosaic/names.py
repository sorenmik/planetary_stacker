"""Names of craters, a grid of latitude and longitude and a scale in km, for a picture of the Moon that was found on the map
(task L7).

`moon_overlay` gives them as data (lines, circles, texts, all in px of the picture), which the window can draw as it likes;
`draw` puts them into a picture that is to be saved. Names and places: IAU / USGS Gazetteer of Planetary Nomenclature (public
domain), as the imager has them.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

GROUPS = ("maria", "craters", "mountains", "valleys", "landing sites")
# shown before larger ones that few people look for
WELL_KNOWN = frozenset("""Copernicus Tycho Plato Kepler Aristarchus Clavius Ptolemaeus Alphonsus Arzachel Gassendi Theophilus
Cyrillus Catharina Eratosthenes Archimedes Aristillus Autolycus Aristoteles Eudoxus Posidonius Langrenus Petavius Grimaldi
Schickard Maginus Longomontanus Hipparchus Albategnius Walther Proclus Cassini Atlas Hercules Endymion Moretus Bullialdus
Pitatus Reinhold Timocharis Triesnecker Hyginus Manilius Menelaus Plinius""".split())


@dataclass
class Line:
    kind: str  # "lat" | "lon"
    value: float  # degrees
    points: np.ndarray  # (n, 2) px


@dataclass
class Circle:
    """A crater's rim as it is seen (an ellipse near the limb)."""

    name: str
    kind: str
    x: float
    y: float
    points: np.ndarray  # (n, 2)


@dataclass
class Text:
    text: str
    x: float  # the middle of the text
    y: float
    size: float  # px: the height of a line
    kind: str  # "maria" | "craters" | "mountains" | "valleys" | "landing sites" | "grid" | "scale"


@dataclass
class Bar:
    """The scale: a level line."""

    km: float
    x: float  # its left end
    y: float
    length: float  # px, true for the middle of the Moon's disk


@dataclass
class Overlay:
    width: int
    height: int
    lines: list[Line] = field(default_factory=list)
    circles: list[Circle] = field(default_factory=list)
    texts: list[Text] = field(default_factory=list)
    bar: Bar | None = None
    km_per_px: float = 0.0
    step_deg: float = 0.0


def moon_overlay(where, width: int | None = None, height: int | None = None, names: bool = True, grid: bool = True,
                 scale: bool = True,
                 groups: Sequence[str] = GROUPS, most: int = 45, size: float | None = None) -> Overlay | None:
    """where: a stack or mosaic whose place on the Moon is known (it has info["moon"]), or a MoonFrame. most: names at most.
    size: height of the letters, px. None when the place is not known."""
    from planetary_imager.lunar import features, grid as grid_
    from planetary_imager.lunar.frame import MoonFrame
    if isinstance(where, MoonFrame):
        f = where
    else:
        from .moonmap import moon_frame
        f = moon_frame(where)
        height, width = where.weight.shape if height is None or width is None else (height, width)
    if f is None or not width or not height:
        return None
    out = Overlay(int(width), int(height), km_per_px=f.km_per_px)
    size = size or float(np.clip(0.017 * min(width, height), 11, 90))
    taken: list[tuple[float, float, float, float]] = []

    def free(x, y, w, h) -> bool:
        b = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if b[0] < 2 or b[1] < 2 or b[2] > width - 2 or b[3] > height - 2:
            return False
        return all(b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3] for t in taken)

    def take(x, y, w, h) -> None:
        taken.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    if scale:
        km = next((k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if k / f.km_per_px > 0.10 * width), 2000)
        length = km / f.km_per_px
        x, y = 0.03 * min(width, height), height - 0.03 * min(width, height)
        out.bar = Bar(float(km), x, y, length)
        out.texts.append(Text(f"{km} km", x + length / 2, y - 0.9 * size, size, "scale"))
        take(x + length / 2, y - 0.6 * size, max(length, 4 * size), 2.2 * size)
    if grid:
        out.step_deg = grid_.auto_step(f.km_per_px, max(90.0, min(width, height) / 9))
        for g in grid_.lines(f, width, height, out.step_deg):
            out.lines += [Line(g.kind, g.value, np.asarray(s, np.float32)) for s in g.segments]
            inside = [s for s in (_inside(np.asarray(s), width, height) for s in g.segments) if len(s) > 1]
            if inside:  # its number where the line comes in
                s = max(inside, key=len)
                word = grid_.fmt(g.kind, g.value)
                w, h = 0.55 * size * len(word), size
                for t in (0.06, 0.12, 0.2, 0.8, 0.9):
                    p = s[min(len(s) - 1, int(t * len(s)))]
                    if free(p[0], p[1], w, h):
                        out.texts.append(Text(word, float(p[0]), float(p[1]), 0.85 * size, "grid"))
                        take(p[0], p[1], w, h)
                        break
    if names:
        least = max(1.2 * size, 14.0)  # smaller ones are not seen beside their names, except those that everyone looks for
        found = [b for b in features.labels(f, width, height, min_px=0.4 * least, kinds=features.kinds_of(groups), lit_only=True)
                 if b.feature.name in WELL_KNOWN or 2 * b.radius_px >= least]
        if "landing sites" in groups:
            found += _landing_sites(f, width, height)

        def worth(b) -> float:  # how large it is seen, half as much near the limb, and four times for the well-known ones
            flat = _facing(f, b.feature)
            return b.radius_px * max(0.2, flat) * (4.0 if b.feature.name in WELL_KNOWN else 1.0) * \
                {"maria": 1.5, "valleys": 0.25, "mountains": 0.5}.get(features.group_of(b.feature.kind),
                                                                      1.0) + (1e4 if b.feature.kind == "landing site" else 0)
        found.sort(key=lambda b: -worth(b))
        count = 0
        for b in found:
            if count >= most:
                break
            group = features.group_of(b.feature.kind)
            wide = 0.55 * size * len(b.feature.name)
            r = min(b.radius_px, 0.4 * min(width, height)) if group == "craters" else 0.0
            around = [(0, 0)] if group == "maria" or r > 0.75 * wide else []
            around += [(0, -r - 0.8 * size), (0, r + 0.8 * size), (r + wide / 2 + 0.4 * size, 0),
                       (-r - wide / 2 - 0.4 * size, 0)]
            for dx, dy in around:
                if free(b.x + dx, b.y + dy, wide, size):
                    out.texts.append(Text(b.feature.name, b.x + dx, b.y + dy, size, group))
                    take(b.x + dx, b.y + dy, wide * 1.05, size * 1.2)
                    count += 1
                    if r and r < 6 * size:  # (no other name into this crater)
                        take(b.x, b.y, 1.7 * r, 1.7 * r)
                    if group == "craters":
                        x, y, front = features.outline(f, b.feature)
                        if front.all():
                            out.circles.append(Circle(b.feature.name, group, b.x, b.y,
                                                      np.column_stack([x, y]).astype(np.float32)))
                    elif group == "landing sites":
                        a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
                        out.circles.append(Circle(b.feature.name, group, b.x, b.y,
                                                  np.column_stack([b.x + 0.25 * size * np.cos(a),
                                                                   b.y + 0.25 * size * np.sin(a)]).astype(np.float32)))
                    break
    return out


def _landing_sites(f, width: int, height: int) -> list:
    from planetary_imager.lunar import features
    out = []
    for site in features.APOLLO:
        x, y, front = (float(v) for v in f.px_of_selen(site.lat, site.lon))
        if front and 0 <= x < width and 0 <= y < height:
            out.append(features.Label(site, x, y, 4.0, True))
    return out


def _facing(f, feature) -> float:
    """1 in the middle of the disk, 0 at the limb."""
    x, y, _ = f.px_of_selen(feature.lat, feature.lon)
    q = math.hypot(float(x) - f.centre[0], float(y) - f.centre[1]) * f.arcsec_per_px / f.view.radius_arcsec
    return math.sqrt(max(0.0, 1 - q * q))


def _inside(p: np.ndarray, w: int, h: int) -> np.ndarray:
    on = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < w) & (p[:, 1] < h)
    p = p[on]
    if len(p) < 2:
        return p
    # evenly along the line
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    t = np.linspace(0, d[-1], 60)
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])


# --- into the picture ---------------------------------------------------------------------------------------------------------

INK = {"grid": (0.45, 0.68, 0.95), "scale": (1.0, 1.0, 1.0), "maria": (0.62, 0.80, 1.0), "craters": (1.0, 0.87, 0.55),
       "mountains": (0.75, 0.95, 0.70),
       "valleys": (0.75, 0.95, 0.70), "landing sites": (1.0, 0.62, 0.55)}


def draw(image: np.ndarray, o: Overlay, strength: float = 0.85) -> np.ndarray:
    """A copy of the finished picture (0..1), in colour, with names, grid and scale on it."""
    out = np.asarray(image, np.float32)
    out = np.repeat(out[..., None], 3, axis=2) if out.ndim == 2 else out.copy()
    thick = max(1, round(min(o.width, o.height) / 1100))
    ink = np.zeros(out.shape[:2], np.uint8)

    def lay(colour, amount) -> None:
        x, y, w, h = cv2.boundingRect(ink)
        if w and h:
            a = ink[y:y + h, x:x + w, None].astype(np.float32) / 255 * amount
            out[y:y + h, x:x + w] = out[y:y + h, x:x + w] * (1 - a) + np.float32(colour) * a
        ink[:] = 0
    paths = [np.rint(np.asarray(v.points) * 16).astype(np.int32) for v in o.lines]
    cv2.polylines(ink, paths, False, 255, thick, cv2.LINE_AA, 4) if paths else None
    lay(INK["grid"], 0.35 * strength)
    for kind in {c.kind for c in o.circles}:
        cv2.polylines(ink, [np.rint(c.points * 16).astype(np.int32) for c in o.circles if c.kind == kind], True, 255, thick,
                      cv2.LINE_AA, 4)
        lay(INK[kind], 0.55 * strength)
    if o.bar is not None:
        b = o.bar
        up = max(3, 3 * thick)
        for x0, y0, x1, y1 in ((b.x, b.y, b.x + b.length, b.y), (b.x, b.y - up, b.x, b.y + up),
                               (b.x + b.length, b.y - up, b.x + b.length, b.y + up)):
            cv2.line(ink, (round(x0), round(y0)), (round(x1), round(y1)), 255, max(2, 2 * thick), cv2.LINE_AA)
        lay(INK["scale"], strength)
    for t in o.texts:
        m = _letters(t.text, max(9, round(t.size)))
        h, w = m.shape
        x, y = round(t.x - w / 2), round(t.y - h / 2)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(o.width, x + w), min(o.height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        a = m[y0 - y:y1 - y, x0 - x:x1 - x]
        dark = cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (0, 0), max(1.0, t.size / 14))
        piece = out[y0:y1, x0:x1]
        piece *= 1 - 0.65 * strength * np.minimum(1, dark)[..., None]
        piece += (np.float32(INK[t.kind]) - piece) * (a * strength)[..., None]
    return np.clip(out, 0, 1)


def _letters(text: str, height: int) -> np.ndarray:
    """The text as 0..1, with a little room around it."""
    if hasattr(cv2, "FontFace"):
        font = cv2.FontFace("sans")
        x, _, w, _ = cv2.getTextSize((0, 0), text, (0, 0), font, height, 450)
        img = np.zeros((round(height * 1.5), x + w + 8), np.uint8)
        cv2.putText(img, text, (4, round(height * 1.05)), (255,), font, height, 450, cv2.PUT_TEXT_ALIGN_LEFT)
    else:  # OpenCV 4: line-drawn letters, without other scripts' signs
        text = text.replace("°", " deg ").encode("ascii", "replace").decode()
        k = height / 30
        (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, k, max(1, round(2 * k)))
        img = np.zeros((round(height * 1.5), w + 8), np.uint8)
        cv2.putText(img, text, (4, round(height * 1.05)), cv2.FONT_HERSHEY_SIMPLEX, k, 255, max(1, round(2 * k)), cv2.LINE_AA)
    return img.astype(np.float32) / 255

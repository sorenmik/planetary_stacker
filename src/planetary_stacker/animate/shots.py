"""The pictures an animation is made from, one for each recording ("shots"), ready to be drawn as they look at another time.

A finished picture has the screen's gamma in it. Here it is made linear again, so that light can be mixed and evened out, and
gets its gamma back at the very end; a picture that is not mixed comes out exactly as it went in.

Three kinds of objects:

* A planet that turns (Jupiter, Saturn, Mars...): its outline and time are known. The globe is turned by geometry.derotate, its
  light stays where it belongs. Saturn's rings, what is behind them and their shadow do not turn (geometry.saturn).
* A planet whose surface cannot be turned (Venus, Mercury: the clouds in visible light show nothing, or nothing is known): it is
  only put in the right place.
* A surface (the Moon, the Sun): pictures are laid on each other by what they show, and that is all."""
from __future__ import annotations

import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..geometry.derotate import TurnMaps, seen_weight, sky_positions, turn_maps
from ..geometry.limb import LimbModel, fit_limb_model, flatten
from ..geometry.planet import PlanetView

TURNS = ("jupiter", "saturn", "mars", "uranus", "neptune")  # their surface is seen and its rotation is known
SURFACES = ("moon", "sun")
CUBIC, LINEAR = cv2.INTER_CUBIC, cv2.INTER_LINEAR


class Shelf:
    """Arrays by name, in memory up to a limit, the rest in a temporary file. Safe for several threads."""

    def __init__(self, limit: float = 1.0e9) -> None:
        self.limit, self.used = limit, 0
        self._here: dict[Hashable, np.ndarray] = {}
        self._there: dict[Hashable, tuple[int, tuple, np.dtype]] = {}
        self._file = None
        self._lock = threading.Lock()

    def put(self, name: Hashable, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a)
        with self._lock:
            old = self._here.pop(name, None)
            self.used -= old.nbytes if old is not None else 0
            if self.used + a.nbytes <= self.limit:
                self._here[name] = a
                self._there.pop(name, None)
                self.used += a.nbytes
                return
            if self._file is None:
                self._file = tempfile.TemporaryFile()
            self._file.seek(0, 2)
            self._there[name] = (self._file.tell(), a.shape, a.dtype)
            self._file.write(a.data)

    def get(self, name: Hashable) -> np.ndarray | None:
        with self._lock:
            if name in self._here:
                return self._here[name]
            if name not in self._there:
                return None
            pos, shape, dtype = self._there[name]
            a = np.empty(shape, dtype)
            self._file.seek(pos)
            self._file.readinto(a.data)
            return a

    def __contains__(self, name: Hashable) -> bool:
        return name in self._here or name in self._there

    def close(self) -> None:
        with self._lock:
            self._here.clear()
            self._there.clear()
            self.used = 0
            if self._file is not None:
                self._file.close()
                self._file = None


class Recent:
    """The last few results of a function of one argument; each is worked out once, also when several threads ask for it."""

    def __init__(self, make: Callable, keep: int) -> None:
        self.make, self.keep = make, keep
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def __call__(self, key):
        with self._lock:
            entry = self._d.get(key)
            if entry is None:
                entry = self._d[key] = [threading.Lock(), None]
            self._d.move_to_end(key)
            while len(self._d) > self.keep:
                self._d.popitem(last=False)
        with entry[0]:
            if entry[1] is None:
                entry[1] = self.make(key)
            return entry[1]


@dataclass
class Shot:
    """One recording's picture. The array itself is on the shelf under `key`: linear, sky at 0, float32, (h, w) or (h, w, 3)."""

    key: int
    name: str  # of the recording, for the user
    time: float
    shape: tuple[int, int]
    colours: int  # 1 or 3
    view: PlanetView | None = None  # None: a surface
    place: np.ndarray | None = None  # surfaces: 2 x 3, from the common picture's px to this picture's
    limb: LimbModel | None = None
    gain: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))  # evens out brightness and colour
    fringe: np.ndarray | None = None  # (3, 2): red, green and blue lie so many px (x, y) beside the whole picture
    quality: float = 1.0  # how much it counts beside others, 0..1
    soften: float = 0.0  # Gaussian sigma, px: blurred by this to look like the others
    numbers: dict = field(default_factory=dict)  # what was measured (choose.py)
    out: str = ""  # why it is left out; "" when it is used

    @property
    def turns(self) -> bool:
        return self.view is not None and self.view.body.key in TURNS

    @property
    def scale(self) -> float | None:
        """Arcseconds per pixel."""
        return self.view.scale if self.view is not None else self.numbers.get("scale")

    def to_canvas(self, canvas: Canvas) -> np.ndarray:
        """2 x 3: from the canvas's px to this picture's px, for what does not turn (the sky, a surface)."""
        if self.view is None:
            return compose(self.place, canvas.place)
        w, h = canvas.size
        xs, ys = np.array([0.0, w, 0.0]), np.array([0.0, 0.0, h])
        sx, sy = sky_positions(self.view, canvas.view_at(self.time), xs, ys)
        return np.array([[(sx[1] - sx[0]) / w, (sx[2] - sx[0]) / h, sx[0]], [(sy[1] - sy[0]) / w, (sy[2] - sy[0]) / h, sy[0]]])


@dataclass(frozen=True)
class Canvas:
    """Where an animation is drawn: the planet with this outline, or a surface at this place, on a picture of this size."""

    size: tuple[int, int]  # width, height
    view: PlanetView | None = None  # at some time of the night: the radius follows the planet's distance from there
    place: np.ndarray | None = None  # surfaces: 2 x 3, from the canvas's px to the common picture's

    def view_at(self, time: float) -> PlanetView:
        return self.view.at(time)

    @property
    def shape(self) -> tuple[int, int]:
        return self.size[1], self.size[0]


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The 2 x 3 that does b first, then a."""
    return np.hstack([a[:, :2] @ b[:, :2], a[:, :2] @ b[:, 2:] + a[:, 2:]])


def shrink_blur(k: float) -> float:
    """The blur (sigma, px of the large picture) needed before a picture is drawn k times its size, so that fine lines do not
    flicker; none when it is not made smaller."""
    return 0.45 * float(np.sqrt(max(0.0, 1.0 / (k * k) - 1.0)))


def soft(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) if sigma > 0.15 else img


def warp(img: np.ndarray, m: np.ndarray, size: tuple[int, int], how: int = CUBIC,
         border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """m: 2 x 3, from the new picture's px to the old one's."""
    return cv2.warpAffine(img, m.astype(np.float64), size, flags=how | cv2.WARP_INVERSE_MAP, borderMode=border)


def without_fringe(img: np.ndarray, fringe: np.ndarray) -> np.ndarray:
    """Red, green and blue laid on each other. Less than a twentieth of a pixel is not worth drawing a colour again."""
    size, out = (img.shape[1], img.shape[0]), img.copy()
    for c, (dx, dy) in enumerate(fringe):
        if np.hypot(dx, dy) > 0.05:
            m = np.array([[1.0, 0, dx], [0, 1.0, dy]])
            out[..., c] = warp(img[..., c].copy(), m, size, cv2.INTER_LANCZOS4, cv2.BORDER_REPLICATE)
    return out


@dataclass
class Ready:
    """A shot with its light taken apart, ready to be turned as often as needed."""

    flat: np.ndarray  # the globe's surface without the light on it
    rest: np.ndarray  # what stays in place: the outermost limb, the sky, moons
    cover: np.ndarray  # 1 where the recording has data (its field)
    still: np.ndarray | None = None  # Saturn: 1 where the picture shows rings or their shadow


def make_ready(img: np.ndarray, shot: Shot, blur: float) -> Ready:
    """blur: see shrink_blur."""
    n = shot.colours
    img = soft(img * (shot.gain[:n] if n > 1 else shot.gain.mean()).astype(np.float32), float(np.hypot(blur, shot.soften)))
    cover = np.ones(shot.shape, np.float32)
    if not shot.turns:
        return Ready(img, img, cover)
    chs = [img] if n == 1 else [img[..., c] for c in range(n)]
    parts = []
    shade = None
    for c, ch in enumerate(chs):
        if shade is None or len(set(shot.limb.k)) > 1:
            shade = shot.limb.shade(shot.view, shot.shape, c)
        parts.append(flatten(ch, shade))
    join = (lambda a: a[0]) if n == 1 else np.dstack
    still = None
    if shot.view.body.key == "saturn":
        from ..geometry.saturn import static_mask
        still = static_mask(shot.view, shot.shape, shot.limb.blur)
    return Ready(join([p[0] for p in parts]), join([p[1] for p in parts]), cover, still)


def turned(ready: Ready, shot: Shot, to: PlanetView, shape: tuple[int, int], rotation=None,
           maps: TurnMaps | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(surface, weight): the globe's surface as `to` shows it, without its light, and how well the shot saw each place."""
    m = maps or turn_maps(shot.view, to, shape, rotation)
    seen = seen_weight(m.mu_from, shot.view.outline.radius, shot.limb.blur) * _inside(m, shot.shape)
    if ready.still is not None:  # what the rings hid cannot be turned
        seen = seen * (1.0 - m.surface(ready.still, LINEAR))
    return m.surface(ready.flat, CUBIC), seen


def _inside(m: TurnMaps, shape: tuple[int, int]) -> np.ndarray:
    """1 where the place is on the old picture at all (a planet may be cut off at the edge of the field)."""
    h, w = shape
    if m.x.min() > 1 and m.y.min() > 1 and m.x.max() < w - 2 and m.y.max() < h - 2:
        return np.float32(1.0)
    return ((m.x > 1) & (m.y > 1) & (m.x < w - 2) & (m.y < h - 2)).astype(np.float32)


def fit_light(img: np.ndarray, shot: Shot) -> LimbModel:
    """The light on the globe (limb darkening and blur at the limb) of one shot. On a smaller copy when the planet is large: the
    law is the same there, and the blur is put right after."""
    r = shot.view.outline.radius
    k = min(1.0, 160.0 / r)
    if k >= 0.8:
        return fit_limb_model(img, shot.view)
    small, view = shrunk(img, shot.view, k)
    m = fit_limb_model(small, view)
    extra = (0.45**2 * (1 / k**2 - 1)) * k * k  # what the shrinking itself blurred, in small px
    return replace(m, blur=float(np.sqrt(max(m.blur**2 - extra, 0.05)) / k))


def shrunk(img: np.ndarray, view: PlanetView, k: float, margin: float = 1.25) -> tuple[np.ndarray, PlanetView]:
    """The planet alone on a picture k times as large, with the view that fits it."""
    o = view.outline
    r = o.radius * k
    wide = margin * (2.3 if view.body.key == "saturn" else 1.0)
    side = 2 * int(np.ceil(r * wide)) + 1
    c = (side - 1) / 2
    m = np.array([[1 / k, 0, o.cx - c / k], [0, 1 / k, o.cy - c / k]])
    small = warp(soft(img, shrink_blur(k)), m, (side, side), LINEAR)
    return small, view.with_outline(replace(o, cx=c, cy=c, radius=r))

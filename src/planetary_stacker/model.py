"""What the parts of the program hand to each other. Everything else may change; these are agreed.

**Pictures** are float32, linear (twice the light is twice the number), 1.0 = the sensor's full scale, black level not
taken out unless it says so. Shape (h, w) for one colour, (h, w, 3) for red, green, blue in this order (OpenCV and the imager
use blue first: turn them at the border). Pixel centres are at whole numbers, x to the right, y down.

**Times** are UTC seconds (time.time()), of the middle of the exposure where that is known.

**Angles on the picture** are degrees clockwise from up, as the imager writes them.
"""
from __future__ import annotations

import contextlib
import json
import logging
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .files import put

log = logging.getLogger(__name__)

# where a value came from, the most trusted first
SOURCES = ("typed in", "imager", "capture program", "measured", "file", "assumed")


@dataclass(frozen=True)
class Value:
    value: Any
    source: str  # one of SOURCES


class Meta(dict):
    """What is known about a recording: name -> Value. `meta.get_value("scale")` gives the value alone.

    The names, all optional:

    object        bodies.catalog key of the imager: "jupiter", "saturn", "mars", "moon", "sun", "venus", ...
    target        free text (the name the user gave it)
    camera, telescope, observer, software, filter      text ("R", "G", "B", "L", "IR", "CH4", "Ha" ... for filter when known)
    scale         arcseconds per pixel of the recording (binned px)
    pixel_um, binning, focal_mm, aperture_mm, obstruction (0..1, of the diameter)
    exposure_ms, gain, offset, temperature_c
    north_deg, north_end_deg   where celestial north is, at the first and at the last frame; mirrored: bool
    turned_over_s the telescope went to the other side of the pier (meridian flip) so many seconds after the first frame: from then
                  on the picture is upside down. north_deg and north_end_deg are for the frames before it
    north_from    "plate solve" | "calibration" | "by hand" | "assumed"
    mount         "eq" | "altaz"
    seeing, seeing_best        arcsec FWHM at 500 nm
    start, mid, end            UTC seconds
    clock_error_s, time_correction_s; simulated_date: True when the imager's simulator showed another date than today
    kind          "light" | "flat" | "dark"; made_for: file name
    sequence      an id shared by the recordings of one sequence; sequence_index, sequence_count, sequence_interval_s
    segment, segment_length_s
    mosaic_tile   "3/17"
    lookback_s, dropped, fps, stack_snr
    time_from     what start, mid and end come from: "frames" | "settings file" | "file's header" | "file's name" |
                  "file's date" (only a guess: the day itself may be wrong) | "typed in"
    bits          how many the camera gave (the numbers in the file may be shifted up: Recording.full has that in it)
    roi           [x, y, w, h] on the sensor in binned px; roi_moves: how often it moved
    wb_r, wb_b    the camera's white balance, in its own units
    """

    def put(self, name: str, value: Any, source: str) -> None:
        """Keep it, unless something better is known already."""
        if value is None:
            return
        assert source in SOURCES, source
        old = self.get(name)
        if old is None or SOURCES.index(source) <= SOURCES.index(old.source):
            end = self.get("north_end_deg") if name == "north_deg" and old is not None else None
            if end is not None:  # (north is elsewhere, but the field turned as far as it was written)
                self["north_end_deg"] = Value((end.value + value - old.value) % 360.0, source)
            self[name] = Value(value, source)

    def after_flip(self) -> None:
        """From now on this is about the frames after the meridian flip."""
        for name in ("north_deg", "north_end_deg"):
            if (v := self.get(name)) is not None and v.source != "typed in":
                self[name] = Value((v.value + 180.0) % 360.0, v.source)
        self.pop("turned_over_s", None)

    def get_value(self, name: str, default: Any = None) -> Any:
        v = self.get(name)
        return default if v is None else v.value

    def source(self, name: str) -> str | None:
        v = self.get(name)
        return None if v is None else v.source

    def known(self, name: str) -> Any:
        """The value, or None when there is none or it is only assumed. (Ask this about north, not north_from: that says what the
        imager knew, and the user may have typed north in since.)"""
        v = self.get(name)
        return None if v is None or v.source == "assumed" else v.value

    def to_json(self) -> dict:
        return {k: [v.value, v.source] for k, v in self.items()}

    @classmethod
    def from_json(cls, d: dict) -> Meta:
        return cls({k: Value(*v) for k, v in d.items()})


@dataclass(frozen=True)
class Outline:
    """The planet's outline on a picture: an ellipse (Saturn: the globe, without the rings)."""

    cx: float
    cy: float
    radius: float  # equatorial, px
    ratio: float = 1.0  # polar / equatorial radius as seen (1 for a round disk)
    pole_deg: float = 0.0  # where the planet's north pole points on the picture, degrees clockwise from up
    mirrored: bool = False  # the picture is mirrored against the sky seen directly (north up, east left)

    def moved(self, dx: float, dy: float) -> Outline:
        return replace(self, cx=self.cx + dx, cy=self.cy + dy)

    def scaled(self, k: float) -> Outline:
        """On a picture enlarged k times (pixel centres at whole numbers)."""
        return replace(self, cx=(self.cx + 0.5) * k - 0.5, cy=(self.cy + 0.5) * k - 0.5, radius=self.radius * k)


# what a setting can be, where its kind alone does not say it. A newer version may know more words
WORDS = {"colour": ("auto", "debayer", "raw"), "derotate": ("auto", "off", "frames"),
         "method": ("wiener", "richardson-lucy", "none"), "sun_light": (None, "halpha", "white"),
         "sun_colour": ("auto", "none", "gold", "red", "yellow")}


def _known(cls: type, d: dict) -> dict:
    """What this version knows of the settings in a file: a newer one may have written more of them, or another word."""
    known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
    for k in [k for k, v in known.items() if v not in WORDS.get(k, (v,))]:
        log.warning("This version does not know %s=%r. It takes the usual %s.", k, known.pop(k), getattr(cls, k) or "way")
    return known


@dataclass
class StackSettings:
    """What the user can choose for a stack. None: found by itself."""

    percent: float | None = None  # how many of the frames, per patch
    surface: bool | None = None  # Moon or Sun close up (no disk to find); None: from the object, then from the picture
    patch: int | None = None  # side of an alignment patch, px of the recording
    enlarge: float = 1.0  # 1, 1.5, 2 or 3
    same_frames: bool = False  # one choice of frames for the whole picture
    rounds: int = 2  # how often the reference is made anew from the stack
    colour: str = "auto"  # "auto" | "debayer" | "raw" (each raw pixel put where it belongs, "Bayer drizzle")
    align_colours: bool = True  # red and blue shifted onto green
    # "auto" (longer than the planet's rotation allows: stacked in pieces, which are turned and added up; see long.py) | "off"
    # | "frames" (each frame turned to the stack's time while stacking: good for some minutes, tears the edge after many)
    derotate: str = "auto"
    use_flat: bool = True
    use_dark: bool = True

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> StackSettings:
        return cls(**_known(cls, d))


@dataclass
class Stack:
    """One recording (or several) added up: linear, not sharpened. `half_a` and `half_b` are two stacks of different frames,
    made apart from each other all the way: what both show is real."""

    image: np.ndarray  # (h, w) or (h, w, 3)
    half_a: np.ndarray
    half_b: np.ndarray
    weight: np.ndarray  # (h, w): how many frames' worth of light each pixel has; 0 where nothing was
    time: float | None = None  # what moment it shows: the light's middle time
    first: float | None = None
    last: float | None = None
    frames_used: int = 0
    frames_total: int = 0
    black: float | list = 0.0  # the sky's level in `image` (of each colour)
    scale: float | None = None  # arcseconds per pixel of this picture
    outline: Outline | None = None
    surface: bool = False
    meta: Meta = field(default_factory=Meta)
    settings: StackSettings = field(default_factory=StackSettings)
    info: dict = field(default_factory=dict)  # numbers and notes for the user and the log; JSON only
    singles: Any = None  # io.singles.Singles: the stacks it was turned and added up from; None: it was not, or they were not kept

    ARRAYS = ("image", "half_a", "half_b", "weight")

    @property
    def colour(self) -> bool:
        return self.image.ndim == 3

    @property
    def has_halves(self) -> bool:
        """Not a stack from another program: both halves are the picture itself then, and nothing says what in it is real."""
        return not (self.half_a is self.half_b or np.array_equal(self.half_a, self.half_b))

    def head(self) -> dict:
        """All that is not a picture, for a file."""
        names = ("time", "first", "last", "frames_used", "frames_total", "black", "scale", "surface", "info")
        return {k: getattr(self, k) for k in names} | {
            "outline": asdict(self.outline) if self.outline else None, "meta": self.meta.to_json(),
            "settings": self.settings.to_json()}

    @classmethod
    def from_head(cls, head: dict, **arrays: np.ndarray) -> Stack:
        """What a newer version has written into it as well is left out."""
        head = {k: v for k, v in head.items() if k in cls.__dataclass_fields__}
        o = {k: v for k, v in (head.pop("outline") or {}).items() if k in Outline.__dataclass_fields__}
        return cls(**arrays, outline=Outline(**o) if o else None, meta=Meta.from_json(head.pop("meta")),
                   settings=StackSettings.from_json(head.pop("settings")), **head)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        part = path.with_name(path.name + ".part")
        try:
            with open(part, "wb") as f:
                np.savez(f, head=np.array(json.dumps(self.head())), **{k: getattr(self, k) for k in self.ARRAYS})
            put(part, path)
        finally:
            part.unlink(missing_ok=True)  # (the disk is full: half a file would keep it so)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Stack:
        with readable(path):
            with np.load(path, allow_pickle=False) as z:
                head = json.loads(str(z["head"]))
                arrays = {k: z[k] for k in cls.ARRAYS}
            return cls.from_head(head, **arrays)


@contextlib.contextmanager
def readable(path: str | Path) -> Iterator[None]:
    """Whatever is wrong inside a file that this program made (cut off, empty, another program's) is one plain ValueError."""
    try:
        yield
    except (ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"{Path(path).name} is damaged, or not a file of this program") from e


@dataclass
class FinishSettings:
    """From a stack to a picture to look at. None: found by itself. Everything here can be changed without stacking again."""

    auto: bool = True  # sharpening as far as the two halves agree
    strength: float = 0.0  # -1 softer .. +1 sharper than found by itself
    psf_fwhm: float | None = None  # the blur to take out, arcsec (px when the scale is not known)
    method: str = "wiener"  # "wiener" | "richardson-lucy" | "none"
    layers: list | None = None  # six of (amount, denoise), finest first; None: found by itself
    linked: bool = False  # layers: each coarser one is what is left of the sharpened finer ones ("linked wavelets" in RegiStax)
    denoise: float = 1.0  # 0 none .. 1 as measured .. 2
    trained_noise: bool = False  # the noise taken out by a trained network that can only take away (finish/trained_noise.py)
    clean_limb: bool = True
    clean_moons: bool = True  # moons beside the planet finished by themselves, with a clean edge (finish/moons.py)
    balance: list | None = None  # factors for red, green, blue; None: from the object's known colour
    saturation: float = 1.0
    black: float | None = None
    white: float | None = None
    gamma: float | None = None
    local_contrast: float = 0.0
    even_limb: float = 0.0  # 0..1: limb darkening evened out
    align_colours: bool = True
    smear: bool = True  # the colour smear inside each colour, low in the sky, taken out (finish/smear.py)
    # only for the Moon
    terminator: float = 0.0  # 0..1: the dark side near the terminator lifted, bright rays kept (mosaic/lunar_light.py)
    # only for the Sun
    sun_light: str | None = None  # "halpha" | "white"; None: from the filter, the telescope and the names
    sun_colour: str = "auto"  # "auto" (gold for H-alpha, yellow for white light) | "none" | "gold" | "red" | "yellow"
    prominences: float = 1.0  # 0: as faint as they are .. 1: brought up .. 2: very bright
    invert: bool = False  # the disk as a negative

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> FinishSettings:
        return cls(**_known(cls, d))


@dataclass
class Picture:
    """Finished: 0..1 for the screen (gamma is in it), (h, w) or (h, w, 3) red, green, blue."""

    image: np.ndarray
    settings: FinishSettings  # as used, with everything filled in that was found by itself
    detail_arcsec: float | None = None  # the finest detail both halves agree on (px when the scale is not known)
    curve: dict = field(default_factory=dict)  # for the graph: {"period_px": [...], "agreement": [...], "limit": 0.143}
    certainty: np.ndarray | None = None  # (h, w) 0..1: how sure the fine detail is, place by place
    info: dict = field(default_factory=dict)

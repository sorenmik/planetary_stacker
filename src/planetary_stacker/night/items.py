"""What a night consists of: the recordings (`Item`) and what belongs together. No pictures here, only facts about the files."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..model import Meta

LIGHT, FLAT, DARK = "light", "flat", "dark"

# what a problem is about: the timeline and the tables colour by it
BROKEN = "broken"  # the file cannot be used
CLOUDS = "clouds"
OVER = "over-exposed"
DIM = "too dark"
CUT = "cut off"
FEW = "few frames"
DROPPED = "dropped frames"
FOCUS = "out of focus"
PARTLY = "blurred for a part"
TIMES = "times"
SMEARED = "smeared"
OTHER = "other"

WHITE = 0.97  # of full scale: a pixel this bright was at the end of the scale, or in most frames of a stack
NO_TIME = "Without a time"  # the name of the "night" of recordings whose time nobody knows

SERIOUS = (BROKEN, CLOUDS, OVER, CUT, FOCUS)  # shown in red; the others are worth knowing


class Problem(str):
    """A plain sentence for the user that also knows what it is about: `problem.kind`, one of the words above."""

    kind: str

    def __new__(cls, text: str, kind: str = OTHER) -> Problem:
        p = super().__new__(cls, text)
        p.kind = kind
        return p

    def __getnewargs__(self):  # (copying and pickling keep the kind)
        return str(self), self.kind


@dataclass
class Curve:
    """The frame log (.csv) in short: how sharp and how bright the picture was through the recording. From every 20th frame or
    so."""

    t: list[float]  # UTC seconds, about 60 points at most
    sharpness: list[float]  # only comparable between recordings made with the same settings
    level: list[float]  # mean brightness of the planet's surroundings, in the camera's numbers
    median: float  # of the sharpness
    best: float  # the sharpness that one frame in ten reaches
    bright: float  # the level that one frame in ten reaches
    dim_share: float  # 0..1: how much of the recording had less than 70 % of that (clouds), of the frames with a planet
    lost_share: float  # 0..1: how much of it was without a planet in the picture
    # the planet's middle (x, y in px) in some 600 of the frames, NaN where none was seen. None: the Moon, the Sun
    places: np.ndarray | None = field(default=None, repr=False)
    dark: np.ndarray | None = field(default=None, repr=False)  # which of these frames are so dim
    # at which edges of the picture the imager saw the planet cut off in them: 1 left + 2 right + 4 top + 8 bottom; NaN where it
    # does not say. None: an older file
    cut: np.ndarray | None = field(default=None, repr=False)


@dataclass(eq=False)
class Item:
    """One recording. (Two items are the same only when they are one and the same object: they can be put in sets.)"""

    path: Path
    name: str  # its place inside the night's folder, with "/": the same on every computer, unique in the night
    object: str | None = None  # bodies.catalog key of the imager: "jupiter"
    target: str = ""  # what the user called it
    start: float | None = None  # UTC seconds
    mid: float | None = None
    end: float | None = None
    frames: int = 0
    size: int = 0  # bytes, with its .txt and .csv
    shape: tuple[int, int] | None = None  # (height, width) of a frame, px
    sensor: str = ""  # "mono", "RGB" (colour already) or the Bayer pattern
    bits: int = 8  # of a pixel in the file: 8 or 16
    kind: str = LIGHT
    filter: str | None = None
    seeing: float | None = None  # arcsec
    clear: float = 1.0  # 0..1: how much of it shows the whole planet and no clouds, as far as the frame log tells (judge.look)
    height: float | None = None  # degrees above the horizon in the middle of the recording; None: the site is not known
    curve: Curve | None = None
    # from a few frames (judge.peek), only where neither the seeing nor the curve is known; to compare only
    sharp: float | None = None
    problems: list[Problem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    meta: Meta = field(default_factory=Meta)
    finished: list[Path] = field(default_factory=list)  # pictures made from this recording alone earlier
    uses: dict[str, Path] = field(default_factory=dict)  # the flat and the dark that belong to it: "flat", "dark"
    found: tuple[Problem, ...] = ()  # those of the problems that the file itself shows (the others come from comparing)
    stamp: tuple = ()  # sizes and dates of its files: the same stamp, the same content

    @property
    def usable(self) -> bool:
        return self.frames > 0 and not self.has(BROKEN)

    @property
    def light(self) -> bool:
        return self.kind == LIGHT

    @property
    def seconds(self) -> float | None:
        return None if self.start is None or self.end is None else self.end - self.start

    @property
    def mono(self) -> bool:
        return self.sensor == "mono"

    @property
    def setup(self) -> tuple:
        """Recordings with the same setup were made with the same settings of the camera."""
        m = self.meta.get_value
        return (self.object, self.target if self.object is None else "", m("camera"), self.shape, self.sensor, self.bits,
                m("exposure_ms"), m("gain"), self.filter)

    @property
    def optics(self) -> tuple:
        """Pictures of recordings with the same optics can be compared and put together: same object, camera, scale and
        filter."""
        m = self.meta.get_value
        scale = m("scale")  # (not known: another size of the picture may mean another scale)
        return (self.object, self.target if self.object is None else "", m("camera"), m("telescope"),
                self.shape if scale is None else round(float(scale), 4), self.sensor, self.filter)

    def has(self, kind: str) -> bool:
        return any(getattr(p, "kind", OTHER) == kind for p in self.problems)


@dataclass
class Sequence:
    """Recordings made one after the other in even steps: the imager's sequence, or others that look like one."""

    items: list[Item]
    interval_s: float | None = None  # from start to start
    id: str = ""  # the imager's (when the sequence began); "": found by its even steps
    planned: int | None = None  # how many there should have been


@dataclass
class Capture:
    """One long recording that the imager cut into several files."""

    items: list[Item]


@dataclass
class FilterSet:
    """Recordings through different filters, taken in turn: together they make one colour picture."""

    by_filter: dict[str, list[Item]]

    @property
    def items(self) -> list[Item]:
        return by_time(i for v in self.by_filter.values() for i in v)

    @property
    def colour(self) -> bool:
        """Red, green and blue are all there."""
        return {"R", "G", "B"} <= set(self.by_filter)

    @property
    def missing(self) -> list[str]:
        return [f for f in "RGB" if f not in self.by_filter]


@dataclass
class Tile:
    index: int  # from 0
    row: int
    col: int
    x: float | None = None  # its middle, px from the Moon's middle: measured, or planned when it could not be measured
    y: float | None = None
    status: str = ""  # the imager's: done, chained, unverified, skipped, missing
    file: str | None = None  # the recording's file as the imager's list names it, from the computer it was made on
    items: list[Item] = field(default_factory=list)  # the recordings of it: a second try after clouds comes last
    best: Item | None = None  # the one to use


@dataclass
class Mosaic:
    file: Path | None  # the imager's …-tiles.json; None: only the recordings are there
    tiles: list[Tile]
    started: float | None = None
    scale: float | None = None  # arcsec per px

    @property
    def items(self) -> list[Item]:
        return by_time(i for t in self.tiles for i in t.items)

    @property
    def missing(self) -> list[Tile]:
        """Tiles that should be there and are not (those with nothing but sky are not counted)."""
        return [t for t in self.tiles if t.best is None and t.status != "skipped"]


@dataclass
class Span:
    """One night: recordings without a break of more than some six hours. The Sun by day is one of its own, apart from the
    planets of that evening."""

    label: str  # the date it began, in UTC: "2026-12-26"
    items: list[Item]
    start: float | None = None
    end: float | None = None
    sun: bool = False  # recordings of the Sun, and their flats and darks

    @property
    def title(self) -> str:
        return f"{self.label} · Sun" if self.sun else self.label


@dataclass
class Night:
    """All that is in a folder."""

    folder: Path
    recordings: list[Item] = field(default_factory=list)  # in order of time, those without a time last; flats and darks too
    nights: list[Span] = field(default_factory=list)
    sequences: list[Sequence] = field(default_factory=list)
    captures: list[Capture] = field(default_factory=list)
    filter_sets: list[FilterSet] = field(default_factory=list)
    mosaics: list[Mosaic] = field(default_factory=list)
    calibration: list[Item] = field(default_factory=list)  # flats and darks
    now: list[Path] = field(default_factory=list)  # being recorded at this moment: not in `recordings` yet
    results: list[Result] = field(default_factory=list)  # pictures made earlier
    notes: list[str] = field(default_factory=list)
    site: tuple[float, float] | None = None  # latitude, longitude (east positive) the heights were worked out for
    seconds: float = 0.0  # how long the reading took
    beside: dict = field(default_factory=dict)  # recordings of neighbouring folders, looked at for flats and darks (masters.py)

    @property
    def lights(self) -> list[Item]:
        return [i for i in self.recordings if i.light]

    @property
    def size(self) -> int:
        return sum(i.size for i in self.recordings)

    def find(self, name: str | Path) -> Item | None:
        """By its place in the folder ("Jupiter/2026-12-26/….ser") or by its full path."""
        p = Path(name)
        return next((i for i in self.recordings if i.name == str(name) or i.path == p), None)

    def objects(self) -> dict[str, list[Item]]:
        """The object (or the user's name for it, or "") -> its recordings, in the order they began."""
        out: dict[str, list[Item]] = {}
        for i in self.lights:
            out.setdefault(i.object or i.target, []).append(i)
        return out


@dataclass
class Result:
    """A picture made earlier, found by its project file (.stacker)."""

    path: Path
    sources: list[str]  # names of the recordings it was made from
    made: float | None = None
    what: str = ""  # what the batch made it as: "picture", "derotated", ...; "": made by hand
    key: str = ""  # the batch's key


def by_time(items: Iterable[Item]) -> list[Item]:
    return sorted(items, key=lambda i: (i.start is None, i.start or 0.0, i.name))


def body_name(key: str | None) -> str:
    from planetary_imager.bodies.catalog import BODIES
    return BODIES[key].name if key in BODIES else (key or "")


def utc_hm(t: float | None, seconds: bool = False) -> str:
    return "" if t is None else format(datetime.fromtimestamp(t, timezone.utc), "%H:%M:%S" if seconds else "%H:%M")


def utc_date(t: float) -> str:
    return f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d}"


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"

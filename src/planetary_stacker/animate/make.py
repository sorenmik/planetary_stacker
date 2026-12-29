"""From the pictures of a night to an animation.

`make_frames` prepares everything and gives `Frames`: a list of finished pictures, each made when it is asked for (the window's
player, the files). `animate_projects` does it from files to a file.

A picture for any moment is made from the recordings nearest in time (M1): each is turned to that moment, and they are mixed by
how near they are, how good, and how well each saw every place. The limb that is just turning out of view comes from the earlier
recording, the one that comes into view from the later. Never by fading one picture into the next, which shows every spot twice.
Where an object cannot be turned (the Moon, the Sun, Venus) the pictures can only be faded or held, and the notes say so."""
from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .. import __version__
from ..geometry.planet import PlanetView, pole_deg_for
from ..jobs import Job
from ..model import FinishSettings, Meta, Outline, Picture, Stack
from . import choose, save, text
from .paint import Painter
from .shots import FARTHEST, SURFACES, TURNS, Canvas, Shelf, Shot, fit_light, without_fringe
from .steady import MOON_CLIMB, Steadied, steady
from .surface import SunLook, hold_still

ENDS = ("back", "again", "pause")
UPS = ("north", "pole", "recorded")
WORKERS = max(2, min(4, (os.cpu_count() or 4) // 3))
FADED = 5.0  # times the usual distance of the recordings: what does not turn is not faded over a longer gap


@dataclass
class AnimationSettings:
    """Everything the user can choose for an animation."""

    fps: float = 24.0  # pictures a second
    seconds: float | None = None  # how long from the first to the last picture; None: from `between` and `fps`
    between: int = 3  # pictures between two recordings (when `seconds` is not given)
    each: int = 3  # how many recordings each picture is made of: more is less noise
    end: str = "back"  # "back" (there and back) | "again" (from the start) | "pause" (wait at the end, then from the start)
    pause: float | None = None  # seconds to wait at the ends; None: 1 for "pause", else 0
    first: int | None = None  # number of the first and the last picture that is used (0 is the first there is)
    last: int | None = None
    # the picture
    # "recorded" (the same way up as the finished pictures) | "north" (celestial north up, east left) | "pole" (the planet's north
    # pole up)
    up: str = "recorded"
    size: int = 0  # px of the longest side at most; 0: as large as the pictures are
    crop: float | None = None  # width of the picture in planet diameters (Saturn: of the rings); None: all that was recorded
    # the same look
    same_look: bool = True  # one sharpening for all, found on the best recording
    even_light: bool = True  # brightness and colour evened out
    even_sharpness: bool = False  # the sharper pictures softened a little towards the usual one
    steady: bool = True  # what is left of the wobble taken out
    leave_out: bool = True  # recordings lost to clouds or very bad seeing are not used
    fill_gaps: bool = True  # and their time is filled from the neighbours (else the animation jumps there)
    still: str = "fade"  # for what cannot be turned: "fade" one picture into the next | "hold" each until the next
    rotation: str | None = None  # Jupiter: "I", "II", "III", "systems" (I at the equator, II elsewhere) | "winds"; None: II
    # words on the picture
    text: list = field(default_factory=list)  # of "time", "meridian", "moons", "scale", "telescope"
    line: str = ""  # a line of one's own
    clock: str = "utc"  # "utc" | "local"
    corner: str = "bottom left"
    # the file
    format: str = "webp"  # a key of save.FORMATS
    quality: int = 90
    loops: int = 0  # how often it plays; 0: for ever
    # one long recording cut into pieces
    piece: float = 60.0  # seconds of each piece
    every: float = 60.0  # a new piece starts this many seconds after the last; less than `piece`: they overlap

    def __post_init__(self) -> None:
        if isinstance(self.text, str):  # "time, scale": as it comes from the command line
            self.text = [w.strip() for w in self.text.split(",") if w.strip()]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> AnimationSettings:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_window(cls, window) -> AnimationSettings:
        """What the Animate tab says. window: gui.settings.Settings, or anything with its anim_... values."""
        w = window
        return cls(fps=w.anim_fps, between=w.anim_between, each=w.anim_each, end=w.anim_end,
                   up="north" if getattr(w, "anim_north", False) else "recorded", steady=w.anim_hold, size=w.anim_size,
                   same_look=w.anim_same, even_light=w.anim_even, leave_out=w.anim_fill, fill_gaps=w.anim_fill,
                   text=list(w.anim_text), format=w.anim_format, piece=getattr(w, "anim_piece", cls.piece),
                   every=getattr(w, "anim_every", cls.every))

    def check(self) -> None:
        """ValueError with a sentence for the user when something cannot be."""
        def one_of(name: str, allowed: Iterable[str]) -> None:
            if getattr(self, name) not in allowed:
                raise ValueError(f"'{name}' is one of {', '.join(allowed)}, not {getattr(self, name)}")
        one_of("end", ENDS), one_of("up", UPS), one_of("still", ("fade", "hold")), one_of("clock", ("utc", "local"))
        one_of("corner", text.CORNERS), one_of("format", save.FORMATS)
        for t in self.text:
            if t not in text.KINDS:
                raise ValueError(f"'text' is made of {', '.join(text.KINDS)}, not {t}")
        for name, low, high in (("fps", 0.2, 120), ("between", 0, 1000), ("each", 1, 50), ("quality", 1, 100),
                                ("loops", 0, 65535), ("piece", 1, 1e6), ("every", 0.1, 1e6)):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"'{name}' is a number from {low:g} to {high:g}")
        if self.seconds is not None and not 0.1 <= self.seconds <= 3600:
            raise ValueError("'seconds' is a number from 0.1 to 3600")
        if self.crop is not None and not 0.2 <= self.crop <= 100:
            raise ValueError("'crop' is the width of the picture in planet diameters, for example 1.5")


# --- how many pictures, and when ----------------------------------------------------------------------------------------------


@dataclass
class Plan:
    """The moments of the pictures, and from which recordings each is made."""

    times: list[float]
    parts: list[list[tuple[int, float]]]  # (number of the recording among those used, share); the shares add up to 1
    filled: list[bool]  # its own recording was left out
    notes: list[str]
    alone: list[int] = field(default_factory=list)  # recordings that jumps cut off from all others


def make_plan(used: Sequence[float], left: Sequence[float], s: AnimationSettings, turns: bool, deg_per_s: float = 0.0,
              quality: Sequence[float] | None = None, laid: bool = False) -> Plan:
    """used, left: times of the recordings that are used and of those left out, in order. deg_per_s: how fast the planet turns.
    laid: it does not turn, but the pictures lie exactly on each other (the Moon, the Sun)."""
    used, notes = np.asarray(used, np.float64), []
    every = np.sort(np.concatenate([used, np.asarray(left, np.float64)]))
    usual = float(np.median(np.diff(every))) if len(every) > 1 else 0.0
    if len(used) < 2 or usual <= 0:
        return Plan([float(t) for t in used], [[(i, 1.0)] for i in range(len(used))], [False] * len(used), notes)
    span = float(used[-1] - used[0])
    if s.seconds is not None:
        n = max(2, round(s.seconds * s.fps))
    elif s.between == 0:
        n = 0
    else:
        n = max(2, round(span / usual * (s.between + 1)) + 1)
    # evenly in time, so that the planet turns evenly, however uneven the recordings are
    times = used.copy() if n == 0 else np.linspace(used[0], used[-1], n)
    wide = {(a, b) for a, b in zip(used, used[1:]) if turns and deg_per_s * (b - a) > FARTHEST}
    # what does not turn is faded over a few recordings lost to clouds, but not from one night to the next
    faded = {(a, b) for a, b in zip(used, used[1:]) if not turns and b - a > FADED * usual}
    gaps = [(a, b) for a, b in zip(used, used[1:]) if b - a > 1.6 * usual or (a, b) in wide]
    drop = np.zeros(len(times), bool)
    jumps, told = [], []  # the last recording before each gap that is not filled
    for a, b in gaps:
        if s.fill_gaps and (a, b) not in wide | faded:
            continue
        jumps.append(float(a))
        inside = (times > a + 0.5) & (times < b - 0.5)
        if b - a > 1.6 * usual:
            drop |= inside
            # (the last picture before and the first after the gap are the recordings themselves)
        elif n:  # no longer than usual: the recordings stay on as long, else two of them would flicker
            times[inside] = np.where(times[inside] - a <= b - times[inside], a, b)
        else:
            continue
        told.append(f"There is a gap of {_minutes(b - a)} after {_clock(a)}; the animation jumps there"
                    + (": the planet turned too far to fill it in." if (a, b) in wide else "."))
    if len(told) > 3:
        told = [f"{told[0][:-1]}. It does so at {len(told) - 1} more gaps."]
    notes += told
    times = times[~drop]
    if len(gaps) and n:
        ends = [t for a, b in gaps for t in (a, b) if drop.any() and np.abs(times - t).min() > 0.25 * usual]
        times = np.sort(np.concatenate([times, ends])) if ends else times
    # nothing is mixed across a jump: each side is made of its own recordings
    sides = [0, *(int(np.searchsorted(used, a, "right")) for a in jumps), len(used)]
    several, parts = turns or laid and s.still == "fade", []
    for t in times:
        k = sum(t > a + 0.5 for a in jumps)
        lo, hi = sides[k], sides[k + 1]
        near = _shares(float(t), used[lo:hi], s, several, None if quality is None else quality[lo:hi])
        parts.append([(lo + i, w) for i, w in near])
    filled = [bool(len(left)) and float(np.abs(np.asarray(left) - t).min()) < float(np.abs(used - t).min()) for t in times]
    alone = [a for a, b in zip(sides, sides[1:]) if b - a == 1]
    return Plan([float(t) for t in times], parts, filled, notes, alone)


def _shares(t: float, used: np.ndarray, s: AnimationSettings, several: bool,
            quality: Sequence[float] | None) -> list[tuple[int, float]]:
    """How much each recording counts at a moment. Counted in recordings, not in minutes, so that uneven spacing does no harm:
    the `each` nearest count fully, the next ones fade in and out, so that nothing jumps from one picture to the next. With only
    two at a time the noise would come and go: it is strong on a recording and weak between two.
    several: more than two may be mixed, as each place is where it belongs in all of them."""
    if len(used) == 1:
        return [(0, 1.0)]
    pos = float(np.interp(t, used, np.arange(len(used))))
    if not several:
        if s.still == "hold":
            return [(int(np.abs(used - t).argmin()), 1.0)]
        i = min(int(pos), len(used) - 2)
        f = pos - i
        return [p for p in ((i, 1.0 - f), (i + 1, f)) if p[1] > 1e-6]
    w = np.clip((s.each + 1) / 2 - np.abs(np.arange(len(used)) - pos), 0.0, 1.0)
    if quality is not None:
        q = np.asarray(quality, np.float64)
        near = w > 0
        w = w * np.clip(q / max(q[near].max(), 1e-12), 0.05, 1.0)
    w = np.where(w / w.sum() < 1e-3, 0.0, w)
    w = w / w.sum()
    return [(int(i), float(w[i])) for i in np.flatnonzero(w)]


def play_order(n: int, s: AnimationSettings) -> list[tuple[int, float]]:
    """One round of the animation: (number of the picture, seconds it is shown)."""
    a = min(max(0, s.first or 0), max(0, n - 1))
    b = min(max(a, n - 1 if s.last is None else s.last), max(0, n - 1))
    one = list(range(a, b + 1))
    order = one + one[-2:0:-1] if s.end == "back" else one
    dt = 1.0 / s.fps
    wait = (1.0 if s.end == "pause" else 0.0) if s.pause is None else max(0.0, s.pause)
    out = [(i, dt) for i in order]
    if wait and len(one) > 1:
        out[len(one) - 1] = (b, dt + wait)
        if s.end == "back":
            out[0] = (a, dt + wait)
    return out


def _minutes(s: float) -> str:
    return f"{s / 3600:.0f} hours" if s >= 18000 else f"{s / 60:.0f} minutes" if s >= 90 else f"{s:.0f} s"


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M")


@dataclass
class Estimate:
    pictures: int  # different ones
    shown: int  # in one round
    seconds: float  # of one round
    width: int
    height: int
    bytes: int  # of the file, roughly
    speed_up: float  # how many times faster than real time
    work_seconds: float  # to make it on this computer, roughly

    def as_text(self) -> str:
        size = f"{self.bytes / 1e6:.0f} MB" if self.bytes >= 2e6 else f"{max(1, self.bytes // 1000)} kB"
        return f"{self.pictures} pictures, {self.seconds:.1f} s at one go, {self.width} x {self.height}, about {size}"


def estimate(times: Sequence[float], settings: AnimationSettings, shape: tuple[int, int] = (1000, 1000),
             radius: float | None = None, body: str | None = "jupiter") -> Estimate:
    """What an animation will be like, before anything is worked out. times: of the recordings; shape (h, w) of their pictures;
    radius: of the planet, px. The file's size is a coarse guess; `Frames.file_size` measures it."""
    s, times = settings, sorted(times)
    plan = make_plan(times, [], s, body in TURNS)
    play = play_order(len(plan.times), s)
    w, h = _canvas_size(shape[1] / 2, shape[0] / 2, radius or 0.35 * min(shape), s, body)[0]
    k = w / max(1.0, 2 * (radius or 0.35 * min(shape)) * s.crop) if s.crop else min(1.0, w / shape[1])
    full = math.pi * ((radius or 0.35 * min(shape)) * k) ** 2 if body not in SURFACES else w * h
    f = save.FORMATS[s.format]
    n = len({i for i, _ in play}) if s.format in ("png", "mp4", "webm") else len(play)
    size = n * (full * f.kb_per_mpx / 1000 * (1.6 if s.quality > 95 and f.key == "webp" else 1.0) + 800)
    shown = sum(d for _, d in play)
    span = plan.times[-1] - plan.times[0] if plan.times else 0.0
    one_way = len({i for i, _ in play}) / s.fps
    return Estimate(len({i for i, _ in play}), len(play), shown, w, h, int(size), span / one_way if one_way else 0.0,
                    3.0 + len(times) * 1.5 + len(plan.times) * full / 1e6 * 0.35 * (s.each + 1) / WORKERS)


def _canvas_size(hx: float, hy: float, radius: float, s: AnimationSettings, body: str | None) -> tuple[tuple[int, int], float]:
    """((width, height), k): hx, hy: how far the recordings reach from the middle, px; k: the size of the drawing against
    them."""
    if s.crop and body not in SURFACES:
        hx = hy = s.crop * radius * (2.27 if body == "saturn" else 1.0)
    k = min(1.0, s.size / (2 * max(hx, hy))) if s.size else 1.0
    even = lambda v: max(16, 2 * int(v + 1e-6))  # noqa: E731 (videos need even sides)
    return (even(hx * k), even(hy * k)), k


# --- the list of pictures -----------------------------------------------------------------------------------------------------


class Frames(Sequence):
    """The pictures of an animation, made when they are asked for and then kept. Safe for several threads.

    frames[i]        uint8 red, green, blue (h, w, 3) or grey (h, w), with the words on it: for the screen and most files
    frames.deep(i)   the same as float32 0..1
    times, made_from the moment each shows (UTC), and what it was made of: [(name, share 0..1, seconds from its moment), ...]
    filled           True where the recording of that moment was left out
    play             one round: [(number of the picture, seconds), ...]
    notes, info      sentences for the user; everything measured (JSON)"""

    def __init__(self, painter: Painter, plan: Plan, settings: AnimationSettings, words, notes: list[str], info: dict,
                 close) -> None:
        self._painter, self._plan, self._words, self._close = painter, plan, words, close
        self.settings, self.notes, self.info = settings, notes, info
        self.times, self.filled = plan.times, plan.filled
        shots = painter.shots
        self.made_from = [[(shots[i].name, share, shots[i].time - t) for i, share in p] for t, p in zip(plan.times, plan.parts)]
        self.size = painter.canvas.size
        self._letters, self._strip = text.letter_height(min(self.size)), 0
        if len(self.times):
            self._strip = _strip_for(painter.canvas, settings.corner, self._letters,
                                     [words(self.times[0]), words(self.times[-1])])
            self.size = (self.size[0], self.size[1] + self._strip)
        self._made = Shelf(0.6e9)

    def __len__(self) -> int:
        return len(self.times)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        i = range(len(self))[i]
        img = self._made.get(i)
        if img is None:
            img = self.deep(i)
            img *= 255
            img += 0.5
            img = img.astype(np.uint8)
            self._made.put(i, img)
        return img

    def deep(self, i: int) -> np.ndarray:
        words = self._words(self.times[i])
        if self._strip and self._top:
            words.names = [(x, y + self._strip, name) for x, y, name in words.names]
        img = text.draw(self.without_words(i), words, self.settings.corner, self._letters).astype(np.float32, copy=False)
        return np.clip(img, 0, 1, out=img)

    @property
    def _top(self) -> bool:
        return self.settings.corner.startswith("top")

    def without_words(self, i: int) -> np.ndarray:
        img = self._painter.picture(self.times[i], self._plan.parts[i])
        if self._strip:  # the words' own strip of sky (see _strip_for)
            img = cv2.copyMakeBorder(img, self._strip if self._top else 0, 0 if self._top else self._strip, 0, 0,
                                     cv2.BORDER_CONSTANT, value=0)
        return img

    @property
    def play(self) -> list[tuple[int, float]]:
        return play_order(len(self), self.settings)

    @property
    def seconds(self) -> float:
        return sum(s for _, s in self.play)

    def ready(self, i: int) -> bool:
        """Made already: showing it takes no time."""
        return i in self._made

    def _at_once(self, workers: int) -> int:
        """Each thread needs memory for a dozen pictures: of large ones not many are made at a time."""
        return max(1, min(workers, int(1e8 / (self.size[0] * self.size[1] * 12))))

    def prepare(self, job: Job | None = None, workers: int = WORKERS) -> None:
        """Make all of them now, with several threads (before playing)."""
        job, n = job or Job(), len(self)
        with ThreadPoolExecutor(max_workers=self._at_once(workers), thread_name_prefix="frames") as pool:
            todo = [pool.submit(self.__getitem__, i) for i in range(n)]
            try:
                for k, t in enumerate(todo):
                    job.step(k / n, "Making the pictures in between")
                    t.result()
            except BaseException:
                for t in todo:
                    t.cancel()
                raise
        job.step(1.0)

    def file_size(self, format: str | None = None, quality: int | None = None) -> int:
        """Bytes the file will have, from packing a few of the pictures. Videos are smaller than this says."""
        n, format, quality = len(self), format or self.settings.format, quality or self.settings.quality
        some = sorted({0, n // 2, n - 1})
        with tempfile.TemporaryDirectory() as d:
            p = save.save_animation(Path(d) / "try", self, [(i, 0.1) for i in some], format, quality, deep=self.deep)
            size = sum(f.stat().st_size for f in p.iterdir()) if p.is_dir() else p.stat().st_size
        kept = {i for i, _ in self.play}
        return int(size / len(some) * (len(kept) if format in ("png", "mp4", "webm") else len(self.play)))

    def save(self, path: str | Path, job: Job | None = None) -> Path:
        """The animation as the settings say, with `<name>.json` beside it: what every picture was made of."""
        s = self.settings
        return save.save_animation(path, self, self.play, s.format, s.quality, s.loops, job, self.to_json(), self.deep,
                                   self._at_once(WORKERS))

    def to_json(self) -> dict:
        def at(t: float) -> str:
            return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return {"program": f"Planetary Stacker {__version__}", "settings": self.settings.to_json(), "notes": self.notes,
                **self.info, "size": list(self.size), "round_s": round(self.seconds, 3),
                "pictures": [{"time": at(t), **({"filled": True} if f else {}),
                              "from": [{"recording": n, "share": round(w, 3), "seconds_away": round(d, 1)} for n, w, d in m]}
                             for t, f, m in zip(self.times, self.filled, self.made_from)]}

    def close(self) -> None:
        """Let go of the memory and the temporary file."""
        self._made.close()
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# --- from stacks to the list --------------------------------------------------------------------------------------------------


@dataclass
class Item:
    """One recording as it comes in: a stack, perhaps with its finished picture; or a file that has them, read when needed."""

    name: str
    load: object  # () -> (Stack, Picture | None, FinishSettings | None)


def _items(given: Iterable) -> list[Item]:
    out = []
    for k, g in enumerate(given):
        if isinstance(g, Item):
            out.append(g)
        elif isinstance(g, (str, Path)):
            out.append(Item(Path(g).stem, lambda p=Path(g): _open(p)))
        else:
            st, pic = g if isinstance(g, (tuple, list)) else (g, None)
            when = datetime.fromtimestamp(st.time, timezone.utc).strftime("%H:%M:%S") if st.time else f"picture {k + 1}"
            out.append(Item(str(st.info.get("name") or when), lambda st=st, pic=pic: (st, pic, None)))
    return out


def _open(path: Path) -> tuple[Stack, Picture | None, FinishSettings]:
    from ..pipeline import open_stack
    st, recipe, _ = open_stack(path)
    return st, None, recipe.finish


@dataclass
class _First:
    """What is remembered of a stack after the first look."""

    item: Item
    time: float
    body: str | None
    filter: str | None
    outline: Outline | None
    known: bool  # which way is north and whether it is mirrored
    measured: choose.Measured
    shape: tuple[int, int]
    meta: Meta
    look: FinishSettings | None
    finished: bool  # came with a finished picture
    scale: float | None
    who: str  # telescope and camera
    notes: list[str]


def _first_look(item: Item, number: int) -> _First:
    st, pic, look = item.load()
    body, notes = st.meta.get_value("object"), []
    body = body.lower() if isinstance(body, str) else body
    if st.outline is None and st.time is not None and body not in (None, *SURFACES) and not st.surface:
        from ..pipeline import place
        notes = place(st)
    told = st.info.get("outline") or {}
    known = bool(told.get("north_known")) and bool(told.get("mirrored_known"))
    if "north_known" not in told:
        known = st.meta.known("north_deg") is not None
    planet = st.outline is not None and st.time is not None and body not in (None, *SURFACES)
    view = PlanetView.for_time(body, st.time, st.outline) if planet else None
    who = " · ".join(str(v) for v in (st.meta.get_value("telescope"), st.meta.get_value("camera")) if v)
    return _First(item, st.time if st.time is not None else math.nan, body, st.meta.get_value("filter"), st.outline, known,
                  choose.measure(st, view), st.image.shape[:2], st.meta, look, pic is not None, st.scale, who, notes)


def make_frames(stacks_or_pictures: Iterable, settings: AnimationSettings | None = None, job: Job | None = None,
                look: FinishSettings | None = None) -> Frames:
    """Everything up to the list of pictures; the pictures themselves are made when they are asked for.

    stacks_or_pictures: any mix of model.Stack, (Stack, Picture) when it is finished already, and .stacker files, of one object.
    look: how they are finished (None: from the best recording's own recipe)."""
    s, job = settings or AnimationSettings(), job or Job()
    s.check()
    items = _items(stacks_or_pictures)
    if len(items) < 2:
        raise ValueError("An animation needs at least two pictures of one object, or one long recording")
    notes: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        firsts = []
        for k, f in enumerate(pool.map(lambda a: _first_look(*a), zip(items, range(len(items))))):
            job.part(0.0, 0.25).step(k / len(items), "Looking at the pictures")
            firsts.append(f)
    firsts, body, untimed = _of_one_kind(firsts, notes)
    timed = not untimed
    planet, seen = body not in (None, *SURFACES) and timed, [f.outline is not None for f in firsts]
    why = [""] * len(firsts)
    if planet and sum(seen) >= max(2, len(firsts) / 2):  # (one without the planet's outline would keep all from being turned)
        why = ["" if there else "no planet" for there in seen]
    good = [i for i, w in enumerate(why) if not w]
    placed = planet and all(seen[i] for i in good)
    turns = placed and body in TURNS
    if not turns:
        notes.append(_why_not_turned(body, untimed, s))
    if s.leave_out:
        for i, w in zip(good, choose.leave_out([firsts[i].measured for i in good])):
            why[i] = w
    used, left = [f for f, w in zip(firsts, why) if not w], [(f, w) for f, w in zip(firsts, why) if w]
    if left:
        notes.append(_about_left(left, s))
    if len(used) < 2:
        raise ValueError("Fewer than two pictures are left for the animation")
    best = max(range(len(used)), key=lambda i: used[i].measured.quality)

    shelf = Shelf(1.0e9)
    try:
        shots, gamma = _finish_all(used, best, body, placed, s, look, shelf, job.part(0.25, 0.65))
        if placed and not all(f.known for f in used):
            notes += _find_north(shots, [f.known for f in used], shelf)
        if not placed:
            fit, more = hold_still(shots, shelf, body, [f.meta for f in used], job.part(0.65, 0.85))
            notes += more
            left += [(used[i], "nothing in common") for i in range(len(used)) if i not in fit]
            why = [dict((id(f), w) for f, w in left).get(id(f), "") for f in firsts]
            best, used, shots = used[best], [used[i] for i in fit], [shots[i] for i in fit]
            best = next((i for i, f in enumerate(used) if f is best), 0)
        done = steady(shots, lambda sh: shelf.get(sh.key), job.part(0.65 if placed else 0.85, 0.95), s.rotation,
                      s.steady, s.even_light, MOON_CLIMB if body == "moon" and timed else 0.0)
        for sh in shots:
            if sh.fringe is not None:
                shelf.put(sh.key, without_fringe(shelf.get(sh.key), sh.fringe))
        lights = np.array([max(f.measured.light, 1e-9) for f in used])
        if body == "moon" and s.even_light and s.same_look and not any(f.finished for f in used):
            lights = lights / np.array([sh.gain.mean() for sh in shots])  # (without what the climbing Sun did)
        done.light_before = float(lights.max() / lights.min() - 1)
        if done.light_before > 0.02 and s.even_light:
            notes.append(f"Brightness evened out: {100 * done.light_before:.0f} % between the brightest and the darkest "
                         f"recording before, {100 * done.light_after:.1f} % now.")
        top = max(f.measured.quality for f in used)
        for sh, f in zip(shots, used):
            sh.quality = f.measured.quality / top if top > 0 else 1.0
        if s.even_sharpness:
            _even_sharpness(shots, shelf)
        canvas = _canvas(shots, s, body)
        speed = abs(shots[0].view.bv.rotation_deg_day) / 86400 if placed else 0.0
        plan = make_plan([sh.time for sh in shots], [f.time for f, _ in left], s, turns, speed, [sh.quality for sh in shots],
                         body in SURFACES)
        notes += [f"{shots[n].name} does not fit to its neighbours; look at it." for n in done.failed if n not in plan.alone]
        if not timed:
            plan.notes.clear()
        notes += plan.notes
        painter = Painter(shots, shelf, canvas, gamma, s.rotation, max(len(p) for p in plan.parts) + 1 + WORKERS // 2)
    except BaseException:
        shelf.close()
        raise
    info = _about(firsts, why, shots, done, plan, best, used, body, gamma, turns)
    if canvas.view is not None:
        o = canvas.view.outline
        info |= {"pole_deg": round(o.pole_deg, 2), "mirrored": bool(o.mirrored), "north_known": all(f.known for f in used)}
    job.step(1.0)
    return Frames(painter, plan, s, _words(canvas, s, used[best].who, timed), notes, info, shelf.close)


def _of_one_kind(firsts: list[_First], notes: list[str]) -> tuple[list[_First], str | None, str]:
    """(the recordings that are used, in order; the object; why their times are of no use, "": they are)."""
    filters = [f.filter for f in firsts]
    if why := choose.why_not_one([f.body for f in firsts], filters, [len(f.measured.colours) == 1 for f in firsts]):
        raise ValueError(why)
    body = next((f.body for f in firsts if f.body), None)
    rest = [firsts[i] for i in choose.same_filter(filters)]
    if len(rest) < len(firsts):
        notes.append(f"The recordings were made through different filters; only the {len(rest)} with "
                     f"{rest[0].filter or 'no filter named'} are used.")
        firsts = rest
    known = [f for f in firsts if math.isfinite(f.time)]
    if 2 <= len(known) < len(firsts) and max(f.time for f in known) > min(f.time for f in known):
        lost = [f.item.name for f in firsts if not math.isfinite(f.time)]
        notes.append(f"{', '.join(lost)}: it is not known when {'this was' if len(lost) == 1 else 'these were'} recorded, so "
                     f"{'it is' if len(lost) == 1 else 'they are'} left out of the animation.")
        firsts = known
    untimed = "" if all(math.isfinite(f.time) for f in firsts) else "have no times"
    if not untimed:
        firsts = sorted(firsts, key=lambda f: f.time)
        if firsts[-1].time - firsts[0].time <= 0:
            untimed = "all have the same time"
    if untimed:
        for k, f in enumerate(firsts):
            f.time = 60.0 * k
    for f in firsts:
        notes += [f"{f.item.name}: {n}" for n in f.notes]
    return firsts, body, untimed


def _why_not_turned(body: str | None, untimed: str, s: AnimationSettings) -> str:
    what = "fades from each picture to the next" if s.still == "fade" and s.between else "shows each picture until the next"
    if untimed:
        return f"The recordings {untimed}, so nothing can be turned: the animation {what}, evenly."
    if body in SURFACES:
        return f"The {body.capitalize()} is held still on its surface; the animation {what}, as nothing there can be turned."
    if body in TURNS:
        return f"The planet's outline was not found in every picture, so it cannot be turned: the animation {what}."
    if body is None:
        return f"Which object this is, is not known, so it cannot be turned: the animation {what}."
    return f"{body.capitalize()}'s surface cannot be turned (nothing on it is known to move with it): the animation {what}."


def _about_left(left: list[tuple[_First, str]], s: AnimationSettings) -> str:
    words = {"clouds": "in clouds", "bad seeing": "in very bad seeing", "no planet": "without a planet to be found"}
    parts = []
    for w in dict.fromkeys(w for _, w in left):
        at = [_clock(f.time) for f, x in left if x == w]
        parts.append(f"{len(at)} recording{'s' if len(at) > 1 else ''} {words[w]} ({', '.join(at)})")
    end = "their moments are made from the ones beside them" if s.fill_gaps else "the animation jumps there"
    return f"Left out: {' and '.join(parts)}; {end}."


# --- one look -----------------------------------------------------------------------------------------------------------------


def _finish_all(used: list[_First], best: int, body: str | None, placed: bool, s: AnimationSettings,
                look: FinishSettings | None, shelf: Shelf, job: Job) -> tuple[list[Shot], float]:
    """Every stack finished in the same way, made linear again and put on the shelf."""
    from ..pipeline import finish_stack
    fixed = gamma = sun = None
    if not all(f.finished for f in used):
        st, _, own = used[best].item.load()
        job.step(0.0, "Finding the look on the best recording")
        asked = look or own or FinishSettings()
        found = finish_stack(st, asked, job.part(0.0, 0.1))
        # each recording has its own sky and its own seeing: those two are not made the same
        fixed, gamma = replace(found.settings, black=asked.black, psf_fwhm=asked.psf_fwhm), found.settings.gamma
        if body == "sun" and s.same_look:
            sun = SunLook.of(st, found, asked)
        del st, found
    want = used[best].measured.colours

    def one(k: int) -> tuple[Shot, float]:
        f = used[k]
        st, pic, own = f.item.load()
        if pic is None and sun is not None:
            pic = sun.finish(st)
        elif pic is None:
            # the same light first, so that the same values mean the same
            if s.even_light and len(want) == len(f.measured.colours):
                st = _brighter(st, want / np.maximum(f.measured.colours, 1e-9))
            pic = finish_stack(st, fixed if s.same_look else look or own or FinishSettings())
        g = float(pic.settings.gamma or 2.2)
        img = np.power(np.clip(np.asarray(pic.image, np.float32), 0, None), g)
        view = PlanetView.for_time(body, f.time, f.outline) if placed else None
        colours = 1 if img.ndim == 2 else img.shape[2]
        shot = Shot(k, f.item.name, f.time, img.shape[:2], colours, view, numbers={"scale": f.scale})
        if placed:
            shot.limb = fit_light(img, shot)
        shelf.put(k, img)
        return shot, g

    out = []
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="finish") as pool:
        todo = [pool.submit(one, k) for k in range(len(used))]
        try:
            for k, t in enumerate(todo):
                job.step(0.1 + 0.9 * k / len(used), "Finishing every picture in the same way")
                out.append(t.result())
        except BaseException:
            for t in todo:
                t.cancel()
            raise
    shots = [a for a, _ in out]
    if len({a.colours for a in shots}) > 1:
        raise ValueError(choose.TWO_KINDS)
    if placed:  # the same plain globe for all, so that the limb stays as it is from picture to picture
        ks = np.median([a.limb.k for a in shots], axis=0)
        for a in shots:
            a.limb = replace(a.limb, k=tuple(float(v) for v in ks))
    return shots, float(gamma or np.median([g for _, g in out]))


def _brighter(st: Stack, by: np.ndarray) -> Stack:
    black = np.asarray(st.black, np.float32)
    f = np.asarray(by, np.float32) if st.image.ndim == 3 else np.float32(np.mean(by))
    return replace(st, **{n: (getattr(st, n) - black) * f + black for n in ("image", "half_a", "half_b")})


def _find_north(shots: list[Shot], known: list[bool], shelf: Shelf) -> list[str]:
    """From one picture alone the pole may be at either end of the axis, and nobody said whether it is mirrored. A shot of which
    this is known stays as it is. Each of the others is compared with the nearest one that is done, both ways up (a German mount
    turns the picture over at the meridian). When none is known, the way the detail moves tells how they all lie."""
    from ..geometry.fit import alike, find_orientation
    from ..model import Meta
    turns = shots[0].turns

    def as_stack(sh: Shot) -> Stack:
        img, o = shelf.get(sh.key), sh.view.outline
        f = max(1, round(o.radius / 64))  # (a smaller picture is enough, and its detail is the planet's, not the noise)
        if f > 1:
            img = cv2.resize(img, (img.shape[1] // f, img.shape[0] // f), interpolation=cv2.INTER_AREA)
        m = Meta()
        m.put("object", sh.view.body.key, "measured")
        return Stack(img, img, img, np.ones(img.shape[:2], np.float32), time=sh.time, outline=o.scaled(1 / f), meta=m)

    done = [i for i, k in enumerate(known) if k] or [0]
    rest = [i for i in range(len(shots)) if i not in done]
    asked, unsure = len(rest), []
    while rest:
        i, j = min(((i, j) for i in rest for j in done), key=lambda p: abs(shots[p[0]].time - shots[p[1]].time))
        sh, o, ref = shots[i], shots[i].view.outline, shots[j].view.outline
        if math.cos(math.radians(o.pole_deg - ref.pole_deg)) < 0:
            o = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0)
        o = replace(o, mirrored=ref.mirrored)
        over = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0)
        sh.view = sh.view.with_outline(o)
        if turns:
            a, b = as_stack(shots[j]), as_stack(sh)

            def fits(pole: float) -> float:  # (which way it turns is open when nothing is known: the better of the two)
                return max(alike(a, b, shots[j].view.with_outline(replace(a.outline, mirrored=m)),
                                 sh.view.with_outline(replace(b.outline, pole_deg=pole, mirrored=m)))[0]
                           for m in ((ref.mirrored,) if any(known) else (False, True)))
            one, two = fits(o.pole_deg), fits(over.pole_deg)
            if two > max(0.3, one + 0.1):
                sh.view = sh.view.with_outline(over)
            elif one < max(0.3, two + 0.1):
                unsure.append(sh.name)
        rest.remove(i)
        done.append(i)
    if not turns:
        return []
    if any(known):
        return [f"North is not known for {asked} of the {len(shots)} recordings. It was found by comparing them with the others."
                + (f" The detail does not show it clearly in {', '.join(unsure)}; look at it." if unsure else "")]
    speed = abs(shots[0].view.bv.rotation_deg_day) / 86400
    # not too far for a good comparison
    last = max((sh for sh in shots if (sh.time - shots[0].time) * speed < 30), key=lambda sh: sh.time)
    if last is shots[0]:
        last = shots[1]
    found = find_orientation([as_stack(shots[0]), as_stack(last)], apply=False, laid=True)
    if not found.sure:
        return [found.sentence + " Should the planet turn the wrong way, say in the Derotate tab where north is."]
    for sh in shots:
        o = sh.view.outline
        sh.view = sh.view.with_outline(replace(o, pole_deg=(o.pole_deg + found.pole_deg_turn) % 360.0, mirrored=found.mirrored))
    return [found.sentence]


def _even_sharpness(shots: list[Shot], shelf: Shelf) -> None:
    """The better pictures are softened towards the middle one, never the other way round."""
    import cv2

    from ..geometry.limb import luminance
    sigmas = np.array([0.0, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0])

    def details(sh: Shot) -> np.ndarray:
        lum = luminance(shelf.get(sh.key)).astype(np.float32)
        if sh.view is not None:
            xs, ys = np.arange(sh.shape[1])[None, :], np.arange(sh.shape[0])[:, None]
            mask = sh.view.body_points(xs, ys)[2] < 0.75
        else:
            mask = lum > 0.25 * np.percentile(lum, 98)
        out = []
        for g in sigmas:
            b = cv2.GaussianBlur(lum, (0, 0), g) if g else lum
            out.append(float((b - cv2.GaussianBlur(b, (0, 0), 2.5))[mask].std() / lum[mask].mean()))
        return np.array(out)
    with ThreadPoolExecutor(max_workers=2) as pool:
        d = list(pool.map(details, shots))
    aim = float(np.median([x[0] for x in d]))
    for sh, x in zip(shots, d):
        sh.numbers["fine_detail"] = float(x[0])
        if x[0] > aim * 1.02:
            sh.soften = float(np.interp(aim, x[::-1], sigmas[::-1]))


# --- where it is drawn --------------------------------------------------------------------------------------------------------


def _canvas(shots: list[Shot], s: AnimationSettings, body: str | None) -> Canvas:
    """The part of the sky that every recording shows, around the planet; or as much as `crop` asks for."""
    mid = shots[len(shots) // 2]
    if mid.view is None:
        h, w = mid.shape  # (all are cut to the same part: surface.py)
        size, k = _canvas_size(w / 2, h / 2, 0.0, s, body)
        place = np.array([[1 / k, 0, (w - 1) / 2 - (size[0] - 1) / 2 / k], [0, 1 / k, (h - 1) / 2 - (size[1] - 1) / 2 / k]])
        return Canvas(size, None, place)
    # the finest scale there is
    largest = max(sh.view.outline.radius * mid.view.bv.radius_arcsec / sh.view.bv.radius_arcsec for sh in shots)
    o = mid.view.outline
    if s.up == "recorded":
        pole, mirrored = o.pole_deg, o.mirrored
    else:
        pole, mirrored = (0.0 if s.up == "pole" else pole_deg_for(mid.view.bv, 0.0, False)), False
    # how far to the sides, and up and down, every recording reaches from the planet's centre. (When it is turned against the
    # canvas the corners stay empty: black, as the sky is.)
    reach = np.array([np.inf, np.inf])
    for sh in shots:
        a = sh.to_canvas(Canvas((100, 100), mid.view.with_outline(Outline(0.0, 0.0, largest, o.ratio, pole, mirrored))))[:, :2]
        v = sh.view.outline
        room = np.array([min(v.cx, sh.shape[1] - 1 - v.cx), min(v.cy, sh.shape[0] - 1 - v.cy)])
        reach = np.minimum(reach, (room[:, None] / np.maximum(np.abs(a), 1e-9)).min(axis=0))
    reach = np.maximum(reach, 1.04 * largest)
    size, k = _canvas_size(reach[0], reach[1], largest, s, body)
    out = Outline((size[0] - 1) / 2, (size[1] - 1) / 2, largest * k, o.ratio, pole % 360.0, mirrored)
    return Canvas(size, mid.view.with_outline(out))


def _strip_for(canvas: Canvas, corner: str, letters: int, examples: list) -> int:
    """How many rows of sky a planet's picture gets below (above, for the upper corners) so that the lines in the corner do
    not run over the planet: 0 when they have room as it is. In a tight frame the limb comes closer to the edge than the lines
    are high, in every corner alike. examples: the words of some of the pictures (text.Words)."""
    lines = max((len(w.lines) for w in examples), default=0)
    if canvas.view is None or not lines:
        return 0
    wide = max(text._mask(line, letters).shape[1] for w in examples for line in w.lines)
    (w, h), edge, step = canvas.size, max(6, round(0.9 * letters)), round(1.4 * letters)  # as text.draw lays them out
    o = canvas.view.outline
    reach = o.radius * (2.3 if canvas.view.body.key == "saturn" else 1.0) + 0.5 * letters  # (the rings, wherever they point)
    x0, x1 = (edge - 3, edge - 3 + wide) if corner.endswith("left") else (w - edge + 3 - wide, w - edge + 3)
    y0, y1 = (edge, edge + step * lines) if corner.startswith("top") else (h - edge - step * lines, h - edge)
    dx, dy = max(x0 - o.cx, 0.0, o.cx - x1), max(y0 - o.cy, 0.0, o.cy - y1)  # from the planet's middle to the lines' box
    return 0 if dx * dx + dy * dy >= reach * reach else -(-int(step * lines + edge) // 2) * 2  # (even: the sides stay even)


def _words(canvas: Canvas, s: AnimationSettings, who: str, timed: bool):
    """The function that says what is written on the picture of a moment."""
    want = set(s.text)

    def words(t: float) -> text.Words:
        w = text.Words()
        view = canvas.view_at(t) if canvas.view is not None else None
        if s.line:
            w.lines.append(s.line)
        if "time" in want and timed:
            w.lines.append(text.time_text(t, s.clock))
        if "meridian" in want and view is not None and view.body.key in TURNS:
            w.lines.append(text.meridian_text(view.central_meridians()))
        if "telescope" in want and who:
            w.lines.append(who)
        if view is not None:
            if "scale" in want:
                w.bar = text.bar_for(min(canvas.size), view.scale)
            if "moons" in want:
                from ..geometry.moons import moons_at
                r = view.outline.radius
                for m in moons_at(view):
                    there = 0 <= m.x < canvas.size[0] and 0 <= m.y < canvas.size[1]
                    if m.kind == "moon" and m.visible and not m.on_disk and there:
                        w.names.append((m.x, m.y + m.radius + 0.03 * r + 3, m.name))
        return w
    return words


def _about(firsts: list[_First], why: list[str], shots: list[Shot], done: Steadied, plan: Plan, best: int, used: list[_First],
           body: str | None, gamma: float, turns: bool) -> dict:
    in_use = iter(shots)
    recs = []
    for f, w in zip(firsts, why):
        m = f.measured
        d = {"name": f.item.name, "light": round(m.light, 5), "detail": round(m.detail, 5), "noise": round(m.noise, 5)}
        if w:
            d["left_out"] = w
        else:
            sh = next(in_use)
            d |= {"quality": round(sh.quality, 3), "gain": [round(float(g), 4) for g in sh.gain[:sh.colours]],
                  "softened_px": round(sh.soften, 2)}
        recs.append(d)
    return {"object": body, "in_between": "turned" if turns else "faded", "look_from": used[best].item.name, "gamma": gamma,
            "filled_in": sum(plan.filled), "steadied": done.to_json(), "recordings": recs}


# --- from files to a file -----------------------------------------------------------------------------------------------------


def animate_projects(files: Sequence[str | Path], settings: AnimationSettings | None = None, out_dir: str | Path | None = None,
                     job: Job | None = None, choice: StackSettings | None = None, look: FinishSettings | None = None,
                     known: dict[Path, dict] | None = None) -> Path:
    """The animation of these .stacker files (pictures made earlier). Recordings may be among them: a long one is cut into
    pieces, which are stacked first. Returns the file; what each picture was made of is in the .json beside it.

    For recordings: choice, how they are stacked, and look, how they are finished (None: as the recipe for the object says);
    known, for each file what it does not say itself (as for pipeline.stack_file)."""
    from ..io.ready import UNTESTED, is_ready
    from ..pipeline import PROJECT, recipe_for
    from .pieces import VIDEOS, stack_pieces
    s, job = settings or AnimationSettings(), job or Job()
    s.check()
    files = [Path(f) for f in files]
    videos = [f for f in files if f.suffix.lower() in VIDEOS]
    for f in files:
        if f.suffix.lower() not in (*VIDEOS, PROJECT) and not is_ready(f):
            raise ValueError(f"{f.name}: an animation is made from {PROJECT} files, recordings, or finished stacks of other "
                             f"programs (.tif, .png, .fits)")
    given: list = [f for f in files if f not in videos]
    share = 0.75 if videos else 0.0
    notes = []
    with tempfile.TemporaryDirectory(prefix="pieces") as pieces:
        if videos:
            look = look or recipe_for(videos[0]).finish
            cut = stack_pieces(videos, s, Path(pieces), job.part(0.0, share), choice, known)
            given, notes = given + cut.items(look), cut.notes
        with make_frames(given, s, job.part(share, share + 0.4 * (1 - share)), look) as frames:
            frames.notes[:0] = notes
            if any(is_ready(f) for f in files):
                frames.notes.append(UNTESTED)
            folder = Path(out_dir) if out_dir else _beside(files[0])
            path = frames.save(folder / _name(frames, files), job.part(share + 0.4 * (1 - share), 1.0))
    job.step(1.0, "Done")
    return path


def _beside(f: Path) -> Path:
    from ..pipeline import results_folder
    return f.parent if f.parent.name == results_folder(f).name else results_folder(f)


def _name(frames: Frames, files: list[Path]) -> str:
    """2026-12-26-2134_5-Jupiter-animation, by the time of the middle picture, as the window names it; without times, after the
    first file."""
    if frames.times[0] > 1e8:
        from ..io.save import winjupos_name
        from ..night.items import body_name
        return winjupos_name(frames.times[len(frames) // 2], body_name(frames.info["object"]) or "Object", "animation")
    return re.sub(r"[^\w\-. ]+", "_", files[0].stem) + "-animation"

"""The only door from the window to the rest of the program. Every function here may be called from a background thread; none
of them knows anything about Qt. A part that is not there yet says so in plain words (`NotYet`) instead of breaking the
window."""
from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import json
import logging
import re
import tempfile
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..io.recording import Recording, open_recording
from ..jobs import Job, Stopped
from ..model import FinishSettings, Meta, Outline, Picture, Stack, StackSettings
from ..night.plan import PIECES
from .work import PlainError

log = logging.getLogger(__name__)

VIDEOS = (".ser", ".avi")
LOOK_FIRST_FRAMES, LOOK_FIRST_PIXELS = 1000, 4e8  # smaller recordings are stacked at once, without a quick stack to look at
FEWEST_PICTURES = 3  # so many single pictures of one kind in a folder are a recording
PROJECT = ".stacker"
STACKS = (PROJECT, ".npz")
MOST_STACKS = 40  # more single pictures than this at once are the frames of a recording, not finished stacks
SCREEN_GAMMA = 1.8  # for frames and stacks that nobody has given a look yet


class NotYet(PlainError):
    """A part of the program that is still being built."""


def part(module: str, what: str) -> Any:
    """A module of the program; what: its name for the user ("Derotation")."""
    try:
        return importlib.import_module(f"planetary_stacker.{module}")
    except ModuleNotFoundError as e:
        if (e.name or "").startswith("planetary_stacker"):
            raise NotYet(f"{what} is not available yet in this version") from None
        raise PlainError(f"{what} needs {e.name}, which is not installed") from None


def use_graphics_card(on: bool) -> None:
    """Whether recordings are stacked on the graphics card from now on."""
    part("core.gpu", "The graphics card").USE = "on" if on else "off"


def no_graphics_card() -> str:
    """Why this copy of the program cannot use graphics cards at all; "" when it can try."""
    return "" if part("core.gpu", "The graphics card").installed() else (
        "Not in this copy of the program: it needs the Python package wgpu. The ready-made program has it.")


def has(module: str) -> bool:
    try:
        return importlib.util.find_spec(f"planetary_stacker.{module}") is not None
    except (ImportError, ValueError):
        return False


def workers() -> int:
    """How many threads the heavy parts may use."""
    from ..core.frames import threads
    return min(threads(), 6)


# -- the night -------------------------------------------------------------------------------------


def scan(paths: Sequence[str | Path], job: Job, settings, previous=None):
    """What is in a folder (or a few files): a night.items.Night. previous: what it was before, to read only what is new."""
    from ..night.items import Night, by_time

    results = settings.results_folder if settings.results == "folder" and settings.results_folder else None
    site = (settings.latitude, settings.longitude) if settings.site_known else None

    paths = [Path(p) for p in paths]
    for p in paths:
        if not p.exists():
            raise PlainError(f"{p} is not there. Was it moved, or is its disk not connected?")
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0]
        if has("night.scan"):
            night = part("night.scan", "Reading a night").scan_folder(folder, job, previous, site=site, results=results)
            if not night.recordings and not night.now and (of_pictures := _picture_folders(folder)):
                return _night_of(folder, of_pictures, job, site, results)
            return night
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEOS)
    else:
        folder = paths[0].parent if paths else Path.cwd()
        files = [p for p in paths if p.suffix.lower() in VIDEOS]
        if not files and any(p.suffix.lower() in _picture_ends() for p in paths):
            if len(paths) > 1 or not _many_frames(paths[0]):
                raise PlainError("Open the folder with the single pictures instead: all the pictures in it are one recording")
            return _night_of(folder, paths, job, site, results)
        if files and has("night.scan"):  # (what the others in the folder tell about these is worth having)
            whole = part("night.scan", "Reading a night").scan_folder(folder, job, site=site, results=results)
            names = {p.resolve() for p in files}
            mine = [i for i in whole.recordings if i.path.resolve() in names]
            if len(mine) == len(files):
                return only(whole, mine)
    from ..night.quick import read_item

    items = []
    for k, f in enumerate(files):
        job.step(k / max(1, len(files)), "Reading the recordings")
        try:
            items.append(read_item(f, f.relative_to(folder).as_posix(), [q.name for q in f.parents]))
        except OSError as e:
            log.info("%s: %s", f, e)
    return Night(folder, recordings=by_time(items))


def _picture_ends() -> tuple[str, ...]:
    return part("io.recording", "Reading recordings").PICTURES


def _many_frames(path: Path) -> bool:
    """A FITS file can hold a whole recording."""
    with open_file(path) as rec:
        return rec.n > 1


def _picture_folders(folder: Path) -> list[Path]:
    """A folder with the single pictures of one recording: this one, or else those directly in it."""
    ends = _picture_ends()

    def holds_one(d: Path) -> bool:
        try:
            kinds = Counter(p.suffix.lower() for p in d.iterdir() if not p.name.startswith("."))
        except OSError:
            return False
        return any(kinds[e] >= FEWEST_PICTURES for e in ends)

    if holds_one(folder):
        return [folder]
    return [d for d in sorted(folder.iterdir()) if d.is_dir() and not d.name.startswith(".") and d.name != "stacked"
            and holds_one(d)]


def _night_of(folder: Path, sources: Sequence[Path], job: Job, site, results: str | None):
    """A night made of recordings that are not videos: folders of single pictures, or FITS files with many frames."""
    from ..night import groups, judge, masters
    from ..night.items import Night, by_time
    from ..night.quick import read_item
    from ..night.scan import height_of
    from ..pipeline import read_project_head

    items, made = [], {}
    for k, p in enumerate(sources):
        job.step(k / len(sources), "Reading the pictures")
        item = read_item(p, p.name, [q.name for q in ([p, *p.parents] if p.is_dir() else p.parents)][:4])
        if p.is_dir():
            item.size = sum(f.stat().st_size for f in p.iterdir() if f.is_file())
        if site is not None and item.object and item.mid is not None:
            item.height = height_of(item.object, item.mid, site)
        items.append(item)
        made.setdefault(Path(results) if results else p.parent / "stacked", {})[p.name] = item
    night = Night(folder, recordings=by_time(items), site=site)
    judge.look(night)
    groups.find(night, [])
    masters.find(night, None)
    for where, by_name in made.items():
        for f in sorted(where.glob("*" + PROJECT), key=lambda f: f.stat().st_mtime):
            try:
                names = read_project_head(f).get("sources", [])
            except (KeyError, OSError, ValueError, zipfile.BadZipFile):
                continue
            if len(names) == 1 and names[0] in by_name:
                by_name[names[0]].finished.append(f)
    return night


def only(night, items: list):
    """The same night with these recordings alone."""
    keep = {id(i) for i in items}
    return replace(night, recordings=items, sequences=[], captures=[], filter_sets=[], mosaics=[], calibration=[],
                   nights=[replace(n, items=[i for i in n.items if id(i) in keep]) for n in night.nights
                           if any(id(i) in keep for i in n.items)])


def live(folder: Path, job: Job, show, **how) -> None:
    """The recording that is being made in this folder, as a stack that grows. show: gets a night.live.LivePicture now and then,
    on this thread. Runs until the job is stopped."""
    part("night.live", "The live picture").live(folder, job, show, store=recipes(), **how)


def least_smear() -> float:
    """A colour smear shorter than this is left alone, px."""
    return part("finish.smear", "Taking out the colour smear").LEAST


def _call(fn, *args, **kw):
    """Give a function only the arguments it knows (the parts are built at the same time as this window)."""
    known = inspect.signature(fn).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in known.values()):
        kw = {k: v for k, v in kw.items() if k in known}
    return fn(*args, **kw)


def show_certainty(img: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """The picture for the screen (uint8), red where the two halves of the frames do not agree on its fine detail."""
    rgb = (np.dstack([img] * 3) if img.ndim == 2 else img).astype(np.float32)
    h, w = rgb.shape[:2]
    c = sure if sure.shape == (h, w) else cv2.resize(sure, (w, h), interpolation=cv2.INTER_LINEAR)
    doubt = np.clip((0.75 - c) / 0.5, 0, 1)[..., None] * 0.75  # (agreement of 0.75 and more is left as it is)
    red = rgb.mean(axis=2, keepdims=True) * np.array([1.25, 0.2, 0.2], np.float32)
    return np.clip(rgb + doubt * (red - rgb), 0, 255).astype(np.uint8)


def body_name(key: str | None) -> str:
    from ..night.items import body_name as name
    return name(key)


def hm(t: float | None) -> str:
    from ..night.items import utc_hm
    return utc_hm(t)


def hms(t: float | None) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S") if t is not None else ""


def serious(item) -> str:
    """The first problem of a recording that is worth a red block on the timeline, "" when there is none."""
    from ..night.items import SERIOUS
    return next((str(p) for p in getattr(item, "problems", []) if getattr(p, "kind", "") in SERIOUS), "")


def lost(item) -> bool:
    """A recording that nothing can be made of: clouds, or a broken file."""
    from ..night.items import BROKEN, CLOUDS
    return any(getattr(p, "kind", "") in (BROKEN, CLOUDS) for p in getattr(item, "problems", []))


def time_is_settled(item) -> None:
    """The user has said when it was recorded: no more doubts about it."""
    from ..night.items import TIMES
    item.found = tuple(p for p in item.found if getattr(p, "kind", "") != TIMES)
    item.problems = [p for p in item.problems if getattr(p, "kind", "") != TIMES]


TURNING = ("jupiter", "saturn", "mars", "uranus", "neptune")


def turns(object_key: str | None) -> bool:
    """A planet with detail that is known to move with it: it can be derotated. (Venus and Mercury show none in ordinary
    light: how-it-works.md, "Known limits".)"""
    return object_key in TURNING


def facing(object_key: str | None, time: float | None) -> str:
    """"I 73.4°   II 85.2°   III 68.7°": the longitudes in the middle of the disk."""
    if not turns(object_key) or time is None:
        return ""
    try:
        cm = part("geometry.planet", "The planet's rotation").PlanetView.for_time(object_key, time).central_meridians()
    except (PlainError, KeyError, ValueError):
        return ""
    return "&nbsp;&nbsp; ".join(f"{k} {v:.1f}°" if len(cm) > 1 else f"{v:.1f}°" for k, v in cm.items())


def rotation_limit_s(meta, object_key: str | None, time: float | None) -> float | None:
    """How long one recording may be before the planet's rotation smears its finest detail."""
    return part("long", "Long recordings").limit_s(meta, object_key, time)


def pieces_of(meta, object_key: str | None, seconds: float | None, time: float | None) -> int:
    """Into how many pieces a recording is cut before it is stacked, because its planet turns too far; 1: it is not cut."""
    return part("long", "Long recordings").pieces_for(meta, object_key, seconds, time)


def meridians(object_key: str | None, time: float | None) -> str:
    """"CM I 73° II 85° III 69°" at this moment; "" for what has none."""
    if not object_key or time is None or object_key in ("moon", "sun"):
        return ""
    try:
        cm = part("geometry.planet", "The planet's rotation").PlanetView.for_time(object_key, time).central_meridians()
    except (PlainError, KeyError, ValueError):
        return ""
    if len(cm) == 1:
        return f"CM {next(iter(cm.values())):.0f}°"
    return "CM " + " ".join(f"{k} {v:.0f}°" for k, v in cm.items())


# -- one recording ---------------------------------------------------------------------------------

DEBAYER = {"RGGB": cv2.COLOR_BayerBG2RGB, "BGGR": cv2.COLOR_BayerRG2RGB, "GRBG": cv2.COLOR_BayerGB2RGB,
           "GBRG": cv2.COLOR_BayerGR2RGB}


def open_file(path: str | Path) -> Recording:
    return open_recording(path)


def frame_picture(rec: Recording, i: int, stretch: tuple[float, float] | None = None) -> tuple[np.ndarray, tuple[float, float]]:
    """One frame for the screen, and the stretch used (give it back for the next frame, so that they do not flicker)."""
    raw = np.ascontiguousarray(rec.raw(int(min(rec.n - 1, max(0, i)))))
    if raw.dtype != np.uint8 and raw.dtype != np.uint16:
        raw = raw.astype(np.uint16)
    img = cv2.cvtColor(raw, DEBAYER[rec.bayer]) if rec.bayer in DEBAYER and raw.ndim == 2 else raw
    img = img.astype(np.float32) / np.float32(rec.full)
    if stretch is None:
        stretch = _stretch(img)
    return _screen(img, *stretch), stretch


def _stretch(img: np.ndarray) -> tuple[float, float]:
    k = max(1, int(np.sqrt(img.shape[0] * img.shape[1] / 300_000)))
    a = img[::k, ::k]
    if a.ndim == 3:
        a = a.max(axis=2)
    lo, hi = np.percentile(a, (1, 99.95))
    if hi - lo < 1e-3:
        lo, hi = 0.0, max(1e-3, float(a.max()))
    return float(lo), float(hi + 0.04 * (hi - lo))


def _screen(img: np.ndarray, black, white, gamma: float = SCREEN_GAMMA) -> np.ndarray:
    lo, hi = np.asarray(black, np.float32), np.asarray(white, np.float32)
    a = np.clip((img - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    a = cv2.pow(np.ascontiguousarray(a.astype(np.float32)), 1.0 / max(0.1, gamma))
    return cv2.convertScaleAbs(a, alpha=255)


def analyse(rec: Recording, settings: StackSettings, job: Job):
    """Measure the frames: a core.analyse.Analysis."""
    return _call(part("core.analyse", "Measuring the frames").analyse, rec, settings, job,
                 calibration=_calibration(rec, settings))


@dataclass
class Measured:
    """An Analysis as the graphs and the picture need it, whatever of it is there."""

    quality: np.ndarray
    good: np.ndarray
    why: list
    percent: float | None  # the first guess of how many frames to use, before anything is stacked
    patches: np.ndarray | None  # (n, 4): x, y, side, how good 0..1
    outline: Outline | None
    reference: np.ndarray | None  # for the screen
    n_reference: int = 0
    notes: list = field(default_factory=list)
    at: np.ndarray | None = None  # (frames, patches): how sharp each frame is at each patch
    seconds: float = 0.0  # how long it took
    # the frames in which the light jumped in one place, as when something flies through: number -> where in the frame
    # (left, top, right, bottom)
    crossed: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    # the frames around possible impacts, in the same way; and what is known about each (core/impact.py)
    lit: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    impacts: list[dict] = field(default_factory=list)


def measured(a) -> Measured:
    q = np.asarray(getattr(a, "quality", []), float)
    good = np.asarray(getattr(a, "good", np.ones(len(q), bool)), bool)
    ref = getattr(a, "reference", None)
    shown = None
    if ref is not None and getattr(ref, "ndim", 0) in (2, 3):
        ref = np.asarray(ref, np.float32)
        shown = _screen(ref, *_stretch(ref))
    rows, at = patch_rows(getattr(a, "patches", None)), None
    local, cell = getattr(a, "local", None), getattr(a, "cell", 0)
    if rows is not None and local is not None and cell:
        gy, gx = local.shape[1:]
        at = local[:, np.clip(rows[:, 1] // cell, 0, gy - 1).astype(int), np.clip(rows[:, 0] // cell, 0, gx - 1).astype(int)]
        if good.any():  # (how many of the frames are nearly as sharp there as its best ones)
            top = np.quantile(at[good].astype(np.float32), 0.98, axis=0)
            rows[:, 3] = np.clip((at[good] > 0.6 * top).mean(axis=0) * 2, 0, 1)
    lit = lit_at(a)
    return Measured(np.where(good, q, np.nan) if len(good) == len(q) else q, good, list(getattr(a, "why", []) or []),
                    getattr(a, "suggested_percent", None), rows, getattr(a, "outline", None), shown,
                    int(getattr(a, "info", {}).get("reference_frames") or 0), list(getattr(a, "notes", []) or []), at,
                    crossed={i: v for i, v in crossed_at(a).items() if i not in lit}, lit=lit,
                    impacts=list(getattr(a, "info", {}).get("impacts") or []))


def crossed_at(a) -> dict[int, tuple[float, float, float, float]]:
    """Measured.crossed from an Analysis."""
    marked = getattr(a, "crossed", None)
    if marked is None:
        return {}
    out = {}
    for i in np.flatnonzero(marked.reshape(len(marked), -1).any(axis=1)):
        rows, columns = np.nonzero(marked[i])
        # the cells lie on the reference picture. A surface's stay where they are on the sensor
        dx, dy = (-round(a.x0 / a.cell) * a.cell, -round(a.y0 / a.cell) * a.cell) if a.surface else (a.x[i] - a.x0, a.y[i] - a.y0)
        box = (columns.min() * a.cell + dx, rows.min() * a.cell + dy, (columns.max() + 1) * a.cell + dx,
               (rows.max() + 1) * a.cell + dy)
        out[int(i)] = tuple(float(min(max(v, 0), most)) for v, most in zip(box, (a.width, a.height) * 2))
    return out


def lit_at(a) -> dict[int, tuple[float, float, float, float]]:
    """Measured.lit from an Analysis: also some frames before and after, so that the light is seen coming and going."""
    out = {}
    for e in getattr(a, "info", {}).get("impacts") or []:
        more, r = max(5, (e["last"] - e["first"]) // 2), max(8.0, 1.8 * e["size"])
        for i in range(max(0, e["first"] - more), min(a.n, e["last"] + more + 1)):
            if np.isfinite(a.x[i]) and np.isfinite(a.y[i]):
                x, y = float(a.x[i]) + e["dx"], float(a.y[i]) + e["dy"]
                out[i] = (x - r, y - r, x + r, y + r)
    return out


def look_for_impacts(on: bool) -> None:
    from ..core import impact
    impact.LOOK = on


def impacts_of(stack: Stack | None, m: Measured | None) -> list[dict]:
    """The possible impacts in a recording, as far as it was measured or stacked."""
    found = list(stack.info.get("impacts") or []) if stack is not None else []
    return found or (m.impacts if m is not None else [])


def impact_text(e: dict) -> str:
    from ..core.impact import told
    return told(e)


def impact_film(path: Path, e: dict, folder: Path, stem: str, scratch: Path, job: Job) -> Path:
    """The small animation of an impact: the one beside the results, else a new one in the scratch folder."""
    from ..core.impact import mark
    name = f"{stem}-impact-{mark(e)}.webp"
    for there in (folder / name, scratch / name):
        if there.is_file():
            return there
    with open_file(path) as rec:
        return part("animate.flash", "Making animations").film(rec, e, scratch / name, job=job)


def save_impacts(stack: Stack, path: Path, folder: Path, stem: str, job: Job) -> tuple[list[Path], list[str]]:
    """The animations of the impacts in a stacked recording, beside its results. Also what went wrong."""
    pipe = part("pipeline", "Saving")
    made = pipe.Made([path], stack)
    pipe.write_impacts(made, folder, stem, job)
    return list(made.files.values()), made.notes


def collimation(path: Path, job: Job, **typed) -> Any:
    """What the recording says of the telescope's collimation (core.collimation.Collimation), or in words why it does not."""
    core = part("core.collimation", "Checking the collimation")
    with open_file(path) as rec:
        try:
            return core.check(rec, job, **typed)
        except core.CannotTell as e:
            return str(e)


def collimation_text(answer) -> list[str]:
    """The answer in sentences: the first says it all."""
    return part("core.collimation", "Checking the collimation").told(answer)


def patch_rows(p) -> np.ndarray | None:
    """Patches in whatever form as rows of centre x, y, side, how good (0..1)."""
    if p is None:
        return None
    if hasattr(p, "x") and hasattr(p, "y"):
        x, y = np.asarray(p.x, float), np.asarray(p.y, float)
        side = np.broadcast_to(np.asarray(getattr(p, "size", getattr(p, "side", 32)), float), x.shape)
        q = getattr(p, "quality", getattr(p, "score", None))
        q = np.full(x.shape, 0.7) if q is None else np.asarray(q, float)
        if q.ndim > 1:
            q = q.mean(axis=-1 if q.shape[0] == len(x) else 0)
        a = np.stack([x, y, side, q], axis=1)
    else:
        a = np.asarray(p, float)
        if a.ndim != 2 or not len(a):
            return None
        if a.shape[1] == 2:
            a = np.c_[a, np.full(len(a), 32.0), np.full(len(a), 0.7)]
        elif a.shape[1] == 3:
            a = np.c_[a, np.full(len(a), 0.7)]
        a = a[:, :4].copy()
    if not len(a):
        return None
    lo, hi = np.nanpercentile(a[:, 3], (5, 95))
    if hi > lo and (lo < 0 or hi > 1.0001):
        a[:, 3] = (a[:, 3] - lo) / (hi - lo)
    a[:, 3] = np.clip(np.nan_to_num(a[:, 3], nan=0.0), 0, 1)
    return a


@dataclass
class Share:
    """How many of the frames Auto took for a stack."""

    percent: float  # of several pieces: on average
    tried: list[float]  # one after the other; of several pieces: the fewest and the most
    pieces: list[float] = field(default_factory=list)  # what it took for each piece of a long recording


def share_found(st: Stack | None) -> Share | None:
    """None: the share was chosen by hand, or the stack does not say."""
    if st is None or not st.settings.percent:
        return None
    if st.singles is not None:  # (what the whole says about itself is that of one of them)
        each = [h["stack"] for h in st.singles.heads if h["stack"]["info"].get("percent_tried")]
        if st.singles.what != "piece" or not each:
            return None
        tried = sorted({float(t) for h in each for t in h["info"]["percent_tried"]})
        return Share(st.settings.percent, [tried[0], tried[-1]], [h["settings"]["percent"] for h in each])
    own = st.info.get("percent_tried")
    return Share(st.settings.percent, sorted(map(float, own))) if own else None


def shares_to_try(m: Measured) -> list[float]:
    """What Auto is going to try for a recording that is measured but not stacked."""
    return part("core.stacker", "Stacking").shares_to_try(m.percent, int(m.good.sum())) if m.percent else []


def sharpest_first(m: Measured) -> np.ndarray:
    """The numbers of all frames, from the sharpest to the worst. Last come those that are left out (clouds, a torn frame)."""
    q = np.asarray(m.quality, float)
    return np.argsort(-np.where(np.isfinite(q), q, -np.inf), kind="stable")


def about_frame(m: Measured | None, i: int) -> str:
    """How sharp this frame is among the others, or why it is left out."""
    if m is None or not 0 <= i < len(m.quality):
        return ""
    if i in m.lit:
        return "a possible impact inside the mark"
    if i in m.crossed:
        return "the light jumped inside the mark"
    if not m.good[i]:
        return "left out" + (f": {m.why[i]}" if i < len(m.why) and m.why[i] else "")
    q = m.quality[np.isfinite(m.quality)]
    if m.quality[i] >= q.max():
        return "the sharpest of all"
    if m.quality[i] <= q.min():
        return "the least sharp of all"
    return f"sharper than {100 * (q < m.quality[i]).mean():.0f} % of the frames"


def used_frames(m: Measured, percent: float | None, patch: int = -1) -> np.ndarray:
    """Which frames the graph shows as used: the best `percent` of the good ones. patch: the best ones there."""
    q = m.quality
    if m.at is not None and 0 <= patch < m.at.shape[1]:
        q = np.where(m.good, m.at[:, patch].astype(float), np.nan)
    out = np.zeros(len(q), bool)
    ok = np.flatnonzero(np.isfinite(q))
    if len(ok) and percent:
        k = max(1, round(len(q) * percent / 100))
        out[ok[np.argsort(-q[ok])[:k]]] = True
    return out


def stack(path: str | Path, settings: StackSettings, job: Job, analysis=None,
          known: dict | None = None) -> tuple[Stack, list[str]]:
    """known: what the user said or the folder tells about the recording: name -> (value, source)."""
    part("core.stacker", "Stacking")
    pipeline = part("pipeline", "Stacking")
    st, notes = pipeline.stack_file(path, settings, job, analysis, known or {})
    know(st, known or {})
    return st, pipeline.look_at(st) + notes


def first_look(path: Path, settings: StackSettings, finish: FinishSettings, job: Job, analysis=None,
               known: dict | None = None) -> np.ndarray | None:
    """A quick stack of a few of the best frames, sharpened like the real one, for the screen: something to look at while that
    is made. None when the recording is so small that the real one is there as soon."""
    core = part("core.stacker", "Stacking")
    with open_file(path) as rec:
        if rec.n < LOOK_FIRST_FRAMES or rec.n * rec.width * rec.height < LOOK_FIRST_PIXELS:
            return None
        try:
            part("pipeline", "Stacking").tell(rec, known or {})
            calibration = _calibration(rec, settings)
            quick = core.preview(rec, settings, job.part(0.0, 0.6), analysis, calibration)
            job.step(0.6, "Sharpening the preview")
            return _as_screen(Look(quick).finish(finish, job.part(0.6, 1.0)).image)
        except Stopped:
            raise
        except Exception:  # noqa: BLE001  (the real one will say what is wrong)
            log.exception("The first look at %s", path.name)
            return None


def _calibration(rec: Recording, settings: StackSettings):
    if not (settings.use_flat or settings.use_dark) or not has("io.calibrate"):
        return None
    return part("io.calibrate", "Flats and darks").find_calibration(rec.path, flat=settings.use_flat, dark=settings.use_dark)[0]


def own_scale(st: Stack) -> float | None:
    """Arcseconds per pixel of the stack itself: its meta has the recording's, and the stack may be enlarged."""
    scale = st.meta.get_value("scale")
    return float(scale) / (st.settings.enlarge or 1.0) if scale else None


def own_meta(st: Stack) -> Meta:
    """The stack's meta for a file of the stack's own picture: scale and pixel size are those of its pixels."""
    k = st.settings.enlarge or 1.0
    meta = Meta(st.meta)
    for name, value in (("scale", st.scale), ("pixel_um", (meta.get_value("pixel_um") or 0) / k or None)):
        if value and name in meta:
            meta[name] = type(meta[name])(value, meta[name].source)
        elif value:
            meta.put(name, value, "measured")
    return meta


def know(st: Stack, known: dict) -> bool:
    """Write these values into the stack's meta. True: something changed that matters for the planet's outline."""
    changed = False
    for name, (value, source) in known.items():
        before = st.meta.get_value(name)
        if name == "mid":
            _set_time(st, value, before, source)
        else:
            st.meta.put(name, value, source)
            if name == "scale":
                st.scale = own_scale(st)
        changed |= st.meta.get_value(name) != before
    return changed


def _set_time(st: Stack, mid: float, before: float | None, source: str) -> None:
    """The recording was made at another time than its file says: everything moves with its middle."""
    st.meta.put("time_from", "typed in", source)
    if before is None:
        st.meta.put("mid", mid, source)
        st.time = mid if st.time is None else st.time
        return
    d = mid - before
    for name in ("start", "mid", "end"):
        if (t := st.meta.get_value(name)) is not None:
            st.meta.put(name, t + d, source)
    st.time, st.first, st.last = (None if t is None else t + d for t in (st.time, st.first, st.last))
    move_impacts(st.info.get("impacts") or [], d)


def move_impacts(some: list[dict], d: float) -> None:
    for e in some:
        if e.get("time") is not None:
            e["time"] += d


def read_time(text: str, like: float | None) -> float:
    """What the user typed as a time (UTC), as UTC seconds: "2026-12-26 21:51:30", or without the date or the seconds
    ("21:51.5"). like: a time of the day that is meant when there is no date."""
    m = re.fullmatch(r"\s*(?:(\d{4})-(\d\d?)-(\d\d?)[ T]+)?"  # the date
                     r"(\d\d?):(\d\d?)(?::(\d\d?(?:\.\d+)?)|(\.\d+))?\s*(?:UTC?|Z)?\s*", text, re.IGNORECASE)
    try:
        if m is None or (m[1] is None and like is None) or float(m[6] or 0) >= 60:
            raise ValueError
        day = datetime(int(m[1]), int(m[2]), int(m[3])) if m[1] else datetime.fromtimestamp(like, timezone.utc)
        t = datetime(day.year, day.month, day.day, int(m[4]), int(m[5]), tzinfo=timezone.utc).timestamp()
    except ValueError:
        raise PlainError(f"“{text}” is not a time. Write it like 2026-12-26 21:51:30, in UTC") from None
    t += float(m[6]) if m[6] else 60 * float(m[7]) if m[7] else 0.0
    if m[1] is None:  # (the nearest one: 00:10 typed for a recording of 23:58 is the next day)
        t += 86400 * round((like - t) / 86400)
    return t


def place(st: Stack) -> list[str]:
    return part("pipeline", "Finding the planet's outline").place(st)


# -- from a stack to a picture ---------------------------------------------------------------------


class Look:
    """One stack and all its looks. Keeps what is worked out once (the finisher), so that a slider answers at once."""

    def __init__(self, stack: Stack) -> None:
        self.stack = stack
        self.clean = clean(stack)  # signal to noise
        self._finisher = None

    def without_cache(self) -> Look:
        """The same stack, without what was worked out for it: that is done again when it is sharpened the next time."""
        other = copy.copy(self)
        other._finisher = None
        return other

    def finish(self, settings: FinishSettings, job: Job | None = None) -> Picture:
        if not has("finish.finish"):
            return self.plain(settings)
        if self._finisher is None:
            self._finisher = part("finish.which", "Sharpening").finisher_for(self.stack)
        return _call(self._finisher.finish, settings, job=job)

    def advise(self, look: FinishSettings, job: Job | None = None):
        """Where the AI would set the controls: finish.ai.Advice."""
        if self._finisher is None:
            self._finisher = part("finish.which", "Sharpening").finisher_for(self.stack)
        return part("finish.ai", "The AI").suggest(self.stack, look, self._finisher, job)

    def plain(self, settings: FinishSettings) -> Picture:
        """Without sharpening: only its light, made fit for the screen."""
        img = np.asarray(self.stack.image, np.float32)
        lo, hi = _stretch(img)
        s = replace(settings, black=lo if settings.black is None else settings.black, white=hi if settings.white is None
                    else settings.white,
                    gamma=SCREEN_GAMMA if settings.gamma is None else settings.gamma)
        return Picture(_screen(img * _balance(img, s), s.black, s.white, s.gamma).astype(np.float32) / 255, s,
                       info={"plain": True})

    def before(self, used: FinishSettings) -> np.ndarray:
        """The stack itself for the left side of the line: the same light and colour as the finished picture, but not
        sharpened."""
        img = np.asarray(self.stack.image, np.float32)
        if self._finisher is None:
            return _as_screen(self.plain(used).image)
        if not hasattr(self._finisher, "prepared"):  # (the Sun, a very large mosaic)
            return _as_screen(self._finisher.before(used))
        if (on := getattr(self._finisher, "on", None)) is not None:  # (an empty line along the edge is filled in, as there)
            img = np.where(on if img.ndim == 2 else on[..., None], np.asarray(self._finisher.stack.image, np.float32), img)
        light = part("finish.light", "Sharpening")
        sky = np.asarray(self._finisher.prepared(used.align_colours, smear=used.smear)["black"], np.float32)
        x = (img - (sky if img.ndim == 3 else sky.ravel()[0])) * _balance(img, used) - (used.black - float(np.mean(sky)))
        return _as_screen(light.tone(x, used.white, used.gamma))

    def versions(self, what: str, around: FinishSettings, spread: float) -> list[tuple[str, FinishSettings, Picture]]:
        """Six looks beside each other: (name, settings, picture)."""
        self.finish(around)
        if self._finisher is None or not hasattr(self._finisher, "versions"):
            raise NotYet("Choosing by eye is not available yet in this version")
        out = []
        for v in self._finisher.versions(what, around, spread):
            if isinstance(v, tuple):
                pic = next(x for x in v if isinstance(x, Picture))
                name = next((x for x in v if isinstance(x, str)), "")
                sett = next((x for x in v if isinstance(x, FinishSettings)), pic.settings)
            else:
                pic, name, sett = v, v.info.get("name", ""), v.settings
            out.append((name, sett, pic))
        return out


AI_NAME = "Set by the AI"  # (finish.ai.NAME)


def ai_cannot(stack: Stack | None) -> str:
    """Why the AI cannot set the controls for this stack, "" when it can."""
    return part("finish.ai", "The AI").can_say(stack) if has("finish.ai") else "The AI is not in this version."


def settings_text(asked: FinishSettings, used: FinishSettings | None, stack: Stack | None) -> str:
    return part("finish.numbers", "The settings").as_text(asked, used, stack)


def clean(st: Stack) -> float | None:
    """How clean a stack is (S/N): the brightness of the object against the noise, from the difference of its two halves."""
    if st.half_a is None or st.half_b is None:
        return None
    h, w = st.image.shape[:2]
    middle = np.s_[max(0, h // 2 - 1000):h // 2 + 1000, max(0, w // 2 - 1000):w // 2 + 1000]
    grey = [np.asarray(a[middle] if a.ndim == 2 else a[middle][..., 1], np.float32) for a in (st.image, st.half_a, st.half_b)]
    black = float(np.ravel(st.black)[min(1, np.size(st.black) - 1)])
    light = grey[0] - black
    top = float(np.percentile(light, 99))
    on = light > 0.4 * top
    if top <= 0 or on.sum() < 50:
        return None
    d = grey[1] - grey[2]
    d = (d - cv2.GaussianBlur(d, (0, 0), 4))[on]  # (without what is only a little brighter on one side)
    noise = 1.4826 * float(np.median(np.abs(d))) / 2
    return float(np.median(light[on])) / noise if noise > 0 else None


def in_balance(stack: Stack, picture: Picture | None, every: int = 1) -> np.ndarray:
    """The stack in the levels of the camera, its colours in balance: what `black` and `white` are applied to. every: of so
    many pixels each way only one, for a graph."""
    img = np.asarray(stack.image[::every, ::every], np.float32)
    balance = picture.settings.balance if picture is not None else None
    if balance is None or img.ndim == 2:
        return img
    sky = np.asarray(picture.info.get("black", stack.black), np.float32)
    return (img - sky) * np.asarray(balance, np.float32) + np.float32(np.mean(sky))


def light_of(stack: Stack, balance: Sequence[float] | None) -> np.ndarray:
    """The stack with the sky's level taken out, in balance."""
    img = np.asarray(stack.image, np.float32) - np.asarray(stack.black, np.float32)
    return img * np.asarray(balance, np.float32) if balance is not None and img.ndim == 3 else img


def _balance(img: np.ndarray, s: FinishSettings):
    return np.asarray(s.balance, np.float32) if s.balance is not None and img.ndim == 3 else np.float32(1.0)


def _as_screen(a: np.ndarray) -> np.ndarray:
    return a if a.dtype == np.uint8 else cv2.convertScaleAbs(np.clip(np.ascontiguousarray(a), 0, 1), alpha=255)


def frames_text(st: Stack, made_with=None, measured=None, bold: bool = False) -> str:
    """ "its best 25 % in each part of the picture: 76 of 120 frames in all". Every alignment patch takes its own sharpest
    frames, so more different frames are in the stack than the percentage says."""
    used = f"<b>{st.frames_used:,}</b>" if bold else f"{st.frames_used:,}"
    # (the stack itself knows it. What was measured is only a first guess)
    percent = (getattr(getattr(st, "settings", None), "percent", None) or getattr(made_with, "percent", None)
               or getattr(measured, "percent", None))
    if not st.frames_total:
        return "a finished stack"
    if st.frames_used == st.frames_total:
        return f"all {used} frames"
    if not percent or st.frames_used <= round(percent / 100 * st.frames_total) + 1:
        return f"{used} of {st.frames_total:,} frames"
    return f"the best {percent:.0f} % of each part of the picture: {used} of {st.frames_total:,} frames in all"


def layer_sizes(stack: Stack | None = None) -> list[float]:
    """The detail sizes of the six layers, px of the stack."""
    try:
        sizes = getattr(part("finish.finish", "Sharpening"), "LAYER_SIZES", None) or getattr(part("finish.layers", "Layers"),
                                                                                             "SIZES", None)
        if sizes:
            return [float(s) for s in sizes][:6]
    except PlainError:
        pass
    return [2.0 * 2 ** k for k in range(6)]


def lines_on(outline: Outline | None, object_key: str | None, time: float | None,
             step: int = 20) -> tuple[list[np.ndarray], tuple | None]:
    """Latitude and longitude over the picture every `step` degrees, and where the letter E stands."""
    if outline is None or not object_key or time is None or object_key in ("moon", "sun"):
        return [], None
    try:
        v = part("geometry.planet", "The planet's grid").PlanetView.for_time(object_key, time, outline)
    except (PlainError, KeyError, ValueError):
        return [], None
    out = []

    def add(lon, lat) -> None:
        x, y, mu = v.pixel(lon, lat)
        front = mu > 0
        edges = np.flatnonzero(np.diff(np.r_[False, front, False].astype(int)))
        out.extend(np.stack([x, y], axis=-1)[i:j] for i, j in zip(edges[::2], edges[1::2]) if j - i > 1)

    around, up = np.linspace(0, 360, 181), np.linspace(-89.9, 89.9, 91)
    for lat in range(-80, 81, step):
        add(around, np.full_like(around, lat))
    for lon in range(0, 360, step):
        add(np.full_like(up, lon), up)
    x, y = v.sky_to_pixel(1.13, 0.0)
    return out, (float(x), float(y))


# -- files -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sky:
    """What the Object view draws: a body at a moment, turned as the picture is."""

    object: str  # bodies.catalog key; "": nobody knows what it is
    time: float | None  # UTC seconds; None: nobody knows when it was
    pole: float | None = None  # where the planet's own north pole points on the picture, degrees clockwise from up
    north: float | None = None  # where celestial north is, when the pole is not known
    mirrored: bool = False
    turned: str = ""  # how that is known, for the user
    sure: bool = True
    site: tuple[float, float] | None = None
    aperture_mm: float | None = None
    scale: float | None = None  # arcsec per pixel


TURNED = "Turned as the picture is."
NO_OBJECT = ("What was recorded is not known. Choose it in the menu behind ⚙, “This is …”. Then it is sharpened as it suits the "
             "object, drawn here, and a planet can be derotated.")
NO_TIME = "When this was recorded is not known. Say it in the menu behind ⚙, and the object is drawn here as it looked."


def sky_of(object_key: str | None, time: float | None, meta: Meta, settings, outline: Outline | None = None,
           info: dict | None = None, typed: dict | None = None) -> Sky | None:
    """info: a stack's own. typed: what the user said about the recording. None: it is no body of the solar system."""
    from planetary_imager.bodies.catalog import BODIES
    if not object_key and not meta.get_value("target"):  # (neither its name nor its folder's nor its settings say it)
        return Sky("", None, turned=NO_OBJECT, sure=False)
    if not object_key or object_key not in BODIES:
        return None
    guess = meta.get_value("time_from") == "file's date" and "mid" not in (typed or {})
    if time is None or guess:
        return Sky(object_key, None, turned=NO_TIME, sure=False)
    g, info, typed = meta.get_value, info or {}, typed or {}
    more = {"site": (settings.latitude, settings.longitude) if settings.site_known else None,
            "aperture_mm": g("aperture_mm"), "scale": g("scale")}
    time = 10.0 * (time // 10.0)  # (nothing on it moves in ten seconds; rounded down, as the minute in the picture's title)
    if outline is not None and object_key not in ("moon", "sun"):
        found = info.get("outline") or {}
        sure = bool(found.get("north_known", True)) and bool(found.get("mirrored_known", True))
        return Sky(object_key, time, round(outline.pole_deg, 1), None, outline.mirrored,
                   TURNED if sure else "Which way north is, is not known: it may be upside down or mirrored. The Derotate tab "
                   "lets you say it.", sure, **more)
    moon = info.get("moon") if object_key == "moon" else None
    if moon:
        from planetary_imager.control.field import is_mirrored, north_angle_of
        m = np.asarray(moon["px_to_sky"], float)
        return Sky(object_key, time, None, round(north_angle_of(m), 1), bool(is_mirrored(m)),
                   "Turned as the picture is: its place was found on the Moon's map.", True, **more)
    north, mirrored = typed.get("north_deg", meta.known("north_deg")), typed.get("mirrored", g("mirrored"))
    known = north is not None
    return Sky(object_key, time, None, float(north) if known else 0.0, bool(mirrored),
               TURNED if known else "Drawn with north up: which way north is on the picture is not known.", known, **more)


def sky_of_film(film: Film, i: int, settings) -> Sky | None:
    """The same for picture i of an animation."""
    if i >= len(film.times) or film.times[i] < 1e8 or not film.object:  # (without times they are counted from 1970)
        return None
    about = getattr(film.of, "info", None) or getattr(film.of, "about", None) or {}
    meta = Meta()
    if film.object not in ("moon", "sun") and about.get("pole_deg") is not None:
        o = Outline(0.0, 0.0, 1.0, 1.0, float(about["pole_deg"]), bool(about.get("mirrored")))
        known = bool(about.get("north_known", True))
        return sky_of(film.object, film.times[i], meta, settings, o, {"outline": {"north_known": known}})
    return sky_of(film.object, film.times[i], meta, settings)


def results_folder(recording: Path, settings, night=None) -> Path:
    """Where what is made from a recording goes: the same place for this one, derotated, mosaic, animation and the whole
    night (night.plan.results_for). night: the scan the recording is in, for the folders of a results folder of one's own."""
    results = settings.results_folder if settings.results == "folder" and settings.results_folder else None
    if has("night.plan"):
        return part("night.plan", "Saving").results_for(recording, results, night)
    return Path(results) if results else part("pipeline", "Saving").results_folder(recording)


def finished_stacks(paths: Sequence[str]) -> list[str]:
    """Those of the files that are a finished stack each: made here, or one picture of another program (.tif, .png, .fits)."""
    is_ready = part("io.ready", "Opening a stack of another program").is_ready
    pictures = [p for p in paths if is_ready(p)]
    if len(pictures) > MOST_STACKS:
        pictures = []
    return [p for p in paths if Path(p).suffix.lower() in STACKS or p in pictures]


def open_stack(path: Path) -> tuple[Stack, Any, dict]:
    """(stack, recipe or None, what the project file says) of a picture made earlier, or of a finished stack from another
    program: then head["notes"] has what the user should know."""
    if path.suffix.lower() != ".npz":
        pipe = part("pipeline", "Opening a picture again")
        try:
            stack, recipe, head = pipe.open_stack(path)
        except (KeyError, ValueError, OSError, zipfile.BadZipFile) as e:
            if not path.is_file():
                raise
            if path.suffix.lower() != PROJECT and isinstance(e, ValueError):  # (it says why)
                raise PlainError(str(e)) from e
            raise PlainError(f"{path.name} is damaged, or not a file of this program") from e
        if recipe is not None and recipe.object:
            recipe.object = recipe.object.split("-")[0]  # ("sun-halpha" is a recipe's word)
        return stack, recipe, head
    try:
        return Stack.load(path), None, {}
    except (KeyError, ValueError, zipfile.BadZipFile) as e:
        raise PlainError(f"{path.name} is not a stack of this program") from e


SEVERAL = ("derotated", "mosaic", "colour")  # what is made from several recordings


def made_kind(head: dict, path: Path) -> str:
    """What a project file holds, by its head: "derotated", "mosaic", "colour" (from R, G and B), or "stack" (one
    recording)."""
    what = head.get("kind") or (head.get("night") or {}).get("what")
    if what in SEVERAL:
        return what
    if len(head.get("sources") or []) > 1:
        return "mosaic" if "mosaic" in path.stem.lower() else "derotated"
    return "stack"


def night_look(head: dict) -> bool:
    """The whole night gave this picture the look it found on the object's best recording."""
    return bool((head.get("night") or {}).get("look"))


def made_from_several(folders: Sequence[Path]) -> list[dict]:
    """What lies in these folders of results and was made from several recordings: {"file", "kind", "sources" (file names)
    or "times" ("21:39:20" of each recording of a film), "made" (when, seconds)}. Only the heads of the files are read."""
    pipe, out = part("pipeline", "Opening a picture again"), []
    for folder in dict.fromkeys(Path(f) for f in folders):
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob(f"*{PROJECT}")):
            try:
                head = pipe.read_project_head(f)
            except (KeyError, ValueError, OSError, zipfile.BadZipFile):
                continue
            kind = made_kind(head, f)
            if kind in SEVERAL:
                out.append({"file": f, "kind": kind, "sources": [str(s) for s in head.get("sources") or []],
                            "made": float(head.get("made") or 0.0)})
        for f in sorted(folder.glob("*animation*.json")):
            film = f.with_suffix("")
            try:
                about = json.loads(f.read_text(encoding="utf-8"))
                times = [str(r.get("name", "")) for r in about.get("recordings", [])]
                if film.exists() and len(times) > 1:
                    out.append({"file": film, "kind": "film", "times": times, "made": f.stat().st_mtime})
            except (ValueError, OSError, AttributeError):
                continue
    return out


def make_recipe(object_key: str | None, stack: StackSettings, finish: FinishSettings, name: str = "") -> Any:
    mod = part("finish.recipe", "Recipes")
    return _call(mod.Recipe, name=name or "By hand", object=object_key, stack=stack, finish=finish)


def recipes():
    """The user's own recipes: finish.recipe's store in the folder of the settings; None while there is none."""
    from .settings import config_dir

    if not has("finish.recipe"):
        return None
    mod = part("finish.recipe", "Recipes")
    return mod.Store(config_dir() / "recipes")


def recipe_key(object_key: str | None, meta, name: str = "") -> str | None:
    """The object as the recipes name it: "sun-halpha" for the Sun in H-alpha."""
    if object_key != "sun":
        return object_key
    meta = Meta(meta)
    meta.put("object", "sun", "typed in")  # (perhaps only the user knows)
    return part("pipeline", "Recipes").object_key(meta, name)


def built_in(key: str) -> Any:
    """The program's own recipe with this name of the object ("sun-halpha")."""
    return part("finish.recipe", "Recipes").built_in(key)


def built_in_recipes(object_key: str | None) -> list:
    """The program's own recipes for this object. The Sun has two: in white light and in H-alpha."""
    if not object_key or not has("finish.recipe"):
        return []
    return [r for r in part("finish.recipe", "Recipes").built_ins() if (r.object or "").split("-")[0] == object_key]


FORMATS = {"png16": ".png", "tif16": ".tif", "jpg": ".jpg", "fits32": ".fits"}


def picture_formats() -> list[str]:
    """The kinds of files that a finished picture can be saved as."""
    if not has("io.save"):
        return ["png16"]
    known = ["png16", "tif16", "jpg"]
    return known + ["fits32"] if hasattr(part("io.save", "Saving"), "save_linear") else known


def winjupos_name(object_key: str | None, time: float | None, tag: str = "") -> str:
    """The name WinJUPOS reads the time from; "" when the time is not known. tag: what comes after it, "derotated"."""
    if time is None:
        return ""
    return part("io.save", "Saving").winjupos_name(time, body_name(object_key) or "Object", tag)


def save_results(stack: Stack, picture: Picture | None, recipe, sources: Sequence[Path], folder: Path, stem: str,
                 keep: Sequence[str], named: tuple[bool, bool, bool] | None = None, kind: str = "") -> list[Path]:
    """keep: "project", "stack" and "picture", or a picture's kind of file (FORMATS). All get the same new name; nothing is
    replaced. named: a second picture of the Moon with (the names of craters, the grid, the scale). kind: what it is, when
    it was made from several recordings ("derotated", "mosaic"): the project file remembers it."""
    pipe = part("pipeline", "Saving")
    keep = ["picture" if k == "png16" else k for k in keep]
    others = [k for k in keep if k in FORMATS]
    made = pipe.Made([Path(s) for s in sources], stack, picture)
    name, n = stem, 1
    while pipe.free_stem(folder, stem) != stem or any((folder / f"{stem}{FORMATS[k]}").exists() for k in others):
        n += 1
        stem = f"{name}_{n}"
    pipe.write_results(made, recipe, folder, stem, tuple(k for k in keep if k not in FORMATS),
                       {"kind": kind} if kind in SEVERAL else None)
    files = [Path(p) for p in made.files.values()]
    save = part("io.save", "Saving") if others else None
    for k in others:
        path = folder / f"{stem}{FORMATS[k]}"
        if k == "fits32":
            files.append(Path(save.save_linear(path, light_of(stack, None), own_meta(stack))))
        elif picture is not None:
            files.append(Path(save.save_picture(path, picture.image, 8 if k == "jpg" else 16, stack.meta, picture.settings)))
    if named and picture is not None and (image := with_names(picture, stack, *named)) is not None:
        path = pipe.free_stem(folder, f"{stem}-names")
        files.append(Path(part("io.save", "Saving").save_picture(folder / f"{path}.png", image, 16, stack.meta, picture.settings)))
    return files


# -- several recordings --------------------------------------------------------------------------------


@dataclass
class Single:
    """One of the stacks that a picture was turned and added up from, finished by itself."""

    number: int
    picture: np.ndarray  # uint8
    outline: Outline | None
    time: float | None
    frames_used: int
    frames_total: int
    clean: float  # signal to noise
    detail: str  # the finest that is real: "0.77″"
    name: str  # of a recording
    share: float | None  # how much of the picture it is, 0..1
    sharp: bool = True  # False: not sharpened yet
    before: np.ndarray | None = None  # uint8: as it was stacked, in the same light
    certainty: np.ndarray | None = None  # Picture.certainty

    def bytes(self) -> int:
        return sum(a.nbytes for a in (self.picture, self.before, self.certainty) if a is not None)


def single(some, k: int, settings: FinishSettings, job: Job | None = None) -> Single:
    """some: io.singles.Singles."""
    st = some.load(k)
    look = Look(st)
    pic, head = look.finish(settings, job), some.heads[k]
    size = pic.detail_arcsec
    detail = f"{size:.2f}″" if size and st.scale else f"{size:.1f} px" if size else ""
    return Single(k, _as_screen(pic.image), st.outline, st.time, st.frames_used, st.frames_total, look.clean or 0.0, detail,
                  head.get("name") or "", head.get("share"), before=look.before(pic.settings),
                  certainty=None if pic.certainty is None else np.asarray(pic.certainty, np.float16))


def soft_single(some, k: int, used: FinishSettings | None) -> Single:
    """The same at once, but not sharpened: to be seen until that is done. used: of the picture made of them all, with
    everything that was found for it."""
    st = some.load(k)
    look, head = Look(st), some.heads[k]
    img = _as_screen(look.plain(FinishSettings()).image) if used is None or used.black is None or used.white is None else \
        look.before(used)
    return Single(k, img, st.outline, st.time, st.frames_used, st.frames_total, look.clean or 0.0, "", head.get("name") or "",
                  head.get("share"), sharp=False, before=img)



def derotate(stacks: list[Stack], time: float | None, job: Job, body: str | None, moons: bool = True, systems: bool = False,
             weigh: bool = True,
             only_if_better: bool = True) -> tuple[Stack, list[str]]:
    """The stacks turned to one moment and added up, and what the user should know."""
    mod = part("geometry.derotate", "Derotation")
    notes: list[str] = []
    there = []
    for s in stacks:
        if s.outline is None or s.time is None:
            notes.append(f"The recording of {hm(s.time)} is not in it: the planet's outline was not found on it")
        else:
            there.append(s)
    if len(there) < 2:
        raise PlainError("The planet's outline was found on fewer than two of the recordings, so they cannot be turned")
    if has("geometry.fit") and not (fit := part("geometry.fit", "Derotation")).way_known(there):
        job.step(0.0, "Finding out how the planet turns")
        found = fit.find_orientation(there, body)
        notes.append(found.sentence)
    kw = {"moons": moons, "rotation": "systems" if systems and body == "jupiter" else None, "body": body,
          "weights": None if weigh else [1.0] * len(there)}
    if only_if_better:
        out, helped = mod.derotate_if_it_helps(there, time, job, **kw)
        if helped is not None:
            notes.insert(0, helped.sentence)
    else:
        out = mod.derotate(there, time, job, **kw)
        text = (out.info.get("derotation", {}).get("helped") or {}).get("sentence")
        notes = [text, *notes] if text else notes
    singles = part("io.singles", "Derotation")
    singles.keep(out, there, singles.RECORDING, [str(s.info.get("name") or "") for s in there])
    out.info.pop("name", None)  # (that of one of them)
    return out, notes


@dataclass
class Joined:
    """A mosaic: the picture as a stack, and where its tiles are."""

    stack: Stack
    tiles: list  # (corners (4, 2), label, "good" | "again" | "bad", a sentence about it, which of the stacks)
    notes: list[str]


def mosaic(stacks: list[Stack], job: Job, list_file: Path | None = None, even: bool = True, seams: bool = True,
           bend: bool = True,
           on_map: bool = True, north_up: bool = True) -> Joined:
    """Join tiles. list_file: the imager's list of them (tiles.json)."""
    make = part("mosaic.make", "Joining tiles")
    hints = json.loads(Path(list_file).read_text("utf-8")) if list_file is not None else None
    options = make.MosaicOptions(even_light=even, best_seams=seams, bend=bend, on_map=on_map, north_up=north_up,
                                 workers=workers())
    made = make.join(stacks, hints, options, job)
    again = {t.number for t in made.placed if t.state == "other try"}
    tiles = [(np.asarray(t.outline, float), str(t.number), "bad" if t.state == "by the list" else "again" if t.number in again
              else "good",
              tile_text(t), t.source) for t in made.placed if t.outline is not None]
    return Joined(made.stack, tiles, list(made.notes))


def seams_of(st: Stack) -> list[np.ndarray]:
    """The lines along which the tiles of a mosaic meet."""
    return [np.asarray(v, float) for v in st.info.get("mosaic", {}).get("seams", []) if len(v) > 1]


def find_on_moon(st: Stack, job: Job) -> str:
    """Finds a single picture of the Moon on the Moon's map and remembers its place in the stack. Returns "", or why the place
    is not known, in one sentence."""
    if st.info.get("moon"):
        return ""
    moon, place_ = part("mosaic.moonmap", "The Moon's map"), part("mosaic.place", "The Moon's map")
    maps = moon.moon_maps()
    if maps is None:
        return ("The maps of the Moon are not on this computer. Planetary Imager fetches them once, as soon as the Moon is "
                "picked in it.")
    if st.time is None:
        return "When it was recorded is not known, and with it which side the Moon turns to us. Type the time in: ⚙ above."
    h, w = np.asarray(st.weight).shape[:2]
    alone = place_.Placing([place_.Place(np.array([[1.0, 0, 0], [0, 1, 0]]), (w, h))], 0, [], 0.0, ["craters"])
    job.step(0.05, "Looking at the picture")
    found = moon.straighten([st], [place_.look_at(st)], alone, maps, job.part(0.1, 1.0))
    if found.frame is not None:
        st.info["moon"] = moon.frame_to_json(found.frame)
        if not st.scale or st.meta.source("scale") == "typed in":  # (the map knows it better)
            st.scale = float(found.frame.arcsec_per_px)
        return ""
    if not (st.scale or st.meta.get_value("scale")):
        return ("How large a pixel is on the sky is not known, and too little of the Moon's edge is in the picture to measure "
                "it. Type it in here: 3 % off is near enough.")
    guess = st.meta.get_value("time_from") == "file's date"
    return "The place was not found on the Moon's map: " + (
        "the time is only a guess from the file's date. Type it in: ⚙ above." if guess else
        "too few craters could be recognised, or the pixel size is wrong.")


def with_names(picture: Picture, st: Stack, names: bool, grid: bool, km: bool) -> np.ndarray | None:
    """The finished picture with the names of craters, latitude and longitude, and a scale drawn into it."""
    mod = part("mosaic.names", "Names on the Moon")
    over = mod.moon_overlay(st, names=names, grid=grid, scale=km)
    return None if over is None else mod.draw(picture.image, over)


def moon_overlay(st: Stack, names: bool, grid: bool, size: float) -> Any:
    """mosaic.names.Overlay for a picture whose place on the Moon is known: lines, circles and texts, in px of the picture.
    size: the height of the letters in the same px; the smaller they are, the more names there are."""
    h, w = st.image.shape[:2]
    most = int(np.clip(w * h / (60 * size * size), 20, 400))
    return part("mosaic.names", "Names on the Moon").moon_overlay(st, names=names, grid=grid, scale=False, size=size, most=most)


def moon_maps():
    """The imager's maps of the Moon, None when they are not on this computer."""
    return part("mosaic.moonmap", "The Moon's map").moon_maps()


def moon_ink() -> dict[str, tuple[float, float, float]]:
    """The colours of what `with_names` writes into a picture: red, green and blue, 0..1, by what it is."""
    return part("mosaic.names", "Names on the Moon").INK


def km_per_px(st: Stack) -> float | None:
    """How large a pixel is on the Moon, for a picture whose place on it is known."""
    frame = part("mosaic.moonmap", "The Moon's map").moon_frame(st)
    return float(frame.km_per_px) if frame is not None else None


def tile_text(t) -> str:
    """About one tile, for its tooltip."""
    said = [f"Tile {t.number}", "its place comes from the list only: nothing in it could be matched"
            if t.state == "by the list" else ""]
    said += [f"{t.used:.0%} of the picture comes from it" if t.used else "", t.note]
    return ", ".join(w for w in said if w)


# -- films ---------------------------------------------------------------------------------------------


@dataclass
class Film:
    """The pictures of an animation, ready to play."""

    pictures: Sequence[np.ndarray]  # uint8
    times: list[float]
    object: str | None = None
    notes: list[str] = field(default_factory=list)
    sources: list[Path] = field(default_factory=list)
    of: Any = None  # animate.make's own, or animate.opened's
    cut: bool = False  # made from the pieces of one long recording
    saved: list[Path] = field(default_factory=list)  # the files (or folders of pictures) written of it
    opened: Path | None = None  # a saved one, opened again: it can be played, but not saved as another kind of file

    def title(self, i: int) -> str:
        if i >= len(self.times):  # (nothing beside the file says when)
            return self.opened.name if self.opened is not None else ""
        t = datetime.fromtimestamp(self.times[i], timezone.utc)
        return f"{body_name(self.object) or ''} · {t:%Y-%m-%d %H:%M} UTC".strip(" ·")

    def close(self) -> None:
        if self.of is not None:
            self.of.close()


FILMS = (".webp", ".gif", ".apng", ".mp4", ".webm")


def is_film(path: Path) -> bool:
    """A saved animation, not a single picture. (One saved as pictures is a folder.)"""
    if path.suffix.lower() == ".png" and path.is_file():  # (an APNG has the same name, and tells it before its first picture)
        with open(path, "rb") as f:
            return b"acTL" in f.read(4096).partition(b"IDAT")[0]
    return path.is_dir() or path.suffix.lower() in FILMS


def open_film(path: Path, job: Job) -> Film:
    """A saved animation, to be played here."""
    got = part("animate.opened", "Opening an animation").open_animation(path, job)
    cut = len(got.names) > 1 and len({re.sub(r" \+\d+ s$", "", n) for n in got.names}) == 1
    return Film(got, got.times, got.object, list(got.notes), of=got, cut=cut, saved=[path], opened=path)


def open_picture(path: Path) -> np.ndarray:
    """A finished picture from its file, for the screen."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if img is None:
        raise PlainError(f"{path.name} cannot be read. Is it damaged?")
    if img.dtype == np.uint16:
        img = cv2.convertScaleAbs(img, alpha=255 / 65535)
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@dataclass
class CutUp:
    """The stacks of the pieces of one long recording. They are kept while films are made of them."""

    made: Any  # animate.pieces.Cut
    of: tuple  # what they were made of, and how
    folder: tempfile.TemporaryDirectory

    def close(self) -> None:
        self.folder.cleanup()


def cut_up(path: Path, choice: StackSettings, settings, known: dict, of: tuple, job: Job) -> CutUp:
    """One long recording cut into pieces as the Animate tab says, and each of them stacked."""
    pieces = part("animate.pieces", "Making animations")
    folder = tempfile.TemporaryDirectory(prefix="pieces", ignore_cleanup_errors=True)
    try:
        made = pieces.stack_pieces([path], film_settings(settings), Path(folder.name), job, choice, {path: known})
        return CutUp(made, of, folder)
    except BaseException:
        folder.cleanup()
        raise


def pieces_in_film(info, settings) -> tuple[int, str]:
    """(how many pieces a recording gives for a film, "") or (1, why it cannot be cut). info: night.items.Item."""
    from planetary_imager.bodies.info import fmt_duration
    pieces, seconds = part("animate.pieces", "Making animations"), getattr(info, "seconds", None) or 0.0
    n, frames, long = pieces.count_of(seconds, settings.anim_piece, settings.anim_every), info.frames, fmt_duration(seconds)
    if n < 2:
        return 1, (f"This recording lasts {long}: too short to be cut into pieces of {fmt_duration(settings.anim_piece)}. An "
                   f"animation needs a longer one, or at least two recordings.")
    if frames * settings.anim_piece / seconds < pieces.FEWEST:
        return 1, (f"This recording has {frames:,} frames in {long}: too few for pieces of "
                   f"{fmt_duration(settings.anim_piece)}.")
    return n, ""


def why_not_one_film(pieces: Sequence) -> str:
    """Why these recordings cannot be one animation, known before they are stacked; "": they can. pieces: session.Piece."""
    some = [(p.object, p.info.filter, p.info.mono) for p in pieces if p.info is not None]
    return part("animate.choose", "Making animations").why_not_one(*map(list, zip(*some))) if some else ""


def make_film(pictures: list, finish: FinishSettings, settings, job: Job, body: str | None) -> Film:
    """The pictures of a film. pictures: stacks, or the pieces of a recording (animate.pieces.Cut.items). settings: the window's
    (anim_...). They are all made here, so that playing them takes no time."""
    make = part("animate.make", "Making animations")
    pictures = sorted(pictures, key=lambda s: getattr(s, "time", None) or 0.0)
    frames = make.make_frames(pictures, film_settings(settings), job.part(0.0, 0.5), finish)
    try:
        frames.prepare(job.part(0.5, 1.0), workers())
    except BaseException:
        frames.close()
        raise
    return Film(frames, list(frames.times), body, list(frames.notes), of=frames)


def film_settings(settings) -> Any:
    """What the Animate tab says, as the animation's own settings."""
    return part("animate.make", "Making animations").AnimationSettings.from_window(settings)


def save_film(film: Film, kind: str, settings, folder: Path, job: Job) -> Path:
    """The film as a file of this kind (or a folder of pictures), at the speed that is set now."""
    save, frames = part("animate.save", "Saving animations"), film.of
    folder.mkdir(parents=True, exist_ok=True)
    stem = winjupos_name(film.object, film.times[len(film.times) // 2], "animation") or "animation"
    s = replace(frames.settings, fps=settings.anim_fps, end=settings.anim_end, format=kind)
    order = part("animate.make", "Making animations").play_order(len(frames), s)
    about = {**frames.to_json(), "settings": s.to_json(), "round_s": round(sum(t for _, t in order), 3)}
    return save.save_animation(folder / stem, frames, order, kind, s.quality, s.loops, job, about, frames.deep, workers())


def animation_formats() -> list:
    if not has("animate.save"):
        return []
    return part("animate.save", "Animations").available()


def film_length(recordings: int, between: int) -> int:
    """How many pictures a film has."""
    return recordings + max(0, recordings - 1) * between


# -- the whole night -------------------------------------------------------------------------------------


def night_options(settings, said: dict[Path, dict] | None = None, off: Sequence[str] = ()):
    """The window's settings as night.plan's Options. said: what the user typed about recordings; off: rows not to make."""
    from dataclasses import asdict

    options = part("night.plan", "The whole night").Options.from_json(asdict(settings))
    options.off = list(off)
    if hasattr(options, "said"):
        options.said = dict(said or {})
    return options


def make_plan(night, settings, span=None, said: dict[Path, dict] | None = None, off: Sequence[str] = (),
              tries: dict[str, int] | None = None):
    """night.plan's Plan with the window's settings, for one of the folder's nights (None: all). tries: which recording of a
    mosaic's tile the user wants, where there are several (the first one's path -> its number from 0)."""
    mod = part("night.plan", "The whole night")
    if tries:
        def chosen(t):
            k = tries.get(str(t.items[0].path)) if t.items else None
            return t if k is None else replace(t, best=t.items[k])
        night = replace(night, mosaics=[replace(m, tiles=[chosen(t) for t in m.tiles]) for m in night.mosaics])
    if span is not None:
        night = replace(night, nights=[span])
    plan = mod.make_plan(night, night_options(settings, said, off), recipes())
    _made_by_hand(plan)
    return plan


def piece_number(path: Path) -> int | None:
    """Of the picture that a batch made of one piece of a recording: which one it is, from 0. None: it is another picture."""
    from ..night.state import PIECE_FILE
    found = PIECE_FILE.search(path.name) if PIECES in path.parent.name else None
    return int(found[1]) - 1 if found else None


def nothing_to_make(plan) -> dict[str, str]:
    """Of what is ticked under "Outputs": why nothing comes of it, by the name of the setting."""
    return part("night.why", "The whole night").nothing_to_make(plan)


def _made_by_hand(plan) -> None:
    """Recordings that were stacked and saved in the window with the settings the batch would use are not stacked again."""
    from ..long import derotated_in, same_work
    from ..night.plan import recipe_of
    from ..pipeline import read_project_head

    for p in (p for r in plan.rows for p in r.pieces if p.what == "picture" and p.on and not p.ended):
        i = p.sources[0]
        try:
            project, want = Path(i.finished[-1]), recipe_of(i, recipes()).stack
            kinds = [k for k, on in (("flat", want.use_flat), ("dark", want.use_dark)) if on and k in i.uses]
            if project.stat().st_mtime < max(f.stat().st_mtime for f in (i.path, *(i.uses[k] for k in kinds))):
                continue
            if not same_work(read_project_head(project)["recipe"]["stack"], want,
                             pieces_of(i.meta, i.object, i.seconds, i.mid)):
                continue
        except (IndexError, KeyError, OSError, ValueError, zipfile.BadZipFile):
            continue
        beside = {k: project.with_name(project.stem + end) for k, end in (("picture", ".png"), ("stack", "-stack.tif"))}
        p.files = {"project": project} | {k: f for k, f in beside.items() if f.exists()}
        p.project, p.state, p.derotated = project, "before", derotated_in(project)


def night_page(plan) -> Path | None:
    """The night report that is there already."""
    about = part("night.report", "The night report").is_about
    folders = {p.folder for r in plan.rows for p in r.pieces}
    if plan.options.results:
        folders.add(Path(plan.options.results))
    pages = [f for d in folders if d.is_dir() for r in plan.rows for f in d.glob(f"night-{r.night}*.html")
             if about(f, plan.night.folder)]
    return max(pages, key=lambda f: f.stat().st_mtime, default=None)


def run_plan(plan, job: Job, on_event):
    run = part("night.batch", "The whole night").run_plan
    _remember([p for r in plan.rows for p in r.pieces if p.what == "picture" and p.state == "before"], plan)
    return run(plan, job, on_event, store=recipes())


def _remember(pieces: list, plan) -> None:
    """The batch looks into its own list of finished works before it begins: what was made in the window belongs there too."""
    from ..night.state import BusyError, State, key_of

    for folder in {p.folder for p in pieces}:
        state = State(folder)
        try:
            state.open()
            for p in (p for p in pieces if p.folder == folder):
                key = key_of(p, plan.options, recipes())
                if key not in state.made:
                    state.finish(key, p, p.project)
        except (BusyError, OSError) as e:  # (then they are made again)
            log.info("%s: %s", folder, e)
        finally:
            state.close()


def watch(folder: Path, options, on_text, job: Job, on_event=None, on_plan=None) -> None:
    """Go on with what is new in the folder. options: from `night_options`. on_event: the batch's events, as in `run_plan`.
    on_plan(plan, new recordings): the plan those events are about, when recordings have come and before work begins."""
    _call(part("night.watch", "Watching a folder").watch, folder, options, on_text=on_text, job=job, store=recipes(),
          on_event=on_event, on_plan=on_plan)


def waiting(text: str) -> bool:
    """The whole night says that it only waits for a recording: there is no share of the work to show."""
    return has("night.watch") and text == getattr(part("night.watch", "Watching a folder"), "WAITING", None)

"""N1: a folder read as a night: every recording, and what belongs together.

    night = scan_folder("D:/captures")
    night = scan_folder("D:/captures", previous=night)     # later again: only new and changed files are read

It works for the imager's folder with everything in it (Object/date/files), for one night of it, and for any folder with
recordings of other programs, whatever their names. Only headers, frame times, .txt and .csv are read. Nothing is written."""
from __future__ import annotations

import json
import os
import struct
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..io.names import object_of
from ..jobs import Job
from . import groups, judge, masters
from .items import DARK, FLAT, TIMES, Item, Night, Problem, Result, body_name, by_time
from .quick import PART, read_item, stamp_of

RECORDINGS = (".ser", ".avi")
RESULTS = "stacked"  # our results beside the recordings: not looked at for recordings
SKIP = {"$RECYCLE.BIN", "System Volume Information", RESULTS}
QUIET_S = 120.0  # a file that nobody has written to for so long is not being recorded any more
AHEAD_S = 900.0  # a file dated further in the future than this was not written a moment ago (a network disk's clock may differ)
SETTLED_S = 10.0  # ... an .avi: whether it is whole cannot be seen quickly
THREADS = 6


def scan_folder(folder: str | Path, job: Job | None = None, previous: Night | None = None, *,
                site: tuple[float, float] | None = None,
                results: str | Path | None = None) -> Night:
    """previous: an earlier scan of the same folder; what has not changed since is taken from it. site: latitude and longitude
    (east positive) for the objects' heights; None: not known. results: where finished pictures are, if not beside the
    recordings. Raises NotADirectoryError when there is no such folder."""
    t0, job, root = time.perf_counter(), job or Job(), Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"There is no folder {root}. Is the disk connected?")
    job.step(0.0, "Looking for recordings")
    night = Night(root, site=site)
    known = {i.path: i for i in previous.recordings} if previous is not None and previous.folder == root else {}
    videos, tiles, projects = _find(root, Path(results) if results else None, night)
    recording, wait = [], []
    for p in videos:
        (recording if _growing(p) else wait).append(p)
    night.now = recording

    def read(path: Path) -> Item | None:
        try:
            old = known.get(path)
            if old is not None and old.stamp == stamp_of(path):
                return replace(old, problems=list(old.found), finished=[])
            item = read_item(path, path.relative_to(root).as_posix(), _places(path, root))
            return item if item.stamp == stamp_of(path) else _still_changing(item)
        except FileNotFoundError:  # (gone since it was listed: renamed when the recording ended, or deleted)
            return None

    items: list[Item] = []
    with ThreadPoolExecutor(THREADS) as pool:
        try:
            for k, item in enumerate(pool.map(read, wait)):
                job.step(0.9 * (k + 1) / len(wait), "Reading what the recordings say")
                if item is not None:
                    items.append(item)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    night.recordings = by_time(items)
    night.calibration = [i for i in night.recordings if i.kind in (FLAT, DARK)]
    _heights(night, same=previous is not None and previous.site == site)
    job.step(0.92, "What belongs together")
    judge.look(night)
    groups.find(night, tiles)
    masters.find(night, previous)
    night.results = _results(projects, previous)
    _mark_finished(night)
    night.seconds = time.perf_counter() - t0
    job.step(1.0)
    return night


def as_said(night: Night, said: dict) -> Night:
    """The night as it is with what the user said about recordings: path -> {"mid": UTC seconds, "object": ...}. What the night
    has already (the window puts it there itself) changes nothing; else the groups are found anew, in a copy."""
    told = {Path(p): d for p, d in said.items()}
    new = {id(i): _told(i, told[i.path]) for i in night.recordings if told.get(i.path)}
    if all(v is None for v in new.values()):
        return night
    wanted = {i.path for s in night.nights for i in s.items}
    items = [new.get(id(i)) or replace(i) for i in night.recordings]
    for i in items:
        i.problems, i.finished = list(i.found), []
    out = replace(night, recordings=by_time(items), notes=[])
    out.calibration = [i for i in out.recordings if i.kind in (FLAT, DARK)]
    _heights(out, same=True)
    judge.look(out)
    groups.find(out, [m.file for m in night.mosaics if m.file is not None])
    masters.find(out, night)
    out.notes = list(dict.fromkeys([*night.notes, *out.notes]))
    out.nights = [s for s in out.nights if any(i.path in wanted for i in s.items)]  # (perhaps only one of them was asked for)
    _mark_finished(out)
    return out


def _told(i: Item, d: dict) -> Item | None:
    """The recording with what was said about it; None when it is known like that already."""
    mid, body = d.get("mid"), d.get("object") or i.object
    moved = mid is not None and (i.mid is None or abs(i.mid - mid) > 0.001)
    if not moved and body == i.object:
        return None
    out = replace(i, object=body, height=None)
    if moved:
        before = i.mid if i.mid is not None else mid
        out.mid = mid
        out.start, out.end = (mid if t is None else t + mid - before for t in (i.start, i.end))
        out.found = tuple(p for p in i.found if p.kind != TIMES)
    return out


def _find(root: Path, results: Path | None, night: Night) -> tuple[list[Path], list[Path], list[Path]]:
    """(recordings, the imager's lists of mosaic tiles, project files of finished pictures)."""
    videos, tiles, projects = [], [], []

    def cannot(e: OSError) -> None:
        night.notes.append(f"The folder {e.filename} cannot be read ({e.strerror})")

    for at, folders, files in os.walk(root, onerror=cannot):
        here = Path(at)
        if RESULTS in folders:
            projects += _projects(here / RESULTS)
        folders[:] = sorted(f for f in folders if f not in SKIP and not (results and here / f == results))
        for f in files:
            low = f.lower()
            if low.endswith(RECORDINGS) or low.endswith(PART):
                videos.append(here / f)
            elif low.startswith("mosaic-") and low.endswith("-tiles.json"):
                tiles.append(here / f)
    if results:
        projects += _projects(results)
    return sorted(videos), sorted(tiles), projects


def _projects(folder: Path) -> Iterator[Path]:
    for at, folders, files in os.walk(folder):
        folders[:] = [f for f in folders if not f.startswith(".")]  # (.work: half-way results of the batch)
        yield from (Path(at) / f for f in files if f.endswith(".stacker"))


def _growing(path: Path) -> bool:
    """Somebody is still writing or copying it. The imager gives its files their name at the end, other programs write the
    number of frames last, and of a copy a part is missing. Nothing that rested for two minutes counts as growing: then it is
    a recording that was broken off."""
    try:
        st = os.stat(path)
        age = time.time() - st.st_mtime
        # (a date well in the future: the clock that wrote it was wrong, and nothing tells how old the file is)
        if age > QUIET_S or age < -AHEAD_S:
            return False
        if path.name.lower().endswith(PART):
            return True
        if path.suffix.lower() != ".ser":
            return age < SETTLED_S
        with open(path, "rb") as f:
            head = f.read(178)
            if len(head) < 178:
                return True
            colour, _, w, h, bits, n = struct.unpack("<6i", head[18:42])
            if n <= 0:
                return True
            if st.st_size < 178 + n * w * h * (3 if colour in (100, 101) else 1) * (2 if bits > 8 else 1):
                return head.startswith(b"LUCAM")
            f.seek(-min(4096, st.st_size), os.SEEK_END)
            return not any(f.read(4096))  # (Windows gives a copy its full size at once; what has not come yet is zero)
    except FileNotFoundError:
        return False
    except OSError:  # (locked by the program that writes it)
        return True


def _still_changing(item: Item) -> Item:
    """It was written to while it was read: what was read may be wrong, and it must be read again the next time."""
    item.stamp = ()
    if item.usable:
        item.notes.append("The file changed while it was read. It is looked at again at the next refresh")
    return item


def _places(path: Path, root: Path) -> list[str]:
    """The folders a recording is in, the nearest first, up to the one that was opened. When that is a date (one night of the
    imager's), also the one above: it is called after the object."""
    out = []
    for p in path.parents:
        out.append(p.name)
        if p == root:
            above = p.resolve().parent.name
            if p.name[:4].isdigit() and object_of(above):
                out.append(above)
            break
    return out


# --- height above the horizon -------------------------------------------------------------------------------------------------


def _heights(night: Night, same: bool) -> None:
    """same: heights taken from the scan before are for the same site."""
    for i in night.recordings:
        if not same or night.site is None:
            i.height = None
        if night.site is None or not i.light or not i.object or i.mid is None:
            continue
        if i.height is None:
            i.height = height_of(i.object, i.mid, night.site)
        if i.height is not None and i.height < -1:
            i.problems.append(Problem(f"{body_name(i.object)} was {-i.height:.0f}° below the horizon at this time: the "
                                      f"recording's times, "
                                      "or the site in the settings, are wrong", TIMES))


def height_of(body: str, t: float, site: tuple[float, float]) -> float | None:
    """Degrees above the horizon (without refraction)."""
    from planetary_imager.bodies.catalog import BODIES
    from planetary_imager.bodies.ephemeris import horizon, view
    from planetary_imager.lunar.ephemeris import Site
    if body not in BODIES:
        return None
    where, when = Site(*site), datetime.fromtimestamp(t, timezone.utc)
    bv = view(body, when, where)
    return horizon(bv.ra, bv.dec, when, where).altitude


def imager_site() -> tuple[float, float] | None:
    """The site typed in on the imager's Mount tab on this computer, if there is one. It stays on this computer: `scan_folder`
    does not ask for it by itself."""
    from planetary_imager.config import SETTINGS_FILE
    try:
        s = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return (float(s["latitude_deg"]), float(s["longitude_deg"])) if s.get("site_set") else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


# --- what is finished already -------------------------------------------------------------------------------------------------


def _results(projects: list[Path], previous: Night | None) -> list[Result]:
    from ..pipeline import read_project_head
    old = {r.path: r for r in previous.results} if previous is not None else {}
    out = []
    for p in projects:
        if p in old:
            out.append(old[p])
            continue
        try:
            head = read_project_head(p)
            mark = head.get("night") or {}
            out.append(Result(p, [str(s) for s in head.get("sources", [])], head.get("made"), mark.get("what", ""),
                              mark.get("key", "")))
        except Exception:  # noqa: BLE001, S112  (a damaged project file: as if it were not there)
            continue
    return sorted(out, key=lambda r: r.made or 0.0)


def _mark_finished(night: Night) -> None:
    """Pictures of a single recording: beside it, in `stacked`; or in the results folder, by the name."""
    by_name: dict[str, list[Item]] = {}
    for i in night.recordings:
        by_name.setdefault(i.path.name, []).append(i)
    for r in night.results:
        if len(r.sources) != 1:
            continue
        for i in by_name.get(r.sources[0], []):
            if r.path.parent == i.path.parent / RESULTS or len(by_name[r.sources[0]]) == 1:
                i.finished.append(r.path)

"""What belongs together: nights, sequences, cut captures, filter sets, mosaics."""
from __future__ import annotations

import json
import re
from pathlib import Path, PureWindowsPath
from statistics import median

from .items import CLOUDS, NO_TIME, Capture, FilterSet, Item, Mosaic, Night, Sequence, Span, Tile, by_time, utc_date

NIGHT_GAP_S = 6 * 3600.0  # a longer break: the next night
CUT_GAP_S = 5.0  # the parts of a cut capture follow each other at once; this much when a frame or a slow disk came in between
SET_GAP_S = 15 * 60.0  # filters of one set are not further apart than this
STEP_GAP = 3.5  # a break of so many steps ends a sequence that was found by its steps
MIN_STEPS = 3  # recordings
TILE_TAG = re.compile(r"mosaic-r(\d+)c(\d+)")
TILE_OF = re.compile(r"(\d+)\s*/\s*(\d+)")
RETRY_S = 12 * 3600.0  # tiles taken again belong to the mosaic that began at most this long before


def find(night: Night, tile_lists: list[Path]) -> None:
    lights = [i for i in night.lights if i.usable]
    night.nights = spans(night.recordings)
    night.mosaics = mosaics(lights, tile_lists, night.notes)
    tiles = {id(i) for m in night.mosaics for i in m.items}
    free = [i for i in lights if id(i) not in tiles]
    night.captures = captures(free)
    night.sequences = sequences(free, night.captures)
    night.filter_sets = filter_sets(free)


# --- nights -------------------------------------------------------------------------------------------------------------------


def spans(items: list[Item]) -> list[Span]:
    """The Sun has its own, however short the break to the planets of that evening is."""
    timed = [i for i in by_time(items) if i.start is not None]
    of_sun = _of_the_sun(timed)
    out: list[Span] = []
    for sun in (True, False):
        side: list[Span] = []
        for i in timed:
            if of_sun[id(i)] != sun:
                continue
            if not side or i.start - side[-1].end > NIGHT_GAP_S:
                side.append(Span(utc_date(i.start), [], i.start, i.start, sun))
            side[-1].items.append(i)
            side[-1].end = max(side[-1].end, i.end or i.start)
        out += side
    out.sort(key=lambda s: s.start)
    without = [i for i in items if i.start is None]
    if without:
        out.append(Span(NO_TIME, without))
    return out


def _of_the_sun(timed: list[Item]) -> dict[int, bool]:
    """By id. What does not say what it shows goes with the recording that does and is nearest in time."""
    known = [i for i in timed if i.light and i.object]

    def apart(a: Item, b: Item) -> float:
        return max(a.start - (b.end or b.start), b.start - (a.end or a.start), 0.0)
    return {id(i): (i if i.object or not known else min(known, key=lambda k: apart(i, k))).object == "sun" for i in timed}


# --- captures cut into several files ------------------------------------------------------------------------------------------


def captures(items: list[Item]) -> list[Capture]:
    out: list[list[Item]] = []
    open_: dict[tuple, list[Item]] = {}  # by camera and object: the capture whose next part is waited for
    for i in by_time(items):
        n = i.meta.get_value("segment")
        if n is None or i.start is None:
            continue
        who = (i.object, i.target, i.meta.get_value("camera"))
        last = open_.get(who)
        if n > 1 and last and last[-1].meta.get_value("segment") == n - 1 and i.start - (last[-1].end
                                                                                         or last[-1].start) < CUT_GAP_S:
            last.append(i)
        else:
            open_[who] = [i]
            out.append(open_[who])
    return [Capture(c) for c in out if len(c) > 1]


# --- sequences ----------------------------------------------------------------------------------------------------------------


def sequences(items: list[Item], cut: list[Capture] = ()) -> list[Sequence]:
    told: dict[str, list[Item]] = {}
    rest: list[Item] = []
    parts = {id(i) for c in cut for i in c.items}
    for i in by_time(items):
        sid = i.meta.get_value("sequence")
        if sid and i.meta.get_value("sequence_count") != 1:  # ("1 of 1": Record was pressed for each of them)
            told.setdefault(str(sid), []).append(i)
        elif i.start is not None and id(i) not in parts:
            rest.append(i)
    out = []
    for sid, members in told.items():
        if len(members) < 2:
            continue
        m = members[0].meta.get_value
        starts = _starts(members)
        step = m("sequence_interval_s") or (median(b - a for a, b in zip(starts, starts[1:])) if len(starts) > 1 else None)
        out.append(Sequence(members, step, sid, m("sequence_count")))
    by_setup: dict[tuple, list[Item]] = {}
    for i in rest:
        by_setup.setdefault(i.setup, []).append(i)
    for members in by_setup.values():
        out += _even_steps(members)
    return sorted(out, key=lambda s: s.items[0].start or 0.0)


def _starts(members: list[Item]) -> list[float]:
    """When each capture of a sequence began: one that was cut into files counts once."""
    return [i.start for i in members if i.start is not None and i.meta.get_value("segment", 1) == 1]


def _even_steps(items: list[Item]) -> list[Sequence]:
    """Recordings with the same settings that began at even intervals; one or two may be missing in between."""
    out = []
    for run in runs(items):
        if len(run) < MIN_STEPS:
            continue
        steps = [b.start - a.start for a, b in zip(run, run[1:])]
        step = median(steps)
        near = [next((k for k in (1, 2, 3) if abs(d - k * step) <= max(3.0, 0.12 * step)), 0) for d in steps]
        if step > 0 and near.count(0) <= 0.2 * len(steps) and near.count(1) >= 0.75 * len(steps):
            out.append(Sequence(run, round(step, 1)))
    return out


def runs(items: list[Item], longest: float | None = None) -> list[list[Item]]:
    """Cut where the break is much longer than the usual step (or than `longest` seconds)."""
    items = [i for i in by_time(items) if i.start is not None]
    if len(items) < 2:
        return [items] if items else []
    steps = [b.start - a.start for a, b in zip(items, items[1:])]
    limit = STEP_GAP * median(steps) if longest is None else longest
    out = [[items[0]]]
    for step, i in zip(steps, items[1:]):
        if step > limit:
            out.append([])
        out[-1].append(i)
    return out


# --- filters ------------------------------------------------------------------------------------------------------------------


def filter_sets(items: list[Item]) -> list[FilterSet]:
    """R, G, B (and L, IR ...) taken in turn: R G B R G B, several of each (RRR GGG BBB), or there and back (R G B B G R)."""
    by_object: dict[tuple, list[Item]] = {}
    for i in by_time(items):
        if i.filter and i.mono and i.start is not None:
            by_object.setdefault((i.object, i.target if i.object is None else "", i.meta.get_value("camera")), []).append(i)
    out = []
    for members in by_object.values():
        rounds: list[list[list[Item]]] = []  # a round is a list of runs of one filter
        last = None
        for i in members:
            if last is None or i.start - (last.end or last.start) > SET_GAP_S:
                rounds.append([[i]])
            elif i.filter == last.filter:
                rounds[-1][-1].append(i)
            elif i.filter in {r[0].filter for r in rounds[-1]}:
                rounds.append([[i]])
            else:
                rounds[-1].append([i])
            last = i
        for a, b in zip(rounds, rounds[1:]):  # there and back: the filter at the turning point belongs to both ways
            near = b[0][0].start - (a[-1][-1].end or a[-1][-1].start) <= SET_GAP_S
            if near and len(a[-1]) > 1 and a[-1][0].filter not in {r[0].filter for r in b}:
                half = len(a[-1]) // 2
                b.insert(0, a[-1][-half:])
                del a[-1][-half:]
        out += [FilterSet({r[0].filter: r for r in done}) for done in rounds if len(done) > 1]
    return sorted(out, key=lambda s: s.items[0].start)


# --- mosaics ------------------------------------------------------------------------------------------------------------------


def mosaics(items: list[Item], tile_lists: list[Path], notes: list[str]) -> list[Mosaic]:
    out = []
    for path in tile_lists:
        try:
            out.append((path, read_tiles(path)))
        except OSError as e:
            note = f"{path.name}, the list of a mosaic's tiles, cannot be read ({e.strerror or e})"
            notes += [note] if note not in notes else []
        except (ValueError, KeyError, TypeError, AttributeError):
            note = (f"{path.name}, the list of a mosaic's tiles, is damaged: it was not written to its end, or it was changed "
                    f"by hand. Its tiles are put together by their names and times instead")
            notes += [note] if note not in notes else []
    out.sort(key=lambda m: m[1].started or 0.0)
    taken: set[int] = set()
    by_name: dict[str, list[Item]] = {}
    for i in items:
        by_name.setdefault(i.path.name, []).append(i)
    for path, m in out:  # first what the lists name: they may have come from another folder or computer, so by the file's name
        for t in m.tiles:
            named = by_name.get(PureWindowsPath(t.file).name, []) if t.file else []
            near = [i for i in named if i.path.parent == path.parent] or named
            if near and id(near[0]) not in taken:
                t.items.append(near[0])
                taken.add(id(near[0]))
    orphans = []
    for i in by_time(items):  # then the first tries, which the list has forgotten, and recordings without a list
        place = _tile_place(i)
        if place is None or id(i) in taken:
            continue
        mine = [m for path, m in out if path.parent == i.path.parent and m.started is not None and i.start is not None
                and -60 <= i.start - m.started <= RETRY_S and _slot(m, place) is not None]
        if mine:
            _slot(mine[-1], place).items.append(i)
        else:
            orphans.append((i, place))
    found = [m for _, m in out]
    found += _without_list(orphans)
    for m in found:
        for t in m.tiles:
            t.items = by_time(t.items)
            clear = [i for i in t.items if not i.has(CLOUDS)]
            t.best = (clear or t.items)[-1] if t.items else None  # (the last one: it was taken again for a reason)
    return [m for m in found if m.items]


def read_tiles(path: Path) -> Mosaic:
    d = json.loads(path.read_text(encoding="utf-8"))
    tiles = []
    for t in d["tiles"]:
        x, y = (t["mx"], t["my"]) if t.get("mx") is not None else (t["x"], t["y"])
        tiles.append(Tile(int(t["index"]), int(t["row"]), int(t["col"]), float(x), float(y), str(t.get("status", "")),
                          t.get("file")))
    started, scale = d.get("started_utc"), d.get("arcsec_per_px")
    return Mosaic(path, tiles, None if started is None else float(started), None if scale is None else float(scale))


def _tile_place(i: Item) -> tuple[int | None, int, int, int | None] | None:
    """(number from 0, row, column, how many tiles) of a recording that is a mosaic's tile."""
    tag, told = TILE_TAG.search(i.path.name), TILE_OF.match(str(i.meta.get_value("mosaic_tile") or ""))
    if tag is None and told is None:
        return None
    row, col = (int(tag[1]), int(tag[2])) if tag else (-1, -1)
    return (int(told[1]) - 1, row, col, int(told[2])) if told else (None, row, col, None)


def _slot(m: Mosaic, place: tuple) -> Tile | None:
    number, row, col, count = place
    if count is not None and count != len(m.tiles):
        return None
    for t in m.tiles:
        if (t.row, t.col) == (row, col) if row >= 0 else t.index == number:
            return t
    return None


def _without_list(orphans: list[tuple[Item, tuple]]) -> list[Mosaic]:
    """The mosaic was broken off, or its list was lost: the tiles that are there, by folder and time."""
    out: list[Mosaic] = []
    last: dict[tuple, tuple[Mosaic, float]] = {}
    for i, (number, row, col, count) in orphans:
        who = (i.path.parent, count, i.shape)
        m, end = last.get(who, (None, 0.0))
        if m is None or (i.start or 0.0) - end > 3600.0:
            m = Mosaic(None, [], i.start, i.meta.get_value("scale"))
            out.append(m)
        t = next((t for t in m.tiles if (t.row, t.col, t.index) == (row, col, number if number is not None else t.index)), None)
        if t is None:
            t = Tile(number if number is not None else len(m.tiles), row, col, status="unverified")
            m.tiles.append(t)
        t.items.append(i)
        last[who] = m, i.end or i.start or 0.0
    return [m for m in out if len(m.tiles) > 1]

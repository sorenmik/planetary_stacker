"""N3: what will be made from a night, before it starts, with the time and the disk space it needs.

    plan = make_plan(scan_folder(folder), Options())
    print(plan.as_text())

One `Row` for each object of each night (a mosaic has its own), as in the table of the window; a row's `Piece`s are the single
works, in the order they are done. Switch things off with the options, or set `row.on` / `piece.on` to False before
`run_plan`."""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from . import judge
from .groups import runs
from .items import NO_TIME, FilterSet, Item, Mosaic, Night, Span, body_name, plural, utc_date, utc_hm
from .quick import stem_of
from .speed import Speeds
from ..model import FinishSettings

ANIMATE = 2  # recordings: from so many an animation of a planet that turns is made ...
SERIES = 10  # ... and of anything else: a few pictures of the Moon mostly show different places
LONG_S = 600.0  # seconds: from so long an animation is made of one recording alone
# how long the recordings may take together that are turned to one moment and added up, seconds. The faster it turns, the more
# of one
# end is out of sight at the other
TOGETHER_S = {"jupiter": 20 * 60.0, "saturn": 30 * 60.0, "mars": 40 * 60.0}
TOGETHER_ELSE_S = 60 * 60.0
MANY = 4  # recordings with the same problem: from more than so many one line is written about all of them
SPARE = 500e6  # bytes that should stay free on the disk
SINGLE = 0.1  # of the room of a stack in full: one that is kept to be looked at (measured: 0.09 to 0.10)

STACKS, PICTURES = "stacks", "pictures"  # Options.keep
WHAT = ("picture", "pieces", "colour", "derotated", "animation", "mosaic")
WORK = ".work"  # inside the results folder: stacks that are needed on the way and not kept
PIECES = "-pieces"  # the end of a folder's name: the pictures of the pieces that a recording was stacked in


@dataclass
class Options:
    """The Batch tab. The names are those of the window's settings, so `Options.from_json(asdict(settings))` works."""

    make_pictures: bool = True  # a sharpened picture of every recording
    make_pieces: bool = False  # of a recording that is stacked in pieces (long.py): a picture of each piece too
    make_derotated: bool = True  # recordings close in time: derotate and add up
    make_animation: bool = True  # an animation of 2 or more recordings
    make_long_animation: bool = True  # an animation of one long recording, cut into pieces
    make_colour: bool = True  # R, G and B: one colour picture
    make_mosaic: bool = True  # mosaic tiles: one mosaic
    # "object": settings found once for each object, on its best recording | "each": for every recording
    same_look: str = "object"
    ai: bool = False  # the AI sets the controls (finish/ai.py); the Sun keeps its recipe
    watch: bool = False  # go on with what is new in the folder
    slow_down: bool = True  # while a recording is being made
    results: str = ""  # a folder; "": beside the recordings, in "stacked"
    keep: str = STACKS  # "stacks": stacks, finished pictures and project files | "pictures": finished pictures only
    page: bool = True  # a page about the night at the end
    off: list[str] = field(default_factory=list)  # rows not to make, by Row.id
    skip: list[str] = field(default_factory=list)  # recordings to leave out, by Item.name
    # what the user knows better than the files, by the recording's path: any of "mid" (UTC seconds of its middle), "object",
    # "north_deg", "mirrored", "scale" (arcsec per pixel)
    said: dict[Path, dict] = field(default_factory=dict)
    # the Animate tab, for the night's animations: the names and what they start with are the window's (gui/settings.py)
    anim_between: int = 3  # pictures between two recordings
    anim_each: int = 3  # how many recordings each picture is made of
    anim_fps: int = 24
    anim_end: str = "back"  # "back" (there and back) | "again" | "pause"
    anim_format: str = "webp"
    anim_size: int = 0  # 0: as large as the picture
    anim_text: list = field(default_factory=lambda: ["time"])
    anim_same: bool = True  # one sharpening for all pictures
    anim_even: bool = True  # brightness and colour the same in every picture
    anim_fill: bool = True  # recordings lost to clouds are filled in
    anim_hold: bool = True  # the planet held still
    anim_north: bool = False  # turned north up; off: the same way up as the finished pictures
    anim_piece: int = 60  # one long recording: seconds of each piece it is cut into ...
    anim_every: int = 60  # ... and from the start of one to the start of the next
    # what is finished and switched on is made again, this once: "sharpen" (from the stacks that are kept, nothing is stacked) |
    # "stack" (everything anew from the recordings). `run_plan` notes it beside the results and empties it
    again: str = ""

    def to_json(self) -> dict:
        return {**asdict(self), "said": {str(p): dict(d) for p, d in self.said.items()}}

    @classmethod
    def from_json(cls, d: dict) -> Options:
        d = dict(d)
        if d.get("results") in ("beside", "folder"):  # (as the window keeps it, in two settings)
            d["results"] = str(d.get("results_folder") or "") if d["results"] == "folder" else ""
        d["said"] = {Path(p): dict(v) for p, v in (d.get("said") or {}).items()}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None})

    def known(self, i: Item) -> dict[str, tuple]:
        """What is known about a recording besides its files, for `pipeline.stack_file`: name -> (value, source)."""
        out = {k: (v, "typed in") for k, v in (self.said.get(i.path) or {}).items() if v is not None}
        if i.object and "object" not in out:
            out["object"] = i.object, "file"  # (from the name of a folder)
        return out

    @property
    def kept(self) -> tuple[str, ...]:
        """In the words of `pipeline`: which files are kept of a finished piece of work."""
        return ("picture",) if self.keep == PICTURES else ("project", "stack", "picture")


@dataclass(eq=False)
class Piece:
    """One work: from recordings (and earlier pieces) to one picture, animation or mosaic."""

    what: str  # one of WHAT
    title: str  # "Jupiter 22:15"
    sources: list[Item]
    folder: Path  # where its files go
    stem: str  # their name, unless it is taken
    keep: tuple[str, ...]  # which files; (): only needed by another piece
    needs: list[Piece] = field(default_factory=list)  # whose stacks it is made from
    look: str = ""  # pieces with the same look get the same settings; "": each its own
    mosaic: Mosaic | None = None
    units: float = 0.0  # how much work, see `units_of`
    passes: int = 1  # in so many pieces its recording is stacked
    seconds: float = 0.0  # estimated
    bytes: float = 0.0  # estimated: what it leaves on the disk
    tile: bool = False  # one of a mosaic's: stacked as a surface, whatever is on it
    # an animation of one long recording: (seconds of each piece it is cut into, from the start of one to that of the next)
    cut: tuple[float, float] | None = None
    count: int = 0  # the pieces of a recording: how many there will be
    on: bool = True
    waits: str = ""  # why it is not made yet although it is on (watching: more recordings may belong to it)
    # filled in by run_plan
    state: str = "waiting"  # "waiting" | "running" | "done" | "before" (made in an earlier run) | "failed" | "left out"
    problem: str = ""  # why it failed or was left out
    # those that are kept: "picture", "stack", "project"; "animation"; "impact", "impact_2" ...; of the pieces of a recording
    # each by its time, "23:18:06"
    files: dict[str, Path] = field(default_factory=dict)
    project: Path | None = None  # the stack for the pieces made from it, kept or not
    there: dict[str, Path] = field(default_factory=dict)  # files of it from an earlier run that are still right
    lacks: tuple[str, ...] = ()  # the files that can be made from `project` without stacking anything again
    notes: list[str] = field(default_factory=list)
    derotated: bool = False  # a picture of one long recording, made of its pieces
    impacts: list[dict] = field(default_factory=list)  # possible impacts in this recording (core/impact.py)
    detail: float | None = None  # the finest detail that is real, arcsec (px when `detail_px`)
    detail_px: bool = False
    took: float = 0.0  # seconds
    without: list[str] = field(default_factory=list)  # names (`stem`) of the needed pieces that failed and are not in it
    finish: FinishSettings | None = None  # a picture: how it was finished
    # made earlier, and now again (state.take says so)
    why: str = ""  # why, as it stands after "made again, as ..."; "": it is new, or finished
    source: Path | None = None  # the stack of the earlier result: sharpening that again is enough
    old: dict[str, Path] = field(default_factory=dict)  # its files that the batch wrote and nobody has changed: replaced
    old_key: str = ""  # what the earlier result is noted as
    stays: str = ""  # wanted again, but it stays as it is: why

    @property
    def ended(self) -> bool:
        return self.state in ("done", "before", "failed", "left out")

    @property
    def work(self) -> str:
        """The name its speed is remembered by (speed.py): stacking many pieces is another work than turning finished stacks."""
        return "film" if self.cut else self.what

    @property
    def stacks(self) -> bool:
        """Recordings are stacked for it, which takes most of a night's time."""
        return self.work in ("picture", "film")

    @property
    def how(self) -> str:
        """What will be done with it: "" (nothing: finished, or off), "new", "sharpen" (again, from its stack), "stack"
        (again, from its recordings) or "make" (again, from the stacks of others)."""
        if self.ended or not self.on:
            return ""
        if not self.why:
            return "new"
        return "sharpen" if self.source is not None else "stack" if self.stacks else "make"

    @property
    def flashes(self) -> list[Path]:
        """The small animations of possible impacts."""
        return [f for k, f in self.files.items() if k.startswith("impact")]

    @property
    def pictures(self) -> list[tuple[str, Path]]:
        """What there is to look at of it, no animation: (when it was taken, for the pieces of a recording, else ""; file)."""
        if self.what == "pieces":
            return list(self.files.items())
        return [("", self.files["picture"])] if "picture" in self.files else []


@dataclass(eq=False)
class Row:
    """One line of the table: an object of one night, or a mosaic."""

    id: str
    object: str | None
    name: str  # "Jupiter"
    night: str  # "2026-12-26"
    items: list[Item]
    recorded: str = ""  # "36 recordings, every 4 min"
    becomes: str = ""  # "36 stacks → 8 derotated and an animation"
    pieces: list[Piece] = field(default_factory=list)
    on: bool = True
    mosaic: Mosaic | None = None

    @property
    def start(self) -> float | None:
        return min((i.start for i in self.items if i.start is not None), default=None)

    @property
    def end(self) -> float | None:
        return max((i.end or i.start for i in self.items if i.start is not None), default=None)

    def clock(self, t: float | None) -> str:
        """The time of day, with seconds when some recordings are less than a minute apart."""
        starts = sorted(i.start for i in self.items if i.start is not None)
        return utc_hm(t, any(b - a < 60 for a, b in zip(starts, starts[1:])))

    @property
    def when(self) -> str:
        """"17:57–18:20"."""
        a, b = utc_hm(self.start), utc_hm(self.end)
        return a if a == b else f"{a}–{b}"

    @property
    def size(self) -> int:
        return sum(i.size for i in self.items)

    @property
    def seconds(self) -> float:
        return sum(p.seconds for p in self.pieces if p.on and not p.ended) if self.on else 0.0

    @property
    def bytes(self) -> float:
        return sum(p.bytes for p in self.pieces if p.on and not p.ended) if self.on else 0.0

    @property
    def warning(self) -> str:
        """The first thing worth looking at, for the table: "Look at this: over-exposed"."""
        if any(p.state == "failed" for p in self.pieces):
            return "Look at this: failed"
        bad = [p for i in self.items for p in i.problems if p.kind in ("over-exposed", "cut off", "out of focus")]
        return f"Look at this: {bad[0].kind}" if bad else ""

    def progress(self) -> tuple[float, str]:
        """(0..1, "Stacking 14 of 36")."""
        todo = [p for p in self.pieces if p.on]
        if not self.on or not todo:
            return 0.0, "Off"
        ended = [p for p in todo if p.ended]
        if len(ended) == len(todo):
            failed = sum(p.state == "failed" for p in todo)
            return 1.0, f"{failed} of {len(todo)} failed" if failed else "Done"
        total = sum(p.seconds for p in todo) or 1.0
        at = sum(p.seconds for p in ended) / total
        now = next((p for p in todo if p.state == "running"), None)
        if now is None:
            return at, "Waiting"
        same = [p for p in todo if p.what == now.what]
        return at, f"{DOING[now.what]} {same.index(now) + 1} of {len(same)}"


AGAIN = {"sharpen": "sharpened again from the stack", "stack": "stacked again", "make": "made anew from the stacks"}
HAND = "Made in the window"  # a note of what the batch found made (state.IN_WINDOW)
DOING = {"picture": "Stacking", "pieces": "Pictures of the pieces", "colour": "Colour picture",
         "derotated": "Derotating", "animation": "Animation", "mosaic": "Mosaic"}


@dataclass
class Plan:
    night: Night
    options: Options
    rows: list[Row] = field(default_factory=list)
    left_out: list[tuple[Item, str]] = field(default_factory=list)  # recordings that cannot be used, and why
    notes: list[str] = field(default_factory=list)

    @property
    def pieces(self) -> list[Piece]:
        """What is switched on, in the order it is done."""
        return [p for r in self.rows if r.on for p in r.pieces if p.on]

    @property
    def seconds(self) -> float:
        return sum(r.seconds for r in self.rows)

    @property
    def bytes(self) -> float:
        return sum(r.bytes for r in self.rows)

    def space_problem(self) -> str:
        """Why the disk is too small for the results, "" when it is not."""
        need: dict[str, tuple[Path, float]] = {}
        for p in self.pieces:
            if not p.ended:
                there = _existing(p.folder)
                key = there.anchor or "/"
                need[key] = need.get(key, (there, 0.0))[0], need.get(key, (there, 0.0))[1] + p.bytes
        for there, much in need.values():
            free = free_bytes(there)
            if free is not None and much > free - SPARE:
                return (f"The results need about {size_text(much)}, but only {size_text(free)} are free "
                        f"on {there.anchor or there}. "
                        "Make room, choose another folder for the results, or keep the finished pictures only")
        return ""

    def row(self, id_: str) -> Row | None:
        return next((r for r in self.rows if r.id == id_), None)

    def row_of(self, p: Piece) -> Row | None:
        return next((r for r in self.rows if any(q is p for q in r.pieces)), None)

    def what_happens(self) -> list[str]:
        """Before it runs, in plain lines: what is new, what is made again and why, what is finished and stays."""
        todo, stay = [p for p in self.pieces if not p.ended], [p for p in self.pieces if p.ended]
        new = sum(p.how == "new" for p in todo)
        out = [f"{plural(new, 'piece of work is', 'pieces of work are')} new"] if 0 < new < len(todo) else []
        for why in dict.fromkeys(p.why for p in todo if p.why):
            some = [p for p in todo if p.why == why]
            ways = ", ".join(f"{n} {text}" for how, text in AGAIN.items() if (n := sum(p.how == how for p in some)))
            out.append(f"{plural(len(some), 'piece of work is', 'pieces of work are')} made again, as {why}: {ways}")
        if stay and todo:
            out.append(f"{plural(len(stay), 'finished piece of work stays', 'finished pieces of work stay')} as "
                       f"{'it is' if len(stay) == 1 else 'they are'}")
        for why in dict.fromkeys(p.stays for p in stay if p.stays):
            n = sum(p.stays == why for p in stay)
            out.append(f"{plural(n, 'finished piece of work is', 'finished pieces of work are')} not made again: {why}")
        hand = sum(HAND in p.notes for p in stay)
        if hand and todo:
            out.append(f"{plural(hand, 'of the finished ones was', 'of the finished ones were')} made in the window: the batch "
                       f"never replaces {'it' if hand == 1 else 'them'}")
        return out

    def as_text(self) -> str:
        n = self.night
        out = [f"{n.folder}: {plural(len(n.recordings), 'recording')}, {size_text(n.size)}"]
        table = [("", "Object", "Time (UTC)", "Recorded", "Size", "Becomes", "Takes about")]
        for r in self.rows:
            when = f"{r.night} {r.when}" if r.start is not None else ""
            ended = [p for p in r.pieces if p.on and p.state == "before"]
            todo = [p for p in r.pieces if p.on and not p.ended]
            takes = time_text(r.seconds) if todo else "made already" if ended else "nothing to do"
            takes = takes if r.on else "off"
            table.append(("", r.name, when, r.recorded, size_text(r.size), r.becomes, takes))
        widths = [max(len(line[k]) for line in table) for k in range(7)]
        out += ["  ".join(c.rjust(w) if k == 4 else c.ljust(w) for k, (c, w) in enumerate(zip(line, widths))).rstrip()
                for line in table]
        for i, why in self.left_out:
            out.append(f"  ! {i.name}: {why}")
        out += [f"  ! {t}" for t in [*self._problems(), *n.notes, *self.notes]]
        out += self.what_happens()
        if self.pieces and all(p.ended for p in self.pieces):
            out.append("Everything is made already")
        elif self.pieces:
            out.append(f"About {time_text(self.seconds)} and {size_text(self.bytes)} of disk space for the results")
        if problem := self.space_problem():
            out.append(f"  ! {problem}")
        return "\n".join(out)


    def _problems(self) -> list[str]:
        """What is wrong with the recordings that are used; the same thing with many of them in one line."""
        kinds: dict[str, list[tuple[Item, str]]] = {}
        for i in {id(i): i for r in self.rows for i in r.items}.values():
            for p in i.problems:
                kinds.setdefault(p.kind, []).append((i, str(p)))
        out = []
        for kind, some in kinds.items():
            if len(some) > MANY:
                out.append(f"{len(some)} recordings: {kind}. The first: {some[0][0].name}: {some[0][1]}")
            else:
                out += [f"{i.name}: {text}" for i, text in some]
        return out


# --- the plan -----------------------------------------------------------------------------------------------------------------


def make_plan(night: Night, options: Options | None = None, store=None, speeds: Speeds | None = None) -> Plan:
    """store: the user's recipes (finish.recipe.Store); None: those that come with the program. Nothing is written."""
    from .scan import as_said
    options, speeds = options or Options(), speeds or Speeds()
    night = as_said(night, options.said) if options.said else night
    plan = Plan(night, options)
    for i in night.recordings:
        if not i.usable and i.name not in options.skip:
            plan.left_out.append((i, str(next((p for p in i.problems if p.kind == "broken"), "there are no frames in it"))))
    # (of which only one tile was recorded: a recording like any other)
    mosaics = [m for m in night.mosaics if options.make_mosaic and sum(t.best is not None for t in m.tiles) > 1]
    tiles = {id(i) for m in mosaics for i in m.items}
    seen: dict[str, int] = {}
    for span in night.nights:
        rows = _rows_of(span, night, options, tiles, store, seen)
        rows += [_mosaic_row(m, span, night, options, seen) for m in mosaics if m.items[0] in span.items]
        plan.rows += sorted(rows, key=lambda r: r.start or 0.0)
    for r in plan.rows:
        r.on = r.id not in options.off
        for p in r.pieces:
            p.units, p.passes = units_of(p, store), passes_of(p, store)
            p.seconds = speeds.seconds(speeds.name(p.work, p.units, p.passes), p.units)
            p.bytes = bytes_of(p, store)
    from .state import mark_finished
    mark_finished(plan, store, speeds)
    if night.now:
        names = [p.name for p in night.now]
        plan.notes.append(f"{plural(len(names), 'recording is', 'recordings are')} still being written or copied, and left "
                          f"out: {', '.join(names[:MANY])}{' ...' if len(names) > MANY else ''}")
    if any(not speeds.knows(speeds.name(p.work, p.units, p.passes)) for p in plan.pieces if p.stacks):
        plan.notes.append("The time is a guess: this computer's speed is measured on the first recording")
    return plan


def _own_id(name: str, seen: dict[str, int]) -> str:
    """Two nights can begin on one date: the second gets a number, and with it a look of its own."""
    seen[name] = n = seen.get(name, 0) + 1
    return f"{name} ({n})" if n > 1 else name


def _rows_of(span: Span, night: Night, options: Options, tiles: set[int], store, seen: dict[str, int]) -> list[Row]:
    skip = set(options.skip)
    by_object: dict[str, list[Item]] = {}
    for i in span.items:
        if i.light and i.usable and id(i) not in tiles and i.name not in skip:
            by_object.setdefault(i.object or i.target, []).append(i)
    rows = []
    for who, items in by_object.items():
        name = body_name(items[0].object) or items[0].target or "Not known"
        row = Row(_own_id(f"{who or 'unknown'} {span.label}", seen), items[0].object, name, span.label, items)
        _fill(row, night, options, store)
        rows.append(row)
    return rows


def _fill(row: Row, night: Night, options: Options, store) -> None:
    here = {id(i) for i in row.items}
    looks: dict[tuple, list[Item]] = {}
    for i in row.items:
        looks.setdefault(i.optics, []).append(i)
    singles: dict[int, Piece] = {}
    for optics, same in looks.items():
        look = _look(row, optics, "picture", options)
        best = judge.rank(same)[0]
        for i in [best, *(i for i in same if i is not best)]:
            singles[id(i)] = Piece("picture", _title(row, i), [i], _folder(i, row, options), _name_of(i),
                                   options.kept if options.make_pictures else (), look=look)
    sets = [s for s in night.filter_sets if s.colour and all(id(i) in here for i in s.items)]
    sets = sets if options.make_colour and _turns(row.object) else []  # (they are turned to one moment, which needs a planet)
    colours = [_colour(row, s, singles, options) for s in sets]
    in_sets = {id(i) for s in sets for i in s.items}
    # what can be turned and put together: the colour pictures, and the recordings that are in none
    series = [(("colour",), colours)] if colours else []
    series += [(optics, [singles[id(i)] for i in same if id(i) not in in_sets]) for optics, same in looks.items()]
    turned: list[Piece] = []
    films: list[Piece] = []
    for optics, members in series:
        a, b = _together(row, sorted(members, key=_begins), options, _look(row, optics, "derotated", options))
        turned += a
        films += b
    if options.make_long_animation:
        # (a few long ones together make a film of a few pictures: each has its own as well)
        long = _long_films(row, night, options, singles,
                           in_sets | {id(i) for p in films if len(p.needs) >= SERIES for i in p.sources})
        # (the files of one long recording: that is the same film, only coarser)
        whole = [{id(i) for i in p.sources} for p in long]
        films = [p for p in films if {id(i) for i in p.sources} not in whole] + long
    pieces = [_pieces(row, singles[id(i)], n) for i in row.items if (n := cut_into(i, store)) > 1] if options.make_pieces else []
    wanted = [p for p in singles.values() if p.keep or any(p in q.needs for q in pieces + colours + turned + films)]
    row.pieces = wanted + pieces + colours + turned + films
    row.recorded = recorded_text(row, night)
    row.becomes = becomes_text(row)


def _look(row: Row, optics: tuple, what: str, options: Options) -> str:
    """A name for the settings that these pictures share, the same in every run."""
    if options.same_look != "object":
        return ""
    return f"{row.id}|{what}|{hashlib.sha256(repr(optics).encode()).hexdigest()[:8]}{'|ai' if options.ai else ''}"


def _name_of(i: Item) -> str:
    return stem_of(i.path).lstrip(".")


def _begins(p: Piece) -> float:
    return min((i.start for i in p.sources if i.start is not None), default=0.0)


def _title(row: Row, i: Item) -> str:
    if i.start is None:
        return i.path.stem
    return f"{row.name} {row.clock(i.mid or i.start)}{' ' + i.filter if i.filter and i.mono else ''}"


def _folder(i: Item, row: Row, options: Options) -> Path:
    return _place(i.path, options.results, row.name, row.night)


def _place(recording: Path, results: str | Path | None, name: str, night: str) -> Path:
    from ..pipeline import results_folder
    if not results:
        return results_folder(recording)
    from planetary_imager.capture.naming import safe
    return Path(results) / safe(name) / safe(night)


def results_for(recording: str | Path, results: str | Path | None = None, night: Night | None = None) -> Path:
    """Where everything made from a recording goes, whoever makes it (this one, derotated, mosaic, animation, whole night):
    beside it in `stacked`; or, with a folder of the user's own for the results, in `folder/Object/date of the night`, as the
    imager lays out its recordings. night: the scan the recording is in; without it, or for a file that is not in it, the
    user's folder itself."""
    recording = Path(recording)
    i = night.find(recording) if night is not None and results else None
    if i is None:
        from ..pipeline import results_folder
        return Path(results) if results else results_folder(recording)
    span = next((s for s in night.nights if any(j is i for j in s.items)), None)
    label = span.label if span is not None else NO_TIME if i.start is None else utc_date(i.start)
    return _place(recording, results, body_name(i.object) or i.target or "Not known", label)


def _stem(pieces_items: list[Item], row: Row, tag: str) -> str:
    """As WinJUPOS names pictures: by the middle of their time."""
    from planetary_imager.capture.naming import safe, winjupos_stem
    starts = [i.start for i in pieces_items if i.start is not None]
    if not starts:
        return f"{safe(row.name)}-{tag}"
    ends = [i.end or i.start for i in pieces_items if i.start is not None]
    return winjupos_stem(row.name, (min(starts) + max(ends)) / 2, tag)


def _pieces(row: Row, whole: Piece, count: int) -> Piece:
    """The pictures of the pieces that a long recording is stacked in. They are in the file of its stack already."""
    return Piece("pieces", f"{whole.title}, its {count} pieces", whole.sources, whole.folder, f"{whole.stem}{PIECES}", ("picture",),
                 [whole], count=count)


def cut_into(i: Item, store=None) -> int:
    """In how many pieces a recording is stacked, because the planet turns too far while it lasts (long.py). 1: in one go."""
    from ..long import FEWEST, pieces_for
    if recipe_of(i, store).stack.derotate != "auto":
        return 1
    return max(1, min(pieces_for(i.meta, i.object, i.seconds, i.mid), i.frames // FEWEST))


def _colour(row: Row, s: FilterSet, singles: dict[int, Piece], options: Options) -> Piece:
    items = s.items
    names = "".join(f for f in ("L", "R", "G", "B", "IR") if f in s.by_filter)
    return Piece("colour", f"{row.name} {row.clock(items[len(items) // 2].start)} {names}", items,
                 _folder(items[0], row, options),
                 _stem(items, row, names), options.kept, [singles[id(i)] for i in items],
                 look=_look(row, ("colour",), "colour", options))


def _together(row: Row, members: list[Piece], options: Options, look: str) -> tuple[list[Piece], list[Piece]]:
    """(derotated pictures, animations) from pictures that can be compared, in order of time."""
    # (turning needs the real time: the date of a file is that of its copy, and then the planet is turned by a wrong amount)
    members = [m for m in members if all(_timed(i, options) for i in m.sources)]
    if len(members) < 2:
        return [], []
    planet = _turns(row.object)
    of = {id(m.sources[0]): m for m in members}
    longest = TOGETHER_S.get(row.object or "", TOGETHER_ELSE_S)
    turned, films = [], []

    def derotated(some: list[Piece], tag: str = "derotated") -> Piece:
        items = [i for m in some for i in m.sources]
        when = row.clock((_begins(some[0]) + _ends(some[-1])) / 2)
        return Piece("derotated", f"{row.name} {when}, {len(some)} together", items, some[0].folder, _stem(items, row, tag),
                     options.kept,
                     list(some), look=look)

    for run in runs([m.sources[0] for m in members]):
        some = [of[id(i)] for i in run]
        if planet and options.make_derotated:
            groups = [_worth_adding(g) for g in _close(some, longest)]
            turned += _best_first([derotated(g) for g in groups if len(g) > 1])
        for some in _films_of(some, row.object) if options.make_animation else ():
            # (from the single stacks: the animation turns and adds up the neighbours of each moment itself, and leaves out the
            # bad ones)
            items = [i for m in some for i in m.sources]
            films.append(Piece("animation", f"{row.name}, animation of {len(some)}", items, some[0].folder,
                               _stem(items, row, "animation"),
                               ("animation",), list(some)))
    return turned, films


def film_gap_s(body: str | None, time: float | None) -> float | None:
    """How long after one recording the next may begin, for the planet to be turned from one to the other in a film. None: it
    does not turn, or nothing is seen of it."""
    from planetary_imager.bodies.ephemeris import view

    from ..animate.shots import FARTHEST, TURNS
    if body not in TURNS:
        return None
    when = datetime.fromtimestamp(time, timezone.utc) if time else None
    return FARTHEST / abs(view(body, when).rotation_deg_day) * 86400 // 60 * 60  # (whole minutes, to be told)


def _films_of(some: list[Piece], body: str | None) -> list[list[Piece]]:
    """Which of these pictures, one after the other in time, become an animation together."""
    if len(some) >= SERIES:
        return [some]
    gap = film_gap_s(body, _begins(some[0]))
    if gap is None:
        return []
    of = {id(m.sources[0]): m for m in some}
    out = [[of[id(i)] for i in run] for run in runs([m.sources[0] for m in some], gap)]
    # (of so few the animation cannot tell by itself which are poor, animate/choose.py: but two it needs)
    out = [good if len(run) < 4 and len(good := _worth_adding(run)) >= ANIMATE else run for run in out]
    return [run for run in out if len(run) >= ANIMATE]


def _long_films(row: Row, night: Night, options: Options, singles: dict[int, Piece], used: set[int]) -> list[Piece]:
    """An animation of each recording that is long enough for one alone. used: those that are in an animation or a colour
    picture already."""
    out = []
    for some in whole_recordings(row, night):
        if not no_film(some, options) and not all(id(i) in used for i in some):
            its = singles[id(some[0])]  # (the animation looks like the picture)
            out.append(Piece("animation", f"{_title(row, some[0])}, animation of {_steps(_lasts(some))}", some, its.folder,
                             _stem(some, row, "animation"), ("animation",), look=its.look,
                             cut=(float(options.anim_piece), float(options.anim_every))))
    return out


def whole_recordings(row: Row, night: Night) -> list[list[Item]]:
    """The row's recordings, each with all its files: the imager cuts a long one into several."""
    here = {id(i) for i in row.items}
    cut = [c.items for c in night.captures if all(id(i) in here for i in c.items)]
    parts = {id(i) for some in cut for i in some}
    return sorted([*cut, *([i] for i in row.items if id(i) not in parts)], key=lambda some: some[0].start or 0.0)


def _lasts(some: list[Item]) -> float:
    return sum(i.seconds or 0.0 for i in some)


def no_film(some: list[Item], options: Options) -> str:
    """Why no animation can be made of this one recording (in its files), "" when it can."""
    from ..animate.pieces import FEWEST
    seconds, piece = _lasts(some), _steps(options.anim_piece)
    if seconds < 0.98 * LONG_S:  # (a recording set to 10 minutes ends a little before or after them)
        return f"the longest here lasts {_steps(seconds)}"
    if not all(_timed(i, options) for i in some):
        return "it is not known when the longest here was recorded"
    if _pieces_in(some, (options.anim_piece, options.anim_every)) < 2:
        return f"the longest here, {_steps(seconds)}, cannot be cut into pieces of {piece}"
    if sum(i.frames for i in some) * options.anim_piece / seconds < FEWEST:
        return f"the longest here has too few frames for pieces of {piece}"
    return ""


def _pieces_in(some: list[Item], cut: tuple[float, float]) -> int:
    from ..animate.pieces import count_of
    return count_of(_lasts(some), *cut)


def _timed(i: Item, options: Options) -> bool:
    """When it was recorded is known: from the files, or because the user said so."""
    said = (options.said.get(i.path) or {}).get("mid") is not None
    return i.start is not None and (said or i.meta.get_value("time_from") != "file's date")


def _ends(p: Piece) -> float:
    return max((i.end or i.start for i in p.sources if i.start is not None), default=0.0)


def _turns(body: str | None) -> bool:
    from planetary_imager.bodies.catalog import BODIES
    return body in BODIES and BODIES[body].kind == "planet"


def _close(some: list[Piece], longest: float) -> list[list[Piece]]:
    """Groups that take no longer than `longest` from the first frame to the last; of nearly equal size."""
    total = _ends(some[-1]) - _begins(some[0])
    parts = max(1, -int(-total // longest))
    share = total / parts
    out: list[list[Piece]] = [[] for _ in range(parts)]
    for m in some:
        middle = (_begins(m) + _ends(m)) / 2 - _begins(some[0])
        out[min(parts - 1, int(middle // share)) if share > 0 else 0].append(m)
    return [g for g in out if g]


def _worth_adding(group: list[Piece]) -> list[Piece]:
    """Without those that would only harm the sum: clouds or another serious problem, or much worse seeing than the others."""
    good = {id(i) for i in judge.worth_adding([i for m in group for i in m.sources])}
    return [m for m in group if all(id(i) in good for i in m.sources)]


def _best_first(pieces: list[Piece]) -> list[Piece]:
    """The piece made from the best recordings first: the look of the others is found on it."""
    if len(pieces) < 2:
        return pieces
    every = [i for p in pieces for i in p.sources]
    best = max(pieces, key=lambda p: sum(judge.score(i, every) for i in p.sources) / len(p.sources))
    return [best, *(p for p in pieces if p is not best)]


def _mosaic_row(m: Mosaic, span: Span, night: Night, options: Options, seen: dict[str, int]) -> Row:
    first = m.items[0]
    row = Row(_own_id(f"{first.object or 'unknown'} mosaic {span.label} {utc_hm(first.start)}", seen), first.object,
              body_name(first.object) or first.target or "Not known", span.label, m.items, mosaic=m)
    skip = set(options.skip)
    keep = tuple(k for k in options.kept if k != "picture")  # (a tile alone is nothing to look at)
    tiles = [Piece("picture", f"Tile {t.index + 1} of {len(m.tiles)}", [t.best], _folder(t.best, row, options),
                   _name_of(t.best), keep, tile=True)
             for t in m.tiles if t.best is not None and t.best.name not in skip]
    items = [i for p in tiles for i in p.sources]
    row.pieces = list(tiles)
    if len(tiles) > 1:
        row.pieces.append(Piece("mosaic", f"{row.name}, mosaic of {plural(len(tiles), 'tile')}", items, tiles[0].folder,
                                _stem(items, row, "mosaic"), options.kept, list(tiles), mosaic=m))
    row.recorded = recorded_text(row, night)
    row.becomes = becomes_text(row)
    return row


# --- words --------------------------------------------------------------------------------------------------------------------


def recorded_text(row: Row, night: Night) -> str:
    mine = {id(i) for i in row.items}
    n = plural(len(row.items), "recording")
    if row.mosaic is not None:
        text = f"mosaic, {plural(sum(bool(t.items) for t in row.mosaic.tiles), 'tile')}"
        again = sum(len(t.items) > 1 for t in row.mosaic.tiles)
        text += f", {again} taken twice" if again else ""
        kinds = {c.kind for c in night.calibration if any(c.path.parent == i.path.parent for i in row.items)}
        return text + "".join(f" + {k}" for k in ("flat", "dark") if k in kinds)
    sets = [s for s in night.filter_sets if all(id(i) in mine for i in s.items)]
    if sets:
        names = ", ".join(f for f in ("L", "R", "G", "B", "IR", "CH4", "UV") if any(f in s.by_filter for s in sets))
        times = {1: "", 2: " twice"}.get(len(sets), f" {len(sets)} times")
        return f"{n} ({names}{times})"
    cut = [c for c in night.captures if all(id(i) in mine for i in c.items)]
    if cut and sum(len(c.items) for c in cut) == len(row.items):
        return f"{plural(len(cut), 'recording')} cut into {len(row.items)} files"
    seqs = [s for s in night.sequences if s.interval_s and sum(id(i) in mine for i in s.items) >= 0.8 * len(row.items)]
    if seqs and len(row.items) > 2:
        return f"{n}, every {_steps(seqs[0].interval_s)}"
    lengths = [i.seconds for i in row.items if i.seconds]
    filters = sorted({i.filter for i in row.items if i.filter and i.mono})
    text = n + (f", {', '.join(filters)}" if filters else "")
    return f"{text}, {_steps(median(lengths))}{' each' if len(row.items) > 1 else ''}" if lengths else text


def _steps(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    return f"{s / 60:.0f} min" if abs(s / 60 - round(s / 60)) < 0.1 else f"{s / 60:.1f} min"


def becomes_text(row: Row) -> str:
    n = {w: sum(p.what == w for p in row.pieces if p.on) for w in WHAT}
    cut = [p for p in row.pieces if p.on and p.what == "pieces"]
    parts = [f"{sum(p.count for p in cut)} pieces"] if cut else []
    if cut and len(cut) == n["picture"] and not n["derotated"]:  # (each of them is its pieces, turned and added up)
        n["picture"], n["derotated"] = 0, sum(bool(p.needs[0].keep) for p in cut)
    parts += [plural(n["picture"], "stack")] if n["picture"] else []
    parts += [plural(n["colour"], "colour picture")] if n["colour"] else []
    last = [f"{n['derotated']} derotated"] if n["derotated"] else []
    last += ["an animation" if n["animation"] == 1 else f"{n['animation']} animations"] if n["animation"] else []
    parts += [" and ".join(last)] if last else []
    parts += ["one mosaic"] if n["mosaic"] else []
    return " → ".join(parts)


def size_text(b: float) -> str:
    for unit, k in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if b >= k:
            return f"{b / k:.0f} {unit}" if b >= 20 * k else f"{b / k:.1f} {unit}"
    return f"{b / 1e3:.0f} kB"


def time_text(s: float) -> str:
    if s < 59.5:
        return f"{max(1, round(s))} s"
    m = round(s / 60)
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


# --- estimates ----------------------------------------------------------------------------------------------------------------


def recipe_of(i: Item, store=None):
    """The recipe a recording is stacked and finished with; as `pipeline.recipe_for`, but with what the night knows about it
    (the object from a folder's name)."""
    from ..finish.recipe import built_in
    from ..pipeline import object_key
    m, key = i.meta.get_value, object_key(i.meta, i.path.stem) if i.object == "sun" else i.object
    return store.best(key, m("telescope"), m("camera")) if store is not None else built_in(key)


def stacking_of(p: Piece, store=None):
    """The StackSettings a piece is stacked with."""
    s = recipe_of(p.sources[0], store).stack
    return replace(s, surface=True) if p.tile else s


def _out_px(i: Item, store) -> float:
    """Millions of numbers in the picture made from it: pixels × colours."""
    h, w = i.shape or (1000, 1000)
    return h * w * recipe_of(i, store).stack.enlarge ** 2 * (1 if i.mono else 3) / 1e6


def units_of(p: Piece, store=None) -> float:
    """How much work it is: the millions of pixels read, or of numbers in the pictures that go into it."""
    if p.what == "picture" or p.cut:
        h, w = p.sources[0].shape or (1000, 1000)
        read = sum(i.frames for i in p.sources) * h * w * (3 if p.sources[0].sensor == "RGB" else 1) / 1e6
        # (pieces that overlap are read more than once)
        return read * max(1.0, _pieces_in(p.sources, p.cut) * p.cut[0] / _lasts(p.sources)) if p.cut else read
    if p.what == "pieces":
        return p.count * _out_px(p.sources[0], store)
    return sum(_out_px(q.sources[0], store) * (3 if q.what == "colour" else 1) for q in p.needs)


def passes_of(p: Piece, store=None) -> int:
    if p.cut:
        return _pieces_in(p.sources, p.cut)
    return max(cut_into(i, store) for i in p.sources) if p.what == "picture" else 1


def bytes_of(p: Piece, store=None) -> float:
    """What it leaves on the disk. The project file holds the stack and its halves (4 bytes a number) and one weight a pixel."""
    out = _out_px(p.sources[0], store) * (3 if p.what == "colour" else 1) * 1e6
    if p.what == "mosaic":
        out *= 0.75 * len(p.needs)  # (they overlap)
    if p.what == "animation":
        return 0.5 * out * (_pieces_in(p.sources, p.cut) if p.cut else len(p.needs))
    if p.what == "pieces":
        return 2 * out * p.count
    project = out * 12 + out / (1 if p.sources[0].mono and p.what != "colour" else 3) * 4
    project *= 1.0 + SINGLE * _added_up(p, store)
    keep = p.keep or ("project",)  # (a stack needed on the way takes the room for a while)
    return sum({"project": project, "stack": 2 * out, "picture": 2 * out}.get(k, 0.0) for k in keep)


def _added_up(p: Piece, store) -> int:
    """How many single stacks are kept in the project file to be looked at one by one (io/singles.py)."""
    if p.what == "derotated":
        return len(p.needs)
    n = passes_of(p, store)
    return n if p.what == "picture" and n > 1 else 0


def bytes_on_the_way(p: Piece, store=None) -> float:
    """What the stacks of its pieces take for a while, in the computer's folder for temporary files."""
    out = _out_px(p.sources[0], store) * 1e6
    return _pieces_in(p.sources, p.cut) * (out * 12 + out / (1 if p.sources[0].mono else 3) * 4) if p.cut else 0.0


def _existing(folder: Path) -> Path:
    for p in (folder, *folder.parents):
        if p.exists():
            return p
    return folder


def free_bytes(folder: Path) -> float | None:
    try:
        return float(shutil.disk_usage(_existing(folder)).free)
    except OSError:
        return None

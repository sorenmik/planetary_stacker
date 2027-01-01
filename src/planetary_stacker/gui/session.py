"""What the window works on: the night, the recording in the picture, what is known about each, the settings, and undo. No
widgets here: the window and the tabs change it through its methods and listen to its signals."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal

from ..jobs import Job, Stopped
from ..model import FinishSettings, Meta, Picture, Stack, StackSettings
from . import backend
from .picture import Tile
from .settings import Settings
from .work import PlainError, Task, Work, plain

log = logging.getLogger(__name__)

MERGE_S = 1.2  # changes of the same control within so long are one step for Undo
KEPT_BYTES = 1_500_000_000  # stacks kept in memory; the oldest go first (they are on the disk)
LOOKS = 2  # so many can be sharpened at once: the one in the picture, and the one before it
BOTH = frozenset({"stack", "finish"})


@dataclass
class Piece:
    """One thing that can be in the picture: a recording and all that is made from it, or a picture made from several."""

    key: str
    path: Path | None = None
    info: object | None = None  # night.items.Item
    title: str = ""
    kind: str = "recording"  # "recording" | "derotated" | "mosaic" | "stack"
    object: str | None = None  # bodies.catalog key
    sources: list[Path] = field(default_factory=list)
    stack_settings: StackSettings = field(default_factory=StackSettings)
    finish_settings: FinishSettings = field(default_factory=FinishSettings)
    recipe_name: str = ""
    given: FinishSettings | None = None  # what the recipe for this object says: not typed by the user, not found by the program
    analysis: object | None = None
    measured: backend.Measured | None = None
    measured_for: StackSettings | None = None
    times: np.ndarray | None = None  # UTC seconds of each frame
    stack: Stack | None = None
    made_with: StackSettings | None = None  # what the stack was made with
    look: backend.Look | None = None
    picture: Picture | None = None
    behind: bool = False  # the settings were changed after the picture was made, and the new one is not there yet
    peek: np.ndarray | None = None  # one frame, for the screen
    first: np.ndarray | None = None  # a quick stack, for the screen, until the real one is there
    # what the user said: "mid" (UTC seconds), "object", "north_deg", "mirrored", "scale"
    typed: dict = field(default_factory=dict)
    before: np.ndarray | None = None  # for the screen
    after: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    project: Path | None = None  # its file, when it was made earlier
    unsaved: bool = False
    saved_finish: FinishSettings | None = None  # the sharpening and colours that are in its file: back at them, nothing is unsaved
    unread: frozenset = BOTH  # which settings are only the recipe's: its file, when there is one, may say others. Not opened yet
    error: str = ""
    last_used: float = 0.0
    stem: str = ""  # the name of its files; "": that of the recording
    night_look: bool = False  # `given` is the look that the whole night found for this object, not a recipe
    tiles: list = field(default_factory=list)  # of a mosaic: picture.Tile
    moon_note: str = ""  # why its place on the Moon is not known
    moon_tried: bool = False
    advice: object | None = None  # finish.ai.Advice: where the AI has set the controls

    @property
    def file_name(self) -> str:
        """What its files are called, without the ending."""
        return self.stem or (self.title if self.path is not None else self.title.replace(":", "").replace(" ", "-"))

    @property
    def meta(self) -> Meta:
        if self.stack is not None and self.stack.meta:
            return self.stack.meta
        return getattr(self.info, "meta", None) or Meta()

    @property
    def time(self) -> float | None:
        if self.stack is not None and self.stack.time:
            return self.stack.time
        return getattr(self.info, "mid", None)

    @property
    def finished_files(self) -> list[Path]:
        some = [self.project] if self.info is None and self.project is not None else getattr(self.info, "finished", [])
        return [Path(p) for p in some if Path(p).suffix == backend.PROJECT]  # (one made from several has its own file)

    def old(self) -> bool:
        """The stack was made with other settings than those of now."""
        return self.stack is not None and self.made_with is not None and self.made_with != self.stack_settings

    def bytes(self) -> int:
        """Without the look: of those there are only a few (LOOKS)."""
        s, pic = self.stack, self.picture.image if self.picture is not None else None
        size = sum(a.nbytes for a in (pic, self.before, self.after) if a is not None)
        return size if s is None else size + sum(getattr(s, a).nbytes for a in s.ARRAYS) + (s.singles.bytes() if s.singles else 0)


@dataclass
class _Step:
    """One step of Undo: the settings of one piece before and after."""

    key: str
    before: tuple[StackSettings, FinishSettings, str, frozenset]  # Session._state
    after: tuple[StackSettings, FinishSettings, str, frozenset]
    what: str  # for the message: "Sharpness"
    at: float
    others: dict = field(default_factory=dict)  # key -> (before, after): what else was changed in the same step


class Session(QObject):
    night_changed = Signal()  # another night, other objects or another list of recordings
    current_changed = Signal()  # something else is in the picture
    chosen_changed = Signal()
    measured_changed = Signal()  # of the current one
    stack_changed = Signal()
    picture_changed = Signal()
    settings_changed = Signal()  # of the current one, by a control or by Undo
    states_changed = Signal()  # the colours on the timeline
    undo_changed = Signal()
    told = Signal(str)  # one line for the message list
    plan_changed = Signal()
    film_changed = Signal()
    made_changed = Signal()
    # the folder was watched, and that is over: there may be recordings that the timeline has not seen  # what was made from
    # several recordings: another list
    watched = Signal()
    impact = Signal(object, object)  # possible impacts were found: (the recording's piece, a list of them)
    _soon = Signal(object)  # a function to call on the window's thread

    def __init__(self, settings: Settings, work: Work, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings, self.work = settings, work
        self.night = None  # night.items.Night
        self.opened: list[str] = []  # the paths it was read from
        self.span = 0  # which of its nights
        self.object = ""  # "": all of them
        self.pieces: dict[str, Piece] = {}
        self.order: list[str] = []  # the recordings on the timeline
        self.extras: list[str] = []  # derotated pictures and mosaics made here
        self.current_key = ""
        self.chosen: list[str] = []
        self.working: set[str] = set()  # keys that are being stacked now
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._recipes = None
        self.plan = None  # night.plan.Plan of what is to be done
        self.running = False  # the whole night is being made
        self.nothing_left = False  # the last run of the batch found everything made, and made nothing
        self.tries: dict[str, int] = {}  # tiles recorded more than once: the first try's path -> which one the user wants
        self._saved: dict[str, tuple] = {}  # what was written of a piece the last time: (what was asked for, the files)
        self.beside: dict[str, bool] = {}  # "project" and "stack" as ticked on the Save tab. Else: the stack as the batch keeps it
        self.made_files: list[dict] = []  # backend.made_from_several: what lies in the folders of results
        self.film: backend.Film | None = None
        self._opening: Path | None = None  # the saved film that is being opened
        self._unreadable: set[Path] = set()
        self.cut: backend.CutUp | None = None  # the pieces of the recording a film was made of
        self._soon.connect(self._call, Qt.ConnectionType.QueuedConnection)

    def _call(self, fn: Callable[[], None]) -> None:
        fn()

    # -- the night ------------------------------------------------------------------------
    @property
    def current(self) -> Piece | None:
        return self.pieces.get(self.current_key)

    def recipes(self):
        """The user's recipes (finish.recipe's store), None while there are none."""
        if self._recipes is None:
            self._recipes = backend.recipes()
        return self._recipes

    def set_night(self, night, opened: Sequence[str]) -> None:
        """A night was read. The same one again (⟳): what was made here stays."""
        same = list(opened) == self.opened
        before = self.night.nights[self.span] if same and self.night is not None and self.night.nights else None
        self.night, self.opened = night, list(opened)
        if not same:
            self.pieces, self.extras, self.chosen, self.current_key, self.tries = {}, [], [], "", {}
            self.close_film()
            self.plan = self._opening = None
            self._unreadable.clear()
            self._undo.clear()
            self._redo.clear()
            timed = [k for k, n in enumerate(night.nights) if getattr(n, "start", None) is not None]
            self.span, self.object = timed[-1] if timed else max(0, len(night.nights) - 1), ""  # ("Without a time" is last)
            self._saved = {}
        for i in night.recordings:
            key = str(i.path)
            if key in self.pieces:
                self.pieces[key].info = i
                _say(self.pieces[key])
            else:
                self.pieces[key] = self._piece_of(i)
        if before is not None:  # (what is new in the folder can put a night before this one)
            self.span = next((k for k, n in enumerate(night.nights) if (n.label, n.sun) == (before.label, before.sun)
                              and n.start == before.start), self.span)
        self.span = min(self.span, max(0, len(night.nights) - 1))
        if self.object and self.object not in self.objects():
            self.object = ""
        self._fill_order()
        self.night_changed.emit()
        self.undo_changed.emit()
        self.look_for_made()

    # -- what was made from several recordings ----------------------------------------------------------------
    def look_for_made(self) -> None:
        """Look into the folders of results for derotated pictures, mosaics and films: they get their place on the
        timeline, also when they were made on another day."""
        folders = list(dict.fromkeys(backend.results_folder(p.path, self.settings, self.night)
                                     for p in self.pieces.values() if p.path is not None and p.info is not None))
        if not folders:
            if self.made_files:
                self.made_files = []
                self.made_changed.emit()
            return

        def done(found: list[dict]) -> None:
            self.made_files = found
            self.made_changed.emit()

        self.work.preview("made", lambda _job: backend.made_from_several(folders), done,
                          lambda text: log.info("looking for what was made: %s", text))

    def made_things(self) -> list[MadeThing]:
        """Every picture and film made from several of the recordings on the timeline: those made here, and the files."""
        by_name = {Path(k).stem: self.pieces[k] for k in self.order}  # (a mosaic names its tiles' stacks, not recordings)
        shown = set(self.order)
        out: dict[tuple, MadeThing] = {}
        for key in self.extras:
            p = self.pieces.get(key)
            if p is None or p.kind not in backend.SEVERAL:
                continue
            some = [self.pieces[str(s)] for s in p.sources if str(s) in shown]
            some = some or [by_name[Path(s).stem] for s in p.sources if Path(s).stem in by_name]
            if thing := _thing(key, p.kind, some, p.object, p.project, len(p.sources)):
                out[_same(p.kind, some)] = thing
        here = {str(p.project) for p in self.pieces.values() if p.project is not None}
        for d in sorted(self.made_files, key=lambda d: d["made"]):  # (of the same thing made twice: the newer one)
            file = Path(d["file"])
            if d["kind"] == "film":
                # (named by the recordings, or by their times; the pieces of a long one are "name +60 s")
                names = dict.fromkeys(re.sub(r" \+\d+ s$", "", n) for n in d["times"])
                some = [by_name[n] for n in names if n in by_name]
                some = some or _at_times([self.pieces[k] for k in self.order], d["times"])
            else:
                some = [by_name[Path(n).stem] for n in d["sources"] if Path(n).stem in by_name]
            count = len(d.get("sources") or d.get("times") or [])
            cut = d["kind"] == "film" and len(names) == 1 and count > 1
            if str(file) in here and str(file) not in self.pieces:
                continue  # (it is one of those made here)
            if thing := _thing(str(file), d["kind"], some, some[0].object if some else None, file, count, cut, d["made"]):
                out.setdefault(_same(d["kind"], some), thing)
                if str(file) in self.pieces:  # (opened: that one is worked on)
                    out[_same(d["kind"], some)] = thing
        return sorted(out.values(), key=lambda t: (t.first, t.last))

    def _piece_of(self, i) -> Piece:
        name = i.name.rsplit("/", 1)[-1]
        if i.path.suffix.lower() in backend.VIDEOS or not i.path.is_dir():  # (a folder of pictures may have a dot in its name)
            name = name.rsplit(".", 1)[0]
        p = Piece(str(i.path), i.path, i, name, object=i.object, sources=[i.path])
        r = self.recipe_of(p)
        if r is not None:
            p.stack_settings, p.finish_settings, p.recipe_name = replace(r.stack), replace(r.finish), ""
            p.given = r.finish
        return p

    def recipe_of(self, p: Piece):
        """The recipe that fits this recording best: the user's own, else the one that comes with the program."""
        try:
            store, key = self.recipes(), backend.recipe_key(p.object, p.meta, p.title)
            if store is not None:
                return store.best(key, p.meta.get_value("telescope"), p.meta.get_value("camera"))
            if backend.has("finish.recipe"):
                return backend.part("finish.recipe", "Recipes").built_in(key)
        except Exception:  # noqa: BLE001  (a broken file with recipes must not keep a night from opening)
            log.exception("recipes")
        return None

    def items_now(self) -> list:
        """The recordings of the night that is chosen (flats and darks are not among them)."""
        if self.night is None:
            return []
        items = self.night.nights[self.span].items if self.night.nights else self.night.recordings
        return [i for i in items if i.light]

    def objects(self) -> list[str]:
        """The objects of this night, "jupiter" ..., in the order they were recorded."""
        out: list[str] = []
        for i in self.items_now():
            k = i.object or i.target
            if k and k not in out:
                out.append(k)
        return out

    def _fill_order(self) -> None:
        items = [i for i in self.items_now() if not self.object or (i.object or i.target) == self.object]
        self.order = [str(i.path) for i in sorted(items, key=lambda i: (i.mid is None, i.mid or 0.0))]
        self.chosen = [k for k in self.chosen if k in self.order]

    def pick_span(self, k: int) -> None:
        if k != self.span:
            self.span = k
            self.object = ""
            self._fill_order()
            self.night_changed.emit()

    def find(self, path: Path) -> None:
        """Turn to this recording, whatever night and object are chosen."""
        for k, n in enumerate(self.night.nights):
            if any(i.path == path for i in n.items):
                self.pick_span(k)
        if self.object and str(path) not in self.order:
            self.pick_object("")
        self.show(str(path))

    def pick_object(self, key: str) -> None:
        if key != self.object:
            self.object = key
            self._fill_order()
            self.night_changed.emit()

    def show(self, key: str) -> None:
        """Put this one in the picture."""
        if key == self.current_key or key not in self.pieces:
            return
        self.current_key = key
        p = self.pieces[key]
        p.last_used = time.monotonic()
        self._forget_old()
        self.current_changed.emit()
        if p.stack is None and p.finished_files and not p.error:
            self.load_project(p, p.finished_files[-1])
        elif p.stack is not None and (p.picture is None or p.behind):
            self.refinish()

    def choose(self, keys: Sequence[str]) -> None:
        self.chosen = [k for k in self.order if k in set(keys)]
        self.chosen_changed.emit()

    def chosen_pieces(self) -> list[Piece]:
        """Those chosen on the timeline; without a choice the current one."""
        keys = self.chosen or ([self.current_key] if self.current_key in self.order else [])
        return [self.pieces[k] for k in keys]

    def state_of(self, key: str) -> str:
        p = self.pieces[key]
        if key in self.working:
            return "working"
        if p.old():
            return "old"
        if p.stack is not None or p.finished_files:
            return "done"
        return "problem" if p.error else "waiting"

    # -- settings and undo -------------------------------------------------------------------
    def change(self, what: str, stack: dict | None = None, finish: dict | None = None, recipe_name: str | None = None) -> None:
        """A control was moved: change these settings of the current one. what: the control, for Undo ("Sharpness")."""
        p = self.current
        if p is None:
            return
        before = self._state(p)
        p.stack_settings = replace(p.stack_settings, **(stack or {}))
        p.finish_settings = replace(p.finish_settings, **(finish or {}))
        p.recipe_name = recipe_name if recipe_name is not None else ""
        if self._state(p) == before:
            return
        p.unread -= {name for name, some in (("stack", stack), ("finish", finish)) if some}
        after = self._state(p)
        now = time.monotonic()
        last = self._undo[-1] if self._undo else None
        if last is not None and last.key == p.key and last.what == what and now - last.at < MERGE_S:
            last.after, last.at = after, now
        else:
            self._undo.append(_Step(p.key, before, after, what, now))
        self._redo.clear()
        self._settings_moved(p, before)

    @staticmethod
    def _state(p: Piece) -> tuple[StackSettings, FinishSettings, str, frozenset]:
        """What Undo brings back."""
        return p.stack_settings, p.finish_settings, p.recipe_name, p.unread

    @staticmethod
    def _put(p: Piece, state: tuple) -> None:
        p.stack_settings, p.finish_settings, p.recipe_name, p.unread = state
        if p.stack is not None:
            p.unread = frozenset()

    def _file_read(self, p: Piece, stack: StackSettings, finish: FinishSettings, name: str) -> None:
        """What the file of this piece says is known now: it takes the place of the recipe's settings, also in Undo. What was
        changed before the file was opened stays."""
        def known(state: tuple) -> tuple:
            mine, look, called, unread = state
            if "finish" in unread:
                look, called = finish, name
            return stack if "stack" in unread else mine, look, called, frozenset()

        self._put(p, known(self._state(p)))
        for s in (*self._undo, *self._redo):
            if s.key == p.key:
                s.before, s.after = known(s.before), known(s.after)
            if p.key in s.others:
                s.others[p.key] = tuple(known(x) for x in s.others[p.key])

    def _settings_moved(self, p: Piece, before) -> None:
        self.settings_changed.emit()
        self.undo_changed.emit()
        if p.stack_settings != before[0]:
            self.states_changed.emit()
        if p.finish_settings != before[1] and p.stack is not None:
            p.unsaved = _in_no_file(p)
            self.refinish()

    def can_undo(self) -> str:
        """What Undo would take back, "" when there is nothing."""
        return self._undo[-1].what if self._undo else ""

    def can_redo(self) -> str:
        return self._redo[-1].what if self._redo else ""

    def undo(self) -> str:
        return self._step(self._undo, self._redo, back=True)

    def redo(self) -> str:
        return self._step(self._redo, self._undo, back=False)

    def _step(self, frm: list[_Step], to: list[_Step], back: bool) -> str:
        while frm:
            s = frm.pop()
            p = self.pieces.get(s.key)
            if p is None:
                continue
            to.append(s)
            s.at = 0.0  # (the next change is a step of its own)
            was = self._state(p)
            self._put(p, s.before if back else s.after)
            for key, (before, after) in s.others.items():
                q = self.pieces.get(key)
                if q is not None:
                    self._put(q, before if back else after)
                    q.picture, q.unsaved = None, _in_no_file(q)
            if s.key != self.current_key:
                p.picture, p.unsaved = None, _in_no_file(p)
                self.show(s.key)
                self.settings_changed.emit()
                self.undo_changed.emit()
            else:
                self._settings_moved(p, was)
            return s.what
        self.undo_changed.emit()
        return ""

    def same_object(self) -> list[Piece]:
        """The recordings of this night with the same object as the one in the picture."""
        p = self.current
        if p is None:
            return [self.pieces[k] for k in self.order]
        return [self.pieces[k] for k in self.order if self.pieces[k].object == p.object]

    def use_for_night(self, tell: bool = True, same_step: bool = False) -> None:
        """Give all recordings of this object the same sharpening and colours. Found by itself: the values found here.
        same_step: it belongs to what was changed last, and Undo takes back both."""
        p = self.current
        if p is None:
            return
        finish = replace(p.finish_settings)
        if p.picture is not None and finish.auto:
            u = p.picture.settings
            finish = replace(finish, **{k: getattr(finish, k) if getattr(finish, k) is not None else getattr(u, k)
                                        for k in ("psf_fwhm", "layers", "balance", "gamma")})
        if p.recipe_name == self.AI_NAME:  # (these it has set for this picture alone: the others have their own)
            finish = replace(finish, black=None, white=None, psf_fwhm=None)
        others = {}
        for q in self.same_object():
            other = q.finish_settings != finish or bool(q.finished_files) and "finish" in q.unread  # (who knows what its file says)
            if q is not p and other:
                was = self._state(q)
                q.finish_settings, q.picture, q.unread = replace(finish), None, q.unread - {"finish"}
                q.recipe_name = p.recipe_name if p.recipe_name != self.AI_NAME else ""
                q.unsaved = _in_no_file(q)
                others[q.key] = (was, self._state(q))
        now = self._state(p)
        if others:
            if same_step and self._undo and self._undo[-1].key == p.key and self._undo[-1].after == now:
                self._undo[-1].others, self._undo[-1].at = others, 0.0
            else:
                self._undo.append(_Step(p.key, now, now, "Apply to the whole night", 0.0, others))
            self._redo.clear()
            self.undo_changed.emit()
            self.told.emit(f"{len(others)} other recording{'s' if len(others) > 1 else ''} of this night now "
                           f"{'have' if len(others) > 1 else 'has'} the same sharpening and colours")
        elif tell:
            self.told.emit("All recordings of this object have this look already")

    def set_object(self, pieces: Sequence[Piece], key: str) -> None:
        """The user says what was recorded."""
        for p in pieces:
            p.object, p.typed["object"], p.look, p.behind = key, key, None, True  # (another object may be sharpened in another way)
            _say(p)
            r = self.recipe_of(p)
            if r is not None and p.stack is None:
                p.stack_settings, p.finish_settings = replace(r.stack), replace(r.finish)
        if self.object not in ("", key):
            self.object = ""
        self._fill_order()
        self._place_again(pieces, self.refinish)
        self.settings_changed.emit()
        self.night_changed.emit()

    def set_time(self, pieces: Sequence[Piece], mid: float) -> None:
        """The user says when the first of these was recorded (UTC seconds, its middle). The others move with it."""
        d = mid - pieces[0].time if pieces[0].time is not None else 0.0
        for p in (p for p in pieces if p.info is not None):
            if p.info.mid is None and p is not pieces[0]:
                continue
            p.typed["mid"] = mid if p.info.mid is None else p.info.mid + d
            if p.info.mid is not None:
                p.times = None if p.times is None else p.times + d
                backend.move_impacts(p.measured.impacts if p.measured is not None else [], d)
            _say(p)
        self._fill_order()
        self._place_again(pieces)
        self.night_changed.emit()

    def set_known(self, pieces: Sequence[Piece], name: str, value) -> None:
        """Where north is ("north_deg"), whether the picture is mirrored ("mirrored"), or how large a pixel is ("scale"). None:
        as the files say, or found out."""
        for p in pieces:
            if value is None:
                p.typed.pop(name, None)
            else:
                p.typed[name] = value
            if name == "scale":
                p.look = None
        self._place_again(pieces, self.refinish if name == "scale" else None)
        if name != "scale" and self.night is not None:
            self.plan_again()

    def said(self) -> dict[Path, dict]:
        """What the user typed about recordings, for the batch."""
        return {p.path: dict(p.typed) for p in self.pieces.values() if p.typed and p.path is not None}

    def _place_again(self, pieces: Sequence[Piece], then: Callable[[], None] | None = None) -> None:
        some = [(p, p.stack, _known(p), getattr(p.info, "meta", None) or Meta()) for p in pieces if p.stack is not None]
        if not some:
            return

        def run(job: Job) -> None:
            for k, (_p, stack, known, from_file) in enumerate(some):
                job.step(k / len(some))
                for name in ("north_deg", "north_end_deg", "mirrored", "scale"):  # (the end of north moved with its beginning)
                    if name.replace("_end", "") not in known and stack.meta.source(name) == "typed in":
                        del stack.meta[name]
                        if name in from_file:
                            stack.meta[name] = from_file[name]
                        if name == "scale":
                            stack.scale = backend.own_scale(stack)
                backend.know(stack, known)
                stack.info.pop("moon", None)
                backend.place(stack)

        def done(_) -> None:
            for p, *_rest in some:
                p.moon_tried = False
            self.picture_changed.emit()
            if then is not None:
                then()

        self.work.preview("place", run, done, lambda text: self.told.emit("⚠ " + text), title="Finding the planet's outline")

    def find_on_moon(self) -> None:
        """Look for the place of the current picture on the Moon's map, once for each stack: for the names of craters."""
        p = self.current
        if p is None or p.stack is None or p.moon_tried or p.stack.info.get("moon"):
            return
        stack, scale = p.stack, p.stack.scale
        p.moon_tried, p.moon_note = True, "Looking for the place on the Moon's map …"

        def done(why: str) -> None:
            if p.stack is stack:
                p.moon_note = why
            size = "" if stack.scale == scale else f": a pixel is {stack.scale:.3f}″"
            self.told.emit(f"{p.title}: found on the Moon's map{size}" if not why else f"{p.title}: {why}")
            self.picture_changed.emit()
            if size and p is self.current:  # (the detail and the blur are told in seconds of arc)
                p.look = None
                self.refinish()

        def failed(text: str) -> None:
            p.moon_note = text
            self.picture_changed.emit()

        self.work.start("Looking for the place on the Moon's map", lambda job: backend.find_on_moon(stack, job), done, failed,
                        key="moon")

    # -- measuring the frames ------------------------------------------------------------------
    def measure(self, p: Piece | None = None, quiet: bool = False) -> None:
        """Find out how sharp every frame is, and where the patches go."""
        p = p or self.current
        if p is None or p.path is None or p.kind != "recording" or self.work.busy(f"measure {p.key}"):
            return
        settings = replace(p.stack_settings)

        def run(job: Job):
            began = time.monotonic()
            with backend.open_file(p.path) as rec:
                if "mid" in p.typed:
                    backend.part("pipeline", "Measuring").tell(rec, {"mid": (p.typed["mid"], "typed in")})
                a = backend.analyse(rec, settings, job)
                p.times = rec.times
            m = backend.measured(a)
            m.seconds = time.monotonic() - began
            p.analysis, p.measured, p.measured_for = a, m, settings  # (here already: stacking may begin at once and use it)
            return m

        def done(m) -> None:
            n = int(np.isfinite(m.quality).sum())
            bad = len(m.quality) - n
            self.told.emit(f"{p.title}: {len(m.quality):,} frames measured" + (f", {bad:,} left out" if bad else "")
                           + (f", {len(m.patches)} patches" if m.patches is not None else ""))
            for t in m.notes:
                self.told.emit(f"{p.title}: {t}")
            if p is self.current:
                self.measured_changed.emit()
            if m.impacts:
                self.impact.emit(p, m.impacts)

        self.work.start(f"Measuring the frames of {p.title}", run, done, self._failed(p, quiet), key=f"measure {p.key}")

    def _failed(self, p: Piece, quiet: bool = False) -> Callable[[str], None]:
        def failed(text: str) -> None:
            p.error = text
            self.told.emit(("" if quiet else "⚠ ") + text)
            self.states_changed.emit()
        return failed

    # -- stacking --------------------------------------------------------------------------------
    def stack_these(self, pieces: Sequence[Piece], save: bool | None = None) -> None:
        """Stack and sharpen these recordings, one after the other. save: write the files too (None: as the settings say)."""
        for p in pieces:
            if p.path is not None and p.kind == "recording" and not self.work.busy(f"stack {p.key}"):
                self._stack_one(p, self.settings.save_at_once if save is None else save)

    def _stack_one(self, p: Piece, save: bool) -> None:
        make, took = self._maker(p, save, look_first=p is self.current and p.stack is None)

        def ended() -> None:
            self.working.discard(p.key)
            self.states_changed.emit()

        p.error = ""
        self.work.start(f"Stacking {p.title}", make, took, self._failed(p), ended, key=f"stack {p.key}")

    def _maker(self, p: Piece, save: bool,
               look_first: bool = False) -> tuple[Callable[[Job], tuple], Callable[[tuple], None]]:
        """(what makes the stack and its picture, on a thread; what takes them over, on the window's thread). look_first: a
        quick stack is shown until the real one is there."""
        settings, finish, name, known = replace(p.stack_settings), replace(p.finish_settings), p.recipe_name, _known(p)
        night = self.night  # (another folder may be open at the end)

        def make(job: Job) -> tuple:
            self.working.add(p.key)
            analysis = p.analysis if p.measured_for is not None and _same_measuring(p.measured_for, settings) else None
            if look_first:
                image = backend.first_look(p.path, settings, finish, job.part(0.0, 0.08), analysis, known)
                if image is not None:
                    self._soon.emit(lambda: self._took_first(p, image))
                    job = job.part(0.08, 1.0)
            stack, notes = backend.stack(p.path, settings, job.part(0.0, 0.92), analysis, known)
            job.step(0.92, "Sharpening")
            look = backend.Look(stack)
            picture = look.finish(finish, job.part(0.92, 0.97))
            files, keep, not_saved, where, stem = [], (), "", backend.results_folder(p.path, self.settings, night), p.file_name
            if save:
                job.step(0.97, "Saving")
                try:
                    recipe, keep = backend.make_recipe(p.object, settings, finish, name), self.keep()
                    files = backend.save_results(stack, picture, recipe, [p.path], where, stem, keep)
                    films, told = backend.save_impacts(stack, p.path, where, stem, job.part(0.97, 1.0))
                    files, notes = files + films, notes + told
                except (OSError, ValueError) as e:  # (the picture is worth more than its file: it stays)
                    not_saved = plain(e)
            self.working.discard(p.key)
            return (stack, notes, look, picture, look.before(picture.settings), backend._as_screen(picture.image), files,
                    not_saved, _signature(where, stem, keep, None))

        def took(got: tuple) -> None:
            stack, notes, look, picture, before, after, files, not_saved, signature = got
            self.took(p, stack, look, picture, before, after, settings, notes)
            p.unsaved = not files
            p.project = next((f for f in files if f.suffix == backend.PROJECT), p.project)
            if files:
                p.saved_finish = finish
                self._saved[p.key] = (signature, list(files))
            self._moved_since(p, finish)
            self._tell_stack(p, files)
            if stack.info.get("impacts"):
                self.impact.emit(p, stack.info["impacts"])
            if not_saved:
                self.told.emit(f"⚠ {p.title} is stacked, but not saved: {not_saved} Choose another folder on the Save tab, "
                               "then press Save")
            self._has_file(p)

        return make, took

    def _has_file(self, p: Piece) -> None:
        """Its project file is written: it is opened from there again, and the whole night does not make it a second time."""
        if p.project is not None and p.info is not None and p.project not in p.info.finished:
            p.info.finished = [*p.info.finished, p.project]
            self.plan_again()

    def _stacks_of(self, pieces: Sequence[Piece], job: Job, named: bool = False) -> list[Stack]:
        """On a thread: the stacks of these recordings, from the memory, from the disk, or made now. named: each says in its
        `info` which recording it is, by the file's name without its ending, as the whole night names them for a film."""
        out, save, of = [], self.settings.save_at_once, []
        for k, p in enumerate(pieces):
            part = job.part(k / len(pieces), (k + 1) / len(pieces))
            part.step(0.0, f"{p.title}: opening")
            of.append(p)
            if (stack := p.stack) is not None:  # (it may leave the memory just now)
                out.append(stack)
            elif p.finished_files:
                out.append(_open(p, p.finished_files[-1])[0])
            else:
                make, took = self._maker(p, save)
                try:
                    got = make(_named(part, p.title))
                except Stopped:
                    self.working.discard(p.key)
                    raise
                except Exception as e:  # noqa: BLE001  (one that cannot be stacked does not stop the others)
                    self.working.discard(p.key)
                    text = plain(e, f"Stacking {p.title}")
                    self._soon.emit(lambda p=p, text=text: self._failed(p)(text))
                    of.pop()
                    continue
                self._soon.emit(lambda took=took, got=got: took(got))
                out.append(got[0])
        if named:  # (copies: the pieces' own stacks stay as they are)
            return [replace(st, info={**st.info, "name": p.path.stem if p.path is not None else p.title})
                    for st, p in zip(out, of)]
        return out

    def _moved_since(self, p: Piece, finish: FinishSettings) -> None:
        """A picture made with `finish` has come: a control may have been moved while it was made."""
        if p.finish_settings != finish:
            p.unsaved = True
            if p is self.current:
                self.refinish()
            else:
                p.picture = None  # (made when it is shown)

    def _took_first(self, p: Piece, image: np.ndarray) -> None:
        if p.stack is None:
            p.first = image
            if p is self.current:
                self.picture_changed.emit()

    def took(self, p: Piece, stack: Stack, look, picture, before, after, made_with: StackSettings | None,
             notes: Sequence[str] = ()) -> None:
        """A new stack for this piece, with its picture."""
        p.stack, p.look, p.picture, p.before, p.after, p.behind = stack, look, picture, before, after, False
        p.made_with, p.notes, p.last_used, p.error = made_with, list(notes), time.monotonic(), ""
        p.moon_tried, p.moon_note, p.first, p.unread = False, "", None, frozenset()
        self._forget_old()
        self.states_changed.emit()
        if p is self.current:
            self.stack_changed.emit()
            self.picture_changed.emit()

    def _tell_stack(self, p: Piece, files: Sequence[Path]) -> None:
        s = p.stack
        size = p.picture.detail_arcsec if p.picture is not None else None
        text = f"{p.title}: stacked from {backend.frames_text(s, p.made_with, p.measured)}"
        text += " on the graphics card" if s.info.get("graphics_card") else ""
        if size:
            text += f", detail to {size:.2f}″" if s.scale else f", detail to {size:.1f} px"
        self.told.emit(text)
        for n in [*p.notes, *(p.picture.info.get("notes", []) if p.picture is not None else [])]:
            self.told.emit(f"{p.title}: {n}")
        if files:
            self.told.emit(f"Saved in {files[0].parent}: " + ", ".join(f.name for f in files))

    def keep(self) -> tuple[str, ...]:
        """What is written of a picture: all that is ticked on the Save tab."""
        ticked = {"project": True, "stack": self.settings.keep == "stacks", **self.beside}
        return *(k for k, on in ticked.items() if on), *self.settings.formats

    def written(self, p: Piece) -> list[Path]:
        """The files that were written of it here the last time."""
        return self._saved.get(p.key, ("", []))[1]

    def _forget_old(self) -> None:
        """Stacks that were not looked at for long leave the memory, when there are too many. What is kept for the sliders goes
        first: it takes a dozen times the room of the stack."""
        held = sorted((p for p in self.pieces.values() if p.stack is not None), key=lambda p: (p is not self.current, -p.last_used))
        total = 0
        for k, p in enumerate(held):
            if k >= LOOKS and p.look is not None:
                p.look = p.look.without_cache()
            total += p.bytes()
            if total > KEPT_BYTES and p is not self.current and not p.unsaved and p.finished_files:
                p.stack = p.look = p.picture = p.before = p.after = None

    # -- the finished picture -----------------------------------------------------------------------
    def refinish(self) -> None:
        """Sharpen the current stack with its settings of now. Called for every step of a slider: only the newest counts."""
        p = self.current
        if p is None or p.stack is None:
            return
        look, settings = p.look or backend.Look(p.stack), replace(p.finish_settings)
        p.look, p.behind = look, True  # (it stays so when another recording comes first)

        def run(job: Job):
            picture = look.finish(settings, job)
            return picture, look.before(picture.settings), backend._as_screen(picture.image)

        def done(got) -> None:
            if p.look is not look:
                return  # (stacked again meanwhile, or known to be of another object: this one is of before)
            p.picture, p.before, p.after = got
            p.behind = p.finish_settings != settings
            if p is self.current:
                self.picture_changed.emit()

        self.work.preview("finish", run, done, lambda text: self.told.emit("⚠ " + text), title="Sharpening",
                          patience_s=2.0)

    AI_NAME = backend.AI_NAME  # what the Recipe list says then

    def ask_ai(self) -> None:
        """The AI sets the controls for the picture. One step for Undo; the picture is then made from the controls alone."""
        p = self.current
        if p is None or p.stack is None:
            return
        if why := backend.ai_cannot(p.stack):
            self.told.emit(why)
            return
        ai, r, now = backend.part("finish.ai", "The AI"), self.recipe_of(p), p.finish_settings
        usual = r.finish if r is not None else FinishSettings()
        # (it begins at the recipe every time, so that it says the same when it is asked again. What it never sets stays as it is)
        look = replace(now, denoise=usual.denoise)
        if "strength" not in ai.leaves_alone(p.stack):
            look = replace(look, strength=usual.strength)
        if p.advice is not None and (now.black, now.white) == (p.advice.settings.black, p.advice.settings.white):
            look = replace(look, black=None, white=p.advice.white_asked)  # (numbers that the AI wrote down: nobody chose them)
        engine = p.look = p.look or backend.Look(p.stack)

        def done(advice) -> None:
            p.advice = advice
            if p is self.current:
                self.change("The AI", finish=advice.settings.to_json(), recipe_name=self.AI_NAME)
                self.settings_changed.emit()  # (also when all of them stood there already)
                self.told.emit(self._what_ai_did(p))

        self.work.preview("ai", lambda job: engine.advise(look, job), done, lambda text: self.told.emit("⚠ " + text),
                          title="The AI looks at the stack")

    @staticmethod
    def _what_ai_did(p: Piece) -> str:
        name = backend.part("finish.numbers", "The settings").NAME
        what = ", ".join(f"{name[k]} {new}" for k, _old, new in p.advice.changed)
        said = (f"{p.title}: the AI has set {what}. Everything else stays as it was" if what else
                f"{p.title}: the AI would leave all controls where the recipe has them")
        return f"{said}. {p.advice.note}" if p.advice.note else said

    # -- opening a picture again --------------------------------------------------------------------
    def load_project(self, p: Piece, path: Path) -> None:
        def run(job: Job):
            stack, recipe, head = _open(p, path)
            look = backend.Look(stack)
            finish = recipe.finish if recipe is not None and "finish" in p.unread else p.finish_settings
            picture = look.finish(finish)
            return (stack, recipe, look, finish, picture, look.before(picture.settings), backend._as_screen(picture.image),
                    backend.night_look(head))

        def done(got) -> None:
            stack, recipe, look, finish, picture, before, after, from_night = got
            if recipe is not None:
                self._file_read(p, replace(recipe.stack), replace(recipe.finish), getattr(recipe, "name", ""))
                if from_night:  # (nobody typed these values: they are the look the whole night found for this object)
                    p.given, p.night_look = replace(recipe.finish), True
            else:
                p.stack_settings = replace(stack.settings)
            p.saved_finish = replace(recipe.finish if recipe is not None else p.finish_settings)
            p.project = path
            p.object = p.object or stack.meta.get_value("object")
            self.took(p, stack, look, picture, before, after, replace(recipe.stack if recipe is not None else p.stack_settings),
                      p.notes if p.info is None else ())  # (one made from several was in the memory before: they are still right)
            self._moved_since(p, finish)
            p.unsaved = _in_no_file(p)  # (changed before it was opened)
            if p is self.current:
                self.settings_changed.emit()

        self.work.preview("load", run, done, self._failed(p), title=f"Opening {path.name}")

    def add_extra(self, key: str, title: str, stack: Stack, kind: str, sources: Sequence[Path], object_key: str | None = None,
                  finish: FinishSettings | None = None, tiles: list | None = None, recipe_name: str = "",
                  stem: str = "", keep: bool = True) -> Piece:
        """A picture made from several recordings (or a stack opened from a file): it is worked on like any other. keep False:
        it is of a folder that is not open any more."""
        p = Piece(key, None, None, title, kind, object_key or stack.meta.get_value("object"), list(sources),
                  replace(stack.settings),
                  replace(finish) if finish is not None else FinishSettings(), stack=stack, made_with=replace(stack.settings),
                  unread=frozenset(),
                  recipe_name=recipe_name, tiles=list(tiles or []), last_used=time.monotonic(), stem=stem)
        r = self.recipe_of(p)
        p.given = r.finish if r is not None else None
        if finish is None and r is not None:  # (a stack without its settings beside it)
            p.finish_settings, p.recipe_name = replace(r.finish), getattr(r, "name", "")
        if keep:
            self.pieces[key] = p
            if key not in self.extras:
                self.extras.append(key)
        return p

    # -- several recordings ---------------------------------------------------------------------------------
    def derotate(self, pieces: Sequence[Piece], time_: float | None, **how) -> None:
        """Turn these recordings to one moment and add them up; what is not stacked yet is stacked first."""
        if len(pieces) < 2 or self.work.busy("derotate"):
            return
        body, finish, sources = pieces[0].object, replace(self._lead(pieces).finish_settings), [p.path for p in pieces]
        obj, recipe_name = backend.body_name(body), self._lead(pieces).recipe_name
        opened, night = self.opened, self.night

        def run(job: Job):
            stacks = self._stacks_of(pieces, job.part(0.0, 0.8), named=True)
            if len(stacks) < 2:
                raise PlainError("Fewer than two of the recordings could be stacked, so there is nothing to derotate")
            stack, notes = backend.derotate(stacks, time_, job.part(0.8, 0.95), body, **how)
            job.step(0.95, "Sharpening")
            look = backend.Look(stack)
            picture = look.finish(finish)
            return stack, notes, look, picture, look.before(picture.settings), backend._as_screen(picture.image)

        def done(got) -> None:
            stack, notes, look, picture, before, after = got
            title = f"{obj} {backend.hm(stack.time)} derotated"
            p = self.add_extra(f"derotated {stack.time:.0f} {len(sources)}", title, stack, "derotated", sources, body, finish,
                               None, recipe_name,
                               backend.winjupos_name(body, stack.time, "derotated"), self.opened == opened)
            p.unsaved = True
            self.took(p, stack, look, picture, before, after, p.made_with, notes)
            for n in notes:
                self.told.emit(n)
            self._show_extra(p, night)

        self.work.start(f"Derotating {len(pieces)} recordings", run, done, lambda text: self.told.emit("⚠ " + text),
                        self.states_changed.emit,
                        key="derotate")

    def _lead(self, pieces: Sequence[Piece]) -> Piece:
        """Whose look is taken for what is made from several: the one in the picture when it is among them, else the first."""
        return self.current if self.current in pieces else pieces[0]

    def _show_extra(self, p: Piece, night) -> None:
        """night: what was open when it was begun. When that is closed now, the picture is only saved."""
        if self.current_key == p.key:  # (made again: the same name)
            self.current_key = ""
        self.show(p.key)
        if self.settings.save_at_once:
            self.save(p, backend.results_folder(p.sources[0], self.settings, night))

    def make_mosaic(self, m, pieces: Sequence[Piece] = (), **how) -> None:
        """Join tiles. m: night.items.Mosaic, or None and the recordings themselves."""
        if m is not None:
            pieces = [self.pieces[str(t.items[k].path)] for t in m.tiles if (k := self.try_of(t)) >= 0]
        if len(pieces) < 2 or self.work.busy("mosaic"):
            return
        body, finish, sources = pieces[0].object, replace(self._lead(pieces).finish_settings), [p.path for p in pieces]
        list_file, recipe_name = m.file if m is not None else None, self._lead(pieces).recipe_name
        opened, night = self.opened, self.night

        def run(job: Job):
            stacks = self._stacks_of(pieces, job.part(0.0, 0.75))
            made = backend.mosaic(stacks, job.part(0.75, 0.95), list_file, **how)
            job.step(0.95, "Sharpening")
            look = backend.Look(made.stack)
            picture = look.finish(finish)
            return made, look, picture, look.before(picture.settings), backend._as_screen(picture.image)

        def done(got) -> None:
            made, look, picture, before, after = got
            tiles = [Tile(corners, label, kind, pieces[k].key if k is not None else "", text) for corners, label, kind, text,
                     k in made.tiles]
            p = self.add_extra(f"mosaic {sources[0]}", f"{backend.body_name(body) or 'Mosaic'} mosaic", made.stack, "mosaic",
                               sources, body, finish, tiles,
                               recipe_name, backend.winjupos_name(body, made.stack.time, "mosaic"), self.opened == opened)
            p.unsaved = True
            self.took(p, made.stack, look, picture, before, after, p.made_with, made.notes)
            for n in made.notes:
                self.told.emit(n)
            self._show_extra(p, night)

        self.work.start(f"Mosaic of {len(pieces)} tiles", run, done, lambda text: self.told.emit("⚠ " + text),
                        self.states_changed.emit, key="mosaic")

    def lost_when_closed(self) -> list[Task]:
        """Work whose result would be in no file when another folder is opened now."""
        never = ("animate", "save film") + (() if self.settings.save_at_once else ("derotate", "mosaic", "stack"))
        return [t for t in self.work.long_tasks() if t.key.startswith(never)]

    def try_of(self, t) -> int:
        """Which recording of a tile is used, by its place in t.items; -1: it is missing. The best one, or the user's choice."""
        k = self.tries.get(str(t.items[0].path)) if t.items else None
        return k if k is not None else t.items.index(t.best) if t.best in t.items else -1

    def use_try(self, t, k: int | None) -> None:
        """The user wants this recording of a tile. None: the best one again."""
        key = str(t.items[0].path)
        self.tries.pop(key, None)
        if k is not None:
            self.tries[key] = k
        self.settings_changed.emit()
        self.plan_again()

    def animate(self, pieces: Sequence[Piece]) -> None:
        """Make the pictures of a film from these recordings."""
        if len(pieces) < 2 or self.work.busy("animate"):
            return
        finish, body, sources = replace(self._lead(pieces).finish_settings), pieces[0].object, [p.path for p in pieces]
        settings, lost = replace(self.settings), []
        if settings.anim_fill:  # (what is known to be behind clouds is not even stacked)
            lost = [p for p in pieces if p.stack is None and backend.lost(p.info)]
            if len(pieces) - len(lost) < 2:
                lost = []
            pieces = [p for p in pieces if p not in lost]
        filters = {p.path.stem: p.info.filter for p in pieces if p.path is not None and p.info is not None}

        def run(job: Job):
            stacks = self._stacks_of(pieces, job.part(0.0, 0.6), named=True)
            for st in stacks if len(set(filters.values())) > 1 else ():  # (the file's name alone may tell it: one is chosen)
                st.meta = Meta(st.meta)
                st.meta.put("filter", filters.get(st.info["name"]), "file")
            film = backend.make_film(stacks, finish, settings, job.part(0.6, 1.0), body)
            film.sources = sources
            return film

        def done(film) -> None:
            if lost:
                film.notes.insert(0, f"{len(lost)} recordings lost to clouds are filled in from their neighbours"
                                  if len(lost) > 1 else "One recording lost to clouds is filled in from its neighbours")
            self._took_film(film)

        self.work.start(f"Animation of {len(pieces)} recordings", run, done, lambda text: self.told.emit("⚠ " + text),
                        self.states_changed.emit,
                        key="animate")

    def _cut_of(self, p: Piece) -> tuple:
        """What the pieces of this recording depend on: the file, what is known about it, and how they are cut and stacked."""
        try:
            f = p.path.stat()
            file = f.st_size, f.st_mtime
        except OSError:
            file = None
        s = self.settings
        return p.key, file, _known(p), replace(p.stack_settings), s.anim_piece, s.anim_every

    def is_cut(self, p: Piece) -> bool:
        """The pieces of this recording are stacked already, as they are wanted now."""
        return self.cut is not None and self.cut.of == self._cut_of(p)

    def animate_one(self, p: Piece) -> None:
        """Make the pictures of a film from one long recording, cut into pieces."""
        if p.path is None or self.work.busy("animate"):
            return
        finish, choice, settings = replace(p.finish_settings), replace(p.stack_settings), replace(self.settings)
        known, kept, of = _known(p), self.cut if self.is_cut(p) else None, self._cut_of(p)

        def run(job: Job):
            cut = kept
            if cut is None:
                cut, job = backend.cut_up(p.path, choice, settings, known, of, job.part(0.0, 0.75)), job.part(0.75, 1.0)
                self._soon.emit(lambda: self._keep_cut(cut))  # (also when the rest is stopped: stacking takes the longest)
            film = backend.make_film(cut.made.items(finish), finish, settings, job, p.object)
            film.sources, film.cut = [p.path], True
            film.notes[:0] = film.of.notes[:0] = cut.made.notes  # (for the window, and for the .json beside the file)
            return film

        self.work.start(f"Animation of {p.title}", run, self._took_film, lambda text: self.told.emit("⚠ " + text),
                        self.states_changed.emit, key="animate")

    def _keep_cut(self, cut: backend.CutUp | None) -> None:
        old, self.cut = self.cut, cut
        if old is not None and old is not cut:
            old.close()

    def _took_film(self, film: backend.Film, tell: bool = True) -> None:
        old, self.film = self.film, film
        for n in film.notes if tell else ():
            self.told.emit(n)
        self.film_changed.emit()
        if old is not None:
            old.close()

    def close_film(self) -> None:
        """Let go of the film's pictures, and of the pieces it was made from (they are kept in temporary files)."""
        film, self.film = self.film, None
        if film is not None:
            film.close()
        self._keep_cut(None)

    @property
    def opening_film(self) -> bool:
        return self._opening is not None

    def look_for_film(self) -> None:
        """For the Animate tab: when none was put together here, the newest saved one of what is in the picture is opened.
        So what the batch has made can be played at once."""
        film, p = self.film, self.current
        if film is not None and film.opened is None or p is None:
            return
        here = {p.key, *(str(s) for s in p.sources)}
        some = [t for t in self.made_things() if t.kind == "film" and t.file is not None and here & set(t.keys)]
        if film is not None and any(t.file == film.opened for t in some):
            return
        if some:
            self.open_film(max(some, key=lambda t: t.made).file)
        elif film is not None:
            self.film = None
            film.close()
            self.film_changed.emit()

    def open_film(self, file: Path) -> None:
        """Play a saved animation here."""
        if file == self._opening or file in self._unreadable or self.film is not None and self.film.opened == file:
            return
        self._opening = file

        def done(film: backend.Film) -> None:
            if self._opening != file or self.film is not None and self.film.opened is None:  # (one was put together meanwhile)
                film.close()
                return
            self._opening = None
            self._took_film(film, tell=False)

        def failed(text: str) -> None:
            self._opening = None
            self._unreadable.add(file)
            self.told.emit("⚠ " + text)
            self.film_changed.emit()

        self.work.preview("film", lambda job: backend.open_film(file, job), done, failed, title=f"Opening {file.name}")

    def save_animation(self, kind: str) -> None:
        film = self.film
        if film is None or film.opened is not None or self.work.busy("save film"):
            return
        folder, settings = backend.results_folder(film.sources[0], self.settings, self.night), replace(self.settings)

        def done(path: Path) -> None:
            film.saved.append(Path(path))
            self.look_for_made()
            size = f" ({path.stat().st_size / 1e6:.1f} MB)" if path.is_file() else " (a folder with every picture)"
            self.told.emit(f"Saved in {path.parent}: {path.name}{size}")
            self.film_changed.emit()

        self.work.start("Saving the animation", lambda job: backend.save_film(film, kind, settings, folder, job), done,
                        lambda text: self.told.emit("⚠ " + text), self.film_changed.emit, key="save film")

    # -- the whole night --------------------------------------------------------------------------------------
    def plan_again(self) -> None:
        """What will be made of the night, with the settings of now."""
        if self.night is None or self.running:
            return
        night, settings, said, tries = self.night, replace(self.settings), self.said(), dict(self.tries)
        span = night.nights[self.span] if night.nights else None
        off = self._rows_off()

        def done(plan) -> None:
            if not self.running:
                self.plan = plan
                self.plan_changed.emit()

        self.work.preview("plan", lambda _job: backend.make_plan(night, settings, span, said, off, tries), done,
                          lambda text: self.told.emit("⚠ " + text))

    def plans_again(self, done: Callable[[dict], None]) -> None:
        """What it would take to make the finished works of the plan again, for the question about it: the plan for each way,
        {"sharpen": from the stacks that are kept, "stack": from the recordings}."""
        if self.night is None or self.running:
            return
        night, settings, said, tries = self.night, replace(self.settings), self.said(), dict(self.tries)
        span, off = night.nights[self.span] if night.nights else None, self._rows_off()
        self.work.preview("plan again", lambda _job: {how: backend.make_plan(night, settings, span, said, off, tries, how)
                                                      for how in ("sharpen", "stack")},
                          lambda plans: None if self.running or self.night is not night else done(plans),
                          lambda text: self.told.emit("⚠ " + text))

    def run_night(self, ended: Callable[[bool], None] | None = None, again: str = "") -> None:
        """Make everything in the plan. ended: told at the end whether it went through (not when it was stopped). again: what
        is finished is made again: "sharpen" (from the stacks that are kept) or "stack" (from the recordings)."""
        if self.night is None or self.running:
            return
        night, settings, said, off = self.night, replace(self.settings), self.said(), self._rows_off()
        tries = dict(self.tries)
        span = night.nights[self.span] if night.nights else None
        well, watched = [False], [False]

        def on_event(e) -> None:
            self._soon.emit(lambda: self._night_event(e))

        def run(job: Job):
            plan = backend.make_plan(night, settings, span, said, off, tries, again)
            self._soon.emit(lambda: self._take_plan(plan))
            report = backend.run_plan(plan, job, on_event)
            if settings.watch and not report.stopped and not report.halted:
                watched[0] = True  # (from here on only Stop ends it: that is no end to shut the computer down at)
                told = set()  # (what an event has said already is not said a second time by the watching)

                def event(e) -> None:
                    if e.kind != "start":
                        told.update(str(e).splitlines())
                    on_event(e)

                def text(line: str) -> None:
                    if not told.intersection(line.splitlines()):
                        self._soon.emit(lambda: self.told.emit(line))

                backend.watch(night.folder, backend.night_options(settings, said, off), text, job, event,
                              lambda plan, _new: self._soon.emit(lambda: self._watched_plan(plan)))
            return report

        def done(report) -> None:
            well[0] = not report.stopped and not report.halted and not watched[0]
            # (the plan was older than what is on the disk: "Run batch" then asks whether it shall be made again)
            nothing = not report.made and not report.failed and not report.left_out
            self.nothing_left = well[0] and nothing and bool(report.before)

        def at_end() -> None:
            self.running = False
            self.working.clear()
            self.states_changed.emit()
            self.plan_changed.emit()
            if self.plan is None:  # (another night was opened meanwhile)
                self.plan_again()
            self.look_for_made()
            if watched[0]:
                self.watched.emit()
            if ended is not None:
                ended(well[0])

        self.running, self.nothing_left = True, False
        for t in self.work.long_tasks():
            if t.key.startswith("measure "):  # (the batch measures for itself: it need not wait for this)
                self.work.stop(t.key)
        self.work.start("Batch", run, done, lambda text: self.told.emit("⚠ " + text), at_end, key="night")
        self.plan_changed.emit()

    def _rows_off(self) -> list[str]:
        """The rows of the plan that the user does not want."""
        return [r.id for r in self.plan.rows if not r.on] if self.plan is not None else []

    def _watched_plan(self, plan) -> None:
        """While the folder is watched: recordings have come, or work begins on them. They get their blocks and their lines
        in the table; what is open, chosen and made here stays as it is."""
        if not self.running or self.night is None or Path(plan.night.folder) != Path(self.night.folder):
            return  # (another night was opened meanwhile)
        self.set_night(plan.night, self.opened)
        self._take_plan(plan)

    def _take_plan(self, plan) -> None:
        self.plan = plan
        self.plan_changed.emit()

    def _night_event(self, e) -> None:
        """Something happened while the whole night is made."""
        p = e.piece
        one = self.pieces.get(str(p.sources[0].path)) if p is not None and p.what == "picture" and p.sources else None
        if one is not None:
            if e.kind == "start":
                self.working.add(one.key)
            else:
                self.working.discard(one.key)
            if e.kind == "done" and p.project is not None and p.keep:
                if p.project not in one.info.finished:  # (made again, it has the name from before)
                    one.info.finished = [*one.info.finished, p.project]
                if p.why and one.stack is not None and not one.unsaved and one.project == p.project:
                    one.stack = one.look = one.picture = one.before = one.after = None  # (what the file was before)
                if one.stack is None:  # (what the night has made is newer than any change)
                    one.unread, one.unsaved = BOTH, False
                if one is self.current and one.stack is None:
                    self.load_project(one, p.project)
            if e.kind == "failed":
                one.error = p.problem
            self.states_changed.emit()
        if e.kind == "done" and one is not None and p.impacts:
            self.impact.emit(one, p.impacts)
        if e.kind == "done" and p is not None and p.what != "picture":
            self.look_for_made()  # (its bar on the timeline)
        if e.kind != "start":
            for line in str(e).splitlines():
                self.told.emit(line if e.kind not in ("failed", "left out") else "⚠ " + line)
            for f in p.flashes if e.kind == "done" and p is not None and one is None else ():  # (another folder is open now)
                self.told.emit(f"The animation of the possible impact in {p.sources[0].path.name}: {f}")
        self.plan_changed.emit()

    # -- saving ------------------------------------------------------------------------------------------
    def save(self, p: Piece | None = None, folder: Path | None = None, stem: str = "", keep: Sequence[str] | None = None,
             done: Callable[[list], None] | None = None) -> Task | None:
        """Write the picture with its settings beside it (never over an older one). One that was changed with the whole night
        and has not been opened yet is opened for it."""
        p = p or self.current
        if p is None or p.stack is None and not p.finished_files:
            return None
        in_memory, look, file = p.stack, p.look, p.finished_files[-1] if p.stack is None else None
        settings = replace(p.made_with or p.stack_settings)  # (the stack is not that of a control moved since)
        finish = replace(p.finish_settings)
        where = folder or backend.results_folder(p.sources[0] if p.sources else Path.cwd() / "x", self.settings, self.night)
        stem = stem or p.file_name
        s = self.settings
        named = (s.moon_names, s.moon_grid, s.moon_km) if s.save_named and p.object == "moon" else None
        if named and not any(named):
            named = None
        keep = keep or self.keep() or ("project", "picture")  # (nothing is ticked, and the window is closed with "Save")
        signature = _signature(where, stem, keep, named)
        before = self._saved.get(p.key)
        if not p.unsaved and before is not None and before[0] == signature and all(f.exists() for f in before[1]):
            self.told.emit(f"{p.title} is saved already, and nothing has changed since: {before[1][0].parent}")
            if done is not None:
                done(before[1])
            return None

        def run(job: Job):
            stack, read = in_memory, None
            if file is not None:
                stack, read, _head = _open(p, file)
            if named and (why := backend.find_on_moon(stack, job.part(0.0, 0.5))):
                self._soon.emit(lambda: self.told.emit(f"⚠ Saved without names. {why}"))
            job.step(0.5, "Sharpening")
            picture = (look or backend.Look(stack)).finish(finish)
            job.step(0.8, "Saving")
            recipe = backend.make_recipe(p.object, read.stack if read is not None else settings, finish, p.recipe_name)
            return read, backend.save_results(stack, picture, recipe, p.sources, where, stem, keep, named, p.kind)

        def saved(got: tuple) -> None:
            read, files = got
            if read is not None and p.stack is None:
                self._file_read(p, read.stack, read.finish, getattr(read, "name", ""))
            p.saved_finish = finish
            p.unsaved = p.finish_settings != finish  # (changed again while it was written)
            self._saved[p.key] = (signature, list(files))
            p.project = next((f for f in files if f.suffix == backend.PROJECT), p.project)
            self._has_file(p)
            self.told.emit(f"Saved in {files[0].parent}: " + ", ".join(f.name for f in files))
            if p.kind in backend.SEVERAL:
                self.look_for_made()
            self.states_changed.emit()
            if done is not None:
                done(files)

        return self.work.start(f"Saving {p.title}", run, saved, lambda text: self.told.emit("⚠ " + text), key="save")


def _in_no_file(p: Piece) -> bool:
    """Its sharpening and colours are not saved. Undone back to what was saved: nothing to ask about."""
    return (p.stack is not None or bool(p.finished_files)) and "finish" not in p.unread and p.finish_settings != p.saved_finish


def _open(p: Piece, path: Path) -> tuple:
    """On a thread: (the finished stack in this file, its recipe, its head), with what the user said about the recording."""
    stack, recipe, head = backend.open_stack(path)
    if backend.know(stack, _known(p)):
        backend.place(stack)
    return stack, recipe, head


def _say(p: Piece) -> None:
    """Put what the user typed about a recording into what the night knows about it."""
    i, mid = p.info, p.typed.get("mid")
    if i is None:
        return
    if "object" in p.typed:
        i.object = p.typed["object"]
    if mid is not None:
        for name in ("start", "end"):
            if (t := getattr(i, name)) is not None and i.mid is not None:
                setattr(i, name, t + mid - i.mid)
        i.mid = mid
        backend.time_is_settled(i)


def _known(p: Piece) -> dict:
    """What the user said about a recording, and what only its folder's name tells: name -> (value, source)."""
    out = {k: (v, "typed in") for k, v in p.typed.items()}
    if p.object and "object" not in out:
        out["object"] = (p.object, "file")
    return out


@dataclass
class MadeThing:
    """A picture or film made from several recordings, for the timeline."""

    key: str  # the piece's key, or the file
    kind: str  # "derotated" | "mosaic" | "colour" | "film"
    first: float  # from the first to the last of its recordings on the timeline
    last: float
    title: str
    lines: tuple[str, ...]
    file: Path | None = None
    keys: tuple[str, ...] = ()  # of the recordings
    made: float = 0.0  # when the file was written


def _same(kind: str, some: Sequence[Piece]) -> tuple:
    """What two things made from recordings share when they are the same thing made twice: the newer one is shown. A film
    is the same from its first to its last recording (one lost to clouds may be left out of it or filled in)."""
    keys = sorted(q.key for q in some)
    return (kind, keys[0], keys[-1]) if kind == "film" and keys else (kind, tuple(keys))


def _thing(key: str, kind: str, some: Sequence[Piece], object_key: str | None, file: Path | None,
           count: int, cut: bool = False, made: float = 0.0) -> MadeThing | None:
    """cut: a film made from `count` pieces of one recording."""
    times = [p.time for p in some if p.time is not None]
    if not times:
        return None
    first, last = min(times), max(times)
    name = backend.body_name(object_key) or ""
    what = {"derotated": "derotated and stacked", "mosaic": "a mosaic", "colour": "one colour picture",
            "film": "an animation"}[kind]
    parts = "tiles" if kind == "mosaic" else "recordings"
    lines = [f"From {count} {parts}, {backend.hm(first)} – {backend.hm(last)} UTC"]
    if cut:
        lines = [f"From one recording, cut into {count} pieces, {backend.hm(first)} UTC"]
    if file is not None:
        lines.append(file.name)
    lines.append("Click to play it" if kind == "film" else "Click to see it")
    return MadeThing(key, kind, first, last, f"{name}: {what}" if name else what.capitalize(), tuple(lines), file,
                     tuple(p.key for p in some), made)


def _at_times(pieces: Sequence[Piece], names: Sequence[str]) -> list[Piece]:
    """The recordings a film says it was made from: it names them by their time of day ("21:39:20")."""
    out = []
    for name in names:
        try:
            h, m, s = (int(x) for x in name.split(":"))
        except ValueError:
            continue
        at = 3600 * h + 60 * m + s
        near = [(abs((p.time % 86400) - at), k) for k, p in enumerate(pieces) if p.time is not None]
        if near and min(near)[0] <= 90:
            out.append(pieces[min(near)[1]])
    return list({p.key: p for p in out}.values())


def _signature(where: Path, stem: str, keep: Sequence[str], named) -> tuple:
    """What a save writes, to see that the same is asked for again."""
    return str(where), stem, tuple(sorted({"picture" if k == "png16" else k for k in keep})), named


def _named(job: Job, title: str) -> Job:
    """The same job, but its texts begin with whose turn it is."""
    return Job(lambda at, text: job.step(at, f"{title}: {text}" if text else title))


def _same_measuring(a: StackSettings, b: StackSettings) -> bool:
    """The frames need not be measured again: only settings changed that do not matter for it."""
    return all(getattr(a, k) == getattr(b, k) for k in ("surface", "patch", "use_flat", "use_dark"))

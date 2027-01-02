"""N4 and N5: the plan carried out with nobody watching.

    report = run_plan(plan, job, on_event=print)

* One failed file does not stop the rest; its reason is kept in plain words.
* Every finished work is remembered beside the results (state.py). After a crash, a restart or `job.stop()` the same call goes
  on where it was; a work that was broken off is begun again.
* The best recording of each object comes first. The settings found by themselves on it (sharpening, blur, colour balance,
  black, white, gamma) are then used for all the others, so that they can be compared.
* Works that need the stacks of others take them from the project files; when those are not to be kept, from `stacked/.work`,
  which is emptied at the end.
* What was made earlier with other settings, or is wanted again (`Options.again`), is made again: sharpened from its stack
  when that is still right, else stacked. The new files take the place of the old ones only when they are complete, and only
  of those that the batch wrote and nobody has changed since (state.py).

`on_event` is called in the thread of `run_plan`, for everything worth a line. In between, the rows and pieces of the plan
itself tell how far it is (`Row.progress()`, `Piece.state`), and `job` gets the progress of the whole."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..files import put, remove
from ..io.save import below, full_text, is_full
from ..jobs import Job, Stopped
from ..io.singles import Singles
from ..long import SAID, derotated, told
from ..model import FinishSettings, Stack
from ..pipeline import ENDS
from ..finish import ai
from ..core import gpu, impact
from . import judge
from .items import plural, utc_hm
from .plan import HAND as IN_WINDOW
from .plan import (PIECES, SPARE, WORK, Piece, Plan, Row, _pieces_in, bytes_on_the_way, free_bytes, recipe_of, size_text, stacking_of,
                   time_text)
from .speed import AGAIN, CARD, Speeds
from .state import PROJECT, QUICK_S, BusyError, State, again_units, look_up, wanted, wants_of

log = logging.getLogger(__name__)

THREADS_ENV = "PLANETARY_STACKER_THREADS"  # read by the core before each pass over the frames
SHORTEST_S = 1.0  # an animation lasts at least so long, from the first picture to the last
PAUSE_MAX_S = 1.0  # while a recording is made: as long a pause as the work before it took, at most this


class CannotError(Exception):
    """Why a piece of work cannot be made, in plain words."""


@dataclass
class Event:
    """Something worth telling. `str(event)` is the line for the message list."""

    kind: str  # "start" | "done" | "before" (made in an earlier run) | "failed" | "left out" | "note" | "stopped" | "end"
    text: str
    piece: Piece | None = None
    row: Row | None = None
    at: float = 0.0  # 0..1 of the whole plan
    left_s: float = 0.0  # seconds still to go, estimated

    def __str__(self) -> str:
        return self.text


def _shared(asked: FinishSettings, found: FinishSettings) -> FinishSettings:
    """What pictures of one look have in common: colours, tone and strength, as found on the best of them. What is black, what is
    white and how blurred it is belongs to each picture itself (unless it was asked for): clouds make one planet half as bright on
    a brighter sky, and the air blurs one more than another."""
    return replace(found, black=asked.black, white=asked.white, psf_fwhm=asked.psf_fwhm)


@dataclass
class Report:
    """What came of it."""

    plan: Plan
    made: list[Piece] = field(default_factory=list)  # in this run
    again: list[Piece] = field(default_factory=list)  # ... of them: made earlier too, and now again
    before: list[Piece] = field(default_factory=list)  # in an earlier one
    failed: list[Piece] = field(default_factory=list)  # `piece.problem` says why
    left_out: list[Piece] = field(default_factory=list)  # because what they need failed
    stopped: bool = False  # by the user
    halted: str = ""  # why the whole was given up (the disk is full or gone, another program works here)
    away: bool = False  # ... because the disk is gone: it may come back
    seconds: float = 0.0
    page: Path | None = None  # the night report

    @property
    def files(self) -> list[Path]:
        return [f for p in self.made for f in p.files.values()]

    def as_text(self, short: bool = False) -> str:
        """short: without the lines about each failed piece, which were told when they failed."""
        works = plural(len(self.made), "piece of work", "pieces of work")
        again = f" ({len(self.again)} of them made again)" if self.again else ""
        n = [f"{works} finished in {time_text(self.seconds)}{again}" if self.made else "nothing new was made"]
        n += [f"{plural(len(self.before), 'was', 'were')} finished before"] if self.before else []
        n += [f"{len(self.failed)} failed"] if self.failed else []
        n += [f"{len(self.left_out)} left out"] if self.left_out else []
        out = [("Stopped: " if self.stopped else "") + ", ".join(n) + (". The next run goes on from here" if self.stopped
                                                                         else "")]
        out += [self.halted] if self.halted else []
        out += [f"  ! {p.title}: {p.problem}" for p in self.failed + self.left_out] if not short else []
        out += [f"The night report: {self.page}"] if self.page else []
        return "\n".join(out)


def run_plan(plan: Plan, job: Job | None = None, on_event: Callable[[Event], None] | None = None, store=None,
             speeds: Speeds | None = None, recording_now: Callable[[], bool] | None = None) -> Report:
    """Never raises for a file that fails, nor when it is stopped: the report says so. store: the user's recipes
    (finish.recipe.Store). recording_now: tells whether the computer is needed for a recording; None: found out by itself when
    `options.slow_down` is on."""
    return _Run(plan, job or Job(), on_event, store, speeds or Speeds(), recording_now).run()


class _Run:
    def __init__(self, plan: Plan, job: Job, on_event, store, speeds: Speeds, recording_now) -> None:
        self.plan, self.job, self.on_event, self.store, self.speeds = plan, job, on_event, store, speeds
        self.report = Report(plan)
        self.pieces = [p for p in plan.pieces if not p.waits]
        self.row_of = {id(p): r for r in plan.rows for p in r.pieces}
        self.states: dict[Path, State] = {}
        self.again: set[int] = set()  # made earlier, and now with more in it
        self.how = plan.options.again  # what is finished is wanted again: "sharpen" | "stack"
        self.wants: dict = {}  # what each piece would be made as (state.Want), by its id
        self.at = 0.0  # 0..1 of the whole, in time: what is left is estimated anew with each piece, as the speed is learnt
        if recording_now is None and plan.options.slow_down:
            from .watch import Recorder
            recording_now = Recorder(plan.night.folder)
        self.pacer = _Pacer(recording_now)

    # -- the whole ---------------------------------------------------------------------------------
    def run(self) -> Report:
        t0, r = time.perf_counter(), self.report
        try:
            self._sort_out()
            self._best_first()
            for p in self.pieces:
                if not p.ended or self._out_of_date(p):
                    self._one(p)
        except Stopped:
            r.stopped = True
        except _Halt as e:
            r.halted, r.away = str(e), e.away
        finally:
            self.plan.options.again = ""  # (it is noted beside the results: who watches the folder plans again and again)
            with contextlib.suppress(OSError):
                self._clear_work()
            for s in self.states.values():
                with contextlib.suppress(OSError):
                    s.close()
        r.seconds = time.perf_counter() - t0
        if self.plan.options.page and (r.made or r.before) and not r.stopped and not r.away:
            self._page()
        if not r.stopped:
            with contextlib.suppress(Stopped):
                self.job.step(1.0, "Done")
        self._tell("end", r.as_text(short=True))  # (one line for a stop, and for what ended it all)
        return r

    def _sort_out(self) -> None:
        """What is there already, looked at again: the plan may be hours old."""
        needed: set[int] = set()
        cut: set[int] = set()  # needed with its pieces
        self.wants = wants_of(self.pieces, self.plan.options, self.store)
        for p in self.pieces:  # (each folder's list is asked about what a piece is made from, too)
            self._state(p)
        if self.how:
            self._ask_again()
        for p in reversed(self.pieces):
            if p.state != "waiting":
                p.state = "waiting"
                p.problem = ""
            try:
                state = self._state(p)
                if look_up(self.states, self.wants, p, self.plan.night.results, id(p) in needed, id(p) in cut, self.how):
                    self.report.before.insert(0, p)
                    if p.stays:  # (asked for once, not at every run from now on)
                        state.ask_again(self.wants[id(p)].key, "")
                    continue
            except OSError as e:
                if gone := self._away(p):
                    raise _Halt(gone, away=True) from e
                self._failed(p, e)
                continue
            if p.lacks or p.source is not None:
                continue
            needed |= {id(q) for q in p.needs}
            cut |= {id(q) for q in p.needs if p.what == "pieces"}
        for s in self.states.values() if self.how else ():
            s.save()
        if self.report.before:
            were = plural(len(self.report.before), "piece of work was", "pieces of work were")
            self._tell("before", f"{were} finished in an earlier run")
        for line in self.plan.what_happens():
            if "made again" in line:
                self._tell("note", line)

    def _ask_again(self) -> None:
        """Noted beside the results before anything is made: a run that is stopped goes on with it the next time."""
        for p in self.pieces:
            if (want := self.wants.get(id(p))) is not None:
                self._state(p).ask_again(want.key, self.how, p.look)

    def _best_first(self) -> None:
        """The look is found on the first of the pictures that share it. Where nothing tells which recording is the best (files
        of other programs), a few frames of each are looked at."""
        for r in self.plan.rows:
            groups: dict[str, list[Piece]] = {}
            for p in r.pieces:
                if p.what == "picture" and p.look and p.on and not p.waits:
                    groups.setdefault(p.look, []).append(p)
            for look, some in groups.items():
                items = [p.sources[0] for p in some]
                if len(some) < 2 or any(p.ended for p in some) or any(i.seeing or i.curve for i in items):
                    continue
                if self._state(some[0]).look(look, recipe_of(items[0], self.store)) is not None:
                    continue
                for i in items:
                    self.job.step(0.0, f"{r.name}: looking for the best recording")
                    if i.sharp is None:
                        with contextlib.suppress(OSError, ValueError):  # (its own turn will tell what is wrong with it)
                            i.sharp = judge.peek(i.path)
                best = next(p for p in some if p.sources[0] is judge.rank(items)[0])
                for pieces in (r.pieces, self.pieces):
                    pieces.insert(min(pieces.index(p) for p in some), pieces.pop(pieces.index(best)))
                self._tell("note", f"The best recording of {r.name} seems to be {best.sources[0].path.name}: it is made first",
                           best)

    def _out_of_date(self, p: Piece) -> bool:
        """Made in an earlier run without a picture that failed then and is there now, or from one that has just been made
        again."""
        if p.state != "before" or not any(q.state == "done" and q.project and (q.stem in p.without or id(q) in self.again)
                                          for q in p.needs):
            return False
        if any(q.project is None or not q.project.exists() for q in p.needs if q.stem not in p.without):
            return False  # (the others were not kept: the older one with fewer in it stays)
        self.again.add(id(p))
        self.report.before.remove(p)
        p.files, p.there, p.lacks, p.notes, p.derotated, p.impacts = {}, {}, (), [], False, []
        return True

    def _state(self, p: Piece) -> State:
        if p.folder not in self.states:
            s = State(p.folder)
            try:
                s.open()
            except BusyError as e:
                raise _Halt(str(e)) from e
            except OSError as e:
                gone = self._away(p)
                raise _Halt(gone or f"The results cannot be written to {p.folder} ({e.strerror or e}). Choose another folder "
                                    f"for them", away=bool(gone)) from e
            self.states[p.folder] = s
        return self.states[p.folder]

    # -- one piece ---------------------------------------------------------------------------------
    def _one(self, p: Piece) -> None:
        self.job.step(self.at, p.title)
        why = self._cannot(p)
        if why:
            p.state, p.problem = "left out", why
            self.report.left_out.append(p)
            self._tell("left out", f"{p.title}: left out. {why}", p)
            return
        self._room_for(p)
        state = self._state(p)
        p.state = "running"
        p.without = [q.stem for q in p.needs if q.project is None and not p.lacks and p.source is None]
        again = DONE_AGAIN.get(p.how, "")
        self._tell("start", p.title, p)
        t0, card = time.perf_counter(), (gpu.made, gpu.refused)
        rest = sum(self._takes(q) for q in self.pieces if q is p or not q.ended)
        start, self.at = self.at, min(1.0, self.at + (1 - self.at) * self._takes(p) / max(rest, 1e-9))
        part = self.job.part(start, self.at)
        try:
            want = wanted(p, self.plan.options, self.store)
            state.begin(want.key, p)
            with self.pacer.threads():
                work = (self._from_its_stack if p.lacks else self._sharpen_again if p.source is not None else
                        getattr(self, f"_{p.what}"))
                work(p, self.pacer.job(part, p.title), state, want.key)
            took = time.perf_counter() - t0
            sharpened = p.source is not None
            if not p.lacks and not sharpened:  # (else how long the stacking took stays noted)
                p.took = took
            self._replace(p, state)
            state.finish(want, p, p.project)
        except (Stopped, KeyboardInterrupt):  # (Ctrl + C on the command line)
            p.state = "waiting"
            with contextlib.suppress(OSError):
                state.broken_off()
            raise
        except Exception as e:  # noqa: BLE001  (whatever it is, the others are still made)
            with contextlib.suppress(OSError):
                state.broken_off()
            if below(e) is not None and (gone := self._away(p)):
                p.state = "waiting"  # (it is not the recording's fault)
                raise _Halt(gone, away=True) from e
            self._failed(p, e)
            if is_full(e):
                raise _Halt(f"{full_text(p.folder)}. What is finished stays") from e
            return
        p.state = "done"
        self.report.made.append(p)
        if p.why:
            self.report.again.append(p)
        by_card = gpu.made > card[0] and gpu.refused == card[1]
        if by_card or gpu.refused > card[1]:
            self.speeds.card(by_card)
        if sharpened and not self.pacer.slowed:
            self.speeds.learn(AGAIN, again_units(p, self.store), took)
        elif not self.pacer.slowed and not p.lacks:
            self.speeds.learn(p.work + (CARD if by_card else ""), p.units, p.took)
        said = [t for t in p.notes if isinstance(t, judge.Problem)] or (p.notes[:1] if p.what != "picture" else told(p.notes))
        said = [impact.told(e) for e in p.impacts] + said
        head = ", ".join(t for t in (p.title, again, judge_text(p)) if t)
        self._tell("done", ". ".join([f"{head} ({took:.0f} s)", *said]), p)

    def _takes(self, p: Piece) -> float:
        if p.lacks:
            return QUICK_S
        if p.source is not None:
            return self.speeds.seconds(AGAIN, again_units(p, self.store))
        return self.speeds.seconds(self.speeds.name(p.work, p.units, p.passes), p.units)

    def _replace(self, p: Piece, state: State) -> None:
        """The new files, which are complete now, take the place of those from the earlier run that the batch wrote and nobody
        has changed since. What is not made of them any more is deleted. A file that cannot be replaced, as another program
        has it open, stays, and the new one beside it."""
        if not p.old:
            return
        folders = set()
        for kind, new in list(p.files.items()):
            old = p.old.get(kind)
            if old is None or old == new or not state.ours(p.old_key, kind, old):
                continue
            folders |= {old.parent, new.parent}
            try:
                if _same_name(old, new):
                    for end in ("", ".json"):  # (beside an animation: what is worth knowing about it)
                        if (new.with_name(new.name + end)).exists():
                            put(new.with_name(new.name + end), old.with_name(old.name + end))
                    p.files[kind] = old
                    p.project = old if p.project == new else p.project
                else:
                    _delete(old)
            except OSError as e:
                p.notes.append(f"{old.name} could not be replaced ({in_words(e)}): the new one is {new.name}")
        for kind, old in p.old.items():
            if kind not in p.files and state.ours(p.old_key, kind, old):
                folders.add(old.parent)
                with contextlib.suppress(OSError):
                    _delete(old)
        for folder in folders - {p.folder}:  # (of the pictures of the pieces)
            with contextlib.suppress(OSError):
                folder.rmdir()  # (only when it is empty)

    def _away(self, p: Piece) -> str:
        """Why nothing at all can be read or written any more, "" when it can."""
        night = self.plan.night.folder
        gone = night if not _there(night) else p.folder if not any(_there(d) for d in (p.folder, *p.folder.parents)) else None
        return "" if gone is None else (f"{gone} is not there any more: was the disk taken out, or the connection lost? Start "
                                        f"again when it is back: what is finished stays")

    def _failed(self, p: Piece, e: BaseException) -> None:
        p.state, p.problem = "failed", in_words(e)
        self.report.failed.append(p)
        log.log(logging.INFO if is_plain(e) else logging.ERROR, "%s failed", p.title, exc_info=e)
        self._tell("failed", f"{p.title}: failed. {p.problem}", p)

    def _cannot(self, p: Piece) -> str:
        """Why what it needs is not there, "" when it is. A few missing ones do not matter to a derotated picture or an
        animation."""
        if not p.needs or p.lacks or p.source is not None:
            return ""
        there = [q for q in p.needs if q.project is not None]
        gone = [q for q in p.needs if q.project is None]
        if p.what == "pieces":
            if gone:
                return "Its recording could not be stacked"
            if Singles.in_file(there[0].project) is None:  # (they could not be turned, or clouds went through it)
                why = next((t for t in there[0].notes if t.startswith(SAID)), "")
                return f"The recording was stacked in one go{f': {why}' if why else ''}"
            return ""
        if p.what == "colour":
            have = {q.sources[0].filter for q in there}
            missing = [f for f in "RGB" if f not in have]
            return f"There is no picture through {' and '.join(missing)}" if missing else ""
        if len(there) < 2:
            if gone:
                return f"Only {len(there)} of its {len(p.needs)} pictures could be made"
            return "It needs at least two pictures"
        return ""

    def _room_for(self, p: Piece) -> None:
        free = free_bytes(p.folder)
        if free is not None and free < p.bytes + SPARE / 5:
            raise _Halt(f"Only {size_text(free)} are free on the disk with {p.folder}. Make room and start again: what is "
                        f"finished stays")

    # -- the kinds of work ---------------------------------------------------------------------------
    def _picture(self, p: Piece, job: Job, state: State, key: str) -> None:
        from .. import pipeline
        i, recipe = p.sources[0], self._recipe(p, state)
        recipe = replace(recipe, stack=stacking_of(p, self.store))
        stack, notes = pipeline.stack_file(i.path, recipe.stack, job.part(0.0, 0.9), known=self.plan.options.known(i))
        self._finish(p, job.part(0.9, 0.99), state, key, stack, recipe, notes)
        p.impacts = [dict(e) for e in stack.info.get("impacts") or []]
        if p.impacts:  # (worth a file, whatever else is kept)
            made = pipeline.Made([i.path], stack)
            pipeline.write_impacts(made, p.folder, p.stem, job.part(0.99, 1.0))
            p.files |= made.files
            p.notes += made.notes

    def _from_its_stack(self, p: Piece, job: Job, state: State, key: str) -> None:
        """Files that are gone, or that were not kept until now: from the stack of an earlier run, which has its settings."""
        from .. import pipeline
        job.step(0.0, "Opening the stack")
        try:
            stack, recipe, head = pipeline.open_project(p.project)
        except ValueError as e:  # (one that cannot be read just now, as another program holds it, is not damaged)
            if p.what != "picture":
                raise CannotError(f"{p.project.name} is damaged. Delete it, and run the batch again") from e
            # (none of the files from then: new ones beside the damaged stack would look as if they belonged to it)
            p.there, p.lacks = {}, ()
            p.notes = [f"{p.project.name} is damaged, so the recording was stacked again. The damaged file can be deleted"]
            self._picture(p, job, state, key)
            return
        picture = pipeline.finish_stack(stack, recipe.finish, job.part(0.1, 0.8))
        made = pipeline.Made([i.path for i in p.sources], stack, picture, notes=list(p.notes))
        about = {k: head[k] for k in ("night", "notes") if k in head}
        job.step(0.8, "Saving")
        pipeline.write_results(made, recipe, p.folder, p.stem, p.lacks, about, state.wrote, _name(p))
        p.files = p.there | made.files
        p.project = made.files.get("project", p.project)

    def _sharpen_again(self, p: Piece, job: Job, state: State, key: str) -> None:
        """With the settings of now, from the stack that an earlier run or the window has kept: nothing is stacked or turned
        again."""
        from .. import pipeline
        job.step(0.0, "Opening the stack")
        try:
            stack, recipe, head = pipeline.open_project(p.source)
        except ValueError:  # (one that cannot be read just now, as another program holds it, is not damaged)
            p.notes = [f"{p.source.name} is damaged, so it was made anew. The damaged file can be deleted"]
            p.source, p.there = None, {}
            getattr(self, f"_{p.what}")(p, job, state, key)
            return
        now = replace(self._recipe(p, state), stack=recipe.stack)  # (stacked as it was)
        self._finish(p, job.part(0.1, 1.0), state, key, stack, now, _stacking_notes(head))
        p.impacts = [dict(e) for e in stack.info.get("impacts") or []] if p.what == "picture" else []
        if p.impacts:
            made = pipeline.Made([p.sources[0].path], stack)
            pipeline.write_impacts(made, p.folder, p.stem)  # (those that are there are not made again)
            p.files |= made.files

    def _pieces(self, p: Piece, job: Job, state: State, key: str) -> None:
        """A picture of each of the single stacks that a long recording was turned and added up from: finished by itself, in
        the colours of the picture made of them all."""
        from .. import pipeline
        from ..io.save import save_picture, winjupos_name
        job.step(0.0, "Opening the stack")
        project = p.needs[0].project
        stack, recipe, head = pipeline.open_project(project)
        found = FinishSettings.from_json(head["used"]) if head.get("used") else None
        look, name = pipeline.look_of_singles(recipe.finish, found), self.row_of[id(p)].name
        folder = _free_folder(p.folder / f"{project.name.removesuffix(PROJECT)}{PIECES}")
        n, files, details = len(stack.singles), {}, []
        for k, st, picture in pipeline.finish_singles(stack.singles, look, job, 1 if self.pacer.slowed else pipeline.AT_ONCE):
            tag = f"piece-{k + 1:0{max(2, len(str(n)))}d}"  # (state.PIECE_FILE; the same number as on the Derotate tab)
            stem = winjupos_name(st.time, name, tag) if st.time is not None else f"{p.needs[0].stem}-{tag}"
            files[utc_hm(st.time, True) if st.time is not None else tag] = save_picture(
                folder / f"{stem}.png", picture.image, bits=16, meta=st.meta, made=picture.settings)
            if picture.detail_arcsec and math.isfinite(picture.detail_arcsec):
                details.append(picture.detail_arcsec)
        p.files = files
        unit = "″" if stack.scale else " px"
        best = f", their finest detail {min(details):.2f}{unit} to {max(details):.2f}{unit}" if details else ""
        p.notes.append(f"{plural(len(files), 'picture')} in the folder {folder.name}{best}")

    def _derotated(self, p: Piece, job: Job, state: State, key: str) -> None:
        from ..geometry.derotate import derotate_if_it_helps
        from ..io import singles
        stacks, names, notes = [], [], []
        for q, s in self._stacks(p, job.part(0.0, 0.2)):
            if s.outline is None or s.time is None:
                notes.append(f"{q.title} is not in it: the planet's outline was not found")
            else:
                stacks.append(s)
                names.append(q.stem)
        if len(stacks) < 2:
            raise CannotError("The planet's outline was found on fewer than two of the pictures, so they cannot be turned")
        notes += _which_way(stacks, job.part(0.2, 0.3))
        joined, measured = derotate_if_it_helps(stacks, job=job.part(0.3, 0.8))
        singles.keep(joined, stacks, singles.RECORDING, names)
        if measured is not None:
            notes.insert(0, measured.sentence)
        self._finish(p, job.part(0.8, 1.0), state, key, joined, self._recipe(p, state), notes)

    def _colour(self, p: Piece, job: Job, state: State, key: str) -> None:
        from ..geometry.mono import combine_filters
        stacks, have = [], set()
        for q, s in self._stacks(p, job.part(0.0, 0.2)):
            s.meta.put("filter", q.sources[0].filter, "file")  # (the night may know it from the file's name alone)
            have.add(q.sources[0].filter)
            stacks.append(s)
        notes = _which_way(stacks, job.part(0.2, 0.3))
        joined = combine_filters(stacks, job=job.part(0.3, 0.8), sharp="L" if "L" in have else None)
        notes += joined.info.get("notes", [])
        self._finish(p, job.part(0.8, 1.0), state, key, joined, self._recipe(p, state), notes)

    def _film_settings(self, recordings: int):
        """As the Animate tab says. A film of very few recordings would be over in a blink: more pictures are made in between."""
        from ..animate.make import AnimationSettings
        s = AnimationSettings.from_window(self.plan.options)
        pictures = (recordings - 1) * (s.between + 1) + 1
        return replace(s, seconds=SHORTEST_S) if s.between and pictures < SHORTEST_S * s.fps else s

    def _animation(self, p: Piece, job: Job, state: State, key: str) -> None:
        from ..animate.make import animate_projects
        if p.cut:
            self._film_of_one(p, job, state)
            return
        there = sorted((q for q in p.needs if q.project is not None), key=lambda q: q.sources[0].start or 0.0)
        path = animate_projects([q.project for q in there], self._film_settings(len(there)), p.folder, job)
        p.files = {"animation": Path(path)}
        if len(there) < len(p.needs):
            p.notes.append(f"{len(p.needs) - len(there)} of {len(p.needs)} pictures are missing in it")

    def _film_of_one(self, p: Piece, job: Job, state: State) -> None:
        """An animation of one long recording, stacked piece by piece: as the picture made from it is stacked and finished."""
        from ..animate.make import animate_projects
        need, there = bytes_on_the_way(p, self.store), Path(tempfile.gettempdir())
        free = free_bytes(there)
        if free is not None and free < need + SPARE / 5:
            raise CannotError(f"Its pieces need {size_text(need)} for a while, but only {size_text(free)} are free in {there}, "
                              f"the folder for temporary files")
        path = Path(animate_projects(
            [i.path for i in p.sources], self._film_settings(_pieces_in(p.sources, p.cut)), p.folder, job,
            choice=stacking_of(p, self.store), look=self._finish_of_picture(p, state),
            known={i.path: self.plan.options.known(i) for i in p.sources}))
        p.files = {"animation": path}
        with contextlib.suppress(OSError, ValueError, KeyError):  # (what is worth knowing stands beside it)
            p.notes += json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))["notes"]

    def _finish_of_picture(self, p: Piece, state: State) -> FinishSettings:
        """How the picture of the same recording was finished, in this run or an earlier one."""
        from ..pipeline import read_project_head
        q = next((q for q in self.row_of[id(p)].pieces if q.what == "picture" and q.sources[0] is p.sources[0]), None)
        if q is not None and q.finish is not None:
            return q.finish
        if q is not None and q.project is not None:
            with contextlib.suppress(OSError, ValueError, KeyError):
                return FinishSettings.from_json(read_project_head(q.project)["recipe"]["finish"])
        return self._recipe(p, state).finish

    def _mosaic(self, p: Piece, job: Job, state: State, key: str) -> None:
        from ..mosaic.make import MosaicOptions, make_mosaic
        tiles = [q for q in p.needs if q.project is not None]
        files = [p.mosaic.file] if p.mosaic is not None and p.mosaic.file is not None else []
        made = make_mosaic([*files, *(q.project for q in tiles)], p.folder, _late(job, 0.8, 0.1),
                           MosaicOptions(ai=self.plan.options.ai))
        for kind in set(made.files) - set(p.keep):  # (it writes them all)
            made.files.pop(kind).unlink(missing_ok=True)
        p.files = _renamed({k: Path(f) for k, f in made.files.items()}, self._mosaic_name(p, made.stack))
        notes = [t for t in made.notes if not t.startswith("The mosaic will be ")]  # (it is there now)
        p.notes += notes[-1:] + notes[:-1]  # (how well the tiles fit is said last)
        detail = made.picture.detail_arcsec
        p.detail, p.detail_px = detail if detail and math.isfinite(detail) else None, not made.stack.scale
        gone = [q.title for q in p.needs if q.project is None]
        if gone:
            p.notes.append(f"Missing in it: {', '.join(gone)}")

    def _mosaic_name(self, p: Piece, stack: Stack) -> str:
        """As the Mosaic tab names it: by the stack's own time."""
        from ..io.save import winjupos_name
        return winjupos_name(stack.time, self.row_of[id(p)].name, "mosaic") if stack.time is not None else p.stem

    def _stacks(self, p: Piece, job: Job) -> Iterator[tuple[Piece, Stack]]:
        there = [q for q in p.needs if q.project is not None]
        for k, q in enumerate(there):
            job.step(k / len(there), "Opening the stacks")
            yield q, Stack.load(q.project)

    # -- from a stack to files --------------------------------------------------------------------------
    def _recipe(self, p: Piece, state: State):
        """The object's recipe; its finish is the look that was found on the best recording, once there is one."""
        recipe = recipe_of(p.sources[0], self.store)
        found = state.look(p.look, recipe) if p.look else None
        return replace(recipe, finish=FinishSettings.from_json(found)) if found else recipe

    def _finish(self, p: Piece, job: Job, state: State, key: str, stack: Stack, recipe, notes: list[str]) -> None:
        from .. import pipeline
        job.step(0.0, "Sharpening")
        stacked = [str(t) for t in notes]  # (for the day it is sharpened again: what there is to say about the stack)
        plain = recipe_of(p.sources[0], self.store)
        first = bool(p.look) and state.look(p.look, plain) is None and "picture" in p.keep
        if self._ai_sets(p, stack):
            # (one look for the night: on every recording the same steps away from what is found there)
            moves = state.moves(p.look) if p.look and not first else None
            picture, advice = pipeline.finish_with_ai(stack, recipe.finish, job.part(0.0, 0.7), moves)
            if first:
                state.keep_look(p.look, plain, _shared(recipe.finish, advice.start), advice.moves)
            recipe = replace(recipe, name=ai.NAME, finish=advice.settings)
            notes = [*notes, ai.told(advice.settings, stack, bool(advice.moves)), *([advice.note] if advice.note else [])]
        else:
            if self.plan.options.ai and not p.tile:
                notes = [*notes, f"{ai.can_say(stack)} Finished as the recipe says."]
            picture = pipeline.finish_stack(stack, recipe.finish, job.part(0.0, 0.7))
            if first:
                recipe = replace(recipe, finish=_shared(recipe.finish, picture.settings))
                state.keep_look(p.look, plain, recipe.finish)
        problems = [t for t in judge.look_at_stack(stack) if not any(t.kind == q.kind for i in p.sources for q in i.problems)]
        for i in p.sources if p.what == "picture" else ():
            i.problems += problems
        told = {str(t) for t in problems}
        p.notes += [*problems, *(t for t in notes if str(t) not in told), *picture.info.get("notes", [])]
        p.derotated = p.what == "picture" and derotated(stack.info)
        p.detail = picture.detail_arcsec if picture.detail_arcsec and math.isfinite(picture.detail_arcsec) else None
        p.detail_px = not stack.scale
        p.finish = recipe.finish if p.what == "picture" else None
        job.step(0.7, "Saving")
        made = pipeline.Made([i.path for i in p.sources], stack, picture, notes=list(p.notes))
        about = {"night": {"key": key, "what": p.what, "look": p.look}, "notes": list(p.notes), "stacked": stacked}
        keep = tuple(k for k in p.keep if k not in p.there)  # (its picture may be there: only the stack was needed again)
        if p.source is not None and "project" in p.old and "project" not in keep:
            keep += ("project",)  # (it says how the picture beside it was sharpened)
        if keep:
            pipeline.write_results(made, recipe, p.folder, p.stem, keep, about, state.wrote, _name(p))
        p.files = p.there | made.files
        p.project = made.files.get("project")
        # (also for those that wait for more recordings: they are made in a later run)
        if p.project is None and any(p in q.needs and not q.ended and not q.lacks for q in self.plan.pieces):
            made.files = {}
            pipeline.write_results(made, recipe, p.folder / WORK, p.stem, ("project",), about)
            p.project = made.files["project"]
        job.step(1.0)

    def _ai_sets(self, p: Piece, stack: Stack) -> bool:
        """Not for a mosaic's tiles: it is asked about the whole, once they are joined."""
        return self.plan.options.ai and not p.tile and not ai.can_say(stack)

    def _clear_work(self) -> None:
        """Stacks that were only needed on the way, once everything made from them is there."""
        waiting = {id(q) for p in self.plan.pieces if p.state not in ("done", "before", "left out") for q in p.needs}
        for p in self.pieces:
            if p.project is not None and p.project.parent.name == WORK and id(p) not in waiting:
                p.project.unlink(missing_ok=True)
                p.project = None
        needed = {p.project for p in self.pieces}
        for folder in {p.folder / WORK for p in self.pieces}:
            if not self.report.stopped and not self.report.halted:  # (those of a stopped run whose settings were changed since)
                for f in set(folder.glob(f"*{PROJECT}")) - needed:
                    f.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                folder.rmdir()  # (only when it is empty)

    # -- telling ------------------------------------------------------------------------------------------
    def _page(self) -> None:
        from .report import write_page
        try:
            self.report.page = write_page(self.plan, self.report)
        except Exception as e:  # noqa: BLE001  (the pictures are there; the page is an extra)
            log.exception("the night report")
            self._tell("note", f"The night report could not be written: {in_words(e)}")

    def _tell(self, kind: str, text: str, p: Piece | None = None) -> None:
        if self.on_event is None:
            return
        left = sum(self._takes(q) for q in self.pieces if not q.ended and q.state != "running")
        self.on_event(Event(kind, text, p, self.row_of.get(id(p)) if p else None, self.at, left))


def _name(p: Piece) -> str:
    """What its files from an earlier run are called, "" when there are none."""
    # (not after a stack in the hidden folder: the picture made with it may have got another name, beside one of the user's)
    kind = next((k for k in p.there if k in ENDS), None)
    return p.there[kind].name.removesuffix(ENDS[kind]) if kind else ""


DONE_AGAIN = {"sharpen": "sharpened again", "stack": "stacked again", "make": "made again"}  # Piece.how, for the messages


def _stacking_notes(head: dict) -> list[str]:
    """What a project file says about its stack, without what was said about sharpening it then."""
    if "stacked" in head:
        return [str(t) for t in head["stacked"]]
    then = {str(t) for t in (head.get("picture_info") or {}).get("notes", [])}  # (older versions kept one list of it all)
    return [t for t in map(str, head.get("notes", [])) if t not in then and not t.startswith("The AI ") and
            not t.endswith("Finished as the recipe says.") and t != IN_WINDOW]


def _same_name(old: Path, new: Path) -> bool:
    """Whether two files are called the same but for the _2 or _3 that the newer one got."""
    def plain(f: Path) -> str:
        return re.sub(r"_\d+(?=(-stack)?\.[^.]+$)", "", f.name)
    return plain(old) == plain(new)


def _delete(f: Path) -> None:
    """A file of the batch's own that a newer one stands for, and what was written beside it."""
    for end in ("", ".json"):
        if (one := f.with_name(f.name + end)).is_file():
            remove(one)


def _which_way(stacks: list[Stack], job: Job) -> list[str]:
    """Which way the planet turns on the picture cannot always be told from one stack (recordings of other programs). It is
    found from how the detail moves between the first and the last, and written into the outlines."""
    from ..geometry.fit import find_orientation, way_known
    if way_known(stacks):
        return []
    job.step(0.0, "Finding which way the planet turns")
    return [find_orientation(stacks).sentence]


class _Halt(Exception):
    """The rest would fail as well."""

    def __init__(self, text: str, away: bool = False) -> None:
        super().__init__(text)
        self.away = away


class _Pacer:
    """Leaves the computer to the imager while it records: fewer threads, and pauses between the pieces of the work."""

    def __init__(self, recording_now: Callable[[], bool] | None) -> None:
        self.now = recording_now
        self.slowed = False  # in the piece of work that runs

    @contextlib.contextmanager
    def threads(self):
        self.slowed = self.now is not None and self.now()
        before = os.environ.get(THREADS_ENV)
        if self.slowed:
            os.environ[THREADS_ENV] = str(max(1, (os.cpu_count() or 4) // 4))
        try:
            yield
        finally:
            if self.slowed or os.environ.get(THREADS_ENV) != before:
                if before is None:
                    os.environ.pop(THREADS_ENV, None)
                else:
                    os.environ[THREADS_ENV] = before

    def job(self, outer: Job, title: str) -> Job:
        """A job for one piece: its progress goes on to `outer`, which also stops it; while a recording is made it pauses."""
        last = time.monotonic()

        def on(done: float, text: str) -> None:
            nonlocal last
            outer.step(done, f"{title}: {text}" if text else title)
            if self.now is not None and self.now():
                self.slowed = True
                end = time.monotonic() + min(PAUSE_MAX_S, time.monotonic() - last)
                while (left := end - time.monotonic()) > 0:
                    time.sleep(min(0.2, left))
                    outer.step(done)
            last = time.monotonic()

        inner = Job(on)
        inner._stop = outer._stop  # (for work that asks `job.stopped`; as Job.part does)
        return inner


# --- words --------------------------------------------------------------------------------------------------------------------


def judge_text(p: Piece) -> str:
    if not p.detail:
        return ""
    return f"detail to {p.detail:.1f} px" if p.detail_px else f"detail to {p.detail:.2f}″"


def _there(folder: Path) -> bool:
    try:
        os.stat(folder)
        return True
    except OSError:
        return False


def _late(outer: Job, at: float, to: float) -> Job:
    """A job for work that says it is `at` when it has only done `to` of its time: joining tiles that are stacked already
    begins at 80 % of the mosaic's own count."""
    def on(done: float, text: str) -> None:
        outer.step(done * to / at if done < at else to + (done - at) * (1 - to) / (1 - at), text or None)

    inner = Job(on)
    inner._stop = outer._stop
    return inner


def _free_folder(folder: Path) -> Path:
    """The folder, or the one with _2, _3... that nothing is in yet."""
    k, free = 1, folder
    while free.exists() and (not free.is_dir() or any(free.iterdir())):
        k += 1
        free = folder.with_name(f"{folder.name}_{k}")
    return free


def _renamed(files: dict[str, Path], stem: str) -> dict[str, Path]:
    """The files of one piece of work under another name, the same for all of them; never over a file that is there."""
    from ..pipeline import PROJECT, free_stem
    ends = {"picture": ".png", "stack": "-stack.tif", "project": PROJECT}
    if not files or any(k not in ends or not f.name.endswith(ends[k]) for k, f in files.items()):
        return files
    folder = next(iter(files.values())).parent
    if all(f.name == stem + ends[k] for k, f in files.items()):
        return files
    stem = free_stem(folder, stem)
    return {k: f.rename(folder / (stem + ends[k])) for k, f in files.items()}


def is_plain(e: BaseException) -> bool:
    """The other parts' own errors, and ValueErrors, are written for the user."""
    return isinstance(e, (OSError, MemoryError, ValueError)) or (type(e).__module__.startswith("planetary_stacker")
                                                                 and type(e).__name__.endswith("Error"))


def in_words(e: BaseException) -> str:
    """An error as the user should read it: what happened, and what to do."""
    if isinstance(e, MemoryError):
        return "There is not enough memory. Close other programs, or enlarge less"
    if isinstance(e, PermissionError):
        return f"No permission to read or write {e.filename or 'a file'}. Is it open in another program?"
    if isinstance(e, FileNotFoundError):
        return f"{e.filename or 'A file'} is not there any more. Was it moved, or the disk taken out?"
    if is_full(e):
        return str(e) if "is full" in str(e) else full_text()
    if isinstance(e, OSError):
        return e.strerror or str(e)
    if isinstance(e, ImportError):
        return f"This part of the program is not there yet ({e.name or e})"
    if is_plain(e):
        return str(e)
    return f"An error inside the program ({type(e).__name__}: {e})"

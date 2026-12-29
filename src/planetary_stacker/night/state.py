"""What the batch has finished, remembered beside the results: after a crash, a restart or a second run nothing is done twice.

One small file in each results folder, `planetary-stacker-night.json`. A work is known by `pipeline.work_key`: the same files
with the same settings and the same program version."""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..files import put
from ..io import singles
from ..long import derotated_in, turned
from ..model import FinishSettings, StackSettings
from ..pipeline import ENDS, KEEP
from .items import DARK, FLAT
from .plan import PIECES, WORK, Piece, Plan, recipe_of, stacking_of

log = logging.getLogger(__name__)

FILE = "planetary-stacker-night.json"
LOCK = "planetary-stacker-night.lock"
QUICK_S = 3.0  # to write a file again from a stack that is there
ALONE = ("picture", "derotated", "colour")  # works whose files are each written from the same stack
PROJECT = ".stacker"
PIECE_FILE = re.compile(r"-piece-(\d+)(?:_\d+)?\.png$")  # the picture of one piece of a recording
SAVING = re.compile(r"\.(.+)\.\d+-\d+\.part")  # io.save.write_new: ".<the file's name>.<process>-<thread>.part"


class BusyError(Exception):
    """Another Planetary Stacker works in this folder; the text says so."""


def key_of(p: Piece, options, store=None) -> str:
    """Raises OSError when a recording is gone. What is made from stacks goes on without that one. The flats and darks of the
    recordings and what the user said about them count as well."""
    from ..pipeline import work_key
    r, stacking = recipe_of(p.sources[0], store), stacking_of(p, store)
    files = [i.path for i in p.sources if not p.needs or i.path.exists()]
    use = [k for k, on in ((FLAT, stacking.use_flat), (DARK, stacking.use_dark)) if on]
    files += {i.uses[k] for i in p.sources for k in use if k in i.uses and i.uses[k].exists()}
    # (of a picture any file can be made later from its stack: which ones are kept makes it no other work)
    keep = sorted(KEEP if p.what in ALONE else p.keep)
    settings = {"what": p.what, "stack": _settled(p, stacking).to_json(), "finish": r.finish.to_json(), "keep": keep,
                "same look": options.same_look if p.look else "each"}
    if options.ai:
        settings["ai"] = True
    if p.what == "animation":
        cutting = () if p.cut else ("anim_piece", "anim_every")  # (they say nothing about one made from finished stacks)
        settings["animation"] = {k: v for k, v in asdict(options).items() if k.startswith("anim_") and k not in cutting}
    said = {i.path.name: d for i in p.sources if (d := {k: v for k, v in (options.said.get(i.path) or {}).items()
                                                        if v is not None})}
    return work_key(files, {**settings, "said": said} if said else settings)


def _settled(p: Piece, stacking):
    """How its recordings are stacked, with "auto" said plainly: a short recording is the same work as with "off"."""
    from ..long import pieces_for, settled
    if p.cut:  # (its pieces are too short for the planet to turn in them)
        return replace(stacking, derotate="off")
    return settled(stacking, max(pieces_for(i.meta, i.object, i.seconds, i.mid) for i in p.sources))


def recipe_mark(recipe) -> str:
    from ..long import settled  # (how long recordings are stacked changes nothing about the look)
    return hashlib.sha256(json.dumps([settled(recipe.stack, 1).to_json(), recipe.finish.to_json()],
                                     sort_keys=True).encode()).hexdigest()[:12]


class State:
    """The file of one results folder. `open` it before writing: that keeps a second program out and tidies up after a crash."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.made: dict[str, dict] = {}
        self.looks: dict[str, dict] = {}
        self.working: dict | None = None
        self._lock = None
        self.read()

    def read(self) -> None:
        try:
            d = json.loads((self.folder / FILE).read_text(encoding="utf-8"))
            self.made, self.looks, self.working = dict(d["made"]), dict(d["looks"]), d.get("working")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("%s cannot be read, so its works are done again: %s", self.folder / FILE, e)

    def save(self) -> None:
        part = self.folder / (FILE + ".part")
        part.write_text(json.dumps({"program": "Planetary Stacker", "made": self.made, "looks": self.looks,
                                    "working": self.working},
                                   indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        put(part, self.folder / FILE)

    # -- one program at a time -----------------------------------------------------------------
    def open(self) -> None:
        if self._lock is not None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        while self._lock is None:
            f = open(self.folder / LOCK, "a+b")  # noqa: SIM115  (held until close; the system lets go when the program dies)
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                f.close()
                raise BusyError(f"Another Planetary Stacker is working in {self.folder}. Wait until it has finished, or stop "
                                f"it") from e
            if _is_the_file(f, self.folder / LOCK):
                self._lock = f
            else:  # (the program before us deleted it between our opening and our locking it: a new one is needed)
                f.close()
        self.read()
        if self.working is not None:  # the last run ended in the middle of this
            self.tidy()
            self.working = None
            self.save()

    def close(self) -> None:
        if self._lock is not None:
            # Windows deletes no file that is open, and none that another program has opened since. Elsewhere it is deleted
            # while it is still ours: who has opened it by then finds out that it is gone, and makes a new one (`open`)
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    (self.folder / LOCK).unlink()
            self._lock.close()
            self._lock = None
            if os.name == "nt":
                with contextlib.suppress(OSError):
                    (self.folder / LOCK).unlink()

    # -- one piece of work -----------------------------------------------------------------------
    def begin(self, key: str, p: Piece) -> None:
        self.working = {"key": key, "title": p.title, "stem": p.stem, "what": p.what, "since": time.time()}
        self.save()

    def wrote(self, path: Path) -> None:
        """A file of this work is there: if the work is broken off now, it may be deleted."""
        if self.working is not None:
            self.working.setdefault("files", []).append(self._name(path))
            self.save()

    def tidy(self) -> None:
        """Deletes the half-written files of the work that was broken off: `.part` in the name, begun since then, and named as
        ours are. Also the finished files of a work that was killed while it saved, before its last file was there: a picture
        without its project file, which would be made a second time beside it. Only those that the work itself has noted: the
        user may have made pictures of the same recording since then."""
        w = self.working or {}
        stem, what = w.get("stem"), w.get("what")
        if not stem:
            return
        self._adopt(w)
        since = w.get("since", 0) - 5
        kept = {self.folder / f for rec in self.made.values() for f in [*(rec.get("files") or {}).values(), rec.get("project")]
                if f}
        if what == "pieces":
            self._tidy_pieces(stem, since, kept)
            return
        wrote = set(w.get("files") or [])
        for folder in (self.folder, self.folder / WORK):
            ends = (".png", "-stack.tif", *([PROJECT] if folder.name == WORK else []))
            for f in folder.iterdir() if folder.is_dir() else ():
                name = f.name
                saving = SAVING.fullmatch(name)  # (io.save's own half file; the imager's .recording-….ser.part is none)
                name = saving[1] if saving else name
                half = bool(saving) or name.endswith(".part") or Path(name).stem.endswith(".part")  # (videos: film.part.mp4)
                # (those choose their names)
                ours = name.startswith(stem) or (what in ("animation", "mosaic") and what in name)
                end = next((e for e in ends if name.endswith(e)), "")
                whole = (not half and end and re.fullmatch(re.escape(stem) + r"(_\d+)?", name[:-len(end)]) and f not in kept
                         and (folder.name == WORK or self._name(f) in wrote
                              and not (folder / (name[:-len(end)] + PROJECT)).exists()))
                with contextlib.suppress(OSError):
                    if (half or whole) and ours and not name.startswith(".") and f.is_file() and f.stat().st_mtime > since:
                        f.unlink()

    def _tidy_pieces(self, stem: str, since: float, kept: set[Path]) -> None:
        """Some of the pictures were written when it was broken off: they are all made again."""
        name = re.compile(re.escape(stem.removesuffix(PIECES)) + rf"(_\d+)?{PIECES}(_\d+)?")
        for d in self.folder.iterdir() if self.folder.is_dir() else ():
            if not name.fullmatch(d.name) or not d.is_dir():
                continue
            with contextlib.suppress(OSError):
                for f in d.iterdir():
                    ours = PIECE_FILE.search(f.name) or SAVING.fullmatch(f.name)
                    if ours and f not in kept and f.is_file() and f.stat().st_mtime > since:
                        f.unlink()
                d.rmdir()  # (only when it is empty)

    def _adopt(self, w: dict) -> None:
        """The work was killed after its last file was written and before that was noted here: it is finished."""
        from ..pipeline import read_project_head
        rec = self.made.get(w.get("key")) or {}
        for name in w.get("files") or ():  # (written from the stack of an earlier run: they belong to that work)
            for kind, end in ENDS.items():
                if name.endswith(end) and rec.get("project") == name.removesuffix(end) + PROJECT and (self.folder / name).exists():
                    rec["files"][kind] = name
        for f in sorted(self.folder.glob(f"{glob.escape(w['stem'])}*{PROJECT}")) if w.get("key") else ():
            try:
                head = read_project_head(f)
                if (head.get("night") or {}).get("key") != w["key"] or f.stat().st_mtime <= w.get("since", 0) - 5:
                    continue
            except Exception:  # noqa: BLE001, S112  (not ours, or damaged)
                continue
            base = f.name[:-len(PROJECT)]
            files = {"picture": f.with_name(base + ".png"), "stack": f.with_name(base + "-stack.tif"), "project": f}
            self.made[w["key"]] = {
                "what": w.get("what"), "title": w.get("title"), "sources": [str(n) for n in head.get("sources", [])],
                "files": {k: self._name(v) for k, v in files.items() if v.exists()}, "project": self._name(f),
                "made": head.get("made"), "seconds": 0.0, "notes": list(head.get("notes", [])), "detail": None,
                "detail_px": False, "without": []}
            return

    def broken_off(self) -> None:
        self.tidy()
        self.working = None
        self.save()

    def finish(self, key: str, p: Piece, project: Path | None) -> None:
        self.made[key] = {
            "what": p.what, "title": p.title, "sources": [i.path.name for i in p.sources],
            "files": {k: self._name(f) for k, f in p.files.items()}, "project": self._name(project) if project else None,
            "made": time.time(), "seconds": round(p.took, 1), "notes": p.notes, "detail": p.detail, "detail_px": p.detail_px,
            "derotated": p.derotated, **({"impacts": p.impacts} if p.impacts else {}),
            "without": p.without, **({"finish": p.finish.to_json()} if p.finish is not None else {})}
        self.working = None
        self.save()

    def _name(self, f: Path) -> str:
        try:
            return f.relative_to(self.folder).as_posix()
        except ValueError:
            return str(f)

    def take(self, key: str, p: Piece, need_project: bool, need_pieces: bool = False) -> bool:
        """Whether it was made earlier and is still there; then `p` gets what is known about it. need_pieces: its project must
        have the single stacks of the pieces in it; older versions did not keep them. When only some of its files are missing,
        `p.there` gets the others, and `p.lacks` what can be made from its stack."""
        p.there, p.lacks = {}, ()
        rec = self.made.get(key)
        if rec is None:
            return False
        files = {k: self.folder / f for k, f in rec.get("files", {}).items()}
        there = {k: f for k, f in files.items() if f.exists()}
        project = self.folder / rec["project"] if rec.get("project") else None
        stacked = project is not None and project.exists()
        # what was never kept, or the picture itself: who has deleted a stack does not want it back
        lacks = tuple(k for k in p.keep if k not in files or k == "picture" and k not in there) if p.what in ALONE else ()
        if need_pieces and singles.lost(project) or files and not there and not (lacks and stacked):
            return False
        if lacks and rec.get("without"):  # (made without a picture that failed then: that one may be there now)
            return False
        if need_project and not stacked or lacks and not stacked:
            p.there = there if p.what in ALONE else {}
            return False
        self._known(p, rec, there, project)
        if lacks:
            p.there, p.lacks = there, lacks
            return False
        p.state = "before"
        return True

    @staticmethod
    def _known(p: Piece, rec: dict, there: dict[str, Path], project: Path | None) -> None:
        p.files, p.project = there, project
        p.notes, p.detail, p.detail_px = list(rec.get("notes", [])), rec.get("detail"), bool(rec.get("detail_px"))
        p.derotated = bool(rec["derotated"] if "derotated" in rec else  # (older versions did not write it down)
                           p.what == "picture" and (turned(p.notes) or derotated_in(project)))
        p.impacts = [dict(e) for e in rec.get("impacts") or []]
        p.took, p.without = float(rec.get("seconds") or 0.0), list(rec.get("without", []))
        p.finish = FinishSettings.from_json(rec["finish"]) if rec.get("finish") else None

    # -- one look for the night --------------------------------------------------------------------
    def look(self, name: str, recipe) -> dict | None:
        rec = self.looks.get(name)
        return rec["finish"] if rec and rec.get("recipe") == recipe_mark(recipe) else None

    def moves(self, name: str) -> dict | None:
        """How far the AI went from that look (finish/ai.py), None when it was not asked."""
        return (self.looks.get(name) or {}).get("moves")

    def keep_look(self, name: str, recipe, finish, moves: dict | None = None) -> None:
        self.looks[name] = {"recipe": recipe_mark(recipe), "finish": finish.to_json(), "found": time.time(),
                            **({} if moves is None else {"moves": moves})}
        self.save()


def by_hand(p: Piece, results, store=None) -> bool:
    """Whether this derotated picture or mosaic was made in the window: from the same recordings, stacked in the same way,
    after they were last changed. Then `p` gets its files. results: the pictures the scan has found (`Night.results`)."""
    from ..pipeline import read_project_head
    if p.what not in ("derotated", "mosaic"):
        return False

    def stacking(d: dict) -> dict:  # (which processor did it, and what a tile is stacked as, changes nothing to see)
        d = _settled(p, StackSettings.from_json(d)).to_json()
        return {k: v for k, v in d.items() if k not in ("device", "surface")}

    names = sorted(i.path.name for i in p.sources)
    for r in sorted(results, key=lambda r: -(r.made or 0.0)):
        if r.key or sorted(r.sources) != names or f"-{p.what}" not in r.path.name:
            continue
        try:
            if (r.made or 0.0) < max(i.path.stat().st_mtime for i in p.sources):
                continue
            if stacking(read_project_head(r.path)["recipe"]["stack"]) != stacking(stacking_of(p, store).to_json()):
                continue
        except Exception:  # noqa: BLE001, S112  (gone since the scan, or damaged)
            continue
        base = r.path.name[:-len(PROJECT)]
        beside = {"picture": r.path.with_name(base + ".png"), "stack": r.path.with_name(base + "-stack.tif")}
        p.files = {k: f for k, f in beside.items() if f.exists()} | {"project": r.path}
        p.project, p.state, p.notes = r.path, "before", ["Made in the window"]
        return True
    return False


def mark_finished(plan: Plan, store=None) -> None:
    """Pieces that were made in an earlier run get the state "before". From the last to the first: whether a stack is still
    needed is known only when the works made from it have been looked at."""
    states: dict[Path, State] = {}
    needed: set[int] = set()
    cut: set[int] = set()  # needed with its pieces
    for p in reversed([p for r in plan.rows for p in r.pieces]):
        if p.folder not in states:
            states[p.folder] = State(p.folder)
        try:
            done = states[p.folder].take(key_of(p, plan.options, store), p, id(p) in needed, id(p) in cut)
        except OSError:
            done = False
        done = done or by_hand(p, plan.night.results, store)
        if p.lacks and not done:
            p.seconds = QUICK_S
        elif not done and p.on and not p.waits:
            needed |= {id(q) for q in p.needs}
            cut |= {id(q) for q in p.needs if p.what == "pieces"}


def _is_the_file(f, path: Path) -> bool:
    """Whether the open file is still the one that lies at `path`."""
    try:
        return os.path.samestat(os.fstat(f.fileno()), os.stat(path))
    except OSError:
        return False

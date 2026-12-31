"""What the batch has finished, remembered beside the results: after a crash, a restart or a second run nothing is done twice.

One small file in each results folder, `planetary-stacker-night.json`. A work is known by `pipeline.work_key`: the same files
with the same settings and the same program version.

A work whose settings have changed since, or that the user wants again (`Options.again`), is made again: from its stack when
that is still right (`Piece.source`), else from the recordings. Its new files take the place of the old ones that the batch
wrote itself and that nobody has changed since (`State.ours`); any other file stays, and the new one gets _2 in its name."""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .. import __version__
from ..files import put
from ..io import singles
from ..long import derotated_in, turned
from ..model import FinishSettings, StackSettings
from ..pipeline import ENDS, KEEP
from .items import DARK, FLAT
from .plan import HAND as IN_WINDOW
from .plan import PIECES, WORK, Piece, Plan, recipe_of, stacking_of

log = logging.getLogger(__name__)

FILE = "planetary-stacker-night.json"
LOCK = "planetary-stacker-night.lock"
QUICK_S = 3.0  # to write a file again from a stack that is there
STACKING = 1  # raise it when stacks of older versions are no longer right: they are then made anew, not only sharpened again
SHARPEN, STACK = "sharpen", "stack"  # Options.again
ASKED = "you asked for it"  # Piece.why
NO_STACK = "no stack was kept"  # Piece.stays
ALONE = ("picture", "derotated", "colour")  # works whose files are each written from the same stack
PROJECT = ".stacker"
PIECE_FILE = re.compile(r"-piece-(\d+)(?:_\d+)?\.png$")  # the picture of one piece of a recording
SAVING = re.compile(r"\.(.+)\.\d+-\d+\.part")  # io.save.write_new: ".<the file's name>.<process>-<thread>.part"


class BusyError(Exception):
    """Another Planetary Stacker works in this folder; the text says so."""


@dataclass
class Want:
    """A piece of work as it would be made now."""

    key: str  # the same one: it need not be made again
    mark: str  # the same one: its stack is the same, and sharpening it again is enough
    settings: dict  # what the key is made of, to say what has changed


def key_of(p: Piece, options, store=None) -> str:
    return wanted(p, options, store).key


def wanted(p: Piece, options, store=None) -> Want:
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
    settings = {**settings, "said": said} if said else settings
    stacked = {"what": p.what, "stack": settings["stack"], "said": said, "stacking": STACKING,
               "files": sorted(f"{f.name}|{(st := f.stat()).st_size}|{int(st.st_mtime)}" for f in map(Path, files))}
    mark = hashlib.sha256(json.dumps(stacked, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return Want(work_key(files, settings), mark, json.loads(json.dumps(settings, sort_keys=True, default=str)))


def why_again(rec: dict, want: Want) -> str:
    """What has changed since it was made, as it stands after "made again, as ..."."""
    was, now = rec.get("settings"), want.settings
    if was is None:  # (a list of an older version does not say with what it was made)
        return "the settings or the program have changed since"
    for names, text in ((("stack",), "the stacking settings of the recipe changed"),
                        (("finish",), "the sharpening or colours of the recipe changed"),
                        (("same look", "ai"), "“Sharpening and colours” on the Batch tab changed"),
                        (("animation",), "the settings of the animation changed"),
                        (("said",), "what is typed in about the recordings changed"),
                        (("keep",), "“Keep” on the Batch tab changed")):
        if any(was.get(n) != now.get(n) for n in names):
            return text
    return "the program is newer now" if rec.get("version") != __version__ else "the recordings, flats or darks changed"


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
        self._written: dict[str, bool] = {}  # by key: whether the stack says that the batch made it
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
                if rec.get("project") == self._name(f):  # (the one from before, which was being made again)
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

    def finish(self, want: Want | str, p: Piece, project: Path | None) -> None:
        """The work is done and its files have their names. Size and time of each are noted: as long as they stay so, the
        file is the batch's own, and a later run may put a new one in its place."""
        key = want if isinstance(want, str) else want.key
        if p.old and p.old_key != key:  # (its files are those of this one now)
            self.made.pop(p.old_key, None)
        self.made[key] = {
            "what": p.what, "title": p.title, "sources": [i.path.name for i in p.sources],
            "files": {k: self._name(f) for k, f in p.files.items()}, "project": self._name(project) if project else None,
            "made": time.time(), "seconds": round(p.took, 1), "notes": p.notes, "detail": p.detail, "detail_px": p.detail_px,
            "derotated": p.derotated, **({"impacts": p.impacts} if p.impacts else {}),
            "without": p.without, **({"finish": p.finish.to_json()} if p.finish is not None else {}),
            "marks": {k: m for k, f in p.files.items() if (m := _mark(f))}, "version": __version__,
            **({} if isinstance(want, str) else {"stack": want.mark, "settings": want.settings})}
        self.working = None
        self.save()

    def ours(self, key: str, kind: str, f: Path) -> bool:
        """Whether the batch wrote this file of the work `key` and nobody has changed it since. Only then may a new one take
        its place."""
        rec = self.made.get(key) or {}
        now = _mark(f)
        if now is None:
            return False
        if "marks" in rec:
            return list(rec["marks"].get(kind) or ()) == now
        # (older versions noted no sizes: it is the batch's when its stack says so, and unchanged when it is no newer than the
        # note. What was made in the window was noted in the same way then)
        return now[1] / 1e9 <= float(rec.get("made") or 0.0) + 2 and self._wrote(key, rec)

    def _wrote(self, key: str, rec: dict) -> bool:
        from ..pipeline import read_project_head
        if not rec.get("project"):
            return True
        if key not in self._written:
            try:
                head = read_project_head(self.folder / rec["project"])
                self._written[key] = (head.get("night") or {}).get("key") == key
            except Exception:  # noqa: BLE001  (gone or damaged: nobody knows)
                self._written[key] = False
        return self._written[key]

    def ask_again(self, key: str, how: str, look: str = "") -> None:
        """The user wants this work again. It is noted, so that a run that is stopped goes on with it the next time. Its
        look is found anew."""
        if key in self.made:
            self.made[key]["again"] = how
            self.looks.pop(look, None)

    def _name(self, f: Path) -> str:
        try:
            return f.relative_to(self.folder).as_posix()
        except ValueError:
            return str(f)

    def take(self, want: Want, p: Piece, need_project: bool, need_pieces: bool = False, again: str = "",
             kept: Callable[[Piece], bool] | None = None) -> bool:
        """Whether it was made earlier and is still there; then `p` gets what is known about it. need_pieces: its project must
        have the single stacks of the pieces in it; older versions did not keep them. When only some of its files are missing,
        `p.there` gets the others, and `p.lacks` what can be made from its stack.

        Made earlier with other settings, or wanted again (again: "sharpen" | "stack"): it is not finished, and `p` says why
        (`why`), which files the new ones replace (`old`) and from which stack it can be sharpened again (`source`). kept:
        tells whether the stacks that a piece is made from are there; asked for what cannot be sharpened again by itself."""
        p.there, p.lacks, p.why, p.stays, p.source, p.old, p.old_key = {}, (), "", "", None, {}, ""
        rec = self.made.get(want.key)
        again = again or (rec or {}).get("again", "")
        if rec is not None:
            stays = self._stays(rec, p, again, need_pieces, kept)
            if stays is not None:
                p.stays = stays
                return self._as_it_is(rec, p, need_project, need_pieces)
        key, old = (want.key, rec) if rec is not None else self._earlier(p)
        if old is None:
            return False
        there = {k: f for k, f in ((k, self.folder / f) for k, f in (old.get("files") or {}).items()) if f.exists()}
        source = self._source(old, p, need_pieces, want if rec is None else None) if again != STACK else None
        if not there and source is None:  # (nothing is left of it)
            return False
        p.why, p.old_key = ASKED if again else why_again(old, want), key
        if there and all(self.ours(key, k, f) for k, f in there.items()):
            p.old = there
        if source is not None:
            p.source, p.took = source, float(old.get("seconds") or 0.0)  # (how long the stacking took stays noted)
            p.there = {k: f for k, f in p.old.items() if k == "stack"}  # (the stack for other programs is the same)
        return False

    def _stays(self, rec: dict, p: Piece, again: str, need_pieces: bool, kept) -> str | None:
        """Why a finished work stays as it is, "" when there is nothing to say about that; None: it is made again."""
        if not again:
            return ""
        if again != SHARPEN:
            return None
        if p.what in ALONE:
            if "picture" not in p.keep:  # (a mosaic's tile, or a stack that is only needed on the way)
                return ""
            return None if self._source(rec, p, need_pieces) is not None else NO_STACK
        if p.cut:
            return "an animation of one long recording is stacked, not only sharpened"
        return None if kept is None or kept(p) else "the stacks needed for it were not kept"

    def _source(self, rec: dict, p: Piece, need_pieces: bool, want: Want | None = None) -> Path | None:
        """The stack of an earlier result, when sharpening that again gives what is wanted now. want: when its settings were
        others, to see whether it would be stacked in the same way."""
        project = self.folder / rec["project"] if rec.get("project") else None
        if p.what not in ALONE or project is None or not project.exists() or need_pieces and singles.lost(project):
            return None
        if want is not None and not (rec["stack"] == want.mark if "stack" in rec else stacked_alike(project, p, want)):
            return None
        return project

    def stack_of(self, want: Want | None) -> Path | None:
        """The stack that is kept of this work."""
        rec = self.made.get(want.key) if want is not None else None
        project = self.folder / rec["project"] if rec and rec.get("project") else None
        return project if project is not None and project.exists() else None

    def _earlier(self, p: Piece) -> tuple[str, dict | None]:
        """The newest result of the same work with other settings: (its key, what is noted about it)."""
        names = sorted(i.path.name for i in p.sources)
        same = [(k, r) for k, r in self.made.items() if r.get("what") == p.what and sorted(r.get("sources") or []) == names]
        return max(same, key=lambda kr: float(kr[1].get("made") or 0.0), default=("", None))

    def _as_it_is(self, rec: dict, p: Piece, need_project: bool, need_pieces: bool) -> bool:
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
        rec = self.looks.get(name)  # (a newer version of the program may find another one)
        return rec["finish"] if rec and rec.get("recipe") == recipe_mark(recipe) and rec.get("version") == __version__ else None

    def moves(self, name: str) -> dict | None:
        """How far the AI went from that look (finish/ai.py), None when it was not asked."""
        return (self.looks.get(name) or {}).get("moves")

    def keep_look(self, name: str, recipe, finish, moves: dict | None = None) -> None:
        self.looks[name] = {"recipe": recipe_mark(recipe), "finish": finish.to_json(), "found": time.time(),
                            "version": __version__,
                            **({} if moves is None else {"moves": moves})}
        self.save()


def stacked_alike(project: Path, p: Piece, want: Want) -> bool:
    """Whether the stack in this file was made as the piece would be stacked now, after its recordings were last changed."""
    from ..pipeline import read_project_head

    def plain(d: dict) -> dict:  # (which processor did it, and what a tile is stacked as, changes nothing to see)
        return {k: v for k, v in d.items() if k not in ("device", "surface")}

    try:
        stack = want.settings["stack"]
        kinds = [k for k, on in (("flat", stack.get("use_flat")), ("dark", stack.get("use_dark"))) if on]
        used = [f for i in p.sources for f in (i.path, *(i.uses[k] for k in kinds if k in i.uses))]
        if project.stat().st_mtime < max(f.stat().st_mtime for f in used):
            return False
        was = _settled(p, StackSettings.from_json(read_project_head(project)["recipe"]["stack"])).to_json()
        return plain(was) == plain(stack)
    except Exception:  # noqa: BLE001  (gone since the scan, or damaged)
        return False


def hand_made(p: Piece, results, want: Want) -> Path | None:
    """The project file of this picture, derotated picture or mosaic as it was made and saved in the window: from the same
    recordings, stacked in the same way, after they were last changed. The newest. results: the pictures the scan has found
    (`Night.results`)."""
    if p.what not in ("picture", "derotated", "mosaic") or p.tile:
        return None
    if p.what == "picture":  # (the scan has found them for each recording, and the window adds what it saves)
        batch = {r.path: bool(r.key) for r in results}
        return next((f for f in map(Path, reversed(p.sources[0].finished))
                     if not _of_the_batch(f, batch) and stacked_alike(f, p, want)), None)
    names = sorted(i.path.name for i in p.sources)
    for r in sorted(results, key=lambda r: -(r.made or 0.0)):
        if r.key or sorted(r.sources) != names or f"-{p.what}" not in r.path.name:
            continue
        if stacked_alike(r.path, p, want):
            return r.path
    return None


def _of_the_batch(project: Path, known: dict[Path, bool]) -> bool:
    """Whether the batch made this picture. known: what the scan says of the files it has seen."""
    from ..pipeline import read_project_head
    if project in known:
        return known[project]
    try:
        return bool(read_project_head(project).get("night"))
    except Exception:  # noqa: BLE001  (gone, or damaged: it is of no use anyway)
        return True


def by_hand(p: Piece, results, want: Want | None, again: str = "", need_pieces: bool = False) -> bool:
    """Whether it was made in the window (`hand_made`): then `p` gets its files, and the batch leaves it as it is. Wanted
    again: the batch makes its own beside it, from that stack when it is to be sharpened only. need_pieces: as for
    `State.take`."""
    project = hand_made(p, results, want) if want is not None else None
    if project is None or need_pieces and singles.lost(project):
        return False
    if again:
        p.why = ASKED
        if again == SHARPEN and p.what in ALONE:
            p.source = project
        return False
    base = project.name[:-len(PROJECT)]
    beside = {"picture": project.with_name(base + ".png"), "stack": project.with_name(base + "-stack.tif")}
    p.files = {k: f for k, f in beside.items() if f.exists()} | {"project": project}
    p.project, p.state, p.notes = project, "before", [IN_WINDOW]
    p.derotated = p.what == "picture" and derotated_in(project)
    return True


def look_up(states: dict[Path, State], wants: dict[int, Want | None], p: Piece, results, need_project: bool, need_pieces: bool,
            again: str = "") -> bool:
    """Whether the piece is finished: made by an earlier run, or in the window. Else `p` says what there is of it, and whether
    it is made again (`State.take`). states: of the folders, by `Piece.folder`; wants: of the pieces, by their id. OSError: a
    recording is gone."""
    def kept(q: Piece) -> bool:  # (what a piece is made from is not stacked for sharpening it again)
        return all(n.folder in states and states[n.folder].stack_of(want) is not None or hand_made(n, results, want)
                   for n in q.needs if (want := wants.get(id(n))) is not None)

    want = wants.get(id(p))
    if want is None:
        raise FileNotFoundError(2, "A recording is not there any more", str(p.sources[0].path))
    if states[p.folder].take(want, p, need_project, need_pieces, again, kept):
        return True
    return not p.why and by_hand(p, results, want, again, need_pieces)


def wants_of(pieces, options, store) -> dict[int, Want | None]:
    """What each piece would be made as now; None for one with a recording that is gone."""
    out: dict[int, Want | None] = {}
    for p in pieces:
        try:
            out[id(p)] = wanted(p, options, store)
        except OSError:
            out[id(p)] = None
    return out


def mark_finished(plan: Plan, store=None, speeds=None) -> None:
    """Pieces that were made in an earlier run get the state "before"; those that are made again say so. From the last to the
    first: whether a stack is still needed is known only when the works made from it have been looked at."""
    from .speed import AGAIN, Speeds
    speeds = speeds or Speeds()
    every = [p for r in plan.rows for p in r.pieces]
    states = {folder: State(folder) for folder in {p.folder for p in every}}
    wants = wants_of(every, plan.options, store)
    needed: set[int] = set()
    cut: set[int] = set()  # needed with its pieces
    for p in reversed(every):
        try:  # (only what is switched on is wanted again)
            again = plan.options.again if p.on and not p.waits and plan.row_of(p).on else ""
            done = look_up(states, wants, p, plan.night.results, id(p) in needed, id(p) in cut, again)
        except OSError:
            done = False
        if p.lacks and not done:
            p.seconds = QUICK_S
        elif p.source is not None and not done:
            p.seconds = speeds.seconds(AGAIN, again_units(p, store))
        elif not done and p.on and not p.waits:
            needed |= {id(q) for q in p.needs}
            cut |= {id(q) for q in p.needs if p.what == "pieces"}


def again_units(p: Piece, store=None) -> float:
    """How much work it is to sharpen it again: the millions of numbers in its picture."""
    from .plan import _out_px
    return _out_px(p.sources[0], store) * (3 if p.what == "colour" else 1)


def _mark(f: Path) -> list[int] | None:
    """Size and time of a file, None when there is none."""
    try:
        st = f.stat()
        return [st.st_size, st.st_mtime_ns] if f.is_file() else None
    except OSError:
        return None


def _is_the_file(f, path: Path) -> bool:
    """Whether the open file is still the one that lies at `path`."""
    try:
        return os.path.samestat(os.fstat(f.fileno()), os.stat(path))
    except OSError:
        return False

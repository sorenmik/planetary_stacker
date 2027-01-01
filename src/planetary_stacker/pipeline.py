"""From recordings to finished files, with nobody watching: what the window, the command line and the batch all call.

For every picture three files are written, beside the recording in a folder called `stacked` (or where the user wants them):

    2026-12-26-2215_0-Jupiter.png          the finished picture, 16 bit
    2026-12-26-2215_0-Jupiter-stack.tif    the stack: linear, not sharpened (for other programs)
    2026-12-26-2215_0-Jupiter.stacker      everything that is needed to open the picture again and change it: the stack with its
                                           two halves, the settings, where each value came from. (A ZIP of NumPy arrays and one
                                           JSON text.)

Recordings are only read. An existing file is never replaced: see `save.free_name`.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import tempfile
import time
import zipfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import __version__
from .files import put
from .jobs import Job
from .model import FinishSettings, Picture, Stack, StackSettings, readable

PROJECT = ".stacker"
KEEP = ("project", "stack", "picture")
ENDS = {"project": PROJECT, "stack": "-stack.tif", "picture": ".png"}  # how their names end
AT_ONCE = 3  # single stacks finished at the same time: more are not faster


@dataclass
class Made:
    """What came of one piece of work."""

    sources: list[Path]
    stack: Stack | None = None
    picture: Picture | None = None
    files: dict[str, Path] = field(default_factory=dict)  # "project", "stack", "picture"
    notes: list[str] = field(default_factory=list)  # plain sentences for the user
    seconds: float = 0.0


def work_key(sources: Iterable[Path], settings: dict) -> str:
    """The same key: the same files with the same settings and the same program version, so the work need not be done again."""
    h = hashlib.sha256(__version__.encode())
    for p in sorted(Path(s) for s in sources):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return h.hexdigest()[:20]


def results_folder(recording: Path) -> Path:
    return Path(recording).parent / "stacked"


def name_of(recording: Path) -> str:
    """What its results are called: the file's name without its ending. A folder of pictures has no ending: a dot in its name
    ("2026.12.26") belongs to it."""
    recording = Path(recording)
    return recording.name if recording.is_dir() else recording.stem


# --- the steps ----------------------------------------------------------------------------------------------------------------


def stack_file(path: str | Path, settings: StackSettings, job: Job | None = None, analysis=None,
               known: dict | None = None) -> tuple[Stack, list[str]]:
    """Read, clean, judge, align and add up one recording, and find the planet's outline on the result. known: what the files do
    not say, or say wrongly, name -> (value, source): for example {"object": ("jupiter", "file"), "mid": (UTC seconds,
    "typed in"), "north_deg": (12.0, "typed in")}."""
    from .io.ready import is_ready
    from .io.recording import open_recording

    job = job or Job()
    job.step(0.0, "Reading")
    if is_ready(path):
        raise ValueError(f"{Path(path).name} is one picture, not a recording. If it is a finished stack, it can be sharpened "
                         f"as it is: open it in the window, or use the command 'finish'")
    with open_recording(path) as rec:
        tell(rec, known or {})
        return _stack(Path(path), rec, settings, job, analysis)


def tell(rec, known: dict) -> None:
    """Put into an open recording what is known about it from elsewhere. Another time for its middle moves all its frames."""
    for name, (value, source) in known.items():
        if name != "mid":
            rec.meta.put(name, value, source)
            continue
        before = rec.meta.get_value("mid")
        if rec.times is None:
            fps = rec.meta.get_value("fps") or 0.0
            rec.times = value + (np.arange(rec.n) - (rec.n - 1) / 2) * (1 / fps if fps > 0 else 0.0)
            before = value
        rec.times = rec.times + (value - before)
        for k, t in (("start", rec.times[0]), ("mid", value), ("end", rec.times[-1])):
            rec.meta.put(k, float(t), source)
        rec.meta.put("time_from", "typed in", source)


def _stack(path: Path, rec, settings: StackSettings, job: Job, analysis) -> tuple[Stack, list[str]]:
    from .core.analyse import analyse
    from .core.stacker import fit_in_memory, stack_recording

    notes = list(getattr(rec, "notes", []))
    calibration = None
    if settings.use_flat or settings.use_dark:
        from .io.calibrate import find_calibration
        calibration, why = find_calibration(path, flat=settings.use_flat, dark=settings.use_dark)
        notes += why
    used = {k: name for k in ("flat", "dark") if (name := getattr(calibration, f"{k}_file", None))}
    smeared = ""
    if settings.derotate != "frames":
        stack, why = _in_pieces(rec, settings, job.part(0.02, 0.97), calibration, analysis)
        if stack is not None:
            stack.info["calibration"] = used
            job.step(1.0)
            notes += [n for n in stack.info.get("notes", []) if n not in notes]
            return stack, impacts_told(stack) + notes + why
        if settings.derotate == "off":  # (as it was asked for)
            notes += why
        else:  # (told by `look_at`, with what else is wrong with the stack)
            smeared = ". ".join(why)
    fit_in_memory(rec, settings, 1, rec.n)  # said before the frames are measured, not after
    if analysis is None:
        analysis = analyse(rec, settings, job.part(0.02, 0.25), calibration=calibration)
    if settings.derotate == "frames":
        # the outline (centre, scale, north) can only be found on a stack: a first one without turning gives it
        first = stack_recording(rec, replace(settings, rounds=0, derotate="off", enlarge=1.0), job.part(0.25, 0.45),
                                analysis=analysis, calibration=calibration)
        place(first)
        geometry, why = _frame_geometry(first, rec)
        notes += why
        stack = stack_recording(rec, settings, job.part(0.45, 0.97), analysis=analysis, calibration=calibration,
                                geometry=geometry)
    else:
        stack = stack_recording(rec, settings, job.part(0.25, 0.97), analysis=analysis, calibration=calibration)
    stack.info["calibration"] = used
    if smeared:
        stack.info["smeared"] = smeared
    notes += [n for n in stack.info.get("notes", []) if n not in notes]  # (frames of another place, two objects ...)
    notes += place(stack)
    job.step(1.0)
    return stack, impacts_told(stack) + notes


def impacts_told(stack: Stack) -> list[str]:
    """A sentence for every possible impact that was seen in the recording (core/impact.py)."""
    from .core.impact import told
    return [told(e) for e in stack.info.get("impacts") or []]


def _in_pieces(rec, settings: StackSettings, job: Job, calibration, analysis) -> tuple[Stack | None, list[str]]:
    """A recording that is longer than its planet's rotation allows (long.py). (None, []) when it is not."""
    from . import long
    if rec.times is None or rec.n < 2 or settings.surface:
        return None, []
    body, seconds = rec.meta.get_value("object"), float(rec.times[-1] - rec.times[0])
    mid = rec.meta.get_value("mid")
    if (count := long.pieces_for(rec.meta, body, seconds, mid)) < 2:
        return None, []
    limit = long.limit_s(rec.meta, body, mid)
    if settings.derotate == "off":
        return None, [f"{long.smeared(seconds, limit)}. Turning long recordings is switched off"]
    if rec.meta.get_value("time_from") == "file's date":
        return None, [f"{long.smeared(seconds, limit)}. It could not be turned, as its date is not known: type in when it was "
                      f"recorded"]
    return long.stack_pieces(rec, settings, count, limit, job, calibration, analysis)


def place(stack: Stack) -> list[str]:
    """The planet's outline, north and scale, found on the stack and written into it. Returns what the user should know."""
    body = stack.meta.get_value("object")
    if stack.surface or body in (None, "moon", "sun") or stack.time is None:
        return []
    if stack.meta.get_value("time_from") == "file's date":  # copied files carry the day of the copy: years off, perhaps
        return ["When this was recorded is not known (only the file's date is), so the planet's position was not worked out"]
    from .geometry.fit import find_outline, size_note, take_scale
    take_scale(stack, None)  # (placed before: it is compared with what was written)
    try:
        found = find_outline(stack, body, stack.time)
    except ValueError as e:  # nothing round there: a cut-off or empty picture
        return [f"The planet's outline was not found: {e}"]
    stack.outline = found.outline
    notes = list(found.notes)
    if found.other_size and stack.scale:
        typed = stack.meta.source("scale") == "typed in"
        notes.append(size_note(body, stack.scale, found.scale, typed))
        if not typed:
            take_scale(stack, found.scale)
    elif found.scale is not None:
        # (found on this picture; "scale" in meta is that of the recording, which an enlarged stack has more pixels than)
        stack.meta.put("scale", found.scale * (stack.settings.enlarge or 1.0), "measured")
        if stack.scale is None:
            stack.scale = found.scale
    stack.info["outline"] = found.to_json()
    if stack.info.get("impacts"):
        from .core.impact import place_on
        place_on(stack)
    return notes


def _frame_geometry(first: Stack, rec):
    from .geometry.frames import geometry_for
    return geometry_for(first, rec)


def finish_stack(stack: Stack, settings: FinishSettings, job: Job | None = None) -> Picture:
    from .finish.which import finisher_for
    return finisher_for(stack).finish(settings, job)


def look_of_singles(asked: FinishSettings, found: FinishSettings | None) -> FinishSettings:
    """How the single stacks of a picture (io/singles.py) are finished: colours and tone as in the picture made of them, so that
    they can be compared. How sharp each can be, how bright it is and how blurred, is its own (unless it was asked for)."""
    if found is None:
        return asked
    return replace(found, black=asked.black, white=asked.white, psf_fwhm=asked.psf_fwhm, layers=asked.layers)


def finish_singles(some, look: FinishSettings, job: Job | None = None,
                   at_once: int = AT_ONCE) -> Iterator[tuple[int, Stack, Picture]]:
    """Each of them finished by itself, one after the other: (its number from 0, its stack, the picture). some:
    io.singles.Singles."""
    job, n = job or Job(), len(some)

    def one(k: int) -> tuple[int, Stack, Picture]:
        quiet = Job()
        quiet._stop = job._stop
        stack = some.load(k)
        return k, stack, finish_stack(stack, look, quiet)

    with ThreadPoolExecutor(max(1, at_once), thread_name_prefix="singles") as pool:
        begun: deque = deque()
        try:
            for k in range(n):
                job.step(k / n, f"Sharpening {some.what} {k + 1} of {n}")
                while len(begun) < at_once and k + len(begun) < n:
                    begun.append(pool.submit(one, k + len(begun)))
                yield begun.popleft().result()
        finally:
            for f in begun:
                f.cancel()


def finish_with_ai(stack: Stack, look: FinishSettings, job: Job | None = None, moves: dict | None = None):
    """As `finish_stack`, with the controls where the AI sets them (finish/ai.py). Returns (Picture, Advice); the picture is
    the one that `advice.settings` make by themselves. ai.CannotSay when it has not learned this kind of picture."""
    from .finish import ai
    from .finish.which import finisher_for
    job = job or Job()
    f = finisher_for(stack)
    advice = ai.suggest(stack, look, f, job.part(0.0, 0.7), moves)
    return f.finish(advice.settings, job.part(0.7, 1.0)), advice


def finished(stack: Stack, recipe, ai: bool = False, job: Job | None = None):
    """(Picture, the recipe that makes it, notes). ai: with the controls where it sets them; when it cannot, a note says why."""
    if not ai:
        picture = finish_stack(stack, recipe.finish, job)
        return picture, recipe, list(picture.info.get("notes", []))
    from .finish import ai as advisor
    from .finish import numbers
    try:
        picture, advice = finish_with_ai(stack, recipe.finish, job)
    except advisor.CannotSay as e:
        picture = finish_stack(stack, recipe.finish, job)
        return picture, recipe, [f"{e} Finished as the recipe says.", *picture.info.get("notes", [])]
    return (picture, replace(recipe, name=advisor.NAME, finish=advice.settings),
            [*([advice.note] if advice.note else []),
             f"The AI has {'set the controls' if advice.changed else 'left the controls where the recipe has them'}. "
             f"The same picture again: {numbers.as_options(advice.settings, recipe.finish)}",
             *picture.info.get("notes", [])])


# --- the project file: a picture that can be opened again ---------------------------------------------------------------------


def save_project(path: Path, stack: Stack, recipe, sources: Sequence[Path], picture: Picture | None = None,
                 extra: dict | None = None) -> Path:
    """Written beside its final name first, so that a crash leaves no half file."""
    head = {
        "program": f"Planetary Stacker {__version__}", "made": time.time(), "recipe": recipe.to_json(),
        "sources": [Path(s).name for s in sources], "used": picture.settings.to_json() if picture else None,
        "picture_info": picture.info if picture else {}, **(extra or {}),
    }
    part = path.with_name(path.name + ".part")
    try:
        stack.save(part)
        with zipfile.ZipFile(part, "a") as z:
            z.writestr("project.json", json.dumps(head, default=str, indent=1))
            if stack.singles is not None:
                stack.singles.write(z)
        put(part, path)
    finally:
        part.unlink(missing_ok=True)  # (the disk is full: half a file would keep it so)
    return path


def read_project_head(path: Path) -> dict:
    """The settings only, without loading the pictures. ValueError: the file is damaged, or another program's."""
    with readable(path), zipfile.ZipFile(path) as z:
        return dict(json.loads(z.read("project.json").decode("utf-8")))


def open_project(path: Path):
    """(stack, recipe, head) of a picture made earlier. ValueError: as for `read_project_head`."""
    from .finish.recipe import Recipe
    from .io.singles import Singles
    head = read_project_head(path)
    with readable(path):
        recipe = Recipe.from_json(head["recipe"])
    stack = Stack.load(path)
    stack.singles = Singles.in_file(path)
    return stack, recipe, head


def open_stack(path: str | Path, store=None):
    """(stack, recipe, head) of any finished stack: a picture made earlier (.stacker), or one picture of another program (.tif,
    .png, .fits; see io/ready.py), whose planet is looked for as on a new stack. head["notes"]: what the user should know."""
    from .finish.recipe import built_in
    from .io.ready import is_ready, read_ready
    path = Path(path)
    if path.suffix.lower() == PROJECT:
        return open_project(path)
    if not is_ready(path):
        raise ValueError(f"{path.name} is no finished stack: that is a {PROJECT} file, or one picture in a .tif, .png or .fits "
                         f"file. (A recording is stacked first)")
    ours = path.with_name(name_of(path).removesuffix("-stack") + PROJECT)
    if ours.is_file():
        stack, recipe, head = open_project(ours)
        return stack, recipe, head | {"notes": [f"{path.name} was made by this program: {ours.name} beside it, which has "
                                                f"everything, was opened instead", *head.get("notes", [])]}
    stack, notes = read_ready(path)
    notes = notes + place(stack)
    key = object_key(stack.meta, name_of(path))
    if key is None:
        notes.append(f"What it shows is not known: put it into the file's name, for example Jupiter-{path.name}")
    tel, cam = stack.meta.get_value("telescope"), stack.meta.get_value("camera")
    recipe = store.best(key, tel, cam) if store is not None else built_in(key)
    return stack, recipe, {"sources": [path.name], "notes": notes}


# --- one recording, all the way -----------------------------------------------------------------------------------------------


def recipe_for(path: str | Path, store=None):
    """The user's recipe for this object, telescope and camera; else the one that comes with the program."""
    from .finish.recipe import built_in
    from .io.recording import open_recording
    with open_recording(path) as rec:
        meta = rec.meta
    obj, tel, cam = object_key(meta, name_of(path)), meta.get_value("telescope"), meta.get_value("camera")
    return store.best(obj, tel, cam) if store is not None else built_in(obj)


def object_key(meta, name: str = "") -> str | None:
    """What a recording shows, as the recipes name it: "sun-halpha" for the Sun in H-alpha."""
    from .sun.finish import is_sun_halpha
    obj = meta.get_value("object")
    return "sun-halpha" if obj == "sun" and is_sun_halpha(meta, name) else obj


def look_at(stack: Stack) -> list[str]:
    """What is wrong with a finished stack, in plain sentences: over-exposed, too dark, cut off, smeared. (The night looks by
    itself: it knows more about its recordings.)"""
    from .night.judge import look_at_stack
    return [str(p) for p in look_at_stack(stack)]


def try_folder(folder: Path) -> None:
    """ValueError when nothing can be written there: told before the work, not after it. Leaves nothing behind."""
    new = [p for p in (folder, *folder.parents) if not p.exists()]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as e:
        why = "a file is in the way" if isinstance(e, (FileExistsError, NotADirectoryError)) else e.strerror or e
        raise ValueError(f"The results cannot be saved in {folder}: {why}. Choose another folder") from e
    finally:
        for p in new:
            with contextlib.suppress(OSError):
                p.rmdir()


def process_recording(path: str | Path, recipe=None, out_dir: str | Path | None = None, job: Job | None = None,
                      keep: Sequence[str] = KEEP, analysis=None, extra: dict | None = None, ai: bool = False) -> Made:
    """One recording from the file to the finished picture. extra: more to remember in the project file (the batch's key).
    ai: it sets the controls, as far as it has learned the object."""
    t0 = time.perf_counter()
    job, path = job or Job(), Path(path)
    recipe = recipe or recipe_for(path)
    folder = Path(out_dir) if out_dir else results_folder(path)
    try_folder(folder)
    stack, notes = stack_file(path, recipe.stack, job.part(0.0, 0.9), analysis)
    notes = look_at(stack) + notes
    job.step(0.9, "Sharpening")
    picture, recipe, more = finished(stack, recipe, ai, job.part(0.9, 0.97))
    made = Made([path], stack, picture, notes=notes + more)
    job.step(0.97, "Saving")
    write_results(made, recipe, folder, name_of(path), keep, extra)
    write_impacts(made, folder, name_of(path))
    made.seconds = time.perf_counter() - t0
    job.step(1.0, "Done")
    return made


def write_results(made: Made, recipe, folder: Path, stem: str, keep: Sequence[str] = KEEP, extra: dict | None = None,
                  wrote: Callable[[Path], None] | None = None, beside: str = "") -> None:
    """The files of a finished piece of work, all with the same new name. wrote: told about each file as soon as it is there.
    beside: the name of the files of the same work that are there already, which these belong to."""
    from .io import save
    wrote = wrote or (lambda _path: None)
    folder.mkdir(parents=True, exist_ok=True)
    stem = free_stem(folder, stem, keep, beside)
    stack, picture = made.stack, made.picture
    if "picture" in keep and picture is not None:
        made.files["picture"] = save.save_picture(folder / f"{stem}.png", picture.image, bits=16, meta=stack.meta,
                                                  made=picture.settings)
        wrote(made.files["picture"])
    if "stack" in keep:
        made.files["stack"] = save.save_picture(folder / f"{stem}-stack.tif", for_other_programs(stack), bits=16,
                                                meta=stack.meta)
        wrote(made.files["stack"])
    if "project" in keep:
        made.files["project"] = save_project(folder / f"{stem}{PROJECT}", stack, recipe, made.sources, picture, extra)
        wrote(made.files["project"])


def write_impacts(made: Made, folder: Path, stem: str, job: Job | None = None) -> None:
    """A small animation of every possible impact in the recording (animate/flash.py), beside its other results: "...-impact.webp".
    One that is there already is not made again. A film that cannot be made is told, and stops nothing."""
    events = (made.stack.info.get("impacts") or []) if made.stack is not None and len(made.sources) == 1 else []
    if not events:
        return
    from .animate.flash import film
    from .core.impact import mark
    from .io.recording import open_recording
    job = job or Job()
    folder.mkdir(parents=True, exist_ok=True)
    for k, e in enumerate(events):
        path = folder / f"{stem}-impact-{mark(e)}.webp"
        key = "impact" if k == 0 else f"impact_{k + 1}"
        try:
            if not path.exists():
                with open_recording(made.sources[0]) as rec:
                    path = film(rec, e, path, job=job.part(k / len(events), (k + 1) / len(events)))
            made.files[key] = path
        except (OSError, ValueError) as error:
            made.notes.append(f"The animation of the possible impact could not be made: {error}")


def free_stem(folder: Path, stem: str, keep: Sequence[str] = KEEP, beside: str = "") -> str:
    """The name, or the name with _2, _3...: none of its files exists yet. beside: see `write_results`."""
    if beside and not any((folder / f"{beside}{ENDS[k]}").exists() for k in keep if k in ENDS):
        return beside
    k, name = 1, stem
    while any((folder / f"{name}{end}").exists() for end in ENDS.values()):
        k += 1
        name = f"{stem}_{k}"
    return name


def for_other_programs(stack: Stack) -> np.ndarray:
    """The stack from 0 to 1 for a 16-bit file: still linear, the sky just above 0, the brightest place at 0.9."""
    from .finish.which import edges_filled
    stack = edges_filled(stack)
    black = np.asarray(stack.black, np.float32)
    img = stack.image - black
    seen = img[stack.weight > 0] if (stack.weight > 0).any() else img.reshape(-1, *img.shape[2:])
    top = float(np.percentile(seen, 99.99)) if seen.size else 1.0
    return np.clip(0.01 + img * (0.89 / max(top, 1e-6)), 0, 1).astype(np.float32)

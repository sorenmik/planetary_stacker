"""The program without a window. Every command is also a button; the numbers and words are the same.

Progress goes to the error stream, results to the output, so that `--json` can be read by other programs."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

from .jobs import Job, Stopped
from .model import FinishSettings, StackSettings


class Problem(Exception):
    """Something the user can put right: shown without a traceback."""


# --- the commands -------------------------------------------------------------------------------------------------------------


def info(a: argparse.Namespace) -> int:
    """What is known about recordings, and where each value came from."""
    from .io.recording import open_recording
    failed, out = 0, []
    for path in _recordings(a.files):
        try:
            with open_recording(path) as rec:
                notes = list(rec.notes)
        except (ValueError, OSError) as e:  # (one that cannot be read does not hide the others)
            print(f"{path.name}: failed. {_why(path, e)}", file=sys.stderr, flush=True)
            out.append({"file": str(path), "error": str(e)})
            failed += 1
            continue
        out.append({"file": str(path), "frames": rec.n, "width": rec.width, "height": rec.height,
                    "colour": rec.colour or rec.bayer or "mono",
                    "meta": rec.meta.to_json(), "notes": notes})
        if not a.json:
            kind = f"colour ({rec.bayer})" if rec.bayer else "colour" if rec.colour else "mono"
            print(f"{path.name}: {rec.n} frames of {rec.width} x {rec.height}, {kind}")
            for k, v in sorted(rec.meta.items()):
                print(f"  {k:<20} {_plain(k, v.value):<44} {v.source}")
            for n in notes:
                print(f"  ! {n}")
    if a.json:
        print(json.dumps(out, default=str, indent=1))
    return 1 if failed else 0


def stack(a: argparse.Namespace) -> int:
    """Recordings to finished pictures, one by one."""
    from . import pipeline
    failed, made = 0, []
    for path in _recordings(a.files, lights=True):
        progress = Progress(path.name, quiet=a.quiet or a.json)
        try:
            m = pipeline.process_recording(path, _recipe(a, path), a.out, Job(progress), keep=_keep(a), ai=a.ai)
        except (ValueError, OSError) as e:  # (one recording that cannot be used does not stop the others)
            if progress.quiet:  # (that is told all the same)
                print(f"{path.name}: failed. {_why(path, e)}", file=sys.stderr, flush=True)
            else:
                progress.end(f"failed. {_why(path, e)}")
            made.append({"source": str(path), "error": str(e)})
            failed += 1
            continue
        st = m.stack
        progress.end(f"{st.frames_used} of {st.frames_total} frames, {m.seconds:.0f} s"
                     + (" with the graphics card" if st.info.get("graphics_card") else "")
                     + (f", detail to {m.picture.detail_arcsec:.2f}{'″' if st.scale else ' px'}"
                         if m.picture.detail_arcsec else ""))
        made.append({"source": str(path), "files": {k: str(v) for k, v in m.files.items()}, "frames_used": st.frames_used,
                     "frames": st.frames_total, "seconds": round(m.seconds, 1), "detail": m.picture.detail_arcsec,
                      "notes": m.notes})
        if not a.json:
            for n in m.notes:
                print(f"  ! {n}")
            for f in m.files.values():
                print(f"  {f}")
    if a.json:
        print(json.dumps(made, indent=1, default=str))
    return 1 if failed else 0


def finish(a: argparse.Namespace) -> int:
    """Sharpen stacks again with other settings, without stacking."""
    from . import pipeline
    from .io import save
    failed = 0
    for path in _files(a.files, made=True):
        try:
            st, recipe, head = pipeline.open_stack(path, _store())
        except (ValueError, OSError) as e:  # (as for `stack`)
            print(f"{path.name}: failed. {_why(path, e)}", file=sys.stderr, flush=True)
            failed += 1
            continue
        pic, _, notes = pipeline.finished(st, replace(recipe, finish=_changed(recipe.finish, a.finish)), a.ai)
        folder = path.parent
        if path.suffix.lower() != pipeline.PROJECT:  # (a picture of another program: not beside it)
            folder, notes = pipeline.results_folder(path), head.get("notes", []) + notes
        folder = Path(a.out or folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = save.save_picture(folder / f"{pipeline.name_of(path)}.png", pic.image, bits=16, meta=st.meta, made=pic.settings)
        print(out)
        for n in notes:
            print(f"  ! {n}")
    return 1 if failed else 0


def derotate(a: argparse.Namespace) -> int:
    """Several recordings (or finished stacks) of one planet, derotated to one moment and stacked."""
    from . import pipeline
    from .geometry.derotate import derotate as turn_together
    from .geometry.fit import find_orientation, way_known
    from .geometry.mono import combine_filters, filter_of
    from .io import singles
    from .io.names import filter_from_name
    from .io.ready import is_ready
    paths = [p for name in a.files for p in _stacks_in(Path(name)) or _files([name], lights=True)]
    if len(paths) == 1 and paths[0].is_dir():  # (one folder of single pictures: finished stacks, then)
        paths = _pictures(paths[0])
    if len(paths) < 2:
        raise Problem("Derotation needs at least two recordings or stacks")
    progress = Progress("derotate", quiet=a.quiet)
    job = Job(progress)
    stacks, recipe = [], None
    for i, p in enumerate(paths):
        part = job.part(0.9 * i / len(paths), 0.9 * (i + 1) / len(paths))
        if p.suffix.lower() == pipeline.PROJECT or is_ready(p):
            s, r, head = pipeline.open_stack(p, _store())
            why, names = head.get("notes", []), head.get("sources") or [p]
        else:
            r = _recipe(a, p)
            s, why = pipeline.stack_file(p, r.stack, part)
            names = [p]
        filter_from_name(s, *map(pipeline.name_of, names))
        if s.outline is None or s.time is None:
            raise Problem(" ".join([f"{p.name} cannot be turned: its time and the planet's outline are needed.", *why]))
        recipe = recipe or r
        stacks.append(s)
    way = [] if way_known(stacks) else [find_orientation(stacks).sentence]  # (one stack alone may not tell it)
    through = [None if s.colour else filter_of(s) for s in stacks]
    if {"R", "G", "B"} <= set(through):
        joined = combine_filters(stacks, job=job.part(0.9, 0.97), sharp="L" if "L" in through else None)
    else:
        joined = turn_together(stacks, job=job.part(0.9, 0.97))
        singles.keep(joined, stacks, singles.RECORDING, [pipeline.name_of(p) for p in paths])
        if len(some := sorted({f or "not known" for f in through})) > 1 and not any(s.colour for s in stacks):
            way.append(f"These were recorded through different filters ({', '.join(some)}), and are stacked as one")
    recipe = replace(recipe, finish=_changed(recipe.finish, a.finish))
    picture, recipe, notes = pipeline.finished(joined, recipe, a.ai)
    made = pipeline.Made(paths, joined, picture, notes=way + list(joined.info.get("notes", [])) + notes)
    from .io.save import winjupos_name
    stem = winjupos_name(joined.time, joined.meta.get_value("object") or "planet", "derotated")
    pipeline.write_results(made, recipe, Path(a.out) if a.out else pipeline.results_folder(paths[0]), stem, _keep(a))
    progress.end(f"{len(stacks)} stacks, {joined.frames_used} frames")
    for n in made.notes:
        print(f"  ! {n}")
    for f in made.files.values():
        print(f"  {f}")
    return 0


def night(a: argparse.Namespace) -> int:
    """Everything in a folder: planned, shown, done. Goes on where it was stopped."""
    from .animate.make import AnimationSettings
    from .night.batch import run_plan
    from .night.plan import Options, make_plan
    from .night.scan import scan_folder
    folder = Path(a.folder)
    if not folder.is_dir():
        raise Problem(f"There is no folder {folder}")
    found = scan_folder(folder, results=a.out)
    if not found.recordings and not found.now and not a.watch:
        _no_results(folder)
        raise Problem(f"No recordings (.ser, .avi) in {folder}. A folder of single pictures is one recording: use 'stack' for it")
    options = Options()
    if a.out:
        options.results = str(a.out)
    if a.only_picture:
        options.keep = "pictures"
    options.ai = a.ai
    options = _changed(options, a.set, NIGHT_SETTINGS)
    options.again = a.again or ""
    AnimationSettings.from_window(options).check()  # (a wrong word is told now, not at the end of the night)
    plan = make_plan(found, options, _store())
    print(plan.as_text(), flush=True)
    if a.dry_run:
        return 0
    if a.watch:
        from .night.watch import watch
        return watch(folder, options, on_text=print, store=_store())
    progress = Progress("night", quiet=a.quiet)
    report = run_plan(plan, Job(progress), lambda e: progress.line(str(e)) if e.kind != "end" else None, _store())
    progress.end(report.as_text())
    if report.before and not report.made and not report.failed and not report.halted and not a.quiet:  # (no dead end)
        print("To make it again: --again sharpen (from the stacks that are kept) or --again stack (from the recordings)")
    if a.quiet:  # (what went wrong is always told)
        for text in [report.halted] * bool(report.halted) + [f"{x.title}: {x.problem}" for x in report.failed]:
            print(text, file=sys.stderr)
    return 1 if report.failed or report.halted else 0


def animate(a: argparse.Namespace) -> int:
    """Finished pictures of one object to one animation, with the in-between pictures turned by the planet's rotation."""
    from .animate.make import AnimationSettings, animate_projects
    from .pipeline import recipe_for
    progress = Progress("animate", quiet=a.quiet)
    settings = _changed(AnimationSettings(), a.set)
    files = _files(a.files, made=True)
    r = next((recipe_for(p, _store()) for p in files if p.suffix.lower() in VIDEOS), None)  # (stacks know theirs)
    path = animate_projects(files, settings, a.out, Job(progress), choice=r and r.stack, look=r and r.finish)
    progress.end("done")
    beside = Path(f"{path}.json")  # (what was left out or filled in, and what is not known)
    if beside.exists():
        for n in json.loads(beside.read_text(encoding="utf-8")).get("notes", []):
            print(f"  ! {n}")
    print(f"  {path}")
    return 0


def mosaic(a: argparse.Namespace) -> int:
    """Tiles of the Moon or the Sun to one picture: recordings, stacks, or the imager's tiles.json."""
    from .mosaic.make import MosaicOptions, make_mosaic
    progress = Progress("mosaic", quiet=a.quiet)
    files = _files(a.files, also=("-tiles.json",), lights=True)
    made = make_mosaic(files, a.out, Job(progress), MosaicOptions(ai=a.ai), _store())
    progress.end("done")
    for n in made.notes:
        print(f"  ! {n}")
    for f in made.files.values():
        print(f"  {f}")
    return 0


def collimation(a: argparse.Namespace) -> int:
    """Is the telescope in collimation? From a recording of a star out of focus (best) or in focus, or of a planet with a small moon
    beside it."""
    from .core.collimation import Missing, check, told
    from .io.recording import open_recording
    options = {"aperture_mm": "--aperture", "scale": "--scale", "object": "--object"}
    body = _object(a.object)
    failed, out = 0, []
    for path in _recordings(a.files, lights=True):
        progress = Progress(path.name, quiet=a.quiet or a.json)
        try:
            with open_recording(path) as rec:
                c = check(rec, Job(progress), aperture_mm=a.aperture, scale=a.scale, body=body,
                          obstruction=None if a.obstruction is None else a.obstruction / 100)
        except (ValueError, OSError) as e:
            why = _why(path, e) + (f" ({options[e.what]})" if isinstance(e, Missing) else "")
            if progress.quiet:
                print(f"{path.name}: {why}", file=sys.stderr, flush=True)
            else:
                progress.end(why)
            out.append({"file": str(path), "error": str(e)})
            failed += 1
            continue
        said = told(c)
        out.append({"file": str(path), **c.to_json()})
        progress.end(said[0])
        if not a.json:
            for line in said if a.quiet else said[1:]:
                print(f"  {line}")
            for n in c.notes:
                print(f"  ! {n}")
    if a.json:
        print(json.dumps(out, indent=1))
    return 1 if failed else 0


def _object(name: str | None) -> str | None:
    """What was typed as the object: a planet's key, or "star"."""
    if name is None or name.strip().lower() == "star":
        return name and "star"
    from planetary_imager.bodies.catalog import by_name
    body = by_name(name)
    if body is None:
        raise Problem(f"'{name}' is no planet. Write star, or a planet such as jupiter")
    return body.key


def try_(a: argparse.Namespace) -> int:
    """A small simulated night to try the program with: Jupiter, Saturn and the Moon, about 280 MB."""
    from . import tryit
    progress = Progress("try", quiet=a.quiet)
    folder = tryit.make_night(a.folder, Job(progress))
    progress.end("ready")
    print(f"  {folder}")
    print(f'  Open it: planetary-stacker "{folder}"')
    return 0


COMMANDS = {"info": info, "stack": stack, "finish": finish, "derotate": derotate, "night": night, "animate": animate,
            "mosaic": mosaic, "collimation": collimation, "try": try_}


# --- arguments ----------------------------------------------------------------------------------------------------------------


def add_commands(sub) -> None:
    def command(name: str, files: str | None) -> argparse.ArgumentParser:
        doc = COMMANDS[name].__doc__
        p = sub.add_parser(name, help=doc.split("\n")[0], description=doc)
        if files:
            p.add_argument("files", nargs="+", metavar="FILE", help=files)
        p.add_argument("-q", "--quiet", action="store_true", help="no progress")
        if name in ("stack", "derotate", "night", "animate", "mosaic"):
            p.add_argument("--no-impacts", action="store_true", help="do not look for flashes of impacts on planets")
            p.add_argument("--graphics-card", action="store_true", help="stack on the graphics card: faster, the same picture. The "
                                                                        "processor takes over when the card cannot be used")
        return p

    def results(p: argparse.ArgumentParser, more: bool = True) -> None:
        """more: it also makes a stack and a project file, which can be left out."""
        p.add_argument("-o", "--out", metavar="FOLDER",
                       help="where the results go (else: a folder 'stacked' beside the recording)")
        if more:
            p.add_argument("--only-picture", action="store_true", help="keep only the finished picture")

    def settings(p: argparse.ArgumentParser, stacking: bool = True) -> None:
        if stacking:
            p.add_argument("-p", "--percent", type=float, metavar="N",
                           help="how many of the frames are used (else: found by itself)")
            p.add_argument("--enlarge", type=float, choices=(1, 1.5, 2, 3), help="a larger picture")
            p.add_argument("--derotate", action="store_true",
                           help="turn the planet back in long recordings. This is so from the start: only for a "
                                "recipe that switches it off")
            p.add_argument("--stack-set", dest="stack_set", action="append", default=[], metavar="NAME=VALUE",
                           help=_names(StackSettings))
        p.add_argument("--set", dest="finish", action="append", default=[], metavar="NAME=VALUE", help=_names(FinishSettings))
        ask_ai(p)

    def ask_ai(p: argparse.ArgumentParser) -> None:
        p.add_argument("--ai", action="store_true", help="let the AI set the controls. It never touches the picture: it says "
                                                         "which settings make the same picture again")

    p = command("info", "recordings (.ser, .avi) or folders")
    p.add_argument("--json", action="store_true", help="for other programs")
    p = command("stack", "recordings (.ser, .avi) or folders")
    results(p), settings(p)
    p.add_argument("--recipe", metavar="FILE", help="a saved recipe (else: the one for the object)")
    p.add_argument("--json", action="store_true", help="for other programs")
    p = command("finish", "pictures made earlier (.stacker), or finished stacks of other programs (.tif, .png, .fits)")
    results(p, more=False), settings(p, stacking=False)
    p = command("derotate", "recordings, pictures made earlier (.stacker), or stacks of other programs (.tif, .png, .fits), of "
                            "one planet")
    results(p), settings(p)
    p.add_argument("--recipe", metavar="FILE", help="a saved recipe (else: the one for the object)")
    p = command("night", None)
    p.add_argument("folder", metavar="FOLDER", help="the folder with the night's recordings")
    results(p)
    ask_ai(p)
    p.add_argument("--dry-run", action="store_true", help="only show what would be made")
    p.add_argument("--watch", action="store_true", help="keep looking for new recordings and process them")
    p.add_argument("--again", choices=("sharpen", "stack"),
                   help="make again what is finished: 'sharpen' from the stacks that are kept, with the recipes of now (fast, "
                        "nothing is stacked); 'stack' everything anew from the recordings. The new files replace those the "
                        "batch wrote; a file that was changed since stays, and the new one gets _2 in its name")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="what to make and how, for example anim_text=none (no date and time in the animations). One setting: "
                        + ", ".join(NIGHT_SETTINGS))
    p = command("animate", "pictures made earlier (.stacker), or stacks of other programs (.tif, .png, .fits), of one object; "
                           "or one long recording (.ser, .avi), which is cut into pieces")
    results(p, more=False)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="settings of the animation, for example seconds=5")
    p = command("mosaic", "recordings or stacks (.stacker, .tif, .png, .fits) of the tiles, or the imager's tiles.json")
    results(p, more=False), ask_ai(p)
    p = command("collimation", "recordings (.ser, .avi) of a star, or of a planet with a moon beside it")
    p.add_argument("--aperture", type=_above_zero, metavar="MM", help="the telescope's aperture (else: what the recording says)")
    p.add_argument("--obstruction", type=_percent, metavar="PERCENT",
                   help="how wide the shadow of its secondary mirror is, in percent of the aperture. A star out of focus shows it by itself")
    p.add_argument("--scale", type=_above_zero, metavar="ARCSEC", help="arcsec per pixel (else: what the recording says)")
    p.add_argument("--object", metavar="NAME", help="star, or the planet that the moon is beside (else: what the recording says)")
    p.add_argument("--json", action="store_true", help="for other programs")
    p = command("try", None)
    p.add_argument("folder", nargs="?", metavar="FOLDER", help="where to put it (else: the program's own folder)")


def _above_zero(text: str) -> float:
    v = float(text)
    if not 0 < v < math.inf:
        raise argparse.ArgumentTypeError(f"a number above 0, not {text}")
    return v


def _percent(text: str) -> float:
    v = float(text)
    if not 0 <= v <= 70:
        raise argparse.ArgumentTypeError(f"a number from 0 to 70, not {text}")
    return v


def run(a: argparse.Namespace) -> int:
    if getattr(a, "no_impacts", False):
        from .core import impact
        impact.LOOK = False
    if getattr(a, "graphics_card", False):
        from .core import gpu
        gpu.USE = "on"
    try:
        return COMMANDS[a.command](a)
    except (KeyboardInterrupt, Stopped):
        print("\nStopped", file=sys.stderr)
        return 130
    except (Problem, ValueError, OSError) as e:
        print(f"planetary-stacker: {e}", file=sys.stderr)
        return 1


def _names(cls) -> str:
    return "one setting: " + ", ".join(f.name for f in fields(cls))


# what `night --set` takes, of night.plan.Options
NIGHT_SETTINGS = ("make_pictures", "make_pieces", "make_derotated", "make_animation", "make_long_animation", "make_colour",
                  "make_mosaic", "same_look", "slow_down", "page", "anim_between", "anim_each", "anim_fps", "anim_end", "anim_format",
                  "anim_size", "anim_text", "anim_same", "anim_even", "anim_fill", "anim_hold", "anim_north", "anim_piece",
                  "anim_every")

# the words a setting can be, where it is one of a few (model.py)
WORDS = {("StackSettings", "colour"): ("auto", "debayer", "raw"), ("StackSettings", "derotate"): ("auto", "off", "frames"),
         ("FinishSettings", "method"): ("wiener", "richardson-lucy", "none"),
         ("Options", "same_look"): ("object", "each"),
         ("FinishSettings", "sun_light"): ("halpha", "white"),
         ("FinishSettings", "sun_colour"): ("auto", "none", "gold", "red", "yellow")}


# what makes sense: as far as the window's sliders go, or a little farther where that still gives a picture
RANGES = {"StackSettings": {"percent": (0.01, 100), "patch": (8, 1000), "enlarge": (1, 3), "rounds": (0, 10)},
          "FinishSettings": {"strength": (-2, 2), "psf_fwhm": (0.01, 100), "denoise": (0, 4), "saturation": (0, 5),
                             "black": (-1, 1), "white": (0.0001, 4), "gamma": (0.1, 10), "local_contrast": (0, 2),
                             "even_limb": (0, 1), "terminator": (0, 1), "prominences": (0, 2)}}


def _changed(settings, pairs: list[str], names: tuple[str, ...] | None = None):
    """The settings with NAME=VALUE pairs put in. Problem: a name that is not there (names: only these), or a value the
    setting cannot have."""
    new = {}
    known = {f.name: f for f in fields(settings) if names is None or f.name in names}
    for pair in pairs:
        name, eq, text = pair.partition("=")
        if not eq or name not in known:
            raise Problem(f"'{pair}': write NAME=VALUE with one of {', '.join(sorted(known))}")
        new[name] = _value(type(settings).__name__, known[name], text.strip())
    return replace(settings, **new)


def _value(owner: str, f, text: str):
    """What a setting's text means, by the kind of the setting ("float | None"): a word like "none" or "no" must not become
    something else without a word about it."""
    kinds = {k.strip() for k in str(f.type).split("|")}
    low = text.lower()
    if low == "none" and "None" in kinds:
        return None
    if "bool" in kinds:
        if low not in (yes := ("true", "on", "yes")) + ("false", "off", "no"):
            raise Problem(f"'{f.name}' is true or false, not '{text}'")
        return low in yes
    if kinds & {"float", "int"}:
        try:
            number = float(text)
        except ValueError:
            number = math.nan
        whole = "float" not in kinds
        if not math.isfinite(number) or whole and number != int(number):
            raise Problem(f"'{f.name}' is a {'whole ' if whole else ''}number, not '{text}'")
        low, high = RANGES.get(owner, {}).get(f.name, (-math.inf, math.inf))
        if not low <= number <= high:
            raise Problem(f"'{f.name}' is a number from {low:g} to {high:g}, not {text}")
        return int(number) if whole else number
    if "list" in kinds:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, list):
            if f.name == "balance" and not (len(value) == 3 and all(_is_number(v, 0.01, 100) for v in value)):
                raise Problem(f"'balance' is three numbers from 0.01 to 100, for red, green and blue, not '{text}'")
            if f.name == "layers" and not (0 < len(value) <= 6 and all(_is_number(v, 0, 100) or _is_layer(v) for v in value)):
                raise Problem(f"'layers' is up to six pairs [how much, noise taken out], the finest first, not '{text}'")
            return value
        if owner == "Options":  # (the words written on the night's animations)
            return [w for w in (x.strip() for x in text.split(",")) if w and w != "none"]
        if "None" not in kinds:
            return text  # ("time, scale": the animation's words, which it takes apart itself)
        raise Problem(f"'{f.name}' is a list like [1, 1.1, 1.2], not '{text}'")
    words = WORDS.get((owner, f.name))
    if words and text not in words:
        raise Problem(f"'{f.name}' is one of {', '.join(words)}, not '{text}'")
    return text


def _is_number(v, low: float, high: float) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high


def _is_layer(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and _is_number(v[0], 0, 100) and _is_number(v[1], 0, 100)


def _store():
    """The user's own recipes, as the window saves them."""
    from .finish.recipe import Store
    from .report import config_dir
    return Store(config_dir() / "recipes")


def _recipe(a: argparse.Namespace, path: Path):
    from . import pipeline
    if getattr(a, "recipe", None):
        from .finish.recipe import read
        try:
            recipe = read(a.recipe)
        except (AttributeError, TypeError, ValueError) as e:
            raise Problem(f"{a.recipe} is not a recipe, or damaged") from e
        except OSError as e:
            raise Problem(f"{a.recipe} cannot be read: {e.strerror or e}") from e
    else:
        recipe = pipeline.recipe_for(path, _store())
    s = recipe.stack
    if a.percent is not None:
        if not 0 < a.percent <= 100:
            raise Problem("--percent is a number above 0, up to 100")
        s = replace(s, percent=a.percent)
    if a.enlarge:
        s = replace(s, enlarge=float(a.enlarge))
    if a.derotate:
        s = replace(s, derotate="auto")
    return replace(recipe, stack=_changed(s, a.stack_set), finish=_changed(recipe.finish, a.finish))


def _why(path: Path, e: Exception) -> str:
    """What is wrong with a file, to stand behind its name."""
    from .io.recording import without_name
    return without_name(str(e), path.name)


def _keep(a: argparse.Namespace) -> tuple[str, ...]:
    from .pipeline import KEEP
    return ("picture",) if a.only_picture else KEEP


VIDEOS = (".ser", ".avi")


def _files(names: list[str], also: tuple[str, ...] = (), lights: bool = False, made: bool = False) -> list[Path]:
    """Files as given; a folder stands for the recordings in it, and one of single pictures (FITS, TIFF, PNG) is a recording
    itself. also: how the names of other files end that are taken from a folder. lights: without the folder's flats and darks,
    which are no pictures to make (they are used for the others by themselves). made: a folder stands for the pictures made
    earlier (.stacker) in it, else for the stacks of other programs."""
    from .io.recording import PICTURES
    from .pipeline import PROJECT
    out: list[Path] = []
    for name in names:
        p = Path(name)
        if p.is_dir():
            inside = sorted(q for q in p.iterdir() if q.name.lower().endswith(VIDEOS + also))
            if also and not inside:
                inside = _stacks_in(p) or _pictures(p)
            elif made:
                inside = sorted(q for q in p.iterdir() if q.suffix.lower() == PROJECT) or _pictures(p)
                if not inside:
                    raise Problem(f"No pictures made earlier ({PROJECT}), and no stacks of other programs, in {p}")
            elif not inside and not also and any(q.suffix.lower() in PICTURES and not q.name.startswith(".")
                                                 for q in p.iterdir()):
                out.append(p)
                continue
            if lights:
                from .io.calibrate import kind_of
                inside = [q for q in inside if kind_of(q) == "light"]
            if not inside:
                raise Problem(f"No recordings in {p}")
            out += inside
        elif p.exists():
            out.append(p)
        else:
            raise Problem(f"There is no file {p}")
    return out


def _recordings(names: list[str], lights: bool = False) -> list[Path]:
    """The files for a command that needs the frames of recordings. (derotate takes a folder of finished pictures too.)"""
    files = _files(names, lights=lights)
    for p in files:
        if p.is_dir():
            _no_results(p)
    return files


def _no_results(folder: Path) -> None:
    """Problem for a folder of pictures that this program made: they are not the frames of a recording."""
    from .pipeline import ENDS, PROJECT
    files = sorted(folder.iterdir())
    ours = any(q.name.endswith((PROJECT, ENDS["stack"])) for q in files)
    if not ours and (png := next((q for q in files if q.suffix.lower() == ".png" and q.is_file()), None)):
        with open(png, "rb") as f:  # (only the finished pictures were kept: each says who made it, near its beginning)
            ours = b"Planetary Stacker " in f.read(4000)
    if ours:
        raise Problem(f"The pictures in {folder} are finished already, they are not the frames of a recording: use the folder with "
                      f"the recordings, or 'finish', 'derotate' or 'animate' for these")


def _stacks_in(folder: Path) -> list[Path]:
    """The pictures made earlier (.stacker) in a folder without recordings, the newest of each recording. Those made from several
    recordings are not among them: they have the same frames in them."""
    from .pipeline import PROJECT, read_project_head
    inside = list(folder.iterdir()) if folder.is_dir() else []
    made = sorted((q for q in inside if q.suffix.lower() == PROJECT), key=lambda q: q.stat().st_mtime)
    if not made or any(q.suffix.lower() in VIDEOS for q in inside):
        return []
    of_one = {names[0]: q for q in made if len(names := read_project_head(q).get("sources") or [q.name]) == 1}
    if not of_one:
        raise Problem(f"In {folder} there are only pictures made from several recordings")
    return sorted(of_one.values())


def _pictures(folder: Path) -> list[Path]:
    """The finished stacks of other programs in a folder (.tif, .png, .fits)."""
    from .io.ready import is_ready
    return sorted(q for q in folder.iterdir() if is_ready(q))


def _plain(name: str, v) -> str:
    if name in ("start", "mid", "end") and isinstance(v, (int, float)):
        return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(v))
    return f"{v:.5g}" if isinstance(v, float) else str(v)


class Progress:
    """One line that is written over again and again on a terminal, and a line every 10 % in a log file."""

    def __init__(self, name: str, quiet: bool = False) -> None:
        self.name, self.quiet = name, quiet
        self.live = sys.stderr is not None and sys.stderr.isatty()
        self._last, self._tenth, self._width = 0.0, -1, 0

    def __call__(self, done: float, text: str) -> None:
        if self.quiet or sys.stderr is None:
            return
        now = time.monotonic()
        if self.live:
            if now - self._last >= 0.1:
                self._last = now
                self._write(f"{self.name}: {100 * done:3.0f} %  {text}")
        elif int(done * 10) > self._tenth:
            self._tenth = int(done * 10)
            print(f"{self.name}: {100 * done:3.0f} %  {text}", file=sys.stderr, flush=True)

    def _write(self, s: str) -> None:
        print("\r" + s.ljust(self._width), end="", file=sys.stderr, flush=True)
        self._width = len(s)

    def line(self, s: str) -> None:
        if not self.quiet:
            if self.live:
                self._write("")
                print("\r", end="", file=sys.stderr)
            print(s, file=sys.stderr, flush=True)

    def end(self, s: str) -> None:
        self.line(f"{self.name}: {s}")

"""The test bench: recordings whose truth is known, and how close our results come to it.

    bash scripts/py.sh -m planetary_stacker.bench list
    bash scripts/py.sh -m planetary_stacker.bench run jupiter-good saturn       make what is missing, stack, finish, score,
    write report.md bash scripts/py.sh -m planetary_stacker.bench run --as sharper --finish strength=0.3
    bash scripts/py.sh -m planetary_stacker.bench compare now sharper
    bash scripts/py.sh -m planetary_stacker.bench score a.tif b.png --truth out/bench/jupiter-good
    bash scripts/py.sh -m planetary_stacker.bench real jupiter                  the recordings in training_data
    bash scripts/py.sh -m planetary_stacker.bench check                         speed and results against this computer's
    baseline bash scripts/py.sh -m planetary_stacker.bench others                        results made by hand with other
    programs

Put --quick before the command for short recordings of 200 frames (in out/bench/quick).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..jobs import Job
from . import recipes


class Line:
    """Progress on one line of the terminal; in a log file one line every 25 %."""

    def __init__(self, name: str) -> None:
        self.name, self.last, self.quarter, self.began = name, 0.0, 0, time.monotonic()
        self.live = sys.stderr is not None and sys.stderr.isatty()

    def __call__(self, done: float, text: str) -> None:
        now = time.monotonic()
        said = f"{self.name}: {100 * done:3.0f} %  {text}  {now - self.began:.0f} s"
        if self.live and now - self.last > 0.5:
            self.last = now
            print(f"\r{said:<78}", end="", file=sys.stderr, flush=True)
        elif not self.live and int(done * 4) > self.quarter:
            self.quarter = int(done * 4)
            print(said, file=sys.stderr, flush=True)

    def end(self) -> None:
        if self.live:
            print("\r" + " " * 78 + "\r", end="", file=sys.stderr, flush=True)


def _names(given: list[str]) -> list[str]:
    unknown = [n for n in given if n not in recipes.RECIPES]
    if unknown:
        raise SystemExit(f"There is no recording called {', '.join(unknown)}. There are: {', '.join(recipes.RECIPES)}")
    return given or list(recipes.RECIPES)


def _out(a: argparse.Namespace) -> Path:
    out = a.folder or recipes.OUT
    return out / "quick" if a.quick else out


def cmd_list(a: argparse.Namespace) -> int:
    for name, r in recipes.RECIPES.items():
        info = recipes.made(name, a.quick, a.folder)
        there = f"{info['bytes'] / 1e6:.0f} MB, made in {info['seconds']:.0f} s" if info else "not made yet"
        print(f"{name:<20} {r.what}\n{'':<20} {there}")
    return 0


def cmd_make(a: argparse.Namespace) -> int:
    for name in _names(a.names):
        line = Line(name)
        there = recipes.made(name, a.quick, a.folder)
        info = recipes.make(name, a.quick, a.folder, Job(line), a.threads, a.again)
        line.end()
        how = "was there" if there and not a.again else f"made in {info['seconds']:.0f} s"
        print(f"{name}: {how}, {sum(f['frames'] for f in info['files'])} frames, {info['bytes'] / 1e6:.0f} MB, "
              f"{recipes.folder_of(name, a.quick, a.folder)}", flush=True)
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    from .run import Changes, report, run_recording

    failed = 0
    for name in _names(a.names):
        line = Line(name)
        try:
            entries = run_recording(name, a.name, Changes(a.stack, a.finish), Job(line), a.quick, a.folder, a.threads)
        except Exception as e:  # noqa: BLE001 (the other recordings go on; the message says which one failed)
            if a.stop:
                raise
            line.end()
            print(f"{name}: failed: {type(e).__name__}: {e}", flush=True)
            failed += 1
            continue
        line.end()
        for e in entries:
            number = "" if e.stack.number is None else (f"stack {e.stack.number:.1f}, finished {e.picture.number:.1f}, "
                                                        f"detail {e.picture.detail_arcsec or 0:.2f}″, ")
            print(f"{name}, {e.part}: {number}invented {e.picture.invented:.2f} %, {sum(e.seconds.values()):.0f} s", flush=True)
        report(_out(a))
    print(f"Report: {_out(a) / 'report.md'}")
    return 1 if failed else 0


def cmd_compare(a: argparse.Namespace) -> int:
    from .run import Results
    from .score import compare

    results = Results(_out(a))
    for name in _names(a.recordings):
        for part, entries in results.load(name).items():
            for kind in ("stack", "picture"):
                have = {n: getattr(entries[n], kind) for n in a.names if n in entries and getattr(entries[n], kind)}
                if len(have) > 1:
                    print(f"\n{name}, {part}, {'stack' if kind == 'stack' else 'finished picture'}\n{compare(have)}")
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    from ..model import Stack
    from .score import Truth, compare, score

    p = a.truth
    if p.is_dir():
        sers = sorted(p.glob("*.ser"))
        if len(sers) != 1:
            raise SystemExit(f"Say which recording of {p}: " + ", ".join(q.name for q in sers))
        p = sers[0]
    truth = Truth.load(p)
    scores = {}
    for f in a.files:
        thing = Stack.load(f) if f.suffix in (".stacker", ".npz") else f
        scores[f.name] = score(thing, truth, scale=a.scale, kind=a.kind)
    print(json.dumps({k: s.to_json() for k, s in scores.items()}, indent=1) if a.json else compare(scores))
    return 0


def cmd_real(a: argparse.Namespace) -> int:
    from .real import TRAINING, recordings, run_real, table
    from .run import Changes

    files = recordings(a.words, largest_gb=a.largest)
    if not files:
        raise SystemExit(f"No recordings in {TRAINING} that fit")
    out = a.folder or recipes.OUT
    if not a.table:
        for p in files:
            line = Line(p.name)
            r = run_real(p, a.name, Changes(a.stack, a.finish), out, Job(line))
            line.end()
            print(f"{r.file}: " + (r.problem or f"agreement {r.halves['number']:.1f}, detail {r.halves['detail_px']:.2f} px, "
                                   f"{r.used} of {r.frames} frames, {sum(r.seconds.values()):.0f} s"), flush=True)
    names = sorted(q.name for q in (out / "real").iterdir() if q.is_dir())
    print("\n" + table(names, out))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    from . import check

    line = Line("check")
    out, names = a.folder or recipes.OUT, a.names or list(check.CASES)
    _names(names)

    def say(text: str) -> None:
        line.end()
        print(text, flush=True)

    if a.baseline:
        return check.baseline(out, a.reps, names, Job(line), say)
    return check.check(out, a.reps, names, Job(line), not a.no_speed, say)


def cmd_others(a: argparse.Namespace) -> int:
    import os

    from .run import HOW_TO_COMPARE, report, score_others

    out = _out(a)
    found = score_others(out)
    if not found:
        print(HOW_TO_COMPARE.format(out=out, sep=os.sep))
        return 0
    for e in found:
        s = (e.picture or e.stack).found
        both = (("stack", e.stack), ("finished", e.picture))
        numbers = [f"{k} {v.number:.1f}" for k, v in both if v and v.number is not None]
        print(f"{e.recording}, {e.part}, {e.name}: {', '.join(numbers)}  (turned {s['turn_deg']:.1f}°, "
              f"{s['arcsec_per_px']:.3f}″ per px{', mirrored' if s['mirrored'] else ''}, gamma {s['gamma']:.2f})")
    report(out)
    print(f"Report: {out / 'report.md'}")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m planetary_stacker.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=None, help="where the recordings are (default: out/bench)")
    ap.add_argument("--threads", type=int, default=6, help="how many processor threads to use (default 6)")
    ap.add_argument("--quick", action="store_true", help="short recordings of 200 frames, in out/bench/quick")
    sub = ap.add_subparsers(dest="command", required=True)

    def changes(p: argparse.ArgumentParser) -> None:
        p.add_argument("--as", dest="name", default="now", help="the name of these results in the report (default: now)")
        p.add_argument("--stack", action="append", default=[], metavar="NAME=VALUE",
                       help="a StackSettings value other than the recipe's")
        p.add_argument("--finish", action="append", default=[], metavar="NAME=VALUE",
                       help="a FinishSettings value other than the recipe's")

    p = sub.add_parser("list", help="the standard recordings, and which are there")
    p.set_defaults(run=cmd_list)
    p = sub.add_parser("make", help="make the recordings that are missing")
    p.add_argument("names", nargs="*", help="recordings (default: all)")
    p.add_argument("--again", action="store_true", help="also those that are there")
    p.set_defaults(run=cmd_make)
    p = sub.add_parser("run", help="make, stack, finish, score, report")
    p.add_argument("names", nargs="*", help="recordings (default: all)")
    changes(p)
    p.add_argument("--stop", action="store_true", help="stop at the first problem and show where it is")
    p.set_defaults(run=cmd_run)
    p = sub.add_parser("compare", help="results of `run` side by side")
    p.add_argument("names", nargs="+", help="names given with --as; also: ideal, others/<program>")
    p.add_argument("--recordings", nargs="*", default=[], help="only these (default: all)")
    p.set_defaults(run=cmd_compare)
    p = sub.add_parser("score", help="files (TIFF, PNG, .stacker) against the truth of a recording")
    p.add_argument("files", nargs="+", type=Path, help="pictures: TIFF or PNG")
    p.add_argument("--truth", type=Path, required=True, help="the recording (.ser) or its folder")
    p.add_argument("--scale", type=float, help="arcsec per pixel, if known")
    p.add_argument("--kind", choices=("stack", "picture"), help="stack: linear, not sharpened")
    p.add_argument("--json", action="store_true", help="the numbers as JSON")
    p.set_defaults(run=cmd_score)
    p = sub.add_parser("real", help="stack the recordings in training_data and compare the halves")
    p.add_argument("words", nargs="*", help="parts of paths, e.g. jupiter/2024 (default: all)")
    changes(p)
    p.add_argument("--largest", type=float, default=2.5, help="leave out files larger than this many GB (default 2.5)")
    p.add_argument("--table", action="store_true", help="only show the results that are there")
    p.set_defaults(run=cmd_real)
    p = sub.add_parser("check", help="speed and results against this computer's baseline")
    p.add_argument("names", nargs="*", help="the small recordings to check (default: four of them)")
    p.add_argument("--baseline", action="store_true", help="keep the present results as the baseline")
    p.add_argument("--reps", type=int, default=2, help="how often each is timed; the fastest counts (default 2)")
    p.add_argument("--no-speed", action="store_true", help="slower is shown, but is no failure")
    p.set_defaults(run=cmd_check)
    p = sub.add_parser("others", help="score what other programs made; without files: what to do")
    p.set_defaults(run=cmd_others)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = parser().parse_args(argv)
    return a.run(a)

"""Speed and result, quickly: does a changed program still make the same picture, and how fast? (Like the imager's
tools/perf/check.py.)

    bash scripts/py.sh -m planetary_stacker.bench check --baseline     # before the change: keep what it makes, and how fast
    bash scripts/py.sh -m planetary_stacker.bench check                # after it: compare; exit code 1 when something is worse

It uses the short recordings (`--quick`), so it takes a minute or two. The baseline is for this computer only and is not in Git.
Times jump when other programs are working: the shortest of `reps` runs counts.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job
from . import recipes
from .run import Changes
from .score import Truth, halves, score

CASES = ("jupiter-good", "jupiter-poor", "jupiter-beside", "saturn", "moon-surface")
WORSE = 0.5  # points of a number
SLOWER = 1.25
SAME = 0.05  # % of the picture's brightness: less is resampling and rounding


def measure(name: str, out: Path, reps: int, job: Job, workers: int = 6) -> tuple[dict, dict]:
    """(numbers, pictures) of one case."""
    from .. import pipeline
    from ..core.analyse import analyse
    from ..io.recording import open_recording

    info = recipes.make(name, True, out, job.part(0, 0.3), workers)
    path = recipes.folder_of(name, True, out) / info["files"][0]["ser"]
    recipe = pipeline.recipe_for(path)
    best: dict[str, float] = {}

    def clock(what: str, t0: float) -> float:
        now = time.perf_counter()
        best[what] = min(best.get(what, 1e9), (now - t0) * 1000)
        return now

    for i in range(reps):
        part = job.part(0.3 + 0.6 * i / reps, 0.3 + 0.6 * (i + 1) / reps)
        t = time.perf_counter()
        rec = open_recording(path)
        analysis = analyse(rec, recipe.stack, part.part(0, 0.3))
        rec.close()
        t = clock("analyse", t)
        stack, _ = pipeline.stack_file(path, recipe.stack, part.part(0.3, 0.8), analysis=analysis)
        t = clock("stack", t)
        picture = pipeline.finish_stack(stack, recipe.finish, part.part(0.8, 1))
        clock("finish", t)
    truth = Truth.load(path)
    s, p = score(stack, truth, same_time=False), score(picture, truth, scale=stack.scale, outline=stack.outline)
    numbers = {"stack": s.number, "finished": p.number, "halves": halves(stack)["number"], "places": -100 * s.position}
    if p.moons:
        numbers["moons"] = -float(p.moon_error)
    numbers = {k: round(float(v), 3) for k, v in numbers.items()}  # more is better, for all of them
    return {"ms": {k: round(v, 1) for k, v in best.items()}, "numbers": numbers, "frames": stack.frames_total,
            "used": stack.frames_used}, \
           {"stack": stack.image, "finished": picture.image}


def files(out: Path) -> tuple[Path, Path]:
    return out / "baseline.json", out / "baseline"


def baseline(out: Path, reps: int, names: list[str], job: Job, say=print) -> int:
    where, pictures = files(out)
    pictures.mkdir(parents=True, exist_ok=True)
    data = {"made": time.strftime("%Y-%m-%d %H:%M"), "numpy": np.__version__, "opencv": cv2.__version__,
            "threads": os.cpu_count(), "cases": {}}
    if where.exists():
        data["cases"] = json.loads(where.read_text(encoding="utf-8"))["cases"]
    for i, name in enumerate(names):
        got, pics = measure(name, out, reps, job.part(i / len(names), (i + 1) / len(names)))
        data["cases"][name] = got
        np.savez(pictures / f"{name}.npz", **pics)
        say(f"{name:<16} {_line(got)}")
    where.write_text(json.dumps(data, indent=1), encoding="utf-8")
    say(f"Kept in {where}")
    return 0


def _line(got: dict) -> str:
    numbers, times = [f"{k} {v:.1f}" for k, v in got["numbers"].items()], [f"{k} {v:.0f} ms" for k, v in got["ms"].items()]
    return "  ".join(numbers) + "   " + "  ".join(times)


def check(out: Path, reps: int, names: list[str], job: Job, speed: bool = True, say=print) -> int:
    """0: nothing is worse than the baseline; 1: something is; 2: there is no baseline."""
    where, pictures = files(out)
    if not where.exists():
        say("There is no baseline yet: run `check --baseline` with the version to compare with")
        return 2
    base = json.loads(where.read_text(encoding="utf-8"))
    say(f"Against the baseline of {base['made']}")
    failed = 0
    for i, name in enumerate(names):
        old = base["cases"].get(name)
        if old is None:
            say(f"{name:<16} is not in the baseline")
            continue
        new, pics = measure(name, out, reps, job.part(i / len(names), (i + 1) / len(names)))
        lines = compare_case(old, new, speed)
        with np.load(pictures / f"{name}.npz") as z:
            for k in pics:
                lines.append(("ok", f"{k + ' pixels':<18}" + difference(z[k], pics[k])))
        failed += sum(state == "FAIL" for state, _ in lines)
        say(name)
        for state, text in lines:
            say(f"  {state:<5} {text}")
    say("Nothing is worse." if not failed else f"{failed} thing(s) worse than the baseline.")
    return 1 if failed else 0


def compare_case(old: dict, new: dict, speed: bool = True) -> list[tuple[str, str]]:
    """("ok" | "FAIL" | "slow", text) for each number and time."""
    lines = []
    for k, v in new["numbers"].items():
        if k not in old["numbers"]:
            lines.append(("ok", f"{k:<18}{'new':>9} -> {v:9.2f}   (not in the baseline)"))
            continue
        was = old["numbers"][k]
        lines.append(("FAIL" if v < was - WORSE else "ok", f"{k:<18}{was:9.2f} -> {v:9.2f}   {v - was:+.2f}"))
    for k, v in new["ms"].items():
        was = old["ms"].get(k, v)
        slow = v > was * SLOWER and v - was > 20
        lines.append((("FAIL" if speed else "slow") if slow else "ok",
                      f"{k + ', ms':<18}{was:9.0f} -> {v:9.0f}   x {v / max(was, 1e-3):.2f}"))
    return lines


def difference(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return f"another size: {a.shape[1]} x {a.shape[0]} -> {b.shape[1]} x {b.shape[0]}"
    if np.array_equal(a, b):
        return "exactly the same"
    d = 100 * float(np.sqrt(np.mean((a - b) ** 2))) / max(1e-9, float(np.percentile(a, 99)))
    return f"{d:.3f} % rms apart" + (" (the same picture)" if d < SAME else "")

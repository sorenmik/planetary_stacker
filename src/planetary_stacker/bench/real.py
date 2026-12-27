"""Our own stacker on real recordings, whose truth nobody knows: judged by how well the two halves of each stack agree.

    bash scripts/py.sh -m planetary_stacker.bench real jupiter saturn --as before

The recordings are in `training_data/` and are only read; the results go to `out/bench/real/<name>/`. The agreement has no way
to see what both halves do wrong in the same way (a seam, a wrong place): for that there are the simulated recordings, and the
eye. Compare only results of the same file.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..jobs import Job
from .run import Changes, stack_and_finish
from .score import halves

TRAINING = Path(__file__).resolve().parents[3] / "training_data"


@dataclass
class RealResult:
    file: str
    name: str
    frames: int = 0
    used: int = 0
    halves: dict = field(default_factory=dict)
    detail: float | None = None  # what the program itself says, arcsec or px
    seconds: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    problem: str = ""
    made: str = ""


def recordings(words: list[str], folder: Path = TRAINING, largest_gb: float = 4.0) -> list[Path]:
    """The files whose path contains one of the words (all, without words), the small ones first."""
    if not folder.is_dir():
        return []
    files = [p for p in folder.rglob("*") if p.suffix.lower() in (".ser", ".avi") and p.stat().st_size < largest_gb * 1e9]
    files = [p for p in files if not words or any(w.lower() in p.relative_to(folder).as_posix().lower() for w in words)]
    return sorted(files, key=lambda p: p.stat().st_size)


def run_real(path: Path, name: str, changes: Changes, out: Path, job: Job, folder: Path = TRAINING) -> RealResult:
    from ..io.save import save_picture

    label = path.relative_to(folder).as_posix()
    r = RealResult(label, name, made=time.strftime("%Y-%m-%d %H:%M"))
    to = out / "real" / name
    to.mkdir(parents=True, exist_ok=True)
    stem = f"{path.parent.name}--{path.stem}"
    try:
        stack, picture, r.seconds, r.notes = stack_and_finish(path, changes, job)
    except Exception as e:  # noqa: BLE001 (one bad file must not stop the others; the report names it)
        r.problem = f"{type(e).__name__}: {e}"
    else:
        r.frames, r.used, r.halves, r.detail = stack.frames_total, stack.frames_used, halves(stack), picture.detail_arcsec
        p = to / f"{stem}.png"
        p.unlink(missing_ok=True)
        save_picture(p, picture.image, bits=16)
    (to / f"{stem}.json").write_text(json.dumps(r.__dict__, indent=1, default=str), encoding="utf-8")
    return r


def load(out: Path, name: str) -> dict[str, RealResult]:
    found = [RealResult(**json.loads(p.read_text(encoding="utf-8"))) for p in sorted((out / "real" / name).glob("*.json"))]
    return {r.file: r for r in found}


def table(names: list[str], out: Path) -> str:
    """The results of these names side by side: number (0..100) of the agreement, and the finest detail on which the halves
    agree."""
    sets = {n: load(out, n) for n in names}
    files = sorted({f for s in sets.values() for f in s})
    lines = [f"{'':<58}" + "".join(f"{n[:30]:>32}" for n in names),
             f"{'':<58}" + f"{'agree  detail px    used     s':>32}" * len(names)]
    for f in files:
        row = f"{f[-56:]:<58}"
        for n in names:
            r = sets[n].get(f)
            if r is None:
                row += f"{'–':>32}"
            elif r.problem:
                row += f"{r.problem[:30]:>32}"
            else:
                row += f"{r.halves['number']:>10.1f}{r.halves['detail_px']:>8.2f}{r.used:>8}{sum(r.seconds.values()):>6.0f}"
        lines.append(row)
    for n in names:
        v = [r.halves["number"] for r in sets[n].values() if not r.problem]
        if v:
            lines.append(f"{n}: mean agreement {np.mean(v):.2f} over {len(v)} recordings")
    return "\n".join(lines)

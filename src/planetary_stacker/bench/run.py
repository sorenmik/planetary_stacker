"""The whole program on the test recordings: stack, finish, score, and a report with pictures.

Results are kept under a name (`--as before`), so that two versions of the program, or two settings, can be laid side by side:

    out/bench/results/<recording>/<part>/<name>.json, .png (finished), .strip.png (frame, stack, finished, truth)

Two names are special. **ideal** is no result of the program: the same frames put together with the true shifts and weighted by
the true sharpness of each place, which only the test bench knows. A stack that comes as far leaves nothing to win in the
alignment and the choice of frames.
**others/...** are files made by hand with other programs.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job
from ..model import Stack
from . import recipes
from .score import Score, Truth, _radius_map, _refine, _warp, compare, halves, score

TOGETHER = "together"
DEBAYER = {"RGGB": cv2.COLOR_BayerBG2RGB, "GRBG": cv2.COLOR_BayerGB2RGB, "GBRG": cv2.COLOR_BayerGR2RGB,
           "BGGR": cv2.COLOR_BayerRG2RGB}


@dataclass
class Entry:
    """One result of one part of a recording."""

    recording: str
    part: str
    name: str
    stack: Score | None = None
    picture: Score | None = None
    seconds: dict = field(default_factory=dict)  # "stack", "finish"
    frames: int = 0
    used: int = 0
    halves: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    made: str = ""

    def to_json(self) -> dict:
        return {k: v.to_json() if isinstance(v, Score) else v for k, v in self.__dict__.items()}

    @classmethod
    def from_json(cls, d: dict) -> Entry:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**{k: Score.from_json(v) if k in ("stack", "picture") and v else v for k, v in known.items()})


class Results:
    """The folder of all results."""

    def __init__(self, out: Path) -> None:
        self.folder = out / "results"

    def path(self, recording: str, part: str, name: str, end: str = ".json") -> Path:
        return self.folder / recording / part / f"{name.replace('/', '--')}{end}"

    def save(self, e: Entry) -> None:
        p = self.path(e.recording, e.part, e.name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(e.to_json(), indent=1, default=str), encoding="utf-8")

    def load(self, recording: str) -> dict[str, dict[str, Entry]]:
        """part -> name -> Entry"""
        out: dict[str, dict[str, Entry]] = {}
        for p in sorted((self.folder / recording).glob("*/*.json")):
            e = Entry.from_json(json.loads(p.read_text(encoding="utf-8")))
            out.setdefault(e.part, {})[e.name] = e
        return out


# --- with the true shifts --------------------------------------------------------------------------------------------


def colours_of(rec, raw: np.ndarray) -> np.ndarray:
    """A frame as float32 0..1, red-green-blue when it has colours (the simple debayering of OpenCV)."""
    if rec.bayer:
        a = (raw.astype(np.float32) * (65535.0 / rec.full)).astype(np.uint16)
        return cv2.cvtColor(a, DEBAYER[rec.bayer]).astype(np.float32) / np.float32(65535.0)
    return raw.astype(np.float32) / np.float32(rec.full)


POWERS = (1.0, 3.0, 6.0)  # of the sharpness, as weights: from nearly all frames alike to the sharpest few


def ideal(path: Path, truth: Truth, powers: tuple[float, ...] = POWERS, local: bool = True, workers: int = 6,
          job: Job | None = None,
          only: np.ndarray | None = None) -> list[np.ndarray]:
    """One stack for each power. Every frame is bent back by the shifts the simulated air gave it and turned to the truth's
    time; every place is weighted by how sharp the air left it (Strehl ratio to that power); raw pixels are put where they
    belong ("Bayer drizzle"), red and blue on green.
    local=False: frames are moved and weighted as a whole only. only: numbers of the frames to use."""
    from ..io.recording import open_recording
    from .seeing import Nodes
    from .simulate import Frames

    job = job or Job()
    rec, z = open_recording(path), truth.frames
    kinds = z["kind"]
    good = np.flatnonzero((kinds == 0) | ((kinds == 1) & (z["light"] > 0.5))) if only is None else np.asarray(only)
    h, w = rec.height, rec.width
    # the shifts in the truth's file are too far apart for this: the same air again, from its seed
    made = Frames(recipes.shot_of(truth.info))
    fine, coarse = Nodes((h, w), 16), Nodes((h, w), 48)
    number = np.clip(np.searchsorted(made.times, z["time"] - made.exposure / 2 - 2e-3), 0, made.n - 1)
    turned = _turning(truth, z["time"], (h, w))
    disk = np.ones((h, w), np.uint8) if truth.surface else (_radius_map(truth.outline, (h, w)) < 1).astype(np.uint8)
    places = [np.isin(np.arange(4).reshape(2, 2),
                      [k for k, c in enumerate(rec.bayer) if c == name]) for name in "RGB"] if rec.bayer else []
    masks = [np.tile(m, (h // 2 + 1, w // 2 + 1))[:h, :w].astype(np.float32) for m in places]

    def add(part: np.ndarray) -> tuple[list, list]:
        totals = [np.zeros((h, w, 3) if masks or rec.colour else (h, w), np.float32) for _ in powers]
        weights = [np.zeros(t.shape if masks else (h, w), np.float32) for t in totals]
        for i in part:
            t = made.times[number[i]] - made.first
            moments = [t + made.exposure * (m + 0.5) / made.shot.moments for m in range(made.shot.moments)]
            bent = fine.dense(np.mean([made.air.shift(m, fine.field) for m in moments], axis=0))
            tx, ty = turned(float(z["time"][i]))
            dx, dy = np.float32(made.xy[number[i]] - np.array([(w - 1) / 2, (h - 1) / 2]))
            x, y = tx + dx, ty + dy  # where it would be without air
            at = _at(bent, x, y)
            if local:
                # the bend is known for the places of the frame, where the light arrives
                at = _at(bent, x + at[..., 0], y + at[..., 1])
                mx, my = x + at[..., 0], y + at[..., 1]
                q = np.mean([_sharpness(made.air, m, coarse.field) for m in moments], axis=0)
                sharp = _at(coarse.dense(np.dstack([q, q]).astype(np.float32)), mx, my)[..., 0]
            else:
                mean = cv2.mean(at, disk)
                mx, my = x + np.float32(mean[0]), y + np.float32(mean[1])
                sharp = np.float32(z["strehl"][i])
            light = np.float32(z["light"][i])
            raw = rec.raw(int(i)).astype(np.float32) / np.float32(rec.full) - np.float32(truth.info["black"])
            if masks:
                seen = np.dstack([cv2.remap(raw * m, mx, my, cv2.INTER_LINEAR) for m in masks])
                there = np.dstack([cv2.remap(m, mx, my, cv2.INTER_LINEAR) for m in masks]) * light
            else:
                seen, there = cv2.remap(raw, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), light
            for p, total, weight in zip(powers, totals, weights):
                k = sharp ** np.float32(p) * light
                k = k[..., None] if seen.ndim == 3 and np.ndim(k) else k
                total += k * seen
                weight += (k * there)[..., 0] if weight.ndim == 2 and np.ndim(k) == 3 else k * there
            job.step(0.0, "Putting the frames together with the true shifts")
        return totals, weights

    with ThreadPoolExecutor(workers) as pool:
        sums = list(pool.map(add, np.array_split(np.sort(good), workers)))
    rec.close()
    out = []
    for k in range(len(powers)):
        total, weight = sum(t[k] for t, _ in sums), np.maximum(sum(v[k] for _, v in sums), 1e-12)
        out.append(_colours_together((total / (weight[..., None] if total.ndim > weight.ndim else weight)).astype(np.float32),
                                     truth))
    return out


def _sharpness(air, t: float, field_px: np.ndarray) -> np.ndarray:
    """The Strehl ratio (at 540 nm) of these places of the picture at time t."""
    phase = air.wavefronts(t, field_px.reshape(-1, 2)) * np.float32(2 * np.pi / (air.REF_NM * 1e-9))
    c, s = cv2.polarToCart(np.ones_like(phase.reshape(len(phase), -1)), phase.reshape(len(phase), -1))
    m = air.mask.ravel()
    return (((c @ m) ** 2 + (s @ m) ** 2) / m.sum() ** 2).reshape(field_px.shape[:-1])


def _colours_together(a: np.ndarray, truth: Truth) -> np.ndarray:
    """Red and blue moved so that they lie on the truth's as green does."""
    if a.ndim == 2 or not truth.colour:
        return a
    h, w = a.shape[:2]
    k = truth.enlarge
    start = np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5]])
    everywhere = np.ones(truth.perfect.shape[:2], np.float32)
    places = [_refine(truth.diffraction[..., c], np.ascontiguousarray(a[..., c]), start, everywhere, (4.0, 3.0),
                      turn_and_size=False)[0] for c in range(3)]
    return np.dstack([_warp(np.ascontiguousarray(a[..., c]), np.array([[1, 0, d[0]], [0, 1, d[1]]]), (h, w),
                            float(a[..., c].min()))
                      for c, d in enumerate(m[:, 2] - places[1][:, 2] for m in places)])


def _at(field_px: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(field_px, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _turning(truth: Truth, times: np.ndarray, shape: tuple[int, int]):
    """t -> (x, y): where the places of the truth's picture are on an undisturbed picture at t: the planet's and the field's
    rotation."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    if truth.surface:
        return lambda t: (xx, yy)
    from ..geometry.derotate import turn_maps
    from ..geometry.planet import PlanetView
    from .recipes import shot_of
    from .simulate import Frames, outline_of

    f = Frames(shot_of(truth.info), screens=False)
    key = f.shot.key
    knots = np.linspace(times[0], times[-1], max(2, int((times[-1] - times[0]) / 10) + 1))
    to = PlanetView.for_time(key, truth.time, truth.outline)
    maps = []
    for t in knots:
        o = outline_of(f.scene.view(t), f.geometry.px_to_sky(t) * f.shot.scale, ((shape[1] - 1) / 2, (shape[0] - 1) / 2))
        m = turn_maps(PlanetView.for_time(key, float(t), o), to, shape)
        k = np.clip((m.rho - 0.99) / 0.01, 0, 1)
        maps.append((m.x * (1 - k) + m.sky_x * k, m.y * (1 - k) + m.sky_y * k))

    def at(t: float) -> tuple[np.ndarray, np.ndarray]:
        u = float(np.interp(t, knots, np.arange(len(knots))))
        i = min(int(u), len(knots) - 2)
        c = np.float32(u - i)
        return maps[i][0] * (1 - c) + maps[i + 1][0] * c, maps[i][1] * (1 - c) + maps[i + 1][1] * c

    return at


def with_true_shifts(path: Path, truth: Truth, workers: int = 6, job: Job | None = None) -> Score:
    """What perfect alignment gives on this recording: the best of the powers of `ideal`."""
    scores = [score(a, truth, scale=truth.scale) for a in ideal(path, truth, workers=workers, job=job)]
    best = max(range(len(scores)), key=lambda k: (scores[k].number if scores[k].number is not None else -scores[k].invented))
    scores[best].found["power"] = POWERS[best]
    scores[best].found["numbers"] = [s.number for s in scores]
    return scores[best]


# --- running the program --------------------------------------------------------------------------------------------


@dataclass
class Changes:
    """What is different from the program's own choice: NAME=VALUE pairs of StackSettings and FinishSettings."""

    stack: list[str] = field(default_factory=list)
    finish: list[str] = field(default_factory=list)


def stack_and_finish(path: Path, changes: Changes, job: Job):
    """(stack, picture, seconds, notes): as the program does it by itself, with the recipe for this object."""
    from .. import pipeline
    from ..cli import _changed

    recipe = pipeline.recipe_for(path)
    t0 = time.perf_counter()
    stack, notes = pipeline.stack_file(path, _changed(recipe.stack, changes.stack), job.part(0, 0.9))
    t1 = time.perf_counter()
    picture = pipeline.finish_stack(stack, _changed(recipe.finish, changes.finish), job.part(0.9, 1))
    return stack, picture, {"stack": round(t1 - t0, 2), "finish": round(time.perf_counter() - t1, 2)}, notes


def noise_left(stack: Stack, picture) -> float | None:
    """The noise after sharpening, % of the object's brightness: how much the sharpened picture changes when as much noise as the
    stack has is added to it once more (the difference of the halves is such noise). None: no halves, or no way to tell."""
    from ..finish.which import finisher_for

    more = 0.5 * (np.asarray(stack.half_a, np.float32) - np.asarray(stack.half_b, np.float32))
    wide = picture.info.get("blur_px")
    if not more.any() or not wide:
        return None
    settings = replace(picture.settings, psf_fwhm=float(wide) * (stack.scale or 1.0))  # (the same blur for both)
    ways = [finisher_for(s) for s in (stack, replace(stack, image=stack.image + more))]
    if not all(hasattr(w, "linear") for w in ways):
        return None
    once, twice = (w.linear(settings)[0] for w in ways)
    once, twice = (v.mean(axis=2) if v.ndim == 3 else v for v in (once, twice))
    on = cv2.erode((once > 0.3 * np.percentile(once, 98)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return 100 * float((twice - once)[on].std() / once[on].mean()) if on.sum() > 100 else None


def judged(recording: str, part: str, name: str, stack: Stack, picture, truth: Truth, seconds: dict, notes: list,
           results: Results,
           frame: np.ndarray | None = None) -> Entry:
    if stack.time and not truth.surface and abs(stack.time - truth.time) > 2:
        truth = truth.at(stack.time)
    s, p = score(stack, truth), score(picture, truth, scale=stack.scale, outline=stack.outline, there=stack.weight)
    p.noise = noise_left(stack, picture)
    e = Entry(recording, part, name, s, p, seconds, stack.frames_total, stack.frames_used, halves(stack),
              {"stack": stack.settings.to_json(), "finish": picture.settings.to_json()}, list(notes),
              time.strftime("%Y-%m-%d %H:%M"))
    results.save(e)
    from ..io.save import save_picture
    p = results.path(recording, part, name, ".png")
    p.unlink(missing_ok=True)
    save_picture(p, picture.image, bits=16)
    write_picture(results.path(recording, part, name, ".strip.png"), strip(truth, e, frame))
    return e


def run_recording(name: str, as_name: str, changes: Changes, job: Job, quick: bool = False, out: Path | None = None,
                  workers: int = 6,
                  with_ideal: bool = True) -> list[Entry]:
    """Makes the recording if it is missing, stacks, finishes and scores each of its files; files that belong together also as
    one."""
    info = recipes.make(name, quick, out, job.part(0, 0.3), workers)
    folder = recipes.folder_of(name, quick, out)
    results = Results(folder.parent)
    sers = [folder / f["ser"] for f in info["files"]]
    # (of ten files in a row, one tells enough by itself)
    scored = [sers[len(sers) // 2]] if len(sers) > 4 else sers
    job, stacks, entries = job.part(0.3, 1), [], []
    for i, p in enumerate(sers):
        part = job.part(0.9 * i / len(sers), 0.9 * (i + 1) / len(sers))
        stack, picture, seconds, notes = stack_and_finish(p, changes, part.part(0, 0.8))
        stacks.append(stack)
        if p not in scored:
            continue
        truth = Truth.load(p)
        label = part_name(p, sers)
        entries.append(judged(name, label, as_name, stack, picture, truth, seconds, notes, results, best_frame(p, truth)))
        if with_ideal and not results.path(name, label, "ideal").exists():
            part.step(0.8, "For comparison: put together with the true shifts")
            s = with_true_shifts(p, truth, workers)
            e = Entry(name, label, "ideal", s, None, {}, stack.frames_total, stack.frames_total,
                      made=time.strftime("%Y-%m-%d %H:%M"))
            results.save(e)
    if len(sers) > 1 and (e := _together(name, as_name, sers, stacks, changes, job.part(0.9, 1), results)):
        entries += e
    return entries


def part_name(p: Path, all_of_them: list[Path]) -> str:
    if len(all_of_them) == 1:
        return "whole"
    ends = [q.stem.split("-")[-1] for q in all_of_them]
    return p.stem.split("-")[-1] if len(set(ends)) == len(ends) else p.stem


def _together(name: str, as_name: str, sers: list[Path], stacks: list[Stack], changes: Changes, job: Job,
              results: Results) -> list[Entry]:
    from .. import pipeline
    from ..cli import _changed

    t0 = time.perf_counter()
    recipe = pipeline.recipe_for(sers[0])
    if stacks[0].surface:
        from ..mosaic.make import join
        joined = join(stacks, job=job.part(0, 0.7)).stack
    elif name == "jupiter-long":
        from ..geometry.derotate import derotate
        joined = derotate(stacks, job=job.part(0, 0.7))
    else:
        return []
    t1 = time.perf_counter()
    picture = pipeline.finish_stack(joined, _changed(recipe.finish, changes.finish), job.part(0.7, 1))
    seconds = {"stack": round(t1 - t0, 2), "finish": round(time.perf_counter() - t1, 2)}
    middle = sers[len(sers) // 2]
    return [judged(name, TOGETHER, as_name, joined, picture, Truth.load(middle), seconds, list(joined.info.get("notes", [])),
                   results)]


def best_frame(path: Path, truth: Truth) -> np.ndarray:
    """The sharpest frame, laid on the truth."""
    from ..io.recording import open_recording

    z = truth.frames
    i = int(np.argmax(np.where(z["kind"] == 0, z["strehl"], -1)))
    rec = open_recording(path)
    a = colours_of(rec, rec.raw(i))
    rec.close()
    h, w = truth.perfect.shape[:2]
    k = 1 / truth.enlarge
    m = np.array([[k, 0, z["x"][i] - (w - 1) / 2 * k], [0, k, z["y"][i] - (h - 1) / 2 * k]])
    return _warp(a, m, (h, w), 0.0, cv2.INTER_LINEAR)


# --- pictures -------------------------------------------------------------------------------------------------------


def write_picture(path: Path, rgb: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix, rgb[..., ::-1] if rgb.ndim == 3 else rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(str(path))


def strip(truth: Truth, e: Entry, frame: np.ndarray | None = None, size: int = 320) -> np.ndarray:
    """Side by side, all laid on the truth and shown with the same brightness: frame, stack, finished, difference, truth."""
    h, w = truth.perfect.shape[:2]
    if truth.outline:
        o = truth.outline.scaled(truth.enlarge)
        half = min(1.15 * o.radius * (2.35 if truth.info["shot"]["key"] == "saturn" else 1.0), max(h, w) / 2)
        cx, cy = o.cx, o.cy
    else:
        half, cx, cy = min(size * 0.75, min(h, w) / 2), (w - 1) / 2, (h - 1) / 2
    k = 2 * half / size
    m = np.array([[k, 0, cx - half], [0, k, cy - half]])
    top = np.percentile(truth.diffraction[::4, ::4], 99.8, axis=(0, 1)).max()

    def shown(a: np.ndarray, title: str, low: float = 0.0, high: float | None = None, power: float = 0.7) -> np.ndarray:
        if k > 1:
            a = cv2.GaussianBlur(a, (0, 0), 0.35 * k)
        a = _warp(a, m, (size, size), low, cv2.INTER_LINEAR if k > 1 else cv2.INTER_CUBIC)
        a = (np.clip((a - low) / ((high or top) - low), 0, 1) ** power * 255).astype(np.uint8)
        a = np.ascontiguousarray(a if a.ndim == 3 else cv2.cvtColor(a, cv2.COLOR_GRAY2RGB))
        for colour, thick in (((0, 0, 0), 3), ((255, 220, 120), 1)):
            cv2.putText(a, title, (6, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thick, cv2.LINE_AA)
        return a

    panels = []
    if frame is not None:
        black = np.percentile(frame[::4, ::4], 1) if not truth.surface else 0.0
        panels.append(shown(frame - np.float32(black), "sharpest frame"))
    if e.stack is not None and e.stack.aligned is not None:
        panels.append(shown(e.stack.aligned, f"stack {e.stack.number:.0f}" if e.stack.number is not None else "stack"))
    if e.picture is not None and e.picture.aligned is not None:
        a = e.picture.aligned
        # (it is laid on the truth by the disk's brightness, which lifts or lowers the sky, each colour's by itself)
        sky = 0.0 if truth.surface else np.percentile(a[::4, ::4], 1, axis=(0, 1)).astype(np.float32)
        panels.append(shown(a - sky, f"finished {e.picture.number:.0f}" if e.picture.number is not None else "finished"))
        t = truth.perfect if a.ndim == truth.perfect.ndim else truth.perfect.mean(axis=2)
        d = a - t
        d = d.mean(axis=2) if d.ndim == 3 else d
        panels.append(shown(d.astype(np.float32), "finished - truth, x 5", -top / 10, top / 10, 1.0))
    panels += [shown(truth.diffraction, "truth through the telescope"), shown(truth.perfect, "truth")]
    return np.hstack(panels)


# --- the report -----------------------------------------------------------------------------------------------------


def report(out: Path, names: list[str] | None = None) -> str:
    """All results as Markdown; also written to `report.md` beside the recordings."""
    results = Results(out)
    names = names or [n for n in recipes.RECIPES if (results.folder / n).exists()]
    columns = ("recording", "result", "stack", "true shifts", "finished", "finest detail", "strength", "rims", "noise",
               "limb in / out", "seam", "places",
               "invented", "s")
    head = [f"| {' | '.join(columns)} |", "|---|---" + "|--:" * (len(columns) - 2) + "|"]
    rows, sections, sums = [], [], {}

    def n(v, fmt: str = "{:.1f}") -> str:
        return "–" if v is None else fmt.format(v)

    for name in names:
        parts = results.load(name)
        if not parts:
            continue
        sections += ["", f"## {name}", "", recipes.RECIPES[name].what + "."]
        for part, entries in parts.items():
            top = entries["ideal"].stack.number if "ideal" in entries and entries["ideal"].stack else None
            for e in entries.values():
                if e.name == "ideal":
                    continue
                s, p = e.stack, e.picture
                q = p or s
                where = name if part == "whole" else f"{name}, {part}"
                both = (("stack", s), ("finished", p))
                seams = ", ".join(f"{k} {v.seam:.1f} %" for k, v in both if v and v.has_seam) or "none"
                cells = [where, e.name, n(s and s.number), n(top), n(p and p.number), n(q.detail_arcsec, "{:.2f}″"),
                         n(p and p.strength, "{:.2f}"), n(p and p.rims, "{:.1f} %"), n(p and p.noise, "{:.2f} %"),
                         f"{n(q.ring_in)} / {n(q.ring_out)} %", seams, n(q.position, "{:.3f}″"), n(q.invented, "{:.2f} %"),
                         n(sum(e.seconds.values()) if e.seconds else None, "{:.0f}")]
                rows.append(f"| {' | '.join(cells)} |")
                if s and s.number is not None and p and p.number is not None:
                    sums.setdefault(e.name, []).append((s.number, p.number))
            sections += ["", f"**{part}**" if part != "whole" else "", ""]
            for e in entries.values():
                picture = results.path(name, part, e.name, ".strip.png")
                if picture.exists():
                    sections += [f"{e.name}: {e.used} of {e.frames} frames", "",
                                 f"![{name}, {part}, {e.name}]({picture.relative_to(out).as_posix()})", ""]
            for kind in ("stack", "picture"):
                have = {e.name: getattr(e, kind) for e in entries.values() if getattr(e, kind)}
                if have:
                    sections += [f"{'The stack' if kind == 'stack' else 'The finished picture'}:", "", "```", compare(have),
                                 "```", ""]
    means = [f"* **{k}**: stacks {np.mean([a for a, _ in v]):.1f}, finished pictures {np.mean([b for _, b in v]):.1f} "
             f"(mean of {len(v)})" for k, v in sums.items()]
    text = "\n".join(["# Test bench", "",
                      f"Written {time.strftime('%Y-%m-%d %H:%M')}. What the numbers mean: `planetary_stacker/bench/score.py`. "
                      "0 to 100 is only for comparing results of the same recording. \"true shifts\": a stack of the same "
                      "frames, put in place with the shifts that only the simulation knows.", "",
                      *means, "", *head, *rows, *sections, ""])
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


# --- files of other programs ----------------------------------------------------------------------------------------


def score_others(out: Path, names: list[str] | None = None) -> list[Entry]:
    """Scores every picture in out/bench/others/<recording>/[<part>/]: `<program>.tif` (or .png); a name that ends in `-stack`
    is an unsharpened stack."""
    found = []
    results = Results(out)
    for folder in sorted(p for p in (out / "others").glob("*") if p.is_dir()):
        name = folder.name
        if name not in recipes.RECIPES or names and name not in names:
            continue
        sers = sorted((out / name).glob("*.ser"))
        for f in sorted(q for q in folder.rglob("*") if q.suffix.lower() in (".tif", ".tiff", ".png")):
            part = f.parent.name if f.parent != folder else "whole"
            fits = [p for p in sers if part_name(p, sers) == part]
            truth = Truth.load(fits[0] if fits else sers[len(sers) // 2])
            linear = f.stem.endswith("-stack")
            program = "others/" + f.stem.removesuffix("-stack")
            old = results.path(name, part, program)
            e = Entry.from_json(json.loads(old.read_text(encoding="utf-8"))) if old.exists() else Entry(name, part, program)
            s = score(f, truth, kind="stack" if linear else "picture")
            setattr(e, "stack" if linear else "picture", s)
            e.made = time.strftime("%Y-%m-%d %H:%M")
            results.save(e)
            write_picture(results.path(name, part, program, ".strip.png"), strip(truth, e))
            found.append(e)
    return found


HOW_TO_COMPARE = """\
The bar to beat: the same recordings through other programs. It needs a person at the screen, once.

1. Make the recordings (about 5 GB):

       bash scripts/py.sh -m planetary_stacker.bench make

2. In each program, open the .ser files in {out}{sep}<recording>{sep}
   Start with these: jupiter-good, jupiter-poor, saturn, moon-surface. The others when there is time.

   AutoStakkert 4      Planet (for moon-surface and sun-surface: Surface), Laplace, noise robust 4 or as you like it.
                       Analyse, then stack the best 25 % (jupiter-poor: 10 %). Let it place the alignment points, with
                       48 px (planets) or 104 px (surfaces). No drizzle, no "sharpened" copy. Save as TIFF, 16 bit.
                       Then the wavelets of RegiStax 6 or waveSharp on that file, as you would do it for a picture to
                       show. Save as 16-bit TIFF or PNG.
   WinJUPOS            Only for jupiter-long: stack each of the 10 files, sharpen a little, measure and derotate them
                       together (object: Jupiter; the times are in the file names and are right).
   PlanetEngine Free   Open the file, let it do everything by itself, export 16 bit.

3. Put the results here, one folder for each recording:

       {out}{sep}others{sep}<recording>{sep}autostakkert-stack.tif       the stack, not sharpened (ends in "-stack")
       {out}{sep}others{sep}<recording>{sep}autostakkert.tif             the finished picture
       {out}{sep}others{sep}<recording>{sep}planetengine.png

   Recordings of several files have one more folder for the part, named as in the report: moon-surface{sep}left,
   mars-mono-rgb{sep}R, jupiter-long{sep}together. The pictures may be turned, mirrored, enlarged, cropped at the sky and
   have any gamma: the bench finds that out.

4. This scores them and puts them into {out}{sep}report.md beside our own:

       bash scripts/py.sh -m planetary_stacker.bench others

For a fair comparison write down the settings you used, and stop when you would stop for a picture of your own.
"""

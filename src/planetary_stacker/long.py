"""A recording that lasts longer than the planet's rotation allows (tasks Q15 and Q16).

While Jupiter is recorded it turns: after some two minutes the clouds in the middle of the disk have moved by as much as the
telescope can show, and what is added up over a longer time is smeared. So a longer recording is cut into pieces that are short
enough. Each is stacked as a recording of its own, and the stacks are turned to the middle of the recording and added up, as the
recordings of a night are (geometry/derotate.py).

Turning every single frame inside the stack (geometry/frames.py, the setting "frames") does the same in the middle of the disk,
but not at its edge: there the clouds' path and the outline, which stays where it is, are less than a pixel apart, and the grid
that bends the frames is far coarser. After half an hour the edge is ragged. Stacks are turned pixel by pixel, with the darker
limb and the moons taken out first.
"""
from __future__ import annotations

import json
import logging
import math
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .io.parts import Part
from .io.recording import Recording
from .jobs import Job
from .model import Meta, Outline, Stack, StackSettings, Value

log = logging.getLogger(__name__)

# Measured on a simulated Jupiter (bench "jupiter-long"), points of 100 against one stack of everything: at 1.3 times the limit
# 0.6 worse, at 1.75 times the same, at 2.3 times 1.7 better, at 3 times 5, at 10 times 11. Pieces of 0.5 to 2 times the limit
# and shares of 10 to 40 % of the frames give the same within a point.
START = 2.0  # a recording is cut when it lasts longer than this many times the rotation limit ...
PIECE = 1.0  # ... into pieces of at most this many times the limit
FEWEST = 100  # frames in a piece, on average: with fewer the pieces are made longer
APERTURE = 250.0  # mm, when the telescope is not known
SAID, MADE = "The recording lasts ", ". So it was stacked in "  # how the notes about it begin and go on
TURNED = "which were derotated to its middle and stacked"
_TURNED = (TURNED, "which were turned to its middle and added up")  # (as files of older versions say it)
TURNING = ("jupiter", "saturn", "mars")  # on the others an amateur's telescope shows nothing that turns


def limit_s(meta: Meta, object_key: str | None, time: float | None) -> float | None:
    """How long one recording may be before the planet's rotation smears its finest detail. None: not known, or it does not
    turn."""
    from planetary_imager.bodies.ephemeris import view
    from planetary_imager.bodies.info import blur_allowed, rotation_limit_s

    if not object_key or object_key in ("moon", "sun", "sun-halpha"):
        return None
    try:
        bv = view(object_key, datetime.fromtimestamp(time, timezone.utc) if time else None)
        return rotation_limit_s(bv, blur_allowed(meta.get_value("aperture_mm") or APERTURE, meta.get_value("scale")))
    except (KeyError, ValueError, OverflowError):
        return None


def pieces(seconds: float | None, limit: float | None) -> int:
    """Into how many pieces a recording of this length is cut; 1: it is stacked in one go."""
    if not seconds or not limit or seconds <= START * limit:
        return 1
    return math.ceil(seconds / (PIECE * limit) - 1e-6)


def pieces_for(meta: Meta, object_key: str | None, seconds: float | None, time: float | None) -> int:
    """`pieces` for a recording that need not be open."""
    if not seconds or object_key not in TURNING:
        return 1
    return pieces(seconds, limit_s(meta, object_key, time))


def settled(settings: StackSettings, count: int) -> StackSettings:
    """The settings with "auto" replaced by "off" for a recording that is not cut: the same stack, so the same work."""
    return replace(settings, derotate="off") if settings.derotate == "auto" and count < 2 else settings


def same_work(a: StackSettings | dict, b: StackSettings | dict, count: int) -> bool:
    """Whether a recording that is cut into `count` pieces ("auto") comes out the same with both settings."""
    a, b = (settled(s if isinstance(s, StackSettings) else StackSettings.from_json(s), count) for s in (a, b))
    return a == b


def cut(rec: Recording, count: int) -> list[Part]:
    """The recording in `count` pieces of the same length, one after the other. Those with hardly a frame in them (the recording
    paused) are left out."""
    t = np.maximum.accumulate(np.asarray(rec.times, np.float64))
    at = np.searchsorted(t, np.linspace(t[0], t[-1], count + 1)[1:-1], "left")
    edges = [0, *(int(i) for i in at), rec.n]
    least = max(2, min(FEWEST, rec.n // count) // 4)
    return [Part(rec, a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= least]


def _fit(rec: Recording, settings: StackSettings, count: int) -> int:
    """No more pieces than have frames enough, and than the memory holds at the same time."""
    from .core.frames import free_memory
    from .core.stacker import MEMORY_SHARE
    channels = 3 if rec.bayer or rec.colour else 1
    pixels = rec.width * rec.height * float(settings.enlarge or 1.0) ** 2
    each = pixels * ((3 * channels + 1) * 4 * 2 + 40)  # the stack, its flattened copy while it is turned, and the maps for that
    free = free_memory()
    room = int((4e9 if free is None else 0.5 * MEMORY_SHARE * free) // each)
    return max(1, min(count, rec.n // FEWEST, max(room, 2)))


def smeared(seconds: float, limit: float) -> str:
    from planetary_imager.bodies.info import fmt_duration
    return f"{SAID}{fmt_duration(seconds)}, and the planet's rotation smears its finest detail after {fmt_duration(limit)}"


def told(notes: list[str]) -> list[str]:
    """Of the notes about a stack the one that says it was made in pieces."""
    return [t for t in notes if t.startswith(SAID) and MADE in t]


def turned(notes: list[str]) -> bool:
    """Whether the notes about a stack say that it was made of pieces of the recording, turned and added up."""
    return any(w in t for t in told(notes) for w in _TURNED)


def derotated(info: dict) -> bool:
    """Whether a stack is made of pieces of one recording, derotated and stacked. info: `Stack.info`. (Where derotation did not
    help it is the best of the pieces.)"""
    helped = (info.get("derotation") or {}).get("helped") or {}
    return bool(info.get("pieces")) and helped.get("helped", True)


def derotated_in(project: Path | None) -> bool:
    """The same for a project file, without reading its pictures."""
    try:
        with np.load(project, allow_pickle=False) as z:
            return derotated(json.loads(str(z["head"]))["info"])
    except (OSError, KeyError, TypeError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def stack_pieces(rec: Recording, settings: StackSettings, count: int, limit: float, job: Job | None = None,
                 calibration=None, analysis=None) -> tuple[Stack | None, list[str]]:
    """The recording stacked in `count` pieces, which are turned to its middle and added up. (None, why) when they cannot be
    turned: then it has to be stacked in one go. analysis: when all its frames were measured before, for the impacts in it."""
    from .core import impact
    from .core import turned as turned_over
    from .core.stacker import fit_in_memory, stack_recording
    from .geometry.derotate import derotate_if_it_helps
    from .geometry.fit import find_orientation, size_note, take_scale, way_known
    from .io import singles
    from .pipeline import place

    job = job or Job()
    parts = cut(rec, _fit(rec, settings, count))
    said = smeared(rec.times[-1] - rec.times[0], limit)
    if len(parts) < 2:
        return None, [f"{said}. It has too few frames to be cut into pieces"]
    one = replace(settings, derotate="off", surface=False)  # (a piece without a whole planet cannot be turned)
    fit_in_memory(rec, one, 1, max(p.n for p in parts))  # (each piece would be refused, and taken for one with clouds)
    stacks, notes, lost = [], [], 0
    seen: list[tuple[int, list[dict]]] = []  # possible impacts: (first frame of the piece, what was found in it)
    known = analysis.info.get("impacts") if analysis is not None else None  # (None: not looked for)
    for k, p in enumerate(parts):
        now = job.part(0.92 * k / len(parts), 0.92 * (k + 1) / len(parts))
        now.step(0.0, f"Piece {k + 1} of {len(parts)}")
        if k and known is None and impact.LOOK:
            seen += _at_cut(rec, p.start, one, calibration, now.part(0.0, 0.1))
            now = now.part(0.1, 1.0)
        try:
            st = stack_recording(p, one, now, calibration=calibration)
        except ValueError as e:  # (clouds all through it: no frame can be used)
            log.info("%s, piece %d: %s", rec.path.name, k + 1, e)
            lost += 1
            continue
        why = place(st)
        o = st.outline.scaled(1 / (st.settings.enlarge or 1.0)) if st.info.get("outline") else None
        seen.append((p.start, _from_middle(st.info.pop("impacts", None) or [], o)))
        if st.outline is None or not st.info.get("outline"):
            lost += 1
            notes += [n for n in why if n not in notes]
        else:
            stacks.append(st)  # (what is said of it, all pieces together settle)
    if len(stacks) < 2:
        return None, [f"{said}. Its pieces could not be turned", *notes[:1]]
    job.step(0.92, "Turning the pieces")
    way, over = [], turned_over.of_stacks(stacks) if rec.meta.get_value("turned_over_s") is None else []
    if any(over):
        way = [_lay(stacks, over, rec)]
    if any(over) or not way_known(stacks):
        found = find_orientation(stacks, laid=any(over))
        way.append(found.sentence)
    # one image scale for all of them: the measured one when most pieces say so, and not when only a few poor ones do
    other = [st.info["outline"]["scale"] for st in stacks if st.info["outline"].get("other_size")]
    measured = float(np.median(other)) if 2 * len(other) > len(stacks) else None
    typed = rec.meta.source("scale") == "typed in"
    for st in stacks:
        take_scale(st, None if typed else measured)
    result, helped = derotate_if_it_helps(stacks, job=job.part(0.93, 1.0))
    singles.keep(result, stacks)
    _tell_all(result, rec, settings, stacks, len(parts))
    if any(over):
        _doubt_north(result.meta)
    take_scale(result, None if typed else measured)
    if known is not None or impact.LOOK:  # (no entry: not looked for)
        # (the frames may have been measured before the recording's time was corrected)
        known = [{**e, "time": float(rec.times[e["frame"]])} for e in known or []]
        result.info["impacts"] = impact.joined([*seen, (0, _from_middle(known, None))])
        _place_impacts(result, stacks)
    text = f"{said}{MADE}{len(parts)} pieces, "
    text += (TURNED if helped is None or helped.helped else
             "but adding them up did not help. This is the best of them")
    if lost:
        text += f" ({lost} of them could not be used)"
    size = []
    if measured:
        written = rec.meta.get_value("scale") / (result.settings.enlarge or 1.0)
        size = [size_note(rec.meta.get_value("object"), written, measured, typed)]
    return result, [text, *([helped.sentence] if helped is not None else []), *way, *size]


def _doubt_north(meta: Meta) -> None:
    """Where north was is written for one side of the flip, and nobody knows for which."""
    for name in ("north_deg", "north_end_deg"):
        if (v := meta.get(name)) is not None and v.source != "typed in":
            meta[name] = Value(v.value, "assumed")


def _lay(stacks: list[Stack], over: list[bool], rec: Recording) -> str:
    """The telescope turned over, and only the pictures tell: the pole of the pieces that are upside down (`over`) goes to the
    other end of the axis. Returns what the user should know."""
    from planetary_imager.bodies.info import fmt_duration

    from .pipeline import place
    pole = None
    for s, now in zip(stacks, over):
        _doubt_north(s.meta)
        place(s)
        p = s.outline.pole_deg - (180.0 if now else 0.0)
        if pole is not None and abs((p - pole + 180.0) % 360.0 - 180.0) > 90:  # (one picture often does not tell the ends apart)
            p += 180.0
        pole = p % 360.0
        s.outline = replace(s.outline, pole_deg=(pole + (180.0 if now else 0.0)) % 360.0)
    first = next(k for k, now in enumerate(over) if now)
    at = next((s.info["turned_over"]["time"] for s in stacks[first - 1:first + 1] if "turned_over" in s.info), None)
    when = fmt_duration(float((at or (stacks[first - 1].last + stacks[first].first) / 2) - rec.times[0]))
    return (f"The telescope turned over to the other side of the pier (meridian flip) {'' if at else 'about '}{when} into the "
            "recording. The pieces after that were upside down, and were turned round")


CUT_S = 9.0  # seconds before and after a cut that are looked at once more for impacts


def _at_cut(rec: Recording, start: int, settings: StackSettings, calibration, job: Job) -> list[tuple[int, list[dict]]]:
    """The possible impacts that the cut at this frame went through: [(first frame that was looked at, what was found)]."""
    from .core.analyse import analyse
    t = np.asarray(rec.times, np.float64)
    a, b = (int(i) for i in np.searchsorted(t, (t[start] - CUT_S, t[start] + CUT_S)))
    if b - a < 50:
        return []
    found = analyse(Part(rec, a, b), settings, job, calibration)
    return [(a, _from_middle(found.info.get("impacts") or [], None))]


def _from_middle(found: list[dict], o: Outline | None) -> list[dict]:
    """The impacts of one piece, with x and y from the planet's middle: every piece has a reference picture of its own.
    o: the outline that was found on the piece; None: from the middle as the frames were measured (dx, dy)."""
    return [{**e, "x": e["dx"] if o is None else e["x"] - o.cx, "y": e["dy"] if o is None else e["y"] - o.cy} for e in found]


def _place_impacts(result: Stack, stacks: list[Stack]) -> None:
    """The impacts' places on the finished stack, and with them their latitude and longitude."""
    from .core.impact import place_on
    o = result.outline.scaled(1 / (result.settings.enlarge or 1.0))
    for e in result.info["impacts"]:
        near = min(stacks, key=lambda s: abs(s.time - e["time"]))
        t = math.radians(o.pole_deg - near.outline.pole_deg)  # (on an alt-azimuth mount the picture turns meanwhile)
        x, y = e["x"], e["y"]
        e["x"] = round(o.cx + x * math.cos(t) - y * math.sin(t), 2)
        e["y"] = round(o.cy + x * math.sin(t) + y * math.cos(t), 2)
    place_on(result)


def _tell_all(result: Stack, rec: Recording, settings: StackSettings, stacks: list[Stack], count: int) -> None:
    """What the result says about itself is about the whole recording, not about the piece it was drawn on."""
    measured = {k: v for k, v in result.meta.items() if result.meta.source(k) == "measured"}
    result.meta = type(rec.meta)(rec.meta)
    flip = rec.meta.get_value("turned_over_s")
    if flip is not None and rec.times is not None and result.time is not None and result.time - rec.times[0] >= flip:
        result.meta.after_flip()  # (it is turned as the piece in the middle)
    result.meta.update(measured)
    shares = [s.settings.percent for s in stacks if s.settings.percent]
    result.settings = replace(result.settings, derotate=settings.derotate,
                              percent=float(round(np.mean(shares), 1)) if shares else result.settings.percent)
    result.frames_total = rec.n
    info = result.info
    info["derotated"] = True
    info["pieces"] = count
    info.pop("turned_over", None)  # (that of one piece)
    info["frames_good"] = sum(int(s.info.get("frames_good", 0)) for s in stacks)
    left_out: dict[str, int] = {}
    for s in stacks:
        for why, n in (s.info.get("left_out") or {}).items():
            left_out[why] = left_out.get(why, 0) + n
    info["left_out"] = left_out
    info["seconds"] = round(sum(float(s.info.get("seconds", 0.0)) for s in stacks), 2)
    if not all(s.info.get("graphics_card") for s in stacks):
        info["graphics_card"] = None
    info["notes"] = [n for n in dict.fromkeys(n for s in stacks for n in s.info.get("notes", []))][:3]

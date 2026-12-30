"""The frames' times: checked, put right where that is possible, or worked out when the file has none.

A planet turns while it is recorded, so a recording that is a few minutes wrong cannot be turned to the same moment as another
one. `settle` gives one time (UTC seconds) for each frame, never running backwards, how far it can be trusted, and what the user
should know about it. The computer clock's error is taken out here, once: the imager says whether it did that already.

Frame times are those at which the recording program got the frame: later than the middle of the exposure by half of it and the
time the camera takes to send it. For planets that is some milliseconds, and it is left as it is.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

EARLIEST = datetime(1990, 1, 1, tzinfo=timezone.utc).timestamp()
LATEST = datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp()
GAP_S = 1.0  # a pause this long is told
LOST = 0.05  # ... or shorter ones that take this share of the recording together
ALONE_S = 60.0  # one frame at the very beginning or end, this far from the others and further than they reach, has a wrong time
FEW_LOGGED = 10  # a frame log with fewer times than this does not show how fast the frames came
NAME_OFF_S = 60.0  # a name may differ this much from the frames' middle (a piece cut out of a longer recording)


def plausible(t: float | None) -> bool:
    return t is not None and EARLIEST < t < LATEST


@dataclass(frozen=True)
class NameTime:
    t: float  # UTC seconds, if the name is in UTC
    middle: bool  # of the middle of the recording (WinJUPOS), else of its start
    winjupos: bool  # written the way WinJUPOS wants it: UTC, and the middle


@dataclass
class Said:
    """What is said about the times besides those of the frames."""

    start: float | None = None  # in the file's header, UTC
    local: float | None = None  # ... and in local time
    fps: float | None = None
    exposure_ms: float | None = None
    name: NameTime | None = None
    file_date: float | None = None  # when the file was last written
    side: dict = field(default_factory=dict)  # "start", "mid", "end" from a settings file, UTC
    side_source: str = "capture program"
    clock_error_s: float | None = None  # the computer's clock minus the true time
    corrected: bool = False  # ... the recording program has taken it out already
    simulated: bool = False  # recorded with the imager's simulator, at a date that the user has set


@dataclass
class Settled:
    times: np.ndarray | None
    source: str = "assumed"  # "file": the frames' own times; "assumed": worked out
    where: str | None = None  # what they come from: "frames", "settings file", "file's header", "file's name", "file's date"
    notes: list[str] = field(default_factory=list)
    about: float | None = None  # without frame times: roughly when it was
    correction_s: float | None = None  # what was added here for the clock's error


# --- names --------------------------------------------------------------------------------------------------------------------


def _utc(*parts: int, tenths: float = 0.0) -> float | None:
    try:
        t = datetime(*parts, tzinfo=timezone.utc).timestamp() + tenths * 60
    except ValueError:
        return None
    return t if plausible(t) else None


def time_in_name(path: str | Path) -> NameTime | None:
    """The time in a file's name (and its folder's: SharpCap puts the date there). None: there is none.

    "2024-10-29-0621_6-Jupiter": WinJUPOS, UTC, the middle, in tenths of a minute. Others mean the start, often in local
    time."""
    path = Path(path)
    name = path.stem
    if m := re.search(r"(?<!\d)(\d{4})-(\d\d)-(\d\d)-(\d\d)(\d\d)_(\d)(?!\d)", name):
        *parts, tenth = map(int, m.groups())
        t = _utc(*parts, tenths=tenth / 10)
        return NameTime(t + 3.0, True, True) if t else None  # (the middle of those six seconds)
    if m := re.search(r"(?<!\d)(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)[-_T ]+(\d\d)[-_:.]?(\d\d)[-_:.]?(\d\d)(?!\d)", name):
        t = _utc(*map(int, m.groups()))
        return NameTime(t, False, False) if t else None
    if m := re.search(r"(?<!\d)(\d\d)(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)(?!\d)", name):  # FireCapture: time_date, day first
        h, mi, s, d, mo, y = map(int, m.groups())
        t = _utc(2000 + y, mo, d, h, mi, s)
        return NameTime(t, False, False) if t else None
    if m := re.match(r"(\d\d)_(\d\d)_(\d\d)(?!\d)", name):  # SharpCap: 2024-01-18/Jupiter/20_36_08.ser
        for folder in path.parts[-2:-5:-1]:
            if d := re.fullmatch(r"(20\d\d)-(\d\d)-(\d\d)", folder):
                t = _utc(*map(int, d.groups()), *map(int, m.groups()))
                return NameTime(t, False, False) if t else None
    return None


def file_date(path: Path) -> float | None:
    try:
        t = path.stat().st_mtime
    except OSError:
        return None
    return t if plausible(t) else None


# --- checking -----------------------------------------------------------------------------------------------------------------


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _long(s: float) -> str:
    s = abs(s)
    if s < 10:
        return f"{s:.1f} s"
    if s < 120:
        return f"{s:.0f} s"
    return f"{s / 60:.1f} minutes" if s < 7200 else f"{s / 3600:.1f} hours"


def _zone(shift: float, within: float = 5.0) -> float | None:
    """A difference that is a time zone: whole quarters of an hour, half an hour at least."""
    whole = round(shift / 900) * 900
    return float(whole) if abs(whole) >= 1800 and abs(whole) <= 14 * 3600 and abs(shift - whole) <= within else None


def _spread_seconds(t: np.ndarray) -> np.ndarray:
    """Times cut down to whole seconds: the frames between two changes lie evenly between them."""
    i = np.arange(len(t), dtype=float)
    new = np.flatnonzero(np.diff(t) > 0) + 1
    if len(new) < 2:
        return t + (i - i.mean()) / max(1, len(t))  # (all within a second or two)
    at, when = new - 0.5, t[new]
    out = np.interp(i, at, when)
    rate = (when[-1] - when[0]) / (at[-1] - at[0])
    before, after = i < at[0], i > at[-1]
    out[before], out[after] = when[0] - rate * (at[0] - i[before]), when[-1] + rate * (i[after] - at[-1])
    return out


def check(times: np.ndarray, said: Said) -> tuple[np.ndarray | None, list[str]]:
    """The frames' own times put in order, and what was wrong with them. None: they are useless (the notes say why)."""
    t, n, notes = np.array(times, dtype=float), len(times), []
    good = np.isfinite(t) & (t > EARLIEST) & (t < LATEST)
    if good.sum() < max(1, n / 2):
        return None, ["The times in the file make no sense"] if good.any() else []
    if not good.all():
        i = np.arange(n)
        rate = float(np.median(np.diff(t[good]) / np.diff(i[good]))) if good.sum() > 1 else 0.0
        first, last = i[good][0], i[good][-1]
        filled = np.interp(i, i[good], t[good])
        filled[:first] = t[first] - rate * (first - i[:first])
        filled[last + 1:] = t[last] + rate * (i[last + 1:] - last)
        t = filled
        notes.append(f"{n - int(good.sum())} of {n} frames have no time of their own: worked out from their neighbours")
    if n > 1 and np.ptp(t) == 0:
        return None, ["All frames have the same time in the file"]

    # the first or the last frame far away from all the others: nothing lies beyond it that would show it is out of line, and it
    # would move the middle of the whole recording
    if n > 9:
        step = max(0.0, float(np.median(np.diff(t))))
        for k, beside, to in ((0, 1, -step), (n - 1, n - 2, step)):
            off = float(t[k] - t[beside])
            if abs(off) > max(ALONE_S, step * n):
                t[k] = t[beside] + to
                notes.append(f"The {'first' if k == 0 else 'last'} frame's time is {_long(off)} {'before' if off < 0 else 'after'} "
                             f"the others: worked out from its neighbours")

    # single frames out of line, then the clock set back while it recorded, then what is left of a wrong order
    i, wrong = np.arange(n), np.zeros(n, bool)
    if n > 2:
        before, after = t[:-2], t[2:]
        wrong[1:-1] = (before <= after) & ((t[1:-1] < before) | (t[1:-1] > after))
        wrong[1:-1] &= ~wrong[:-2]  # (beside a wrong one nothing can be said)
        t[wrong] = np.interp(i[wrong], i[~wrong], t[~wrong])
    d = np.diff(t)
    step = float(np.median(d[d > 0])) if (d > 0).any() else 0.0
    for k in np.flatnonzero(d < -max(0.5, 5 * step))[:20]:
        jump = float(t[k + 1] - t[k])
        t[:k + 1] += jump - step
        notes.append(f"The computer's clock was set back by {_long(jump)} at frame {k + 2}. The times before that are moved "
                     f"to fit those after it")
    back = t < np.maximum.accumulate(t)
    if back.any():
        t[back] = np.interp(i[back], i[~back], t[~back])
    if (wrong | back).any():
        notes.append(f"{int((wrong | back).sum())} frames have times in the wrong order: worked out from their neighbours")

    if n > 3 and np.ptp(t) > 0:
        d = np.diff(t)
        if np.all(np.abs(t - np.round(t)) < 1e-4) and (d == 0).mean() > 0.3:
            t = _spread_seconds(t)
            notes.append("The file has its times in whole seconds only: the frames are spread evenly between them")
            d = np.diff(t)
        middle = float(np.median(d))
        long = d > max(4 * middle, 0.02)
        lost, longest = float((d[long] - middle).sum()), int(np.argmax(d))
        if long.any() and (d[longest] >= max(GAP_S, 5 * middle) or lost > max(LOST * np.ptp(t), 0.3)):
            notes.append(f"Frames are missing: {_long(lost)} in all, the longest pause is {_long(float(d[longest]))} after "
                         f"frame {longest + 1}")

    # local time written as UTC
    hint = said.side.get("start"), said.side.get("mid"), said.side.get("end")
    ours = float(t[0]), float(t[0] + t[-1]) / 2, float(t[-1])
    shifts = [_zone(h - o) for h, o in zip(hint, ours) if h is not None]
    if shifts and shifts[0] is not None:
        t += shifts[0]
        notes.append(f"The frame times in the file are {_long(shifts[0])} {'behind' if shifts[0] > 0 else 'ahead of'} those "
                     f"in its settings file: they were local time, and are turned into UTC")
    elif not shifts and said.start and said.local and abs(t[0] - said.local) < 60 < abs(t[0] - said.start):
        shift = _zone(said.start - said.local)
        if shift is not None:
            t += shift
            notes.append(f"The frame times in the file are local time: turned into UTC ({_long(shift)} "
                         f"{'later' if shift > 0 else 'earlier'})")
    return t, notes


def continued(logged: np.ndarray, n: int) -> tuple[np.ndarray | None, str | None]:
    """The n frames' times from a frame log that may lack the last ones, and what to say about it. The log is written every second:
    after a crash the last second is missing. Those frames follow in the step of the others, pauses not counted."""
    t = np.array(logged[:n], dtype=float)
    if len(t) == n:
        return t, None
    known = np.flatnonzero(np.isfinite(t))
    if len(known) < FEW_LOGGED:
        return None, None
    step = np.diff(t[known]) / np.diff(known)
    usual = step[step <= 4 * max(float(np.median(step)), 1e-3)]  # (whole milliseconds: two frames may have the same time)
    last, missing = int(known[-1]), n - 1 - int(known[-1])
    t = np.concatenate([t[:last + 1], t[last] + float(usual.mean()) * np.arange(1, missing + 1)])
    return t, (f"The frame log ends before the recording does: the times of the last {missing:,} of {n:,} frames are worked out "
               f"from the others")


def _against_name(t: np.ndarray, name: NameTime | None) -> list[str]:
    """What to say when the file's name does not fit its frames' times."""
    if name is None or not name.winjupos:  # (the others are in local time as often as not)
        return []
    middle, length = float(t[0] + t[-1]) / 2, float(t[-1] - t[0])
    off = name.t - middle
    if abs(off) <= max(NAME_OFF_S, length / 2 + 30):
        return []
    later = "later" if off > 0 else "earlier"
    at = datetime.fromtimestamp(name.t, timezone.utc)
    called = f"{at:%H:%M}.{at.second // 6}"  # (as the name has it: tenths of a minute)
    if _zone(off, within=max(30.0, length / 2 + 10)) is not None:
        return [f"The file's name says {called}, {_long(off)} {later} than its frames ({_clock(middle)}): probably local "
                f"time instead of UTC. The frames' times are used"]
    return [f"The file's name says {called} UTC, but the middle of its frames is {_clock(middle)}: the name is {_long(off)} "
            f"{later}. The frames' times are used, because the recording program wrote one with every frame, and a name is "
            f"easily changed. If you know that the name is right, type the time in: this much matters for turning planets"]


_FILE_DATE = "the date of the file itself, which is wrong when it was copied or downloaded"
ORIGINS = {"from its settings file": "settings file", "from the file's header": "file's header", _FILE_DATE: "file's date"}


def _build(n: int, said: Said) -> Settled:
    """Times for a file that has none."""
    side, fps = said.side, said.fps
    if side.get("start") and side.get("end") and side["end"] > side["start"] and n > 1:
        t = np.linspace(side["start"], side["end"], n)
        note = "The file has no frame times: they are spread evenly between the start and the end in its settings file"
        off = said.name.t - float(t[0] + t[-1]) / 2 if said.name and said.name.winjupos else 0.0
        notes = [note]
        if abs(off) > max(NAME_OFF_S, float(t[-1] - t[0]) / 2 + 30):
            notes.append(f"The file's name says {_clock(said.name.t)}, {_long(off)} {'later' if off > 0 else 'earlier'} than "
                         f"its settings file. The settings file's times are used. If the name is right, type the time in")
        return Settled(t, said.side_source, "settings file", notes)
    how = "" if fps else "one frame after the other without a pause"
    if not fps and said.exposure_ms:
        fps = 1000.0 / said.exposure_ms
    length = (n - 1) / fps if fps else 0.0
    for t, where, frm in ((side.get("start"), "start", "from its settings file"),
                          (side.get("mid"), "middle", "from its settings file"),
                          (side.get("end"), "end", "from its settings file"), (said.start, "start", "from the file's header"),
                          (said.name.t if said.name else None, "middle" if said.name and said.name.middle else "start",
                           "from the file's name" + ("" if said.name and said.name.winjupos else ", taken as UTC")),
                          (said.file_date, "end", _FILE_DATE)):
        if not plausible(t):
            continue
        origin = ORIGINS.get(frm, "file's name")
        first = t - {"start": 0.0, "middle": 0.5, "end": 1.0}[where] * length
        if not fps:
            return Settled(None, notes=[f"The file has no frame times, and nobody says how many frames it has in a second. "
                                        f"It was made at about {_clock(t)} ({frm})"], about=t, where=origin)
        note = (f"The file has no frame times. They are worked out from its {where}, {_clock(t)} ({frm}), and "
                f"{how or f'{fps:.4g} frames a second'}: type in the right time if you know it better")
        return Settled(first + np.arange(n) / fps, where=origin, notes=[note])
    return Settled(None, notes=["The file has no frame times, and nothing says when it was made: type the time in"])


def settle(found: np.ndarray | None, n: int, said: Said) -> Settled:
    """One time for each frame. found: those in the file (UTC seconds; NaN where one is missing), or None."""
    notes: list[str] = []
    t = None
    if found is not None and len(found) == n and n:
        t, notes = check(found, said)
        only = set(found[np.isfinite(found)].tolist())
        if t is None and len(only) == 1 and plausible(min(only)):  # (all the same: that is when it began)
            said.start = said.start or min(only)
    if t is None:
        out = _build(n, said)
        out.notes = notes + out.notes
    else:
        out = Settled(t, "file", "frames", notes + _against_name(t, said.name))
    if out.times is not None:
        error = said.clock_error_s
        if error and not said.corrected and math.isfinite(error) and abs(error) < 14 * 3600:
            out.times = out.times - error
            out.correction_s = -error
            if abs(error) >= 0.5:
                out.notes.append(f"The computer's clock was {_long(error)} {'fast' if error > 0 else 'slow'} when this was "
                                 f"recorded: the times are corrected by that")
    soon = (datetime.now(timezone.utc) + timedelta(days=2)).timestamp()
    if out.times is not None and out.times[-1] > soon and not said.simulated:
        out.notes.append(f"The times are in the future ({_clock(float(out.times[-1]))}): the computer's clock was wrong")
    return out

"""A saved animation opened again, to look at it in the program: its pictures one by one, each once.

The file beside it (`<name>.json`) says when each picture shows and how it was played. Without it, it is played as it is."""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job
from .make import AnimationSettings, play_order
from .shots import Shelf

log = logging.getLogger(__name__)

VIDEOS = (".mp4", ".webm")
AT_ONCE = 0.3e9  # bytes: so much is unpacked in one go
HELD = 100  # times: no picture is repeated more often than this


class CannotOpenError(ValueError):
    """What is wrong with the file, for the user."""


class Opened(Sequence):
    """Its pictures, uint8 red, green, blue (or grey); kept in memory, or in a temporary file when there are many."""

    def __init__(self, path: Path, about: dict) -> None:
        self.path, self.about = path, about
        try:
            self.settings = AnimationSettings.from_json(about["settings"]) if about.get("settings") else None
        except (TypeError, ValueError):
            self.settings = None
        self.object: str | None = about.get("object")
        self.notes: list[str] = [str(n) for n in about.get("notes") or []]
        self.names = [str(r.get("name", "")) for r in about.get("recordings") or []]  # of what it was made of
        self.times = _times(about)
        self.fps, self.end = 24.0, "again"
        self.n = 0
        self._shelf = Shelf(0.6e9)
        self._order: list[int] | None = None  # which picture comes when, if some are shown longer than others

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(self.n))]
        k = range(self.n)[i]
        return self._shelf.get(k if self._order is None else self._order[k])

    def close(self) -> None:
        self._shelf.close()


def open_animation(path: str | Path, job: Job | None = None) -> Opened:
    """A file or a folder of pictures that `save.save_animation` wrote (or anybody else)."""
    job, path = job or Job(), Path(path)
    if not path.exists():
        raise CannotOpenError(f"{path.name} is not there any more. Was it moved or deleted?")
    out = Opened(path, _about(path))
    try:
        s, once, again = out.settings, None, 0
        if s is not None and len(out.times):
            play = play_order(len(out.times), s)
            order = [i for i, _ in play]
            if path.suffix.lower() == ".mp4":  # (a pause at the start: there the first picture comes several times)
                again = round(play[0][1] / min(t for _, t in play)) - 1
            once = max(order) - min(order) + 1  # ("there and back" has nearly every picture twice)
            out.times = out.times[min(order):max(order) + 1]
            out.fps, out.end = float(s.fps), s.end
        held: list[float] = []  # how long each is shown, s
        for k, (img, seconds) in enumerate(_pictures(path, once)):
            if 1 <= k <= again:
                continue
            job.step(min(1.0, out.n / once) if once else 0.5, "Opening the animation")
            out._shelf.put(out.n, img)
            out.n += 1
            held.append(seconds)
            if out.n == once:
                break
        if not out.n:
            raise CannotOpenError(f"{path.name} cannot be read. Is it damaged?")
        if s is None and min(held) > 0:  # (a slower part, a pause: the window plays all at one speed, that of the shortest)
            usual = float(np.median([t for t in held if t < 1.5 * min(held)]))
            out.fps = min(60.0, max(1.0, 1.0 / usual))
            often = [min(HELD, max(1, round(t * out.fps))) for t in held]
            if max(often) > 1:
                out._order = [k for k, m in enumerate(often) for _ in range(m)]
                out.n = len(out._order)
    except BaseException:
        out.close()
        raise
    if out.n != len(out.times):  # (the file beside it is of another animation, or there is none)
        out.times = []
    job.step(1.0)
    return out


def _about(path: Path) -> dict:
    try:
        about = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
        return about if isinstance(about, dict) else {}
    except (OSError, ValueError):
        return {}


def _times(about: dict) -> list[float]:
    try:
        return [datetime.fromisoformat(str(p["time"])).timestamp() for p in about.get("pictures") or []]
    except (KeyError, TypeError, ValueError):
        return []


def _pictures(path: Path, most: int | None) -> Iterator[tuple[np.ndarray, float]]:
    """(picture, how many seconds it is shown; 0: not known)"""
    if path.is_dir():
        for f in sorted(path.glob("*.png")):
            yield _rgb(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)), 0.0
    elif path.suffix.lower() in VIDEOS:
        film = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            fps = film.get(cv2.CAP_PROP_FPS)
            shown, last, began = 1.0 / fps if fps and fps > 0 else 0.0, None, 0.0
            while (got := film.read())[0]:  # (in a WebM each picture has a time of its own, and "fps" is only how finely it counts)
                now = film.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if last is not None:
                    shown = now - began if now > began else shown
                    yield last, shown
                last, began = _rgb(got[1]), now
            if last is not None:
                yield last, shown
        finally:
            film.release()
    else:
        data = np.fromfile(path, np.uint8)
        first = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if first is None:
            return
        # (OpenCV begins at the front of the file for every part: a few large ones)
        block, start = max(8, int(AT_ONCE // (first.size // 3 * 4))), 0
        while True:
            count = block if most is None else min(block, most - start)
            if count <= 0:
                return
            ok, some = cv2.imdecodeanimation(data, start, count)
            if not ok or not len(some.frames):
                if start == 0:  # (one picture only)
                    yield _rgb(first), 0.0
                return
            for img, ms in zip(some.frames, some.durations):
                yield _rgb(img), float(ms) / 1000.0
            start += len(some.frames)
            if len(some.frames) < count:
                return


def _rgb(a: np.ndarray | None) -> np.ndarray:
    if a is None:
        raise CannotOpenError("A picture of this animation is damaged")
    if a.dtype == np.uint16:
        a = cv2.convertScaleAbs(a, alpha=255 / 65535)
    if a.ndim == 2:
        return a
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGB if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)

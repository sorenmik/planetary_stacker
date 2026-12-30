"""Frames that are upside down: the telescope went to the other side of the pier while it recorded (a meridian flip), and the
camera has turned by 180° with it. Added up with the others they give a smeared picture.

Most files do not tell, so it is seen in the frames: the recording is divided into stretches, and the best frames of each are
compared with those of the stretch before, as they are and turned by 180°. Measured on 27 recordings without a flip, 10 of them
real ones: every stretch was more like the one before as it is (correlation 0.90 to 1.00) than turned (0.06 to 0.95, always at
least 0.03 less). Across a flip it is the other way round."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..model import Stack
from .frames import Source, each_frame

GROUPS, EACH = 10, 6  # stretches of the recording, and how many frames of each are looked at
FEWEST = 4 * GROUPS  # good frames: with fewer it is not looked for
DISK, HALF = 36.0, 40  # px: the planet's radius on the small pictures that are compared, and half their side
INNER = 0.8  # of the radius is compared: a disk's edge is the same upside down
ALIKE, LEAST, RATIO = 0.6, 0.025, 2.0  # one way fits: its correlation, how much better than the other, how much less is lacking
RUN = 5  # the flip is found to within so many good frames


@dataclass(frozen=True)
class Turned:
    frame: int  # the first frame after the flip
    kept: str  # "before" | "after": the part with more good frames
    bad: np.ndarray  # (n,) bool: the frames of the other part


def _small(lum: np.ndarray, x: float, y: float, step: float) -> np.ndarray:
    """The planet around its middle, with `step` px in one."""
    if step > 1.5:
        lum = cv2.GaussianBlur(lum, (0, 0), 0.4 * step)
    m = np.array([[step, 0, x - step * HALF], [0, step, y - step * HALF]], np.float32)
    return cv2.warpAffine(lum, m, (2 * HALF + 1, 2 * HALF + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _detail(p: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(p, (0, 0), 1.0) - cv2.GaussianBlur(p, (0, 0), 5.0)


class _Pictures:
    def __init__(self, src: Source | None, x: np.ndarray, y: np.ndarray, radius: float) -> None:
        self.src, self.x, self.y, self.step = src, x, y, max(1.0, radius / DISK)
        v, u = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
        self.on = np.hypot(u, v) <= INNER * min(radius, DISK)

    def _one(self, i: int) -> np.ndarray:
        return _small(self.src.luma(self.src.frame(int(i))), self.x[i], self.y[i], self.step)

    def of(self, frames: np.ndarray) -> np.ndarray:
        """These frames added up around the planet's middle, small, and only the detail in them."""
        return _detail(np.sum(list(each_frame([int(i) for i in frames], self._one)), axis=0, dtype=np.float32))

    def alike(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        """The correlation of two such pictures: b as it is, and turned by 180°."""
        return self._best(a, b), self._best(a, b[::-1, ::-1])

    def _best(self, a: np.ndarray, b: np.ndarray) -> float:
        u = a[self.on] - a[self.on].mean()
        best = -1.0
        for dy in range(-2, 3):  # (the middles are known to about a pixel)
            for dx in range(-2, 3):
                v = np.roll(b, (dy, dx), (0, 1))[self.on]
                v = v - v.mean()
                best = max(best, float(u @ v) / (float(u @ u) * float(v @ v) + 1e-30) ** 0.5)
        return best


def of_stacks(stacks: list[Stack]) -> list[bool]:
    """Which of these stacks of one long recording are upside down against the first. They are in the order of their times and
    have an outline. Both halves of a stack have to say so."""
    out, last = [], None
    for s in stacks:
        o = s.outline.scaled(1 / (s.settings.enlarge or 1.0))
        p, now = _Pictures(None, None, None, o.radius), []
        for a in (s.half_a, s.half_b) if s.has_halves else (s.image, s.image):
            a = np.asarray(a if a.ndim == 2 else a.mean(axis=2), np.float32)
            now.append(_detail(_small(a, s.outline.cx, s.outline.cy, p.step * (s.settings.enlarge or 1.0))))
        flipped = last is not None and all(_way(p.alike(a, b)) < 0 for a, b in zip(last, now))
        out.append(flipped != (out[-1] if out else False))
        last = now
    return out


def _way(alike: tuple[float, float]) -> int:
    """1: as it is, -1: turned, 0: not clear."""
    up, down = alike
    for way, this, other in ((1, up, down), (-1, down, up)):
        if this >= ALIKE and this - other >= LEAST and 1 - other >= RATIO * (1 - this):
            return way
    return 0


def find(src: Source, x: np.ndarray, y: np.ndarray, good: np.ndarray, score: np.ndarray, radius: float,
         told: int | None = None) -> Turned | None:
    """The part of a recording that is upside down against the other; None: there is none. x, y: the planet's middle in each
    frame; score: how sharp each frame is; radius: the planet's, px; told: the first frame after a flip that the capture
    program wrote down. It counts where the frames do not tell."""
    idx = np.nonzero(good)[0]
    if len(idx) < FEWEST or radius < 3:
        return None
    pictures = _Pictures(src, x, y, radius)
    groups = np.array_split(np.arange(len(idx)), GROUPS)

    def best(group: np.ndarray, skip: int = 0) -> np.ndarray:
        frames = idx[group]
        return pictures.of(frames[np.argsort(-score[frames], kind="stable")[skip:skip + EACH]])

    def way_of(ref: tuple, g: np.ndarray, pic: np.ndarray) -> int:
        w = _way(pictures.alike(ref[0], pic))
        if w < 0 and len(g) >= 2 * EACH and len(ref[1]) >= 2 * EACH:  # (the same from other frames, or it does not count)
            w = min(0, _way(pictures.alike(best(ref[1], EACH), best(g, EACH))))
        return w

    up = np.ones(len(idx), bool)  # as the first good frame is
    way, clear, flips = True, True, []
    refs = [(best(groups[0]), groups[0])]  # the last two stretches that were clear: the flip can be in the middle of the later one
    for g in groups[1:]:
        pic = best(g)
        w, used = 0, refs[-1]
        for used in reversed(refs):
            w = way_of(used, g, pic)
            if w:
                break
        if w == 0:
            clear = False
            continue
        if w < 0:
            ref = used[0]
            lo, hi = int(used[1][0]), int(g[-1])
            while hi - lo > RUN:
                mid = (lo + hi) // 2
                same, turned = pictures.alike(ref, pictures.of(idx[max(0, mid - RUN // 2):mid + RUN // 2 + 1]))
                lo, hi = (mid, hi) if same >= turned else (lo, mid)
            way = not way
            up[lo + 1:] = way
            flips.append((lo + 1, hi))
            refs = []
        refs = [*refs[-1:], (pic, g)]
    if not flips and told is not None and not clear:
        k = int(np.searchsorted(idx, told))
        if 0 < k < len(idx):
            up[k:] = False
            flips.append((k, k - 1))
    if not flips:
        return None
    keep = up == (up.sum() * 2 >= len(up))
    for a, b in flips:
        keep[a:b + 1] = False  # (between them it turned: which frame was the first is not known)
    if not keep.any():
        return None
    bad = np.zeros(len(good), bool)
    bad[idx[~keep]] = True
    return Turned(int(idx[flips[0][0]]), "before" if up[keep][0] else "after", bad)

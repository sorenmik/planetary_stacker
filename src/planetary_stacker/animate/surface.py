"""The Moon and the Sun: spots and craters held still over the series, with sun.series (task M8's part of an animation)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..jobs import Job
from ..model import Meta, Stack
from .shots import Shelf, Shot

GRID = 8  # px: whether a place is on a picture is looked up on every so manyth px


class _Stacks(Sequence):
    """The finished pictures as stacks, taken from the shelf one at a time."""

    def __init__(self, shots: Sequence[Shot], shelf: Shelf, body: str) -> None:
        self.shots, self.shelf, self.body = shots, shelf, body

    def __len__(self) -> int:
        return len(self.shots)

    def __getitem__(self, i: int) -> Stack:
        sh = self.shots[i]
        img, m = self.shelf.get(sh.key), Meta()
        m.put("object", self.body, "measured")
        return Stack(img, img, img, np.ones(sh.shape, np.float32), time=sh.time, scale=sh.scale, meta=m, surface=True)


def hold_still(shots: list[Shot], shelf: Shelf, body: str, job: Job) -> tuple[list[int], list[str]]:
    """Every picture on the shelf is replaced by what the middle one would show, cut to the part that all of them have.
    Returns the numbers of the shots that could be placed, and sentences for the user. ValueError: too few of them."""
    from ..sun.series import register_series
    warps = register_series(_Stacks(shots, shelf, body), job.part(0.0, 0.8))
    fit = [i for i, w in enumerate(warps) if w.how]
    if len(fit) < 2:
        raise ValueError("The pictures do not show the same part of the surface")
    w, h = warps[warps.ref].size
    x0, y0, x1, y1 = _common([warps[i] for i in fit], w, h)
    for n, i in enumerate(fit):
        job.step(0.8 + 0.2 * n / len(fit), "Laying the pictures on each other")
        sh = shots[i]
        img = warps[i].apply(shelf.get(sh.key), (w, h))[y0:y1, x0:x1]
        shelf.put(sh.key, np.clip(img, 0, None))
        sh.shape, sh.place = img.shape[:2], np.array([[1.0, 0, 0], [0, 1.0, 0]])
    job.step(1.0)
    return fit, list(warps.notes)


def _common(warps: list, w: int, h: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1): a large part of the steady picture that is on all of them."""
    gx, gy = np.meshgrid(np.arange(0, w, GRID), np.arange(0, h, GRID))
    ok = np.ones(gx.shape, bool)
    for a in warps:
        x, y = a.at(gx, gy)
        ok &= (x > 1) & (y > 1) & (x < a.size[0] - 2) & (y < a.size[1] - 2)
    x0, y0, x1, y1 = 0, 0, ok.shape[1], ok.shape[0]
    while not ok[y0:y1, x0:x1].all():  # the side with the most missing on it goes
        if min(x1 - x0, y1 - y0) * GRID < 48:
            raise ValueError("The pictures do not show the same part of the surface")
        part = ~ok[y0:y1, x0:x1]
        sides = part[:, 0].mean(), part[0].mean(), part[:, -1].mean(), part[-1].mean()
        worst = int(np.argmax(sides)) if max(sides) > 0 else int(np.argmax((y1 - y0 < x1 - x0, y1 - y0 >= x1 - x0)))
        x0, y0, x1, y1 = x0 + (worst == 0), y0 + (worst == 1), x1 - (worst == 2), y1 - (worst == 3)
    return x0 * GRID, y0 * GRID, min(w, (x1 - 1) * GRID + 1), min(h, (y1 - 1) * GRID + 1)

"""The Moon and the Sun (task M8's part of an animation): spots and craters are held still over the series, with sun.series, and
the Sun's disk and its prominences are as bright in every picture as in the one that the look comes from. Other objects without
an outline are laid on each other in the same way."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..jobs import Job
from ..model import FinishSettings, Meta, Picture, Stack
from .shots import Shelf, Shot

NOTHING = "The pictures do not show the same place: nothing that is in all of them was found"
GRID = 8  # px: whether a place is on a picture is looked up on every so manyth px


@dataclass
class SunLook:
    """How the Sun is finished, with every level measured against the disk: thin clouds dim the disk and the prominences alike.
    Left to itself, each picture would bring its own brightest prominence to the same brightness."""

    settings: FinishSettings
    sun: dict  # sun.finish.SunSettings, as JSON
    white: float  # against the quiet Sun
    top: float | None  # the brightest prominences and the noise beside the disk, against the disk's middle
    noise: float

    @classmethod
    def of(cls, stack: Stack, picture: Picture, asked: FinishSettings) -> SunLook:
        """The look that `picture` got."""
        got = picture.info
        sun = {**got["sun"], "halpha": got["halpha"], "even_limb": picture.settings.even_limb}
        fixed = replace(picture.settings, black=asked.black, psf_fwhm=asked.psf_fwhm, white=None)
        quiet, steps, _ = _prepared(stack, sun, fixed)
        o = steps.outside
        top, noise = (o.top / o.middle, o.noise / o.middle) if o else (None, 0.0)
        return cls(fixed, sun, picture.settings.white / quiet, top, noise)

    def finish(self, stack: Stack) -> Picture:
        from ..sun.finish import finish_sun
        quiet, steps, sun = _prepared(stack, self.sun, self.settings)
        if steps.outside is not None and self.top is not None:
            m = steps.outside.middle
            steps.outside = replace(steps.outside, top=self.top * m, noise=self.noise * m)
        return finish_sun(stack, sun, replace(self.settings, white=self.white * quiet), steps=steps)


def _prepared(stack: Stack, sun: dict, settings: FinishSettings) -> tuple:
    """(brightness of the quiet Sun, sun.finish.Steps, SunSettings)."""
    from ..sun import light
    from ..sun.finish import SunSettings, prepare
    s = SunSettings.from_json(sun)
    steps = prepare(stack, s, settings)
    seen = np.asarray(stack.weight) > 0
    if steps.circle is None:
        return float(np.median(steps.linear[seen])), steps, s
    disk = steps.linear / light.even_factor(steps.profile, steps.dist, s.even_limb, edge=True)
    return float(np.median(disk[(steps.dist < 0.97) & seen])), steps, s


class _Stacks(Sequence):
    """The finished pictures as stacks, taken from the shelf one at a time."""

    def __init__(self, shots: Sequence[Shot], shelf: Shelf, body: str | None, metas: Sequence[Meta]) -> None:
        self.shots, self.shelf, self.body, self.metas = shots, shelf, body, metas

    def __len__(self) -> int:
        return len(self.shots)

    def __getitem__(self, i: int) -> Stack:
        sh = self.shots[i]
        img, m = self.shelf.get(sh.key), Meta()
        if self.body:
            m.put("object", self.body, "measured")
        for k in ("north_deg", "mirrored"):  # where the Sun's axis lies
            if self.metas[i].get_value(k) is not None:
                m.put(k, self.metas[i].get_value(k), "measured")
        return Stack(img, img, img, np.ones(sh.shape, np.float32), time=sh.time, scale=sh.scale, meta=m, surface=True)


def hold_still(shots: list[Shot], shelf: Shelf, body: str | None, metas: Sequence[Meta],
               job: Job) -> tuple[list[int], list[str]]:
    """Every picture on the shelf is replaced by what the middle one would show, cut to the part that all of them have.
    Returns the numbers of the shots that could be placed, and sentences for the user. ValueError: too few of them."""
    from ..sun.series import register_series
    warps = register_series(_Stacks(shots, shelf, body, metas), job.part(0.0, 0.8))
    fit = [i for i, w in enumerate(warps) if w.how]
    if len(fit) < 2:
        raise ValueError(NOTHING)
    w, h = warps[warps.ref].size
    x0, y0, x1, y1 = _common([warps[i] for i in fit], w, h)
    for n, i in enumerate(fit):
        job.step(0.8 + 0.2 * n / len(fit), "Laying the pictures on each other")
        sh = shots[i]
        img = warps[i].apply(shelf.get(sh.key), (w, h))[y0:y1, x0:x1]
        shelf.put(sh.key, np.clip(img, 0, None))
        sh.shape = img.shape[:2]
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
            raise ValueError(NOTHING)
        part = ~ok[y0:y1, x0:x1]
        sides = part[:, 0].mean(), part[0].mean(), part[:, -1].mean(), part[-1].mean()
        worst = int(np.argmax(sides)) if max(sides) > 0 else int(np.argmax((y1 - y0 < x1 - x0, y1 - y0 >= x1 - x0)))
        x0, y0, x1, y1 = x0 + (worst == 0), y0 + (worst == 1), x1 - (worst == 2), y1 - (worst == 3)
    return x0 * GRID, y0 * GRID, min(w, (x1 - 1) * GRID + 1), min(h, (y1 - 1) * GRID + 1)

"""The right way of finishing for each kind of stack, behind one door.

    finisher_for(stack).finish(settings)      a planet, a part of the Moon: finish.Finisher
                                              the Sun: sun.finish (its limb evened out, prominences, its usual colour)
                                              a mosaic with empty places: these are filled in for the sharpening, then black
                                              again. (A line of a few px along the picture's edge, where no frame of a Moon or
                                              Sun recording reached, stays filled in: black, it looks like a fault)
                                              a mosaic too large for one piece: mosaic.large, block by block

All of them have `finish`, `versions` (choose by eye) and `before` (the stack with the same light and colour, not sharpened).
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..jobs import Job
from ..model import FinishSettings, Picture, Stack
from .finish import Finisher

USUAL = {True: 0.5, False: 0.2}  # the local contrast of the Sun's recipes in H-alpha and in white light

SUN_IN_ONE = 60_000_000  # px: up to here the Sun is finished in its own way (36 million: 5 GB); larger ones in blocks, grey


def finisher_for(stack: Stack):
    from ..mosaic.large import is_large
    sun = stack.meta.get_value("object") == "sun"
    if is_large(stack) and not (sun and np.size(stack.weight) <= SUN_IN_ONE):
        return Large(stack)
    stack = _numbers_only(stack)
    weight = np.asarray(stack.weight)
    if sun:
        return Sun(stack)
    if weight.ndim == 2 and (weight > 0).any() and not (weight > 0).all():
        return WithGaps(stack)
    return Finisher(stack)


def _numbers_only(stack: Stack) -> Stack:
    """Places that hold no number (a picture from another program can have them, at its borders mostly) become empty places:
    one of them alone would make the whole result black."""
    parts = {k: np.asarray(getattr(stack, k)) for k in ("image", "half_a", "half_b")}
    if all(np.isfinite(np.sum(v, dtype=np.float64)) for v in parts.values()):
        return stack
    good = np.ones(parts["image"].shape[:2], bool)
    for v in parts.values():
        good &= np.isfinite(v) if v.ndim == 2 else np.isfinite(v).all(axis=2)
    parts = {k: np.where(good if v.ndim == 2 else good[..., None], v, 0).astype(np.float32) for k, v in parts.items()}
    return replace(stack, **parts, weight=np.where(good, stack.weight, 0).astype(np.float32))


def thin_edges(on: np.ndarray) -> np.ndarray:
    """Which of the empty places (`on` is False there) are only a line along the picture's edge, at most a hundredth of the
    picture wide: the frames of a surface lie a little beside each other, so the outermost px can be without any. What is
    wider, or inside the picture, is really missing."""
    none = np.zeros(on.shape, bool)
    if on.all() or not on.any():
        return none
    empty = (~on).astype(np.uint8)
    wide = cv2.distanceTransform(empty, cv2.DIST_L2, 5) > max(4.0, 0.01 * min(on.shape))  # (px to what is there)
    count, labels = cv2.connectedComponents(empty, connectivity=8)
    thin = np.zeros(count, bool)
    thin[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = True
    thin[labels[wide]] = False
    thin[0] = False
    return thin[labels]


def edges_filled(stack: Stack) -> Stack:
    """The stack with these lines filled in from what lies beside them; the same stack when it has none."""
    on = np.asarray(stack.weight) > 0
    if not (thin := thin_edges(on)).any():
        return stack
    from ..mosaic.large import filled

    def whole(a: np.ndarray) -> np.ndarray:
        return np.where(thin if np.ndim(a) == 2 else thin[..., None], filled(a, on), a).astype(np.float32)

    return replace(stack, image=whole(stack.image), half_a=whole(stack.half_a), half_b=whole(stack.half_b),
                   weight=np.where(thin, stack.weight[on].min(), stack.weight).astype(np.float32))


class _ByEye:
    versions = Finisher.versions  # (it only needs `finish`)

    def before(self, used: FinishSettings) -> np.ndarray:
        """The picture without sharpening, 0..1."""
        return self.finish(replace(used, auto=True, method="none", denoise=0.0)).image


class WithGaps(Finisher):
    """Empty places (missing tiles, steps along the outside of a mosaic) are black in the result, and no lines from the
    sharpening run along them. A thin line along the edge stays filled in."""

    def __init__(self, stack: Stack) -> None:
        from ..mosaic.large import filled
        on = np.asarray(stack.weight) > 0
        super().__init__(replace(stack, image=filled(stack.image, on), half_a=filled(stack.half_a, on),
                                 half_b=filled(stack.half_b, on)))
        self.on = on | thin_edges(on)

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        p = super().finish(settings, job)
        p.image = p.image * (self.on if p.image.ndim == 2 else self.on[..., None])
        return p


class Large(_ByEye):
    def __init__(self, stack: Stack) -> None:
        self.stack = stack

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        from ..mosaic.large import finish_large
        return finish_large(self.stack, settings, job)


class Sun(_ByEye):
    """Keeps what the sharpening gave, so that light and colour can be changed quickly, and the evened light, so that it is not
    looked for again with each change of the sharpening."""
    KEEP = 20e6  # px: of a larger picture the evened light is not kept, as it needs more memory than the stack

    def __init__(self, stack: Stack) -> None:
        self.stack = edges_filled(stack)
        self._steps: dict[tuple, object] = {}
        self._evened: dict[bool, object] = {}

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        from ..sun.finish import SunSettings, evened, finish_sun, is_sun_halpha, prepare
        s, job = settings or FinishSettings(), job or Job()
        halpha = s.sun_light == "halpha" if s.sun_light else is_sun_halpha(self.stack.meta)
        sun = SunSettings(halpha=halpha, even_limb=float(s.even_limb), prominences=float(s.prominences), invert=s.invert,
                          contrast=float(np.clip(1 + 1.5 * (s.local_contrast - USUAL[halpha]), 0.3, 2.5)),
                          colour=s.sun_colour)
        key = (halpha, s.method, s.strength, s.denoise, s.psf_fwhm)
        if key not in self._steps:
            if len(self._steps) > 3:
                self._steps.pop(next(iter(self._steps)))
            lit = self._evened.get(halpha)
            if lit is None:
                lit = evened(self.stack, sun, job.part(0.0, 0.85))
                if lit.img.size <= self.KEEP:
                    self._evened = {halpha: lit}
            self._steps[key] = prepare(self.stack, sun, s, job.part(0.0, 0.85), lit)
        return finish_sun(self.stack, sun, s, job.part(0.85, 1.0), self._steps[key])

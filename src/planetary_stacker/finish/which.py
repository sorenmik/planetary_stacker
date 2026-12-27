"""The right way of finishing for each kind of stack, behind one door.

    finisher_for(stack).finish(settings)      a planet, a part of the Moon: finish.Finisher
                                              the Sun: sun.finish (its limb evened out, prominences, its usual colour)
                                              a mosaic with empty places: these are filled in for the sharpening, then black
                                              again
                                              a mosaic too large for one piece: mosaic.large, block by block

All of them have `finish`, `versions` (choose by eye) and `before` (the stack with the same light and colour, not sharpened).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..jobs import Job
from ..model import FinishSettings, Picture, Stack
from .finish import Finisher

USUAL = {True: 0.5, False: 0.2}  # the local contrast of the Sun's recipes in H-alpha and in white light

SUN_IN_ONE = 60_000_000  # px: up to here the Sun is finished in its own way (36 million: 30 s and 5 GB); larger ones in blocks, grey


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


class _ByEye:
    versions = Finisher.versions  # (it only needs `finish`)

    def before(self, used: FinishSettings) -> np.ndarray:
        """The picture without sharpening, 0..1."""
        return self.finish(replace(used, auto=True, method="none", denoise=0.0)).image


class WithGaps(Finisher):
    """Empty places (missing tiles, steps along the outside of a mosaic) are black in the result, and no lines from the
    sharpening run along them."""

    def __init__(self, stack: Stack) -> None:
        from ..mosaic.large import filled
        on = np.asarray(stack.weight) > 0
        super().__init__(replace(stack, image=filled(stack.image, on), half_a=filled(stack.half_a, on),
                                 half_b=filled(stack.half_b, on)))
        self.on = on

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
    """Keeps what the sharpening gave, so that light and colour can be changed quickly."""

    def __init__(self, stack: Stack) -> None:
        self.stack = stack
        self._steps: dict[tuple, object] = {}

    def finish(self, settings: FinishSettings | None = None, job: Job | None = None) -> Picture:
        from ..sun.finish import SunSettings, finish_sun, is_sun_halpha, prepare
        s, job = settings or FinishSettings(), job or Job()
        halpha = s.sun_light == "halpha" if s.sun_light else is_sun_halpha(self.stack.meta)
        sun = SunSettings(halpha=halpha, even_limb=float(s.even_limb), prominences=float(s.prominences), invert=s.invert,
                          contrast=float(np.clip(1 + 1.5 * (s.local_contrast - USUAL[halpha]), 0.3, 2.5)),
                          colour=s.sun_colour)
        key = (halpha, s.method, s.strength, s.denoise, s.psf_fwhm)
        if key not in self._steps:
            if len(self._steps) > 3:
                self._steps.pop(next(iter(self._steps)))
            self._steps[key] = prepare(self.stack, sun, s, job.part(0.0, 0.85))
        return finish_sun(self.stack, sun, s, job.part(0.85, 1.0), self._steps[key])

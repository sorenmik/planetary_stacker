"""Which recordings are good enough for an animation (task M3). Clouds and very bad seeing are left out by themselves; their
moments are filled from the neighbours, turned to that time.

Every recording is judged against the others of the night around it, not against a fixed number: the seeing drifts and the
planet climbs, but one recording that is suddenly dark or soft stands out."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..geometry.derotate import measure_detail
from ..geometry.planet import PlanetView
from ..model import Stack

DARK = 0.6  # less light than this part of the neighbours': clouds
SOFT = 0.45  # less fine detail than this part of the neighbours': bad seeing
NOISY = 0.3  # the same for detail over noise
AROUND = 6  # recordings before and after
ONE_SCALE = 1.2  # the light of a pixel is compared up to this ratio of the scales
SAME = 1.02  # a scale that differs by less needs no redrawing


@dataclass
class Measured:
    """What one stack is like."""

    light: float  # brightness of the object, of each colour's mean, above the sky
    colours: np.ndarray  # the same for each colour
    detail: float  # fine detail both halves show, against the brightness
    noise: float  # at the same size, against the brightness
    setting: tuple  # exposure and gain: only recordings with the same can be compared in brightness
    scale: float | None = None  # arcseconds per pixel

    @property
    def quality(self) -> float:
        """Detail that stands out of the noise, for weights."""
        return self.detail / math.sqrt(1.0 + (self.noise / max(self.detail, 1e-9)) ** 2)


def object_mask(stack: Stack, view: PlanetView | None) -> np.ndarray:
    """Where the object is, without its edge."""
    h, w = stack.weight.shape
    if view is not None:
        xs, ys = np.arange(w)[None, :], np.arange(h)[:, None]
        return view.body_points(xs, ys)[2] < 0.8
    lum = stack.image if stack.image.ndim == 2 else stack.image.mean(axis=2)
    lum = cv2.blur(lum.astype(np.float32), (9, 9)) - float(np.mean(stack.black))
    some = stack.weight > 0
    good = stack.weight > 0.5 * float(np.median(stack.weight[some])) if some.any() else np.ones((h, w), bool)
    return good & (lum > 0.25 * float(np.percentile(lum[good], 98)))


def measure(stack: Stack, view: PlanetView | None) -> Measured:
    img = np.asarray(stack.image, np.float32) - np.asarray(stack.black, np.float32)
    mask = object_mask(stack, view)
    part = img[mask].reshape(int(mask.sum()), 1 if img.ndim == 2 else img.shape[2])
    if part.shape[0] < 50:
        return Measured(0.0, np.ones(part.shape[1]), 0.0, 1.0, (None, None))
    lo, hi = np.percentile(part, [20, 80], axis=0)  # the middle of what is there: no moon, no shadow, no bright spot
    colours = np.array([float(part[(part[:, c] >= lo[c]) & (part[:, c] <= hi[c]), c].mean()) for c in range(part.shape[1])])
    d = measure_detail(stack.half_a, stack.half_b, view, stack.black)
    level = max(d.level, 1e-9) if view is not None else max(float(colours.mean()), 1e-9)
    return Measured(float(colours.mean()), colours, math.sqrt(max(d.shared, 0.0)) / level, math.sqrt(max(d.noise, 0.0)) / level,
                    (stack.meta.get_value("exposure_ms"), stack.meta.get_value("gain")),
                    view.scale if view is not None else stack.scale)


def at_scale(m: Measured, stack: Stack, view: PlanetView | None, scale: float) -> Measured:
    """The detail and the noise as they would be on a picture with `scale` arcseconds in a pixel. Both are measured in pixels:
    the same planet at twice the size shows a third of the detail in each."""
    k = (m.scale or scale) / scale
    if 1 / SAME < k < SAME:
        return m
    h, w = stack.weight.shape
    size = max(8, round(w * k)), max(8, round(h * k))

    def redrawn(a: np.ndarray) -> np.ndarray:
        return cv2.resize(np.asarray(a, np.float32), size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    halves = [redrawn(a) for a in (stack.half_a, stack.half_b)]
    small = replace(stack, image=0.5 * (halves[0] + halves[1]), half_a=halves[0], half_b=halves[1], weight=redrawn(stack.weight))
    there = measure(small, view.with_outline(view.outline.scaled(k)) if view is not None else None)
    return replace(m, detail=there.detail, noise=there.noise)


def same_filter(filters: Sequence[str | None]) -> list[int]:
    """The numbers of those with the most common filter: red, green and blue one after another would flash. (Of as many, the
    first counts: no chance in it.) All of them, when no two are alike."""
    most = max(dict.fromkeys(filters), key=filters.count, default=None)
    some = [i for i, f in enumerate(filters) if f == most]
    return some if len(some) > 1 else list(range(len(filters)))


TWO_KINDS = "Some of the pictures are in colour and some are not; an animation needs one kind"


def why_not_one(bodies: Iterable[str | None], filters: Sequence[str | None], mono: Sequence[bool]) -> str:
    """Why these cannot be one animation; "": they can. Asked before the recordings are stacked, which takes the longest."""
    from ..night.items import body_name
    if len(some := sorted({b for b in bodies if b})) > 1:
        return f"These are pictures of different objects ({', '.join(map(body_name, some))}); an animation shows one"
    if some != ["sun"] and len({mono[i] for i in same_filter(filters)}) > 1:  # (the Sun's pictures are all given one colour)
        return TWO_KINDS
    return ""


def _against(values: np.ndarray, i: int, others: np.ndarray) -> float:
    """values[i] over what the good ones around it have. The upper half counts: under clouds most neighbours may be poor too."""
    if others.size < 2:
        return 1.0
    return float(values[i] / max(np.percentile(values[others], 60), 1e-12))


def _one_scale(a: Measured, b: Measured) -> bool:
    return not a.scale or not b.scale or 1 / ONE_SCALE < a.scale / b.scale < ONE_SCALE


def leave_out(m: Sequence[Measured]) -> list[str]:
    """For each recording, in order of time: why it is left out ("clouds", "bad seeing"), or "" when it is good enough.
    At least half of them, and at least two, always stay. Their detail was measured at one scale (`at_scale`)."""
    n = len(m)
    why = [""] * n
    if n < 4:
        return why
    light = np.array([x.light for x in m])
    detail = np.array([x.detail for x in m])
    clear = np.array([x.detail / max(x.noise, 1e-9) for x in m])
    score = np.ones(n)
    for i in range(n):
        near = np.array([j for j in range(max(0, i - AROUND), min(n, i + AROUND + 1)) if j != i], int)
        same = np.array([j for j in near if m[j].setting == m[i].setting and _one_scale(m[i], m[j])], int)
        a, b, c = _against(light, i, same), _against(detail, i, near), _against(clear, i, near)
        if a < DARK:
            why[i] = "clouds"
        elif b < SOFT or c < NOISY:
            why[i] = "bad seeing"
        score[i] = min(a / DARK, b / SOFT, c / NOISY)
    keep = max(2, math.ceil(n / 2))
    for i in np.argsort(-score, kind="stable")[:keep]:
        why[i] = ""
    return why

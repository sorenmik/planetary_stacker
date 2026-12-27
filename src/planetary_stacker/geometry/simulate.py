"""Planets drawn for a given moment with the imager's renderer, as pictures and as stacks: known truth for tests and trials.

The renderer (planetary_imager.bodies.render) draws its own maps of Jupiter, Saturn and Mars, turned as the ephemeris says,
with limb darkening, phase, Saturn's rings and the moons' shadows. Jupiter's map turns in System II. Nothing here is a
photograph.
"""
from __future__ import annotations

from datetime import datetime, timezone

import cv2
import numpy as np
from planetary_imager.bodies import render as imager_render
from planetary_imager.bodies.moons import satellites

from ..model import Meta, Outline, Stack
from .planet import PlanetView


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: float = 0.0) -> float:
    """UTC seconds of a date."""
    whole = int(second)
    return datetime(year, month, day, hour, minute, whole, tzinfo=timezone.utc).timestamp() + (second - whole)


def picture(body: str, time: float, outline: Outline, shape: tuple[int, int], blur: float = 1.5, supersample: int = 3,
            moons: bool = False, level: float = 0.8) -> tuple[np.ndarray, PlanetView]:
    """(image, view): the planet at `time` with the given outline on a picture of `shape`, float32 (h, w, 3) red, green,
    blue, blurred by a Gaussian of `blur` px. moons: drawn with their shadows."""
    view = PlanetView.for_time(body, time, outline)
    sats = satellites(view.bv) if moons else None
    img = imager_render.render(view.bv, view.px_to_sky(), (outline.cx, outline.cy), shape, sats=sats, draw_moons=moons,
                               supersample=supersample)[..., ::-1]
    img = np.ascontiguousarray(img)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return (img * level).astype(np.float32), view


def stack(body: str, time: float, outline: Outline, shape: tuple[int, int], blur: float = 1.5, noise: float = 0.01,
          seed: int = 0,
          moons: bool = False, black: float = 0.02, mono: bool = False, colour: int | None = None,
          filter_name: str | None = None) -> Stack:
    """A stack as the stacker would give it: the picture plus the sky's level, with noise of `noise` (standard deviation of the
    whole stack; its two halves have their own noise, 1.41 times as much). mono: the mean of the colours; colour: 0, 1 or 2
    for one colour alone (as through a filter); filter_name goes into the stack's notes."""
    img, _ = picture(body, time, outline, shape, blur, moons=moons)
    if colour is not None:
        img = np.ascontiguousarray(img[..., colour])
    elif mono:
        img = img.mean(axis=2)
    rng = np.random.default_rng(seed)
    a = (img + black + rng.normal(0, noise * 1.4142, img.shape)).astype(np.float32)
    b = (img + black + rng.normal(0, noise * 1.4142, img.shape)).astype(np.float32)
    meta = Meta()
    meta.put("object", body, "imager")
    if filter_name:
        meta.put("filter", filter_name, "imager")
    return Stack((a + b) / 2, a, b, np.full(shape, 100.0, np.float32), time=time, first=time - 30.0, last=time + 30.0,
                 frames_used=100,
                 frames_total=1000, black=black, outline=outline, meta=meta)

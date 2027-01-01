"""Lessons for the AI from whole recordings (teach.py record).

The quick lessons of `teach.py` spoil a true picture as a stack is spoiled. That is a shortcut: what the real program leaves in a
stack is not quite the same. Here a recording is made frame by frame with a random telescope, air, camera and object
(simulate.py; written by the imager's own code), stacked by the program as every other, with different shares of its frames, and
the finished pictures are compared with the truth that lies beside the recording. Slow: about a minute for each recording.
"""
from __future__ import annotations

import copy
import math
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .. import pipeline
from ..finish import ai, recipe
from ..finish.blur import ARCSEC
from ..finish.which import finisher_for
from ..model import Outline, Stack, StackSettings
from . import scenes, score, teach
from .seeing import LAYERS, Telescope
from .simulate import Geometry, Sensor, Shot, make_recording

OBJECTS = (("jupiter", 0.28), ("saturn", 0.17), ("mars", 0.16), ("moon", 0.24), ("mercury", 0.05), ("venus", 0.04),
           ("uranus", 0.03), ("neptune", 0.03))
BIGGEST = {"saturn": 62.0}  # the globe's radius, px
STACKS = 3  # of each recording
LOOKS = 2  # lessons from each stack, each with a look of its own: next to the recording itself they cost no time


def _shot(rng: np.random.Generator, key: str, ground: int = 0) -> Shot:
    aperture = float(np.exp(rng.uniform(math.log(0.10), math.log(0.40))))
    tube = Telescope(aperture, float(rng.choice((0.0, 0.2, 0.25, 0.34, 0.4))), float(rng.uniform(0, 25)), float(rng.uniform(0, 25)))
    limit = 0.53e-6 / aperture / ARCSEC  # arcsec
    scale = limit / float(np.exp(rng.uniform(math.log(2.2), math.log(5.0))))
    colour = rng.random() < (0.35 if key == "moon" else 0.65)
    light = "colour" if colour else str(rng.choice(("R", "G", "B", "L")))
    size = (8, 8)  # (a planet: set below, when it is known how large it is)
    if key == "moon":
        scene = partial(scenes.Moon, float(rng.uniform(-55, 55)), float(rng.uniform(-55, 55)))
        size = (4 * int(rng.integers(68, 92)), 4 * int(rng.integers(60, 80)))
    else:
        scene = partial(scenes.Planet, key, moons=bool(rng.random() < 0.5), supersample=1 if key == "jupiter" else 2,
                        soft_edge=teach.soft_edge(rng, key), ground=ground)
    body, lat = scene(), float(rng.uniform(25, 55))
    n, fps = int(np.exp(rng.uniform(math.log(200), math.log(900)))), 30.0
    shot = Shot(scene, key, key.capitalize(), "2026-12-20T03:30:00", n / fps, fps, float(rng.uniform(4, 22)), size, scale,
                float(np.exp(rng.uniform(math.log(0.6), math.log(2.8)))), telescope=tube, latitude=lat, light=light,
                mount=str(rng.choice(("eq", "altaz"))), north_deg=float(rng.uniform(0, 360)), mirrored=bool(rng.random() < 0.3),
                dispersion=float(rng.uniform(0, 0.4)), drift=(float(rng.normal(0, 6)), float(rng.normal(0, 6))),
                wander=float(rng.uniform(1, 7)), shake=float(rng.uniform(0.05, 0.5)), flare=float(rng.uniform(0.003, 0.05)),
                layers=tuple(replace(v, wind=v.wind * float(rng.uniform(0.5, 1.6))) for v in LAYERS),
                moments=1 if rng.random() < 0.5 else 2, seed=int(rng.integers(1, 2 ** 31)))
    for _ in range(400):  # a moment when it is up (and the piece of the Moon in the Sun's light)
        when = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=float(rng.uniform(0, 3600 * 1440)))
        shot = replace(shot, start=when.strftime("%Y-%m-%dT%H:%M:%S"))
        view = body.view(when.timestamp())
        geometry = Geometry(shot, view)
        if geometry.altitude(geometry.mid) < 28:
            continue
        if key != "moon":
            most, r = BIGGEST.get(key, 118.0), view.radius_arcsec / scale
            if r > most:
                scale *= r / most
                r = most
            half = r * (2.45 if key == "saturn" else 1.0) + max(20.0, 0.3 * r)
            shot = replace(shot, scale=scale, size=(4 * int(half / 2 + 1), 4 * int(half / 2 + 1)))
        w, h = shot.size
        seen = body.picture(when.timestamp(), scenes.Look(shot.scale * geometry.px_to_sky(geometry.mid), (w / 2, h / 2), (h, w)))
        bright = float(np.percentile(seen if seen.ndim == 2 or colour else seen.mean(axis=2), 99.7))
        if key != "moon" or (seen > 0.12 * bright).mean() > 0.4 and bright > 0.03:
            break
    else:
        raise ValueError(f"{key} is never up")
    if not colour and seen.ndim == 3 and light != "L":
        bright = float(np.percentile(seen[..., "RGB".index(light)], 99.7))
    # (a real recording has thousands of frames; more light in each of these few gives as clean a stack)
    light_of_all = float(np.exp(rng.uniform(math.log(150), math.log(25000))))
    camera = Sensor("Simulated colour camera" if colour else "Simulated mono camera", bayer="RGGB" if colour else None,
                    colour=tuple(float(v) for v in np.exp(rng.normal(0, 0.12, 3))) if colour else (1.0, 1.0, 1.0),
                    file_bits=int(rng.choice((8, 16))), full_e=light_of_all,
                    read_e=float(rng.uniform(0.8, 2.5)), black=float(rng.uniform(0.004, 0.05)),
                    level=float(rng.uniform(0.35, 0.8)) / max(bright, 1e-3), hot=int(rng.integers(0, 20)), dust=int(rng.integers(0, 3)))
    return replace(shot, sensor=camera)


def _by_outlines(outline: Outline, truth: score.Truth, size: float, turn: float, picture: np.ndarray) -> np.ndarray:
    """The matrix from the truth's pixels to those of the stack: middle on middle, then only the shift that fits best."""
    a = math.radians(turn)
    m = size * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    middle = (np.array([truth.outline.cx, truth.outline.cy]) + 0.5) * truth.enlarge - 0.5
    m = np.hstack([m, (np.array([outline.cx, outline.cy]) - m @ middle)[:, None]])
    ref, lum = score._luma(truth.diffraction), score._luma(picture)
    better, _ = score._refine(ref, lum, m.copy(), np.ones_like(ref), (2.0 / size,), turn_and_size=False)
    far = (better - m) @ np.append(middle, 1.0)
    return np.asarray(better, np.float64) if np.hypot(*far) < 0.25 * outline.radius + 1 else m


def truth_on(stack: Stack, truth: score.Truth, picture: np.ndarray) -> teach.Truth:
    """The truth beside a recording, laid on the pixels of the stack. picture: the stack finished somehow, to find the place."""
    turn = ((stack.outline.pole_deg - truth.outline.pole_deg + 180) % 360 - 180 if stack.outline and truth.outline else 0.0)
    plain = picture if truth.colour or picture.ndim == 2 else picture.mean(axis=2)
    scale = truth.scale / float(stack.settings.enlarge or 1.0)
    smaller = truth.scale / truth.enlarge / scale  # px of the stack for each of the truth
    h, w = stack.weight.shape
    to, about = score.align(np.ascontiguousarray(plain, np.float32), truth, scale, False, turn, bent=True,
                            there=(stack.weight > 0).astype(np.float32))
    to = np.asarray(to, np.float64)
    if not truth.surface and stack.outline and truth.outline and abs(math.log(max(about["size"], 1e-6))) > 0.03:
        # (a planet of a few pixels is a blurred dot: its size and turn cannot be seen, and the search runs away. They are known)
        to = _by_outlines(stack.outline, truth, smaller, turn, np.ascontiguousarray(plain, np.float32))
    smaller = math.sqrt(abs(np.linalg.det(to[:, :2])))
    img = truth.perfect.astype(np.float32)
    if picture.ndim == 2 and img.ndim == 3:
        img = img.mean(axis=2)
    elif picture.ndim == 3 and img.ndim == 2:
        img = np.dstack([img] * 3)
    if smaller < 1:  # (several of its pixels come into one)
        img = cv2.GaussianBlur(img, (0, 0), 0.35 / smaller)
    img = cv2.warpAffine(img, to, (w, h), flags=cv2.INTER_LINEAR)
    img = np.maximum(img, 0) * (0.6 / max(float(np.percentile(img, 99.9)), 1e-9))
    lum = np.ascontiguousarray(img if img.ndim == 2 else img.mean(axis=2))
    _check(lum, np.ascontiguousarray(plain if plain.ndim == 2 else plain.mean(axis=2), np.float32), stack.weight)
    on = (stack.weight > 0 if truth.surface else cv2.GaussianBlur(lum, (0, 0), 1.0) > 0.03 * float(np.percentile(lum, 99.5)))
    return teach.Truth(img, str(truth.info["shot"]["key"]), truth.limit / scale, scale, 0.0, 0.0,
                       None if truth.surface else stack.outline or truth.outline, on)


FITS = 0.9  # so like the stack the truth has to be, blurred as the stack is: else it lies in the wrong place


def _check(truth: np.ndarray, picture: np.ndarray, weight: np.ndarray) -> None:
    there = (weight > 0.5 * weight.max()).astype(np.float32)
    like = max(score._likeness(picture, cv2.GaussianBlur(truth, (0, 0), s), there) for s in (0.5, 1, 2, 3, 4.5, 7))
    if like < FITS:
        raise ValueError(f"the truth does not fit the stack (likeness {like:.2f})")


def forget(rng: np.random.Generator, stack: Stack) -> None:
    """What files of other programs do not say, now and then."""
    lost: list[str] = []
    if rng.random() < 0.35:
        lost += ["seeing", "seeing_best"]
        lost += ["aperture_mm", "obstruction"] if rng.random() < 0.7 else []
        lost += ["object"] if rng.random() < 0.25 else []
        if rng.random() < 0.3:
            lost.append("scale")
            stack.scale = None
    for name in lost:
        stack.meta.pop(name, None)


def lessons(seed: int, folder: Path, ask: ai.Nets | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    key = str(rng.choice([k for k, _ in OBJECTS], p=[p for _, p in OBJECTS]))
    place = folder / f"recording-{seed}"
    out = []
    try:
        shot = _shot(rng, key, seed)
        made = make_recording(shot, place, workers=1)[0]
        truth = score.Truth.load(place / made["ser"])
        shares = [None, float(rng.uniform(4, 20)), float(rng.uniform(35, 90))][:STACKS]
        for i, percent in enumerate(shares):
            asked = StackSettings(percent=percent, enlarge=1.5 if rng.random() < 0.25 and max(shot.size) < 260 else 1.0)
            stack, _ = pipeline.stack_file(place / made["ser"], asked)
            plain = finisher_for(stack).finish(recipe.built_in(key).finish)
            try:
                there = truth_on(stack, truth, plain.image)
            except ValueError as e:  # (the next stack may fit)
                print(f"lesson {seed}, {key}, stack {i + 1}: {e}", file=sys.stderr, flush=True)
                continue
            for _ in range(LOOKS):
                known = replace(stack, meta=copy.deepcopy(stack.meta))
                forget(rng, known)
                out.append(teach.tried(rng, seed * 10 + i, key, there, known, ask))
    finally:
        shutil.rmtree(place, ignore_errors=True)  # (made here a moment ago)
    return out

"""Teaching the AI that sets the controls (finish/ai.py), from pictures whose truth is known.

    P="bash scripts/py.sh -m planetary_stacker.bench.teach"
    $P make out/ai/data --count 1200 --seed 1        draw, spoil, finish with many settings, score: one .npz for each process
    $P record out/ai/recorded --count 300 --seed 1   the same with whole recordings, stacked by the program (teach_recorded.py)
    $P learn out/ai/data out/ai/recorded             teach the networks, write finish/ai.npz
      (the Moon's own: --file finish/ai_moon.npz)
      (then once more make and record, with another --seed and --ask finish/ai.npz: what the networks would choose themselves is
      tried too; and learn from all lessons together)
    $P test                                          how much nearer to the truth the AI comes, on stacks it has never seen

A truth is a planet (the imager's globes with invented ground that is as strong as the real one: teach_ground.py) or a piece of
the Moon, at any size, turned any way. It is spoiled as a stack is: the telescope's and the air's blur (with wings that the
program's own blur model does not have), fine errors of the alignment, noise that grows with the light and is smoothed as by a
colour camera, haze, scattered light, colours shifted and smeared low in the sky. Often it is not known which telescope it was.

What counts is how near the finished picture comes to **the truth finished with the look of the object's recipe**: the detail at
each size with the right strength, the brightness, the colours, a dark sky.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ..core import stacker
from ..finish import ai, colour, light, recipe
from ..finish.blur import ARCSEC, STACKED_PER, Blur
from ..finish.trial import blurred
from ..finish.which import finisher_for
from ..model import FinishSettings, Meta, Outline, Stack
from . import scenes

# (the Sun is finished in a way of its own, with other light and colours: not learned)
PLANETS = (("jupiter", 0.30), ("saturn", 0.19), ("mars", 0.16), ("moon", 0.19), ("mercury", 0.05), ("venus", 0.05),
           ("uranus", 0.03), ("neptune", 0.03))
SAME = 24  # so many lessons in a row show the same ground: it takes a moment to draw
SOFT = 0.6, 0.45  # so many Mars have an edge that is softer than their detail, as on real recordings, and by how much (arcsec)
ARCSEC_RADIUS = {"jupiter": 20.0, "saturn": 9.0, "mars": 7.0, "venus": 10.0, "uranus": 1.9}
UNKNOWN = 0.12  # so many stacks do not say what they show
GREY = 0.25  # so many planets are recorded through one filter ...
COLOURED = 0.4  # ... and so many Moons with a colour camera
WAVES = {"R": 0.62, "G": 0.53, "B": 0.46, "": 0.55}  # um
LOOKS = 48  # settings tried on each stack
ASKED = 12  # so many of them are what networks taught before would choose, or near it (make --ask)


@dataclass
class Truth:
    """What a perfect picture would show, linear, and how fine a detail the telescope can show there."""

    image: np.ndarray  # (h, w, 3) or (h, w)
    key: str
    limit_px: float  # the telescope's finest pattern (wavelength / aperture), px
    scale: float
    aperture_mm: float
    obstruction: float
    outline: Outline | None
    on: np.ndarray  # where the object is
    filter: str = ""  # in front of a grey camera


def _turned(scale: float, angle: float, mirrored: bool) -> np.ndarray:
    a = math.radians(angle)
    m = np.array([[-math.cos(a), math.sin(a)], [-math.sin(a), -math.cos(a)]])
    return scale * (m @ np.diag([-1.0, 1.0]) if mirrored else m)


def soft_edge(rng: np.random.Generator, key: str) -> float:
    return SOFT[1] * float(np.exp(rng.normal(0, 0.35))) if key == "mars" and rng.random() < SOFT[0] else 0.0


def draw(rng: np.random.Generator, key: str, ground: int = 0) -> Truth:
    when = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(rng.uniform(0, 3600)))
    t = when.timestamp()
    limit = float(np.exp(rng.uniform(math.log(2.3), math.log(8.5))))  # px: from badly sampled to finely, and then enlarged
    aperture = float(np.exp(rng.uniform(math.log(90), math.log(450))))
    scale = 0.53e-6 / (aperture * 1e-3) / ARCSEC / limit
    obstruction = float(rng.choice((0.0, 0.2, 0.25, 0.34, 0.4)))
    angle, mirrored = float(rng.uniform(0, 360)), bool(rng.random() < 0.3)
    m = _turned(scale, angle, mirrored)
    if key == "moon":
        h, w = int(rng.integers(260, 380)), int(rng.integers(260, 380))
        scene = scenes.Moon(float(rng.uniform(-60, 60)), float(rng.uniform(-60, 60)))
        look = scenes.Look(m, (w / 2, h / 2), (h, w))
        for _ in range(12):  # (a piece that lies in the Sun's light)
            img = cv2.resize(scene.picture(t, look.finer(2)), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
            if (img > 0.1 * img.max()).mean() > 0.35 and img.max() > 0.02:
                break
            t += 86400 * float(rng.uniform(1, 6))
        img = img * (0.6 / max(float(np.percentile(img, 99.8)), 1e-6))
        if rng.random() < COLOURED:
            img = _tinted(rng, img)
        return Truth(img, key, limit, scale, aperture, obstruction, None, np.ones((h, w), bool))
    scene = scenes.Planet(key, moons=bool(rng.random() < 0.5), supersample=1, soft_edge=soft_edge(rng, key), ground=ground)
    bv = scene.view(t)
    most = 135.0 if key != "saturn" else 75.0
    if bv.radius_arcsec / scale > most:  # (a smaller part of the same telescope's picture would need no other settings)
        scale = bv.radius_arcsec / float(rng.uniform(0.55, 1.0) * most)
        aperture = 0.53e-6 / (scale * ARCSEC * limit) * 1e3
        m = _turned(scale, angle, mirrored)
    radius = bv.radius_arcsec / scale
    half = radius * (2.55 if key == "saturn" else 1.0) + max(26.0, 0.35 * radius)
    h, w = int(2 * half) + int(rng.integers(0, 30)), int(2 * half) + int(rng.integers(0, 30))
    centre = ((w - 1) / 2 + float(rng.uniform(-3, 3)), (h - 1) / 2 + float(rng.uniform(-3, 3)))
    img = cv2.resize(scene.picture(t, scenes.Look(m, centre, (h, w)).finer(3)), (w, h),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    img *= float(rng.uniform(0.35, 0.8)) / max(float(np.percentile(img, 99.9)), 1e-6)
    through = ""
    if rng.random() < GREY:
        through = str(rng.choice(list(WAVES)))
        img = img[..., "RGB".index(through)] if through else img.mean(axis=2)
        img = img * (float(rng.uniform(0.35, 0.8)) / max(float(np.percentile(img, 99.9)), 1e-6))
    pole = np.linalg.inv(m) @ bv.pole_sky()[:2]
    outline = Outline(*centre, radius, bv.polar_diameter_arcsec / bv.diameter_arcsec,
                      math.degrees(math.atan2(pole[0], -pole[1])) % 360, mirrored)
    lum = np.ascontiguousarray(img if img.ndim == 2 else img.mean(axis=2))
    on = cv2.GaussianBlur(lum, (0, 0), 1.0) > 0.03 * float(np.percentile(lum, 99.5))
    return Truth(img, key, limit, scale, aperture, obstruction, outline, on, through)


def _tinted(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    """The Moon as a colour camera sees it: a little redder than sunlight, and its plains and highlands not quite alike."""
    slow = cv2.GaussianBlur(img, (0, 0), 12.0)
    slow = (slow - slow.mean()) / max(float(slow.std()), 1e-6)
    red, by = float(rng.uniform(0.0, 0.12)), float(rng.normal(0, 0.02))
    warm = np.clip(red + by * slow, -0.2, 0.3)
    return np.dstack([img * (1 + warm), img, img * (1 - warm)]).astype(np.float32)


def spoil(rng: np.random.Generator, truth: Truth, quiet: list | None = None) -> Stack:
    """The stack that a recording of this would have given. quiet: a list that gets the same stack without any noise."""
    img = truth.image
    chans = img if img.ndim == 3 else img[..., None]
    nc = chans.shape[2]
    waves = np.array([0.62, 0.53, 0.46]) if nc == 3 else np.array([WAVES[truth.filter]])
    cut = tuple(float(0.53 / v / truth.limit_px) for v in waves)
    # the air: from nearly nothing to four times the telescope's own blur; with wings as chosen frames have them
    width = float(np.exp(rng.uniform(math.log(0.25), math.log(3.2)))) * truth.limit_px
    main = Blur(width, float(rng.uniform(1.0, 2.0)), cut, truth.obstruction)
    seen = blurred(chans if nc == 3 else chans[..., 0], main).reshape(chans.shape)
    if rng.random() < 0.6:  # a part of the light in another, wider blur: frames that were less good
        part = float(rng.uniform(0.1, 0.45))
        wide = replace(main, seeing=width * float(rng.uniform(1.5, 3.0)))
        seen = (1 - part) * seen + part * blurred(chans if nc == 3 else chans[..., 0], wide).reshape(chans.shape)
    if rng.random() < 0.35:  # a blur in one direction
        long, a = float(rng.uniform(0.2, 0.9)) * truth.limit_px, float(rng.uniform(0, math.pi))
        k = _streak(long, a)
        seen = cv2.filter2D(seen, -1, k, borderType=cv2.BORDER_REFLECT).reshape(chans.shape)
    if nc == 3 and rng.random() < 0.6:  # low in the sky: red and blue beside green, and blue smeared
        a, far = float(rng.uniform(0, 2 * math.pi)), abs(float(rng.normal(0, 0.25))) * truth.limit_px
        for c, by in ((0, -0.8 * far), (2, far)):
            seen[..., c] = colour.shift_channel(np.ascontiguousarray(seen[..., c]), by * math.cos(a), by * math.sin(a))
            seen[..., c] = cv2.filter2D(np.ascontiguousarray(seen[..., c]), -1, _streak(0.7 * abs(by), a),
                                        borderType=cv2.BORDER_REFLECT)
    level = float(np.percentile(seen, 99.5))
    if rng.random() < 0.45 and truth.outline is not None:  # thin cloud, dew: light spread wide
        part, r = float(rng.uniform(0.02, 0.35)) ** 1.3, float(rng.uniform(8, 40))
        seen = (1 - part) * seen + part * cv2.GaussianBlur(seen, (0, 0), r, borderType=cv2.BORDER_CONSTANT).reshape(chans.shape)
    # the camera's colours, and the air's
    gains = np.exp(rng.normal(0, 0.18, nc)).astype(np.float32) if nc == 3 else np.ones(1, np.float32)
    seen = seen * gains
    black = float(rng.uniform(0.0, 0.06)) + (float(rng.uniform(0, 0.12)) if rng.random() < 0.25 else 0.0)
    if truth.outline is None and rng.random() < 0.5:  # haze over a piece of the Moon is light added everywhere
        seen = seen + float(rng.uniform(0, 0.12)) * level
    # noise: from hundreds to a few frames' worth. Two halves
    noise = level * float(np.exp(rng.uniform(math.log(0.0006), math.log(0.03))))
    shot = float(rng.uniform(0.2, 0.95))
    soft = float(rng.choice((0.0, 0.4, 0.55, 0.75)))
    # what both halves have although it is not on the planet: the camera's pattern, smeared by the planet's wandering. It does
    # not become less with more frames, so in a good stack it is the larger part. (It is stronger here than in reality. On real
    # Jupiters 4 to 8 times the noise was once taken for such a pattern, but it was the planet, see `Detail.trust`)
    pattern = np.zeros(seen.shape, np.float32)
    if rng.random() < 0.65:
        fine = float(np.exp(rng.uniform(math.log(0.5), math.log(0.42 * truth.limit_px + 0.6))))
        one = _grain(rng, seen.shape if rng.random() < 0.5 else (*seen.shape[:2], 1), fine)  # (each colour its own, or all alike)
        if rng.random() < 0.5:
            one = cv2.filter2D(one, -1, _streak(float(rng.uniform(0.5, 2.5)), float(rng.uniform(0, math.pi))),
                               borderType=cv2.BORDER_REFLECT)
        one = one.reshape(*seen.shape[:2], -1) / max(float(one.std()), 1e-9)
        strong = min(noise * float(np.exp(rng.uniform(math.log(0.4), math.log(9.0)))), 0.015 * level)
        pattern = strong * one * np.clip(seen / level, 0.05, 1.2)
    if rng.random() < 0.5:
        seen = _bent(rng, seen, float(rng.uniform(0.02, 0.2)) * truth.limit_px, float(rng.uniform(8, 40)))
    halves, silent = [], []
    for _ in range(2):
        x = seen
        if rng.random() < 0.75:  # what the alignment of the patches leaves
            x = _bent(rng, x, float(rng.uniform(0.02, 0.22)) * truth.limit_px, float(rng.uniform(10, 40)))
        s = noise * math.sqrt(2) * np.sqrt((1 - shot) + shot * np.clip(x / level, 0, 1.5))
        silent.append((x + black).astype(np.float32))
        halves.append((x + s * _grain(rng, seen.shape, soft) + pattern + black).astype(np.float32))
    a, b = (v if nc == 3 else v[..., 0] for v in halves)
    if truth.outline is None:  # (what is black on a piece of the Moon has to be guessed: as the stacker does)
        whole = (a + b) / 2
        dark = float(np.quantile(cv2.GaussianBlur(whole if nc == 1 else whole.mean(axis=2), (0, 0), 1.5), 0.01))
        black = stacker._black(whole, np.ones(whole.shape[:2], np.float32), SimpleNamespace(surface=True, background=dark))
    if quiet is not None:
        quiet.append(0.5 * (silent[0] + silent[1]).reshape(a.shape))
    meta = Meta()
    if rng.random() > UNKNOWN:
        meta.put("object", truth.key, "file")
    if truth.filter and rng.random() < 0.7:
        meta.put("filter", truth.filter, "file")
    known = rng.random()
    scale = truth.scale if known < 0.75 else None
    if known < 0.6:
        meta.put("aperture_mm", truth.aperture_mm, "file")
        meta.put("obstruction", truth.obstruction, "file")
    if known < 0.3:  # (as the program's own rule has it, `blur.from_frames`, give or take a quarter)
        seen_by_rule = np.geomspace(0.3, 30, 200) * truth.limit_px
        left = seen_by_rule * np.clip(STACKED_PER * seen_by_rule / truth.limit_px / 1.03, 0.2, 0.6)
        meta.put("seeing", float(np.interp(width * math.exp(rng.normal(0, 0.25)), left, seen_by_rule)) * truth.scale, "file")
    o = truth.outline
    if o is not None and truth.key != "saturn" and rng.random() < 0.3:
        o = None  # (files of other programs: the outline is found in the picture)
    return Stack((a + b) / 2, a, b, np.full(a.shape[:2], 1000, np.float32), frames_used=1000, frames_total=4000, black=black,
                 scale=scale, outline=o, surface=truth.outline is None, meta=meta)


def _streak(length: float, angle: float) -> np.ndarray:
    """A short line as a small picture (sum 1): a blur in one direction, `length` px rms."""
    n = 15
    y, x = np.mgrid[-(n // 2):n // 2 + 1, -(n // 2):n // 2 + 1].astype(np.float32)
    along, across = x * math.cos(angle) + y * math.sin(angle), -x * math.sin(angle) + y * math.cos(angle)
    k = np.exp(-0.5 * (along / max(length, 0.15)) ** 2 - 0.5 * (across / 0.15) ** 2)
    return (k / k.sum()).astype(np.float32)


def _grain(rng: np.random.Generator, shape: tuple, soft: float) -> np.ndarray:
    """Noise of strength 1 for each pixel, smoothed by `soft` px as the colours of a colour camera are."""
    n = rng.standard_normal(shape, np.float32)
    if soft > 0:
        n = cv2.GaussianBlur(n, (0, 0), soft).reshape(shape)
    return n


def _bent(rng: np.random.Generator, x: np.ndarray, by: float, size: float) -> np.ndarray:
    h, w = x.shape[:2]
    small = (max(3, int(h / size) + 2), max(3, int(w / size) + 2))
    d = [cv2.resize(rng.standard_normal(small, np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * by for _ in range(2)]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(x, xx + d[0], yy + d[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).reshape(x.shape)


# --- how near a finished picture comes to the truth ---------------------------------------------------------------------------


class Aim:
    """The truth finished with a look, and what of it counts."""

    def __init__(self, truth: Truth, look: FinishSettings, colours: bool) -> None:
        img = truth.image
        if img.ndim == 3:
            means = np.array([float(img[..., c][truth.on].sum()) for c in range(3)])
            gamma = light.gamma_of(look.gamma, truth.outline is None)
            bal = colour.balance(means, truth.key, gamma=gamma)[0]
            img = np.maximum(img * np.array(bal, np.float32), 0)
            img, amount = img.astype(np.float32), float(look.saturation)
            places = colour.deserts(img, amount, means, bal, truth.key,
                                    truth.outline.radius if truth.outline is not None else 0.25 * min(truth.on.shape))
            amount *= colour.eased(truth.key, gamma)
            img = colour.saturate(img, amount if places is None else amount * places, colour.average(means, bal, truth.key))
        self.flat = img.ndim == 2
        white = light.white_level(img, truth.on)
        gamma = light.gamma_of(look.gamma, truth.outline is None)
        screen = light.tone(img, white, gamma)
        if look.local_contrast > 0:
            size = truth.outline.radius if truth.outline is not None else 0.25 * min(truth.on.shape)
            screen = light.local_contrast(screen, float(look.local_contrast), max(8.0, size / 6),
                                          truth.on.astype(np.float32))
        self.screen = screen
        self.limit = truth.limit_px
        near = cv2.dilate(truth.on.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(0.5 * self.limit)))
        self.on = cv2.GaussianBlur(near.astype(np.float32), (0, 0), max(1.0, 0.4 * self.limit))
        self.away = None
        if truth.outline is not None:
            d = cv2.distanceTransform((1 - near), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            self.away = np.clip(d / (1.5 * self.limit), 0, 1)
        self.bands, self.low = self._split(self._lum(screen))
        self.power = [math.sqrt(float((self.on * b * b).sum() / self.on.sum())) for b in self.bands]
        self.tint = None if self.flat else self._tint(screen)

    @staticmethod
    def _lum(a: np.ndarray) -> np.ndarray:
        return a if a.ndim == 2 else cv2.transform(a, colour.LUMA[None, :])

    def _split(self, lum: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        out, prev = [], cv2.GaussianBlur(lum, (0, 0), 0.22 * self.limit)
        for s in (0.33, 0.5, 0.75, 1.15, 1.8, 2.8):
            nxt = cv2.GaussianBlur(lum, (0, 0), s * self.limit)
            out.append(prev - nxt)
            prev = nxt
        return out, prev

    def _tint(self, a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(np.dstack([a[..., 0] - a[..., 1], a[..., 2] - a[..., 1]]), (0, 0), 0.6 * self.limit)

    def score(self, picture: np.ndarray) -> tuple[float, dict]:
        """0..100, and its parts."""
        lum = self._lum(picture)
        bands, low = self._split(lum)
        total = float(self.on.sum())
        each = [1 - min(math.sqrt(float((self.on * (b - t) ** 2).sum()) / total) / max(p, 1e-4), 1.6)
                for b, t, p in zip(bands, self.bands, self.power)]
        detail = float(np.average(each, weights=(0.6, 0.9, 1, 1, 1, 0.9)))
        tone = math.sqrt(float((self.on * (low - self.low) ** 2).sum()) / total)
        parts = {"detail": 100 * detail, "tone": 100 * (1 - min(tone / 0.18, 1.5))}
        out, weight = 0.64 * parts["detail"] + 0.18 * parts["tone"], 0.82
        if self.tint is not None and picture.ndim == 3:
            off = math.sqrt(float((self.on[..., None] * (self._tint(picture) - self.tint) ** 2).sum()) / (2 * total))
            parts["colour"] = 100 * (1 - min(off / 0.14, 1.5))
            out, weight = out + 0.12 * parts["colour"], weight + 0.12
        if self.away is not None:
            sky = math.sqrt(float((self.away * lum ** 2).sum() / max(self.away.sum(), 1.0)))
            parts["sky"] = 100 * (1 - min(sky / 0.04, 1.5))
            out, weight = out + 0.06 * parts["sky"], weight + 0.06
        return out / weight, parts


# --- making the lessons -------------------------------------------------------------------------------------------------------


def _tries(rng: np.random.Generator, colours: bool) -> list[dict]:
    """Settings to try: sharpening ones in groups, as they take longest, each with a few of the light."""
    spread = {"strength": 0.32, "blur": 0.13, "denoise": 0.4, "local": 0.14, "saturation": 0.16, "gamma": 0.13, "black": 0.025,
              "white": 0.09}
    out = [{}]

    def some(names: tuple[str, ...], most: float) -> dict:
        got = {}
        for n in names:
            lo, hi, _ = ai.MOVES[n]
            if rng.random() < 0.7:
                got[n] = float(np.clip(rng.normal(0.02 if n == "black" else 0, most * spread[n]), lo, hi))
        return got
    while len(out) < LOOKS:
        k = float(rng.choice((0.6, 1.2, 2.0)))
        sharp = some(("strength", "blur", "denoise"), k) if rng.random() < 0.85 else {}
        for _ in range(3):
            names = ("local", "gamma", "black", "white", *(("saturation",) if colours else ()))
            out.append(sharp | (some(names, float(rng.choice((0.6, 1.2, 2.0)))) if rng.random() < 0.85 else {}))
    return out[:LOOKS]


def _asked(rng: np.random.Generator, x: np.ndarray, net: ai.Nets) -> list[dict]:
    """What networks taught before would choose for the stack with the features x, more and less careful, and places near it.
    They look for the best of many guesses, and find the one that they think too well of. Here they learn what it really brings,
    also of the controls that they are not allowed to move on this object."""
    out: list[dict] = []
    for doubt in (0.0, ai.DOUBT, 2 * ai.DOUBT):
        best, _ = ai.best_moves(x, net, doubt, stays={})
        out.append(best)
        for _ in range(ASKED // 3 - 1):
            out.append({n: float(np.clip(best.get(n, 0.0) + rng.normal(0, 0.08) * (hi - lo), lo, hi))
                        for n, (lo, hi, _) in ai.free(x, stays={}).items()})
    return out


def taste(rng: np.random.Generator, look: FinishSettings) -> FinishSettings:
    """The program's recipe, or somebody's own: paler, stronger, darker. The AI comes as near to that look as it can."""
    if rng.random() < 0.55:
        return look
    return replace(look, saturation=round(float(np.clip(look.saturation * math.exp(rng.normal(0, 0.18)), 0.5, 2.2)), 2),
                   local_contrast=round(float(np.clip(look.local_contrast + rng.normal(0, 0.12), 0, 0.7)), 2),
                   gamma=round(20 * float(np.clip((look.gamma or light.GAMMA) * math.exp(rng.normal(0, 0.16)), 0.5, 2.4))) / 20,
                   strength=round(float(np.clip(look.strength + rng.normal(0, 0.15), -0.6, 0.6)), 2))


def lesson(seed: int, ask: ai.Nets | None = None) -> dict | None:
    """One stack: its features, the settings tried (as moves), and how many points each came nearer than the recipe's."""
    rng = np.random.default_rng(seed)
    key = str(rng.choice([k for k, _ in PLANETS], p=[p for _, p in PLANETS]))
    truth = draw(rng, key, seed // SAME)
    return tried(rng, seed, key, truth, spoil(rng, truth), ask)


def tried(rng: np.random.Generator, seed: int, key: str, truth: Truth, stack: Stack, ask: ai.Nets | None = None) -> dict:
    """The lesson that this stack gives. ask: networks whose own choice is tried too."""
    look = taste(rng, recipe.built_in(stack.meta.get_value("object")).finish)
    f = finisher_for(stack)
    start = f.finish(look)
    aim = Aim(truth, look, start.image.ndim == 3)
    base, parts = aim.score(start.image)
    known = ai.features(stack, start)
    moves = _tries(rng, start.image.ndim == 3)
    if ask is not None:
        moves[-ASKED:] = _asked(rng, known, ask)
    y = np.zeros(len(moves), np.float32)
    x = np.zeros((len(moves), len(ai.NAMES)), np.float32)
    for i, m in enumerate(moves):
        x[i] = [m.get(n, 0.0) for n in ai.NAMES]
        y[i] = aim.score(f.finish(ai.typed(start, m, look)).image)[0] - base
    return {"seed": seed, "key": key, "features": known, "moves": x, "gain": y, "base": base,
            "parts": [parts.get(k, np.nan) for k in ("detail", "tone", "colour", "sky")]}


def _lessons(seeds: list[int], file: str, ask: Path | None = None) -> str:
    cv2.setNumThreads(1)
    net = ai.Nets.load(ask) if ask else None
    got = []
    for s in seeds:
        try:
            if "recorded" in Path(file).parent.name:
                from .teach_recorded import lessons
                got += lessons(s, Path(file).parent, net)
            else:
                got.append(lesson(s, net))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as e:
            print(f"lesson {s}: {e!r}", file=sys.stderr, flush=True)
    if got:
        np.savez_compressed(file, **{k: np.array([g[k] for g in got]) for k in got[0]})
    return f"{file}: {len(got)}"


def make(folder: Path, count: int, seed: int, workers: int, piece: int = 24, ask: Path | None = None) -> None:
    """(In a folder with "recorded" in its name: lessons from whole recordings.)"""
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(list(range(s, min(s + piece, seed * 100000 + count))), str(folder / f"{s}.npz"))
            for s in range(seed * 100000, seed * 100000 + count, piece)]
    todo = [v for v in todo if not Path(v[1]).exists()]
    began = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, said in enumerate(pool.map(partial(_lessons, ask=ask), *zip(*todo))):
            print(f"{i + 1}/{len(todo)}  {said}  {time.monotonic() - began:.0f} s", flush=True)


# --- learning -----------------------------------------------------------------------------------------------------------------
HIDDEN = (96, 64)
NETWORKS = 10
WHOLE = 1.5  # a lesson from a whole recording counts so many times: that is what the program will meet


def load(folders: list[Path]) -> dict:
    parts = []
    for f in sorted(q for folder in folders for q in folder.glob("*.npz")):
        with np.load(f, allow_pickle=False) as d:
            parts.append({k: d[k] for k in d.files} | {"whole": np.full(len(d["seed"]), "recorded" in f.parent.name)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _train(f: np.ndarray, m: np.ndarray, y: np.ndarray, count: np.ndarray, check: tuple, seed: int, rounds: int,
           rate: float = 2e-3) -> tuple:
    """One network. f (lessons, features), m (lessons, tries, moves), y (lessons, tries), all scaled; count: how much each lesson
    counts. What it says of a try is
    counted from what it says of no move at all: Adam (Kingma & Ba 2015) on the difference to the points really won, with large
    errors counted less (Huber), and the good tries counted more, since only the best is ever used."""
    rng = np.random.default_rng(seed)
    n_in, (h1, h2) = f.shape[1] + m.shape[2], HIDDEN
    w = [rng.normal(0, 1 / math.sqrt(n_in), (n_in, h1)), np.zeros(h1), rng.normal(0, 1 / math.sqrt(h1), (h1, h2)), np.zeros(h2),
         np.zeros((h2, 1))]
    w = [v.astype(np.float32) for v in w]
    first, second, step = [np.zeros_like(v) for v in w], [np.zeros_like(v) for v in w], 0
    keep, best, size = [v.copy() for v in w], 1e9, 48
    weight = count[:, None] / count.mean() / (1 + (y.max(axis=1, keepdims=True) - y) / 6)
    for r in range(rounds):
        order = rng.permutation(len(f))
        lr = rate * 0.5 * (1 + math.cos(math.pi * r / rounds)) + 1e-5
        for i in range(0, len(order) - size + 1, size):
            k = order[i:i + size]
            tries = m.shape[1]
            fk = f[k] + rng.normal(0, 0.06, (len(k), f.shape[1])).astype(np.float32)
            rows = np.concatenate([np.repeat(fk, tries, axis=0), m[k].reshape(-1, m.shape[2])], axis=1)
            still = np.concatenate([fk, np.zeros((len(k), m.shape[2]), np.float32)], axis=1)
            x = np.vstack([rows, still])
            _, h, _, g, out = ai.forward(w, x)
            said = out[:len(rows), 0] - np.repeat(out[len(rows):, 0], tries)
            wrong = said - y[k].ravel()
            d = np.clip(wrong, -3, 3) * weight[k].ravel()
            back = np.concatenate([d, -d.reshape(len(k), tries).sum(axis=1)])[:, None] / len(rows)
            g3 = g.T @ back
            db = (back @ w[4].T) * (1 - g * g)
            g2, b2 = h.T @ db, db.sum(axis=0)
            da = (db @ w[2].T) * (1 - h * h)
            grads = [x.T @ da, da.sum(axis=0), g2, b2, g3]
            step += 1
            for j, gr in enumerate(grads):
                gr = gr + (2e-4 * w[j] if w[j].ndim == 2 else 0)
                first[j] = 0.9 * first[j] + 0.1 * gr
                second[j] = 0.999 * second[j] + 0.001 * gr * gr
                w[j] -= (lr * first[j] / (1 - 0.9 ** step) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        if check is not None and (r % 5 == 4 or r == rounds - 1):
            lost = _lost([w], *check[:3], check[3])[0]
            if lost < best:
                best, keep = lost, [v.copy() for v in w]
    return (keep if check is not None else w), best


def _lost(ws: list, f: np.ndarray, m: np.ndarray, y: np.ndarray, count: np.ndarray | None = None) -> tuple[float, float]:
    """(points lost on average by taking the try that the networks think best instead of the best one, points won by it)."""
    rows = np.concatenate([np.repeat(f, m.shape[1], axis=0), m.reshape(-1, m.shape[2])], axis=1)
    said = np.mean([ai.forward(w, rows)[-1][:, 0] for w in ws], axis=0).reshape(y.shape)
    took = y[np.arange(len(y)), said.argmax(axis=1)]
    return float(np.average(y.max(axis=1) - took, weights=count)), float(np.average(took, weights=count))


def learn(folders: list[Path], rounds: int, file: Path) -> None:
    d = load(folders)
    f, m, y = d["features"], d["moves"], np.clip(d["gain"], -40, 40)
    middle, spread = f.mean(axis=0), np.maximum(f.std(axis=0), 1e-2)
    unit = np.array([(ai.MOVES[n][1] - ai.MOVES[n][0]) / 4 for n in ai.NAMES], np.float32)
    f, m = np.clip((f - middle) / spread, -4, 4).astype(np.float32), (m / unit).astype(np.float32)
    test = np.where(d["whole"], d["seed"] // 10, d["seed"]) % 7 == 0  # (the stacks of one recording stay together)
    count = np.where(d["whole"], WHOLE, 1.0).astype(np.float32)
    check = f[test], m[test], y[test], count[test]
    print(f"{len(f)} lessons; the best try of each brings {y.max(axis=1).mean():.2f} points", flush=True)
    jobs = [(f[~test], m[~test], y[~test], count[~test], check, s, rounds) for s in range(NETWORKS)]
    with ProcessPoolExecutor(NETWORKS, initializer=_one_thread) as pool:
        got = list(pool.map(_train_job, jobs))
    ws = [g[0] for g in got]
    lost, won = _lost(ws, *check)
    print(f"on {test.sum()} lessons kept back: the try it takes brings {won:.2f} of {won + lost:.2f} points "
          f"(one network alone loses {np.mean([g[1] for g in got]):.2f}, together {lost:.2f})", flush=True)
    kinds = np.char.add(d["key"][test].astype(str), np.where(d["whole"][test], " recorded", ""))
    print("what each kind wins, of what is possible:", flush=True)
    for k in sorted(set(kinds.tolist())):
        less, more = _lost(ws, *(v[kinds == k] for v in check))
        print(f"  {k:20} {int((kinds == k).sum()):4} lessons  {more:+6.2f} of {more + less:.2f}", flush=True)
    ai.Nets(middle.astype(np.float32), spread.astype(np.float32), unit, ws,
            {"lessons": int(len(f)), "won": round(won, 2), "possible": round(won + lost, 2)}).save(file)
    print(f"{file}: {file.stat().st_size / 1e3:.0f} kB", flush=True)


def _one_thread() -> None:
    cv2.setNumThreads(1)


def _train_job(job: tuple) -> tuple:
    return _train(*job)


# --- the examination ----------------------------------------------------------------------------------------------------------


def examine(seed: int) -> tuple | None:
    """A stack it has never seen: (kind, the recipe's points, the AI's points, what it expected, its moves)."""
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    key = str(rng.choice([k for k, _ in PLANETS], p=[p for _, p in PLANETS]))
    truth = draw(rng, key, seed // SAME)
    stack = spoil(rng, truth)
    look = taste(rng, recipe.built_in(stack.meta.get_value("object")).finish)
    f = finisher_for(stack)
    start = f.finish(look)
    aim = Aim(truth, look, start.image.ndim == 3)
    moves, hoped = ai.best_moves(ai.features(stack, start), ai.nets(ai._kind(stack)))
    after = f.finish(ai.typed(start, moves, look))
    return seed, key, aim.score(start.image)[0], aim.score(after.image)[0], hoped, moves


def test(count: int, seed: int, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        got = [v for v in pool.map(examine, range(seed * 100000, seed * 100000 + count), chunksize=2) if v]
    gain = np.array([v[3] - v[2] for v in got])
    print(f"{len(got)} stacks: recipe {np.mean([v[2] for v in got]):.2f}, AI {np.mean([v[3] for v in got]):.2f} "
          f"({gain.mean():+.2f}, it hoped for {np.mean([v[4] for v in got]):+.2f}); better {np.mean(gain > 0.2):.0%}, "
          f"worse {np.mean(gain < -0.2):.0%}, worse by more than 2 {np.mean(gain < -2):.0%}")
    for k, _ in PLANETS:
        g = [v for v in got if v[1] == k]
        if g:
            print(f"  {k:8} {len(g):3}  {np.mean([v[2] for v in g]):6.2f} -> {np.mean([v[3] for v in g]):6.2f}")
    for v in sorted(got, key=lambda v: v[3] - v[2])[:6]:
        print(f"  worst: {v[0]} {v[1]} {v[2]:.1f} -> {v[3]:.1f} (hoped {v[4]:+.1f}) {v[5]}")


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="what", required=True)
    p = sub.add_parser("make")
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=1200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ask", type=Path, help="networks (.npz) whose own choice is tried too")
    p = sub.add_parser("record")
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ask", type=Path)
    p = sub.add_parser("learn")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--rounds", type=int, default=120)
    p.add_argument("--file", type=Path, default=ai.FILE)
    p = sub.add_parser("test")
    p.add_argument("--count", type=int, default=120)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--workers", type=int, default=6)
    got = a.parse_args(argv)
    if got.what == "make":
        make(got.folder, got.count, got.seed, got.workers, ask=got.ask)
    elif got.what == "record":
        folder = got.folder if "recorded" in got.folder.name else got.folder.with_name(got.folder.name + "-recorded")
        make(folder, got.count, got.seed, got.workers, 4, got.ask)
    elif got.what == "learn":
        learn(got.folders, got.rounds, got.file)
    else:
        test(got.count, got.seed, got.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A made-up Moon mosaic with a known truth: for tests, trials and practising.

The Moon is the imager's simulated one (hardware/sim/scenes.py), the tiles are planned by the imager's own planner. Every tile
is cut out of the big picture as a telescope would do it: a little off its place, a little turned, at a slightly different
focus, with its own seeing, light and noise. What was done to each tile is kept, so that the result can be measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..model import Meta, Stack


@dataclass
class TrueTile:
    """What was really done to a tile. tile px -> truth px: x' = matrix @ (x, y, 1), and then moved by `bend`."""

    index: int
    matrix: np.ndarray  # 2x3
    seeing: float  # Gaussian sigma, px
    gain: float
    row: int = 0
    col: int = 0
    bad: str = ""  # "clouds": dim and blurred
    bend: tuple[float, float, float] = (0.0, 0.0, 0.0)  # height in px, and the phases of the slow waves

    def to_truth(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        m = self.matrix
        x, y = np.asarray(x, float), np.asarray(y, float)
        u, v = m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        a, p, q = self.bend
        if a:
            u, v = u + a * np.sin(y / 170.0 + p) * np.cos(x / 230.0), v + a * np.sin(x / 190.0 + q) * np.cos(y / 210.0)
        return u, v


@dataclass
class Trial:
    truth: np.ndarray  # the big picture, float32
    tiles: list[Stack]
    true: list[TrueTile]
    hints: dict  # what the imager would have written into tiles.json
    missing: list[int] = field(default_factory=list)  # planned tiles that were not recorded


def moon_picture(size: int = 3000, phase: float = 0.7, limb_pa_deg: float = 75.0) -> np.ndarray:
    """The simulator's made-up Moon (no maps needed), at most 0.8 bright."""
    from planetary_imager.hardware.sim.scenes import moon
    img = moon(phase, limb_pa_deg).image
    if size != img.shape[0]:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_CUBIC)
    return np.clip(img, 0, None)


def make_trial(truth: np.ndarray, tile_w: int, tile_h: int, radius: float | None = None, phase: float = 0.7,
               limb_pa_deg: float = 75.0,
               overlap: float = 0.2, seed: int = 1, off_px: float = 12.0, turn_deg: float = 0.6, zoom: float = 0.0015,
               bend_px: float = 0.0,
               light: float = 0.06, haze: float = 0.01, noise: float = 0.004, seeing: tuple[float, float] = (0.7, 1.5),
               clouded: tuple[int, ...] = (), again: tuple[int, ...] = (), missing: tuple[int, ...] = (), colour: bool = False,
               scale: float = 0.6,
               time0: float = 1.7974e9, seconds_per_tile: float = 90.0) -> Trial:
    """Tiles of `truth` (its middle is the Moon's centre), planned as the imager does. light: how uneven a tile is lit (part of
    its brightness); haze: stray light, part of full scale; seeing: the smallest and largest blur (sigma, px). clouded: tiles
    behind clouds; again: tiles recorded a second time (last in the list, without clouds); missing: tiles that were not
    recorded."""
    from planetary_imager.control.mosaic import plan_mosaic
    from planetary_imager.imaging.moon import MoonPhase, SkyOrientation

    rng = np.random.default_rng(seed)
    n = truth.shape[0]
    c = (n - 1) / 2
    radius = radius or n / 1.04 / 2
    mp = MoonPhase(phase, math.degrees(math.acos(2 * phase - 1)), limb_pa_deg, 2 * radius * scale, True)
    plan = plan_mosaic(2 * radius, 1.0, tile_w, tile_h, overlap, phase=mp, limb_margin=0.1,
                       orientation=SkyOrientation(north=(0.0, -1.0), east=(1.0, 0.0)))  # (as the simulator's scenes)
    tiles, true, listed = [], [], []
    turn = 0.0
    for t in plan.tiles:
        # (the field of an alt-az mount turns steadily)
        turn += rng.uniform(0.0, 2.0) * turn_deg / max(1, len(plan.tiles) - 1) * 2
        a = math.radians(turn - turn_deg)
        z = 1 + rng.uniform(-zoom, zoom)
        off = rng.uniform(-off_px, off_px, 2)
        ca, sa = z * math.cos(a), z * math.sin(a)
        mid = np.array([(tile_w - 1) / 2, (tile_h - 1) / 2])
        lin = np.array([[ca, -sa], [sa, ca]])
        place = np.array([c + t.x, c + t.y]) + off
        m = np.hstack([lin, (place - lin @ mid)[:, None]])
        bad = "clouds" if t.index in clouded else ""
        tt = TrueTile(t.index, m, float(rng.uniform(*seeing)) * (2.5 if bad else 1.0),
                      float(rng.uniform(0.93, 1.07)) * (0.35 if bad else 1.0),
                      t.row, t.col, bad, (bend_px, rng.uniform(0, 6), rng.uniform(0, 6)))
        gone = t.index in missing
        listed.append({"index": t.index, "row": t.row, "col": t.col, "x": t.x, "y": t.y,
                       "status": "missing" if gone else "done",
                       "mx": float(t.x + off[0] + rng.normal(0, 5)), "my": float(t.y + off[1] + rng.normal(0, 5)),
                       "score": 0.9, "file": None, "rotation_deg": round(math.degrees(a), 2), "clear": round(tt.gain, 3)})
        if not gone:
            true.append(tt)
    for i in again:
        first = next(t for t in true if t.index == i)
        true.append(replace(first, matrix=first.matrix + np.array([[0, 0, 7.3], [0, 0, -4.8]]),
                            seeing=float(rng.uniform(*seeing)),
                            gain=1.02, bad=""))
        listed[i] |= {"mx": listed[i]["mx"] + 7.3, "my": listed[i]["my"] - 4.8, "clear": 1.02}
    for tt in true:
        tiles.append(_cut(truth, tt, tile_w, tile_h, rng, light, haze, noise, colour, scale,
                          time0 + len(tiles) * seconds_per_tile,
                          len(plan.tiles)))
    hints = {"started_utc": time0, "arcsec_per_px": scale, "tile_w": tile_w, "tile_h": tile_h, "tiles": listed}
    return Trial(truth, tiles, true, hints, list(missing))


def _cut(truth: np.ndarray, t: TrueTile, w: int, h: int, rng, light: float, haze: float, noise: float, colour: bool,
         scale: float,
         when: float, planned: int) -> Stack:
    x, y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    u, v = t.to_truth(x, y)
    img = cv2.remap(truth, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)
    img = cv2.GaussianBlur(np.clip(img, 0, None), (0, 0), t.seeing)
    # darker toward the corners, more so on one side; stray light from the bright side of the Moon
    un, vn = (x / (w - 1) * 2 - 1), (y / (h - 1) * 2 - 1)
    a = rng.uniform(-1, 1, 2)
    even = t.gain * (1 - light * (0.6 * (un * un + vn * vn) / 2 + 0.2 * (0.7 * un + 0.3 * vn) + 0.1 * (a[0] * un + a[1] * vn)))
    stray = haze * (1 + 0.5 * a[0] * un + 0.5 * a[1] * vn)
    base = (img * even + stray).astype(np.float32)
    if colour:
        base = np.stack([base * 1.0, base * 0.92, base * 0.8], axis=-1)
    grain = noise * np.sqrt(np.clip(base, 0, None) / 0.5 + 0.02)
    half = [base + (grain * math.sqrt(2) * rng.standard_normal(base.shape, np.float32)) for _ in range(2)]
    meta = Meta()
    meta.put("object", "moon", "imager")
    meta.put("scale", scale, "imager")
    meta.put("mosaic_tile", f"{t.index + 1}/{planned}", "imager")
    n = 400.0
    return Stack(((half[0] + half[1]) / 2).astype(np.float32), half[0].astype(np.float32), half[1].astype(np.float32),
                 np.full((h, w), n, np.float32), time=when, first=when - 20, last=when + 20, frames_used=int(n),
                 frames_total=2000,
                 black=0.0, scale=scale, surface=True, meta=meta)


@dataclass
class PlaceError:
    """How far the tiles are from where they belong, in px of the truth, after the best common shift, turn and scale."""

    rms: float
    worst: float  # the 99th percentile
    each: dict[int, float]  # rms of each tile


def place_error(trial: Trial, to_mosaic, used: list[int] | None = None, step: int = 60) -> PlaceError:
    """to_mosaic(k, x, y) -> where px (x, y) of trial.tiles[k] lies on the mosaic. used: which of them are in it."""
    used = list(range(len(trial.tiles))) if used is None else used
    pts, tru, own = [], [], []
    for k in used:
        h, w = trial.tiles[k].weight.shape
        gx, gy = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
        u, v = trial.true[k].to_truth(gx.ravel(), gy.ravel())
        x, y = to_mosaic(k, gx.ravel(), gy.ravel())
        c = (trial.truth.shape[0] - 1) / 2
        on = np.hypot(u - c, v - c) < c  # (the sky is nowhere)
        pts.append(np.column_stack([x, y])[on])
        tru.append(np.column_stack([u, v])[on])
        own.append(np.full(int(on.sum()), k))
    p, q, own = np.concatenate(pts), np.concatenate(tru), np.concatenate(own)
    a = np.zeros((2 * len(p), 4))
    a[0::2] = np.column_stack([p[:, 0], -p[:, 1], np.ones(len(p)), np.zeros(len(p))])
    a[1::2] = np.column_stack([p[:, 1], p[:, 0], np.zeros(len(p)), np.ones(len(p))])
    s = np.linalg.lstsq(a, q.reshape(-1), rcond=None)[0]
    r = np.hypot(*(a @ s - q.reshape(-1)).reshape(-1, 2).T)
    return PlaceError(float(np.sqrt((r**2).mean())), float(np.percentile(r, 99)),
                      {k: float(np.sqrt((r[own == k] ** 2).mean())) for k in used if (own == k).any()})

"""A small animation of a possible impact (core/impact.py): the planet some seconds before, while and after the light was there,
first as fast as it was, then slowly. The place is marked, and a curve below shows how bright it was, so that everybody can judge
for themselves."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..core import impact
from ..core.frames import Source, each_frame
from ..io.recording import Recording
from ..jobs import Job
from .save import save_animation
from .text import Words, draw

BEFORE_S = 2.0  # shown before and after it, or 1.2 times as long as it lasted
FPS = 20.0  # pictures in a second; the frames in between are averaged
SLOWER = 3  # times, the second time
SIDE = (360, 480)  # px: the picture's side, at least and at most
CURVE = 0.2  # of the side: the curve's height
MARK = (255, 160, 60)  # red, green, blue
GAMMA = 1.8
QUALITY = 75


def film(rec: Recording, event: dict, path: str | Path, calibration=None, job: Job | None = None) -> Path:
    """Writes the animation (WebP, or what the path's ending says) and returns its path, a free name."""
    job = job or Job()
    pictures, times, light = _pictures(rec, event, calibration, job.part(0.0, 0.7))
    n = len(pictures)
    shown = [_with_curve(p, times, light, k) for k, p in enumerate(pictures)]
    clock = [impact.clock({**event, "time": None if rec.times is None else float(event["time"] + t), "frame": event["frame"]})
             for t in times]
    if rec.times is None:
        clock = [f"{t:+.1f} s" for t in times]
    corner = "top left"
    fast = [draw(p, Words([c]), corner) for p, c in zip(shown, clock)]
    slow = [draw(p, Words([c, f"{SLOWER} times slower"]), corner) for p, c in zip(shown, clock)]
    each = float(np.median(np.diff(times))) if n > 1 else 1 / FPS
    play = [(k, each) for k in range(n)] + [(n + k, each * SLOWER) for k in range(n)]
    return save_animation(path, fast + slow, play, quality=QUALITY, job=job.part(0.7, 1.0))


def _pictures(rec: Recording, event: dict, calibration, job: Job) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """(the pictures, uint8 red, green, blue; their times from the brightest moment, s; how bright the place was in each, 1.0 =
    the disk)."""
    from ..core.analyse import _Measure  # (finds the planet's middle as it was found when the impact was)
    src = Source(rec, calibration)
    fps = float(rec.meta.get_value("fps") or 30.0)
    t = np.asarray(rec.times, np.float64) if rec.times is not None else np.arange(rec.n) / fps
    around = max(BEFORE_S, 1.2 * event["seconds"])
    a = int(np.searchsorted(t, t[event["first"]] - around))
    b = int(np.searchsorted(t, t[min(event["last"], rec.n - 1)] + around))
    measure = _Measure(src, False, 0.0, 0.0, 16, None)
    seen = [r for r in each_frame([(i, False) for i in range(a, max(b, a + 2))], measure, job.part(0.0, 0.3),
                                  "Making the animation of the impact") if np.isfinite(r[3]) and r[2] > 0]
    if len(seen) < 2:
        raise ValueError("The planet is not in these frames")
    small = measure.small(src.luma(src.frame(seen[0][0])))
    lit = small > seen[0][12] + 0.25 * seen[0][5]
    across = measure.f * max(np.ptp(np.nonzero(lit.any(k))[0]) + 1 for k in (0, 1))
    half = int(min(0.62 * across, 0.75 * max(rec.width, rec.height)))
    k = float(np.clip(1.0, SIDE[0] / (2 * half + 1), SIDE[1] / (2 * half + 1)))
    out = int(round((2 * half + 1) * k)) // 2 * 2
    # (the same number of frames in each picture, so that it plays evenly)
    apart = float(np.median(np.diff(t[a:b + 1])))
    many = max(1, round(1 / FPS / apart)) if apart > 0 else 1
    groups: dict[int, list[tuple]] = {}
    for r in seen:
        groups.setdefault((r[0] - a) // many, []).append(r)
    sums, times, light = [], [], []
    place = (out - 1) / 2 + event["dx"] * k, (out - 1) / 2 + event["dy"] * k
    yy, xx = np.mgrid[:out, :out]
    away = np.hypot(xx - place[0], yy - place[1])
    r = max(1.5, 0.5 * event["size"] * k)
    inside, ring = away <= r, (away > 2.2 * r + 1) & (away <= 4 * r + 2)

    def one(group: list[tuple]) -> np.ndarray:
        total = 0.0
        for g in group:
            p = src.planes(src.frame(g[0]))
            m = np.array([[1 / k, 0, g[3] - (out - 1) / 2 / k], [0, 1 / k, g[4] - (out - 1) / 2 / k]], np.float32)
            p = cv2.warpAffine(p, m, (out, out), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(float(g[12]),) * 3)
            total = total + (p - g[12]) / g[2]
        return (total / len(group)).astype(np.float32)

    for group, p in zip(groups.values(), each_frame(list(groups.values()), one, job.part(0.3, 1.0))):
        sums.append(p)
        times.append(float(np.mean([t[g[0]] for g in group])) - float(t[event["frame"]]))
        grey = p if p.ndim == 2 else p.mean(axis=2)
        light.append(float(grey[inside].mean() - grey[ring].mean()))
    at = np.array(times)
    curve = np.array(light)
    quiet = np.abs(at) > 1.5 * event["seconds"]
    curve = curve - float(np.median(curve[quiet])) if quiet.any() else curve - float(curve.min())
    usual = np.median(np.stack(sums[:: max(1, len(sums) // 9)]), axis=0)
    flat = usual.reshape(-1, usual.shape[2]) if usual.ndim == 3 else usual.reshape(-1, 1)
    white = np.maximum(np.percentile(flat, 99.7, axis=0), 1e-3) * (1 + min(max(event["peak"], 0.1), 0.5))
    black = np.percentile(flat, 10, axis=0)
    done = []
    for p in sums:
        if p.ndim == 2:
            p = np.repeat(p[..., None], 3, axis=2)
        q = np.clip((p - black.astype(np.float32)) / (white - black).astype(np.float32), 0, 1) ** (1 / GAMMA)
        img = np.ascontiguousarray((255 * q + 0.5).astype(np.uint8))
        done.append(_marked(img, place, max(3.0 * event["size"] * k, 14.0)))
    return done, at, curve


def _marked(img: np.ndarray, place: tuple[float, float], r: float) -> np.ndarray:
    """Four short lines that point at the place, so that nothing covers it."""
    x, y = place
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = (x + dx * r, y + dy * r), (x + dx * 1.6 * r, y + dy * 1.6 * r)
        cv2.line(img, tuple(round(v * 16) for v in a), tuple(round(v * 16) for v in b), MARK, 1, cv2.LINE_AA, 4)
    return img


def _with_curve(img: np.ndarray, times: np.ndarray, light: np.ndarray, now: int) -> np.ndarray:
    """The picture with the light of the place below it, and a dot where the film is."""
    h, w = img.shape[:2]
    tall = int(CURVE * h) // 2 * 2
    strip = np.full((tall, w, 3), 16, np.uint8)
    edge = 8
    x = edge + (times - times[0]) / max(float(times[-1] - times[0]), 1e-6) * (w - 1 - 2 * edge)
    lo, hi = min(float(light.min()), 0.0), max(float(light.max()), 1e-6)
    y = tall - edge - (light - lo) / (hi - lo) * (tall - 2 * edge)
    points = np.round(np.stack([x, y], 1) * 16).astype(np.int32)
    zero = round((tall - edge + lo / (hi - lo) * (tall - 2 * edge)) * 16)
    cv2.line(strip, (edge * 16, zero), ((w - edge) * 16, zero), (74, 66, 59), 1, cv2.LINE_AA, 4)
    cv2.polylines(strip, [points], False, (190, 180, 170), 1, cv2.LINE_AA, 4)
    cv2.circle(strip, tuple(int(v) for v in points[now]), 4 * 16, MARK, -1, cv2.LINE_AA, 4)
    return np.vstack([img, strip])

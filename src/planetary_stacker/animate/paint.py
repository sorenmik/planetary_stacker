"""Draws the picture of any moment from the shots around it (tasks M1 and M5).

The globe: every shot's surface is turned to the moment and mixed place by place, then the light of that moment is put on it.
What does not turn (sky, the outermost limb, Saturn's rings) is mixed where it stands. Jupiter's moons and their shadows are cut
out of both and drawn once, where they are at that moment on their own orbits. How far the orbits are off is the same for a long
time, so it is taken from all pictures nearby together: on one picture alone a belt beside a shadow makes its place wrong by a
pixel."""
from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..geometry.derotate import turn_maps
from ..geometry.limb import LimbModel, luminance
from ..geometry.moons import MoonPlace, find_on_picture, moon_mask, moons_at
from ..geometry.planet import PlanetView
from .shots import CUBIC, LINEAR, Canvas, Ready, Recent, Shelf, Shot, make_ready, shrink_blur, turned, warp

ORBIT_ERROR = 0.04  # of the planet's radius: how far a moon may be from where the orbit says
TOGETHER = 9  # so many pictures nearby say how far
SLOW = 300.0  # seconds: the light on the globe changes so slowly that one drawing, made for a fixed moment, serves this long


@dataclass
class _Moons:
    """The moons and shadows on one shot."""

    hide: np.ndarray | None  # 0..1 on the shot's picture: these places are neither turned nor mixed
    found: dict[str, MoonPlace]


class Painter:
    def __init__(self, shots: Sequence[Shot], shelf: Shelf, canvas: Canvas, gamma: float, rotation=None, keep: int = 6) -> None:
        """canvas: what is drawn (its view may be of any time of the night). keep: so many shots are held ready in memory."""
        self.shots, self.shelf, self.canvas, self.gamma, self.rotation = list(shots), shelf, canvas, gamma, rotation
        first = self.shots[0]
        self.turns = first.turns
        self.moons = self.turns and first.view.body.key == "jupiter"
        if first.view is not None:
            finest = canvas.view.outline.radius / canvas.view.bv.radius_arcsec  # px per arcsecond
            self.k = [finest * canvas.view.at(s.time).bv.radius_arcsec / s.view.outline.radius for s in self.shots]
        else:
            self.k = [1.0 / math.sqrt(abs(np.linalg.det(s.to_canvas(canvas)[:, :2]))) for s in self.shots]
        if self.turns:
            blur = float(np.median([math.hypot(s.limb.blur, s.soften) * k for s, k in zip(self.shots, self.k)]))
            self.light = LimbModel(first.limb.k, blur, first.limb.level)
        self._off: dict[str, np.ndarray] | None = None
        self._lock = threading.Lock()
        self._ready = Recent(self._make_ready, max(3, keep))
        self._moons = Recent(self._find_moons, max(3, keep))  # (each has a mask as large as the picture; made anew in 4 ms)
        self._shade = Recent(self._make_shade, 4)
        self._still = Recent(self._make_still, 2)

    # ------------------------------------------------------------------ one shot, once
    def _make_ready(self, i: int) -> Ready:
        s = self.shots[i]
        return make_ready(self.shelf.get(s.key), s, shrink_blur(self.k[i]))

    def _look_for_moons(self) -> dict[str, np.ndarray]:
        """For each moon and shadow: (time, east, north) for every picture it stands out on, how far it is from its orbit,
        arcsec."""
        with self._lock:
            if self._off is None:
                off: dict[str, list] = {}
                for s in self.shots:
                    img = None
                    for p in moons_at(s.view):
                        if not p.visible or not (0 <= p.x < s.shape[1] and 0 <= p.y < s.shape[0]):
                            continue
                        img = luminance(self.shelf.get(s.key)) if img is None else img
                        seen, _ = find_on_picture(img, p, s.view, max(1.0, s.limb.blur))
                        if seen is not None:
                            (e1, n1), (e0, n0) = s.view.pixel_to_sky(seen.x, seen.y), s.view.pixel_to_sky(p.x, p.y)
                            off.setdefault(p.key, []).append((s.time, float(e1 - e0), float(n1 - n0)))
                self._off = {k: np.array(v) for k, v in off.items()}
            return self._off

    def _where(self, p: MoonPlace, view: PlanetView) -> MoonPlace | None:
        """The place of a moon or shadow, put right by what the pictures nearby in time say; None: it stands out on none."""
        off = self._look_for_moons().get(p.key)
        if off is None:
            return None
        near = off[np.argsort(np.abs(off[:, 0] - view.time), kind="stable")[:TOGETHER]]
        e, n = view.pixel_to_sky(p.x, p.y)
        x, y = view.sky_to_pixel(e + np.median(near[:, 1]), n + np.median(near[:, 2]))
        return replace(p, x=float(x), y=float(y))

    def _find_moons(self, i: int) -> _Moons:
        s = self.shots[i]
        blur = max(1.0, s.limb.blur)
        found: dict[str, MoonPlace] = {}
        lost = []
        for p in moons_at(s.view):
            if not p.visible or not (0 <= p.x < s.shape[1] and 0 <= p.y < s.shape[0]):
                continue
            there = self._where(p, s.view)
            if there is not None:
                found[p.key] = there
            elif p.kind == "shadow" or not p.on_disk:
                lost.append(p)  # it should be there: the place is kept out, as wide as the orbit may be off
        if not found and not lost:
            return _Moons(None, found)
        hide = moon_mask(s.view, s.shape, blur, list(found.values())) if found else np.zeros(s.shape, np.float32)
        for p in lost:
            grow = 1.0 + ORBIT_ERROR * s.view.outline.radius / max(p.radius, 1.0)
            hide = np.maximum(hide, moon_mask(s.view, s.shape, blur, [p], grow))
        return _Moons(hide, found)

    # ------------------------------------------------------------------ the plain globe, nearly the same all night
    def _window(self, to: PlanetView) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1): the part of the canvas with the globe."""
        o, (w, h) = to.outline, self.canvas.size
        pad = o.radius + 4 * self.light.blur + 3
        return max(0, int(o.cx - pad)), max(0, int(o.cy - pad)), min(w, int(o.cx + pad) + 2), min(h, int(o.cy + pad) + 2)

    def _make_shade(self, key: tuple) -> list[np.ndarray]:
        step, x0, y0, x1, y1 = key
        to = self.canvas.view_at(step * SLOW)
        near = to.with_outline(to.outline.moved(-x0, -y0))
        ks = self.light.k
        one = self.light.shade(near, (y1 - y0, x1 - x0), 0)
        return [one if c == 0 or ks[c] == ks[0] else self.light.shade(near, (y1 - y0, x1 - x0), c) for c in range(len(ks))]

    def _make_still(self, step: int) -> np.ndarray:
        from ..geometry.saturn import static_mask
        return static_mask(self.canvas.view_at(step * SLOW), self.canvas.shape, self.light.blur)

    # ------------------------------------------------------------------ the picture
    def picture(self, time: float, parts: Sequence[tuple[int, float]]) -> np.ndarray:
        """0..1 with the screen's gamma, float32. parts: (number of the shot, share)."""
        img = self.linear(time, parts)
        return np.power(np.maximum(img, 0.0, out=img), np.float32(1.0 / self.gamma), out=img)

    def linear(self, time: float, parts: Sequence[tuple[int, float]]) -> np.ndarray:
        n = self.shots[0].colours
        shape = self.canvas.shape + (() if n == 1 else (n,))
        wide = (lambda a: a) if n == 1 else (lambda a: a[..., None])
        sky, covered = np.zeros(shape, np.float32), np.zeros(self.canvas.shape, np.float32)
        ready = [(self.shots[i], w, self._ready(i), self._moons(i) if self.moons else _Moons(None, {})) for i, w in parts]
        for s, w, r, m in ready:
            to_shot = s.to_canvas(self.canvas)
            c = warp(r.cover, to_shot, self.canvas.size, LINEAR) * np.float32(w)
            rest = r.rest
            if m.hide is not None:
                free = 1.0 - m.hide
                rest, c = rest * wide(free), c * (0.001 + 0.999 * warp(free, to_shot, self.canvas.size, LINEAR))
            sky += warp(rest, to_shot, self.canvas.size, CUBIC, cv2.BORDER_REPLICATE) * wide(c)
            covered += c
        sky /= wide(np.maximum(covered, 1e-6, out=covered))
        out = sky
        if not self.turns:
            return out
        to = self.canvas.view_at(time)
        x0, y0, x1, y1 = self._window(to)
        near = to.with_outline(to.outline.moved(-x0, -y0))
        box = (y1 - y0, x1 - x0)
        total, seen = np.zeros(box + shape[2:], np.float32), np.zeros(box, np.float32)
        for s, w, r, m in ready:
            maps = turn_maps(s.view, near, box, self.rotation)
            surface, weight = turned(r, s, near, box, self.rotation, maps)
            if m.hide is not None:
                weight = weight * np.clip(1.0 - maps.surface(m.hide, LINEAR), 0.0, 1.0)
            weight = np.float32(w) * (weight + np.float32(1e-4))
            total += surface * wide(weight)
            seen += weight
        step = round(time / SLOW)
        shades = self._shade((step, x0, y0, x1, y1))
        total /= wide(seen)
        globe = total
        for c in range(n):
            globe[(...,) if n == 1 else (..., c)] *= shades[min(c, len(shades) - 1)]
        if ready[0][2].still is not None:
            still = self._still(step)
            out = self._whole(ready, wide, shape) * wide(still) + out * wide(1.0 - still)
            globe = globe * wide(1.0 - still[y0:y1, x0:x1])
        out[y0:y1, x0:x1] += globe
        if self.moons:
            self._draw_moons(out, ready, to)
        return out

    def _whole(self, ready, wide, shape) -> np.ndarray:
        """The pictures as they are, mixed by their shares only: for what does not turn."""
        out = np.zeros(shape, np.float32)
        for s, w, r, _ in ready:
            shade = [s.limb.shade(s.view, s.shape, c) for c in range(s.colours)]
            img = r.flat * (shade[0] if s.colours == 1 else np.dstack(shade)) + r.rest
            out += np.float32(w) * warp(img, s.to_canvas(self.canvas), self.canvas.size, CUBIC, cv2.BORDER_REPLICATE)
        return out

    def _draw_moons(self, out: np.ndarray, ready, to: PlanetView) -> None:
        h, w = self.canvas.shape
        for p in moons_at(to):
            group = [(s, share, m.found[p.key]) for s, share, _, m in ready if p.key in m.found] if p.visible else []
            if not group:
                continue
            total = sum(g[1] for g in group)
            there = self._where(p, to)
            tx, ty = there.x, there.y
            reach = p.radius + 2.5 * max(1.0, self.light.blur) + 2.0
            x0, y0 = max(0, int(tx - reach - 2)), max(0, int(ty - reach - 2))
            x1, y1 = min(w, int(tx + reach + 3)), min(h, int(ty + reach + 3))
            if x1 <= x0 or y1 <= y0:
                continue
            acc = np.zeros((y1 - y0, x1 - x0) + out.shape[2:], np.float32)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            far = np.hypot(xx - tx, yy - ty)
            # Only the moon or shadow itself is drawn, not the piece of picture it was cut out with: that would bring along the
            # globe (or the sky) that was around it in its recording, and at the limb that is a round patch of globe on the
            # sky, with a ring where it ends.
            around = np.clip((far - p.radius) / (1.5 * max(1.0, self.light.blur)) - 1.0, 0.0, 1.0).astype(np.float32)
            wide_ = (lambda a: a) if out.ndim == 2 else (lambda a: a[..., None])
            sigma = 0.5 * reach

            def light_around(img: np.ndarray) -> np.ndarray:
                """What is around the moon or shadow, drawn on across it."""
                cover = cv2.GaussianBlur(around, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
                blurred = cv2.GaussianBlur(img * wide_(around), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
                return blurred / wide_(np.maximum(cover, 1e-3))

            was = np.zeros_like(acc)
            for s, share, f in group:
                a = s.to_canvas(self.canvas)[:, :2]
                shift = np.array([f.x, f.y]) - a @ np.array([tx - x0, ty - y0])
                gain = s.gain[:s.colours] if s.colours > 1 else s.gain.mean()
                m = np.hstack([a, shift[:, None]])
                piece = warp(self.shelf.get(s.key), m, (x1 - x0, y1 - y0), CUBIC, cv2.BORDER_REPLICATE)
                piece = np.float32(share / total) * piece * gain
                acc += piece
                was += light_around(piece)
            here = out[y0:y1, x0:x1]
            if p.kind == "shadow":
                # a shadow: with the light that is around its new place; and it makes nothing brighter, so the limb stays
                low = 0.02 * float(was.max()) + 1e-6
                acc *= np.clip((light_around(here) + low) / (was + low), 0.0, 2.0)
                np.minimum(acc, here, out=acc)
                alpha = np.clip((reach - far) / max(1.0, 0.4 * reach), 0.0, 1.0).astype(np.float32)
                alpha = alpha * alpha * (3 - 2 * alpha)
                out[y0:y1, x0:x1] = here * (1 - wide_(alpha)) + acc * wide_(alpha)
            else:  # a moon: what it is brighter (or darker) than what was around it, added to what is at its new place
                # (what was around it is only known roughly at the limb: never darker or brighter than both the piece and
                # the place, or the sky beside a moon would get a black rim)
                new = here + (acc - was) * wide_(1.0 - around)
                np.clip(new, np.minimum(here, acc), np.maximum(here, acc), out=new)
                out[y0:y1, x0:x1] = new

"""How bright a plain globe would look: darker toward the limb, dark beyond the terminator, softened by the blur.

The law is Minnaert's (1941, "The reciprocity principle in lunar photometry", Astrophysical Journal 93, 403):
brightness = mu0^k * mu^(k-1), with mu the cosine of the viewing angle and mu0 that of the Sun's. k = 1 is a matt ball,
k = 0.5 a disk as bright at the limb as in the middle. The value of k is fitted to each picture and colour.

Dividing a picture by this model leaves what the surface itself looks like ("flat"), which can be turned with the planet;
multiplying by the model of another moment puts the light back where it belongs then.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .planet import PlanetView

FLOOR = 0.03  # of the model's brightest place: below it the picture is left as it is rather than divided (see flatten)


def luminance(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else image.mean(axis=2)


class Light:
    """The geometry of the light on one view's picture, worked out once: then the plain globe for any k and blur is cheap."""

    def __init__(self, view: PlanetView, shape: tuple[int, int], window: tuple[int, int, int, int] | None = None,
                 supersample: int = 1, only: np.ndarray | None = None) -> None:
        """only: a mask (of the window, not supersampled): the light is worked out there alone and is 0 elsewhere (quicker)."""
        x0, y0, x1, y1 = window or (0, 0, shape[1], shape[0])
        s = self.s = max(1, int(supersample))
        self.size = (x1 - x0, y1 - y0)
        xs = (np.arange((x1 - x0) * s, dtype=np.float64) + 0.5) / s - 0.5 + x0
        ys = ((np.arange((y1 - y0) * s, dtype=np.float64) + 0.5) / s - 0.5 + y0)[:, None]
        if only is not None and s == 1:
            xs, ys = np.broadcast_to(xs, only.shape)[only], np.broadcast_to(ys, only.shape)[only]
        pts, _, rho = view.body_points(xs, ys, clamp=True)
        nrm = view._normals(pts)
        mu, mu0 = nrm @ view._to_disk.T[:, 2], nrm @ view.bv.sun_body
        r_px = view.outline.radius * s
        f = np.float32

        def full(a: np.ndarray, fill: float = 0.0) -> np.ndarray:
            if only is None or s > 1:
                return a.astype(f)
            out = np.full(only.shape, fill, f)
            out[only] = a
            return out

        self.log_mu = full(np.log(np.maximum(mu, 0.02)))
        self.log_mu0 = full(np.log(np.clip(mu0, 1e-6, None)))
        # the part of each pixel that is on the disk, and in sunlight (limb and terminator softened over about a pixel)
        self.alpha = full(np.clip((1.0 - rho) * r_px * view.ratio + 0.5, 0.0, 1.0) * np.clip(mu0 * r_px * 0.5 + 0.5, 0.0, 1.0))
        self.rho = full(rho, 9.0) if s == 1 else None
        self.lat = full(np.degrees(np.arcsin(np.clip(nrm[..., 2], -1.0, 1.0)))) if s == 1 else None  # planetographic

    def shade(self, k: float, blur: float = 0.0) -> np.ndarray:
        out = np.exp(np.float32(k) * self.log_mu0 + np.float32(k - 1.0) * self.log_mu) * self.alpha
        if self.s > 1:
            out = cv2.resize(out, self.size, interpolation=cv2.INTER_AREA)
        if blur > 0.05:
            out = cv2.GaussianBlur(out, (0, 0), float(blur), borderType=cv2.BORDER_CONSTANT)
        return out


def shading(view: PlanetView, shape: tuple[int, int], k: float = 0.9, blur: float = 0.0, supersample: int = 1,
            window: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """The plain globe of `view` on a picture of `shape` (h, w): float32, about 1 in the middle of a full disk, 0 on the
    sky. blur: Gaussian sigma in px. window (x0, y0, x1, y1): only this part is made (and returned)."""
    return Light(view, shape, window, supersample).shade(k, blur)


@dataclass(frozen=True)
class LimbModel:
    """The light on a plain globe as one picture shows it."""

    k: tuple[float, ...]  # Minnaert's exponent of each colour
    blur: float  # Gaussian sigma of the picture's blur at the limb, px
    level: tuple[float, ...]  # the brightness of the middle of the disk above the sky, of each colour

    def shade(self, view: PlanetView, shape: tuple[int, int], channel: int = 0, blur: float | None = None) -> np.ndarray:
        return shading(view, shape, self.k[min(channel, len(self.k) - 1)], self.blur if blur is None else blur)

    def shades(self, view: PlanetView, shape: tuple[int, int], channels: int) -> list[np.ndarray]:
        """The plain globe in each of `channels` colours (the geometry is worked out once)."""
        light = Light(view, shape)
        made: dict[float, np.ndarray] = {}
        out = []
        for c in range(channels):
            k = self.k[min(c, len(self.k) - 1)]
            if k not in made:
                made[k] = light.shade(k, self.blur)
            out.append(made[k])
        return out

    def to_json(self) -> dict:
        return {"k": list(self.k), "blur": self.blur, "level": list(self.level)}


def disk_window(view: PlanetView, shape: tuple[int, int], beyond_px: float) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the part of the picture that holds the disk and `beyond_px` around it."""
    o = getattr(view, "outline", view)  # (an Outline will do)
    pad = o.radius + beyond_px + 2
    return (max(0, int(o.cx - pad)), max(0, int(o.cy - pad)), min(shape[1], int(o.cx + pad) + 2),
            min(shape[0], int(o.cy + pad) + 2))


def fit_limb_model(image: np.ndarray, view: PlanetView, black: float | list = 0.0, blur: float | None = None) -> LimbModel:
    """Minnaert's k of each colour and the blur at the limb, for a picture whose outline is known (`view`).

    Belts and zones make the surface uneven from south to north, but along a latitude it is nearly the same from limb to
    limb. So each strip of latitude gets its own brightness, and k and the blur are those with which the plain globe fits
    the picture best along the strips."""
    img = image if image.ndim == 3 else image[..., None]
    black = np.broadcast_to(np.asarray(black, np.float32), (img.shape[2],))
    f = int(math.ceil(view.outline.radius / 90.0))
    if f > 1:  # a large disk: fitted on a smaller picture, which is as good for these two numbers and much quicker
        sh, sw = img.shape[0] // f, img.shape[1] // f
        small = cv2.resize(img[:sh * f, :sw * f], (sw, sh), interpolation=cv2.INTER_AREA)
        m = fit_limb_model(small, view.with_outline(view.outline.scaled(1.0 / f)), black, None if blur is None else blur / f)
        return LimbModel(m.k, m.blur * f if blur is None else float(blur), m.level)
    shape = img.shape[:2]
    r = view.outline.radius
    win = disk_window(view, shape, max(8.0, 0.12 * r))
    x0, y0, x1, y1 = win
    light = Light(view, shape, win)
    beyond = 1.0 + max(8.0, 0.12 * r) / (r * view.ratio)
    use = (light.rho < beyond).ravel()
    # about 3 px each
    strips = np.clip(((light.lat + 90.0) / 180.0 * (math.pi * r / 3.0)).astype(np.int64), 0, None).ravel()[use]
    n = int(strips.max()) + 1

    count = np.bincount(strips, minlength=n)

    def err(v: np.ndarray, k: float, sigma: float, level: bool = False) -> tuple[float, float]:
        m = light.shade(k, sigma).ravel()[use].astype(np.float64)
        a = np.bincount(strips, v * m, n) / np.maximum(np.bincount(strips, m * m, n), 1e-12)
        return float(((v - a[strips] * m) ** 2).mean()), float(np.median(a[count > 20])) if level else 0.0

    def best(v: np.ndarray, grid: np.ndarray, f) -> float:
        e = [f(float(g)) for g in grid]
        i = int(np.argmin(e))
        if 0 < i < len(grid) - 1 and e[i - 1] - 2 * e[i] + e[i + 1] > 0:  # the parabola through the three lowest
            return float(grid[i] + 0.5 * (grid[i + 1] - grid[i - 1]) / 2 * (e[i - 1] - e[i + 1]) / (e[i - 1] - 2 * e[i] + e[i + 1]))
        return float(grid[i])

    lum = (img[y0:y1, x0:x1] - black).mean(axis=2).astype(np.float64).ravel()[use]
    k_lum = 0.9
    if blur is None:
        blur = 0.02 * r
        for _ in range(2):
            grid = np.geomspace(0.4, max(1.5, 0.08 * r), 12)
            blur = best(lum, np.log(grid), lambda g: err(lum, k_lum, math.exp(g))[0])
            blur = float(math.exp(blur))
            k_lum = best(lum, np.arange(0.5, 1.31, 0.1), lambda k: err(lum, k, blur)[0])
    ks, levels = [], []
    for c in range(img.shape[2]):
        v = (img[y0:y1, x0:x1, c] - black[c]).astype(np.float64).ravel()[use]
        k = best(v, np.arange(0.5, 1.31, 0.1), lambda k: err(v, k, blur)[0])
        ks.append(k)
        levels.append(err(v, k, blur, True)[1])
    return LimbModel(tuple(ks), float(blur), tuple(levels))


def flatten(image: np.ndarray, shade: np.ndarray, black: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(flat, rest): the picture with the globe's light taken out, and what is left over.

    flat = (image - black) / (shade + floor) is the surface alone where the globe is bright enough. Where the model is
    dark (the very limb, the sky) dividing would only blow up noise; there `rest` = image - black - flat * shade keeps
    what the picture shows, and it is not turned. Together: flat * shade + rest == image - black, exactly."""
    floor = FLOOR * float(shade.max() or 1.0)
    img = image.astype(np.float32) - np.float32(black)
    flat = img / (shade + floor)
    return flat, img - flat * shade

"""The planet's outline found on a stack by itself (task E2): centre, radius (so the scale), where the pole points.

The limb of a blurred planet is not where the brightness is half: the disk gets darker toward its limb, a phase takes a
sliver off one side, and blur moves the steepest place inward. So nothing is measured on the edge itself. A plain globe is
drawn as the ephemeris says it looked (flattening, tilt, phase), darkened toward the limb (limb.py), multiplied by the
brightness of each latitude as the middle of the disk shows it (belts reach the limb), blurred, and laid over the picture.
Centre, radius, pole direction, blur and limb darkening are changed until it fits best in a band around the limb
(least squares, Levenberg-Marquardt). Saturn is drawn with its rings, whose outer edge is what fixes its size and direction.

The pole direction is then measured a second way on Jupiter and Saturn: the belts follow the latitudes, so the direction is
right when the surface looks most alike along each latitude.

What one picture cannot tell is said, not guessed: which end of a banded planet's axis is north, and whether the picture is
mirrored. A phase tells half of it (the Sun's side is known), the imager's values tell the rest, and `find_orientation`
finds both from the direction in which the detail moves between two stacks of one night.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from ..model import Outline, Stack, Value
from .limb import Light, disk_window, luminance
from .planet import PlanetView, apparent_ratio, as_body, body_view_at, north_deg_for, outline_for, pole_deg_for

BAND_INSIDE = 0.80  # the fit looks at the picture from this part of the radius outward
MIN_RADIUS = 12.0  # px: a smaller disk is not fitted
UNSURE = 1.2  # the imager's scale counts when the fit leaves not even this many times less than it does
PHASE_SHIFTS = 0.97  # with less of the disk lit than this, its middle is looked for by its horns and its limb
BANDED = ("jupiter", "saturn")  # belts along the latitudes
PHASE_TELLS_PX = 0.25  # the dark sliver of the phase must be this wide to say where the Sun is
SETTLED = "Derotating two stacks of the night tells which it is, or say it on the Derotate tab."
SURE_PER_BLUR = 0.8  # in bad air the measured size can be off by so many times blur / radius (trials on simulated planets)
SURE_OF = {"mars": 0.12}  # and by at least this part of it here: haze and dark plains at the limb pass for a larger disk
UNEXPLAINED = 0.16  # of the planet's brightness: a fit that leaves more than this has failed, and its size says nothing (0.13 at most
# on 720 simulated stacks where it found the planet, 0.19 and more where it did not)
# The limb darkening (Minnaert's exponent) is at most this. A darker limb on a larger disk looks much like the wide wings that the
# air gives a blur, and the fit took that: simulated Mars came out 6 to 11 % too large. (Sharp real pictures: Mars 0.72, Uranus 0.77,
# Neptune 0.70, Jupiter 0.97 to 1.07)
MOST_DARK, MOST_DARK_OF = 1.15, {"mars": 0.9, "mercury": 0.9, "uranus": 1.1, "neptune": 1.1}


@dataclass
class FoundOutline:
    """What find_outline found. Angles in degrees, lengths in px of the picture given."""

    outline: Outline
    scale: float | None  # arcseconds per pixel of this picture, from the planet's size that night
    centre_sigma: float = 0.0  # how sure: one standard deviation, px
    radius_sigma: float = 0.0
    pole_sigma: float = 0.0
    blur: float = 0.0  # Gaussian sigma of the blur at the limb, px
    k: float = 0.9  # limb darkening (Minnaert's exponent) of the luminance
    how: dict = field(default_factory=dict)  # "centre", "radius", "pole", "north", "mirrored": how each was found
    turn_known: bool = False  # which way the planet turns on the picture (enough for derotation; north may still be open)
    north_known: bool = False  # which end of the axis is north
    mirrored_known: bool = False
    expected: Outline | None = None  # from the imager's scale and north, when there were any
    agrees: bool | None = None  # with the imager's values (None: there were none)
    other_size: bool = False  # the planet's size surely does not fit the scale that was written (or typed in)
    question: str | None = None  # what to ask the user; None: nothing
    notes: list[str] = field(default_factory=list)  # plain sentences for the user
    numbers: dict = field(default_factory=dict)  # everything measured, for the log

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items()}


# --------------------------------------------------------------------------------------------- the model picture
class _Model:
    """The plain planet for one mirror setting, compared with the picture on a fixed set of pixels."""

    def __init__(self, lum: np.ndarray, body, time: float, mirrored: bool, start: Outline, band: bool = True) -> None:
        self.lum, self.body, self.time, self.mirrored = lum, as_body(body), time, mirrored
        self.saturn = self.body.key == "saturn"
        self.bv = body_view_at(self.body, time)
        self.ratio = apparent_ratio(self.bv)
        reach = start.radius * (2.4 if self.saturn else 1.0)
        self.beyond = max(8.0, 0.15 * start.radius)
        self.win = disk_window(replace(start, radius=reach), lum.shape, self.beyond)
        x0, y0, x1, y1 = self.win
        self.sub = lum[y0:y1, x0:x1].astype(np.float64)
        self.gain: tuple | None = None
        view = self.view(self.params(start))
        self.only = None
        light = Light(view, lum.shape, self.win)
        if not band:
            self.use = np.ones(self.sub.shape, bool)
        elif self.saturn:  # the globe's limb where the rings and their shadow are not near
            from .saturn import static_mask
            x0, y0, x1, y1 = self.win
            free = static_mask(view.with_outline(view.outline.moved(-x0, -y0)), (y1 - y0, x1 - x0), 2.0) < 0.02
            self.use = (light.rho > BAND_INSIDE) & (light.rho < 1.0 + self.beyond / (start.radius * self.ratio)) & free
        else:
            far = 1.0 + self.beyond / (start.radius * self.ratio)
            self.use = (light.rho > BAND_INSIDE) & (light.rho < far)
            # the model is only worked out where the blur can carry it into the band
            reach = (3.0 * _most_blur(start.radius, known=True) + 3.0) / (start.radius * self.ratio)
            self.only = (light.rho > BAND_INSIDE - reach) & (light.rho < far + reach)
        self.v = self.sub[self.use]

    @staticmethod
    def params(o: Outline, blur: float = 2.0, k: float = 0.9) -> np.ndarray:
        return np.array([o.cx, o.cy, o.radius, o.pole_deg, blur, k], np.float64)

    def outline(self, p: np.ndarray) -> Outline:
        return Outline(float(p[0]), float(p[1]), float(p[2]), self.ratio, float(p[3]) % 360.0, self.mirrored)

    def view(self, p: np.ndarray) -> PlanetView:
        return PlanetView(self.body, self.time, self.outline(p), self.bv)

    def basis(self, p: np.ndarray) -> list[np.ndarray]:
        """The pictures whose weighted sum is the model: the globe, (Saturn: the rings), the sky."""
        view = self.view(p)
        blur, k = float(p[4]), float(p[5])
        light = Light(view, self.lum.shape, self.win, only=self.only)
        globe = light.shade(k, 0.0)
        out = []
        if self.saturn:
            from .saturn import ring_layer
            x0, y0, x1, y1 = self.win
            shifted = view.with_outline(view.outline.moved(-x0, -y0))
            rl, through = ring_layer(shifted, (y1 - y0, x1 - x0), max(blur, 0.3), apart=True)
            globe = globe * through
            out += rl  # each ring with its own brightness
        globe = cv2.GaussianBlur(globe, (0, 0), max(blur, 0.3), borderType=cv2.BORDER_CONSTANT)
        if self.gain is not None:  # (measured on the blurred picture, so it goes on after the blur)
            globe = globe * self._gain_map(view, light)
        out.insert(0, globe)
        return out

    def residuals(self, p: np.ndarray) -> np.ndarray:
        cols = [b[self.use].astype(np.float64) for b in self.basis(p)] + [np.ones(self.v.size)]
        a = np.column_stack(cols)
        self.amps, *_ = np.linalg.lstsq(a, self.v, rcond=None)
        return a @ self.amps - self.v

    def _side(self, view: PlanetView) -> np.ndarray:
        """0 on the planet's left-hand half .. 1 on its right-hand half, changing softly over the middle."""
        x0, y0, x1, y1 = self.win
        q, _ = view._disk_coords(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64)[:, None])
        return np.clip(q / 0.3 + 0.5, 0.0, 1.0)

    def _gain_map(self, view: PlanetView, light: Light) -> np.ndarray:
        left, right = self.gain
        t = self._side(view)
        return ((1.0 - t) * np.interp(light.lat, *left) + t * np.interp(light.lat, *right)).astype(np.float32)

    def learn_gain(self, p: np.ndarray) -> None:
        """The brightness of each latitude, from the ring of the disk next to the limb (but three blurs away from it), on
        the left and the right half apart: what the surface is like where it meets the limb."""
        view = self.view(p)
        light = Light(view, self.lum.shape, self.win)
        shade = light.shade(float(p[5]), float(p[4]))
        sky = float(self.amps[-1]) if hasattr(self, "amps") else 0.0
        far = max(0.85, 1.0 - 3.0 * float(p[4]) / (float(p[2]) * self.ratio))
        inside = (light.rho > 0.6) & (light.rho < far) & (shade > 0.15)
        if self.saturn:
            from .saturn import static_mask
            x0, y0, x1, y1 = self.win
            inside &= static_mask(view.with_outline(view.outline.moved(-x0, -y0)), (y1 - y0, x1 - x0), float(p[4])) < 0.05
        side = self._side(view)
        step = max(1.0, 180.0 / (math.pi * p[2]) * 2.0)  # about 2 px on the central meridian
        n = int(180.0 / step) + 2
        centres = (np.arange(n) + 0.5) * step - 90.0
        tables = []
        for half in (side < 0.999, side > 0.001):
            m = inside & half
            if m.sum() < 50:
                self.gain = None
                return
            ratio = (self.sub[m] - sky) / shade[m]
            idx = np.floor((light.lat[m] + 90.0) / step).astype(int)
            s, c = np.bincount(idx, ratio, n), np.bincount(idx, minlength=n)
            have = c >= 6
            if have.sum() < 3:
                self.gain = None
                return
            tables.append((centres[have], s[have] / c[have]))
        norm = float(np.median(np.concatenate([tables[0][1], tables[1][1]])))
        self.gain = tuple((c, g / norm) for c, g in tables)


def _most_blur(radius: float, known: bool = False) -> float:
    """The widest blur (Gaussian sigma, px) that is tried: bad air hides a third of a disk. (It was 8 px at most once. Where the
    real one is wider, the size gave way instead.) known: the size is, so the blur may be wider without the two being mixed up."""
    return max(3.0, (0.45 if known else 0.3) * radius)


def _solve(model: _Model, p: np.ndarray, free: tuple[int, ...], iters: int = 12) -> tuple[np.ndarray, float, np.ndarray]:
    """Levenberg-Marquardt on the chosen parameters: (parameters, mean square of what is left, their covariance)."""
    if model.v.size < 3 * len(free):  # (it went off the picture)
        raise ValueError("no round planet fits what is in this picture")
    steps = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.02])
    dark = MOST_DARK_OF.get(model.body.key, MOST_DARK)
    p = np.array([*p[:5], min(p[5], dark)])
    far = 0.6 * p[2]  # (no first guess is worse than this: further away the fit has lost the planet)
    lo = np.array([p[0] - far, p[1] - far, max(MIN_RADIUS / 2, 0.6 * p[2]), -np.inf, 0.3, 0.3])
    hi = np.array([p[0] + far, p[1] + far, 1.6 * p[2], np.inf, _most_blur(p[2], known=2 not in free), dark])
    free = list(free)
    r = model.residuals(p)
    cost = float(r @ r)
    lam = 1e-2
    jac = None
    for _ in range(iters):
        jac = np.empty((r.size, len(free)))
        for j, i in enumerate(free):
            q = p.copy()
            q[i] += steps[i]
            jac[:, j] = (model.residuals(q) - r) / steps[i]
        a, g = jac.T @ jac, jac.T @ r
        better = False
        for _ in range(6):
            try:
                step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            q = p.copy()
            q[free] = np.clip(p[free] + step, lo[free], hi[free])
            rq = model.residuals(q)
            cq = float(rq @ rq)
            if cq < cost:
                small = float(np.max(np.abs(q[free] - p[free]) / steps[free])) < 0.05 or cost - cq < 1e-5 * cost
                p, r, cost, lam, better = q, rq, cq, lam / 5, True
                break
            lam *= 5
        if not better or small:
            break
    model.residuals(p)
    cov = np.zeros((len(free), len(free)))
    if jac is not None:
        try:
            cov = np.linalg.inv(jac.T @ jac) * cost / max(1, r.size - len(free))
        except np.linalg.LinAlgError:
            pass
    return p, cost / r.size, cov


# --------------------------------------------------------------------------------------------- a first guess
def _first_guess(lum: np.ndarray, body, bv, sky: float | None) -> tuple[float, float, float, float, float]:
    """(cx, cy, radius, axis_deg, sky): the bright object by its shape. axis_deg: the direction of its short axis
    (where a pole points, one end or the other), clockwise from up."""
    sm = cv2.GaussianBlur(lum, (0, 0), 1.5)
    if sky is None:
        sky = float(np.percentile(sm, 5))
    peak = float(np.percentile(sm, 99.8))
    edge = np.concatenate([sm[0], sm[-1], sm[:, 0], sm[:, -1]])
    dark = sm[sm <= np.median(sm)]
    noise = 1.4826 * float(np.median(np.abs(dark - np.median(dark)))) + 1e-6
    if peak - sky < 15 * noise or peak - sky <= 0:
        raise ValueError("there is no bright object on a dark sky in this picture")
    saturn = body.key == "saturn"
    thr = sky + (0.12 if saturn else 0.3) * (peak - sky)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((sm > thr).astype(np.uint8), connectivity=8)
    if n <= 1:
        raise ValueError("there is no bright object on a dark sky in this picture")
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(stats[k, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT,
                                                  cv2.CC_STAT_AREA))
    if np.median(edge) > thr or sum((x <= 0, y <= 0, x + w >= lum.shape[1],
                                     y + h >= lum.shape[0])) >= 1 and area > 0.5 * lum.size:
        raise ValueError("the object fills the picture: there is no outline to find (a close-up of the Moon or the Sun?)")
    if x <= 0 or y <= 0 or x + w >= lum.shape[1] or y + h >= lum.shape[0]:
        raise ValueError("the planet is cut off by the edge of the picture")
    m = cv2.moments((labels == k).astype(np.uint8), binaryImage=True)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    val, vec = np.linalg.eigh(cov)
    short = vec[:, 0]
    axis = math.degrees(math.atan2(short[0], -short[1])) % 180.0
    if saturn:
        from .saturn import RING_OUTER
        ys, xs = np.nonzero(labels == k)
        along = (xs - cx) * vec[0, 1] + (ys - cy) * vec[1, 1]
        radius = 0.5 * float(np.percentile(along, 99.7) - np.percentile(along, 0.3)) / RING_OUTER
        # rings seen from the side can be too faint to count as a part of the bright object: then that is the globe alone. The
        # other way across it is the globe's own size, with and without rings
        across = (xs - cx) * short[0] + (ys - cy) * short[1]
        globe = 0.5 * float(np.percentile(across, 99.7) - np.percentile(across, 0.3)) / apparent_ratio(bv)
        if radius < 0.75 * globe:
            radius = globe
    else:
        radius = math.sqrt(area / (math.pi * apparent_ratio(bv) * max(0.3, min(1.0, bv.illuminated))))
        if bv.illuminated < PHASE_SHIFTS:
            cx, cy, radius = _disk_of_phase(lum, (labels == k).astype(np.uint8), (cx, cy, radius), bv, sky)
    if radius < MIN_RADIUS:
        raise ValueError(f"the planet is only {2 * radius:.0f} px across: too small to find its outline")
    return cx, cy, radius, axis, sky


def _disk_of_phase(lum: np.ndarray, lit: np.ndarray, middle: tuple, bv, sky: float) -> tuple[float, float, float]:
    """(cx, cy, radius) of the whole disk of which only a part is lit: the middle of that part is not the middle of the disk.
    From one horn to the other is the disk's whole width, at every phase, so the smallest circle around the lit part is the
    disk. The horns of a thin crescent are too faint to see; there a circle through the bright limb is nearer. What is nearest
    to the picture counts."""
    edge = np.vstack(cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])[:, 0].astype(np.float64)
    (x, y), radius = cv2.minEnclosingCircle(edge.astype(np.float32))
    guesses = [middle, (x, y, radius + 0.5)]  # (the contour runs through the middles of the outermost pixels)
    sun = np.array([middle[0] - x, middle[1] - y])
    size = float(np.hypot(*sun))
    if size > 1e-3:
        out = edge - (x, y)
        far = np.hypot(*out.T)
        along = np.degrees(np.arctan2(out @ (-sun[1], sun[0]), out @ sun))  # 0: where the light is
        limb = [edge[here][np.argmax(far[here])] for a in range(-65, 65, 5) if (here := (along >= a) & (along < a + 5)).any()]
        limb = np.array(limb).reshape(-1, 2)  # (the outermost in each direction: a crescent has an inner edge as well)
        if len(limb) >= 8:  # x² + y² = 2ax + 2by + c
            (a, b, c), *_ = np.linalg.lstsq(np.column_stack([2 * limb, np.ones(len(limb))]), (limb ** 2).sum(axis=1), rcond=None)
            fitted = math.sqrt(max(c + a * a + b * b, 0.0)) + 0.5
            if 0.7 * radius < fitted < 2.0 * radius:
                guesses.append((float(a), float(b), fitted))
    yy, xx = np.mgrid[:lum.shape[0], :lum.shape[1]].astype(np.float32)
    light = np.maximum(cv2.GaussianBlur(lum, (0, 0), 1.5) - sky, 0)

    def unlike(g: tuple) -> float:
        """How much of the light a plain disk of this phase, lit from where the light is, does not explain."""
        gx, gy, gr = g
        to = np.array([middle[0] - gx, middle[1] - gy]) if g is not middle else sun
        to = to / max(float(np.hypot(*to)), 1e-6)
        u, v = (xx - gx) / gr, (yy - gy) / gr
        up = np.sqrt(np.clip(1.0 - u * u - v * v, 0.0, None))
        phase = math.radians(bv.phase_angle)
        disk = np.clip((u * to[0] + v * to[1]) * math.sin(phase) + up * math.cos(phase), 0.0, None) * (up > 0)
        disk = cv2.GaussianBlur(np.ascontiguousarray(disk.astype(np.float32)), (0, 0), max(1.5, 0.04 * gr))
        n = float((disk * light).sum())
        return 1.0 - n * n / max(float((disk * disk).sum() * (light * light).sum()), 1e-30)
    return min(guesses, key=unlike)


def _from_meta(stack: Stack | None, scale, north_deg, mirrored) -> tuple[float | None, float | None, bool | None]:
    if stack is not None:
        m = stack.meta
        scale = scale if scale is not None else (m.get_value("scale") or stack.scale)
        if scale is not None and stack.settings.enlarge not in (None, 1.0) and stack.scale is None:
            scale = scale / stack.settings.enlarge
        if stack.scale is not None:
            scale = stack.scale
        if north_deg is None and m.known("north_deg") is not None:
            a, b = m.get_value("north_deg"), m.get_value("north_end_deg")
            north_deg = a if b is None else a + 0.5 * ((b - a + 180.0) % 360.0 - 180.0)  # the middle of the recording
        if mirrored is None and m.known("mirrored") is not None:
            mirrored = bool(m.get_value("mirrored"))
    return scale, north_deg, mirrored


def _angle_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def find_outline(stack_or_image, body, time: float, scale: float | None = None, north_deg: float | None = None,
                 mirrored: bool | None = None, quick: bool = False) -> FoundOutline:
    """The planet's outline on a stack (or a picture: linear, one or three colours).

    body: the imager's key ("jupiter") or Body; time: UTC seconds of the picture. scale (arcsec per px of this picture),
    north_deg (celestial north, clockwise from up) and mirrored are the imager's values when it wrote any: they are taken
    from the stack's own notes when not given, used as the starting point, and compared with what is found.
    quick: on a picture of half the size only (a few times faster, about twice less exact).

    Raises ValueError with a plain reason when there is no whole planet on a dark sky to fit."""
    stack = stack_or_image if isinstance(stack_or_image, Stack) else None
    image = stack.image if stack is not None else np.asarray(stack_or_image)
    b = as_body(body)
    if b.key in ("sun", "moon"):
        raise ValueError("the Sun and the Moon are not fitted with an outline here")
    scale, north_deg, mirrored = _from_meta(stack, scale, north_deg, mirrored)
    black = float(np.mean(stack.black)) if stack is not None else None
    lum = np.ascontiguousarray(luminance(image).astype(np.float32))
    bv = body_view_at(b, time)
    cx, cy, radius, axis, sky = _first_guess(lum, b, bv, black if black else None)
    notes: list[str] = []
    how: dict = {}
    numbers: dict = {"first_guess": [cx, cy, radius, axis]}

    expected = None
    if scale is not None:
        expected = outline_for(b, time, scale, north_deg or 0.0, bool(mirrored), (cx, cy))
    banded = b.key in BANDED
    flat_enough = (1.0 - apparent_ratio(bv)) * radius > 1.5 or b.key == "saturn"  # the outline itself shows the axis
    phase_px = radius * (1.0 - math.cos(math.radians(bv.phase_angle)))
    mir = bool(mirrored)
    # which way the pole points to start with: the imager's north, else the short axis of the shape
    if north_deg is not None:
        pole0 = pole_deg_for(bv, north_deg, mir)
        if flat_enough and abs(_angle_diff(axis, pole0)) > 90:
            axis += 180.0
        starts = [pole0 if not flat_enough else axis % 360.0]
        if abs(_angle_diff(starts[0], pole0)) > 90:
            starts[0] = (starts[0] + 180.0) % 360.0
    elif flat_enough:
        starts = [axis % 360.0, (axis + 180.0) % 360.0]
    else:
        starts = [float(a) for a in np.arange(0.0, 360.0, 30.0)]

    # a smaller picture first: quick, and good enough to choose between the starts
    f = max(1, math.ceil(radius / (45.0 if b.key == "saturn" else 70.0)))
    if b.key == "saturn":
        quick = True  # (its rings make the picture five times as wide: the smaller one is exact enough)
    sh, sw = lum.shape[0] // f, lum.shape[1] // f  # (whole blocks of f px only, else a place on it is not f times that)
    small = cv2.resize(lum[:sh * f, :sw * f], (sw, sh), interpolation=cv2.INTER_AREA) if f > 1 else lum
    if f > 1:
        small = np.ascontiguousarray(small)
    free_pole = flat_enough or phase_px > PHASE_TELLS_PX * 2
    free = (0, 1, 2, 3, 4, 5) if free_pole else (0, 1, 2, 4, 5)
    tried = []
    for pole in starts:
        o = Outline(cx, cy, radius, apparent_ratio(bv), pole, mir).scaled(1.0 / f)
        mdl = _Model(small, b, time, mir, o, band=b.key != "saturn")
        p = mdl.params(o, blur=max(1.0, 0.02 * o.radius))
        if len(starts) > 2:  # many starts: only look, do not fit yet
            r = mdl.residuals(p)
            tried.append((float(r @ r) / r.size, p, mdl))
            continue
        if tried:  # the other end of the axis: everything else as found for the first
            first = tried[0][1].copy()
            first[3] = (first[3] + 180.0) % 360.0
            mdl = _refit_band(tried[0][2], small, first)
            p, cost, _ = _solve(mdl, first, free)
            mdl.learn_gain(p)
            mdl = _refit_band(mdl, small, p)
            p, cost, _ = _solve(mdl, p, free)
            tried.append((cost, p, mdl))
            continue
        cost = None
        for _ in range(2):
            p, cost, _ = _solve(mdl, p, free)
            mdl.learn_gain(p)
            mdl = _refit_band(mdl, small, p)
        p, cost, _ = _solve(mdl, p, free)
        tried.append((cost, p, mdl))
    if len(starts) > 2:
        tried.sort(key=lambda t: t[0])
        best = []
        for cost, p, mdl in tried[:2]:
            for _ in range(2):
                p, cost, _ = _solve(mdl, p, free)
                mdl.learn_gain(p)
                mdl = _refit_band(mdl, small, p)
            p, cost, _ = _solve(mdl, p, free)
            best.append((cost, p, mdl))
        tried = best
    held = False
    if expected is not None and b.key != "saturn":
        middle = ((cx + 0.5) / f - 0.5, (cy + 0.5) / f - 0.5) if bv.illuminated < PHASE_SHIFTS else None
        for n, found in enumerate(tried):
            if (other := _as_written(found, small, expected.radius / f, middle, free)) is not None:
                tried[n], held = other, True
        if held:
            free = tuple(i for i in free if i != 2)
    tried.sort(key=lambda t: t[0])
    cost, p, mdl = tried[0]
    numbers["candidates"] = [{"pole_deg": float(t[1][3]) % 360.0, "left_over": float(t[0])} for t in tried]

    # the Sun's side: does the phase show?
    sun_side_known = False
    if len(tried) > 1 and phase_px > PHASE_TELLS_PX:
        margin = tried[1][0] / max(tried[0][0], 1e-30)
        numbers["phase_margin"] = margin
        sun_side_known = margin > 1.03
    elif len(tried) == 1 and north_deg is not None:
        sun_side_known = True

    centre_how = None
    # the full picture
    if f > 1 and not quick:
        o = mdl.outline(p)
        o = replace(o, cx=(o.cx + 0.5) * f - 0.5, cy=(o.cy + 0.5) * f - 0.5, radius=o.radius * f)
        gain = mdl.gain
        mdl = _Model(lum, b, time, mir, o)
        mdl.gain = gain
        p = mdl.params(o, blur=float(p[4]) * f, k=float(p[5]))
        p, cost, cov = _solve(mdl, p, free, iters=3)
        mdl.learn_gain(p)
        p, cost, cov = _solve(mdl, p, free, iters=4)
        k_scale = 1.0
    else:
        p, cost, cov = _solve(mdl, p, free, iters=3)
        if b.key == "saturn":
            # the rings fix the size and the direction; along their length they hold the centre only loosely, and what
            # the model does not know of them pulls it. The globe's own limb, clear of the rings, holds it better
            limb_only = _Model(small, b, time, mir, mdl.outline(p), band=True)
            limb_only.gain = mdl.gain
            if limb_only.use.sum() > 200:
                amps = mdl.amps
                p, _, cov2 = _solve(limb_only, p, (0, 1), iters=6)
                cov[:2, :2] = cov2
                mdl.residuals(p)
                centre_how = "fitted: the globe's limb clear of the rings"
        k_scale = float(f)
        p = p.copy()
        p[0], p[1], p[2], p[4] = (p[0] + 0.5) * f - 0.5, (p[1] + 0.5) * f - 0.5, p[2] * f, p[4] * f
    blur, k = float(p[4]), float(p[5])
    # neighbouring pixels are not independent (blur, and what the model leaves out): the errors are larger than the
    # least squares say, by about the number of pixels across one blur
    widen = k_scale * math.sqrt(max(1.0, 2.0 * math.sqrt(math.pi) * blur / k_scale)) * 2.0
    sig = np.sqrt(np.maximum(np.diag(cov), 0.0)) * widen
    names = [("cx", "cy", "radius", "pole", "blur", "k")[i] for i in free]
    sigma = dict(zip(names, (float(s) for s in sig)))
    outline = Outline(float(p[0]), float(p[1]), float(p[2]), apparent_ratio(bv), float(p[3]) % 360.0, mir)
    what = "the rings' outer edge and the globe" if b.key == "saturn" else "a model of the blurred, darkened limb"
    how["centre"] = centre_how or f"fitted: {what}"
    how["radius"] = f"fitted: {what}" if not held else "the scale that was written: the picture alone does not tell the size"
    # what the trials on simulated planets show on top of that (surface markings at the limb pull the fit a little)
    sigma["cx"], sigma["cy"] = math.hypot(sigma.get("cx", 0.0), 0.03), math.hypot(sigma.get("cy", 0.0), 0.03)
    sigma["radius"] = math.hypot(sigma.get("radius", 0.02 * outline.radius if held else 0.0), 0.07 * blur)
    if "pole" in sigma:
        sigma["pole"] = math.hypot(sigma["pole"], 0.05 if flat_enough else 2.0)
    pole_sigma = sigma.get("pole", 180.0)
    how["pole"] = "the outline's shape" if flat_enough else ("the terminator" if free_pole else "not found")
    numbers["pole_from_outline"] = [outline.pole_deg, pole_sigma]

    if banded and not quick:
        try:
            belts, belts_sigma = pole_from_belts(lum, PlanetView(b, time, outline, bv), blur, k, float(mdl.amps[-1]))
            numbers["pole_from_belts"] = [belts, belts_sigma]
            if belts_sigma < pole_sigma and abs(_angle_diff(belts, outline.pole_deg)) < 6.0:
                w1, w2 = 1.0 / max(pole_sigma, 1e-3) ** 2, 1.0 / max(belts_sigma, 1e-3) ** 2
                both = outline.pole_deg + _angle_diff(belts, outline.pole_deg) * w2 / (w1 + w2)
                outline = replace(outline, pole_deg=both % 360.0)
                pole_sigma = 1.0 / math.sqrt(w1 + w2)
                how["pole"] = "the belts' direction and the outline's shape"
        except ValueError:
            pass

    found_scale = bv.radius_arcsec / outline.radius
    res = FoundOutline(outline, found_scale, float(math.hypot(sigma.get("cx", 0.0), sigma.get("cy", 0.0)) / math.sqrt(2.0)),
                       sigma.get("radius", 0.0), float(pole_sigma), blur, k, how, expected=expected, notes=notes,
                       numbers=numbers)
    numbers["left_over_rms"] = math.sqrt(max(cost, 0.0))
    numbers["level"] = float(mdl.amps[0])
    numbers["sky"] = float(mdl.amps[-1])

    # north and mirroring
    name = b.name
    moons = None
    if stack is not None and b.key == "jupiter" and flat_enough and mirrored is None and north_deg is None:
        moons = _told_by_moons(stack, outline, b.key, time, sun_side_known and len(tried) > 1)
    if moons is not None:
        outline = res.outline = moons[0]
    if north_deg is not None and mirrored is not None:
        res.north_known = res.mirrored_known = True
        how["north"] = how["mirrored"] = "the imager's values"
        if len(tried) > 1 and sun_side_known and abs(_angle_diff(outline.pole_deg, pole_deg_for(bv, north_deg, mir))) > 90:
            res.north_known = False
    elif b.key == "saturn" and len(tried) > 1 and tried[1][0] > 1.03 * tried[0][0] and abs(bv.sub_obs_lat) > 1.0:
        res.north_known, res.mirrored_known = True, mirrored is not None
        how["north"] = f"the rings pass in front of the globe on its {'south' if bv.sub_obs_lat > 0 else 'north'} side"
        how["mirrored"] = "given" if mirrored is not None else "not known"
        if mirrored is None:
            notes.append(f"Whether the picture is mirrored cannot be told from one picture of Saturn. {SETTLED}")
    elif moons is not None and moons[1]:
        res.north_known, res.mirrored_known = True, True
        how["north"] = how["mirrored"] = "the places of the moons"
    elif mirrored is not None and sun_side_known:
        res.north_known, res.mirrored_known = True, True
        how["north"] = f"{name}'s phase: the darker limb is away from the Sun"
        how["mirrored"] = "given"
    elif sun_side_known or moons is not None:
        how["north"] = how["mirrored"] = "half known from the phase" if sun_side_known else "half known from the moons"
        shown = f"{name}'s phase fits" if sun_side_known else "The places of the moons fit"
        notes.append(f"It is not certain which way north is: {shown} two cases, the picture as it is drawn, or a mirrored one with "
                     f"{'north at the other end of the axis' if flat_enough else 'the pole elsewhere'}. {SETTLED}")
    else:
        how["north"] = how["mirrored"] = "not known"
        if banded or flat_enough:
            notes.append(f"Which end of {name}'s axis is north, and whether the picture is mirrored, cannot be told from one picture. "
                         f"{SETTLED}")
        elif not free_pole:
            notes.append(f"Where {name}'s pole points cannot be told from this picture: its disk is round and fully lit.")

    res.turn_known = bool((res.north_known and res.mirrored_known) or (sun_side_known and len(tried) > 1 and flat_enough)
                          or moons is not None)
    # against the imager's values
    if expected is not None:
        d_r = outline.radius / expected.radius - 1.0
        numbers["radius_against_imager"] = d_r
        sure = max(_unsure(b.key, blur / outline.radius), 3 * res.radius_sigma / outline.radius)
        ok = abs(d_r) < sure
        if north_deg is not None:
            d_p = _angle_diff(outline.pole_deg, pole_deg_for(bv, north_deg, mir))
            numbers["pole_against_imager_deg"] = d_p
            if how["pole"] != "not found":
                turned = abs(d_p) > max(3.0, 3 * pole_sigma)
                ok = ok and not turned
                if turned:
                    found_north = north_deg_for(bv, outline.pole_deg, mir)
                    res.question = (f"North seems to be {abs(d_p):.0f}° away from where the imager wrote it "
                                    f"(found {found_north:.0f}°, written {north_deg % 360:.0f}°). Which is right?")
        failed = numbers["left_over_rms"] > UNEXPLAINED * abs(numbers["level"])
        res.other_size = abs(d_r) >= sure and not failed
        res.agrees = bool(ok)
    return res


def size_note(body, written: float, measured: float, typed: bool = False) -> str:
    """What the user is told when the planet's size does not fit the image scale (arcsec per px: as written, and measured)."""
    d = written / measured - 1.0  # (of the planet's size in px)
    return (f"{as_body(body).name} is {abs(d) * 100:.1f} % {'larger' if d > 0 else 'smaller'} than the image scale "
            f"{'that was typed in' if typed else 'in the recording'} says ({written:.4f}″ per pixel "
            f"{'typed in' if typed else 'written'}, {measured:.4f}″ measured). " +
            ("The planet's outline and derotation go by the measured size, everything else by what was typed in."
             if typed else "The measured scale is used."))


def take_scale(stack: Stack, measured: float | None) -> None:
    """From now on the stack goes by this image scale (arcsec per px of the stack), measured on the planet, and not by the one
    written in the recording. None: by the written one again. The seeing was measured with the written scale too, so it changes
    with it: in pixels it is right."""
    enlarge = stack.settings.enlarge or 1.0
    if (was := stack.info.pop("scale_written", None)) is not None:
        for name, (value, source) in was.items():
            if stack.meta.source(name) == "measured" or name != "scale":  # (a scale typed in since stays)
                stack.meta[name] = Value(value, source)
        stack.scale = float(stack.meta.get_value("scale")) / enlarge
    if measured is None or not stack.scale:
        return
    k = measured / stack.scale
    names = [n for n in ("scale", "seeing", "seeing_best") if stack.meta.get_value(n)]
    stack.info["scale_written"] = {n: [stack.meta[n].value, stack.meta[n].source] for n in names}
    for n in names:
        stack.meta[n] = Value(stack.meta[n].value * k, stack.meta[n].source)
    stack.meta["scale"] = Value(float(measured) * enlarge, "measured")  # (the same number in both places, to the last digit)
    stack.scale = float(measured)


def _told_by_moons(stack: Stack, outline: Outline, body, time: float, side_known: bool) -> tuple[Outline, bool] | None:
    """Which end of the axis is north, and whether the picture is mirrored, from the moons beside the planet: they stand where
    the orbits put them in one of the four ways only. (the outline that way round, whether that settles both; if not, only which
    way the planet turns is sure). None: they do not tell.

    side_known: which way the planet turns is known already, so only two of the four ways are possible."""
    from ..core.moons import find_spots
    from .moons import ORBIT_ERROR, moons_at
    spots = find_spots(replace(stack, outline=outline))
    if not spots:
        return None
    at = np.array([(s.x, s.y) for s in spots])
    h, w = stack.image.shape[:2]
    edge = 0.05 * outline.radius
    ways = []
    for turn, other in ((0.0, False), (180.0, True), (180.0, False), (0.0, True)):
        side = (turn > 0) != other  # (turned round and mirrored as well, the planet still turns the same way)
        if side and side_known:
            continue
        o = replace(outline, pole_deg=(outline.pole_deg + turn) % 360.0, mirrored=outline.mirrored != other)
        seen = missing = 0
        apart = 0.0
        for m in moons_at(PlanetView.for_time(body, time, o)):
            if m.kind != "moon" or not m.visible or m.on_disk or not (edge < m.x < w - edge and edge < m.y < h - edge):
                continue
            d = float(np.hypot(at[:, 0] - m.x, at[:, 1] - m.y).min())
            if d < ORBIT_ERROR * outline.radius + 1.0:
                seen, apart = seen + 1, apart + d
            elif math.hypot(m.x - o.cx, m.y - o.cy) > 1.25 * o.radius:  # (nearer, it may be lost in the planet's light)
                missing += 1
        ways.append((seen - missing, seen, apart / max(seen, 1), side, o))
    best = max(v[0] for v in ways)
    same = [v for v in ways if v[0] == best and v[1] > 0]
    if best < 1 or not same or len({v[3] for v in same}) > 1:
        return None
    as_found = [v for v in same if v[4] == outline]
    taken = as_found[0] if as_found else min(same, key=lambda v: v[2])
    return taken[4], len(same) == 1


def _unsure(key: str, blur: float) -> float:
    """By what part of it the size that the fit finds can be off. blur: of the radius."""
    return max(SURE_OF.get(key, 0.02), SURE_PER_BLUR * blur)


def _as_written(found: tuple, lum: np.ndarray, radius: float, middle: tuple | None, free: tuple) -> tuple | None:
    """(cost, parameters, model) with the size that the imager's scale gives, when the fit came to another one (by 4 to 50 %)
    although the picture does not really tell: in bad air a larger disk with a softer edge looks nearly the same. None: the
    fit stands. A scale that is wrong (another Barlow lens) is still found, since a sharp edge in the wrong place fits badly.
    Where the two differ by less than the fit can be off (`_unsure`), the written size counts however well the other fits."""
    _, p, mdl = found
    off = abs(p[2] / radius - 1.0)
    if not 0.04 < off < 0.5:
        return None
    q = np.array([*(middle or p[:2]), radius, p[3], min(p[4], 2.0), 0.8])
    held = tuple(i for i in free if i != 2)
    try:
        other = _refit_band(mdl, lum, q)
        other.gain = None
        q, _, _ = _solve(other, q, held)
        other.learn_gain(q)
        q, cost, _ = _solve(other, q, held)
        # both on the same pixels, around the one disk and around the other: around a disk that is much too large there is only
        # sky, which fits every disk
        for at in (q, p) if off >= _unsure(mdl.body.key, p[4] / p[2]) else ():
            written, fitted = _refit_band(other, lum, at), _refit_band(mdl, lum, at)
            if not fitted.v.size or np.sum(written.residuals(q) ** 2) >= UNSURE * np.sum(fitted.residuals(p) ** 2):
                return None
    except ValueError:
        return None
    return cost, q, other


def _refit_band(mdl: _Model, lum: np.ndarray, p: np.ndarray) -> _Model:
    """The same model with its band of pixels laid around the outline as it is now."""
    new = _Model(lum, mdl.body, mdl.time, mdl.mirrored, mdl.outline(p), band=not mdl.saturn)
    new.gain = mdl.gain
    return new


# --------------------------------------------------------------------------------------------- the belts
def pole_from_belts(lum: np.ndarray, view: PlanetView, blur: float, k: float, sky: float = 0.0, reach: float = 5.0,
                    step: float = 0.5) -> tuple[float, float]:
    """(pole_deg, sigma): the pole direction with which the surface looks most alike along each latitude.

    The picture is divided by the plain globe; for a number of directions near the one given, the spread of what is left
    along strips of latitude is added up; the lowest spread wins. sigma: from doing the same on the east and the west
    half of the disk apart."""
    o = view.outline
    win = disk_window(view, lum.shape, 2.0)
    x0, y0, x1, y1 = win
    light = Light(view, lum.shape, win)
    shade = light.shade(k, blur)
    inside = (light.rho < 0.88) & (shade > 0.25)
    if view.body.key == "saturn":
        from .saturn import static_mask
        inside &= static_mask(view.with_outline(o.moved(-x0, -y0)), (y1 - y0, x1 - x0), blur) < 0.05
    if inside.sum() < 400:
        raise ValueError("too little of the disk to see belts on")
    flat = (lum[y0:y1, x0:x1] - sky) / np.maximum(shade, 1e-3)
    flat = cv2.GaussianBlur(flat.astype(np.float32), (0, 0), 1.0)
    ys, xs = np.nonzero(inside)
    v = flat[ys, xs].astype(np.float64)
    xs, ys = xs + float(x0), ys + float(y0)
    q, _ = view._disk_coords(xs, ys)
    n = max(12, int(o.radius / 1.5))

    def spread(delta: float, part: np.ndarray) -> float:
        vv = view.with_outline(replace(o, pole_deg=o.pole_deg + delta))
        _, lat = vv.lonlat(xs[part], ys[part], clamp=True)
        idx = np.clip(((np.sin(np.radians(lat)) + 1.0) * 0.5 * n).astype(int), 0, n - 1)
        c = np.maximum(np.bincount(idx, minlength=n), 1)
        mean = np.bincount(idx, v[part], n) / c
        return float(((v[part] - mean[idx]) ** 2).mean())

    def lowest(part: np.ndarray) -> float:
        deltas = np.arange(-reach, reach + 1e-9, step)
        e = np.array([spread(float(d), part) for d in deltas])
        i = int(np.argmin(e))
        if i == 0 or i == len(e) - 1:
            return float(deltas[i])
        den = e[i - 1] - 2 * e[i] + e[i + 1]
        return float(deltas[i] + (0.5 * step * (e[i - 1] - e[i + 1]) / den if den > 0 else 0.0))

    every = np.ones(v.size, bool)
    best = lowest(every)
    east, west = lowest(q < 0), lowest(q >= 0)
    sigma = max(0.05, abs(east - west) / 2.0)
    return (o.pole_deg + best) % 360.0, sigma


# --------------------------------------------------------------------------------------------- north from motion
@dataclass
class FoundOrientation:
    pole_deg_turn: float  # 0 or 180: what was added to the pole direction found on one picture
    mirrored: bool
    sure: bool  # which way the planet turns on the picture is sure (that is what derotation needs)
    north_sure: bool  # which end of the axis is north is sure too
    scores: dict  # how alike the two pictures are after turning, for each of the four possibilities
    shift_px: tuple[float, float]  # what is left between the two after turning, px along the rotation and along the axis
    sentence: str

    def to_json(self) -> dict:
        return asdict(self)


def _flat_detail(stack: Stack, view: PlanetView, f: int, to: PlanetView, shape, rotation) -> tuple[np.ndarray, np.ndarray]:
    """f: the picture is made so many times smaller first."""
    from .derotate import turn
    from .limb import fit_limb_model
    lum = luminance(stack.image).astype(np.float32)
    if f > 1:  # (whole blocks of f px only, else a place on it is not f times that)
        h, w = lum.shape[0] // f, lum.shape[1] // f
        lum = cv2.resize(lum[:h * f, :w * f], (w, h), interpolation=cv2.INTER_AREA)
        view = view.with_outline(view.outline.scaled(1 / f))
    limb = fit_limb_model(lum, view, float(np.mean(stack.black)))
    flat = (lum - float(np.mean(stack.black))) / (limb.shade(view, lum.shape) + 0.05)
    img, w = turn(flat, view, to, rotation, limb=False, shape=shape)
    return cv2.GaussianBlur(img, (0, 0), 1.2) - cv2.GaussianBlur(img, (0, 0), 6.0), w


def _knows(s: Stack, *names: str) -> bool:
    """Did find_outline find out all of this about a stack? No names: which end of the axis is north, and the mirroring."""
    return all((s.info.get("outline") or {}).get(name) for name in names or ("north_known", "mirrored_known"))


def _same_end(stacks: list[Stack]) -> dict[int, float]:
    """The pole direction of every stack, by id: at the end of the axis where its neighbour in time has its own (over a night the
    field may turn far, between two stacks it does not). One picture alone often does not tell the two ends apart, so each
    search may have ended at another one. A stack that did tell keeps its end, and the others follow it."""
    order = sorted((s for s in stacks if s.outline is not None and s.time is not None), key=lambda s: s.time)
    first = next((i for i, s in enumerate(order) if _knows(s)),
                 next((i for i, s in enumerate(order) if _knows(s, "turn_known")), 0))
    poles: dict[int, float] = {}
    for way in (order[first:], order[first::-1]):
        last = None
        for s in way:
            pole = s.outline.pole_deg
            if last is not None and not _knows(s) and abs(_angle_diff(pole, last)) > 90:
                pole = (pole + 180.0) % 360.0
            poles[id(s)] = last = pole
    return poles


def way_known(stacks: list[Stack]) -> bool:
    """Is it known of every stack which way the planet turns on it, and do they lie the same way round? If not,
    `find_orientation` finds it out. (Moons can leave two ways open that turn alike but have north at different ends.)"""
    if all(_knows(s) for s in stacks if s.info.get("outline")):
        return True
    poles = _same_end(stacks)
    laid = [s for s in stacks if id(s) in poles]
    return (all(_knows(s, "turn_known") for s in stacks if s.info.get("outline")) and len({s.outline.mirrored for s in laid}) < 2
            and all(abs(_angle_diff(poles[id(s)], s.outline.pole_deg)) < 90 for s in laid))


def _ways(stacks: list[Stack], key: str, poles: dict[int, float], mirrored: bool | None) -> list[tuple[float, bool]]:
    """What can be true of these stacks of one night: (degrees to add to `poles`, is the picture mirrored?). Four ways, or fewer:
    what the user typed in, the imager wrote, or one stack showed by itself (moons, Saturn's rings) is not asked again."""
    said = [(s, *_from_meta(s, None, None, None)[1:], s.info.get("outline") or {}) for s in stacks if id(s) in poles]
    if mirrored is None:
        mirrored = next((s.outline.mirrored if mir is None else mir for s, _, mir, found in said
                         if mir is not None or found.get("mirrored_known")), None)
    ways = [(turn, mir) for turn in (0.0, 180.0) for mir in ((False, True) if mirrored is None else (bool(mirrored),))]
    for s, north, _, found in said:
        if north is not None or found.get("north_known"):
            bv = body_view_at(key, s.time)
            return [(turn, mir) for turn, mir in ways if abs(_angle_diff(
                poles[id(s)] + turn, s.outline.pole_deg if north is None else pole_deg_for(bv, north, mir))) <= 90]
    return ways


def alike(a: Stack, b: Stack, va: PlanetView, vb: PlanetView, rotation=None) -> tuple:
    """How well the detail of two stacks agrees (1: the same) when a is turned to the time of b and each lies as its view says;
    then the detail of both, where it was compared, and how many times smaller than b that is: a large planet is compared at a
    radius of about 64 px, where the detail of a few px is the planet's, not the noise."""
    from .derotate import _along
    f = max(1, round(vb.outline.radius / 64))
    fa = max(1, round(f * va.outline.radius / vb.outline.radius))
    shape = b.image.shape[0] // f, b.image.shape[1] // f
    whole, vb = vb, vb.with_outline(vb.outline.scaled(1 / f))
    da, wa = _flat_detail(a, va, fa, vb, shape, rotation)
    db, _ = _flat_detail(b, whole, f, vb, shape, rotation)
    xs, ys = vb.grid(shape)
    _, _, rho = vb.body_points(xs, ys)
    m = (rho < 0.8) & (wa > 0.3)
    # (compared across the turning direction: belts look the same wherever they are turned to)
    x, y = _along(da, vb)[m].astype(np.float64), _along(db, vb)[m].astype(np.float64)
    if x.size < 50:
        return 0.0, da, db, m, f
    return float((x * y).mean() / math.sqrt(max((x * x).mean() * (y * y).mean(), 1e-30))), da, db, m, f


def find_orientation(stacks: list[Stack], body=None, rotation=None, apply: bool = True,
                     mirrored: bool | None = None, laid: bool = False) -> FoundOrientation:
    """Which way the planet turns on the pictures, from how the detail moves between two stacks of one night (the first and
    the last given).

    Each stack needs its time and an outline with the pole's axis found (find_outline). Four possibilities are tried: the
    pole at one end of the axis or the other, mirrored or not. The first stack is turned to the time of the last, and
    compared with it. Two of the four turn the detail the right way. They differ only in north and south being swapped,
    which changes very little on a planet that is hardly tilted: both are good for derotation, but which end is north
    is only sure when `mirrored` is given or known from a stack (the imager writes it), or the tilt makes one fit clearly
    better. What is known already stays as it is.
    apply: the outlines of all the stacks given are set to the best, and to the same end of the axis even when none is.
    laid: how they lie to each other is known already (the mount may have turned the picture over between them)."""
    from .derotate import _body_of, belong_together, source_positions
    if len(stacks) < 2:
        raise ValueError("Two stacks taken at different times are needed.")
    key = _body_of(stacks, body)
    belong_together(stacks, key)
    a, b = min(stacks, key=lambda s: s.time), max(stacks, key=lambda s: s.time)
    poles = {id(s): s.outline.pole_deg for s in stacks} if laid else _same_end(stacks)
    ways = _ways(stacks, key, poles, mirrored)
    scores: dict[str, float] = {}
    tried = []
    for turn_deg, mir in ways:
        oa = replace(a.outline, pole_deg=(poles[id(a)] + turn_deg) % 360.0, mirrored=mir)
        ob = replace(b.outline, pole_deg=(poles[id(b)] + turn_deg) % 360.0, mirrored=mir)
        va, vb = PlanetView.for_time(key, a.time, oa), PlanetView.for_time(key, b.time, ob)
        score, *seen = alike(a, b, va, vb, rotation)
        scores[f"{int(turn_deg)}{'m' if mir else ''}"] = score
        tried.append((score, turn_deg, mir, seen, va, vb))
    tried.sort(key=lambda t: -t[0])
    score, turn_deg, mir, (da, db, m, f), va, vb = tried[0]
    # the best of those that turn the other way on the picture
    other = max((t[0] for t in tried if (t[1] == turn_deg) != (t[2] == mir)), default=-1.0)
    twin = max((t[0] for t in tried[1:] if (t[1] == turn_deg) == (t[2] == mir)), default=None)
    sx, sy, *_ = source_positions(va, vb, vb.outline.cx, vb.outline.cy, rotation)
    moved = math.hypot(float(sx) - va.outline.cx, float(sy) - va.outline.cy)
    sure = len(ways) == 1 or bool(score - other > 0.1 and score > 0.3 and moved > 1.5)
    north_sure = bool(sure and (twin is None or score - twin > 0.05))
    # what is left: the shift between the two, in the disk's own directions
    from .derotate import shift_between
    dx, dy = (f * d for d in shift_between(da, db, m))
    ax = vb._axes
    left = (float(dx * ax[0, 0] + dy * ax[1, 0]), float(dx * ax[0, 1] + dy * ax[1, 1]))
    minutes = abs(b.time - a.time) / 60
    guide = next((s for s in stacks if _knows(s, "turn_known")), None)
    if len(ways) == 1 or not sure and guide is not None:
        if len(ways) > 1:
            turn_deg, mir, sure = 0.0, guide.outline.mirrored, True
        text = "Which way the planet turns on the picture was known from one of the stacks: it holds for all of them."
    elif sure:
        text = f"From how the detail moved in {minutes:.0f} minutes (about {moved:.0f} px), the way the planet turns on the picture is known."
        if north_sure:
            text += f" The picture is {'mirrored' if mir else 'not mirrored'}."
        else:
            taken = "mirrored" if mir else "not mirrored"
            text += (f" Whether the picture is mirrored is not: it was taken as {taken}. If it is the "
                     f"other, north and south are swapped; the turning is right either way.")
    else:
        text = ("Which way the planet turns on the picture could not be told from how the detail moved: the stacks are too close in "
                "time, or show too little detail.")
    if apply:
        for s in stacks:
            if id(s) in poles and not _knows(s):
                s.outline = (replace(s.outline, pole_deg=(poles[id(s)] + turn_deg) % 360.0, mirrored=mir) if sure else
                             replace(s.outline, pole_deg=poles[id(s)]))
    return FoundOrientation(turn_deg, mir, sure, north_sure, scores, left, text)

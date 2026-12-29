"""Turning pictures of a planet to one moment, and adding them up (tasks E3, E5, E11; what WinJUPOS does).

`turn` is the basic step: a picture taken at one time is redrawn as the planet looked at another. For every pixel of the
new picture the place on the globe is worked out, then where the clouds of that place were on the old picture. The picture
is resampled once, whatever its centre, size or direction were.

The limb needs care. The light on the globe (darker toward the limb, dark beyond the terminator) belongs to the moment and
does not turn with the clouds. So it is divided out before turning (limb.flatten), the flat surface is turned, and the light
of the target moment is put back. What cannot be divided (the outermost limb, the sky with its glow and the moons) is kept as
it is. Each stack counts at a place by how well it saw that place: fully near the middle of its disk, not at all at its limb.

`derotate` does this for several stacks and adds them up, weighted by their quality; both halves of every stack go through the
same steps apart from each other, so the result has honest halves too. `helped` then says, from the halves, whether the result
is better than the best single stack.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from ..jobs import Job
from ..model import Meta, Stack
from .limb import FLOOR, LimbModel, fit_limb_model, flatten, luminance
from .planet import PlanetView
from .winds import Rotation

INTERPOLATION = cv2.INTER_CUBIC
DETAIL_BAND = (1.0, 3.0)  # Gaussian sigmas (px): detail between them is what "sharp" is measured on
INSIDE = 0.8  # of the disk's radius: where quality is measured (the limb is left out)


# --------------------------------------------------------------------------------------------- the maps of one turn
@dataclass
class TurnMaps:
    """For every pixel of the new picture: where to read the old one."""

    x: np.ndarray  # float32 (h, w): the turned surface
    y: np.ndarray
    sky_x: np.ndarray  # the same place of the sky (not turned)
    sky_y: np.ndarray
    mu_from: np.ndarray  # cosine of the viewing angle the old picture had there (<= 0: it could not see the place)
    mu_to: np.ndarray
    rho: np.ndarray  # distance from the centre of the new disk, 1 = limb
    shift_px: float  # the largest move of a place on the disk, px
    _flat: tuple | None = None

    def surface(self, image: np.ndarray, interpolation: int = INTERPOLATION) -> np.ndarray:
        return cv2.remap(image, self.x, self.y, interpolation, borderMode=cv2.BORDER_REPLICATE)

    def flat(self, image: np.ndarray, interpolation: int = INTERPOLATION) -> np.ndarray:
        """A flattened picture turned: the surface on the disk, and beyond the limb what the old picture had there (at the
        limb itself a place does not move across the picture, so the two meet)."""
        if self._flat is None:
            t = np.clip((self.rho - 0.995) / 0.005, 0.0, 1.0)
            self._flat = (self.x * (1.0 - t) + self.sky_x * t, self.y * (1.0 - t) + self.sky_y * t)
        return cv2.remap(image, self._flat[0], self._flat[1], interpolation, borderMode=cv2.BORDER_REPLICATE)

    def sky(self, image: np.ndarray, interpolation: int = INTERPOLATION, fill: float = 0.0) -> np.ndarray:
        return cv2.remap(image, self.sky_x, self.sky_y, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def source_positions(view_from: PlanetView, view_to: PlanetView, xs, ys, rotation: Rotation | None = None,
                     clamp: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(sx, sy, mu_from, mu_to, rho): for the points (xs, ys) of the picture of `view_to`, where the same clouds are on
    the picture of `view_from`, how the two saw them, and how far from the centre the points are (1 = limb)."""
    rotation = Rotation.of(view_to.body, rotation)
    pts, _, rho = view_to.body_points(xs, ys, clamp=clamp)
    mu_to, _ = view_to.cosines_of_points(pts)
    dt_days = (view_from.time - view_to.time) / 86400.0
    if rotation.uniform:
        ang = np.float64(rotation.base * dt_days)
    else:
        _, lat = view_to.lonlat_of_points(pts)
        ang = rotation.drift(lat) * dt_days
    ang = np.radians(ang if view_to._east else -ang)  # the body frame counts eastward
    c, s = np.cos(ang), np.sin(ang)
    moved = np.stack([c * pts[..., 0] - s * pts[..., 1], s * pts[..., 0] + c * pts[..., 1], pts[..., 2]], axis=-1)
    sx, sy, mu_from = view_from.pixels_of_points(moved)
    return sx, sy, mu_from, mu_to, rho


def sky_positions(view_from: PlanetView, view_to: PlanetView, xs, ys) -> tuple[np.ndarray, np.ndarray]:
    """Where the same place of the sky (measured from the disk's centre) is on the picture of `view_from`."""
    e, n = view_to.pixel_to_sky(xs, ys)
    k = view_to.bv.radius_arcsec / view_from.bv.radius_arcsec
    return view_from.sky_to_pixel(e * k, n * k)


def turn_maps(view_from: PlanetView, view_to: PlanetView, shape: tuple[int, int], rotation: Rotation | None = None) -> TurnMaps:
    xs, ys = view_to.grid(shape)
    sx, sy, mu_from, mu_to, rho = source_positions(view_from, view_to, xs, ys, rotation)
    kx, ky = sky_positions(view_from, view_to, xs, ys)
    on = rho < 1.0
    move = float(np.hypot(sx - kx, sy - ky)[on].max()) if on.any() else 0.0
    f = np.float32
    return TurnMaps(sx.astype(f), sy.astype(f), kx.astype(f), ky.astype(f), mu_from.astype(f), mu_to.astype(f), rho.astype(f),
                    move)


def seen_weight(mu_from: np.ndarray, radius: float, blur: float) -> np.ndarray:
    """How much a picture counts at a place it saw under the angle whose cosine is mu_from: 0 within a few blurs of its
    limb (and on the far side), rising to mu_from itself further in."""
    edge = math.sqrt(min(0.5, 2.0 * (2.0 * blur + 1.0) / max(radius, 4.0)))  # mu at 2 blurs + 1 px inside the limb
    t = np.clip((mu_from - 0.6 * edge) / (0.9 * edge), 0.0, 1.0)
    return (t * t * (3 - 2 * t) * np.clip(mu_from, 0.0, 1.0)).astype(np.float32)


def _channels(image: np.ndarray) -> list[np.ndarray]:
    return [image] if image.ndim == 2 else [image[..., c] for c in range(image.shape[2])]


def _join(chs: list[np.ndarray]) -> np.ndarray:
    return chs[0] if len(chs) == 1 else np.dstack(chs)


def _black(black, n: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(black, np.float32), (n,))


def turn(stack_or_image, view_from: PlanetView, view_to: PlanetView, rotation=None, limb: LimbModel | bool | None = True,
         shape: tuple[int, int] | None = None, black: float | list = 0.0, interpolation: int = INTERPOLATION,
         maps: TurnMaps | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(image, weight): the picture taken as `view_from` says, redrawn as `view_to` says (another time; the outline may
    differ too). weight (h, w), 0..1: how well the old picture saw each place of the new one (0: not at all; such places
    are filled from the nearest it did see, so use the weight when mixing).

    limb: True fits the light on the globe to the picture, takes it out before turning and puts it back after; a
    LimbModel is used as given; False or None turns the picture as it is (the limb then turns too: only good for small
    angles). rotation: see winds.Rotation.of. black: the sky's level of the picture (of each colour)."""
    image = stack_or_image.image if isinstance(stack_or_image, Stack) else np.asarray(stack_or_image)
    if isinstance(stack_or_image, Stack):
        black = stack_or_image.black
    image = image.astype(np.float32, copy=False)
    shape = tuple(shape or image.shape[:2])
    m = maps or turn_maps(view_from, view_to, shape, rotation)
    chs = _channels(image)
    blk = _black(black, len(chs))
    if limb is True:
        limb = fit_limb_model(image, view_from, black)
    out = []
    if limb:
        shade_from, shade_to = limb.shades(view_from, image.shape[:2], len(chs)), limb.shades(view_to, shape, len(chs))
    for c, ch in enumerate(chs):
        if limb:
            flat, rest = flatten(ch, shade_from[c], float(blk[c]))
            out.append(m.flat(flat, interpolation) * shade_to[c] + m.sky(rest, interpolation) + blk[c])
        else:
            turned = m.surface(ch, interpolation)
            out.append(np.where(m.rho <= 1.0, turned, m.sky(ch, interpolation, float(blk[c]))))
    blur = limb.blur if limb else 1.0
    weight = seen_weight(m.mu_from, view_from.outline.radius, blur)
    return _join(out), weight


def blend(image_a: np.ndarray, weight_a: np.ndarray, image_b: np.ndarray, weight_b: np.ndarray, part: float) -> np.ndarray:
    """Two pictures turned to the same moment (by `turn`), mixed: `part` 0 gives the first, 1 the second, between them by
    time and by how well each saw every place. For in-between pictures of an animation."""
    wa = (1.0 - part) * (weight_a + 1e-4)
    wb = part * (weight_b + 1e-4)
    s = wa + wb
    wa, wb = wa / s, wb / s
    if image_a.ndim == 3:
        wa, wb = wa[..., None], wb[..., None]
    return (image_a * wa + image_b * wb).astype(np.float32)


# --------------------------------------------------------------------------------------------- how good a stack is
@dataclass(frozen=True)
class Detail:
    """Measured on the two halves of a stack, inside the disk."""

    shared: float  # power of the fine detail both halves show (what is real), across the direction the planet turns in
    noise: float  # power of the noise in the whole stack at the same scale
    level: float  # brightness of the disk above the sky
    period_px: float  # the finest detail (as a period, px) that both halves agree on; inf: none

    @property
    def snr(self) -> float:
        return self.shared / max(self.noise, 1e-30)

    @property
    def quality(self) -> float:
        """The weight in a sum: sharper and less noisy counts more."""
        return math.sqrt(max(self.shared, 0.0)) / max(self.noise, 1e-30)


def _band_pass(x: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), DETAIL_BAND[0]) - cv2.GaussianBlur(x, (0, 0), DETAIL_BAND[1])


def _along(x: np.ndarray, view: PlanetView | None) -> np.ndarray:
    """How the picture changes along the direction in which the planet turns. Belts run along that direction and look the
    same however badly the stacks fit onto each other; spots, festoons and the belts' ragged edges do not."""
    if view is None:
        return x
    q = view._axes[:, 0]
    return cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3) * np.float32(q[0]) + cv2.Sobel(x, cv2.CV_32F, 0, 1,
                                                                                  ksize=3) * np.float32(q[1])


def shift_between(a: np.ndarray, b: np.ndarray, mask: np.ndarray, rounds: int = 4) -> tuple[float, float]:
    """(dx, dy): how far the detail of picture b lies from that of picture a, in px (b(x + d) looks like a(x)), from the
    pixels in `mask`. Least squares on the pictures' slopes (Lucas & Kanade 1981), a few rounds; good for shifts up to a
    few pixels."""
    a = a.astype(np.float32)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.column_stack([gx[mask], gy[mask]]).astype(np.float64)
    gtg = g.T @ g + 1e-12 * np.eye(2)
    d = np.zeros(2)
    h, w = a.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for _ in range(rounds):
        moved = cv2.remap(b.astype(np.float32), xs + np.float32(d[0]), ys + np.float32(d[1]), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        d = d - np.linalg.solve(gtg, g.T @ (moved - a)[mask].astype(np.float64))
    return float(d[0]), float(d[1])


def _disk_mask(shape: tuple[int, int], view: PlanetView | None, inside: float = INSIDE) -> np.ndarray:
    """The planet's clouds or ground: inside the disk, without moons in front of it and their shadows, which move on their
    own."""
    if view is None:
        return np.ones(shape, bool)
    xs, ys = view.grid(shape)
    _, _, rho = view.body_points(xs, ys)
    from .moons import moon_mask
    return (rho < inside) & (moon_mask(view, shape, 0.015 * view.outline.radius) < 0.05)


def agreement_curve(half_a: np.ndarray, half_b: np.ndarray, view: PlanetView | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(period_px, agreement): how alike the two halves are at each size of detail, 1 = the same, 0 = unrelated (Fourier ring
    correlation: Saxton & Baumeister 1982; van Heel & Schatz 2005). Measured inside the disk, with a soft window."""
    a, b = luminance(half_a).astype(np.float64), luminance(half_b).astype(np.float64)
    if view is not None:
        o = view.outline
        r = int(o.radius * view.ratio * INSIDE / math.sqrt(2.0))  # a square inside the disk
        cx, cy = int(round(o.cx)), int(round(o.cy))
        r = max(8, min(r, cx, cy, a.shape[1] - 1 - cx, a.shape[0] - 1 - cy))
        a, b = a[cy - r:cy + r, cx - r:cx + r], b[cy - r:cy + r, cx - r:cx + r]
    n = min(a.shape)
    a, b = a[:n, :n], b[:n, :n]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    ring = np.minimum((np.hypot(fx, fy) * n + 0.5).astype(int), n // 2)
    cross = np.bincount(ring.ravel(), (fa * fb.conj()).real.ravel(), n // 2 + 1)
    pa = np.bincount(ring.ravel(), (abs(fa) ** 2).ravel(), n // 2 + 1)
    pb = np.bincount(ring.ravel(), (abs(fb) ** 2).ravel(), n // 2 + 1)
    k = np.arange(2, n // 2)
    return n / k, cross[k] / np.sqrt(np.maximum(pa[k] * pb[k], 1e-300))


def finest_period(period: np.ndarray, agreement: np.ndarray, limit: float = 0.143) -> float:
    """The smallest period down to which the halves agree better than `limit` all the way."""
    sm = np.convolve(agreement, np.ones(3) / 3, mode="same")
    below = np.flatnonzero(sm < limit)
    if below.size == 0:
        return float(period[-1])
    return float(period[below[0] - 1]) if below[0] > 0 else math.inf


def measure_detail(half_a: np.ndarray, half_b: np.ndarray, view: PlanetView | None = None, black: float | list = 0.0) -> Detail:
    """What the two halves say about a stack, inside its disk."""
    blk = float(np.mean(black))
    a, b = luminance(half_a).astype(np.float32) - blk, luminance(half_b).astype(np.float32) - blk
    mask = _disk_mask(a.shape, view)
    level = float(np.median(((a + b) / 2)[mask]))
    if np.array_equal(a, b):  # a stack from another program: how much noise it has can only be guessed
        from ..finish.detail import made_up_halves
        a, b = made_up_halves(a, mask)
    ha, hb = (_along(_band_pass(x), view)[mask].astype(np.float64) for x in (a, b))
    shared = float((ha * hb).mean())
    noise = float(((ha - hb) ** 2).mean()) / 4.0  # of the mean of the two halves
    per, agr = agreement_curve(a, b, view)
    return Detail(shared, noise, level, finest_period(per, agr))


def detail_on(stack: Stack, view: PlanetView, onto: PlanetView, shape: tuple[int, int]) -> Detail:
    """`measure_detail` of a stack, at the scale of another picture (`onto`: its view, `shape`: its size). Detail is
    measured in pixels, so stacks taken at different scales are compared after being redrawn at one scale (not turned)."""
    if abs(view.outline.radius / onto.outline.radius - 1.0) < 0.02:
        return measure_detail(stack.half_a, stack.half_b, view, stack.black)
    to = onto.at(stack.time)
    m = turn_maps(view, to, shape)
    a, b = (turn(x, view, to, limb=False, shape=shape, black=stack.black, maps=m)[0] for x in (stack.half_a, stack.half_b))
    return measure_detail(a, b, to, stack.black)


# --------------------------------------------------------------------------------------------- several stacks to one
def _body_of(stacks: list[Stack], body) -> str:
    key = body or next((s.meta.get_value("object") for s in stacks if s.meta.get_value("object")), None)
    if key is None:
        raise ValueError("Which planet this is, is not known. Choose the object.")
    return key if isinstance(key, str) else key.key


LONGEST_APART_H = 12.0  # hours: stacks further apart are of different nights


def belong_together(stacks: list[Stack], body, time: float | None = None) -> None:
    """Raises ValueError, in words for the user, when the stacks cannot be turned onto each other: they are of different
    objects, or further apart in time than half a turn of the planet (then they show different sides) or than a night."""
    from .planet import as_body
    named = sorted({str(s.meta.get_value("object")).lower() for s in stacks if s.meta.get_value("object")})
    if len(named) > 1:
        raise ValueError(f"These stacks are of different objects ({', '.join(named)}): they cannot be turned onto each other. "
                         "Choose stacks of one planet.")
    times = [s.time for s in stacks if s.time is not None] + ([] if time is None else [time])
    if len(times) < 2:
        return
    b = as_body(body)
    half_turn = 12.0 * 360.0 / max(abs(b.w_rate()), 1e-9)  # hours
    limit, span = min(half_turn, LONGEST_APART_H), (max(times) - min(times)) / 3600.0
    if span > limit:
        far = f"{span:.1f} hours" if span < 48 else f"{span / 24:.0f} days" if span < 2 * 8766 else f"{span / 8766:.1f} years"
        why = "they are of different nights"
        if half_turn <= LONGEST_APART_H:
            why = f"{b.name} turns half round in {half_turn:.1f} hours, so they show different sides"
        raise ValueError(f"These stacks do not belong together: they are {far} apart, and {why}. Choose stacks taken within "
                         f"{limit:.0f} hours of each other.")


def view_of(stack: Stack, body=None, time: float | None = None) -> PlanetView:
    """The view of a stack that has its outline (see fit.find_outline)."""
    if stack.outline is None or stack.time is None:
        raise ValueError("The stack has no outline or no time: the planet cannot be turned.")
    v = PlanetView.for_time(_body_of([stack], body), stack.time, stack.outline)
    return v if time is None else v.at(time)


def _one_size(views: list[PlanetView]) -> list[PlanetView]:
    """Saturn is equally large on all stacks of a night, but with its rings nearly closed each fit finds another size (some tenths
    of a per cent), and the rings of the sum would not lie on each other. A stack at another scale keeps its own."""
    mid = float(np.median([v.outline.radius for v in views]))
    return [v.with_outline(replace(v.outline, radius=mid)) if abs(v.outline.radius / mid - 1.0) < 0.02 else v for v in views]


# px (or 1 % of the radius): a turned disk lying further off is not a centre a little wrong, and is left as it is
LARGEST_SHIFT = 1.5
LARGEST_LIFT = 2.0  # the most by which detail of one size is strengthened when stacks are added (equalise)
HOLD_BACK = 0.33  # detail over noise (power) of the sum at which half the lift is given: where the halves just agree
SMOOTH_PERIOD = 128.0  # px: detail coarser than this is added plainly


def _flat_turned(stack: Stack, name: str, view: PlanetView, limb: LimbModel, maps: TurnMaps,
                 interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """The brightness of a stack's picture without its limb darkening, turned."""
    shade = limb.shades(view, stack.image.shape[:2], 1)[0]
    flat, _ = flatten(luminance(getattr(stack, name)).astype(np.float32), shade, float(np.mean(stack.black)))
    return maps.flat(flat, interpolation)


def _measured_on(maps: TurnMaps, view: PlanetView, blur: float) -> np.ndarray:
    return (maps.rho < INSIDE) & (seen_weight(maps.mu_from, view.outline.radius, blur) > 0.5)


def _moons_on(stack: Stack, view: PlanetView, blur: float, maps: TurnMaps) -> np.ndarray | None:
    """Where, on the turned picture, a moon or a shadow of the stack is (they do not move as the clouds do): True there."""
    from .moons import ORBIT_ERROR, moon_mask
    cover = moon_mask(view, stack.image.shape[:2], blur + 0.5 * ORBIT_ERROR * view.outline.radius)
    return maps.surface(cover, cv2.INTER_LINEAR) > 0.05 if cover.any() else None


def _registered(stacks: list[Stack], views: list[PlanetView], limbs: list[LimbModel], to: PlanetView, shape: tuple[int, int],
                rot: Rotation, ref: int, q: np.ndarray, moons: bool = True) -> tuple[list[PlanetView],
                                                                                     list[tuple[float, float]]]:
    """The stacks' views with their centres moved so that the turned disks lie on each other by their detail.

    Each outline was fitted to its own stack; the centres are a few tenths of a pixel off from one another, which blurs the
    sum. The shift of every turned disk against the turned reference stack is measured (derotate.shift_between); the mean
    shift is taken as the truth, so no single stack decides where the planet is."""
    turned, masks, jac = [], [], []
    for s, v, lm in zip(stacks, views, limbs):
        m = turn_maps(v, to, shape, rot)
        turned.append(_flat_turned(s, "image", v, lm, m))
        masks.append(_measured_on(m, v, lm.blur))
        cover = _moons_on(s, v, lm.blur, m) if moons else None
        if cover is not None:
            masks[-1] &= ~cover
        cy, cx = int(round(to.outline.cy)), int(round(to.outline.cx))
        cy, cx = min(max(cy, 1), shape[0] - 2), min(max(cx, 1), shape[1] - 2)
        jac.append(np.array([[m.sky_x[cy, cx + 1] - m.sky_x[cy, cx - 1], m.sky_x[cy + 1, cx] - m.sky_x[cy - 1, cx]],
                             [m.sky_y[cy, cx + 1] - m.sky_y[cy, cx - 1], m.sky_y[cy + 1, cx] - m.sky_y[cy - 1, cx]]]) / 2.0)
    d = np.zeros((len(stacks), 2))
    for i in range(len(stacks)):
        both = masks[i] & masks[ref]
        if i == ref or both.sum() < 500:
            continue
        dx, dy = shift_between(turned[ref], turned[i], both)
        if math.hypot(dx, dy) <= max(LARGEST_SHIFT, 0.01 * to.outline.radius):
            d[i] = dx, dy
    d -= (q[:, None] * d).sum(0) / q.sum()
    out = []
    for v, di, j in zip(views, d, jac):
        move = j @ di  # on the stack's own picture
        o = v.outline
        out.append(v.with_outline(replace(o, cx=o.cx + float(move[0]), cy=o.cy + float(move[1]))))
    return out, [(float(x), float(y)) for x, y in d]


def _running_mean(x: np.ndarray, part: float = 0.12) -> np.ndarray:
    """Mean over the neighbours within `part` of each index (at least one on each side)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    k = np.arange(len(x))
    half = np.maximum(1, (k * part).astype(int))
    lo, hi = np.maximum(k - half, 0), np.minimum(k + half + 1, len(x))
    return (c[hi] - c[lo]) / (hi - lo)


def _lift(sum_a: np.ndarray, sum_b: np.ndarray, best_a: np.ndarray, best_b: np.ndarray, to: PlanetView) -> tuple | None:
    """(cycles per px, lift along, lift across, direction): by how much detail of each size must be strengthened in the
    weighted mean of the stacks for it to be as strong as in the sharpest single stack. None: it cannot be measured.

    The stacks of a night are not equally sharp, and they do not lie on each other to the last tenth of a pixel: their
    weighted mean is softer than the sharpest of them. What both halves of a picture show at one size of detail is real and
    has the amplitude a there (from the cross spectrum of the halves, in rings of equal size of detail: as the Fourier ring
    correlation of `agreement_curve`); half their difference is the noise. The lift is a of the sharpest stack over a of
    the mean, both from flattened, turned halves (sum_a, sum_b: of the mean; best_a, best_b: of the sharpest stack).
    Stacks differ by direction too (wind, a drifting mount), so it is measured twice: for detail that changes along the
    direction in which the planet turns, and for detail that changes across it. It is measured, not chosen, never below 1,
    limited to LARGEST_LIFT, and held back where the mean is still more noise than detail (as a Wiener filter does), so
    noise alone is never lifted. It is the same for both halves of the result, which therefore stay honest."""
    o = to.outline
    r = int(o.radius * to.ratio * INSIDE / math.sqrt(2.0))  # a square inside the disk
    cx, cy = int(round(o.cx)), int(round(o.cy))
    r = min(r, cx, cy, sum_a.shape[1] - cx, sum_a.shape[0] - cy)
    if r < 24:
        return None
    n = 2 * r
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    ring = np.minimum((np.hypot(fx, fy) * n + 0.5).astype(int), n // 2).ravel()
    qx, qy = float(to._axes[0, 0]), float(to._axes[1, 0])
    along = ((fx * qx + fy * qy) ** 2 > 0.5 * (fx ** 2 + fy ** 2)).ravel()
    width = np.maximum(1, (np.arange(n // 2 + 1) * 0.12).astype(int)) * 2 + 1
    freq = np.arange(n // 2 + 1) / n

    def spectra(a: np.ndarray, b: np.ndarray) -> tuple:
        fa, fb = (np.fft.rfft2((x - x.mean()) * win) for x in (a[cy - r:cy + r, cx - r:cx + r].astype(np.float64),
                                                              b[cy - r:cy + r, cx - r:cx + r].astype(np.float64)))
        return (fa * fb.conj()).real.ravel(), (abs(fa - fb) ** 2).ravel() / 4.0

    (sum_both, sum_apart), (best_both, best_apart) = spectra(sum_a, sum_b), spectra(best_a, best_b)
    lifts = []
    for k in (along, ~along):
        n_k = np.bincount(ring[k], minlength=n // 2 + 1)
        count = _running_mean(n_k.astype(np.float64)) * width
        n_k = np.maximum(n_k, 1)
        mean, noise, top, top_noise = (_running_mean(np.bincount(ring[k], x[k], n // 2 + 1) / n_k)
                                       for x in (sum_both, sum_apart, best_both, best_apart))
        # real, not a chance of the noise, in the sharpest stack and in the mean
        sure = (top > 3.0 * top_noise / np.sqrt(np.maximum(count, 1.0))) & (mean > 3.0 * noise / np.sqrt(np.maximum(count,
                                                                                                                    1.0)))
        lift = np.where(sure, np.sqrt(np.maximum(top, 0.0) / np.maximum(mean, 1e-300)), 1.0)
        lift = np.clip(lift, 1.0, LARGEST_LIFT)
        snr = np.maximum(mean, 0.0) / np.maximum(noise, 1e-300)  # of the mean, at this size of detail (power)
        lift = 1.0 + (lift - 1.0) * snr / (HOLD_BACK + snr)
        # coarse detail and the brightness: as they are
        lift = 1.0 + (lift - 1.0) * np.clip(freq * SMOOTH_PERIOD - 1.0, 0.0, 1.0)
        lifts.append(_running_mean(lift, 0.06))
    if max(float(lifts[0].max()), float(lifts[1].max())) <= 1.0:
        return None
    return freq, lifts[0], lifts[1], (qx, qy)


def _lifted(flat: np.ndarray, lift: tuple, rho: np.ndarray, radius: float) -> np.ndarray:
    """What `_lift` asks for, added to the flattened sum: on the disk only, fading out toward the limb. (Beyond the limb
    the picture is first continued smoothly, so that the limb's edge does not ring into the disk.)"""
    on = (rho < 0.97).astype(np.float32)
    sigma = max(2.0, radius / 25.0)
    smooth = cv2.GaussianBlur(flat.astype(np.float32) * on, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(on, (0, 0), sigma),
                                                                                        1e-3)
    filled = np.where(on > 0, flat, smooth).astype(np.float64)
    h, w = flat.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    f = np.hypot(fx, fy)
    part = (fx * lift[3][0] + fy * lift[3][1]) ** 2 / np.maximum(f ** 2, 1e-30)  # 1: changing along the turning direction
    gain = np.interp(f, lift[0], lift[1], left=1.0, right=1.0) * part + np.interp(f, lift[0], lift[2], left=1.0,
                                                                                  right=1.0) * (1.0 - part)
    more = np.fft.irfft2(np.fft.rfft2(filled) * (gain - 1.0), s=(h, w))
    return flat + more * np.clip((0.97 - rho) / 0.04, 0.0, 1.0)


def _lands(maps: TurnMaps, x: float, y: float) -> tuple[float, float] | None:
    """Where the place (x, y) of the old picture lies on the turned one (None: not on its disk)."""
    d = (maps.x - np.float32(x)) ** 2 + (maps.y - np.float32(y)) ** 2
    d[maps.rho >= 1.0] = np.inf
    iy, ix = np.unravel_index(int(np.argmin(d)), d.shape)
    if not np.isfinite(d[iy, ix]) or d[iy, ix] > 4.0 or not (0 < ix < d.shape[1] - 1 and 0 < iy < d.shape[0] - 1):
        return None
    jac = np.array([[maps.x[iy, ix + 1] - maps.x[iy, ix - 1], maps.x[iy + 1, ix] - maps.x[iy - 1, ix]],
                    [maps.y[iy, ix + 1] - maps.y[iy, ix - 1], maps.y[iy + 1, ix] - maps.y[iy - 1, ix]]], np.float64) / 2.0
    if abs(np.linalg.det(jac)) < 1e-6:
        return float(ix), float(iy)
    step = np.clip(np.linalg.solve(jac, [x - float(maps.x[iy, ix]), y - float(maps.y[iy, ix])]), -1.0, 1.0)
    return float(ix + step[0]), float(iy + step[1])


def _box(at: tuple[float, float], reach: float, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the square of the picture round `at` that holds a spot with its reach; None: not all in it."""
    half = int(math.ceil(1.2 * reach)) + 3
    x0, y0 = int(round(at[0])) - half, int(round(at[1])) - half
    x1, y1 = x0 + 2 * half + 1, y0 + 2 * half + 1
    return (x0, y0, x1, y1) if x0 >= 0 and y0 >= 0 and x1 <= shape[1] and y1 <= shape[0] else None


NEAR_PX = 2.5  # a stack whose spot lay this far from its clouds' place at the result's moment counts a third for the spot


def _put_spots(plain: dict, spots: list, q: np.ndarray, shape: tuple[int, int]) -> None:
    """Moons and shadows in front of the globe put into the turned, flattened sum (`plain`, changed in place), each once,
    where it was at the result's moment.

    A shadow crosses the disk hardly faster than the clouds under it turn: during a quarter of an hour it moves on by
    less than its own width, so no stack shows the clouds it covered, and where it is at the result's moment other stacks
    show clouds that are not to be seen then. So round that place the sum is made anew, from the same turned stacks, each
    moved so that its spot lies there. The clouds beside the spot move with it by a few pixels; the stacks nearest in time,
    where that is least, count most. Flattened pictures are used, so the light on the globe does not move with the spot."""
    by_key: dict[str, list] = {}
    for spot in spots:
        by_key.setdefault(spot[1].key, []).append(spot)
    for group in by_key.values():
        target = group[0][1].target
        reach = max(p.reach for _, p, *_ in group)
        box = _box((target.x, target.y), reach, shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        yy, xx = np.mgrid[y0:y1, x0:x1]
        soft = max(1.0, 0.2 * reach)
        alpha = np.clip((reach + soft - np.hypot(xx - target.x, yy - target.y)) / (2.0 * soft), 0.0, 1.0)
        alpha = alpha * alpha * (3 - 2 * alpha)
        moves = [np.array([[1.0, 0.0, (target.x - x0) - (at[0] - u0)], [0.0, 1.0, (target.y - y0) - (at[1] - v0)]])
                 for _, _, at, (u0, v0, _, _), _ in group]
        counts = np.array([float(q[i]) * math.exp(-((target.x - at[0]) ** 2 + (target.y - at[1]) ** 2) / NEAR_PX ** 2)
                           for i, _, at, _, _ in group]) + 1e-12
        counts /= counts.sum()
        for n, flats in plain.items():
            for c, flat in enumerate(flats):
                own = sum(k * cv2.warpAffine(pieces[n][c], move, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC,
                                             borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
                          for k, move, (_, _, _, _, pieces) in zip(counts, moves, group))
                flat[y0:y1, x0:x1] = flat[y0:y1, x0:x1] * (1.0 - alpha) + own * alpha


def derotate(stacks: list[Stack], time: float | None = None, job: Job | None = None, body=None, rotation=None,
             weights: list[float] | None = None, interpolation: int = INTERPOLATION, moons: bool = True,
             onto: Stack | None = None, register: bool = True, equalise: bool = True) -> Stack:
    """Several stacks of one planet turned to one moment and added up.

    time: the moment the result shows (UTC seconds); None: the middle of the stacks' times. Every stack needs its time and
    its outline with the right pole direction and mirroring (fit.find_outline, fit.find_orientation). The result is drawn on
    the picture of the stack nearest to `time`. rotation: see winds.Rotation.of (None: the measured winds).
    weights: one for each stack, instead of the quality measured on its halves. moons: Jupiter's moons and their shadows are
    moved on their own paths (moons.py) rather than smeared with the clouds. onto: draw the result on this stack's picture
    (its size and outline) instead of on that of the stack nearest in time.

    register: the turned disks are laid on each other by their detail before they are added (the outlines of the stacks
    are fitted one by one, and their centres differ by a few tenths of a pixel). equalise: the stacks of a night are not
    equally sharp; a weighted mean is softer than the sharpest of them. With this on, each size of detail is brought back
    to the contrast it has in the stack that shows it best (`_lift`: measured on the halves, never more than the sum's
    own noise allows). The result is as sharp as the best stack, with less noise.

    `result.info["derotation"]` has the numbers: each stack's weight, blur and largest move, and what `helped` found."""
    job = job or Job()
    if not stacks:
        raise ValueError("No stacks to turn.")
    key = _body_of(stacks, body)
    rot = Rotation.of(key, rotation)
    times = [s.time for s in stacks]
    if any(t is None for t in times):
        raise ValueError("A stack has no time: the planet cannot be turned.")
    if time is None:
        time = 0.5 * (min(times) + max(times))
    belong_together(stacks, key, time)
    known = all(s.has_halves for s in stacks)
    if not known:  # (halves of some of them only would show too little noise in the sum)
        stacks = [replace(s, half_a=s.image, half_b=s.image) for s in stacks]
    ref = min(range(len(stacks)), key=lambda i: abs(times[i] - time))
    views = [view_of(s, key) for s in (*stacks, stacks[ref] if onto is None else onto)]
    if key == "saturn":
        views = _one_size(views)
    to = views.pop().at(time)
    shape = (stacks[ref] if onto is None else onto).image.shape[:2]
    n_ch = 1 if stacks[ref].image.ndim == 2 else stacks[ref].image.shape[2]
    job.step(0.0, "Turning the planet")

    limbs = [fit_limb_model(s.image, v, s.black) for s, v in zip(stacks, views)]
    details = [detail_on(s, v, to, shape) for s, v in zip(stacks, views)]  # (all at the scale of the result)
    gains = [details[ref].level / max(d.level, 1e-12) for d in details]  # (exposure and haze differ between recordings)
    if weights is None:
        q = np.array([d.quality / g for d, g in zip(details, gains)], np.float64)
        q = np.where(np.isfinite(q) & (q > 0), q, 0.0)
        q = q / q.max() if q.max() > 0 else np.ones(len(stacks))
    else:
        q = np.asarray(weights, np.float64) / max(weights)
    qn = q / q.sum()
    k_to = tuple(float(sum(qn[i] * limbs[i].k[min(c, len(limbs[i].k) - 1)] for i in range(len(stacks)))) for c in range(n_ch))
    target = LimbModel(k_to, float(sum(qn[i] * limbs[i].blur for i in range(len(stacks)))), limbs[ref].level)
    shade_to = target.shades(to, shape, n_ch)

    names = ("image", "half_a", "half_b")
    shifts = [(0.0, 0.0)] * len(stacks)
    if register and len(stacks) > 1 and key != "saturn":
        views, shifts = _registered(stacks, views, limbs, to, shape, rot, ref, q, moons)
    job.step(0.2)
    keep_maps = len(stacks) * shape[0] * shape[1] <= 40e6  # (some 30 bytes for each pixel of each stack)
    all_maps = [turn_maps(v, to, shape, rot) for v in views] if keep_maps else []
    acc = {n: [np.zeros(shape, np.float64) for _ in range(n_ch)] for n in names}
    rest = {n: [np.zeros(shape, np.float64) for _ in range(n_ch)] for n in names}
    wsum = np.zeros(shape, np.float64)
    rest_w = np.zeros(shape, np.float64)
    stays = np.zeros(shape, np.float64)
    light = np.zeros(shape, np.float32)
    per_stack = []
    patches = []
    spots = []  # moons and shadows in front of the globe: (stack, patch, its place on the turned picture, the turned pieces)
    plan = None
    if moons:
        from .moons import moon_plan
        plan = moon_plan(stacks, views, to, [lm.blur for lm in limbs])
    floor_to = np.zeros(n_ch)
    rho_to = None
    for i, (s, v) in enumerate(zip(stacks, views)):
        job.step(0.3 + 0.6 * i / len(stacks))
        m = all_maps[i] if all_maps else turn_maps(v, to, shape, rot)
        rho_to = m.rho
        seen = seen_weight(m.mu_from, v.outline.radius, limbs[i].blur) + 1e-4
        blk = _black(s.black, n_ch)
        shades = limbs[i].shades(v, s.image.shape[:2], n_ch)
        hide = still = None
        mine = []
        if plan is not None:
            hide, found = plan[i]
            patches += [(i, p) for p in found if not p.on_globe]
            for p in found:
                at = _lands(m, p.source.x, p.source.y) if p.on_globe else None
                box = None if at is None else _box(at, p.reach, shape)
                if box is not None:
                    mine.append((i, p, at, box, {n: [] for n in names}))
            spots += mine
        if key == "saturn":
            from .saturn import static_mask
            still = static_mask(v, s.image.shape[:2], limbs[i].blur)  # the rings and their shadow do not turn
        for cover in (hide, still):
            if cover is not None:  # (a trace is left, so that a place every stack had covered still gets a value)
                seen = seen * (m.surface(1.0 - cover, cv2.INTER_LINEAR) + 1e-4)
        w = q[i] * seen
        keep = None if hide is None else 1.0 - hide
        for n in names:
            for c, ch in enumerate(_channels(getattr(s, n))):
                flat, left = flatten(ch, shades[c], float(blk[c]))
                if still is not None:
                    left = left * (1.0 - still) + (ch - blk[c]) * still
                if keep is not None:
                    left = left * keep
                turned = m.flat(flat, interpolation) * np.float32(gains[i])
                for _, _, _, (x0, y0, x1, y1), pieces in mine:
                    pieces[n].append(turned[y0:y1, x0:x1].copy())
                acc[n][c] += w * turned
                rest[n][c] += qn[i] * gains[i] * m.sky(left, interpolation)
        if still is not None:
            stays += qn[i] * m.sky(still, interpolation)
        rest_w += qn[i] * (1.0 if keep is None else m.sky(keep, cv2.INTER_LINEAR, 1.0))
        floor_to += qn[i] * FLOOR * np.array([float(shades[c].max() or 1.0) for c in range(n_ch)])
        wsum += w
        light += m.sky(s.weight.astype(np.float32), cv2.INTER_LINEAR)
        per_stack.append({"time": s.time, "weight": float(qn[i]), "blur_px": limbs[i].blur, "largest_move_px": m.shift_px,
                          "period_px": details[i].period_px, "snr": details[i].snr, "gain": gains[i],
                          "shift_px": [float(shifts[i][0]), float(shifts[i][1])]})
    blk_ref = _black(stacks[ref].black, n_ch)
    out = {}
    # what is left for the turned globe: exactly what the stacks' own masks did not keep still (a mask made for the result
    # differs by parts of a pixel, which draws rows of dots along the rings)
    turning = 1.0 - stays
    hidden = 1.0 - np.clip(rest_w, 0.0, 1.0)  # (what flatten left over is not there where a moon or shadow was cut out)
    on_globe = np.clip((0.99 - rho_to) / 0.02, 0.0, 1.0) if spots else 0.0
    rest_w = np.maximum(rest_w, 1e-3)
    lift = None
    plain = {n: [acc[n][c] / wsum for c in range(n_ch)] for n in names}
    before = None
    if equalise and len(stacks) > 1:
        sharpest = max(range(len(stacks)), key=lambda i: math.sqrt(max(details[i].shared, 0.0)) / max(details[i].level, 1e-12))
        m = all_maps[sharpest] if all_maps else turn_maps(views[sharpest], to, shape, rot)
        if float(seen_weight(m.mu_from, views[sharpest].outline.radius,
                             limbs[sharpest].blur)[m.rho < INSIDE * 0.75].min()) > 0.5:
            sum_a, sum_b = (luminance(_join([f.astype(np.float32) for f in plain[n]])) for n in ("half_a", "half_b"))
            best_a, best_b = (_flat_turned(stacks[sharpest], n, views[sharpest], limbs[sharpest], m,
                                           interpolation) * np.float32(gains[sharpest])
                              for n in ("half_a", "half_b"))
            if not known:  # (without halves every grain would look real, and the finest be lifted without end)
                from ..finish.detail import made_up_halves
                inside = _disk_mask(shape, to)
                (sum_a, sum_b), (best_a, best_b) = made_up_halves(sum_a, inside), made_up_halves(best_a, inside)
            cover = _moons_on(stacks[sharpest], views[sharpest], limbs[sharpest].blur, m) if moons else None
            if cover is not None:  # (a moon or a shadow is not detail of the clouds)
                best_a, best_b = np.where(cover, sum_a, best_a), np.where(cover, sum_b, best_b)
            lift = _lift(sum_a, sum_b, best_a, best_b, to)
            if lift is not None:  # (what the halves of the plain sum share: `helped` judges the fit of the stacks by it)
                d = measure_detail(*(_join([(plain[n][c] * shade_to[c] * turning + rest[n][c] / rest_w).astype(np.float32)
                                            for c in range(n_ch)]) for n in ("half_a", "half_b")), to)
                before = {"shared": d.shared, "level": d.level}
    if spots:
        _put_spots(plain, spots, q, shape)
    for n in names:
        flats = plain[n]
        if lift is not None:  # the contrast of the sharpest stack
            flats = [_lifted(f, lift, rho_to, to.outline.radius) for f in flats]
        # (on the globe, what a cut-out place lacks of the leftover is the surface's own: flat * floor, see limb.flatten)
        out[n] = _join([(flats[c] * shade_to[c] * turning + rest[n][c] / rest_w * (1.0 - on_globe * hidden)
                         + on_globe * hidden * flats[c] * floor_to[c] + blk_ref[c]).astype(np.float32) for c in range(n_ch)])
    r = stacks[ref]
    meta = Meta(r.meta)
    result = Stack(out["image"], out["half_a"], out["half_b"], light, time=float(time),
                   first=min(s.first or s.time for s in stacks),
                   last=max(s.last or s.time for s in stacks), frames_used=sum(s.frames_used for s in stacks),
                   frames_total=sum(s.frames_total for s in stacks), black=r.black, scale=(onto or r).scale, outline=to.outline,
                   surface=False, meta=meta, settings=r.settings, info=dict(r.info))
    result.info.pop("moons_followed", None)  # (where they were on the one stack that the result is drawn on)
    if moons and patches:
        from .moons import put_moons
        put_moons(result, stacks, views, to, patches, q)
    if spots:
        result.info["moons"] = list(dict.fromkeys(result.info.get("moons", []) + [p.key for _, p, *_ in spots]))
    job.step(0.95, "Checking whether turning helped")
    result.info["derotation"] = {"stacks": per_stack, "rotation": rot.name, "reference": ref, "limb": target.to_json(),
                                 "span_s": max(times) - min(times), "registered": bool(register and len(stacks) > 1),
                                 "equalised": lift is not None, "before_lift": before}
    if lift is not None:  # (how much stronger than in a plain mean detail of some sizes came out)
        periods = (32.0, 16.0, 8.0, 6.0, 4.0, 3.0)
        result.info["derotation"]["lift"] = {f"{p:g} px": [float(np.interp(1.0 / p, lift[0], lift[k])) for k in (1, 2)]
                                             for p in periods}
    if len(stacks) > 1:
        result.info["derotation"]["helped"] = helped(result, stacks, body=key).to_json()
    job.step(1.0)
    return result


# --------------------------------------------------------------------------------------------- did it help?
@dataclass(frozen=True)
class Helped:
    helped: bool
    noise_ratio: float  # noise of the result over that of the best single stack (amplitude; below 1 is better)
    detail_kept: float  # fine detail (amplitude) both halves share, result over best single stack (1 = nothing lost)
    fit: float  # detail_kept over what the stacks' own sharpness and weights make possible: 1 = they lie exactly on each other
    snr_gain: float  # detail over noise, result over best single stack
    period_px: float  # finest detail the halves of the result agree on
    period_px_single: float
    best_single: int  # index of the best single stack
    sentence: str  # for the user

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def helped(result: Stack, stacks: list[Stack], body=None, fit_needed: float = 0.9) -> Helped:
    """Whether adding up the turned stacks gave a better picture than the best single one (task E11).

    Measured on the two halves, inside the disk, on the detail across the turning direction. Two things are asked:

    * the stacks fit onto each other. Detail that both halves of the result show is weaker than in the sharpest stack
      for two reasons: the softer stacks in the sum (known from each stack's own halves and its weight), and stacks that
      do not lie on each other (a wrong time, scale, pole direction or mirroring). `fit` is what is left after the first
      is taken out; below `fit_needed` the turning went wrong.
    * the detail stands further out of the noise than in the best single stack (`snr_gain` above 1)."""
    key = _body_of(stacks + [result], body)
    onto = view_of(result, key)
    singles = [detail_on(s, view_of(s, key), onto, result.image.shape[:2]) for s in stacks]
    best = max(range(len(stacks)), key=lambda i: singles[i].snr)
    one = singles[best]
    res = measure_detail(result.half_a, result.half_b, onto, result.black)
    k = one.level / max(res.level, 1e-12)
    noise_ratio = math.sqrt(max(res.noise, 0.0) / max(one.noise, 1e-30)) * k
    kept = math.sqrt(max(res.shared, 0.0) / max(one.shared, 1e-30)) * k if one.shared > 0 else 0.0
    # what a perfect fit would keep: the weighted mean of the stacks' own detail
    amps = [math.sqrt(max(d.shared, 0.0)) / max(d.level, 1e-12) for d in singles]
    used = (result.info.get("derotation") or {}).get("stacks") or []
    w = [float(u.get("weight", 1.0)) for u in used] if len(used) == len(stacks) else [1.0] * len(stacks)
    possible = sum(wi * ai for wi, ai in zip(w, amps)) / max(sum(w) * amps[best], 1e-30)
    fit = kept / max(possible, 1e-9)
    before = (result.info.get("derotation") or {}).get("before_lift")
    if before:  # the sum was brought to the contrast of the sharpest stack afterwards: the fit is that of the plain sum
        own = math.sqrt(max(one.shared, 0.0)) / max(one.level, 1e-12)
        fit = math.sqrt(max(before["shared"], 0.0)) / max(before["level"], 1e-12) / max(own * possible, 1e-30)
    gain = kept / max(noise_ratio, 1e-9)
    ok = bool(gain > 1.05 and fit >= fit_needed)
    if ok and result.has_halves:
        text = (f"Turning helped: {1 / max(noise_ratio, 1e-9):.1f} times less noise than the best single stack, and its detail "
                f"stands {gain:.1f} times further out of the noise.")
        if kept < 0.9:
            text += f" The softer stacks in the sum cost {100 - kept * 100:.0f} % of the sharpest one's fine contrast; sharpening brings it back."
    elif fit < fit_needed:
        text = (f"Turning did not help: the stacks do not lie on each other ({fit * 100:.0f} % of the fine detail they should "
                f"give together is left). Check the times, the outline and where north is.")
    elif not result.has_halves:
        text = ("The stacks were turned onto each other, and they fit. How much it helped could not be measured: stacks from "
                "other programs do not tell their noise.")
    else:
        text = f"Turning did not help: the detail stands no further out of the noise than in the best single stack ({gain:.2f} times)."
    return Helped(ok, noise_ratio, kept, fit, gain, res.period_px, one.period_px, best, text)


def derotate_if_it_helps(stacks: list[Stack], time: float | None = None, job: Job | None = None,
                         **settings) -> tuple[Stack, Helped | None]:
    """`derotate`, or the best single stack when turning did not make things better: (stack, what was measured)."""
    if len(stacks) < 2:
        return stacks[0], None
    result = derotate(stacks, time, job, **settings)
    h = helped(result, stacks, body=settings.get("body"))
    if h.helped:
        return result, h
    best = replace(stacks[h.best_single], info={**stacks[h.best_single].info, "derotation": {"helped": h.to_json()}})
    return best, h

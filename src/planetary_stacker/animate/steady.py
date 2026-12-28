"""No wobble and no flicker (task M2): every shot is compared with its neighbours in time.

An outline fitted to one picture is off by some tenths of a pixel, each time differently, and the planet would tremble. The
neighbours know better: turned to the same moment, two pictures show the same clouds, and what is left between them (a shift, a
small turn, a slightly different size) can be measured to a few hundredths of a pixel. All these differences together say how
far each picture is off (least squares). The outlines keep the long run: without them many small errors would add up to a drift.

One error hides in all outlines alike: the pole's direction, wrong by the same few tenths of a degree in each. The planet then
turns about a slightly wrong axis, and the clouds seem to creep north or south, evenly all night. That creep is measured too,
and says how far the pole is off. In a few minutes it is smaller than the errors of the outlines, so everything is solved
together, each thing with how well it was known before: a short row of pictures leaves the pole where it was.

The colours are measured one by one at the end. The air spreads them a little, differently in each recording, and what the
finishing leaves of that would show as a coloured rim that comes and goes.

Brightness and colour go the same way. The same clouds must have the same brightness in both pictures, so their ratio is the
air, the height above the horizon or the exposure, but not a bright zone that turns into view. That real change stays. On the
Moon the Sun climbs, and near the terminator every place really gets brighter: that part is told apart from the air (`_air`)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..geometry.derotate import seen_weight, turn_maps
from ..geometry.limb import luminance
from ..geometry.planet import PlanetView
from ..jobs import Job
from ..model import Outline
from .shots import CUBIC, LINEAR, Shot, shrink_blur, shrunk, soft, warp

RADIUS = 160.0  # px: planets are compared at most this large
SURFACE_SIDE = 700  # px: the same for the Moon and the Sun, which lie on each other already (surface.py)
LAGS = (1, 2)  # each shot is compared with this many after it
ORBIT_ERROR = 0.04  # of the planet's radius: how far a moon may be from where the orbit says
ROUNDS = 4  # at most: the last one only checks
CLOSE = 0.01  # px: nothing left to put right
SURE_PAIR = 0.04  # px: a comparison is never trusted more than this; its errors are not all by chance
SURE_CENTRE = 0.2  # px: how well an outline's centre is trusted beside the comparison
SURE_POLE = 0.4  # degrees
SURE_AXIS = 0.5  # degrees: the part of that which is the same in all pictures
SURE_WIND = 0.01  # of the speed of the turning: how fast the clouds may move by themselves, over the whole disk
SURE_SIZE = 0.1  # px of the radius, after the scale has been made the same for all
SURE_FRINGE = 0.25  # px: how far one colour may lie beside the others in a finished picture
MOON_CLIMB = math.radians(360 / 29.53) / 86400  # per second: how fast the Sun climbs on the Moon, at most
STEEP = 5.0  # by how much of its brightness under a high Sun the ground gets brighter for each radian, at most
SURE_LIGHT = 0.03  # how well "the disk is always as bright" is trusted beside the comparison; the comparison: 0.003


@dataclass
class Pair:
    """What was measured between two shots: how far the second is off against the first, in px of the comparison at the limb."""

    i: int
    j: int
    move: np.ndarray  # x, y, turn, size
    sigma: float  # px
    light: np.ndarray  # log of the second's brightness over the first's, for each colour
    alike: float  # correlation of the fine detail after the move


@dataclass
class Steadied:
    """What `steady` changed, for the notes and the file beside the animation. Lengths in px of the recordings."""

    wobble_before: float = 0.0  # rms of the jumps from picture to picture
    wobble_after: float = 0.0
    turn_before: float = 0.0  # the same for the direction, degrees
    turn_after: float = 0.0
    light_before: float = 0.0  # the darkest against the brightest, 0.09: 9 %
    light_after: float = 0.0
    pole_put_right: float = 0.0  # degrees, the same for all pictures
    colours_before: float = 0.0  # like the wobble, for red, green and blue against each other
    pairs: int = 0
    failed: list[int] = field(default_factory=list)  # shots that fit to none of their neighbours

    def to_json(self) -> dict:
        return {k: v if isinstance(v, (int, list)) else round(float(v), 5) for k, v in self.__dict__.items()}


@dataclass
class _Small:
    flat: np.ndarray  # (h, w, colours): the surface without the light on it
    view: PlanetView | None
    k: float  # its size against the picture
    free: np.ndarray | None = None  # 0 on moons and shadows, which move by themselves; None: there are none


def steady(shots: Sequence[Shot], picture, job: Job | None = None, rotation=None, place: bool = True, light: bool = True,
           climb: float = 0.0, workers: int = 4) -> Steadied:
    """Put right the outlines (or places) and the gains of the shots, which must be in order of time. picture(shot) gives its
    array. place, light: what is to be put right; both are measured in any case. (Surfaces are in place already: surface.py.)
    climb: radians per second that the Sun climbs over the surface, at most."""
    job, done = job or Job(), Steadied()
    n = len(shots)
    if n < 2:
        return done
    if shots[0].view is not None:
        _one_scale(shots)
    else:
        place = False
    before = None
    moved, creep = np.zeros((n, 4)), 0.0  # all that was put right so far
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="steady") as pool:
        for r in range(ROUNDS):
            part = job.part(0.3 + 0.7 * r / ROUNDS, 0.3 + 0.7 * (r + 1) / ROUNDS)
            part.step(0.0, "Comparing the pictures")
            small = list(pool.map(lambda s: _small(s, picture(s)), shots))
            jobs = [(i, i + lag) for lag in LAGS for i in range(n - lag)]
            pairs = []
            for k, p in enumerate(pool.map(lambda ij: _compare(*ij, shots, small, rotation, climb), jobs)):
                part.step(k / len(jobs))
                if p is not None:
                    pairs.append(p)
            ks = _against(shots, small)
            off, gains, more = _solve(shots, pairs, ks, moved, creep)
            if before is None:
                before = off, gains
                done.pairs = len(pairs)
                fitted = {k for p in pairs for k in (p.i, p.j)}
                done.failed = [i for i in range(n) if i not in fitted]
            if not place or r == ROUNDS - 1 or (np.abs(off / ks[:, None]).max() < CLOSE and abs(more) < 1e-3):
                break
            for s, e, k in zip(shots, off, ks):
                _move(s, e, k)
            moved, creep = moved + off, creep + more
            for s in shots if more else ():
                o = s.view.outline
                pole = o.pole_deg + math.degrees(-more if o.mirrored else more)
                s.view = s.view.with_outline(replace(o, pole_deg=pole % 360.0))
        if place and shots[0].colours == 3:
            done.colours_before = _put_colours_right(shots, small, ks, pairs, pool, rotation)
    k, done.pole_put_right = float(ks[0]), math.degrees(creep)
    radius = shots[0].view.outline.radius if shots[0].view is not None else 0.5 * math.hypot(*shots[0].shape)
    done.wobble_before, done.wobble_after = _jumps(before[0][:, :2]) / k, _jumps(off[:, :2]) / k
    done.turn_before, done.turn_after = (math.degrees(_jumps(o[:, 2:3]) / k / radius) for o in (before[0], off))
    done.light_before = float(np.exp(np.ptp(gains.mean(axis=1))) - 1)
    if light:
        for s, g in zip(shots, gains):
            s.gain = s.gain * np.exp(-g).astype(np.float32)
        left = _residual_light(pairs, gains)
        done.light_after = float(np.exp(np.ptp(left)) - 1)
    else:
        done.light_after = done.light_before
    job.step(1.0)
    return done


def _jumps(off: np.ndarray) -> float:
    """rms of what changes from one picture to the next and back again: the second difference, scaled so that errors of size 1
    in every picture give 1. A slow drift does not count, nobody sees it."""
    if len(off) < 3:
        return float(np.sqrt((np.diff(off, axis=0) ** 2).sum(axis=1).mean() / 2)) if len(off) == 2 else 0.0
    d = off[2:] - 2 * off[1:-1] + off[:-2]
    return float(np.sqrt((d**2).sum(axis=1).mean() / 6))


def _residual_light(pairs: list[Pair], gains: np.ndarray) -> np.ndarray:
    """What is still different between neighbours after the gains: (n,)."""
    left = np.zeros(len(gains))
    count = np.zeros(len(gains))
    for p in pairs:
        d = float((p.light - (gains[p.j] - gains[p.i])).mean())
        left[p.i] -= d / 2
        left[p.j] += d / 2
        count[[p.i, p.j]] += 1
    return left / np.maximum(count, 1)


def _one_scale(shots: Sequence[Shot]) -> None:
    """The planet's size is known for every moment, so its radius only depends on the telescope. Recordings with the same
    telescope get the same scale: the middle one of what was found."""
    scales = np.array([s.view.scale for s in shots])
    for i, s in enumerate(shots):
        same = scales[np.abs(np.log(scales / scales[i])) < 0.015]
        o = s.view.outline
        s.view = s.view.with_outline(replace(o, radius=s.view.bv.radius_arcsec / float(np.median(same))))


# --- two pictures -------------------------------------------------------------------------------------------------------------


def _small(shot: Shot, img: np.ndarray) -> _Small:
    img = img * shot.gain[:shot.colours] if shot.colours > 1 else img
    if shot.view is not None:
        k = float(min(1.0, RADIUS / shot.view.outline.radius))
        small, view = shrunk(img, shot.view, k, 1.1)
        if shot.limb is not None:
            shade = replace(shot.limb, blur=shot.limb.blur * k).shade(view, small.shape[:2])
            small = (small.T / (shade.T + 0.05)).T
        free = None
        if view.body.key == "jupiter":
            from ..geometry.moons import moon_mask
            mask = moon_mask(view, small.shape[:2], 1.5 + ORBIT_ERROR / 2 * view.outline.radius)
            free = 1.0 - mask if mask.any() else None
        return _Small(small.reshape(*small.shape[:2], -1), view, k, free)
    k = min(1.0, SURFACE_SIDE / max(shot.shape))
    size = (round(shot.shape[1] * k), round(shot.shape[0] * k))
    small = warp(soft(img, shrink_blur(k)), _zoom(k), size, LINEAR)
    return _Small(small.reshape(*small.shape[:2], -1), None, k)


def _radius(small: list[_Small]) -> float:
    """px: planets are compared at one size, also when some of the recordings show them larger than others."""
    return float(np.median([s.view.outline.radius for s in small]))


def _against(shots: Sequence[Shot], small: list[_Small]) -> np.ndarray:
    """(n,): how many px of the comparison one px of each picture is."""
    if shots[0].view is None:
        return np.array([s.k for s in small])
    return _radius(small) / np.array([s.view.outline.radius for s in shots])


def _zoom(k: float) -> np.ndarray:
    """From the px of a picture made k times as large to the px of the picture."""
    return np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5]])


def _side_by_side(i: int, j: int, shots: Sequence[Shot], small: list[_Small], rotation) -> tuple:
    """(first, second, weight, half): both as they look at the time between them."""
    a, b = small[i], small[j]
    if a.view is not None:
        mid = 0.5 * (shots[i].time + shots[j].time)
        half = _radius(small)
        side = 2 * int(math.ceil(half * 1.02)) + 1
        c = (side - 1) / 2
        # drawn with the pole up and not mirrored, whatever the pictures are like
        to = PlanetView.for_time(a.view.body, mid, Outline(c, c, half, 1.0, 0.0, False), a.view.system)
        got = [_look(s, sm, to, (side, side), rotation) for s, sm in ((shots[i], a), (shots[j], b))]
    else:
        h, w = a.flat.shape[:2]
        got = [_look_surface(sm) for sm in (a, b)]
        half = 0.5 * math.hypot(w, h)
    (pa, wa), (pb, wb) = got
    return pa, pb, np.minimum(wa, wb), half


def _compare(i: int, j: int, shots: Sequence[Shot], small: list[_Small], rotation, climb: float = 0.0) -> Pair | None:
    pa, pb, weight, half = _side_by_side(i, j, shots, small, rotation)
    ok = weight > 0.25
    if ok.sum() < 400:
        return None
    fine_a, fine_b = (_detail(luminance(p)) for p in (pa, pb))
    move, sigma, alike = align(fine_a, fine_b, weight * ok, half)
    if move is None or alike < 0.2:
        return None
    la, lb = (cv2.GaussianBlur(p, (0, 0), 2.0).reshape(*ok.shape, -1)[ok] for p in (pa, pb))
    bright = _lit(la) & _lit(lb)
    if bright.sum() < 200:
        return None
    la, lb = (np.maximum(p[bright], 1e-6) for p in (la, lb))
    light = _air(la, lb, climb * abs(shots[j].time - shots[i].time)) if climb else \
        np.median(np.log(lb / la), axis=0)
    return Pair(i, j, move, max(sigma, SURE_PAIR), light, alike)


def _lit(p: np.ndarray) -> np.ndarray:
    """Which places (places, colours) are not dark against the others: half a picture of the Moon may be night. All colours
    together: the Sun in H-alpha has hardly any blue."""
    p = p.mean(axis=1)
    return p > 0.15 * np.median(p[p > 0.1 * np.percentile(p, 95)])


def _air(a: np.ndarray, b: np.ndarray, climb: float) -> np.ndarray:
    """Log of how much more light the air lets through in b than in a, both (places, colours) of ground that the Sun shines on
    at an angle. Under a low Sun the brightness grows evenly with the Sun's height, so when it climbs a little, dark and bright
    places gain nearly the same: b = air * (a + gain), a straight line. The gain can be no more than the Sun can have climbed.
    climb: that angle, radians."""
    out = []
    for x, y in zip(a.T, b.T):
        most = STEEP * climb * float(np.percentile(x, 99))
        wt = np.ones_like(x)
        mx = my = slope = 1.0
        for _ in range(6):  # places that do not fit (a shadow's edge has passed) count less (Huber 1964)
            mx, my = np.average(x, weights=wt), np.average(y, weights=wt)
            slope = math.sqrt(float((wt * (y - my) ** 2).sum()) / max(float((wt * (x - mx) ** 2).sum()), 1e-20))
            r = np.abs(y - my - slope * (x - mx))
            wt = np.minimum(1.0, 1.5 * (1.4826 * float(np.median(r)) + 1e-12) / np.maximum(r, 1e-12))
        gain = float(np.clip(my / max(slope, 1e-9) - mx, -most, most))
        out.append(math.log(max(my, 1e-9) / max(mx + gain, 0.05 * mx)))
    return np.array(out)


def _look(shot: Shot, s: _Small, to: PlanetView, shape: tuple[int, int], rotation) -> tuple[np.ndarray, np.ndarray]:
    if not shot.turns:
        rotation = None  # (put in place only: the two looks at a globe that does not seem to turn)
        to = replace(to, time=s.view.time, bv=s.view.bv)
    m = turn_maps(s.view, to, shape, rotation)
    seen = seen_weight(m.mu_from, s.view.outline.radius, (shot.limb.blur if shot.limb else 1.5) * s.k)
    if s.free is not None:
        seen = seen * (m.surface(s.free, LINEAR) > 0.95)
    return m.surface(s.flat, CUBIC).reshape(*shape, -1), seen * (m.rho < 0.9)


def _look_surface(s: _Small) -> tuple[np.ndarray, np.ndarray]:
    seen = np.zeros(s.flat.shape[:2], np.float32)
    seen[5:-5, 5:-5] = 1.0
    return s.flat, seen


def _detail(lum: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(lum, (0, 0), 1.3) - cv2.GaussianBlur(lum, (0, 0), 7.0)


def align(a: np.ndarray, b: np.ndarray, weight: np.ndarray, half: float,
          rounds: int = 4) -> tuple[np.ndarray | None, float, float]:
    """How b lies against a: (x, y, turn, size), the last two as px at the distance `half` from the middle; one standard
    deviation of the shift; how alike the two are then. Gauss-Newton on the brightness (Lucas & Kanade 1981; Baker & Matthews
    2004), with places that do not fit (a moon's shadow) counting less (Huber 1964)."""
    h, w = a.shape
    x = np.broadcast_to((np.arange(w, dtype=np.float32) - (w - 1) / 2) / half, (h, w))
    y = np.broadcast_to(((np.arange(h, dtype=np.float32) - (h - 1) / 2) / half)[:, None], (h, w))
    use = weight > 0
    xu, yu, t, wt = x[use], y[use], b[use], weight[use].astype(np.float32)
    p = np.zeros(4)
    moved, cov, r, wr = a, None, None, None
    for _ in range(rounds):
        mean = 0.5 * (moved + b)
        gx, gy = cv2.Sobel(mean, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(mean, cv2.CV_32F, 0, 1, ksize=3) / 8
        gx, gy, mv = gx[use], gy[use], moved[use]
        m = np.stack([-gx, -gy, -(gy * xu - gx * yu), -(gx * xu + gy * yu), mv, np.ones_like(mv)], 1)
        wr = wt
        for _ in range(3):
            mw = m * wr[:, None]
            cov = (m.T @ mw).astype(np.float64)
            cov[np.diag_indices(6)] *= 1 + 1e-9
            try:
                q = np.linalg.solve(cov, mw.T @ t)
            except np.linalg.LinAlgError:
                return None, 0.0, 0.0
            r = t - m @ q.astype(np.float32)
            s = 1.4826 * float(np.median(np.abs(r[::4]))) + 1e-12
            wr = wt * np.minimum(np.float32(1.0), np.float32(1.5 * s) / np.maximum(np.abs(r), np.float32(1e-12)))
        p += q[:4]
        if not np.isfinite(p).all() or np.abs(p[:2]).max() > 0.2 * half:
            return None, 0.0, 0.0
        c, s1 = 1 - p[3] / half, p[2] / half  # b(x) = a(x - move(x))
        cx, cy = (w - 1) / 2, (h - 1) / 2
        m1 = np.array([[c, s1, cx - c * cx - s1 * cy - p[0]], [-s1, c, cy + s1 * cx - c * cy - p[1]]])
        moved = warp(a, m1, (w, h), CUBIC, cv2.BORDER_REPLICATE)
        if np.abs(q[:4]).max() < 0.003:
            break
    va, vb = moved[use], t
    both = math.sqrt(float((va * va * wt).sum() * (vb * vb * wt).sum()))
    alike = float((va * vb * wt).sum()) / both if both > 0 else 0.0
    # the noise is smooth over some px after _detail: that many places are worth one (4 pi sigma^2 for a Gaussian)
    var = float((wr * r * r).sum() / wr.sum()) * 4 * math.pi * 1.3**2
    inv = np.linalg.inv(cov)
    return p, math.sqrt(max(var * (inv[0, 0] + inv[1, 1]) / 2 * float(wr.mean()), 0.0)), alike


def _put_colours_right(shots: Sequence[Shot], small: list[_Small], ks: np.ndarray, pairs: list[Pair], pool, rotation) -> float:
    """Sets shot.fringe: how far red, green and blue lie beside the whole picture. Returns how much that jumped."""
    def one(p: Pair) -> tuple[np.ndarray, np.ndarray]:
        pa, pb, weight, half = _side_by_side(p.i, p.j, shots, small, rotation)
        weight = weight * (weight > 0.25)
        both = [align(_detail(pa[..., c].copy()), _detail(pb[..., c].copy()), weight, half, 3) for c in range(3)]
        move = np.array([m[:2] if m is not None else np.zeros(2) for m, _, _ in both])
        sigma = np.array([max(s, SURE_PAIR) if m is not None and alike > 0.2 else 1e3 for m, s, alike in both])
        return move - np.average(move, axis=0, weights=1 / sigma**2), sigma
    if not pairs:
        return 0.0
    got = list(pool.map(one, pairs))
    i, j = np.array([p.i for p in pairs]), np.array([p.j for p in pairs])
    none = np.zeros(len(pairs))
    off = np.zeros((len(shots), 3, 2))
    for c in range(3):
        for d in range(2):
            measured, sigma = np.array([m[c, d] for m, _ in got]), np.array([s[c] for _, s in got])
            x = _differences(len(shots), i, j, measured, sigma, SURE_FRINGE * ks, none, 0.0)[0]
            off[:, c, d] = x - np.median(x)  # (one bad picture must not move all the others)
    for s, o in zip(shots, off / ks[:, None, None]):
        s.fringe = -o @ s.view._axes.T
    return float(max(_jumps(off[:, c]) for c in range(3)) / ks[0])


# --- all together -------------------------------------------------------------------------------------------------------------


def _solve(shots: Sequence[Shot], pairs: list[Pair], ks: np.ndarray, moved: np.ndarray,
           creep: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(off, light, more): how far each shot is still off (n, 4) in the comparison's px, and the log of its brightness (n,
    colours), so that the differences between them are as measured; and by how much the pole is still wrong in all of them
    (radians, clockwise on a picture that is not mirrored). moved, creep: what the rounds before have put right."""
    n, colours = len(shots), shots[0].colours
    if not pairs:
        return np.zeros((n, 4)), np.zeros((n, colours)), 0.0
    i, j = np.array([p.i for p in pairs]), np.array([p.j for p in pairs])
    move = np.stack([p.move for p in pairs])
    sigma = np.array([p.sigma for p in pairs])
    r = (shots[0].view.outline.radius if shots[0].view is not None else 1e9) * float(ks[0])
    trust = (30.0,) * 4
    if shots[0].view is not None:
        trust = SURE_CENTRE * ks, SURE_CENTRE * ks, math.radians(SURE_POLE) * r, SURE_SIZE * ks
    move += moved[j] - moved[i]
    grows, sure = np.zeros(len(pairs)), (0.0,) * 4
    if shots[0].turns:
        # what grows evenly with time need not be an error of single outlines: along the equator it is the wind, along the axis
        # the pole
        bv = shots[0].view.bv
        turning = math.radians(bv.rotation_deg_day) / 86400 * r * math.cos(math.radians(bv.sub_obs_lat_c))  # px/s in the middle
        turning *= 0.72  # (less away from it: the mean over the part of the disk that is compared)
        grows = turning * np.array([shots[b].time - shots[a].time for a, b in zip(i, j)])
        move[:, 1] += creep * grows
        sure = (SURE_WIND, math.radians(SURE_AXIS), 0.0, 0.0)
    found = [_differences(n, i, j, move[:, c], sigma, trust[c], grows, sure[c]) for c in range(4)]
    light = np.stack([p.light for p in pairs])
    alike = np.full(len(pairs), 0.003)
    gains = np.column_stack([_differences(n, i, j, light[:, c], alike, SURE_LIGHT, grows, 0.0)[0] for c in range(colours)])
    return np.column_stack([x for x, _ in found]) - moved, gains - gains.mean(axis=0), found[1][1] - creep


def _differences(n: int, i: np.ndarray, j: np.ndarray, d: np.ndarray, sigma: np.ndarray, trust, grows: np.ndarray,
                 sure: float) -> tuple[np.ndarray, float]:
    """The n numbers x and the one number g for which x[j] - x[i] + g * grows is closest to d, each x near 0 within `trust` (one
    number, or one for each) and g within `sure` (0: there is no g). Pairs that do not fit in with the rest count less."""
    w = 1.0 / sigma
    x, rows, m = np.zeros(n + 1), np.arange(len(d)), len(d)
    size = max(float(np.abs(grows).max()), 1e-12)  # (g is counted in what it does to the longest pair, for well-made equations)
    for _ in range(6):
        a = np.zeros((m + n + 1, n + 1))
        a[rows, j], a[rows, i], a[rows, n] = w, -w, w * grows / size
        a[m + np.arange(n), np.arange(n)] = 1.0 / trust
        a[m + n, n] = 1.0 / (sure * size) if sure else 1e9
        x = np.linalg.lstsq(a, np.concatenate([d * w, np.zeros(n + 1)]), rcond=None)[0]
        r = np.abs(d - (x[j] - x[i] + x[n] * grows / size))
        s = max(1.4826 * float(np.median(r)), float(np.median(sigma)))
        w = np.minimum(1.0, 2.5 * s / np.maximum(r, 1e-12)) / sigma
    return x[:n], float(x[n] / size) if sure else 0.0


def _move(shot: Shot, off: np.ndarray, k: float) -> None:
    """Take the error out of a shot's outline. off: (x, y, turn, size) on the comparison, where the pole is up."""
    x, y, turn, size = off / k
    o, axes = shot.view.outline, shot.view._axes
    q, p = -x, -y  # to the disk's own axes: on the comparison q is to the left and p is up
    dx, dy = axes @ np.array([q, p])
    clockwise = -1.0 if o.mirrored else 1.0
    pole = (o.pole_deg + clockwise * math.degrees(turn / o.radius)) % 360.0
    shot.view = shot.view.with_outline(replace(o, cx=o.cx + dx, cy=o.cy + dy, radius=o.radius + size, pole_deg=pole))

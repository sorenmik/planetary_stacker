"""Moons and their shadows on the picture (tasks E6 and M5).

A moon in front of Jupiter, and its shadow, move across the disk at their own speed, not with the clouds. Turned with the
clouds they would smear into streaks. So when stacks are turned to one moment, each moon and each shadow is cut out of every
stack, the clouds there are filled in from the stacks that saw them free, and the moon or shadow is put back once, where it
was at that moment.

Where the moons are comes from the imager (planetary_imager.bodies.moons: fitted orbits, good to about 0.03 of Jupiter's
radius). That is several pixels, more than a moon is wide, so each one is looked for on the picture near where it should be,
and its move between two times is taken from the orbit (the error of the orbit is nearly the same at both times).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from planetary_imager.bodies.moons import satellites

from ..model import Stack
from .limb import luminance
from .planet import PlanetView

ORBIT_ERROR = 0.04  # of the planet's radius: how far a moon may be from where the orbit says


@dataclass(frozen=True)
class MoonPlace:
    """A moon, or the shadow of one, on a picture."""

    name: str  # "Io"
    kind: str  # "moon" | "shadow"
    x: float
    y: float
    radius: float  # px
    on_disk: bool  # in front of the planet (a shadow always is)
    visible: bool  # not behind the planet and not in its shadow

    @property
    def key(self) -> str:
        return f"{self.name} {self.kind}"


def moons_at(view: PlanetView) -> list[MoonPlace]:
    """The bright moons of the planet and their shadows on it, where the orbits say they are on the picture of `view`."""
    out = []
    r = view.outline.radius
    for s in satellites(view.bv):
        x, y = view.sky_to_pixel(s.pos[0], s.pos[1])
        out.append(MoonPlace(s.name, "moon", float(x), float(y), s.radius * r, bool(s.transit), bool(s.visible)))
        if s.shadow is not None:
            x, y = view.sky_to_pixel(s.shadow[0], s.shadow[1])
            out.append(MoonPlace(s.name, "shadow", float(x), float(y), s.radius * r, True, True))
    return out


def _inside(p: MoonPlace, shape: tuple[int, int], margin: float = 0.0) -> bool:
    return -margin <= p.x < shape[1] + margin and -margin <= p.y < shape[0] + margin


def moon_mask(view: PlanetView, shape: tuple[int, int], blur: float = 1.0, places: list[MoonPlace] | None = None,
              grow: float = 1.0) -> np.ndarray:
    """0..1 (h, w): 1 on every visible moon and shadow, with a soft edge wide enough for the blur."""
    mask = np.zeros(shape, np.float32)
    for p in places if places is not None else moons_at(view):
        if p.visible and _inside(p, shape, p.radius + 4 * blur):
            cv2.circle(mask, (int(round(p.x * 16)), int(round(p.y * 16))),
                       int(round((p.radius * grow + 2.0 * blur + 1.0) * 16)), 1.0, -1,
                       cv2.LINE_AA, 4)
    return cv2.GaussianBlur(mask, (0, 0), max(0.7, 0.5 * blur)) if mask.any() else mask


def find_on_picture(image: np.ndarray, place: MoonPlace, view: PlanetView, blur: float = 1.0) -> tuple[MoonPlace | None, float]:
    """The moon or shadow looked for near where the orbit puts it: (the place found or None, how clearly it stands out: as
    many times as the strongest other spot around it). A moon in front of the disk often does not stand out: then None."""
    lum = luminance(image).astype(np.float32)
    reach = ORBIT_ERROR * view.outline.radius + place.radius + 2.0
    half = int(reach + 3 * place.radius + 6 * blur + 4)
    x0, y0 = int(round(place.x)) - half, int(round(place.y)) - half
    x1, y1 = x0 + 2 * half + 1, y0 + 2 * half + 1
    if x0 < 0 or y0 < 0 or x1 > lum.shape[1] or y1 > lum.shape[0]:
        return None, 0.0
    sub = lum[y0:y1, x0:x1]
    size = max(1.0, 0.7 * place.radius, blur)
    detail = cv2.GaussianBlur(sub, (0, 0), size) - cv2.GaussianBlur(sub, (0, 0), 2.5 * size)
    if place.kind == "shadow":
        detail = -detail
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = np.hypot(xx - place.x, yy - place.y) <= reach
    if not near.any():
        return None, 0.0
    i = int(np.argmax(np.where(near, detail, -np.inf)))
    py, px = divmod(i, sub.shape[1])
    peak = float(detail[py, px])
    ring = ~near
    noise = 1.4826 * float(np.median(np.abs(detail[ring] - np.median(detail[ring])))) + 1e-9
    other = max(float(np.percentile(detail[ring], 99.0)), 3.0 * noise)  # the strongest of what else is around (belts' edges)
    stands = peak / other
    if stands < 1.15 or not (0 < px < sub.shape[1] - 1 and 0 < py < sub.shape[0] - 1):
        return None, stands
    # the middle of the blob, between pixels
    win = detail[py - 1:py + 2, px - 1:px + 2].astype(np.float64)
    dx = 0.5 * (win[1, 0] - win[1, 2]) / min(win[1, 0] - 2 * win[1, 1] + win[1, 2], -1e-12)
    dy = 0.5 * (win[0, 1] - win[2, 1]) / min(win[0, 1] - 2 * win[1, 1] + win[2, 1], -1e-12)
    found = MoonPlace(place.name, place.kind, x0 + px + float(np.clip(dx, -1, 1)), y0 + py + float(np.clip(dy, -1, 1)),
                      place.radius,
                      place.on_disk, True)
    return found, stands


@dataclass
class Patch:
    key: str
    kind: str
    source: MoonPlace  # where it is on the stack it was cut from
    target: MoonPlace  # where it belongs at the moment asked for
    reach: float  # px: radius of the piece that is moved


def moon_patches(stack: Stack, view_from: PlanetView, view_to: PlanetView, blur: float = 1.0) -> tuple[np.ndarray | None,
                                                                                                       list[Patch]]:
    """(hide, patches) for one stack that is to be turned from `view_from` to `view_to`.

    hide: 0..1 (h, w) on the stack's picture, 1 where a moon or a shadow is (None: there is none): those places must not be
    turned with the clouds. patches: the moons and shadows found, with where each belongs on the picture of `view_to`."""
    shape = stack.image.shape[:2]
    then = {p.key: p for p in moons_at(view_from)}
    now = {p.key: p for p in moons_at(view_to)}
    found_places, missing, patches = [], [], []
    for key, p in then.items():
        if not p.visible or not _inside(p, shape, 0.0):
            continue
        found, _ = find_on_picture(stack.image, p, view_from, blur)
        if found is None:
            if p.kind == "shadow" or not p.on_disk:
                missing.append(p)  # it should be there: keep the place out, widened by what the orbit may be off
            continue
        found_places.append(found)
        t = now.get(key)
        if t is None or not t.visible:
            continue
        # where it belongs: as far from where it was found as the orbit says it moved
        # (the two pictures may differ in size and turn)
        sx, sy = view_to.sky_to_pixel(*view_from.pixel_to_sky(found.x, found.y))
        px, py = view_to.sky_to_pixel(*view_from.pixel_to_sky(p.x, p.y))
        target = MoonPlace(t.name, t.kind, float(sx) + t.x - float(px), float(sy) + t.y - float(py), t.radius, t.on_disk, True)
        reach = found.radius + 2.5 * blur + 2.0
        # a piece cut out beside the planet cannot be laid onto the disk, nor the other way round: its surroundings differ.
        # A moon that is crossing the limb is therefore left out of the result
        edge = reach / (view_from.outline.radius * view_from.ratio)
        rho_from = float(view_from.body_points(found.x, found.y)[2])
        rho_to = float(view_to.body_points(target.x, target.y)[2])
        if (rho_from < 1.0 - edge and rho_to < 1.0 - edge) or (rho_from > 1.0 + edge and rho_to > 1.0 + edge):
            patches.append(Patch(key, p.kind, found, target, reach))
    if not found_places and not missing:
        return None, []
    hide = np.zeros(shape, np.float32)
    if found_places:
        hide = moon_mask(view_from, shape, blur, found_places)
    for p in missing:
        hide = np.maximum(hide, moon_mask(view_from, shape, blur, [p],
                                          1.0 + ORBIT_ERROR * view_from.outline.radius / max(p.radius, 1.0)))
    return hide, patches


def _cut(image: np.ndarray, src: MoonPlace, dst: MoonPlace, zoom: float, turn_deg: float, mirror: bool,
         shape: tuple[int, int]) -> np.ndarray:
    """The picture moved so that `src` lies on `dst` (on a picture of `shape`), scaled and turned as the two views differ."""
    c, s = np.cos(np.radians(turn_deg)) * zoom, np.sin(np.radians(turn_deg)) * zoom
    a = np.array([[c, -s], [s, c]])
    if mirror:
        a = a @ np.array([[-1.0, 0.0], [0.0, 1.0]])
    t = np.array([dst.x, dst.y]) - a @ np.array([src.x, src.y])
    return cv2.warpAffine(image, np.hstack([a, t[:, None]]).astype(np.float64), (shape[1], shape[0]), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def put_moons(result: Stack, stacks: list[Stack], views: list[PlanetView], to: PlanetView, patches: list[tuple[int, Patch]],
              weights) -> None:
    """Each moon and shadow drawn once into the result (its picture and both halves), where it was at the result's moment:
    the mean of what the stacks show of it, each moved along the moon's own path."""
    shape = result.image.shape[:2]
    by_key: dict[str, list[tuple[int, Patch]]] = {}
    for i, p in patches:
        by_key.setdefault(p.key, []).append((i, p))
    names = ("image", "half_a", "half_b")
    for key, group in by_key.items():
        total = sum(float(weights[i]) for i, _ in group)
        tx = sum(float(weights[i]) * p.target.x for i, p in group) / total
        ty = sum(float(weights[i]) * p.target.y for i, p in group) / total
        reach = max(p.reach for _, p in group)
        x0, y0 = max(0, int(tx - reach - 3)), max(0, int(ty - reach - 3))
        x1, y1 = min(shape[1], int(tx + reach + 4)), min(shape[0], int(ty + reach + 4))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - tx, yy - ty)
        alpha = np.clip((reach - d) / max(1.0, 0.35 * reach), 0.0, 1.0).astype(np.float32)
        alpha = alpha * alpha * (3 - 2 * alpha)
        for n in names:
            out = getattr(result, n)
            acc = np.zeros((y1 - y0, x1 - x0) + out.shape[2:], np.float64)
            for i, p in group:
                v = views[i]
                zoom = to.outline.radius / v.outline.radius * (v.bv.radius_arcsec / to.bv.radius_arcsec)
                mirror = to.outline.mirrored != v.outline.mirrored
                turn = to.north_deg + v.north_deg if mirror else to.north_deg - v.north_deg  # (_cut mirrors first, then turns)
                target = MoonPlace(p.target.name, p.target.kind, tx, ty, p.target.radius, p.target.on_disk, True)
                black = np.asarray(stacks[i].black, np.float32)
                moved = _cut(getattr(stacks[i], n) - black, p.source, target, zoom, turn, mirror, shape)[y0:y1, x0:x1]
                if p.kind == "shadow" or p.source.on_disk:  # the light on the globe differs a little between the two places
                    moved = moved * _light_ratio(v, to, p.source, target)
                acc += float(weights[i]) / total * moved
            a = alpha if out.ndim == 2 else alpha[..., None]
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + (acc + np.asarray(result.black, np.float32)) * a
    result.info.setdefault("moons", [p.key for _, p in patches])


def _light_ratio(view_from: PlanetView, view_to: PlanetView, src: MoonPlace, dst: MoonPlace, k: float = 0.9) -> float:
    def light(view: PlanetView, p: MoonPlace) -> float:
        mu, mu0 = view.cosines(p.x, p.y, clamp=True)
        return float(max(mu0, 0.02) ** k * max(mu, 0.05) ** (k - 1.0))
    return float(np.clip(light(view_to, dst) / light(view_from, src), 0.5, 2.0))

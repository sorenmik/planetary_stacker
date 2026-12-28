"""Putting a picture of the Moon in its place on NASA's map: which crater is where, and is the mosaic bent?

The maps are the imager's (albedo and heights from the Lunar Reconnaissance Orbiter); they are used when they are on this
computer and never downloaded from here. The start is the imager's plate solver on a few tiles. Then the Moon is drawn as it
looked at that moment, in the mosaic's own geometry, and compared with the mosaic patch by patch.

Where the observer stood is not written in the recordings (on purpose), and it changes how the Moon is turned towards us by up
to one degree, 30 km in the middle of the disk. So that turn is measured on the picture as well. High ground near the limb is
seen shifted outward; the map's heights are used to allow for it.
"""
from __future__ import annotations

import math
import os
import sys
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..jobs import Job
from .place import Look, Place, Placing, _top, bandpass, sample

EARTH_KM, MOON_KM = 6371.0, 1737.4
WORK_KM = 1.4  # km per px at which mosaic and map are compared (the maps hold about 1.3)
PATCH = 48
SURE_KM = 0.6  # a mosaic is bent back only when it is further than this from the map

_maps = None
_heights: tuple[np.ndarray, float] | None = None
_damaged: set[tuple[Path, int]] = set()  # files that cannot be read, with their time: not tried again and again
_loading = threading.Lock()


def _places() -> list[Path]:
    """Files that may hold the maps: those of the imager as it runs here, and of an installed one."""
    from planetary_imager.lunar import maps
    out = [maps.BUNDLED, maps.cache_path(), maps.data_dir() / maps.OLD_CACHE_NAME]
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Planetary Imager"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "planetary-imager"
    return out + [base / "data" / "lunar" / n for n in (maps.CACHE_NAME, maps.OLD_CACHE_NAME)]


def moon_maps():
    """The imager's LunarMaps, or None when they are not on this computer. Nothing is downloaded. While there are none it looks
    again each time: the user may have fetched them with the imager in the meantime."""
    global _maps, _heights
    with _loading:
        if _maps is not None:
            return _maps
        from planetary_imager.lunar import maps
        for p in _places():
            try:
                file = p, p.stat().st_mtime_ns
            except OSError:  # (not there)
                continue
            if file in _damaged:
                continue
            try:
                found = maps._load(p)  # (the public way, maps.get, looks in fewer places and deletes a damaged file)
                _, dem, _, ppd = maps.read(p)
                _heights = (cv2.GaussianBlur(dem, (0, 0), 0.7 * ppd), ppd)  # (over about 40 km: a patch)
                _maps = found
                break
            except Exception:  # noqa: BLE001 (a damaged file: as if it were not there)
                _damaged.add(file)
        return _maps


def _height_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    if _heights is None:
        return np.zeros_like(lat)
    from planetary_imager.lunar.maps import LON_MAX
    dem, ppd = _heights
    return sample(dem, (lon + LON_MAX) * ppd - 0.5, (90 - lat) * ppd - 0.5).astype(float)


# --- where a place on the Moon is on the picture ------------------------------------------------------------------------------


def _where(frame, lat: np.ndarray, lon: np.ndarray, h: np.ndarray) -> np.ndarray:
    """(n, 2) px of places at a height of h km (MoonFrame.px_of_selen, with heights)."""
    from planetary_imager.lunar.ephemeris import body_to_sky, far_to_near, selen_vector
    v = frame.view
    s = body_to_sky(selen_vector(lat, lon) * (1 + h / MOON_KM)[:, None], v.l, v.b, v.p)
    e, n, _ = far_to_near(s[..., 0], s[..., 1], s[..., 2], v.nearness)
    return np.column_stack(frame.px_of_sky(e * v.radius_arcsec, n * v.radius_arcsec))


def _changed(frame, x: np.ndarray):
    """x: centre moved (px), logarithm of the scale, turn (rad), l and b moved (degrees)."""
    v = frame.view
    t = x[3]
    r = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return replace(frame, view=replace(v, l=v.l + x[4], b=v.b + x[5]), px_to_sky=r @ frame.px_to_sky * math.exp(x[2]),
                   centre=(frame.centre[0] + x[0], frame.centre[1] + x[1]))


def _fit(frame, home, lat, lon, h, at: np.ndarray, w: np.ndarray, spread: float, rounds: int = 10):
    """The frame that puts the places (lat, lon) nearest to the px `at`. home: the view from the Earth's centre, from which l
    and b cannot be further than the Earth is wide (one degree)."""
    r_px = frame.view.radius_arcsec / frame.arcsec_per_px
    unit = np.array([1.0, 1.0, 1 / r_px, 1 / r_px, math.degrees(1 / r_px), math.degrees(1 / r_px)])
    for k in range(rounds):
        base = _where(frame, lat, lon, h)
        res = at - base
        # (n, 2, 6)
        j = np.stack([(_where(_changed(frame, unit * (np.arange(6) == i)), lat, lon, h) - base) for i in range(6)], axis=-1)
        c = spread * max(1.0, 6.0 / (k + 1))
        ww = w * (c * c / (c * c + (res**2).sum(axis=1))) ** 2 / spread**2
        a = np.einsum("nki,n,nkj->ij", j, ww, j)
        b = np.einsum("nki,n,nk->i", j, ww, res)
        for i, off in ((4, frame.view.l - home.l), (5, frame.view.b - home.b)):  # (0.6 degrees: usual for places on Earth)
            a[i, i] += (unit[i] / 0.6) ** 2
            b[i] -= off * unit[i] / 0.6**2
        a[np.diag_indices(6)] += 1e-9 * np.trace(a)
        x = np.linalg.solve(a, b) * unit
        frame = _changed(frame, x)
        if np.all(np.abs(x / unit) < 1e-3):
            break
    return frame


def _seen_from(frame, home):
    """The Moon's distance from where the observer must have stood, from how much further round he saw: gives the true scale."""
    v = frame.view
    turn = math.radians(math.hypot((v.l - home.l) * math.cos(math.radians(v.b)), v.b - home.b))
    d = home.distance_km
    s = min(1.0, math.sin(turn) * d / EARTH_KM)
    dist = d - EARTH_KM * math.sqrt(1 - s * s)
    radius = math.degrees(math.asin(MOON_KM / dist)) * 3600
    return replace(frame, view=replace(v, distance_km=dist, radius_arcsec=radius, topocentric=True),
                   px_to_sky=frame.px_to_sky * radius / v.radius_arcsec)


# --- the whole mosaic ---------------------------------------------------------------------------------------------------------


@dataclass
class OnMap:
    frame: object | None  # MoonFrame in mosaic px
    notes: list[str] = field(default_factory=list)
    left_px: float = 0.0  # how far craters still are from the map (median)
    bent_px: float = 0.0  # how much the mosaic was bent back at most


def orientation(meta, scale: float) -> tuple[np.ndarray, bool]:
    """(px -> sky arcsec, is it known?) from north_deg and mirrored."""
    from planetary_imager.control.field import manual_px_to_sky
    deg = meta.get_value("north_deg")
    known = deg is not None and meta.get_value("north_from") != "assumed"
    return manual_px_to_sky(float(deg or 0.0), bool(meta.get_value("mirrored", False))) * scale, known


def straighten(tiles, looks: Sequence[Look], placing: Placing, maps, job: Job | None = None) -> OnMap:
    """Finds the mosaic on the map. Where the mosaic as a whole is bent against it, all its tiles are bent back together (their
    places against each other stay as they are). Tiles that no neighbour could place are placed by the map."""
    from planetary_imager.lunar.ephemeris import moon_view
    job = job or Job()
    on = [k for k, p in enumerate(placing.places) if p is not None and placing.how[k] == "craters"]
    times = [tiles[k].time for k in on if tiles[k].time is not None]
    scales = [tiles[k].scale or tiles[k].meta.get_value("scale") for k in on]
    if not times:
        return OnMap(None, ["The recording time is not known, so the Moon's map cannot be used."])
    when = float(np.mean(times))
    home = moon_view(datetime.fromtimestamp(when, timezone.utc))
    scale = float(np.median([s for s in scales if s])) if any(scales) else _scale_by_limb(looks, placing, on, home)
    if scale is None:
        return OnMap(None, ["The image scale is not known, and too little of the Moon's edge is in the picture to measure it: "
                            "the Moon's map cannot be used."])
    job.step(0.0, "Finding the place on the Moon's map")
    start = _first(tiles, looks, placing, on, maps, home, scale, job.part(0.0, 0.5))
    if start is None:
        return OnMap(None, ["The tiles could not be found on the Moon's map: they are placed by their neighbours alone."])
    frame, m = _refine(looks, placing, on, maps, home, start, job.part(0.5, 0.95))
    if frame is None:
        return OnMap(None, ["The tiles could not be compared with the Moon's map: they are placed by their neighbours alone."])
    lat, lon, h, at, w = m
    res = _where(frame, lat, lon, h) - at  # how far the mosaic has to move to agree with the map
    km = frame.arcsec_per_px * frame.view.km_per_arcsec
    before = float(np.median(np.hypot(*res.T)))
    bend = _slow(at, res, w)
    out = OnMap(frame, [], before)
    size = float(max(np.ptp(at[:, 0]), np.ptp(at[:, 1]))) * km
    much = float(np.percentile(np.hypot(*np.column_stack(bend(at[:, 0], at[:, 1])).T), 95)) if bend is not None else 0.0
    # (a small field says nothing about bending; and the map itself is not good enough for less than about half a km)
    if size > 600 and much > max(0.7, SURE_KM / km):
        placing.places = [p.bent_by(bend) if p is not None else None for p in placing.places]
        out.bent_px = much
        out.left_px = float(np.median(np.hypot(*(res - np.column_stack(bend(at[:, 0], at[:, 1]))).T)))
        out.notes.append(f"The mosaic was up to {out.bent_px:.1f} px bent against the Moon's map: straightened.")
    out.notes.append(f"Found on the Moon's map: craters are {out.left_px * km:.1f} km ({out.left_px:.1f} px) from where "
                     "the map has them.")
    _missing_by_map(tiles, looks, placing, maps, frame, when, scale, out)
    job.step(1.0)
    return out


def _scale_by_limb(looks, placing: Placing, on: list[int], home) -> float | None:
    """Arcsec per px from how large the Moon is on the picture; its size on that day is known."""
    from ..sun.limb import find_circle
    boxes = [placing.places[t].box() for t in on]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    w, h = max(b[2] for b in boxes) - x0, max(b[3] for b in boxes) - y0
    k = max(1.0, max(w, h) / 1400)
    lum, ok = _rough_mosaic(looks, placing, on, x0, y0, int(w / k), int(h / k), k)
    c = find_circle(np.where(ok > 0, lum, 0).astype(np.float32), least_arc_deg=25)
    return home.radius_arcsec / (c.radius * k) if c is not None else None


def _first(tiles, looks, placing: Placing, on: list[int], maps, home, scale: float, job: Job):
    """A first frame for the mosaic from the imager's plate solver on up to six tiles."""
    from planetary_imager.lunar.ephemeris import moon_view
    from planetary_imager.lunar.frame import MoonFrame
    from planetary_imager.lunar.solver import solve

    def promise(k: int) -> float:  # tiles with much lit ground first
        v = looks[k]
        return float((v.lum[::8, ::8] > 0.25 * np.percentile(v.lum[::8, ::8], 99)).mean())
    order = sorted(on, key=promise, reverse=True)
    # the first ones spread over the mosaic
    pick: list[tuple[int, np.ndarray]] = []
    for k in order:
        c = np.array(placing.places[k].to_mosaic((placing.places[k].size[0] - 1) / 2, (placing.places[k].size[1] - 1) / 2))
        if all(np.hypot(*(c - q)) > 0.9 * min(placing.places[k].size) for _, q in pick):
            pick.append((k, c))
    pick = pick[:6]
    m0, known = orientation(tiles[placing.ref].meta, scale)
    found, blind = [], 0
    for c, (k, _) in enumerate(pick):
        job.step(c / len(pick))
        v, p = looks[k], placing.places[k]
        q = min(1.0, 900 / max(v.size))
        small = cv2.resize(v.lum, None, fx=q, fy=q, interpolation=cv2.INTER_AREA) if q < 1 else v.lum
        kx, ky = small.shape[1] / v.size[0], small.shape[0] / v.size[1]
        view = moon_view(datetime.fromtimestamp(tiles[k].time or home.when.timestamp(), timezone.utc))
        m = m0 @ p.matrix[:, :2] @ np.diag([1 / kx, 1 / ky])  # px of the small tile -> sky
        if not known and blind >= 3:
            break
        s = solve(small, view, maps, m, known_orientation=known)
        if not s.ok and known and not found:  # (turned since the imager's calibration?)
            s = solve(small, view, maps, m, known_orientation=False)
        blind += 0 if known else 1
        if not s.ok:
            continue
        f = s.frame
        if not known:  # what one tile told holds for the others
            m0 = f.px_to_sky @ np.diag([kx, ky]) @ np.linalg.inv(p.matrix[:, :2])
            known = True
        gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * small.shape[1], np.linspace(0.1, 0.9, 5) * small.shape[0])
        lat, lon, ok = f.selen_of(gx.ravel(), gy.ravel())
        x, y = p.to_mosaic((gx.ravel() + 0.5) / kx - 0.5, (gy.ravel() + 0.5) / ky - 0.5)
        near = np.hypot(*f.sky_of(gx.ravel(), gy.ravel())) < 0.93 * view.radius_arcsec
        ok &= near
        if ok.sum() >= 5:
            found.append((lat[ok], lon[ok], np.column_stack([x, y])[ok], np.full(int(ok.sum()), s.score), f, (kx, ky), p))
    if not found:
        return None
    # the best one gives the start, all of them together the fit
    b = max(found, key=lambda r: r[3][0])
    f, (kx, ky), p = b[4], b[5], b[6]
    inv = p.inverse()
    lin = np.diag([kx, ky]) @ inv[:, :2]  # mosaic px -> px of the small tile
    centre = np.linalg.solve(lin, np.asarray(f.centre) - (np.diag([kx, ky]) @ (inv[:, 2] + 0.5) - 0.5))
    frame = MoonFrame(home, f.px_to_sky @ lin, (float(centre[0]), float(centre[1])))
    lat, lon, at, w = (np.concatenate([r[i] for r in found]) for i in range(4))
    return _fit(frame, home, lat, lon, _height_km(lat, lon), at, w, spread=3.0 / (scale * home.km_per_arcsec))


def _refine(looks, placing: Placing, on: list[int], maps, home, frame, job: Job):
    """The mosaic compared with the drawn Moon, patch by patch, three times, each time nearer."""
    from planetary_imager.lunar.render import render
    m = None
    km = frame.arcsec_per_px * frame.view.km_per_arcsec
    k = max(1.0, WORK_KM / km)  # mosaic px per working px
    boxes = [placing.places[t].box() for t in on]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    w, h = int((max(b[2] for b in boxes) - x0) / k), int((max(b[3] for b in boxes) - y0) / k)
    pic, seen = _rough_mosaic(looks, placing, on, x0, y0, w, h, k)
    f = bandpass(pic, 1.0, 6.0)
    ok = cv2.erode(seen, np.ones((9, 9), np.uint8), borderValue=0)
    for r, search in enumerate((10, 6, 4)):
        job.step(r / 3, "Comparing with the Moon's map")
        small = replace(frame, px_to_sky=frame.px_to_sky * k,
                        centre=((frame.centre[0] - x0 + 0.5) / k - 0.5, (frame.centre[1] - y0 + 0.5) / k - 0.5))
        g = bandpass(render(small.view, maps, small.px_to_sky, small.centre, (h, w)), 1.0, 6.0)
        got = _patches(f, g, ok, small, search)
        if got is None:
            return None, None
        px, moved, wt = got
        # the patch shows on the mosaic at px what the map has at px + moved
        lat, lon, on_disk = small.selen_of(px[:, 0] + moved[:, 0], px[:, 1] + moved[:, 1])
        lat, lon, at, wt = lat[on_disk], lon[on_disk], (px[on_disk] + 0.5) * k - 0.5 + (x0, y0), wt[on_disk]
        if len(lat) < 12:
            return None, None
        hh = _height_km(lat, lon)
        frame = _seen_from(_fit(frame, home, lat, lon, hh, at, wt, spread=1.0 / km), home)
        m = (lat, lon, hh, at, wt)
    d = np.hypot(*(_where(frame, *m[:3]) - m[3]).T) * km
    if np.median(d) > 4.0:  # (no better than chance)
        return None, None
    return frame, tuple(a[d < 8.0] for a in m)


def _rough_mosaic(looks, placing: Placing, on: list[int], x0: int, y0: int, w: int, h: int,
                  k: float) -> tuple[np.ndarray, np.ndarray]:
    """All tiles together, k times smaller: only for looking at."""
    total, wt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    n = max(1, int(round(k)))
    for t in on:
        v, p = looks[t], placing.places[t]
        bx0, by0, bx1, by1 = p.box()
        c0, r0, c1, r1 = (max(0, int((bx0 - x0) / k)), max(0, int((by0 - y0) / k)), min(w, int((bx1 - x0) / k) + 1),
                          min(h, int((by1 - y0) / k) + 1))
        inv = p.inverse()
        xs, ys = np.meshgrid((np.arange(c0, c1) + 0.5) * k - 0.5 + x0, (np.arange(r0, r1) + 0.5) * k - 0.5 + y0)
        mx = (inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]).astype(np.float32)
        my = (inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]).astype(np.float32)
        lum = cv2.GaussianBlur(v.lum, (0, 0), 0.35 * k) if n > 1 else v.lum
        ok = cv2.erode(v.valid, np.ones((2 * n + 3, 2 * n + 3), np.uint8), borderValue=0)
        o = cv2.remap(ok, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        # soft at the edges, so that no edge looks like a crater
        o *= np.clip(np.minimum(np.minimum(mx, v.size[0] - mx), np.minimum(my, v.size[1] - my)) / (12 * k), 0.01, 1)
        total[r0:r1, c0:c1] += o * cv2.remap(lum, mx, my, cv2.INTER_LINEAR)
        wt[r0:r1, c0:c1] += o
    return total / np.maximum(wt, 1e-6), (wt > 0.02).astype(np.uint8)


def _patches(f: np.ndarray, g: np.ndarray, ok: np.ndarray, frame, search: int):
    """(places on the mosaic, how much further the map has the same, weight), working px."""
    h, w = f.shape
    half, s = PATCH // 2, search
    m = half + s
    if h <= 2 * m or w <= 2 * m:
        return None
    ys, xs = (a.ravel() for a in np.meshgrid(np.arange(m, h - m, 20), np.arange(m, w - m, 20), indexing="ij"))
    e, n = frame.sky_of(xs, ys)
    inside = np.hypot(e, n) < 0.96 * frame.view.radius_arcsec  # (the limb itself matches along its whole length)
    full = cv2.erode(ok, np.ones((PATCH + 1, PATCH + 1), np.uint8), borderValue=0)
    keep = inside & (full[ys, xs] > 0)
    xs, ys = xs[keep], ys[keep]

    def one(t):
        x, y = t
        a = f[y - half:y + half, x - half:x + half]
        b = g[y - half - s:y + half + s, x - half - s:x + half + s]
        if a.std() <= 0 or b.std() <= 0:
            return None
        r = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(r)
        if best < 0.45 or not (0 < u < 2 * s and 0 < v < 2 * s):
            return None
        dx, dy = _top(r[v - 1:v + 2, u - 1:u + 2])
        return x - 0.5, y - 0.5, u - s + dx, v - s + dy, best**4
    with ThreadPoolExecutor(6) as pool:
        got = np.array([q for q in pool.map(one, zip(xs, ys)) if q is not None])
    if len(got) < 12:
        return None
    return got[:, :2], got[:, 2:4], got[:, 4]


def _slow(at: np.ndarray, res: np.ndarray, w: np.ndarray, degree: int = 3):
    """A smooth displacement (a polynomial) that explains the differences; None when it does not hold for patches it was not
    made from."""
    mid, half = 0.5 * (at.max(axis=0) + at.min(axis=0)), 0.5 * float(np.ptp(at, axis=0).max())
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    if len(at) < 6 * len(powers):
        return None

    def basis(x, y):
        u, v = (np.asarray(x, float) - mid[0]) / half, (np.asarray(y, float) - mid[1]) / half
        r = np.hypot(u, v)  # (beyond the patches it does not run away)
        s = np.where(r > 1.15, 1.15 / np.maximum(r, 1e-9), 1.0)
        u, v = u * s, v * s
        return np.stack([u**i * v**j for i, j in powers], axis=-1)

    def fit(on):
        b, c = basis(*at[on].T), None
        ww = w[on].copy()
        hold = np.diag([0.0] + [0.002 * ww.sum()] * (len(powers) - 1))
        for _ in range(8):
            c = np.linalg.solve(b.T @ (b * ww[:, None]) + hold, b.T @ (res[on] * ww[:, None]))
            d = np.hypot(*(res[on] - b @ c).T)
            ww = w[on] / (1 + (d / max(1e-6, 1.5 * np.median(d))) ** 2)
        return c
    part = np.random.default_rng(0).integers(0, 4, len(at))
    before, after = [], []
    for k in range(4):
        c = fit(part != k)
        t = part == k
        before.append(np.hypot(*res[t].T))
        after.append(np.hypot(*(res[t] - basis(*at[t].T) @ c).T))
    if np.median(np.concatenate(after)) > 0.93 * np.median(np.concatenate(before)):
        return None
    c = fit(np.ones(len(at), bool))
    return lambda x, y: tuple(np.moveaxis(basis(x, y) @ c, -1, 0))


def _missing_by_map(tiles, looks, placing: Placing, maps, frame, when: float, scale: float, out: OnMap) -> None:
    """Tiles that nothing ties to the others, each found on the map by itself."""
    from planetary_imager.lunar.solver import solve
    for k, p in enumerate(placing.places):
        if placing.how[k] == "craters":
            continue
        v = looks[k]
        q = min(1.0, 900 / max(v.size))
        small = cv2.resize(v.lum, None, fx=q, fy=q, interpolation=cv2.INTER_AREA) if q < 1 else v.lum
        kx, ky = small.shape[1] / v.size[0], small.shape[0] / v.size[1]
        own = p.matrix[:, :2] if p is not None else np.eye(2)
        s = solve(small, frame.view, maps, frame.px_to_sky @ own @ np.diag([1 / kx, 1 / ky]))
        if not s.ok:
            continue
        lin = np.linalg.inv(frame.px_to_sky) @ s.frame.px_to_sky @ np.diag([kx, ky])
        lin /= math.sqrt(abs(np.linalg.det(lin)))
        c = (np.asarray(s.frame.centre) + 0.5) / (kx, ky) - 0.5
        placing.places[k] = Place(np.hstack([lin, (np.asarray(frame.centre) - lin @ c)[:, None]]), v.size)
        placing.how[k] = "map"


def frame_to_json(frame) -> dict:
    v = frame.view
    return {"when": v.when.timestamp(), "px_to_sky": np.asarray(frame.px_to_sky).tolist(), "centre": list(frame.centre),
            **{k: getattr(v, k) for k in ("l", "b", "p", "sun_l", "sun_b", "radius_arcsec", "distance_km", "ra", "dec",
                                          "phase_angle", "illuminated",
                                          "bright_limb_pa", "topocentric", "waxing")}}


def frame_from_json(d: dict):
    from planetary_imager.lunar.ephemeris import MoonView
    from planetary_imager.lunar.frame import MoonFrame
    v = {k: x for k, x in d.items() if k not in ("when", "px_to_sky", "centre")}
    return MoonFrame(MoonView(when=datetime.fromtimestamp(d["when"], timezone.utc), **v), np.array(d["px_to_sky"]),
                     tuple(d["centre"]))


def moon_frame(stack):
    """The MoonFrame of a stack or mosaic that was found on the map before; else None."""
    d = stack.info.get("moon")
    return frame_from_json(d) if d else None


def find_on_map(stack, job: Job | None = None):
    """The same for a single stack of the Moon: finds it on the map and remembers it in stack.info["moon"]. None: no maps, or
    not found."""
    f = moon_frame(stack)
    if f is not None:
        return f
    maps = moon_maps()
    if maps is None:
        return None
    from .place import look_at
    h, w = stack.weight.shape
    p = Placing([Place(np.array([[1.0, 0, 0], [0, 1, 0]]), (w, h))], 0, [], 0.0, ["craters"])
    r = straighten([stack], [look_at(stack)], p, maps, job)
    if r.frame is not None:
        stack.info["moon"] = frame_to_json(r.frame)
    return r.frame

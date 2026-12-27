"""Geometry and turning: every sign and convention checked against the imager's own renderer, with numbers."""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
from planetary_imager.bodies import render as imager_render

from planetary_stacker.geometry import simulate as sim
from planetary_stacker.geometry.derotate import (blend, derotate, derotate_if_it_helps, helped, measure_detail, seen_weight,
                                                 source_positions, turn, view_of)
from planetary_stacker.geometry.frames import FieldRotation, FrameGeometry, geometry_for
from planetary_stacker.geometry.limb import fit_limb_model, flatten, shading
from planetary_stacker.geometry.planet import PlanetView, north_deg_for, outline_for, pole_deg_for
from planetary_stacker.geometry.winds import Rotation
from planetary_stacker.model import Outline

T0 = sim.utc(2024, 10, 29, 6, 25)
SHAPE = (200, 210)


def _outline(body="jupiter", radius=80.0, north=33.0, mirrored=False, centre=(105.3, 99.6)):
    arcsec = {"jupiter": 22.6, "saturn": 9.2, "mars": 4.5}[body]
    return outline_for(body, T0, arcsec / radius, north, mirrored, centre)


def _rms(a, b, mask):
    return float(np.sqrt(((a - b)[mask] ** 2).mean()))


# ------------------------------------------------------------------------------------------------ planet.py
def test_ephemeris_values_and_light_time():
    v = PlanetView.for_time("jupiter", T0)
    cm = v.central_meridians()
    # JPL Horizons, Jupiter seen from the Earth's centre, 2024-10-29 06:25 UTC: the imager is checked against it to a few
    # hundredths of a degree; here only that the three systems are told apart and move at their own speeds
    later = PlanetView.for_time("jupiter", T0 + 600).central_meridians()
    for name, rate in (("I", 877.90), ("II", 870.27), ("III", 870.536)):
        moved = (later[name] - cm[name]) % 360.0
        assert moved == pytest.approx(rate * 600 / 86400, abs=0.01)  # (the Earth moves too: a little off the sidereal rate)
    assert 30 * 60 < v.bv.light_time_s < 55 * 60  # what is seen left Jupiter 33 to 54 minutes earlier
    assert abs(v.tilt) < 4.0 and 0.93 < v.ratio < 0.94
    assert PlanetView.for_time("jupiter", T0, system="II").central_meridian == pytest.approx(cm["II"])


@pytest.mark.parametrize("body", ["jupiter", "saturn", "mars"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_mapping_agrees_with_the_imagers_renderer(body, mirrored):
    """Our longitude, latitude and light at every pixel, used to colour the globe from the imager's map, must give the
    picture the imager draws: wrong signs, a mirrored picture or planetocentric latitudes would all show."""
    o = _outline(body, mirrored=mirrored)
    v = PlanetView.for_time(body, T0, o, system="II" if body == "jupiter" else None)
    img = imager_render.render(v.bv, v.px_to_sky(), (o.cx, o.cy), SHAPE)[..., ::-1]
    xs, ys = v.grid(SHAPE)
    lon, lat = v.lonlat(xs, ys)
    mu, mu0 = v.cosines(xs, ys)
    tex, _ = imager_render.texture_for(v.bv, 91.0)
    th, tw = tex.shape[:2]
    mx = ((np.nan_to_num(lon) % 360) * (tw / 360) - 0.5).astype(np.float32)
    my = ((90 - np.nan_to_num(lat)) * (th / 180) - 0.5).astype(np.float32)
    col = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., ::-1]
    k = imager_render._MINNAERT[body]
    with np.errstate(invalid="ignore"):
        light = np.where(mu0 > 0, np.maximum(mu0, 1e-6) ** k * np.maximum(mu, 0.02) ** (k - 1), 0)
        inside = np.nan_to_num(mu) > 0.15
    if body == "saturn":
        inside &= np.abs(np.nan_to_num(lat)) > 45  # (clear of the rings and their shadow)
    assert inside.sum() > 500
    assert np.abs(np.nan_to_num(col * light[..., None]) - img)[inside].max() < 2e-3


@pytest.mark.parametrize("body", ["jupiter", "saturn", "mars", "venus"])
def test_round_trip_pixel_to_place_and_back(body):
    o = Outline(105.3, 99.6, 80.0, 1.0, 217.0, True)
    v = PlanetView.for_time(body, T0, o, system="I" if body == "jupiter" else None)
    xs, ys = v.grid(SHAPE)
    lon, lat = v.lonlat(xs, ys)
    on = np.isfinite(lon)
    assert 0.9 < on.sum() / (math.pi * 80 * 80 * v.ratio) < 1.02
    x, y, mu = v.pixel(lon[on], lat[on])
    assert np.abs(x - xs[on]).max() < 1e-8 and np.abs(y - ys[on]).max() < 1e-8
    assert (mu > 0).all()
    # the far side: the same place half a turn on is hidden
    _, _, mu_back = v.pixel(lon[on] + 180.0, -lat[on])
    assert (mu_back < 0).all()


def test_latitudes_are_planetographic():
    v = PlanetView.for_time("jupiter", T0)
    pts = v.points_of_lonlat(v.central_meridian, 45.0)
    centric = math.degrees(math.asin(pts[2] / np.linalg.norm(pts)))
    f = v.body.flattening
    assert centric == pytest.approx(math.degrees(math.atan((1 - f) ** 2 * math.tan(math.radians(45.0)))), abs=1e-9)
    assert 45.0 - centric > 3.5  # Jupiter: nearly four degrees apart at mid latitudes
    _, lat = v.lonlat_of_points(pts)
    assert lat == pytest.approx(45.0, abs=1e-9)


def test_directions_on_the_picture():
    """North up and not mirrored: east is left, and a prograde planet's clouds move from the left (east) to the right."""
    o = outline_for("jupiter", T0, 0.2, north_deg=0.0, mirrored=False, centre=(100.0, 100.0))
    v = PlanetView.for_time("jupiter", T0, o, system="II")
    x, y = v.sky_to_pixel(0.5, 0.0)  # half a radius east
    assert x < 100.0 and abs(y - 100.0) < 1e-9
    x, y = v.sky_to_pixel(0.0, 0.5)  # north
    assert y < 100.0
    cm = v.central_meridian
    x0, _, _ = v.pixel(cm, 0.0)
    later = v.at(T0 + 600)
    x1, _, _ = later.pixel(cm, 0.0)  # the same clouds ten minutes later
    assert x1 > x0 + 5  # moved toward the west limb (the right)
    xm, _, _ = PlanetView.for_time("jupiter", T0 + 600, replace(o, mirrored=True), system="II").pixel(cm, 0.0)
    assert xm < x0 - 5  # mirrored: the other way
    # west longitudes: the longitude at the centre grows with time
    assert (later.central_meridian - cm) % 360 == pytest.approx(870.27 * 600 / 86400, abs=0.01)
    # the pole on the picture, both ways
    for mir in (False, True):
        pole = pole_deg_for(v.bv, 20.0, mir)
        assert north_deg_for(v.bv, pole, mir) == pytest.approx(20.0)
    assert v.north_deg == pytest.approx(0.0, abs=1e-9) or v.north_deg == pytest.approx(360.0, abs=1e-9)


def test_limb_and_terminator_lines():
    o = _outline("mars", radius=80.0)
    v = PlanetView.for_time("mars", T0, o)
    lx, ly = v.limb(180)
    _, _, rho = v.body_points(lx, ly)
    assert np.abs(rho - 1.0).max() < 1e-6
    tx, ty = v.terminator(360)
    assert 150 < len(tx) < 210  # about half of the circle is on our side
    mu, mu0 = v.cosines(tx, ty, clamp=True)
    assert np.abs(mu0).max() < 0.03 and (mu > -1e-9).all()
    # the terminator is on the side away from the Sun
    s = math.radians(v.sun_deg)
    away = (tx - o.cx) * math.sin(s) - (ty - o.cy) * math.cos(s)
    assert np.median(away) < 0
    assert v.phase_angle > 30  # Mars in October 2024: a clear phase


# ------------------------------------------------------------------------------------------------ limb.py
def test_limb_model_finds_the_renderers_darkening():
    for body in ("jupiter", "mars"):
        img, v = sim.picture(body, T0, _outline(body), SHAPE, blur=1.5)
        m = fit_limb_model(img, v)
        assert np.allclose(m.k, imager_render._MINNAERT[body], atol=0.04), (body, m.k)
        assert m.blur == pytest.approx(1.5, abs=0.3)


def test_flatten_is_exact():
    img, v = sim.picture("jupiter", T0, _outline(), SHAPE)
    shade = shading(v, SHAPE, 0.88, 1.5)
    flat, rest = flatten(img[..., 1], shade, 0.0)
    assert np.abs(flat * shade + rest - img[..., 1]).max() < 1e-6
    xs, ys = v.grid(SHAPE)
    _, _, rho = v.body_points(xs, ys)
    assert np.abs(rest[rho < 0.9]).max() < 0.05 * img.max()  # inside, nearly all of the picture is in `flat`


# ------------------------------------------------------------------------------------------------ turning
@pytest.mark.parametrize("body,minutes,gain", [("jupiter", 20, 6.0), ("jupiter", -7, 6.0), ("mars", 40, 2.5)])
@pytest.mark.parametrize("mirrored", [False, True])
def test_turning_a_rendered_planet_gives_the_later_render(body, minutes, gain, mirrored):
    o = _outline(body, mirrored=mirrored)
    a, va = sim.picture(body, T0, o, SHAPE)
    b, _ = sim.picture(body, T0 + 60 * minutes, o, SHAPE)
    vb = va.at(T0 + 60 * minutes)
    out, w = turn(a, va, vb)
    seen = w > 0.3
    assert seen.sum() > 5000
    assert _rms(a, b, seen) > gain * _rms(out, b, seen)  # jupiter, 20 minutes: 0.030 before, 0.003 after
    xs, ys = vb.grid(SHAPE)
    _, _, rho = vb.body_points(xs, ys)
    band = (rho > 0.9) & (rho < 1.1)
    plain, _ = turn(a, va, vb, limb=False)
    assert _rms(out, b, band) < 0.5 * _rms(plain, b, band)  # the limb stays clean only with the light taken out first
    assert _rms(out, b, band) < 0.012


def test_turning_by_nothing_changes_nothing():
    a, va = sim.picture("jupiter", T0, _outline(), SHAPE)
    out, w = turn(a, va, va)
    assert np.abs(out - a).max() < 2e-3
    assert w.max() <= 1.0 and w[100, 105] > 0.9


def test_turning_there_and_back_and_onto_another_picture():
    """Another centre, size, direction and mirroring: still one resampling, and the same planet."""
    o = _outline()
    a, va = sim.picture("jupiter", T0, o, SHAPE)
    o2 = replace(outline_for("jupiter", T0 + 900, 22.6 / 70.0, 250.0, True, (98.0, 104.0)))
    b, vb = sim.picture("jupiter", T0 + 900, o2, SHAPE)
    out, w = turn(a, va, vb)
    assert _rms(out, b, w > 0.3) < 0.006
    back, w2 = turn(out, vb, va)
    xs, ys = va.grid(SHAPE)
    _, _, rho = va.body_points(xs, ys)
    assert _rms(back, a, rho < 0.6) < 0.006  # twice resampled: a little softer, nothing else


def test_blend_of_two_neighbours():
    o = _outline()
    a, va = sim.picture("jupiter", T0, o, SHAPE)
    b, vb = sim.picture("jupiter", T0 + 1200, o, SHAPE)
    mid, vm = sim.picture("jupiter", T0 + 600, o, SHAPE)
    ia, wa = turn(a, va, vm)
    ib, wb = turn(b, vb, vm)
    between = blend(ia, wa, ib, wb, 0.5)
    xs, ys = vm.grid(SHAPE)
    _, _, rho = vm.body_points(xs, ys)
    disk = rho < 1.05
    assert _rms(between, mid, disk) < 0.004
    assert _rms((a + b) / 2, mid, disk) > 4 * _rms(between, mid, disk)  # fading from one to the other is far worse
    assert np.abs(blend(ia, wa, ib, wb, 0.0) - ia).max() < 1e-6


def test_weight_falls_to_nothing_at_the_limb():
    w = seen_weight(np.array([1.0, 0.5, 0.05, 0.0, -0.3], np.float32), 100.0, 1.5)
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(0.5) and w[2] == 0.0 and w[3] == 0.0 and w[4] == 0.0


# ------------------------------------------------------------------------------------------------ derotation
def _twenty_minutes(noise=0.01, n=6, body="jupiter", **kw):
    o = _outline(body)
    return [sim.stack(body, T0 + 240.0 * i, o, SHAPE, noise=noise, seed=i, **kw) for i in range(n)]


def test_twenty_minutes_come_out_as_sharp_as_two_with_less_noise():
    """The goal of the milestone, on simulated Jupiter."""
    stacks = _twenty_minutes()
    res = derotate(stacks, moons=False)
    assert res.time == pytest.approx(T0 + 600.0)
    truth, v = sim.picture("jupiter", res.time, stacks[0].outline, SHAPE)
    truth = truth + 0.02
    xs, ys = v.grid(SHAPE)
    _, _, rho = v.body_points(xs, ys)
    inside, limb, sky = rho < 0.8, (rho > 0.93) & (rho < 1.07), (rho > 1.1) & (rho < 1.3)
    nearest, _ = sim.picture("jupiter", stacks[2].time, stacks[0].outline, SHAPE)
    single = _rms(stacks[2].image, nearest + 0.02, inside)  # the noise of one stack
    assert single == pytest.approx(0.01, rel=0.1)
    assert _rms(res.image, truth, inside) < single / 2.0  # six stacks: 2.4 times less in theory
    assert _rms(res.image, truth, limb) < single / 1.7  # a clean limb: no seam, no dark edge
    assert _rms(res.image, truth, sky) < single / 2.0
    plain = np.mean([s.image for s in stacks], axis=0)
    assert _rms(plain, truth, inside) > 2 * _rms(res.image, truth, inside)  # adding up without turning smears

    def fine(x):
        x = x.mean(axis=2)
        return (cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 3.0))[inside]

    kept = float((fine(res.image) * fine(truth)).sum() / (fine(truth) ** 2).sum())
    assert 0.95 < kept < 1.05  # as sharp as the truth blurred like one stack
    lost = float((fine(plain) * fine(truth)).sum() / (fine(truth) ** 2).sum())
    assert lost < kept - 0.02
    # the halves went through apart from each other: their difference is noise only
    assert _rms(res.half_a, res.half_b, inside) == pytest.approx(2 * 0.01 / math.sqrt(6), rel=0.35)
    h = res.info["derotation"]["helped"]
    assert h["helped"] and h["noise_ratio"] < 0.6 and h["detail_kept"] > 0.95
    assert res.frames_used == 600 and res.weight[100, 105] == pytest.approx(600, rel=0.02)
    assert max(s["largest_move_px"] for s in res.info["derotation"]["stacks"]) > 5


def test_derotation_says_when_it_did_not_help():
    stacks = _twenty_minutes(n=4)
    wrong = [replace(s, outline=replace(s.outline, mirrored=True, pole_deg=pole_deg_for(view_of(s).bv, 33.0, True)))
             for s in stacks]
    res = derotate(wrong, moons=False)  # turned the wrong way: the detail is smeared twice as far
    h = helped(res, wrong)
    assert not h.helped and h.detail_kept < 0.9 and "did not help" in h.sentence
    best, h2 = derotate_if_it_helps(wrong, moons=False)
    assert best.image is wrong[h2.best_single].image
    good, h3 = derotate_if_it_helps(stacks, moons=False)
    assert h3.helped and good.frames_used == 400 and "helped" in h3.sentence


def test_quality_weights_and_exposure():
    o = _outline()
    good = sim.stack("jupiter", T0, o, SHAPE, noise=0.005, seed=1)
    bad = sim.stack("jupiter", T0 + 300, o, SHAPE, blur=3.0, noise=0.02, seed=2)
    dim = sim.stack("jupiter", T0 + 600, o, SHAPE, noise=0.005, seed=3)
    for n in ("image", "half_a", "half_b"):  # thin cloud: half the light
        setattr(dim, n, (getattr(dim, n) - 0.02) * 0.5 + 0.02)
    dg, db = measure_detail(good.half_a, good.half_b, view_of(good), 0.02), measure_detail(bad.half_a, bad.half_b, view_of(bad),
                                                                                           0.02)
    assert dg.quality > 5 * db.quality and dg.period_px < db.period_px
    res = derotate([good, bad, dim], time=T0, moons=False)
    w = [s["weight"] for s in res.info["derotation"]["stacks"]]
    assert w[0] > w[2] > w[1] and w[1] < 0.1
    assert res.info["derotation"]["stacks"][2]["gain"] == pytest.approx(2.0, rel=0.03)
    truth, v = sim.picture("jupiter", T0, o, SHAPE)
    xs, ys = v.grid(SHAPE)
    _, _, rho = v.body_points(xs, ys)
    assert _rms(res.image, truth + 0.02, rho < 0.8) < 0.006  # the dim stack was brought to the brightness of the others


def test_mono_stacks_derotate_too():
    stacks = _twenty_minutes(n=3, mono=True)
    res = derotate(stacks, moons=False)
    assert res.image.ndim == 2 and res.info["derotation"]["helped"]["helped"]


# ------------------------------------------------------------------------------------------------ winds
def test_winds_and_systems():
    rigid = Rotation.rigid("jupiter")
    assert rigid.name == "System II" and float(rigid.drift(0.0)) == pytest.approx(870.536 - 870.27)
    systems = Rotation.systems("jupiter")
    assert float(systems.drift(0.0)) == pytest.approx(870.536 - 877.90) and float(systems.drift(30.0)) == pytest.approx(0.266)
    winds = Rotation.winds("jupiter")
    # an eastward wind makes west longitudes shrink; 100 m/s at the equator is 6.9 degrees a day
    assert float(winds.wind_to_drift(100.0, 0.0)) == pytest.approx(-math.degrees(100 * 86.4 / 71492), rel=1e-6)
    # the equatorial jet is close to System I (which was defined by it): within 20 m/s
    eq = float(winds.drift(5.0))
    assert abs(eq - float(systems.drift(5.0))) < 1.5
    # the North Temperate Belt jet: the fastest clouds on the planet, about 0.003 arcsec a minute
    km = winds.moved_km(23.8, 60.0)
    assert 7.0 < km < 11.0
    assert Rotation.winds("mars").uniform and Rotation.of("jupiter", "III").base == 0.0
    # half an hour of winds moves the fast jet by about a third of a percent of the radius against System II
    o = _outline(radius=200.0, north=0.0, centre=(250.0, 250.0))
    v = PlanetView.for_time("jupiter", T0, o, system="II")
    x, y, _ = v.pixel(v.central_meridian, 23.8)
    a = source_positions(v.at(T0 + 1800), v, x, y, Rotation.winds("jupiter"))
    b = source_positions(v.at(T0 + 1800), v, x, y, Rotation.rigid("jupiter"))
    assert 0.3 < float(a[0] - b[0]) < 1.2  # px on a 400 px disk, eastward wind: further right (west is right here)... see below
    assert abs(float(a[1] - b[1])) < 0.2


# ------------------------------------------------------------------------------------------------ frames
def test_frame_displacement_matches_the_renderer():
    """Where the stack's picture has a cloud, a frame four minutes later has it displaced: a frame rendered for that time,
    read at the displaced places, must look like the picture of the stack's time."""
    o = _outline()
    stack_img, v = sim.picture("jupiter", T0, o, SHAPE)
    frame, _ = sim.picture("jupiter", T0 + 240, o, SHAPE)
    geo = FrameGeometry(v, T0)
    xs, ys = v.grid(SHAPE)
    dx, dy, w = geo.displacement(T0 + 240, xs, ys)
    warped = cv2.remap(frame, (xs + dx).astype(np.float32), (ys + dy).astype(np.float32), cv2.INTER_CUBIC)
    _, _, rho = v.body_points(xs, ys)
    inside = rho < 0.85
    # the warp moves the limb darkening along with the clouds; `light` puts it right
    assert _rms(warped, stack_img, inside) > 2 * _rms(warped * geo.light(T0 + 240, xs, ys, 0.88)[..., None], stack_img, inside)
    warped = warped * geo.light(T0 + 240, xs, ys, 0.88)[..., None]
    assert _rms(frame, stack_img, inside) > 4 * _rms(warped, stack_img, inside)
    # ... and without it the error of a frame as much earlier is the opposite: in a stack around its middle time it cancels
    early, _ = sim.picture("jupiter", T0 - 240, o, SHAPE)
    ex, ey, _ = geo.displacement(T0 - 240, xs, ys)
    pair = 0.5 * (cv2.remap(frame, (xs + dx).astype(np.float32), (ys + dy).astype(np.float32), cv2.INTER_CUBIC)
                  + cv2.remap(early, (xs + ex).astype(np.float32), (ys + ey).astype(np.float32), cv2.INTER_CUBIC))
    assert _rms(pair, stack_img, inside) < 0.003
    assert float(np.hypot(dx, dy)[inside].max()) == pytest.approx(geo.largest_move(T0, T0 + 240), rel=0.05)
    assert 3.0 < geo.largest_move(T0, T0 + 240) < 4.0  # 2.4 degrees of 80 px
    assert np.abs(dx[rho > 1.05]).max() < 1e-3 and (w[rho > 1.05] == 1.0).all()  # the sky does not move
    # at the stack's own time nothing moves and everything counts
    dx0, dy0, w0 = geo.displacement(T0, xs, ys)
    assert np.abs(dx0).max() < 1e-6 and np.abs(dy0).max() < 1e-6 and w0.min() > 0.99
    # a spot at the limb that turns out of sight counts for nothing in a much later frame
    x_edge, y_edge, _ = v.pixel(v.central_meridian - 75.0, 0.0)  # near the limb that is about to turn away
    for sign in (-1, 1):
        _, _, wl = geo.displacement(T0 + sign * 3600, x_edge, y_edge)
        if float(wl) == 0.0:
            break
    else:
        raise AssertionError("no frame lost sight of a spot at the limb")
    vx, vy = geo.velocity(o.cx, o.cy)
    assert math.hypot(float(vx), float(vy)) * 240 == pytest.approx(geo.largest_move(T0, T0 + 240), rel=0.02)


def test_field_rotation():
    # as the imager writes it: north at the first and at the last frame
    f = FieldRotation(1000.0, 350.0, 1600.0, 10.0)
    assert f.north_deg(1300.0) == pytest.approx(0.0) and f.turned(1600.0, 1000.0) == pytest.approx(20.0) and f.turns
    # a meridian flip
    flip = FieldRotation(0.0, 30.0, flips=(500.0,))
    assert flip.north_deg(400.0) == pytest.approx(30.0) and flip.north_deg(600.0) == pytest.approx(210.0)
    # worked out for a site: on the meridian in the south the field turns fastest, clockwise on an unmirrored picture
    v = PlanetView.for_time("jupiter", T0)
    from planetary_imager.lunar.ephemeris import gmst_hours, julian_day
    from planetary_stacker.geometry.planet import as_datetime
    lon = v.bv.ra - gmst_hours(julian_day(as_datetime(T0))) * 15.0  # the place where Jupiter is on the meridian now
    alt = FieldRotation.altaz(50.0, lon, v.bv.ra, v.bv.dec, T0, 0.0)
    rate = alt.turned(T0 + 600, T0) / 600 * 3600  # degrees an hour
    from planetary_imager.control.field import field_rotation_rate
    assert rate == pytest.approx(field_rotation_rate(0.0, v.bv.dec, 50.0), rel=0.02) and rate > 10
    assert FieldRotation.altaz(50.0, lon, v.bv.ra, v.bv.dec, T0, 0.0,
                               mirrored=True).turned(T0 + 600, T0) == pytest.approx(-rate / 6, rel=0.02)
    # in the displacement: the sky turns about the disk's centre
    o = _outline()
    geo = FrameGeometry(PlanetView.for_time("jupiter", T0, o), T0, FieldRotation(T0, 33.0, T0 + 600, 43.0))
    dx, dy, w = geo.displacement(T0 + 600, o.cx, o.cy - 150.0)  # a point on the sky above the planet
    assert float(dx) == pytest.approx(150 * math.sin(math.radians(10)), abs=0.01)  # turned clockwise: to the right
    assert float(dy) == pytest.approx(150 * (1 - math.cos(math.radians(10))), abs=0.01) and float(w) == 1.0
    frame, _ = sim.picture("jupiter", T0 + 600, replace(o, pole_deg=o.pole_deg + 10.0), SHAPE)
    stack_img, v = sim.picture("jupiter", T0, o, SHAPE)
    xs, ys = v.grid(SHAPE)
    dx, dy, _ = geo.displacement(T0 + 600, xs, ys)
    warped = cv2.remap(frame, (xs + dx).astype(np.float32), (ys + dy).astype(np.float32), cv2.INTER_CUBIC)
    warped = warped * geo.light(T0 + 600, xs, ys, 0.88)[..., None]
    _, _, rho = v.body_points(xs, ys)
    assert _rms(warped, stack_img, rho < 0.85) < 0.006 < 0.03 < _rms(frame, stack_img, rho < 0.85)


def test_geometry_for_a_recording():
    class Rec:
        def __init__(self, meta, times):
            self.meta, self.times = meta, times

    s = sim.stack("jupiter", T0, _outline(), SHAPE)
    from planetary_stacker.model import Meta
    m = Meta()
    m.put("north_deg", 33.0, "imager")
    m.put("north_end_deg", 35.0, "imager")
    m.put("mount", "altaz", "imager")
    times = np.linspace(T0 - 90, T0 + 90, 100)
    geo, notes = geometry_for(s, Rec(m, times))
    assert geo is not None and geo.field_rotation is not None and geo.field_rotation.turned(T0 + 90,
                                                                                            T0 - 90) == pytest.approx(2.0)
    assert any("turned by" in n for n in notes)
    s.info["outline"] = {"turn_known": False}
    geo, notes = geometry_for(s, Rec(m, times))
    assert geo is None and "not known" in notes[0]
    moon = sim.stack("jupiter", T0, _outline(), SHAPE)
    moon.meta.put("object", "moon", "typed in")
    assert geometry_for(moon, Rec(Meta(), times)) == (None, [])


def test_unequal_stacks_come_out_as_sharp_as_the_best_and_lie_on_each_other():
    """Stacks of one night differ in sharpness, and their fitted centres by a few tenths of a pixel."""
    o = _outline()
    blurs = (1.5, 2.2, 3.0, 2.6)
    off = ((0.0, 0.0), (0.3, -0.2), (-0.25, 0.15), (0.1, 0.3))  # by how much each outline is wrong
    stacks = []
    for i, (b, d) in enumerate(zip(blurs, off)):
        s = sim.stack("jupiter", T0 + 90.0 * i, o, SHAPE, blur=b, noise=0.004, seed=20 + i, moons=False)
        stacks.append(replace(s, outline=replace(o, cx=o.cx + d[0], cy=o.cy + d[1])))
    res = derotate(stacks, moons=False)
    info = res.info["derotation"]
    found = np.array([p["shift_px"] for p in info["stacks"]])
    # the turned disks were laid on each other: what is left of the outlines' errors is the same for all
    left = np.array(off) + found
    assert np.abs(left - left.mean(axis=0)).max() < 0.1
    h = helped(res, stacks)
    assert h.helped and h.best_single == 0
    assert 0.93 < h.detail_kept < 1.1 and h.noise_ratio < 0.85  # as sharp as the sharpest, with less noise
    plain = derotate(stacks, moons=False, equalise=False, register=False)
    hp = helped(plain, stacks)
    assert hp.detail_kept < 0.9  # a weighted mean alone is softer
    assert info["equalised"] and not plain.info["derotation"]["equalised"]
    # the lift does not hide stacks that do not fit: `fit` is judged before it
    assert h.fit > 0.9


def test_stacks_that_do_not_belong_together_are_refused():
    """Another planet, another year or the planet's other side: said in plain words, nothing is joined."""
    o = _outline()
    a = sim.stack("jupiter", T0, o, SHAPE, seed=1)
    years_later = sim.stack("jupiter", T0 + 4 * 365 * 86400.0, o, SHAPE, seed=2)
    years_later.meta.pop("object")  # (as a recording of another program: no object written)
    with pytest.raises(ValueError, match="do not belong together.*years apart"):
        derotate([a, years_later], moons=False)
    other_side = sim.stack("jupiter", T0 + 6 * 3600.0, o, SHAPE, seed=3)
    with pytest.raises(ValueError, match="6.0 hours apart.*turns half round in 5.0 hours"):
        derotate([a, other_side], moons=False)
    with pytest.raises(ValueError, match="do not belong together"):
        derotate([a], time=T0 + 86400.0, moons=False)
    saturn = sim.stack("saturn", T0 + 300.0, _outline("saturn"), SHAPE, seed=4)
    with pytest.raises(ValueError, match="different objects .jupiter, saturn."):
        derotate([a, saturn], moons=False)
    mars = [sim.stack("mars", T0 + k * 13 * 3600.0, _outline("mars"), SHAPE, seed=k) for k in range(2)]
    with pytest.raises(ValueError, match="13.0 hours apart, and they are of different nights"):
        derotate(mars, moons=False)


def test_result_drawn_on_another_picture_has_that_pictures_scale():
    big, small = _outline(radius=80.0), _outline(radius=60.0, centre=(80.0, 70.0))
    stacks = [sim.stack("jupiter", T0 + 240.0 * i, big, SHAPE, seed=i) for i in range(2)]
    onto = sim.stack("jupiter", T0 + 120.0, small, (150, 160), seed=5)
    for s, o in zip(stacks + [onto], (big, big, small)):
        s.scale = PlanetView.for_time("jupiter", s.time, o).scale
    res = derotate(stacks, time=onto.time, moons=False, onto=onto)
    assert res.image.shape[:2] == (150, 160) and res.outline.radius == pytest.approx(small.radius, rel=1e-3)
    assert res.scale == pytest.approx(view_of(res).scale, rel=1e-3)  # (it was that of the larger stacks: a third off)

"""Moons and shadows, Saturn's rings, colours from filters, maps and globes, and the comparison with other programs."""
from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
from planetary_imager.bodies.moons import events

from planetary_stacker.geometry import simulate as sim
from planetary_stacker.geometry.compare import compare_pictures, compare_values, export_for_winjupos, our_values, winjupos_name
from planetary_stacker.geometry.derotate import helped, derotate, turn
from planetary_stacker.geometry.maps import globe, make_map, polar_map, to_map
from planetary_stacker.geometry.mono import combine_filters, filter_of
from planetary_stacker.geometry.moons import find_on_picture, moon_mask, moons_at
from planetary_stacker.geometry.planet import PlanetView, as_datetime, outline_for
from planetary_stacker.geometry.saturn import RING_OUTER, ring_layer, rings, static_mask

T0 = sim.utc(2024, 10, 29, 6, 25)


def _rms(a, b, mask):
    return float(np.sqrt(((a - b)[mask] ** 2).mean()))


# ------------------------------------------------------------------------------------------------ moons
def _shadow_transit() -> tuple[float, str]:
    """A time when a moon's shadow is well on Jupiter's disk, found with the imager's own events."""
    ev = events(as_datetime(T0), hours=48.0)
    start = next(e for e in ev if e.what == "shadow transit starts")
    end = next(e for e in ev if e.what == "shadow transit ends" and e.moon == start.moon and e.when > start.when)
    return 0.5 * (start.when.timestamp() + end.when.timestamp()), start.moon


def test_moons_are_where_the_renderer_draws_them():
    t, moon = _shadow_transit()
    shape = (240, 420)
    o = outline_for("jupiter", t, 22.6 / 70.0, 20.0, False, (210.0, 120.0))
    img, v = sim.picture("jupiter", t, o, shape, blur=1.2, moons=True)
    places = moons_at(v)
    shadow = next(p for p in places if p.kind == "shadow" and p.name == moon)
    assert shadow.on_disk and v.body_points(shadow.x, shadow.y)[2] < 0.95
    found, stands = find_on_picture(img, shadow, v, 1.2)
    assert found is not None and stands > 1.15 and math.hypot(found.x - shadow.x, found.y - shadow.y) < 0.7
    # the darkest place near there is the shadow
    lum = img.mean(axis=2)
    assert lum[int(round(found.y)),
               int(round(found.x))] < 0.5 * np.median(lum[int(o.cy) - 5:int(o.cy) + 5, int(o.cx) - 5:int(o.cx) + 5])
    mask = moon_mask(v, shape, 1.2, places)
    # a wider field: the moons beside the planet
    wide = outline_for("jupiter", t, 22.6 / 25.0, 20.0, True, (300.0, 150.0))
    img2, v2 = sim.picture("jupiter", t, wide, (300, 600), blur=1.0, moons=True)
    outside = [p for p in moons_at(v2) if p.kind == "moon" and p.visible and not p.on_disk and 40 < p.x < 560
               and 40 < p.y < 260]
    assert outside
    for p in outside:
        f, stands = find_on_picture(img2, p, v2, 1.0)
        assert f is not None and stands > 3 and math.hypot(f.x - p.x, f.y - p.y) < 0.7, p.name
    assert mask[int(round(shadow.y)), int(round(shadow.x))] > 0.99 and mask[5, 5] == 0.0


def test_shadow_keeps_its_own_path_when_stacks_are_turned():
    """A shadow crosses Jupiter in a couple of hours; the clouds under it take five hours for the same way. Turned with the
    clouds, the shadows of five stacks would lie in five places. They must come out as one, where it was at the result's
    moment, and the clouds must be clean where it was before and after."""
    t, moon = _shadow_transit()
    shape = (170, 180)
    o = outline_for("jupiter", t, 22.6 / 70.0, 20.0, False, (90.0, 85.0))
    stacks = [sim.stack("jupiter", t + 300.0 * (i - 2), o, shape, blur=1.2, noise=0.004, seed=i, moons=True) for i in range(5)]
    truth, v = sim.picture("jupiter", t, o, shape, blur=1.2, moons=True)
    truth = truth + 0.02
    now = next(p for p in moons_at(v) if p.kind == "shadow" and p.name == moon)
    first = next(p for p in moons_at(v.at(stacks[0].time)) if p.kind == "shadow" and p.name == moon)
    assert math.hypot(now.x - first.x, now.y - first.y) > 4.0  # it moved, on the picture
    with_moons = derotate(stacks, time=t, moons=True)
    without = derotate(stacks, time=t, moons=False)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    near = np.zeros(shape, bool)
    for s in stacks:  # every place the shadow was in during the 20 minutes, in the clouds' own frame and on the picture
        p = next(q for q in moons_at(v.at(s.time)) if q.kind == "shadow" and q.name == moon)
        near |= np.hypot(xx - p.x, yy - p.y) < 14
    assert _rms(with_moons.image, truth, near) < 0.5 * _rms(without.image, truth, near)
    assert _rms(with_moons.image, truth, near) < 0.012
    # the shadow is as dark as in one picture, not five grey ones
    spot = np.hypot(xx - now.x, yy - now.y) < 1.5
    assert with_moons.image[spot].mean() < truth[spot].mean() + 0.03 < without.image[spot].mean()
    assert f"{moon} shadow" in with_moons.info["moons"]
    assert helped(with_moons, stacks).helped  # (a shadow that moves on its own is no sign of wrong turning)
    far = ~near & (v.body_points(xx, yy)[2] < 0.8)
    assert _rms(with_moons.image, truth, far) < 0.0025  # elsewhere: the noise of five stacks (0.004 each), nothing more


# ------------------------------------------------------------------------------------------------ Saturn
def _saturn(radius=40.0, t=T0):
    shape = (int(radius * 3.2), int(radius * 5.4))
    return outline_for("saturn", t, 9.2 / radius, 20.0, False, (shape[1] / 2 + 0.4, shape[0] / 2 - 0.3)), shape


def test_rings_are_where_the_renderer_draws_them():
    o, shape = _saturn()
    img, v = sim.picture("saturn", T0, o, shape, blur=0.0)
    lum = img.mean(axis=2)
    r = rings(v, shape)
    ring_only = (r["front"] > 0.3) & (r["globe"] < 0.5) & (r["light"] > 0.3)
    sky = (r["front"] == 0) & (r["globe"] < 0.5)
    assert lum[ring_only].mean() > 0.15 and lum[sky].mean() < 0.01
    # the outer edge: no ring light beyond it, and it is 2.27 radii out along the long axis
    assert r["rho"][ring_only].max() <= RING_OUTER
    th = math.radians(o.pole_deg + 90.0)
    x, y = o.cx + (RING_OUTER - 0.1) * o.radius * math.sin(th), o.cy - (RING_OUTER - 0.1) * o.radius * math.cos(th)
    assert lum[int(round(y)), int(round(x))] > 0.1 and r["front"][int(round(y)), int(round(x))] > 0.3
    # that night the north pole leans toward us: the rings pass in front of the globe on its south side, and their shadow
    # falls on the globe too; behind the globe they are hidden
    assert v.tilt > 3
    ys, xs = np.nonzero((r["front"] > 0.3) & (r["globe"] > 0.5))
    _, p = v._disk_coords(xs, ys)
    assert np.median(p) < -0.05
    assert r["shadow"].max() > 0.5
    # a plain model of globe and rings looks like the render
    light, through = ring_layer(v, shape, blur=1.5)
    assert np.corrcoef(light[ring_only], cv2.GaussianBlur(lum, (0, 0), 1.5)[ring_only])[0, 1] > 0.6
    assert through.min() < 0.5 and through[5, 5] == 1.0


def test_saturns_globe_turns_and_its_rings_stay():
    o, shape = _saturn()
    a, va = sim.picture("saturn", T0, o, shape)
    b, _ = sim.picture("saturn", T0 + 1800, o, shape)
    stacks = [sim.stack("saturn", T0 + 600.0 * i, o, shape, noise=0.003, seed=i) for i in range(4)]
    res = derotate(stacks, time=T0 + 900.0)
    truth, v = sim.picture("saturn", T0 + 900.0, o, shape)
    truth = truth + 0.02
    still = static_mask(v, shape, 1.5)
    xs, ys = v.grid(shape)
    rho = v.body_points(xs, ys)[2]
    ring_px = (still > 0.9)
    globe_px = (still < 0.05) & (rho < 0.8)
    assert ring_px.sum() > 300 and globe_px.sum() > 800
    assert _rms(res.image, truth, ring_px) < 0.004  # the rings: four stacks added up as they are (noise 0.003 / 2)
    assert _rms(res.image, truth, globe_px) < 0.004
    edge = (still > 0.05) & (still < 0.9) & (rho < 1.0)
    assert _rms(res.image, truth, edge) < 0.012  # where globe and rings meet: no seam worth the name
    # turned as if it were all globe, the rings in front of the globe smear
    plain, _ = turn(a, va, va.at(T0 + 1800))
    assert res.info["derotation"]["helped"]["noise_ratio"] < 0.75


def test_no_dots_along_saturns_rings_when_the_stacks_lie_elsewhere():
    """No two stacks have the planet at the same part of a pixel: globe and rings must meet all the same."""
    t0 = sim.utc(2025, 9, 21, 22, 0)  # (the rings nearly closed)
    shape, stacks = (170, 240), []
    for k, (dx, dy) in enumerate(((0.0, 0.0), (0.6, -1.3), (-2.4, 0.7))):
        o = outline_for("saturn", t0 + 300 * k, 9.7 / 40.0, 8.0, False, (120.2 + dx, 85.3 + dy))
        stacks.append(sim.stack("saturn", t0 + 300 * k, o, shape, noise=0.002, seed=k))
    res = derotate(stacks, time=t0 + 300)
    truth, v = sim.picture("saturn", t0 + 300, stacks[1].outline, shape)
    still, rho = static_mask(v, shape, 1.5), v.body_points(*v.grid(shape))[2]
    edge = (still > 0.05) & (still < 0.95) & (rho < 0.9)
    level = np.median(truth[(still < 0.02) & (rho < 0.85)])
    off = np.abs(res.image - truth - 0.02)[edge] / level
    assert math.sqrt((off ** 2).mean()) < 0.01 and off.max() < 0.04  # (measured: 0.4 and 1.3 %; 3 and 11 % with a mask of its own)


# ------------------------------------------------------------------------------------------------ filters
def test_filters_and_colour_from_mono_stacks():
    s = sim.stack("jupiter", T0, outline_for("jupiter", T0, 0.3, 0.0, False, (50, 50)), (20, 20), filter_name="Red")
    assert filter_of(s) == "R"
    for text, name in (("IR-pass 685", "IR"), ("CH4", "CH4"), ("l", "L"), ("blue", "B")):
        s.meta["filter"] = type(s.meta["filter"])(text, "imager")
        assert filter_of(s) == name
    shape = (170, 180)
    o = outline_for("jupiter", T0, 22.6 / 70.0, 20.0, False, (90.0, 85.0))
    # R, G, B and then IR, five minutes apart each
    stacks = [sim.stack("jupiter", T0 + 300.0 * i, o, shape, noise=0.003, seed=i, colour=c, filter_name=n)
              for i, (c, n) in enumerate(((0, "R"), (1, "G"), (2, "B")))]
    ir = sim.stack("jupiter", T0 + 900.0, o, shape, blur=1.0, noise=0.002, seed=9, colour=0, filter_name="IR")
    rgb = combine_filters(stacks)
    assert rgb.image.shape == shape + (3,) and rgb.time == pytest.approx(T0 + 300.0) and rgb.info["filters"]["red"] == "R"
    truth, v = sim.picture("jupiter", rgb.time, o, shape)
    xs, ys = v.grid(shape)
    inside = v.body_points(xs, ys)[2] < 0.85
    untreated = np.dstack([s.image for s in stacks])
    assert _rms(rgb.image, truth + 0.02, inside) < 0.004 < 0.007 < _rms(untreated, truth + 0.02, inside)
    # colour fringes: red against blue across the detail, with and without turning
    def fringe(img):
        d = img[..., 0] / np.maximum(img[..., 2], 1e-3) - (truth[..., 0] + 0.02) / np.maximum(truth[..., 2] + 0.02, 1e-3)
        return float(np.sqrt((d[inside] ** 2).mean()))
    assert fringe(rgb.image) < 0.5 * fringe(untreated)
    assert _rms(rgb.half_a, rgb.half_b, inside) == pytest.approx(2 * 0.003, rel=0.3)  # honest halves
    # infrared as the sharp picture: its detail, the colours of R, G and B
    lrgb = combine_filters(stacks + [ir], sharp="IR", time=rgb.time)
    sharp_truth, _ = sim.picture("jupiter", rgb.time, o, shape, blur=1.0)

    def fine(x):
        return (cv2.GaussianBlur(x, (0, 0), 0.8) - cv2.GaussianBlur(x, (0, 0), 2.5))[inside]

    want = fine(sharp_truth[..., 0])
    assert np.corrcoef(fine(lrgb.image.mean(axis=2)), want)[0, 1] > np.corrcoef(fine(rgb.image.mean(axis=2)), want)[0, 1]
    ratio = lambda img: float(np.median((img[..., 0] - 0.02)[inside] / (img[..., 2] - 0.02)[inside]))
    assert ratio(lrgb.image) == pytest.approx(ratio(rgb.image), rel=0.02)  # the colour did not change
    with pytest.raises(ValueError, match="no stack through the filter B"):
        combine_filters(stacks[:2])


# ------------------------------------------------------------------------------------------------ maps
def test_map_and_globe():
    shape = (150, 160)
    o = outline_for("jupiter", T0, 22.6 / 60.0, 20.0, False, (80.0, 75.0))
    img, v = sim.picture("jupiter", T0, o, shape)
    m = to_map(img, v, width=720)
    assert m.image.shape == (360, 720, 3) and m.system == "II" and 0.2 < m.coverage() < 0.5
    lon, lat = m.lonlat()
    col = int(v.central_meridians()["II"] / 360 * 720)
    assert m.weight[180, col] > 0.9 and m.weight[180, (col + 360) % 720] == 0.0  # seen at the centre, not on the far side
    # the map is the imager's own map (System II), up to brightness: belts at their latitudes and features at their longitudes
    from planetary_imager.bodies import render as imager_render
    tex = cv2.resize(imager_render.texture_for(v.bv, 91.0)[0], (720, 360), interpolation=cv2.INTER_AREA)[..., ::-1]
    seen = m.weight > 0.5
    for c in range(3):
        assert np.corrcoef(m.image[..., c][seen], cv2.GaussianBlur(tex, (0, 0), 3)[..., c][seen])[0, 1] > 0.9
    # and back: the globe drawn from the map is the picture
    again, w = globe(m, v, shape)
    assert _rms(again, img, w > 0.5) < 0.006
    # twenty minutes later it is the later picture, where the map knows the surface
    later, vl = sim.picture("jupiter", T0 + 1200, o, shape)
    drawn, w = globe(m, vl, shape)
    assert _rms(drawn, later, w > 0.5) < 0.006 < 2 * 0.006 < _rms(img, later, w > 0.5)
    assert w[75, 80] > 0.5 and (w[:, :10] == 0).all()


def test_whole_map_from_a_rotation_and_polar_views():
    shape = (110, 116)
    o0 = outline_for("jupiter", T0, 22.6 / 45.0, 20.0, False, (58.0, 55.0))
    # ten hours
    stacks = [sim.stack("jupiter", T0 + 3600.0 * i, replace(o0), shape, blur=1.0, noise=0.003, seed=i) for i in range(10)]
    m = make_map(stacks, width=360)
    assert m.coverage() > 0.93  # all but the poles' last few degrees
    from planetary_imager.bodies import render as imager_render
    v = PlanetView.for_time("jupiter", m.epoch)
    tex = cv2.resize(imager_render.texture_for(v.bv, 91.0)[0], (360, 180), interpolation=cv2.INTER_AREA)[..., ::-1]
    seen = m.weight > 0.2
    assert np.corrcoef(m.image.mean(axis=2)[seen], cv2.GaussianBlur(tex, (0, 0), 1.5).mean(axis=2)[seen])[0, 1] > 0.93
    # no seams: along a latitude in a zone the map is as smooth as the imager's own
    row = m.image.mean(axis=2)[90]
    assert np.abs(np.diff(row)).max() < 0.08 * row.mean()
    # a globe for any moment, also one no stack was taken at
    t = T0 + 3600.0 * 4.5
    truth, vt = sim.picture("jupiter", t, o0, shape, blur=1.0)
    drawn, w = globe(m, vt, shape)
    xs, ys = vt.grid(shape)
    assert _rms(drawn, truth, vt.body_points(xs, ys)[2] < 0.9) < 0.012
    north, wn = polar_map(m, "north", size=120, to_latitude=30.0)
    south, _ = polar_map(m, "south", size=120, to_latitude=30.0)
    assert north.shape == (120, 120, 3) and wn[60, 60] >= 0 and north[0, 0].sum() == 0
    # the edge of the polar picture is latitude 30: the same brightness as that row of the map, all the way round
    ring = [north[int(round(59.5 + 58 * math.cos(a))), int(round(59.5 + 58 * math.sin(a)))].mean()
            for a in np.linspace(0, 6.28, 40)]
    lat_row = m.image.mean(axis=2)[int((90 - 32) / 180 * 180)]
    assert np.mean(ring) == pytest.approx(lat_row.mean(), rel=0.06)
    assert not np.allclose(north, south)


# ------------------------------------------------------------------------------------------------ comparison with WinJUPOS
def test_winjupos_comparison_is_prepared(tmp_path):
    assert winjupos_name(sim.utc(2024, 10, 29, 6, 21, 36), "jupiter") == "2024-10-29-0621_6-jupiter"
    assert winjupos_name(sim.utc(2024, 10, 29, 23, 59, 58), "jupiter") == "2024-10-30-0000_0-jupiter"
    shape = (150, 160)
    o = outline_for("jupiter", T0, 22.6 / 60.0, 20.0, False, (80.0, 75.0))
    stacks = [sim.stack("jupiter", T0 + 300.0 * i, o, shape, noise=0.004, seed=i) for i in range(3)]
    files = export_for_winjupos(stacks, tmp_path)
    assert len(files) == 4 and files[0].name == "2024-10-29-0625_0-jupiter.png"
    assert cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    assert export_for_winjupos(stacks, tmp_path) == []  # nothing is replaced
    ours = our_values(stacks[0])
    assert ours["cm2"] == pytest.approx(PlanetView.for_time("jupiter", T0).central_meridians()["II"])
    same = compare_values(ours, {"cm1": ours["cm1"] + 0.05, "cm2": ours["cm2"] - 0.05, "radius_px": ours["radius_px"] + 0.4})
    assert same["agree"] and abs(same["cm1_px"]) < 0.1
    assert not compare_values(ours, {"cm2": ours["cm2"] + 1.0})["agree"]  # a minute and a half of rotation
    res = derotate(stacks, moons=False)
    truth, v = sim.picture("jupiter", res.time, o, shape)
    c = compare_pictures(res, truth * 0.7 + 0.01)  # "their" picture: the truth, at another brightness
    assert abs(c["shift_along_px"]) < 0.1 and abs(c["shift_axis_px"]) < 0.1 and c["detail_alike"] > 0.97
    assert c["rms_difference"] < 0.01 and abs(c["limb_difference"]) < 0.01
    late, _ = sim.picture("jupiter", res.time + 60.0, o, shape)  # a picture for a time one minute off
    c = compare_pictures(res, late)
    assert 0.3 < abs(c["shift_along_px"]) < 1.0 and abs(c["shift_axis_px"]) < 0.1  # (0.63 px at the very middle)


def test_filters_of_different_nights_are_not_put_together():
    o = outline_for("jupiter", T0, 22.6 / 60.0, 20.0, False, (80.0, 75.0))
    stacks = [sim.stack("jupiter", T0 + k * 86400.0, o, (150, 160), colour=k, filter_name=f, seed=k) for k, f in enumerate("RGB")]
    with pytest.raises(ValueError, match="do not belong together"):
        combine_filters(stacks)


def test_a_moon_keeps_its_surroundings_between_a_mirrored_and_a_plain_picture():
    """A moon's piece is laid from one stack into another picture: what lies beside the moon must land beside it there too,
    also when one of the two pictures is mirrored and north is not up."""
    from planetary_stacker.geometry.moons import MoonPlace, Patch, put_moons
    from planetary_stacker.model import Stack
    shape = (200, 200)
    for mir_from, mir_to in ((False, True), (True, False), (False, False), (True, True)):
        v = PlanetView.for_time("jupiter", T0, outline_for("jupiter", T0, 22.6 / 30.0, 40.0, mir_from, (100.0, 100.0)))
        to = PlanetView.for_time("jupiter", T0, outline_for("jupiter", T0, 22.6 / 30.0, 10.0, mir_to, (100.0, 100.0)))
        moon, beside = np.array([60.0, 50.0]), np.array([64.0, 50.0])
        img = np.zeros(shape, np.float32)
        img[int(beside[1]), int(beside[0])] = 1.0
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        there = [np.array(to.sky_to_pixel(*v.pixel_to_sky(*p)), float) for p in (moon, beside)]
        patch = Patch("Io moon", "moon", MoonPlace("Io", "moon", *moon, 2.0, False, True),
                      MoonPlace("Io", "moon", *there[0], 2.0, False, True), 14.0)
        empty = np.zeros(shape, np.float32)
        result = Stack(empty.copy(), empty.copy(), empty.copy(), empty + 1)
        put_moons(result, [Stack(img, img, img, empty + 1)], [v], to, [(0, patch)], [1.0])
        y, x = np.unravel_index(int(np.argmax(result.image)), shape)
        assert np.hypot(x - there[1][0], y - there[1][1]) < 1.0, (mir_from, mir_to)


def test_maps_do_not_mix_the_two_poles():
    """A map is closed round the seam at 0 and 360 degrees, but the north pole is not next to the south pole."""
    w, h = 180, 90
    lon, lat = np.radians((np.arange(w) + 0.5) * 360 / w)[None, :], np.radians(90.0 - (np.arange(h) + 0.5) * 180 / h)[:, None]

    def surface(lon, lat):
        return 0.5 + 0.2 * np.sin(lat) + 0.2 * np.cos(lat) * np.cos(lon)

    from planetary_stacker.geometry.maps import PlanetMap
    from planetary_stacker.model import Outline
    from planetary_stacker.geometry.limb import shading
    pm = PlanetMap(surface(lon, lat).astype(np.float32), np.ones((h, w), np.float32), "uranus", T0, None,
                   limb={"k": [1.0], "blur": 0.0})
    north, _ = polar_map(pm, "north", 181)
    south, _ = polar_map(pm, "south", 181)
    assert north[90, 90] == pytest.approx(0.7, abs=0.01) and south[90, 90] == pytest.approx(0.3, abs=0.01)  # (both were 0.5)
    # Uranus shows its pole, and with it every longitude: the seam too
    v = PlanetView.for_time("uranus", T0, Outline(100.0, 100.0, 90.0, 1.0, 0.0, False))
    assert abs(v.tilt) > 50
    drawn, _ = globe(pm, v, (200, 200))
    xs, ys = v.grid((200, 200))
    lo, la = v.lonlat(xs, ys)
    mu, _ = v.cosines(xs, ys)
    err = np.abs(drawn / np.maximum(shading(v, (200, 200), 1.0, 0.0), 1e-6) - surface(np.radians(lo), np.radians(la)))
    assert np.abs(la[mu > 0.3]).max() > 89 and float(err[mu > 0.3].max()) < 0.01  # (0.13 at the pole before)


NIGHT = sim.utc(2021, 9, 13, 20, 33)  # Io's shadow comes onto Jupiter, Io itself is in front of the disk


def _transit_stacks(minutes: float, n: int, shape=(232, 248)):
    """n stacks six minutes apart round `minutes` after NIGHT, on a small disk as blurred as the shadow is wide, and the
    truth at their middle."""
    o = outline_for("jupiter", NIGHT, 22.6 / 106.0, 343.0, False, (123.0, 115.0))
    t = NIGHT + minutes * 60.0
    stacks = [sim.stack("jupiter", t + 360.0 * (i - (n - 1) / 2), o, shape, blur=2.3, noise=0.004, seed=i, moons=True)
              for i in range(n)]
    truth, v = sim.picture("jupiter", t, o, shape, blur=2.3, moons=True)
    return stacks, truth + 0.02, v, t


def test_shadow_is_found_between_belts_and_near_the_pictures_edge():
    """On a small disk the shadow is no darker than a belt's edge beside it (it stood out 1.0 to 1.3 times, and was missed in
    seven stacks of ten); with the belts taken out along the latitudes it stands out clearly. Near the edge of the picture
    it was not looked for at all."""
    for minutes in (6.0, 24.0, 50.0):
        stacks, _, _, _ = _transit_stacks(minutes, 1)
        v = PlanetView.for_time("jupiter", stacks[0].time, stacks[0].outline)
        shadow = next(p for p in moons_at(v) if p.kind == "shadow" and p.visible)
        found, stands = find_on_picture(stacks[0].image, shadow, v, 2.3)
        assert found is not None and stands > 1.5, (minutes, stands)
        assert math.hypot(found.x - shadow.x, found.y - shadow.y) < 0.8
    assert shadow.x > 60 and next(p for p in moons_at(PlanetView.for_time("jupiter", NIGHT + 360, stacks[0].outline))
                                  if p.kind == "shadow").x < 35  # (the first was near the picture's edge)


@pytest.mark.parametrize("minutes, n", [(6.0, 2), (6.0, 3), (6.0, 4), (50.0, 2), (50.0, 3), (50.0, 5)])
def test_one_shadow_no_ring_and_the_moon_in_front_of_the_disk(minutes, n):
    """Stacks six minutes apart: the shadow moves on by less than its width against the clouds. It must come out once (it
    came out doubled), without a ring round it (there was one near the limb), and so must the moon in front of the disk
    (it was smeared away). Checked against the truth round both, on the picture."""
    stacks, truth, v, t = _transit_stacks(minutes, n)
    res = derotate(stacks, time=t)
    assert {"Io shadow", "Io moon"} <= set(res.info["moons"])
    shape = truth.shape[:2]
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    err = np.abs(res.image - truth).mean(axis=2)
    rho = v.body_points(xx, yy)[2]
    shadow = next(p for p in moons_at(v) if p.kind == "shadow" and p.visible)
    moon = next(p for p in moons_at(v) if p.kind == "moon" and p.name == "Io")
    d = np.hypot(xx - shadow.x, yy - shadow.y)
    depth = float(truth.mean(axis=2)[d > 12][np.argmin(d[d > 12])] - truth.mean(axis=2)[d < 1.5].mean())
    assert depth > 0.15  # (a shadow twice, or beside its place, is wrong by about this much)
    on = rho < 0.97
    assert float(err[(d < 6) & on].max()) < 0.1 * depth  # one shadow, where it belongs, as dark as it is
    assert float(err[(d >= 6) & (d < 18) & on].max()) < 0.06 * depth  # no ring, no second shadow beside it
    assert float(err[(np.hypot(xx - moon.x, yy - moon.y) < 14) & on].max()) < 0.012  # the moon: within the noise
    far = (d > 24) & (np.hypot(xx - moon.x, yy - moon.y) > 24) & (rho < 0.8)
    assert _rms(res.image, truth, (d < 16) & on) < 2.2 * _rms(res.image, truth, far)

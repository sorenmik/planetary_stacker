"""The outline found by itself (task E2): how close it comes on simulated planets with known truth, and what it says it
cannot know."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetary_stacker import pipeline
from planetary_stacker.geometry import simulate as sim
from planetary_stacker.geometry.fit import _Model, _solve, find_orientation, find_outline, pole_from_belts, way_known
from planetary_stacker.geometry.frames import FieldRotation
from planetary_stacker.geometry.limb import shading
from planetary_stacker.geometry.planet import PlanetView, as_body, body_view_at, outline_for
from planetary_stacker.model import Stack

T0 = sim.utc(2024, 10, 29, 6, 25)
ARCSEC = {"jupiter": 22.6, "saturn": 9.2, "mars": 4.5}


def _arcsec(body, time=T0):
    return body_view_at(as_body(body), time).radius_arcsec


def _case(body, radius, north, mirrored, blur, noise=0.002, seed=0, centre_off=(1.3, -0.7)):
    size = int(radius * (5.4 if body == "saturn" else 2.7))
    o = outline_for(body, T0, ARCSEC[body] / radius, north, mirrored, (size / 2 + centre_off[0], size / 2 + centre_off[1]))
    img, _ = sim.picture(body, T0, o, (size, size), blur)
    img = img + np.random.default_rng(seed).normal(0, noise, img.shape).astype(np.float32)
    return img, o


def _errors(found, truth):
    o = found.outline
    return (float(np.hypot(o.cx - truth.cx, o.cy - truth.cy)), (o.radius / truth.radius - 1.0) * 100.0,
            (o.pole_deg - truth.pole_deg + 180.0) % 360.0 - 180.0)


def test_plain_disk_has_no_bias():
    """The model itself: a blurred, limb-darkened, flattened, slightly phased disk without markings is found to a
    hundredth of a pixel, where "half the brightness" is half a pixel off."""
    o = outline_for("jupiter", T0, 0.3, 20.0, False, (101.3, 98.6))
    v = PlanetView.for_time("jupiter", T0, o)
    for blur in (1.5, 3.0):
        img = cv2.GaussianBlur(shading(v, (200, 200), 0.88, 0.0, supersample=4), (0, 0), blur)
        f = find_outline(img, "jupiter", T0, mirrored=False)
        centre, radius, pole = _errors(f, o)
        assert centre < 0.01 and abs(radius) < 0.06 and abs(pole) < 0.05
        assert f.blur == pytest.approx(blur, abs=0.05) and f.k == pytest.approx(0.88, abs=0.01)
        # the edge at half the brightness, for comparison: well inside the real limb
        row = img[int(round(o.cy))]
        half = np.flatnonzero(row > 0.5 * row.max())
        assert o.radius - 0.5 * (half[-1] - half[0]) > 0.3


@pytest.mark.parametrize("north,mirrored,blur", [(33.0, False, 1.5), (250.0, True, 2.5)])
def test_jupiter_with_belts(north, mirrored, blur):
    img, o = _case("jupiter", 75.0, north, mirrored, blur)
    f = find_outline(img, "jupiter", T0, mirrored=mirrored)
    centre, radius, pole = _errors(f, o)
    # measured over many trials: centre 0.02 px, radius 0.1 to 0.2 % at this size, pole 0.05 degrees (how it is fitted: see
    # "Outline" in docs/design.md, section 8)
    assert centre < 0.15 and abs(radius) < 0.5 and abs(pole) < 0.5
    assert f.centre_sigma < 0.15 and f.radius_sigma < 0.5 and f.pole_sigma < 0.5
    assert f.scale == pytest.approx(ARCSEC["jupiter"] / 75.0, rel=0.004)
    # the phase (8 degrees that night) shows which side the Sun is on: with the mirroring given, north is known
    assert f.north_known and f.turn_known and "phase" in f.how["north"]
    assert f.numbers["phase_margin"] > 3
    assert f.to_json()["outline"]["radius"] == pytest.approx(f.outline.radius)


def test_what_one_picture_cannot_tell():
    img, o = _case("jupiter", 60.0, 33.0, False, 1.5)
    f = find_outline(img, "jupiter", T0)  # nothing known about mirroring
    assert not f.north_known and not f.mirrored_known and f.turn_known  # which way it turns is known from the phase
    assert any("mirrored" in n for n in f.notes)
    assert abs((f.outline.pole_deg - o.pole_deg + 180) % 360 - 180) < 0.5  # taken as not mirrored: then north is right
    with pytest.raises(ValueError, match="no bright object"):
        find_outline(np.random.default_rng(0).normal(0.02, 0.002, (120, 120)).astype(np.float32), "jupiter", T0)
    with pytest.raises(ValueError, match="cut off"):
        find_outline(img[:, 40:], "jupiter", T0)
    with pytest.raises(ValueError, match="too small"):
        find_outline(cv2.resize(img, None, fx=0.12, fy=0.12, interpolation=cv2.INTER_AREA), "jupiter", T0)


def test_against_the_imagers_values():
    img, o = _case("jupiter", 60.0, 33.0, False, 1.5)
    s = sim.stack("jupiter", T0, o, img.shape[:2], noise=0.002)
    s.outline = None
    s.meta.put("scale", ARCSEC["jupiter"] / 60.0, "imager")
    s.meta.put("north_deg", 33.0, "imager")
    s.meta.put("mirrored", False, "imager")
    f = find_outline(s, "jupiter", T0)
    assert f.agrees and f.question is None and f.north_known and f.mirrored_known and not f.notes
    assert abs(f.numbers["radius_against_imager"]) < 0.004 and abs(f.numbers["pole_against_imager_deg"]) < 0.5
    # a Barlow that is 6 % stronger than typed in, and north written 25 degrees off
    s.meta.put("scale", ARCSEC["jupiter"] / 60.0 * 1.06, "typed in")
    s.meta.put("north_deg", 58.0, "typed in")
    f = find_outline(s, "jupiter", T0)
    assert f.agrees is False and "25°" in f.question and f.other_size
    assert f.scale == pytest.approx(ARCSEC["jupiter"] / 60.0, rel=0.005)  # the measured scale is given


def test_saturn_by_its_rings():
    img, o = _case("saturn", 36.0, 33.0, False, 1.5)
    f = find_outline(img, "saturn", T0)
    centre, radius, pole = _errors(f, o)
    assert centre < 0.3 and abs(radius) < 0.6 and abs(pole) < 0.3  # (measured: 0.07 px, -0.2 %, 0.05 degrees)
    assert f.north_known and "rings" in f.how["north"] and not f.mirrored_known


def test_the_size_of_the_picture_does_not_move_saturn():
    """A large Saturn is fitted on a smaller picture: also when its sides cannot be divided evenly."""
    img, o = _case("saturn", 51.0, 33.0, False, 1.5)
    assert img.shape[0] % 2 and img.shape[1] % 2
    centre, radius, _ = _errors(find_outline(img, "saturn", T0, north_deg=33.0, mirrored=False), o)
    assert centre < 0.25 and abs(radius) < 1.2  # (measured: 0.12 px and -0.9 %; with the odd row squeezed in 0.50 px and -1.6 %)


def test_mars_by_its_terminator():
    img, o = _case("mars", 60.0, 33.0, False, 1.5)
    f = find_outline(img, "mars", T0, mirrored=False)
    centre, radius, pole = _errors(f, o)
    assert centre < 0.5 and abs(radius) < 1.6 and abs(pole) < 6.0  # (measured: 0.1 to 0.3 px, -0.4 to -1.2 %, 2 degrees)
    assert f.how["pole"] == "the terminator" and f.pole_sigma >= 2.0


def test_pole_from_belts():
    img, o = _case("jupiter", 75.0, 33.0, False, 1.5, noise=0.0)
    lum = np.ascontiguousarray(img.mean(axis=2))
    off = PlanetView.for_time("jupiter", T0, replace(o, pole_deg=o.pole_deg + 2.0))
    pole, sigma = pole_from_belts(lum, off, 1.5, 0.88)
    assert abs((pole - o.pole_deg + 180) % 360 - 180) < 0.6 and sigma < 1.0


def test_orientation_from_motion():
    """Two stacks ten minutes apart: of the four ways to read the pictures, the two that turn the planet the right way
    fit, the other two do not."""
    shape = (170, 170)
    o = outline_for("jupiter", T0, ARCSEC["jupiter"] / 65.0, 200.0, True, (85.0, 84.0))
    a = sim.stack("jupiter", T0, o, shape, noise=0.003, seed=1)
    b = sim.stack("jupiter", T0 + 600, o, shape, noise=0.003, seed=2)
    wrong = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0)  # the axis is right, its sense is not, and mirroring is unknown
    a.outline, b.outline = wrong, replace(wrong)
    found = find_orientation([a, b], mirrored=True)
    assert found.sure and found.north_sure and found.pole_deg_turn == 180.0 and found.mirrored
    assert a.outline.pole_deg == pytest.approx(o.pole_deg) and b.outline.mirrored
    assert abs(found.shift_px[0]) < 0.3 and abs(found.shift_px[1]) < 0.3
    # without the mirroring: the turning direction is found, north stays open and the sentence says so
    a.outline, b.outline = wrong, replace(wrong)
    found = find_orientation([a, b], apply=False)
    right_way = max(found.scores["180m"], found.scores["0"])
    assert found.sure and right_way - max(found.scores["0m"], found.scores["180"]) > 0.1
    assert a.outline is wrong  # not applied
    # enlarged: detail that is many px large is seen just as well, and the shift is told in the picture's own px
    b.outline = wrong.moved(1.5, 0.0)
    large = [replace(s, image=cv2.resize(s.image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), outline=s.outline.scaled(4))
             for s in (a, b)]
    small, found = (find_orientation(s, mirrored=True, apply=False) for s in ([a, b], large))
    assert found.sure and found.scores["180m"] == pytest.approx(small.scores["180m"], abs=0.02)
    assert found.shift_px == pytest.approx([4 * d for d in small.shift_px], abs=0.3) and np.hypot(*found.shift_px) > 5
    # too close in time: says so
    c = sim.stack("jupiter", T0 + 20, o, shape, noise=0.003, seed=3)
    a.outline = o
    assert not find_orientation([a, c]).sure


def test_stacks_that_lie_the_other_way_round_are_put_right():
    """Each search ends at one end of the axis or the other when the picture does not tell, above all with level belts."""
    shape = (150, 150)
    o = outline_for("jupiter", T0, ARCSEC["jupiter"] / 55.0, 24.0, False, (75.0, 74.0))
    turned = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0)
    stacks = [sim.stack("jupiter", T0 + 300 * k, o, shape, noise=0.003, seed=k) for k in range(3)]

    def lay(*outlines):
        for s, one in zip(stacks, outlines):
            s.outline = one

    lay(o, turned, turned)
    assert find_orientation(stacks, mirrored=False).sure
    assert [s.outline.pole_deg for s in stacks] == pytest.approx([o.pole_deg] * 3)
    lay(turned, o, turned)  # (only one in the middle)
    assert find_orientation(stacks, mirrored=False).sure
    assert [s.outline.pole_deg for s in stacks] == pytest.approx([o.pole_deg] * 3)
    # too close in time to tell: still all the same way round, or as one that did tell
    stacks[1].time, stacks[2].time = T0 + 5, T0 + 10
    lay(turned, o, turned)
    assert not find_orientation(stacks, mirrored=False).sure
    assert [s.outline.pole_deg for s in stacks] == pytest.approx([turned.pole_deg] * 3)
    lay(turned, o, turned)
    stacks[1].info["outline"] = {"turn_known": True}
    assert find_orientation(stacks, mirrored=False).sure
    assert [s.outline.pole_deg for s in stacks] == pytest.approx([o.pole_deg] * 3)


def test_what_is_known_of_the_orientation_stays():
    """What the user typed in, or what one stack showed by itself, is not asked again from how the detail moved."""
    shape = (150, 150)
    o = outline_for("jupiter", T0, ARCSEC["jupiter"] / 55.0, 24.0, True, (75.0, 74.0))
    turned = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0, mirrored=False)  # (turns the same way; north and south are swapped)
    stacks = [sim.stack("jupiter", T0 + 600 * k, o, shape, noise=0.003, seed=k) for k in range(2)]
    stacks[0].meta.put("mirrored", True, "typed in")
    for s in stacks:
        s.outline, s.info["outline"] = turned, {"turn_known": False}
    assert not way_known(stacks)
    found = find_orientation(stacks)
    assert found.sure and found.mirrored and all(s.outline.mirrored for s in stacks)
    assert [s.outline.pole_deg for s in stacks] == pytest.approx([o.pole_deg] * 2)
    # only north typed in: the detail tells whether the picture is mirrored
    del stacks[0].meta["mirrored"]
    stacks[1].meta.put("north_deg", 24.0, "typed in")
    for s in stacks:
        s.outline = turned
    found = find_orientation(stacks)
    assert found.north_sure and found.mirrored and stacks[0].outline.pole_deg == pytest.approx(o.pole_deg)
    # moons told it on the second stack: the first follows, too close in time or not
    del stacks[1].meta["north_deg"]
    told = {"turn_known": True, "north_known": True, "mirrored_known": True}
    stacks[0].outline, stacks[1].outline, stacks[1].info["outline"] = turned, o, told
    stacks[0].time = stacks[1].time - 5
    found = find_orientation(stacks)
    assert found.sure and "from one of the stacks" in found.sentence and stacks[0].outline.mirrored
    assert stacks[0].outline.pole_deg == pytest.approx(o.pole_deg) and stacks[1].outline is o
    # the mount turned over between two stacks whose north is known: nothing to find out, and nothing to put right
    stacks[0].outline, stacks[0].info["outline"] = replace(o, pole_deg=(o.pole_deg + 180.0) % 360.0), told
    assert way_known(stacks)
    # each knows which way it turns, but they have north at different ends
    stacks[0].outline = turned
    stacks[0].info["outline"] = stacks[1].info["outline"] = {"turn_known": True}
    assert not way_known(stacks)


def test_north_that_was_typed_in_counts_although_the_imager_assumed_it():
    o = outline_for("jupiter", T0, ARCSEC["jupiter"] / 55.0, 75.0, True, (75.0, 74.0))
    s = sim.stack("jupiter", T0, o, (150, 150), noise=0.003)
    s.meta.put("north_from", "assumed", "imager")
    for name, value in (("north_deg", 0.0), ("north_end_deg", 3.0), ("mirrored", False)):
        s.meta.put(name, value, "assumed")
    assert not find_outline(s, "jupiter", T0).north_known
    s.meta.put("north_deg", 75.0, "typed in")
    s.meta.put("mirrored", True, "typed in")
    found = find_outline(s, "jupiter", T0)
    assert found.north_known and found.mirrored_known and found.outline.mirrored
    assert abs(_errors(found, o)[2]) < 1.0
    # the field turned by the 3 degrees that were written, not from the typed value to the assumed one
    assert FieldRotation.from_meta(s.meta, T0 - 60, T0 + 60).turned(T0 + 60, T0 - 60) == pytest.approx(3.0)


REAL = Path(__file__).parents[1] / "out" / "crude"


@pytest.mark.real
def test_real_jupiter_stacks_line_up():
    """Two rough stacks of real recordings seven minutes apart: the outlines found on each must agree, and turning one
    onto the other must line the detail up."""
    files = [REAL / "jupiter-0621.npz", REAL / "jupiter-0628.npz"]
    if not all(f.exists() for f in files):
        pytest.skip("the rough stacks are not here")
    from planetary_stacker.geometry.derotate import turn, view_of
    a, b = (Stack.load(f) for f in files)
    found = []
    for s in (a, b):
        s.meta.put("object", "jupiter", "typed in")
        f = find_outline(s, "jupiter", s.time, quick=True)  # (on half the size: a few times faster)
        s.outline = f.outline
        found.append(f)
    assert found[0].outline.radius == pytest.approx(found[1].outline.radius, rel=0.002)  # measured: 0.03 %
    assert abs(found[0].outline.pole_deg - found[1].outline.pole_deg) < 0.5  # measured: 0.17 degrees
    o = find_orientation([a, b])
    assert o.sure and abs(o.shift_px[0]) < 0.5 and abs(o.shift_px[1]) < 0.5  # measured: -0.06 and -0.28 px
    va, vb = view_of(a), view_of(b)
    turned, w = turn(a, va, vb)

    def detail(x):
        x = x.mean(axis=2)
        return cv2.GaussianBlur(x, (0, 0), 2.0) - cv2.GaussianBlur(x, (0, 0), 8.0)

    xs, ys = vb.grid(b.image.shape[:2])
    m = vb.body_points(xs, ys)[2] < 0.85
    moved = cv2.warpAffine(a.image, np.float32([[1, 0, vb.outline.cx - va.outline.cx], [0, 1, vb.outline.cy - va.outline.cy]]),
                           (a.image.shape[1], a.image.shape[0]))
    before = np.corrcoef(detail(moved)[m], detail(b.image)[m])[0, 1]
    after = np.corrcoef(detail(turned)[m], detail(b.image)[m])[0, 1]
    assert before < 0.92 and after > 0.985  # measured: 0.887 and 0.993


def test_orientation_is_not_looked_for_between_stacks_of_different_years():
    o = outline_for("jupiter", T0, 22.6 / 60.0, 20.0, False, (80.0, 75.0))
    stacks = [sim.stack("jupiter", T0 + k * 400 * 86400.0, o, (150, 160), seed=k) for k in range(2)]
    with pytest.raises(ValueError, match="do not belong together"):
        find_orientation(stacks)


@pytest.mark.parametrize("when,lit", [((2025, 1, 12, 17), 0.5), ((2025, 3, 1, 17), 0.17), ((2024, 9, 1, 17), 0.95)])
@pytest.mark.parametrize("told", [True, False])
def test_venus_at_every_phase(when, lit, told):
    """The middle of what is lit is not the middle of the disk: from there the search ran off the picture, and with it went
    the whole stack."""
    t = sim.utc(*when, 0)
    b = as_body("venus")
    bv = body_view_at(b, t)
    assert bv.illuminated == pytest.approx(lit, abs=0.06)
    scale = bv.radius_arcsec / 60.0
    o = outline_for(b, t, scale, 40.0, False, (95.0, 88.0))
    img, _ = sim.picture("venus", t, o, (180, 190), 4.0)
    img = img / img.max() + np.random.default_rng(1).normal(0, 0.003, img.shape).astype(np.float32)
    f = find_outline(img, "venus", t, **({"scale": scale, "north_deg": 42.0, "mirrored": False} if told else {}))
    centre, radius, _ = _errors(f, o)
    assert centre < 6.0 and abs(radius) < 6.0, (centre, radius)  # (of 60 px, in bad air. It was 33 to 58 px)


def test_a_search_that_loses_the_planet_says_so():
    """(It ended in a division by zero.)"""
    img, o = _case("jupiter", 40.0, 33.0, False, 2.0)
    m = _Model(img, "jupiter", T0, False, replace(o, cx=-900.0, cy=-900.0))
    with pytest.raises(ValueError, match="no round planet"):
        _solve(m, m.params(o), (0, 1, 2))


def test_the_written_scale_counts_when_the_picture_does_not_tell():
    """In bad air a larger disk with a softer edge looks nearly the same. A sharp picture still says when the scale is wrong."""
    scale = ARCSEC["mars"] / 16.0
    o = outline_for("mars", T0, scale, 33.0, False, (46.3, 44.2))
    img, _ = sim.picture("mars", T0, o, (90, 90), 5.0)
    img = img + np.random.default_rng(3).normal(0, 0.002, img.shape).astype(np.float32)
    alone, told = find_outline(img, "mars", T0), find_outline(img, "mars", T0, scale=scale, north_deg=33.0, mirrored=False)
    assert abs(_errors(told, o)[1]) < 5.0 and abs(_errors(told, o)[1]) <= abs(_errors(alone, o)[1])
    sharp, o = _case("jupiter", 60.0, 33.0, False, 1.5)
    right = ARCSEC["jupiter"] / 60.0
    for k in (0.5, 0.63, 0.9, 1.1, 2.0):  # (one much too small was kept: around so large a disk there is only sky, which fits)
        wrong = find_outline(sharp, "jupiter", T0, scale=k * right, north_deg=33.0, mirrored=False, quick=k != 1.1)
        assert abs(_errors(wrong, o)[1]) < 0.5 and wrong.other_size and not wrong.agrees, k
    assert not find_outline(sharp, "jupiter", T0, scale=right, north_deg=33.0, mirrored=False).other_size


def _winged(body, radius, blur, time=T0, part=0.45, wide=2.5, noise=0.002):
    """As `_case`, blurred as the air does it: a part of the light lies in wide wings."""
    size = int(radius * (5.4 if body == "saturn" else 2.7) + 8 * blur)
    o = outline_for(body, time, body_view_at(as_body(body), time).radius_arcsec / radius, 33.0, False, (size / 2 + 1.3, size / 2 - 0.7))
    img = sum(p * sim.picture(body, time, o, (size, size), b)[0] for p, b in ((1 - part, blur), (part, wide * blur)))
    return img + np.random.default_rng(1).normal(0, noise, img.shape).astype(np.float32), o


def test_wide_wings_of_the_blur_do_not_make_mars_larger():
    """A darker limb on a larger disk looks much the same. Mars came out 6 to 11 % too large, and its right scale was replaced."""
    img, o = _winged("mars", 25.0, 2.0)
    scale = _arcsec("mars") / 25.0
    found = find_outline(img, "mars", T0)
    assert found.k <= 0.9 and abs(_errors(found, o)[1]) < 6.0
    told = find_outline(img, "mars", T0, scale=scale, north_deg=33.0, mirrored=False)
    assert abs(_errors(told, o)[1]) < 4.5 and not told.other_size
    near, far = (find_outline(img, "mars", T0, scale=k * scale, north_deg=33.0, mirrored=False) for k in (0.93, 0.7))
    assert not near.other_size and near.outline.radius == pytest.approx(25.0 / 0.93, rel=0.045)  # (as written: nobody can tell)
    assert far.other_size and abs(_errors(far, o)[1]) < 6.0


def test_a_blur_of_more_than_eight_pixels_on_a_large_disk():
    """The fit went no further than 8 px once, and the size gave way: 12 to 14 % on simulated recordings of Mars. In such air it
    cannot be exact: it has to know by how much it may be off."""
    img, o = _case("jupiter", 75.0, 33.0, False, 13.0)
    found = find_outline(img, "jupiter", T0)
    assert abs(_errors(found, o)[1]) < 7.0 and found.blur == pytest.approx(13.0, rel=0.12)  # (measured: 5.7 %; 8.8 % before)
    told = find_outline(img, "jupiter", T0, scale=ARCSEC["jupiter"] / 75.0, north_deg=33.0, mirrored=False)
    assert abs(_errors(told, o)[1]) < 1.0 and not told.other_size


def test_saturn_when_its_rings_are_seen_from_the_side():
    """The thin rings are so faint then that the globe alone was taken for globe and rings: less than half the size."""
    when = sim.utc(2025, 4, 20, 6)
    assert abs(body_view_at(as_body("saturn"), when).sub_obs_lat) < 4
    img, o = _winged("saturn", 40.0, 4.0, when)
    for scale in (None, _arcsec("saturn", when) / 40.0):
        found = find_outline(img, "saturn", when, scale=scale, north_deg=33.0, mirrored=False)
        assert abs(_errors(found, o)[1]) < 3.0 and not found.other_size


def test_a_fit_that_failed_does_not_change_the_scale(monkeypatch):
    img, o = _case("jupiter", 60.0, 33.0, False, 1.5)
    wrong = 0.63 * ARCSEC["jupiter"] / 60.0
    assert find_outline(img, "jupiter", T0, scale=wrong, north_deg=33.0, mirrored=False).other_size
    monkeypatch.setattr("planetary_stacker.geometry.fit.UNEXPLAINED", 1e-4)
    found = find_outline(img, "jupiter", T0, scale=wrong, north_deg=33.0, mirrored=False)
    assert not found.other_size and not found.agrees


def test_the_measured_scale_is_used_unless_another_was_typed_in():
    img, o = _case("jupiter", 60.0, 33.0, False, 1.5)
    right, wrong = ARCSEC["jupiter"] / 60.0, 0.63 * ARCSEC["jupiter"] / 60.0

    def placed(source, enlarge=1.0):
        st = sim.stack("jupiter", T0, o, img.shape[:2], noise=0.002)
        st.outline, st.scale, st.settings = None, wrong, replace(st.settings, enlarge=enlarge)
        for name, value, by in (("object", "jupiter", "file"), ("time_from", "frames", "file"), ("seeing", 1.0, "imager"),
                                ("scale", wrong * enlarge, source)):
            st.meta.put(name, value, by)
        return st, pipeline.place(st)

    st, notes = placed("imager", 1.5)
    told, = [n for n in notes if "image scale" in n]
    assert told.startswith("Jupiter is 36.9 %") and "smaller than the image scale in the recording" in told and "scale is used" in told
    assert st.scale == pytest.approx(right, rel=0.005) and st.meta.get_value("scale") == pytest.approx(1.5 * right, rel=0.005)
    assert st.meta.source("scale") == "measured" and st.meta.get_value("seeing") / st.scale == pytest.approx(1.0 / wrong)
    assert [n for n in pipeline.place(st) if "image scale" in n] == [told]  # (once more, as after typing north in: the same)
    assert st.scale == pytest.approx(right, rel=0.005) and st.meta.get_value("seeing") / st.scale == pytest.approx(1.0 / wrong)
    st, notes = placed("typed in")
    assert st.scale == wrong and st.meta.get_value("seeing") == 1.0 and "that was typed in" in " ".join(notes)

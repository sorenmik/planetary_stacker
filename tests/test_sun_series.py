"""Spots and craters held still over a series (register_series), against known truth."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from planetary_stacker.model import Meta, Stack
from planetary_stacker.sun.limb import Circle
from planetary_stacker.sun.rotation import Axis, axis_at, degrees_a_day, turned
from planetary_stacker.sun.series import register_series
from planetary_stacker.sun.trial import SunView, make_series


def _errors(trial, series) -> np.ndarray:
    """Px between where the warps have the places of the disk and where they really are."""
    v = trial.views[series.ref]
    x, y = np.meshgrid(np.linspace(-0.85, 0.85, 18), np.linspace(-0.85, 0.85, 18))
    on = np.hypot(x, y) < 0.85
    x, y = v.cx + v.radius * x[on], v.cy + v.radius * y[on]
    out = []
    for k, w in enumerate(series):
        assert w.how
        tx, ty, seen = trial.place(series.ref, k, x, y)
        mx, my = w.at(x, y)
        out.append(np.hypot(mx - tx, my - ty)[seen])
    return np.concatenate(out)


def test_the_sun_turns_as_it_should():
    assert degrees_a_day(0.0) == pytest.approx(13.38, abs=0.01)
    assert degrees_a_day(np.radians(60)) < degrees_a_day(np.radians(30)) < 13
    a, b = SunView(0, 0, 1000, Axis(0, 0), 0.0), SunView(0, 0, 1000, Axis(0, 0), 1 / 24)
    x, y, seen = turned(0, 0, a, b)
    # to the west: right
    assert float(x) == pytest.approx(1000 * np.sin(np.radians(13.3844 / 24)), abs=0.01) and abs(float(y)) < 1e-6 and seen
    p, b0 = axis_at(1772668800)  # 5 March 2026: the south pole leans toward us the most
    assert b0 == pytest.approx(-7.25, abs=0.05) and (p + 180) % 360 - 180 == pytest.approx(-22.4, abs=0.2)


@pytest.mark.parametrize("north, field", [(True, 20.0), (False, 0.0), (False, -15.0)])
def test_spots_stay_still(north, field):
    trial = make_series(count=5, hours=3, field_deg=field, tell_north=north)
    s = register_series(trial.stacks)
    e = _errors(trial, s)
    assert np.sqrt((e**2).mean()) < 0.1 and np.percentile(e, 99) < 0.25
    assert s.axis_from == ("north" if north else "spots")
    true = trial.views[s.ref].axis.pole_deg
    # (from the spots it is known to about a degree, which moves no spot by more than the limits above)
    assert abs((s.axis.pole_deg - true + 180) % 360 - 180) < 3
    # and in the pictures: against the steady one they differ by little more than noise
    ref = trial.stacks[s.ref].image
    v = trial.views[s.ref]
    y, x = np.mgrid[0:ref.shape[0], 0:ref.shape[1]]
    disk = np.hypot(x - v.cx, y - v.cy) < 0.85 * v.radius
    out = s[0].apply(trial.stacks[0].image)
    before, after = ((np.asarray(a) - ref)[disk].std() for a in (trial.stacks[0].image, out))
    assert after < 0.25 * before


def test_moon_with_the_edge_of_night():
    from planetary_stacker.mosaic.trial import moon_picture
    moon = moon_picture(1500, phase=0.7)
    rng = np.random.default_rng(4)
    stacks, true = [], []
    for k in range(5):
        a = np.radians(0.8 * k)
        m = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0]])  # px of the picture -> px of the Moon
        m[:, 2] = np.array([820.0, 700.0]) + rng.normal(0, 8, 2) - m[:, :2] @ (300, 250)
        img = cv2.warpAffine(moon, m, (600, 500), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).astype(np.float32)
        img += rng.normal(0, 0.002, img.shape).astype(np.float32)
        meta = Meta()
        meta.put("object", "moon", "file")
        stacks.append(Stack(img, img, img, np.ones(img.shape, np.float32), 1.7e9 + 300 * k, surface=True, meta=meta))
        true.append(m)
    s = register_series(stacks)
    x, y = np.meshgrid(np.linspace(60, 540, 9), np.linspace(60, 440, 8))
    x, y = x.ravel(), y.ravel()
    r = true[s.ref]
    at = np.column_stack([x, y]) @ r[:, :2].T + r[:, 2]
    for m, w in zip(true, s):
        t = (at - m[:, 2]) @ m[:, :2]
        mx, my = w.at(x, y)
        assert np.hypot(mx - t[:, 0], my - t[:, 1]).mean() < 0.15
    assert s.apart_px < 0.15


def test_one_picture_and_one_that_does_not_belong():
    trial = make_series(count=3, hours=0.5)
    one = register_series(trial.stacks[:1])
    assert len(one) == 1 and np.allclose(one[0].at(10.0, 20.0), (10, 20))
    empty = Stack(np.zeros((640, 640), np.float32), np.zeros((640, 640), np.float32), np.zeros((640, 640), np.float32),
                  np.ones((640, 640), np.float32), trial.stacks[1].time + 60, surface=True, meta=trial.stacks[0].meta)
    s = register_series([*trial.stacks, empty], ref=1)
    assert [bool(w.how) for w in s] == [True, True, True, False] and s.notes


@pytest.mark.parametrize("bad, steady", [(1, 2), (2, 1)])
def test_a_wrong_edge_leaves_one_picture_out(bad, steady, monkeypatch):
    """Also when it is the one in the middle, on which the others are laid."""
    from planetary_stacker.sun import series
    trial, real, calls = make_series(count=5, hours=2, size=420, radius=150.0), series.find_circle, []

    def wrong(lum):
        k = next(i for i, s in enumerate(trial.stacks) if np.allclose(lum, series.look_at(s).lum))
        calls.append(k)
        c = real(lum)
        return Circle(c.cx, c.cy, c.radius * 1.03, c.arc_deg) if k == bad else c

    monkeypatch.setattr(series, "find_circle", wrong)
    s = register_series(trial.stacks)
    assert sorted(calls) == [0, 1, 2, 3, 4] and s.ref == steady
    assert [bool(w.how) for w in s] == [k != bad for k in range(5)]
    assert s.notes == ["1 of 5 pictures are left out: the Sun's edge was not found on them, or measured wrong."]


def test_maps_in_pieces():
    trial = make_series(count=2, hours=1)
    w = register_series(trial.stacks, ref=0)[1]
    mx, my = w.maps(0, 0, 640, 640)
    px, py = w.maps(200, 100, 90, 70)
    assert np.allclose(mx[100:170, 200:290], px, atol=0.01) and np.allclose(my[100:170, 200:290], py, atol=0.01)

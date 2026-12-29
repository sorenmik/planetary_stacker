"""The Sun: its edge, uneven light, Newton's rings, disk and prominences in one picture, false colour."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from planetary_stacker.finish import together
from planetary_stacker.model import Meta, Picture
from planetary_stacker.sun import light
from planetary_stacker.sun.finish import COLOURS, SunSettings, _low, false_colour, finish_sun, is_sun_halpha, prepare
from planetary_stacker.sun.limb import find_circle
from planetary_stacker.sun.rotation import Axis
from planetary_stacker.sun.trial import SunView, draw, newton, stack_of, surface

REAL = Path(__file__).parents[1] / "training_data" / "sun"


@pytest.fixture(scope="module")
def sun() -> np.ndarray:
    return surface(3)


def _view(cx=350.3, cy=344.8, radius=280.0) -> SunView:
    return SunView(cx, cy, radius, Axis(15, 4))


@pytest.fixture(scope="module")
def whole(sun):
    return draw(sun, _view(), (700, 700))


@pytest.mark.parametrize("cx, cy, radius, off",
                         [(350.3, 344.8, 280.0, 0.15), (300.2, 900.4, 800.0, 0.6), (-500.0, 900.0, 1000.0, 1.0)])
def test_edge_is_found_on_a_disk_and_on_an_arc(sun, cx, cy, radius, off):
    s = stack_of(draw(sun, _view(cx, cy, radius), (700, 700)), blur=1.5)
    c = find_circle(s.image - 0.01)
    assert c is not None
    # a short arc says little about centre and radius, but a lot about where the edge is
    a = math.atan2(350 - cy, 350 - cx)
    edge = c.cx + c.radius * math.cos(a) - cx, c.cy + c.radius * math.sin(a) - cy
    assert abs(math.hypot(*edge) - radius) < 0.3
    known = find_circle(s.image - 0.01, radius=radius)
    assert math.hypot(known.cx - cx, known.cy - cy) < off


def test_no_edge_no_circle(sun):
    assert find_circle(stack_of(draw(sun, _view(350, 350, 1500), (700, 700))).image) is None


def test_light_from_one_side_is_evened_out(sun, whole):
    s = stack_of(whole, tilt=0.12, noise=0)
    c = find_circle(s.image - 0.01)
    d = c.distance(s.image.shape)
    x, p = s.image - 0.01, None
    even = np.ones_like(x)
    for _ in range(3):
        p = light.profile(x / even, c, d)
        even = light.uneven(x, c, p)
    on = d < 0.9
    true = 1 + 0.12 * (np.arange(700) / 700 - 0.5) * np.ones((700, 1))
    left = (even / true)[on]
    assert np.ptp(true[on]) > 0.08
    assert np.percentile(left, 99) / np.percentile(left, 1) - 1 < 0.02


@pytest.mark.parametrize("period, height, left", [(14, 0.03, 0.2), (25, 0.04, 0.3)])
def test_newtons_rings_go_and_the_sun_stays(sun, period, height, left):
    v = _view()
    clean = draw(sun, v, (700, 700), darkening=0, prominences=0) / 0.6
    inside = find_circle(clean).distance(clean.shape) < 0.95
    assert light.rings(clean, inside) is None
    r = newton(clean.shape, period, height)
    found = light.rings(clean * r, inside)
    assert found is not None and found.share > 0.5
    f = (r - 1)[inside]
    assert 1 - (f * found.pattern[inside]).sum() / (f * f).sum() < left
    changed = (clean * r / (1 + found.pattern) - clean)[inside].std()
    assert changed < 0.45 * f.std()


def test_flat_from_a_drifting_recording(sun):
    v = _view(350, 350, 900)
    rng = np.random.default_rng(2)
    y, x = np.mgrid[0:300, 0:300]
    flat = 1 + 0.05 * np.sin(x / 40) * np.cos(y / 55)
    for _ in range(12):  # dust
        flat -= 0.08 * np.exp(-((x - rng.uniform(0, 300)) ** 2 + (y - rng.uniform(0, 300)) ** 2) / 60)
    big = draw(sun, v, (700, 700), darkening=0, prominences=0)
    shifts = np.array([(0, 0), (17, 3), (-12, 21), (30, -14), (-25, -9), (8, 33), (-31, 14), (22, 26), (3, -28), (-9, -35)])
    frames = [big[200 - dy:500 - dy, 200 - dx:500 - dx] * flat for dx, dy in shifts]
    own = light.flat_from_frames(frames, shifts, rounds=60)
    assert own is not None and own.moved_px > 40
    e = (own.flat / flat)[40:-40, 40:-40]
    assert e.std() / e.mean() < 0.2 * (flat[40:-40, 40:-40]).std()
    assert light.flat_from_frames(frames[:1] * 5, np.zeros((5, 2))) is None  # it stood still


def test_disk_and_prominences_in_one_picture(whole):
    s = stack_of(whole, tilt=0.05)
    st = prepare(s)
    p = finish_sun(s, SunSettings(colour="none", halpha=True, even_limb=1.0), steps=st)
    assert isinstance(p, Picture) and p.image.shape == whole.shape and p.image.dtype == np.float32
    assert 0 <= p.image.min() and p.image.max() <= 1
    d = st.circle.distance(whole.shape)
    # the disk is as bright near the limb as in the middle
    ring = lambda a, b: float(np.median(p.image[(d > a) & (d < b)]))  # noqa: E731
    assert abs(ring(0.9, 0.96) / ring(0, 0.3) - 1) < 0.08
    # a prominence of a few percent of the disk is plainly seen, the sky beside it is black
    out = (d > 1.02) & (d < 1.08)
    strong = out & (whole > 0.03)
    assert strong.sum() > 100 and np.median(p.image[strong]) > 0.35
    assert np.median(p.image[(d > 1.15) & (d < 1.2)]) < 0.03
    # neither a dark nor a bright line at the limb: going outward the usual brightness only falls
    at = [ring(a, a + 0.004) for a in np.arange(0.97, 1.03, 0.004)]
    assert max(b - a for a, b in zip(at[:-1], at[1:])) < 0.06
    faint = finish_sun(s, SunSettings(colour="none", halpha=True, prominences=0), steps=st)
    assert np.median(faint.image[strong]) < np.median(p.image[strong])


def test_prominences_that_no_file_calls_h_alpha_are_told(sun, whole):
    """Without a filter in the files the Sun is finished as white light, with a black sky: the prominences went without a
    word."""
    from planetary_stacker import pipeline
    from planetary_stacker.finish.recipe import built_in
    from planetary_stacker.model import FinishSettings
    s = stack_of(whole, halpha=False)
    p, _, notes = pipeline.finished(s, built_in("sun"))
    assert not p.info["halpha"] and len(notes) == 1 and "choose H-alpha on the Colour tab" in notes[0]
    assert pipeline.finished(s, built_in("sun"), ai=True)[2][-1] == notes[0]  # (the AI does not know the Sun: another way there)
    d = np.hypot(*(np.mgrid[:700, :700] - np.array([344.8, 350.3])[:, None, None])) / 280.0
    strong = (d > 1.02) & (d < 1.08) & (whole > 0.03)
    assert p.image[strong].max() == 0
    q = pipeline.finish_stack(s, FinishSettings(sun_light="halpha"))  # (what the note says to do shows them)
    assert q.image[strong].max(axis=1).mean() > 0.35 and "notes" not in q.info
    s.meta.put("filter", "Baader ND5", "file")
    assert "notes" not in pipeline.finish_stack(s, built_in("sun").finish).info  # (the files say what it is)
    y, x = np.mgrid[:700, :700].astype(np.float32)
    glow = 0.018 * np.exp(-(np.hypot(x - 350.3, y - 344.8) / 280 - 1) / 0.2) * (d > 1)
    for blur, more in ((1.2, 0), (4.0, 0), (1.2, glow)):  # real white light, in good and bad seeing, with a glow in the sky
        white = stack_of((draw(sun, _view(), (700, 700), halpha=False) + more).astype(np.float32), blur=blur, halpha=False)
        assert "notes" not in finish_sun(white, SunSettings()).info, blur


def test_part_of_the_disk_and_no_edge_at_all(sun):
    arc = stack_of(draw(sun, _view(300, 900, 800), (600, 700)), noise=0.002)
    p = finish_sun(arc, SunSettings(halpha=True))
    assert p.info["circle"]["arc_deg"] < 90 and p.image.shape == (600, 700, 3)
    white = stack_of(draw(sun, _view(300, 300, 2500), (500, 500), halpha=False), halpha=False)
    q = finish_sun(white, SunSettings(colour="none"))
    assert q.info["circle"] is None and not q.info["halpha"]
    assert 0.55 < np.median(q.image) < 0.85


def test_what_is_missing_stays_black(whole):
    s = stack_of(whole)
    s.weight[:120] = 0
    p = finish_sun(s)
    assert (p.image[:120] == 0).all()


def test_the_quick_ways_give_the_same_numbers():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((600, 630)).astype(np.float32)
    f = np.fft.rfft2(a)
    assert np.array_equal(together.rfft2(a), f) and np.array_equal(together.irfft2(f.copy(), a.shape), np.fft.irfft2(f, s=a.shape))
    assert np.array_equal(together.by_rows(lambda x, y: x * y, a, a), a * a)
    for n in (24, 25, 1000):
        assert light.median(a.ravel()[:n]) == np.median(a.ravel()[:n])
    v = np.where(rng.random((9, 50, 48)) < 0.4, np.nan, rng.standard_normal((9, 50, 48)))
    v[1:, 3, 4], v[:, 5, 6] = np.nan, 1.5
    assert np.array_equal(_low(v, 0.35), np.nanpercentile(v, 35, axis=0))


def test_false_colour():
    x = np.linspace(0, 1, 500)[None].astype(np.float32)
    for name in COLOURS:
        c = false_colour(x, name)[0]
        assert c.shape == (500, 3) and np.allclose(c[0], 0, atol=1e-3) and c[-1].min() > 0.6
        assert (np.diff(c @ (0.3, 0.6, 0.1)) > -1e-4).all()  # brighter stays brighter
        assert (c[:, 0] >= c[:, 2] - 1e-6).all()
    assert false_colour(x, "none") is x


@pytest.mark.parametrize("put, name, yes", [
    ({"object": "sun", "filter": "H-alpha"}, "", True), ({"object": "sun", "filter": "Ha"}, "", True),
    ({"object": "sun", "filter": "ND5"}, "", False), ({"object": "jupiter", "filter": "H-alpha"}, "", False),
    ({"object": "sun", "telescope": "Lunt LS60"}, "", True), ({"object": "sun"}, "2025_sun_halpha_01.ser", True),
    ({"object": "sun"}, "Solar_Ha_1", True), ({"object": "sun"}, "sunspot.ser", False),
    ({"object": "sun"}, "shadow", False)])
def test_h_alpha_or_not(put, name, yes):
    m = Meta()
    for k, v in put.items():
        m.put(k, v, "file")
    assert is_sun_halpha(m, name) is yes


@pytest.mark.real
@pytest.mark.slow
def test_real_h_alpha_disk():
    from planetary_stacker.model import StackSettings
    from planetary_stacker.pipeline import stack_file
    ser = sorted(REAL.glob("2025-03-22_halpha_*/**/*.ser"))
    if not ser:
        pytest.skip("training_data is not here")
    s, _ = stack_file(ser[0], StackSettings(surface=True, percent=30))
    p = finish_sun(s, SunSettings(halpha=True))
    assert p.info["circle"]["arc_deg"] > 300 and p.info["circle"]["rms"] < 0.5
    assert 0.02 < p.info["prominences_top"] < 0.5


def test_pores_and_spots_keep_their_shades():
    """What is much darker than the quiet Sun (a spot, and a pore that the sharpening made darker still) is not cut to black."""
    from planetary_stacker.model import FinishSettings
    import cv2
    from planetary_stacker.sun.finish import _disk_curve
    rng = np.random.default_rng(3)
    disk = (1.0 + 0.03 * cv2.GaussianBlur(rng.standard_normal((200, 200)), (0, 0), 3.0) * 6).astype(np.float32)
    yy, xx = np.mgrid[0:200, 0:200]
    depth = np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 6.0 ** 2))
    disk -= (1.15 * depth).astype(np.float32)  # its middle is below zero, as after sharpening
    screen = _disk_curve(disk, np.ones(disk.shape, bool), 1.0, False, FinishSettings())[0]
    spot = depth > 0.3
    assert screen[spot].min() > 0.0 and screen.max() < 1.0  # nothing cut off
    row = screen[100, 100:116]
    assert (np.diff(row) > 0).mean() > 0.9  # brighter and brighter outwards: no flat black middle with a hard edge
    assert screen[100, 100] < 0.1 and abs(float(np.median(screen)) - 0.70) < 0.02  # dark all the same, the quiet Sun as before


def test_one_look_for_a_film_and_nothing_lifted_beside_the_disk_in_white_light(whole):
    """A picture taken through thin cloud (everything dimmer) gets the same look when it is given the first one's levels."""
    from planetary_stacker.sun.finish import Look
    whole = stack_of(whole, tilt=0.05)
    first = finish_sun(whole, SunSettings(halpha=True))
    look = Look.from_json(first.info["look"])
    assert look.white > 1.0 and 0.03 <= look.dark <= 1.0 and look.top > look.noise >= 0.0 and first.info["look"]["quiet"] > 0
    dim = replace(whole, image=whole.image * 0.7, half_a=whole.half_a * 0.7, half_b=whole.half_b * 0.7,
                  black=np.asarray(whole.black) * 0.7)
    same = finish_sun(dim, SunSettings(halpha=True), look=look)
    assert np.abs(same.image - first.image).mean() < 0.002
    other = finish_sun(dim, SunSettings(halpha=True), look=Look(white=look.white * 1.5, dark=1.0, top=look.top * 3))
    assert np.abs(other.image - first.image).mean() > 0.0025  # (the levels given are the ones used)
    white = finish_sun(whole, SunSettings(halpha=False))
    c = white.info["circle"]
    yy, xx = np.mgrid[:white.image.shape[0], :white.image.shape[1]]
    beside = np.hypot(xx - c["cx"], yy - c["cy"]) > 1.06 * c["radius"]
    assert white.image[beside].max() == 0.0


def _along(image: np.ndarray, c: dict, out: float) -> np.ndarray:
    """The brightness on a circle `out` px outside the Sun's edge, one value for each px of the way round."""
    import cv2
    t = np.linspace(0, 2 * math.pi, int(2 * math.pi * c["radius"]), endpoint=False)
    r = c["radius"] + out
    x, y = ((c[k] + r * f(t))[None].astype(np.float32) for k, f in (("cx", np.cos), ("cy", np.sin)))
    return cv2.remap(image, x, y, cv2.INTER_LINEAR)[0]


@pytest.mark.parametrize("prominences", [0.08, 0.0])
def test_noise_beside_the_disk_is_not_lifted_like_a_prominence(sun, prominences):
    clean = draw(sun, _view(), (700, 700), prominences=prominences)
    p = finish_sun(stack_of(clean, noise=0.003), SunSettings(colour="none", halpha=True))
    yy, xx = np.mgrid[:700, :700]
    d = np.hypot(xx - 350.3, yy - 344.8) / 280.0
    assert (p.image[(d > 1.13) & (clean < 0.005)] > 0.02).mean() < 0.001  # the sky is black, not full of specks
    strong = (d > 1.02) & (d < 1.08) & (clean > 0.03)
    if prominences:
        assert strong.sum() > 100 and np.median(p.image[strong]) > 0.35


def test_the_limb_is_not_torn_where_the_glow_is_taken_away(sun):
    clean = draw(sun, _view(), (700, 700), prominences=0.0)
    p = finish_sun(stack_of(clean, blur=2.5, noise=0.0005), SunSettings(colour="none", halpha=True))
    at = [_along(p.image, p.info["circle"], v) for v in range(3, 10)]
    middle = [float(np.median(v)) for v in at]
    assert all(a >= b - 0.01 for a, b in zip(middle[:-1], middle[1:])) and middle[0] > 0.1  # a soft edge that only falls ...
    assert max(float(np.std(v)) for v in at) < 0.02  # ... and the same all the way round


def test_the_levels_of_the_sun_do_what_they_say(whole):
    """White lower: the bright areas brighter, the quiet Sun as it was. Prominences: brighter all the way, without a jump."""
    from planetary_stacker.model import FinishSettings
    s = stack_of(whole, noise=0.0005)
    sun = SunSettings(colour="none", halpha=True)
    st = prepare(s, sun)
    first = finish_sun(s, sun, steps=st)
    d = st.circle.distance(whole.shape)
    white = first.settings.white
    top, usual = [], []
    for k in (1.3, 1.0, 0.92, 0.85):
        image = finish_sun(s, sun, FinishSettings(white=k * white), steps=st).image
        top.append(float(np.percentile(image[d < 0.95], 99)))
        usual.append(float(np.median(image[d < 0.95])))
        assert k != 1.0 or np.abs(image - first.image).max() < 1e-4  # the white that was found, typed in: the same picture
    assert all(a < b for a, b in zip(top[:-1], top[1:])) and max(usual) - min(usual) < 0.01
    out = (d > 1.03) & (d < 1.10) & (whole > 0.008) & (whole < 0.03)
    seen = [float(np.mean(finish_sun(s, replace(sun, prominences=v), steps=st).image[out]))
            for v in (0, 0.02, 0.3, 0.6, 1, 1.5, 2)]
    assert all(b > a - 0.01 for a, b in zip(seen[2:-1], seen[3:])) and abs(seen[1] - seen[0]) < 0.02
    assert seen[6] > 1.03 * seen[5] > 1.03 * 1.03 * seen[4]

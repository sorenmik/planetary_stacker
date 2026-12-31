"""The Moon's map under a mosaic, names and grid, the light at the edge of night, and finishing in blocks."""
from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from planetary_stacker.model import FinishSettings, Meta, Stack
from planetary_stacker.mosaic import make, moonmap
from planetary_stacker.mosaic.large import best_piece, finish_large
from planetary_stacker.mosaic.lunar_light import LunarLight, lunar_light
from planetary_stacker.mosaic.names import draw, moon_overlay
from planetary_stacker.mosaic.trial import make_trial, moon_picture

WHEN = datetime(2026, 12, 18, 19, 0, tzinfo=timezone.utc)
needs_maps = pytest.mark.skipif(moonmap.moon_maps() is None, reason="Planetary Imager's Moon maps are not on this computer")


def _frame(n: int = 1500):
    from planetary_imager.lunar.ephemeris import Site, moon_view
    from planetary_imager.lunar.frame import MoonFrame
    v = moon_view(WHEN, Site(50.0, 0.0))
    s = 2 * v.radius_arcsec * 1.04 / n
    return MoonFrame(v, np.array([[-s, 0], [0, -s]]), ((n - 1) / 2, (n - 1) / 2)), s


@needs_maps
@pytest.mark.slow
def test_mosaic_lies_on_the_map():
    from planetary_imager.lunar.render import render
    f, scale = _frame()
    moon = render(f.view, moonmap.moon_maps(), f.px_to_sky, f.centre, (1500, 1500))
    moon = (moon * 0.8 / np.percentile(moon[moon > 0], 99.5)).astype(np.float32)
    t = make_trial(moon, 620, 440, phase=f.view.illuminated, limb_pa_deg=f.view.bright_limb_pa, scale=scale,
                   time0=WHEN.timestamp() - 400, haze=0.0)
    for s in t.tiles:
        s.meta.put("north_deg", 0.0, "measured")
        s.meta.put("mirrored", False, "file")
    m = make.join(t.tiles, t.hints, make.MosaicOptions(workers=4))
    assert m.frame is not None, m.notes
    used = sorted(p.source for p in m.placed if p.source is not None)
    off = []
    for k, place in zip(used, m.places):
        x, y = (g.ravel() for g in np.meshgrid(np.linspace(20, 600, 9), np.linspace(20, 420, 7)))
        lat, lon, on = f.selen_of(*t.true[k].to_truth(x, y))
        u, v, _ = m.frame.px_of_selen(lat, lon)
        a, b = place.to_mosaic(x, y)
        flat = np.hypot(*(np.array(t.true[k].to_truth(x, y)) - 749.5)) < 0.95 * 1500 / 1.04 / 2
        off.append(np.hypot(u - a, v - b)[on & flat])
    off = np.concatenate(off)
    assert np.sqrt((off**2).mean()) < 1.5  # px of 2.3 km
    assert abs(m.frame.arcsec_per_px / scale - 1) < 0.003
    # kept with the stack, and found again
    again = moonmap.moon_frame(m.stack)
    assert np.allclose(again.px_of_selen(9.6, -20.1), m.frame.px_of_selen(9.6, -20.1))


def test_scale_from_the_size_of_the_moon():
    from planetary_imager.lunar.ephemeris import moon_view
    from planetary_stacker.mosaic.place import Place, Placing, look_at
    t = make_trial(moon_picture(1500), 620, 440)
    looks = [look_at(s) for s in t.tiles]
    placing = Placing([Place(q.matrix, (620, 440)) for q in t.true], 0, [], 0.0, ["craters"] * len(looks))
    home = moon_view(WHEN)
    s = moonmap._scale_by_limb(looks, placing, list(range(len(looks))), home)
    assert s == pytest.approx(home.radius_arcsec / (1500 / 1.04 / 2), rel=0.01)


def test_without_maps_neighbours_are_enough(monkeypatch):
    monkeypatch.setattr(moonmap, "moon_maps", lambda: None)
    t = make_trial(moon_picture(1500), 620, 440)
    m = make.join(t.tiles[3:6], t.hints, make.MosaicOptions(workers=4))
    assert m.frame is None and sum(p.state == "placed" for p in m.placed) == 3
    assert any("maps are not on this computer" in n for n in m.notes)
    assert moon_overlay(m.stack) is None


def test_maps_that_are_fetched_later_are_found(monkeypatch, tmp_path):
    from planetary_imager.lunar import maps
    file, tried = tmp_path / "maps", []

    def load(p):
        tried.append(p)
        if p.read_text() != "whole":
            raise ValueError("damaged")
        return "the maps"

    monkeypatch.setattr(moonmap, "_places", lambda: [file])
    monkeypatch.setattr(moonmap, "_maps", None)
    monkeypatch.setattr(moonmap, "_heights", None)
    monkeypatch.setattr(maps, "_load", load)
    monkeypatch.setattr(maps, "read", lambda _p: (None, np.zeros((8, 16), np.float32), None, 1.0))
    assert moonmap.moon_maps() is None
    file.write_text("half")
    assert moonmap.moon_maps() is None and moonmap.moon_maps() is None and len(tried) == 1  # (a damaged one is read once)
    file.write_text("whole")
    os.utime(file, (2e9, 2e9))
    assert moonmap.moon_maps() == "the maps" == moonmap.moon_maps() and len(tried) == 2


def test_names_grid_and_scale():
    f, _ = _frame()
    o = moon_overlay(f, 1500, 1500)
    at = {t.text: t for t in o.texts}
    assert {"Copernicus", "Tycho", "Mare Imbrium", "Apollo 11", "equator", "500 km"} <= set(at)
    x, y, _ = f.px_of_selen(9.62, -20.08)
    rim = next(c for c in o.circles if c.name == "Copernicus")
    assert abs(rim.x - x) < 2 and abs(rim.y - y) < 2
    assert np.ptp(rim.points[:, 1]) * f.km_per_px == pytest.approx(96, rel=0.1)
    assert o.bar.length * f.km_per_px == pytest.approx(500, rel=1e-3)
    assert "Aristarchus" not in at  # it is still night there
    boxes = [(t.x - 0.25 * t.size * len(t.text), t.y - 0.4 * t.size, t.x + 0.25 * t.size * len(t.text), t.y + 0.4 * t.size)
             for t in o.texts]
    assert not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                   for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert all(b[0] > 0 and b[1] > 0 and b[2] < 1500 and b[3] < 1500 for b in boxes)
    grey = np.full((1500, 1500), 0.4, np.float32)
    d = draw(grey, o)
    assert d.shape == (1500, 1500, 3) and 0.005 < (np.abs(d - 0.4).max(axis=2) > 0.1).mean() < 0.2 and (grey == 0.4).all()
    part = moon_overlay(f.offset(400, 500), 300, 300, grid=False, scale=False)
    assert not part.lines and part.bar is None and len(part.texts) < len(o.texts)


def test_terminator_is_lifted_and_rays_stay_white():
    moon = moon_picture(1400) / 0.8
    moon = np.clip(moon, 0, 1) ** (1 / 1.6)
    cv2.circle(moon, (1050, 700), 10, 0.98, -1)  # a small bright crater in full light
    out = lunar_light(moon, LunarLight(lift=0.7))
    slow = cv2.GaussianBlur(moon, (0, 0), 8)
    gain = cv2.GaussianBlur(out, (0, 0), 8) / np.maximum(slow, 1e-3)
    dim, full = (slow > 0.12) & (slow < 0.25), slow > 0.65
    assert dim.sum() > 1000 and np.median(gain[dim]) > 1.25
    assert abs(np.median(gain[full]) - 1) < 0.02 and out[700, 1050] == pytest.approx(moon[700, 1050], rel=0.02)
    night = moon < 0.004
    assert out[night].max() < 0.02 and out.max() <= 1
    # no bright seam along the limb
    assert (out / np.maximum(moon, 0.05))[full].max() < 1.3
    # shadows inside craters stay shadows: nothing changes from px to px, it is all multiplied by a slow number
    k = out[moon > 0.1] / moon[moon > 0.1]
    assert k.max() < 3 and np.array_equal(lunar_light(moon, LunarLight(lift=0)), moon)
    colour = lunar_light(np.dstack([moon] * 3), LunarLight(lift=0.7))
    assert np.allclose(colour[..., 1], out, atol=1e-4)
    LunarLight.from_json(LunarLight(0.3).to_json())


def _noisy(moon: np.ndarray, colour: bool = False) -> Stack:
    rng = np.random.default_rng(0)
    clean = cv2.GaussianBlur(moon, (0, 0), 1.3)
    clean = np.dstack([clean, clean * 0.9, clean * 0.8]) if colour else clean
    a, b = (clean + rng.normal(0, 0.004, clean.shape).astype(np.float32) for _ in range(2))
    meta = Meta()
    meta.put("object", "moon", "file")
    return Stack((a + b) / 2, a, b, np.ones(moon.shape, np.float32), 1.7e9, black=[0.0] * 3 if colour else 0.0, surface=True,
                 meta=meta)


@pytest.fixture(scope="module")
def big() -> Stack:
    s = _noisy(moon_picture(2600)[300:1900, 900:2500])
    s.weight[:200] = 0
    return s


def test_blocks_look_like_one_piece(big):
    from planetary_stacker.finish.finish import finish
    s = FinishSettings(local_contrast=0.25)
    whole, one = finish(big, s), finish_large(big, s, block=600, workers=4)
    two = finish_large(big, s, block=900, workers=2)
    # where the blocks end does not matter (a little more in the first rows beside the empty strip: what stands in it for the
    # sharpening is made up block by block)
    apart = np.abs(one.image - two.image)
    assert np.delete(apart, np.s_[200:208], axis=0).max() < 0.03 and apart.max() < 0.06 and apart.mean() < 5e-4
    lit = whole.image > 0.1
    lit[:260] = False
    assert np.abs(whole.image - one.image)[lit].mean() < 0.012
    assert (one.image[:200] == 0).all() and one.info["in_blocks"] > 4 and one.settings.psf_fwhm and one.curve
    y, x = best_piece(big, 512)
    assert (big.image[y, x] > 0.1).mean() > 0.6


def test_no_lines_along_a_missing_tile():
    """The sharpening must not take the end of the picture for a sharp edge."""
    from planetary_stacker.finish.finish import finish
    from planetary_stacker.mosaic.large import finish_mosaic
    whole = _noisy(moon_picture(2600)[700:1500, 1400:2200])
    on = np.ones(whole.weight.shape, bool)
    on[500:, 300:600] = False
    s = replace(whole, weight=on.astype(np.float32), **{k: getattr(whole, k) * on for k in ("image", "half_a", "half_b")})
    truth, plain = finish(whole).image, finish(s).image
    tiny = cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    beside = tiny & ~(cv2.erode(on.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
    beside[[0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, -8]] = False
    beside[:, [0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, -8]] = False
    before = float(np.sqrt(np.mean((plain - truth)[beside] ** 2)))
    for p in (finish_mosaic(s), finish_large(s, block=450, workers=2)):
        assert (p.image[~on] == 0).all()
        off = p.image - truth
        off -= np.median(off[beside])
        assert float(np.sqrt(np.mean(off[beside] ** 2))) < 0.5 * before


@pytest.mark.parametrize("s", [FinishSettings(auto=False, layers=[(2.0, 0.3), (1.5, 0.1)]),
                               FinishSettings(method="richardson-lucy"), FinishSettings(method="none")])
def test_other_methods_in_blocks(big, s):
    p = finish_large(big, s, block=800, workers=4)
    assert np.isfinite(p.image).all() and p.image.max() > 0.6


HAND = [[1.8, 0.3], [2.0, 0.2], [1.3, 0.1], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """How far two pictures are apart, of 255 (root mean square)."""
    return float(np.sqrt(np.mean((a - b) ** 2))) * 255


@pytest.mark.parametrize("change", [{}, {"auto": False}, {"auto": False, "layers": HAND},
                                    {"auto": False, "layers": [[1.5, 0.3], [1.3, 0.2]] + [[1.1, 0.0]] * 4, "linked": True},
                                    {"method": "none"}, {"method": "none", "auto": False, "layers": HAND}, {"black": 0.06},
                                    {"local_contrast": 0.6}])
def test_just_below_and_just_above_the_size_for_blocks_look_the_same(change):
    # By hand was up to 13 of 255 away (no clean edges, not begun at Auto's picture, `linked` and `denoise` not listened to),
    # a black level 6
    from planetary_stacker.finish.which import finisher_for
    s = FinishSettings(**change)
    stack = _noisy(moon_picture(1700)[60:860, 800:1600])  # with a piece of the limb and of the sky
    whole, blocks = finisher_for(stack).finish(s), finish_large(stack, s, block=400)
    assert _apart(whole.image, blocks.image) < 2.0
    assert blocks.settings.white == pytest.approx(whole.settings.white, rel=0.02)
    assert np.allclose(blocks.settings.layers, whole.settings.layers, atol=0.02)


@pytest.mark.parametrize("change", [{}, {"saturation": 2.0}, {"local_contrast": 0.6}, {"auto": False, "layers": HAND}])
def test_colours_smeared_by_the_air_come_out_the_same_in_blocks(change):
    # the smear was measured and never taken out, and what is white was looked for before the colours were made stronger
    from planetary_stacker.finish.which import finisher_for
    stack = _noisy(moon_picture(1700)[200:900, 600:1300], colour=True)
    stack.info["colour_shift_px"] = {"red": (0.0, 1.5), "green": (0.0, 0.0), "blue": (0.0, -1.8)}
    s = FinishSettings(**change)
    whole, blocks = finisher_for(stack).finish(s), finish_large(stack, s, block=350)
    assert blocks.info["smear_px"] == whole.info["smear_px"] and any(np.hypot(*v) > 0.6 for v in blocks.info["smear_px"])
    assert _apart(whole.image, blocks.image) < 0.65
    assert np.allclose(blocks.settings.balance, whole.settings.balance, rtol=0.005)


def test_by_hand_begins_with_the_picture_of_auto_in_blocks_too(big):
    s = FinishSettings(local_contrast=0.25)
    auto = finish_large(big, s, block=600)
    for hand in (replace(s, auto=False), replace(s, auto=False, layers=auto.settings.layers), auto.settings,
                 replace(auto.settings, auto=False)):
        assert np.abs(finish_large(big, hand, block=600).image - auto.image).max() * 255 < 0.1
    # a little further is a little different: no jump, and no block looks different from the next
    near = replace(s, auto=False, layers=[[a + 0.02, n] for a, n in auto.settings.layers])
    one, two = finish_large(big, near, block=600), finish_large(big, near, block=900)
    assert 0.0 < _apart(one.image, auto.image) < 2.0
    assert np.percentile(np.abs(one.image - two.image), 99.9) * 255 < 1.0


def test_six_strong_layers_leave_no_seams(big):
    for linked, layers in ((False, [[1.6, 0.5]] * 6), (True, [[1.2, 0.5]] * 6)):
        s = FinishSettings(auto=False, layers=layers, linked=linked)
        one, two = finish_large(big, s, block=500), finish_large(big, s, block=830)
        assert np.percentile(np.abs(one.image - two.image), 99.9) * 255 < 1.0


def test_no_line_at_the_stripes_of_the_local_contrast():
    # the last rows of the stripe before were read again after they had been finished: a line every 512 rows
    from planetary_stacker.finish.finish import finish
    stack = _noisy(moon_picture(1700)[200:900, 600:1300])
    s = FinishSettings(local_contrast=0.6, clean_limb=False)
    off = np.abs(finish(stack, s).image - finish_large(stack, s, block=350).image).mean(axis=1) * 255
    assert off[508:520].max() < 2.0 * np.median(off) + 0.2


def test_places_without_a_number_are_empty_places_in_blocks():
    clear = _noisy(moon_picture(1400)[200:900, 500:1200])
    whole = finish_large(clear, FinishSettings(), block=350)
    bad = replace(clear, image=clear.image.copy(), half_a=clear.half_a.copy())
    bad.image[300:303, 200:204], bad.half_a[:, :3], bad.image[600, 600] = np.nan, np.inf, np.nan
    p = finish_large(bad, FinishSettings(), block=350)
    assert np.isfinite(p.image).all()
    assert not p.image[300:303, 200:204].any() and not p.image[:, :3].any() and p.image[600, 600] == 0
    far = np.ones(p.image.shape, bool)
    far[290:313, 190:214] = far[590:611, 590:611] = far[:, :13] = False
    assert np.abs(p.image - whole.image)[far].mean() * 255 < 0.5
    assert np.isnan(bad.image[301, 201])  # (the stack itself is left as it is)


@pytest.mark.parametrize("halves, auto", [(True, True), (True, False), (False, True)])
def test_taking_out_noise_does_the_same_in_blocks(halves, auto):
    # by hand it did nothing, and nothing in a picture without halves
    from planetary_stacker.finish.finish import finish
    s = _noisy(moon_picture(1400)[200:900, 500:1200])
    s = s if halves else replace(s, half_a=s.image, half_b=s.image)
    none, much = (FinishSettings(auto=auto, layers=None if auto else HAND, denoise=v, white=0.8) for v in (0.0, 3.0))
    whole = finish(s, much).image - finish(s, none).image
    blocks = finish_large(s, much, block=350).image - finish_large(s, none, block=350).image
    assert _apart(whole, 0 * whole) > 0.1
    # (without halves the noise is made up: other random numbers of the same strength)
    assert _apart(whole, blocks) < (0.2 if halves else 0.35) * _apart(whole, 0 * whole)


@pytest.mark.parametrize("colour", [False, True])
def test_the_trained_noise_remover_does_the_same_in_blocks(colour):
    # the usual one did its work there, and nobody said so
    from planetary_stacker.finish.finish import finish
    stack = _noisy(moon_picture(1700)[300:800, 700:1200], colour)
    s = FinishSettings(trained_noise=True, white=0.8)
    whole, blocks = finish(stack, s), finish_large(stack, s, block=250)
    plain = replace(s, trained_noise=False)
    usual = finish_large(stack, plain, block=250)
    assert blocks.settings.trained_noise and not usual.settings.trained_noise
    # (as near as with the usual remover, and very near away from the picture's border; and the two removers do differ)
    within = np.s_[50:-50, 50:-50]
    assert _apart(whole.image[within], blocks.image[within]) < 0.08
    assert _apart(whole.image, blocks.image) < 1.5 * _apart(finish(stack, plain).image, usual.image)
    assert _apart(usual.image, blocks.image) > 0.2


def test_stopped_while_the_large_picture_is_measured(big):
    from planetary_stacker.jobs import Job, Stopped
    seen = []

    def on_progress(done: float, text: str) -> None:
        seen.append(done)
        if len(seen) == 3:
            job.stop()
    job = Job(on_progress)
    with pytest.raises(Stopped):
        finish_large(big, FinishSettings(), job)
    assert seen[-1] <= 0.1


def test_colour_in_blocks():
    p = finish_large(_noisy(moon_picture(1400)[200:1100, 500:1300], colour=True), FinishSettings(), block=500, workers=4)
    assert p.image.shape == (900, 800, 3) and np.isfinite(p.image).all()


def test_north_that_was_typed_in_is_known_on_the_map():
    m = Meta()
    m.put("north_from", "assumed", "imager")
    m.put("north_deg", 0.0, "assumed")
    assert not moonmap.orientation(m, 0.5)[1]
    m.put("north_deg", 90.0, "typed in")
    px_to_sky, known = moonmap.orientation(m, 0.5)
    assert known and np.allclose(px_to_sky @ (1.0, 0.0), (0.0, 0.5))  # (a px to the right is half an arcsec north)


def test_north_up_turns_the_map_too(monkeypatch):
    """Names and grid must lie on their craters after the mosaic was turned north up (and mirrored back)."""
    import math
    from planetary_imager.lunar.ephemeris import Site, moon_view
    from planetary_imager.lunar.frame import MoonFrame
    n = 1500
    v = moon_view(WHEN, Site(50.0, 0.0))
    s = 2 * v.radius_arcsec * 1.04 / n
    a = math.radians(200.0)  # north 200 degrees clockwise from up, mirrored: east is a quarter turn clockwise of north
    north = np.array([math.sin(a), -math.cos(a)])
    east = np.array([-north[1], north[0]])
    truth = MoonFrame(v, np.linalg.inv(np.column_stack([east, north])) * s, ((n - 1) / 2, (n - 1) / 2))
    t = make_trial(moon_picture(n), 620, 440, time0=WHEN.timestamp(), turn_deg=0.0)
    tiles, true = t.tiles[3:6], t.true[3:6]

    def on_the_map(tiles_, looks, placing, names, notes, job):  # the mosaic lies as its reference tile: the truth is known
        m = true[placing.ref].matrix
        centre = np.linalg.solve(m[:, :2], np.asarray(truth.centre) - m[:, 2])
        return MoonFrame(v, truth.px_to_sky @ m[:, :2], (float(centre[0]), float(centre[1])))
    monkeypatch.setattr(make, "_onto_the_map", on_the_map)
    for up in (False, True):
        m = make.join(tiles, None, make.MosaicOptions(workers=4, north_up=up))
        for k, place in zip((p.source for p in m.placed), m.places):
            x, y = (g.ravel() for g in np.meshgrid(np.linspace(20, 600, 5), np.linspace(20, 420, 5)))
            lat, lon, on = truth.selen_of(*true[k].to_truth(x, y))
            u, w, _ = m.frame.px_of_selen(lat[on], lon[on])
            p, q = place.to_mosaic(x[on], y[on])
            assert on.sum() > 5 and np.hypot(u - p, w - q).max() < 1.0
        if up:
            sky = m.frame.px_to_sky / m.frame.arcsec_per_px
            assert np.allclose(sky, [[-1, 0], [0, -1]], atol=0.01)  # east to the left, north up

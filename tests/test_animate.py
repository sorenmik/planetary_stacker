"""Animations: a small made-up night of Jupiter, compared with what the planet really looked like at every moment."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
from planetary_imager.bodies.moons import satellites
from planetary_imager.bodies.render import render

from planetary_stacker.animate import choose, make, pieces, text
from planetary_stacker.animate.make import AnimationSettings, make_frames, make_plan, play_order
from planetary_stacker.animate.paint import Painter
from planetary_stacker.animate.steady import align
from planetary_stacker.geometry.planet import PlanetView, outline_for
from planetary_stacker.io.recording import Recording
from planetary_stacker.model import FinishSettings, Meta, Outline, Picture, Stack, StackSettings

T0 = 1798252200.0  # 2026-12-26 02:30 UTC: Io and its shadow, Europa and its shadow are in front of Jupiter
SCALE = 0.36  # arcsec per px: a radius of about 60 px
SIZE = (190, 150)
BLACK = 0.02


def look(view: PlanetView, size: tuple[int, int], blur: float) -> np.ndarray:
    o = view.outline
    img = render(view.bv, view.px_to_sky(), (o.cx, o.cy), size[::-1], satellites(view.bv), draw_moons=True, supersample=3)
    return cv2.GaussianBlur(img[..., ::-1].copy(), (0, 0), blur)


def stack_at(t: float, rng, light=1.0, blur=1.3, noise=0.003, off=(0.0, 0.0, 0.0), north=15.0, mirrored=False, scale=SCALE,
             body="jupiter") -> Stack:
    """off: how wrong the outline is that comes with it: x, y in px, the pole's direction in degrees."""
    c = ((SIZE[0] - 1) / 2 + rng.uniform(-4, 4), (SIZE[1] - 1) / 2 + rng.uniform(-4, 4))
    o = outline_for(body, t, scale, north, mirrored, c)
    img = look(PlanetView.for_time(body, t, o), SIZE, blur) * 0.6 * light + BLACK
    a, b = (np.asarray(img + rng.normal(0, noise * math.sqrt(2), img.shape), np.float32) for _ in range(2))
    m = Meta()
    for k, v in (("object", body), ("scale", scale), ("north_deg", north), ("mirrored", mirrored),
                 ("telescope", "Newton 254 mm"), ("camera", "ASI662MC")):
        m.put(k, v, "imager")
    wrong = replace(o, cx=o.cx + off[0], cy=o.cy + off[1], pole_deg=o.pole_deg + off[2])
    return Stack((a + b) / 2, a, b, np.ones(SIZE[::-1], np.float32), time=t, first=t - 30, last=t + 30, frames_used=100,
                 frames_total=100, black=[BLACK] * 3, scale=scale, outline=wrong, meta=m)


def plain(s: Stack) -> tuple[Stack, Picture]:
    """The stack as it is, as if it were finished: so that the result can be compared with the truth."""
    return s, Picture(np.clip(s.image - BLACK, 0, None), FinishSettings(gamma=1.0))


@pytest.fixture(scope="module")
def night() -> list[Stack]:
    rng = np.random.default_rng(5)
    out = []
    for i in range(8):
        cloud = i == 4
        light = rng.uniform(0.85, 1.15) * (0.3 if cloud else 1.0)
        t, blur = T0 + 240 * i + rng.uniform(-15, 15), 2.4 if cloud else rng.uniform(1.1, 1.5)
        out.append(stack_at(t, rng, light, blur, off=(*rng.normal(0, 0.3, 2), rng.normal(0, 0.5))))
    return out


@pytest.fixture(scope="module")
def frames(night):
    with make_frames([plain(s) for s in night], AnimationSettings(between=2, text=["time", "moons", "scale"])) as f:
        yield f


def truth(f, i: int) -> tuple[np.ndarray, PlanetView]:
    v = f._painter.canvas.view_at(f.times[i])
    return look(v, f.size, 1.3), v


def test_clouds_are_left_out_and_filled(frames, night):
    recs = frames.info["recordings"]
    assert [r.get("left_out", "") for r in recs] == ["", "", "", "", "clouds", "", "", ""]
    assert any("clouds" in n and "beside them" in n for n in frames.notes)
    assert len(frames) == 7 * 3 + 1
    assert sum(frames.filled) == 3 and frames.filled[12]
    assert all(abs(sum(w for _, w, _ in m) - 1) < 1e-6 for m in frames.made_from)
    assert not any(name == recs[4]["name"] for m in frames.made_from for name, _, _ in m)


def test_in_between_pictures_are_like_the_truth(frames):
    fine = lambda a: a - cv2.GaussianBlur(a, (0, 0), 5)  # noqa: E731
    moved, light = [], []
    for i in range(0, len(frames), 2):
        want, v = truth(frames, i)
        got = np.power(frames.without_words(i), 1.0)
        rho = v.body_points(np.arange(frames.size[0])[None], np.arange(frames.size[1])[:, None])[2]
        inside = rho < 0.97
        k = float((got * want)[inside].sum() / (got * got)[inside].sum())
        err = np.sqrt((fine(got * k) - fine(want))[inside] ** 2).mean()
        assert err < 0.25 * fine(want)[inside].std(), i  # with moons, shadows and the limb
        p, _, alike = align(fine(want.mean(2)), fine(got.mean(2)), (rho < 0.85).astype(np.float32), v.outline.radius)
        moved.append(p)
        light.append(k)
        assert alike > 0.95
    moved = np.array(moved)
    wobble = np.sqrt(((moved[:, :2] - moved[:, :2].mean(axis=0)) ** 2).sum(axis=1).mean())
    assert wobble < 0.1
    assert np.degrees(moved[:, 2] / v.outline.radius).std() < 0.25
    assert np.ptp(light) / np.mean(light) < 0.02  # the recordings differ by 30 %


def test_moons_are_drawn_once(frames):
    """Io's shadow moves by more than its own size between recordings: fading or turning it with the clouds would show
    several."""
    from planetary_stacker.geometry.moons import moons_at
    for i in (4, 13, 17):
        want, v = truth(frames, i)
        got = frames.without_words(i)
        for m in moons_at(v):
            if m.kind == "shadow":
                x, y = round(m.x), round(m.y)
                box = np.s_[y - 5:y + 6, x - 5:x + 6]
                k = got[y - 9:y + 10, x - 9:x + 10].max() / want[y - 9:y + 10, x - 9:x + 10].max()
                assert abs(got[box].min() / k - want[box].min()) < 0.12, (i, m.name)


def test_order_of_making_does_not_matter(frames):
    p, some = frames._painter, range(0, len(frames), 4)
    again = Painter(p.shots, p.shelf, p.canvas, p.gamma, p.rotation)
    late = {i: again.picture(frames.times[i], frames._plan.parts[i]) for i in reversed(some)}
    again = Painter(p.shots, p.shelf, p.canvas, p.gamma, p.rotation)
    assert all(np.array_equal(again.picture(frames.times[i], frames._plan.parts[i]), late[i]) for i in some)


def test_moon_masks_do_not_pile_up(frames):
    """A mask as large as the picture for every recording: with hundreds of recordings that is gigabytes. Only those in use
    are kept, and the pictures are the same."""
    p = frames._painter
    few = Painter(p.shots, p.shelf, p.canvas, p.gamma, p.rotation, keep=3)
    for i in range(len(frames)):
        got = few.picture(frames.times[i], frames._plan.parts[i])
        if i in (2, 11, 20):
            assert np.array_equal(got, p.picture(frames.times[i], frames._plan.parts[i]))
        assert len(few._moons._d) <= max(3, len(frames._plan.parts[i]))
    assert len(p.shots) > 5


def test_words_and_list(frames):
    a, b = frames.without_words(3), frames.deep(3)
    assert a.shape == b.shape == (*frames.size[::-1], 3)
    assert np.abs(a - b)[-40:, :120].max() > 0.3 and np.abs(np.clip(a, 0, 1) - b)[:20].max() < 1e-6
    img = frames[3]
    assert img.dtype == np.uint8 and frames.ready(3) and frames[-1].shape == img.shape
    assert len(frames[1:3]) == 2
    assert frames.size[0] % 2 == frames.size[1] % 2 == 0


def test_saved_with_what_it_was_made_of(frames, tmp_path):
    path = frames.save(tmp_path / "night")
    ok, a = cv2.imreadanimation(str(path))
    assert ok and len(a.frames) == len(frames.play) == 2 * len(frames) - 2
    d = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    assert len(d["pictures"]) == len(frames) and sum(p.get("filled", False) for p in d["pictures"]) == 3
    assert d["in_between"] == "turned" and d["recordings"][4]["left_out"] == "clouds"
    assert "AppData" not in json.dumps(d) and "Users" not in json.dumps(d)


def test_same_look_from_plain_stacks(night):
    """The real finishing, one look for all."""
    with make_frames(night[:3], AnimationSettings(between=1, even_sharpness=True)) as f:
        level = [float(f.without_words(i)[60:90, 80:110].mean()) for i in range(len(f))]
        assert np.ptp(level) < 0.03 * np.mean(level)
        assert f.info["gamma"] > 1


@pytest.mark.parametrize("leave_out", [True, False])
def test_a_recording_that_shows_nothing_does_not_stop_the_others(night, leave_out):
    dark = np.full_like(night[1].image, BLACK)
    empty = replace(night[1], image=dark, half_a=dark, half_b=dark, outline=None)
    given = [plain(night[0]), empty, plain(night[2]), plain(night[3])]
    with make_frames(given, AnimationSettings(between=1, leave_out=leave_out)) as f:
        assert f.info["in_between"] == "turned" and len(f._painter.shots) == 3
        assert any("1 recording without a planet to be found" in n for n in f.notes)


def test_gap_too_wide_or_not_wanted(night):
    three = [night[0], night[1], night[6], night[7]]
    with make_frames([plain(s) for s in three], AnimationSettings(between=3, fill_gaps=False)) as f:
        assert any("jumps" in n for n in f.notes)
        inside = [t for t in f.times if three[1].time + 1 < t < three[2].time - 1]
        assert not inside
        assert all(min(abs(t - s.time) for t in f.times) < 61 for s in three)
    plan = make_plan([0.0, 240.0, 9000.0, 9240.0], [], AnimationSettings(), True, 870.5 / 86400)
    assert any("turned too far" in n for n in plan.notes)


def test_a_picture_beyond_a_jump_has_no_neighbours_to_fit_to(night):
    rng = np.random.default_rng(4)
    far, odd = stack_at(T0 + 5 * 3600, rng), stack_at(night[2].time, rng, noise=3.0)  # (the other side of it; only noise)
    for given, wrong in (([night[0], far], 0), ([night[0], night[1], far], 0), ([night[0], night[1], odd], 1)):
        with make_frames([plain(s) for s in given], AnimationSettings(between=1)) as f:
            assert sum("does not fit to its neighbours" in n for n in f.notes) == wrong, f.notes
            assert any("jumps" in n for n in f.notes) != wrong


def test_two_recordings_are_filled_in_only_as_far_as_the_planet_can_be_turned():
    """Also when there is no shorter distance to compare theirs with."""
    speed = 870.5 / 86400
    near = make_plan([0.0, 4800.0], [], AnimationSettings(between=5), True, speed)  # 48 degrees
    assert not near.notes and len(near.times) == 7 and len(near.parts[3]) == 2
    far = make_plan([0.0, 10800.0], [], AnimationSettings(between=5), True, speed)  # 109 degrees
    assert far.times == [0.0] * 4 + [10800.0] * 3 and [p for p in far.parts] == [[(0, 1.0)]] * 4 + [[(1, 1.0)]] * 3
    assert len(far.notes) == 1 and "gap of 180 minutes" in far.notes[0] and "turned too far" in far.notes[0]
    even = make_plan([7200.0 * i for i in range(6)], [], AnimationSettings(between=3), True, speed)
    assert len(even.times) == 21 and set(even.times) == {7200.0 * i for i in range(6)}
    assert len(even.notes) == 1 and "4 more gaps" in even.notes[0]
    assert not make_plan([0.0, 10800.0], [], AnimationSettings(between=0), True, speed).notes  # (nothing was to be filled in)


@pytest.mark.parametrize("laid", [True, False])  # (the Moon; Venus)
def test_what_does_not_turn_is_not_faded_from_one_night_to_the_next(laid):
    first = [60.0 * i for i in range(10)]
    plan = make_plan(first + [86400 + t for t in first], [], AnimationSettings(between=3), False, 0.0, None, laid)
    assert len(plan.times) == 74 and len(plan.notes) == 1 and "gap of 24 hours after 00:09; the animation jumps" in plan.notes[0]
    assert all(len({i < 10 for i, _ in p}) == 1 for p in plan.parts)
    # over some recordings that were lost to clouds it is
    plan = make_plan(first[:4] + first[7:], first[4:7], AnimationSettings(between=3), False, 0.0, None, laid)
    assert not plan.notes and len(plan.times) == 37


def steadied(n: int, minutes: float, wrong: float, mirrored: bool, rng) -> tuple[float, float]:
    """(how far the pole was put right, how far it is off afterwards), degrees, when it is off by `wrong` in all pictures
    alike."""
    from planetary_stacker.animate.shots import Shot, fit_light
    from planetary_stacker.animate.steady import steady
    shots, images, poles = [], [], []
    for i in range(n):
        off = (*rng.normal(0, 0.2, 2), wrong + rng.normal(0, 0.2))
        st = stack_at(T0 + 60 * minutes * i / (n - 1), rng, mirrored=mirrored, off=off)
        images.append(np.clip(st.image - BLACK, 0, None))
        view = PlanetView.for_time("jupiter", st.time, st.outline)
        shots.append(Shot(i, str(i), st.time, st.image.shape[:2], 3, view))
        shots[-1].limb = fit_light(images[-1], shots[-1])
        poles.append(outline_for("jupiter", st.time, SCALE, 15.0, mirrored).pole_deg)
    done = steady(shots, lambda s: images[s.key])
    return done.pole_put_right, float(np.mean([s.view.outline.pole_deg - p for s, p in zip(shots, poles)]))


@pytest.mark.parametrize("mirrored", [False, True])
def test_pole_wrong_in_all_pictures(mirrored):
    rng = np.random.default_rng(8)
    put_right, left = steadied(9, 100, 1.2, mirrored, rng)
    assert abs(left) < 0.2 and 0.9 < abs(put_right) < 1.5


def test_colours_that_lie_beside_each_other_in_one_picture():
    from planetary_stacker.animate.shots import warp
    rng, pictures = np.random.default_rng(11), []
    for i in range(5):
        s, p = plain(stack_at(T0 + 120 * i, rng, north=70.0, mirrored=True, noise=0.001))
        if i == 2:
            by = np.array([[1.0, 0, -0.5], [0, 1.0, 0.3]])  # blue lies 0.5 px to the right and 0.3 px higher
            p.image[..., 2] = warp(p.image[..., 2].copy(), by, SIZE, cv2.INTER_LANCZOS4, cv2.BORDER_REPLICATE)
        pictures.append((s, p))
    with make_frames(pictures, AnimationSettings(between=0)) as f:
        red, _, blue = f._painter.shots[2].fringe
        assert np.abs(blue - red - [0.5, -0.3]).max() < 0.12
        assert all(np.abs(np.ptp(f._painter.shots[i].fringe, axis=0)).max() < 0.15 for i in (0, 1, 3, 4))


def test_pole_is_left_alone_in_a_short_series():
    """In eight minutes the creep of a wrong pole is smaller than the errors of the outlines: it must not be made up."""
    _, left = steadied(5, 8, 0.0, False, np.random.default_rng(9))
    assert abs(left) < 0.5


def test_saturn_turns_between_still_rings():
    rng = np.random.default_rng(3)
    stacks = [stack_at(T0 + 600 * i, rng, scale=0.45, body="saturn", noise=0.002) for i in range(3)]
    with make_frames([plain(s) for s in stacks], AnimationSettings(between=1)) as f:
        assert f.info["in_between"] == "turned"
        want, v = truth(f, 1)
        got = f.without_words(1)
        k = float((got * want).sum() / (got * got).sum())
        assert np.sqrt(((got * k - want) ** 2).mean()) < 0.04 * want.max()
        a, b, c = (f.without_words(i) for i in (0, 1, 2))
        assert np.abs(b - (a + c) / 2).max() < 0.1 * want.max()  # nothing torn at the rings' edges


def test_what_cannot_be_turned_is_faded_or_held(night):
    moon = []
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.normal(0.5, 1.0, (200, 240)), (0, 0), 3).astype(np.float32)
    for i in range(3):
        d = np.float64([[1, 0, 5.3 * i], [0, 1, -3.1 * i]])
        how = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        img = np.clip(cv2.warpAffine(base, d, (240, 200), flags=how, borderMode=cv2.BORDER_REFLECT), 0.05, 1) * (1 + 0.1 * i)
        m = Meta()
        m.put("object", "moon", "imager")
        st = Stack(img, img, img, np.ones_like(img), time=T0 + 60 * i, meta=m, surface=True)
        moon.append((st, Picture(img, FinishSettings(gamma=1.0))))
    with make_frames(moon, AnimationSettings(between=1)) as f:
        assert any("held still" in n for n in f.notes) and f.info["in_between"] == "faded"
        a, b, c = f.without_words(0), f.without_words(1), f.without_words(4)
        inside = np.s_[20:-20, 20:-20]
        assert np.abs(a - c)[inside].mean() < 0.02 and np.abs(a - b)[inside].mean() < 0.02  # laid on each other, and as bright
    with make_frames(moon, AnimationSettings(between=1, still="hold")) as f:
        assert [len(m) for m in f.made_from] == [1] * 5


@pytest.mark.parametrize("assumed", [False, True])
def test_sunspots_are_held_still(assumed):
    from planetary_stacker.sun.trial import make_series
    trial = make_series(count=3, hours=3, size=400, radius=140, field_deg=20)
    if assumed:  # (nobody told the imager how the field turned: it wrote 0 for all of them)
        for s in trial.stacks:
            s.meta.pop("north_deg", None)
            s.meta.put("north_deg", 0.0, "assumed")
    given = [(s, Picture(s.image, FinishSettings(gamma=1.0))) for s in trial.stacks]
    with make_frames(given, AnimationSettings(between=1)) as f:
        assert f.info["object"] == "sun" and any("held still" in n for n in f.notes)
        a, b = f.without_words(0), f.without_words(len(f) - 1)
        h, w = a.shape[:2]
        y, x = np.mgrid[0:h, 0:w]
        disk = np.hypot(x - w / 2, y - h / 2) < 0.6 * 140
        moved = np.asarray(trial.stacks[0].image - trial.stacks[-1].image)
        assert (a - b)[disk].std() < 0.3 * moved[120:280, 120:280].std()


def test_sun_clouds_are_evened_and_a_flare_stays():
    """The disk and the prominences are as bright behind clouds; prominences that really flare up are brighter."""
    from planetary_stacker.sun import trial
    sun, stacks = trial.surface(1, halpha=True), []
    for k, (light, flare) in enumerate(((1.0, 1.0), (0.95, 1.0), (0.65, 1.0), (0.9, 3.0))):
        v = trial.SunView(180 + 3 * k, 178.0, 120.0, trial.Axis(25.0, 0.0), 0.0)
        clean = trial.draw(sun, v, (360, 360), True, prominences=0.08 * flare)
        stacks.append(trial.stack_of(clean * light, noise=0.0015, seed=k, time=T0 + 900 * k, halpha=True))
    with make_frames(stacks, AnimationSettings(between=0, each=1)) as f:
        level = np.array([p if p.ndim == 2 else p.mean(axis=2) for p in map(f.without_words, range(len(f)))])
        assert abs(f.info["steadied"]["light_before"] - (1 / 0.65 - 1)) < 0.03
    disk = level.mean(axis=0) > 0.3
    y, x = np.nonzero(disk)
    yy, xx = np.mgrid[:disk.shape[0], :disk.shape[1]]
    far = np.hypot(xx - (x.min() + x.max()) / 2, yy - (y.min() + y.max()) / 2) / 120
    beside = (far > 1.03) & (far < 1.2)
    beside &= level.mean(axis=0) > np.percentile(level.mean(axis=0)[beside], 97)
    assert np.ptp(level[:, far < 0.9].mean(axis=1)) < 0.003
    glow = level[:, beside].mean(axis=1)
    assert np.ptp(glow[:3]) < 0.01 and glow[3] > 1.2 * glow[:3].max(), glow


def test_moon_gets_brighter_as_the_sun_climbs():
    """Clouds are evened out, the ground that really gets brighter near the terminator is not, and the night side counts not."""
    rng = np.random.default_rng(3)
    rough = cv2.GaussianBlur(rng.normal(0, 1, (260, 340)), (0, 0), 3).astype(np.float32)
    slope = cv2.Sobel(rough, cv2.CV_32F, 1, 0, ksize=3) * 0.08
    clouds, stacks, truth_ = [1.0, 0.8, 0.95, 0.7, 0.9], [], []
    for i, light in enumerate(clouds):
        height = (np.arange(340, dtype=np.float32) - 200) / 340 * 0.5 + i * 1200 * 0.8 * math.radians(360 / 29.53) / 86400
        lit = np.clip(np.sin(height)[None, :] + slope * (height > 0), 0, None).astype(np.float32) * 2
        a, b = (lit * light + rng.normal(0, 0.002, lit.shape).astype(np.float32) for _ in range(2))
        m = Meta()
        m.put("object", "moon", "imager")
        stacks.append(Stack((a + b) / 2, a, b, np.ones_like(a), time=T0 + 1200 * i, meta=m, surface=True))
        truth_.append(lit)
    given = [(s, Picture(np.clip(s.image, 0, None), FinishSettings(gamma=1.0))) for s in stacks]
    with make_frames(given, AnimationSettings(between=0, each=1)) as f:
        assert len(f) == 5 and f.info["steadied"]["light_after"] < 0.01
        got = [f.without_words(i) for i in range(5)]
    dy, dx = ((a - b) // 2 for a, b in zip(truth_[0].shape, got[0].shape))
    want = [t[dy:dy + got[0].shape[0], dx:dx + got[0].shape[1]] for t in truth_]
    ground = want[0] > 0.05
    error = np.array([np.median(g[ground] / w[ground]) for g, w in zip(got, want)])
    assert np.ptp(error) / error.mean() < 0.03, error


def test_a_first_recording_at_another_scale_is_held_still_too(monkeypatch):
    monkeypatch.setitem(globals(), "SIZE", (480, 400))
    rng = np.random.default_rng(3)
    s = [stack_at(T0 + 240 * i, rng, off=(*rng.normal(0, 0.5, 2), rng.normal(0, 0.5)), scale=SCALE / k, blur=1.3 * k)
         for i, k in enumerate((3, 1, 1, 1, 1))]
    with make_frames([plain(x) for x in s], AnimationSettings(between=0, each=1)) as f:
        done = f.info["steadied"]
        assert len(f) == 5, f.notes  # (three times finer: a seventh of the detail in a pixel, but no bad seeing)
    assert done["wobble_before"] > 0.3 and done["wobble_after"] < 0.05


def test_north_up_and_not_mirrored(night):
    rng = np.random.default_rng(2)
    turned = [stack_at(T0 + 300 * i, rng, north=200.0, mirrored=True) for i in range(2)]
    straight = [stack_at(T0 + 300 * i, rng, north=0.0) for i in range(2)]
    pictures = []
    for s in (turned, straight):
        with make_frames([plain(x) for x in s], AnimationSettings(between=0, crop=1.3, up="north")) as f:
            pictures.append(f.without_words(0))
    a, b = (cv2.GaussianBlur(p, (0, 0), 1) for p in pictures)
    assert a.shape == b.shape and np.abs(a - b).mean() < 0.01


@pytest.mark.parametrize("mirrored", [False, True])
def test_the_film_is_the_same_way_up_as_the_pictures(mirrored):
    """Beside the finished pictures the planet must not suddenly lean to the other side, or be turned over."""
    rng = np.random.default_rng(3)
    s = [stack_at(T0 + 300 * i, rng, north=200.0, mirrored=mirrored) for i in range(3)]
    with make_frames([plain(x) for x in s], AnimationSettings(between=0, each=1)) as f:
        film, o = f.without_words(1), f._painter.canvas.view_at(f.times[1]).outline
    was, still = s[1].outline, plain(s[1])[1].image
    assert abs(o.pole_deg - was.pole_deg) < 0.5 and o.mirrored == was.mirrored == mirrored
    k = was.radius / o.radius
    m = np.float32([[k, 0, was.cx - k * o.cx], [0, k, was.cy - k * o.cy]])
    still = cv2.warpAffine(still, m, film.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    a, b = (cv2.GaussianBlur(np.asarray(p, np.float32), (0, 0), 1) for p in (film, still))
    a, b = a / a.mean(), b / b.mean()
    apart = np.abs(a - b).mean()
    assert apart < 0.05 and np.abs(a - b[::-1, ::-1]).mean() > 3 * apart


@pytest.mark.parametrize("known", [(0, 1, 2, 3, 4), (1, 4), (3,), ()])
def test_north_that_is_not_known_changes_no_other_picture(known):
    """A German mount turns the picture over at the meridian. The outline of one picture alone can have north at the wrong end."""
    rng = np.random.default_rng(3)
    s = [stack_at(T0 + 240 * i, rng, north=15.0 if i < 3 else 195.0, mirrored=True) for i in range(6)]
    right = [x.outline.pole_deg for x in s]
    for i, x in enumerate(s):
        x.info["outline"] = {"north_known": i in known, "mirrored_known": i in known}
        if i not in known:
            x.outline = replace(x.outline, pole_deg=(x.outline.pole_deg + 180 * (i % 2)) % 360, mirrored=False)
    for x in (s[i] for i in known[:1]):  # (typed in, where the imager had only assumed it)
        del x.info["outline"]
        x.meta.put("north_from", "assumed", "imager")
        x.meta.put("north_deg", x.meta.get_value("north_deg"), "typed in")
    with make_frames([plain(x) for x in s], AnimationSettings(between=0, steady=False)) as f:
        got, notes = [sh.view.outline for sh in f._painter.shots], " ".join(f.notes)
    if known:
        assert all(abs((o.pole_deg - p + 180) % 360 - 180) < 1 and o.mirrored for o, p in zip(got, right))
        assert f"North is not known for {6 - len(known)} of the 6 recordings" in notes
    else:  # (north and south may be swapped, but in all of them)
        turned = [(o.pole_deg - p + 1) % 360 for o, p in zip(got, right)]
        assert np.ptp(turned) < 2 and len({o.mirrored for o in got}) == 1 and "the planet turns on the picture is known" in notes
        assert (turned[0] < 2) == got[0].mirrored


def test_of_as_many_filters_the_first_is_animated():
    from itertools import permutations
    from types import SimpleNamespace
    mono = SimpleNamespace(colours=[1.0])
    for order in permutations("RGB"):
        some = [SimpleNamespace(body="jupiter", filter=f, time=T0 + 60 * i, notes=[], measured=mono)
                for i, f in enumerate(order * 2)]
        assert {f.filter for f in make._of_one_kind(some, [])[0]} == {order[0]}


def test_play_order():
    s = AnimationSettings(fps=10)
    assert [i for i, _ in play_order(4, s)] == [0, 1, 2, 3, 2, 1]
    assert play_order(3, replace(s, end="pause"))[-1] == (2, 1.1)
    assert play_order(4, replace(s, end="again", first=1, last=2)) == [(1, 0.1), (2, 0.1)]
    p = play_order(3, replace(s, pause=0.5))
    assert [round(d, 3) for _, d in p] == [0.6, 0.1, 0.6, 0.1]
    assert play_order(1, s) == [(0, 0.1)]


def test_plan_shares_change_smoothly():
    used = np.cumsum([0, 200, 260, 240, 700, 230, 250.0])
    for each in (1, 2, 3, 5):
        plan = make_plan(used, [], AnimationSettings(between=9, each=each), True)
        w = np.zeros((len(plan.times), len(used)))
        for row, p in zip(w, plan.parts):
            for i, share in p:
                row[i] = share
        assert np.abs(np.diff(w, axis=0)).max() < 0.27
        assert np.allclose(np.diff(plan.times), plan.times[1] - plan.times[0])  # the planet turns evenly
    plan = make_plan(used, [], AnimationSettings(seconds=2, fps=25), True)
    assert len(plan.times) == 50


def test_nothing_is_mixed_across_a_gap_that_is_not_filled():
    """Where the animation jumps, the pictures on either side are made of their own side's recordings only: the others show
    the planet (and its moons) as it was an hour or more away."""
    used = [0.0, 240.0, 480.0, 6000.0, 6240.0, 6480.0, 20000.0]  # 92 minutes, then one recording alone
    jumps = AnimationSettings(between=3, fill_gaps=False)
    for s, turns, laid in ((AnimationSettings(between=3), True, False), (jumps, True, False), (jumps, False, True),
                           (jumps, False, False), (AnimationSettings(between=0, fill_gaps=False, each=5), True, False)):
        plan = make_plan(used, [], s, turns, 870.5 / 86400, [1.0, 0.5, 0.9, 0.8, 1.0, 0.7, 0.6], laid)
        assert len(plan.notes) == 2 and all(np.abs(np.array(plan.times) - t).min() < 61 for t in (480, 6000, 6480, 20000))
        for t, parts in zip(plan.times, plan.parts):
            side = 0 if t < 3000 else 1 if t < 10000 else 2
            assert all((0 if used[i] < 3000 else 1 if used[i] < 10000 else 2) == side for i, _ in parts), (t, parts)
            assert abs(sum(w for _, w in parts) - 1) < 1e-9
        assert plan.parts[-1] == [(6, 1.0)]
    # a gap that is filled is made of both sides, as before
    plan = make_plan([0.0, 240.0, 480.0, 1500.0, 1740.0], [], AnimationSettings(between=3), True, 870.5 / 86400)
    assert not plan.notes and any({i for i, _ in p} >= {2, 3} for p in plan.parts)


def test_settings_of_the_window():
    from types import SimpleNamespace
    w = SimpleNamespace(anim_fps=12, anim_between=1, anim_each=2, anim_end="pause", anim_hold=False, anim_size=700,
                        anim_same=True, anim_even=False, anim_fill=False, anim_text=["time"], anim_format="gif")
    s = AnimationSettings.from_window(w)
    s.check()
    assert (s.fps, s.between, s.each, s.end, s.size, s.format, s.text) == (12, 1, 2, "pause", 700, "gif", ["time"])
    assert not (s.steady or s.even_light or s.leave_out or s.fill_gaps) and s.same_look
    assert s.up == "recorded" == AnimationSettings().up  # (as the finished pictures)
    w.anim_north = True
    assert AnimationSettings.from_window(w).up == "north"


def test_the_length_of_a_round_is_the_saved_one(night, tmp_path):
    """The speed can be changed in the window after the pictures were made."""
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.settings import Settings
    from planetary_stacker.jobs import Job
    with make_frames([plain(s) for s in night[:2]], AnimationSettings(between=1, fps=24, end="again")) as f:
        film = backend.Film(f, f.times, "jupiter", of=f)
        path = backend.save_film(film, "png", replace(Settings(), anim_fps=4, anim_end="back"), tmp_path, Job())
    said = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert said["settings"]["fps"] == 4 and said["round_s"] == 1.0  # (three pictures, there and back: 4 x 0.25 s)


@pytest.mark.parametrize("time, said", [(T0, "all have the same time"), (None, "have no times")])
def test_why_the_times_are_of_no_use(night, time, said):
    with make_frames([plain(replace(s, time=time)) for s in night[:2]], AnimationSettings(between=1)) as f:
        assert len(f) == 3 and any(f"The recordings {said}, so nothing can be turned" in n for n in f.notes), f.notes


def test_what_cannot_be_one_animation_is_told_before_it_is_stacked(tmp_path, monkeypatch):
    def why(*kinds):
        return choose.why_not_one(*map(list, zip(*kinds)))
    assert "different objects (Jupiter, Saturn)" in why(("jupiter", None, False), ("saturn", None, False))
    assert "in colour and some are not" in why(("jupiter", None, False), (None, None, True))
    assert "in colour and some are not" in why(("jupiter", None, False), ("jupiter", "R", True))
    assert not why(("jupiter", "R", True), ("jupiter", None, False), ("jupiter", "R", True))  # (only those with R are used)
    assert not why(("sun", None, False), ("sun", None, True)) and not why((None, None, True), ("mars", None, True))

    class Rec(Recording):
        def __init__(self, path):
            self.path, self.n, self.width, self.height, self.full = path, 200, 40, 40, 255
            self.colour, self.bayer, self.log = False, "RGGB" if path.stem == "b" else None, {}
            self.times = 1.8e9 + np.arange(200) + (1000 if path.stem == "b" else 0)
            self.meta = Meta()
            self.meta.put("object", "jupiter", "file")

        def close(self):
            pass

    monkeypatch.setattr("planetary_stacker.io.recording.open_recording", Rec)
    monkeypatch.setattr("planetary_stacker.core.stacker.stack_recording", lambda *a, **k: pytest.fail("it was stacked"))
    with pytest.raises(ValueError, match="in colour and some are not"):
        pieces.stack_pieces([tmp_path / "a.ser", tmp_path / "b.ser"], AnimationSettings(), tmp_path, None, StackSettings())


def test_a_long_recording_is_cut_alike_everywhere():
    """On the command line, in the window and by the batch, when nothing else is asked for."""
    from planetary_stacker.gui.settings import Settings
    from planetary_stacker.night.plan import Options
    s = AnimationSettings()
    assert (s.piece, s.every) == (Settings().anim_piece, Settings().anim_every) == (Options().anim_piece, Options().anim_every)


def test_settings_travel_and_are_checked():
    s = AnimationSettings(seconds=4.0, text=["time"], crop=1.5)
    assert AnimationSettings.from_json(json.loads(json.dumps(s.to_json())) | {"new": 1}) == s
    assert replace(s, text="time, scale").text == ["time", "scale"]
    for bad in ({"end": "x"}, {"text": ["weather"]}, {"fps": 0}, {"format": "mov"}, {"crop": 0.01}, {"loops": -1},
                {"loops": 70000}):
        with pytest.raises(ValueError):
            replace(s, **bad).check()
    with pytest.raises(ValueError, match="at least two"):
        make_frames([], s)


def test_leave_out():
    def m(light=1.0, detail=0.02, noise=0.002, setting=(10, 200), scale=0.3):
        return choose.Measured(light, np.ones(3), detail, noise, setting, scale)
    many = [m(1 + 0.03 * (i % 3), 0.02 - 0.0003 * i) for i in range(12)]
    assert choose.leave_out(many) == [""] * 12
    many[3], many[7] = m(0.3), m(1.0, 0.006)
    many[9] = m(0.4, setting=(4, 200))  # another exposure: darker, but not a cloud
    why = choose.leave_out(many)
    assert why[3] == "clouds" and why[7] == "bad seeing" and why[9] == ""
    many[1::2] = [m(0.25, 0.019, scale=0.15) for _ in range(6)]  # every other one through a Barlow lens: a quarter of the light
    many[5], many[8] = m(0.25, 0.005, scale=0.15), m(0.3)
    why = choose.leave_out(many)
    assert [i for i, w in enumerate(why) if w] == [5, 8] and (why[5], why[8]) == ("bad seeing", "clouds")
    assert sum(1 for w in choose.leave_out([m(0.1 ** (i % 2)) for i in range(10)]) if not w) >= 5
    assert choose.leave_out([m(), m(0.1)]) == ["", ""]


def _through_a_barlow(k: int) -> list[Stack]:
    """Six recordings in the same air, every other one with pixels k times as fine."""
    rng = np.random.default_rng(11)
    return [stack_at(T0 + 240 * i, rng, scale=SCALE / (k if i % 2 else 1), blur=1.6 * (k if i % 2 else 1),
                     noise=0.002 * (k if i % 2 else 1)) for i in range(6)]


def test_detail_is_compared_at_one_scale(monkeypatch):
    """The same planet in the same air counts the same, whatever the size of the pixels."""
    monkeypatch.setitem(globals(), "SIZE", (420, 340))
    stacks = _through_a_barlow(2)
    own = [choose.measure(s, PlanetView.for_time("jupiter", s.time, s.outline)) for s in stacks]
    assert own[1].detail < 0.5 * own[0].detail  # (a pixel shows less of it)
    there = [choose.at_scale(m, s, PlanetView.for_time("jupiter", s.time, s.outline), SCALE / 1.5) for m, s in zip(own, stacks)]
    assert np.ptp([m.detail for m in there]) < 0.12 * there[0].detail, [m.detail for m in there]
    assert np.ptp([m.noise for m in there]) < 0.5 * there[0].noise, [m.noise for m in there]
    with make_frames([plain(s) for s in stacks], AnimationSettings(between=0)) as f:
        shots = f._painter.shots
        assert len(f.info["recordings"]) == 6 and min(s.quality for s in shots) > 0.75, [s.quality for s in shots]
        assert max(s.soften * s.scale for s in shots) < 0.6 * SCALE, [s.soften * s.scale for s in shots]
    # one of them in bad seeing is found all the same
    stacks[3] = stack_at(stacks[3].time, np.random.default_rng(1), scale=SCALE / 2, blur=9.0, noise=0.004)
    with make_frames([plain(s) for s in stacks], AnimationSettings(between=0)) as f:
        assert [r.get("left_out") for r in f.info["recordings"]] == [None] * 3 + ["bad seeing"] + [None] * 2


# --- pieces of a long recording -----------------------------------------------------------------------------------------------


class Made(Recording):
    def __init__(self, n: int, t0: float, north=None) -> None:
        from pathlib import Path
        self.path, self.n, self.width, self.height = Path("long.ser"), n, 8, 6
        self.times, self.meta, self.log = t0 + np.arange(n) * 0.1, Meta(), {"x": np.arange(n) * 1.0}
        self.notes = ["a note"]
        for k, v in (("north_deg", north), ("north_end_deg", north and north + 10)):
            self.meta.put(k, v, "imager")

    def raw(self, i: int) -> np.ndarray:
        return np.full((6, 8), i % 251, np.uint8)


def test_cut_and_join():
    rec = Made(3000, T0, north=355.0)
    parts = pieces.cut(rec, 60, 15)
    assert len(parts) == 17 and parts[0].start == 0 and parts[-1].start + parts[-1].n == 3000
    p = parts[5]
    assert p.raw(3)[0, 0] == (p.start + 3) % 251 and p.log["x"][0] == p.start and p.notes == ["a note"]
    assert p.meta.get_value("start") == p.times[0]
    assert abs((p.meta.get_value("north_deg") - 355 - 10 * p.start / 2999 + 180) % 360 - 180) < 1e-6
    with pytest.raises(IndexError):
        p.raw(p.n)
    assert len(pieces.cut(rec, 400, 15)) == 1
    three = [Made(600, T0 + 61 * k) for k in range(3)]
    joined = pieces.join(three + [Made(600, T0 + 900)], 15)
    assert [r.n for r in joined] == [1800, 600]
    assert joined[0].raw(1201)[0, 0] == 1 and len(joined[0].log["x"]) == 1800
    assert len(pieces.cut(joined[0], 60, 15)) > 6


@pytest.fixture(scope="module")
def long_one(tmp_path_factory):
    """One recording of five minutes, 50 frames in each of them."""
    from planetary_stacker.gui.trial import small_night
    return small_night(tmp_path_factory.mktemp("long"), recordings=1, frames=250, seconds=300.0, size=(100, 112))[0]


def test_the_pieces_are_stacked_as_asked_for(long_one, tmp_path):
    """With the user's own settings and what the user typed in, as the window does it."""
    s = AnimationSettings(piece=60, every=60, between=1)
    choice = StackSettings(percent=40.0, use_flat=False, use_dark=False)
    known = {"mid": (T0, "typed in"), "north_deg": (90.0, "typed in")}
    made = pieces.stack_pieces([long_one], s, tmp_path, None, choice, {long_one: known})
    assert len(made.files) == 5 and made.names[1].endswith(" +60 s") and not made.notes
    stacks = [Stack.load(f) for f in made.files]
    assert np.allclose([st.time - T0 for st in stacks], [-120, -60, 0, 60, 120], atol=20)
    assert all(st.settings.percent == 40.0 and st.outline.pole_deg != 0 for st in stacks)
    assert all(st.meta.source("north_deg") == "typed in" for st in stacks)
    with make_frames(made.items(FinishSettings()), s) as f:
        assert len(f) == 9 and not any("turn" in n for n in f.notes)


def test_a_piece_in_clouds_does_not_spoil_the_film(long_one, tmp_path, monkeypatch):
    from planetary_stacker import pipeline
    from planetary_stacker.core import stacker
    real, place, calls = stacker.stack_recording, pipeline.place, []

    def some_clouds(rec, *a, **k):
        calls.append(rec)
        if len(calls) == 2:
            raise ValueError("no frame can be used")
        return real(rec, *a, **k)

    def not_found(st):
        out = place(st)
        if len(calls) == 4:
            st.outline = None
        return out

    monkeypatch.setattr(stacker, "stack_recording", some_clouds)
    monkeypatch.setattr(pipeline, "place", not_found)
    s = AnimationSettings(piece=60, every=60, between=1)
    made = pieces.stack_pieces([long_one], s, tmp_path)
    assert len(calls) == 5 and [n.rsplit("+", 1)[1] for n in made.names] == ["0 s", "120 s", "239 s"]
    assert made.notes == ["2 of 5 pieces could not be used: too few good frames, or no planet to be found"]


# --- words --------------------------------------------------------------------------------------------------------------------


def test_words():
    assert text.time_text(T0) == "2026-12-26 02:30 UTC"
    assert text.time_text(T0, "local").endswith(")")
    assert text.meridian_text({"I": 1.2, "II": 359.7, "III": 10}) == "CM I 1°  II 0°  III 10°"
    assert text.bar_for(1000, 0.1) == (100.0, "10″")
    length, what = text.bar_for(1000, 2.0)
    assert what == "5′" and length == 150
    img = np.zeros((200, 300, 3), np.float32)
    for corner in text.CORNERS:
        out = text.draw(img, text.Words(["Jupiter"], [(150.3, 100, "Io"), (-500, 0, "far")], (60, "10″")), corner)
        y, x = np.nonzero(out[..., 0] > 0.4)
        assert out.max() <= 1 and len(y)
        first = np.nonzero(out[:60] > 0.4) if corner.startswith("top") else np.nonzero(out[150:] > 0.4)
        assert len(first[0])
    assert text.draw(img, text.Words()) is img
    assert Outline(0, 0, 1).radius == 1


def test_words_get_a_strip_of_their_own_when_they_would_touch_the_planet(night):
    """In a tight frame the limb is nearer to the edge than the lines are high: they ran over the planet."""
    pics = [plain(s) for s in night[:3]]
    with make_frames(pics, AnimationSettings(between=0)) as bare:
        size = bare.size
        want = bare.without_words(1)
    for corner in ("bottom left", "top right"):
        with make_frames(pics, AnimationSettings(between=0, text=["time"], corner=corner)) as f:
            strip = f.size[1] - size[1]
            assert f.size[0] == size[0] and strip >= 20 and f[1].shape[:2] == f.size[::-1]
            got, clean = f.deep(1), f.without_words(1)
            rows = slice(strip, None) if corner.startswith("top") else slice(0, size[1])
            ink = np.abs(got - np.clip(clean, 0, 1)).max(axis=2)
            assert np.array_equal(clean[rows], want) and ink[rows].max() < 0.02  # nothing is written on the picture itself ...
            assert (ink > 0.3).sum() > 100  # ... but in the strip, which is sky
    # with room around the planet the words stand on the picture as before
    with make_frames(pics, AnimationSettings(between=0, text=["time"], crop=3.0)) as f, \
            make_frames(pics, AnimationSettings(between=0, crop=3.0)) as bare:
        assert f.size == bare.size and np.abs(f.deep(1) - bare.deep(1)).max() > 0.3


def test_a_shadow_at_the_limb_brings_no_globe_onto_the_sky(monkeypatch):
    """Io's shadow as it comes onto the disk. Drawn from the recordings in which it is well inside, it brought a round piece
    of their globe along, out over the limb: ten times the light of the sky there."""
    import sys

    from planetary_stacker.geometry.moons import moons_at
    monkeypatch.setattr(sys.modules[__name__], "SIZE", (300, 280))  # a large, sharp Jupiter: the shadow stands out
    rng = np.random.default_rng(7)
    view = PlanetView.for_time("jupiter", T0, stack_at(T0, rng, scale=0.2).outline)
    best = None  # the moment a shadow is nearest to the limb, within three hours around T0
    for dt in range(-5400, 5400, 30):
        for m in moons_at(view.at(T0 + dt)):
            if m.kind == "shadow" and m.visible and m.on_disk:
                rho = float(view.at(T0 + dt).body_points(np.array([[m.x]]), np.array([[m.y]]))[2][0, 0])
                if rho < 0.985 and (best is None or rho > best[0]):
                    best = (rho, T0 + dt, m.key)
    assert best is not None and best[0] > 0.93
    _, t, key = best
    stacks = [stack_at(t + 300 * i, rng, blur=0.9, scale=0.2) for i in (-1, 0, 1, 2)]
    with make_frames([plain(s) for s in stacks], AnimationSettings(between=1, each=3, leave_out=False)) as f:
        looked = 0
        for i in np.nonzero(np.abs(np.array(f.times) - t) < 200)[0]:
            got = f.without_words(int(i))
            v = f._painter.canvas.view_at(f.times[i])
            m = next(p for p in moons_at(v) if p.key == key)
            yy, xx = np.mgrid[:f.size[1], :f.size[0]]
            out = v.body_points(xx[:1], yy[:, :1])[2]
            ring = (out > 1.02) & (out < 1.06)  # just outside the limb: the same all the way round
            near, far = ring & (np.hypot(xx - m.x, yy - m.y) < 12), ring & (np.hypot(xx - m.x, yy - m.y) > 25)
            if near.sum() > 10:
                looked += 1
                assert got[near].max() < got[far].max() + 0.01, (i, got[near].max(), got[far].max())
        assert looked >= 2


def test_a_recording_without_a_time_is_left_out_not_the_times_of_all(night):
    """One picture whose time is not known made the whole film untimed: faded instead of turned, and no time written."""
    lost = replace(night[2], time=None, first=None, last=None)
    with make_frames([plain(s) for s in (*night[:2], lost, night[3])], AnimationSettings(between=1)) as f:
        assert f.info["in_between"] == "turned" and len(f.info["recordings"]) == 3
        assert abs(f.times[0] - night[0].time) < 1 and abs(f.times[-1] - night[3].time) < 1
        assert sum("it is not known when this was recorded" in n and "left out" in n for n in f.notes) == 1
    # with one timed picture only there is nothing to choose: all are kept, and faded as before
    with make_frames([plain(s) for s in (night[0], lost, replace(lost, black=lost.black))], AnimationSettings(between=1)) as f:
        assert f.info["in_between"] == "faded" and len(f.info["recordings"]) == 3


def test_a_moon_beside_the_limb_has_no_glow_of_the_globe_around_it(monkeypatch):
    """Io just before it goes in front of Jupiter. Drawn from the recordings in which it is nearer to the globe or on it, it
    had a round patch of their light around it on the sky."""
    import sys

    from planetary_stacker.geometry.moons import moons_at
    monkeypatch.setattr(sys.modules[__name__], "SIZE", (300, 280))
    rng = np.random.default_rng(7)
    view = PlanetView.for_time("jupiter", T0, stack_at(T0, rng, scale=0.2).outline)
    best = None  # the moment a moon is on the limb
    for dt in range(-20000, 20000, 30):
        v = view.at(T0 + dt)
        for m in moons_at(v):
            if m.kind == "moon" and m.visible and 0 <= m.x < SIZE[0] and 0 <= m.y < SIZE[1]:
                rho = float(v.body_points(np.array([[m.x]]), np.array([[m.y]]))[2][0, 0])
                if best is None or abs(rho - 1.0) < abs(best[0] - 1.0):
                    best = (rho, T0 + dt, m.key)
    assert best is not None and abs(best[0] - 1.0) < 0.01
    _, t, key = best
    stacks = [stack_at(t + 300 * i, rng, blur=0.9, scale=0.2) for i in (-2, -1, 0, 1, 2)]
    with make_frames([plain(s) for s in stacks], AnimationSettings(between=3, each=3, leave_out=False)) as f:
        looked = 0
        for i in range(len(f)):
            v = f._painter.canvas.view_at(f.times[i])
            m = next((p for p in moons_at(v) if p.key == key), None)
            if m is None or m.on_disk or abs(f.times[i] - t) > 320:
                continue
            yy, xx = np.mgrid[:f.size[1], :f.size[0]]
            out = v.body_points(xx[:1], yy[:, :1])[2]
            rho = float(v.body_points(np.array([[m.x]]), np.array([[m.y]]))[2][0, 0])
            if not 1.03 < rho < 1.08:
                continue
            far = np.hypot(xx - m.x, yy - m.y)
            beside = (far > m.radius + 3) & (far < m.radius + 5) & (out > rho)  # sky beside the moon, away from the globe
            sky = (out > 1.2) & (far > 25)
            looked += 1
            got = f.without_words(i)
            assert np.median(got[sky]) < 0.002 and got[beside].max() < 0.01, (i, got[beside].max())  # (it was 0.016 to 0.029)
        assert looked >= 2

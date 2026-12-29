"""Flashes of impacts on planets: found when they are there, and only then; told, shown and saved."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from planetary_stacker import long, pipeline  # noqa: E402
from planetary_stacker.animate import flash  # noqa: E402
from planetary_stacker.animate.opened import open_animation  # noqa: E402
from planetary_stacker.core import impact  # noqa: E402
from planetary_stacker.core.analyse import Analysis, analyse  # noqa: E402
from planetary_stacker.core.stacker import stack_recording  # noqa: E402
from planetary_stacker.io.parts import Part  # noqa: E402
from planetary_stacker.jobs import Stopped  # noqa: E402
from planetary_stacker.model import StackSettings  # noqa: E402
from test_core import SIZE, Memory, digital, planet, see  # noqa: E402

FPS = 25.0
MIDDLE = (SIZE - 1) / 2


def recording(seconds: float = 14.0, light=None, seed: int = 4, drift: float = 0.0, hot=None, scale: float = 1.0) -> Memory:
    """A planet that shivers and is now sharper, now less sharp. light(t) -> (x, y, brightness, sigma) of a spot, from the
    planet's middle, or None."""
    rng = np.random.default_rng(seed)
    truth = planet(rng) * scale
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    frames = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        sx, sy = 1.2 * rng.standard_normal(2) + (drift * t, 0.0)
        f = see(truth, sx, sy)
        f = cv2.GaussianBlur(f, (0, 0), 0.8 + 0.5 * abs(rng.standard_normal()))
        spot = light(t) if light is not None else None
        if spot is not None:
            x, y, bright, sigma = spot
            far = (xx - MIDDLE - sx - x) ** 2 + (yy - MIDDLE - sy - y) ** 2
            f += (bright * np.exp(-far / (2 * sigma ** 2))).astype(np.float32)
        if hot is not None:
            f[hot] = 0.9
        frames.append(digital(f, rng, 0.02))
    return Memory(np.array(frames), times=1.7e9 + np.arange(len(frames)) / FPS)


def spark(at: float = 7.0, x: float = 20.0, y: float = -12.0, bright: float = 0.25, rise: float = 0.3, fall: float = 0.7):
    return lambda t: (x, y, bright * float(np.exp(-((t - at) / (rise if t < at else fall)) ** 2)), 2.2)


@pytest.fixture(scope="module")
def hit():
    rec = recording(light=spark())
    return rec, analyse(rec)


def test_a_flash_is_found_with_its_time_its_place_and_its_length(hit):
    rec, a = hit
    e, = a.info["impacts"]
    assert abs(e["time"] - (1.7e9 + 7.0)) < 0.25 and abs(e["frame"] - 175) <= 6
    assert np.hypot(e["dx"] - 20, e["dy"] + 12) < 1.5
    assert 0.5 < e["seconds"] < 1.3 and e["first"] < e["frame"] < e["last"]
    assert "Possible impact at 2023-11-14 22:13:2" in impact.told(e) and "Frames" in impact.told(e)


def test_a_gap_beside_a_flash_is_no_part_of_it(hit):
    rec, a = hit
    whole, = a.info["impacts"]
    late = rec.times + np.where(np.arange(rec.n) < 184, 0.0, 3.0)  # (the camera paused while it faded)
    left = np.r_[0:110, 175:rec.n]  # (and here until it was brightest)
    for some in (Memory(rec.frames, times=late), Memory(rec.frames[left], times=rec.times[left])):
        e, = analyse(some).info["impacts"]
        assert 0.4 < e["seconds"] <= whole["seconds"] and abs(e["peak"] - whole["peak"]) < 0.05
        assert e["last"] < 184 and some.times[e["last"]] - some.times[e["first"]] < 1.0


def test_nothing_is_found_where_nothing_happened():
    assert analyse(recording(seed=5)).info["impacts"] == []


@pytest.mark.parametrize("name, light", [
    ("a satellite in front of the planet", lambda t: (40 * (t - 7), 5.0, 0.4, 1.6) if abs(t - 7) < 1.4 else None),
    ("a cloud's edge, brighter over a wide area", lambda t: (10.0, 10.0, 0.12, 22.0) if abs(t - 7) < 0.8 else None),
    ("a light that comes and stays", lambda t: (15.0, 5.0, 0.3, 2.2) if t > 7 else None),
    ("a single frame", lambda t: (15.0, 5.0, 0.4, 2.2) if abs(t - 7) < 0.5 / FPS else None),
])
def test_other_things_are_no_impacts(name, light):
    assert analyse(recording(light=light)).info["impacts"] == [], name


@pytest.mark.parametrize("speed", [9.0, 24.0])
def test_a_light_that_crosses_slowly_is_no_row_of_impacts(speed):
    assert analyse(recording(light=lambda t: (speed * (t - 7), 5.0, 0.4, 1.6))).info["impacts"] == []


def test_two_flashes_at_different_places_are_both_told():
    first, second = spark(at=4.0), spark(at=9.0, x=-25.0, y=18.0)
    some = analyse(recording(light=lambda t: first(t) if t < 6.5 else second(t))).info["impacts"]
    assert sorted((round(e["dx"], -1), round(e["dy"], -1)) for e in some) == [(-20.0, 20.0), (20.0, -10.0)]
    assert all("moves" not in e for e in some)


def test_lights_in_a_row_are_one_that_flies_through():
    """A satellite that turns shines up now and then on its way. Each time alone looks like an impact."""
    def light(t, x, y):
        return {"time": t, "dx": x, "dy": y, "size": 5.0, "frame": int(25 * t), "first": int(25 * t) - 5, "last": int(25 * t) + 5}

    row, other = [light(2.0, -30.0, 10.0), light(5.0, 1.0, -1.0), light(8.0, 30.0, -10.0)], light(6.0, -20.0, -30.0)
    assert impact.in_a_row([row[1], other, row[2], row[0]]) == [True, False, True, True]
    assert impact.in_a_row([row[0], other, row[2]]) == [False] * 3  # (of two nobody can say)
    assert impact.in_a_row([row[0], {**row[1], "time": 7.5}, row[2]]) == [False] * 3  # (not at one speed)
    assert impact.in_a_row([{**e, "time": None} for e in row]) == [False] * 3  # (a recording without times)
    # one part of it in each piece of a long recording
    pieces = [(100 * k, [{**e, **{n: e[n] - 100 * k for n in ("frame", "first", "last")}}]) for k, e in enumerate([*row, other])]
    assert [e["dx"] for e in impact.joined(pieces)] == [other["dx"]]


def test_a_hot_pixel_under_a_drifting_planet_is_no_impact():
    assert analyse(recording(drift=3.0, hot=(100, 110))).info["impacts"] == []


def test_the_stack_is_the_same_and_the_search_can_be_switched_off(hit, monkeypatch):
    rec, a = hit
    monkeypatch.setattr(impact, "LOOK", False)
    b = analyse(rec)
    assert "impacts" not in b.info
    for k in Analysis.ARRAYS:
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    one = StackSettings(percent=30, rounds=1)
    later = Memory(rec.frames, times=rec.times + 3600)  # (its time was corrected after it was measured)
    s, t = stack_recording(later, one, analysis=a), stack_recording(rec, one, analysis=b)
    assert np.abs(s.image - t.image).max() < 1e-6  # (the threads add up in another order each time: the last digit)
    assert len(s.info["impacts"]) == 1 and "impacts" not in t.info
    assert s.info["impacts"][0]["time"] == a.info["impacts"][0]["time"] + 3600
    assert pipeline.impacts_told(s)[0].startswith(impact.SAID) and pipeline.impacts_told(t) == []


def test_what_was_found_is_saved_with_the_analysis(hit, tmp_path):
    _, a = hit
    assert Analysis.load(a.save(tmp_path / "a.npz")).info["impacts"] == a.info["impacts"]


def test_a_flash_at_a_cut_is_found_once(hit):
    """A long recording is stacked in pieces: here one ends in the middle of the flash."""
    rec, _ = hit
    parts = [Part(rec, 0, 176), Part(rec, 176, rec.n)]
    seen = [(p.start, analyse(p).info["impacts"]) for p in parts]
    e, = impact.joined(seen + long._at_cut(rec, 176, StackSettings(), None, pipeline.Job()))
    assert abs(e["frame"] - 175) <= 6

    def stop(_part, text):
        raise Stopped

    with pytest.raises(Stopped):
        long._at_cut(rec, 176, StackSettings(), None, pipeline.Job(stop))
    # and one that was seen in a piece, and at the cut beside it, is told once
    assert len(impact.joined([(0, [e]), (100, [{**e, **{k: e[k] - 100 for k in ("frame", "first", "last")}}])])) == 1


def test_its_place_on_the_planet():
    from types import SimpleNamespace

    from planetary_stacker.geometry.planet import PlanetView, outline_for
    t = 1.7979e9
    o = outline_for("jupiter", t, 0.15, north_deg=20.0).moved(100, 100)
    view = PlanetView.for_time("jupiter", t, o, "II")
    x, y, _ = view.pixel(view.central_meridian + 15, 22.0)
    stack = SimpleNamespace(outline=o, settings=SimpleNamespace(enlarge=1.0), meta=SimpleNamespace(get_value=lambda _: "jupiter"),
                            info={"impacts": [{"x": float(x), "y": float(y), "time": t, "frame": 3}]})
    impact.place_on(stack)
    e = stack.info["impacts"][0]
    assert abs(e["lat"] - 22) < 0.2 and abs((e["lon"] - view.central_meridian - 15 + 180) % 360 - 180) < 0.2
    assert impact.where(e).endswith("(System II)")
    stack.outline = None  # (the place of before does not stay)
    impact.place_on(stack)
    assert impact.where(e) == ""


def test_the_animation_shows_it_twice_and_slowly_the_second_time(hit, tmp_path):
    rec, a = hit
    e = a.info["impacts"][0]
    path = flash.film(rec, e, tmp_path / "x.webp")
    film = open_animation(path)
    try:
        once = len(film) / (1 + flash.SLOWER)
        assert abs(once / film.fps - (e["seconds"] + 2 * flash.BEFORE_S)) < 0.6
        first, brightest = film[0].astype(int), film[round((flash.BEFORE_S + 0.4) * film.fps)].astype(int)
        gained = (brightest - first).max(axis=2)[:360]
        y, x = np.unravel_index(int(np.argmax(cv2.blur(gained.astype(np.float32), (5, 5)))), gained.shape)
        k = 360 / (2 * int(0.62 * 124) + 1)
        assert np.hypot(x - 180 - 20 * k, y - 180 + 12 * k) < 12
    finally:
        film.close()


def test_the_animation_lies_beside_the_results_and_is_made_once(hit, tmp_path, monkeypatch):
    from planetary_stacker.io import recording as opening
    rec, a = hit
    monkeypatch.setattr(opening, "open_recording", lambda _path: rec)
    stack = stack_recording(rec, StackSettings(percent=30, rounds=1), analysis=a)
    for _ in range(2):
        made = pipeline.Made([rec.path], stack)
        pipeline.write_impacts(made, tmp_path, "Jupiter")
        assert not made.notes and made.files["impact"].name.startswith("Jupiter-impact-2213")
    assert len(list(tmp_path.iterdir())) == 1
    both = pipeline.Made([rec.path, rec.path], stack)  # (made of several recordings: each has its own)
    pipeline.write_impacts(both, tmp_path, "Jupiter")
    assert not both.files


def test_the_test_bench_makes_impacts():
    from planetary_stacker.bench.recipes import RECIPES, _key
    from planetary_stacker.bench.simulate import Flash
    f = RECIPES["jupiter-impact"].shots[0].flashes[0]
    assert f.light(f.at) == 1 and f.light(f.at - 5) < 1e-6 and f.light(f.at + 8) < 1e-3
    long_enough = sum(Flash(5, 1, 1.2).light(t) > 0.5 for t in np.arange(0, 12, 0.01)) / 100
    assert abs(long_enough - 1.2) < 0.15
    # the recordings without one keep their names, so none has to be made again
    assert _key(RECIPES["jupiter-good"], False) == "b80fdd2556095e11"

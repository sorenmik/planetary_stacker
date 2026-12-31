"""Between the parts: each kind of stack is finished in its own way, and what the user says about a recording counts."""
from dataclasses import replace

import numpy as np
import pytest

from planetary_stacker import pipeline
from planetary_stacker.finish import which
from planetary_stacker.finish.finish import Finisher
from planetary_stacker.finish.recipe import built_in
from planetary_stacker.model import FinishSettings, Meta, Stack
from planetary_stacker.sun import trial
from planetary_stacker.sun.rotation import Axis


def ground(seed=1, size=200) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 2.5)
    return 0.4 + 0.1 * a / a.std()


def stack_of(img: np.ndarray, weight=None, **meta) -> Stack:
    rng = np.random.default_rng(5)
    a, b = (img + rng.normal(0, 0.003, img.shape).astype(np.float32) for _ in range(2))
    m = Meta()
    for k, v in meta.items():
        m.put(k, v, "file")
    return Stack(image=(a + b) / 2, half_a=a, half_b=b, weight=np.ones(img.shape[:2], np.float32) if weight is None else weight,
                 black=0.0, meta=m, surface=True)


def test_empty_places_stay_black_and_draw_no_lines():
    img, w = ground(), np.ones((200, 200), np.float32)
    w[:60, 120:] = 0
    s = stack_of(np.where(w > 0, img, 0).astype(np.float32), w, object="moon")
    assert isinstance(which.finisher_for(s), which.WithGaps)
    p = pipeline.finish_stack(s, FinishSettings())
    whole = pipeline.finish_stack(stack_of(img, object="moon"), FinishSettings())
    assert not p.image[w == 0].any()
    # right beside the empty corner it looks as it does without one
    near = (slice(62, 80), slice(125, 190))
    assert np.abs(p.image[near] - whole.image[near]).mean() < 0.02
    assert p.image[near].mean() == pytest.approx(whole.image[near].mean(), abs=0.02)


def test_a_line_without_frames_along_the_edge_is_filled_in():
    """Frames of a surface lie a little beside each other: the outermost px of a short recording can be without any."""
    whole = stack_of(ground(), object="moon")
    st = replace(whole, **{k: getattr(whole, k).copy() for k in Stack.ARRAYS})
    for part in (np.s_[:2], np.s_[:, -1], np.s_[70:73, 70:73], np.s_[-40:, :40]):  # (a hole and a missing corner are no line)
        for k in Stack.ARRAYS:
            getattr(st, k)[part] = 0
    pic, usual = pipeline.finish_stack(st, FinishSettings()).image, pipeline.finish_stack(whole, FinishSettings()).image
    for edge in (np.s_[:2, 1:-1], np.s_[1:-40, -1:]):  # (these were black)
        assert pic[edge].min() > 0.5 * usual[edge].min()
        assert np.abs(pic[edge] - usual[edge]).mean() < 0.8 * usual[edge].std()  # (any other ground would be 1.1 apart)
    assert not pic[71, 71] and not pic[-20:, :20].any()
    tif = pipeline.for_other_programs(st)
    assert tif[:2].min() > 0.2 and tif[:-40, -1].min() > 0.2 and tif[71, 71] < 0.02
    # nothing at all changes where nothing is missing along the edge
    assert which.edges_filled(whole) is whole


def test_the_same_line_at_the_edge_of_the_sun():
    st = stack_of(ground(), object="sun", filter="Ha")
    for k in Stack.ARRAYS:
        getattr(st, k)[:2] = 0
    pic = pipeline.finish_stack(st, FinishSettings(sun_colour="none")).image
    assert pic[:2].min() > 0.5 * pic[2:4].min() > 0


def test_an_ordinary_stack_and_a_large_one(monkeypatch):
    s = stack_of(ground(), object="moon")
    assert type(which.finisher_for(s)) is Finisher
    from planetary_stacker.mosaic import large
    monkeypatch.setattr(large, "LARGE", 30000)
    f = which.finisher_for(s)
    assert isinstance(f, which.Large)
    p = f.finish(FinishSettings())
    assert "in_blocks" in p.info and p.image.shape == (200, 200)
    assert f.before(p.settings).shape == (200, 200)


def test_the_sun_by_its_recipes_and_its_sliders(monkeypatch):
    view = trial.SunView(150, 145, 110, Axis(15, 4))
    s = trial.stack_of(trial.draw(trial.surface(3), view, (300, 300)))
    s.meta.put("object", "sun", "file")
    f = which.finisher_for(s)
    assert isinstance(f, which.Sun)
    from planetary_stacker.sun import finish as sf
    made, real, evened, even = [], sf.prepare, [], sf.evened
    monkeypatch.setattr(sf, "prepare", lambda *a, **k: made.append(1) or real(*a, **k))
    monkeypatch.setattr(sf, "evened", lambda *a, **k: evened.append(1) or even(*a, **k))
    look = built_in("sun-halpha").finish
    p = f.finish(look)
    assert p.image.shape == (300, 300, 3) and p.info["halpha"]
    assert None not in (p.settings.white, p.settings.black, p.settings.gamma)
    # light and colour alone are quick: nothing is sharpened again
    grey = f.finish(replace(look, saturation=0.0))
    assert len(made) == 1
    # another sharpening, and none for the left side of the picture, begin at the light that was evened out already
    f.finish(replace(look, strength=0.3))
    assert np.array_equal(f.before(p.settings), which.finisher_for(s).before(p.settings))
    assert len(made) == 4 and len(evened) == 2  # (one of them for the second finisher)
    assert np.allclose(grey.image[..., 0], grey.image[..., 2], atol=1e-5) and not np.allclose(p.image[..., 0], p.image[..., 2])
    # each of its sliders does something, and what was used gives the same picture again
    for change in ({"local_contrast": 0.9}, {"even_limb": 0.0}, {"prominences": 0.0}, {"invert": True}, {"sun_colour": "red"},
                   {"gamma": 1.8}, {"white": p.settings.white * 1.2}, {"black": p.settings.white * 0.05}, {"strength": 0.5}):
        assert np.abs(f.finish(replace(look, **change)).image - p.image).max() > 0.02, change
    assert np.allclose(f.finish(p.settings).image, p.image, atol=1e-4)
    assert f.finish(built_in("sun").finish).info["halpha"] is False
    six = f.versions("contrast", look)
    bright = [float(pic.image.mean()) for _, _, pic in six]
    assert len(six) == 6 and bright == sorted(bright, reverse=True)
    assert six[2][1] == look and np.array_equal(six[2][2].image, p.image)  # "As it is" is as it is
    assert f.before(p.settings).shape == p.image.shape
    # the blur that is shown, typed in, changes nothing: also where the telescope is known and has a part in it
    s.meta.put("aperture_mm", 40.0, "typed in")
    s.scale = 1.0
    p = which.finisher_for(s).finish(look)
    again = which.finisher_for(s).finish(replace(look, psf_fwhm=round(p.settings.psf_fwhm, 2)))
    assert p.settings.psf_fwhm == pytest.approx(p.info["blur_px"]) and p.settings.psf_fwhm > 3
    assert again.info["blur_px"] == pytest.approx(p.info["blur_px"], abs=0.02) and np.abs(again.image - p.image).max() < 0.02


def test_the_recipe_for_the_sun_in_halpha_is_found():
    m = Meta()
    m.put("object", "sun", "file")
    assert pipeline.object_key(m, "2026-06-01 spots") == "sun"
    assert pipeline.object_key(m, "2026-06-01 Ha disk") == "sun-halpha"
    m.put("filter", "H-alpha", "file")
    assert pipeline.object_key(m) == "sun-halpha"
    m.put("object", "moon", "file")
    assert pipeline.object_key(m) == "moon"


class Rec:
    def __init__(self, times=None, fps=None):
        self.n, self.times, self.meta = 5, times, Meta()
        if times is not None:
            for k, t in (("start", times[0]), ("mid", times[2]), ("end", times[-1])):
                self.meta.put(k, float(t), "file")
            self.meta.put("time_from", "file's date", "file")
        self.meta.put("fps", fps, "file")


def test_what_the_user_says_moves_every_frame():
    rec = Rec(np.arange(5) + 100.0)
    rec.meta.put("north_deg", 3.0, "imager")
    pipeline.tell(rec, {"mid": (1000.0, "typed in"), "object": ("jupiter", "file"), "north_deg": (12.0, "typed in")})
    assert rec.times.tolist() == [998, 999, 1000, 1001, 1002]
    got = {k: rec.meta.get_value(k) for k in ("start", "mid", "end", "object", "north_deg", "time_from")}
    assert got == {"start": 998, "mid": 1000, "end": 1002, "object": "jupiter", "north_deg": 12.0, "time_from": "typed in"}


def test_a_recording_without_times_gets_them_from_the_user():
    rec = Rec(fps=2.0)
    pipeline.tell(rec, {"mid": (1000.0, "typed in")})
    assert rec.times.tolist() == [999, 999.5, 1000, 1000.5, 1001]
    rec = Rec()
    pipeline.tell(rec, {"mid": (1000.0, "typed in")})
    assert rec.times.tolist() == [1000] * 5


def test_the_scale_measured_on_an_enlarged_stack_is_kept_as_the_recordings(monkeypatch):
    from planetary_stacker.geometry import fit
    from planetary_stacker.model import Outline, StackSettings
    s = replace(stack_of(ground(size=64), object="jupiter"), surface=False, time=1.7e9, settings=StackSettings(enlarge=2.0))
    monkeypatch.setattr(fit, "find_outline", lambda *a, **k: fit.FoundOutline(Outline(32, 32, 20), 0.1))
    assert pipeline.place(s) == []
    assert s.scale == 0.1 and s.meta.get_value("scale") == 0.2 and s.meta.source("scale") == "measured"


def test_what_stacking_noticed_is_told(monkeypatch, tmp_path):
    """Notes of the stacking itself (two objects, frames of another place) are told with the others, once."""
    from types import SimpleNamespace

    from planetary_stacker import pipeline
    from planetary_stacker.core import analyse, stacker
    from planetary_stacker.jobs import Job
    from planetary_stacker.model import StackSettings
    monkeypatch.setattr(analyse, "analyse", lambda *_, **__: None)
    monkeypatch.setattr(stacker, "fit_in_memory", lambda *_: None)
    monkeypatch.setattr(stacker, "stack_recording", lambda *_, **__: SimpleNamespace(info={"notes": ["two objects", "short"]}))
    monkeypatch.setattr(pipeline, "place", lambda _: ["no outline"])
    rec = SimpleNamespace(notes=["short"], times=None, n=9)
    _, notes = pipeline._stack(tmp_path / "a.ser", rec, StackSettings(use_flat=False, use_dark=False), Job(), None)
    assert notes == ["short", "two objects", "no outline"]


def test_a_large_sun_is_still_finished_as_the_sun(monkeypatch):
    """A mosaic of the Sun above the size for blocks lost its colour and its prominences."""
    from planetary_stacker.finish import which
    from planetary_stacker.model import Meta, Stack
    from planetary_stacker.mosaic import large
    monkeypatch.setattr(large, "is_large", lambda _: True)
    flat, meta = np.full((40, 40), 0.5, np.float32), Meta()
    meta.put("object", "sun", "file")
    sun = Stack(flat, flat, flat, np.ones((40, 40), np.float32), black=0.0, surface=True, scale=0.5, meta=meta)
    assert isinstance(which.finisher_for(sun), which.Sun)
    monkeypatch.setattr(which, "SUN_IN_ONE", 1000)
    assert isinstance(which.finisher_for(sun), which.Large)

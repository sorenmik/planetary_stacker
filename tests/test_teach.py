"""The lessons of the AI: their ground is as strong as the real one, and the truth lies where the planet is."""
import math
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from planetary_stacker.bench import scenes, teach, teach_ground, teach_recorded
from planetary_stacker.finish import ai, trial
from planetary_stacker.finish.blur import Blur
from planetary_stacker.model import StackSettings


@pytest.mark.parametrize("key", ["jupiter", "saturn", "mercury"])
def test_the_ground_is_as_strong_as_the_real_one(key):
    goal = np.array(teach_ground.REAL[key][0])
    got = np.array([teach_ground.strength(teach_ground.planet_map(key, seed))[0] for seed in range(5)])
    middle = np.exp(np.log(got).mean(axis=0))
    assert np.all((middle > 0.55 * goal) & (middle < 1.8 * goal)), (middle.round(2), goal)
    assert got.std(axis=0).min() > 0  # (each one is a little different)


def test_the_bench_draws_richer_clouds_than_there_are():
    """What the AI had learned from before: that is why the lessons have a ground of their own."""
    clouds, _ = teach_ground.strength(scenes.jupiter_map(w=2048))
    assert np.all(np.array(clouds[:4]) > 1.5 * np.array(teach_ground.REAL["jupiter"][0][:4]))


def test_a_ground_can_be_made_stronger_and_weaker():
    m = scenes.saturn_map.__wrapped__(3, 1024)
    along, belts = np.full(5, 1.0), np.full(5, 1.5)
    got = teach_ground.strength(teach_ground.as_strong(m, along, belts))
    assert np.allclose(got[0][1:], 1.0, atol=0.35) and np.allclose(got[1][2:], 1.5, atol=0.5)
    assert teach_ground.as_strong(m, along, belts).mean() == pytest.approx(m.mean(), rel=0.03)


def test_the_same_number_gives_the_same_ground():
    first = teach_ground.planet_map.__wrapped__("neptune", 7)
    assert np.array_equal(first, teach_ground.planet_map.__wrapped__("neptune", 7))
    assert not np.array_equal(first, teach_ground.planet_map.__wrapped__("neptune", 8))
    assert np.array_equal(teach_ground.rings.__wrapped__(7), teach_ground.rings.__wrapped__(7))


def test_the_bench_keeps_its_own_ground():
    """The numbers of the test bench can be compared from one version to the next only while its pictures stay the same."""
    t, scale = 1.77e9, 0.5
    look = scenes.Look(teach._turned(scale, 0.0, False), (40.0, 40.0), (80, 80))
    plain = scenes.Planet("jupiter", moons=False)
    own = plain._with_map(plain.view(t)).extras["bench_map"]
    assert own is scenes.jupiter_map()
    other = scenes.Planet("jupiter", moons=False, ground=3)
    assert not np.array_equal(plain.picture(t, look), other.picture(t, look))


@pytest.mark.parametrize("key", [k for k, _ in teach.PLANETS])
def test_every_object_has_lessons(key):
    rng = np.random.default_rng(4)
    truth = teach.draw(rng, key, 2)
    stack = teach.spoil(rng, truth)
    assert truth.image.shape[:2] == stack.weight.shape and np.isfinite(stack.image).all() and truth.on.any()
    assert {k for k, _ in teach.PLANETS} == {k for k, _ in teach_recorded.OBJECTS}
    assert sum(p for _, p in teach.PLANETS) == pytest.approx(1) == sum(p for _, p in teach_recorded.OBJECTS)


def test_what_the_ai_may_not_set_is_tried_in_the_lessons():
    """Else nobody would find out when it has learned to do it well."""
    x = np.array(ai.nets().middle)
    for i, k in enumerate(ai.KINDS):
        x[i] = k == "jupiter"
    assert set(ai.free(x)) == set(ai.FREE) - set(ai.STAYS.get("jupiter", ())) and set(ai.free(x, {})) == set(ai.FREE)
    tried = teach._asked(np.random.default_rng(1), x, ai.nets())
    assert {n for m in tried for n in m} == set(ai.FREE)


def _tiny(radius: float, blur: float):
    """A planet of a few pixels as the bench records it: (stack, what lies beside the recording, the truth's own pixels)."""
    big, o, scale = trial.planet("uranus", 2 * radius, (160, 180))
    small, at, _ = trial.planet("uranus", radius, (80, 90))
    stack = trial.observed(small, Blur(blur, 2.0), noise=0.001, outline=at, scale=2 * scale)
    beside = replace(o, cx=(o.cx + 0.5) / 2 - 0.5, cy=(o.cy + 0.5) / 2 - 0.5, radius=radius)
    truth = SimpleNamespace(perfect=big, diffraction=cv2.GaussianBlur(big, (0, 0), 1.5), enlarge=2, scale=2 * scale, outline=beside,
                            surface=False, colour=True, limit=4 * scale, info={"shot": {"key": "uranus"}})
    stack.settings = StackSettings()
    return stack, truth


@pytest.mark.parametrize("radius, blur", [(4.0, 6.0), (6.0, 7.0), (9.0, 5.0), (25.0, 4.0)])
def test_the_truth_of_a_tiny_planet_lies_on_the_planet(radius, blur):
    """Of a blurred dot the size cannot be seen: the search for it ran away, and the AI learned from truths of any size."""
    stack, truth = _tiny(radius, blur)
    got = teach_recorded.truth_on(stack, truth, stack.image - 0.02)
    lum = got.image.mean(axis=2)
    there = lum > 0.25 * lum.max()
    y, x = np.nonzero(there)
    assert math.sqrt(there.sum() / math.pi) == pytest.approx(radius, rel=0.12, abs=0.6)
    assert math.hypot(x.mean() - stack.outline.cx, y.mean() - stack.outline.cy) < 0.6


def test_a_truth_that_does_not_fit_teaches_nothing():
    stack, truth = _tiny(9.0, 3.0)
    stack.image = np.roll(stack.image, 30, axis=1)  # (something else is bright, far from where the outline says)
    with pytest.raises(ValueError, match="does not fit"):
        teach_recorded._check(truth.perfect.mean(axis=2)[::2, ::2], stack.image.mean(axis=2), stack.weight)

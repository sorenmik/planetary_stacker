import numpy as np
import pytest

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.model import FinishSettings, Meta, Outline, Stack, StackSettings


def test_a_better_source_wins_and_a_worse_one_does_not():
    m = Meta()
    m.put("scale", 0.1, "measured")
    m.put("scale", 0.2, "assumed")
    assert m.get_value("scale") == 0.1
    m.put("scale", 0.3, "imager")
    assert m.get_value("scale") == 0.3 and m.source("scale") == "imager"
    m.put("scale", None, "typed in")
    assert m.get_value("scale") == 0.3 and m.get_value("nothing", 7) == 7


def test_a_stack_comes_back_as_it_was(tmp_path):
    rng = np.random.default_rng(1)
    a, b = (rng.random((20, 30, 3), np.float32) for _ in range(2))
    m = Meta()
    m.put("object", "jupiter", "imager")
    s = Stack((a + b) / 2, a, b, np.ones((20, 30), np.float32), time=5.0, frames_used=3, frames_total=9, scale=0.1,
              outline=Outline(15, 10, 8, 0.93, 20.0), meta=m, settings=StackSettings(percent=12.0), info={"note": "è"})
    t = Stack.load(s.save(tmp_path / "x.npz"))
    assert np.array_equal(t.image, s.image) and np.array_equal(t.half_b, b) and t.outline == s.outline
    assert t.meta == m and t.settings == s.settings and t.info == s.info and t.colour and not list(tmp_path.glob("*.part"))


def test_settings_of_a_newer_version_are_read():
    assert FinishSettings.from_json(FinishSettings(strength=0.5).to_json() | {"new": 1}).strength == 0.5
    assert StackSettings.from_json({"percent": 5, "new": 1}).percent == 5


def test_an_outline_on_an_enlarged_picture():
    o = Outline(9.5, 9.5, 5).scaled(2)  # (the middle of 20 px is the middle of 40 px)
    assert (o.cx, o.cy, o.radius) == (19.5, 19.5, 10)


def test_progress_of_parts_and_stopping():
    seen = []
    job = Job(lambda done, text: seen.append((round(done, 3), text)))
    p = job.part(0.5, 1.0).part(0.0, 0.5)
    p.step(0.5, "Aligning")
    p.step(2.0)
    assert seen == [(0.625, "Aligning"), (0.75, "Aligning")]
    job.stop()
    with pytest.raises(Stopped):
        p.step(0.9)

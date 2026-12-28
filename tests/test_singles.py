"""The single stacks that a picture was turned and added up from, kept in its file (io/singles.py)."""
from __future__ import annotations

import zipfile

import numpy as np
import pytest

from planetary_stacker import pipeline
from planetary_stacker.finish.recipe import built_in
from planetary_stacker.geometry import simulate as sim
from planetary_stacker.geometry.planet import outline_for
from planetary_stacker.io import singles
from planetary_stacker.model import Meta, Stack

T0 = sim.utc(2024, 10, 29, 6, 25)
SHAPE, NOISE = (110, 120), 0.004


def stack(k: int, colour: bool = True, halves: bool = True) -> Stack:
    o = outline_for("jupiter", T0 + 60 * k, 0.5, 20.0, False, (60.0, 55.0))
    img = sim.picture("jupiter", T0 + 60 * k, o, SHAPE, blur=1.0)[0].astype(np.float32) * 0.5 + 0.02
    if not colour:
        img = img.mean(axis=2)
    noise = np.random.default_rng(k).normal(0, NOISE, img.shape).astype(np.float32)
    weight = np.full(SHAPE, 30.0 + k, np.float32)
    weight[:4] = 0.0
    meta = Meta()
    meta.put("object", "jupiter", "imager")
    a, b = (img + noise, img - noise) if halves else (img, img)
    return Stack(img, a, b, weight, time=T0 + 60 * k, frames_used=30, frames_total=100, black=0.02, scale=0.5, outline=o,
                 meta=meta, info={"frames_good": 90 + k})


@pytest.mark.parametrize("colour", [True, False])
def test_each_comes_back_as_it_was_far_finer_than_its_noise(colour):
    some = [stack(k, colour) for k in range(3)]
    kept = singles.Singles.of(some, names=["a", "b", "c"], shares=[0.2, 0.3, 0.5])
    assert len(kept) == 3 and [h["name"] for h in kept.heads] == ["a", "b", "c"] and kept.heads[2]["share"] == 0.5
    for k, was in enumerate(some):
        now = kept.load(k)
        for name in ("image", "half_a", "half_b"):
            a, b = getattr(now, name), getattr(was, name)
            assert a.shape == b.shape and a.dtype == np.float32 and np.abs(a - b).max() < 0.3 * NOISE
        assert np.array_equal(now.weight == 0, was.weight == 0) and np.allclose(now.weight, was.weight, rtol=0.01)
        assert (now.time, now.frames_used, now.scale, now.info, now.outline) == (was.time, was.frames_used, was.scale, was.info,
                                                                                 was.outline)
        assert now.meta.get_value("object") == "jupiter"
    full = sum(getattr(s, n).nbytes for s in some for n in s.ARRAYS)
    print(f"{kept.bytes() / full:.3f} of the room of the stacks in full")
    assert kept.bytes() < 0.2 * full


def test_a_stack_of_another_program_has_no_halves_and_stays_so():
    kept = singles.Singles.of([stack(0, halves=False)])
    assert "noise" not in kept.heads[0]["parts"] and not kept.load(0).has_halves


def test_they_go_into_the_project_file_and_on_into_the_next_one(tmp_path):
    whole = stack(1)
    whole.info["derotation"] = {"stacks": [{"weight": 0.25}, {"weight": 0.75}]}
    singles.keep(whole, [stack(0), stack(2)])
    first = pipeline.save_project(tmp_path / "a.stacker", whole, built_in("jupiter"), [])
    again, recipe, _head = pipeline.open_project(first)
    assert len(again.singles) == 2 and again.singles.what == singles.PIECE
    assert [h["share"] for h in again.singles.heads] == [0.25, 0.75]
    assert np.abs(again.singles.load(1).image - stack(2).image).max() < 0.3 * NOISE
    # saved again with another look: they are in the new file too, without being packed a second time
    second = pipeline.save_project(tmp_path / "b.stacker", again, recipe, [])
    with zipfile.ZipFile(first) as a, zipfile.ZipFile(second) as b:
        names = [n for n in a.namelist() if n.startswith("singles")]
        assert len(names) == 7 and all(a.read(n) == b.read(n) for n in names)
    # ... unless their file is gone: the picture is saved all the same
    first.unlink()
    lost = pipeline.save_project(tmp_path / "c.stacker", again, recipe, [])
    assert pipeline.open_project(lost)[0].singles is None


def test_a_file_without_them_opens_as_before(tmp_path):
    path = pipeline.save_project(tmp_path / "a.stacker", stack(0), built_in("jupiter"), [])
    assert pipeline.open_project(path)[0].singles is None

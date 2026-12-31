"""From the Record button of Planetary Imager's real window to the stacked picture: is what is true about a recording what this
program understands? (test_night.py and others make up the imager's files themselves, and so cannot notice when it changes.)"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from planetary_imager import stacker as button
from planetary_imager.capture import unfinished

from planetary_stacker import pipeline
from planetary_stacker.geometry.fit import find_outline
from planetary_stacker.geometry.planet import body_view_at, pole_deg_for
from planetary_stacker.io.recording import open_recording
from planetary_stacker.night.items import CLOUDS, CUT, DROPPED, FEW
from planetary_stacker.night.plan import Options, make_plan
from planetary_stacker.night.scan import scan_folder

pytestmark = pytest.mark.slow
CASES = ("night", "whole", "flip", "killed")  # (the longest first)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """case -> (the folder that the imager recorded into, what was true). As many windows at once as the computer can take."""
    root = tmp_path_factory.mktemp("imager")

    def run(case: str) -> tuple[Path, dict]:
        program = str(Path(__file__).with_name("imager_window.py"))
        r = subprocess.run([sys.executable, program, case, str(root / case)], stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=300)
        meant = root / case / "meant.json"
        assert meant.exists() and r.returncode == (case == "killed"), r.stdout[-2000:] + r.stderr[-4000:]
        return root / case / "captures", json.loads(meant.read_text())

    with ThreadPoolExecutor(max(1, min(len(CASES), (os.cpu_count() or 1) // 4))) as pool:
        runs = {case: pool.submit(run, case) for case in CASES}
        yield lambda case: runs[case].result()


@pytest.fixture(autouse=True)
def own_folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path_factory.mktemp("user")))


def turned(a: float, b: float) -> float:
    """How far apart two directions are, degrees."""
    return abs((a - b + 180) % 360 - 180)


def same(meta, true: dict) -> None:
    get = meta.get_value
    assert get("camera") == true["camera"] and get("gain") == true["gain"]
    assert get("exposure_ms") == pytest.approx(true["exposure_ms"], rel=1e-3)
    assert get("scale") == pytest.approx(true["scale"], rel=1e-3) and get("aperture_mm") == true["aperture_mm"]
    assert meta.source("scale") == meta.source("exposure_ms") == meta.source("mid") == "imager"
    assert true["after"] <= get("start") < get("mid") < get("end") <= true["before"] + 1.0  # (after a crash the end is worked out)


def test_what_is_true_is_what_arrives(recorded):
    out, true = recorded("whole")
    night = scan_folder(out)
    a, b = night.recordings
    for item in (a, b):
        assert (item.object, item.target, item.kind, item.sensor, item.bits) == ("jupiter", "Jupiter", "light", "RGGB", 8)
        assert item.clear == 1 and not item.has(CLOUDS) and not item.has(CUT)
        m = item.meta.get_value
        same(item.meta, true)
        assert turned(m("north_deg"), true["north_deg"]) < 0.1 and m("mirrored") == true["mirrored"]
        assert item.meta.source("north_deg") == "imager" and m("sequence_count") == 2
        assert item.seconds == pytest.approx(4, abs=0.3)
    assert [i.meta.get_value("sequence_index") for i in (a, b)] == [1, 2] and len(night.sequences) == 1
    assert "derotated" in [p.what for p in make_plan(night, Options()).pieces]

    r = open_recording(a.path)
    assert r.n == a.frames and np.isfinite(r.log["sharpness"]).mean() > 0.5
    stack, _ = pipeline.stack_file(a.path, pipeline.recipe_for(a.path).stack)
    assert stack.info["frames_good"] > 0.8 * a.frames
    # the picture itself says the same as the lines of the .txt: where its pole is tells north from south and left from right
    when = stack.meta.get_value("mid")
    found = find_outline(stack.image, "jupiter", when, mirrored=true["mirrored"])
    assert found.scale == pytest.approx(true["scale"], rel=0.02)
    pole = pole_deg_for(body_view_at("jupiter", when), true["north_deg"], true["mirrored"])
    assert turned(found.outline.pole_deg, pole) < 3


def test_a_meridian_flip_while_it_recorded(recorded):
    out, true = recorded("flip")
    [i] = scan_folder(out).recordings
    same(i.meta, true)
    over = i.meta.get_value("turned_over_s")
    assert i.start + over == pytest.approx(true["flipped"], abs=1.0)
    stack, notes = pipeline.stack_file(i.path, pipeline.recipe_for(i.path).stack)
    assert any("meridian flip" in n for n in notes) and stack.info["frames_good"] < 0.8 * i.frames


def test_filters_on_both_sides_of_midnight(recorded):
    """The button in the imager opens the folder with all three, and they become one colour picture. (Of B only the name
    tells it.)"""
    out, true = recorded("night")
    night = scan_folder(button.last_night(out))
    assert [i.filter for i in night.recordings] == ["R", "G", "B"] and {i.sensor for i in night.recordings} == {"mono"}
    assert [i.meta.source("filter") for i in night.recordings] == ["imager", "imager", "file"]
    assert len({i.path.parent.name for i in night.recordings}) == 2  # (the folders of two dates)
    for i in night.recordings:
        same(i.meta, true[i.filter])
    [colour] = [p for p in make_plan(night, Options()).pieces if p.what == "colour"]
    assert sorted(i.filter for i in colour.sources) == ["B", "G", "R"]


def test_the_imager_died_while_it_recorded(recorded):
    out, true = recorded("killed")
    [part] = out.rglob("*.ser.part")
    os.utime(part, (true["before"] - 600,) * 2)  # (nobody has written to it for a while)
    assert button.last_night(out) == part.parent
    [i] = scan_folder(out).recordings
    same(i.meta, true)
    assert "broken off" in i.problems[0] and "Not known" not in i.problems[0]
    r = open_recording(part)
    n, times = r.n, r.times
    r.close()
    assert n == i.frames > 30

    [u], _ = unfinished.find(out)  # the button "Finish it"
    done = unfinished.finish(u.path)
    [i] = scan_folder(out).recordings
    same(i.meta, true)
    assert i.path == done and i.frames == n and {p.kind for p in i.problems} <= {FEW, DROPPED}  # (a slow computer)
    assert np.allclose(open_recording(done).times, times, atol=0.05)

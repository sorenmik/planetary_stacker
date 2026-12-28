"""Finished stacks of other programs: one picture in a .tif, .png or .fits file."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from test_animate import T0, stack_at

from planetary_stacker import __main__ as main
from planetary_stacker import pipeline
from planetary_stacker.finish.detail import made_up_halves
from planetary_stacker.geometry.derotate import derotate, measure_detail, view_of
from planetary_stacker.io import ready
from planetary_stacker.io.recording import RecordingError
from planetary_stacker.io.save import save_linear, winjupos_name
from planetary_stacker.mosaic.trial import moon_picture


def run(*words) -> int:
    return main.main([str(w) for w in words])


def write(path, a: np.ndarray, top: float = 65535):
    """As other programs do: whole numbers of 16 bit, a grey picture often written as one in colour."""
    a = np.round(np.clip(a, 0, 1) * top).astype(np.uint16 if top > 255 else np.uint8)
    cv2.imwrite(str(path), a[..., ::-1] if a.ndim == 3 else np.dstack([a] * 3))
    return path


@pytest.fixture(scope="module")
def stacks(tmp_path_factory):
    """Four stacks of Jupiter as another program would leave them: names with the time and the filter, nothing else known, the
    outermost columns empty, as AutoStakkert leaves them."""
    folder, rng, out = tmp_path_factory.mktemp("other"), np.random.default_rng(3), []
    for k in range(4):
        s = stack_at(T0 + 300 * k, rng, noise=0.0015)
        a = s.image[..., 0].copy()
        a[:, :2] = 0
        out.append(write(folder / f"{winjupos_name(s.time, 'x', '').split('-x')[0]}-R-Jup_ap46.tif", a))
    return out


def test_what_a_stack_of_another_program_tells(stacks):
    s, notes = ready.read_ready(stacks[0])
    assert s.image.ndim == 2 and not s.surface and not s.has_halves and s.info["halves"] is False
    assert notes[0] == ready.UNTESTED and "could not be tested" in notes[0]
    assert (s.meta.get_value("object"), s.meta.get_value("filter")) == ("jupiter", "R")
    assert abs(s.time - T0) < 4  # (the name has tenths of a minute)
    assert s.black == pytest.approx(0.02, abs=0.003)
    assert s.image[:, 0].min() > 0.01 and (s.weight > 0).all()  # (the empty columns would be a step in the sky)
    s, recipe, head = pipeline.open_stack(stacks[0])
    assert s.outline is not None and s.outline.radius == pytest.approx(60, abs=6) and s.scale == pytest.approx(0.36, rel=0.03)
    assert recipe.object == "jupiter" and head["notes"][0] == ready.UNTESTED


def test_the_numbers_of_the_file_become_0_to_1(tmp_path):
    ramp = np.tile(np.linspace(0.1, 0.9, 80), (60, 1))
    for top in (255, 4095, 16383, 65535):  # (12 and 14 bits are stored in 16, not always moved up)
        s, notes = ready.read_ready(write(tmp_path / f"{top}.png", ramp, top))
        assert s.image.max() == pytest.approx(0.9, abs=0.01), top
        assert ("only 8 bits" in " ".join(notes)) == (top == 255)
    s, _ = ready.read_ready(save_linear(tmp_path / "2027-01-02-2030_5-Mars.fits", (ramp * 4000).astype(np.float32)))
    assert s.image.max() == pytest.approx(3600 / 4095, abs=0.01) and s.meta.get_value("object") == "mars"


def test_what_cannot_be_used_is_said(tmp_path):
    with pytest.raises(RecordingError, match="same brightness"):
        ready.read_ready(write(tmp_path / "flat.png", np.full((40, 40), 0.5)))
    (tmp_path / "bad.tif").write_bytes(b"II*\0 nothing")
    with pytest.raises(RecordingError):
        ready.read_ready(tmp_path / "bad.tif")
    assert not ready.is_ready(tmp_path) and not ready.is_ready(tmp_path / "gone.png")
    cube = save_linear(tmp_path / "one.fits", np.random.default_rng(1).random((40, 50), np.float32))
    assert ready.is_ready(cube)
    write(tmp_path / "stars.png", np.random.default_rng(1).random((40, 50)))
    with pytest.raises(ValueError, match="'finish'"):  # (it said: a stack needs at least two frames)
        pipeline.stack_file(tmp_path / "stars.png", None)


def test_ground_without_sky_is_a_surface(tmp_path):
    """Sunspots in a bright Sun: their dark middles are not the sky."""
    rng = np.random.default_rng(2)
    sun = 0.8 + 0.02 * cv2.GaussianBlur(rng.standard_normal((200, 260)), (0, 0), 3)
    cv2.circle(sun, (120, 90), 40, 0.6, -1)
    sun[0:3] = 0  # (no frame reached there)
    s, _ = ready.read_ready(write(tmp_path / "spots.tif", sun))
    assert s.surface and s.black == 0.0 and (s.weight[:3] == 0).all() and (s.weight[4:] > 0).all()


def test_ours_is_opened_with_everything_that_belongs_to_it(tmp_path):
    s = stack_at(T0, np.random.default_rng(1))
    made = pipeline.Made([tmp_path / "x.ser"], s, None)
    from planetary_stacker.finish.recipe import built_in
    pipeline.write_results(made, built_in("jupiter"), tmp_path, "Jupiter", ("stack", "project"))
    got, _, head = pipeline.open_stack(made.files["stack"])
    assert got.has_halves and "Jupiter.stacker" in head["notes"][0]


def test_finish_on_the_command_line(stacks, capsys):
    assert run("finish", stacks[0]) == 0
    said = capsys.readouterr().out
    assert "could not be tested" in said
    after = cv2.imread(str(stacks[0].parent / "stacked" / f"{stacks[0].stem}.png"), cv2.IMREAD_UNCHANGED)
    assert after is not None and after.dtype == np.uint16
    assert not list(stacks[0].parent.glob("*.png"))  # (nothing beside the file itself)


def test_without_halves_the_noise_is_guessed(stacks):
    rng = np.random.default_rng(8)
    smooth = cv2.GaussianBlur(rng.random((150, 190)).astype(np.float32), (0, 0), 6)
    a, b = made_up_halves(smooth + rng.normal(0, 0.01, smooth.shape).astype(np.float32))
    assert float((a - b).std()) / 2 == pytest.approx(0.01, rel=0.1)
    s = pipeline.open_stack(stacks[0])[0]
    d = measure_detail(s.half_a, s.half_b, view_of(s), s.black)
    assert 0 < d.noise < d.shared and np.isfinite(d.period_px)


def test_derotated_without_blowing_up_the_finest_grain(stacks, tmp_path, capsys):
    some = [pipeline.open_stack(p)[0] for p in stacks]

    def finest(img: np.ndarray, o) -> float:
        cut = np.s_[int(o.cy) - 30:int(o.cy) + 30, int(o.cx) - 30:int(o.cx) + 30]
        return float((img - cv2.GaussianBlur(img, (0, 0), 0.8))[cut].std())

    one = max(finest(s.image, s.outline) for s in some)
    made = derotate(some)
    assert finest(made.image, made.outline) < 1.1 * one
    helped = made.info["derotation"]["helped"]
    assert not made.has_halves and "could not be measured" in helped["sentence"], helped
    assert run("derotate", stacks[0].parent, "-o", tmp_path, "-q") == 0  # (a folder of stacks, not of one recording's frames)
    assert "could not be tested" in capsys.readouterr().out
    assert len(list(tmp_path.glob("*derotated.png"))) == 1


def test_a_stack_without_a_time_cannot_be_turned(stacks, tmp_path, capsys):
    a = cv2.imread(str(stacks[0]), cv2.IMREAD_UNCHANGED)
    for n in ("Jupiter-one.png", "Jupiter-two.png"):
        cv2.imwrite(str(tmp_path / n), a)
    assert run("derotate", tmp_path, "-q") == 1
    said = capsys.readouterr().err
    assert "Jupiter-one.png cannot be turned" in said and "Nothing says when it was recorded" in said


def test_animated(stacks, tmp_path):
    from planetary_stacker.animate.make import AnimationSettings, animate_projects
    path = animate_projects(stacks[:3], AnimationSettings(), tmp_path)
    about = json.loads((tmp_path / f"{path.name}.json").read_text(encoding="utf-8"))
    assert path.stat().st_size > 1000 and ready.UNTESTED in about["notes"] and about["in_between"] == "turned"


def test_tiles_of_the_moon(tmp_path, capsys):
    """(It said for each: a stack needs at least two frames.)"""
    moon = moon_picture(700).astype(np.float32)
    moon = cv2.GaussianBlur(moon if moon.ndim == 2 else moon.mean(axis=2), (0, 0), 1.2)
    rng = np.random.default_rng(6)
    for k, x in enumerate((100, 260)):
        tile = moon[200:480, x:x + 300] + rng.normal(0, 0.002, (280, 300)).astype(np.float32)
        tile[-2:] = 0
        write(tmp_path / f"Moon-{k}.tif", tile, 4095)
    assert run("mosaic", tmp_path, "-q") == 0
    said = capsys.readouterr()
    assert said.out.count("could not be tested") == 1 and "2 tiles joined" in said.out and "Traceback" not in said.err
    made = cv2.imread(str(next((tmp_path / "stacked").glob("*mosaic.png"))), cv2.IMREAD_UNCHANGED)
    assert made.shape[1] > 440

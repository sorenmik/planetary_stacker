"""The test bench: its recordings are what the imager would have written, and its scores say "better" when a picture is
better."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from planetary_stacker.bench import cli, recipes, run, scenes, simulate  # noqa: E402
from planetary_stacker.bench.score import SEAM, Score, Truth, _rims, align, compare, halves, load_picture, score  # noqa: E402
from planetary_stacker.io.recording import open_recording  # noqa: E402
from planetary_stacker.model import Stack, StackSettings  # noqa: E402

RECIPE = recipes.Recipe("tiny", "A small Mars for the tests", (recipes.tiny(),))


@pytest.fixture(scope="module", autouse=True)
def small():
    """Small screens, and a recipe of our own."""
    patch = pytest.MonkeyPatch()
    patch.setattr(simulate, "SCREEN", 512)
    patch.setitem(recipes.RECIPES, "tiny", RECIPE)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def out(small, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("bench")
    recipes.make("tiny", out=folder, workers=1)
    return folder


@pytest.fixture(scope="module")
def ser(out) -> Path:
    return next((out / "tiny").glob("*.ser"))


@pytest.fixture(scope="module")
def truth(ser) -> Truth:
    return Truth.load(ser)


@pytest.fixture(scope="module")
def clean(truth) -> np.ndarray:
    """What a perfect stack would be: the truth through the telescope, on the recording's pixels."""
    h, w = truth.perfect.shape[:2]
    return cv2.resize(truth.diffraction, (w // truth.enlarge, h // truth.enlarge), interpolation=cv2.INTER_AREA)


def noisy(a: np.ndarray, amount: float) -> np.ndarray:
    return a + (np.random.default_rng(3).normal(0, amount * a.max(), a.shape)).astype(np.float32)


# --- the recordings -------------------------------------------------------------------------------------------------


def test_the_recording_reads_back_as_one_of_the_imagers(ser):
    with open_recording(ser) as rec:
        assert (rec.n, rec.height, rec.width, rec.bayer) == (36, 128, 128, "RGGB")
        m = rec.meta
        assert m.get_value("object") == "mars"
        assert m.get_value("scale") == pytest.approx(0.15, rel=1e-3)
        assert m.source("scale") == "imager"
        assert m.get_value("mirrored") is False
        assert m.get_value("mount") == "eq"
        assert m.get_value("aperture_mm") is None or m.get_value("aperture_mm") == pytest.approx(280, abs=1)
        assert (m.get_value("north_deg") + 15 + 180) % 360 - 180 == pytest.approx(0, abs=0.2)
        assert np.all(np.diff(rec.times) > 0) and rec.times[-1] - rec.times[0] == pytest.approx(35 / 60, abs=0.01)
    lines = ser.with_suffix(".txt").read_text(encoding="utf-8")
    for name in ("ImageScale_arcsec_px", "NorthAtStart_deg", "NorthAtEnd_deg", "Mirrored", "NorthFrom", "MountType", "Object",
                 "Seeing_arcsec"):
        assert name in lines
    assert len(ser.with_suffix(".csv").read_text(encoding="utf-8").splitlines()) >= 37


def test_the_truth_beside_it(truth):
    assert truth.perfect.shape == truth.diffraction.shape == (256, 256, 3)
    assert truth.enlarge == 2 and truth.colour and not truth.surface and not truth.empty
    assert 1.0 < truth.outline.radius * truth.scale < 15  # arcsec
    f = truth.frames
    assert len(f["time"]) == 36 and np.all(f["kind"] == 0) and np.all((f["strehl"] > 0) & (f["strehl"] <= 1))
    # the telescope takes contrast, not light
    assert truth.diffraction.sum() == pytest.approx(truth.perfect.sum(), rel=0.01)
    assert truth.diffraction.std() < truth.perfect.std()


def test_the_planet_is_where_the_truth_says(ser, truth):
    """The whole disk's place is the frame's place plus the mean of the air's shifts over the disk (but for coma, up to a
    pixel)."""
    found, said = [], []
    with open_recording(ser) as rec:
        for i in range(0, 36, 3):
            found.append(align(run.colours_of(rec, rec.raw(i))[..., 1], truth, truth.scale)[1]["middle_at"])
            shift = cv2.resize(truth.frames["shift"][i].astype(np.float32), (128, 128), interpolation=cv2.INTER_LINEAR)
            middle = np.array([truth.frames["x"][i], truth.frames["y"][i]])
            x, y = np.rint(middle).astype(int)
            disk = np.zeros((128, 128), np.uint8)
            cv2.circle(disk, (int(x), int(y)), int(truth.outline.radius), 1, -1)
            said.append(middle - shift[y, x] + cv2.mean(shift, disk)[:2])
    off = np.array(found) - np.array(said)
    assert np.abs(off.mean(axis=0)).max() < 0.7
    assert np.sqrt((off ** 2).mean()) < 0.9


def test_the_same_seed_makes_the_same_frames(ser):
    frames = simulate.Frames(recipes.tiny())
    drawing = [frames.draw(t) for t in (frames.times[0], frames.times[-1])]
    a = frames.make(4, drawing[0], drawing[1], 0.0)[0]
    b = frames.make(4, drawing[0], drawing[1], 0.0)[0]
    assert np.array_equal(a, b)
    other = simulate.Frames(replace(recipes.tiny(), seed=9))
    assert not np.array_equal(a, other.make(4, drawing[0], drawing[1], 0.0)[0])
    with open_recording(ser) as rec:
        assert np.abs(rec.raw(4).astype(int) - a.astype(int)).mean() < 1.0  # (the planet turned a little less than in the file)


def test_the_grey_moon_with_a_colour_camera(tmp_path):
    shot = replace(recipes.tiny(), scene=lambda: scenes.Moon(9.6, -20.1), key="moon", target="Moon", start="2026-12-18T21:00:00",
                   seconds=0.2, sensor=simulate.Sensor(level=2.0))
    got = simulate.make_recording(shot, tmp_path, workers=1)[0]
    with open_recording(tmp_path / got["ser"]) as rec:
        assert rec.bayer and rec.raw(0).std() > 0
    at = Truth.load(tmp_path / got["ser"])
    assert at.surface and at.perfect.ndim == 3
    lit = at.perfect[at.perfect.min(axis=2) > 0.1 * at.perfect.max()]
    assert np.std(lit / lit.mean(axis=1, keepdims=True), axis=0).max() < 0.01  # (one colour everywhere: the camera's)


def test_a_recording_is_made_once(out, monkeypatch):
    info = recipes.made("tiny", out=out)
    assert info and info["files"][0]["frames"] == 36
    monkeypatch.setattr(recipes, "make_recording", lambda *a, **k: pytest.fail("made again"))
    assert recipes.make("tiny", out=out) == info
    monkeypatch.setitem(recipes.RECIPES, "tiny", replace(RECIPE, shots=(replace(RECIPE.shots[0], seeing=3.0),)))
    assert recipes.made("tiny", out=out) is None  # another recipe: not the same recording any more


def test_standard_recordings_are_all_there():
    assert len(recipes.STANDARD) >= 10
    for r in recipes.STANDARD:
        for s in r.shots:
            assert s.size[0] % 2 == 0 and s.size[1] % 2 == 0
    assert len({s.seed for r in recipes.STANDARD for s in r.shots}) == sum(len(r.shots) for r in recipes.STANDARD)


# --- the scores -----------------------------------------------------------------------------------------------------


def test_the_truth_is_perfect(truth, clean):
    best = score(truth.perfect, truth, scale=truth.scale / truth.enlarge)
    assert best.number > 99 and best.position < 0.02 and best.ring_out < 0.5
    s = score(clean, truth, scale=truth.scale)
    assert s.number > 85
    assert s.found["middle_at"] == pytest.approx([63.5, 63.5], abs=0.05)
    assert s.seam_sure < SEAM and s.noise_sky < 0.15


def test_blur_and_noise_are_worse(truth, clean):
    good = score(clean, truth, scale=truth.scale)
    softer = score(cv2.GaussianBlur(clean, (0, 0), 1.5), truth, scale=truth.scale)
    rough = score(noisy(clean, 0.02), truth, scale=truth.scale)
    rougher = score(noisy(clean, 0.06), truth, scale=truth.scale)
    assert good.number > softer.number + 5
    assert good.number > rough.number > rougher.number
    assert rougher.noise_sky > 2 * rough.noise_sky > good.noise_sky
    assert rougher.invented > rough.invented > good.invented
    assert softer.bands[1]["contrast"] < good.bands[1]["contrast"]
    assert softer.detail_arcsec >= good.detail_arcsec


def test_sharpening_raises_a_picture_and_too_much_rings(truth, clean):
    soft = cv2.GaussianBlur(clean, (0, 0), 1.2)
    detail = soft - cv2.GaussianBlur(soft, (0, 0), 1.5)
    before, after, too_much = (score(soft + k * detail, truth, scale=truth.scale, kind="picture") for k in (0, 2, 12))
    assert after.number > before.number + 3
    assert too_much.ring_out > after.ring_out + 1 or too_much.ring_in > after.ring_in + 1


def test_a_picture_sharpened_too_much_is_told_by_its_strength_and_rims(truth, clean):
    """The number alone hardly sees it: on a simulated Jupiter with a blur 20 % too wide it even rose."""
    detail = clean - cv2.GaussianBlur(clean, (0, 0), 1.5)
    soft, right, strong = (score(clean + k * detail, truth, scale=truth.scale) for k in (0.0, 2.5, 6.0))
    assert abs(strong.number - right.number) < 2.5  # (the number: nearly the same)
    assert soft.strength < 0.5 < 0.8 < right.strength < 1.0 < 1.4 < strong.strength
    assert soft.rims < 1 and right.rims < 1 and strong.rims > 10
    best = score(truth.perfect, truth, scale=truth.scale / truth.enlarge)
    assert best.strength == pytest.approx(1.0, abs=0.02) and best.rims < 0.5


def test_the_rims_are_measured_on_a_large_picture_too():
    """The Moon has more steep places than OpenCV takes in one row (32,766): the bench stopped there."""
    ground = cv2.GaussianBlur(np.random.default_rng(1).random((1100, 1100), np.float32), (0, 0), 5)
    detail = ground - cv2.GaussianBlur(ground, (0, 0), 3)
    all_of_it, disk = np.ones_like(ground), float(ground.mean())
    assert 0.03 * ground.size > 32_766
    plain, strong = (_rims(ground + k * detail, ground, all_of_it, 4.0, disk) for k in (0.0, 3.0))
    assert plain == 0 and strong > 1


def test_more_points_with_more_noise_are_no_fair_win(truth, clean):
    a, b = score(clean, truth, scale=truth.scale), score(truth.perfect, truth, scale=truth.scale / truth.enlarge)
    assert b.number > a.number
    assert "times the noise" not in compare({"a": a, "b": b})  # (nothing known)
    a.noise, b.noise = 0.5, 0.8
    assert "b: " in compare({"a": a, "b": b}) and "1.6 times the noise" in compare({"a": a, "b": b})
    b.noise = 0.5
    assert "times the noise" not in compare({"a": a, "b": b})


def test_shift_turn_and_size_are_found_and_cost_nothing(truth, clean):
    m = cv2.getRotationMatrix2D((63.5, 63.5), -5.0, 1.03)  # (OpenCV: positive is anticlockwise)
    m[:, 2] += [3.4, -2.2]
    moved = cv2.warpAffine(clean, m, (128, 128), flags=cv2.INTER_LANCZOS4)
    s = score(moved, truth, scale=truth.scale)
    assert s.found["middle_at"] == pytest.approx([66.9, 61.3], abs=0.1)
    assert s.found["turn_deg"] == pytest.approx(5.0, abs=0.2)
    assert s.found["size"] == pytest.approx(1.03, abs=0.004)
    assert s.number > score(clean, truth, scale=truth.scale).number - 8


def test_a_place_that_is_shifted_is_found(truth, clean):
    y, x = np.mgrid[0:128, 0:128].astype(np.float32)
    push = 1.5 * np.exp(-((x - 55) ** 2 + (y - 63) ** 2) / (2 * 9 ** 2))
    bent = cv2.remap(clean, x - push, y, cv2.INTER_CUBIC)
    s = score(bent, truth, scale=truth.scale)
    assert s.position > 1.6 * score(clean, truth, scale=truth.scale).position
    size = np.hypot(s.position_map[..., 0], s.position_map[..., 1])
    where = np.unravel_index(np.nanargmax(size), size.shape)
    assert np.hypot(where[1] / 2 - 57, where[0] / 2 - 63) < 14


def test_a_seam_is_found(truth, clean):
    broken = clean.copy()
    broken[:, 66:] *= 1.04
    s, whole = score(noisy(broken, 0.001), truth, scale=truth.scale), score(noisy(clean, 0.001), truth, scale=truth.scale)
    assert s.seam_sure > max(SEAM, 1.3 * whole.seam_sure)
    assert s.seam > 1.5


def test_a_file_of_another_program(truth, clean, tmp_path):
    """Turned upside down, mirrored, larger, with a gamma and a white balance, in 16 bit."""
    a = clean / clean.max() * np.float32([1.0, 0.7, 0.9])
    m = cv2.getRotationMatrix2D((63.5, 63.5), 170, 1.4)
    m[:, 2] += [36.5, 36.5]
    a = np.clip(cv2.warpAffine(a, m, (200, 200), flags=cv2.INTER_CUBIC), 0, 1)[:, ::-1] ** 0.5
    path = tmp_path / "other program æ.png"
    cv2.imencode(".png", (a[..., ::-1] * 65535 + 0.5).astype(np.uint16))[1].tofile(str(path))
    back = load_picture(path)
    assert back.shape == (200, 200, 3) and np.abs(back - a).max() < 1e-4
    s = score(path, truth)
    plain = score(clean, truth, scale=truth.scale, kind="picture")
    assert s.found["mirrored"]
    assert s.found["arcsec_per_px"] == pytest.approx(0.15 / 1.4, rel=0.01)
    assert s.found["gamma"] == pytest.approx(2.0, abs=0.25)
    assert s.number > plain.number - 6


def test_tables_and_json(truth, clean, tmp_path):
    a, b = score(clean, truth, scale=truth.scale), score(cv2.GaussianBlur(clean, (0, 0), 2), truth, scale=truth.scale)
    text = compare({"sharp": a, "soft": b})
    assert "sharp" in text and "likeness" in text and len(text.splitlines()) > 15
    again = Score.from_json(json.loads(json.dumps(a.to_json())))
    assert again.number == pytest.approx(a.number) and again.bands == a.bands
    with pytest.raises(FileNotFoundError):
        Truth.load(tmp_path / "nothing.ser")
    (tmp_path / "text.png").write_text("no picture")
    with pytest.raises(ValueError):
        load_picture(tmp_path / "text.png")


# --- the runner -----------------------------------------------------------------------------------------------------


def test_true_shifts_beat_whole_moves(ser, truth):
    """Bending each frame back by the air's own shifts is better than moving it as a whole, and any stack is better than a
    frame."""
    local = run.ideal(ser, truth, (1.0,), workers=2)[0]
    whole = run.ideal(ser, truth, (1.0,), local=False, workers=2)[0]
    with open_recording(ser) as rec:
        frame = run.colours_of(rec, rec.raw(int(np.argmax(truth.frames["strehl"]))))
    a, b, c = (score(p, truth, scale=truth.scale).number for p in (local, whole, frame))
    assert a > b > c


def test_the_halves_tell_noise_from_detail(clean):
    def stack(noise: float) -> Stack:
        other = np.random.default_rng(8).normal(0, noise * clean.max(), clean.shape)
        a, b = noisy(clean, noise), clean + other.astype(np.float32)
        return Stack((a + b) / 2, a, b, np.ones(clean.shape[:2], np.float32), scale=0.15, settings=StackSettings())

    good, bad = halves(stack(0.002)), halves(stack(0.1))
    assert good["number"] > bad["number"] + 5
    assert good["detail_px"] < bad["detail_px"]


def test_run_report_compare(out, truth, clean, capsys):
    """The whole chain on the small recording: stack, finish, score, report; a file of another program beside it."""
    entries = run.run_recording("tiny", "now", run.Changes(["rounds=1"], []), run.Job(), out=out, workers=2)
    assert len(entries) == 1
    e = entries[0]
    assert e.stack.number > 20 and e.picture.number is not None and e.settings["stack"]["rounds"] == 1
    assert e.halves["number"] > 0
    assert e.picture.noise > 0 and e.picture.strength > 0 and e.stack.noise is None
    folder = out / "others" / "tiny"
    folder.mkdir(parents=True)
    a = np.clip(clean / clean.max(), 0, 1)
    cv2.imencode(".tif", (a[..., ::-1] * 65535).astype(np.uint16))[1].tofile(str(folder / "someone-stack.tif"))
    assert cli.main(["--folder", str(out), "others"]) == 0
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| tiny | now |" in text and "| strength | rims | noise |" in text and "others/someone" in text and "ideal" in text
    assert (out / "results" / "tiny" / "whole" / "now.strip.png").exists()
    capsys.readouterr()
    assert cli.main(["--folder", str(out), "compare", "now", "ideal", "--recordings", "tiny"]) == 0
    assert "ideal" in capsys.readouterr().out
    assert cli.main(["--folder", str(out), "score", str(folder / "someone-stack.tif"), "--truth", str(out / "tiny"),
                     "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["someone-stack.tif"]["number"] is not None


def test_check_says_what_is_worse():
    from planetary_stacker.bench.check import compare_case, difference

    old = {"numbers": {"stack": 60.0}, "ms": {"stack": 1000.0}}
    assert {s for s, _ in compare_case(old, {"numbers": {"stack": 60.2}, "ms": {"stack": 900.0}})} == {"ok"}
    assert [s for s, _ in compare_case(old, {"numbers": {"stack": 58.0}, "ms": {"stack": 1000.0}})] == ["FAIL", "ok"]
    assert [s for s, _ in compare_case(old, {"numbers": {"stack": 60.0}, "ms": {"stack": 2000.0}})] == ["ok", "FAIL"]
    (_, first), _, _ = compare_case(old, {"numbers": {"moons": -9.0, "stack": 60.0}, "ms": {"stack": 1000.0}})
    assert "not in the baseline" in first  # (and not "+0.00")
    slow = {"numbers": {"stack": 60.0}, "ms": {"stack": 2000.0}}
    assert [s for s, _ in compare_case(old, slow, speed=False)] == ["ok", "slow"]
    a = np.ones((4, 4), np.float32)
    assert difference(a, a) == "exactly the same"
    assert "same picture" in difference(a, a + 1e-5)
    assert "another size" in difference(a, np.ones((5, 4), np.float32))

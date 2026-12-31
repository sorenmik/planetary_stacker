"""The command line: what it accepts, and what it says when something is wrong."""
import json

import pytest

from planetary_stacker import __main__ as main
from planetary_stacker import cli
from planetary_stacker.model import FinishSettings, StackSettings


@pytest.fixture(autouse=True)
def own_folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path_factory.mktemp("user")))


def test_help_names_every_command(capsys):
    with pytest.raises(SystemExit) as e:
        main.main(["--help"])
    text = capsys.readouterr().out
    assert e.value.code == 0
    assert all(name in text for name in cli.COMMANDS)


@pytest.mark.parametrize("name", list(cli.COMMANDS))
def test_every_command_has_help(name, capsys):
    with pytest.raises(SystemExit) as e:
        main.main([name, "--help"])
    assert e.value.code == 0 and "usage:" in capsys.readouterr().out


def test_settings_from_text():
    s = cli._changed(FinishSettings(),
                     ["strength=0.3", "auto=false", "method=richardson-lucy", "gamma=none", "balance=[1,1.1,1.2]"])
    assert (s.strength, s.auto, s.method, s.gamma, s.balance) == (0.3, False, "richardson-lucy", None, [1, 1.1, 1.2])
    with pytest.raises(cli.Problem, match="NAME=VALUE"):
        cli._changed(StackSettings(), ["percnt=3"])
    for text, value in (("on", True), ("Yes", True), ("off", False), ("no", False)):
        assert cli._changed(FinishSettings(auto=not value), [f"auto={text}"]).auto is value


def test_a_missing_file_is_said_plainly(capsys, tmp_path):
    assert main.main(["stack", str(tmp_path / "gone.ser")]) == 1
    assert "There is no file" in capsys.readouterr().err


def test_an_empty_folder_is_said_plainly(capsys, tmp_path):
    assert main.main(["stack", str(tmp_path)]) == 1
    assert "No recordings" in capsys.readouterr().err


def test_a_night_without_recordings_is_said_plainly(capsys, tmp_path):
    (tmp_path / "frame_1.png").write_bytes(b"")
    assert main.main(["night", str(tmp_path)]) == 1
    assert "No recordings (.ser, .avi)" in capsys.readouterr().err


def test_a_path_opens_the_window(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(main, "_window", lambda paths, smoke=False: seen.append((paths, smoke)) or 0)
    assert main.main([]) == 0 and main.main([str(tmp_path)]) == 0 and main.main(["--smoke-test"]) == 0
    assert seen == [([], False), ([str(tmp_path)], False), ([], True)]


def test_progress_in_a_log_is_ten_lines(capsys):
    p = cli.Progress("x")
    for k in range(1001):
        p(k / 1000, "Stacking")
    assert len(capsys.readouterr().err.splitlines()) == 11


def _small_recording(path):
    import numpy as np
    from planetary_imager.imaging.ser import SerWriter
    path.parent.mkdir(exist_ok=True)
    with SerWriter(path, 32, 24, "MONO", 8) as ser:
        for k in range(3):
            ser.write(np.full((24, 32), 10 * k, np.uint8), 1_700_000_000.0 + k)
    return path


@pytest.mark.parametrize("how", ["-q", "--json"])
def test_one_damaged_recording_is_told_and_does_not_stop_the_others(how, monkeypatch, capsys, tmp_path):
    import json
    from types import SimpleNamespace

    from planetary_stacker import pipeline
    (tmp_path / "a-damaged.ser").write_bytes(b"")
    good = _small_recording(tmp_path / "b-good.ser")
    done = []

    def process(path, recipe, out, job, keep, ai):
        done.append(path)
        return pipeline.Made([path], SimpleNamespace(frames_used=3, frames_total=3, scale=None, info={}),
                             SimpleNamespace(detail_arcsec=None))

    monkeypatch.setattr(pipeline, "process_recording", process)
    assert main.main(["stack", str(tmp_path), how]) == 1
    said = capsys.readouterr()
    assert done == [good]
    assert "a-damaged.ser: failed. It is empty: nothing was recorded" in said.err
    if how == "--json":
        first, second = json.loads(said.out)
        assert "a-damaged.ser is empty" in first["error"] and second["frames_used"] == 3


def test_one_damaged_recording_does_not_hide_the_others(capsys, tmp_path):
    import json
    (tmp_path / "a-damaged.ser").write_bytes(b"")
    _small_recording(tmp_path / "b-good.ser")
    assert main.main(["info", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert "a-damaged.ser" in said.err and "b-good.ser: 3 frames" in said.out
    assert main.main(["info", str(tmp_path), "--json"]) == 1
    first, second = json.loads(capsys.readouterr().out)
    assert first["error"] and second["frames"] == 3


def test_a_damaged_stack_or_recipe_is_told_plainly(capsys, tmp_path):
    import numpy as np

    from planetary_stacker import pipeline
    from planetary_stacker.finish.recipe import Recipe
    from planetary_stacker.model import Stack
    a, bad = np.random.default_rng(1).random((40, 40), np.float32), tmp_path / "a.stacker"
    bad.write_bytes(b"")
    pipeline.save_project(tmp_path / "b.stacker", Stack(a, a, a, np.ones_like(a), surface=True), Recipe("Mine"), [])
    assert main.main(["finish", str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert "a.stacker: failed. It is damaged" in capsys.readouterr().err and (tmp_path / "out" / "b.png").exists()
    assert main.main(["derotate", str(bad), str(bad)]) == 1 and "a.stacker is damaged" in capsys.readouterr().err
    video, recipe = _small_recording(tmp_path / "a.ser"), tmp_path / "recipe.json"
    for text in ("[]", "{", '{"stack": null}'):
        recipe.write_text(text, encoding="utf-8")
        assert main.main(["stack", str(video), "--recipe", str(recipe)]) == 1
        assert "recipe.json is not a recipe, or damaged" in capsys.readouterr().err
    assert main.main(["stack", str(video), "--recipe", str(tmp_path / "gone.json")]) == 1
    assert "gone.json cannot be read" in capsys.readouterr().err


def test_a_value_a_setting_cannot_have_is_refused():
    s = cli._changed(FinishSettings(), ["method=none", "sun_colour=none", "sun_light=none", "psf_fwhm=2", "layers=none"])
    assert (s.method, s.sun_colour, s.sun_light, s.psf_fwhm, s.layers) == ("none", "none", None, 2.0, None)
    s = cli._changed(StackSettings(), ["patch=64", "percent=12.5", "same_frames=True", "surface=none", "colour=raw"])
    assert (s.patch, s.percent, s.same_frames, s.surface, s.colour) == (64, 12.5, True, None, "raw")
    for cls, pair, why in ((StackSettings, "same_frames=perhaps", "true or false"),
                           (FinishSettings, "clean_limb=none", "true or false"),
                           (FinishSettings, "method=richardson_lucy", "one of wiener"), (StackSettings, "colour=rgb", "one of"),
                           (FinishSettings, "strength=much", "a number"), (StackSettings, "patch=big", "whole number"),
                           (StackSettings, "rounds=1.5", "whole number"), (FinishSettings, "balance=red", "a list"),
                           (FinishSettings, "layers=5", "a list"), (FinishSettings, "gamma=nan", "a number")):
        with pytest.raises(cli.Problem, match=why):
            cli._changed(cls(), [pair])


def test_a_number_that_makes_no_sense_is_refused():
    for cls, pair, why in ((FinishSettings, "gamma=-1", "from 0.1 to 10, not -1"), (FinishSettings, "white=0", "from 0.0001"),
                           (FinishSettings, "denoise=-0.5", "from 0 to 4"), (StackSettings, "percent=0", "from 0.01 to 100"),
                           (StackSettings, "enlarge=20", "from 1 to 3"), (FinishSettings, "balance=[1,2]", "three numbers"),
                           (FinishSettings, "balance=[1,0,1]", "three numbers"), (FinishSettings, "layers=[[1]]", "six pairs"),
                           (FinishSettings, "layers=[1,1,1,1,1,1,1]", "six pairs")):
        with pytest.raises(cli.Problem, match=why):
            cli._changed(cls(), [pair])
    s = cli._changed(FinishSettings(), ["layers=[[2,0.1],1.5]", "strength=-1", "black=-0.05", "even_limb=1"])
    assert (s.layers, s.strength, s.black, s.even_limb) == ([[2, 0.1], 1.5], -1, -0.05, 1)
    names = {f"{cls.__name__}.{f}" for cls in (StackSettings, FinishSettings) for f, v in cls.__annotations__.items()
             if "float" in v or "int" in v}
    assert names == {f"{owner}.{name}" for owner, some in cli.RANGES.items() for name in some}  # (a new one gets a range too)


def test_the_words_of_an_animation_still_come_as_one_text():
    from planetary_stacker.animate.make import AnimationSettings
    s = cli._changed(AnimationSettings(), ["text=time, scale", "seconds=5", "between=2", "end=pause", "rotation=none"])
    assert (s.text, s.seconds, s.between, s.end, s.rotation) == (["time", "scale"], 5.0, 2, "pause", None)
    assert cli._changed(AnimationSettings(), ['text=["time"]']).text == ["time"]


@pytest.mark.parametrize("name", ["finish", "animate", "mosaic"])
def test_no_option_that_does_nothing(name, capsys):
    with pytest.raises(SystemExit) as e:  # (these commands make one result: there is nothing to leave out)
        main.main([name, "--only-picture", "x.stacker"])
    assert e.value.code == 2 and "--only-picture" in capsys.readouterr().err


def test_flats_and_darks_in_a_folder_are_not_stacked_as_pictures(tmp_path):
    for name in ("dark.ser", "Flat_R.ser", "jupiter.ser", "moon.ser"):
        _small_recording(tmp_path / name)
    (tmp_path / "moon.txt").write_text("Camera=x\nExposure_ms=1\nMid_UTC=2026-12-26T22:00:00.000+00:00\nKind=flat\n", "utf-8")
    assert [p.name for p in cli._files([str(tmp_path)], lights=True)] == ["jupiter.ser"]
    assert len(cli._files([str(tmp_path)])) == 4
    assert cli._files([str(tmp_path / "dark.ser")], lights=True) == [tmp_path / "dark.ser"]  # (asked for by its name)


def test_the_tiles_of_a_mosaic_in_a_folder(monkeypatch, tmp_path):
    """Not its flats and darks. Of a folder of results the tiles' stacks, not the batch's list and not the mosaic itself."""
    from types import SimpleNamespace

    from planetary_stacker.mosaic import make
    seen = []
    monkeypatch.setattr(make, "make_mosaic", lambda files, *_: seen.append([p.name for p in files])
                        or SimpleNamespace(notes=[], files={}))
    for name in ("moon-r1c1.ser", "moon-r1c2.ser", "flat-moon.ser", "dark.ser"):
        _small_recording(tmp_path / name)
    (tmp_path / "mosaic-20261226-1909-tiles.json").write_text("{}")
    assert main.main(["mosaic", str(tmp_path)]) == 0
    assert seen[-1] == ["moon-r1c1.ser", "moon-r1c2.ser", "mosaic-20261226-1909-tiles.json"]
    out = tmp_path / "stacked"
    out.mkdir()
    (out / "planetary-stacker-night.json").write_text("{}")
    _project(out / "a.stacker", "moon-r1c1.ser"), _project(out / "b.stacker", "moon-r1c2.ser")
    _project(out / "c-mosaic.stacker", "moon-r1c1.ser", "moon-r1c2.ser")
    assert main.main(["mosaic", str(out)]) == 0 and seen[-1] == ["a.stacker", "b.stacker"]


def test_a_folder_of_single_pictures_is_a_recording(tmp_path, capsys):
    import cv2
    import numpy as np

    from planetary_stacker import pipeline
    folder = tmp_path / "2026.12.26 Jupiter"  # (the dot belongs to its name)
    folder.mkdir()
    for k in range(3):
        cv2.imwrite(str(folder / f"frame_{k}.png"), np.full((24, 32), 40 * k, np.uint8))
    assert cli._files([str(folder)], lights=True) == [folder] and pipeline.name_of(folder) == "2026.12.26 Jupiter"
    assert pipeline.name_of(tmp_path / "2026.12.26 Jupiter.ser") == "2026.12.26 Jupiter"
    assert main.main(["info", str(folder)]) == 0
    assert "2026.12.26 Jupiter: 3 frames of 32 x 24, mono" in capsys.readouterr().out
    _small_recording(folder / "video.ser")  # (with recordings in it, it stands for those)
    assert cli._files([str(folder)]) == [folder / "video.ser"]


@pytest.mark.parametrize("kept", ["everything", "stack", "pictures only"])
def test_finished_pictures_are_not_the_frames_of_a_recording(kept, tmp_path, capsys):
    import numpy as np

    from planetary_stacker.io.save import save_picture
    folder = tmp_path / "stacked"
    folder.mkdir()
    for name in "abc":
        save_picture(folder / f"{name}.png", np.full((24, 32), 0.5, np.float32), bits=16)
    if kept == "everything":
        _project(folder / "a.stacker", "a.ser")
    elif kept == "stack":
        (folder / "a-stack.tif").write_bytes(b"")
    for command in ("stack", "info", "night"):
        assert main.main([command, str(folder)]) == 1
        said = capsys.readouterr()
        assert "are finished already, they are not the frames of a recording" in said.err and not said.out, command
    if kept == "pictures only":  # (derotate takes finished pictures: it reads them, and these are only grey)
        assert main.main(["derotate", str(folder)]) == 1
        assert "a.png is empty" in capsys.readouterr().err


def test_a_folder_of_pictures_made_earlier_for_finish_and_animate(tmp_path):
    for name in ("b.stacker", "a.stacker", "a.png", "a-stack.tif"):  # (as the user guide writes it: animate stacked/)
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in cli._files([str(tmp_path)], made=True)] == ["a.stacker", "b.stacker"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(cli.Problem, match="No pictures made earlier"):
        cli._files([str(tmp_path / "empty")], made=True)


def _project(path, *sources, **more):
    import json
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.json", json.dumps({"sources": sources, **more}))
    return path


def test_derotating_a_folder_takes_every_recording_once(tmp_path):
    """Its .png and -stack.tif are the same picture as its .stacker, and what was derotated before has the same frames in it."""
    import os
    for k, name in enumerate(("a", "a_2", "b")):
        for end in (".png", "-stack.tif"):
            (tmp_path / (name + end)).write_bytes(b"")
        os.utime(_project(tmp_path / f"{name}.stacker", f"{name[0]}.ser"), (1000 + k, 1000 + k))
    both = _project(tmp_path / "2026-12-26-2134_5-Jupiter-derotated.stacker", "a.ser", "b.ser")
    assert cli._stacks_in(tmp_path) == [tmp_path / "a_2.stacker", tmp_path / "b.stacker"]
    (tmp_path / "only").mkdir()
    both.rename(tmp_path / "only" / both.name)
    with pytest.raises(cli.Problem, match="made from several recordings"):
        cli._stacks_in(tmp_path / "only")
    _small_recording(tmp_path / "c.ser")  # (a folder with recordings stands for those)
    assert cli._stacks_in(tmp_path) == [] == cli._stacks_in(tmp_path / "c.ser")


@pytest.mark.parametrize("how", [[], ["-q"]])
def test_a_night_that_could_not_be_done_is_told(how, monkeypatch, capsys, tmp_path):
    """Another run works in the results folder: that is no success, and said also when quiet."""
    from planetary_stacker.night import batch
    from planetary_stacker.night.state import BusyError

    def busy(*_):
        raise BusyError("Another Planetary Stacker is working in it")
    _small_recording(tmp_path / "a.ser")
    monkeypatch.setattr(batch.State, "open", busy)
    assert main.main(["night", str(tmp_path), "-o", str(tmp_path / "out"), *how]) == 1
    assert "Another Planetary Stacker is working" in capsys.readouterr().err


def test_a_nights_choices_on_the_command_line(monkeypatch, capsys, tmp_path):
    from planetary_stacker.night import plan
    _small_recording(tmp_path / "a.ser")
    seen, real = [], plan.make_plan
    monkeypatch.setattr(plan, "make_plan", lambda night, options, store: seen.append(options) or real(night, options, store))

    def night(*sets: str) -> int:
        return main.main(["night", str(tmp_path), "--dry-run", *(x for s in sets for x in ("--set", s))])
    assert night() == 0 and seen[-1].anim_text == ["time"]
    assert night("anim_text=none", "make_mosaic=false", "same_look=each") == 0
    assert (seen[-1].anim_text, seen[-1].make_mosaic, seen[-1].same_look) == ([], False, "each")
    assert night("anim_text=time, scale") == 0 and seen[-1].anim_text == ["time", "scale"]
    count = len(seen)
    capsys.readouterr()
    for wrong in ("anim_text=clock", "anim_format=mov", "same_look=both", "results=x", "make_mosaic=2"):
        assert night(wrong) == 1 and len(seen) == count  # (said now, not at the end of the night)
        assert wrong.split("=")[0].replace("anim_", "") in capsys.readouterr().err


def test_a_night_looks_at_what_is_in_its_results_folder(monkeypatch, tmp_path):
    """So that a picture that was derotated in the window is not made a second time."""
    from planetary_stacker.night import plan
    video, seen, real = _small_recording(tmp_path / "night" / "a.ser"), [], plan.make_plan
    monkeypatch.setattr(plan, "make_plan", lambda night, *more: seen.append(night) or real(night, *more))
    (tmp_path / "out").mkdir()
    made = _project(tmp_path / "out" / "a-derotated.stacker", "a.ser", "b.ser")
    assert main.main(["night", str(video.parent), "--dry-run", "-o", str(made.parent)]) == 0
    assert [r.path for r in seen[0].results] == [made]


def test_every_command_uses_the_recipe_that_the_user_saved(monkeypatch, tmp_path):
    from planetary_stacker import pipeline
    from planetary_stacker.animate import make as animation
    from planetary_stacker.finish.recipe import Recipe
    from planetary_stacker.mosaic import make as mosaic
    from planetary_stacker.night import batch, plan, watch
    cli._store().save(Recipe("Mine", "jupiter", stack=StackSettings(percent=33)))
    video, seen = _small_recording(tmp_path / "2026-12-26-2134_5-Jupiter.ser"), []

    def stop(percent: float) -> None:
        seen.append(percent)
        raise ValueError("far enough")
    of = lambda night_plan, store: plan.recipe_of(night_plan.pieces[0].sources[0], store).stack.percent  # noqa: E731
    monkeypatch.setattr(pipeline, "stack_file", lambda _path, choice, *_, **_k: stop(choice.percent))
    monkeypatch.setattr(animation, "animate_projects", lambda *_, choice, look: stop(choice.percent))
    monkeypatch.setattr(batch, "run_plan", lambda what, _job, _tell, store: stop(of(what, store)))
    monkeypatch.setattr(watch, "watch", lambda *_, store, **_k: stop(store.best("jupiter").stack.percent))
    monkeypatch.setattr(mosaic.log, "exception", lambda *_: None)
    for words in (["stack", video], ["derotate", video, video], ["animate", video], ["mosaic", video], ["night", tmp_path],
                  ["night", tmp_path, "--watch"]):
        seen.clear()
        assert main.main([str(w) for w in words]) == 1 and seen == [33], words


def test_a_recipe_file_is_read_as_the_window_reads_it(monkeypatch, tmp_path):
    """One of the first version: "off" was what every recipe said about derotation, and nobody had chosen it."""
    import json

    from planetary_stacker import pipeline
    seen, recipe = [], tmp_path / "mine.json"
    monkeypatch.setattr(pipeline, "process_recording", lambda _path, r, *_, **_k: seen.append(r.stack.derotate) or 1 / 0)
    video = _small_recording(tmp_path / "a.ser")
    for version, derotate in (({}, "auto"), ({"version": 2}, "off")):
        recipe.write_text(json.dumps({**version, "name": "Mine", "stack": {"derotate": "off"}}), encoding="utf-8")
        with pytest.raises(ZeroDivisionError):
            main.main(["stack", str(video), "--recipe", str(recipe)])
        assert seen.pop() == derotate


def test_what_an_old_code_page_lacks_is_written_in_plain_letters():
    text = "10 stacks → 3 derotated, 0.55″, ≥ 2 · 5 × ☂"
    assert text.encode("cp1252", "planetary-stacker-plain").decode("cp1252") == \
        '10 stacks -> 3 derotated, 0.55", >= 2 · 5 × ?'


def _made(folder, name, filter_name=None, minute=0, channel=0):
    """A small mono Jupiter as `stack` leaves it, of a recording whose file name alone may tell the filter."""
    from planetary_stacker.finish.recipe import built_in
    from planetary_stacker.geometry import simulate
    from planetary_stacker.geometry.planet import outline_for
    from planetary_stacker.pipeline import save_project
    t = simulate.utc(2026, 12, 26, 2, minute)
    outline = outline_for("jupiter", t, 0.5, 20.0, False, (55.0, 50.0))
    stack = simulate.stack("jupiter", t, outline, (100, 110), noise=0.003, seed=minute, colour=channel, filter_name=filter_name)
    stack.info["outline"] = {"north_known": True, "mirrored_known": True}
    return save_project(folder / f"{name}.stacker", stack, built_in("jupiter"), [folder / f"{name}.ser"])


def test_filters_are_known_from_the_names_of_the_recordings(tmp_path):
    from planetary_stacker.animate.make import AnimationSettings, make_frames
    files = [_made(tmp_path, f"Jup_02{m:02d}_{f}", minute=m, channel="RGB".index(f)) for m, f in ((0, "R"), (2, "G"), (4, "R"))]
    with make_frames(files, AnimationSettings(between=0, steady=False)) as film:
        assert "only the 2 with R are used" in " ".join(film.notes) and len(film.info["recordings"]) == 2
    # what the capture program wrote down goes before the name
    files = [_made(tmp_path, f"Jup_03{m:02d}_{f}", "IR", minute=m) for m, f in ((0, "R"), (2, "G"))]
    with make_frames(files, AnimationSettings(between=0, steady=False)) as film:
        assert "filters" not in " ".join(film.notes)


def test_derotating_red_green_and_blue_gives_a_colour_picture(tmp_path, capsys):
    from planetary_stacker.model import Stack
    files = {f: _made(tmp_path, f"Jup_02{m:02d}_{f}", minute=m, channel="RGB".index(f)) for m, f in enumerate("RGB")}
    assert main.main(["derotate", *map(str, files.values()), "-o", str(tmp_path / "colour"), "-q"]) == 0
    assert Stack.load(next((tmp_path / "colour").glob("*.stacker"))).colour and "as one" not in capsys.readouterr().out
    assert main.main(["derotate", str(files["R"]), str(files["G"]), "-o", str(tmp_path / "grey"), "-q"]) == 0
    assert "through different filters (G, R), and are stacked as one" in capsys.readouterr().out
    assert not Stack.load(next((tmp_path / "grey").glob("*.stacker"))).colour


# --- collimation ----------------------------------------------------------------------------------------------------------
def test_the_collimation_of_a_star(monkeypatch, capsys, tmp_path):
    from planetary_stacker.core import collimation
    path, asked = _small_recording(tmp_path / "stars" / "vega.ser"), []

    def check(_rec, _job, **typed):
        asked.append(typed)
        return collimation.Collimation("ring", "the star", 60.0, 90.0, 0.0, 0.0, 6.0, frames=500, notes=["A note"])

    monkeypatch.setattr(collimation, "check", check)
    assert main.main(["collimation", str(path), "--aperture", "280", "--obstruction", "34", "--object", "Star", "-q"]) == 0
    assert asked == [{"aperture_mm": 280.0, "scale": None, "body": "star", "obstruction": pytest.approx(0.34)}]
    text = capsys.readouterr().out
    assert "Out of collimation: 60 nm" in text and "move it to the top" in text and "! A note" in text
    assert main.main(["collimation", str(path), "--object", "jup", "--json"]) == 0
    assert asked[-1]["body"] == "jupiter"
    assert json.loads(capsys.readouterr().out)[0]["coma_nm"] == 60.0


def test_the_collimation_says_what_is_missing(capsys, tmp_path):
    path = _small_recording(tmp_path / "stars" / "vega.ser")
    assert main.main(["collimation", str(path), "-q"]) == 1
    assert "Type in its aperture. (--aperture)" in capsys.readouterr().err
    assert main.main(["collimation", str(path), "-q", "--aperture", "280"]) == 1
    assert "only 3 frames" in capsys.readouterr().err
    assert main.main(["collimation", str(path), "--object", "Vega"]) == 1
    assert "no planet" in capsys.readouterr().err
    for wrong in (["--aperture", "0"], ["--obstruction", "90"], ["--scale", "nan"]):
        with pytest.raises(SystemExit):
            main.main(["collimation", str(path), *wrong])

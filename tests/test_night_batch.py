"""The plan of a night, and the plan carried out: with quick stand-ins for the real stacking, so that only the order of things
is tested."""
import html
import json
import os
import re
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_night import SITE, T0, iso, mosaic, record, sequence

from planetary_stacker import long, pipeline
from planetary_stacker.io.save import SaveError
from planetary_stacker.io.singles import Singles
from planetary_stacker.jobs import Job
from planetary_stacker.model import FinishSettings, Meta, Outline, Picture, Stack
from planetary_stacker.night import batch
from planetary_stacker.night.batch import run_plan
from planetary_stacker.night.items import TIMES, Problem
from planetary_stacker.night.plan import WORK, Options, make_plan, recipe_of
from planetary_stacker.night.report import write_page
from planetary_stacker.night.scan import scan_folder
from planetary_stacker.night.speed import Speeds
from planetary_stacker.night.state import FILE, LOCK, State, key_of
from planetary_stacker.night.watch import Recorder, Watcher, watch
from planetary_stacker.night.why import nothing_to_make


@pytest.fixture(autouse=True)
def own_folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path_factory.mktemp("user")))
    from planetary_stacker.night import watch as w
    monkeypatch.setattr(w, "imager_folder", lambda: None)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "captures"


class Fakes:
    """Stands in for core, finish, geometry, animate and mosaic; keeps a list of what was asked for."""

    def __init__(self, monkeypatch) -> None:
        self.stacked: list[str] = []
        self.known: dict[str, dict] = {}
        self.settings: dict[str, object] = {}
        self.finished: list[FinishSettings] = []
        self.joined: list[int] = []
        self.films: list[int] = []
        self.bad: dict[str, Exception] = {}  # part of a name -> what goes wrong
        self.on_stack = lambda path: None
        self.on_finish = lambda: None
        self.pieces = 0  # so many single stacks are kept in what is stacked
        self.outline = Outline(16, 12, 5)
        monkeypatch.setattr(pipeline, "stack_file", self.stack_file)
        monkeypatch.setattr(pipeline, "finish_stack", self.finish_stack)
        monkeypatch.setattr(pipeline, "write_results", self.write_results)
        monkeypatch.setattr(pipeline, "place", lambda stack: [])
        import sys
        import types

        from planetary_stacker.animate.make import AnimationSettings
        from planetary_stacker.mosaic.make import MosaicOptions
        for name, what in {
            "geometry.derotate": {"derotate_if_it_helps": self.derotate}, "geometry.mono": {"combine_filters": self.combine},
            "animate.make": {"AnimationSettings": AnimationSettings, "animate_projects": self.animate},
            "mosaic.make": {"make_mosaic": self.make_mosaic, "MosaicOptions": MosaicOptions},
        }.items():
            module = types.ModuleType(f"planetary_stacker.{name}")
            module.__dict__.update(what)
            monkeypatch.setitem(sys.modules, f"planetary_stacker.{name}", module)

    def stack(self, t: float, body: str = "jupiter") -> Stack:
        img = np.full((24, 32), 0.05, np.float32)
        img[8:16, 10:22] = 0.5
        m = Meta()
        m.put("object", body, "imager")
        return Stack(img, img, img, np.ones_like(img), time=t, frames_used=10, frames_total=100, black=0.05, scale=0.1,
                     outline=self.outline, meta=m)

    def stack_file(self, path, settings, job=None, analysis=None, known=None):
        self.stacked.append(path.name)
        self.known[path.name] = dict(known or {})
        self.settings[path.name] = settings
        self.on_stack(path)
        for k in range(5):
            job.step(k / 5, "Stacking")
        for part, e in self.bad.items():
            if part in path.name:
                raise e
        stack = self.stack(T0)
        if self.pieces:
            stack.info["pieces"] = self.pieces
            stack.singles = Singles.of([self.stack(T0 + 100.0 * k) for k in range(self.pieces)])
            return stack, [f"{long.smeared(1800, 112)}{long.MADE}{self.pieces} pieces, {long.TURNED}"]
        return stack, []

    def finish_stack(self, stack, settings, job=None):
        self.finished.append(settings)
        self.on_finish()
        # (the found values differ from stack to stack)
        found = replace(settings, white=0.7, black=0.1, psf_fwhm=3.0, balance=settings.balance or [len(self.finished), 1, 1])
        return Picture(stack.image, found, detail_arcsec=0.5)

    @staticmethod
    def write_results(made, recipe, out, stem, keep=pipeline.KEEP, extra=None, wrote=None, beside=""):
        import cv2
        out.mkdir(parents=True, exist_ok=True)
        stem = pipeline.free_stem(out, stem, keep, beside)
        for kind, end in (("picture", ".png"), ("stack", "-stack.tif")):
            if kind in keep:
                cv2.imencode(".png", (made.picture.image * 255).astype(np.uint8))[1].tofile(out / f"{stem}{end}")
                made.files[kind] = out / f"{stem}{end}"
                if wrote:
                    wrote(made.files[kind])
        if "project" in keep:
            made.files["project"] = pipeline.save_project(out / f"{stem}.stacker", made.stack, recipe, made.sources,
                                                          made.picture, extra)
            if wrote:
                wrote(made.files["project"])

    def derotate(self, stacks, time=None, job=None, **_):
        self.joined.append(len(stacks))
        return self.stack(T0), None

    def combine(self, stacks, job=None, sharp=None):
        self.joined.append(sorted(s.meta.get_value("filter") for s in stacks))
        s = self.stack(T0, "mars")
        s.image = s.half_a = s.half_b = np.dstack([s.image] * 3)
        return s

    def animate(self, projects, settings, out, job, choice=None, look=None, known=None):
        # (either finished stacks, or the files of one recording and how they are to be stacked and finished)
        assert all(p.suffix == (".ser" if choice else ".stacker") and p.exists() for p in projects)
        self.films.append([p.name for p in projects] if choice else len(projects))
        self.film_settings, self.film_choice, self.film_look, self.film_known = settings, choice, look, known
        path = Path(out) / f"film{len(self.films)}.gif"
        path.write_bytes(b"GIF89a")
        path.with_name(path.name + ".json").write_text(json.dumps({"notes": ["2 of 30 pieces could not be used"] if choice else ["-"]}))
        return path

    def make_mosaic(self, files, out, job, options=None):
        self.mosaic_options = options
        assert files[0].suffix == ".json" and all(f.exists() for f in files)
        self.films.append(len(files) - 1)
        picture = Picture(np.zeros((4, 4)), FinishSettings(), 0.7)
        made = pipeline.Made([], self.stack(T0, "moon"), picture, notes=["2 tiles joined"])
        for kind, name in (("picture", "mosaic-1.png"), ("stack", "mosaic-1-stack.tif"), ("project", "mosaic-1.stacker")):
            made.files[kind] = Path(out) / name
            made.files[kind].write_bytes(b"")
        return made


@pytest.fixture
def fakes(monkeypatch):
    return Fakes(monkeypatch)


def planned(folder, options=None, **more):
    return make_plan(scan_folder(folder, **more), options or Options(page=False))


def rows(plan) -> dict[str, str]:
    return {r.name: r.becomes for r in plan.rows}


# --- the plan -----------------------------------------------------------------------------------------------------------------


def the_night(folder: Path, jupiters: int = 36) -> None:
    """The night of the mock-up, in small."""
    sequence(folder / "Jupiter/2026-12-26", jupiters, frames=30)
    mosaic(folder / "Moon/2026-12-26", T0 - 9400, cloudy=6)
    for k in range(5):
        record(folder / "Saturn/2026-12-26", T0 - 15000 + 315 * k, 300, target="Saturn", frames=30)
    for k, f in enumerate("RGBRGB"):
        record(folder / "Mars/2026-12-27", T0 + 16000 + 310 * k, 300, target="Mars", tag=f, bayer="MONO", Filter=f, frames=30)


def test_the_plan_of_the_mock_up(folder):
    the_night(folder)
    plan = planned(folder)
    assert rows(plan) == {"Saturn": "5 stacks → 1 derotated and an animation", "Moon": "17 stacks → one mosaic",
                          "Jupiter": "36 stacks → 8 derotated and an animation",
                          "Mars": "6 stacks → 2 colour pictures → 1 derotated and an animation"}
    recorded = {r.name: r.recorded for r in plan.rows}
    assert recorded == {"Saturn": "5 recordings, every 5.2 min", "Moon": "mosaic, 17 tiles, 1 taken twice",
                        "Jupiter": "36 recordings, every 4 min",
                        "Mars": "6 recordings (R, G, B twice)"}
    jupiter = plan.rows[2]
    first = jupiter.pieces[0]
    assert first.sources[0].seeing == min(i.seeing for i in jupiter.items)  # the best one first, the others in their order
    rest = [p.sources[0].start for p in jupiter.pieces[1:36]]
    assert rest == sorted(rest) and len({p.look for p in jupiter.pieces[:36]}) == 1
    film = jupiter.pieces[-1]
    assert film.what == "animation" and len(film.needs) == 36 and all(p.what == "picture" for p in film.needs)
    starts = [p.sources[0].start for p in film.needs]
    assert starts == sorted(starts) and jupiter.pieces[36].what == "derotated"
    turned = [p for p in jupiter.pieces if p.what == "derotated"]
    assert sorted(len(p.needs) for p in turned) == [4, 4, 4, 4, 5, 5, 5, 5]
    assert len({id(q) for p in turned for q in p.needs}) == 36
    text = plan.as_text()
    assert "36 stacks → 8 derotated and an animation" in text and "is a guess" in text
    assert "recordings: few frames. The first: " in text
    assert plan.seconds > 60 and plan.bytes > 1e6 and not plan.space_problem()


@pytest.mark.parametrize("off, want", [
    ({"make_derotated": False}, {"Jupiter": "36 stacks → an animation", "Saturn": "5 stacks → an animation",
                                 "Mars": "6 stacks → 2 colour pictures → an animation"}),
    ({"make_animation": False}, {"Jupiter": "36 stacks → 8 derotated"}),
    ({"make_colour": False}, {"Mars": "6 stacks → 3 derotated and 3 animations"}),
    ({"make_mosaic": False}, {"Moon": "18 stacks → an animation"}),
    ({"make_pictures": False, "make_animation": False, "make_derotated": False},
     {"Jupiter": "", "Mars": "6 stacks → 2 colour pictures", "Saturn": ""}),
])
def test_each_thing_can_be_switched_off(folder, off, want):
    the_night(folder)
    got = rows(planned(folder, Options(**off)))
    assert {k: got[k] for k in want} == want


def test_objects_and_recordings_can_be_left_out(folder):
    the_night(folder)
    plan = planned(folder)
    saturn = plan.rows[0]
    plan2 = planned(folder, Options(off=[saturn.id], skip=[plan.rows[2].items[0].name]))
    assert not plan2.rows[0].on and plan2.rows[0].seconds == 0 and not any(p in plan2.pieces for p in plan2.rows[0].pieces)
    assert plan2.rows[2].becomes == "35 stacks → 7 derotated and an animation" and plan2.seconds < plan.seconds


# --- an animation of one long recording ----------------------------------------------------------------------------------------


def test_one_long_recording_becomes_a_picture_and_an_animation(folder):
    record(folder, T0, 1800, frames=1000)
    plan = planned(folder)
    row, film = plan.rows[0], plan.rows[0].pieces[-1]
    assert row.becomes == "1 stack → an animation" and film.title.endswith(", animation of 30 min")
    assert film.what == "animation" and film.cut == (60.0, 60.0) and not film.needs and film.look == row.pieces[0].look
    assert film.units == row.pieces[0].units and film.bytes == 0.5 * 24 * 32 * 3 * 30  # (30 pieces, none twice)
    # as much work as the pieces overlap, and slower than the picture alone
    twice = planned(folder, Options(anim_every=30)).rows[0].pieces[-1]
    assert twice.units == pytest.approx(2 * film.units, rel=0.05) and film.seconds > row.pieces[0].seconds
    assert planned(folder, Options(make_long_animation=False)).rows[0].becomes == "1 stack"
    assert planned(folder, Options(make_pictures=False)).rows[0].becomes == "an animation"


@pytest.mark.parametrize("seconds, frames, options, why", [
    (180, 100, {}, "it needs a recording of 10 min or more, and the longest here lasts 3 min"),
    (1800, 100, {}, "it needs a recording of 10 min or more, and the longest here has too few frames for pieces of 60 s"),
    (900, 800, {"anim_piece": 900, "anim_every": 900},
     "it needs a recording of 10 min or more, and the longest here, 15 min, cannot be cut into pieces of 15 min")])
def test_too_short_for_an_animation_alone(folder, seconds, frames, options, why):
    record(folder, T0, seconds, frames=frames)
    plan = planned(folder, Options(**options))
    assert plan.rows[0].becomes == "1 stack" and nothing_to_make(plan)["make_long_animation"] == f"Not here: {why}."


def test_the_pieces_of_a_long_recording_as_pictures(folder):
    record(folder, T0, 1800, frames=4000)
    assert planned(folder).rows[0].becomes == "1 stack → an animation"  # (only when it is asked for)
    plan = planned(folder, Options(make_pieces=True))
    whole, pieces, film = plan.rows[0].pieces
    n = pieces.count
    assert n > 10 and plan.rows[0].becomes == f"{n} pieces → 1 derotated and an animation" and film.cut
    assert pieces.what == "pieces" and pieces.needs == [whole] and pieces.title == f"{whole.title}, its {n} pieces"
    assert pieces.bytes == n * 2 * 24 * 32 * 3 and pieces.seconds < whole.seconds
    assert planned(folder, Options(make_pieces=True, make_pictures=False)).rows[0].becomes == f"{n} pieces → an animation"
    # no more than have frames enough, as it is stacked
    record(folder, T0 + 90000, 1800, frames=500)
    assert planned(folder, Options(make_pieces=True)).rows[1].becomes.startswith("5 pieces → ")
    # a long one among short ones
    record(folder, T0 + 90000 + 1900, 60, frames=500)
    assert planned(folder, Options(make_pieces=True)).rows[1].becomes.startswith("5 pieces → 2 stacks → ")


def test_why_there_are_no_pieces(folder):
    asked = Options(make_pieces=True)
    record(folder / "Moon", T0, 1800, target="Moon", frames=4000)
    needs = "Not here: it needs a recording of Jupiter, Saturn or Mars that lasts too long for the planet's rotation"
    assert nothing_to_make(planned(folder, asked))["make_pieces"] == f"{needs}."
    record(folder / "Jupiter", T0, 120, frames=4000)
    said = nothing_to_make(planned(folder, asked))["make_pieces"]
    assert said.startswith(f"{needs}: here more than ") and said.endswith(", and the longest lasts 2 min.")
    assert "make_pieces" not in nothing_to_make(planned(folder))
    record(folder / "Jupiter", T0 + 900, 1800, frames=150)
    assert "too few frames" in nothing_to_make(planned(folder, asked))["make_pieces"]
    record(folder / "Jupiter", T0 + 9000, 1800, frames=4000)
    assert "make_pieces" not in nothing_to_make(planned(folder, asked))


def test_a_recording_in_several_files_is_one_animation(folder):
    for k in range(3):
        record(folder, T0 + 300.1 * k, 300, frames=300, name=f"long-{k + 1}", Segment=k + 1)
    plan = planned(folder)
    film = plan.rows[0].pieces[-1]
    assert len(plan.night.captures) == 1 and film.cut and [i.path.stem for i in film.sources] == ["long-1", "long-2", "long-3"]
    assert sum(bool(p.cut) for p in plan.pieces) == 1 and film.title.endswith("animation of 15 min")
    # ten long ones become one animation together, and none each
    for k in range(3, 10):
        record(folder, T0 + 700.0 * k, 660, frames=400)
    assert [len(p.sources) for p in planned(folder).pieces if p.what == "animation"] == [10]


def films(folder, **options) -> list[list[str]]:
    """The recordings in each animation of the night."""
    return [[i.path.stem for i in p.sources] for p in planned(folder, Options(**options)).pieces if p.what == "animation"]


def test_two_recordings_are_enough_for_an_animation(folder):
    a, b = (record(folder, T0 + 240 * k, frames=30).stem for k in range(2))
    assert planned(folder).rows[0].becomes == "2 stacks → 1 derotated and an animation" and films(folder) == [[a, b]]
    assert "make_animation" not in nothing_to_make(planned(folder)) and films(folder, make_animation=False) == []
    # one much later is not turned as far as that: Jupiter shows another side by then
    late = record(folder, T0 + 8000, frames=30).stem
    assert films(folder) == [[a, b]]
    # with one more beside it there are two animations
    later = record(folder, T0 + 8240, frames=30).stem
    assert films(folder) == [[a, b], [late, later]]


def test_of_what_does_not_turn_it_takes_a_series(folder):
    for k in range(9):
        record(folder, T0 + 100 * k, 90, target="Moon", frames=30)
    plan = planned(folder)
    assert plan.rows[0].becomes == "9 stacks"
    assert nothing_to_make(plan)["make_animation"] == \
        "Not here: the Moon shows no rotation, so an animation of it needs 10 or more recordings, and the most is 9."
    record(folder, T0 + 900, 90, target="Moon", frames=30)
    assert planned(folder).rows[0].becomes == "10 stacks → an animation"


def test_one_in_clouds_is_not_in_a_short_animation(folder):
    a, b, c = (record(folder, T0 + 150 * k, 60, frames=30, level=20.0 if k == 1 else 100.0).stem for k in range(3))
    assert films(folder) == [[a, c]]
    (folder / f"{c}.ser").unlink()  # ... unless there would be none without it
    assert films(folder) == [[a, b]]


def test_a_few_long_recordings_have_an_animation_each_and_one_together(folder):
    a, b = (record(folder, T0 + 1000 * k, 900, frames=600).stem for k in range(2))
    pieces = [p for p in planned(folder).pieces if p.what == "animation"]
    assert [(bool(p.cut), [i.path.stem for i in p.sources]) for p in pieces] == [(False, [a, b]), (True, [a]), (True, [b])]
    # the files of a single long one are no animation of their own beside it
    assert films(folder, make_long_animation=False) == [[a, b]]


@pytest.mark.parametrize("recordings, between, fps, seconds", [(2, 3, 24, 1.0), (6, 3, 24, 1.0), (7, 3, 24, None), (2, 3, 5, None),
                                                               (2, 0, 24, None)])
def test_a_very_short_animation_is_made_longer(folder, fakes, recordings, between, fps, seconds):
    """Two recordings with three pictures in between would be over in a fifth of a second."""
    sequence(folder, recordings, frames=30)
    run(folder, Options(page=False, make_derotated=False, anim_between=between, anim_fps=fps))
    s = fakes.film_settings
    assert fakes.films == [recordings] and (s.seconds, s.between, s.fps) == (seconds, between, fps)


def test_why_nothing_is_made(folder):
    record(folder, T0, 1800, frames=1000)
    plan = planned(folder)
    assert nothing_to_make(plan) == {
        "make_derotated": "Not here: it needs 2 or more recordings of one planet. A single long one is derotated by itself.",
        "make_animation": "Not here: it needs 2 or more recordings of one planet, and the most is 1.",
        "make_colour": "Not here: it needs recordings of a planet through red, green and blue filters.",
        "make_mosaic": "Not here: it needs 2 or more tiles of a mosaic of the Moon or the Sun."}
    assert list(nothing_to_make(planned(folder, Options(make_animation=False, make_colour=False)))) == ["make_derotated",
                                                                                                        "make_mosaic"]
    record(folder, T0 + 9000, 120, frames=60)  # (too long after the first)
    said = nothing_to_make(planned(folder))
    assert said["make_derotated"].endswith("made in the same way within 20 min.")
    assert said["make_animation"].endswith("2 or more recordings of one planet, made in the same way and no more than 82 min apart.")
    (folder / "empty").mkdir()
    assert not nothing_to_make(planned(folder / "empty"))



def test_why_nothing_is_made_of_a_mosaic(folder):
    mosaic(folder, T0)
    said = nothing_to_make(planned(folder))
    assert said["make_pictures"] == said["make_animation"] == "Not here: the recordings here are all tiles of a mosaic."
    assert "make_mosaic" not in said
    assert said["make_derotated"] == "Not here: it needs recordings of a planet."
    assert said["make_long_animation"] == "Not here: it needs a recording of 10 min or more."


def test_one_tile_alone_is_an_ordinary_recording(folder, fakes):
    """The imager was stopped after the first tile of its mosaic: that one still becomes a picture."""
    mosaic(folder, T0, count=3)
    for p in sorted(folder.glob("*.ser"))[1:]:
        p.unlink()
    plan = planned(folder)
    assert [p.what for p in plan.pieces] == ["picture"] and "picture" in plan.pieces[0].keep and plan.rows[0].mosaic is None
    assert nothing_to_make(plan)["make_mosaic"] == "Not here: it needs 2 or more tiles of a mosaic of the Moon or the Sun."
    report, _ = run(folder)
    assert not report.failed and len(list((folder / "stacked").glob("*.png"))) == 1


def test_nothing_is_missing_in_the_night_of_the_mock_up(folder):
    the_night(folder)
    assert list(nothing_to_make(planned(folder))) == ["make_long_animation"]


@pytest.mark.parametrize("keep", ["stacks", "pictures"])
def test_the_animation_of_one_recording_looks_like_its_picture(folder, fakes, keep):
    path = record(folder, T0, 1800, frames=1000)
    options = Options(keep=keep, page=False, said={path: {"north_deg": 12.0}})
    report, events = run(folder, options)
    assert [p.what for p in report.made] == ["picture", "animation"] and not report.failed and fakes.films == [[path.name]]
    s = fakes.film_settings
    assert (s.piece, s.every) == (60, 60) and fakes.film_choice == fakes.settings[path.name]
    assert fakes.film_look.balance == [1, 1, 1] and fakes.film_look.white is None  # (the found colours; each its own light)
    assert fakes.film_known == {path: fakes.known[path.name]} and fakes.film_known[path]["north_deg"] == (12.0, "typed in")
    assert report.made[-1].notes == ["2 of 30 pieces could not be used"] and "2 of 30 pieces" in str(events[-2])
    # nothing is done twice; with other pieces only the animation is made, and in the same colours
    assert not run(folder, options)[0].made
    fakes.film_look = None
    report, _ = run(folder, replace(options, anim_every=30))
    assert [p.what for p in report.made] == ["animation"] and len(fakes.stacked) == 1 and fakes.film_look.balance == [1, 1, 1]


def test_a_night_finished_by_an_older_version_gets_its_animation(folder, fakes):
    """Its list does not say how the picture was finished: the picture's own project file does."""
    record(folder, T0, 1800, frames=1000)
    run(folder, Options(make_long_animation=False, page=False))
    file = folder / "stacked" / FILE
    d = json.loads(file.read_text(encoding="utf-8"))
    for rec in d["made"].values():
        assert rec.pop("finish")["balance"] == [1, 1, 1]
    d["looks"] = {}
    file.write_text(json.dumps(d), encoding="utf-8")
    report, _ = run(folder)
    assert [p.what for p in report.made] == ["animation"] and len(fakes.stacked) == 1 and fakes.film_look.balance == [1, 1, 1]


def test_the_animation_of_one_recording_when_its_picture_failed(folder, fakes):
    path = record(folder, T0, 1800, frames=1000)
    fakes.bad[path.stem] = ValueError("no planet")
    report, _ = run(folder)
    assert [p.what for p in report.failed] == ["picture"] and [p.what for p in report.made] == ["animation"]


def test_no_room_for_the_pieces(folder, fakes, monkeypatch, tmp_path):
    record(folder, T0, 1800, frames=1000)
    small = tmp_path / "small"
    monkeypatch.setattr(batch.tempfile, "gettempdir", lambda: str(small))
    free = batch.free_bytes
    monkeypatch.setattr(batch, "free_bytes", lambda f: 1000.0 if f == small else free(f))
    report, _ = run(folder)
    assert [p.what for p in report.made] == ["picture"] and "are free in" in report.failed[0].problem and not fakes.films


def test_older_nights_stay_finished(folder):
    """How a long recording is cut says nothing about an animation of many."""
    sequence(folder, 10, frames=30)
    keys = {key_of(planned(folder).rows[0].pieces[-1], Options(anim_piece=p, make_long_animation=on)) for p in (60, 30)
            for on in (True, False)}
    assert len(keys) == 1


def test_the_speed_of_a_long_ones_animation(tmp_path):
    speeds = Speeds(tmp_path / "speed.json")
    before = speeds.seconds("film", 1000)
    speeds.learn("picture", 1000, 3 * speeds.seconds("picture", 1000))
    assert speeds.seconds("film", 1000) == pytest.approx(3 * before) and speeds.knows("film")
    speeds.learn("film", 1000, 60.0)
    assert speeds.seconds("film", 1000) == pytest.approx(60)


def test_short_recordings_do_not_foretell_hours_for_a_long_one(tmp_path):
    """Every work takes some seconds whatever its size: they are not taken for a part of the speed."""
    speeds = Speeds(tmp_path / "speed.json")
    for units in (10, 18, 20, 38, 1150, 1100):
        speeds.learn("picture", units, 1.5 + 0.03 * units)
    for units in (5, 40, 1150, 33000):
        assert speeds.seconds("picture", units) == pytest.approx(1.5 + 0.03 * units, rel=0.15), units
    speeds.learn("picture", 1150, 4000)  # (the computer slept)
    assert speeds.seconds("picture", 33000) == pytest.approx(991, rel=0.3)
    for _ in range(12):  # it has become slower
        speeds.learn("picture", 1150, 100)
    assert speeds.seconds("picture", 1150) == pytest.approx(100, rel=0.25)
    assert Speeds(speeds.file).seconds("picture", 1150) == speeds.seconds("picture", 1150)


def test_the_graphics_card_has_a_speed_of_its_own(folder, fakes, tmp_path, monkeypatch):
    from planetary_stacker.core import gpu
    from planetary_stacker.night.speed import CARD
    monkeypatch.setattr(gpu, "WORTH", 0.0)
    monkeypatch.setattr(gpu, "installed", lambda: True)
    monkeypatch.delenv("PLANETARY_STACKER_GPU", raising=False)
    sequence(folder, 3, frames=30)
    file = tmp_path / "speed.json"

    def batch(use: str, **counted) -> tuple[Speeds, float, bool]:
        """What was learnt, the seconds told before, and whether they were called a guess."""
        monkeypatch.setattr(gpu, "USE", use)
        fakes.on_stack = lambda path: [monkeypatch.setattr(gpu, k, getattr(gpu, k) + 1) for k in counted]
        for f in folder.rglob("stacked"):
            shutil.rmtree(f)
        plan = make_plan(scan_folder(folder), speeds=Speeds(file))
        run_plan(plan, speeds=Speeds(file), recording_now=lambda: False)
        return Speeds(file), sum(p.seconds for p in plan.pieces if p.what == "picture"), any("guess" in t for t in plan.notes)

    assert batch("off")[2] and not batch("off")[2]
    some, _, guess = batch("on", made=1)
    assert guess and len(some.done["picture" + CARD]) == 3 and len(some.done["picture"]) == 6 and some.card_works
    # it has become fast: the processor's time stays as it was
    for _ in range(12):
        some.learn("picture", some.done["picture"][0][0], 100.0)
    assert batch("on", made=1)[1] < 60 < 200 < batch("off")[1]
    # there is no card, or it does not work: then the processor's time is told, from the next plan on
    some = batch("on", refused=1)[0]
    assert not some.card_works and some.name("picture", 1000) == "picture" and len(some.done["picture" + CARD]) == 6
    some = batch("on", made=1)[0]
    assert some.card_works and some.name("picture", 1000) == "picture" + CARD
    monkeypatch.setattr(gpu, "WORTH", 4e8)  # a short recording, or short pieces of a long one, are not worth starting it
    assert [some.name("picture", *n) for n in ((500,), (1000,), (3000, 1), (3000, 5))] == [
        "picture", "picture" + CARD, "picture" + CARD, "picture"]


def test_a_file_of_an_older_version_is_no_speed(tmp_path):
    file = tmp_path / "speed.json"
    file.write_text('{"picture": 0.02, "film": [[1, 2], ["x"]], "derotated": [[4, 7]]}', encoding="utf-8")
    speeds = Speeds(file)
    assert not speeds.knows("picture") and speeds.seconds("picture", 1000) > 10


def test_recordings_right_after_each_other(folder):
    for k in range(30):
        record(folder, T0 + 61 * k, 60, frames=30)
    plan = planned(folder)
    assert plan.rows[0].becomes == "30 stacks → 2 derotated and an animation" and len(plan.rows[0].pieces[30].needs) == 15


def test_colours_of_what_does_not_turn_stay_apart(folder):
    for k, f in enumerate("RGB"):
        record(folder, T0 + 100 * k, 90, target="Moon", tag=f, bayer="MONO", Filter=f, frames=60)
    assert planned(folder).rows[0].becomes == "3 stacks"


def test_what_cannot_be_put_together(folder):
    for k in range(3):
        record(folder / "a", T0 + 7200 * k, target="Jupiter", frames=30)  # too far apart
        record(folder / "b", T0 + 40000 + 100 * k, 90, target="Moon", frames=30)  # the Moon does not turn
        record(folder / "c", T0 + 80000 + 100 * k, 90, txt=False, log=False, name=f"x{k}", frames=30)  # nobody knows what it is
    assert [r.becomes for r in planned(folder).rows] == ["3 stacks"] * 3


def test_the_date_of_a_file_is_no_time_to_turn_by(folder):
    """Recordings of other programs without times, copied here: their dates are those of the copy, a second apart."""
    for k in range(3):
        path = record(folder, T0, 60, txt=False, log=False, name=f"Jup_{k}", frames=30)
        data = bytearray(path.read_bytes()[:178 + 30 * 24 * 32])  # (without the frames' times)
        data[162:178] = bytes(16)  # (... and the times in the header)
        path.write_bytes(data)
        os.utime(path, (T0 + k, T0 + k))
    night = scan_folder(folder)
    assert [i.meta.get_value("time_from") for i in night.recordings] == ["file's date"] * 3
    assert rows(make_plan(night, Options(page=False))) == {"Jupiter": "3 stacks"}
    said = {i.path: {"mid": T0 + 300 * k} for k, i in enumerate(night.recordings)}  # the user says when: now they are turned
    assert rows(make_plan(night, Options(page=False, said=said))) == {"Jupiter": "3 stacks → 1 derotated and an animation"}


def test_clouds_and_very_poor_seeing_are_not_added_up(folder):
    """As on the Derotate tab: what would only harm the sum is left out of it, and is still stacked by itself."""
    seeing = [1.0, 1.1, 1.0, 2.5, 1.2, 1.1]
    for k, s in enumerate(seeing):
        record(folder, T0 + 150 * k, 60, frames=30, Seeing_arcsec=f"{s}", level=20.0 if k == 1 else 100.0)
    plan = planned(folder)
    [together] = [p for p in plan.rows[0].pieces if p.what == "derotated"]
    assert plan.rows[0].becomes == "6 stacks → 1 derotated and an animation"
    used = [i.path.name for i in together.sources]
    items = plan.rows[0].items
    assert items[1].has("clouds") and used == [items[k].path.name for k in (0, 2, 4, 5)] and "4 together" in together.title


def test_one_place_for_the_results(folder, tmp_path):
    """The whole night, and what the window makes of one recording, go to the same folder."""
    from types import SimpleNamespace

    from planetary_stacker.gui import backend
    from planetary_stacker.night.plan import results_for
    a = record(folder / "Jupiter/2026-12-26", T0 + 9000, frames=30)  # 00:09 on the 27th: still the night of the 26th
    b = record(folder / "Jupiter/2026-12-26", T0, frames=30)
    night, own = scan_folder(folder), tmp_path / "pictures"
    plan = make_plan(night, Options(page=False, results=str(own)))
    assert {p.folder for p in plan.pieces} == {own / "Jupiter" / "2026-12-26"}
    for path in (a, b):
        assert results_for(path, own, night) == own / "Jupiter" / "2026-12-26"
        assert results_for(path, "", night) == results_for(path) == path.parent / "stacked"
        assert backend.results_folder(path, SimpleNamespace(results="folder", results_folder=str(own)), night) == \
            own / "Jupiter" / "2026-12-26"
        assert backend.results_folder(path, SimpleNamespace(results="beside", results_folder=str(own)), night) == \
            path.parent / "stacked"
    assert results_for(tmp_path / "elsewhere.ser", own, night) == own  # (a file the night does not know)


def test_what_the_window_made_of_several_is_not_made_again(folder, fakes):
    """A derotated picture and a mosaic that were made by hand, from the same recordings stacked in the same way."""
    from planetary_stacker.night.plan import recipe_of
    paths = sequence(folder / "Jupiter", 3, frames=30)
    mosaic(folder / "Moon", T0 - 9000, count=2)
    plan = planned(folder)
    for what, name in (("derotated", "2026-12-26-2145_0-Jupiter-derotated"), ("mosaic", "2026-12-26-1909_5-Moon-mosaic")):
        [p] = [p for p in plan.pieces if p.what == what]
        out = p.folder
        out.mkdir(parents=True, exist_ok=True)
        pipeline.save_project(out / f"{name}.stacker", fakes.stack(T0), recipe_of(p.sources[0]), [i.path for i in p.sources])
        (out / f"{name}.png").write_bytes(b"picture")
    plan = planned(folder)
    by_hand = [p for p in plan.pieces if p.what in ("derotated", "mosaic")]
    assert [p.state for p in by_hand] == ["before", "before"] and all(set(p.files) == {"project", "picture"} for p in by_hand)
    report = run_plan(plan, recording_now=lambda: False)
    assert not report.failed and fakes.joined == [] and fakes.films == [3] and all(p in report.before for p in by_hand)
    os.utime(paths[0], (time.time() + 60,) * 2)  # one of the recordings is newer than the picture: that one is not it
    assert [p.state for p in planned(folder).pieces if p.what == "derotated"] == ["waiting"]


def test_the_page_counts_what_there_is_to_see(folder, fakes, tmp_path):
    sequence(folder / "Jupiter", 4, frames=30)
    mosaic(folder / "Moon", T0 - 9000, count=3)
    job = Job()
    fakes.on_stack = lambda path: job.stop() if len(fakes.stacked) == 5 else None
    assert run(folder, job=job)[0].stopped
    fakes.on_stack = lambda path: None
    plan = planned(folder, Options())
    report = run_plan(plan, recording_now=lambda: False)
    text = re.sub(r"<[^>]+>", " ", report.page.read_text(encoding="utf-8").split("</h1>")[1].split("</p>")[0])
    # 4 of Jupiter, their derotated one and the mosaic; the three tiles are no pictures. Four were made before the stop
    assert sum("picture" in p.files for p in plan.pieces if p.files) == 6 and len(report.made) < 9
    assert "6 pictures and an animation, " in text and "of them made in this run" in text and "9 pictures" not in text


def test_a_long_recording_is_told_about(folder, fakes, monkeypatch):
    """Stacked in pieces, or smeared because it could not be turned: said when it is done, and on the page."""
    cut = f"{long.smeared(1800, 112)}{long.MADE}17 pieces, which were turned to its middle and added up"
    smeared = f"{long.smeared(1800, 112)}. Its pieces could not be turned"
    for name, notes, info in (("Pieces", [cut], {}), ("Smeared", [], {"smeared": smeared})):
        sequence(folder / name, 1, frames=30)

        def stack_file(path, *_a, notes=notes, info=info, **_k):
            stack = fakes.stack(T0)
            stack.info.update(info)
            return stack, list(notes)

        monkeypatch.setattr(pipeline, "stack_file", stack_file)
        report, events = run(folder / name, Options())
        want = [*notes, *info.values()][0]
        assert any(want in e.text for e in events if e.kind == "done")
        assert want in html.unescape(report.page.read_text(encoding="utf-8"))


def test_the_progress_is_never_at_its_end_while_something_runs(folder, fakes):
    the_night(folder, 12)
    seen = []
    job = Job(lambda done, text: seen.append(done))
    _, events = run(folder, Options(page=False), job=job)
    starts = [e.at for e in events if e.kind == "start"]
    assert seen == sorted(seen) and starts == sorted(starts) and max(starts) < 1 and seen[-1] == 1.0
    # joining a mosaic's stacked tiles begins at 80 % of the mosaic's own count: that is the beginning of the work here
    got = []
    late = batch._late(Job(lambda done, text: got.append(round(done, 3))), 0.8, 0.1)
    for done in (0.0, 0.4, 0.8, 0.9, 1.0):
        late.step(done, "Joining")
    assert got == [0.0, 0.05, 0.1, 0.55, 1.0]


def test_other_scales_are_not_mixed(folder):
    for k in range(4):
        record(folder, T0 + 200 * k, 90, ImageScale_arcsec_px=4.0 if k % 2 else 8.0, frames=30)  # (small: not cut off)
    plan = planned(folder)
    assert plan.rows[0].becomes == "4 stacks → 2 derotated and 2 animations"
    assert len({p.look for p in plan.rows[0].pieces if p.what == "picture"}) == 2


def test_a_file_that_cannot_be_used_is_named(folder):
    record(folder, T0)
    (folder / "bad.ser").write_bytes(b"nothing" * 100)
    os.utime(folder / "bad.ser", (T0, T0))
    plan = planned(folder)
    assert [i.path.name for i, _ in plan.left_out] == ["bad.ser"] and "bad.ser" in plan.as_text() and len(plan.pieces) == 1


def test_options_as_the_window_keeps_them():
    d = {"make_pictures": False, "results": "folder", "results_folder": "D:/pictures", "keep": "pictures", "same_look": "each",
         "tab": "Quality"}
    o = Options.from_json(d)
    assert (o.make_pictures, o.results, o.kept, o.same_look) == (False, "D:/pictures", ("picture",), "each")
    assert Options.from_json({"results": "beside", "results_folder": "D:/pictures"}).results == ""
    assert Options.from_json(o.to_json()) == o


def test_too_little_space_is_said_before(folder, monkeypatch):
    sequence(folder, 3, frames=30)
    from planetary_stacker.night import plan as module
    monkeypatch.setattr(module, "free_bytes", lambda p: 1e6)
    plan = planned(folder)
    assert "only 1.0 MB are free" in plan.space_problem() and plan.space_problem() in plan.as_text()


# --- carried out --------------------------------------------------------------------------------------------------------------


def run(folder, options=None, **more):
    events = []
    report = run_plan(planned(folder, options), more.pop("job", None), events.append, recording_now=lambda: False, **more)
    return report, events


def test_the_whole_night(folder, fakes):
    the_night(folder, 12)
    report, events = run(folder, Options())
    assert not report.failed and not report.left_out and not report.stopped and not report.halted
    assert len(fakes.stacked) == 12 + 17 + 5 + 6
    assert fakes.films == [5, 17, 12, 2]  # (the first try of the clouded tile is not stacked)
    assert fakes.joined.count(["B", "G", "R"]) == 2
    assert sorted(j for j in fakes.joined if isinstance(j, int)) == [2, 4, 4, 4, 5]
    out = folder / "Jupiter/2026-12-26/stacked"
    assert len(list(out.glob("*-Jupiter.png"))) == 12 and len(list(out.glob("*-derotated.stacker"))) == 3
    assert (out / "film3.gif").exists()
    assert not list(folder.rglob("*.part")) and not list(folder.rglob(WORK)) and not list(folder.rglob(LOCK))
    assert events[-1].kind == "end" and "finished" in str(events[-1]) and all(str(e) for e in events)
    at = [e.at for e in events]
    assert at == sorted(at) and events[-2].left_s == 0
    n = scan_folder(folder)
    assert all(len(i.finished) == 1 for i in n.lights if "Jupiter" in i.name)
    page = report.page.read_text(encoding="utf-8")
    assert page.count("<img ") == (12 + 3 + 1) + (5 + 1 + 1) + (6 + 2 + 1 + 1) and "The night of 2026-12-26" in page
    assert str(folder) not in page


def test_finished_work_is_not_done_again(folder, fakes):
    sequence(folder, 4, frames=30)
    run(folder)
    assert len(fakes.stacked) == 4 and fakes.joined == [4]
    files = sorted(folder.rglob("*"))
    plan = planned(folder)
    assert all(p.state == "before" for p in plan.pieces) and "made already" in plan.as_text() and plan.seconds == 0
    report, events = run(folder)
    assert len(fakes.stacked) == 4 and not report.made and len(report.before) == 6 and sorted(folder.rglob("*")) == files
    # one new recording: only that, and what it belongs to
    record(folder, T0 + 960, frames=30, Seeing_arcsec=1.0)
    report, _ = run(folder)
    assert len(fakes.stacked) == 5 and fakes.joined == [4, 5] and fakes.films == [4, 5] and len(report.made) == 3
    # other files to keep: nothing has to be made for that
    report, _ = run(folder, Options(keep="pictures", page=False))
    assert len(fakes.stacked) == 5 and not report.made


def test_a_deleted_picture_is_made_again_from_its_stack(folder, fakes):
    sequence(folder, 3, frames=30)
    run(folder)
    out = folder / "stacked"
    pictures = sorted(out.glob("*.png"))
    assert len(pictures) == 4 and len(fakes.stacked) == 3  # (one of them derotated)
    for f in pictures:
        f.unlink()
    plan = planned(folder)
    assert sum(p.state == "waiting" for p in plan.pieces) == 4 and plan.seconds < 15 and "made already" not in plan.as_text()
    report, _ = run(folder)
    assert sorted(out.glob("*.png")) == pictures and len(fakes.stacked) == 3 and fakes.joined == [3] and len(fakes.films) == 1
    assert len(report.made) == 4 and not report.failed and all(p.notes is not None and p.detail for p in report.made)
    report, _ = run(folder)
    assert not report.made and len(report.before) == 5


def test_stacks_are_kept_from_now_on(folder, fakes):
    """First only the pictures are kept, then everything: the stacks have to be made again, under the pictures' names."""
    sequence(folder, 2, frames=30)
    pictures, everything = Options(keep="pictures", page=False, make_derotated=False, make_animation=False), Options(
        page=False, make_derotated=False, make_animation=False)
    run(folder, pictures)
    out = folder / "stacked"
    before = {f: f.read_bytes() for f in out.glob("*.png")}
    run(folder, everything)
    assert len(fakes.stacked) == 4 and {f: f.read_bytes() for f in out.glob("*.png")} == before
    assert {f.stem for f in out.glob("*.stacker")} == {f.stem for f in before} and len(list(out.glob("*-stack.tif"))) == 2
    run(folder, everything)
    assert len(fakes.stacked) == 4


def test_a_picture_whose_stack_is_damaged_is_stacked_again(folder, fakes):
    sequence(folder, 2, frames=30)
    options = Options(page=False, make_derotated=False, make_animation=False)
    run(folder, options)
    picture = sorted((folder / "stacked").glob("*.png"))[0]
    picture.unlink()
    picture.with_suffix(".stacker").write_bytes(b"cut off")
    report, _ = run(folder, options)
    assert len(fakes.stacked) == 3 and not report.failed and len(list((folder / "stacked").glob("*.png"))) == 2
    # the damaged file is not taken for the stack of the new picture: all its files are new, and have one name
    [p] = report.made
    assert {f.name for f in p.files.values()} == {f"{picture.stem}_2{end}" for end in (".png", "-stack.tif", ".stacker")}
    assert pipeline.open_project(p.project)[0].frames_used and "is damaged" in p.notes[0]
    report, _ = run(folder, Options(page=False, make_animation=False))
    assert len(fakes.stacked) == 3 and fakes.joined == [2] and not report.failed


def test_a_stack_that_another_program_holds_is_not_damaged(folder, fakes, monkeypatch):
    record(folder, T0, frames=30)
    options, out = Options(page=False, make_derotated=False, make_animation=False), folder / "stacked"
    run(folder, options)
    next(out.glob("*.png")).unlink()

    def held(path):
        raise PermissionError(13, "Permission denied", str(path))
    with monkeypatch.context() as m:
        m.setattr(pipeline, "open_project", held)
        report, _ = run(folder, options)
    assert "Is it open in another program?" in report.failed[0].problem and len(fakes.stacked) == 1
    report, _ = run(folder, options)  # (later it is free again)
    assert len(fakes.stacked) == 1 and len(list(out.glob("*.png"))) == 1 and not list(out.glob("*_2*")) and not report.failed


def test_a_stack_that_is_kept_later_belongs_to_its_own_picture(folder, fakes):
    """The user has a picture with the name that ours would get. The stack that waits in the hidden folder has that name too."""
    options, job = Options(keep="pictures", page=False, make_animation=False), Job()
    a = sequence(folder, 2, frames=30)[1]  # (the better one is made first)
    out = folder / "stacked"
    out.mkdir()
    (out / f"{a.stem}.png").write_bytes(b"my own")
    fakes.on_stack = lambda path: job.stop() if len(fakes.stacked) == 2 else None
    assert run(folder, options, job=job)[0].stopped and (out / WORK / f"{a.stem}.stacker").exists()
    fakes.on_stack = lambda path: None
    report, _ = run(folder, replace(options, keep="stacks"))
    assert not report.failed and (out / f"{a.stem}.png").read_bytes() == b"my own"
    assert {f.name for f in out.glob(f"{a.stem}*")} == {f"{a.stem}{end}" for end in
                                                        (".png", "_2.png", "_2-stack.tif", "_2.stacker")}


def test_ended_before_a_file_from_an_old_stack_was_noted(folder, fakes, monkeypatch):
    a = record(folder, T0, frames=30)
    options, out = Options(page=False, make_derotated=False, make_animation=False), folder / "stacked"
    run(folder, options)
    state = json.loads((out / FILE).read_text(encoding="utf-8"))
    [rec] = state["made"].values()
    seconds = rec["seconds"] = 77.0
    del rec["files"]["stack"]  # (as if it had not been kept until now)
    (out / FILE).write_text(json.dumps(state), encoding="utf-8")
    (out / f"{a.stem}-stack.tif").unlink()
    os.utime(out / f"{a.stem}.stacker", (time.time() - 3600,) * 2)
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(State, "finish", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        run(folder, options)
    report, _ = run(folder, options)
    assert len(fakes.stacked) == 1 and not report.made and not list(out.glob("*_2*"))
    [rec] = State(out).made.values()
    assert set(rec["files"]) == {"picture", "stack", "project"} and rec["seconds"] == seconds


def test_how_long_the_stacking_took_is_kept(folder, fakes):
    """When its picture is made again from the stack, in a moment."""
    record(folder, T0, frames=30)
    options, out = Options(page=False, make_derotated=False, make_animation=False), folder / "stacked"
    run(folder, options)
    text = (out / FILE).read_text(encoding="utf-8")
    state = json.loads(text)
    next(iter(state["made"].values()))["seconds"] = 77.0
    (out / FILE).write_text(json.dumps(state), encoding="utf-8")
    next(out.glob("*.png")).unlink()
    report, events = run(folder, options)
    [rec] = State(out).made.values()
    assert len(fakes.stacked) == 1 and len(report.made) == 1 and rec["seconds"] == 77
    assert not any("(77 s)" in str(e) for e in events)  # (what this run has done is told as it was)


def test_pictures_only_and_one_more_recording(folder, fakes):
    """Only the finished pictures are kept. For the new derotated picture the stacks are needed again, the pictures are not."""
    options = Options(keep="pictures", page=False)
    sequence(folder, 4, frames=30)
    run(folder, options)
    out = folder / "stacked"
    first = {f: f.read_bytes() for f in out.glob("*.png") if "derotated" not in f.name}
    assert len(first) == 4 and not (out / WORK).exists()
    record(folder, T0 + 960, frames=30, Seeing_arcsec=1.0)
    report, _ = run(folder, options)
    assert len(fakes.stacked) == 9 and not report.failed and not (out / WORK).exists()
    assert len([f for f in out.glob("*.png") if "derotated" not in f.name]) == 5
    assert all(f.read_bytes() == data for f, data in first.items()) and not [f for f in out.glob("*_2.png") if f in first]
    assert all(p.files["picture"].exists() for p in report.made if p.what == "picture")
    stacked = len(fakes.stacked)
    report, _ = run(folder, options)
    assert len(fakes.stacked) == stacked and not report.made


def test_pictures_only_while_watching_stacks_everything_once(folder, fakes):
    """The derotated picture waits for more recordings: the stacks it will need are kept until then."""
    from planetary_stacker.night.watch import Watcher
    now = [time.time()]
    for k in range(4):
        record(folder, now[0] - 960 + 240 * k, frames=30, Seeing_arcsec=1.0)
    w, out = Watcher(folder, Options(keep="pictures", page=False), clock=lambda: now[0]), folder / "stacked"
    plan, _ = w.look()
    assert any(p.waits for p in plan.pieces)
    run_plan(plan, recording_now=lambda: False)
    assert len(fakes.stacked) == 4 and len(list((out / WORK).glob("*.stacker"))) == 4
    now[0] += 700
    plan, _ = w.look()
    run_plan(plan, recording_now=lambda: False)
    assert len(fakes.stacked) == 4 and fakes.joined == [4] and not (out / WORK).exists()
    assert not list(out.glob("*_2.*"))  # (with the point: "_2" can also be the time in a name, "2026-12-29-0010_2-Jupiter.png")


def test_stacks_of_a_stopped_run_do_not_stay_for_good(folder, fakes):
    """Only the pictures are kept. After a stop the stacks wait in the hidden folder; then every recording has changed."""
    options = Options(keep="pictures", page=False, make_animation=False)
    paths, job = sequence(folder, 3, frames=30), Job()
    work = folder / "stacked" / WORK
    fakes.on_stack = lambda path: job.stop() if len(fakes.stacked) == 3 else None
    report, _ = run(folder, options, job=job)
    assert report.stopped and len(list(work.glob("*.stacker"))) == 2
    fakes.on_stack = lambda path: None
    for p in paths:
        os.utime(p, (time.time() + 5, time.time() + 5))
    report, _ = run(folder, options)
    assert not report.stopped and fakes.joined == [3] and not work.exists()


def test_a_deleted_stack_that_is_needed_is_made_again(folder, fakes):
    sequence(folder, 3, frames=30)
    run(folder, Options(make_derotated=False, page=False))
    gone = sorted((folder / "stacked").glob("*.stacker"))[0]
    gone.unlink()
    run(folder, Options(make_derotated=False, page=False))
    assert len(fakes.stacked) == 3  # its picture is there, and nobody needs the stack
    report, _ = run(folder)
    assert len(fakes.stacked) == 4 and fakes.joined == [3] and not report.failed


def test_one_failed_file_does_not_stop_the_rest(folder, fakes):
    paths = sequence(folder, 5, frames=30)
    fakes.bad = {paths[1].stem: ValueError("Not one frame shows a planet"), paths[2].stem: RuntimeError("oops")}
    report, events = run(folder)
    assert [p.problem for p in report.failed] == ["Not one frame shows a planet",
                                                  "An error inside the program (RuntimeError: oops)"]
    assert fakes.joined == [3] and len(report.made) == 5 and "2 failed" in report.as_text()
    assert paths[1].stem[11:13] in report.as_text()
    assert [e.kind for e in events].count("failed") == 2
    fakes.bad = {}
    fakes.stacked.clear()
    report, _ = run(folder)  # tried again the next time, and then the derotated picture is made with all of them
    assert len(fakes.stacked) == 2 and not report.failed and fakes.joined == [3, 5] and len(report.before) == 3
    run(folder)
    assert len(fakes.stacked) == 2 and fakes.joined == [3, 5]


def test_one_that_always_fails_changes_nothing_later(folder, fakes):
    paths = sequence(folder, 5, frames=30)
    fakes.bad = {paths[1].stem: ValueError("Not one frame shows a planet")}
    run(folder)
    files = sorted(folder.rglob("*"))
    report, _ = run(folder)
    assert len(report.failed) == 1 and not report.made and fakes.joined == [4] and sorted(folder.rglob("*")) == files


def test_what_needs_a_failed_one_is_left_out(folder, fakes):
    for k, f in enumerate("RGB"):
        record(folder, T0 + 100 * k, 90, target="Mars", tag=f, bayer="MONO", Filter=f, frames=30)
    fakes.bad = {"-B": ValueError("no")}
    report, _ = run(folder)
    assert len(report.failed) == 1 and [p.problem for p in report.left_out] == ["There is no picture through B"]


def test_a_recording_that_is_gone(folder, fakes):
    paths = sequence(folder, 3, frames=30)
    plan = planned(folder)
    paths[1].unlink()
    report = run_plan(plan, recording_now=lambda: False)
    assert len(report.failed) == 1 and "not there any more" in report.failed[0].problem and fakes.joined == [2]


def test_the_ai_sets_the_controls_of_a_night(folder, fakes, monkeypatch):
    """Asked about the best recording; the others go the same way from what is found on each. A film's pictures then match."""
    from planetary_stacker.finish import ai
    asked = []

    def finish_with_ai(stack, look, job=None, moves=None):
        asked.append((look, moves))
        n = 1 + len(asked) / 100  # (what is found differs from stack to stack)
        start = replace(look, white=0.7 * n, black=0.1, psf_fwhm=3.0 * n, balance=look.balance or [n, 1, 1])
        new = replace(start, strength=0.2, white=0.6 * n)
        return Picture(stack.image, new, detail_arcsec=0.5), ai.Advice(new, start, 3.0, moves or {"strength": 0.2}, [])
    monkeypatch.setattr(pipeline, "finish_with_ai", finish_with_ai)
    sequence(folder, 3)
    options = Options(ai=True, page=False, make_derotated=False, make_animation=False)
    report, _ = run(folder, options)
    assert len(report.made) == 3 and not fakes.finished
    assert [m for _, m in asked] == [None, {"strength": 0.2}, {"strength": 0.2}]
    assert asked[0][0].balance is None and all(look.balance == [1.01, 1, 1] and look.white is None for look, _ in asked[1:])
    for k, p in enumerate(report.made, 1):  # each file has the settings that make its picture again
        head = pipeline.read_project_head(p.files["project"])["recipe"]
        assert head["name"] == ai.NAME and head["finish"]["strength"] == 0.2
        assert head["finish"]["white"] == pytest.approx(0.6 * (1 + k / 100))
        assert [t for t in p.notes if t.startswith("The AI has set the controls: Sharpness 0.20, Blur ")]
    assert len(run(folder, options)[0].before) == 3 and len(asked) == 3  # nothing is made twice ...
    assert len(run(folder, replace(options, ai=False))[0].made) == 3 and len(fakes.finished) == 3  # ... but it is without the AI
    assert Options.from_json(options.to_json()).ai

    asked.clear()
    assert len(run(folder, replace(options, same_look="each"))[0].made) == 3
    assert [(look.balance, m) for look, m in asked] == [(None, None)] * 3  # asked about every one


def test_the_ai_and_what_it_does_not_know(folder, fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "finish_with_ai", lambda *_a, **_k: pytest.fail("asked all the same"))
    monkeypatch.setattr("planetary_stacker.finish.ai.can_say", lambda _s: "It has not learned the Sun yet.")
    sequence(folder, 2)
    report, _ = run(folder, Options(ai=True, page=False, make_derotated=False, make_animation=False))
    assert len(report.made) == 2 and not report.failed and len(fakes.finished) == 2
    assert all("It has not learned the Sun yet. Finished as the recipe says." in p.notes for p in report.made)


def test_one_look_for_the_night(folder, fakes):
    """Tone and colours are found on the best one and used for the others. What is black and white, and the blur, is each
    picture's own: clouds had made one of them grey."""
    sequence(folder, 6, frames=30)
    run(folder)
    looks = [f.balance for f in fakes.finished]
    assert looks[0] is None and looks[1:6] == [[1, 1, 1]] * 5  # found on the best one, used for the others
    assert all(f.white is None and f.black is None and f.psf_fwhm is None for f in fakes.finished)
    assert looks[6] is None  # the added-up picture has less noise: it finds its own
    fakes.finished.clear()
    record(folder, T0 + 2000, frames=30, Seeing_arcsec=0.9)  # a better one later: the look stays
    run(folder)
    assert fakes.finished[0].balance == [1, 1, 1]
    fakes.finished.clear()
    run(folder, Options(same_look="each", page=False))
    assert all(f.balance is None for f in fakes.finished) and len(fakes.finished) == 7 + 2


def test_which_way_it_turns_is_found_where_it_is_not_known(folder, fakes, monkeypatch):
    from planetary_stacker.geometry import fit
    asked = []

    def find_orientation(stacks, mirrored=None):
        asked.append(len(stacks))
        return type("Found", (), {"sentence": "It turns to the left."})

    monkeypatch.setattr(fit, "find_orientation", find_orientation)
    sequence(folder, 3, frames=30)
    make = fakes.stack
    monkeypatch.setattr(fakes, "stack", lambda *a: replace(make(*a), info={"outline": {"turn_known": False}}))
    report, _ = run(folder)
    assert asked == [3] and "It turns to the left." in report.made[-2].notes


def test_a_part_of_the_program_that_is_missing(folder, fakes, monkeypatch):
    import sys
    mosaic(folder, T0, count=2)
    monkeypatch.setitem(sys.modules, "planetary_stacker.mosaic.make", None)
    report, _ = run(folder)
    assert len(report.made) == 2 and "not there yet" in report.failed[0].problem


def test_the_best_one_first_when_nobody_measured(folder, fakes):
    """Recordings of another program: no seeing, no frame log. A few frames are looked at."""
    from planetary_imager.imaging.ser import SerWriter
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:96, :96].astype(np.float32)
    for k, blur in enumerate((9.0, 5.0, 1.5, 7.0)):
        disk = 85 - 65 * np.tanh(2 * (np.hypot(xx - 48, yy - 48) - 26) / blur)
        folder.mkdir(exist_ok=True)
        path = folder / f"2026-12-26-22{10 + 4 * k}_0-Jupiter.ser"
        w = SerWriter(path, 96, 96, "MONO", 8)
        for f in range(30):
            w.write(np.clip(disk + rng.normal(0, 3, disk.shape), 0, 255).astype(np.uint8), T0 + 240 * k + f)
        w.close()
        os.utime(path, (T0, T0))
    _, events = run(folder)
    assert fakes.stacked[0][13:15] == "18" and [s[13:15] for s in fakes.stacked[1:]] == ["10", "14", "22"]
    assert any("2218_0" in str(e) and e.kind == "note" for e in events)


def test_the_animate_tab_reaches_the_nights_animation(folder, fakes):
    sequence(folder, 12, frames=30)
    chosen = Options.from_json({"page": False, "anim_fps": 12, "anim_between": 1, "anim_end": "pause", "anim_format": "gif",
                                "anim_text": ["time", "scale"], "anim_hold": False, "anim_fill": False, "tab": "Animate"})
    assert Options.from_json(json.loads(json.dumps(chosen.to_json()))) == chosen and Options().anim_text == ["time"]
    report, _ = run(folder, chosen)
    s = fakes.film_settings
    assert (s.fps, s.between, s.end, s.format, s.text, s.up, s.steady, s.fill_gaps) == \
        (12, 1, "pause", "gif", ["time", "scale"], "recorded", False, False)
    assert replace(chosen, anim_north=True) != chosen and not Options().anim_north  # (as the pictures are)
    # another choice there: the animation is made again, the pictures are not
    report, _ = run(folder, replace(chosen, anim_fps=30))
    assert [p.what for p in report.made] == ["animation"] and fakes.film_settings.fps == 30 and len(fakes.stacked) == 12
    report, _ = run(folder, replace(chosen, anim_fps=30))
    assert not report.made


def test_pictures_only_need_no_stacks_in_the_end(folder, fakes):
    sequence(folder, 12, frames=30)
    report, _ = run(folder, Options(keep="pictures", page=False))
    out = folder / "stacked"
    assert not report.failed and fakes.films == [12] and not list(out.rglob("*.stacker")) and not (out / WORK).exists()
    assert len(list(out.glob("*.png"))) == 12 + 3
    report, _ = run(folder, Options(keep="pictures", page=False))
    assert not report.made and len(fakes.stacked) == 12


def test_results_in_a_folder_of_their_own(folder, fakes, tmp_path):
    sequence(folder / "Jupiter/2026-12-26", 4, frames=30)
    record(folder / "Saturn/2026-12-26", T0 - 5000, target="Saturn", frames=30)
    before = sorted(folder.rglob("*"))
    run(folder, Options(results=str(tmp_path / "pictures"), page=True))
    assert sorted(folder.rglob("*")) == before
    assert len(list((tmp_path / "pictures/Jupiter/2026-12-26").glob("*-Jupiter.png"))) == 4
    assert (tmp_path / "pictures/night-2026-12-26.html").exists()
    assert not any(i.finished for i in scan_folder(folder).lights)
    assert all(i.finished for i in scan_folder(folder, results=tmp_path / "pictures").lights)


# --- stopping and starting again ----------------------------------------------------------------------------------------------


def test_stopped_in_the_middle_and_started_again(folder, fakes):
    sequence(folder, 6, frames=30)
    job = Job()
    fakes.on_stack = lambda path: job.stop() if len(fakes.stacked) == 3 else None
    report, events = run(folder, job=job)
    assert report.stopped and len(report.made) == 2 and events[-1].kind == "end" and "Stopped" in report.as_text()
    assert sum("Stopped" in line for e in events for line in str(e).splitlines()) == 1  # one line for one stop
    assert re.fullmatch(r"Stopped: 2 pieces of work finished in \d+ s\. The next run goes on from here", str(events[-1]))
    assert not (folder / "stacked" / LOCK).exists() and State(folder / "stacked").working is None
    fakes.on_stack = lambda path: None
    report, _ = run(folder)
    assert len(fakes.stacked) == 3 + 4 and len(report.before) == 2 and fakes.joined == [3, 3]


PIECES = Options(make_pieces=True, make_long_animation=False, page=False)


@pytest.mark.parametrize("keep", ["stacks", "pictures"])
def test_the_pictures_of_the_pieces_are_made_from_the_finished_stack(folder, fakes, keep):
    path = record(folder, T0, 1800, frames=4000)
    out, fakes.pieces = folder / "stacked", 5
    asked = replace(PIECES, keep=keep)
    if keep == "stacks":
        run(folder, replace(asked, make_pieces=False))  # ticked later: nothing is stacked again
    report, events = run(folder, asked)
    pieces = report.made[-1]
    assert pieces.what == "pieces" and not report.failed and fakes.stacked == [path.name]
    files = sorted((out / f"{path.stem}-pieces").iterdir())
    assert [f.name.partition("-Jupiter-")[2] for f in files] == [f"piece-0{k}.png" for k in range(1, 6)]
    assert list(pieces.files.values()) == files and pieces.pictures[1][1] == files[1]
    at = [sum(int(t) * k for t, k in zip(when.split(":"), (3600, 60, 1))) for when in pieces.files]
    assert [b - a for a, b in zip(at, at[1:])] == [100] * 4
    assert "5 pictures in the folder" in str(events[-2]) and "0.50″ to 0.50″" in pieces.notes[0]
    # in the colours of the whole, each with its own light and blur
    assert all(s.balance == [1, 1, 1] and s.white is None and s.psf_fwhm is None for s in fakes.finished[-5:])
    assert not (out / WORK).exists() and len(list(out.glob("*.stacker"))) == (keep == "stacks")
    # nothing is done twice; they are made again beside the others when they are gone
    assert not run(folder, asked)[0].made
    if keep == "stacks":
        (files[0].parent / "holiday.png").write_bytes(b"somebody else's")
        for f in files:
            f.unlink()
        assert [p.what for p in run(folder, asked)[0].made] == ["pieces"] and len(fakes.stacked) == 1
        assert len(list((out / f"{path.stem}-pieces_2").iterdir())) == 5


def test_a_stack_from_before_the_pieces_were_kept(folder, fakes, monkeypatch):
    """It is stacked again, once: the older one stays."""
    record(folder, T0, 1800, frames=4000)
    out, fakes.pieces = folder / "stacked", 4
    with monkeypatch.context() as m:
        m.setattr(Singles, "write", lambda self, z: None)
        run(folder, replace(PIECES, make_pieces=False))
    assert [p.state for p in planned(folder, PIECES).pieces] == ["waiting", "waiting"]
    report, _ = run(folder, PIECES)
    assert [p.what for p in report.made] == ["picture", "pieces"] and len(fakes.stacked) == 2
    assert len(list(out.glob("*.stacker"))) == 2 and len(report.made[1].files) == 4
    assert not run(folder, PIECES)[0].made and len(fakes.stacked) == 2


def test_a_stack_made_by_hand_from_before_the_pieces_were_kept(folder, fakes, monkeypatch):
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.settings import Settings
    path = record(folder, T0, 1800, frames=4000)
    out, fakes.pieces = folder / "stacked", 4
    out.mkdir()
    stack, _notes = fakes.stack_file(path, None, Job())
    recipe = recipe_of(scan_folder(folder).recordings[0])
    wanted = Settings(make_pieces=True, make_long_animation=False)
    with monkeypatch.context() as m:
        m.setattr(Singles, "write", lambda self, z: None)
        pipeline.save_project(out / "mine.stacker", stack, recipe, [path])
    plan = backend.make_plan(scan_folder(folder), wanted)
    assert [p.state for p in plan.pieces] == ["waiting", "waiting"]  # (its stack has no pieces in it: it is no use here)
    report = backend.run_plan(plan, Job(), lambda e: None)
    assert [p.what for p in report.made] == ["picture", "pieces"] and (out / "mine.stacker").exists()
    assert not backend.run_plan(backend.make_plan(scan_folder(folder), wanted), Job(), lambda e: None).made


@pytest.mark.parametrize("by_hand", [True, False])
def test_a_long_recording_is_called_derotated(folder, fakes, by_hand):
    """Stacked in the window or by the batch, the picture is known to be derotated: at once, after the batch, and with the list
    of an older version, which did not say it."""
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.batch_view import kind_of
    from planetary_stacker.gui.settings import Settings
    path = record(folder, T0, 1800, frames=4000)
    out, fakes.pieces, wanted = folder / "stacked", 4, Settings(make_pieces=True, make_long_animation=False)
    if by_hand:
        out.mkdir()
        stack, _notes = fakes.stack_file(path, None, Job())
        pipeline.save_project(out / "mine.stacker", stack, recipe_of(scan_folder(folder).recordings[0]), [path])

    def kinds():
        plan = backend.make_plan(scan_folder(folder), wanted)
        return plan, [kind_of(p) for p in plan.pieces if p.ended]
    plan, now = kinds()
    assert now == ["derotated"] * by_hand
    backend.run_plan(plan, Job(), lambda e: None)
    assert [kind_of(p) for p in plan.pieces] == ["derotated", "single"] and kinds()[1] == ["derotated", "single"]
    listed = out / FILE
    d = json.loads(listed.read_text(encoding="utf-8"))
    for m in d["made"].values():
        del m["derotated"]
        m["notes"] = []
    listed.write_text(json.dumps(d), encoding="utf-8")
    assert kinds()[1] == ["derotated", "single"] and len(fakes.stacked) == 1


def test_the_best_piece_alone_is_not_called_derotated():
    helped = {"derotation": {"helped": {"helped": False}}}
    assert long.derotated({"pieces": 17}) and not long.derotated({"pieces": 17, **helped}) and not long.derotated({})


def test_a_long_recording_that_could_not_be_cut(folder, fakes):
    """Clouds, or no outline: it is stacked in one go. That is said, and it is not stacked again and again."""
    record(folder, T0, 1800, frames=4000)
    report, events = run(folder, PIECES)
    assert [p.what for p in report.made] == ["picture"] and [p.what for p in report.left_out] == ["pieces"]
    assert any("left out. The recording was stacked in one go" in str(e) for e in events)
    assert not run(folder, PIECES)[0].made and len(fakes.stacked) == 1
    fakes.bad["2"] = ValueError("clouds")
    record(folder / "2", T0, 1800, frames=4000, name="other-2")
    report, _ = run(folder / "2", PIECES)
    assert [p.problem for p in report.left_out] == ["Its recording could not be stacked"]


def test_stopped_or_killed_between_two_pieces(folder, fakes):
    path = record(folder, T0, 1800, frames=4000)
    there, fakes.pieces, job = folder / "stacked" / f"{path.stem}-pieces", 8, Job()
    fakes.on_finish = lambda: job.stop() if len(fakes.finished) == 6 else None
    assert run(folder, PIECES, job=job)[0].stopped and not there.exists()

    def crash():
        if len(list(there.glob("*.png"))) >= 2:
            (there / ".x-piece-03.png.4711-12.part").write_bytes(b"half")
            raise PowerCut

    fakes.on_finish = crash
    with pytest.raises(PowerCut):
        run_plan(planned(folder, PIECES), recording_now=lambda: False)
    assert len(list(there.glob("*.png"))) >= 2
    fakes.on_finish = lambda: None
    report, _ = run(folder, PIECES)
    assert [p.what for p in report.made] == ["pieces"] and len(fakes.stacked) == 1
    assert len(list(there.iterdir())) == 8 and not list(there.parent.glob("*pieces_2"))


def test_the_pieces_on_the_page_about_the_night(folder, fakes):
    record(folder, T0, 1800, frames=4000)
    fakes.pieces = 5
    report, _ = run(folder, replace(PIECES, page=True))
    page = report.page.read_text(encoding="utf-8")
    assert page.count("<img ") == 1 + 5 and "6 pictures, made in " in page and ", its " in page
    assert all(f"<figcaption>{when}</figcaption>" in page for when in report.made[-1].files)


def test_after_a_crash_half_files_are_cleaned_up(folder, fakes):
    paths = sequence(folder, 3, frames=30)
    out = folder / "stacked"

    class PowerCut(BaseException):
        pass

    def crash(path):
        if len(fakes.stacked) == 2:
            (out / f"{path.stem}.stacker.part").write_bytes(b"half")
            (out / "somebody-elses.part").write_bytes(b"other")
            (out / f"{path.stem}-older.part").write_bytes(b"from another time")
            os.utime(out / f"{path.stem}-older.part", (T0, T0))
            raise PowerCut

    fakes.on_stack = crash
    plan = planned(folder)
    with pytest.raises(PowerCut):
        run_plan(plan, recording_now=lambda: False)
    state = State(out)
    assert state.working["title"] and len(list(out.glob("*.part"))) == 3
    (folder / ".recording-5.ser.part").write_bytes(b"the imager's")
    fakes.on_stack = lambda path: None
    report, _ = run(folder)
    assert len(list(out.glob("*.part"))) == 2 and (out / "somebody-elses.part").exists()
    assert (folder / ".recording-5.ser.part").exists()
    assert len(report.made) == 4 and len(report.before) == 1 and len(fakes.stacked) == 4 and paths[0].exists()


class PowerCut(BaseException):
    pass


def test_killed_while_saving_leaves_nothing_twice(folder, fakes, monkeypatch):
    """The picture and the stack are written, the project file is half there: the next run makes them once, under their name."""
    sequence(folder, 3, frames=30)
    out, real, calls = folder / "stacked", pipeline.write_results, []

    def dying(made, recipe, o, stem, keep=pipeline.KEEP, extra=None, wrote=None, beside=""):
        calls.append(stem)
        if len(calls) == 2:
            real(made, recipe, o, stem, ("picture", "stack"), extra, wrote)
            (o / f".{stem}.stacker.4711-12.part").write_bytes(b"half")  # (as io.save names what it is writing)
            raise PowerCut
        real(made, recipe, o, stem, keep, extra, wrote)

    monkeypatch.setattr(pipeline, "write_results", dying)
    with pytest.raises(PowerCut):
        run_plan(planned(folder), recording_now=lambda: False)
    assert (out / f"{calls[1]}.png").exists() and not (out / f"{calls[1]}.stacker").exists()
    (out / "holiday.png").write_bytes(b"somebody else's")
    (folder / ".recording-5.ser.part").write_bytes(b"the imager's")
    monkeypatch.setattr(pipeline, "write_results", real)
    report, _ = run(folder)
    assert len(report.made) == 4 and len(report.before) == 1
    assert len(list(out.glob("*.png"))) == 3 + 1 + 1 and not list(out.glob("*_2*")) and not list(out.glob(".*.part"))
    assert (out / "holiday.png").exists() and (folder / ".recording-5.ser.part").exists()


@pytest.mark.parametrize("death", [PowerCut, KeyboardInterrupt])
def test_what_the_user_made_after_a_crash_stays(folder, fakes, death):
    """The batch dies in the middle of a recording. Before it runs again, the user makes a picture of that recording."""
    sequence(folder, 3, frames=30)
    out = folder / "stacked"

    def crash(path):
        if len(fakes.stacked) == 2:
            raise death

    fakes.on_stack = crash
    with pytest.raises(death):
        run_plan(planned(folder), recording_now=lambda: False)
    assert (State(out).working is None) == (death is KeyboardInterrupt)  # (Ctrl + C: everything was put in order at once)
    name = Path(fakes.stacked[1]).stem
    mine = {out / f"{name}.png": b"mine", out / f"{name}_2.png": b"mine too", out / f"{name}-stack.tif": b"my stack"}
    for f, data in mine.items():
        f.write_bytes(data)
    fakes.on_stack = lambda path: None
    report, _ = run(folder)
    assert len(report.made) == 4 and all(f.read_bytes() == data for f, data in mine.items())


def test_killed_after_saving_it_is_not_made_again(folder, fakes, monkeypatch):
    """All files of a picture are there, but the note that it is finished is not: it is found by its project file."""
    sequence(folder, 3, frames=30)
    out, real, calls = folder / "stacked", State.finish, []

    def dying(self, key, p, project):
        calls.append(p)
        if len(calls) == 2:
            raise PowerCut
        real(self, key, p, project)

    monkeypatch.setattr(State, "finish", dying)
    with pytest.raises(PowerCut):
        run_plan(planned(folder), recording_now=lambda: False)
    monkeypatch.setattr(State, "finish", real)
    report, _ = run(folder)
    assert len(fakes.stacked) == 3 and len(report.before) == 2 and not list(out.glob("*_2*"))
    assert set(report.before[1].files) == {"picture", "stack", "project"} or set(report.before[0].files) == {"picture", "stack",
                                                                                                          "project"}
    assert fakes.joined == [3]  # (and the one made from them has it in it)


def test_stopped_at_the_very_end_of_saving(folder, fakes, monkeypatch):
    sequence(folder, 2, frames=30)
    job, real = Job(), pipeline.write_results

    def stop_after(*a, **k):
        real(*a, **k)
        job.stop()

    monkeypatch.setattr(pipeline, "write_results", stop_after)
    assert run(folder, job=job)[0].stopped
    monkeypatch.setattr(pipeline, "write_results", real)
    report, _ = run(folder)
    assert len(fakes.stacked) == 2 and not list((folder / "stacked").glob("*_2*"))


def test_a_damaged_state_file(folder, fakes):
    sequence(folder, 2, frames=30)
    run(folder)
    (folder / "stacked" / FILE).write_text("{not json")
    report, _ = run(folder)
    assert not report.failed and len(fakes.stacked) == 4
    assert len(list((folder / "stacked").glob("*.png"))) == 6  # (nothing is replaced)


def test_two_programs_in_one_folder(folder, fakes):
    sequence(folder, 2, frames=30)
    other = State(folder / "stacked")
    other.open()
    report, _ = run(folder)
    assert "Another Planetary Stacker" in report.halted and not report.made
    assert sum("Another Planetary Stacker" in line for e in _ for line in str(e).splitlines()) == 1  # said once
    other.close()
    assert len(run(folder)[0].made) == 4


def test_a_full_disk_ends_it(folder, fakes, monkeypatch):
    sequence(folder, 4, frames=30)
    fakes.bad = {"": OSError(28, "No space left on device")}
    report, _ = run(folder)
    assert "is full" in report.halted and len(fakes.stacked) == 1
    fakes.bad = {}
    monkeypatch.setattr(batch, "free_bytes", lambda p: 1e6)
    assert "are free" in run(folder)[0].halted


def test_a_full_disk_told_by_the_saving(folder, fakes, monkeypatch):
    """io.save tells it in its own words; the system's error is under it."""
    sequence(folder, 4, frames=30)

    def write_results(*a, **k):
        try:
            raise OSError(28, "No space left on device")
        except OSError as e:
            raise SaveError("a.png could not be saved in D:/: No space left on device") from e

    monkeypatch.setattr(pipeline, "write_results", write_results)
    report, _ = run(folder)
    assert "is full" in report.halted and len(fakes.stacked) == 1 and report.failed[0].problem.startswith("The disk is full. Make room")


def test_the_disk_goes_away_in_the_middle(folder, fakes, monkeypatch):
    sequence(folder, 4, frames=30)

    def gone(path) -> None:
        if len(fakes.stacked) == 3:
            monkeypatch.setattr(batch, "_there", lambda f: False)
            raise FileNotFoundError(2, "The system cannot find the path specified", str(path))

    fakes.on_stack = gone
    report, lines = run(folder)
    assert report.away and "not there any more" in report.halted and len(report.made) == 2
    assert not report.failed and report.page is None and len(fakes.stacked) == 3  # not tried with the others, too
    monkeypatch.undo()


def test_two_nights_that_began_on_one_date_have_a_look_each(folder, fakes):
    for t in (T0 - 21 * 3600, T0):  # (UTC: just after midnight, and late in the evening)
        record(folder, t, frames=30), record(folder, t + 240, frames=30)
    options = Options(page=False, make_derotated=False, make_animation=False)
    plan = planned(folder, options)
    assert [r.id for r in plan.rows] == ["jupiter 2026-12-26", "jupiter 2026-12-26 (2)"]
    first, second = ({p.look for p in r.pieces} for r in plan.rows)
    assert len(first) == len(second) == 1 and first != second
    run(folder, options)
    assert len(State(folder / "stacked").looks) == 2


def test_two_nights_and_what_cannot_be_used(folder, fakes):
    """Several nights in one folder, with an empty file, a broken one, one that is cut off, and one that is being copied."""
    a = [record(folder, T0 + 86400 * d + 300 * k, 60, frames=30) for d in (0, 1) for k in range(2)]
    whole = a[0].read_bytes()
    old = time.time() - 3600
    for name, data in (("empty.ser", b""), ("broken.ser", b"no recording at all" * 50), ("cut.ser", whole[:len(whole) // 2])):
        (folder / name).write_bytes(data)
        os.utime(folder / name, (old, old))
    (folder / "half a copy.ser").write_bytes(whole[:len(whole) // 3])
    (folder / "copy with its full size.ser").write_bytes(whole[:5000] + bytes(len(whole) - 5000))
    plan = planned(folder)
    assert {r.night for r in plan.rows if r.object} == {"2026-12-26", "2026-12-27"}
    assert {i.path.name for i, _ in plan.left_out} == {"empty.ser", "broken.ser"}
    [note] = [t for t in plan.notes if "still being written or copied" in t]
    assert "half a copy.ser" in note and "copy with its full size.ser" in note
    report = run_plan(plan, recording_now=lambda: False)
    assert not report.failed and set(fakes.stacked) >= {p.name for p in a} | {"cut.ser"} and len(fakes.stacked) == 5
    text = plan.as_text()
    assert "empty.ser: It is empty" in text and "broken.ser: It is not a SER file" in text
    assert "half a copy.ser" in text and "cut" in text


def test_many_recordings(folder, fakes):
    """(300 of them: 38 s on a busy computer, 6 s the second time, nearly all of it for opening files.)"""
    for k in range(60):
        record(folder / "Jupiter", T0 + 45 * k, 40, frames=4, log=False)
    report, _ = run(folder, Options())
    assert len([p for p in report.made if p.what == "picture"]) == 60 and not report.failed
    assert report.page.stat().st_size < 1e6 and not run(folder, Options())[0].made


def test_the_speed_is_remembered(folder, fakes, tmp_path):
    sequence(folder, 3, frames=30)
    speeds = Speeds(tmp_path / "speed.json")
    first = make_plan(scan_folder(folder), speeds=speeds)
    fakes.on_stack = lambda path: time.sleep(0.05)
    run_plan(first, speeds=speeds, recording_now=lambda: False)
    again = Speeds(tmp_path / "speed.json")
    assert again.done.keys() == {"picture", "derotated", "animation"} and len(again.done["picture"]) == 3
    assert not any("guess" in t for t in make_plan(scan_folder(folder), speeds=again).notes)


# --- beside the imager --------------------------------------------------------------------------------------------------------


def test_it_slows_down_while_a_recording_is_made(folder, fakes):
    sequence(folder, 2, frames=30)
    seen = []
    fakes.on_stack = lambda path: (seen.append(os.environ.get(batch.THREADS_ENV)), time.sleep(0.05))
    before = os.environ.get(batch.THREADS_ENV)
    run_plan(planned(folder), recording_now=lambda: True)
    assert seen and all(int(v) == max(1, os.cpu_count() // 4) for v in seen) and os.environ.get(batch.THREADS_ENV) == before


def test_a_growing_recording_is_seen(folder):
    folder.mkdir()
    part = folder / "Jupiter/2026-12-26/.recording-1.ser.part"
    part.parent.mkdir(parents=True)
    recorder = Recorder(folder)

    def r() -> bool:
        recorder._next = 0.0  # (else it looks every few seconds only)
        return recorder()

    assert not r()
    part.write_bytes(b"x")
    assert r()
    with open(part, "ab", buffering=0) as f:
        f.write(b"x" * 1000)
        assert r()  # (seen while the other program still has it open)
        assert recorder()  # (does not look again so soon)
    assert not r()
    part.rename(part.with_name("done.ser"))
    (part.with_name("done.txt")).write_text("x")
    assert not r()


def test_only_finished_recordings_are_taken(folder):
    now = [time.time()]
    record(folder, now[0] - 9000)
    w = Watcher(folder, Options(page=False), clock=lambda: now[0])
    plan, new = w.look()
    assert len(new) == 1 and [p.waits for p in plan.pieces] == [""]
    # the imager records: the file has another name until it is finished
    part = folder / ".recording-7.ser.part"
    part.write_bytes(b"LUCAM-RECORDER" + bytes(500))
    assert w.look()[1] == [] and w.night.now == [part]
    part.unlink()
    done = record(folder, now[0] - 130)
    assert [i.path for i in w.look()[1]] == [done]
    # another program writes its file under its own name: it is taken when nobody has changed it for a while
    slow = record(folder, now[0] - 60, txt=False, log=False, name="other")
    plan, new = w.look()
    assert new == [] and any("being written" in p.waits for p in plan.pieces)
    now[0] += 6
    with open(slow, "ab") as f:
        f.write(bytes(80))
    assert w.look()[1] == []
    now[0] += 6
    assert w.look()[1] == []
    now[0] += 6
    assert [i.path for i in w.look()[1]] == [slow]


def test_groups_wait_until_they_are_complete(folder):
    now = [time.time()]
    t = now[0] - 3 * 240
    for k in range(3):
        record(folder, t + 240 * k, Sequence=f"{k + 1}/4", SequenceStart_UTC=iso(t), SequenceInterval_s="240", frames=30)
    w = Watcher(folder, Options(page=False), clock=lambda: now[0])
    plan, _ = w.look()
    assert [(p.what, bool(p.waits)) for p in plan.pieces] == [("picture", False)] * 3 + [("derotated", True), ("animation", True)]
    record(folder, t + 720, Sequence="4/4", SequenceStart_UTC=iso(t), SequenceInterval_s="240", frames=30)
    plan, _ = w.look()
    assert [bool(p.waits) for p in plan.pieces] == [False] * 6  # all of the sequence is there
    record(folder, t + 960, frames=30)
    plan, _ = w.look()
    assert plan.pieces[-1].waits
    now[0] += 700
    assert not w.look()[0].pieces[-1].waits  # and nothing came for ten minutes


def test_the_pieces_of_one_recording_wait_for_nothing_more(folder):
    record(folder, T0, 1800, frames=4000)
    w = Watcher(folder, Options(make_pieces=True), clock=lambda: T0 + 1900)
    pieces = w.look()[0].rows[0].pieces
    assert {p.what: bool(p.waits) for p in pieces} == {"picture": False, "pieces": False, "animation": True}


def test_the_animation_of_one_recording_waits_for_what_may_still_come(folder):
    now = [time.time()]
    record(folder, now[0] - 1810, 1800, frames=1000)
    w = Watcher(folder, Options(page=False), clock=lambda: now[0])
    assert [(p.what, bool(p.waits)) for p in w.look()[0].pieces] == [("picture", False), ("animation", True)]
    now[0] += 700
    assert not any(p.waits for p in w.look()[0].pieces)


def test_watching_from_beginning_to_end(folder, fakes):
    old = time.time() - 40000
    for k in range(2):
        record(folder, old + 240 * k, frames=30)
    job, lines, codes = Job(), [], []
    t = threading.Thread(target=lambda: codes.append(watch(folder, Options(page=False), lines.append, job, every=0.05)))
    t.start()

    def until(what) -> None:
        end = time.monotonic() + 20
        while not what():
            assert time.monotonic() < end, lines
            time.sleep(0.02)

    until(lambda: len(fakes.stacked) == 2 and fakes.joined == [2])
    fakes.bad = {"Mars": ValueError("Not one frame shows a planet")}
    record(folder, time.time() - 130, target="Mars", frames=30)
    record(folder, time.time() - 130, target="Saturn", frames=30)
    until(lambda: any("Mars" in s and "failed" in s for s in lines) and any("Saturn" in s and "detail" in s for s in lines))
    time.sleep(0.3)
    assert len(fakes.stacked) == 4  # the failed one is not tried again and again
    job.stop()
    t.join(10)
    assert codes == [0] and lines[0].startswith("Watching") and any(s.startswith("New: ") for s in lines)


def test_a_window_is_told_the_plan_when_recordings_come(folder, fakes):
    """on_plan: at the first look, and when something has come. The events that follow are about that plan's pieces."""
    record(folder, time.time() - 40000, frames=30)
    job, lines, plans, events, said = Job(), [], [], [], []
    from planetary_stacker.night import watch as module

    def progress(_at: float, text: str) -> None:
        said.append(text)

    job = Job(progress)
    t = threading.Thread(target=lambda: watch(folder, Options(page=False), lines.append, job, every=0.05,
                                              on_event=events.append, on_plan=lambda plan, new: plans.append((plan, list(new)))))
    t.start()

    def until(what) -> None:
        end = time.monotonic() + 20
        while not what():
            assert time.monotonic() < end, lines
            time.sleep(0.02)

    until(lambda: len(fakes.stacked) == 1 and module.WAITING in said)
    assert len(plans) >= 1 and len(plans[0][0].night.recordings) == 1
    before = len(plans)
    time.sleep(0.4)
    assert len(plans) == before, "nothing came: nothing is told"
    record(folder, time.time() - 130, target="Saturn", frames=30)
    until(lambda: sum(e.kind == "done" for e in events) == 2)
    job.stop()
    t.join(10)
    plan, new = next((pl, n) for pl, n in plans[before:] if n)
    assert [i.path.name for i in new] == [i.path.name for i in plan.night.recordings if "Saturn" in i.path.name]
    done = [e.piece for e in events if e.kind == "done" and e.piece is not None]
    told = [q for pl, _n in plans for q in pl.pieces]
    assert len(done) == 2 and all(any(d is q for q in told) for d in done), "the events are about pieces of a plan that was told"


def test_the_disk_is_away_for_a_while(folder, fakes):
    record(folder, time.time() - 9000, frames=30)
    away, lines, job = folder.with_name("away"), [], Job()
    folder.rename(away)
    t = threading.Thread(target=lambda: watch(folder, Options(page=False), lines.append, job, every=0.02))
    t.start()
    time.sleep(0.5)
    assert len(lines) == 1 and "cannot be read" in lines[0]
    away.rename(folder)
    end = time.monotonic() + 10
    while not fakes.stacked and time.monotonic() < end:
        time.sleep(0.05)
    job.stop()
    t.join(10)
    assert len(fakes.stacked) == 1


# --- the page -----------------------------------------------------------------------------------------------------------------


def test_the_page_is_safe_and_whole(folder, fakes, tmp_path):
    sequence(folder / "Jupiter", 5, frames=30)
    record(folder / "x", T0 + 2000, target='<script>alert("1")</script>&', Object=None, level=lambda at: 20 if at > 0.5
           else 100)
    plan = planned(folder, site=SITE)
    path = write_page(plan, path=tmp_path / "page.html")
    text = path.read_text(encoding="utf-8")
    assert "<script" not in text and "&lt;script&gt;" in text and "http" not in text.replace("http-equiv", "")
    assert "Height" in text and "Seeing" in text and "Clouds" in text and text.count("<svg") == 2
    assert "nan" not in text.lower().split("<style>")[0]
    for tag in ("table", "svg", "div", "figure", "g", "tr"):
        assert len(re.findall(rf"<{tag}[ >]", text)) == text.count(f"</{tag}>"), tag


@pytest.mark.parametrize("text, want", [
    (r"D:\Users\some one\night\a b.ser is not there", "a b.ser is not there"), (r"\\nas\share\a.ser: no", "a.ser: no"),
    ("/home/me/night/a.ser is gone", "a.ser is gone"), (r"D:\captures is gone", "captures is gone"),
    ("Y:\\ is not there", "Y:\\ is not there"), ("1/2 of it, 3 / 4", "1/2 of it, 3 / 4"), ("C:/a/b.txt", "b.txt"),
    ("see https://example.org/a/b.html", "see https://example.org/a/b.html"), ("Tile 3/17: no", "Tile 3/17: no")])
def test_no_folders_of_this_computer_in_the_page(text, want):
    from planetary_stacker.night.report import _t
    assert _t(text) == want


def test_the_page_after_trouble_has_no_folders_in_it(folder, fakes):
    sequence(folder / "Jupiter", 5, frames=30)
    plan = planned(folder, Options())
    fakes.bad = {"-2144": FileNotFoundError(2, "gone", str(folder / "Jupiter" / "x.ser"))}
    report = run_plan(plan, recording_now=lambda: False)
    plan.night.notes.append(f"The folder {folder} cannot be read")
    text = write_page(plan, report).read_text(encoding="utf-8")
    assert report.failed and "x.ser is not there any more" in text and "The folder captures cannot be read" in text
    assert str(folder.parent) not in text and folder.parent.as_posix() not in text


def test_the_page_replaces_only_its_own(folder, fakes):
    sequence(folder, 2, frames=30)
    a = write_page(planned(folder))
    assert write_page(planned(folder)) == a
    a.write_text("my own notes")
    b = write_page(planned(folder))
    assert b != a and a.read_text() == "my own notes" and b.name == "night-2026-12-26_2.html"


def test_two_planets_of_one_date_in_one_results_folder(tmp_path, fakes):
    """The reports of both stay, and each night finds its own."""
    from planetary_stacker.gui.backend import night_page
    options = Options(results=str(tmp_path / "pictures"), make_derotated=False, make_animation=False)
    pages = {}
    for k, name in enumerate(("Jupiter", "Saturn")):
        record(tmp_path / name, T0 + 900 * k, 60, target=name, frames=30)
        pages[name] = run_plan(make_plan(scan_folder(tmp_path / name), options)).page
    assert pages["Jupiter"] != pages["Saturn"]
    for name, page in pages.items():
        plan = make_plan(scan_folder(tmp_path / name), options)
        assert name in page.read_text(encoding="utf-8") and night_page(plan) == page == write_page(plan)
        assert str(tmp_path) not in page.read_text(encoding="utf-8")


# --- what the user said -------------------------------------------------------------------------------------------------------


def test_what_the_user_said_counts_as_in_the_window(folder, fakes):
    a = record(folder, T0, 60, target="Jupiter")
    b = record(folder, T0 + 300, 60, target="Jupiter")
    night = scan_folder(folder)
    night.recordings[0].found = (*night.recordings[0].found, Problem("The times make no sense", TIMES))
    said = {a: {"mid": T0 + 400, "north_deg": 12.0, "mirrored": None}, b: {"object": "mars", "mirrored": True}}
    options = Options(page=False, said=said)
    plan = make_plan(night, options)
    assert [(r.object, [i.path for i in r.items]) for r in plan.rows] == [("mars", [b]), ("jupiter", [a])]  # by the new time
    i = plan.rows[1].items[0]
    assert i.mid == T0 + 400 and i.end - i.start == pytest.approx(60, abs=0.01) and not i.problems
    assert night.recordings[0].mid == pytest.approx(T0 + 30, abs=0.01)  # the night itself is as it was
    report = run_plan(plan)
    assert not report.failed
    assert fakes.known == {
        a.name: {"mid": (T0 + 400, "typed in"), "north_deg": (12.0, "typed in"), "object": ("jupiter", "file")},
        b.name: {"object": ("mars", "typed in"), "mirrored": (True, "typed in")}}
    # said again: nothing to do. Another north: that one again, and only that one
    again = make_plan(scan_folder(folder), Options.from_json(json.loads(json.dumps(options.to_json()))))
    assert again.options.said[a] == said[a] and all(p.state == "before" for p in again.pieces)
    said[a]["north_deg"] = 13.0
    third = make_plan(scan_folder(folder), options)
    assert {p.sources[0].path: p.state for p in third.pieces} == {a: "waiting", b: "before"}


def test_what_the_night_knows_already_is_not_done_twice(folder):
    a = record(folder, T0, 60)
    night = scan_folder(folder)
    i = night.recordings[0]
    i.start, i.mid, i.end = i.start + 5, i.mid + 5, i.end + 5  # (the window has put it there)
    plan = make_plan(night, Options(said={a: {"mid": i.mid}}))
    assert plan.night is night and plan.rows[0].items[0] is i


def test_only_the_night_asked_for(folder):
    a = record(folder, T0, 60)
    record(folder, T0 + 86400, 60)
    night = scan_folder(folder)
    plan = make_plan(replace(night, nights=night.nights[:1]), Options(said={a: {"object": "saturn"}}))
    assert [r.object for r in plan.rows] == ["saturn"]


# --- flats and darks ----------------------------------------------------------------------------------------------------------


def states(plan) -> dict[str, str]:
    return {p.title: p.state for p in plan.pieces}


def test_a_flat_that_comes_later_makes_only_its_recordings_again(folder, fakes):
    night = folder / "Jupiter/2026-12-26"
    a = record(night, T0, 60)
    b = record(night, T0 + 240, 60)
    c = record(folder / "Mars/2026-12-26", T0 + 7200, 60, target="Mars", Gain=100)
    run_plan(planned(folder))
    assert len(fakes.stacked) == 3
    flat = record(night, T0 + 900, 5, 50, tag="flat", Kind="flat", log=False)
    n = scan_folder(folder)
    assert [i.uses for i in n.lights] == [{"flat": flat}, {"flat": flat}, {}]  # (Mars was taken at another gain)
    plan = planned(folder)
    assert [p.state for r in plan.rows for p in r.pieces] == ["waiting"] * 4 + ["before"]  # both, and what was made from them
    fakes.stacked.clear()
    run_plan(plan)
    assert sorted(fakes.stacked) == sorted([a.name, b.name])
    assert all(p.state == "before" for p in planned(folder).pieces)
    # a dark with another exposure belongs to nobody
    record(night, T0 + 1000, 5, 50, tag="dark", Kind="dark", log=False, Exposure_ms=20.0)
    assert all(p.state == "before" for p in planned(folder).pieces)
    # one for a single recording belongs to it, and the nearest one to the others
    own = record(night, T0 + 7000, 5, 50, tag="flat", Kind="flat", MadeFor=a.name, log=False)
    assert [i.uses.get("flat") for i in scan_folder(folder).lights] == [own, flat, None]
    assert c.exists()


def test_a_flat_of_the_day_before_counts_when_one_night_is_opened(folder):
    flat = record(folder / "2026-12-25", T0 - 86400, 5, 50, tag="flat", Kind="flat", log=False)
    record(folder / "2026-12-25", T0 - 80000, 5, 50)
    record(folder / "2026-12-26", T0, 60)
    n = scan_folder(folder / "2026-12-26")
    assert len(n.recordings) == 1 and n.recordings[0].uses == {"flat": flat}
    again = scan_folder(folder / "2026-12-26", previous=n)
    assert again.recordings[0].uses == {"flat": flat} and all(again.beside[p] is n.beside[p] for p in n.beside)


def test_the_key_is_the_choice_of_the_stacking_itself(folder):
    """What the scan says without opening a file is what find_calibration takes."""
    from planetary_stacker.io.calibrate import find_calibration
    night = folder / "2026-12-26"
    a = record(night, T0, 60)
    record(night / "flats", T0 + 900, 5, 50, tag="flat", Kind="flat", log=False)
    record(night, T0 + 800, 5, 50, tag="flat", Kind="flat", log=False, Gain=10)
    record(night, T0 + 1000, 5, 50, tag="flat", Kind="flat", log=False, bayer="MONO")
    record(night, T0 + 700, 5, 50, tag="flat", Kind="flat", log=False, size=(24, 40))
    [i] = scan_folder(folder).lights
    found, _ = find_calibration(a, dark=False)
    assert i.uses["flat"].name == found.flat_file and i.uses["flat"].parent.name == "flats"


def test_the_tiles_of_a_mosaic_are_stacked_as_a_surface(folder, fakes):
    mosaic(folder / "Moon/2026-12-26", T0, count=2)
    record(folder / "Jupiter/2026-12-26", T0 + 5000, 60)
    plan = planned(folder)
    run_plan(plan)
    assert [s.surface for s in fakes.settings.values()] == [True, True, None]
    last = next(p for p in plan.pieces if p.what == "mosaic")
    assert set(last.files) == {"picture", "stack", "project"} and last.notes == ["2 tiles joined"] and last.detail == 0.7


def test_only_the_picture_of_a_mosaic(folder, fakes):
    where = folder / "Moon/2026-12-26"
    mosaic(where, T0, count=2)
    plan = planned(folder, Options(page=False, keep="pictures"))
    run_plan(plan)
    assert sorted(p.name for p in (where / "stacked").iterdir()) == ["2026-12-26-2139_0-Moon-mosaic.png", FILE]  # (as the tab)
    assert all(p.state == "before" for p in planned(folder, Options(page=False, keep="pictures")).pieces)

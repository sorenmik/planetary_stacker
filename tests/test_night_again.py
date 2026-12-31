"""A night that is finished, made again: because settings changed, or because it is asked for. Sharpened again from the stacks
that are kept, or stacked again; the new files take the place of the batch's own, and of no file that somebody has changed."""
import json
import os
import time

import pytest
import test_night_batch as tools
from test_night import T0, mosaic, record, sequence

from planetary_stacker import pipeline
from planetary_stacker.jobs import Job
from planetary_stacker.night import state as state_
from planetary_stacker.night.plan import Options, make_plan
from planetary_stacker.night.scan import scan_folder
from planetary_stacker.night.state import FILE, State

fakes, folder, own_folder = tools.fakes, tools.folder, tools.own_folder  # (fixtures)
run, planned = tools.run, tools.planned

EACH = {"same_look": "each", "page": False}  # other sharpening, the same stacks


def files(out) -> dict[str, int]:
    """Every file of the results with the moment it was written, without the batch's own list."""
    return {f.relative_to(out).as_posix(): f.stat().st_mtime_ns for f in out.rglob("*") if f.is_file() and f.name != FILE}


def new(before: dict, after: dict) -> set[str]:
    return {f for f in after if before.get(f) != after[f]}


def hows(plan) -> list[str]:
    return [p.how for p in plan.pieces]


def test_other_sharpening_is_made_from_the_stacks_that_are_kept(folder, fakes):
    sequence(folder, 3, frames=30)
    run(folder)
    out = folder / "stacked"
    before = files(out)
    plan = planned(folder, Options(**EACH))
    assert hows(plan) == ["sharpen"] * 4 + [""] and all("Batch tab" in p.why for p in plan.pieces[:4])
    assert not plan.pieces[0].needs and plan.seconds < 25, "nothing is stacked for it"
    text = plan.as_text()
    assert "4 pieces of work are made again, as “Sharpening and colours” on the Batch tab changed: 4 sharpened again" in text
    assert "1 finished piece of work stays as it is" in text and "made already" not in text
    report, events = run(folder, Options(**EACH))
    after = files(out)
    assert len(fakes.stacked) == 3 and fakes.joined == [3] and len(report.again) == 4 and not report.failed
    assert set(after) == set(before), "no _2 beside the old ones"
    assert new(before, after) == {f for f in after if f.endswith((".png", ".stacker"))}
    assert "sharpened again" in str(events) and "(4 of them made again)" in report.as_text()
    assert pipeline.read_project_head(report.made[0].project)["night"]["key"] in State(out).made
    assert len(State(out).made) == 5 and not list(out.glob(".*.part")) and not (out / tools.WORK).exists()
    report, _ = run(folder, Options(**EACH))
    assert not report.made and len(report.before) == 5
    # other settings of the animation: the new film has its own name, and the old one of the batch goes
    report, _ = run(folder, Options(anim_fps=12, **EACH))
    assert [p.what for p in report.made] == ["animation"] and fakes.films == [3, 3]
    assert set(files(out)) - set(before) == {"film2.gif", "film2.gif.json"} and "film1.gif" not in files(out)


def test_other_stacking_is_stacked_again_into_the_same_files(folder, fakes, monkeypatch):
    from planetary_stacker.night import plan as plan_
    sequence(folder, 2, frames=30)
    options = Options(make_derotated=False, make_animation=False, page=False)
    run(folder, options)
    out = folder / "stacked"
    before, real = files(out), plan_.recipe_of

    def enlarged(i, store=None):
        r = real(i, store)
        return tools.replace(r, stack=tools.replace(r.stack, enlarge=1.5))
    for module in (plan_, state_, tools.batch):
        monkeypatch.setattr(module, "recipe_of", enlarged)
    plan = planned(folder, options)
    assert hows(plan) == ["stack", "stack"] and plan.pieces[0].why == "the stacking settings of the recipe changed"
    report, _ = run(folder, options)
    assert len(fakes.stacked) == 4 and new(before, files(out)) == set(before) and set(files(out)) == set(before)
    assert fakes.settings[fakes.stacked[-1]].enlarge == 1.5


def test_a_file_that_was_changed_is_never_replaced(folder, fakes):
    sequence(folder, 2, frames=30)
    options = {"make_derotated": False, "make_animation": False}
    run(folder, Options(page=False, **options))
    out = folder / "stacked"
    mine, other = sorted(out.glob("*.png"))
    mine.write_bytes(b"retouched by hand")
    before = files(out)
    plan = planned(folder, Options(**EACH, **options))
    assert hows(plan) == ["sharpen", "sharpen"] and sorted(bool(p.old) for p in plan.pieces) == [False, True]
    report, _ = run(folder, Options(**EACH, **options))
    after = files(out)
    assert mine.read_bytes() == b"retouched by hand" and not new(before, after) & {f for f in before if f.startswith(mine.stem)}
    # (all three under the new name: a picture never lies beside a stack that it was not made from)
    assert set(after) - set(before) == {f"{mine.stem}_2{end}" for end in (".png", "-stack.tif", ".stacker")}
    assert new(before, after) & set(before) == {other.name, other.with_suffix(".stacker").name}
    # the next time the new one is the batch's own, and the changed one still stays
    run(folder, Options(page=False, **options))
    assert mine.read_bytes() == b"retouched by hand" and set(files(out)) == set(after)


@pytest.mark.parametrize("how", ["sharpen", "stack"])
def test_everything_again_when_it_is_asked_for(folder, fakes, how):
    sequence(folder, 3, frames=30)
    run(folder)
    out = folder / "stacked"
    before, finished = files(out), len(fakes.finished)
    assert all(p.state == "before" for p in planned(folder).pieces)
    plan = planned(folder, Options(page=False, again=how))
    assert all(p.why == "you asked for it" for p in plan.pieces)
    assert hows(plan) == (["sharpen"] * 4 + ["make"] if how == "sharpen" else ["stack"] * 3 + ["make"] * 2)
    assert planned(folder).seconds == 0, "looking at it changes nothing"
    report, _ = run(folder, Options(page=False, again=how))
    after = files(out)
    assert len(report.made) == len(report.again) == 5 and len(fakes.stacked) == (3 if how == "sharpen" else 6)
    assert len(fakes.finished) > finished and fakes.joined == ([3] if how == "sharpen" else [3, 3])
    assert {f for f in after if f.endswith(".png")} == {f for f in before if f.endswith(".png")}
    same = {f for f in after if after[f] == before.get(f)}
    assert same == ({f for f in after if f.endswith("-stack.tif")} if how == "sharpen" else set())
    assert all(p.state == "before" for p in planned(folder).pieces), "once, not at every run from now on"
    assert not any("again" in rec for rec in State(out).made.values())


def test_the_look_of_the_night_is_found_anew(folder, fakes):
    sequence(folder, 3, frames=30)
    options = {"make_derotated": False, "make_animation": False, "page": False}
    run(folder, Options(**options))
    found = State(folder / "stacked").looks
    asked = len(fakes.finished)
    run(folder, Options(again="sharpen", **options))
    looks = [s.balance for s in fakes.finished[asked:]]
    assert looks[0] is None and looks[1] == looks[2] is not None, "found on the best one again, used for the others"
    assert State(folder / "stacked").looks.keys() == found.keys()


def test_a_run_that_is_stopped_goes_on_making_it_again(folder, fakes):
    sequence(folder, 3, frames=30)
    options = {"make_derotated": False, "make_animation": False, "page": False}
    run(folder, Options(**options))
    job = Job()
    fakes.on_stack = lambda path: job.stop() if len(fakes.stacked) == 5 else None
    report, _ = run(folder, Options(again="stack", **options), job=job)
    assert report.stopped and len(report.made) == 1
    fakes.on_stack = lambda path: None
    plan = planned(folder, Options(**options))
    assert [p.state for p in plan.pieces] == ["before", "waiting", "waiting"] and hows(plan) == ["", "stack", "stack"]
    assert "2 pieces of work are made again, as you asked for it: 2 stacked again" in plan.as_text()
    report, _ = run(folder, Options(**options))
    assert len(report.made) == 2 and len(fakes.stacked) == 7 and not report.stopped
    assert not run(folder, Options(**options))[0].made and len(list((folder / "stacked").glob("*.png"))) == 3


def test_without_stacks_nothing_can_be_sharpened_again(folder, fakes):
    sequence(folder, 3, frames=30)
    only = {"keep": "pictures", "page": False}
    run(folder, Options(**only))
    out = folder / "stacked"
    before = files(out)
    plan = planned(folder, Options(again="sharpen", **only))
    assert all(p.ended for p in plan.pieces) and [p.stays for p in plan.pieces] == ["no stack was kept"] * 4 + [
        "the stacks needed for it were not kept"]
    report, _ = run(folder, Options(again="sharpen", **only))
    assert not report.made and len(fakes.stacked) == 3 and files(out) == before
    assert not any(rec.get("again") for rec in State(out).made.values())
    assert not any(p.stays for p in planned(folder, Options(**only)).pieces)
    # stacking again is always possible
    plan = planned(folder, Options(again="stack", **only))
    assert hows(plan) == ["stack"] * 3 + ["make"] * 2
    report, _ = run(folder, Options(again="stack", **only))
    assert len(report.made) == 5 and len(fakes.stacked) == 6
    assert {f for f in files(out) if not f.startswith("film")} == {f for f in before if not f.startswith("film")}


def test_only_what_is_switched_on_is_made_again(folder, fakes):
    sequence(folder / "Jupiter", 2, frames=30)
    record(folder / "Saturn", T0 + 5000, target="Saturn", frames=30)
    options = {"make_derotated": False, "make_animation": False, "page": False}
    run(folder, Options(**options))
    saturn = next(r.id for r in planned(folder).rows if r.name == "Saturn")
    before = files(folder)
    plan = planned(folder, Options(again="stack", off=[saturn], **options))
    assert [(r.name, [p.how for p in r.pieces]) for r in plan.rows] == [("Jupiter", ["stack", "stack"]), ("Saturn", [""])]
    run_ = tools.run_plan(plan, None, None, recording_now=lambda: False)
    assert len(run_.made) == 2 and len(fakes.stacked) == 5
    assert all("Jupiter" in f for f in new(before, files(folder)))
    assert all(p.state == "before" for p in planned(folder, Options(**options)).pieces)


def test_a_failure_in_the_middle_leaves_the_old_files(folder, fakes):
    sequence(folder, 2, frames=30)
    options = {"make_derotated": False, "make_animation": False, "page": False}
    run(folder, Options(**options))
    out = folder / "stacked"
    before = files(out)

    def breaks(made, recipe, where, stem, keep, *more):
        tools.Fakes.write_results(made, recipe, where, stem, ("picture",), *more)  # (the picture is written, then it ends)
        raise OSError(28, "No space left on device")
    real, pipeline.write_results = pipeline.write_results, breaks
    try:
        report, _ = run(folder, Options(again="sharpen", **options))
    finally:
        pipeline.write_results = real
    assert report.halted and files(out) == before, "the old ones are whole, and nothing new lies beside them"
    report, _ = run(folder, Options(**options))  # (what was asked for is still asked for)
    assert len(report.made) == 2 and set(files(out)) == set(before) and len(new(before, files(out))) == 4


def test_a_list_of_an_older_version(folder, fakes, monkeypatch):
    """It notes neither sizes nor settings. Its stacks are sharpened again when they were made in the same way; its files are
    the batch's own when the stack says so and they are no newer than the list."""
    sequence(folder, 3, frames=30)
    options = {"make_derotated": False, "make_animation": False, "page": False}
    with monkeypatch.context() as m:
        for module in (pipeline, state_):
            m.setattr(module, "__version__", "0.0.9")
        run(folder, Options(**options))
    out = folder / "stacked"
    d = json.loads((out / FILE).read_text(encoding="utf-8"))
    for rec in d["made"].values():
        for name in ("marks", "version", "stack", "settings"):
            del rec[name]
    for look in d["looks"].values():
        del look["version"]
    (out / FILE).write_text(json.dumps(d), encoding="utf-8")
    a, b, c = sorted(out.glob("*.png"))
    time.sleep(0.01)
    os.utime(b, (time.time() + 60, time.time() + 60))  # (changed since)
    # what the window had made was put on that list too, as if the batch had made it
    by_hand = pipeline.read_project_head(c.with_suffix(".stacker"))
    del by_hand["night"]
    stack, recipe, _head = pipeline.open_project(c.with_suffix(".stacker"))
    pipeline.save_project(c.with_suffix(".stacker"), stack, recipe, [folder / name for name in by_hand["sources"]])
    before = files(out)
    plan = planned(folder, Options(**options))
    assert hows(plan) == ["sharpen"] * 3 and all("or the program have changed" in p.why for p in plan.pieces)
    assert sorted(bool(p.old) for p in plan.pieces) == [False, False, True]
    report, _ = run(folder, Options(**options))
    after = files(out)
    assert len(report.made) == 3 and len(fakes.stacked) == 3
    assert {f for f in new(before, after) if f in before} == {a.name, a.with_suffix(".stacker").name}
    assert sorted(f for f in after if f not in before and f.endswith(".png")) == [f"{b.stem}_2.png", f"{c.stem}_2.png"]


def test_the_pieces_of_a_long_recording_again(folder, fakes):
    record(folder, T0, 1800, frames=4000)
    fakes.pieces = 4
    options = {"make_pieces": True, "make_long_animation": False, "page": False}
    run(folder, Options(**options))
    out = folder / "stacked"
    before = files(out)
    assert sum("-pieces/" in f for f in before) == 4
    report, _ = run(folder, Options(again="sharpen", **options))
    after = files(out)
    assert [p.what for p in report.made] == ["picture", "pieces"] and len(fakes.stacked) == 1
    assert set(after) == set(before) and len(new(before, after)) == 4 + 2 and not list(out.glob("*-pieces_2"))


def test_a_mosaic_again(folder, fakes):
    where = folder / "Moon/2026-12-26"
    mosaic(where, T0, count=2)
    run(folder)
    before = files(where / "stacked")
    plan = planned(folder, Options(page=False, again="sharpen"))
    assert hows(plan) == ["", "", "make"], "its tiles are nothing to look at: they stay"
    report, _ = run(folder, Options(page=False, again="sharpen"))
    after = files(where / "stacked")
    assert len(report.made) == 1 and len(fakes.stacked) == 2 and set(after) == set(before)
    assert new(before, after) == {f for f in after if "-mosaic." in f or "-mosaic-stack." in f}


def test_what_was_made_in_the_window_stays(folder, fakes):
    """The batch finds it made, and leaves it alone whatever changes; asked to make everything again, it writes its own
    beside it."""
    path = record(folder, T0, 60, frames=30)
    out = folder / "stacked"
    out.mkdir()
    stack, _notes = fakes.stack_file(path, None, Job())
    recipe = tools.recipe_of(scan_folder(folder).recordings[0])
    pipeline.save_project(out / "mine.stacker", stack, recipe, [path])
    (out / "mine.png").write_bytes(b"mine")
    plan = planned(folder)
    assert [p.state for p in plan.pieces] == ["before"] and plan.pieces[0].notes == ["Made in the window"]
    assert [p.state for p in planned(folder, Options(**EACH)).pieces] == ["before"]
    report, _ = run(folder)
    assert not report.made and len(fakes.stacked) == 1 and not State(out).made
    plan = planned(folder, Options(page=False, again="sharpen"))
    assert hows(plan) == ["sharpen"] and plan.pieces[0].source == out / "mine.stacker" and not plan.pieces[0].old
    report, _ = run(folder, Options(page=False, again="sharpen"))
    assert len(report.made) == 1 and len(fakes.stacked) == 1 and (out / "mine.png").read_bytes() == b"mine"
    ends = (".png", "-stack.tif", ".stacker")
    assert {f.name for f in report.made[0].files.values()} == {f"{path.stem}{end}" for end in ends}
    assert [p.state for p in planned(folder).pieces] == ["before"]


def test_what_will_happen_is_said_before(folder, fakes):
    sequence(folder, 3, frames=30)
    options = {"make_derotated": False, "make_animation": False}
    run(folder, Options(page=False, **options))
    record(folder, T0 + 960, frames=30, Seeing_arcsec=1.0)
    plan = make_plan(scan_folder(folder), Options(**EACH, **options))
    assert plan.what_happens() == [
        "1 piece of work is new",
        "3 pieces of work are made again, as “Sharpening and colours” on the Batch tab changed: 3 sharpened again from the "
        "stack"]
    plan = make_plan(scan_folder(folder), Options(page=False, **options))
    assert plan.what_happens() == ["3 finished pieces of work stay as they are"]
    run(folder, Options(page=False, **options))
    assert make_plan(scan_folder(folder), Options(page=False, **options)).what_happens() == []


def test_again_on_the_command_line(folder, fakes, capsys, monkeypatch):
    from planetary_stacker import __main__ as main
    monkeypatch.setattr("planetary_stacker.cli._store", lambda: None)
    sequence(folder, 2, frames=30)
    assert main.main(["night", str(folder), "-q"]) == 0
    capsys.readouterr()
    assert main.main(["night", str(folder)]) == 0
    said = "".join(capsys.readouterr())
    assert "nothing new was made" in said and "--again sharpen" in said and "--again stack" in said
    assert main.main(["night", str(folder), "--again", "sharpen", "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert "4 pieces of work are made again, as you asked for it: 3 sharpened again from the stack, 1 made anew" in said
    assert len(fakes.stacked) == 2
    assert main.main(["night", str(folder), "--again", "stack"]) == 0
    assert len(fakes.stacked) == 4 and "(4 of them made again)" in "".join(capsys.readouterr())
    assert len(list((folder / "stacked").glob("*.png"))) == 3
    with pytest.raises(SystemExit):
        main.main(["night", str(folder), "--again", "everything"])

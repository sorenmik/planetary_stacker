"""“Run batch” on a night that is finished: it asks whether to sharpen or to stack again, says before what will happen, and puts
the new pictures in the place of the old ones."""
import os
import threading

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402

pump, make, ready = tools.pump, tools.make, tools.ready
app, master, night = tools.app, tools.master, tools.night  # (fixtures)


@pytest.fixture
def window(app, night):
    """The night made once by the batch: three pictures and one behind clouds, no animation."""
    w = make(app, measure_at_once=False, make_animation=False)
    w.asked = []
    w.ask_again = lambda plans: w.asked.append(plans) or ""
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    run(app, w)
    yield w
    tools.gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


def run(app, w) -> None:
    w.night_run_b.click()
    assert pump(app, 1, lambda: not w.session.running and w.work.idle(), patience=150), w.log.toPlainText()
    assert pump(app, 0.3, lambda: w.session.plan is not None and w.work.idle())


def files(night) -> dict[str, int]:
    return {f.name: f.stat().st_mtime_ns for f in (night / "stacked").iterdir() if f.suffix in (".png", ".tif", ".stacker")}


def planned(app, w):
    w.show_tab(w.batch)
    w.session.plan_again()
    assert pump(app, 0.3, lambda: w.work.idle())
    return w.session.plan


def test_run_batch_on_a_finished_night_asks_and_does_nothing_by_itself(app, window, night):
    w, before = window, files(night)
    assert w.batch_view.summary()[0].startswith("Done: everything in this night is made. “Run batch” asks")
    assert "Everything that is ticked is made" in w.batch.happens.text() and w.batch.again.isEnabled()
    w.night_run_b.click()
    assert pump(app, 1, lambda: len(w.asked) == 1 and w.work.idle()) and not w.session.running
    sharpen, stack = w.asked[0]["sharpen"], w.asked[0]["stack"]
    assert {p.how for p in sharpen.pieces} == {"sharpen"} and {p.how for p in stack.pieces} == {"stack", "make"}
    assert files(night) == before and "finished before" not in w.log.toPlainText().split("\n")[-1]
    w.batch.again.click()  # the same question from the Batch tab
    assert pump(app, 1, lambda: len(w.asked) == 2 and w.work.idle()) and files(night) == before


def test_the_question_says_what_each_way_takes(app, window):
    from planetary_stacker.gui.again_dialog import AgainDialog
    w = window
    w.night_run_b.click()
    assert pump(app, 1, lambda: len(w.asked) == 1 and w.work.idle())
    d = AgainDialog(w, w.asked[0])
    try:
        n = len(w.session.plan.pieces)
        assert f"Everything of this night is made: {n} pieces of work (Jupiter)" in d.head.text()
        for b, text in ((d.sharpen_b, d.sharpen_note), (d.stack_b, d.stack_note)):
            assert b.isEnabled() and b.toolTip() and f"{n} pieces of work, about " in text.text()
        assert "Nothing is stacked" in d.sharpen_note.text() and "from the recordings" in d.stack_note.text()
        d.stack_b.click()
        assert d.choice == "stack" and d.result()
    finally:
        d.deleteLater()
    d = AgainDialog(w, w.asked[0])
    d.cancel_b.click()
    assert d.choice == "" and not d.result()
    d.deleteLater()


def test_one_line_of_the_table_can_be_made_again_alone(app, night, master, tmp_path):
    from planetary_stacker.gui.again_dialog import about
    from planetary_stacker.gui.trial import small_night
    small_night(night, recordings=2, frames=40, size=(100, 112), key="saturn")
    w = make(app, measure_at_once=False, make_animation=False, make_derotated=False)
    w.asked = []
    w.ask_again = lambda plans: w.asked.append(plans) or ""
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        run(app, w)
        before = files(night)
        plan = planned(app, w)
        w.batch_view._switch(next(r.id for r in plan.rows if r.name == "Jupiter"), False)
        w.ask_again = lambda plans: w.asked.append(plans) or "sharpen"
        run(app, w)
        said = about(w.asked[0]["sharpen"])
        assert "Everything that is ticked is made: 2 pieces of work (Saturn). 1 line of the table is not ticked" in said
        after = files(night)
        assert set(after) == set(before) and {f for f in after if after[f] != before[f]} == {
            f for f in after if "Saturn" in f and not f.endswith("-stack.tif")}
    finally:
        tools.gone(app, w)


def test_sharpening_again_puts_the_new_pictures_in_the_place_of_the_old(app, window, night):
    w, before = window, files(night)
    w.ask_again = lambda plans: "sharpen"
    run(app, w)
    after = files(night)
    assert set(after) == set(before), "no _2 beside them"
    assert {f for f in after if after[f] != before[f]} == {f for f in after if not f.endswith("-stack.tif")}
    assert "sharpened again" in w.log.toPlainText() and "made again)" in w.log.toPlainText()
    assert w.batch_view.summary()[0].startswith("Done") and not w.unsaved()


def test_without_stacks_only_stacking_again_is_offered(app, night):
    from planetary_stacker.gui.again_dialog import AgainDialog
    w = make(app, measure_at_once=False, make_animation=False, make_derotated=False, keep="pictures")
    w.asked = []
    w.ask_again = lambda plans: w.asked.append(plans) or ""
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        run(app, w)
        w.night_run_b.click()
        assert pump(app, 1, lambda: len(w.asked) == 1 and w.work.idle())
        d = AgainDialog(w, w.asked[0])
        assert not d.sharpen_b.isEnabled() and d.stack_b.isEnabled()
        assert d.sharpen_note.text().startswith("Not possible: no stack was kept.") and "“Keep”" in d.sharpen_note.text()
        d.deleteLater()
    finally:
        tools.gone(app, w)


def test_a_new_recipe_is_told_before_and_reaches_every_finished_picture(app, window, night):
    """What was silently left as it was before: the single pictures, when only the sharpening of the recipe changed."""
    w, s, before = window, window.session, files(night)
    w.show_tab(w.sharpen)
    p = s.current
    assert pump(app, 1, lambda: p.stack is not None and w.work.idle())
    s.change("Sharpness", finish={"strength": 0.5, "auto": False})
    assert ready(app, w)
    plan = planned(app, w)
    assert all(x.ended for x in plan.pieces), "by hand, for one picture: the batch does not follow it, and the tab says so"
    assert "“Save as recipe…”" in " ".join(lab.text() for lab in w.batch.findChildren(type(w.batch.happens)))
    w.remember_recipe("mine")
    plan = planned(app, w)
    assert {x.how for x in plan.pieces} == {"sharpen"} and not w.asked
    assert "made again, as the sharpening or colours of the recipe changed" in w.batch_view.summary()[0]
    assert "made again, as the sharpening or colours of the recipe changed" in w.batch.happens.text()
    assert "sharpened again from the stack" in w.batch_view.about.text()
    progress = w.batch_view.table.cellWidget(0, 8)
    assert progress.text == "Sharpen again" and "the sharpening or colours of the recipe changed" in progress.toolTip()
    s.undo() if hasattr(s, "undo") else w.undo()  # (nothing by hand is in the way of what the batch has made)
    run(app, w)
    after = files(night)
    assert not w.asked and set(after) == set(before)
    assert {f for f in after if after[f] != before[f]} == {f for f in after if not f.endswith("-stack.tif")}
    assert pump(app, 1, lambda: p.picture is not None and w.work.idle())
    assert p.picture.settings.strength == 0.5 and not p.unsaved, "the picture that is open is the new one"
    from planetary_stacker.pipeline import read_project_head
    assert all(read_project_head(f)["recipe"]["finish"]["strength"] == 0.5 for f in (night / "stacked").glob("*.stacker"))


def test_other_stacking_in_the_recipe_stacks_again(app, window, night):
    w, s, before = window, window.session, files(night)
    w.show_tab(w.stacking)
    assert pump(app, 1, lambda: s.current.stack is not None and w.work.idle())
    s.change("Enlarge", stack={"enlarge": 1.5})
    assert ready(app, w)
    assert all(x.ended for x in planned(app, w).pieces)  # (for the picture that is open only)
    w.remember_recipe("mine")
    plan = planned(app, w)
    assert {x.how for x in plan.pieces} == {"stack", "make"}
    assert "the stacking settings of the recipe changed" in w.batch.happens.text()
    assert w.batch_view.table.cellWidget(0, 8).text == "Stack again"

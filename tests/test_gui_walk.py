"""What a tired user does, and what the walk through the window found wrong: a second click, a save that fails, a picture
opened from its file, keys without a picture, the wrong night shown first."""
import os
import shutil
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402

pump, make, ready, stacked = tools.pump, tools.make, tools.ready, tools.stacked
app, master, night = tools.app, tools.master, tools.night  # (fixtures)


@pytest.fixture
def window(app, night):
    w = make(app, measure_at_once=False)
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    yield w
    tools.gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


def log(w) -> str:
    return w.log.toPlainText()


def test_this_one_and_whole_night_stay_while_a_recording_is_measured_by_itself(app, window):
    w = window
    w.session.measure(w.session.current, quiet=True)
    w._buttons()
    assert w.work.now() is not None and not w._stop_action.isVisible() and all(a.isVisible() for a in w._run_actions)
    assert ready(app, w)
    w.run_this()  # real work: Stop takes their place
    assert pump(app, 1, lambda: w._stop_action.isVisible() or w.session.current.after is not None)
    assert ready(app, w)


def test_a_save_that_fails_keeps_the_picture(app, window, tmp_path):
    w = window
    (tmp_path / "a file").write_text("x")
    w.settings.results, w.settings.results_folder = "folder", str(tmp_path / "a file" / "below")
    w.run_this()
    assert pump(app, 1, lambda: "not saved" in log(w)), log(w)
    assert ready(app, w)
    p = w.session.current
    assert p.stack is not None and p.after is not None and p.unsaved, log(w)
    assert "is stacked, but not saved" in log(w) and "Traceback" not in log(w) and "error inside" not in log(w)
    # with a folder that can be written the same picture is saved, without stacking it again
    w.settings.results_folder = str(tmp_path / "results")
    w.save_tab.save()
    assert pump(app, 1, lambda: not p.unsaved) and ready(app, w)
    assert list((tmp_path / "results").glob("*.png")) and "this did not work" not in w.line.line.text


def test_save_pressed_twice_writes_once(app, window, night):
    w = window
    p = stacked(app, w)
    files = sorted(f.name for f in (night / "stacked").iterdir())
    assert files and not p.unsaved
    w.show_tab(w.save_tab)
    for _ in range(2):  # (Ctrl + S, and the button)
        w.save_tab.save()
        assert ready(app, w)
    assert sorted(f.name for f in (night / "stacked").iterdir()) == files, "nothing has changed: nothing new is written"
    assert "saved already" in log(w) and "Saved" in w.save_tab.state.text()
    w.sharpen.step(0.3)  # a changed picture is another picture
    assert ready(app, w) and p.unsaved
    w.save_tab.save()
    assert pump(app, 1, lambda: not p.unsaved) and ready(app, w)
    assert len(list((night / "stacked").glob("*.png"))) == 2


def test_what_this_one_made_is_not_made_again_by_the_whole_night(app, window):
    w = window
    p = stacked(app, w)
    assert p.project is not None and p.project in p.info.finished
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: w.session.plan is not None and w.work.idle())
    assert [x.state for x in w.session.plan.rows[0].pieces][0] == "before"


def test_the_recording_in_the_picture_is_shown_when_the_whole_night_has_made_it(app, window):
    w = window
    w.settings.make_animation = w.settings.make_derotated = False
    p = w.session.current
    assert p.stack is None
    w.run_night()
    assert pump(app, 1, lambda: not w.session.running and w.work.idle(), patience=100), log(w)
    assert pump(app, 1, lambda: p.after is not None), "its block is green, so its picture must be there"
    assert "Opening" not in w.line.line.text


def test_a_folder_opens_on_the_night_that_has_a_time(app, night):
    old = time.time() - 3600
    for name in ("broken-a.ser", "broken-b.ser"):
        (night / name).write_bytes(b"this is not a recording" + bytes(400))
        os.utime(night / name, (old, old))
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        nights = w.session.night.nights
        assert nights[w.session.span].start is not None, [n.label for n in nights]
        assert "2026-12-26" in w.night_box.currentText() and len(w.session.order) == 4
    finally:
        tools.gone(app, w)


def test_a_folder_without_recordings_is_said_in_the_line(app, tmp_path):
    w = make(app)
    try:
        (tmp_path / "empty").mkdir()
        w.open_paths([str(tmp_path / "empty")])
        assert pump(app, 1, lambda: "There are no recordings" in log(w))
        assert "Opening empty: this did not work" in w.line.line.text
    finally:
        tools.gone(app, w)


def test_a_second_click_does_not_make_it_twice(app, window):
    w, s = window, window.session
    some = [s.pieces[k] for k in s.order[:3]]
    for _ in range(2):
        s.derotate(some, None)
        s.animate(some)
    keys = [t.key for t in w.work.long_tasks()]
    assert keys.count("derotate") == 1 and keys.count("animate") == 1, keys
    w.work.stop()
    assert ready(app, w)


def test_try_it_is_not_stopped_by_a_double_click(app, monkeypatch):
    from planetary_stacker import tryit

    def slow(job=None):
        for k in range(2000):
            job.step(k / 2000, "Jupiter")
            time.sleep(0.005)

    monkeypatch.setattr(tryit, "make_night", slow)
    w = make(app)
    try:
        w.start.try_b.click()
        w.start.try_b.click()  # (the button has become "Stop" under the pointer)
        assert pump(app, 0.3) and w.start._making is not None and "Stopped" not in log(w)
        w.start._began -= 5  # later, it is a real "Stop"
        w.start.try_b.click()
        assert pump(app, 1, lambda: w.start._making is None) and ready(app, w)
    finally:
        tools.gone(app, w)


def test_keys_without_a_picture_say_so(app):
    w = make(app)
    try:
        before = w.view.compare, w.view.channel
        for press in (w.shortcuts.compare, w.shortcuts.next_colour, w.shortcuts.colour_before):
            w.statusBar().clearMessage()
            press()
            assert w.statusBar().currentMessage() == "There is no picture yet"
        assert (w.view.compare, w.view.channel) == before
    finally:
        tools.gone(app, w)


def test_sharper_while_it_is_stacked_says_wait(app, window):
    w = window
    w.run_this()
    w.shortcuts.sharper()
    assert w.view.said == "Sharpness: wait until the recording is stacked"
    assert ready(app, w)


def test_a_greyed_button_gives_the_keyboard_to_the_picture_not_to_a_tab(app, window):
    w = window
    w.show_tab(w.derotate)
    b = w.derotate.go
    b.setEnabled(True)
    b.setFocus()
    assert w.focusWidget() is b
    b.setEnabled(False)  # (as when its work begins)
    assert w.focusWidget() is w.view, type(w.focusWidget()).__name__


def test_a_picture_opened_from_its_file_keeps_its_name_and_says_what_it_is(app, window, night, tmp_path):
    w = window
    stacked(app, w)
    made = next((night / "stacked").glob("*.stacker"))
    mine = shutil.copy(made, tmp_path / "my jupiter.stacker")
    v = make(app)
    try:
        v.open_paths([str(mine)])
        assert pump(app, 1, lambda: v.session.current is not None and v.session.current.after is not None) and ready(app, v)
        v.show_tab(v.save_tab)
        assert v.save_tab.name.text() == "my jupiter"
        v.show_tab(v.quality)
        assert "by hand" not in v.quality.why.text().lower() and "stacked already" in v.quality.why.text()
        assert v.quality.how.value() == "auto" and "several" not in v.quality.sorted.empty_text
        v.run_this()  # (key R: there is no recording to stack)
        assert "made already" in v.view.said
    finally:
        tools.gone(app, v)


def test_one_row_off_changes_the_line_and_one_piece_is_one_piece(app, window):
    w = window
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: w.session.plan is not None and w.work.idle())
    row = w.session.plan.rows[0]
    told = []
    w.session.plan_changed.connect(lambda: told.append(1))
    w.batch_view._switch(row.id, False)
    assert told, "the line under the timeline must hear of it"
    w.batch_view._switch(row.id, True)
    for p in w.session.plan.pieces[1:]:
        p.state = "done"
    text = w.batch_view.summary()[0]
    assert text.startswith("1 piece of work") or text.startswith("Done"), text


def test_what_to_make_cannot_be_changed_while_the_night_runs(app, window):
    w = window
    w.show_tab(w.batch)
    assert all(b.isEnabled() for b in w.batch.makes)
    w.session.running = True
    w.batch.refresh()
    assert not any(b.isEnabled() for b in w.batch.makes) and not w.batch.look.isEnabled()
    w.session.running = False
    w.batch.refresh()
    assert all(b.isEnabled() for b in w.batch.makes)


def test_derotate_says_why_not_before_anything_is_stacked(app, window):
    w, s = window, window.session
    w.show_tab(w.derotate)
    s.choose(s.order[:2])
    assert pump(app, 0.2) and w.derotate.go.isEnabled()
    s.pieces[s.order[1]].object = "saturn"
    w.derotate.refresh()
    assert not w.derotate.go.isEnabled() and "different objects (Jupiter, Saturn)" in w.derotate.go_note.fullText()
    s.pieces[s.order[1]].object = "jupiter"
    s.pieces[s.order[1]].typed["mid"] = s.pieces[s.order[0]].time + 20 * 3600
    s.pieces[s.order[1]].info.mid = s.pieces[s.order[1]].typed["mid"]
    w.derotate.refresh()
    assert not w.derotate.go.isEnabled() and "one night" in w.derotate.go_note.fullText()


def test_what_geometry_refuses_is_an_ordinary_message():
    from planetary_stacker.geometry.derotate import belong_together
    from planetary_stacker.gui.work import plain
    from planetary_stacker.model import Meta, Stack

    def stack(name, t):
        z = np.zeros((8, 8), np.float32)
        meta = Meta()
        meta.put("object", name, "file")
        return Stack(z, z, z, z, time=t, meta=meta)

    for pair in ([stack("jupiter", 0.0), stack("saturn", 60.0)], [stack("jupiter", 0.0), stack("jupiter", 30 * 3600.0)]):
        with pytest.raises(ValueError) as e:
            belong_together(pair, "jupiter")
        text = plain(e.value, "Derotating 2 recordings")
        assert "error inside the program" not in text and "Choose stacks" in text


def test_only_what_the_help_names_can_be_turned():
    from planetary_stacker.gui import backend
    from planetary_stacker import help as documents
    text = " ".join(documents.text("how-it-works.md").split())
    assert "Only Jupiter, Saturn, Mars, Uranus and Neptune can be turned" in text
    assert set(backend.TURNING) == {"jupiter", "saturn", "mars", "uranus", "neptune"}
    assert not backend.turns("venus") and not backend.turns("mercury") and not backend.turns("moon") and backend.turns("mars")


def test_the_scale_of_an_enlarged_stack_is_its_own(tmp_path):
    from planetary_stacker.gui import backend
    from planetary_stacker.io.save import fits_cards
    from planetary_stacker.model import Meta, Stack, StackSettings
    z = np.zeros((8, 8), np.float32)
    meta = Meta()
    meta.put("scale", 0.30, "imager")
    meta.put("pixel_um", 2.9, "imager")
    st = Stack(z, z, z, z, scale=0.15, meta=meta, settings=StackSettings(enlarge=2.0))
    backend.know(st, {"scale": (0.40, "typed in")})  # (typed: the scale of the recording)
    assert st.scale == pytest.approx(0.20) and st.meta.get_value("scale") == pytest.approx(0.40)
    assert backend.own_scale(st) == pytest.approx(0.20)
    cards = {k: v for k, v, _ in fits_cards(backend.own_meta(st))}
    assert cards["SCALE"] == pytest.approx(0.20) and cards["XPIXSZ"] == pytest.approx(1.45)
    assert st.meta.get_value("pixel_um") == 2.9, "the stack's own meta is not changed by saving"


def test_the_animate_tab_says_when_the_film_is_older_than_its_settings(app, window):
    from types import SimpleNamespace

    from planetary_stacker.gui import backend
    w = window
    film = SimpleNamespace(of=SimpleNamespace(settings=backend.film_settings(w.settings)))
    assert not w.animate._other_pictures(film)
    w.settings.anim_fps, w.settings.anim_end, w.settings.anim_format = 6, "again", "gif"
    assert not w.animate._other_pictures(film), "speed, end and file count at once"
    w.settings.anim_size = 480
    assert w.animate._other_pictures(film)


def test_what_the_animate_tab_says_reaches_the_whole_night(app, window):
    from planetary_stacker.gui import backend
    w = window
    w.settings.anim_fps, w.settings.anim_between, w.settings.anim_size, w.settings.anim_text = 7, 5, 480, ["time", "cm"]
    options = backend.night_options(w.settings, {}, [])
    found = {k: v for k, v in vars(options).items() if k.startswith("anim")}
    flat = repr(found)
    assert found and "7" in flat and "5" in flat and "480" in flat and "cm" in flat, flat


@pytest.mark.slow
def test_a_derotated_picture_can_be_shown_again(app, window):
    w, s = window, window.session
    w.settings.save_at_once = False
    w.show_tab(w.derotate)
    s.choose(s.order[:3])
    w.derotate.go.click()
    w.derotate.go.click()  # (a double click)
    assert pump(app, 1, lambda: s.current is not None and s.current.kind == "derotated" and w.work.idle(), patience=100), log(w)
    made = s.current_key
    assert len(s.extras) == 1 and not w.derotate.back.isVisible()
    s.show(s.order[0])
    assert ready(app, w) and w.derotate.back.isVisible()
    w.derotate.back.click()
    assert s.current_key == made and not w.derotate.back.isVisible()


def test_the_boxes_of_the_mosaic_tab_show_what_they_say(app, window):
    from planetary_stacker.gui.picture import Tile
    w, s = window, window.session
    p = stacked(app, w)
    p.kind, p.tiles = "mosaic", [Tile(np.array([[2, 2], [40, 2], [40, 40], [2, 40]], float), "1")]
    w.show_tab(w.mosaic)
    assert w.view.marks.tiles
    w.mosaic.show_them.click()
    assert not w.view.marks.tiles and w.view.show_marks, "only the tiles go: names and grid have their own boxes"
    w.shortcuts.marks()  # key O: everything that is drawn, off
    assert not w.view.show_marks
    w.mosaic.show_them.click()
    assert w.view.marks.tiles and w.view.show_marks, "a ticked box shows its tiles"
    p.kind = "recording"

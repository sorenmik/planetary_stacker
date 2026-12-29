"""What a tired user does, and what the walk through the window found wrong: a second click, a save that fails, a picture
opened from its file, keys without a picture, the wrong night shown first."""
import os
import shutil
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402

from planetary_stacker.model import Value  # noqa: E402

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


def test_stop_takes_their_place_at_once_also_while_a_recording_is_measured(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    w, go, measured = window, threading.Event(), []

    def slow(_rec, _settings, job):
        while not go.wait(0.01):
            job.step(0.5)  # (this is where it can be stopped)
        measured.append(1)
        raise ValueError("enough")

    def shown() -> tuple[bool, bool]:
        return w._stop_action.isVisible(), any(a.isVisible() for a in w._run_actions)

    monkeypatch.setattr(backend, "analyse", slow)
    p = w.session.current
    w.session.measure(p, quiet=True)
    assert pump(app, 1, lambda: w.work.now() is not None and w.work.now().at == 0.5) and shown() == (False, True)
    w.this_b.click()  # it waits behind the measuring, and uses it
    assert shown() == (True, False) and w.work.busy(f"measure {p.key}") and w.work.waiting() == 1
    w.stop()
    assert ready(app, w) and shown() == (False, True) and not measured
    w.session.measure(p, quiet=True)
    assert pump(app, 1, lambda: w.work.now() is not None and w.work.now().at == 0.5)
    w.night_run_b.click()  # the batch measures for itself: the measuring is given up, and it begins
    assert shown() == (True, False)
    assert pump(app, 1, lambda: w.work.now() is not None and w.work.now().key == "night" and w.work.now().state == "running")
    assert not measured and "this did not work" not in w.line.line.text
    w.stop()
    assert ready(app, w) and shown() == (False, True) and not w.session.running


def test_the_result_is_shown_when_a_recording_was_stacked(app, window):
    w = window
    p = w.session.current
    w.session.measure(p, quiet=True)
    assert ready(app, w)
    for tab in (w.quality, w.align):  # (these show the reference: the result would not be seen)
        w.show_tab(tab)
        w.run_this()
        assert pump(app, 1, lambda: w.tab is w.sharpen) and ready(app, w), log(w)
        assert p.after is not None and w.view._after is not None
    w.show_tab(w.stacking)  # (this one shows the result itself)
    w.run_this()
    assert ready(app, w) and w.tab is w.stacking
    w.show_tab(w.quality)  # nothing was stacked: the tab stays
    w.session.stack_changed.emit()
    assert w.tab is w.quality


def test_every_button_of_the_toolbar_stays_in_a_narrow_window(app, window):
    w = window
    # (the letters are wider on some computers: as narrow as the buttons themselves allow)
    buttons = (w.again_b, w.open_b, w.live_b, w.gear_b, w.this_b, w.night_run_b, w.undo_b, w.redo_b, w.help_b)
    least = max(900, sum(b.sizeHint().width() for b in buttons) + 70 + 80 + 80 + 10 + 18 * 8)
    for wide in (least, least + 100, least + 600, least):
        w.resize(wide, 720)
        pump(app, 0.1)
        assert w.width() == wide
        for b in (w.object_box, w.night_box, w.recipe_box, w.gear_b, w.this_b, w.night_run_b, w.undo_b, w.help_b):
            assert b.isVisible() and b.geometry().right() <= wide, (wide, b.accessibleName() or b.text())
        assert any(a.isVisible() for a in w._names) == (wide == least + 600)
        assert w.night_box.width() >= (170 if wide == least + 600 else 80)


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
    assert list((tmp_path / "results").rglob("*.png")) and "this did not work" not in w.line.line.text


def test_saving_automatically_writes_what_is_ticked(app, window, night):
    w, tab = window, window.save_tab
    w.show_tab(tab)
    tab.formats["tif16"].click()
    tab.formats["png16"].click()
    tab.keep_stack.click()
    p = stacked(app, w)
    assert sorted(f.name for f in (night / "stacked").iterdir()) == [f"{p.title}.stacker", f"{p.title}.tif"]
    tab.save()
    assert ready(app, w) and "saved already" in log(w), "the button writes the same"


def test_the_save_tab_follows_what_is_said_elsewhere(app, window):
    w, tab = window, window.save_tab
    w.show_tab(tab)
    assert tab.at_once.isChecked() and tab.keep_stack.isChecked()
    w.settings.save_at_once = False  # (the window with the settings)
    w.show_tab(w.batch)
    w.batch._set("keep", "pictures")
    w.show_tab(tab)
    assert not tab.at_once.isChecked() and not tab.keep_stack.isChecked()
    tab.keep_stack.click()
    w.show_tab(w.batch)
    w.show_tab(tab)
    assert tab.keep_stack.isChecked() and w.settings.keep == "pictures", "said here for the recordings stacked by hand"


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
    assert "saved already" in log(w) and "Saved" in w.save_tab.state.text() and files[0] in w.save_tab.state.text()
    w.sharpen.step(0.3)  # a changed picture is another picture
    assert ready(app, w) and p.unsaved and w.save_tab.state.text() == "Not saved yet with these settings."
    w.save_tab.save()
    assert pump(app, 1, lambda: not p.unsaved) and ready(app, w)
    assert len(list((night / "stacked").glob("*.png"))) == 2
    w.save_tab.name.setText("Jupiter 22:15, a/b?")
    w.save_tab.save()
    assert ready(app, w) and (night / "stacked" / "Jupiter 22-15, a-b-.png").is_file()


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
    w.session.change("Sharpness", finish={"strength": 0.7})  # (the night has its own look, and is newer)
    w.run_night()
    assert pump(app, 1, lambda: not w.session.running and w.work.idle(), patience=100), log(w)
    assert pump(app, 1, lambda: p.after is not None), "its block is green, so its picture must be there"
    assert "Opening" not in w.line.line.text
    assert p.finish_settings == p.saved_finish and p.finish_settings.strength != 0.7 and not w.unsaved()


def test_a_failed_opening_is_forgotten_with_the_next_folder(app, window, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from planetary_stacker.gui import backend
    w = window
    (tmp_path / "empty").mkdir()
    w.open_paths([str(tmp_path / "empty")])
    assert pump(app, 1, lambda: "this did not work" in w.line.line.text) and ready(app, w)
    monkeypatch.setattr(backend, "scan", lambda *a: SimpleNamespace(recordings=[], now=[tmp_path / "new.ser"]))
    w.open_paths([str(tmp_path)])  # (only a recording that is being made)
    assert pump(app, 1, lambda: "new.ser is being recorded now" in log(w)) and ready(app, w)
    assert "this did not work" not in w.line.line.text


def test_the_animate_tab_is_grey_when_there_is_nothing_to_animate(app, window, master, tmp_path):
    from planetary_stacker.gui.widgets import Card
    w, tab = window, window.animate

    def usable() -> list[bool]:
        w.show_tab(tab)
        return [c.isEnabled() for c in tab.findChildren(Card)]

    assert all(usable())
    (tmp_path / "Jupiter").mkdir()
    shutil.copy(next(master.glob("*.ser")), tmp_path / "Jupiter" / "one.ser")
    w.open_paths([str(tmp_path / "Jupiter")])
    assert ready(app, w) and len(w.session.order) == 1
    assert sum(usable()) == 1 and tab.needed.isEnabled() and "at least two recordings" in tab.what.text()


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
        v.session.change("Gamma", finish={"gamma": 0.8})
        assert ready(app, v) and v.unsaved() == [v.session.current]
        v.open_paths([str(mine)])  # (dropped on the window a second time)
        assert ready(app, v) and v.unsaved() == [v.session.current] and v.session.current.finish_settings.gamma == 0.8
        other = tmp_path / "of another program.png"
        cv2.imwrite(str(other), np.full((60, 60), 90, np.uint8))
        for _ in range(2):
            v.open_paths([str(other)])
            assert ready(app, v) and v.session.current.after is not None
        v.session.show(str(mine))
        v.undo()
        assert ready(app, v) and not v.unsaved()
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


def test_a_typed_time_is_of_one_night(app, window, night, tmp_path):
    w, s, tab, other = window, window.session, window.derotate, tmp_path / "another night"
    shutil.copytree(night, other)

    def typed(text: str) -> None:
        tab.when.setText(text)
        tab.when.setModified(True)
        tab.when.editingFinished.emit()

    w.show_tab(tab)
    s.choose(s.order[:3])
    typed("21:45")
    assert tab.time is not None and tab.when.text() == "21:45:00"
    s.choose(s.order[:2])
    assert tab.time is not None, "other recordings of the same night"
    w.open_paths([str(other)])
    assert ready(app, w) and s.opened == [str(other)]
    s.choose(s.order[:3])
    assert tab.time is None and tab.when_note.text() == "the middle"


def test_after_stop_no_recording_is_being_worked_on(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    w, s = window, window.session

    def slow(_path, _settings, job, *_a):
        while True:
            job.step(0.5)
            time.sleep(0.01)

    monkeypatch.setattr(backend, "stack", slow)
    s.derotate([s.pieces[k] for k in s.order[:2]], None)
    assert pump(app, 1, lambda: s.working)
    w.work.stop()
    assert ready(app, w) and not s.working and s.state_of(s.order[0]) == "waiting"


def test_animate_says_why_not_before_anything_is_stacked(app, window):
    w, s = window, window.session
    w.show_tab(w.animate)
    s.choose(s.order[:2])
    assert pump(app, 0.2) and w.animate.make_b.isEnabled()
    p = s.pieces[s.order[1]]
    p.object = "saturn"
    w.animate.refresh()
    assert not w.animate.make_b.isEnabled() and "different objects (Jupiter, Saturn)" in w.animate.make_note.fullText()
    p.object, p.info.sensor = "jupiter", "mono"
    w.animate.refresh()
    assert not w.animate.make_b.isEnabled() and "in colour and some are not" in w.animate.make_note.fullText()


def test_filters_that_only_the_names_tell_do_not_flash_in_an_animation(app, tmp_path):
    from planetary_imager.imaging.ser import SerWriter
    from planetary_stacker.finish.trial import planet
    from planetary_stacker.gui.trial import T0
    truth, rng = planet("jupiter", 40, (100, 112), datetime.fromtimestamp(T0, timezone.utc))[0], np.random.default_rng(3)
    (tmp_path / "night").mkdir()
    for k, name in enumerate(("Jup_1_R", "Jup_2_G", "Jup_3_R")):
        with SerWriter(tmp_path / "night" / f"{name}.ser", 112, 100, "MONO", 8) as ser:
            for i in range(30):
                img = truth[..., "RGB".index(name[-1])] + 0.03 + rng.normal(0, 0.01, truth.shape[:2])
                ser.write(np.clip(img * 255, 0, 255).astype(np.uint8), T0 + 120 * k + 0.5 * i)
    w = make(app, measure_at_once=False, anim_between=0)
    try:
        w.open_paths([str(tmp_path / "night")])
        s = w.session
        assert pump(app, 1, lambda: s.current is not None and w.work.idle())
        some = [s.pieces[k] for k in s.order]
        for p in some:
            p.typed |= {"north_deg": 0.0, "mirrored": False}  # (else it is looked for, which takes long)
        s.animate(some)
        assert pump(app, 1, lambda: s.film is not None, 120), log(w)
        assert [r["name"] for r in s.film.of.info["recordings"]] == ["Jup_1_R", "Jup_3_R"] and "only the 2 with R" in log(w)
        assert all(p.stack.meta.get_value("filter") is None for p in s.pieces.values())  # (their own stacks stay as they are)
    finally:
        tools.gone(app, w)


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
    s.choose([])  # what is typed now is of the recordings that it was made from, and stays in its field
    w.derotate._north(33.0)
    w.derotate._mirrored(True)
    assert ready(app, w) and s.pieces[s.order[0]].typed == {"north_deg": 33.0, "mirrored": True}
    assert w.derotate.north.value() == 33.0 and w.derotate.mirror.currentData() is True


def test_the_derotate_tab_says_where_north_is_known_from(app, window):
    w = window
    w.show_tab(w.derotate)
    m = w.session.current.meta
    for source, how, shown, says in (("assumed", "assumed", "–", "from its turning"),
                                     ("imager", "calibration", "12.0°", "from the imager"),
                                     ("typed in", "assumed", "12.0°", "typed in")):
        m["north_from"], m["north_deg"] = Value(how, "imager"), Value(12.0, source)
        w.derotate.refresh()
        assert (w.derotate.north.box.text(), w.derotate.north.note.text()) == (shown, says) and w.derotate.north.value() is None


def test_what_was_made_from_several_leaves_the_memory_when_it_is_saved(app, window, night, tmp_path, monkeypatch):
    from planetary_stacker.gui import session
    monkeypatch.setattr(session, "KEPT_BYTES", 0)
    w, s = window, window.session
    w.settings.save_at_once = False
    s.derotate([s.pieces[k] for k in s.order[:2]], None)
    assert ready(app, w)
    p, one = s.current, s.order[0]
    image, notes, title = p.stack.image.copy(), list(p.notes), w.view.title
    s.show(one)
    assert ready(app, w) and p.unsaved and p.stack is not None, "it is in no file"
    s.save(p)
    assert ready(app, w) and p.project is not None
    s.show(s.order[1])
    assert ready(app, w) and p.stack is None and p.after is None and p.look is None
    # it is read again to be saved elsewhere, and to be shown
    s.save(p, tmp_path / "elsewhere", keep=("picture",))
    assert ready(app, w) and list((tmp_path / "elsewhere").glob("*derotated*.png")) and p.stack is None
    s.show(p.key)
    assert ready(app, w) and np.allclose(p.stack.image, image, atol=1e-4 * image.max()) and p.after is not None
    assert w.view.title == title and p.notes == notes and not p.unsaved and not p.old()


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


def test_changes_that_are_not_saved_are_asked_about_before_closing(app, window):
    w = window
    asked = []
    w.ask_unsaved = lambda n: asked.append(n) or "cancel"
    p = stacked(app, w)
    assert pump(app, 1, lambda: not p.unsaved) and not w.unsaved(), log(w)  # (saved by itself after stacking)
    w.session.change("Gamma", finish={"gamma": 0.8})
    assert ready(app, w) and w.unsaved() == [p]
    w.close()
    assert asked == [1] and w.isVisible(), "Cancel keeps the window"
    w.open_paths([str(p.path.parent.parent)])  # another folder: the same question, and Cancel keeps the night
    assert asked == [1, 1] and w.session.current is p
    w.ask_unsaved = lambda n: asked.append(n) or "save"
    files = len(list(p.project.parent.glob("*.stacker")))
    w.close()
    assert pump(app, 1, lambda: not w.isVisible(), patience=30), log(w)
    assert asked == [1, 1, 1] and len(list(p.project.parent.glob("*.stacker"))) == files + 1, "Save writes it, then closes"


def test_nothing_is_asked_when_nothing_changed(app, window):
    w = window
    asked = []
    w.ask_unsaved = lambda n: asked.append(n) or "cancel"
    stacked(app, w)
    assert pump(app, 1, lambda: not w.unsaved())
    w.close()
    assert not asked and not w.isVisible()


@pytest.mark.slow
def test_what_was_made_of_several_recordings_has_its_place_on_the_timeline(app, window, night):
    w, s = window, window.session
    w.show_tab(w.derotate)
    s.choose(s.order[:3])
    w.derotate.go.click()
    assert pump(app, 1, lambda: s.current is not None and s.current.kind == "derotated" and w.work.idle(), patience=100), log(w)
    assert [m.kind for m in w.timeline.made] == ["derotated"] and w.timeline.current_made == s.current_key
    made = w.timeline.made[0]
    tip = w.timeline.tip_for_made(made)
    assert "From 3 recordings" in tip and "Click to see it" in tip, tip
    assert w.timeline.made_rects() and w.timeline.sizeHint().height() > 0
    w.save_tab.save()
    assert pump(app, 1, lambda: not s.current.unsaved and w.work.idle(), patience=30), log(w)
    s.show(s.order[0])
    assert ready(app, w) and w.timeline.current_made == ""
    w.show_made(made.key)
    assert ready(app, w) and s.current.kind == "derotated"
    # another day: the folder is opened again, and the bar is there, from its file
    w2 = make(app, measure_at_once=False)
    try:
        w2.open_paths([str(night)])
        assert pump(app, 1, lambda: w2.session.current is not None and w2.work.idle() and w2.timeline.made, patience=30), log(w2)
        again = w2.timeline.made[0]
        assert again.kind == "derotated" and abs(again.first - made.first) < 5 and abs(again.last - made.last) < 5
        w2.show_made(again.key)
        assert pump(app, 1, lambda: w2.session.current.kind == "derotated" and w2.work.idle(), patience=30), log(w2)
        assert len(w2.session.current.sources) == 3 and "3 recordings" in w2.line.line.text, w2.line.line.text
        assert len(w2.timeline.made) == 1, "the opened picture and its file are one bar"
    finally:
        tools.gone(app, w2)


def test_the_frames_of_a_stack_are_said_as_the_quality_tab_counts_them():
    from types import SimpleNamespace

    from planetary_stacker.gui import backend
    st = SimpleNamespace(frames_used=76, frames_total=120)
    said = backend.frames_text(st, SimpleNamespace(percent=25.0))
    assert said == "the best 25 % of each part of the picture: 76 of 120 frames in all"
    assert backend.frames_text(SimpleNamespace(frames_used=30, frames_total=120), SimpleNamespace(percent=25.0)) == "30 of 120 frames"
    assert backend.frames_text(st) == "76 of 120 frames"
    assert backend.frames_text(SimpleNamespace(frames_used=60, frames_total=60), SimpleNamespace(percent=50.0)) == "all 60 frames"


def test_the_whole_night_has_no_colour_of_its_own(app, window):
    from planetary_stacker.gui import progress
    assert "night" not in progress.GROUND, "red is for what failed"
    w = window
    w.run_night()
    assert pump(app, 1, lambda: w.line.line.text.startswith("● ")), w.line.line.text
    assert w.line.line.kind == "working"
    w.stop()
    assert ready(app, w)


def test_the_button_on_the_stack_tab_says_what_the_one_at_the_top_says(app, window):
    w, s = window, window.session
    w.show_tab(w.stacking)
    assert w.stacking.go.text() == w.this_b.text() == "▶ Stack recording"
    s.choose(s.order[:3])
    pump(app, 0.2)
    assert w.stacking.go.text() == w.this_b.text() == "▶ Stack 3 recordings"
    assert w.this_b.text() in w.line.line.text, w.line.line.text


def test_values_of_the_nights_look_are_not_called_by_hand(app, window):
    from dataclasses import replace
    w = window
    p = stacked(app, w)
    p.finish_settings = replace(p.finish_settings, psf_fwhm=2.5, gamma=0.9)
    p.given, p.night_look = replace(p.finish_settings), True
    w.show_tab(w.colour)
    w.show_tab(w.sharpen)
    w._settings_changed()
    pump(app, 0.3)
    assert w.sharpen.blur.badge.text() == "BATCH" and "Set by the batch" in w.sharpen.blur.badge.toolTip()
    assert w.recipe_box.currentText() == "Set by the batch"
    w.session.change("Blur", finish={"psf_fwhm": 3.0})
    pump(app, 0.3)
    assert w.sharpen.blur.badge.text() == "BY HAND"


def test_a_folder_that_cannot_be_read_is_not_kept_in_the_list(app, tmp_path):
    w = make(app)
    try:
        (tmp_path / "broken").mkdir()
        (tmp_path / "broken" / "2026-12-26-2101_0-Jupiter.ser").write_bytes(b"not a recording")
        w.open_paths([str(tmp_path / "broken")])
        assert pump(app, 1, lambda: w.work.idle(), patience=20)
        assert not [r for r in w.settings.recent if "broken" in r], w.settings.recent
        for p in (tmp_path / "broken" / "2026-12-26-2101_0-Jupiter.ser", tmp_path / "broken" / "empty.ser"):
            p.touch()
            os.utime(p, (time.time() - 3600,) * 2)  # (nobody is writing them any more)
            w.open_paths([str(tmp_path / "broken")])
            assert pump(app, 1, lambda: w.work.idle(), patience=20)
        log = w.log.toPlainText()
        assert "⚠ 2026-12-26-2101_0-Jupiter.ser cannot be used. It is not a SER file" in log
        assert "⚠ 2 recordings cannot be used: 2026-12-26-2101_0-Jupiter.ser, empty.ser. The Batch tab says why" in log
        assert not [r for r in w.settings.recent if "broken" in r], w.settings.recent
    finally:
        tools.gone(app, w)


def test_the_layers_have_the_same_sizes_before_and_after_stacking(app, window):
    w = window
    w.show_tab(w.sharpen)
    pump(app, 0.3)
    labels = [x.text() for x in w.sharpen.sizes]
    stacked(app, w)
    pump(app, 0.5)
    after = [x.text() for x in w.sharpen.sizes]
    assert labels[0].endswith("″"), "the scale is known before stacking: no pixels"
    assert labels and labels == after, (labels, after)


def test_the_computer_is_not_shut_down_over_changes_that_are_not_saved(app, window, monkeypatch):
    from planetary_stacker.gui import main_window
    w, asked = window, []
    monkeypatch.setattr(main_window.subprocess, "Popen", lambda *a, **k: asked.append(a))
    monkeypatch.setattr(main_window.QMessageBox, "exec", lambda self: asked.append("box") or 0)
    p = stacked(app, w)
    w.session.change("Gamma", finish={"gamma": 0.8})
    assert ready(app, w) and w.unsaved() == [p]
    w.shut_down()
    assert not asked and "stays on" in log(w) and w.isVisible()


def test_watching_the_folder_does_not_end_in_a_shut_down(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    w, ends = window, []
    monkeypatch.setattr(backend, "watch", lambda *a, **k: None)  # (as if Stop had been pressed while it watched)
    w.show_tab(w.batch)
    w.settings.watch = True
    w.batch.refresh()
    assert not w.batch.off.isEnabled() and "Stop" in w.batch.off.toolTip()
    w.session.run_night(ends.append)
    assert pump(app, 1, lambda: bool(ends), patience=120), log(w)
    assert ends == [False] and ready(app, w)
    w.settings.watch = False
    w.batch.refresh()
    assert w.batch.off.isEnabled()


def test_a_film_made_twice_is_one_bar_and_its_recordings_are_found_by_their_times():
    from types import SimpleNamespace

    from planetary_stacker.gui import session
    day = 1798243200.0  # (a midnight, UTC)
    pieces = [SimpleNamespace(key=f"r{k}", time=day + 21 * 3600 + 240 * k) for k in range(4)]
    found = session._at_times(pieces, ["21:00:02", "21:04:00", "21:04:01", "not a time", "23:00:00"])
    assert [p.key for p in found] == ["r0", "r1"]
    assert session._same("film", pieces) == session._same("film", [pieces[0], pieces[3]]), "one in clouds left out"
    assert session._same("derotated", pieces) != session._same("derotated", [pieces[0], pieces[3]])


def test_shutting_down_is_not_remembered(monkeypatch, tmp_path):
    from planetary_stacker.gui import settings
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    s = settings.Settings(shut_down=True, slow_down=False)
    assert s.save() == ""
    again = settings.Settings.load()
    assert not again.shut_down and not again.slow_down


def test_after_the_whole_night_the_picture_is_the_one_from_before(app, window):
    w, s = window, window.session
    was = s.order[1]
    s.show(was)
    assert ready(app, w)
    w.run_night()
    assert w._before_night == (s.object, was)
    s.show(s.order[0])  # (as the timeline does while it follows the work: not the user)
    assert pump(app, 1, lambda: not s.running and w.work.idle(), patience=120), log(w)
    assert s.current_key == was and w._before_night is None
    row = w.batch_view._row()
    assert row is not None and row.object == s.pieces[was].object, "the table shows the object that the Object box shows"
    # but a block the user clicked during the night stays
    w._before_night = (s.object, was)
    w._timeline_picked(s.order[2])
    w._night_ended(True)
    assert s.current_key == s.order[2]


def test_undone_back_to_what_was_saved_is_not_a_change(app, window):
    w, s = window, window.session
    p = stacked(app, w)
    assert pump(app, 1, lambda: not p.unsaved) and p.saved_finish is not None
    s.change("Gamma", finish={"gamma": 0.8})
    assert ready(app, w) and w.unsaved() == [p]
    w.undo()
    assert ready(app, w) and not w.unsaved()
    w.redo()
    assert ready(app, w) and w.unsaved() == [p]
    w.save_tab.save()
    assert pump(app, 1, lambda: not p.unsaved and w.work.idle(), patience=30)
    s.show(s.order[1])
    q = stacked(app, w)
    w.undo()  # (it shows the one it changes)
    assert ready(app, w) and s.current is p and w.unsaved() == [p], "now the file has the other value"
    s.change("Sharpness", finish={"strength": 0.5})
    s.use_for_night()
    for one in (p, q):
        s.save(one)
    assert ready(app, w) and not w.unsaved()
    w.undo()
    assert ready(app, w) and w.unsaved() == [q], "it was changed with the whole night, and saved so"


def test_a_recording_with_a_problem_that_was_stacked_is_green_with_a_sign(app, window):
    w = window
    w.resize(1400, 850)
    b = w.timeline.blocks[0]
    b.state, b.problem = "done", "Thin clouds: the brightness changes by half"
    assert b.shown_state == "done" and "Thin clouds" in w.timeline.tip_for(b)
    img = w.timeline.grab().toImage()
    r = w.timeline.rect_of(b).toRect()
    foot = [img.pixelColor(x, r.bottom() - 1) for x in range(r.left() + 2, r.left() + 10)]
    assert not any(c.red() > 150 and c.green() < 80 for c in foot), "no red line on a green block"


def test_a_picture_of_another_object_takes_the_object_box_with_it(app, window):
    w, s = window, window.session
    p = stacked(app, w)
    extra = s.add_extra("made elsewhere", "Saturn made elsewhere", p.stack, "stack", [p.path], "saturn", None)
    s.object = "jupiter"
    s.show(extra.key)
    assert ready(app, w) and s.object == "", "Saturn is not in this night: All"


def test_the_line_says_waiting_without_a_share(app, window, monkeypatch):
    from types import SimpleNamespace

    from planetary_stacker.gui import backend
    w = window
    text = backend.part("night.watch", "x").WAITING
    task = SimpleNamespace(title="Batch", at=0.0, text=text, key="night", began=1.0, right="", time_left=lambda: None)
    monkeypatch.setattr(w.work, "now", lambda: task)
    w._show_line()
    assert "%" not in w.line.line.text and text in w.line.line.text and "Stop" in w.line.line.text


@pytest.mark.slow
def test_a_recording_that_comes_while_the_folder_is_watched_gets_its_block(app, window, night, tmp_path, monkeypatch):
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.trial import small_night
    from planetary_stacker.night import watch as module
    monkeypatch.setattr(module, "EVERY_S", 0.2)
    monkeypatch.setattr(backend, "watch", lambda *a, **k: module.watch(a[0], a[1], on_text=a[2], job=a[3], on_event=a[4],
                                                                       on_plan=a[5], store=backend.recipes(), every=0.2))
    w, s = window, window.session
    w.settings.watch, w.settings.make_animation = True, False
    w.run_night()
    assert pump(app, 1, lambda: "Watching" in log(w), patience=150), log(w)
    n = len(w.timeline.blocks)
    small_night(tmp_path / "new", recordings=1, frames=40, size=(100, 112), seed=5)
    for f in (tmp_path / "new").iterdir():
        shutil.move(str(f), str(night / ("later-" + f.name)))
    assert pump(app, 1, lambda: len(w.timeline.blocks) == n + 1, patience=60), log(w)
    assert s.running and any("later-" in k for k in s.pieces)
    new = next(k for k in s.pieces if "later-" in k)
    assert pump(app, 1, lambda: s.state_of(new) == "done", patience=90), log(w)
    assert log(w).count("later-") >= 1 and all(log(w).count(line) == 1 for line in log(w).splitlines() if "detail to" in line[10:])
    w.stop()
    assert pump(app, 1, lambda: not s.running and w.work.idle(), patience=60)


def test_by_hand_what_would_change_nothing_is_grey(app, window):
    w = window
    p = stacked(app, w)
    w.show_tab(w.sharpen)
    assert w.sharpen.strength.isEnabled() and w.sharpen.blur.isEnabled()
    before = p.after.copy()
    w.sharpen._how(False)
    assert ready(app, w) and not p.finish_settings.auto
    assert np.abs(p.after.astype(int) - before.astype(int)).max() <= 1, "By hand begins with the picture that Auto made"
    assert not w.sharpen.strength.isEnabled() and not w.sharpen.blur.isEnabled()
    assert "layers" in w.sharpen.strength.toolTip()
    w.shortcuts.sharper()
    assert p.finish_settings.strength == 0
    w.sharpen.start_choosing()  # (six pictures of another sharpness would all be the same one)
    assert pump(app, 1, lambda: len(w.choose_view.versions) == 6), log(w)
    assert w.sharpen.what.value() == "noise" and not w.sharpen.what.button("sharpness").isEnabled()
    w.sharpen.stop_choosing()
    w.sharpen._how(True)
    assert ready(app, w) and w.sharpen.strength.isEnabled() and "layers" not in w.sharpen.strength.toolTip()
    w.sharpen.start_choosing()
    assert w.sharpen.what.button("sharpness").isEnabled()
    w.sharpen.stop_choosing()
    # Auto and Layers only: the stack as it is, until a layer is moved
    w.session.change("Method", finish={"method": "none"})
    assert ready(app, w)
    off = (w.sharpen.strength, w.sharpen.blur, w.sharpen.denoise)
    switches = (w.sharpen.limb, w.sharpen.moons)
    assert not any(c.isEnabled() for c in off + switches) and all("Layers only" in c.toolTip() for c in off + switches)
    assert w.sharpen.about.text().startswith("Not sharpened")
    w.shortcuts.sharper()
    assert p.finish_settings.strength == 0
    w.sharpen.start_choosing()
    assert w.sharpen.what.value() == "contrast" and not w.sharpen.what.button("noise").isEnabled()
    w.sharpen.stop_choosing()
    w.sharpen._layer(0, 0, 2.0)
    assert ready(app, w) and [c.isEnabled() for c in off] == [False, False, True]
    assert all(c.isEnabled() and "Layers only" not in c.toolTip() for c in switches)
    assert "Not sharpened" not in w.sharpen.about.text()




def held_back(monkeypatch, name: str) -> threading.Event:
    """This part of the work waits until the event is set."""
    from planetary_stacker.gui import backend
    go, real = threading.Event(), getattr(backend, name)

    def slow(*a, **kw):
        assert go.wait(30)
        return real(*a, **kw)

    monkeypatch.setattr(backend, name, slow)
    return go


def test_a_control_moved_while_it_is_stacked_counts(app, window, night, monkeypatch):
    from planetary_stacker.gui import backend
    w, s, go = window, window.session, held_back(monkeypatch, "stack")
    p = s.current
    w.run_this()
    assert pump(app, 1, lambda: p.key in s.working)
    s.change("Sharpness", finish={"strength": 1.0})
    go.set()
    assert pump(app, 1, lambda: p.after is not None) and ready(app, w)
    assert p.picture.settings.strength == 1.0 and w.unsaved() == [p], "its file was written with the older settings"
    s.change("Drizzle", stack={"enlarge": 2.0})  # (not stacked again)
    s.save(p)
    assert ready(app, w) and not w.unsaved() and len(list(night.glob("stacked/*.stacker"))) == 2
    _stack, recipe, _head = backend.open_stack(p.project)
    assert recipe.stack.enlarge == 1.0 and recipe.finish.strength == 1.0, "what the stack in the file was made with"


def test_the_look_for_the_whole_night_reaches_recordings_that_are_not_open(app, night, monkeypatch):
    def opened():
        w = make(app, measure_at_once=False)
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        return w, w.session

    w, s = opened()
    s.stack_these([s.pieces[k] for k in s.order[:3]])
    assert ready(app, w)
    tools.gone(app, w)
    w, s = opened()
    try:  # (another day: only the first one is in memory)
        a, b, c = (s.pieces[k] for k in s.order[:3])
        s.change("Sharpness", finish={"strength": 0.8})
        s.use_for_night()
        assert b.stack is None and c.stack is None and w.unsaved() == [a, b, c]
        go = held_back(monkeypatch, "open_stack")
        s.show(b.key)
        s.change("Gamma", finish={"gamma": 0.7})  # (while it is being opened)
        go.set()
        assert ready(app, w) and (b.finish_settings.strength, b.finish_settings.gamma) == (0.8, 0.7) and b.unsaved
        assert b.picture.settings.strength == 0.8 and b.picture.settings.gamma == 0.7
        w.undo()
        w.undo()  # (the whole night: b was closed then, and gets back what its file says)
        assert ready(app, w) and b.finish_settings.strength == b.saved_finish.strength != 0.8
        w.redo()
        for p in (a, b, c):
            s.save(p)
        assert ready(app, w) and not w.unsaved() and c.stack is None
        s.show(c.key)
        assert ready(app, w) and c.picture.settings.strength == 0.8 and not w.unsaved(), "saved without being looked at"
    finally:
        tools.gone(app, w)


def test_only_two_pictures_keep_what_their_sliders_need(app, window):
    w, s = window, window.session

    def ready_to_change() -> list[str]:
        return [k for k in s.order[:3] if s.pieces[k].look._finisher is not None]

    s.stack_these([s.pieces[k] for k in s.order[:3]])
    assert ready(app, w)
    a, b, c = (s.pieces[k] for k in s.order[:3])
    assert ready_to_change() == [a.key, c.key], "the one in the picture, and the last one"
    s.show(b.key)
    s.show(c.key)
    assert ready_to_change() == [c.key] and a.after is not None and a.look.clean, "its picture stays"
    s.show(a.key)
    s.change("Sharpness", finish={"strength": 0.5})
    assert ready(app, w) and a.picture.settings.strength == 0.5 and ready_to_change() == [a.key, c.key]
    assert a.bytes() > sum(x.nbytes for x in (a.stack.image, a.stack.half_a, a.stack.half_b, a.picture.image))


def test_the_picture_is_always_that_of_the_stack_and_the_settings_of_now(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    w, s = window, window.session
    a, b = (s.pieces[k] for k in s.order[:2])
    s.stack_these([a, b])
    assert ready(app, w)
    go, real, begun = threading.Event(), backend.Look.finish, []

    def slow(self, settings, job=None):
        begun.append(self.stack)
        assert self.stack is not begun[0] or go.wait(30)
        return real(self, settings, job)

    monkeypatch.setattr(backend.Look, "finish", slow)
    s.change("Drizzle", stack={"enlarge": 2.0})
    s.change("Sharpness", finish={"strength": 0.4})  # (sharpened while it is stacked anew, and ready after that)
    old = a.stack
    assert pump(app, 1, lambda: begun)
    w.run_this()
    assert pump(app, 1, lambda: a.stack is not old)
    go.set()
    assert ready(app, w) and a.picture.image.shape == a.stack.image.shape == a.after.shape
    begun.clear()
    go.clear()
    s.change("Sharpness", finish={"strength": 0.2})
    assert pump(app, 1, lambda: begun)
    s.change("Sharpness", finish={"strength": 0.9})  # (this one waits ...)
    b.picture = None
    s.show(b.key)  # (... and the other recording takes its turn)
    go.set()
    assert ready(app, w) and a.picture.settings.strength == 0.2 and a.behind
    s.show(a.key)
    assert ready(app, w) and a.picture.settings.strength == 0.9 and not a.behind
    was = b.picture
    s.set_object([b], "saturn")
    assert ready(app, w) and b.picture is was
    s.show(b.key)
    assert ready(app, w) and b.picture is not was and not b.behind, "another object is sharpened in another way"


def test_a_derotation_that_ends_after_another_folder_was_opened(app, window, night, tmp_path, monkeypatch):
    w, s, other = window, window.session, tmp_path / "another night"
    shutil.copytree(night, other)
    some = [s.pieces[k] for k in s.order[:2]]
    s.stack_these(some)
    assert ready(app, w)
    go = held_back(monkeypatch, "derotate")
    s.derotate(some, None)
    w.open_paths([str(other)])
    assert pump(app, 1, lambda: s.opened == [str(other)] and s.current is not None)
    s.show(s.order[1])
    go.set()
    assert ready(app, w) and s.current_key == s.order[1] and not s.extras, "it is not of this folder"
    assert list(night.glob("stacked/*derotated.stacker")) and not list(other.glob("stacked/*derotated*"))

    # what would be in no file is asked about
    w.settings.save_at_once, asked, answer = False, [], [False, True]
    w.ask_open = lambda what: asked.append(what) or answer.pop(0)
    go = held_back(monkeypatch, "stack")
    s.stack_these([s.pieces[k] for k in s.order[:2]])
    w.open_paths([str(night)])
    assert len(asked) == 1 and "Stacking" in asked[0] and len(s.work.long_tasks()) == 2, "Go on"
    w.open_paths([str(night)])
    go.set()
    assert ready(app, w) and s.opened == [str(night)] and not list(other.glob("stacked/*"))

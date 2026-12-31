"""The window with a small made-up night: open, stack, change, undo, save, open again, choose by eye, several recordings, the
whole night."""
import os
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

REAL = Path(__file__).parents[1] / "training_data" / "jupiter" / "2024-10-29_astrocreation"


def pump(app, seconds, until=None, patience=60):
    """Let the window work for `seconds`, or until it is so: then for as long as a busy computer may need."""
    end = time.monotonic() + (seconds if until is None else max(seconds, patience))
    while time.monotonic() < end and not (until is not None and until()):
        app.processEvents()
        time.sleep(0.005)
    return until is None or until()


@pytest.fixture(scope="module")
def master(tmp_path_factory):
    """Four small recordings; the last one behind clouds."""
    from planetary_stacker.gui.trial import small_night
    folder = tmp_path_factory.mktemp("night")
    small_night(folder, recordings=4, frames=40, size=(100, 112), cloudy=(3,))
    return folder


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("PLANETARY_STACKER_THREADS", "4")
    from planetary_stacker.gui.app import make_app
    return make_app()


@pytest.fixture
def night(master, tmp_path):
    shutil.copytree(master, tmp_path / "2026-12-26")
    return tmp_path / "2026-12-26"


def make(app, **settings):
    from planetary_stacker.gui.main_window import MainWindow
    from planetary_stacker.gui.settings import Settings
    w = MainWindow(Settings(check_updates=False, open_last=False, **settings))
    w.resize(1400, 850)
    w.ask_close = lambda _what: True
    w.ask_unsaved = lambda _n: "discard"
    w.show()
    return w


@pytest.fixture
def window(app, night):
    w = make(app, measure_at_once=False)
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    yield w
    gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


def gone(app, w):
    """Closed and deleted: windows left over would make each new one slower."""
    w.close()
    app.processEvents()
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def ready(app, w):
    return pump(app, 0.2, lambda: w.work.idle())


def stacked(app, w):
    w.run_this()
    assert pump(app, 1, lambda: w.session.current.after is not None), w.log.toPlainText()
    assert ready(app, w)
    return w.session.current


def test_a_night_is_opened(app, window, night):
    s = window.session
    assert len(s.order) == 4 and window.object_box.currentText() == "Jupiter"
    assert "2026-12-26 · 4 recordings" in window.night_box.currentText()
    states = [b.shown_state for b in window.timeline.blocks]
    assert states == ["waiting"] * 3 + ["problem"], [b.problem for b in window.timeline.blocks]
    assert pump(app, 1, lambda: all(b.thumb is not None for b in window.timeline.blocks))
    assert window.settings.recent[0] == str(night)
    assert pump(app, 1, lambda: window.view.has_picture())  # (one frame, until it is stacked)


def test_files_and_folders_can_be_dropped(app, night):
    from PySide6.QtGui import QDropEvent
    w = make(app, measure_at_once=False)
    try:
        assert w.stage.currentWidget() is w.start_page
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in sorted(night.glob("*.ser"))[:2]])
        w.dropEvent(QDropEvent(QPointF(200, 200), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier))
        assert pump(app, 1, lambda: len(w.session.order) == 2 and w.stage.currentWidget() is w.view)
    finally:
        gone(app, w)


def test_the_graphics_card_is_a_choice(app, window, monkeypatch):
    from PySide6.QtWidgets import QLabel

    from planetary_stacker.core import gpu
    from planetary_stacker.gui.settings_dialog import SettingsDialog
    monkeypatch.setattr(gpu, "USE", "off")

    def missing(d) -> list[str]:
        return [lab.text() for lab in d.findChildren(QLabel) if "wgpu" in lab.text()]

    monkeypatch.setattr(gpu, "installed", lambda: False)
    d = SettingsDialog(window, window.settings)
    box = d.boxes["graphics_card"]
    assert not box.isEnabled() and not box.isChecked() and "wgpu" in box.toolTip()
    assert len(missing(d)) == 1  # (what is missing can be read without the tooltip)
    monkeypatch.setattr(gpu, "installed", lambda: True)
    assert not missing(SettingsDialog(window, window.settings))

    def ok(d) -> bool:
        d.boxes["graphics_card"].setChecked(not d.boxes["graphics_card"].isChecked())
        d.accept()
        return True

    monkeypatch.setattr(SettingsDialog, "exec", ok)
    window.show_settings()
    assert gpu.USE == "on" and window.settings.graphics_card
    window.show_settings()
    assert gpu.USE == "off" and not window.settings.graphics_card


def test_every_control_explains_itself(app, window):
    from PySide6.QtWidgets import (
        QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit, QScrollBar, QTabBar, QWidget,
    )
    missing = []
    for cls in (QAbstractButton, QComboBox, QAbstractSpinBox, QAbstractSlider, QLineEdit):
        for c in window.findChildren(cls):
            if isinstance(c, QScrollBar) or isinstance(c.parent(), (QTabBar, QAbstractSpinBox,
                                                                    QComboBox)) or c.objectName().startswith("qt_"):
                continue
            if not c.toolTip() or not c.accessibleDescription():
                missing.append(f"{type(c).__name__} {getattr(c, 'text', lambda: '')()!r} in {type(c.parent()).__name__}")
    assert not missing, "\n".join(missing)
    assert all(t.tab_tip for t in window.pages) and [t.title for t in window.pages] == [
        "Quality", "Align", "Stack", "Derotate", "Mosaic", "Sharpen", "Colour", "Animate", "Batch", "Save"]
    loose = [f"{type(c).__name__} {c.styleSheet()!r}" for c in window.findChildren(QWidget) if c.styleSheet()
             and "{" not in c.styleSheet()]
    assert not loose, "\n".join(loose)


def test_every_tab_can_be_shown_without_a_night_and_with_one(app, window):
    from planetary_stacker.gui.report_dialog import ReportDialog
    from planetary_stacker.gui.settings_dialog import SettingsDialog
    empty = make(app)
    try:
        for w in (empty, window):
            for t in w.pages:
                w.show_tab(t)
                pump(app, 0.02)
                assert w.tab is t and not w.grab().isNull()
            for d in (ReportDialog(w, w.report_facts(), [f"Saved in {Path.home() / 'x'}"]), SettingsDialog(w, w.settings)):
                assert not d.grab().isNull()
                if isinstance(d, ReportDialog):
                    assert str(Path.home()) not in d.text.toPlainText() and "Planetary Stacker" in d.text.toPlainText()
                d.deleteLater()
            w.show_help("Shortcuts")
            w._help.close()
    finally:
        gone(app, empty)


def test_measure_stack_change_undo_and_save(app, window, night):
    w, s = window, window.session
    w.show_tab(w.quality)
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None)
    found = s.current.measured.percent
    assert 1 <= found <= 100 and pump(app, 1, lambda: abs(w.quality.use.box.value() - found) <= 1)
    p = stacked(app, w)
    assert p.stack.frames_total == 40 and p.picture.detail_arcsec and w.timeline.blocks[0].shown_state == "done"
    out = night / "stacked"
    assert sorted(f.suffix for f in out.iterdir()) == [".png", ".stacker", ".tif"]
    assert "Done" in w.line.line.text and w.line.line.kind == "done"
    # a slider: the picture follows, and it can be undone
    before, after, usual = p.after.copy(), p.after, p.finish_settings.saturation
    w.show_tab(w.colour)
    s.change("Saturation", finish={"saturation": 1.8})
    assert pump(app, 1, lambda: p.after is not after)
    assert not np.array_equal(p.after, before) and w.undo_b.isEnabled() and "Saturation" in w.undo_b.toolTip()
    s.change("Percentage", stack={"percent": 40.0})
    assert p.old() and w.timeline.blocks[0].shown_state == "old"
    w.undo()
    assert p.stack_settings.percent != 40.0 and not p.old()
    w.undo()
    assert p.finish_settings.saturation == usual and not w.undo_b.isEnabled()
    assert pump(app, 1, lambda: np.array_equal(p.after, before))
    w.redo()
    assert p.finish_settings.saturation == 1.8
    assert ready(app, w)
    # red where the detail is not certain: on the screen only
    w.show_tab(w.sharpen)
    w.sharpen.sure.setChecked(True)
    shown = w.sharpen.picture().after
    assert shown.shape == p.after.shape and shown[0, 0].sum() < 60 and not np.array_equal(shown, p.after)
    w.sharpen.sure.setChecked(False)
    assert w.sharpen.picture().after is p.after
    # saved again: under a new name, the old one stays
    w.show_tab(w.save_tab)
    s.save(p)
    assert ready(app, w)
    assert len(list(out.glob("*.stacker"))) == 2 and len(list(out.glob("*.png"))) == 2


def test_a_result_is_opened_again_to_change_it(app, night):
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        w.session.change("Saturation", finish={"saturation": 1.5})
        stacked(app, w)
    finally:
        gone(app, w)
    # the night, another time: it is green, and there at once with its settings
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: w.session.current is not None and w.session.current.after is not None)
        assert w.session.current.finish_settings.saturation == 1.5 and w.timeline.blocks[0].shown_state == "done"
        assert not w.session.work.now()
        file = next((night / "stacked").glob("*.stacker"))
    finally:
        gone(app, w)
    # and the file alone
    w = make(app)
    try:
        w.open_paths([str(file)])
        assert pump(app, 1, lambda: w.session.current is not None and w.session.current.after is not None)
        assert w.session.current.finish_settings.saturation == 1.5
    finally:
        gone(app, w)


def test_the_window_never_waits(app, window):
    """While a recording is stacked, clicks are answered at once."""
    window.run_this()
    longest, last = 0.0, time.monotonic()
    tabs = iter(window.pages * 20)
    while window.session.current.after is None and time.monotonic() - last < 60:
        app.processEvents()
        now = time.monotonic()
        longest, last = max(longest, now - last), now
        if window.work.now() is not None and int(now * 20) % 4 == 0:
            window.show_tab(next(tabs))
        time.sleep(0.005)
    assert window.session.current.after is not None and longest < 0.8, longest


def test_stop_and_a_file_that_is_broken(app, window, night):
    w = window
    w.session.choose(w.session.order[:3])
    w.run_this()
    assert pump(app, 1, lambda: w.work.now() is not None)
    w.stop()
    assert pump(app, 1, lambda: w.log.toPlainText().count("Stopped") == 3) and w.work.idle()
    assert w.session.state_of(w.session.order[2]) == "waiting" and not w.session.working
    # a file that ends in the middle of nothing: while it is new it may be a recording that is being made
    bad = night / "2026-12-26-2300_0-Jupiter.ser"
    bad.write_bytes(b"LUCAM-RECORDER" + bytes(60))
    w.refresh_night()
    assert pump(app, 1, lambda: "2026-12-26-2300_0-Jupiter.ser is being recorded now" in w.log.toPlainText())
    assert len(w.session.order) == 4
    # an hour later it is a broken file: red, with the reason in words, and nothing else stops working
    old = time.time() - 3600
    os.utime(bad, (old, old))
    w.refresh_night()
    assert pump(app, 1, lambda: len(w.session.pieces) == 5) and ready(app, w)
    key = str(bad)
    if key in w.session.order:
        assert w.session.state_of(key) == "problem"
        w.session.show(key)
        w.session.choose([key])
        w.run_this()
        assert ready(app, w) and "⚠" in w.log.toPlainText() and "Traceback" not in w.log.toPlainText()


def test_choose_by_eye_with_the_keys(app, window):
    w = window
    p = stacked(app, w)
    w.show_tab(w.sharpen)
    others = [w.session.pieces[k] for k in w.session.order[1:]]
    w.sharpen.start_choosing()
    assert pump(app, 1, lambda: len(w.choose_view.versions) == 6), w.log.toPlainText()
    assert w.stage.currentWidget() is w.choose_view
    pump(app, 0.05)
    QTest.keyClick(w, Qt.Key.Key_5)
    assert w.choose_view.chosen == 4 and w.sharpen.use_b.text() == "Use number 5"
    w.sharpen.more_b.click()
    assert pump(app, 1, lambda: len(w.choose_view.versions) == 6 and w.sharpen._spread < 1)
    QTest.keyClick(w, Qt.Key.Key_4)
    want = w.choose_view.versions[3].settings
    QTest.keyClick(w, Qt.Key.Key_Return)
    assert not w.sharpen.choosing and w.stage.currentWidget() is w.view
    assert p.finish_settings.strength == want.strength
    assert want.strength != 0 and all(q.finish_settings.strength == 0 for q in others)  # (one click: one picture)
    w.undo()
    assert p.finish_settings.strength == 0
    w.sharpen.start_choosing()
    assert pump(app, 1, lambda: len(w.choose_view.versions) == 6), w.log.toPlainText()
    w.sharpen.eye_night.setChecked(True)
    pump(app, 0.05)
    QTest.keyClick(w, Qt.Key.Key_5)
    want = w.choose_view.versions[4].settings
    QTest.keyClick(w, Qt.Key.Key_Return)
    assert want.strength != 0 and all(q.finish_settings.strength == want.strength for q in [p, *others])
    w.undo()
    assert p.finish_settings.strength == 0 and others[0].finish_settings.strength == 0
    assert ready(app, w)
    w.session.stack_these(others[:1])
    assert ready(app, w)
    for patience in (30, 0):  # another recording is clicked: when the six are there, and while they are being made
        w.sharpen.start_choosing()
        pump(app, 0.05 if patience else 0, (lambda: len(w.choose_view.versions) == 6) if patience else None)
        w.session.show(others[0].key)
        assert not w.sharpen.choosing and w.stage.currentWidget() is w.view and not w.choose_view.versions
        assert ready(app, w)
        w.session.show(p.key)


def test_date_and_time_in_the_animation_is_one_choice_on_two_tabs(app, window):
    w, s = window, window.settings
    s.anim_text = ["time", "moons"]
    w.show_tab(w.batch)
    pump(app, 0.05)
    assert w.batch.clock.isChecked() and w.batch.clock.isEnabled()
    w.batch.clock.click()
    assert s.anim_text == ["moons"]
    w.show_tab(w.animate)
    pump(app, 0.05)
    assert not w.animate.texts["time"].isChecked() and w.animate.texts["moons"].isChecked()
    w.animate.texts["time"].click()
    w.show_tab(w.batch)
    pump(app, 0.05)
    assert w.batch.clock.isChecked() and set(s.anim_text) == {"time", "moons"}
    s.make_animation = False
    w.batch.refresh()
    assert w.batch.clock.isEnabled()  # (the one of a long recording has it too)
    s.make_long_animation = False
    w.batch.refresh()
    assert not w.batch.clock.isEnabled()


def test_the_batch_tab_says_what_the_night_has_no_recordings_for(app, window):
    w, tab = window, window.batch
    w.show_tab(tab)
    assert pump(app, 1, lambda: w.session.plan is not None and w.work.idle())
    said = {k: line.text() for k, line in tab.nothing.items() if not line.isHidden()}
    assert set(said) == {"make_long_animation", "make_colour", "make_mosaic"}  # (four of 40 s: derotated, and an animation)
    assert not w.settings.make_pieces and not next(b for b in tab.makes if "each piece" in b.text()).isChecked()
    assert "the longest here lasts 39 s" in said["make_long_animation"]  # (from the first frame to the last)
    box = next(b for b in tab.makes if b.text() == "An animation of one long recording")
    box.click()  # what is not wanted is not explained
    assert not w.settings.make_long_animation and tab.nothing["make_long_animation"].isHidden()
    assert pump(app, 1, w.work.idle) and tab.nothing["make_long_animation"].isHidden()
    box.click()
    assert pump(app, 1, lambda: not tab.nothing["make_long_animation"].isHidden())


def test_a_small_icon_says_what_each_output_is(app):
    """Top left on the picture, one of its own for each kind, also on a bright picture. The tooltip says it in words."""
    from planetary_stacker.gui.batch_view import BADGE, KINDS, SMALL, Finished, Output
    from planetary_stacker.night.plan import WHAT
    assert set(WHAT) - {"picture", "pieces"} < set(KINDS)
    bright = QPixmap(SMALL, SMALL)
    bright.fill(Qt.GlobalColor.white)
    seen = {}
    for kind in ("", *KINDS):
        strip = Finished()
        strip.arrange(600)
        strip.set_items([Output("a.png", "21:00", bright, kind), Output("b.png", "21:10")])
        img = strip.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
        k = img.width() / strip.width()
        a = np.array([[img.pixel(x, y) & 0xFFFFFF for x in range(int(SMALL * k))] for y in range(int(SMALL * k))])
        seen[kind] = a
        at, none = strip.place(0).center(), Qt.MouseButton.NoButton
        strip.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, at, at, none, none, Qt.KeyboardModifier.NoModifier))
        assert strip.toolTip().startswith(KINDS.get(kind, "")) and bool(strip.toolTip()) == bool(kind)
    for kind in KINDS:
        ys, xs = np.nonzero(seen[kind] != seen[""])
        assert len(ys) > 200 and max(ys.max(), xs.max()) <= (BADGE + 5) * k
        assert all((seen[kind] != seen[other]).sum() > 40 for other in KINDS if other != kind)


@pytest.mark.parametrize("size", [(1500, 950), (1100, 600)])
def test_many_finished_pictures_stand_in_rows(app, window, size):
    from planetary_stacker.gui.batch_view import Output
    w, view = window, window.batch_view
    w.resize(*size)
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: w.session.plan is not None and w.work.idle())
    strip, shelf, opened = view.finished, view.scroll, []
    shelf.show()
    strip.set_items([Output(f"{k}.png", f"piece {k + 1}") for k in range(40)])
    shelf.arrange()
    pump(app, 0.05)
    assert strip.columns >= 2 and strip.width() <= shelf.viewport().width() + 7 and not shelf.horizontalScrollBar().isVisible()
    places = [strip.place(k) for k in range(40)]
    assert len({(r.x(), r.y()) for r in places}) == 40 and places[-1].bottom() < strip.height() and places[-1].y() > 0
    # all of them can be reached, and each answers where it is seen
    assert shelf.verticalScrollBar().maximum() == max(0, strip.height() - shelf.viewport().height())
    assert view.table.height() >= 60 and shelf.height() >= strip.row_height()
    view.file_wanted.disconnect()
    view.file_wanted.connect(opened.append)
    for k in (0, strip.columns, 39):
        QTest.mouseClick(strip, Qt.MouseButton.LeftButton, pos=places[k].center().toPoint())
    assert opened == ["0.png", f"{strip.columns}.png", "39.png"]
    assert strip.at(places[39].center() + (places[1].center() - places[0].center())) is None or 40 % strip.columns == 0
    # a few need one row only, and leave the room to the table
    strip.set_items(strip.items[:2])
    shelf.arrange()
    pump(app, 0.05)
    assert shelf.height() == strip.row_height()


def test_a_click_on_what_is_finished_shows_it_in_a_window_of_its_own(app, window, tmp_path, monkeypatch):
    from planetary_stacker.animate.save import save_animation
    from planetary_stacker.gui import batch_view, viewer
    w = window
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: w.session.plan is not None and w.work.idle())
    film = save_animation(tmp_path / "film.webp", [np.full((40, 60, 3), 90 * k, np.uint8) for k in range(1, 3)], [(0, 1), (1, 1)])
    photo = tmp_path / "photo.png"
    cv2.imwrite(str(photo), np.full((40, 60, 3), 30000, np.uint16))
    row = w.session.plan.rows[0].pieces
    row[0].state, row[0].files = "done", {"picture": photo}
    row[-1].what, row[-1].state, row[-1].files = "animation", "done", {"animation": film}
    read, by = batch_view.read_small, set()
    monkeypatch.setattr(batch_view, "read_small", lambda *a: by.add(threading.current_thread().name) or read(*a))
    w.batch_view.refresh()
    assert w.batch_view.finished.items[-1].file == str(film) and ready(app, w) and by == {"ahead"}, "the window does not wait"
    file, text, small, kind = w.batch_view.finished.items[-1][:4]
    assert file == str(film) and text == kind == "animation" and small is not None and not small.isNull()
    elsewhere = []
    monkeypatch.setattr(viewer.QDesktopServices, "openUrl", lambda url: elsewhere.append(Path(url.toLocalFile())))
    w.show_finished(file)
    v = w._viewer
    assert v.isVisible() and pump(app, 1, lambda: v.film is not None) and w.tab is w.batch
    assert v.player.isVisibleTo(v.view) and len(v.player.pictures) == 2 and v.view.has_picture() and "film.webp" in v.windowTitle()
    assert pump(app, 1, lambda: v.player.i == 1)  # (it plays by itself)
    v.player.toggle()
    # on to the others that are finished
    assert not v.next_b.isEnabled() and v.back_b.isEnabled()
    v.back_b.click()
    assert v.film is None and pump(app, 1, v.view.has_picture) and v.file() == photo and not v.player.isVisibleTo(v.view)
    assert not v.work_b.isEnabled() and not v.back_b.isEnabled()  # (no stack lies beside it)
    QTest.keyClick(v, Qt.Key.Key_Right)
    assert pump(app, 1, lambda: v.film is not None)
    assert not elsewhere
    v.other_b.click()
    assert elsewhere == [film]  # (another program: only when it is asked for)
    v.close()
    assert v.film is None and not v.isVisible()
    # a file that is gone, or that is none: said in the window
    film.write_bytes(b"nothing")
    w.show_finished(file)
    assert pump(app, 1, lambda: "cannot be read" in v.view.empty_text) and v.film is None
    v.close()


def test_the_pieces_of_a_long_recording_among_what_is_finished(app, window, tmp_path):
    from planetary_stacker import pipeline
    from planetary_stacker.finish.recipe import built_in
    from planetary_stacker.io import singles
    w, s = window, window.session
    stacked(app, w)
    whole = s.current.stack
    singles.keep(whole, [whole] * 3)
    project = pipeline.save_project(tmp_path / "long.stacker", whole, built_in("jupiter"), [tmp_path / "long.ser"])
    (tmp_path / "long-pieces").mkdir()
    files = {f"23:1{k}:00": tmp_path / "long-pieces" / f"2025-01-01-231{k}_0-Jupiter-piece-0{k}.png" for k in (1, 2, 3)}
    for f in [*files.values(), project.with_suffix(".png")]:
        cv2.imwrite(str(f), np.full((40, 60, 3), 30000, np.uint16))
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: s.plan is not None and w.work.idle())
    for p in s.plan.rows[0].pieces:
        p.state, p.files = "waiting", {}
    one, pieces = s.plan.rows[0].pieces[:2]
    one.state, one.files = "done", {"picture": project.with_suffix(".png")}
    one.derotated = True
    pieces.what, pieces.sources, pieces.state, pieces.files = "pieces", one.sources, "done", files
    w.batch_view.refresh()
    assert ready(app, w)
    items = w.batch_view.finished.items
    assert [i[1] for i in items[:3]] == ["piece 1 · 23:11", "piece 2 · 23:12", "piece 3 · 23:13"]
    assert items[3][1].endswith(" derotated") and len(items) == 4 and all(i[2] is not None for i in items)
    assert [i.kind for i in items] == ["single"] * 3 + ["derotated"]
    # the pieces lie on one pile. A click lays them out beside it, another one puts them back
    strip, shelf, opened = w.batch_view.finished, w.batch_view.scroll, []
    w.batch_view.file_wanted.disconnect()
    w.batch_view.file_wanted.connect(opened.append)

    def click(k):
        QTest.mouseClick(strip, Qt.MouseButton.LeftButton, pos=strip.place(k).center().toPoint())
        pump(app, 0.05)
    assert [len(c.outputs) for c in strip.cells] == [3, 1] and all(i.near is not None for i in items[:3])
    assert "3 pieces" in strip._said(strip.cells[0]) and not strip.grab().isNull()
    click(0)
    assert [len(c.outputs) for c in strip.cells] == [3, 1, 1, 1, 1] and not opened
    assert not strip.grab().isNull() and shelf.maximumHeight() == strip.height()
    click(2)
    w.batch_view.refresh()  # (new ones come while they are laid out: they stay so)
    assert opened == [items[1].file] and len(strip.cells) == 5
    click(0)
    assert len(strip.cells) == 2 and len(opened) == 1
    click(1)
    assert opened[1:] == [items[3].file]
    w.batch_view.file_wanted.disconnect()
    w.batch_view.file_wanted.connect(w.show_finished)
    # from its window to the Derotate tab, with this one in the picture
    for k in (1, 2):
        w.show_finished(items[k][0])
        v = w._viewer
        assert pump(app, 1, v.view.has_picture) and v.work_b.isEnabled() and v.work_b.text() == "Open on the Derotate tab"
        v.work_b.click()
        assert pump(app, 1, lambda: w.singles.shown is not None and w.singles.shown.number == k), w.log.toPlainText()
        assert w.tab is w.derotate and f"Piece {k + 1} of 3" in w.view.title
    w.show_finished(items[3][0])
    assert w._viewer.work_b.text() == "Edit on the Sharpen tab" and w._viewer.work_b.isEnabled()
    w._viewer.close()
    assert ready(app, w)


@pytest.mark.slow
def test_the_animate_tab_counts_the_faded_pictures_of_the_moon(app, window):
    from planetary_stacker.animate.make import make_plan
    from planetary_stacker.gui import backend
    w, s, tab = window, window.session, window.animate
    s.choose(s.order[:3])
    w.show_tab(tab)
    for thing, stacked in (("moon", True), ("venus", False)):
        for p in s.pieces.values():
            p.object = thing
        for w.settings.anim_between in (3, 0):
            tab.refresh()
            assert tab.between.isEnabled() and tab.each.isEnabled() == stacked and not tab.hold.isEnabled()
            times = [p.time for p in tab._pieces()]
            made = len(make_plan(times, [], backend.film_settings(w.settings), False, laid=stacked).times)
            assert made == 3 + 2 * w.settings.anim_between
            assert f"lasts {(made - 1) / w.settings.anim_fps:.1f} s" in tab.fps_note.fullText()


def test_several_recordings_derotated_and_animated(app, window, night):
    w, s = window, window.session
    s.choose(s.order[:3])
    w.show_tab(w.derotate)
    w.derotate.run()
    assert pump(app, 1, lambda: s.current.kind == "derotated" and s.current.after is not None), w.log.toPlainText()
    assert ready(app, w)
    assert s.current.stack.frames_used > max(s.pieces[k].stack.frames_used for k in s.order[:3])
    assert list((night / "stacked").glob("*-derotated.stacker"))
    # what it was added up from, one by one
    bar, tab, whole = w.singles.bar, w.derotate, w.view.title
    assert bar.isVisibleTo(w.view) and bar.resting and "<b>3 recordings</b>" in tab.singles.text() and tab.single.isHidden()
    assert ready(app, w) and len(w.singles._made) == 3  # (made ready as soon as the tab is open)
    w.step_frame(1)  # (key F)
    assert pump(app, 1, lambda: w.singles.shown is not None) and bar.text.text().startswith("recording 1 of 3")
    assert w.singles.shown.sharp and ready(app, w)
    assert "Recording 1 of 3" in w.view.title and "Recording 1" in tab.single.text() and "of the sum" in tab.single.text()
    w.step_frame(1)
    assert pump(app, 1, lambda: "Recording 2 of 3" in w.view.title)
    assert w.singles.shown.time == s.pieces[s.order[1]].stack.time
    bar.slider.setValue(2)
    assert pump(app, 1, lambda: "Recording 3 of 3" in w.view.title) and not bar.close_b.isHidden()
    w.escape()
    assert w.singles.at is None and w.view.title == whole and bar.resting and tab.single.isHidden()
    w.step_frame(-1)
    assert pump(app, 1, lambda: w.singles.shown is not None)
    w.show_tab(w.animate)
    assert w.singles.at is None and not bar.isVisibleTo(w.view)
    w.settings.anim_between = 1
    w.settings.anim_end = "again"
    w.animate.make()
    assert pump(app, 1, lambda: s.film is not None), w.log.toPlainText()
    assert len(s.film.pictures) == 5 and w.player.isVisible()
    w.animate.save("webp")
    assert ready(app, w)
    assert len(list((night / "stacked").glob("*-animation.webp"))) == 1


def test_a_piece_is_shown_at_once_and_sharpened_as_soon_as_it_is_ready(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    w, s, go, begun = window, window.session, threading.Event(), []
    real = backend.single

    def slow(some, k, look, job=None):
        begun.append(k)
        while not go.wait(0.01):
            job.step(0.5)
        return real(some, k, look, job)

    monkeypatch.setattr(backend, "single", slow)
    s.choose(s.order[:3])
    w.show_tab(w.derotate)
    w.derotate.run()
    assert pump(app, 1, lambda: s.current.kind == "derotated" and len(begun) == 3), w.log.toPlainText()
    one = w.singles
    for k in range(3):  # none is ready, and each is seen all the same
        w.step_frame(1)
        assert pump(app, 1, lambda: one.shown is not None and one.shown.number == k) and not one.shown.sharp
        assert "being sharpened" in w.view.title and "being sharpened" in w.derotate.single.text()
    soft = one.shown.picture
    assert sorted(begun) == [0, 1, 2]  # (what was begun goes on: it is not begun again at every step)
    go.set()
    assert pump(app, 1, lambda: one.shown.sharp) and one.shown.number == 2 and "being sharpened" not in w.view.title
    assert ready(app, w) and sorted(begun) == [0, 1, 2] and np.abs(one.shown.picture.astype(int) - soft).max() > 0
    # other settings: all of them again, and the old one stays in the picture until the new one is there
    s.change("Sharpness", finish={"strength": -0.5})
    assert pump(app, 1, lambda: len(begun) >= 6) and ready(app, w) and one.shown.sharp and one.shown.number == 2
    assert len({key[2] for key in one._made}) == 2
    w.show_tab(w.sharpen)
    assert ready(app, w)


def test_the_pieces_can_be_chosen_on_every_tab_that_works_on_the_picture(app, window):
    """A list on the picture: the derotated one, or one of those it was added up from. The choice stays from tab to tab."""
    from planetary_stacker.gui import backend
    w, s = window, window.session
    stacked(app, w)
    one, box = w.singles, w.singles.box
    w.show_tab(w.sharpen)
    assert box.isHidden()  # (stacked in one go: there is nothing to choose)
    s.choose(s.order[:3])
    w.show_tab(w.derotate)
    w.derotate.run()
    assert pump(app, 1, lambda: s.current.kind == "derotated" and s.current.after is not None), w.log.toPlainText()
    w.show_tab(w.sharpen)
    assert ready(app, w)
    whole = w.view.title
    assert not box.isHidden() and box.count() == 4 and box.currentIndex() == 0 and not one.bar.isVisibleTo(w.view)
    assert box.itemText(0) == "Derotated: all 3 recordings" and box.itemText(2).startswith("Recording 2 · ")
    box.setCurrentIndex(2)
    assert pump(app, 1, lambda: one.shown is not None and one.shown.sharp and one.shown.number == 1), w.log.toPlainText()
    for tab in (w.colour, w.quality, w.align, w.stacking, w.derotate, w.sharpen):
        w.show_tab(tab)
        s1 = tab.picture()
        assert one.at == 1 and box.currentIndex() == 2 and not box.isHidden(), tab.title
        assert s1.after is one.shown.picture and "Recording 2 of 3" in w.view.title and w.view.marks.patches is None, tab.title
        assert (s1.before is None) == (tab is w.derotate), tab.title
    assert np.abs(one.shown.before.astype(int) - one.shown.picture).max() > 0
    # other settings count for it too, and it stays in the picture
    old = one.shown.picture
    s.change("Sharpness", finish={"strength": -0.6})
    assert pump(app, 1, lambda: one.shown is not None and one.shown.picture is not old) and ready(app, w) and one.at == 1
    if w.sharpen.sure.isEnabled() and one.shown.certainty is not None:  # (where it is certain: of this one)
        w.sharpen.sure.setChecked(True)
        assert w.sharpen.picture().names[1] == "Where it is certain" and w.sharpen.picture().after is not one.shown.picture
        w.sharpen.sure.setChecked(False)
    w.step_frame(1)  # (key F)
    assert pump(app, 1, lambda: one.shown.number == 2) and box.currentIndex() == 3
    # what is saved is the derotated one, so the Save tab shows that; and so does the first line of the list
    w.show_tab(w.save_tab)
    assert one.at is None and box.isHidden() and w.view.title == whole and w.save_tab.picture().after is s.current.after
    w.show_tab(w.colour)
    assert box.currentIndex() == 0
    box.setCurrentIndex(1)
    assert pump(app, 1, lambda: one.shown is not None)
    box.setCurrentIndex(0)
    assert one.at is None and w.view.title == whole and w.colour.picture().after is s.current.after
    assert backend.hms(s.pieces[s.order[0]].stack.time) in box.itemText(1)


def test_a_small_planet_fills_its_tile():
    from planetary_stacker.gui.batch_view import for_a_tile
    y, x = np.mgrid[:600, :800]
    small, large = (np.where((x - 600) ** 2 + (y - 200) ** 2 < r * r, 200, 5).astype(np.uint8) for r in (30, 190))
    small[500, 100:103] = 90  # (a moon far away does not count)
    tile = for_a_tile(np.dstack([small] * 3))
    assert tile.shape[0] == tile.shape[1] < 130 and 0.25 < (tile > 100).mean() < 0.6
    assert for_a_tile(large) is large


def test_the_lines_over_the_planet_are_a_setting(app, window):
    w, tab = window, window.derotate
    info = stacked(app, w).stack.info
    w.show_tab(tab)
    for known in (False, True):  # (N is not drawn as certain when it may be the other end)
        info["outline"] = {**info["outline"], "north_known": known, "mirrored_known": known}
        w.redraw()
        assert w.view.marks.north == ("N" if known else "N?") and (w.view.marks.east is not None) == known
        assert any("may be the other end" in text for _what, _colour, text in w.view.marks.legend) != known
    assert w.settings.planet_lines and tab.lines.isChecked() and w.view.marks.lines and w.view.marks.axis
    tab.lines.click()
    m = w.view.marks
    assert not w.settings.planet_lines and not m.lines and not m.axis and m.east is None and m.outline is not None
    assert [text for _what, _colour, text in m.legend] == ["The planet's outline"]
    w.settings.save()
    from planetary_stacker.gui.settings import Settings
    assert not Settings.load().planet_lines  # (and so it is the next time)
    tab.lines.click()
    assert w.view.marks.lines and w.settings.planet_lines


def test_one_long_recording_becomes_a_film(app, tmp_path, monkeypatch):
    """The only recording of its object, and long: cut into pieces without asking. The pieces are stacked once."""
    from planetary_stacker.core import stacker
    from planetary_stacker.gui.trial import small_night
    folder = tmp_path / "2026-12-26"
    small_night(folder, recordings=1, frames=250, seconds=300.0, size=(100, 112))
    real, stacked = stacker.stack_recording, []
    monkeypatch.setattr(stacker, "stack_recording", lambda rec, *a, **k: stacked.append(rec.n) or real(rec, *a, **k))
    w = make(app, measure_at_once=False, anim_between=1, anim_end="again")
    s, tab = w.session, w.animate
    try:
        w.open_paths([str(folder)])
        assert pump(app, 1, lambda: s.current is not None and w.work.idle())
        w.show_tab(tab)
        assert tab.source.currentData() is True and "5 pieces" in tab.what.text() and "4 min 59 s" in tab.what.text()
        assert tab.piece_s.isEnabled() and tab.make_b.isEnabled() and "5 pieces must be stacked first" in tab.make_note.fullText()
        assert tab.each.itemText(1) == "3 pieces"
        tab.make()
        assert pump(app, 1, lambda: s.film is not None and w.work.idle()), w.log.toPlainText()
        assert len(s.film.pictures) == 9 and len(stacked) == 5 and w.player.isVisible()
        kept = Path(s.cut.folder.name)
        # another setting of the pictures: the stacks are there already
        tab.texts["moons"].click()
        assert "Some settings have changed" in tab.result.text() and not tab.make_note.fullText()
        old = s.film
        tab.make()
        assert pump(app, 1, lambda: s.film is not old and w.work.idle()), w.log.toPlainText()
        assert len(stacked) == 5 and "moons" in s.film.of.settings.text
        tab.save("webp")
        assert ready(app, w)
        film = [t for t in s.made_things() if t.kind == "film"]
        assert len(film) == 1 and film[0].lines[0].startswith("From one recording, cut into 5 pieces")
        # longer pieces than the recording: said, and it can be put right
        tab.piece_s.setValue(600)
        assert tab.source.currentData() is True and "too short" in tab.what.text() and not tab.make_b.isEnabled()
        assert tab.piece_s.isEnabled()
        # other pieces: stacked anew, and the old ones go
        tab.piece_s.setValue(100), tab.every_s.setValue(100)
        assert "3 pieces" in tab.what.text() and "3 pieces must be stacked first" in tab.make_note.fullText()
        old = s.film
        tab.make()
        assert pump(app, 1, lambda: s.film is not old and w.work.idle()), w.log.toPlainText()
        assert len(stacked) == 8 and not kept.exists()
        kept = Path(s.cut.folder.name)
    finally:
        gone(app, w)
    assert not kept.exists()


def test_one_or_several_recordings_for_the_film(app, window):
    w, s, tab = window, window.session, window.animate
    w.show_tab(tab)
    assert tab.source.currentData() is False and "4 recordings" in tab.what.text() and not tab.piece_s.isEnabled()
    tab.source.setCurrentIndex(1)  # these are 40 s long
    assert "too short to be cut into pieces of 60 s" in tab.what.text() and not tab.make_b.isEnabled()
    w.settings.anim_piece = w.settings.anim_every = 10
    tab.refresh()
    assert "too few for pieces of 10 s" in tab.what.text() and not tab.make_b.isEnabled()  # (40 frames in all)
    s.show(s.order[1])
    assert tab.source.currentData() is True  # (it stays while one is looked at after the other)
    s.choose(s.order[:3])  # dragged over several: these are meant
    assert tab.source.currentData() is False and "3 recordings" in tab.what.text() and tab.make_b.isEnabled()


def test_a_recipe_of_ones_own(app, window):
    w, s = window, window.session
    s.change("Saturation", finish={"saturation": 1.7})
    w.remember_recipe("Strong colours")
    names = [w.recipe_box.itemText(i) for i in range(w.recipe_box.count())]
    assert "Strong colours" in names and w.recipe_box.currentText() == "Strong colours"
    w._recipe_picked(("best", ""))
    s.show(s.order[1])
    i = [w.recipe_box.itemText(i) for i in range(w.recipe_box.count())].index("Strong colours")
    w._recipe_picked(w.recipe_box.itemData(i))
    assert s.current.finish_settings.saturation == 1.7
    w._set_object("sun")  # (the Sun in H-alpha is picked by hand)
    i = [w.recipe_box.itemText(i) for i in range(w.recipe_box.count())].index("Sun, H-alpha")
    w._recipe_picked(w.recipe_box.itemData(i))
    assert w.recipe_box.currentText() == "Sun, H-alpha" and s.current.finish_settings.even_limb == 0.5
    w._delete_recipe("Strong colours")
    assert s.recipes().all() == [] and "“Strong colours” is deleted" in w.log.toPlainText()
    w._delete_recipe("Strong colours")
    assert "“Strong colours” was not there any more" in w.log.toPlainText()
    assert ready(app, w)


def test_the_time_can_be_typed_in(app, window):
    w, s = window, window.session
    p, q = s.pieces[s.order[0]], s.pieces[s.order[1]]
    stacked(app, w)
    before, other, file_says = p.time, q.time, p.info.mid
    w.set_time([p, q], "2026-12-26 21:00:30")
    assert ready(app, w)
    moved = p.time - before
    assert abs(q.time - other - moved) < 0.01 and abs(p.info.mid - file_says - moved) < 0.01 and "21:00" in w.view.title
    assert p.stack.meta.source("mid") == "typed in" and abs(p.stack.meta.get_value("mid") - p.info.mid) < 0.01
    w.set_time([p], "half past nine")
    assert "is not a time" in w.log.toPlainText() and p.time == before + moved


def test_a_typed_time_is_understood():
    from planetary_stacker.gui.backend import PlainError, read_time
    t = 1798322400.0  # 2026-12-26 22:00:00 UTC
    assert read_time("2026-12-26 22:00", None) == read_time("22:00:00 UT", t) == read_time("22:00 UTC", t) == t
    assert read_time("22:00.5", t) == t + 30 and read_time("0:10", t) == t + 7800
    assert read_time("2026-12-27 0:10:05.5", None) == t + 7805.5
    for bad in ("", "22", "25:00", "2026-13-01 10:00", "22:00:99"):
        with pytest.raises(PlainError):
            read_time(bad, t)


def test_frames_can_be_looked_at_one_by_one(app, window):
    w = window
    w.show_tab(w.quality)
    w.show_frame(None)
    assert pump(app, 1, lambda: w.frame is not None and w._frame_picture is not None)
    i = w.frame
    w.step_frame(1)
    assert pump(app, 1, lambda: w.frame == i + 1)
    w.escape()
    assert w.frame is None and ready(app, w)


def test_a_single_frame_has_the_time_that_was_typed_in(app, window):
    w, s = window, window.session
    w.show_tab(w.quality)
    w.show_frame(None)
    assert pump(app, 1, lambda: w._frame_picture is not None)
    before = w.frames.text.text()
    w.set_time([s.current], "2026-12-26 21:00:30")  # (not measured: only the file says when its frames were made)
    assert ready(app, w) and "21:00:" not in before and " · 21:00:" in w.frames.text.text()
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None) and ready(app, w)
    w.set_time([s.current], "2026-12-26 20:00:30")
    w.step_frame(1)
    assert ready(app, w) and " · 20:00:" in w.frames.text.text()


def test_the_slider_through_the_frames_is_there_by_itself(app, window, monkeypatch):
    w, s, bar = window, window.session, window.frames
    n = s.current.info.frames
    for tab in (w.quality, w.align, w.stacking):
        w.show_tab(tab)
        assert bar.isVisibleTo(w.view) and bar.resting and bar.text.text() == f"{n:,} frames", tab.title
    for tab in (w.derotate, w.mosaic, w.sharpen, w.colour, w.animate, w.save_tab):
        w.show_tab(tab)
        assert not bar.isVisibleTo(w.view), tab.title
    # the first touch brings a frame, and the slider keeps its length and its place under the pointer
    w.show_tab(w.stacking)
    long, at = bar.slider.width(), bar.slider.value()
    assert at == n // 2 and bar.close_b.isHidden()
    bar.last_b.click()
    assert pump(app, 1, lambda: w._frame_picture is not None) and w.frame == at and not bar.resting
    assert bar.slider.width() == long and not bar.close_b.isHidden() and bar.text.text().startswith(f"frame {at + 1:,} of")
    bar.last_b.click()
    assert pump(app, 1, lambda: w.frame == at + 1 and "frame" in bar.text.text())
    bar.slider.setValue(5)
    assert pump(app, 1, lambda: bar.text.text().startswith("frame 6 of"))
    # back to the picture: the slider stays, and remembers the place
    bar.close_b.click()
    assert w.frame is None and bar.resting and bar.isVisibleTo(w.view) and bar.slider.value() == 5
    w.show_frame(None)
    assert pump(app, 1, lambda: w._frame_picture is not None) and w.frame == 5
    # on a tab without it the frame goes, and the keys say where the frames are
    said = []
    monkeypatch.setattr(w, "say", said.append)
    for tab in (w.sharpen, w.animate, w.save_tab):
        w.show_tab(tab)
        assert w.frame is None and not bar.isVisibleTo(w.view)
        w.step_frame(1)
        assert w.frame is None and "Quality, Align and Stack" in said.pop()
    # another recording begins in its own middle
    s.show(s.order[1])
    w.show_tab(w.quality)
    assert bar.slider.value() == s.current.info.frames // 2 and bar.resting and ready(app, w)


def test_a_change_of_what_is_stacked_keeps_the_single_frame(app, window):
    w, s = window, window.session
    stacked(app, w)
    w.show_tab(w.quality)  # (which frames are used is something to look at frames for)
    w.show_frame(None)
    assert pump(app, 1, lambda: w._frame_picture is not None)
    s.change("How many frames", stack={"percent": 30.0})
    assert w.frame is not None
    w.escape()
    assert w.frame is None and w.frames.resting and ready(app, w)


def test_the_slider_is_not_there_without_frames(app, window):
    """A finished picture that was opened has none."""
    w = window
    p, w.session.current.info.frames = w.session.current, 1
    w.redraw()
    assert not w.frames.isVisibleTo(w.view)
    p.info.frames = 40
    w.redraw()
    assert w.frames.isVisibleTo(w.view)
    path, p.path = p.path, None
    w.redraw()
    assert not w.frames.isVisibleTo(w.view)
    p.path = path


def test_the_animate_tab_always_has_its_player_and_plays_what_was_saved(app, window, night, monkeypatch):
    """After a batch the animation is a file: it is opened by itself, and one can go through it."""
    from planetary_stacker.gui import main_window
    w, s = window, window.session
    w.show_tab(w.animate)
    assert w.player.isVisibleTo(w.view) and not w.player.play_b.isEnabled() and w.player.text.text() == "No animation yet"
    s.choose(s.order[:3])
    w.settings.anim_between, w.settings.anim_end = 1, "back"
    w.animate.make()
    assert pump(app, 1, lambda: s.film is not None), w.log.toPlainText()
    made = [np.array(x) for x in s.film.pictures]
    w.animate.save("webp")
    assert ready(app, w)
    file = s.film.saved[0]
    # as after a batch: only the file is there
    s.close_film()
    w.show_tab(w.batch)
    w.show_tab(w.animate)
    assert pump(app, 1, lambda: s.film is not None) and s.film.opened == file and ready(app, w)
    bar = w.player
    assert bar.isVisibleTo(w.view) and bar.play_b.isEnabled() and len(bar.pictures) == len(made) == 5 and bar.end == "back"
    assert max(np.abs(np.asarray(a, float) - b).mean() for a, b in zip(bar.pictures, made)) < 3
    bar.slider.setValue(3)
    assert bar.i == 3 and "UTC" in w.view.title
    bar.toggle()
    assert pump(app, 1, lambda: bar.i != 3)
    bar.toggle()
    assert not w.animate.save_b.isEnabled() and file.name in w.animate.saved.text()
    # its bar in the timeline brings it here too, not into another program
    monkeypatch.setattr(main_window.QDesktopServices, "openUrl", lambda url: pytest.fail("another program"))
    w.show_tab(w.sharpen)
    w.show_made(next(t.key for t in s.made_things() if t.kind == "film"))
    assert w.tab is w.animate and ready(app, w) and s.film.opened == file
    # one that is put together here takes its place
    w.animate.make()
    assert pump(app, 1, lambda: s.film is not None and s.film.opened is None and w.work.idle()), w.log.toPlainText()
    assert w.animate.save_b.isEnabled()


@pytest.mark.slow
def made_by_hand(app, w, night):
    """A picture made by hand counts as the batch's own, unless the recording's flat is newer."""
    def states():
        w.session.plan = None
        w.session.plan_again()
        assert pump(app, 1, lambda: w.session.plan is not None)
        return [p.state for r in w.session.plan.rows for p in r.pieces]
    i, flat = w.session.current.info, night / "flat.ser"
    flat.write_bytes(b"")
    i.uses["flat"] = flat
    os.utime(flat, (1e9, 1e9))
    assert states()[0] == "before"
    os.utime(flat, (time.time() + 60,) * 2)
    assert states()[0] == "waiting"
    i.uses.clear()
    flat.unlink()


def test_the_whole_night(app, window, night):
    w = window
    w.settings.make_animation = w.settings.make_derotated = False
    stacked(app, w)
    first = {f.name for f in (night / "stacked").iterdir()}
    w.refresh_night()
    assert ready(app, w)
    made_by_hand(app, w, night)
    said = w.session.pieces[w.session.order[1]]
    w.set_time([said], "2026-12-26 21:43:50")
    w.session.set_known([said], "north_deg", 12.0)
    assert ready(app, w)
    w.show_tab(w.batch)
    assert pump(app, 1, lambda: w.session.plan is not None and w.batch_view.table.rowCount() == 1)
    # what was made by hand with the same settings is not made again
    assert pump(app, 1, lambda: [p.state for p in w.session.plan.rows[0].pieces] == ["before"] + ["waiting"] * 3)
    w.run_night()
    assert pump(app, 1, lambda: not w.session.running and w.work.idle(), patience=100), w.log.toPlainText()
    made = {f.name for f in (night / "stacked").glob("*.stacker")}
    assert len(made) == 4 and w.session.plan.rows[0].progress()[0] >= 1
    assert w.batch_view.done_head.text() == "JUPITER: FINISHED"  # (not "so far": nothing more comes)
    # in a small window there is room to read what the recordings became (it was squeezed to a few letters)
    from planetary_stacker.gui.batch_view import BECOMES, NARROW, PROGRESS, TAKES, WIDE
    table, size = w.batch_view.table, w.size()
    for px, progress in ((1280, NARROW), (2400, WIDE)):
        w.resize(px, 800)
        pump(app, 0.2)
        assert table.columnWidth(PROGRESS) == progress and table.isColumnHidden(TAKES), px
    assert table.item(0, BECOMES).toolTip() == table.item(0, BECOMES).text() != ""
    w.resize(size)
    pump(app, 0.2)
    # what was typed in the window counts in the batch
    from planetary_stacker.model import Stack
    metas = [Stack.load(night / "stacked" / f).meta for f in made]
    assert [(m.get_value("mid"), m.get_value("north_deg")) for m in metas if m.source("mid") == "typed in"] == \
        [(pytest.approx(1798321430.0, abs=0.01), 12.0)]
    assert first <= {f.name for f in (night / "stacked").iterdir()} and w.batch.page.isVisible()
    assert [b.shown_state for b in w.timeline.blocks[:3]] == ["done"] * 3
    assert not w.grab().isNull()


def test_settings_are_remembered(app, tmp_path):
    from planetary_stacker.gui.settings import Settings
    w = make(app)
    w.settings.anim_fps = 31
    w.show_tab(w.colour)
    gone(app, w)
    s = Settings.load()
    assert s.anim_fps == 31 and s.tab == "Colour" and (tmp_path / "user").is_dir()
    for damaged in ("null", "[1, 2]", "{"):  # (the program starts all the same)
        (tmp_path / "user" / "config" / "settings.json").write_text(damaged)
        assert Settings.load() == Settings()


def test_small_screens(app, window):
    """Nothing is cut off sideways on a laptop."""
    window.resize(1366, 768)
    for t in window.pages:
        window.show_tab(t)
        pump(app, 0.05)
        area = window._scroll[t]
        assert area.horizontalScrollBar().maximum() == 0, t.title
    assert window.width() <= 1366 and window.height() <= 768
    assert window.view.width() > 500


@pytest.mark.real
@pytest.mark.skipif(not REAL.is_dir(), reason="no training_data")
def test_a_real_night(app, tmp_path):
    w = make(app, results="folder", results_folder=str(tmp_path), measure_at_once=False)
    try:
        w.open_paths([str(REAL)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
        assert len(w.session.order) == 8 and {p.object for p in w.session.pieces.values()} == {"jupiter"}
        QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         w.timeline.rect_of(w.timeline.blocks[4]).center().toPoint())
        assert w.session.current_key == w.session.order[4]
        assert pump(app, 1, lambda: w.session.current.peek is not None) and QPoint(0, 0) is not None
    finally:
        gone(app, w)


def test_an_over_exposed_recording_is_told_when_it_is_stacked_alone(app, window, monkeypatch):
    from planetary_stacker import pipeline
    w = window
    monkeypatch.setattr(pipeline, "look_at", lambda st: ["30 % of the disk is over-exposed"] if st.frames_used else [])
    w.run_this()
    assert pump(app, 1, lambda: "30 % of the disk is over-exposed" in w.log.toPlainText())


def test_the_picture_has_the_same_size_on_every_tab(app, window):
    w = window
    p = stacked(app, w)
    sizes = {}
    for tab in (w.quality, w.sharpen, w.derotate, w.colour, w.save_tab, w.animate):
        w.show_tab(tab)
        assert ready(app, w)
        s, left, top = w.view._geometry()
        sizes[tab.title] = [round(x) for x in (left, top, s * w.view.shape()[1], s * w.view.shape()[0])]
    assert p.stack is not None and all(v == sizes["Sharpen"] for k, v in sizes.items() if k != "Animate"), sizes


def test_the_timeline_shows_the_finished_picture(app, window, night):
    w, s = window, window.session
    key = s.current_key
    assert pump(app, 1, lambda: len(w.thumbs) == len(s.order))
    raw = w.thumbs[key].copy()
    p = stacked(app, w)
    assert pump(app, 1, lambda: w._thumb_of.get(key) is not None and w._thumb_of[key]() is p.after) and ready(app, w)
    made = w.thumbs[key]
    assert made.shape == raw.shape and (made.astype(int) != raw).mean() > 0.2
    other = next(k for k in s.order if k != key)
    assert w._thumb_of[other] is None and w.thumbs[other] is not None
    # another day: it is read from its file
    again = make(app, measure_at_once=False)
    try:
        again.open_paths([str(night)])
        assert pump(app, 1, lambda: again._thumb_of.get(key) is not None) and ready(app, again)
        assert again.thumbs[key].shape == made.shape and abs(again.thumbs[key].astype(int) - made).mean() < 12
    finally:
        gone(app, again)


def test_the_details_show_what_is_known(app, window):
    w, q, p = window, window.quality, window.session.current
    w.show_tab(q)

    def shown() -> list[str]:
        at = {k: q.grid.getItemPosition(q.grid.indexOf(v))[:2] for k, v in q.facts.items() if v.isVisibleTo(q)}
        assert sorted(at.values()) == [(k // 2, 2 * (k % 2) + 1) for k in range(len(at))], "no holes"
        return list(at)

    p.meta.put("camera", "ASI290MM", "file")
    p.meta.put("seeing", 1.4, "file")
    q.refresh()
    before = shown()
    assert {"camera", "seeing"} <= set(before) and "seeing" not in q.unknown.text()
    p.meta.pop("seeing")
    q.refresh()
    assert "seeing" not in shown() and "seeing" in q.unknown.text() and q.unknown.text().startswith("Not known: ")


def test_the_quality_tab_tells_how_auto_chooses(app, window, monkeypatch):
    from types import SimpleNamespace

    from planetary_stacker import help as documents
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.tabs.quality import HOW, shares
    w, s = window, window.session
    w.show_tab(w.quality)
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None) and ready(app, w)
    guess, why = s.current.measured.percent, w.quality.why
    for early in (3.0, 0.0):  # (blue is explained only when there is some)
        s.current.meta.put("lookback_s", early, "file")
        w.quality.refresh()
        assert ("before Record" in w.quality.key.text()) == bool(early)
    tries = backend.shares_to_try(s.current.measured)
    assert "How Auto chooses" in why.text() and shares(tries) in why.text() and f"{guess:.0f} % is a first guess" in why.text()
    # stacked: with what it tried and what it took, and the graph's number is that one
    st = stacked(app, w).stack
    assert w.tab is w.sharpen
    w.show_tab(w.quality)
    found = backend.share_found(st)
    assert found.percent == st.settings.percent and found.tried == tries and found.percent in tries and not found.pieces
    assert "How Auto chose:" in why.text() and shares(tries) in why.text() and f"<b>{found.percent:.0f} %</b>" in why.text()
    assert abs(w.quality.use.box.value() - found.percent) <= 1
    assert f"best {found.percent:.0f} %" in backend.frames_text(st, measured=s.current.measured)
    # by hand: what Auto took is still said
    s.change("How many frames", stack={"percent": 40.0})
    assert why.text() == f"Chosen by hand. Auto took <b>{found.percent:.0f} %</b>."
    # a long recording: each piece chose for itself
    heads = [{"stack": {"info": {"percent_tried": {"4": 0.6, str(p): 0.7, "32": 0.6}}, "settings": {"percent": p}}}
             for p in (20.0, 30.0)]
    long = SimpleNamespace(settings=SimpleNamespace(percent=25.0), info={"percent_tried": {"4": 0.6, "20": 0.7}},
                           singles=SimpleNamespace(what="piece", heads=heads))
    assert backend.share_found(long) == backend.Share(25.0, [4.0, 32.0], [20.0, 30.0])
    long.singles.what = "recording"
    assert backend.share_found(long) is None and backend.share_found(None) is None
    # the link opens the chapter that it names
    asked = []
    monkeypatch.setattr(w, "show_help", asked.append)
    why.linkActivated.emit("how")
    page, heading = HOW.split("#")
    text = documents.text(page).lower()
    assert asked == [HOW] and "### " + heading.replace("-", " ") in text


def test_the_graphs_of_the_quality_tab_use_the_room(app, window):
    w, q = window, window.quality
    bar = w._scroll[q].verticalScrollBar()
    w.show_tab(q)
    high = {}
    for height in (1500, 1000, 640, 1000):
        w.resize(1500, height)
        app.processEvents()
        pump(app, 0.1)
        high[height] = q.sorted.height(), q.through.height()
        assert q.sorted.height() == q.sorted.sizeHint().height() and q.through.height() == q.through.sizeHint().height()
        if height >= 1000:  # it fits, and there is no more to scroll to
            assert bar.maximum() == 0 and min(high[height]) > 150, (height, high)
    assert high[1500] == (300, 300) and high[640][0] >= q.sorted.least and high[640][1] >= q.through.least >= 90
    # shown again, or with another text: they fit as before
    w.show_tab(w.stacking)
    w.show_tab(q)
    pump(app, 0.1)
    assert (q.sorted.height(), q.through.height()) == high[1000] and bar.maximum() == 0


def test_the_stack_tab_says_what_its_choices_mean(app, window, monkeypatch):
    from types import SimpleNamespace

    from planetary_stacker.gui.tabs.stack import StackTab
    w, s = window, window.session
    w.show_tab(w.stacking)
    tab = w.stacking

    def size(scale, aperture):
        known = {"scale": scale, "aperture_mm": aperture}
        piece = SimpleNamespace(meta=SimpleNamespace(get_value=known.get))
        with monkeypatch.context() as m:
            m.setattr(StackTab, "piece", piece)
            return tab._size_text()

    # a telescope of 200 mm shows 0.52″: 2 pixels of 0.26″ are just enough
    assert "Oversampled" in size(0.10, 200) and "5.2 pixels wide" in size(0.10, 200) and "1× shows everything" in size(0.10, 200)
    assert "Well sampled" in size(0.24, 200) and "1× shows everything" in size(0.24, 200)
    assert "Undersampled" in size(0.30, 200) and "1.5× can show more" in size(0.30, 200) and "2× can" in size(0.50, 200)
    assert "undersampled" in size(None, 200) and "mm" not in size(None, 200) and "more than 516 mm" in size(0.10, None)
    # the colours: what the choice means, then what was done
    assert tab.colour.currentText() == "Auto" and "with 100" not in tab.colour_note.text()
    assert "Bayer drizzle when there are enough frames" in tab.colour_note.text()
    assert "not stacked yet" in tab.result.text()
    s.change("Debayering", stack={"colour": "raw"})
    assert tab.colour.currentText() == "Bayer drizzle" and "its own colour only" in tab.colour_note.text()
    s.change("Debayering", stack={"colour": "auto"})
    st = stacked(app, w).stack
    for done, words in (("raw", "made with Bayer drizzle"), ("debayer", "was debayered first"), ("as recorded", "nothing to debayer")):
        st.info["colour"] = done
        tab.refresh()
        assert words in tab.colour_note.text() and ("Auto chose this" in tab.colour_note.text()) == (done != "as recorded")
    s.change("Debayering", stack={"colour": "debayer"})  # (not what this stack was made with)
    assert "interpolated from its neighbours" in tab.colour_note.text()


def test_go_through_the_frames_from_the_sharpest_to_the_worst(app, window):
    w, s = window, window.session
    w.show_tab(w.quality)
    bar, order, n = w.frames, w.quality.order, s.current.info.frames

    def shown(place):
        return pump(app, 1, lambda: w._frame_picture is not None and not bar.resting and bar.slider.value() == place
                    and f" {place + 1} of {n}" in bar.text.text())

    # not measured: only in time. The button always shows a frame, a second click does not take it away again
    assert not order.button("sharp").isEnabled()
    for _ in range(2):
        order.button("time").click()
        assert shown(n // 2) and w.frame == n // 2 and w.view.title == f"Frame {n // 2 + 1}"
    w.escape()
    assert w.frame is None and w.quality.sorted.place is None
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None) and ready(app, w)
    m = s.current.measured
    m.good, m.why, m.quality = m.good.copy(), list(m.why), np.array(m.quality, float)
    m.good[7], m.why[7], m.quality[7] = False, "clouds", np.nan
    ranked = sorted((i for i in range(n) if np.isfinite(m.quality[i])), key=lambda i: -m.quality[i])
    order.button("sharp").click()
    assert shown(0) and w.frame == ranked[0] and "the sharpest of all" in w.view.title and w.quality.sorted.place == 0
    assert bar.text.text().startswith("no. 1 of")
    w.step_frame(1)
    assert shown(1) and w.frame == ranked[1] and "sharper than" in w.view.title and w.quality.through.frame == ranked[1]
    bar.slider.setValue(n - 1)
    assert shown(n - 1) and w.frame == 7 and w.view.title == "Frame 8 · left out: clouds" and w.quality.sorted.place is None
    # a click in the graph of the time finds its place in this order
    w.quality.through.picked.emit(ranked[5])
    assert shown(5) and w.frame == ranked[5]
    # back in time: the same frame, at its own place
    order.button("time").click()
    assert shown(ranked[5]) and w.frame == ranked[5] and bar.text.text().startswith("frame ")
    # without a frame in the picture the slider says how it goes, on the other tabs too
    order.button("sharp").click()
    assert pump(app, 1, lambda: w.frame == ranked[0])
    w.escape()
    w.show_tab(w.align)
    assert bar.resting and bar.text.text() == f"{n} frames, sharpest first"
    # another recording that is not measured: in time, and as soon as it is measured in the order that was chosen
    s.show(s.order[1])
    w.show_tab(w.quality)
    assert w.frame_order() == "time" == order.value() and bar.text.text() == f"{s.current.info.frames} frames"
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None) and ready(app, w)
    assert w.frame_order() == "sharp" == order.value()


def test_look_at_the_frames_in_which_the_light_jumped(app, window):
    w, s = window, window.session
    w.show_tab(w.quality)
    q, bar = w.quality, w.frames
    s.measure()
    assert pump(app, 1, lambda: s.current.measured is not None) and ready(app, w)
    s.current.measured.crossed = {}
    q.refresh()
    assert not q.crossed.isVisibleTo(q)
    s.current.measured.crossed = {21: (10.0, 20.0, 40.0, 50.0), 5: (0.0, 0.0, 30.0, 30.0)}
    q.refresh()
    assert q.crossed.isVisibleTo(q) and "In 2 frames the light jumped" in q.crossed.text() and "Look at them" in q.crossed.text()
    q.crossed.linkActivated.emit("look")
    assert pump(app, 1, lambda: w._frame_picture is not None) and w.frame == 5 and bar.text.text().startswith("no. 1 of 2")
    assert w.view.title == "Frame 6 · the light jumped inside the mark" and q.order.value() is None
    [box] = w.view.marks.seams
    assert box.min() == -0.5 and box.max() == 29.5 and w.view.marks.legend
    w.step_frame(1)
    assert pump(app, 1, lambda: w.frame == 21 and "no. 2 of 2" in bar.text.text()) and w.view.marks.seams[0].max() == 49.5
    w.step_frame(1)  # (there is no more)
    assert w.frame == 21
    # a frame that is not one of them: through all of them again, by the time
    w.show_frame(9)
    assert pump(app, 1, lambda: w.frame == 9 and bar.text.text().startswith("frame 10 of")) and q.order.value() == "time"
    assert pump(app, 1, lambda: not w.view.marks.seams)
    # back to the picture: the slider has all frames again
    q.crossed.linkActivated.emit("look")
    assert pump(app, 1, lambda: w.frame == 5)
    w.escape()
    assert w.frame is None and w.frame_order() == "time" == q.order.value()
    assert bar.text.text() == f"{s.current.info.frames} frames"


def test_the_mosaic_tab_is_grey_for_a_planet(app, window):
    from planetary_stacker.gui.widgets import Card
    w, s = window, window.session
    w.show_tab(w.mosaic)
    tab = w.mosaic
    boxes = (tab.show_them, tab.show_seams, tab.even, tab.seams, tab.place, tab.north, tab.go)

    def off():
        cards = [c.isEnabled() for c in tab.findChildren(Card)]
        assert len(cards) == 5 and len(set(cards)) == 1
        assert tab.no_need.isVisibleTo(tab) != cards[0] and tab.tiles.isVisibleTo(tab) == cards[0]
        return not cards[0]

    assert s.current.object == "jupiter" and off() and not any(b.isEnabled() for b in boxes)
    assert "Jupiter" in tab.no_need.text() and "needs no mosaic" in tab.no_need.text()
    s.choose(s.order[:3])  # (several recordings of a planet are no tiles either)
    pump(app, 0.2)
    assert off() and not tab.go.isEnabled()
    # the Moon, the Sun, and what nobody knows: as before
    for body in ("moon", "sun", None):
        for p in s.pieces.values():
            p.object = body
        tab.refresh()
        assert not off() and all(b.isEnabled() for b in boxes), body
        assert tab.top.sizeHint().height() == 0, "no room is left for a line that is not there"
    # a mosaic that is there can be shown again, whatever is in the picture
    for p in s.pieces.values():
        p.object = "jupiter"
    tab.refresh()
    assert off()
    s.current.kind = "mosaic"
    tab.refresh()
    assert not off()
    s.current.kind = "recording"

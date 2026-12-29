"""A possible impact in the window: the alert with its animation, the way to its frames, the settings, and the Batch tab."""
import os
import shutil
import threading
import types

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402

from planetary_stacker.core import impact  # noqa: E402
from planetary_stacker.night.state import FILE  # noqa: E402

pump, make, ready = tools.pump, tools.make, tools.ready
app, master, night = tools.app, tools.master, tools.night  # (fixtures)


def event(**more) -> dict:
    return {"frame": 20, "first": 15, "last": 26, "time": 1.798e9, "seconds": 1.1, "x": 60.0, "y": 50.0, "dx": 8.0, "dy": -6.0,
            "peak": 0.2, "size": 3.0, "sigma": 20.0, **more}


@pytest.fixture
def hit(monkeypatch):
    """Every recording that is measured has one, as if it had been seen in its frames."""
    monkeypatch.setattr(impact, "LOOK", True)
    monkeypatch.setattr(impact, "find", lambda *_a, **_k: [event()])


@pytest.fixture
def window(app, night, hit):
    w = make(app, measure_at_once=False)
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    yield w
    tools.gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


def test_the_alert_comes_by_itself_once_and_leads_to_the_frames(app, window, night):
    w, s = window, window.session
    before = sorted(f.name for f in night.rglob("*"))
    s.measure()
    assert pump(app, 1, lambda: w._impact is not None and w._impact.isVisible() and ready(app, w)), w.log.toPlainText()
    v = w._impact
    assert "Possible impact at" in v.head.text() and "satellite" in v.head.text() and "What to do now" in v.head.text()
    assert v.player.isVisibleTo(v.view) and len(v.player.pictures) > 20 and "Possible impact" in v.windowTitle()
    assert w.log.toPlainText().count("Possible impact") == 1
    assert sorted(f.name for f in night.rglob("*")) == before  # (only looked at: nothing is written beside the recordings)
    # the link in the text opens the guide where it says what to do
    v.head.linkActivated.emit("guide")
    assert pump(app, 1, lambda: w._help is not None and w._help.isVisible())
    w._help.close()
    # its frames, with the place marked
    v.work_b.click()
    assert not v.isVisible() and w.tab is w.quality
    assert pump(app, 1, lambda: w._frame_picture is not None and w.view.marks.seams)
    first = min(s.current.measured.lit)
    assert w.frame == first and w.frame_order() == "lit" and w.frames.text.text().startswith("no. 1 of 22")
    assert "possible impact" in w.view.title and w.view.marks.legend[0][2] == "Possible impact"
    # the Quality tab keeps saying it, and plays it again
    q = w.quality
    assert q.impact.isVisibleTo(q) and "Possible impact" in q.impact.text()
    s.measure()
    assert pump(app, 1, lambda: ready(app, w)) and not v.isVisible()  # (measured again: it was told before)
    q.impact.linkActivated.emit("play")
    assert pump(app, 1, lambda: v.isVisible() and ready(app, w))


def test_the_alert_comes_also_when_another_recording_was_chosen_meanwhile(app, window, monkeypatch):
    from planetary_stacker.gui import backend
    go, film = threading.Event(), backend.impact_film

    def slow(*a):
        while not go.wait(0.01):
            a[-1].step(0.1)  # (this is where it could be stopped)
        return film(*a)

    monkeypatch.setattr(backend, "impact_film", slow)
    w, s = window, window.session
    p = s.current
    s.measure()
    assert pump(app, 1, lambda: w._impact is not None)
    s.show(next(k for k in s.pieces if k != p.key))
    w.singles.forget()
    pump(app, 0.1)
    go.set()
    assert pump(app, 1, w._impact.isVisible) and ready(app, w)
    w._impact.work_b.click()
    assert s.current is p and pump(app, 1, lambda: w._frame_picture is not None)


def test_the_stack_has_the_animation_beside_it(app, window, night):
    w = window
    w.run_this()
    assert pump(app, 1, lambda: w.session.current.after is not None and ready(app, w), 120), w.log.toPlainText()
    films = list((night / "stacked").glob("*-impact-*.webp"))
    assert len(films) == 1 and w._impact.isVisible() and str(w._impact.file()) == str(films[0])


def test_its_time_goes_with_a_time_that_is_typed_in(app, window):
    w, s = window, window.session
    p = s.current
    s.measure()
    assert pump(app, 1, lambda: p.measured is not None and ready(app, w))
    at, first, mid = p.measured.impacts[0]["time"], p.times[0], p.time
    w.set_time([p], "2026-12-26 21:00:30")
    assert ready(app, w)
    moved = p.time - mid
    assert abs(moved) > 60 and abs(p.measured.impacts[0]["time"] - at - moved) < 0.01 and abs(p.times[0] - first - moved) < 0.01
    w.run_this()
    assert pump(app, 1, lambda: p.stack is not None and ready(app, w), 120), w.log.toPlainText()
    assert abs(p.stack.info["impacts"][0]["time"] - p.times[20]) < 0.01
    w.set_time([p], "2026-12-26 22:00:30")
    assert ready(app, w) and abs(p.stack.info["impacts"][0]["time"] - p.times[20]) < 0.01


def test_the_batch_tells_it_shows_it_and_remembers_it(app, window, night):
    w = window
    w.run_night()
    assert pump(app, 1, lambda: any("possible impact" in str(i[1]) for i in w.batch_view.finished.items) and ready(app, w), 180), \
        w.log.toPlainText()
    item = next(i for i in w.batch_view.finished.items if i[3] == "impact")
    assert item[0].endswith(".webp") and "-impact-" in item[0]
    assert w._impact.isVisible() and "Possible impact" in w.log.toPlainText()
    page = next((night / "stacked").glob("night-*.html")).read_text(encoding="utf-8")
    assert "Possible impact" in page and "data:image/webp" in page
    assert '"impacts"' in (night / "stacked" / FILE).read_text(encoding="utf-8")
    # opened again: it is still there, and does not come up a second time
    w._impact.close()
    v = make(app, measure_at_once=False)
    try:
        v.open_paths([str(night)])
        v.show_tab(v.batch)
        assert pump(app, 1, lambda: any(i[3] == "impact" for i in v.batch_view.finished.items) and ready(app, v), 20)
        assert v._impact is None
    finally:
        tools.gone(app, v)


def test_the_setting_switches_the_search_off(app, window, monkeypatch):
    from planetary_stacker.gui.settings_dialog import SettingsDialog
    w = window

    def ok(d) -> bool:
        d.boxes["look_for_impacts"].setChecked(not d.boxes["look_for_impacts"].isChecked())
        d.accept()
        return True

    monkeypatch.setattr(SettingsDialog, "exec", ok)
    assert w.settings.look_for_impacts and impact.LOOK
    w.show_settings()
    assert not w.settings.look_for_impacts and not impact.LOOK
    w.session.measure()
    assert pump(app, 1, lambda: w.session.current.measured is not None and ready(app, w))
    assert w._impact is None and not w.quality.impact.isVisibleTo(w.quality) and not w.session.current.measured.lit
    w.show_settings()
    assert w.settings.look_for_impacts and impact.LOOK


def test_a_failed_animation_is_told_and_the_frames_are_still_there(app, window, monkeypatch):
    from planetary_stacker.gui import backend

    def bad(*_a, **_k):
        raise OSError("The disk is full")

    monkeypatch.setattr(backend, "impact_film", bad)
    w = window
    w.session.measure()
    assert pump(app, 1, lambda: "could not be made" in w.log.toPlainText())
    assert ready(app, w) and w.quality.impact.isVisibleTo(w.quality)
    w.quality.impact.linkActivated.emit("look")
    assert pump(app, 1, lambda: w._frame_picture is not None) and w.frame in w.session.current.measured.lit


def test_frames_beside_the_mark_are_not_called_crossed(app, window):
    m = window.session
    m.measure()
    assert pump(app, 1, lambda: m.current.measured is not None and ready(app, window))
    lit = m.current.measured.lit
    assert set(range(15, 27)) <= set(lit) and not set(lit) & set(m.current.measured.crossed)
    wide = np.array([[b[2] - b[0], b[3] - b[1]] for b in lit.values()])
    assert np.allclose(wide, 16)  # (the mark goes with the planet, and keeps its size)


def test_an_impact_of_a_folder_that_was_closed_is_told_in_the_log_only(app, window, night, tmp_path, monkeypatch):
    from planetary_stacker.gui import backend
    w, s, other, go, film = window, window.session, tmp_path / "another night", threading.Event(), backend.impact_film
    shutil.copytree(night, other)
    p = s.current
    monkeypatch.setattr(backend, "impact_film", lambda *a: go.wait(30) and film(*a))
    s.measure()
    assert pump(app, 1, lambda: w._impact is not None)
    w.open_paths([str(other)])
    assert pump(app, 1, lambda: s.opened == [str(other)] and s.current is not None)
    chosen, tab = s.current_key, w.tab
    go.set()
    assert pump(app, 1, lambda: f"impact in {p.path.name}: " in w.log.toPlainText()) and ready(app, w)
    assert "until this program is closed" in w.log.toPlainText() and not w._impact.isVisible()

    # the window that is open already does not lead to a recording of another folder
    s.measure()
    assert pump(app, 1, lambda: w._impact.isVisible() and ready(app, w)) and w._impact.work_b.isEnabled()
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: s.opened == [str(night)] and ready(app, w)) and not w._impact.work_b.isEnabled()
    now = s.current_key
    w.show_impact_frames(chosen)
    assert s.current_key == now and w.tab is tab
    w.open_paths([str(other)])
    assert pump(app, 1, lambda: s.opened == [str(other)] and ready(app, w)) and w._impact.work_b.isEnabled()


def test_the_batch_of_a_closed_folder_says_where_the_animation_is(app, window, tmp_path):
    from planetary_stacker.night.batch import Event
    from planetary_stacker.night.plan import Piece
    w, film = window, tmp_path / "2130-impact-213012.webp"
    p = Piece("picture", "Jupiter 21:30", [types.SimpleNamespace(path=tmp_path / "2130.ser")], tmp_path, "2130", (),
              files={"impact": film}, impacts=[event()])
    w.session._night_event(Event("done", "Jupiter 21:30", p))
    pump(app, 0.1)
    assert f"in 2130.ser: {film}" in w.log.toPlainText() and w._impact is None


def test_the_window_about_an_impact_and_the_popup_open_at_the_same_time(app, window, tmp_path, monkeypatch):
    from planetary_stacker.animate.save import save_animation
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.viewer import Viewer
    w, go, film = window, threading.Event(), backend.open_film
    monkeypatch.setattr(backend, "open_film", lambda *a: go.wait(30) and film(*a))
    small = save_animation(tmp_path / "film.webp", [np.full((40, 60, 3), 90 * k, np.uint8) for k in range(1, 3)], [(0, 1), (1, 1)])
    w.session.measure()
    assert pump(app, 1, lambda: w._impact is not None and w._impact.isVisible())
    popup = Viewer(w)
    popup.look_at([(str(small), "animation")], str(small))
    go.set()
    assert pump(app, 1, lambda: popup.film is not None and w._impact.film is not None)
    popup.close()

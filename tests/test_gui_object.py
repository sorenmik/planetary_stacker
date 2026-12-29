"""The Object view at the top right of the picture: there with every picture whose time is known, folded and opened, and never in
the way of the picture."""
import os
import threading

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
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview", "ahead")]


def drawn(app, w):
    v = w.object_view
    return pump(app, 1, lambda: v.sky is not None and v.drawn == v.sky and v.isVisible())


def test_it_shows_what_is_in_the_picture(app, window):
    from planetary_stacker.gui.backend import hm
    w, v, s = window, window.object_view, window.session
    assert drawn(app, w) and v.canvas.pixmap is not None and v.canvas.state["labels"]
    assert v.title.text() == f"▾ Jupiter · {hm(s.current.time)} UTC"
    assert "Central meridian" in v.facts.text() and "Distance" not in v.facts.text()
    # below the bar, inside the picture, and nothing of it lies on another part
    assert v.y() >= w.bar.y() + w.bar.height() and v.geometry().right() < w.view.width() and v.geometry().bottom() < w.view.height()
    assert v.canvas.geometry().bottom() < v.facts.y() and v.facts.geometry().bottom() < v.source.y()
    # another recording: its own time
    other = next(k for k in s.order if k != s.current_key)
    s.show(other)
    assert drawn(app, w) and v.title.text().endswith(f"{hm(s.pieces[other].time)} UTC")
    # stacked: turned as the outline on the stack says
    p = stacked(app, w)
    assert drawn(app, w) and v.sky.pole == round(p.stack.outline.pole_deg, 1) and v.sky.mirrored == p.stack.outline.mirrored


def test_it_is_drawn_once_for_each_moment(app, window, monkeypatch):
    from planetary_stacker.gui import object_view
    asked, draw = [], object_view.draw
    monkeypatch.setattr(object_view, "draw", lambda sky: asked.append(sky) or draw(sky))
    w = window
    assert drawn(app, w)
    asked.clear()
    for tab in (w.quality, w.stacking, w.sharpen, w.colour):
        w.show_tab(tab)
        w.redraw()
    assert ready(app, w) and not asked and w.object_view.isVisible()
    w.show_tab(w.batch)  # (no picture there)
    assert not w.object_view.isVisible() and w.object_view.sky is None


def test_nothing_is_drawn_for_a_picture_without_a_time(app, window, monkeypatch):
    from dataclasses import replace

    from planetary_stacker.gui import object_view
    w, v, go, draw = window, window.object_view, threading.Event(), object_view.draw
    assert drawn(app, w)
    monkeypatch.setattr(object_view, "draw", lambda sky: go.wait(30) and draw(sky))
    v.show_for(replace(v.sky, time=v.sky.time + 3600))
    assert pump(app, 1, lambda: v._busy is not None)
    v.show_for(replace(v.sky, time=None))  # (clicked while the one before is being drawn)
    go.set()
    assert ready(app, w) and pump(app, 1.5) and "cannot be drawn" not in w.log.toPlainText()


def test_folded_and_opened_again_and_remembered(app, window):
    w, v = window, window.object_view
    assert drawn(app, w)
    tall = v.height()
    v.title.click()
    assert v.title.text().startswith("▸ Jupiter") and not v.canvas.isVisible() and v.height() < 45 and v.fold_b.text() == "+"
    assert not w.settings.object_view_open
    w.session.show(next(k for k in w.session.order if k != w.session.current_key))
    assert ready(app, w) and v.drawn != v.sky  # (nothing is drawn for a folded one)
    v.fold_b.click()
    assert drawn(app, w) and v.canvas.isVisible() and abs(v.height() - tall) < 40 and w.settings.object_view_open
    v.details_b.click()
    assert "Distance" in v.facts.text() and v.facts.isVisible() and w.settings.object_view_details
    v.details_b.click()
    assert "Distance" not in v.facts.text()


def test_a_low_window_keeps_the_drawing(app, window):
    w, v = window, window.object_view
    assert drawn(app, w)

    def lines(high: int) -> int:
        w.resize(1100, high)
        pump(app, 0.2)
        assert v.geometry().right() < w.view.width() and v.geometry().bottom() < max(w.view.height(), 330)
        return v.facts.text().count("<tr>") if v.facts.isVisible() else 0

    few, all_of_them = lines(640), lines(1100)
    assert few <= all_of_them >= 3 and v.canvas.isVisible() and v.source.isVisible()
    v.details_b.click()  # everything: in place of the drawing, when there is no room for both
    more = lines(1600)
    assert more > all_of_them + 2 and v.canvas.isVisible()
    assert lines(700) > few and not v.canvas.isVisible()


def test_it_lies_on_no_other_part(app, window):
    w, v = window, window.object_view
    assert drawn(app, w)
    w.show_tab(w.quality)  # (this one has the slider through the frames)
    for wide, high in ((1024, 640), (1280, 720), (1280, 900), (1700, 720), (1700, 1000)):
        for night in (False, True):
            w.night_b.setChecked(night)
            w.resize(wide, high)
            pump(app, 0.2)
            mine, view = v.geometry(), w.view
            assert w.frames.isVisible() and v.isVisible()
            for other in (w.bar, w.frames, *([w.dimmer] if night else [])):
                assert not mine.intersects(other.geometry()), (wide, high, night, mine, other.geometry())
            assert mine.bottom() < view.height() - view.fontMetrics().height() - 14, "the zoom stands there"
    w.night_b.setChecked(False)


def test_the_picture_makes_room_for_it(app, window):
    w, v = window, window.object_view
    assert drawn(app, w)
    view = w.view
    h, wide = view.shape()
    w.resize(1600, 900)
    pump(app, 0.2)

    def ends() -> tuple[float, float, float]:
        s, left, _ = view._geometry()
        return s, left, left + wide * s

    s, left, right = ends()
    assert left >= 0 and (right <= v.x() or left == 0) and right <= view.width() + 0.5
    # just too narrow for both in the middle: it goes to the left, and is as large as before
    now = view.width()
    w.resize(w.width() - now + round(wide * s) + v.width() + 40, 900)
    pump(app, 0.2)
    s2, left, right = ends()
    # (as large as the height allows: in a narrow window the texts below may take one line more)
    assert s2 == pytest.approx((view.height() - view.below) / h, rel=0.01) and 0 <= left < (view.width() - wide * s2) / 2 - 20 and right <= v.x()
    at = view.to_widget(wide / 2, h / 2)
    assert view.to_picture(at) == pytest.approx((wide / 2, h / 2))
    # the line between before and after stands on the picture's middle, and reaches both edges
    view.split = 0.5
    assert view.split_x() == pytest.approx((left + right) / 2, abs=1)
    for view.split, x in ((0.0, 0), (1.0, view.width())):
        assert view.split_x() == x
    view.split = 0.5
    v.title.click()  # folded: nothing is in its way
    assert ends()[1] == pytest.approx((view.width() - wide * s2) / 2)
    v.title.click()
    view.set_zoom(300.0, view.to_widget(20, 30))  # enlarged from there: the same point stays under the pointer
    assert view.beside and view.to_picture(at) is not None


def test_what_nobody_knows_is_said(app, window):
    w, v, s = window, window.object_view, window.session
    p = s.current
    p.object = "comet"
    w.redraw()
    assert not v.isVisible()
    p.object = "mars"
    p.meta.put("time_from", "file's date", "typed in")
    w.redraw()
    assert v.isVisible() and v.title.text() == "▾ Mars" and "is not known" in v.source.text() and not v.canvas.isVisible()


def test_an_object_that_nobody_knows_is_asked_for(app, master, tmp_path):
    import shutil
    place = tmp_path / "some recordings"
    place.mkdir()
    shutil.copy(next(master.glob("*.ser")), place / "first.ser")
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(place)])
        assert pump(app, 1, lambda: w.session.current is not None and w.session.current.peek is not None and w.work.idle())
        v, p = w.object_view, w.session.current
        assert p.object is None and w.log.toPlainText().count("What was recorded is not known: choose it") == 1
        assert v.isVisible() and v.title.text() == "▾ Object not known" and "This is …" in v.source.text()
        assert not v.canvas.isVisible()
        w._set_object("jupiter")
        assert "Jupiter" in v.title.text() and "This is …" not in v.source.text()
        p.object = None
        p.meta.put("target", "ISS", "file")  # (it has a name: nothing is asked)
        w.redraw()
        assert not v.isVisible()
    finally:
        tools.gone(app, w)


def test_the_setting_takes_it_away(app, window, monkeypatch):
    from planetary_stacker.gui.settings_dialog import SettingsDialog

    def ok(d) -> bool:
        d.boxes["object_view"].setChecked(not d.boxes["object_view"].isChecked())
        d.accept()
        return True

    w = window
    assert drawn(app, w)
    monkeypatch.setattr(SettingsDialog, "exec", ok)
    w.show_settings()
    assert not w.object_view.isVisible() and ready(app, w) and not w.object_view.isVisible()
    w.show_settings()
    assert drawn(app, w)


def test_an_animation_moves_it_along(app, window):
    w, v, s = window, window.object_view, window.session
    s.choose(list(s.order)[:3]) if hasattr(s, "choose") else w.timeline.select_all()
    w.show_tab(w.animate)
    w.animate.make()
    assert pump(app, 1, lambda: s.film is not None, 120), w.log.toPlainText()
    w.player.pause() if hasattr(w.player, "pause") else w.player.stop()
    for i in (0, len(s.film.pictures) - 1):
        w._film_picture(i) if w.player.i == i else w.player.go(i)
        assert drawn(app, w) and 0 <= s.film.times[i] - v.sky.time < 10
        assert v.sky.pole is not None and v.sky.sure


def test_it_says_the_same_minute_as_the_title(app, window):
    from planetary_stacker.gui.backend import hm
    w, p = window, window.session.current
    w.session.set_time([p], 1705601398.0)  # 18:09:58
    w.redraw()
    assert hm(p.time) == "18:09" and "18:09 UTC" in w.view.title and w.object_view.title.text().endswith("18:09 UTC")


def test_a_drawing_that_fails_is_told_once(app, night, monkeypatch):
    from planetary_stacker.gui import object_view

    def bad(_sky):
        raise ValueError("no ephemeris")

    monkeypatch.setattr(object_view, "draw", bad)
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(night)])
        assert pump(app, 1, lambda: "The Object view cannot be drawn" in w.log.toPlainText())
        w.redraw(), w.redraw()
        assert ready(app, w) and w.log.toPlainText().count("The Object view cannot be drawn") == 1
        assert w.view.has_picture()
    finally:
        tools.gone(app, w)

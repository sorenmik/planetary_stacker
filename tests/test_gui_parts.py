"""The window's own pieces, one at a time: background work, timeline, graphs, picture, player, six versions."""
import os
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from planetary_stacker.gui.work import PlainError, Work, plain  # noqa: E402
from planetary_stacker.model import Outline  # noqa: E402

LEFT, NO, CTRL, SHIFT = (Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier,
                         Qt.KeyboardModifier.ShiftModifier)


@pytest.fixture
def app():
    from planetary_stacker.gui.app import make_app
    return make_app()


def pump(app, seconds, until=None, patience=30):
    """Let the window work for `seconds`, or until it is so: then for as long as a busy computer may need."""
    end = time.monotonic() + (seconds if until is None else max(seconds, patience))
    while time.monotonic() < end and not (until is not None and until()):
        app.processEvents()
        time.sleep(0.005)
    return until is None or until()


@pytest.fixture
def work(app):
    w = Work()
    yield w
    w.close()
    app.processEvents()
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


# -- background work -------------------------------------------------------------------------------------


def test_work_runs_one_after_the_other_away_from_the_window(app, work):
    got, where = [], []
    for k in range(3):
        work.start(f"job {k}", lambda job, k=k: (where.append(threading.current_thread().name), k * k)[1], got.append)
    assert pump(app, 1, lambda: len(got) == 3)
    assert got == [0, 1, 4] and set(where) == {"work"} and pump(app, 1, work.idle)


def test_progress_and_time_left(app, work):
    go = threading.Event()

    def run(job):
        job.step(0.5, "Half way")
        go.wait(20)

    t = work.start("Stacking", run)
    assert pump(app, 1, lambda: t.at == 0.5)
    assert t.text == "Half way" and work.now() is t and t.time_left() is None  # (too early to say)
    t.began -= 10
    assert 9 < t.time_left() < 12
    # quick at first, then slow: what counts is the pace of late
    now = time.monotonic()
    t.began, t.at, t.way = now - 100, 0.35, [(now - 99, 0.2), (now - 95, 0.3), (now - 50, 0.325), (now - 2, 0.35)]
    assert 1200 < t.time_left() < 1400
    go.set()
    assert pump(app, 1, work.idle) and t.state == "done" and work.now() is None


def test_stop_at_any_moment(app, work):
    ended, done = [], []

    def run(job):
        while True:
            job.step(0.1)
            time.sleep(0.005)

    a = work.start("long", run, done.append, ended=lambda: ended.append("a"))
    b = work.start("next", lambda job: 1, done.append, ended=lambda: ended.append("b"))
    assert pump(app, 1, lambda: a.state == "running")
    began = time.monotonic()
    work.stop()
    assert pump(app, 1, lambda: len(ended) == 2)
    assert time.monotonic() - began < 2 and a.state == b.state == "stopped" and not done


def test_a_path_is_cut_in_its_middle(app):
    from PySide6.QtCore import Qt

    from planetary_stacker.gui.widgets import small
    lab = small()
    lab.cut = Qt.TextElideMode.ElideMiddle
    lab.resize(140, 20)
    lab.setText("D:/recordings/planets/2026/December/Jupiter/stacked")
    assert lab.text().startswith("D:") and lab.text().endswith("ed") and "…" in lab.text()
    assert lab.toolTip() == lab.fullText()


def test_the_newest_preview_wins(app, work):
    """Dragging a slider: what is not begun yet is forgotten, only the last value is worked out."""
    go, ran, got = threading.Event(), [], []

    def run(k):
        def inside(job):
            ran.append(k)
            if k == 0:
                go.wait(20)
            return k
        return inside

    work.preview("finish", run(0), got.append, patience_s=60)
    assert pump(app, 1, lambda: ran == [0])
    for k in range(1, 30):
        work.preview("finish", run(k), got.append, patience_s=60)
    go.set()
    assert pump(app, 1, work.idle) and got == [0, 29]  # (idle: the results are here too)
    assert ran == [0, 29]


def test_errors_are_told_in_words(app, work):
    said = []

    def bad(job):
        raise PlainError("The file is empty. Record it again.")

    def broken(job):
        return 1 / 0

    work.start("Stacking 06:21", bad, failed=said.append)
    work.start("Stacking 06:22", broken, failed=said.append)
    assert pump(app, 1, lambda: len(said) == 2)
    assert said[0] == "Stacking 06:21: The file is empty. Record it again."
    assert "inside the program" in said[1] and "Report a problem" in said[1]
    assert "disk is full" in plain(OSError(28, "No space")) and "memory" in plain(MemoryError())
    assert pump(app, 1, work.idle)  # (it goes on after an error)


def test_which_errors_are_words_for_the_user():
    """A sentence that this program raises is shown as it is; what Python or a library says is not."""
    from planetary_stacker.animate.make import AnimationSettings
    from planetary_stacker.gui.work import raised_by_us

    def of(run) -> bool:
        try:
            run()
        except ValueError as e:
            return raised_by_us(e)
        raise AssertionError("no error")
    assert of(AnimationSettings(fps=0).check)
    assert not of(lambda: np.zeros(3) + np.zeros(4)) and not of(lambda: float("x"))


# -- timeline --------------------------------------------------------------------------------------------


@pytest.fixture
def line(app):
    from planetary_stacker.gui.timeline import Block, Timeline
    t = Timeline()
    t.resize(900, t.sizeHint().height())
    t.set_blocks([Block(f"r{k}", 1000.0 + 240 * k, 1060.0 + 240 * k, 1.0 + 0.1 * k, 20.0 + k, "done" if k < 3 else "waiting",
                        "clouds" if k == 6 else "", f"recording {k}", (f"seeing {k}",)) for k in range(9)])
    t.show()
    yield t
    t.close()


def middle(line, key) -> QPoint:
    return line.rect_of(line.block(key)).center().toPoint()


def test_timeline_click_ctrl_shift_and_drag(app, line):
    shown, chosen = [], []
    line.current_changed.connect(shown.append)
    line.chosen_changed.connect(chosen.append)
    QTest.mouseClick(line, LEFT, NO, middle(line, "r2"))
    assert line.current == "r2" and shown[-1] == "r2"
    QTest.mouseClick(line, LEFT, CTRL, middle(line, "r5"))
    assert set(chosen[-1]) >= {"r2", "r5"}
    QTest.mouseClick(line, LEFT, NO, middle(line, "r1"))
    QTest.mouseClick(line, LEFT, SHIFT, middle(line, "r4"))
    assert chosen[-1] == ["r1", "r2", "r3", "r4"]
    # drag over several
    a, b = middle(line, "r5"), middle(line, "r7")
    QTest.mousePress(line, LEFT, NO, a - QPoint(20, 0))
    for x in range(a.x(), b.x() + 10, 7):
        QTest.mouseMove(line, QPoint(x, a.y()))
        app.processEvents()
    QTest.mouseRelease(line, LEFT, NO, b + QPoint(10, 0))
    assert chosen[-1] == ["r5", "r6", "r7"]


def test_timeline_by_keyboard(app, line):
    line.show_current("r3")
    QTest.keyClick(line, Qt.Key.Key_Right)
    assert line.current == "r4"
    QTest.keyClick(line, Qt.Key.Key_Left)
    QTest.keyClick(line, Qt.Key.Key_Left)
    assert line.current == "r2"
    QTest.keyClick(line, Qt.Key.Key_End)
    assert line.current == "r8"
    line.show_current("r2")
    QTest.keyClick(line, Qt.Key.Key_Right, SHIFT)
    assert set(line.chosen) == {"r2", "r3"}
    QTest.keyClick(line, Qt.Key.Key_Escape)
    assert not line.chosen


def test_timeline_colours_tips_and_pictures(app, line):
    assert line.block("r6").shown_state == "problem" and line.block("r0").shown_state == "done"
    tip = line.tip_for(line.block("r6"))
    assert "recording 6" in tip and "clouds" in tip and "seeing 6" in tip
    img = line.grab().toImage()
    green = img.pixelColor(line.rect_of(line.block("r0")).center().toPoint())
    red = img.pixelColor(line.rect_of(line.block("r6")).center().toPoint())
    assert green.green() > green.red() + 40 and red.red() > red.green() + 40


def test_timeline_folds_long_breaks(app):
    from planetary_stacker.gui.timeline import Axis, Block
    some = [Block(str(k), t, t + 60) for k, t in enumerate([0, 240, 480, 30000, 30240])]
    ax = Axis(some, 0, 800)
    assert len(ax.gaps()) == 1 and ax.x(480) < ax.gaps()[0] < ax.x(30000) and ax.right <= 801
    assert ax.x(240) - ax.x(0) > 100  # (the six hours in between do not squeeze the rest)


# -- graphs ----------------------------------------------------------------------------------------------


def test_drag_the_percentage(app):
    from planetary_stacker.gui.graphs import SortedGraph
    g = SortedGraph()
    g.resize(400, g.sizeHint().height())
    g.show()
    g.set_quality(np.random.default_rng(1).random(500))
    g.set_percent(20, 20)
    moved, gone = [], []
    g.moved.connect(moved.append)
    g.let_go.connect(gone.append)
    y, x = g.height() // 2, lambda p: round(g.area().left() + g.area().width() * p)
    QTest.mousePress(g, LEFT, NO, QPoint(x(0.2), y))
    for p in np.linspace(0.2, 0.5, 8):
        QTest.mouseMove(g, QPoint(x(p), y))
    QTest.mouseRelease(g, LEFT, NO, QPoint(x(0.5), y))
    assert len(gone) == 1 and gone[0] == pytest.approx(50, abs=3) and len(moved) >= 3
    QTest.keyClick(g, Qt.Key.Key_Left)
    assert moved[-1] < gone[0]
    assert not g.grab().isNull()
    g.close()


def test_graphs_draw_with_and_without_something(app):
    from planetary_stacker.gui.graphs import DetailGraph, Histogram, TimeGraph
    t, d, h = TimeGraph(), DetailGraph(), Histogram()
    for g in (t, d, h):
        g.resize(400, g.sizeHint().height())
        assert not g.grab().isNull() and g.toolTip() and g.accessibleName()
    q = np.random.default_rng(1).random(300)
    t.set_frames(q, q > 0.5, np.ones(300, bool))
    f = np.linspace(0.02, 0.5, 40)
    d.set_curve({"period_px": list(1 / f), "agreement": list(np.exp(-f * 8)), "single": list(np.exp(-f * 12))}, 0.1, 4.0)
    plain = d.grab().toImage()
    d.set_curve({"period_px": list(1 / f), "agreement": list(np.exp(-f * 8)), "agreement_halves": list(np.exp(-f * 3)),
                 "limit_from": "blur"}, 0.1, 4.0)
    assert d.from_blur and len(d._shared) == 40 and d.grab().toImage() != plain
    d.set_curve({"period_px": list(1 / f), "agreement": list(np.exp(-f * 8)), "agreement_halves": list(np.exp(-f * 3)),
                 "limit_from": "halves"}, 0.1, 4.0)
    assert not d.from_blur and not len(d._shared)
    large = np.random.default_rng(1).random((900, 1800, 3)).astype(np.float32)
    h.set_image(large)
    bins, every = h._bins, h.every(large.shape)
    h.set_image(large[::every, ::every])
    assert every == 2 and np.array_equal(h._bins, bins)
    h.set_ends(0.1, 0.9)
    for g in (t, d, h):
        assert not g.grab().isNull()


# -- picture ---------------------------------------------------------------------------------------------


@pytest.fixture
def view(app):
    from planetary_stacker.gui.picture import PictureView
    v = PictureView()
    v.resize(600, 450)
    v.show()
    yield v
    v.close()


def grey(v, x, y) -> int:
    return v.grab().toImage().pixelColor(x, y).red()


def test_before_and_after(app, view):
    a, b = np.full((300, 400, 3), 200, np.uint8), np.full((300, 400, 3), 60, np.uint8)
    view.set_picture(a, b)
    assert view.two()
    assert grey(view, 150, 200) == pytest.approx(60, abs=3) and grey(view, 450, 200) == pytest.approx(200, abs=3)
    x = round(view.split * view.width())
    QTest.mousePress(view, LEFT, NO, QPoint(x, 225))
    for at in range(x, 101, -20):
        QTest.mouseMove(view, QPoint(at, 225))
    QTest.mouseMove(view, QPoint(100, 225))
    QTest.mouseRelease(view, LEFT, NO, QPoint(100, 225))
    assert view.split == pytest.approx(1 / 6, abs=0.02) and grey(view, 150, 200) == pytest.approx(200, abs=3)


def test_zoom_at_a_place_and_back(app, view):
    img = np.zeros((1200, 1600), np.uint8)
    img[600:, 800:] = 250
    view.set_picture(img)
    before = view.to_picture(QPointF(150, 120))
    view.step_zoom(1, QPointF(150, 120))
    after = view.to_picture(QPointF(150, 120))
    assert after == pytest.approx(before, abs=2.5)  # what is below the mouse stays there
    p = view.to_widget(*before)
    assert (p.x(), p.y()) == pytest.approx((150, 120), abs=2)
    view.set_zoom("fit")
    assert view.to_picture(QPointF(300, 225)) == pytest.approx((800, 600), abs=3)


def test_one_colour_alone(app, view):
    img = np.zeros((200, 300, 3), np.uint8)
    img[..., 0], img[..., 2] = 220, 90
    view.set_picture(img)
    c = view.grab().toImage().pixelColor(300, 200)
    assert c.red() > 200 and c.green() < 20
    view.set_channel(2)
    c = view.grab().toImage().pixelColor(300, 200)
    assert c.red() == c.green() == c.blue() == pytest.approx(90, abs=4)


def test_a_slider_can_reach_further(app):
    from planetary_stacker.gui.widgets import Slider
    s, told = Slider(0, 5, 1, "Amount", 0.05), []
    s.moved.connect(told.append)
    s.set_end(20)
    s.set(11.1)
    assert s.get() == pytest.approx(11.1) and not told
    s.set_end(5)
    assert s.get() == 5 and not told


def test_marks_are_drawn_and_can_be_clicked(app, view):
    from planetary_stacker.gui.picture import Marks, Tile
    view.set_picture(np.zeros((300, 400, 3), np.uint8))
    plain_ = view.grab().toImage()
    hit = []
    view.tile_clicked.connect(hit.append)
    square = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    view.set_marks(Marks(outline=Outline(200, 150, 80, 0.94, 20), axis=True,
                         tiles=[Tile(square, "7", key="seven", text="Tile 7")],
                         km_px=0.4, seams=[square]))
    assert view.grab().toImage() != plain_
    QTest.mouseClick(view, LEFT, NO, view.to_widget(150, 150).toPoint())
    assert pump(app, 1, lambda: hit == ["seven"])
    view.show_marks = False
    view.update()
    assert view.grab().toImage() == plain_


def test_a_large_mosaic_moves_smoothly(app, view):
    """Only what is seen is scaled, from a smaller copy: a picture of 50 million pixels is drawn in a few milliseconds."""
    view.set_picture(np.random.default_rng(1).integers(0, 255, (7000, 7000), np.uint8))
    view.grab()
    took = []
    for k in range(6):
        view.step_zoom(1 if k < 4 else -1, QPointF(300, 200))
        a = time.perf_counter()
        view.grab()
        took.append(time.perf_counter() - a)
    assert np.median(took) < 0.12, took


# -- player and the six versions -------------------------------------------------------------------------


def test_player_there_and_back(app, view):
    from planetary_stacker.gui.player import Player
    p = Player(view)
    view.set_picture(np.zeros((300, 300), np.uint8))
    p.show_up(True)
    assert view.to_widget(150, 299.5).y() <= p.y()  # (a picture that is shown whole ends above the buttons)
    p.show_up(False)
    assert view.to_widget(150, 299.5).y() > p.y()
    p.set_pictures([np.full((20, 20), k * 20, np.uint8) for k in range(5)])
    p.end = "back"
    assert p.order() == [0, 1, 2, 3, 4, 3, 2, 1]
    p.end = "again"
    assert p.order() == [0, 1, 2, 3, 4]
    seen = []
    p.shown.connect(seen.append)
    p.set_speed(50)
    p.end = "back"
    p.go(0)
    p.play()
    assert pump(app, 1, lambda: len(seen) > 12) and p.playing()
    p.stop()
    assert seen[1:9] == [1, 2, 3, 4, 3, 2, 1, 0] and not p.playing()
    p.go(4, stop=True)
    assert p.i == 4


def test_six_versions(app):
    from planetary_stacker.gui.choose import ChooseView, Version
    v = ChooseView()
    v.resize(900, 600)
    v.show()
    rng = np.random.default_rng(1)
    v.set_versions([Version(f"number {k}", rng.integers(0, 255, (300, 320, 3), np.uint8), k, "noise as detail" if k > 3 else "",
                            k < 4)
                    for k in range(6)], 2)
    assert v.chosen == 2 and not v.grab().isNull()
    picked, taken = [], []
    v.picked.connect(picked.append)
    v.taken.connect(taken.append)
    QTest.mouseClick(v, LEFT, NO, QPoint(450, 450))  # (the middle of the lower row)
    assert v.chosen == 4 and picked[-1] == 4
    QTest.mouseDClick(v, LEFT, NO, QPoint(100, 100))
    assert taken == [0] or v.chosen == 0
    v.close()


def test_the_sliders_on_the_picture_have_no_box_of_their_own(app):
    """The theme gives every widget a black background; on the grey bar that was seen as a black box around the slider."""
    from PySide6.QtGui import QImage

    from planetary_stacker.gui.picture import PictureView
    from planetary_stacker.gui.player import FrameBar, Player, SinglesBar
    view = PictureView()
    view.resize(700, 300)
    view.show()
    frames, resting, pieces, player, empty = FrameBar(view), FrameBar(view), SinglesBar(view), Player(view), Player(view)
    for bar in (frames, resting, pieces):
        bar.begin("a", 17)
    for bar in (frames, pieces):
        bar.set_frame(8, "9 of 17")
    player.set_pictures([np.zeros((20, 20, 3), np.uint8)] * 9)
    player.go(4, stop=True)
    empty.nothing("No animation yet")
    for bar in (frames, resting, pieces, player, empty):
        bar.show_up(True)
        pump(app, 0.05)
        img, s = view.grab().toImage().convertToFormat(QImage.Format.Format_RGB32), bar.slider.geometry()
        k, at = img.width() / view.width(), bar.pos()
        x, y = at.x() + s.right() - 8, at.y() + s.y() + 2  # (inside the slider, above its line)
        inside, beside = (img.pixelColor(round(k * x), round(k * j)) for j in (y, at.y() + 3))
        line = img.pixelColor(round(k * x), round(k * (at.y() + s.y() + s.height() / 2)))
        assert abs(inside.red() - beside.red()) <= 2 and inside.red() > 15, bar
        assert line.red() - beside.red() > 20, bar  # (the part of the line that is not filled can be seen)
        bar.show_up(False)
    view.close()

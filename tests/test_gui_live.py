"""Live in the window: a recording that is written slowly by a thread, as the imager does it, is watched while it grows. And
folders of single pictures instead of recordings."""
import os
import threading
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_gui_window import app, gone, make, master, night, pump, ready, stacked  # noqa: E402, F401
from test_night_live import frames  # noqa: E402


class Imager(threading.Thread):
    """Writes a recording a little slower than it could, and gives it its name at the end."""

    def __init__(self, folder: Path, name: str = "Jupiter_later", fps: float = 60.0, most: float = 60.0) -> None:
        super().__init__(name="made-up imager", daemon=True)
        self.part, self.whole = folder / f".recording-{name}.ser.part", folder / f"{name}.ser"
        self.fps, self.most, self.enough = fps, most, threading.Event()

    def run(self) -> None:
        from planetary_imager.imaging.ser import SerWriter
        some, t0, k = frames(24), time.time(), 0
        with SerWriter(self.part, *some[0].shape[::-1], "MONO", 16) as w:
            while not self.enough.wait(1 / self.fps) and time.time() - t0 < self.most:
                w.write(some[k % len(some)], time.time())
                k += 1
        self.part.rename(self.whole)

    def end(self) -> None:
        self.enough.set()
        self.join(20)


@pytest.fixture
def window(app, night, monkeypatch):  # noqa: F811
    from planetary_stacker.gui import backend
    monkeypatch.setattr(backend, "live", partial(backend.live, every=0.3, picture_every=1.0))
    w = make(app, measure_at_once=False)
    w.open_paths([str(night)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    yield w
    gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview", "live")]


def test_a_recording_is_watched_while_it_is_made(app, window, night):  # noqa: F811
    live, was = window.live, window.session.current_key
    assert not live.on and not live.bar.isVisible()
    window.live_b.click()
    assert live.on and window.live_b.isChecked() and live.bar.isVisible() and live.folder == night
    assert pump(app, 0.5, lambda: "waiting for a recording" in live.bar.head.text()) and "Record" in window.view.empty_text
    (night / "Jupiter").mkdir()  # (in a folder below the open one, as the imager does it; its name tells the object)
    imager = Imager(night / "Jupiter")
    imager.start()
    try:
        assert pump(app, 1, lambda: live.screen is not None), window.log.toPlainText()
        assert live.words()[0].startswith("Live: ") and "frames" in live.words()[0]
        assert window.view.has_picture() and window.view.title == "Live: Jupiter" and window.timeline.isVisible()
        assert pump(app, 1, lambda: len(live.bar.curve.points) > 2)
        for tab in window.pages:  # (nothing of the recording that was open before gets in the way)
            window.show_tab(tab)
            assert live.on and (tab.stage != "picture" or window.view.title == "Live: Jupiter"), tab.title
        window.show_tab(window.quality)
    finally:
        imager.end()
    # it has ended: its block appears, and the live picture waits for the next one
    assert pump(app, 1, lambda: any("Jupiter_later" in k for k in window.session.order)), window.log.toPlainText()
    assert live.on and any("Jupiter_later" in str(b.key) for b in window.timeline.blocks)
    assert window.session.current.title == "Jupiter_later"  # (what is seen when Live is left)
    # a click on a block leaves it, also on the one that was in the picture before
    window.timeline.current_changed.emit(was)
    assert not live.on and not window.live_b.isChecked() and not live.bar.isVisible()
    assert window.session.current_key == was and window.view.title != "Live: Jupiter"


def test_live_is_left_by_its_button_by_escape_and_by_other_work(app, window, night):  # noqa: F811
    live = window.live
    window.live_b.click()
    live.bar.stop_b.click()
    assert not live.on and not window.live_b.isChecked()
    window.live_b.click()
    window.escape()
    assert not live.on
    window.live_b.click()
    window.open_paths([str(night)])
    assert not live.on and ready(app, window)
    window.live_b.click()
    stacked(app, window)
    assert not live.on and window.session.current.after is not None


def test_live_without_an_open_folder_asks_for_one(app, window, night, tmp_path):  # noqa: F811
    w = make(app, measure_at_once=False)
    try:
        w.ask_folder = lambda *_a: ""
        w.live_b.click()
        assert not w.live.on and not w.live_b.isChecked() and w.stage.currentWidget() is w.start_page
        (tmp_path / "captures").mkdir()
        w.ask_folder = lambda *_a: str(tmp_path / "captures")
        w.live_b.click()
        assert w.live.on and w.stage.currentWidget() is w.view
        assert pump(app, 0.2, lambda: w.work.idle()) and w.live.on
        assert "There are no recordings" not in w.log.toPlainText()
        imager = Imager(tmp_path / "captures", "Jupiter_first")
        imager.start()
        try:
            assert pump(app, 1, lambda: w.live.screen is not None), w.log.toPlainText()
        finally:
            imager.end()
        assert pump(app, 1, lambda: len(w.session.order) == 1), w.log.toPlainText()
        assert w.live.on
    finally:
        gone(app, w)


# --- a first look at a long recording ----------------------------------------------------------------------------------------


def test_a_preview_is_there_until_the_full_stack_is(app, window, monkeypatch):  # noqa: F811
    from planetary_stacker.gui import backend
    go_on, whole = threading.Event(), backend.stack
    monkeypatch.setattr(backend, "LOOK_FIRST_FRAMES", 1)
    monkeypatch.setattr(backend, "LOOK_FIRST_PIXELS", 1)
    monkeypatch.setattr(backend, "stack", lambda *a: (go_on.wait(60), whole(*a))[1])
    p = window.session.current
    window.show_tab(window.sharpen)
    try:
        window.run_this()
        assert pump(app, 1, lambda: p.first is not None), window.log.toPlainText()
        assert p.stack is None and window.view.title == "Preview, the full stack is being made"
        first = p.first
        assert window.view.has_picture() and first.shape == (100, 112, 3)
    finally:
        go_on.set()
    assert pump(app, 1, lambda: p.after is not None and window.work.idle()), window.log.toPlainText()
    assert p.first is None and "Preview" not in window.view.title and not np.array_equal(p.after, first)


def test_a_preview_that_goes_wrong_does_not_stop_the_stack(app, window, monkeypatch):  # noqa: F811
    from planetary_stacker.core import stacker
    from planetary_stacker.gui import backend
    monkeypatch.setattr(backend, "LOOK_FIRST_FRAMES", 1)
    monkeypatch.setattr(backend, "LOOK_FIRST_PIXELS", 1)
    monkeypatch.setattr(stacker, "preview", lambda *a, **k: 1 / 0)
    assert stacked(app, window).first is None and "⚠" not in window.log.toPlainText()


# --- folders of single pictures ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("inside", ["", "2026-12-26_221500.5 Jupiter"])
def test_a_folder_of_pictures_is_a_recording(app, tmp_path, inside):  # noqa: F811
    top = tmp_path / "Jupiter 22.15"
    folder = top / inside if inside else top
    folder.mkdir(parents=True)
    for k, a in enumerate(frames(30)):
        assert cv2.imwrite(str(folder / f"Jup_{k}.png"), a)
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(top)])
        assert pump(app, 1, lambda: w.session.current is not None and w.work.idle()), w.log.toPlainText()
        p = w.session.current
        assert p.path == folder and p.title == folder.name and p.object == "jupiter" and p.info.frames == 30
        stacked(app, w)
        assert p.project == folder.parent / "stacked" / f"{folder.name}.stacker"
        w.refresh_night()
        assert ready(app, w) and w.session.current.info.finished == [p.project], w.log.toPlainText()
    finally:
        gone(app, w)


def test_single_pictures_are_finished_stacks_of_other_programs(app, tmp_path):  # noqa: F811
    from test_animate import T0, stack_at

    from planetary_stacker.gui import backend
    files = []
    for k in range(2):
        s = stack_at(T0 + 300 * k, np.random.default_rng(k))
        files.append(str(tmp_path / f"2026-12-26-023{5 * k}_0-Jup-{k}.tif"))
        cv2.imwrite(files[-1], np.round(np.clip(s.image, 0, 1) * 65535).astype(np.uint16)[..., ::-1])
    w = make(app, measure_at_once=False)
    try:
        w.open_paths(files)
        assert pump(app, 1, lambda: len(w.session.extras) == 2 and w.session.current is not None
                    and w.session.current.after is not None), w.log.toPlainText()
        assert ready(app, w)
        said, p = w.log.toPlainText(), w.session.current
        assert "could not be tested" in said and "open the folder with the single pictures" in said
        assert p.kind == "stack" and p.object == "jupiter" and p.stack.outline is not None and p.picture.info["halves"] is False
        assert any("could not be tested" in n for n in p.notes)
        w.sharpen.refresh()
        assert "cannot be tested" in w.sharpen.about.text()
        assert backend.frames_text(p.stack) == "a finished stack"
    finally:
        gone(app, w)


def test_very_many_single_pictures_say_what_to_do(app, tmp_path):  # noqa: F811
    from planetary_stacker.gui import backend
    for k in range(backend.MOST_STACKS + 1):
        cv2.imwrite(str(tmp_path / f"{k}.png"), np.zeros((40, 40), np.uint8))
    w = make(app, measure_at_once=False)
    try:
        w.open_paths([str(p) for p in sorted(tmp_path.glob("*.png"))])
        assert ready(app, w) and "Open the folder with the single pictures" in w.log.toPlainText()
    finally:
        gone(app, w)

"""The simulated night of "Try it": what is in it, that it is made once, can be stopped and goes on, and that the program finds
in it what was put into it."""
import os
import shutil
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from planetary_stacker import tryit
from planetary_stacker.jobs import Job, Stopped


@pytest.fixture(autouse=True)
def user(monkeypatch, tmp_path):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path / "user"))


def less(frames=12, planets=(0, 1, 6)):
    """The night with few frames: all Moon tiles, some of the Jupiters, Saturn."""
    s = tryit.shots()
    jupiter = [x for x in s if x.body == "jupiter"]
    return tuple(replace(x, frames=frames) for x in s if x.body != "jupiter" or jupiter.index(x) in planets)


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """Made once for the tests that only look."""
    few = less()
    keep, tryit.shots = tryit.shots, lambda: few
    try:
        yield tryit.make_night(tmp_path_factory.mktemp("try"), workers=4), few
    finally:
        tryit.shots = keep


def test_the_night_has_something_for_every_part_of_the_program():
    from planetary_stacker.night import judge, plan
    shots = tryit.shots()
    jupiter = [s for s in shots if s.body == "jupiter"]
    assert len(jupiter) >= plan.ANIMATE  # enough for an animation
    assert sum(s.light < 0.5 for s in jupiter) == 1
    span = plan.TOGETHER_S["jupiter"]
    assert sum(s.start < jupiter[0].start + span for s in jupiter) >= 3  # enough to derotate
    assert [s.body for s in shots].count("saturn") == 1
    tiles = [s.tile for s in shots if s.body == "moon"]
    assert len(set(tiles)) == len(tryit.moon_plan().tiles) >= 4
    assert len(tiles) == len(set(tiles)) + 1  # one was behind a cloud and is there twice
    for s in shots:
        assert s.frames >= judge.FEWEST.get(s.body, judge.FEWEST_PLANET)
    order = sorted(shots, key=lambda s: s.start)
    assert all(b.start > a.time(a.frames) for a, b in zip(order, order[1:]))  # one telescope: one after the other
    assert sum(s.bytes for s in shots) / 1e6 == pytest.approx(tryit.SIZE_MB, rel=0.04)  # (the button tells it)
    assert (len(set(tiles)), len(jupiter)) == (tryit.TILES, tryit.JUPITERS)


def test_the_files_are_like_the_imagers(night):
    from planetary_stacker.io.recording import open_recording
    root, shots = night
    assert root.name == tryit.NAME
    for s in shots:
        path = s.path(root)
        assert path.stat().st_size == s.bytes
        text = path.with_suffix(".txt").read_text(encoding="utf-8")
        for line in (f"Object={s.body}", f"Frames={s.frames}", "NorthFrom=calibration", "Mirrored=False", "Seeing_arcsec=",
                     "Software=Planetary Imager"):
            assert line in text
        with open_recording(path) as rec:
            assert len(rec) == s.frames
            assert rec.raw(0).shape[:2] == s.size[::-1]
            assert rec.meta.get_value("scale") == pytest.approx(s.scope.scale, rel=1e-3)
            assert rec.meta.get_value("object") == s.body
    assert not (root / tryit.WORK).exists()
    assert "simulated" in (root / tryit.README).read_text(encoding="utf-8")


def test_the_program_finds_what_was_put_in(night):
    from planetary_stacker.night.scan import scan_folder
    root, shots = night
    found = scan_folder(root)
    assert len(found.recordings) == len(shots)
    clouded = {s.path(root) for s in shots if s.light < 0.5}
    assert {i.path for i in found.recordings if i.has("clouds")} == clouded
    mosaic, = found.mosaics
    assert len(mosaic.tiles) == len(tryit.moon_plan().tiles)


def test_the_planets_are_where_the_file_says(night):
    """North, the scale and the time in the files fit the picture: the outline worked out from them lies on the planet."""
    from planetary_stacker.geometry.planet import outline_for
    from planetary_stacker.io.recording import open_recording
    root, shots = night
    s = next(s for s in shots if s.body == "jupiter" and s.light == 1)
    with open_recording(s.path(root)) as rec:
        a = rec.raw(5)[1::2, 0::2].astype(float) - tryit.BLACK
    h, w = a.shape
    y, x = np.mgrid[:h, :w]
    o = outline_for("jupiter", s.middle, s.scope.scale * 2, tryit.camera_turn("jupiter"))
    on = a > 0.12 * np.percentile(a, 95)
    assert np.sqrt(on.sum() / np.pi / o.ratio) == pytest.approx(o.radius, rel=0.05)
    # its long side lies across the pole's direction
    pole = np.radians(o.pole_deg)
    along = (x - x[on].mean()) * np.sin(pole) - (y - y[on].mean()) * np.cos(pole)
    across = (x - x[on].mean()) * np.cos(pole) + (y - y[on].mean()) * np.sin(pole)
    assert along[on].std() / across[on].std() == pytest.approx(o.ratio, abs=0.03)


def test_it_is_made_once_and_only_what_is_missing(monkeypatch, tmp_path):
    few = less(4, planets=(0, 6))
    monkeypatch.setattr(tryit, "shots", lambda: few)
    assert not tryit.ready(tmp_path)
    root = tryit.make_night(tmp_path, workers=4)
    assert tryit.ready(tmp_path) and root == tryit.night_folder(tmp_path)
    mine = root / "Jupiter" / "a note of mine.txt"
    mine.write_text("keep")
    files = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    gone = few[-1].path(root)
    gone.unlink()
    assert not tryit.ready(tmp_path)
    tryit.make_night(tmp_path, workers=4)
    assert tryit.ready(tmp_path)
    for p, (when, what) in files.items():
        assert p.read_bytes() == what, p  # (made again from the same numbers: the same recording)
        if p.stem != gone.stem:
            assert p.stat().st_mtime_ns == when


def test_stop_and_go_on(monkeypatch, tmp_path):
    few = less(60, planets=(0, 1))
    monkeypatch.setattr(tryit, "shots", lambda: few)
    job = Job()

    def stop_when_one_is_there():
        while not any(s.there(tryit.night_folder(tmp_path)) for s in few):
            time.sleep(0.01)
        job.stop()
    watcher = threading.Thread(target=stop_when_one_is_there)
    watcher.start()
    with pytest.raises(Stopped):
        tryit.make_night(tmp_path, job, workers=2)
    watcher.join()
    root = tryit.night_folder(tmp_path)
    left = [p for p in root.rglob("*") if p.is_file()]
    assert not (root / tryit.WORK).exists() and not any("part" in p.name for p in left)
    done = [s for s in few if s.there(root)]
    assert 0 < len(done) < len(few) and len([p for p in left if p.suffix == ".ser"]) == len(done)
    assert not tryit.ready(tmp_path)
    tryit.make_night(tmp_path, workers=4)
    assert tryit.ready(tmp_path)


def test_progress_goes_up_and_says_what_is_made(monkeypatch, tmp_path):
    few = less(20, planets=(0,))
    monkeypatch.setattr(tryit, "shots", lambda: few)
    seen = []
    tryit.make_night(tmp_path, Job(lambda at, text: seen.append((at, text))), workers=2)
    assert [a for a, _ in seen] == sorted(a for a, _ in seen) and seen[-1][0] == 1.0
    assert any("the Moon" in t for _, t in seen)


def test_no_room_and_no_folder_are_said_in_plain_words(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: type("Free", (), {"free": 5e6})())
    with pytest.raises(OSError, match="needs .* MB, and there are only 5 MB free"):
        tryit.make_night(tmp_path)
    (tmp_path / "a file").write_text("x")
    with pytest.raises(OSError, match="cannot be made"):
        tryit.make_night(tmp_path / "a file")


def test_it_goes_where_the_settings_are(tmp_path):
    assert tryit.night_folder() == tmp_path / "user" / tryit.NAME
    assert tryit.night_folder(tmp_path / "x") == tmp_path / "x" / tryit.NAME


def test_without_the_maps_of_the_moon(monkeypatch):
    """The made-up Moon of the imager's simulator stands in; it is lit from the same side."""
    from planetary_stacker.mosaic import moonmap
    tryit._moon.forget()
    monkeypatch.setattr(moonmap, "moon_maps", lambda: None)
    try:
        img, x, y = tryit._moon()
    finally:
        tryit._moon.forget()
    r = tryit.moon_plan().radius_px
    h, w = img.shape
    assert img[int(y), min(w - 1, int(x + 0.6 * r))] > 0.1  # first quarter, north up: lit on the right
    assert img[int(y), max(0, int(x - 0.5 * r)):int(x - 0.2 * r)].max() < 0.05


@pytest.mark.slow
def test_stacked_with_automatic_settings_it_shows_more_than_any_frame(tmp_path):
    """The first thing people see must look good: the finished Jupiter is much closer to the drawing than the best frame."""
    import cv2

    from planetary_stacker.io.recording import open_recording
    from planetary_stacker.pipeline import process_recording
    shot = next(s for s in tryit.shots() if s.body == "jupiter")
    work = tmp_path / "w"
    tryit._make(shot, tmp_path, work, lambda *_: None)
    path = shot.path(tmp_path)
    made = process_recording(path, out_dir=tmp_path / "out")
    turned = tryit.camera_turn("jupiter")
    truth = tryit._planet(shot, shot.middle, turned)[0][..., 1]
    assert made.files and all(os.path.getsize(p) > 1000 for p in made.files.values())
    result = made.picture.image[..., 1].astype(np.float32)
    assert result.shape == truth.shape

    def alike(a):
        """How well the small clouds agree with the drawing's, wherever the planet lies in the picture."""
        fine = [cv2.GaussianBlur(i, (0, 0), 1.2) - cv2.GaussianBlur(i, (0, 0), 5) for i in (a.astype(np.float32), truth)]
        inner = fine[1][50:-50, 55:-55]
        return cv2.matchTemplate(fine[0], inner, cv2.TM_CCOEFF_NORMED).max()

    def green(raw):
        return cv2.GaussianBlur(np.where((np.add.outer(*map(np.arange, raw.shape)) % 2) == 1, raw, 0), (3, 3), 0) * 2

    with open_recording(path) as rec:
        best = max(alike(green(rec.raw(i).astype(np.float32))) for i in range(0, len(rec), 8))
    done = alike(result)
    print(f"like the drawing: the best frame {best:.3f}, finished {done:.3f}")
    assert done > 0.95 and 1 - done < (1 - best) / 4  # (1 is the drawing itself: what is still wrong is what counts)


# ------------------------------------------------------------------ the button on the start screen


@pytest.fixture
def window(monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("PLANETARY_STACKER_THREADS", "4")
    from PySide6.QtCore import QEvent

    from planetary_stacker.gui.app import make_app
    from planetary_stacker.gui.main_window import MainWindow
    from planetary_stacker.gui.settings import Settings
    app = make_app()
    w = MainWindow(Settings(check_updates=False, open_last=False, measure_at_once=False))
    w.ask_close, w.ask_unsaved = lambda _what: True, lambda _n: "discard"  # (nobody is there to answer)
    w.resize(1300, 800)
    w.show()

    def until(so, patience=60):
        end = time.monotonic() + patience
        while time.monotonic() < end and not so():
            app.processEvents()
            time.sleep(0.005)
        return so()
    w.until = until
    yield w
    w.close()
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_the_button_makes_the_night_and_opens_it(monkeypatch, window):
    few = less(6)
    monkeypatch.setattr(tryit, "shots", lambda: few)
    start = window.start
    assert start.isVisible() and str(tryit.night_folder()) in start.try_b.toolTip()
    start.try_b.click()
    assert start.try_b.text() == "■ Stop"
    assert window.until(lambda: "%" in start.try_note.text() and "simulated" in start.try_note.text())
    assert window.until(lambda: window.session.night is not None)
    assert len(window.session.night.recordings) == len(few)
    assert not start.isVisible() and start.try_b.text() == "Try it with a simulated night"
    assert str(tryit.night_folder()) in window.log.toPlainText()  # it says where


def test_the_button_stops_it(monkeypatch, window):
    from planetary_stacker.gui import start_view
    few = less(400)
    monkeypatch.setattr(tryit, "shots", lambda: few)
    start = window.start
    start.try_b.click()
    assert window.until(lambda: start._making.at > 0)
    start._began -= start_view.TWICE_S  # (a click right after the first one is a double-click, and not "Stop")
    start.try_b.click()
    assert window.until(lambda: start._making is None, 10)
    assert start.isVisible() and start.try_b.text() == "Try it with a simulated night"
    assert window.session.night is None and not (tryit.night_folder() / tryit.WORK).exists()


def test_a_full_disk_is_said_in_the_window(monkeypatch, window):
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: type("Free", (), {"free": 5e6})())
    window.start.try_b.click()
    assert window.until(lambda: "5 MB free" in window.log.toPlainText())
    assert window.start.try_b.text() == "Try it with a simulated night"


def test_the_command(tmp_path, monkeypatch, capsys):
    """`planetary-stacker try [FOLDER]` (without making a night: that is tested above)."""
    from planetary_stacker import cli
    from planetary_stacker.__main__ import main
    if "try" not in cli.COMMANDS:
        pytest.skip("the command is not in cli.py yet")
    asked = []

    def make(where=None, job=None, workers=None):
        asked.append(where)
        return tmp_path / tryit.NAME

    monkeypatch.setattr(tryit, "make_night", make)
    assert main(["try", str(tmp_path), "-q"]) == 0
    assert str(asked[0]) == str(tmp_path) and str(tmp_path / tryit.NAME) in capsys.readouterr().out
    assert main(["try", "-q"]) == 0 and asked[1] is None

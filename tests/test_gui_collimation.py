"""The collimation window: from the menu to the answer with a made-up star, what has to be typed in, and what cannot be told."""
import os
import types

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_collimation as stars  # noqa: E402
import test_gui_window as tools  # noqa: E402

from planetary_stacker.core import collimation as core  # noqa: E402

pump, make = tools.pump, tools.make
app = tools.app  # (fixture)


def write(star, path, **info) -> None:
    from planetary_imager.capture.naming import write_sidecar
    from planetary_imager.imaging.ser import SerWriter
    with SerWriter(path, star.width, star.height, star.bayer or "MONO", 8) as ser:
        for i in range(star.n):
            ser.write(star.raw(i), float(star.times[i]))
    write_sidecar(path.with_suffix(".txt"), {"Target": "Vega", "Exposure_ms": 5.0, "Gain": 200,
                                            "Software": "Planetary Imager 0.1.1", **info})


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A star out of focus with 60 nm of coma to the lower right, and one in focus of which the telescope is not known."""
    at = tmp_path_factory.mktemp("stars")
    known = {"Aperture_mm": 280, "ImageScale_arcsec_px": stars.SCALE}
    write(stars.Star(stars.light(100, 1.5, stars.arrow(60, 45), defocus=700.0, points=300)), at / "2026-12-31-2000_0-Vega.ser", **known)
    late = stars.Star(stars.light(200, 1.5, seed=2))
    late.times = late.times + 600
    write(late, at / "2026-12-31-2010_0-Vega.ser")
    return at


@pytest.fixture
def window(app, folder):
    w = make(app, measure_at_once=False)
    w.open_paths([str(folder)])
    assert pump(app, 1, lambda: w.session.current is not None and w.work.idle())
    s = w.session
    s.show(next(k for k, p in s.pieces.items() if "2000" in p.path.name))
    pump(app, 0.1)
    yield w
    tools.gone(app, w)


def entry(w):
    w._fill_gear()
    return next(a for a in w.gear_menu.actions() if a.text() == "Check the collimation…")


def test_from_the_menu_to_the_answer(app, window, folder):
    w = window
    before = sorted((f.name, f.stat().st_mtime_ns) for f in folder.iterdir())
    assert entry(w).isEnabled()
    entry(w).trigger()
    c = w._collimation
    assert c.isVisible() and "Record a bright star" in c.text.text() and c.view.arrow() is None
    assert c.aperture.value() is None and c.aperture.box.value() == 280  # (AUTO: from the recording)
    c.check_b.click()
    assert not c.check_b.isEnabled() and "Measuring" in c.text.text()
    assert pump(app, 1, lambda: c.check_b.isEnabled())
    said = c.text.text()
    assert "Out of collimation" in said and "to the upper left with the mount" in said, said
    assert stars.apart(c.view.arrow(), 225) < 10
    assert "Collimation, " in w.log.toPlainText() and "Out of collimation" in w.log.toPlainText()
    img = c.view.grab().toImage()  # the arrow is drawn: orange in the upper left, none in the lower right
    n = img.width()
    orange = [(x, y) for x in range(0, n, 2) for y in range(0, img.height(), 2)
              if (q := img.pixelColor(x, y)).red() > 200 and q.blue() < 90 and 120 < q.green() < 190]
    assert orange
    assert sorted((f.name, f.stat().st_mtime_ns) for f in folder.iterdir()) == before  # (the recordings are only read)
    # another recording has its own answer, and this one keeps its
    s = w.session
    first = s.current_key
    s.show(next(k for k in s.pieces if k != first))
    assert "Record a bright star" in c.text.text() and c.view.arrow() is None
    s.show(first)
    assert "Out of collimation" in c.text.text()


def test_what_is_not_known_is_typed_in(app, window):
    w, s = window, window.session
    s.show(next(k for k, p in s.pieces.items() if "2010" in p.path.name))
    w.show_collimation()
    c = w._collimation
    c.check_b.click()
    assert pump(app, 1, lambda: c.check_b.isEnabled())
    assert "cannot be told" in c.text.text() and "Type in its aperture" in c.text.text()
    c.aperture.box.setValue(280)
    c.scale.box.setValue(stars.SCALE)
    c.check_b.click()
    assert pump(app, 1, lambda: c.check_b.isEnabled())
    assert "In collimation" in c.text.text() and c.view.arrow() is None and c.view._img is not None
    s.show(next(k for k in s.pieces if k != s.current_key))
    assert c.aperture.value() == 280  # (the same telescope)


def test_a_star_can_be_said(app, window, monkeypatch):
    asked = []
    monkeypatch.setattr(core, "check", lambda rec, job, **typed: asked.append(typed) or stars.answer(10, unsure=4))
    window.show_collimation()
    c = window._collimation
    c.what.setCurrentIndex(c.what.findData("star"))
    c.obstruction.box.setValue(34)
    c.check_b.click()
    assert pump(app, 1, lambda: c.check_b.isEnabled())
    assert asked == [{"aperture_mm": None, "obstruction": pytest.approx(0.34), "scale": None, "body": "star"}]


def test_only_a_recording_can_be_checked(app, window):
    window.session.current.kind = "derotated"
    assert not entry(window).isEnabled()
    window.show_collimation()
    assert not window._collimation.check_b.isEnabled() and "Choose a recording" in window._collimation.text.text()


def test_the_guide_opens_where_it_tells_how(app, window):
    window.show_collimation()
    window._collimation.help_b.click()
    assert pump(app, 1, lambda: window._help is not None and window._help.isVisible())
    assert window._help.guide.view.verticalScrollBar().value() > 0


def test_every_control_has_a_tooltip(app, window):
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QPushButton
    window.show_collimation()
    some = [x for kind in (QPushButton, QComboBox, QAbstractSpinBox) for x in window._collimation.findChildren(kind)]
    assert len(some) > 8 and all(x.toolTip() for x in some)


def test_an_error_of_the_program_does_not_lock_the_window(app, window, monkeypatch):
    monkeypatch.setattr(core, "check", lambda *_a, **_k: types.SimpleNamespace().nothing)
    window.show_collimation()
    c = window._collimation
    c.check_b.click()
    assert pump(app, 1, lambda: c.check_b.isEnabled())
    assert "error inside the program" in c.text.text()

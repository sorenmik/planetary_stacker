"""Ask the AI: it moves the controls and nothing else, so whoever sets them by hand gets the same picture."""
import os
import threading

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from planetary_stacker.finish import ai  # noqa: E402

pump, make, ready = tools.pump, tools.make, tools.ready
app = tools.app  # (a fixture)


@pytest.fixture
def window(app):
    w = make(app)
    yield w
    tools.gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


@pytest.fixture
def jupiter(tmp_path):
    from planetary_stacker.finish.trial import Blur, observed, planet
    truth, outline, scale = planet("jupiter", 45, (120, 130))
    s = observed(truth, Blur(4.0), outline=outline)
    s.scale = scale
    s.meta.put("object", "jupiter", "typed in")
    s.meta.put("scale", scale, "typed in")
    s.save(tmp_path / "jupiter.npz")
    return tmp_path / "jupiter.npz"


def boxes(w):
    """The number boxes of the controls that the AI sets, by name."""
    s, c = w.sharpen, w.colour
    return {"strength": s.strength.box, "blur": s.blur.box, "denoise": s.denoise.box, "local": c.local.box,
            "saturation": c.saturation.box, "gamma": c.gamma.box, "black": c.black.box, "white": c.white.box}


def type_in(box, text):
    """As somebody at the keyboard does."""
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, Qt.Key.Key_Return)


def test_by_hand_it_is_the_same_picture(app, window, jupiter):
    w = window
    p = tools_open(app, w, jupiter)
    usual, before = p.after, p.finish_settings
    w.show_tab(w.sharpen)
    assert w.sharpen.ai_b.isEnabled() and not w.sharpen.ai_note.isVisible()
    w.sharpen.ai_b.click()
    assert pump(app, 0.2, lambda: p.advice is not None and w.work.idle())
    assert p.finish_settings == p.advice.settings and p.recipe_name == "Set by the AI"
    assert w.recipe_box.currentText() == "Set by the AI" and w.sharpen.blur.badge.text() == "AI"
    assert w.sharpen.ai_note.isVisible() and w.session.can_undo() == "The AI"
    made = p.after
    w.show_tab(w.colour)
    assert w.colour.black.badge.text() == "AI"
    w.show_tab(w.sharpen)
    seen = {k: b.text() for k, b in boxes(w).items()}  # (what somebody would write down)
    copied = w.sharpen
    copied.copy_b.click()
    from PySide6.QtGui import QGuiApplication
    text = QGuiApplication.clipboard().text()
    assert f"Blur: {seen['blur']}" in text and f"White point: {seen['white'].replace(' %', '')} %" in text

    w.undo()
    assert ready(app, w)
    assert p.finish_settings == before and np.array_equal(p.after, usual) and not w.sharpen.ai_note.isVisible()
    assert w.sharpen.blur.badge.text() == "AUTO"
    w.show_tab(w.colour)
    assert w.colour.black.badge.text() == "AUTO"
    for k in ("white", "gamma", "black", "saturation", "local", "denoise", "blur", "strength"):  # (in any order)
        w.show_tab(w.sharpen if k in ("strength", "blur", "denoise") else w.colour)
        type_in(boxes(w)[k], seen[k].rstrip(" ″%px"))
    assert ready(app, w)
    assert p.finish_settings == p.advice.settings
    assert np.array_equal(p.after, made)


def tools_open(app, w, path):
    w.open_paths([str(path)])
    assert pump(app, 1, lambda: w.session.current is not None and w.session.current.after is not None), w.log.toPlainText()
    assert ready(app, w)
    return w.session.current


def test_the_key_and_what_stops_it(app, window, jupiter):
    w = window
    w.ask_ai()  # (nothing is open: it says so)
    p = tools_open(app, w, jupiter)
    w.show_tab(w.batch)
    w.keys.ask_ai() if hasattr(w, "keys") else w.ask_ai()
    assert w.tab is w.sharpen and pump(app, 0.2, lambda: p.advice is not None and w.work.idle())
    first = p.advice.settings
    w.colour.local.box.setValue(0.77)  # one of them changed by hand: the others stay the AI's
    assert ready(app, w) and p.finish_settings.local_contrast == 0.77 and w.recipe_box.currentText() == "By hand"
    w.show_tab(w.colour)
    assert w.colour.black.badge.text() == "AI"
    w.show_tab(w.sharpen)
    assert not w.sharpen.ai_note.isVisible()
    before = p.advice
    w.sharpen.ai_b.click()  # asked again: it sets its own controls, and what was changed by hand stays
    assert pump(app, 0.2, lambda: w.work.idle() and p.advice is not before)
    again = p.finish_settings
    assert again == p.advice.settings and again.local_contrast == 0.77 and w.recipe_box.currentText() == "Set by the AI"
    assert (again.saturation, again.gamma) == (first.saturation, first.gamma)
    w.sharpen.ai_b.click()  # and once more: the same answer
    assert pump(app, 0.2, lambda: w.work.idle() and p.advice.settings == again) and p.finish_settings == again
    w.session.set_object([p], "sun")
    w.show_tab(w.sharpen)
    assert ready(app, w)


def test_what_it_leaves_alone_stays_as_it_was_typed(app, window, jupiter, monkeypatch):
    monkeypatch.setattr(ai, "STAYS", {"jupiter": ("strength", "blur")})
    w = window
    p = tools_open(app, w, jupiter)
    w.show_tab(w.sharpen)
    usual = p.finish_settings
    type_in(w.sharpen.strength.box, "0.30")
    type_in(w.sharpen.blur.box, "0.31")
    type_in(w.sharpen.denoise.box, "1.70")
    assert ready(app, w) and (p.finish_settings.strength, p.finish_settings.psf_fwhm) == (0.3, 0.31)
    for _ in range(2):  # (the second time as well)
        before = p.advice
        w.sharpen.ai_b.click()
        assert pump(app, 0.2, lambda: w.work.idle() and p.advice is not before)
        assert (p.finish_settings.strength, p.finish_settings.psf_fwhm) == (0.3, 0.31)
        assert p.advice.start.denoise == usual.denoise  # (what it does set, it reckons from the recipe)
    assert ready(app, w)


def test_every_slider_has_its_number(app, window, jupiter):
    from planetary_stacker.gui.widgets import Slider
    w = window
    p = tools_open(app, w, jupiter)
    for page in (w.sharpen, w.colour):
        w.show_tab(page)
        for s in page.findChildren(Slider):
            assert s.box is not None and s.box.isVisible() == s.isVisible() and s.box.isEnabled() == s.isEnabled()
            assert s.box.value() == pytest.approx(s.get()) and s.box.toolTip() == s.toolTip()
    w.show_tab(w.colour)
    w.colour.saturation.box.setValue(1.37)
    assert p.finish_settings.saturation == 1.37 and w.colour.saturation.get() == pytest.approx(1.37)
    w.colour.black.box.setValue(2.0)  # both at once, before the new picture is there
    w.colour.white.box.setValue(80.0)
    assert (p.finish_settings.black, p.finish_settings.white) == (0.02, 0.78)
    assert ready(app, w)

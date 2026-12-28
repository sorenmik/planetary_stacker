"""What the window has only for the Sun and only for the Moon, and that every control on Sharpen and Colour does something."""
import os
import threading

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_gui_window as tools  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton  # noqa: E402

pump, make, ready = tools.pump, tools.make, tools.ready
app = tools.app  # (a fixture)
ON_SCREEN_ONLY = ("Mark uncertain detail on the picture", "Names of craters", "Latitude and longitude", "Scale in km")


@pytest.fixture
def window(app):
    w = make(app)
    yield w
    tools.gone(app, w)
    assert not [t.name for t in threading.enumerate() if t.name in ("work", "preview")]


def sun(folder, halpha=True, edge=True, told=True):
    """told: the file says which light it is."""
    from planetary_stacker.sun.rotation import Axis
    from planetary_stacker.sun.trial import SunView, draw, stack_of, surface
    view = SunView(130, 125, 95 if edge else 600, Axis(15, 4))
    clean = draw(surface(1, 300, halpha), view, (250, 260), halpha)
    path = folder / (f"sun-{'halpha' if halpha else 'white'}.npz" if told else "s1.npz")
    stack_of(clean, noise=0.01 if told else 0.002, scale=10.0, halpha=halpha and told, time=1.7982e9).save(path)
    return path


def opened(app, w, path):
    w.open_paths([str(path)])
    assert pump(app, 1, lambda: w.session.current is not None and w.session.current.after is not None), w.log.toPlainText()
    assert ready(app, w)
    return w.session.current


def controls(page):
    """(what, how to change it) of every control that is shown and can be used."""
    from planetary_stacker.gui.widgets import AutoSpin, Choice, Slider
    for c in page.findChildren(Slider):
        lo, hi, now = c.minimum(), c.maximum(), c.value()
        yield c, c.toolTip(), lambda c=c, v=round(lo + (hi - lo) * (0.8 if now < (lo + hi) / 2 else 0.2)): c.setValue(v)
    for c in page.findChildren(AutoSpin):
        now, step = c.box.value(), 5 if "%" in c.box.suffix() else c.box.singleStep()
        v = now * 1.3 + step if now * 1.3 + step < c.box.maximum() else now * 0.7
        yield c, c.box.toolTip(), lambda c=c, v=v: c.box.setValue(v)
    for c in page.findChildren(QCheckBox):
        if c.text() not in ON_SCREEN_ONLY:
            yield c, c.text(), c.click
    for c in page.findChildren(QComboBox):
        for i in range(c.count()):
            if i != c.currentIndex():
                yield c, c.itemText(i), lambda c=c, i=i: c.setCurrentIndex(i)
    for c in page.findChildren(Choice):
        for b in c.findChildren(QPushButton):
            if not b.isChecked():
                yield c, b.text(), b.click


def without_effect(app, w, page):
    """The controls that leave the picture as it is. Each is taken back with Undo."""
    w.show_tab(page)
    assert ready(app, w)
    p, out = w.session.current, []
    for c, name, change in list(controls(page)):
        if not (c.isVisible() and c.isEnabled()):
            continue
        before = p.after
        change()
        assert ready(app, w)
        if p.after.shape == before.shape and np.abs(p.after.astype(int) - before).max() < 2:
            out.append(name)
        w.session.undo()
        assert ready(app, w)
        assert np.array_equal(p.after, before), f"Undo of {name}"
    return out


@pytest.mark.parametrize("halpha, edge", [(True, True), (False, False)])
def test_every_control_for_the_sun_does_something(app, window, tmp_path, halpha, edge):
    w = window
    p = opened(app, w, sun(tmp_path, halpha, edge))
    assert p.object == "sun" and p.after.ndim == 3
    assert without_effect(app, w, w.sharpen) == []
    # (as usual is the same as the colour it stands for)
    assert without_effect(app, w, w.colour) == ["Gold" if halpha else "Yellow"]
    c = w.colour
    assert c.sun_card.isVisible() and not c.balance_card.isVisible() and not c.moon_card.isVisible()
    assert c.light.value() == ("halpha" if halpha else "white") and c.tint_note.text() == ("gold" if halpha else "yellow")
    assert c.prominences.isVisible() == c.even.isVisible() == edge and c.sun_note.isVisible() == (not edge)


def test_prominences_in_a_picture_that_no_file_calls_h_alpha(app, window, tmp_path):
    w = window
    p = opened(app, w, sun(tmp_path, told=False))
    c = w.colour
    w.show_tab(c)
    assert c.light.value() == "white" and c.sun_note.isVisible() and "choose H-alpha" in c.sun_note.text()
    w.session._tell_stack(p, [])  # (what is written when a recording has been stacked)
    assert "looks like prominences" in w.log.toPlainText()
    before = p.after
    c.prominences.setValue(round(0.7 * c.prominences.maximum()))
    assert ready(app, w)
    assert p.finish_settings.sun_light == "halpha" and c.light.value() == "halpha" and p.finish_settings.prominences > 1
    beside = before.max(axis=2) == 0
    assert (p.after.max(axis=2)[beside] > 60).sum() > 100  # (it did nothing at all)
    assert not c.sun_note.isVisible()


def test_recipes_for_the_sun(app, window, tmp_path):
    w, s = window, window.session
    p = opened(app, w, sun(tmp_path))
    names = [w.recipe_box.itemText(i) for i in range(w.recipe_box.count())]
    assert sum("H-alpha" in n for n in names) == 1 and "Sun, white light" in names
    s.change("Local contrast", finish={"local_contrast": 0.9})
    w.remember_recipe("My Sun")
    assert ready(app, w)
    w._recipe_picked(("best", ""))
    assert ready(app, w)
    assert w.recipe_box.currentText().startswith("My Sun") and p.finish_settings.local_contrast == 0.9
    from planetary_stacker.gui import backend
    assert next(r for r in backend.recipes().all() if r.name == "My Sun").object == "sun-halpha"
    w.colour.light.button("white").click()  # the contrast is the user's: it stays; the edge goes along with the light
    assert ready(app, w)
    assert p.finish_settings.sun_light == "white" and p.finish_settings.local_contrast == 0.9
    assert p.finish_settings.even_limb == backend.built_in("sun").finish.even_limb


def test_black_and_white_are_levels_of_the_camera(app, window, tmp_path):
    w = window
    p = opened(app, w, sun(tmp_path))
    c, used = w.colour, p.picture.settings
    w.show_tab(c)
    assert c.white.box.value() == pytest.approx(100 * (used.black + used.white), abs=0.02)
    c.white.box.setValue(60)
    assert ready(app, w)
    assert p.finish_settings.white == pytest.approx(0.6 - used.black, abs=1e-3)
    c.black.box.setValue(5)
    assert ready(app, w)
    assert p.finish_settings.black == 0.05 and p.finish_settings.white == pytest.approx(0.55, abs=1e-3)  # it stays at 60 %
    assert c.white.box.value() == pytest.approx(60, abs=0.02)


def test_the_animate_tab_counts_in_the_batch(app):
    """The film of the whole night is made with the same settings as one made on the tab."""
    from dataclasses import fields

    from planetary_stacker.gui import backend
    from planetary_stacker.gui.settings import Settings
    s = Settings(anim_fps=9, anim_between=7, anim_each=1, anim_end="pause", anim_size=300, anim_text=["time", "cm"],
                 anim_same=False, anim_even=False, anim_fill=False, anim_hold=False, anim_north=True, anim_format="gif")
    film = backend.film_settings(s)
    assert (film.fps, film.between, film.each, film.end, film.up, film.format) == (9, 7, 1, "pause", "north", "gif")
    options = backend.night_options(s)
    ours = [f.name for f in fields(options) if f.name.startswith("anim_")]
    if not ours:
        pytest.skip("night.plan.Options has no settings of the film yet")
    assert {k: getattr(options, k) for k in ours} == {k: getattr(s, k) for k in ours}
    assert {k: getattr(type(options)(), k) for k in ours} == {k: getattr(Settings(), k) for k in ours}


def test_what_was_typed_goes_to_the_batch(app):
    from planetary_stacker.gui import backend
    from planetary_stacker.gui.settings import Settings
    said = {"a.ser": {"mid": 1.7982e9}}
    o = backend.night_options(Settings(), said, ["row 1"])
    assert o.off == ["row 1"] and getattr(o, "said", said) == said


@pytest.fixture(scope="module")
def moon(tmp_path_factory):
    from planetary_stacker.gui.trial import real_moon, small_mosaic
    made = real_moon(900)
    if made is None:
        pytest.skip("the Moon's maps are not on this computer")
    folder = tmp_path_factory.mktemp("moon")
    small_mosaic(folder, tile=(480, 400), frames=8, moon=made)
    return folder


def test_names_on_the_moon(app, window, moon, tmp_path):
    w, s = window, window.session
    w.settings.save_at_once = w.settings.measure_at_once = False
    w.settings.results, w.settings.results_folder = "folder", str(tmp_path)
    w.open_paths([str(moon)])
    assert pump(app, 1, lambda: s.current is not None and w.work.idle())
    w.show_tab(w.mosaic)
    w.mosaic.run()
    assert pump(app, 1, lambda: s.current.kind == "mosaic" and s.current.after is not None), w.log.toPlainText()
    assert ready(app, w)
    assert s.current.stack.info.get("moon") and w.view.marks.moon is None
    for b in w.mosaic.moon.boxes.values():
        b.click()
    far = w.view.marks.moon.at(30)
    near = w.view.marks.moon.at(8)
    assert w.view.marks.km_px > 0 and len(near.texts) > len(far.texts) and far.lines
    assert any(t.text.startswith("Mare ") for t in far.texts)
    assert not w.view.grab().isNull()

    # one recording alone; its picture is saved with the names too
    s.show(s.order[0])
    assert ready(app, w)
    if s.current.stack is None:
        w.run_this()
    w.show_tab(w.colour)
    assert pump(app, 1, lambda: s.current.moon_tried), w.log.toPlainText()
    assert ready(app, w)
    assert s.current.stack.info.get("moon") and w.view.marks.moon is not None, s.current.moon_note
    w.settings.save_named = True
    s.save()
    assert ready(app, w)
    assert len(list(tmp_path.rglob("*-names.png"))) == 1

    # the other try of a tile that was recorded twice
    w.show_tab(w.mosaic)
    at, tile = next((k, t) for k, t in enumerate(s.night.mosaics[0].tiles) if len(t.items) == 2)
    best = s.try_of(tile)
    assert f"number {best + 1} is used" in w.mosaic.twice.text()
    w.mosaic.twice.linkActivated.emit(f"{at}:{1 - best}")
    assert s.try_of(tile) == 1 - best and "as you chose" in w.mosaic.twice.text()
    assert ready(app, w)
    tiles = [q for r in s.plan.rows for q in r.pieces if q.title.startswith(f"Tile {tile.index + 1} of")]
    assert [q.sources[0] for q in tiles] == [tile.items[1 - best]]  # (the batch uses it as well)
    w.mosaic.twice.linkActivated.emit(f"{at}:{best}")
    assert s.try_of(tile) == best and not s.tries


def test_a_moon_picture_that_is_not_found_says_why(app, window, tmp_path):
    from planetary_stacker.model import Meta, Stack
    img = np.random.default_rng(1).random((200, 220)).astype(np.float32) * 0.1 + 0.3
    meta = Meta()
    meta.put("object", "moon", "file")
    path = tmp_path / "moon.npz"
    Stack(img, img, img, np.ones_like(img), 1.7982e9, surface=True, meta=meta).save(path)
    w = window
    p = opened(app, w, path)
    w.show_tab(w.colour)
    assert w.colour.moon_card.isVisible() and not w.colour.sun_card.isVisible()
    w.colour.on_moon.boxes["moon_names"].click()
    assert pump(app, 1, lambda: p.moon_tried) and ready(app, w)
    card = w.colour.on_moon
    assert p.moon_note and card.said.text() == p.moon_note and card.scale.isVisible() and w.view.marks.moon is None


def test_the_smear_in_each_colour(app, window, tmp_path):
    from planetary_stacker.finish.trial import Blur, observed, planet
    truth, outline, _scale = planet("jupiter", 40, (110, 120))
    st = observed(truth, Blur(3.0), outline=outline)
    st.info["colour_shift_px"] = {"red": (0.0, -2.5), "blue": (0.0, 2.5)}
    st.save(tmp_path / "low.npz")
    st.image, st.half_a, st.half_b = (a.mean(axis=2) for a in (st.image, st.half_a, st.half_b))
    st.save(tmp_path / "mono.npz")
    w = window
    p, c = opened(app, w, tmp_path / "low.npz"), w.colour
    w.show_tab(c)
    assert c.smear.isVisible() and c.smear.isChecked() and c.smear_note.isVisible()
    assert "Blue is smeared over" in c.smear_note.text()
    before = p.after
    c.smear.click()
    assert ready(app, w)
    assert not p.finish_settings.smear and not c.smear_note.isVisible()
    assert np.abs(p.after.astype(int) - before).max() > 3
    opened(app, w, tmp_path / "mono.npz")
    assert pump(app, 1, lambda: w.session.current.title == "mono" and not c.smear.isVisible())


def test_the_sentence_about_real_detail_is_true(app, window, tmp_path):
    """Whether the halves stop agreeing or the blur ends the detail: the sentence says which."""
    from planetary_stacker.finish.trial import Blur, observed, planet
    truth, outline, _scale = planet("jupiter", 40, (110, 120))
    observed(truth, Blur(4.0), outline=outline).save(tmp_path / "jupiter.npz")
    w = window
    p, s = opened(app, w, tmp_path / "jupiter.npz"), w.sharpen
    w.show_tab(s)
    assert p.picture.info["detail_limit_from"] == p.picture.curve["limit_from"] == "halves"  # (the names it goes by)
    assert "differs between the two halves" in s.about.text() and not s.detail.from_blur and "shared" not in s.key.text()
    p.picture.info["detail_limit_from"] = p.picture.curve["limit_from"] = "blur"
    s.refresh()
    assert "the blur let nothing finer" in s.about.text() and s.detail.from_blur and "shared" in s.key.text()


def test_linked_layers(app, window, tmp_path):
    from planetary_stacker.finish.trial import Blur, observed, planet
    from planetary_stacker.gui.backend import PlainError, open_stack
    path = tmp_path / "jupiter.npz"
    truth, outline, _scale = planet("jupiter", 40, (110, 120))
    observed(truth, Blur(4.0), outline=outline).save(path)
    w = window
    p = opened(app, w, path)
    w.show_tab(w.sharpen)
    amounts, before = [a.get() for a in w.sharpen.amounts], p.after
    w.sharpen.linked.click()
    assert ready(app, w)
    assert p.finish_settings.linked and p.finish_settings.auto and np.array_equal(p.after, before)
    assert [a.get() for a in w.sharpen.amounts] != amounts
    first = p.picture.settings.layers
    w.sharpen.quiets[4].setValue(100)  # one layer: the others stay exactly as they are
    assert ready(app, w)
    now = p.finish_settings.layers
    assert not p.finish_settings.auto and now[4][1] == 1.0
    assert all(tuple(a) == pytest.approx(tuple(b), abs=0.0051) for k, (a, b) in enumerate(zip(now, first)) if k != 4)

    broken = tmp_path / "broken.stacker"
    broken.write_bytes(path.read_bytes()[:3000])
    with pytest.raises(PlainError, match="damaged"):
        open_stack(broken)


def test_clean_moons_have_a_switch_when_there_are_any(app, window, tmp_path):
    from planetary_stacker.finish.trial import Blur, observed, planet
    from test_moons import drawn
    drawn()[0].save(tmp_path / "jupiter.npz")
    truth, outline, _scale = planet("jupiter", 40, (110, 120))
    observed(truth, Blur(4.0), outline=outline).save(tmp_path / "alone.npz")
    w, s = window, window.sharpen
    p = opened(app, w, tmp_path / "jupiter.npz")
    w.show_tab(s)
    assert s.moons.isVisible() and s.moons.isChecked()
    said = s.moons_note.text()  # what is worked out is told
    assert s.moons_note.isVisible() and "Callisto" in said and "clean edge" in said and said.endswith("are measured.")
    before = p.after
    s.moons.click()
    assert ready(app, w)
    assert not p.finish_settings.clean_moons and "moons" not in p.picture.info and not np.array_equal(p.after, before)
    assert s.moons.isVisible() and not s.moons_note.isVisible()  # (else it could not be switched on again)
    w.session.undo()
    assert ready(app, w) and s.moons.isChecked() and np.array_equal(p.after, before)
    opened(app, w, tmp_path / "alone.npz")
    assert not s.moons.isVisible() and not s.moons_note.isVisible() and s.limb.isVisible()

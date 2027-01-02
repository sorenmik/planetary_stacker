"""The AI that sets the controls: it never touches the picture, says the same every time, and what it says can be repeated."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from planetary_stacker import cli, pipeline
from planetary_stacker.finish import ai, disk, numbers
from planetary_stacker.finish.finish import Finisher
from planetary_stacker.finish.recipe import built_in
from planetary_stacker.finish.trial import Blur, observed, planet
from planetary_stacker.model import FinishSettings, Outline, Stack


@pytest.fixture(scope="module")
def stack():
    truth, outline, scale = planet("jupiter", 45, (120, 130))
    s = observed(truth, Blur(4.0), outline=outline)
    s.scale = scale
    s.meta.put("object", "jupiter", "typed in")
    return s


@pytest.fixture(scope="module")
def advice(stack):
    return ai.suggest(stack)


def test_the_file_with_what_it_has_learned(stack):
    net = ai.nets()
    pic = Finisher(stack).finish(built_in("jupiter").finish)
    x = ai.features(stack, pic)
    assert net is not None and len(net.weights) >= 3
    assert x.shape == net.middle.shape and np.isfinite(x).all()
    assert net.weights[0][0].shape[0] == len(x) + len(ai.NAMES)
    assert ai.FILE.stat().st_size < 1_000_000
    still = net.gains(x, np.zeros((1, len(ai.NAMES)), np.float32))
    assert np.abs(still).max() < 1e-5  # (leaving everything as it is brings nothing)


def test_the_moon_has_networks_of_its_own(stack, monkeypatch):
    moon, others = ai.nets("moon"), ai.nets("saturn")
    assert others is ai.nets("") is ai.nets("mars") and moon is not others and ai.MOON.stat().st_size < 1_000_000
    assert moon.middle.shape == others.middle.shape and not np.array_equal(moon.middle, others.middle)
    asked = []
    monkeypatch.setattr(ai, "best_moves", lambda x, net, **k: (asked.append(net), ({}, 0.0))[1])
    of_the_moon = replace(stack, meta=type(stack.meta)(stack.meta))
    of_the_moon.meta.put("object", "moon", "typed in")
    ai.suggest(stack), ai.suggest(of_the_moon)
    assert asked == [others, moon]


def test_every_number_is_one_that_its_control_can_show(stack, advice):
    pic = Finisher(stack).finish(built_in("jupiter").finish)
    rng = np.random.default_rng(3)
    for _ in range(200):
        moves = {n: float(rng.uniform(lo, hi)) for n, (lo, hi, _step) in ai.MOVES.items()}
        s = ai.typed(pic, moves, built_in("jupiter").finish)
        for name, step in ai.STEPS.items():
            v = getattr(s, name)
            if name == "psf_fwhm" and v is None:  # (moved by less than a step)
                continue
            for x in v or [] if name == "balance" else [v + (s.black if name == "white" else 0)]:
                assert math.isclose(x / step, round(x / step), abs_tol=2e-3), (name, x)
        assert s.auto and s.layers is None and s.white > 0
        # (as the Colour tab puts them together again from what it shows)
        black, white = round(float(f"{100 * s.black:.2f}") / 100, 5), float(f"{100 * (s.black + s.white):.2f}") / 100
        assert s.black == black and s.white == round(white - black, 5)
    s = advice.settings
    assert None not in (s.black, s.white, s.gamma) and s.balance is None
    # a blur that is not moved stays on Auto, or what the user has typed: to the step of its control it would be another one
    usual, hand = built_in("jupiter").finish, replace(built_in("jupiter").finish, psf_fwhm=3.0)
    wide = replace(pic, settings=replace(pic.settings, psf_fwhm=26.5))  # (wider than its control goes)
    assert ai.typed(wide, {"strength": 0.1}, usual).psf_fwhm is None
    assert ai.typed(pic, {"strength": 0.1}, usual).psf_fwhm is None and ai.typed(pic, {"blur": 1e-4}, usual).psf_fwhm is None
    assert ai.typed(pic, {"blur": 0.1}, usual).psf_fwhm == pytest.approx(1.1 * pic.settings.psf_fwhm, abs=0.03)
    assert ai.typed(Finisher(stack).finish(hand), {"strength": 0.1}, hand).psf_fwhm == 3.0


def test_the_same_stack_gets_the_same_answer(stack, advice):
    again = ai.suggest(stack, built_in("jupiter").finish)
    assert again.settings == advice.settings and again.gain == advice.gain
    small = [n for n, was, now in advice.changed if was == now]
    assert not small and {n for n, *_ in advice.changed} <= set(ai.SETS)


def test_the_picture_is_made_from_the_controls_alone(stack, advice, tmp_path):
    picture, said = pipeline.finish_with_ai(stack, built_in("jupiter").finish)
    assert said.settings == advice.settings
    typed = FinishSettings.from_json(json.loads(json.dumps(advice.settings.to_json())))
    assert np.array_equal(picture.image, pipeline.finish_stack(stack, typed).image)
    # the same from the words for the command line
    words = numbers.as_options(advice.settings).split()
    assert words[::2] == ["--set"] * (len(words) // 2)
    by_hand = cli._changed(FinishSettings(), words[1::2])
    assert by_hand == typed and np.array_equal(picture.image, pipeline.finish_stack(stack, by_hand).image)


@pytest.mark.parametrize("obj", ["jupiter", "venus", "uranus", "moon", "sun-halpha"])
def test_the_words_for_the_command_line_go_on_the_recipe(obj):
    """There they are put on the object's recipe: what stands at the program's usual value must be said too."""
    recipe = built_in(obj).finish
    for s in (FinishSettings(), FinishSettings(strength=0.2, gamma=1.7), recipe):
        words = numbers.as_options(s, recipe).split()
        assert cli._changed(recipe, words[1::2]) == s
    assert "clean_moons" not in numbers.as_options(FinishSettings(), recipe)


def test_what_it_leaves_alone(stack):
    look = replace(built_in("jupiter").finish, even_limb=0.4, clean_limb=False, balance=[1.1, 1.0, 0.9], linked=True)
    s = ai.suggest(stack, look).settings
    assert (s.even_limb, s.clean_limb, s.balance, s.linked) == (0.4, False, [1.1, 1.0, 0.9], True)


def test_it_leaves_the_look_alone(stack, monkeypatch):
    """Sharpness, blur, noise and a darker sky are its business; colours, gamma, contrast and white are not."""
    net = ai.nets()
    x = ai.features(stack, Finisher(stack).finish(built_in("jupiter").finish))
    for seed in range(12):  # (stacks of all kinds: the features of this one, far and near)
        moves, _ = ai.best_moves(x + np.random.default_rng(seed).normal(0, 1, len(x)).astype(np.float32) * net.spread, net)
        assert set(moves) <= {"strength", "blur", "denoise", "black"} and moves.get("black", 0) >= 0
    look = replace(built_in("jupiter").finish, saturation=1.23, gamma=1.15, local_contrast=0.07)
    monkeypatch.setattr(ai, "best_moves", lambda *a, **k: ({"strength": 0.2, "black": 0.03}, 4.0))
    said = ai.suggest(stack, look)
    s = said.settings
    assert (s.saturation, s.gamma, s.local_contrast) == (1.23, 1.15, 0.07) and s.black > said.start.black + 0.01
    assert s.black + s.white == pytest.approx(said.start.black + said.start.white, abs=2e-4) and said.white_asked is None
    assert {n for n, *_ in said.changed} == {"strength", "black"}
    # a white that the user typed stays at its level, whatever black becomes
    s = ai.suggest(stack, replace(look, black=0.06, white=0.9)).settings
    assert s.black + s.white == pytest.approx(0.96, abs=2e-4) and s.black != 0.06


def test_nothing_burns_out_when_it_sharpens(monkeypatch):
    """The middle of a small, blurred planet rises when it gets sharper: a white that the program found goes up with it."""
    truth, outline, scale = planet("uranus", 7, (52, 52))
    s = observed(truth, Blur(5.0), outline=outline)
    s.scale = scale
    s.meta.put("object", "uranus", "typed in")
    moves = {"strength": 1.0, "black": 0.02}
    monkeypatch.setattr(ai, "best_moves", lambda *a, **k: (moves, 4.0))
    monkeypatch.setattr(ai, "FEW_BLURS", 0.0)
    monkeypatch.setattr(disk, "fit_disk", lambda *a, **k: None)  # (where the edge can be measured, nothing burns out here)
    look, f = built_in("uranus").finish, Finisher(s)
    said = ai.suggest(s, look, f)
    held = ai.typed(f.finish(look), moves, look)  # (with white where it was)
    assert f.finish(held).image.max() == 1.0 and f.finish(said.settings).image.max() < 1.0
    assert said.settings == replace(held, white=said.settings.white) and said.settings.white > 1.05 * held.white
    assert {n for n, *_ in said.changed} == {"strength", "black", "white"}  # (the user reads it)
    # the same when the steps of another recording are taken, but not with a white that the user typed
    assert ai.suggest(s, look, f, moves=moves).settings == said.settings
    typed = ai.suggest(s, replace(look, black=0.0, white=0.7), f).settings
    assert typed.black + typed.white == pytest.approx(0.7, abs=2e-4)


def test_a_small_blurred_planet_is_left_alone(stack, monkeypatch):
    """Nothing that the AI knows makes it better than the normal settings do (measured on maps of the real surfaces)."""
    monkeypatch.setattr(ai, "best_moves", lambda *a, **k: ({"strength": 1.0}, 4.0))
    truth, outline, scale = planet("uranus", 7, (52, 52))
    s = observed(truth, Blur(4.0), outline=outline, scale=scale)
    said = ai.suggest(s)
    assert said.moves == {} and said.gain == 0 and said.changed == [] and "small" in said.note
    look, f = built_in("uranus").finish, Finisher(s)
    left = ai.suggest(s, look, f)
    assert left.settings.black is None and np.array_equal(f.finish(left.settings).image, f.finish(look).image)  # (to the last digit)
    assert ai.told(left.settings, s, bool(left.moves)) == "The AI has left the controls where the recipe has them."
    assert ai.suggest(stack).moves  # (a large one is not)


def test_black_goes_at_most_half_way_up_to_the_object(stack, monkeypatch):
    """Higher up it takes away the edge of a small planet, or makes a plain of the Moon dark that lies in even light."""
    o = Outline(40.0, 45.0, 20.0, 0.8, 30.0)
    y, x = np.mgrid[:90, :80].astype(np.float32)
    dx, dy, a = x - o.cx, y - o.cy, math.radians(o.pole_deg)
    out = np.hypot(dx * math.cos(a) + dy * math.sin(a), (dx * math.sin(a) - dy * math.cos(a)) / o.ratio) / o.radius
    disk = np.clip(0.5 - 5 * (out - 1), 0, 1).astype(np.float32) * 0.8  # (0.4 at its edge, which is 4 px wide)
    s = Stack(disk, disk, disk, np.ones_like(disk), outline=o)
    assert ai.most_black(s, disk) == pytest.approx(0.2, abs=0.01)
    assert ai.most_black(s, np.repeat(disk[..., None], 3, 2)) == pytest.approx(ai.most_black(s, disk), abs=1e-3)
    half = np.where(x > 40, disk, 0)  # lit from one side: what counts is the edge that is lit
    assert ai.most_black(s, half) == pytest.approx(0.2, abs=0.01)
    # a piece of the Moon: its darkest ground. What was never recorded does not count; with full shadow nothing is haze
    ground = np.full((90, 80), 0.5, np.float32)
    ground[:30] = 0.3
    there = np.ones_like(ground)
    ground[:, :10], there[:, :10] = 0, 0
    s = Stack(ground, ground, ground, there)
    assert ai.most_black(s, ground) == pytest.approx(0.15, abs=1e-3)
    ground[60:, 60:] = 0
    assert ai.most_black(s, ground) == 0
    # the search keeps to it, and so do the steps of another recording of the night
    net, f = ai.nets(), Finisher(stack)
    feat = ai.features(stack, f.finish(built_in("jupiter").finish))
    for seed in range(8):
        far = feat + np.random.default_rng(seed).normal(0, 1, len(feat)).astype(np.float32) * net.spread
        assert ai.best_moves(far, net, black=0.01)[0].get("black", 0) <= 0.01
        assert "black" not in ai.best_moves(far, net, black=0.0)[0]
    monkeypatch.setattr(ai, "most_black", lambda *a: 0.012)
    assert ai.suggest(stack, None, f, moves={"black": 0.1}).moves == {"black": 0.012}


def test_it_leaves_alone_what_it_does_not_do_well():
    """On real ground its sharpness of Saturn and its blur of Mars, Uranus and Neptune brought more loss than gain."""
    net = ai.nets()
    kinds = {k: np.eye(len(ai.KINDS), dtype=np.float32)[i] for i, k in enumerate(ai.KINDS)}
    moved = {k: set() for k in kinds}
    for seed in range(12):
        x = net.middle + np.random.default_rng(seed).normal(0, 1, len(net.middle)).astype(np.float32) * net.spread
        for k, one in kinds.items():
            x[:len(one)] = one
            moved[k] |= set(ai.best_moves(x, ai.nets(k))[0])
    for k, stays in ai.STAYS.items():
        assert not moved[k] & set(stays) and "black" in moved[k], k
    assert set(ai.STAYS) == {"saturn", "moon", "mars", "uranus"}
    assert "blur" in moved["saturn"] & moved["moon"] and "strength" in moved["mars"]
    assert {"strength", "blur"} <= moved["jupiter"] & moved["venus"]


@pytest.mark.parametrize("key, typed", [("jupiter", {"strength": 0.12}), ("mars", {})])
def test_what_it_leaves_alone_stays_as_the_user_typed_it(key, typed, monkeypatch):
    monkeypatch.setattr(ai, "STAYS", {"jupiter": ("strength", "blur"), "mars": ("blur",)})
    truth, outline, scale = planet(key, 45, (120, 130))
    s = observed(truth, Blur(4.0), outline=outline)
    s.scale = scale
    s.meta.put("object", key, "typed in")
    moves = {n: v for n, v in {"strength": 0.2, "denoise": 0.5, "black": 0.03}.items() if n not in ai.STAYS[key]}
    monkeypatch.setattr(ai, "best_moves", lambda *a, **k: (moves, 4.0))
    look = replace(built_in(key).finish, **typed)
    mine = round(4.5 * scale, 2)
    said = ai.suggest(s, look), ai.suggest(s, replace(look, psf_fwhm=mine))
    assert [v.settings.psf_fwhm for v in said] == [None, mine]
    assert said[0].start.psf_fwhm == pytest.approx(4.0 * scale, rel=0.08)
    assert all({n for n, *_ in v.changed} == set(moves) for v in said)
    assert all((v.settings.strength == look.strength) == ("strength" in ai.STAYS[key]) for v in said)


def test_the_others_of_a_night_follow(stack, advice):
    darker = replace(stack, image=stack.image * 0.6, half_a=stack.half_a * 0.6, half_b=stack.half_b * 0.6)
    s = ai.suggest(darker, moves=advice.moves).settings
    assert (s.strength, s.gamma, s.local_contrast) == tuple(getattr(advice.settings, k) for k in
                                                          ("strength", "gamma", "local_contrast"))
    assert s.white == pytest.approx(0.6 * advice.settings.white, rel=0.03)  # what is white belongs to each


def test_it_is_careful_with_what_it_does_not_know(stack, advice, monkeypatch):
    net = ai.nets()
    x = ai.features(stack, Finisher(stack).finish(built_in("jupiter").finish))
    assert net.strange(net.middle) == 0 and net.strange(np.stack([x, x])).shape == (2,)
    monkeypatch.setattr(ai, "best_moves", lambda *a, **k: ({"strength": 0.4, "denoise": 0.2}, 4.0))
    said = {}
    for much in (0.0, 1.0, 5.0):
        monkeypatch.setattr(ai.Nets, "strange", lambda self, x, much=much: much)
        said[much] = ai.suggest(stack)
    assert said[0.0].moves == {"strength": 0.4, "denoise": 0.2} and not said[0.0].note
    assert 0.1 < said[1.0].moves["strength"] < 0.3 and "part of the way" in said[1.0].note
    assert not said[5.0].moves and not said[5.0].changed and "left them alone" in said[5.0].note
    notes = pipeline.finished(stack, built_in("jupiter"), ai=True)[2]
    assert "unlike" in notes[0] and notes[1].startswith("The AI has left the controls where the recipe has them. ")


def test_what_it_has_not_learned(stack, monkeypatch):
    sun = replace(stack, meta=type(stack.meta)(stack.meta))
    sun.meta.put("object", "sun", "typed in")
    assert "Sun" in ai.can_say(sun) and "Stack" in ai.can_say(None) and ai.can_say(stack) == ""
    with pytest.raises(ai.CannotSay, match="Sun"):
        ai.suggest(sun)
    recipe = built_in("sun")
    _, same, notes = pipeline.finished(sun, recipe, ai=True)
    assert same is recipe and "Sun" in notes[0]
    monkeypatch.setattr(ai, "nets", lambda *a: None)
    assert "missing" in ai.can_say(stack)


def test_the_settings_in_words(stack, advice):
    text = numbers.as_text(advice.settings, Finisher(stack).finish(advice.settings).settings, stack)
    for k, _was, now in advice.changed:
        assert f"  {numbers.NAME[k]}: {now}" in text.splitlines()
    assert text.count("auto") == 1 and "White balance: auto (red " in text
    assert "Prominences" not in text and "Terminator" not in text
    usual = built_in("jupiter").finish
    pic = Finisher(stack).finish(usual)
    assert f"Blur: auto ({pic.settings.psf_fwhm:.2f}″)" in numbers.as_text(usual, pic.settings, stack)
    white = replace(usual, white=0.5)  # (typed, with the black point left to the program: as the control shows it)
    assert f"White point: {100 * (0.5 + pic.settings.black):.2f} %" in numbers.as_text(white, pic.settings, stack)
    assert pic.settings.black > 0.001
    assert {k for k, *_ in numbers.CONTROLS} == set(FinishSettings.__dataclass_fields__)
    hand = replace(usual, auto=False, layers=[[2.0, 0.5]] * 6)
    text = numbers.as_text(hand, None, stack)
    assert "Sharpening: By hand" in text and "2.00 (denoise 0.50)" in text
    # the layers begin with Auto's picture, so what made that one belongs to the numbers of this one
    assert "Sharpness: 0.00" in text and "Blur: auto" in text
    f = Finisher(stack)
    assert np.abs(f.finish(replace(hand, psf_fwhm=2 * pic.settings.psf_fwhm)).image - f.finish(hand).image).max() > 0.01


def test_numbers_for_files_and_pages(stack, advice):
    """The way through pixels leaves 0.6000003: nobody can type that, and it is the same picture."""
    s = replace(advice.settings, psf_fwhm=0.6000002895, black=0.012349285185337067)
    assert "psf_fwhm=0.6 " in numbers.as_options(s) and "black=0.012349285185337067" in numbers.as_options(s)
    said = ai.told(s, stack)
    assert said.startswith("The AI has set the controls: Sharpness ") and "Blur 0.60″" in said and "Black point" in said
    assert "Saturation" not in said and "Gamma" not in said  # (not its business)


def test_from_the_command_line(stack, tmp_path, capsys):
    path = pipeline.save_project(tmp_path / f"a{pipeline.PROJECT}", stack, built_in("jupiter"), [])

    def finish(folder, *more):
        from planetary_stacker.__main__ import main
        assert main(["finish", str(path), "-o", str(tmp_path / folder), *more]) == 0
        return next((tmp_path / folder).glob("*.png")).read_bytes(), capsys.readouterr().out
    made, said = finish("ai", "--ai")
    settings = said.split("The same picture again: ")[1].split()
    again, _ = finish("hand", *settings)
    assert again == made
    assert finish("plain")[0] != made or not ai.suggest(stack).changed


def test_its_lessons_have_the_looks_of_the_recipes_and_what_it_would_choose_itself():
    from planetary_stacker.bench import teach
    rng = np.random.default_rng(1)
    for obj in ("jupiter", "mars", "moon"):
        look = built_in(obj).finish
        gammas = [teach.taste(rng, look).gamma for _ in range(200)]
        assert min(gammas) < look.gamma - 0.05 and max(gammas) > look.gamma + 0.05, obj  # (darker and brighter than the recipe)
    net = ai.nets()
    asked = teach._asked(rng, net.middle, net)
    assert len(asked) == teach.ASKED < teach.LOOKS
    assert all(ai.FREE[n][0] <= v <= ai.FREE[n][1] for m in asked for n, v in m.items())

"""Moons beside the planet: followed by themselves in the frames, finished by themselves, and what they tell about north."""
from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from planetary_stacker.bench import score as scores  # noqa: E402
from planetary_stacker.core import moons as core_moons  # noqa: E402
from planetary_stacker.core.stacker import stack_recording  # noqa: E402
from planetary_stacker.finish import moons as finish_moons, numbers  # noqa: E402
from planetary_stacker.finish.blur import Blur  # noqa: E402
from planetary_stacker.finish.finish import Finisher  # noqa: E402
from planetary_stacker.geometry import simulate as sim  # noqa: E402
from planetary_stacker.geometry.fit import find_outline  # noqa: E402
from planetary_stacker.geometry.moons import find_on_picture, moons_at  # noqa: E402
from planetary_stacker.geometry.planet import PlanetView  # noqa: E402
from planetary_stacker.io.recording import Recording  # noqa: E402
from planetary_stacker.model import FinishSettings, Meta, Outline, Stack, StackSettings  # noqa: E402

H, W = 150, 230
AT = (182.4, 60.7)  # the moon on the made-up recording
T0 = sim.utc(2027, 1, 30, 13, 40)  # Io and Europa stand beside Jupiter, one on each side, and Callisto


# ------------------------------------------------------------------------------------------------ followed in the frames
class Memory(Recording):
    def __init__(self, frames: np.ndarray, bayer: str | None = None) -> None:
        self.frames, self.bayer, self.full = frames, bayer, 255.0
        self.times = 1.7e9 + np.arange(len(frames)) * 0.02
        self.path, self.meta, self.log = Path("made-up.ser"), Meta(), {}
        self.n, self.height, self.width = frames.shape[:3]
        self.colour = frames.ndim == 4

    def raw(self, i: int) -> np.ndarray:
        return self.frames[i]


def blob(x: float, y: float, sigma: float, height: float) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    return height * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)


def recording(bayer: str | None = None, n: int = 240, wobble: float = 1.4, path: float = 3.0, height: float = 0.35,
              hot: bool = False) -> tuple[Memory, np.ndarray]:
    """A planet that wanders over the sensor and a moon beside it that also moves by itself: at random in each frame, and along
    a path. Where the moon was on the planet's picture in each frame comes with it."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r2 = ((xx - 75) ** 2 + (yy - 75) ** 2) / 50 ** 2
    rough = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 1.6)
    disk = cv2.GaussianBlur(np.where(r2 < 1, 0.5 * np.clip(1 - r2, 0, 1) ** 0.2 * (1 + 0.6 * rough), 0), (0, 0), 1.2)
    at = np.array(AT) + wobble * rng.standard_normal((n, 2)) + path * np.linspace(-0.5, 0.5, n)[:, None] * [1.0, 0.0]
    frames = []
    for i in range(n):
        move = 2.0 * rng.standard_normal(2)
        f = cv2.warpAffine(disk, np.array([[1, 0, move[0]], [0, 1, move[1]]]), (W, H), flags=cv2.INTER_CUBIC)
        f = 0.03 + f + blob(at[i, 0] + move[0], at[i, 1] + move[1], 2.3, height)
        if hot:
            f[60, 150] += 0.6
        f = f + 0.02 * rng.standard_normal(f.shape)
        frames.append(np.clip(np.round(f * 255), 0, 255).astype(np.uint8))
    return Memory(np.array(frames), bayer), at


def width(img: np.ndarray, x: float, y: float) -> float:
    """Of the spot at (x, y): the sigma of its light, from the pixels above half its height."""
    lum = img.mean(axis=2) if img.ndim == 3 else img
    s = core_moons._measured(lum.astype(np.float32), round(x), round(y), 1.0)
    return s.sigma


@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_a_moon_is_followed_by_itself(bayer, monkeypatch):
    rec, at = recording(bayer)
    settings = StackSettings(percent=100.0, derotate="off")
    stack = stack_recording(rec, settings)
    (told,) = stack.info["moons_followed"]
    o = stack.outline
    x, y = o.cx + at[:, 0].mean() - 75, o.cy + at[:, 1].mean() - 75
    assert math.hypot(told["x"] - x, told["y"] - y) < 0.35  # at its middle place, not moved
    assert told["wobble_px"] == pytest.approx(1.4, abs=0.25) and told["trust"] > 0.9
    monkeypatch.setattr("planetary_stacker.core.stacker.follow_moons", lambda *a, **k: None)
    plain = stack_recording(rec, settings)
    assert "moons_followed" not in plain.info
    for name in ("image", "half_a", "half_b"):
        now, was = (width(getattr(s, name), told["x"], told["y"]) for s in (stack, plain))
        assert was > 2.7 and now < 2.55, name  # drawn 2.3 wide, smeared by 1.4 and the path
    far = np.hypot(*np.meshgrid(np.arange(W) - told["x"], np.arange(H) - told["y"])) > 16
    same = np.abs(stack.image - plain.image) < 1e-6  # and nothing else is touched (the border, of few frames, never repeats)
    assert same[8:-8, 8:-8][far[8:-8, 8:-8]].all()
    a, b = (s.image[~far].sum() - np.median(s.image[far]) * (~far).sum() for s in (stack, plain))
    assert a == pytest.approx(b, rel=0.05)  # no light is lost


def test_a_moon_too_faint_for_single_frames_keeps_to_its_path():
    """The place of a faint moon in one frame is mostly noise: believed, it would sharpen the noise and not the moon."""
    rec, _ = recording(height=0.022, wobble=0.0, path=6.0)
    stack = stack_recording(rec, StackSettings(percent=100.0, derotate="off"))
    for m in stack.info.get("moons_followed", []):
        assert m["trust"] < 0.5
        assert m["path_px"] == pytest.approx(6.0, abs=2.0)


def test_what_stays_on_the_sensor_is_no_moon():
    rec, _ = recording(hot=True)
    stack = stack_recording(rec, StackSettings(percent=100.0, derotate="off"))
    (told,) = stack.info["moons_followed"]  # the moon, and not the hot pixel at (150, 60)
    assert told["x"] == pytest.approx(stack.outline.cx + AT[0] - 75, abs=1.0)


def test_no_moon_nothing_done():
    rec, _ = recording(height=0.0)
    stack = stack_recording(rec, StackSettings(percent=100.0, derotate="off"))
    assert "moons_followed" not in stack.info and core_moons.find_spots(stack) == []


# --------------------------------------------------------------------------------------------------------- finished
def drawn(mirrored: bool = False, turned: float = 0.0, blur: float = 2.6, noise: float = 0.0015, apart: float = 0.0,
          mono: bool = False, coma: float = 0.0) -> tuple[Stack, np.ndarray, PlanetView]:
    """(stack, the true picture, the view): Jupiter with three moons. apart: red and blue of the moons off, px. coma: the blur
    has a tail to one side."""
    o = Outline(250.3, 140.6, 100.0, 0.935, (3.0 + turned) % 360, mirrored)
    truth, view = sim.picture("jupiter", T0, replace(o), (280, 500), 0.0, moons=True)
    seen = cv2.GaussianBlur(truth, (0, 0), blur)
    if coma:
        seen = (1 - coma) * seen + coma * cv2.GaussianBlur(np.roll(truth, 6, axis=1), (0, 0), blur)
    if apart:
        for c, d in ((0, -apart), (2, apart)):
            moved = cv2.warpAffine(seen[..., c], np.array([[1, 0, d], [0, 1, 0]], float), (500, 280), flags=cv2.INTER_CUBIC)
            yy, xx = np.mgrid[:280, :500]
            seen[..., c] = np.where(np.hypot(xx - o.cx, yy - o.cy) > 115, moved, seen[..., c])
    if mono:
        truth, seen = truth.mean(axis=2), seen.mean(axis=2)
    rng = np.random.default_rng(3)
    a, b = ((seen + 0.02 + rng.normal(0, noise * 1.414, seen.shape)).astype(np.float32) for _ in range(2))
    meta = Meta()
    meta.put("object", "jupiter", "typed in")
    return Stack((a + b) / 2, a, b, np.full((280, 500), 500.0, np.float32), time=T0, frames_used=500, frames_total=1000,
                 black=0.02, outline=o, meta=meta), truth, view


def error(img: np.ndarray, truth: np.ndarray, m) -> float:
    """Of one moon, against the truth seen with the sharpness of a good picture; the brightness as it is."""
    r = 14
    here = np.s_[round(m.y) - r:round(m.y) + r + 1, round(m.x) - r:round(m.x) + r + 1]
    a, b = (cv2.GaussianBlur(v, (0, 0), 1.2)[here] for v in (img, truth))
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def beside(view: PlanetView) -> list:
    return [m for m in moons_at(view) if m.kind == "moon" and m.visible and not m.on_disk and 10 < m.x < 490 and 10 < m.y < 270]


@pytest.mark.parametrize("mono", [False, True])
def test_moons_come_out_as_clean_disks(mono):
    stack, truth, view = drawn(mono=mono, apart=0.0 if mono else 0.6)
    f = Finisher(stack)
    there = beside(view)
    assert {m.name for m in there} == {"Io", "Europa", "Callisto"}

    def linear(s: FinishSettings) -> np.ndarray:
        x, used, info = f.linear(s)
        return (x / np.array(used.balance, np.float32) if x.ndim == 3 else x), info

    (now, info), (was, before) = linear(FinishSettings()), linear(FinishSettings(clean_moons=False))
    assert {m["name"] for m in info["moons"]} == {m.name for m in there} and "clean edge" in info["notes"][0]
    assert "moons" not in before and "notes" not in before
    for m in there:
        good, bad = error(now, truth, m), error(was, truth, m)
        # (one colour begins better: there are no colours that lie beside each other)
        assert good < 0.2 and good < (0.85 if mono else 0.7) * bad, (m.name, good, bad)
    # the planet is what it was: only the moons' places changed
    yy, xx = np.mgrid[:280, :500]
    far = np.all([np.hypot(xx - m.x, yy - m.y) > 45 for m in there], axis=0)
    assert np.abs(now - was)[far].max() < 2e-3
    # and round each moon the sky is empty
    lum = now if mono else now.mean(axis=2)
    for m in there:
        d = np.hypot(xx - m.x, yy - m.y)
        assert np.abs(lum[(d > m.radius + 5) & (d < 20)]).max() < 0.04 * lum[d < 2].max(), m.name


def test_no_sharpening_shows_the_stack_as_it_is():
    stack, _, view = drawn()
    f = Finisher(stack)
    nothing = [[1.0, 0.0]] * 6  # (the clean limb empties the sky close to a moon that is not finished by itself)
    for s in (FinishSettings(method="none"), FinishSettings(auto=False, layers=nothing, clean_limb=False),
              FinishSettings(auto=False, method="none", layers=nothing, clean_limb=False)):
        on, off = (f.linear(replace(s, clean_moons=c))[0] for c in (True, False))
        assert np.abs(on - off).max() < 1e-4
    auto = f.finish(FinishSettings())
    by_hand = f.finish(replace(auto.settings, auto=False))  # by hand begins where Auto ends, the moons too
    assert np.abs(by_hand.image - auto.image).max() < 0.02


def test_a_lopsided_blur_is_no_marking():
    """The tail of a telescope out of line is the same in both halves. It must not become a dark or bright side of the moon."""
    stack, _, view = drawn(coma=0.12, noise=0.0005)
    moons = Finisher(stack).finish().info["moons"]
    assert moons and all(m["markings"] == 0 for m in moons)


def _made_up(dark: float, noise: float = 0.001, n: int = 96, r: float = 11.0) -> tuple:
    """A large moon whose right half is darker by `dark`, blurred, as the two halves of a stack: what _markings is given."""
    blur = Blur(4.5, 1.6)
    tile = finish_moons._Tile(n, r)
    yy, xx = np.mgrid[:n, :n]
    disk = tile.through(48.0, 48.0, blur, 0)
    less = np.where((np.hypot(xx - 48, yy - 48) < r - 1) & (xx > 50), -dark, 0.0)
    less = np.fft.irfft2(np.fft.rfft2(less) * blur.otf(tile.k), s=(n, n))
    rng = np.random.default_rng(1)
    halves = [(0.4 * (disk + less) + rng.normal(0, noise, (n, n)))[..., None] for _ in range(2)]
    use = (np.hypot(xx - 48, yy - 48) < 30).astype(float)
    fit = finish_moons._fit(tile, 0.5 * (halves[0] + halves[1])[..., 0], use, (48.0, 48.0), blur, 0)
    return tile, halves, fit, r, use


def test_real_markings_are_shown():
    """A large moon with a dark half: that is no blur, and it stays."""
    tile, halves, fit, r, use = _made_up(0.4)
    marks, told = finish_moons._markings(tile, halves, [fit], fit, r, use)
    assert told["markings"] > 0.8 and told["shapes_shown"][0] > 0.9
    f = finish_moons.FINER
    yy, xx = (np.mgrid[:tile.n * f, :tile.n * f] + 0.5) / f - 0.5
    left, right = (marks[(np.hypot(xx - fit.x, yy - fit.y) < 8) & side].mean() for side in (xx < 45, xx > 52))
    assert 0.25 < left - right < 0.5  # (0.4 between them in truth; the edge between the halves is finer than the shapes)


def test_a_plain_moon_stays_plain():
    """Noise is no marking, and nor is what only one half of the stack shows."""
    tile, halves, fit, r, use = _made_up(0.0, noise=0.004)
    marks, told = finish_moons._markings(tile, halves, [fit], fit, r, use)
    assert marks is None and told["markings"] == 0
    # a moon narrower than its blur shows none, whatever is in the stack
    tile, halves, fit, r, use = _made_up(0.4, r=2.5)
    assert finish_moons._markings(tile, halves, [fit], fit, r, use) == (None, {"markings": 0.0, "markings_rms": 0.0})


def test_a_moon_is_lit_as_it_is():
    """Ganymede is as bright at its edge as in its middle, Europa darker there; and the Sun's side is the brighter one."""
    n, r, f = 32, 10.0, finish_moons.FINER
    yy, xx = (np.mgrid[:n * f, :n * f] + 0.5) / f - 0.5
    far = np.hypot(xx - 16, yy - 16)
    rim, middle = (far > 0.85 * r) & (far < 0.95 * r), far < 0.2 * r
    like = finish_moons.LIKE_THE_MOON
    ganymede, europa = (finish_moons._drawn(16.0, 16.0, r, n, like[name]) for name in ("Ganymede", "Europa"))
    assert ganymede[rim].mean() == pytest.approx(ganymede[middle].mean(), rel=0.01)
    assert 0.85 < europa[rim].mean() / europa[middle].mean() < 0.95
    assert ganymede[far > r + 1].max() == 0
    sun = (math.sin(math.radians(10)), 0.0, math.cos(math.radians(10)))  # 10 degrees to the right
    lit = finish_moons._drawn(16.0, 16.0, r, n, 1.0, sun)
    inner = far < 0.8 * r
    assert 1.05 < lit[inner & (xx > 21)].mean() / lit[inner & (xx < 11)].mean() < 1.25
    # the fit's disk has the same light in all as the drawn one
    for like in (1.0, 0.7):
        tile = finish_moons._Tile(n, r, like)
        assert tile.disk[0, 0] == pytest.approx(finish_moons._drawn(16.0, 16.0, r, n, like).sum() / f ** 2, rel=0.01)


def test_the_notes_name_the_moons_with_regions():
    def moon(name: str, shown: float) -> SimpleNamespace:
        return SimpleNamespace(name=name, info={"markings": shown})

    said = finish_moons.note([moon("Europa", 0.0), moon("Ganymede", 0.5)])
    assert said.startswith("Europa and Ganymede are drawn with a clean edge") and "regions of Ganymede" in said
    assert said.endswith(finish_moons.SWITCH)
    assert "regions" not in finish_moons.note([moon("Io", 0.0)]) and finish_moons.note([]) == ""


def test_the_bench_can_give_its_moons_regions():
    from planetary_stacker.bench import scenes
    y, x = (np.mgrid[:200, :200] + 0.5) / 100 - 1
    on = x * x + y * y < 1
    marks = scenes.moon_marks("Europa", x, y)
    assert abs(marks[on].mean()) < 0.01 and marks[on].std() == pytest.approx(scenes.MOON_MARKS, rel=0.05)
    assert np.array_equal(marks, scenes.moon_marks("Europa", x, y)) and not np.allclose(marks, scenes.moon_marks("Io", x, y))


def test_a_smeared_moon_or_a_wrong_time_is_left_alone():
    stack, _, view = drawn()
    wrong = replace(stack, time=T0 + 5 * 3600)  # the moons are elsewhere by then
    assert "moons" not in Finisher(wrong).finish().info
    unknown = replace(stack, meta=Meta(stack.meta))
    unknown.meta.put("time_from", "file's date", "typed in")
    assert "moons" not in Finisher(unknown).finish().info
    stack.image[:] = cv2.blur(stack.image, (31, 1))
    stack.half_a[:], stack.half_b[:] = (cv2.blur(v, (31, 1)) for v in (stack.half_a, stack.half_b))
    assert all(m["misfit"] <= finish_moons.MISFIT for m in Finisher(stack).finish().info.get("moons", []))


def test_a_moon_near_the_limb_is_found():
    """The planet's limb beside it is no other spot."""
    stack, _, view = drawn(blur=3.4)
    io = next(m for m in beside(view) if m.name == "Io")
    found, stands = find_on_picture(stack.image, io, view, 3.4)
    assert found is not None and math.hypot(found.x - io.x, found.y - io.y) < 0.3 and stands > 3


def test_a_picture_made_larger_has_the_same_moons():
    """An enlarged stack (drizzle) has larger moons and a wider blur, and the same answer."""
    stack, truth, view = drawn(blur=2.0)
    large = replace(stack, **{n: cv2.resize(getattr(stack, n), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                              for n in Stack.ARRAYS}, outline=stack.outline.scaled(2.0),
                    settings=StackSettings(enlarge=2.0))
    one, two = ({m["name"]: m for m in Finisher(s).finish().info["moons"]} for s in (stack, large))
    assert one.keys() == two.keys() and len(one) == 3
    for name, m in one.items():
        assert two[name]["radius_px"] == pytest.approx(2 * m["radius_px"], abs=0.03)
        assert two[name]["level"] == pytest.approx(m["level"], rel=0.05)


def test_the_bench_scores_moons():
    _, truth, view = drawn()
    there = beside(view)
    told = SimpleNamespace(surface=False, outline=view.outline, empty=False, scale=0.2, enlarge=1, limit=0.7, time=T0,
                           info={"shot": {"key": "jupiter"}}, perfect=truth.astype(np.float32))
    every = np.ones(truth.shape[:2], bool)
    same, none, soft = (scores._moons(v.astype(np.float32), told, every)
                        for v in (truth, 0 * truth, cv2.GaussianBlur(truth, (0, 0), 3.0)))
    assert same.keys() == {m.name for m in there}
    for name in same:
        assert same[name]["error"] < 0.1 and same[name]["light"] == pytest.approx(1.0, abs=1e-3) and same[name]["off"] < 1e-3
        assert none[name]["error"] == pytest.approx(100.0, abs=0.1)
        assert 20 < soft[name]["error"] < 80 and soft[name]["off"] < 0.02


def test_the_switch_is_told_where_it_counts():
    jupiter, moon = (Stack(*[np.zeros((8, 8, 3), np.float32)] * 3, np.zeros((8, 8), np.float32), meta=Meta()) for _ in range(2))
    jupiter.meta.put("object", "jupiter", "typed in")
    moon.meta.put("object", "moon", "typed in")
    off = FinishSettings(clean_moons=False)
    assert "Clean moons beside the planet: off" in numbers.as_text(off, None, jupiter)
    assert "Clean moons" not in numbers.as_text(off, None, moon)
    assert numbers.as_options(off) == "--set clean_moons=false"


# -------------------------------------------------------------------------------------------------------------- north
@pytest.mark.parametrize("turned,mirrored", [(0.0, False), (180.0, False), (0.0, True), (180.0, True)])
def test_the_moons_tell_where_north_is(turned, mirrored):
    stack, _, _ = drawn(mirrored, turned)
    true, stack.outline = stack.outline, None
    found = find_outline(stack, "jupiter", T0)
    assert found.north_known and found.mirrored_known and found.turn_known and not found.notes
    assert found.outline.mirrored == mirrored and "moons" in found.how["north"]
    assert abs((found.outline.pole_deg - true.pole_deg + 180) % 360 - 180) < 1.0


def test_without_moons_north_stays_open():
    stack, _, _ = drawn()
    stack.outline = None
    crop = np.s_[:, 135:366]  # Jupiter alone
    alone = replace(stack, **{n: np.ascontiguousarray(getattr(stack, n)[crop]) for n in Stack.ARRAYS})
    found = find_outline(alone, "jupiter", T0)
    assert not found.north_known and not found.mirrored_known and found.notes

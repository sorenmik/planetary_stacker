"""The finishing where it is hard: haze, the sky beside a limb, disks lit from the side, a polar cap, settings changed there and
back, working by hand, stopping, places without a number. Drawn planets with a known truth, as in test_finish.py."""
from __future__ import annotations

import math
import warnings
from dataclasses import replace
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from planetary_stacker.finish import disk, trial
from planetary_stacker.finish.blur import Blur, from_telescope
from planetary_stacker.finish.finish import (AIRY_EDGE, AIRY_SHAPE, LEAST_OF_LIMB, LIMB_BLUR, Finisher, _away, _clean_edge,
                                               _lines_beside, _sky_kept)
from planetary_stacker.finish.which import finisher_for
from planetary_stacker.geometry.planet import PlanetView
from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.model import FinishSettings, Meta, Outline, Stack

WINGS = Blur(4.0, 1.1)  # what stacks have: wider wings than one exposure's blur
ONES = [[1.0, 0.0]] * 6


def _stack(key: str = "jupiter", radius: float = 80, blur: Blur = WINGS, noise: float = 0.003, when: tuple = (2026, 12, 20),
           outline: bool = True, **more) -> tuple[np.ndarray, Outline, Stack]:
    size = int(2 * radius + 110)
    truth, o, scale = trial.planet(key, radius, (size, size + 10), datetime(*when, 21, tzinfo=timezone.utc))
    meta = Meta()
    for k, v in {"object": key, **more}.items():
        meta.put(k, v, "file")
    return truth, o, trial.observed(truth, blur, noise, outline=o if outline else None, scale=scale, meta=meta)


@pytest.fixture(scope="module")
def jupiter():
    truth, o, stack = _stack()
    return truth, o, stack, Finisher(stack)


def _all(stack: Stack, change) -> Stack:
    """The same change made to the picture and to both halves."""
    return replace(stack, image=change(stack.image), half_a=change(stack.half_a), half_b=change(stack.half_b))


def _hazed(stack: Stack, part: float, width: float, wings: str) -> Stack:
    """`part` of the light spread wide, as thin cloud, dew or dust does it."""
    pad = 160
    h, w = stack.image.shape[:2]
    k = np.hypot(np.fft.fftfreq(h + 2 * pad)[:, None], np.fft.rfftfreq(w + 2 * pad)[None, :])
    wide = np.exp(-2 * np.pi * k * width) if wings == "lorentz" else np.exp(-2 * (np.pi * k * width) ** 2)
    black = float(np.mean(stack.black))

    def change(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        for c in range(v.shape[2]):
            big = cv2.copyMakeBorder(v[..., c] - black, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            out[..., c] = np.fft.irfft2(np.fft.rfft2(big) * (1 - part + part * wide), s=big.shape)[pad:-pad, pad:-pad] + black
        return out
    return _all(stack, change)


def _error(f: Finisher, truth: np.ndarray, soft: float = 1.0) -> float:
    """How far the finished picture (linear) is from the truth, as a part of it."""
    lin, used, _ = f.linear(FinishSettings())
    t = cv2.GaussianBlur(truth * np.array(used.balance, np.float32), (0, 0), soft)
    k = float((lin * t).sum() / (lin ** 2).sum())
    return float(np.sqrt(((lin * k - t) ** 2).mean() / (t ** 2).mean()))


def _rise(image: np.ndarray, o: Outline, start: float = 1.0) -> float:
    """The largest rise of the brightness anywhere on a way outwards from the limb, of 255: 0 when the light only falls."""
    x = np.arange(start, 25.0, 1.0)
    chans = image[..., None] if image.ndim == 2 else image
    most = 0.0
    for c in range(chans.shape[2]):
        rays = disk.unwrap(np.ascontiguousarray(chans[..., c]), o, x) * 255
        most = max(most, float((rays - np.minimum.accumulate(rays, axis=1)).max()))
    return most


# ---------------------------------------------------------------- the blur, haze and the sky
@pytest.mark.parametrize("blur", [Blur(3.0, 1.0), Blur(4.0, 1.2), Blur(4.0, 5 / 3)])
def test_the_blur_is_read_from_the_limb_although_its_wings_reach_into_the_sky(blur):
    truth, o, stack = _stack(blur=blur)
    p = Finisher(stack).prepared()
    assert p["limb"] is not None and p["limb"].blur_of(1).fwhm(1) == pytest.approx(blur.fwhm(), rel=0.15)


def test_the_blur_that_is_taken_out_is_a_little_narrower_than_the_limb_says(jupiter):
    """On the bench that comes nearest to the truth. Every colour alike, and a width that is typed in is taken as it is."""
    f = jupiter[2] if isinstance(jupiter[2], Finisher) else Finisher(jupiter[2])
    p = f.prepared()
    said, taken = ([b(c).fwhm(c) for c in range(3)] for b in (p["limb"].blur_of, p["blurs"].__getitem__))
    assert p["blurs"][1].source == "limb" and taken[1] == pytest.approx(LIMB_BLUR * said[1], rel=0.01)
    assert taken == pytest.approx([LIMB_BLUR * v for v in said], rel=0.02)
    asked = f.finish(FinishSettings(psf_fwhm=said[1] * (p["scale"] or 1.0)))
    assert asked.info["blur_px"] == pytest.approx(said[1], rel=0.01) and asked.info["blur_from"] == "typed in"


def _soft_edged(noise: float, inside: Blur = Blur(3.0, 1.2), edge: Blur = Blur(5.0, 1.2)) -> tuple[np.ndarray, Outline, Stack]:
    """A planet whose limb is softer than the detail inside, as on real recordings of Mars and Jupiter."""
    truth, o, sharp = _stack(radius=85, blur=inside, noise=noise)
    _, _, soft = _stack(radius=85, blur=edge, noise=noise)
    y, x = np.mgrid[:truth.shape[0], :truth.shape[1]].astype(np.float32)
    a = math.radians(o.pole_deg)
    dx, dy = x - o.cx, y - o.cy
    rho = np.hypot(dx * math.cos(a) + dy * math.sin(a), (dx * math.sin(a) - dy * math.cos(a)) / o.ratio) / o.radius
    part = np.clip((rho - 0.78) / 0.12, 0, 1)[..., None]
    mix = lambda u, v: ((1 - part) * u + part * v).astype(np.float32)  # noqa: E731
    return truth, o, replace(sharp, image=mix(sharp.image, soft.image), half_a=mix(sharp.half_a, soft.half_a),
                             half_b=mix(sharp.half_b, soft.half_b))


@pytest.mark.parametrize("part", [0.0, 0.06, 0.2])
def test_a_limb_softer_than_the_detail_is_not_taken_for_the_blur(part):
    """Mars of 10 December 2022 (11 inch) was sharpened with the blur of its soft limb, twice too strong at 0.8 arcsec: dark and
    bright rims beside every edge. A little haze had switched the check off."""
    truth, o, stack = _soft_edged(0.0004)
    f = Finisher(_hazed(stack, part, 20.0, "gauss") if part else stack)
    p = f.prepared()
    limb, used = p["limb"].blur_of(1).fwhm(1), p["blurs"][1].fwhm(1)
    assert p["blurs"][1].source == "limb and detail"
    assert limb > 1.25 * 3.0 and 2.85 < used < 0.9 * limb  # (3.0 is right; the detail only says how wide the blur is at most)
    where = trial.inside(o, truth.shape, 0, 0.7)

    def error(width: float) -> float:
        lin, was, _ = f.linear(FinishSettings(psf_fwhm=width * (p["scale"] or 1.0)))
        t = cv2.GaussianBlur(truth * np.array(was.balance, np.float32), (0, 0), 1.0)
        k = float((lin * t)[where].sum() / (lin ** 2)[where].sum())
        return float(np.sqrt(((lin * k - t)[where] ** 2).mean()))
    assert error(used) < 0.9 * error(LIMB_BLUR * limb)


def test_the_detail_takes_no_more_than_a_quarter_off_the_blur_of_the_limb():
    """On a simulated Mars with rough ground the detail said "no blur by the air at all", from many sure sizes: 3.5 points of 100
    worse than the right blur."""
    _, _, stack = _soft_edged(0.0004, Blur(1.5, 1.2), Blur(5.0, 1.2))
    p = Finisher(stack).prepared()
    limb = p["limb"].blur_of(1).fwhm(1)
    assert p["blurs"][1].source == "limb and detail"
    assert p["blurs"][1].fwhm(1) == pytest.approx(LIMB_BLUR * LEAST_OF_LIMB * limb, rel=0.01)


@pytest.mark.parametrize("noise", [0.004, 0.006])
def test_with_fewer_sure_sizes_the_detail_still_takes_a_little_off_a_soft_limb(noise):
    """Two simulated Mars with a soft limb and 6 to 7 sure sizes lost 11 to 13 points of 100, finished, while only many sizes
    counted: they were sharpened by a third too much."""
    _, _, stack = _soft_edged(noise)
    p = Finisher(stack).prepared()
    limb, used = p["limb"].blur_of(1).fwhm(1), p["blurs"][1].fwhm(1)
    assert p["blurs"][1].source == "limb and detail"
    assert limb > 1.25 * 3.0 and 2.85 < used < 0.85 * limb  # (3.0 is right)


@pytest.mark.parametrize("noise", [0.003, 0.008])
def test_detail_that_says_little_does_not_overrule_the_limb(noise):
    """From a few sure sizes the detail can say "no blur at all": the blur of the limb stays."""
    truth, o, stack = _stack(radius=60, blur=Blur(5.0, 1.2), noise=noise)
    p = Finisher(stack).prepared()
    assert p["blurs"][1].source == "limb" and p["blurs"][1].fwhm(1) == pytest.approx(5.0, rel=0.2)


@pytest.mark.parametrize("part, width, wings",
                         [(0.05, 10, "gauss"), (0.2, 10, "gauss"), (0.2, 25, "gauss"), (0.1, 8, "lorentz"),
                          (0.2, 20, "lorentz")])
def test_haze_around_a_planet_does_not_pass_for_blur(jupiter, part, width, wings):
    truth, o, stack, clear = jupiter
    f = Finisher(_hazed(stack, part, width, wings))
    found, usual = (g.linear(FinishSettings())[2]["blur_px"] for g in (f, clear))
    assert 0.8 * usual < found < 1.3 * usual
    assert _error(f, truth) < 1.4 * _error(clear, truth)
    # and the haze does not become streaks in the sky
    image = f.finish(FinishSettings()).image
    assert _rise(image, o) < 2.0 and image[trial.inside(o, image.shape, 1.2, 9.0)].max() * 255 < 3.0


@pytest.mark.parametrize("part, width, wings",
                         [(0.35, 40, "gauss"), (0.5, 25, "gauss"), (0.5, 20, "lorentz"), (0.35, 15, "gauss")])
def test_thick_haze_does_not_pass_for_blur_either(jupiter, part, width, wings):
    """A third to a half of the light spread wide. The glow was fitted as blur: the blur came out 1.5 to 2.6 times too wide
    (6.0, 8.6 and 5.9 px for the first three, where it is 4.0), and the picture four to eight times as far from the truth."""
    truth, o, stack, clear = jupiter
    f = Finisher(_hazed(stack, part, width, wings))
    blur = f.prepared()["blurs"][1]
    assert blur.fwhm(1) == pytest.approx(WINGS.fwhm(), rel=0.15)
    assert blur.halo == pytest.approx(part, abs=0.12)  # the glow is found, and taken out with the blur
    assert _error(f, truth) < 1.6 * _error(clear, truth)


@pytest.mark.parametrize("part", [0.25, 0.5])
def test_the_glow_round_a_small_disk_is_measured(part):
    """Its model ended 0.6 radii outside the disk, where a glow does not: a quarter of the light was taken for nearly a half."""
    _, _, stack = _stack("jupiter", 40, Blur(2.2, 1.1))
    halo = Finisher(_hazed(stack, part, 25, "gauss")).prepared()["blurs"][1].halo
    assert halo == pytest.approx(part, abs=0.08)


def test_the_sky_is_empty_in_thick_haze():
    """A glow that falls slowly and reaches further than the limb of a small disk can tell. What the model of it leaves in
    the sky is glow still: it stayed as a grey ring round the planet, a twentieth as bright as the planet, and the picture
    was twice as far from the truth."""
    truth, o, stack = _stack("jupiter", 40, Blur(2.2, 1.1))
    truth = truth.mean(axis=2)
    stack = replace(stack, image=stack.image.mean(axis=2), half_a=stack.half_a.mean(axis=2), half_b=stack.half_b.mean(axis=2))
    pad, (h, w) = 160, truth.shape
    y, x = np.mgrid[:h + 2 * pad, :w + 2 * pad]
    aureole = 1.0 / (1.0 + (np.hypot(np.minimum(y, h + 2 * pad - y), np.minimum(x, w + 2 * pad - x)) / 30.0) ** 2) ** 1.25
    wide = np.fft.rfft2(aureole / aureole.sum()).real

    def change(v: np.ndarray) -> np.ndarray:
        big = cv2.copyMakeBorder(v - stack.black, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        hazed = np.fft.irfft2(np.fft.rfft2(big) * (0.5 + 0.5 * wide), s=big.shape)[pad:-pad, pad:-pad]
        return (hazed + stack.black).astype(np.float32)

    def error(f: Finisher) -> tuple[float, np.ndarray]:
        lin, _, _ = f.linear(FinishSettings())
        t = cv2.GaussianBlur(truth, (0, 0), 1.0)
        k = float((lin * t).sum() / (lin ** 2).sum())
        return float(np.sqrt(((lin * k - t) ** 2).mean() / (t ** 2).mean())), lin
    f = Finisher(_all(stack, change))
    assert 0.25 < f.prepared()["blurs"][0].halo < 0.62  # (the middle of such a glow is as narrow as the blur's own wings)
    far, lin = error(f)
    yy, xx = np.mgrid[:h, :w]
    assert float(lin[np.hypot(xx - o.cx, yy - o.cy) > o.radius + 12].max()) < 0.002 * float(lin.max())
    assert far < 1.2 * error(Finisher(stack))[0]


def test_a_clear_planet_has_no_glow(jupiter):
    blur = jupiter[3].prepared()["blurs"][1]
    assert blur.halo == 0 and blur.halo_mix == () and blur.halo_reach == 0


def test_a_glow_of_several_widths():
    """The blur's transfer with a glow: what is not spread stays, and each part of the glow fades at its own size."""
    k = np.array([0.0, 0.004, 0.02, 0.2], np.float32)
    one, mixed = Blur(0.0, halo=0.3, halo_px=20.0), Blur(0.0, halo=0.3, halo_px=20.0, halo_mix=((0.5, 20.0), (0.5, 60.0)))
    gauss = lambda px: np.exp(-2 * (np.pi * px * k) ** 2)  # noqa: E731
    assert np.allclose(one.otf(k), 0.7 + 0.3 * gauss(20.0), atol=1e-6)
    assert np.allclose(mixed.otf(k), 0.7 + 0.15 * gauss(20.0) + 0.15 * gauss(60.0), atol=1e-6)
    assert mixed.halo_reach == 60.0 and one.halo_reach == 20.0 and mixed.otf(k)[-1] == pytest.approx(0.7)
    # a glow hardly changes how wide the blur is at half its height
    assert replace(WINGS, halo=0.3, halo_px=40.0).fwhm() == pytest.approx(WINGS.fwhm(), rel=0.02)


def test_the_border_with_few_frames_has_no_streaks(jupiter):
    """Haze that drifts through leaves another sky level where only some of the frames lie."""
    truth, o, stack, _ = jupiter
    h, w = stack.image.shape[:2]
    few = np.zeros((h, w), bool)
    few[:9] = few[:, -7:] = True
    # a few frames each on top of the others: steps along the border
    level = (0.012 * few * (1 + 0.5 * np.sin(np.arange(w) / 3.0))).astype(np.float32)[..., None]
    s = replace(_all(stack, lambda v: v + level), weight=np.where(few, 250, 1000).astype(np.float32))
    assert float(Finisher(s).finish(FinishSettings()).image[few].max()) * 255 < 2.0


@pytest.mark.parametrize("key, colours", [("jupiter", True), ("mars", True), ("mars", False)])
def test_the_sky_beside_a_limb_falls_to_black_without_dots(key, colours):
    blur = Blur(3.0, 1.2, (0.22, 0.26, 0.30), 0.3) if colours else Blur(4.0, 1.2)
    truth, o, stack = _stack(key, blur=blur, noise=0.006)
    if not colours:
        stack = replace(_all(stack, lambda v: v[..., 0]), black=float(np.mean(stack.black)))
    image = finisher_for(stack).finish(FinishSettings()).image
    assert _rise(image, o) < 1.5


def _bluish_mars(larger: float = 1.0, key: str = "mars") -> tuple[np.ndarray, Outline, Stack]:
    """Mars with haze at its limb: blue darkens less towards it than red. larger: the blue disk is so many times the others."""
    truth, o, scale = trial.planet(key, 70, (250, 260), datetime(2022, 12, 10, 3, tzinfo=timezone.utc))
    mu = np.sqrt(np.clip(1.0 - _radius(truth.shape, o) ** 2, 0.02, 1.0))
    truth = truth * np.dstack([np.ones_like(mu), mu ** -0.1, mu ** -0.35]).astype(np.float32)
    if larger != 1.0:
        m = np.float32([[larger, 0, o.cx * (1 - larger)], [0, larger, o.cy * (1 - larger)]])
        truth[..., 2] = cv2.warpAffine(np.ascontiguousarray(truth[..., 2]), m, truth.shape[1::-1], flags=cv2.INTER_LINEAR)
    meta = Meta()
    meta.put("object", key, "file")
    return truth, o, trial.observed(truth, Blur(4.0, 1.2), 0.0006, outline=o, scale=scale, meta=meta)


def _radius(shape: tuple, o: Outline) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (np.hypot(xx - o.cx, yy - o.cy) / o.radius).astype(np.float32)


def _blue_to_red(img: np.ndarray, o: Outline, lo: float, hi: float) -> float:
    """At so many radii from the middle, as a part of what it is on the disk."""
    r = _radius(img.shape, o)
    there, disk_ = img[(r > lo) & (r < hi)].mean(axis=0), img[r < 0.6].mean(axis=0)
    return float((there[2] / disk_[2]) / max(there[0] / disk_[0], 1e-6))


def _edge_width(img: np.ndarray, o: Outline) -> float:
    """Over how many px the light falls from 80 to 20 % of what it is just inside the limb."""
    r, lum = _radius(img.shape, o), img.mean(axis=2)
    at = np.arange(0.9, 1.15, 0.005)
    v = np.array([np.median(lum[np.abs(r - x) < 0.008]) for x in at]) / np.median(lum[(r > 0.84) & (r < 0.88)])
    return float(np.interp(-0.2, -v, at) - np.interp(-0.8, -v, at)) * o.radius


def test_the_limb_of_mars_is_soft_and_keeps_its_own_colour(monkeypatch):
    """The haze over the limb of Mars is real: bluish, and with no hard edge. The rim of another planet takes its colour from
    the disk just inside it."""
    truth, o, stack = _bluish_mars()
    f = Finisher(stack)
    lin = f.linear(FinishSettings())[0]
    monkeypatch.setattr("planetary_stacker.finish.finish.AIRY", ())
    plain = Finisher(stack).linear(FinishSettings())[0]
    true = _blue_to_red(truth, o, 0.94, 0.98)
    assert _blue_to_red(lin, o, 0.94, 0.98) == pytest.approx(true, rel=0.10)
    assert _blue_to_red(plain, o, 0.94, 0.98) < 0.8 * true
    assert _edge_width(lin, o) > _edge_width(plain, o)
    d, blur = f.prepared()["detail"], f.prepared()["blurs"][1].fwhm(1)
    own = f.prepared()["soft_rim"]
    assert own == pytest.approx(AIRY_EDGE * blur) and _clean_edge(d, blur, own) * 2.355 == pytest.approx(own)
    assert _clean_edge(d, blur, own) > 1.2 * _clean_edge(d, blur)
    assert _rise(lin, o) < 1.0  # (no second ring outside)


def _small_mars(soft: float, key: str | None, radius: float = 20) -> tuple[np.ndarray, Outline, Stack]:
    """A small Mars with an edge of its own that is so soft (px at half height; 0: a hard one). key: what the stack says it is."""
    size = int(2 * radius + 70)
    truth, o, scale = trial.planet("mars", radius, (size, size + 10), datetime(2022, 12, 10, 3, tzinfo=timezone.utc))
    if soft:
        part = np.clip((_radius(truth.shape, o) - 0.80) / 0.12, 0, 1)[..., None]
        truth = ((1 - part) * truth + part * cv2.GaussianBlur(truth, (0, 0), soft / 2.355)).astype(np.float32)
    meta = Meta()
    if key:
        meta.put("object", key, "file")
    return truth, o, trial.observed(truth, Blur(4.0, 1.0), 0.001, outline=o, scale=scale, meta=meta)


@pytest.mark.parametrize("key", ["mars", None])
def test_a_small_mars_with_a_soft_edge_keeps_it_soft(key, monkeypatch):
    """Two simulated Mars of 35 and 40 px in haze came out with an edge cut off hard: 20 and 58 points of 100, where the edge as
    soft as it is gives 45 and 72. The blur was not to blame: with the right one the edge was as hard."""
    truth, o, stack = _small_mars(9.0, key)
    f = Finisher(stack)
    assert f.prepared()["airy"] and (key or f.prepared()["limb"].blur.shape > AIRY_SHAPE)
    lin = f.linear(FinishSettings())[0]
    monkeypatch.setattr("planetary_stacker.finish.finish.AIRY_EDGE", 0.3)
    hard = Finisher(stack).linear(FinishSettings())[0]
    true = _edge_width(truth, o)
    assert abs(_edge_width(lin, o) - true) < 0.6 * abs(_edge_width(hard, o) - true)


@pytest.mark.parametrize("soft, radius, narrower", [(9.0, 20, True), (0.0, 20, False), (9.0, 60, False), (3.0, 7, False)])
def test_a_part_of_a_small_soft_limb_is_not_blur(soft, radius, narrower):
    """A soft edge of the planet's own passes for blur on a small disk. On a larger one the limb is right, and on a dot it does not
    say of what shape the blur is."""
    p = Finisher(_small_mars(soft, "mars", radius)[2]).prepared()
    said, used = p["limb"].blur_of(1).fwhm(1), p["blurs"][1].fwhm(1)
    assert (p["blurs"][1].source == "soft limb") == narrower
    if narrower:
        assert abs(used - 4.0) < abs(LIMB_BLUR * said - 4.0) and used == pytest.approx(0.7 * LIMB_BLUR * said, rel=0.02)
        assert p["soft_rim"] > AIRY_EDGE * used  # (the edge stays as soft as the limb says)


def test_a_planet_without_a_name_has_a_hard_edge_unless_its_limb_says_otherwise():
    assert not Finisher(_small_mars(0.0, None)[2]).prepared()["airy"]
    stack = _stack(radius=30)[2]
    stack.meta.pop("object")
    assert not Finisher(stack).prepared()["airy"]


@pytest.mark.parametrize("larger, own", [(1.02, True), (1.08, False)])
def test_a_blue_disk_drawn_larger_gives_mars_no_blue_ring(larger, own, monkeypatch):
    """A lens can draw one colour larger. A little of that is taken out at the rim; with much of it the rim's own colour says
    nothing, and it gets that of the disk."""
    _, o, fitting = _bluish_mars()
    _, _, stack = _bluish_mars(larger)
    usual = _blue_to_red(Finisher(fitting).linear(FinishSettings())[0], o, 1.0, 1.02)
    f = Finisher(stack)
    found = _blue_to_red(f.linear(FinishSettings())[0], o, 1.0, 1.02)
    assert f.prepared()["airy"] == own
    monkeypatch.setattr("planetary_stacker.finish.finish.RIM_APART", 9.0)
    monkeypatch.setattr("planetary_stacker.finish.finish.RIM_LOST", 9.0)
    believed = _blue_to_red(Finisher(stack).linear(FinishSettings())[0], o, 1.0, 1.02)
    assert found < 1.4 * usual and found < 0.6 * believed  # (1.3 and 0.5 times it)


# ---------------------------------------------------------------- disks that are not plain
@pytest.mark.parametrize("key, when, most", [("mars", (2026, 11, 15), 0.065), ("venus", (2026, 6, 1), 0.030),
                                             ("moon", (2026, 12, 18), 0.035)])
def test_a_disk_lit_from_the_side_ends_in_the_dark(key, when, most):
    truth, o, stack = _stack(key, 70, Blur(4.0, 5 / 3), when=when, outline=key != "moon")
    f = finisher_for(stack)
    assert _error(f, truth) < most
    image = f.finish(FinishSettings()).image
    night = cv2.dilate((truth.mean(axis=2) > 0.01).astype(np.uint8), np.ones((9, 9))) == 0
    assert image[night].max() * 255 < 3.0  # no light where there is none


@pytest.mark.parametrize("wrong", [{}, {"mirrored": True}, {"turn": 180.0}])
def test_the_model_is_lit_from_where_the_sun_stood(wrong):
    """Jupiter seven weeks before opposition: 9 degrees from the side. The side that fades out must not draw the outline in,
    whatever the stack says of north and of a mirror in the way."""
    truth, o, stack = _stack()
    stack = replace(stack, time=datetime(2026, 12, 20, 21, tzinfo=timezone.utc).timestamp())
    given = replace(o, mirrored=wrong.get("mirrored", o.mirrored), pole_deg=(o.pole_deg + wrong.get("turn", 0.0)) % 360)
    limb = Finisher(replace(stack, outline=given)).prepared()["limb"]
    view = PlanetView.for_time("jupiter", stack.time, o)
    assert limb.sun is not None and math.degrees(limb.sun[0]) == pytest.approx(view.phase_angle, abs=0.01)
    # the direction as it lies on the picture
    e1, e2 = disk._axes(limb.outline)
    x, y = math.cos(limb.sun[1]) * e1 + math.sin(limb.sun[1]) * e2
    assert math.cos(math.atan2(x, -y) - math.radians(view.sun_deg)) > 0.99
    assert math.hypot(limb.outline.cx - o.cx, limb.outline.cy - o.cy) < 0.15 and abs(limb.outline.radius - o.radius) < 0.6
    plain = Finisher(replace(stack, time=None)).prepared()["limb"]
    assert plain.sun is None and math.hypot(plain.outline.cx - o.cx, plain.outline.cy - o.cy) > 1.0


def test_a_recording_with_a_wrong_time_is_not_lit_from_the_side():
    """At opposition the Sun is right behind us; the file says November, when it shone from 10 degrees beside."""
    truth, o, stack = _stack(when=(2027, 2, 11))
    wrong = replace(stack, time=datetime(2026, 11, 20, tzinfo=timezone.utc).timestamp())
    assert PlanetView.for_time("jupiter", wrong.time, o).phase_angle > 9
    assert Finisher(wrong).prepared()["limb"].sun is None
    never = replace(stack, time=1e15)
    assert Finisher(never).prepared()["limb"].sun is None


def _rim_lines(f: Finisher) -> float:
    """How strong thin lines are along the limb of the sharpened picture, a part of the disk's brightness."""
    f.linear(FinishSettings())
    p = f._without_moons(True, True)
    sh = next(v[1] for v in f._cache.values() if isinstance(v[1], dict) and "sharp" in v[1])
    rest, limb = (sh["sharp"] - sh["model"]).mean(axis=2) / p["level"], p["limb"]
    wide = limb.blur.fwhm(1)
    line = limb.along_limb(rest[..., None], 2.0 * wide, 0.5 * wide, 6.0, 0.8 * wide)
    return float(np.sqrt((disk.unwrap(line[..., 0], limb.outline, np.arange(-1.5 * wide, 0, 0.5)) ** 2).mean()))


def test_a_lopsided_blur_leaves_no_second_rim(monkeypatch):
    """A telescope that is a little out of collimation throws a part of the light to one side. The model's blur is round: what
    it leaves over is a thin line along the limb, not a second rim to sharpen. A moon's shadow close to the limb stays."""
    truth, o, stack = _stack(radius=110, when=(2027, 2, 11))
    y, x = np.mgrid[0:truth.shape[0], 0:truth.shape[1]]
    at = o.cx - 0.84 * o.radius, o.cy
    truth = truth * np.clip(np.hypot(x - at[0], y - at[1]) - 4.0, 0, 1)[..., None].astype(np.float32)

    def thrown(v: np.ndarray) -> np.ndarray:
        shift = np.array([[1, 0, 4.0], [0, 1, 2.0]], np.float32)
        return 0.75 * v + 0.25 * cv2.warpAffine(v, shift, v.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    stack = trial.observed(thrown(truth), WINGS, 0.002, outline=o, scale=stack.scale, meta=stack.meta)
    f = Finisher(stack)
    lines, x = _rim_lines(f), f.linear(FinishSettings())[0]
    monkeypatch.setattr("planetary_stacker.finish.finish.NO_GROUND", ())
    f = Finisher(stack)
    assert lines < 0.75 * _rim_lines(f)
    spot = int(round(at[1])), int(round(at[0])) + 1
    kept, was = (float(v[spot].mean() / v[spot[0], spot[1] + 30].mean()) for v in (x, f.linear(FinishSettings())[0]))
    assert kept < was + 0.03


def test_a_bright_polar_cap_does_not_bend_the_limb():
    truth, o, _ = _stack("mars", 60, when=(2027, 2, 19))
    h, w = truth.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    cap = trial.inside(o, truth.shape, 0, 1.0) & (np.hypot(x - o.cx, y - (o.cy - 0.97 * o.radius)) < 0.45 * o.radius)
    truth = np.where(cap[..., None], np.float32(0.6), 0.5 * truth)
    f = Finisher(trial.observed(truth, WINGS, 0.002, outline=o, meta=Meta()))
    found = f.prepared()["limb"]  # (none at all with the old measure of a steep edge: the cap's own)
    assert found is not None and found.blur.fwhm(1) == pytest.approx(WINGS.fwhm(), rel=0.2)
    assert math.hypot(found.outline.cx - o.cx, found.outline.cy - o.cy) < 1.0 and np.abs(found.shift).max() < 1.0


def test_the_limb_does_not_run_away_where_nothing_is_seen_of_it():
    """Where a part of the limb does not count, nothing held the slow waves round the disk. On a very blurred Mars they went
    1,800 px off, and the finishing stopped with an error."""
    t = np.arange(disk.N_ANGLES) * (2 * math.pi / disk.N_ANGLES)
    shift = 0.4 * np.cos(2 * t) + np.random.default_rng(2).normal(0, 0.3, len(t))
    all_round = disk._slow_round(shift, np.ones(len(t)))
    assert np.abs(all_round - 0.4 * np.cos(2 * t)).max() < 0.3
    for seen in (0.5, 0.25, 0.1):  # of the way round
        wgt = (t < seen * 2 * math.pi).astype(float)
        got = disk._slow_round(shift, wgt)
        there = got[wgt > 0]
        assert there.min() - disk.GAP <= got.min() and got.max() <= there.max() + disk.GAP
    assert np.isfinite(disk._slow_round(shift, np.zeros(len(t)))).all()


# ---------------------------------------------------------------- settings
def test_settings_changed_there_and_back_give_what_a_fresh_start_gives():
    truth, o, stack = _stack(radius=45)
    # low in the sky: the stacker took a colour shift out, so each colour is smeared too, and that switch does something
    stack = replace(stack, info={"colour_shift_px": {"red": (0.0, -2.0), "blue": (0.0, 3.0)}})
    assert any(math.hypot(*v) > 0.1 for v in Finisher(stack).prepared()["smear"])
    hand = [[2.0, 0.4], [1.8, 0.2], [1.2, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    base = FinishSettings()
    changes = [{"smear": False}, {"align_colours": False}, {"denoise": 0.0}, {"strength": 0.5}, {"linked": True},
               {"auto": False, "layers": hand}, {"auto": False, "layers": hand, "denoise": 2.0},
               {"auto": False, "layers": hand, "linked": True}, {"clean_limb": False}, {"psf_fwhm": 0.5}, {"method": "none"},
               {"balance": [1.2, 1.0, 0.8]}]
    fresh = [Finisher(stack).finish(replace(base, **c)) for c in changes]
    first = Finisher(stack).finish(base)
    f = Finisher(stack)
    for order in (range(len(changes)), reversed(range(len(changes)))):
        for i in order:
            got = f.finish(replace(base, **changes[i]))
            assert np.array_equal(got.image, fresh[i].image), changes[i]
            assert got.settings == fresh[i].settings, changes[i]
        assert np.array_equal(f.finish(base).image, first.image)


def test_by_hand_begins_with_the_picture_of_auto(jupiter):
    truth, o, stack, f = jupiter
    auto = f.finish(FinishSettings())
    begin = replace(FinishSettings(), auto=False, layers=[list(v) for v in auto.settings.layers])
    assert np.array_equal(f.finish(begin).image, auto.image)
    assert np.array_equal(f.finish(FinishSettings(auto=False)).image, auto.image)  # (no layers given yet)
    # a small step of one slider is a small step of the picture, and the way to "all layers at 1" ends at the plain stack
    one = replace(begin, layers=[[begin.layers[0][0] + 0.05, begin.layers[0][1]], *begin.layers[1:]])
    lit = f.prepared()["lit"]
    assert 0 < np.abs(f.finish(one).image - auto.image)[lit].mean() * 255 < 0.5
    plain = f.linear(FinishSettings(auto=False, layers=ONES, clean_limb=False))[0]
    unsharp = f.linear(FinishSettings(method="none", clean_limb=False, denoise=0.0))[0]
    assert np.allclose(plain, unsharp, atol=1e-5)


def test_noise_out_for_all_layers_counts_by_hand_too(jupiter):
    truth, o, stack, f = jupiter
    six = [[2.5, 0.6], [2.5, 0.6], [1.5, 0.3], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    hand = FinishSettings(auto=False, clean_limb=False, layers=six)
    where = trial.inside(o, truth.shape, 0, 0.9)
    fine = [float(np.std(trial.bands(f.linear(replace(hand, denoise=v))[0], 2)[0][where])) for v in (0.0, 1.0, 2.0)]
    assert fine[0] > 1.03 * fine[1] > 1.03 * fine[2]


def test_the_picture_before_is_the_same_by_hand(jupiter):
    truth, o, stack, f = jupiter
    auto = f.finish(FinishSettings())
    hand = f.finish(FinishSettings(auto=False, white=auto.settings.white, layers=[[3.0, 0.2]] * 3 + [[1.0, 0.0]] * 3))
    assert np.array_equal(f.before(hand.settings), f.before(auto.settings))


def test_the_blur_that_was_found_typed_in_changes_nothing(jupiter):
    truth, o, stack, f = jupiter
    auto = f.finish(FinishSettings())
    typed = f.finish(FinishSettings(psf_fwhm=auto.settings.psf_fwhm))
    assert np.abs(typed.image - auto.image).max() * 255 < 0.1
    assert np.abs(f.finish(auto.settings).image - auto.image).max() * 255 < 0.1  # and so for all settings as used


# ---------------------------------------------------------------- stopping, and pictures with holes
def test_stopped_in_the_middle_and_begun_again():
    stack = _stack(radius=45)[2]
    stack = replace(_all(stack, lambda v: v[..., 1]), black=0.02)
    s = FinishSettings(method="richardson-lucy")
    want = Finisher(stack).finish(s)
    steps: list[float] = []
    Finisher(stack).finish(s, Job(lambda done, _text: steps.append(done)))
    assert steps == sorted(steps) and len(steps) > want.info["richardson_lucy_rounds"]  # (each round listens to Stop)
    g = Finisher(stack)
    for after in (1, 4, len(steps) // 2):  # (what was done before a stop is kept: the next run has fewer steps)
        left, job = [after], Job()

        def count(_done, _text, left=left, job=job):
            left[0] -= 1
            if left[0] == 0:
                job.stop()
        job._on = count
        with pytest.raises(Stopped):
            g.finish(s, job)
    assert np.array_equal(g.finish(s).image, want.image)


def test_a_place_without_a_number_is_an_empty_place(jupiter):
    truth, o, stack, f = jupiter
    hole = (slice(4, 6), slice(30, 33))
    bad = _all(stack, np.copy)
    bad.image[hole], bad.half_a[hole], bad.half_b[4, 31] = np.nan, np.inf, np.nan
    pic = finisher_for(bad).finish(FinishSettings())
    assert np.isfinite(pic.image).all() and not pic.image[hole].any()
    lit = f.prepared()["lit"]
    assert np.abs(pic.image - f.finish(FinishSettings()).image)[lit].max() * 255 < 1.0
    assert np.isnan(bad.image[4, 31]).all()  # (the stack itself is left as it is)


@pytest.mark.parametrize("name", ["", "jupiter", "sun"])
def test_a_black_stack_and_a_white_one(name):
    meta = Meta()
    if name:
        meta.put("object", name, "file")
    for level in (0.0, 1.0):
        v = np.full((80, 90, 3), level, np.float32)
        s = Stack(v, v.copy(), v.copy(), np.ones(v.shape[:2], np.float32), black=0.0, meta=meta)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for auto in (True, False):
                image = finisher_for(s).finish(FinishSettings(auto=auto)).image
                assert np.isfinite(image).all() and 0.0 <= image.min() and image.max() <= 1.0


@pytest.mark.parametrize("cut, given, most", [("touching", True, 1), ("half", True, 5), ("half", False, 9),
                                              ("both sides", False, 9)])
def test_a_planet_cut_off_by_the_frame_is_finished_as_in_the_whole_picture(jupiter, cut, given, most):
    # half a disk was finished with a blur of 5.9 px for 3.5 and a white level 42 % too high, and a bright line ran along the
    # frame; without an outline (it is not found on half a disk) the sky was full of dots
    _, o, stack, whole = jupiter
    h, w = stack.image.shape[:2]
    y0, x0, x1 = {"touching": (int(o.cy - o.radius * o.ratio) - 1, 0, w), "half": (int(o.cy), 0, w),
                  "both sides": (0, int(o.cx - 60), int(o.cx + 60))}[cut]

    def cropped(a: np.ndarray) -> np.ndarray:
        return a[y0:h, x0:x1].copy()
    part = replace(_all(stack, cropped), weight=cropped(stack.weight),
                   outline=replace(o, cx=o.cx - x0, cy=o.cy - y0) if given else None)
    got, full = Finisher(part).finish(FinishSettings()), whole.finish(FinishSettings())
    ref = cropped(full.image)
    by, bx = np.indices(ref.shape[:2])
    line = np.minimum.reduce([by, by[::-1], bx, bx[:, ::-1]])
    lit = ref.mean(axis=2) > 0.3
    off = np.abs(got.image - ref).mean(axis=2) * 255
    assert off[lit].mean() < most and (off[lit & (line < 3)] > 35).sum() < 5
    away = np.hypot(bx + x0 - o.cx, by + y0 - o.cy) > o.radius + 8
    assert (got.image[away].max(axis=1) * 255 > 3).mean() < 0.002


@pytest.mark.parametrize("margin", [30, 16, 10])
def test_little_sky_around_a_hazy_planet_is_enough(jupiter, margin):
    # rays that left the picture repeated its last pixel as if it were sky: the blur went from 3.8 px with 50 px of sky to 5.9
    truth, o, stack, _ = jupiter
    hazy = _hazed(stack, 0.2, 20.0, "lorentz")
    usual = Finisher(hazy).linear(FinishSettings())[2]["blur_px"]
    y0, y1 = int(o.cy - o.radius * o.ratio) - margin, int(o.cy + o.radius * o.ratio) + margin
    x0, x1 = int(o.cx - o.radius) - margin, int(o.cx + o.radius) + margin

    def cropped(a: np.ndarray) -> np.ndarray:
        return a[y0:y1, x0:x1].copy()
    f = Finisher(replace(_all(hazy, cropped), weight=cropped(stack.weight), outline=replace(o, cx=o.cx - x0, cy=o.cy - y0)))
    assert f.linear(FinishSettings())[2]["blur_px"] == pytest.approx(usual, rel=0.08)
    assert _error(f, cropped(truth)) < 0.024


def undated_saturn(radius=50.0, fwhm=5.0, noise=0.004):
    """A Saturn nobody knows the time of: its outline is that of the rings and the globe together."""
    truth, globe, _ = trial.planet("saturn", radius, (260, 300), datetime(2021, 8, 2, tzinfo=timezone.utc))
    base = from_telescope(None, None, None, True)
    lo, hi = 0.05, 20.0
    for _ in range(30):
        see = 0.5 * (lo + hi)
        lo, hi = (see, hi) if base.with_seeing(see).fwhm(1) < fwhm else (lo, see)
    both = Outline(globe.cx, globe.cy, 1.9 * radius, 0.4, globe.pole_deg)
    st = trial.observed(truth, base.with_seeing(see), noise, outline=both)
    st.meta.put("object", "saturn", "file")
    return truth, globe, st


@pytest.mark.parametrize("fwhm", [4.0, 6.0])
def test_a_saturn_without_a_time_is_found_by_its_rings_and_measured_at_its_edge(fwhm):
    truth, globe, st = undated_saturn(fwhm=fwhm)
    p = Finisher(st).prepared()
    o = p["outline"]
    assert math.hypot(o.cx - globe.cx, o.cy - globe.cy) < 1.5 and o.radius == pytest.approx(globe.radius, rel=0.03)
    assert p["limb"] is None and p["blurs"][1].source == "limb" and p["blurs"][1].fwhm(1) == pytest.approx(fwhm, rel=0.15)


def test_no_lines_are_left_in_the_sky_round_a_saturn_without_a_time():
    """The rings' outline was taken for the edge of a disk: arcs of light stood in the sky beside the rings."""
    truth, _, st = undated_saturn()
    out = Finisher(st).finish(FinishSettings()).image.mean(axis=2)
    lit = cv2.GaussianBlur(truth.mean(axis=2), (0, 0), 1.0) > 0.02 * truth.max()
    away = cv2.distanceTransform((~lit).astype(np.uint8), cv2.DIST_L2, 5)
    assert out[away > 4].max() < 0.02 and out[lit].max() > 0.7


def test_a_line_beside_the_edge_goes_and_a_moon_and_what_lies_in_a_gap_stay():
    y, x = np.mgrid[0:220, 0:300].astype(np.float32)
    r, rho = np.hypot(x - 150, y - 110), np.hypot(x - 150, (y - 110) / 0.8)
    body = (r < 30) | ((rho > 55) & (rho < 75))
    beyond = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5) - 0.5
    line = 0.05 * np.exp(-0.5 * ((rho - 84) / 1.5) ** 2) * (y < 90)
    moon = 0.05 * np.exp(-0.5 * ((x - 150) ** 2 + (y - 188) ** 2) / 1.8 ** 2)
    inner = 0.05 * np.exp(-0.5 * ((rho - 45) / 1.5) ** 2)
    gone = _lines_beside((line + moon + inner).astype(np.float32), beyond.astype(np.float32), 4.0)
    left = line + moon + inner - gone
    assert left[(line > 0.02)].max() < 0.02
    assert left[188, 150] > 0.045 and left[(inner > 0.04)].min() > 0.035


def test_a_disk_of_a_few_pixels_is_not_made_softer_than_it_was():
    """Uranus, or Mars far away: no detail can be measured on it, and its edge was then drawn as soft as could be."""
    truth, outline, scale = trial.planet("mars", 8.0, (90, 96))
    f = Finisher(trial.observed(truth, Blur(2.0), 0.004, outline=outline, scale=scale))
    made, plain = f.finish(), f.finish(FinishSettings(method="none", denoise=0.0))

    def off(a: np.ndarray) -> float:  # (brightness alone, each as its own brightest part)
        x, aim = a.mean(axis=2), truth.mean(axis=2) ** (1 / made.settings.gamma)
        return float(np.sqrt(np.mean((x / np.percentile(x, 99.5) - aim / np.percentile(aim, 99.5)) ** 2)))
    assert off(made.image) < 0.75 * off(plain.image)


SMALL = [("uranus", 5, 3.0), ("uranus", 5, 5.0), ("neptune", 4, 4.0), ("neptune", 6, 7.0), ("mars", 7, 5.0), ("uranus", 9, 9.0), ("mars", 12, 7.0)]


@pytest.mark.parametrize("key, radius, blur", SMALL)
@pytest.mark.parametrize("larger", [1.0, 1.6])
def test_the_blur_of_a_planet_of_a_few_pixels_is_read_from_its_edge(key, radius, blur, larger):
    """Also when the outline that the stacker drew holds all of its blurred light, and is far too large."""
    _, o, stack = _stack(key, radius, Blur(blur))
    stack.outline = replace(o, radius=larger * radius)
    f = Finisher(stack)
    p, info = f.prepared(), f.finish(FinishSettings()).info
    assert p["limb"] is not None and info["blur_from"].startswith("limb")
    assert info["blur_px"] == pytest.approx(blur, rel=0.22)
    assert p["limb"].outline.radius == pytest.approx(radius, rel=0.2)


def test_the_model_of_a_small_disk_ends_in_a_dark_sky():
    """The sky beside a planet of a few pixels is measured many radii away: the model has to know how dark it is there."""
    radius, blur, fine = 5.0, Blur(5.0), 4
    y, x = np.mgrid[-256:256, -256:256].astype(np.float64) / fine
    sharp = np.sqrt(np.clip(1 - (x * x + y * y) / radius ** 2, 0, 1)) ** 0.7
    k = np.hypot(np.fft.fftfreq(512)[:, None], np.fft.rfftfreq(512)[None, :]) * fine
    seen = np.fft.irfft2(np.fft.rfft2(sharp) * blur.otf(k.astype(np.float32)), s=(512, 512))[256, 256:]
    at = np.array([-5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0, 40.0])
    want = np.interp(radius + at, np.arange(256) / fine, seen)
    assert np.abs(disk.profile_model(at, radius, 0.7, blur)[0] - want).max() < 0.006


@pytest.mark.parametrize("key, radius, blur", SMALL)
def test_a_planet_of_a_few_pixels_gets_no_rings_and_no_hole(key, radius, blur):
    """Many limbs look the same there. The one that fits best by chance had a dark middle, or one size in red and one in blue."""
    _, _, stack = _stack(key, radius, Blur(blur))
    limb = Finisher(stack).prepared()["limb"]
    assert np.ptp(limb.q) <= 2 * disk.APART[0][0] + 1e-6 and np.ptp(limb.slope) <= 2 * disk.APART[0][1] + 1e-6
    assert np.ptp(limb.grow) <= 2 * disk.APART[0][2] * limb.outline.radius + 1e-6
    assert min(limb.slope) >= disk.SLOPES[0][0] - disk.APART[0][1] - 1e-6


def test_an_edge_that_runs_out_of_the_picture_of_it_is_none():
    """Saturn's rings in a recording without a name were taken for a disk, and the blur came out wider than the globe."""
    _, o, stack = _stack("uranus", 40, Blur(5.0))
    img, base = stack.image - stack.black, from_telescope(None, None, stack.scale, True)
    assert disk.fit_limb(img, o, base) is not None
    assert disk.fit_limb(img, replace(o, radius=40 / 1.45), base) is None


def test_dark_ground_in_haze_is_not_taken_for_sky():
    """A piece of the Moon without any sky: haze lies over it, and its darkest part must not become black."""
    rng = np.random.default_rng(3)
    ground = 0.35 + 0.10 * cv2.GaussianBlur(rng.standard_normal((260, 300)).astype(np.float32), (0, 0), 18) / 0.016
    ground = np.clip(ground, 0.12, 0.8).astype(np.float32)
    ground[:70, :80] = 0.12 + 0.03 * np.linspace(0, 1, 80, dtype=np.float32)  # a dark plain, a little uneven
    ground = cv2.GaussianBlur(ground, (0, 0), 6)
    a, b = (ground + 0.15 + 0.002 * rng.standard_normal(ground.shape).astype(np.float32) for _ in range(2))
    whole = np.full(ground.shape, 1000, np.float32)
    stack = Stack((a + b) / 2, a, b, whole, black=0.02, surface=True)
    made = Finisher(stack).finish(FinishSettings(method="none", denoise=0.0))
    assert np.percentile(made.image[10:60, 10:70], 5) > 0.05  # (it is dark, but there)
    shade = ground.copy()
    shade[:70, :80] = 0.0  # the same with a full shadow there: that is black
    shade = cv2.GaussianBlur(shade, (0, 0), 1) + 0.05
    a, b = (shade + 0.002 * rng.standard_normal(ground.shape).astype(np.float32) for _ in range(2))
    stack = Stack((a + b) / 2, a, b, whole, black=0.02, surface=True)
    made = Finisher(stack).finish(FinishSettings(method="none", denoise=0.0))
    assert abs(float(made.settings.black) - 0.05) < 0.003


def test_a_faint_arc_in_the_gap_beside_saturn_is_no_part_of_it():
    y, x = np.mgrid[0:200, 0:300].astype(np.float32)
    x, y = x - 150, y - 100
    ring = np.hypot(x, y / 0.45)
    saturn = (np.hypot(x, y) < 45) | ((ring > 85) & (ring < 125))
    beyond = _away(saturn)[..., None] - 0.5
    noise = np.random.default_rng(1).normal(0, 0.002, saturn.shape).astype(np.float32)
    arc = (ring > 77) & (ring < 82) & (x < 0) & (np.abs(y) < 15)  # a piece of the faint inner ring, on one side only
    corner = (x > 35) & (y < -20) & ~saturn & (ring < 85)  # ... and real light where globe and ring meet
    assert arc.any() and corner.any()
    kept = _sky_kept(noise + 0.1 * arc + 0.3 * corner, noise, 1.0, 4.0, beyond)[..., 0]
    assert kept[arc].max() < 0.7 and kept[arc & (beyond[..., 0] > 3)].max() < 0.05
    assert kept[cv2.erode(corner.astype(np.uint8), np.ones((3, 3))) > 0].min() > 0.95
    # a gap full of light is none: there the outline is wrong, and nothing is thrown away
    gap = ~saturn & (ring < 85)
    assert _sky_kept(noise + 0.1 * gap, noise, 1.0, 4.0, beyond)[..., 0][gap & (beyond[..., 0] > 3)].min() > 0.95

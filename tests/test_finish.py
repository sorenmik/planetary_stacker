"""The finishing against pictures with a known truth: a drawn Jupiter, blurred, with noise twice (two halves)."""
import math
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from planetary_stacker.finish import colour, detail, disk, light, trial, wavelets
from planetary_stacker.finish.blur import Blur, aperture_otf, freq_grid, from_spectrum
from planetary_stacker.finish.finish import (DOUBT, DOUBT_ROUGH, NOISE_BY_LAYER, Finisher, _colour_by_layer, doubt_of, finish,
                                              keep_weight)
from planetary_stacker.finish.recipe import built_in
from planetary_stacker.model import FinishSettings, Meta, Outline, Stack

TRUE_BLUR = Blur(3.0, 5 / 3, (0.30, 0.35, 0.40), 0.3)  # a telescope with a secondary mirror, and some seeing


@pytest.fixture(scope="module")
def jupiter():
    truth, outline, scale = trial.planet("jupiter", 100)
    meta = Meta()
    meta.put("object", "jupiter", "typed in")
    # the stacker's outline is a little off, as a real one would be
    rough = Outline(outline.cx + 1.5, outline.cy - 1, 97)
    stack = trial.observed(truth, TRUE_BLUR, noise=0.004, outline=rough, scale=scale, meta=meta)
    return truth, outline, stack, Finisher(stack)


def _unbalanced(f: Finisher, s: FinishSettings) -> np.ndarray:
    lin, used, _ = f.linear(s)
    return lin / np.array(used.balance, np.float32) if lin.ndim == 3 else lin


# ---------------------------------------------------------------- the parts
def test_blur_has_the_width_it_is_given_and_a_telescope_cuts_off():
    for shape in (1.0, 5 / 3, 2.0):
        assert Blur(4.0, shape).fwhm() == pytest.approx(4.0, abs=0.05)
    assert Blur(0.0, cutoff=(0.25,)).fwhm() == pytest.approx(1.03 / 0.25, rel=0.03)  # the Airy disk: 1.03 lambda / D
    k = np.array([0.0, 0.5, 1.0, 1.2], np.float32)
    assert aperture_otf(k, 0.0) == pytest.approx([1.0, 0.391, 0.0, 0.0], abs=0.01)  # the textbook value at half the cut-off
    assert aperture_otf(np.array([0.5], np.float32), 0.4)[0] < 0.391  # an obstruction costs contrast in the middle sizes
    psf = Blur(3.0).psf(33)
    assert psf.sum() == pytest.approx(1.0, abs=1e-4) and psf.argmax() == psf.size // 2


def test_layers_add_up_to_the_picture():
    rng = np.random.default_rng(2)
    img = rng.random((70, 90, 3), np.float32)
    layers, rest = wavelets.split(img)
    assert len(layers) == 6 and np.allclose(sum(layers) + rest, img, atol=1e-5)
    assert np.allclose(sum(wavelets.response((64, 64))), 1.0, atol=1e-5)
    one = wavelets.split(img[..., :1])[0][0]
    assert one.shape == (70, 90, 1)


def test_the_halves_agree_on_what_is_real_and_not_on_noise():
    rng = np.random.default_rng(3)
    real = cv2.GaussianBlur(rng.standard_normal((160, 160)).astype(np.float32), (0, 0), 3.0)
    real *= 0.05 / real.std()
    sigma = 0.01
    a = real + sigma * rng.standard_normal(real.shape).astype(np.float32)
    b = real + sigma * rng.standard_normal(real.shape).astype(np.float32)
    window = disk.soft_window(np.ones(real.shape, bool), 4, 12)
    d = detail.compare(a, b, window, scale=0.2)
    assert d.agreement[1] > 0.95 and abs(float(np.mean(d.agreement[-8:]))) < 0.1
    # the noise of the whole stack is half that of a half (in power), whatever the window
    assert float(np.median(d.noise)) == pytest.approx(sigma ** 2 / 2, rel=0.15)
    # a blur of sigma 3 px leaves nothing finer than about 8 px
    assert 4 < d.detail_px < 20 and d.detail_arcsec == pytest.approx(d.detail_px * 0.2)
    assert np.all(d.agreement_whole[:3] >= d.agreement[:3])
    assert set(d.curve()) >= {"period_px", "agreement", "limit", "detail_px"}
    nothing = detail.compare(sigma * rng.standard_normal(real.shape).astype(np.float32),
                             sigma * rng.standard_normal(real.shape).astype(np.float32), window)
    assert nothing.detail_px > 20  # two pictures of noise share nothing
    same = detail.compare(a, a, window)
    assert same.cut is None and same.detail_px == 2.0


def test_shared_patterns_are_not_taken_for_detail():
    # both halves hold the same fine pattern (as a camera's fixed pattern would be) on top of blurred detail
    rng = np.random.default_rng(4)
    blur = Blur(6.0)
    scene = rng.standard_normal((200, 200)).astype(np.float32)
    k = freq_grid(scene.shape)
    natural = np.fft.irfft2(np.fft.rfft2(scene) / np.maximum(k, 1e-3) ** 1.5, s=scene.shape)  # power ~ k^-3
    real = trial.blurred((natural / natural.std() * 0.05).astype(np.float32), blur)
    pattern = 0.0006 * rng.standard_normal(scene.shape).astype(np.float32)
    a = real + pattern + 0.0005 * rng.standard_normal(scene.shape).astype(np.float32)
    b = real + pattern + 0.0005 * rng.standard_normal(scene.shape).astype(np.float32)
    d = detail.compare(a, b, disk.soft_window(np.ones(scene.shape, bool), 4, 12))
    assert d.cut is None or d.detail_px < 3  # the halves "agree" down to the pixels
    d.trust(blur.otf(d.freq.astype(np.float32)))
    assert d.detail_px > 5 and d.cut_halves != d.cut  # but a blur of 6 px cannot have left that
    w = keep_weight(d, np.array([0.02, 0.4], np.float32))
    assert w[0] > 0.9 and w[1] < 0.05


def _through_two_blurs(strong: float = 0.05, noise: float = 0.0002) -> tuple[np.ndarray, list[np.ndarray], Blur]:
    """Detail seen through a stack's blur: sharp and less sharp frames together. (truth, halves, the wide blur alone)"""
    rng = np.random.default_rng(6)
    scene = rng.standard_normal((240, 240)).astype(np.float32)
    natural = np.fft.irfft2(np.fft.rfft2(scene) / np.maximum(freq_grid(scene.shape), 1e-3) ** 1.4, s=scene.shape)
    truth = (natural / natural.std() * strong).astype(np.float32)
    seen = 0.3 * trial.blurred(truth, Blur(5.0)) + 0.7 * trial.blurred(truth, Blur(7.0))
    return truth, [seen + noise * rng.standard_normal(seen.shape).astype(np.float32) for _ in range(2)], Blur(7.0)


def test_detail_that_came_through_the_narrow_middle_of_the_blur_is_kept():
    truth, (a, b), wide = _through_two_blurs()
    window = disk.soft_window(np.ones(truth.shape, bool), 4, 12)
    d = detail.compare(a, b, window)
    k = d.freq.astype(np.float32)
    d.trust(wide.otf(k))
    assert d.limit_from == "halves" and d.cut == pytest.approx(d.cut_halves, rel=0.1)  # all of it is real
    assert d.known == 1.0 and np.all(np.diff(d.more) >= 0) and d.more[0] == pytest.approx(1.0, abs=0.05)
    # what the program says came through is nearer to what did than the wide blur alone, where that has left little
    really = 0.3 * Blur(5.0).otf(k) + 0.7 * wide.otf(k)
    fine = (wide.otf(k) < 0.1) & (k < d.cut)
    off = [np.abs(np.log(v[fine] / really[fine])).mean() for v in (d.through(k, wide.otf(k)), wide.otf(k))]
    assert fine.sum() > 5 and off[0] < 0.5 * off[1]
    # and the sharpened picture is nearer to the truth
    grid = freq_grid(truth.shape)
    keep, otf = keep_weight(d, grid), wide.otf(grid)

    def error(o: np.ndarray, doubt: float) -> float:
        sharp = np.fft.irfft2(np.fft.rfft2((a + b) / 2) * keep * o / (o * o + doubt * doubt), s=truth.shape)
        return float(np.sqrt((((sharp - truth) * window) ** 2).mean()))

    assert error(d.through(grid, otf), doubt_of(d)) < 0.93 * error(otf, DOUBT_ROUGH)


def test_the_sharpening_stays_careful_where_the_detail_says_too_little():
    _, (a, b), wide = _through_two_blurs(strong=0.002, noise=0.001)
    d = detail.compare(a, b, disk.soft_window(np.ones(a.shape, bool), 4, 12))
    k = d.freq.astype(np.float32)
    d.trust(wide.otf(k))
    assert d.known == 0.0 and d.more is None and doubt_of(d) == DOUBT_ROUGH
    assert np.array_equal(d.through(k, wide.otf(k)), wide.otf(k))
    assert doubt_of(d, 0.5) == pytest.approx(DOUBT_ROUGH / 2) and doubt_of(d, -0.5) == DOUBT_ROUGH
    d.known = 1.0
    assert doubt_of(d) == DOUBT


def test_outline_and_blur_are_found_on_the_limb(jupiter):
    truth, outline, stack, f = jupiter
    p = f.prepared()
    o = p["outline"]
    assert abs(o.cx - outline.cx) < 0.5 and abs(o.cy - outline.cy) < 0.5
    assert o.radius == pytest.approx(outline.radius, abs=1.0) and o.ratio == pytest.approx(outline.ratio, abs=0.012)
    assert p["blurs"][1].fwhm(1) == pytest.approx(TRUE_BLUR.fwhm(1), rel=0.25)
    # the model leaves little at the limb: a few per cent of the disk's brightness
    rest = (p["img"] - p["model_blur"]).mean(axis=2)
    ring = trial.inside(o, rest.shape, 0.97, 1.06)
    assert np.sqrt(np.mean(rest[ring] ** 2)) < 0.03 * p["level"]


def test_blur_from_the_detail_alone():
    truth, outline, scale = trial.planet("jupiter", 100)
    blur = Blur(5.0, 2.0)
    stack = trial.observed(truth, blur, noise=0.001, outline=outline)
    p = Finisher(stack).prepared()
    d = p["detail"]
    found = from_spectrum(d.freq, d.signal, d.noise, d.modes, Blur(3.0))
    assert found is not None and found.fwhm() == pytest.approx(5.0, rel=0.3)


@pytest.mark.parametrize("key, radius", [("mars", 5), ("mars", 9), ("uranus", 5)])
@pytest.mark.parametrize("edge", [True, False])
def test_a_small_very_blurred_disk_does_not_get_an_endless_blur(key, radius, edge, monkeypatch):
    """Without an edge to measure, the blur was read from the detail. A dot has none: the search ran to its end, 100 px, and the
    picture was a glow that filled the frame."""
    if not edge:
        monkeypatch.setattr(disk, "fit_disk", lambda *a, **k: None)
    truth, outline, scale = trial.planet(key, radius, (80, 90))
    meta = Meta()
    meta.put("object", key, "typed in")
    meta.put("aperture_mm", 0.33 * 0.53e-6 / math.radians(scale / 3600) * 1e3, "typed in")
    stack = trial.observed(truth, Blur(5.0, 2.0), noise=0.0003, outline=outline, scale=scale, meta=meta)
    f = Finisher(stack)
    p = f.prepared()
    assert (p["limb"] is not None) == edge and (3.5 if edge else 2.0) < p["blurs"][1].fwhm(1) < (6.5 if edge else 8.0)
    lum = f.finish(built_in(key).finish).image.mean(axis=2)
    assert (lum > 0.3 * lum.max()).sum() < 4 * math.pi * (radius + 2.5) ** 2


def test_the_moons_fine_detail_is_not_taken_for_a_narrow_blur():
    """The Moon has more fine detail than a planet. Taken for a planet, a recording of it that does not say how good the seeing
    was got too little blur, and a picture that was too soft."""
    from planetary_stacker.finish.blur import MOON_FALLS
    rng = np.random.default_rng(5)
    k = np.maximum(freq_grid((400, 420)), 1 / 400)
    ground = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((400, 420))) * k ** (-MOON_FALLS / 2), s=(400, 420))
    truth = np.clip(0.35 + 0.08 * ground / ground.std(), 0.0, None).astype(np.float32)

    def finished(name):
        meta = Meta()
        if name:
            meta.put("object", name, "typed in")
        stack = trial.observed(truth, Blur(4.0, 2.0), noise=0.001, meta=meta)
        stack.surface = True
        f = Finisher(stack)
        off = f.linear(FinishSettings())[0].reshape(truth.shape)[40:-40, 40:-40]
        true = truth[40:-40, 40:-40]
        fine = [v - cv2.GaussianBlur(v, (0, 0), 2.0) for v in (off, true)]
        return f.prepared()["blurs"][0].fwhm(), float((fine[0] * fine[1]).sum() / (fine[1] ** 2).sum())

    moon, unnamed, planet = finished("moon"), finished(None), finished("jupiter")
    assert moon[0] == pytest.approx(4.0, rel=0.1) and unnamed == moon
    assert planet[0] < 0.92 * moon[0]
    assert moon[1] > planet[1] + 0.05  # and more of the true fine contrast is there


# ---------------------------------------------------------------- the whole
def test_auto_brings_the_picture_closer_to_the_truth_at_every_size(jupiter):
    truth, outline, stack, f = jupiter
    where = trial.inside(outline, truth.shape, 0, 0.9)
    before = trial.error_by_size(stack.image - stack.black, truth, where)
    after = trial.error_by_size(_unbalanced(f, FinishSettings()), truth, where)
    assert all(a < b for a, b in zip(after, before)), (before, after)
    assert after[1] < 0.65 * before[1] and after[2] < 0.5 * before[2] and after[3] < 0.5 * before[3]


def test_colour_noise_goes_on_a_picture_with_many_pixels_too():
    """Few frames through small pixels: the noise that the sharpening brings up is as coarse as the blur is wide, and stayed in
    the colours as blotches."""
    truth, outline, scale = trial.planet("jupiter", 100)
    meta = Meta()
    meta.put("object", "jupiter", "typed in")
    one = trial.observed(truth, replace(TRUE_BLUR, seeing=8.0), noise=0.02, outline=outline, scale=scale, meta=meta)

    def twice(a: np.ndarray) -> np.ndarray:
        return cv2.resize(np.asarray(a, np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    two = replace(one, **{k: twice(getattr(one, k)) for k in ("image", "half_a", "half_b", "weight")}, scale=scale / 2,
                  outline=outline.scaled(2))

    def wrong(stack: Stack, truth: np.ndarray, o: Outline, k: int) -> float:
        got = _unbalanced(Finisher(stack), FinishSettings())
        rest = got * ((got * truth).sum(axis=(0, 1)) / (got ** 2).sum(axis=(0, 1))) - truth
        rest = rest - rest.mean(axis=2, keepdims=True)
        rest = rest - cv2.GaussianBlur(rest, (0, 0), 12.0 * k)
        disk = trial.inside(o, truth.shape, 0, 0.85)
        return float(rest[disk].std() / truth[disk].mean())

    assert wrong(one, truth, outline, 1) < 0.024  # (0.026 with three layers)
    assert wrong(two, twice(truth), outline.scaled(2), 2) < 0.026  # (0.035)
    assert _colour_by_layer(3.0) == list(NOISE_BY_LAYER)  # nothing changes for a picture with few px to the blur


def test_the_limb_has_no_ring(jupiter):
    truth, outline, stack, f = jupiter
    before = trial.limb_ringing(stack.image - stack.black, truth, outline)
    after = trial.limb_ringing(_unbalanced(f, FinishSettings()), truth, outline)
    assert after < 0.035 and after < 0.5 * before
    # and the sky stays empty
    pic = f.finish(FinishSettings())
    sky = trial.inside(outline, truth.shape, 1.15, 9.0)
    assert float(pic.image[sky].max()) < 0.03


def test_auto_strength_is_where_the_other_half_agrees_best(jupiter):
    truth, outline, stack, f = jupiter
    cv = f.cross_validation()
    assert abs(cv["best"]) <= 0.25
    e = dict(zip(np.round(cv["strength"], 2), cv["error"]))
    assert e[-1.0] > min(cv["error"]) and e[1.0] > min(cv["error"])
    # the same the direct way, in the picture: filter half A, look through the blur again, compare with half B in the disk
    p = f.prepared()
    a, b = (p["a"] - p["model_blur"])[..., 1], (p["b"] - p["model_blur"])[..., 1]
    d, blur, window = p["detail"], p["blurs"][1], p["window"]
    pad = cv2.copyMakeBorder(a, 16, 16, 16, 16, cv2.BORDER_REFLECT)
    k = freq_grid(pad.shape)
    errors = []
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        seen = np.fft.irfft2(np.fft.rfft2(pad) * keep_weight(d, k, t, half=True), s=pad.shape)[16:-16, 16:-16]
        errors.append(float(np.sum(window * (seen - b) ** 2)))
    assert int(np.argmin(errors)) in (1, 2, 3) and errors[0] > min(errors) and errors[-1] > min(errors)
    # stronger than found is further from the truth again
    where = trial.inside(outline, truth.shape, 0, 0.9)
    auto = trial.error_by_size(_unbalanced(f, FinishSettings()), truth, where)
    over = trial.error_by_size(_unbalanced(f, FinishSettings(strength=1.0)), truth, where)
    assert sum(over[:4]) > sum(auto[:4])


def test_an_empty_disk_stays_empty():
    flat = disk.Limb(Outline(160, 150, 100, 0.94, 10.0), [0.8] * 3, np.full((3, disk.N_ANGLES), 0.5, np.float32),
                     np.zeros(disk.N_ANGLES, np.float32), TRUE_BLUR, [3.0] * 3).sharp((300, 320), 3)
    stack = trial.observed(flat, TRUE_BLUR, noise=0.004, outline=Outline(160, 150, 100, 0.94, 10.0))
    lin, used, _ = Finisher(stack).linear(FinishSettings())
    lin = lin / np.array(used.balance, np.float32)
    where = trial.inside(stack.outline, flat.shape, 0, 0.85)
    grain_before = np.sqrt(sum(float(np.mean(b[where] ** 2)) for b in trial.bands(stack.image - stack.black, 3)))
    grain_after = np.sqrt(sum(float(np.mean(b[where] ** 2)) for b in trial.bands(lin, 3)))
    assert grain_after < 0.5 * grain_before  # nothing is invented: less texture than the noise the stack came with


def test_the_picture_and_what_comes_with_it(jupiter):
    truth, outline, stack, f = jupiter
    pic = f.finish(FinishSettings())
    assert pic.image.shape == stack.image.shape and pic.image.dtype == np.float32
    assert 0.0 <= float(pic.image.min()) and 0.85 < float(pic.image.max()) <= 1.0
    assert float(np.mean(pic.image >= 0.999)) < 1e-4  # nothing clipped
    s = pic.settings
    assert s.psf_fwhm == pytest.approx(TRUE_BLUR.fwhm(1) * stack.scale, rel=0.25) and len(s.layers) == 6 and len(s.balance) == 3
    assert s.white > 0 and s.gamma and s.black == pytest.approx(stack.black, abs=0.003)
    assert s.layers[1][0] > 1.2 and s.layers[5][0] == pytest.approx(1.0, abs=0.15)  # fine layers raised, coarse ones left
    assert pic.detail_arcsec == pytest.approx(pic.curve["detail_px"] * stack.scale) and 3 < pic.curve["detail_px"] < 8
    assert pic.certainty.shape == stack.image.shape[:2] and 0 <= pic.certainty.min() and pic.certainty.max() <= 1
    inside, sky = trial.inside(outline, truth.shape, 0, 0.7), trial.inside(outline, truth.shape, 1.2, 9)
    assert pic.certainty[inside].mean() > 0.3 and pic.certainty[sky].max() == 0
    assert pic.info["blur_from"] == "limb" and pic.info["limb_model"] and not pic.info["past_agreement"]
    assert finish(stack).image.shape == pic.image.shape


def test_a_slider_is_live_after_the_first_run(jupiter):
    truth, outline, stack, f = jupiter
    f.finish(FinishSettings())
    for s in (FinishSettings(strength=0.37), FinishSettings(strength=0.37, denoise=0.6),
              FinishSettings(strength=0.37, gamma=1.9),
              FinishSettings(strength=0.37, saturation=1.4, local_contrast=0.4)):
        t = time.perf_counter()
        f.finish(s)
        assert time.perf_counter() - t < 1.0


def test_colour_comes_from_the_object_and_shifted_colours_are_laid_back(jupiter):
    truth, outline, stack, f = jupiter
    lin, used, info = f.linear(FinishSettings())
    lit = f.prepared()["lit"]
    sums = np.array([lin[..., c][lit].sum() for c in range(3)])
    aim = colour.on_screen(colour.disk_colour("jupiter"), used.gamma or light.GAMMA)
    assert sums / sums[1] == pytest.approx(aim, rel=0.03)
    assert info["balance_from"] == "the object's known colour"
    assert colour.balance([2.0, 1.0, 0.5], None)[1] == "the average is taken as grey"
    # the air near the horizon: red one way, blue the other and further
    moved = stack.image - stack.black
    move = lambda c, dx, dy: cv2.warpAffine(np.ascontiguousarray(c), np.array([[1, 0, dx], [0, 1, dy]], np.float32),
                                            c.shape[::-1])
    moved[..., 0], moved[..., 2] = move(moved[..., 0], 1.0, -0.6), move(moved[..., 2], -1.22, 0.73)
    outlines = [disk.find_outline(np.ascontiguousarray(moved[..., c])) for c in range(3)]
    shifts = colour.channel_shifts(moved, outlines=outlines)
    assert shifts[0] == pytest.approx((1.0, -0.6), abs=0.15) and shifts[2] == pytest.approx((-1.22, 0.73), abs=0.15)
    back = colour.shift_channel(moved[..., 2], *shifts[2])
    was = stack.image[..., 2] - stack.black
    assert np.abs(back - was)[20:-20, 20:-20].mean() < 0.5 * np.abs(moved[..., 2] - was)[20:-20, 20:-20].mean()
    by_detail = colour.channel_shifts(moved, disk.soft_window(f.prepared()["lit"], 8, 8))  # without a disk: from the detail
    assert 0.2 < by_detail[2][1] < 0.9 and -0.75 < by_detail[0][1] < -0.15  # the right way, rather too little than too much
    # with a disk each colour is laid on green by itself: a shift of one colour alone is found too, and the other left alone
    one = stack.image - stack.black
    one[..., 2] = move(one[..., 2], 1.6, 0.0)
    alone = colour.channel_shifts(one, outlines=[disk.find_outline(np.ascontiguousarray(one[..., c])) for c in range(3)])
    assert alone[2] == pytest.approx((1.6, 0.0), abs=0.15) and abs(alone[0][0]) < 0.15
    assert f.prepared(align_colours=False)["shifts"][2] == (0.0, 0.0)


def test_the_planet_has_its_known_colour_on_the_screen_whatever_the_gamma_and_the_saturation(jupiter):
    truth, outline, stack, f = jupiter
    lit = f.prepared()["lit"]
    known = np.array(colour.disk_colour("jupiter"))

    def seen(s: FinishSettings) -> tuple[np.ndarray, float]:
        """The average colour as a screen shows it (green 1), and how much the places differ in colour from it."""
        light_ = np.maximum(f.finish(s).image[lit], 0) ** colour.SCREEN
        mean = light_.mean(axis=0)
        return mean / mean[1], float(np.std(light_[:, 0] / mean[0] - light_[:, 2] / mean[2]))

    for gamma in (1.0, 1.35, 2.2):
        for amount in (1.0, 1.3, 2.0):
            assert seen(FinishSettings(gamma=gamma, saturation=amount))[0] == pytest.approx(known, rel=0.03), (gamma, amount)
    plain, strong = (seen(FinishSettings(gamma=1.35, saturation=v))[1] for v in (1.0, 2.0))
    assert strong > 1.5 * plain  # (the belts do get stronger colours)
    grey = f.finish(FinishSettings(saturation=0.0)).image[lit]
    assert np.abs(grey - grey.mean(axis=1, keepdims=True)).max() < 1e-4
    # the numbers of an automatic picture, typed in, make the same picture
    asked = FinishSettings(gamma=1.35, saturation=1.3)
    auto = f.finish(asked)
    assert np.array_equal(f.finish(replace(asked, balance=auto.settings.balance)).image, auto.image)


def test_stronger_colours_keep_the_average_and_the_brightness():
    img = np.random.default_rng(3).uniform(0.2, 0.8, (40, 50, 3)).astype(np.float32) * np.float32([1.0, 0.9, 0.6])
    means = img.reshape(-1, 3).sum(axis=0)
    stays = colour.average(means, [1.0, 1.0, 1.0], "jupiter")
    out = colour.saturate(img, 1.4, stays)
    assert out.reshape(-1, 3).mean(axis=0) == pytest.approx(img.reshape(-1, 3).mean(axis=0), rel=2e-3)
    assert np.allclose(out @ colour.LUMA, img @ colour.LUMA, atol=2e-3)
    assert np.allclose(colour.saturate(img.astype(np.float64), 1.4, stays), out, atol=1e-5)
    assert np.allclose(colour.saturate(img, 0.5, stays), colour.saturate(img, 0.5))  # weaker: towards grey
    # a planet without coloured detail: the slider still does something
    assert colour.average(means, [1.0, 1.0, 1.0], "uranus") is None and colour.average(means, None, "jupiter") is None
    assert colour.average([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], "jupiter") is None



def test_a_polar_cap_on_mars_stays_white_and_the_desert_gets_its_colour(monkeypatch):
    # the balance made for a low gamma turned everything white on Mars blue: caps, clouds
    known, gamma = np.array(colour.disk_colour("mars")), built_in("mars").finish.gamma

    def seen() -> tuple[np.ndarray, float]:  # the desert's colour as the eye gets it, and how blue a white cap is (1: white)
        bal = np.array(colour.balance(known, "mars", gamma=gamma)[0])
        both = np.array([[known, [1.6, 1.6, 1.6]]]) * bal
        both = colour.saturate(both, colour.eased("mars", gamma), colour.average(known, bal, "mars"))
        desert, cap = both[0] ** (colour.SCREEN / gamma)
        return desert / desert[1], cap[2] / cap[0]
    desert, blue = seen()
    assert np.allclose(desert, known, rtol=0.06) and blue < 2
    monkeypatch.setattr(colour, "BETWEEN", 1.0)
    desert, before = seen()
    assert np.allclose(desert, known, rtol=0.01) and before > 3.5
    assert colour.eased("jupiter", 0.9) == colour.eased(None, 0.9) == 1.0


def test_the_deserts_of_mars_stand_out_from_its_dark_plains():
    # the filters of a colour camera overlap: what it sees is nearer to grey, and deserts and plains come out nearly alike
    known = np.array(colour.disk_colour("mars"))
    desert, plain, cap = known * (1.15, 1.0, 0.85), 0.5 * known * (0.75, 1.0, 1.2), np.array([1.5, 1.5, 1.5])
    mars = np.zeros((200, 200, 3), np.float32)
    mars[20:180, 20:180] = desert
    mars[110:160, 20:180] = plain
    mars[20:40, 80:120] = cap
    on = mars[..., 1] > 0

    def seen(overlap: float, amount: float = 1.5, obj: str = "mars"):
        camera = (1 - overlap) * np.eye(3) + overlap / 3
        img = (mars @ camera.T.astype(np.float32)).astype(np.float32)
        means = img[on].sum(axis=0)
        bal = colour.balance(means, obj, gamma=0.8)[0]
        img = (img * np.array(bal)).astype(np.float32)
        return img, colour.deserts(img, amount, means, bal, obj, 80.0)

    def strong(img, y, x):  # how far from grey
        v = img[y, x] / float(img[y, x] @ colour.LUMA)
        return float(np.abs(v - 1).max())
    img, places = seen(0.5)
    out = colour.saturate(img, places)
    assert places[80, 60] > 1.03 and places[135, 100] < 0.8 and places[30, 100] < 0.5
    assert strong(out, 80, 60) / strong(out, 135, 100) > 1.25 * strong(img, 80, 60) / strong(img, 135, 100)
    assert strong(out, 30, 100) < 0.5 * strong(img, 30, 100)  # the cap: whiter than before
    assert np.allclose(out @ colour.LUMA, img @ colour.LUMA, rtol=1e-4)
    was, now = img[on].mean(axis=0), out[on].mean(axis=0)
    assert np.allclose(was / was[1], now / now[1], rtol=0.06)  # the planet as a whole keeps its colour
    # the more the saturation is moved up from 1, the more of it: no jump in the slider
    few = seen(0.5, 1.01)[1]
    assert seen(0.5, 1.0)[1] is None and seen(0.5, 0.5)[1] is None and np.abs(few - 1).max() < 0.03
    # a camera that tells the two apart well enough gets none of it, and no other planet does
    apart = mars.copy()
    apart[40:110, 20:100] = known * (1.6, 1.0, 0.4)
    means = apart[on].sum(axis=0)
    bal = colour.balance(means, "mars", gamma=0.8)[0]
    assert colour.deserts((apart * np.array(bal)).astype(np.float32), 1.5, means, bal, "mars", 80.0) is None
    assert seen(0.5, obj="jupiter")[1] is None and seen(0.5, obj="saturn")[1] is None
    assert colour.deserts(img[..., 1], 1.5, means, bal, "mars", 80.0) is None  # (grey)
    assert colour.deserts(np.zeros_like(img), 1.5, means, bal, "mars", 80.0) is None  # (no light)


def test_light_that_glows_out_on_one_side_does_not_move_a_colour(jupiter):
    """In one colour the light of the disk spreads to one side (a telescope out of line, the air). That moves the colour's limb,
    but not its clouds, nor the moons beside the planet: it must not be laid on green by its limb alone."""
    _, outline, stack, f = jupiter
    glow, o = stack.image - stack.black, outline
    y, x = np.mgrid[:glow.shape[0], :glow.shape[1]]
    limb = np.hypot(x - o.cx, y - o.cy) > 0.93 * o.radius * math.sqrt(o.ratio)
    glow[..., 2] = np.where(limb, np.maximum(glow[..., 2], np.roll(glow[..., 2], 3, 1)), glow[..., 2])  # wider on the right
    outlines = [disk.find_outline(np.ascontiguousarray(glow[..., c])) for c in range(3)]
    by_limb = colour.channel_shifts(glow, outlines=outlines)[2]
    found = colour.channel_shifts(glow, disk.soft_window(f.prepared()["lit"], 8, 8), outlines)[2]
    print("by the limb", by_limb, "found", found)
    assert math.hypot(*by_limb) > 0.8 and math.hypot(*found) < 0.5 * math.hypot(*by_limb)


def test_a_colour_that_is_missing_is_left_as_it_is(jupiter):
    truth, outline, stack, f = jupiter
    lit = f.prepared()["lit"]
    grown = cv2.dilate(lit.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    noise = stack.half_a - cv2.GaussianBlur(stack.half_a, (0, 0), 1.0)

    def with_blue(part: float) -> tuple[Finisher, np.ndarray]:
        some = [np.dstack([v[..., :2], (v[..., 2] - stack.black) * part + stack.black + k * noise[..., 2]])
                for v, k in ((stack.image, 0), (stack.half_a, 1), (stack.half_b, -1))]
        g = Finisher(replace(stack, image=some[0], half_a=some[1], half_b=some[2]))
        return g, g.finish(FinishSettings()).image

    g, img = with_blue(0.0)
    used, info = g.linear(FinishSettings())[1:]
    assert used.balance[2] == 1.0 and max(used.balance[:2]) < 5 and "left as it is" in info["balance_from"]
    assert img[~grown].max() < 0.05 and img[..., 2][lit].mean() < 0.1  # (the sky was as blue as the planet)
    weak = with_blue(0.1)[1]  # weak, but there: balanced as ever
    assert np.abs(weak[lit].mean(axis=0) - f.finish(FinishSettings()).image[lit].mean(axis=0)).max() < 0.03
    assert colour.balance([1.0, 0.0, 0.0], None)[0] == [1.0, 1.0, 1.0]


def test_six_versions_to_choose_from(jupiter):
    truth, outline, stack, f = jupiter
    for what in ("sharpness", "noise", "contrast", "colour"):
        v = f.versions(what, FinishSettings(), 1.0)
        assert len(v) == 6 and len({label for label, _, _ in v}) == 6
        assert all(pic.image.shape == stack.image.shape for _, _, pic in v)
        assert len({str(s) for _, s, _ in v}) == 6
    sharp = f.versions("sharpness", FinishSettings(), 1.0)
    assert [s.strength for _, s, _ in sharp] == sorted(s.strength for _, s, _ in sharp)
    assert "halves agree" in sharp[2][0] and not sharp[2][2].info["past_agreement"]
    assert sharp[5][2].info["past_agreement"] and "past what the two halves agree on" in sharp[5][0]
    with pytest.raises(ValueError):
        f.versions("taste")
    # what is taken over can be shown by the controls, however often one goes on in the same direction
    for what, name, begin, most, last in (("sharpness", "strength", 0.5, 1.0, -1), ("noise", "denoise", 1.0, 2.0, 0),
                                          ("colour", "saturation", 1.6, 2.5, -1)):
        s = FinishSettings(**{name: begin})
        for spread in (1.0, 0.55):
            v = f.versions(what, s, spread)
            numbers = [getattr(w, name) for _, w, _ in v]
            assert len(set(numbers)) == len(v) and max(numbers) <= most and numbers == [round(n, 2) for n in numbers]
            s = v[last][1]
        assert getattr(s, name) == most
    none = f.versions("noise", FinishSettings(denoise=0.0))
    assert [w.denoise for _, w, _ in none] == [0.5, 0.25, 0.0] and none[-1][0] == "As it is"


def test_by_hand_the_six_layers_do_what_they_say(jupiter):
    truth, outline, stack, f = jupiter
    ones = [[1.0, 0.0]] * 6
    plain = _unbalanced(f, FinishSettings(auto=False, layers=ones, clean_limb=False, align_colours=False))
    # all layers at 1: the stack itself
    assert np.allclose(plain, stack.image - np.array(f.prepared(False)["black"]), atol=1e-5)
    where = trial.inside(outline, truth.shape, 0, 0.9)
    auto = f.finish(FinishSettings())
    hand = _unbalanced(f, FinishSettings(auto=False, layers=auto.settings.layers))
    before = trial.error_by_size(stack.image - stack.black, truth, where)
    after = trial.error_by_size(hand, truth, where)
    assert after[1] < before[1] and after[2] < before[2]  # auto's values, set by hand, sharpen too
    more = _unbalanced(f, FinishSettings(auto=False, layers=[[1, 0], [3, 0], [1, 0], [1, 0], [1, 0], [1, 0]]))
    fine = lambda x: float(np.std(trial.bands(x, 2)[1][where]))
    assert fine(more) > 1.4 * fine(plain)


@pytest.mark.slow
def test_richardson_lucy_sharpens_too(jupiter):
    truth, outline, stack, f = jupiter
    where = trial.inside(outline, truth.shape, 0, 0.9)
    lin, used, info = f.linear(FinishSettings(method="richardson-lucy"))
    after = trial.error_by_size(lin / np.array(used.balance, np.float32), truth, where)
    before = trial.error_by_size(stack.image - stack.black, truth, where)
    assert after[1] < before[1] and after[2] < 0.6 * before[2] and info["richardson_lucy_rounds"] >= 2
    assert float(lin.min()) > -0.02


def test_one_colour_and_a_surface_without_sky(jupiter):
    truth, outline, stack, f = jupiter
    mono = Stack(stack.image[..., 1].copy(), stack.half_a[..., 1].copy(), stack.half_b[..., 1].copy(), stack.weight,
                 black=stack.black, outline=stack.outline)
    fm = Finisher(mono)
    pic = fm.finish()
    assert pic.image.shape == mono.image.shape and pic.settings.balance is None
    assert pic.detail_arcsec == pytest.approx(pic.curve["detail_px"])
    where = trial.inside(outline, truth.shape, 0, 0.9)
    lin, _, _ = fm.linear()
    before = trial.error_by_size(mono.image - stack.black, truth[..., 1], where)[2]
    assert trial.error_by_size(lin, truth[..., 1], where)[2] < 0.6 * before
    cut = (slice(90, 210), slice(100, 230))  # the middle of the disk: no sky, no limb
    surf = Stack(stack.image[cut].copy(), stack.half_a[cut].copy(), stack.half_b[cut].copy(), stack.weight[cut], surface=True)
    pic = finish(surf, FinishSettings(local_contrast=0.3, even_limb=0.5))
    assert pic.image.shape == surf.image.shape and pic.info["surface"] and not pic.info["limb_model"]
    fine = lambda x: float(np.std(trial.bands(x.mean(axis=2), 3)[2][8:-8, 8:-8]))
    assert fine(pic.image) > 1.3 * fine(np.clip(surf.image / pic.settings.white, 0, 1) ** (1 / pic.settings.gamma))


# ---------------------------------------------------------------- the second round
def test_the_picture_has_all_its_colours_and_only_the_disk_counts(jupiter):
    truth, outline, stack, f = jupiter
    pic = f.finish(FinishSettings())
    disk_mean = pic.image[trial.inside(outline, truth.shape, 0, 0.8)].mean(axis=0)
    assert disk_mean.min() > 0.35 and disk_mean[0] > disk_mean[2]  # warm, and no colour lost on the way to the screen
    # a date burnt into the frames, in red, beside the planet: it changes neither the colour nor the place of the colours
    marked = replace(stack, image=stack.image.copy(), half_a=stack.half_a.copy(), half_b=stack.half_b.copy())
    for a in (marked.image, marked.half_a, marked.half_b):
        a[-14:-4, 20:150, 0] += 0.9
    other = Finisher(marked)
    assert not other.prepared()["lit"][-14:-4, 20:150].any()
    assert other.finish(FinishSettings()).settings.balance == pytest.approx(pic.settings.balance, rel=0.01)
    assert np.allclose(other.prepared()["shifts"], f.prepared()["shifts"], atol=0.05)


def test_linked_layers_work_on_top_of_each_other():
    rng = np.random.default_rng(4)
    img = cv2.GaussianBlur(rng.standard_normal((96, 128)).astype(np.float32), (0, 0), 1.5)
    noise = np.zeros_like(img)
    ones = [(1.0, 0.0)] * 6
    for linked in (False, True):
        assert np.allclose(wavelets.by_hand(img, noise, ones, linked)[0], img, atol=1e-5)
    amounts = [(1.0, 0.0), (2.0, 0.0), (2.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)]
    plain, linked = (wavelets.by_hand(img, noise, amounts, v)[0] for v in (False, True))
    assert np.std(linked - img) > 1.15 * np.std(plain - img)  # the same numbers sharpen more
    # and it does to every pattern what `linked_response` says (away from the picture's edge)
    wrapped = np.fft.irfft2(np.fft.rfft2(img) * wavelets.linked_response(img.shape, [a for a, _ in amounts]), s=img.shape)
    assert np.abs(linked - wrapped)[40:-40, 40:-40].max() < 0.02 * np.abs(linked).max()


def test_the_six_layers_closest_to_a_filter(jupiter):
    rng = np.random.default_rng(6)
    power = np.abs(np.fft.rfft2(cv2.GaussianBlur(rng.standard_normal((128, 128)).astype(np.float32), (0, 0), 2.0))) ** 2
    fit = wavelets.Closest([power])
    bands = wavelets.response((128, 128))
    for linked in (False, True):
        given = [0.5, 2.0, 3.0, 1.5, 1.0, 1.2]
        want = wavelets.linked_response((128, 128), given) if linked else sum(a * b for a, b in zip(given, bands)) + bands[-1]
        found = fit.amounts([want], linked)
        # a filter made of layers is found again, nearly: jumps between neighbours are held back a little
        assert found == pytest.approx(given, abs=0.45) and fit.miss([want], found, linked) < 0.12
        assert max(found) <= wavelets.MOST and min(found) >= 0
    # switching Auto off: the picture stays the same
    truth, outline, stack, f = jupiter
    by_hand, apart = f.by_hand(FinishSettings())
    assert not by_hand.auto and len(by_hand.layers) == 6 and apart < 1e-6
    auto = f.finish(FinishSettings())
    assert by_hand.layers == auto.settings.layers


def test_the_curve_says_what_sets_the_limit():
    rng = np.random.default_rng(8)
    real = cv2.GaussianBlur(rng.standard_normal((200, 200)).astype(np.float32), (0, 0), 4.0)
    real *= 0.05 / real.std()
    pattern = 0.004 * rng.standard_normal(real.shape).astype(np.float32)  # the same in both halves, and as sharp as a pixel
    a, b = (real + pattern + 0.004 * rng.standard_normal(real.shape).astype(np.float32) for _ in range(2))
    d = detail.compare(a, b, np.ones(real.shape, np.float32))
    assert d.limit_from == "halves"
    before = d.detail_px
    k = d.freq.astype(np.float32)
    d.trust(Blur(8.0).otf(k))
    c = d.curve()
    assert d.limit_from == "blur" and c["limit_from"] == "blur" and d.detail_px > 1.5 * before
    assert c["detail_px_halves"] == pytest.approx(before)
    fine = np.array(c["period_px"]) < 0.7 * d.detail_px
    # the curve for the graph is the one the limit was read from: no agreement left beyond the limit
    assert np.max(np.array(c["agreement"])[fine]) < d.limit < np.max(np.array(c["agreement_halves"])[fine])


def test_the_terminator_is_lifted_on_the_moon_only():
    rng = np.random.default_rng(9)
    ground = cv2.GaussianBlur(rng.standard_normal((160, 240)).astype(np.float32), (0, 0), 2.0)
    light_ = np.clip(np.linspace(-0.15, 1.0, 240, dtype=np.float32), 0, 1)[None, :]
    img = (0.5 + 0.08 * ground / ground.std()) * light_
    halves = [img + 0.002 * rng.standard_normal(img.shape).astype(np.float32) for _ in range(2)]

    def stack(obj):
        meta = Meta()
        meta.put("object", obj, "typed in")
        return Stack(image=(halves[0] + halves[1]) / 2, half_a=halves[0], half_b=halves[1], black=0.0, meta=meta,
                     weight=np.ones(img.shape, np.float32), surface=True)

    f = Finisher(stack("moon"))
    plain, lifted = f.finish(FinishSettings()).image, f.finish(FinishSettings(terminator=0.8)).image
    dim, bright, night = (slice(None), slice(50, 80)), (slice(None), slice(200, 235)), (slice(None), slice(0, 20))
    assert lifted[dim].mean() > 1.25 * plain[dim].mean()
    assert lifted[bright].mean() == pytest.approx(plain[bright].mean(), rel=0.03) and lifted[night].mean() < 0.02
    other = Finisher(stack("mars"))
    assert np.array_equal(other.finish(FinishSettings(terminator=0.8)).image, other.finish(FinishSettings()).image)


def test_the_sky_comes_out_black_with_a_cameras_pattern_and_a_faint_moon_stays(jupiter):
    truth, outline, stack, f = jupiter
    h, w = stack.image.shape[:2]
    # columns that are the same in both halves (the halves do not call that noise), and a faint moon far from the planet
    pattern = (0.0015 * np.random.default_rng(3).standard_normal(w)).astype(np.float32)[None, :, None]
    moon = np.zeros((h, w), np.float32)
    moon[20, 30] = 1.0
    moon = (0.03 * cv2.GaussianBlur(moon, (0, 0), 2.0) / cv2.GaussianBlur(moon, (0, 0), 2.0).max())[..., None]
    marked = replace(stack, image=stack.image + pattern + moon, half_a=stack.half_a + pattern + moon,
                     half_b=stack.half_b + pattern + moon)
    pic = Finisher(marked).finish(FinishSettings())
    seen = pic.image.max(axis=2) * 255
    yy, xx = np.mgrid[:h, :w]
    sky = (np.hypot(xx - outline.cx, yy - outline.cy) > 1.3 * outline.radius) & (np.hypot(xx - 30, yy - 20) > 12)
    assert np.percentile(seen[sky], 99) < 4.0 and np.median(seen[sky]) < 1.0
    assert seen[20, 30] > 25


def test_without_a_limb_the_blur_comes_from_the_seeing_of_the_frames(jupiter):
    truth, outline, stack, f = jupiter
    cut = (slice(70, 170), slice(70, 170))  # a piece of the disk: a surface without sky
    meta = Meta()
    meta.put("seeing", 1.5, "measured")
    piece = Stack(stack.image[cut].copy(), stack.half_a[cut].copy(), stack.half_b[cut].copy(), stack.weight[cut], black=0.0,
                  surface=True, scale=0.25, meta=meta)
    info = finish(piece).info
    assert info["blur_from"] == "seeing" and info["blur_shape"] == pytest.approx(1.0)
    unknown = replace(piece, meta=Meta())
    assert finish(unknown).info["blur_from"] != "seeing"


def test_a_little_more_noise_changes_the_picture_a_little(jupiter):
    truth, outline, stack, f = jupiter
    base = f.finish(FinishSettings()).image
    rng = np.random.default_rng(5)
    most = 0.0
    for amount in (0.02, 0.04, 0.06, 0.08, 0.10):  # of the stack's own noise, added to both halves apart
        na, nb = (amount * 0.004 * math.sqrt(2) * rng.standard_normal(stack.image.shape).astype(np.float32) for _ in range(2))
        other = replace(stack, image=stack.image + (na + nb) / 2, half_a=stack.half_a + na, half_b=stack.half_b + nb)
        pic = Finisher(other).finish(FinishSettings()).image
        most = max(most, float(np.sqrt(np.mean((pic - base)[f.prepared()["lit"]] ** 2))) * 255)
    assert most < 1.0  # of 255 levels: no step anywhere on the way


def test_red_and_blue_are_measured_each_for_itself_without_a_disk(jupiter):
    truth, outline, stack, f = jupiter
    one = stack.image - stack.black
    move = np.array([[1, 0, 1.5], [0, 1, 0]], np.float32)
    one[..., 0] = cv2.warpAffine(np.ascontiguousarray(one[..., 0]), move, one.shape[1::-1])
    found = colour.channel_shifts(one, disk.soft_window(f.prepared()["lit"], 8, 8))
    # the right way, rather too little than too much (as above); and blue is left where it is, which the air's rule alone
    # would not do
    assert 0.15 < found[0][0] < 1.9 and math.hypot(*found[2]) < 0.1
    # when the stacker took the air's shift out already, what is left is not pulled anywhere
    taken = [(-1.0, 0.0), (0.0, 0.0), (1.22, 0.0)]
    still = colour.channel_shifts(stack.image - stack.black, disk.soft_window(f.prepared()["lit"], 8, 8), None, taken)
    assert math.hypot(*still[0]) < 0.15 and math.hypot(*still[2]) < 0.15


def test_one_colour_without_detail_follows_the_other(jupiter):
    truth, outline, stack, f = jupiter
    window = disk.soft_window(f.prepared()["lit"], 8, 8)
    for gone, there in ((0, 2), (2, 0)):  # red so noisy that nothing can be measured in it, and blue; and the other way round
        one = stack.image - stack.black
        one[..., gone] = np.random.default_rng(1).standard_normal(one.shape[:2]).astype(np.float32)
        move = np.array([[1, 0, 1.5], [0, 1, 0]], np.float32)
        one[..., there] = cv2.warpAffine(np.ascontiguousarray(one[..., there]), move, one.shape[1::-1])
        found = colour.channel_shifts(one, window)
        assert 0.15 < found[there][0] < 1.9 and found[1] == (0.0, 0.0)
        assert found[gone][0] * found[there][0] < 0  # by the air's rule: to the other side


def test_before_is_the_stack_with_the_same_light_and_colour(jupiter):
    truth, outline, stack, f = jupiter
    pic = f.finish(FinishSettings())
    before = f.before(pic.settings)
    lit = f.prepared()["lit"]
    assert before.shape == pic.image.shape and before.dtype == np.float32
    assert before[lit].mean(axis=0) == pytest.approx(pic.image[lit].mean(axis=0), rel=0.05)  # as bright, the same colour
    fine = lambda a: float(np.std((a - cv2.GaussianBlur(a, (0, 0), 2.0))[lit]))
    assert fine(before) < 0.6 * fine(pic.image)  # and not sharpened (what is left of it is mostly the stack's noise)


def test_no_coloured_rim_when_one_colour_is_more_blurred(jupiter):
    truth, outline, stack, f = jupiter
    soft = lambda a: np.dstack([cv2.GaussianBlur(np.ascontiguousarray(a[..., 0]), (0, 0), 2.5), a[..., 1], a[..., 2]])
    other = Finisher(replace(stack, image=soft(stack.image), half_a=soft(stack.half_a), half_b=soft(stack.half_b)))
    lin, used, _ = other.linear(FinishSettings())
    o = other.prepared()["outline"]
    yy, xx = np.mgrid[:lin.shape[0], :lin.shape[1]]
    r = np.hypot(xx - o.cx, (yy - o.cy) / o.ratio) / o.radius

    def red_share(im, lo, hi):
        v = im[(r >= lo) & (r < hi)].sum(axis=0)
        return v[0] / v.sum()

    inside = red_share(lin, 0.8, 0.9)
    assert red_share(lin, 0.97, 1.03) == pytest.approx(inside, rel=0.04)
    bare = other.prepared()["img"] * np.array(used.balance, np.float32)
    assert red_share(bare, 1.0, 1.03) > 1.1 * red_share(bare, 0.8, 0.9)  # (the stack itself has the red rim)


def test_no_dark_line_beside_a_very_bright_patch(jupiter):
    from planetary_stacker.finish.finish import _held
    rng = np.random.default_rng(2)
    plain = (0.3 + 0.004 * cv2.GaussianBlur(rng.standard_normal((120, 120)), (0, 0), 2.0) * 4).astype(np.float32)
    plain[40:80, 40:80] += 0.5
    plain = cv2.GaussianBlur(plain, (0, 0), 2.0)
    sharp = plain + 2.0 * (plain - cv2.GaussianBlur(plain, (0, 0), 3.0))  # an unsharp mask: overshoots at the patch's edge
    held = _held(sharp[..., None], plain[..., None], 4.0, np.ones(plain.shape, bool))[..., 0]
    assert sharp.min() < 0.2 and sharp.max() > 0.98  # the lines are there before
    assert held.min() > 0.22 and held.max() < 0.9  # and are less than half as strong after
    away = np.ones(plain.shape, bool)
    away[25:95, 25:95] = False
    assert np.abs(held - sharp)[away].max() < 1e-3  # ordinary detail is not touched


def test_a_moons_shadow_gets_dark_and_draws_no_ring(monkeypatch):
    """A black spot smaller than the blur on a bright disk: half filled with light in the stack, black again when it is
    sharpened. The guard against dark lines beside a bright patch must not keep it grey."""
    from planetary_stacker.finish import finish
    yy, xx = np.mgrid[:160, :160]
    true = np.full((160, 160), 0.6, np.float32)
    true[np.hypot(xx - 50, yy - 50) < 4.0] = 0.0  # the shadow, 8 px wide
    true[90:140, 90:140] = 1.2  # and a bright patch, for the lines that must stay away
    k = np.hypot(np.fft.fftfreq(160)[:, None], np.fft.rfftfreq(160)[None])
    otf = np.exp(-2.0 * (np.pi * 3.8 * k) ** 2)  # a blur 9 px wide
    plain = np.fft.irfft2(np.fft.rfft2(true) * otf, s=true.shape).astype(np.float32)
    sharp = np.fft.irfft2(np.fft.rfft2(plain) * otf / (otf * otf + 0.04 ** 2), s=true.shape).astype(np.float32)

    def guarded():
        return finish._held(sharp[..., None], plain[..., None], 9.0, np.ones(true.shape, bool))[..., 0]

    held = guarded()
    assert plain[50, 50] > 0.3 and sharp[50, 50] < 0.1
    assert held[50, 50] == pytest.approx(sharp[50, 50], abs=0.02)
    ring = (np.hypot(xx - 50, yy - 50) > 8) & (np.hypot(xx - 50, yy - 50) < 25)
    assert held[ring].max() < 0.7 and held[ring].min() > 0.5
    monkeypatch.setattr(finish, "HIDDEN", 0.0)
    before = guarded()
    assert before[50, 50] > 0.15  # (grey without the room for small dark spots)
    assert np.abs(held - before)[80:, 60:].max() < 0.005  # and beside the patch nothing is let through that was held

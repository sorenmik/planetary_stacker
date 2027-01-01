"""The test bench's air behaves like the textbook's: how much it moves the picture, how blurred a long exposure is, how alike
two places are."""
from __future__ import annotations

import math

import numpy as np
import pytest

from planetary_stacker.bench.seeing import (ARCSEC, LAYERS, Air, Blur, Layer, Telescope, Wave, annulus_otf, bend,
                                            long_exposure_fwhm,
                                            long_exposure_otf, perfect_psf, r0_of, tilt_variance)

TEL = Telescope(0.28, 0.34)
OUTER = 25.0
HIGH = Layer(10000.0, 1.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def airs() -> list[Air]:
    """One layer 10 km up, drawn four times. Small screens (15 m) are enough: the slow waves are added to them."""
    return [Air(1.5, TEL, 0.15, seed, (HIGH,), outer=OUTER, points=72, n=1024) for seed in range(4)]


def test_seeing_and_fried_parameter():
    assert r0_of(1.0) == pytest.approx(0.98 * 500e-9 * 206265, rel=0.01)
    assert r0_of(2.0) == pytest.approx(r0_of(1.0) / 2)


def test_the_picture_moves_as_much_as_the_theory_says(airs):
    field = np.random.default_rng(5).uniform(-600, 600, (4000, 2))  # 180 arcsec: many metres of the layer
    got = math.sqrt(np.mean([(a.shift(0.0, field) ** 2).mean() for a in airs])) * 0.15
    want = math.sqrt(tilt_variance(TEL.aperture, r0_of(1.5), OUTER, TEL.obstruction)) / ARCSEC
    assert got == pytest.approx(want, rel=0.12)


def test_theory_agrees_with_the_imagers_formula():
    from planetary_imager.imaging.seeing import motion_from_seeing

    # the imager's formula is for the centre of light and no outer scale; the plane through the wavefront moves a little more
    for aperture in (0.15, 0.28):
        ours = math.sqrt(tilt_variance(aperture, r0_of(1.5), 1e6)) / ARCSEC
        assert ours == pytest.approx(motion_from_seeing(1.5, aperture), rel=0.05)


def test_places_far_apart_move_differently(airs):
    """The difference of two places grows with their distance as the spectrum says: that is what local alignment is there
    for."""
    rng = np.random.default_rng(6)
    a = rng.uniform(-500, 500, (3000, 2))
    angle = rng.uniform(0, 2 * np.pi, 3000)
    last = 0.0
    for arcsec in (2.0, 6.0, 20.0):
        b = a + arcsec / 0.15 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        got = math.sqrt(np.mean([((air.shift(0.0, a) - air.shift(0.0, b)) ** 2).mean() for air in airs])) * 0.15
        want = math.sqrt(tilt_variance(TEL.aperture, r0_of(1.5), OUTER, TEL.obstruction,
                                       apart=HIGH.height * arcsec * ARCSEC)) / ARCSEC
        assert got == pytest.approx(want, rel=0.12)
        assert got > last
        last = got


def test_the_layers_drift_with_the_wind():
    air = Air(1.5, TEL, 0.15, 3, (Layer(0.0, 1.0, 10.0, 0.0),), points=72, n=512)
    place = np.array([[0.0, 0.0]])
    now, soon, later = (air.shift(t, place)[0] for t in (1.0, 1.002, 1.3))
    assert np.abs(now - soon).max() < 0.2
    assert np.abs(now - later).max() > 0.2


def test_same_seed_same_air():
    field = np.random.default_rng(0).uniform(-100, 100, (20, 2))
    a, b, c = (Air(1.5, TEL, 0.15, seed, LAYERS, n=512) for seed in (7, 7, 8))
    assert np.array_equal(a.shift(2.0, field), b.shift(2.0, field))
    assert np.array_equal(a.wavefronts(2.0, field), b.wavefronts(2.0, field))
    assert not np.allclose(a.shift(2.0, field), c.shift(2.0, field))


def test_a_long_exposure_has_the_right_contrast():
    """The mean of many short exposures, shifts included, against exp(-D/2) times the opening's own contrast."""
    scale = 0.10
    contrasts = []
    for seed in range(3):
        air = Air(2.0, TEL, scale, seed, (HIGH,), outer=OUTER, points=120, n=1024)
        blur = Blur(air, (64, 64), [Wave(540, 1.0, 0)], 1, pixel=0)
        n = air.size_for(540)
        nm = blur.real_nm[0]
        buf, total = np.zeros((n, n, 2), np.float32), np.zeros((n, n))
        field = np.random.default_rng(seed).uniform(-1500, 1500, (250, 2))
        fronts = air.wavefronts(0.0, field)
        fronts += ((air.shift(0.0, field) * scale * ARCSEC) @ air._plane[1][1:]).reshape(fronts.shape)
        phase = fronts * np.float32(2 * np.pi / (nm * 1e-9))
        for p in phase:
            total += blur.psf(0, air.mask * np.cos(p), air.mask * np.sin(p), buf)
        otf = np.fft.fft2(total / total.sum()).real
        contrasts.append((otf[0, :n // 2] + otf[:n // 2, 0]) / 2)
    sep = np.fft.fftfreq(n)[:n // 2] / (scale * ARCSEC) * nm * 1e-9
    want = long_exposure_otf(2.0, nm, TEL, OUTER, np.maximum(sep, 1e-5))
    k = (sep > 0.01) & (sep < 0.12)
    assert np.abs(np.mean(contrasts, axis=0)[k] - want[k]).max() < 0.05
    assert long_exposure_fwhm(2.0, 540, TEL, 1e5) == pytest.approx(2.0, rel=0.1)
    assert long_exposure_fwhm(2.0, 540, TEL, OUTER) < long_exposure_fwhm(2.0, 540, TEL, 1e5)


def test_without_air_only_the_telescope_is_left():
    rng = np.random.default_rng(1)
    scene = np.zeros((96, 96), np.float32)
    scene[20:70, 25:75] = 1 + rng.random((50, 50), np.float32)
    air = Air(0.0, TEL, 0.15, 1, points=80)
    seen, strehl = Blur(air, scene.shape, [Wave(540, 1.0, 0)], 1).apply(scene, [0.0])
    n = 192
    kernel = perfect_psf(TEL, 540, 0.15, n, pixel=1.0)
    big = np.pad(scene, ((48, 48), (48, 48)), "edge")
    want = np.fft.ifft2(np.fft.fft2(big) * np.fft.fft2(_first_corner(kernel))).real[48:-48, 48:-48]
    assert strehl == pytest.approx(1.0, abs=0.01)
    assert seen.sum() == pytest.approx(scene.sum(), rel=0.02)
    assert np.abs(seen - want).std() < 0.02


def test_a_moment_without_the_planet():
    """(A gust has carried it out of the picture.)"""
    blur = Blur(Air(2.0, TEL, 0.15, 1, points=80), (64, 64), [Wave(540, 1.0, 0)], 1)
    empty = np.zeros((64, 64), np.float32)
    active = blur.active(empty, 0.03)
    seen, strehl = blur.apply(empty, [0.0], active)
    assert not active.any() and np.abs(seen).max() < 1e-6 and 0 < strehl < 1


def _first_corner(kernel: np.ndarray) -> np.ndarray:
    """`perfect_psf` gives the packed transform or the picture, whichever; here: the picture with its middle at (0, 0)."""
    import cv2

    k = cv2.dft(kernel, flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    return k / k.sum()


def test_contrast_of_an_opening():
    v = np.linspace(0, 1, 50)
    whole, ring = annulus_otf(v, 0.0), annulus_otf(v, 0.34)
    assert whole[0] == pytest.approx(1) and ring[0] == pytest.approx(1)
    assert np.all(np.diff(whole) < 0) and whole[-1] == pytest.approx(0, abs=1e-6)
    assert ring[20] < whole[20] and ring[45] > whole[45]  # an obstruction takes from the coarse and gives to the fine


def test_bending_moves_things_where_the_shift_says():
    scene = np.zeros((40, 60), np.float32)
    scene[20, 30] = 1
    shift = np.zeros((40, 60, 2), np.float32)
    shift[..., 0], shift[..., 1] = 5, -3
    y, x = np.unravel_index(np.argmax(bend(scene, shift)), scene.shape)
    assert (x, y) == (35, 17)

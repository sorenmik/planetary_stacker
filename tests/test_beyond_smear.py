"""The colour smear inside one channel (finish/smear.py): made-up pictures with a known smear."""
import math

import cv2
import numpy as np
import pytest

from planetary_stacker.finish import smear
from planetary_stacker.model import Meta, Stack, StackSettings


def _scene(seed: int = 3, size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 1.2)
    return 0.5 + 0.1 * a / float(a.std())


def _smeared(img: np.ndarray, vector: tuple[float, float]) -> np.ndarray:
    return np.fft.irfft2(np.fft.rfft2(img) * smear.otf(img.shape, vector), s=img.shape).astype(np.float32)


def _error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b)[40:-40, 40:-40] ** 2)))


def test_the_air_spreads_blue_more_than_red():
    assert smear.air_index(450) > smear.air_index(650) > 2.7e-4
    # about 1.9 arcsec between the middles of blue and red at 22 degrees: the known size of it
    assert 1.6 < smear.spread_arcsec(462, 637, 22.0) < 2.2
    assert smear.spread_arcsec(462, 637, 60.0) < 0.5


def test_lengths_from_the_shift_between_red_and_blue():
    r, g, b = smear.from_colour_shift((10.0, -5.0))
    for v in (r, g, b):  # along the same line as the shift
        assert v[0] * -5.0 == pytest.approx(v[1] * 10.0, abs=1e-6)
    assert math.hypot(*b) > math.hypot(*g) > math.hypot(*r) > 0
    # the same numbers the altitude gives: the ratio does not depend on how low the object is
    for altitude in (20.0, 45.0):
        between = smear.spread_arcsec(462.5, 637.5, altitude)
        inside = smear.spread_arcsec(420, 505, altitude)
        assert math.hypot(*smear.from_colour_shift((between, 0.0))[2]) == pytest.approx(inside, rel=1e-6)


def test_from_altitude_points_to_the_zenith():
    v = smear.from_altitude(22.0, 0.15, 0.0, "B")
    assert v[0] == pytest.approx(0.0, abs=1e-9) and v[1] < 0  # up on the picture is towards smaller y
    assert 8.0 < -v[1] < 12.0
    east = smear.from_altitude(22.0, 0.15, 90.0, "B")
    assert east[0] == pytest.approx(-v[1]) and east[1] == pytest.approx(0.0, abs=1e-9)
    assert math.hypot(*smear.from_altitude(22.0, 0.15, 0.0, "B", left=0.25)) == pytest.approx(-v[1] / 4)


def test_taking_out_brings_the_picture_back():
    truth = _scene()
    vector = (5.0, -3.0)
    seen = _smeared(truth, vector)
    back = smear.take_out(seen, vector)
    assert _error(back, truth) < 0.75 * _error(seen, truth)  # (what the smear wiped out altogether stays lost)
    assert float(back.mean()) == pytest.approx(float(seen.mean()), abs=2e-3)


def test_a_wrong_length_or_direction_does_less_but_no_harm():
    truth = _scene(5)
    vector = (6.0, 0.0)
    seen = _smeared(truth, vector)
    untouched = _error(seen, truth)
    for wrong in ((4.8, 0.0), (7.2, 0.0), (5.9, 1.04)):  # 20 % short, 20 % long, 10 degrees off
        assert _error(smear.take_out(seen, wrong), truth) < untouched


def test_noise_is_not_made_much_stronger():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((128, 128)).astype(np.float32)
    out = smear.take_out(noise, (7.0, 2.0))
    assert float(out.std()) < 1.6 * float(noise.std())
    assert float(np.abs(smear.undo_gain((128, 128), (7.0, 2.0))).max()) <= 1.0 / (2 * smear.DOUBT) * (1 + smear.DOUBT ** 2) + 1e-5


def test_a_short_smear_leaves_the_picture_alone():
    img = _scene()
    assert smear.take_out(img, (0.3, 0.2)) is img


def test_both_halves_stay_comparable():
    a, b = _scene(1), _scene(2)
    v = (4.0, 4.0)
    both = smear.take_out((a + b) / 2, v)
    assert np.allclose(both, (smear.take_out(a, v) + smear.take_out(b, v)) / 2, atol=1e-5)


def _stack(image: np.ndarray, info: dict, meta: Meta | None = None, enlarge: float = 1.0) -> Stack:
    return Stack(image=image, half_a=image, half_b=image, weight=np.ones(image.shape[:2], np.float32), scale=0.15,
                 meta=meta or Meta(), settings=StackSettings(enlarge=enlarge), info=info)


def test_of_stack_adds_what_the_stacker_and_finish_found():
    colour = np.zeros((8, 8, 3), np.float32)
    info = {"colour_shift_px": {"red": [-5.0, 2.8], "blue": [0.0, 0.0]}}
    alone = smear.of_stack(_stack(colour, info))
    assert alone == smear.from_colour_shift((5.0, -2.8))
    more = smear.of_stack(_stack(colour, info, enlarge=2.0), [(0.0, 0.0), (0.0, 0.0), (6.0, -3.2)])
    assert more == smear.from_colour_shift((16.0, -8.8))
    assert smear.of_stack(_stack(colour, {})) == [(0.0, 0.0)] * 3


def test_of_stack_for_one_colour_needs_the_altitude():
    mono = np.zeros((8, 8), np.float32)
    assert smear.of_stack(_stack(mono, {})) == [(0.0, 0.0)]
    meta = Meta()
    meta.put("altitude_deg", 25.0, "imager")
    meta.put("zenith_deg", 30.0, "imager")
    assert smear.of_stack(_stack(mono, {}, meta)) == [(0.0, 0.0)]  # the filter is not known: the length would be a guess
    meta.put("filter", "B", "imager")
    (v,) = smear.of_stack(_stack(mono, {}, meta))
    assert v == smear.from_altitude(25.0, 0.15, 30.0, "B", left=smear.CAREFUL)  # rather too short than too long

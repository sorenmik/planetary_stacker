"""The trained noise remover: off unless asked for, can only take away, and the saved picture says that it was used."""
from dataclasses import replace

import numpy as np
import pytest

from planetary_stacker.finish import ai, trained_noise
from planetary_stacker.finish.finish import Finisher
from planetary_stacker.finish.recipe import built_in
from planetary_stacker.finish.trial import Blur, inside, observed, planet
from planetary_stacker.io.save import save_picture
from planetary_stacker.model import FinishSettings, Meta


class Says:
    """Stands in for the network: the same number everywhere, or any number at all."""

    def __init__(self, value: float | None) -> None:
        self.value, self.rng = value, np.random.default_rng(1)

    def __call__(self, f):
        assert f.shape[2] == trained_noise.FEATURES and np.isfinite(f).all()
        return (self.rng.random(f.shape[:2]) if self.value is None else np.full(f.shape[:2], self.value)).astype(np.float32)


@pytest.fixture(scope="module")
def planet_and_noise():
    truth, outline, scale = planet("jupiter", 45, (120, 130))
    stack = observed(truth, Blur(3.0), noise=0.02, outline=outline)
    stack.meta.put("object", "jupiter", "typed in")
    return truth, outline, stack


def test_it_can_only_take_away():
    rng = np.random.default_rng(0)
    x = rng.normal(0.4, 0.1, (90, 110, 3)).astype(np.float32)
    x[:, 60:] = 0.4  # nothing is there
    noise = rng.normal(0, 0.1, x.shape).astype(np.float32)
    assert np.array_equal(trained_noise.clean(x, noise, 0.0, 3.0, 3.0, use=Says(0.3)), x)  # amount 0: untouched
    assert np.allclose(trained_noise.clean(x, noise, 1.0, 3.0, 3.0, use=Says(1.0)), x, atol=1e-5)  # it keeps all: the same
    none = trained_noise.clean(x, noise, 1.0, 3.0, 3.0, use=Says(0.0))  # it keeps nothing: only what is coarser is left
    assert none[:, :50].std() < 0.1 * x[:, :50].std()
    for says in (Says(None), Says(0.5), Says(7.0), Says(-3.0)):  # whatever a network says, also one gone wrong
        out = trained_noise.clean(x, noise, 1.0, 3.0, 3.0, use=says)
        assert np.allclose(out[:, 95:], 0.4, atol=1e-3)  # where nothing was, nothing appears
        assert out[:, :50].std() <= x[:, :50].std() * 1.001


def test_one_colour():
    x = np.random.default_rng(0).normal(0.4, 0.1, (64, 70)).astype(np.float32)
    assert np.allclose(trained_noise.clean(x, 0.1 * x, 1.0, 3.0, 3.0, use=Says(1.0)), x, atol=1e-5)
    y = trained_noise.clean(x[..., None], 0.1 * x[..., None], 1.0, 3.0, 3.0, use=Says(1.0))
    assert y.shape == (64, 70, 1) and np.allclose(y[..., 0], x, atol=1e-5)


def test_off_unless_asked_for(planet_and_noise):
    truth, outline, stack = planet_and_noise
    assert not FinishSettings().trained_noise and "trained_noise" not in ai.SETS
    assert not any(built_in(k).finish.trained_noise for k in ("jupiter", "saturn", "mars", "moon", "sun"))
    f = Finisher(stack)
    usual = f.finish(built_in("jupiter").finish)
    ours = f.finish(replace(built_in("jupiter").finish, trained_noise=True))
    assert ours.settings.trained_noise and not np.array_equal(ours.image, usual.image)
    assert np.array_equal(f.finish(built_in("jupiter").finish).image, usual.image)
    # where it has nothing to do the picture is the same, and the file must not say that it was used
    for other in ({"method": "none"}, {"method": "none", "auto": False, "layers": [[2.0, 0.5]] * 6}, {"denoise": 0.0}):
        with_, without = (f.finish(replace(built_in("jupiter").finish, trained_noise=v, **other)) for v in (True, False))
        assert not with_.settings.trained_noise and np.array_equal(with_.image, without.image)
    assert ai.suggest(stack, replace(built_in("jupiter").finish, trained_noise=True)).settings.trained_noise  # (left as it is)
    # nearer to the truth than with all the noise left in
    where = inside(outline, truth.shape[:2]) > 0.5
    look = replace(built_in("jupiter").finish, local_contrast=0.0)
    aim = Finisher(observed(truth, Blur(3.0), noise=0.0002, outline=outline)).finish(look).image
    none, now = (f.finish(replace(look, white=None, **v)).image for v in ({"denoise": 0.0}, {"trained_noise": True}))
    assert np.std((now - aim)[where]) < np.std((none - aim)[where])


def test_the_file_says_so(tmp_path):
    img = np.full((8, 9), 0.5, np.float32)
    s = FinishSettings(trained_noise=True, strength=0.2)
    data = save_picture(tmp_path / "a.png", img, made=s).read_bytes()
    assert b"trained network" in data and b"strength=0.2 trained_noise=true" in data
    assert b"trained network" in save_picture(tmp_path / "a.tif", img, made=s).read_bytes()
    plain = save_picture(tmp_path / "b.png", img, made=FinishSettings(strength=0.2)).read_bytes()
    assert b"trained" not in plain and b"Settings: strength=0.2" in plain
    meta = Meta()
    meta.put("object", "jupiter", "file")  # (its recipe has more colour than usual: that this picture has not is said too)
    assert b"saturation=1.0" in save_picture(tmp_path / "c.png", img, meta=meta, made=FinishSettings()).read_bytes()

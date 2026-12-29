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


def _picture(shape: tuple, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Something with edges, smooth places and grain, and its noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    x = 0.4 + 0.2 * np.sin(xx / 7.0) * np.cos(yy / 11.0) + 0.2 * (np.hypot(yy - 0.4 * shape[0], xx - 0.5 * shape[1]) < 0.3 * shape[0])
    x = (x if len(shape) == 2 else x[..., None] * np.array([1.0, 0.9, 0.7])) + rng.normal(0, 0.02, shape)
    return x.astype(np.float32), rng.normal(0, 0.02, shape).astype(np.float32)


@pytest.mark.parametrize("act", ["tanh", "hard"])
def test_the_quick_way_answers_as_the_plain_one(act):
    # a network with numbers of its own, and one whose limits cut into what it is told
    rng = np.random.default_rng(3)
    x, noise = _picture((83, 97))
    lay, rest, power, nrest, quiet = trained_noise.layers_of(x, noise)
    for spread in (2.0, 0.3):
        w = [rng.normal(0, 0.5, v).astype(np.float32) for v in ((trained_noise.FEATURES, 7), 7, (7, 5), 5, (5, 1), 1)]
        net = trained_noise.Net(rng.normal(3.0, 1.0, trained_noise.FEATURES).astype(np.float32),
                                np.full(trained_noise.FEATURES, spread, np.float32), w, act=act)
        for level in range(trained_noise.LAYERS):
            f = trained_noise.describe(lay, power, quiet, level, 3.0, 2.5, surface=True, whole=4.2)
            told = trained_noise._places(lay, power, quiet, level)
            same = trained_noise._same(level, 3.0, 2.5, False, 4.2, True)
            plain, quick = net(f), net.keep(told.copy(), same)
            assert np.ptp(plain) > 0.02 and np.abs(plain - quick).max() < 1e-4
            # asked for some places only: the same there, and 1 elsewhere
            some = rng.random(plain.shape) < 0.3
            part = net.keep(told.copy(), same, some)
            assert np.abs(part - quick)[some].max() < 1e-6 and (part[~some] == 1).all()


def test_teaching_and_running_tell_the_network_the_same():
    x, noise = _picture((70, 90, 3))
    lum, nlum = x.mean(axis=2), noise.mean(axis=2)
    seen = []

    class Notes(Says):
        def __call__(self, f):
            seen.append(f.copy())
            return super().__call__(f)

    trained_noise.clean(x, noise, 1.0, 3.0, 2.5, use=Notes(0.5))
    assert len(seen) == 4 * trained_noise.LAYERS  # the brightness, and what each colour has more
    bright = {}
    for part, (v, n) in enumerate([(lum, nlum)] + [(x[..., c] - lum, noise[..., c] - nlum) for c in range(3)]):
        lay, rest, power, nrest, quiet = trained_noise.layers_of(v, n)
        for level in range(trained_noise.LAYERS):
            f = trained_noise.describe(lay, power, quiet, level, 3.0, 2.5, bright.get(level) if part else None)
            if not part:
                bright[level] = f[..., 0]
            # (running: the three colours at once, in the order brightness, then layer by layer)
            ran = seen[level if not part else trained_noise.LAYERS + 3 * level + part - 1]
            assert f.shape == ran.shape and np.abs(f - ran).max() < 1e-4


@pytest.mark.parametrize("shape", [(90, 110, 3), (131, 97)])
def test_asked_only_where_needed_it_says_the_same(shape):
    x, noise = _picture(shape)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    everywhere = trained_noise.clean(x, noise, 1.3, 3.0, 2.5, whole=(whole := {}))
    assert np.abs(everywhere - x).max() > 0.005
    for needed in (np.hypot(yy - 50, xx - 40) < 25, (yy > 20) & (xx > 60), yy < 0):
        some = trained_noise.clean(x, noise, 1.3, 3.0, 2.5, needed=needed)  # (and each layer as a whole is measured the same)
        assert np.abs(some - everywhere)[needed].max(initial=0) < 2e-6
        assert np.array_equal(some, trained_noise.clean(x, noise, 1.3, 3.0, 2.5, whole=dict(whole), needed=needed))
    assert np.array_equal(everywhere, trained_noise.clean(x, noise, 1.3, 3.0, 2.5))  # the same numbers, the same picture


def test_another_amount_needs_no_new_answer(planet_and_noise, monkeypatch):
    truth, outline, stack = planet_and_noise
    asked = []
    measure = trained_noise.measure
    monkeypatch.setattr(trained_noise, "measure", lambda *a, **k: asked.append(1) or measure(*a, **k))
    look = replace(built_in("jupiter").finish, trained_noise=True)
    f = Finisher(stack)
    first = f.finish(look).image
    more = f.finish(replace(look, denoise=1.6)).image
    assert len(asked) == 1 and not np.array_equal(first, more)
    assert np.array_equal(f.finish(look).image, first)
    assert np.array_equal(Finisher(stack).finish(replace(look, denoise=1.6)).image, more)  # as when it is asked anew
    f.finish(replace(look, strength=0.3))  # another sharpening is another picture
    assert len(asked) == 3


def test_a_file_of_the_first_kind_is_read(tmp_path):
    # (it did not say what its hidden layers do: tanh)
    net = trained_noise.net()
    np.savez_compressed(tmp_path / "old.npz", middle=net.middle, spread=net.spread, about="old",
                        **{f"w{i}": v.astype(np.float16) for i, v in enumerate(net.weights)})
    old = trained_noise.Net.load(tmp_path / "old.npz")
    assert old.act == "tanh" and old.about == "old"
    net.save(tmp_path / "new.npz")
    assert trained_noise.Net.load(tmp_path / "new.npz").act == net.act
    f = np.random.default_rng(0).normal(2, 2, (5, 6, trained_noise.FEATURES)).astype(np.float32)
    assert np.array_equal(trained_noise.Net.load(tmp_path / "new.npz")(f), net(f))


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

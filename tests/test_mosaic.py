"""Moon mosaics against known truth: a big made-up Moon, cut into tiles that are moved, turned, blurred and lit differently."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.mosaic import make
from planetary_stacker.mosaic.blend import Source, blend, lay_seams
from planetary_stacker.mosaic.light import Light, even_out
from planetary_stacker.mosaic.place import Hint, Place, look_at, place_tiles
from planetary_stacker.mosaic.trial import Trial, make_trial, moon_picture, place_error

REAL = Path(__file__).parents[1] / "training_data"
PLAIN = make.MosaicOptions(on_map=False, workers=4)


@pytest.fixture(scope="module")
def moon() -> np.ndarray:
    return moon_picture(1500)


@pytest.fixture(scope="module")
def goal(moon) -> Trial:
    """The plan's goal: 17 tiles, one behind clouds and taken again, one behind clouds and not, one missing."""
    return make_trial(moon, 470, 330, clouded=(5, 10), again=(5,), missing=(3,), turn_deg=0.6, light=0.06)


@pytest.fixture(scope="module")
def joined(goal) -> make.Mosaic:
    return make.join(goal.tiles, goal.hints, PLAIN)


def _to_mosaic(m: make.Mosaic):
    used = sorted(t.source for t in m.placed if t.source is not None and t.state != "other try")
    return (lambda k, x, y: m.places[used.index(k)].to_mosaic(x, y)), used


def _truth_on(trial: Trial, m: make.Mosaic) -> np.ndarray:
    """The big Moon as the mosaic lies (the best shift, turn and scale)."""
    to, used = _to_mosaic(m)
    p, q = [], []
    for k in used:
        h, w = trial.tiles[k].weight.shape
        x, y = np.meshgrid(np.arange(20, w, 90.0), np.arange(20, h, 90.0))
        p.append(np.column_stack(to(k, x.ravel(), y.ravel())))
        q.append(np.column_stack(trial.true[k].to_truth(x.ravel(), y.ravel())))
    g, _ = cv2.estimateAffinePartial2D(np.concatenate(p), np.concatenate(q), method=cv2.LMEDS)
    h, w = m.stack.weight.shape
    return cv2.warpAffine(trial.truth, g, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def _jumps(m: make.Mosaic, truth: np.ndarray, reach: float = 7.0, piece: float = 60.0) -> np.ndarray:
    """How much the brightness jumps across each piece of the seams, more than the truth does (parts of 1)."""
    soft = [cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), 4.0) for a in (m.stack.image, truth)]
    ratio = soft[0] / np.maximum(soft[1], 1e-3)
    out = []
    for line in m.seams:
        p = np.asarray(line, float)
        if len(p) < 2:
            continue
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        s = np.arange(0, d[-1], 3.0)
        x, y = np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])
        tx, ty = (np.gradient(cv2.blur(x[None], (5, 1))[0]) if len(x) > 1 else 0 * x,
                  np.gradient(cv2.blur(y[None], (5, 1))[0]) if len(y) > 1 else 0 * y)
        n = np.hypot(tx, ty) + 1e-9
        a, b = (cv2.remap(ratio, (x - k * ty / n).astype(np.float32), (y + k * tx / n).astype(np.float32),
                          cv2.INTER_LINEAR).ravel() for k in (reach, -reach))
        lit = cv2.remap(soft[1], x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR).ravel() > 0.12
        cell = (s // piece).astype(int)
        out += [abs(float(np.mean(a[c] - b[c]))) for i in np.unique(cell) if (c := (cell == i) & lit).sum() >= 12]
    return np.array(out)


def test_tiles_lie_where_they_belong(goal, joined):
    to, used = _to_mosaic(joined)
    e = place_error(goal, to, used)
    assert len(used) == len(goal.tiles) - 1 >= 15 and e.rms < 0.2 and e.worst < 0.3
    assert joined.apart_px < 0.15


def test_better_try_is_used_and_the_missing_tile_told(goal, joined):
    by = {}
    for t in joined.placed:
        by.setdefault(t.number, []).append(t)
    tries = {t.state: t.source for t in by[6]}
    assert goal.true[tries["placed"]].bad == "" and goal.true[tries["other try"]].bad == "clouds"
    assert [t.state for t in by[4]] == ["missing"]
    text = " ".join(joined.notes)
    assert "Tile 6 was recorded twice" in text and "Tile 4 is missing" in text and "Tile 11 was behind clouds" in text
    clouds = next(t for t in joined.placed if t.number == 11)
    assert clouds.clear < 0.6 and clouds.note
    # the thin light of a cloud costs contrast nowhere that another tile shows: it is used less than its place alone would give
    assert clouds.used < np.median([t.used for t in joined.placed if t.state == "placed"])
    assert json.dumps(joined.stack.info)


def test_what_is_missing_is_black_with_no_weight(joined):
    s = joined.stack
    hole = s.weight <= 0
    gone = np.array(next(t for t in joined.placed if t.state == "missing").outline, np.float32)
    place = np.zeros(s.weight.shape, np.uint8)
    cv2.fillConvexPoly(place, np.rint(gone).astype(np.int32), 1)
    assert (hole & (place > 0)).sum() > 0.2 * place.sum()  # its middle was on no other tile
    for a in (s.image, s.half_a, s.half_b):
        assert (np.asarray(a)[hole] == 0).all() and np.isfinite(a).all()


def test_seams_cannot_be_seen(goal, joined):
    truth = _truth_on(goal, joined)
    j = _jumps(joined, truth)
    assert len(j) > 40
    assert np.median(j) < 0.005 and np.percentile(j, 90) < 0.01  # 1 %
    c = joined.check
    assert c.brightness < c.texture  # and less than the ground itself changes from one side to the other
    assert c.sharpness < 1.35 * c.sharpness_beside
    light = joined.stack.info["mosaic"]
    assert light["light_before"] > 0.02 and light["light_after"] < 0.003


def test_mosaic_shows_the_truth(goal, joined):
    truth, img = (cv2.GaussianBlur(np.asarray(a), (0, 0), 8) for a in (_truth_on(goal, joined), joined.stack.image))
    on = (truth > 0.25) & (cv2.erode((joined.stack.weight > 0).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
    r = img[on] / truth[on]
    assert np.std(r) / np.mean(r) < 0.03  # the light's slow error over the whole Moon
    assert np.corrcoef(img[on], truth[on])[0, 1] > 0.99


def test_halves_go_the_same_way(joined):
    s = joined.stack
    on = s.weight > 0
    assert np.abs(0.5 * (s.half_a + s.half_b) - s.image)[on].max() < 2e-3
    noise = (s.half_a - s.half_b)[on].std() / 2
    assert 0.0005 < noise < 0.006


def test_any_order_and_no_list(goal):
    order = np.random.default_rng(3).permutation(len(goal.tiles))
    looks = [look_at(goal.tiles[k]) for k in order]
    p = place_tiles(looks, None, workers=4)
    assert all(q is not None for q in p.places)
    e = place_error(goal, lambda k, x, y: p.places[list(order).index(k)].to_mosaic(x, y))
    assert e.rms < 0.2 and e.worst < 0.4


def test_upside_down_tile_and_a_foreign_one(goal, moon):
    looks = [look_at(goal.tiles[k]) for k in (6, 7, 8)]
    turned = [np.ascontiguousarray(a[::-1, ::-1]) for a in (looks[1].lum, looks[1].valid)]
    looks[1] = type(looks[1])(turned[0], turned[1], looks[1].noise)  # after a meridian flip
    foreign = np.random.default_rng(0).standard_normal((330, 470)).astype(np.float32)
    looks.append(type(looks[0])(cv2.GaussianBlur(foreign, (0, 0), 3) * 0.2 + 0.3, np.ones((330, 470), np.uint8), 0.002))
    p = place_tiles(looks, None, workers=4)
    assert abs(abs(p.places[1].turn_deg - p.places[0].turn_deg) - 180) < 3
    assert p.places[3] is None and p.apart_px < 0.2


def test_dark_tile_goes_where_the_list_says(goal):
    looks = [look_at(goal.tiles[k]) for k in (6, 7, 8)]
    listed = {t["index"]: t for t in goal.hints["tiles"]}
    hints = [Hint(listed[goal.true[k].index]["mx"], listed[goal.true[k].index]["my"],
                  listed[goal.true[k].index]["rotation_deg"]) for k in (6, 7, 8)]
    looks[2] = type(looks[2])(np.random.default_rng(0).normal(0, 0.002, looks[2].lum.shape).astype(np.float32), looks[2].valid,
                              0.002)
    p = place_tiles(looks, hints, workers=4)
    assert p.how[2] == "list"
    e = place_error(goal, lambda k, x, y: p.places[(6, 7, 8).index(k)].to_mosaic(x, y), [6, 7, 8])
    assert e.each[8] < 25  # px: no better than the mount and the imager's list


def test_uneven_light_is_found():
    rng = np.random.default_rng(1)
    ground = np.clip(0.5 + 0.1 * cv2.GaussianBlur(rng.standard_normal((400, 900)).astype(np.float32), (0, 0), 6) * 8, 0.1, 1)
    places = [Place(np.array([[1.0, 0, x], [0, 1, 0]]), (400, 400)) for x in (0, 250, 500)]
    u = np.linspace(-1, 1, 400, dtype=np.float32)
    lit = [1.0 + 0.05 * u, 0.9 - 0.04 * u, 1.08 * np.ones(400, np.float32)]
    pics = [ground[:, x:x + 400] * g for x, g in zip((0, 250, 500), lit)]
    e = even_out(pics, [0.0] * 3, places, [np.ones((400, 400), np.float32)] * 3)
    assert e.before > 0.05 and e.after < 0.006
    off = even_out(pics, [0.0] * 3, places, [np.ones((400, 400), np.float32)] * 3, enabled=False)
    assert all(v[0].none for v in off.lights)


def test_blocks_give_the_same_as_one_piece():
    rng = np.random.default_rng(2)
    a = cv2.GaussianBlur(rng.standard_normal((700, 1300)).astype(np.float32), (0, 0), 2) + 1
    tiles = [a[:, :800], a[:, 500:] * 1.03]
    places = [Place(np.array([[1.0, 0, 0], [0, 1, 0]]), (800, 700)), Place(np.array([[1.0, 0, 500], [0, 1, 0]]), (800, 700))]
    src = [Source(t, (t, t), np.ones(t.shape, np.float32), p, [Light(np.r_[1.0, np.zeros(10)], np.zeros(3), 0.0)], 0.0, 0.001)
           for t, p in zip(tiles, places)]
    seams = lay_seams(src, (700, 1300))
    one, two = (blend(src, seams, (700, 1300), 4, workers=w) for w in (1, 3))
    assert np.array_equal(one.image, two.image)
    kept = {}

    def disk(name, shape):
        kept[name] = np.zeros(shape, np.float32)
        return kept[name]
    three = blend(src, seams, (700, 1300), 4, make=disk)
    assert np.array_equal(three.image, one.image) and kept


def test_colour_tiles(moon):
    t = make_trial(moon, 700, 520, colour=True, haze=0.0)
    m = make.join(t.tiles[2:5], None, PLAIN)
    s = m.stack
    assert s.image.ndim == 3 and s.half_a.shape == s.image.shape and s.black == [0.0] * 3
    lit = s.image[..., 0] > 0.2
    assert np.allclose(np.median(s.image[lit], axis=0) / np.median(s.image[lit][:, 0]), (1, 0.92, 0.8), atol=0.01)
    with pytest.raises(ValueError, match="colour"):
        grey = make_trial(moon, 700, 520, haze=0.0).tiles[0]
        make.join([t.tiles[1], grey], None, PLAIN)


def test_memory_is_told_and_the_disk_used(goal, tmp_path):
    n = make.memory_need((12000, 12000), False)
    assert 2.0 < n["result"] < 2.3 and n["result"] + n["work"] < 8
    m = make.join(goal.tiles[:3], goal.hints, make.MosaicOptions(on_map=False, memory_gb=1.0), folder=tmp_path)
    assert isinstance(m.stack.image, np.memmap) and any("on the disk" in t for t in m.notes)
    assert float(m.stack.image.max()) > 0.3
    m.stack.save(tmp_path / "a.stacker")
    assert (tmp_path / "a.stacker").stat().st_size > 1e6


def test_it_can_be_stopped(goal):
    job = Job(lambda done, text: job.stop() if done > 0.3 else None)
    with pytest.raises(Stopped):
        make.join(goal.tiles, goal.hints, PLAIN, job)


def test_one_tile_and_none(goal):
    m = make.join(goal.tiles[7:8], None, PLAIN)
    assert m.stack.image.shape == goal.tiles[7].image.shape and np.allclose(m.stack.image[4:-4, 4:-4],
                                                                            goal.tiles[7].image[4:-4, 4:-4], atol=2e-3)
    with pytest.raises(ValueError):
        make.join([], None)


def test_options_there_and_back():
    o = make.MosaicOptions(use={3: 1}, north_up=True)
    assert make.MosaicOptions.from_json(json.loads(json.dumps(o.to_json()))) == o


@pytest.mark.slow
def test_the_goal_in_full_size():
    """3000 px, 17 tiles of 900 x 620, the air bending each tile by 0.1 px."""
    t = make_trial(moon_picture(3000), 900, 620, clouded=(5,), again=(5,), missing=(3,), bend_px=0.1)
    m = make.join(t.tiles, t.hints, make.MosaicOptions(on_map=False))
    to, used = _to_mosaic(m)
    assert place_error(t, to, used).rms < 0.3
    j = _jumps(m, _truth_on(t, m))
    assert np.median(j) < 0.005 and np.percentile(j, 90) < 0.01


@pytest.mark.real
@pytest.mark.slow
def test_two_real_panels():
    from planetary_stacker import pipeline
    files = sorted((REAL / "mixed" / "biggsky_quick-start").glob("**/Lunar_multiple/**/*.ser"))
    if len(files) < 2:
        pytest.skip("training_data is not here")
    from planetary_stacker.model import StackSettings
    tiles = [pipeline.stack_file(f, StackSettings(surface=True))[0] for f in files[:2]]
    m = make.join(tiles, None, PLAIN)
    assert m.apart_px < 0.5 and m.stack.info["mosaic"]["light_after"] < 0.01

"""Moon mosaics against known truth: a big made-up Moon, cut into tiles that are moved, turned, blurred and lit differently."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.model import Stack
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


def _of_the_shared(m: make.Mosaic, tile: make.PlacedTile) -> float:
    """Which part of the ground that a tile shares with others is shown from it (wherever the tiles lie)."""
    def on(t: make.PlacedTile) -> np.ndarray:
        return cv2.fillConvexPoly(np.zeros(m.stack.weight.shape, np.uint8), np.rint(np.array(t.outline)).astype(np.int32), 1)

    n = sum(on(t) for t in m.placed if t.state == "placed")
    mine, whole = on(tile) > 0, (m.stack.weight > 0).sum()
    return float((tile.used - (mine & (n == 1)).sum() / whole) / ((mine & (n > 1)).sum() / whole))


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
    # the thin light of a cloud costs contrast: of the ground that other tiles show too, it gets less than any of them
    got = {t.number: _of_the_shared(joined, t) for t in joined.placed if t.state == "placed"}
    assert got.pop(11) < 0.9 * min(got.values())
    assert json.dumps(joined.stack.info)


@pytest.mark.parametrize("plans", [(5, 3), (4, 4)])
def test_two_mosaics_joined_together_lose_no_tile(moon, plans):
    """The upper and the lower half of the Moon, each with a list of its own: tile 2 of one is not tile 2 of the other."""
    t = make_trial(moon, 620, 440)
    order = sorted(range(len(t.tiles)), key=lambda k: (t.true[k].row, t.true[k].col))
    above, below = order[:plans[0]], order[plans[0]:sum(plans)]
    tiles = []
    for part in (above, below):
        for n, k in enumerate(part):
            t.tiles[k].meta.put("mosaic_tile", f"{n + 1}/{len(part)}", "imager")
            tiles.append(t.tiles[k])
    m = make.join(tiles, None, PLAIN)
    assert [p.state for p in m.placed] == ["placed"] * sum(plans) and "twice" not in " ".join(m.notes)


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
    assert all(np.allclose(v[0].factor, Light.none().factor) and not v[0].stray.any() for v in off.lights)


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


def test_the_disk_is_used_when_little_memory_is_free(goal, tmp_path, monkeypatch):
    options, held = make.MosaicOptions(on_map=False), sum(s.image.nbytes * 4 for s in goal.tiles[:3]) / 2**30
    for free, may_use in ((64e9, 8.0), (None, 8.0), (1.5e9, 1.2e9 / 2**30 + held)):
        monkeypatch.setattr(make, "free_memory", lambda free=free: free)
        assert make._may_use_gb(options, goal.tiles[:3]) == pytest.approx(may_use, rel=1e-3)
    m = make.join(goal.tiles[:3], goal.hints, options, folder=tmp_path)
    assert isinstance(m.stack.image, np.memmap) and any("on the disk" in t for t in m.notes)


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


def test_wrong_list_is_not_believed(goal):
    """The list of another mosaic, or one whose tiles are mixed up: the craters say where the tiles belong."""
    listed = [goal.hints["tiles"][t.index] for t in goal.true]
    mixed = np.random.default_rng(3).permutation(len(listed))
    hints = [Hint(listed[k]["mx"], listed[k]["my"], listed[k]["rotation_deg"]) for k in mixed]
    p = place_tiles([look_at(s) for s in goal.tiles], hints, workers=4)
    on = [k for k in range(len(goal.tiles)) if p.how[k] == "craters"]
    assert len(on) >= len(goal.tiles) - 2 and "list" not in p.how  # (the two behind clouds may be left out)
    e = place_error(goal, lambda k, x, y: p.places[k].to_mosaic(x, y), on)
    assert e.rms < 0.3 and e.worst < 1.0


def test_tile_that_shows_nothing_does_not_darken_the_others():
    """A tile behind thick cloud (or with the cap on): no factor makes it equal to its neighbours."""
    rng = np.random.default_rng(1)
    ground = np.clip(0.5 + 0.1 * cv2.GaussianBlur(rng.standard_normal((400, 1150)).astype(np.float32), (0, 0), 6) * 8, 0.1, 1)
    at = (0, 250, 500, 400)
    places = [Place(np.array([[1.0, 0, x], [0, 1, 0]]), (400, 400)) for x in at]
    gains = (1.0, 0.95, 1.0, 1.05)
    pics = [ground[:, x:x + 400] * g for x, g in zip(at, gains)]
    pics[2] = rng.normal(0.002, 0.002, (400, 400)).astype(np.float32)
    e = even_out(pics, [0.0] * 4, places, [np.ones((400, 400), np.float32)] * 4)
    for k in (0, 1, 3):  # each of the others is as bright as the ground, times one number for all
        assert e.lights[k][0].factor[0] * gains[k] == pytest.approx(e.lights[0][0].factor[0], rel=0.03)
        assert 0.9 < e.lights[k][0].factor[0] * gains[k] < 1.1
    assert e.clear[2] < 0.1 and min(e.clear[k] for k in (0, 1, 3)) > 0.9


@pytest.mark.parametrize("at, gains", [((0, 250, 1000, 1250), (1.05, 0.95, 0.97, 1.03)),
                                       ((0, 250, 500, 1150), (1.04, 0.95, 1.0, 1.02))])
def test_groups_of_tiles_that_do_not_touch_keep_their_light(at, gains):
    """A row that was not recorded: nothing tells how bright one part is against the other, so neither may be darkened."""
    rng = np.random.default_rng(2)
    ground = np.clip(0.5 + 0.1 * cv2.GaussianBlur(rng.standard_normal((400, 1650)).astype(np.float32), (0, 0), 6) * 8, 0.1, 1)
    places = [Place(np.array([[1.0, 0, x], [0, 1, 0]]), (400, 400)) for x in at]
    u = np.linspace(-1, 1, 400, dtype=np.float32)
    pics = [ground[:, x:x + 400] * g * (1 + 0.04 * np.sin(9 * u + k)) for k, (x, g) in enumerate(zip(at, gains))]  # (thin cloud)
    e = even_out(pics, [0.0] * 4, places, [np.ones((400, 400), np.float32)] * 4)
    assert all(0.9 < light[0].factor[0] < 1.12 for light in e.lights) and min(e.clear) > 0.9


def test_north_up_is_written_down(moon):
    """Turned north up, a mirrored mosaic is mirrored no more, and north is at 0."""
    t = make_trial(moon, 620, 440, turn_deg=0.0)
    tiles = t.tiles[3:6]
    for s in tiles:
        s.meta.put("north_from", "assumed", "imager")  # (nobody had told the imager: then it was typed in)
        s.meta.put("north_deg", 90.0, "typed in")
        s.meta.put("mirrored", True, "typed in")
    m = make.join(tiles, None, make.MosaicOptions(on_map=False, workers=4, north_up=True))
    assert m.stack.meta.get_value("mirrored") is False and m.stack.meta.get_value("north_deg") == 0.0
    # north was to the right and east down: the tile's lower right corner is now in the upper left
    x, y = m.places[0].to_mosaic([0.0, 619.0], [0.0, 439.0])
    assert x[1] < x[0] and y[1] < y[0] and abs(abs(x[1] - x[0]) - 439) < 2 and abs(abs(y[1] - y[0]) - 619) < 2


def test_damaged_list_does_not_stop_the_mosaic(moon):
    """An entry of the list without its place (cut off, edited by hand): the tiles are joined all the same."""
    t = make_trial(moon, 620, 440, missing=(2,))
    for k in ("x", "y", "mx", "my"):
        t.hints["tiles"][0].pop(k)
    t.hints["tiles"][1]["my"] = None
    t.hints["tiles"].append({"row": 9, "col": 9})
    m = make.join(t.tiles[:4], t.hints, PLAIN)
    assert sum(p.state == "placed" for p in m.placed) == 4 and any(p.state == "missing" and p.number == 3 for p in m.placed)


def test_tiles_that_were_not_chosen_are_not_called_missing(moon):
    t = make_trial(moon, 620, 440, missing=(2,))
    for listed in t.hints["tiles"]:
        listed["file"] = None if listed["status"] == "missing" else f"tile-{listed['index'] + 1}.ser"
    m = make.join(t.tiles[:4], t.hints, PLAIN)
    text = " ".join(m.notes)
    assert "Tile 3 is missing" in text and text.count("missing") == 1
    others = [p for p in m.placed if p.state == "missing" and p.number != 3]
    assert len(others) == len(t.tiles) - 4 > 1 and all(p.note.startswith("Not chosen") for p in others)
    assert f"more tiles that were not chosen: {', '.join(str(p.number) for p in others)}." in text


def test_two_tiles_that_do_not_touch_go_by_the_list(goal):
    middle = [np.array(t.to_truth(234.5, 164.5)).ravel() for t in goal.true]
    far = max(range(len(middle)), key=lambda k: float(np.hypot(*(middle[k] - middle[0]))))
    listed = goal.hints["tiles"]
    hints = [Hint(listed[goal.true[k].index]["mx"], listed[goal.true[k].index]["my"], listed[goal.true[k].index]["rotation_deg"])
             for k in (0, far)]
    p = place_tiles([look_at(goal.tiles[k]) for k in (0, far)], hints, workers=2)
    assert p.how == ["craters", "list"]
    apart = np.array(p.places[1].to_mosaic(234.5, 164.5)).ravel() - np.array(p.places[0].to_mosaic(234.5, 164.5)).ravel()
    assert np.hypot(*(apart - (middle[far] - middle[0]))) < 40  # px: the mount and the list are no better
    # and without the list it is left out
    assert place_tiles([look_at(goal.tiles[k]) for k in (0, far)], None, workers=2).places[1] is None


def test_list_counts_the_cameras_px_also_for_enlarged_stacks(moon):
    """Stacks enlarged twice: the place of a missing tile is as large as a tile, not four times that."""
    t = make_trial(moon, 620, 440, missing=(2,))
    big = [make.Stack(*(cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                        for a in (s.image, s.half_a, s.half_b, s.weight)), s.time, s.first, s.last, meta=s.meta)
           for s in t.tiles[:4]]
    m = make.join(big, t.hints, PLAIN)
    gap = next(p for p in m.placed if p.state == "missing" and p.number == 3)
    assert cv2.contourArea(np.float32(gap.outline)) == pytest.approx(4 * 620 * 440, rel=0.05)


def test_mosaic_keeps_the_seeing_and_what_the_tiles_agree_on(moon):
    """Finishing takes the blur from the seeing and the telescope: a mosaic without them is sharpened less than its tiles."""
    t = make_trial(moon, 620, 440)
    seeing = [1.0, 2.0, 3.0, None]
    tiles = []
    for k, s in enumerate(t.tiles[:4]):
        meta = make.Meta(s.meta)
        meta.put("aperture_mm", 200.0, "imager")
        if k != 1:  # one tile does not say it, the others agree
            meta.put("obstruction", 0.33, "imager")
        meta.put("filter", "R" if k else "G", "imager")  # they disagree: not kept
        meta.put("seeing", seeing[k], "imager")
        tiles.append(make.Stack(s.image, s.half_a, s.half_b, s.weight, s.time, s.first, s.last, scale=0.5, meta=meta))
    m = make.join(tiles, t.hints, PLAIN)
    got = m.stack.meta
    part = {t.source: t.used for t in m.placed if t.source is not None and t.state != "other try"}
    told = [k for k in part if seeing[k] is not None]
    mean = sum(part[k] * seeing[k] for k in told) / sum(part[k] for k in told)
    assert got.source("seeing") == "measured" and got.get_value("seeing") == pytest.approx(mean, abs=0.02)
    assert 1.2 < got.get_value("seeing") < 2.8
    assert got.get_value("aperture_mm") == 200.0 and got.get_value("obstruction") == 0.33
    assert "filter" not in got
    assert m.stack.scale == pytest.approx(0.5, rel=0.02) and m.stack.time == pytest.approx(np.mean([s.time for s in tiles]))


def test_a_shorter_exposure_is_not_called_a_cloud():
    from planetary_stacker.mosaic.make import _shorter

    def tiles(*ms):
        out = []
        for v in ms:
            s = Stack(*[np.zeros((4, 4), np.float32)] * 4)
            if v is not None:
                s.meta.put("exposure_ms", v, "measured")
            out.append(s)
        return out

    assert _shorter(tiles(10.0, 2.0, 10.0), 1, 0.2) == "recorded with 2 ms instead of 10 ms"
    assert _shorter(tiles(10.0, 2.0, 10.0), 1, 0.05) == ""  # much darker than that: clouds as well
    assert _shorter(tiles(10.0, 4.0, 10.0, 4.0), 1, 0.4) == "recorded with 4 ms instead of 10 ms"
    assert _shorter(tiles(10.0, 10.0, 10.0), 1, 0.3) == "" and _shorter(tiles(10.0, None, 10.0), 1, 0.2) == ""

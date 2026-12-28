"""What was added to the core to make it quick, and to leave out what flies through the picture."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from test_core import SIZE, Memory, bend_field, colour_recording, disk_mask, error_to, planet, recording, see  # noqa: E402

from planetary_stacker.core import align, analyse as an, stacker  # noqa: E402
from planetary_stacker.core.analyse import Analysis, analyse  # noqa: E402
from planetary_stacker.core.frames import Some, Source, each_frame, free_memory  # noqa: E402
from planetary_stacker.core.stacker import preview, stack_recording  # noqa: E402
from planetary_stacker.model import StackSettings  # noqa: E402


# matching all patches at once ----------------------------------------------------------------------------------------------


def field_error(rng: np.random.Generator, how: str, noise: float) -> float:
    truth = planet(rng)
    patches = align.place_patches(truth, 32, 0.01, 1, False, 0.1)
    ref = align.Reference(truth, patches, 32, (30, 30, 162, 162))
    errors = []
    for _ in range(6):
        bx, by = bend_field(rng, SIZE, 0.8, 80)
        sx, sy = rng.uniform(-3, 3, 2)
        frame = see(truth, sx, sy, bx, by) + noise * rng.standard_normal(truth.shape).astype(np.float32)
        ox, oy, _ = ref.whole(frame, round(sx), round(sy))
        dx, dy, conf = (ref.local_flow if how == "flow" else ref.local_search)(frame, ox, oy, 6)
        vx, vy, _ = ref.field.nodes(dx, dy, conf)
        fx, fy = ref.field.dense(vx, 1, SIZE, SIZE) + ox, ref.field.dense(vy, 1, SIZE, SIZE) + oy
        errors.append(np.sqrt(np.mean(((fx - sx - bx) ** 2 + (fy - sy - by) ** 2)[disk_mask(48)])))
    return float(np.mean(errors))


@pytest.mark.parametrize("noise", [0.01, 0.04])
def test_matching_all_patches_at_once_is_no_worse_than_searching_each(noise):
    flow = field_error(np.random.default_rng(5), "flow", noise)
    search = field_error(np.random.default_rng(5), "search", noise)
    assert flow < search + 0.02, (flow, search)
    assert flow < (0.15 if noise < 0.02 else 0.4)


def test_a_part_of_the_field_is_the_same_as_the_whole_cut_out():
    rng = np.random.default_rng(2)
    truth = planet(rng)
    field = align.Field(SIZE, SIZE, 32, align.place_patches(truth, 32, 0.01, 1, False, 0.1))
    v = rng.standard_normal((field.ny, field.nx)).astype(np.float32)
    for k in (1.0, 1.5):
        whole = field.dense(v, k, int(SIZE * k), int(SIZE * k))
        for box in ((0, 0, int(SIZE * k), int(SIZE * k)), (17, 40, 130, 99), (100, 3, int(SIZE * k), 60)):
            part = field.dense_part(v, k, box)
            assert part.shape == (box[3] - box[1], box[2] - box[0])
            assert np.abs(part - whole[box[1]:box[3], box[0]:box[2]]).max() < 1e-4


def test_boxes_hold_every_cell_that_counts_and_strips_stay_small():
    rng = np.random.default_rng(4)
    for _ in range(30):
        some = (rng.random((12, 15)) < rng.choice([0.01, 0.05, 0.3])).astype(np.uint8)
        mask = cv2.dilate(some, np.ones((2, 2), np.uint8)) > 0
        boxes = stacker._boxes(mask)
        seen = np.zeros(mask.shape, int)
        for x0, y0, x1, y1 in boxes:
            seen[y0:y1, x0:x1] += 1
        assert seen.max() <= 1 and (seen[cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] == 1).all()
        px, py = [16 * i for i in range(16)], [16 * i for i in range(13)]
        strips = stacker._strips(boxes, px, py, 16 * 16 * 20)
        again = np.zeros(mask.shape, int)
        for x0, y0, x1, y1 in strips:
            again[y0:y1, x0:x1] += 1
            assert y1 - y0 == 1 or (px[x1] - px[x0]) * (py[y1] - py[y0]) <= 16 * 16 * 20
        assert np.array_equal(again, seen)
    assert stacker._boxes(np.zeros((5, 5), bool)) == []


# the file's own numbers -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("full", [255.0, 4095.0])
def test_whole_numbers_give_the_same_pictures_as_floats(full):
    rng = np.random.default_rng(1)
    kind = np.uint8 if full <= 255 else np.uint16
    mono = Memory(rng.integers(0, int(full) + 1, (2, 40, 48)).astype(kind), full=full)
    bayer = Memory(rng.integers(0, int(full) + 1, (2, 40, 48)).astype(kind), bayer="RGGB", full=full)
    for rec in (mono, bayer):
        src = Source(rec, None, np.array([[5, 7], [20, 21]]))
        whole, real = src.frame(1), src.raw(1)
        assert whole.dtype == kind and real.dtype == np.float32
        assert np.abs(src.as_float(whole) - real).max() < 0.6 / full  # a repaired pixel is rounded
        assert np.abs(src.luma(whole) - src.luma(real)).max() < 1.5 / full
        assert np.abs(src.planes(whole, 2.0) - src.planes(real, 2.0)).max() < 3.0 / full
        assert np.array_equal(rec.frames[1], np.asarray(rec.raw(1)))  # the repair is done on a copy


def test_some_frames_as_a_recording():
    rec, _, _ = recording(n=20, bend=0.0, blur=False)
    part = Some(rec, [3, 4, 10])
    assert part.n == 3 and (part.width, part.height) == (rec.width, rec.height)
    assert np.array_equal(part.raw(2), rec.raw(10)) and np.allclose(part.times, rec.times[[3, 4, 10]])
    assert list(each_frame(np.arange(5), lambda i: int(i) * 2, workers=2)) == [0, 2, 4, 6, 8]


def test_noise_of_eight_bit_frames_does_not_jump():
    rec, _, _ = recording(n=90, noise=0.006, bend=0.3)  # the noise is little more than one step of the numbers
    a = analyse(rec)
    sharp, soft = a.quality[0::3], a.quality[2::3]
    assert np.median(sharp) > 1.5 * np.median(soft)
    assert sharp.std() < 0.25 * sharp.mean()


def test_a_pattern_of_one_in_a_hundred_is_not_hot_pixels():
    rec, _, _ = recording(n=120, shake=4.0, bend=0.0, blur=False, noise=0.01)
    rng = np.random.default_rng(8)
    gain = 1 + 0.02 * rng.choice([-1.0, 1.0], (SIZE, SIZE)) * (rng.random((SIZE, SIZE)) < 0.02)
    f = np.clip(np.round(rec.frames * gain), 0, 255).astype(np.uint8)
    f[:, 96, 100] = 255
    a = analyse(Memory(f))
    assert (96, 100) in {tuple(p) for p in a.hot.tolist()} and len(a.hot) < 6


# what flies through the picture ---------------------------------------------------------------------------------------------


def surface(n: int = 160, seed: int = 6, size: int = 256) -> np.ndarray:
    """A sunlit surface that fills the picture, with a slow change of light over the recording and a cloud."""
    rng = np.random.default_rng(seed)
    big = np.zeros((size + 40, size + 40), np.float32)
    for sigma, amount in ((2, 0.05), (6, 0.08), (20, 0.1)):
        t = cv2.GaussianBlur(rng.standard_normal(big.shape).astype(np.float32), (0, 0), sigma)
        big += amount * t / float(t.std())
    big = 0.45 + big
    frames = []
    for i in range(n):
        x, y = 20 + rng.normal(0, 1.0, 2)
        f = cv2.getRectSubPix(big, (size, size), (x + size / 2, y + size / 2))
        f = f * (1 + 0.1 * np.sin(i / 30)) * (0.6 if 100 <= i < 110 else 1.0)  # light that changes; a cloud over everything
        f[:, :60] *= 1 - 0.3 * min(1.0, i / n * 1.5)  # a shadow that grows slowly on the left
        frames.append(np.clip(np.round((f + 0.01 * rng.standard_normal(f.shape)) * 255), 0, 255).astype(np.uint8))
    return np.array(frames)


def test_a_crossing_is_found_and_left_out_of_the_stack():
    clean = surface()
    f = clean.copy()
    for k, i in enumerate(range(50, 54)):  # a dark bar flies from left to right in four frames
        cv2.line(f[i], (20 + 60 * k, 150), (70 + 60 * k, 130), 30, 7)
    a, a_clean = analyse(Memory(f)), analyse(Memory(clean))
    assert a.crossed is not None and a.crossed.shape[0] == len(f)
    hit = np.nonzero(a.crossed.reshape(len(f), -1).any(1))[0]
    assert {50, 51, 52, 53} <= set(hit.tolist()) and len(hit) <= 5, hit
    assert a.crossed[50:54].sum() > 100
    assert a_clean.crossed.sum() <= 9  # not the cloud, not the changing light, not the growing shadow: one cell at most
    assert a.info["crossed_frames"] == len(hit)

    settings = StackSettings(percent=100, rounds=1)
    with_it = stack_recording(Memory(f), settings, analysis=a).image
    truth = stack_recording(Memory(clean), settings, analysis=a_clean).image
    stacker.LEAVE_OUT_CROSSED = False
    try:
        kept = stack_recording(Memory(f), settings, analysis=a).image
    finally:
        stacker.LEAVE_OUT_CROSSED = True
    inner = (slice(30, -30), slice(30, -30))
    assert np.abs(kept - truth)[inner].max() > 2 * np.abs(with_it - truth)[inner].max()
    assert np.abs(with_it - truth)[inner].max() < 0.005


def test_crossings_are_saved_with_the_analysis(tmp_path):
    f = surface(n=80)
    cv2.line(f[40], (20, 150), (200, 130), 30, 7)
    a = analyse(Memory(f))
    assert a.crossed[40].any()
    a.save(tmp_path / "a.npz")
    b = Analysis.load(tmp_path / "a.npz")
    assert np.array_equal(a.crossed, b.crossed)


def test_a_moons_shadow_is_no_crossing():
    rng = np.random.default_rng(3)
    light = 0.5 + 0.002 * rng.standard_normal((200, 8, 8)).astype(np.float32)
    for i in range(200):  # a shadow that moves one cell in fifty frames
        light[i, 3, min(7, i // 50)] *= 0.7
    assert not an.crossings(light, np.ones(200, np.float32), np.ones(200, bool)).any()
    light[120, 5, 2:5] *= 0.8
    found = an.crossings(light, np.ones(200, np.float32), np.ones(200, bool))
    assert found[120, 5, 3] and set(np.nonzero(found.reshape(200, -1).any(1))[0].tolist()) == {120}


# quick, and within the memory -----------------------------------------------------------------------------------------------


def test_preview_is_a_usable_picture():
    rec, truth, _ = recording(n=150, noise=0.02)
    st = preview(rec)
    assert st.info["preview"] is True and st.frames_total == 150 and st.image.shape == (SIZE, SIZE)
    assert error_to(st.image, truth, disk_mask()) < 0.02
    col, truth3 = colour_recording(n=60)
    st = preview(col, StackSettings(enlarge=2.0))
    assert st.image.shape == (SIZE, SIZE, 3)


def test_one_round_has_no_bending_of_its_own():
    """All frames bent the same way on average: the stack must not be (a reference made of few frames is)."""
    rec, truth, _ = recording(n=90, noise=0.01, bend=1.0)
    one = stack_recording(rec, StackSettings(percent=100, rounds=1))
    two = stack_recording(rec, StackSettings(percent=100, rounds=2))
    e1, e2 = error_to(one.image, truth, disk_mask()), error_to(two.image, truth, disk_mask())
    assert e1 < 1.25 * e2 + 0.001, (e1, e2)


def test_two_works_beside_each_other_give_opencv_its_threads_back():
    before = cv2.getNumThreads()
    cv2.setNumThreads(3)
    try:
        first, second = (each_frame(range(40), lambda k: k, workers=2) for _ in range(2))
        next(first), next(second)
        first.close()
        assert cv2.getNumThreads() == 1  # (the second goes on)
        second.close()
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(before)


def test_what_does_not_fit_in_the_memory_is_told(monkeypatch):
    rec, _, _ = recording(n=40, bend=0.0, blur=False)
    monkeypatch.setenv("PLANETARY_STACKER_MEMORY_GB", "0.000001")
    assert free_memory() == pytest.approx(1000.0)
    with pytest.raises(ValueError, match="not enough free memory"):
        stack_recording(rec, StackSettings(percent=50))
    monkeypatch.delenv("PLANETARY_STACKER_MEMORY_GB")
    monkeypatch.setattr(stacker, "free_memory", lambda: 1e9)
    assert stacker.fit_in_memory(rec, StackSettings(), 6, rec.n)[0] == 6
    big = Memory(np.zeros((1, 1, 1), np.uint16), full=65535.0)  # a large Moon, enlarged three times
    big.n, big.height, big.width = 1500, 2640, 2640
    large = StackSettings(enlarge=3.0)
    with pytest.raises(ValueError, match="Enlarge it less"):
        stacker.fit_in_memory(big, large, 6, 1500)
    monkeypatch.setattr(stacker, "free_memory", lambda: 10e9)
    tries, workers = stacker.fit_in_memory(big, large, 6, 1500)
    assert 1 <= tries < 6 and stacker.memory_needed(big, large, tries, workers or 4, 1500) <= 0.8 * 10e9
    assert stacker.memory_needed(big, large, 6, 16, 1500) > 10e9


def test_colours_far_apart_are_found_when_they_lie_as_the_air_puts_them():
    rec, _ = colour_recording(n=60, shift_red=8.0)
    shift = stack_recording(rec, StackSettings(percent=100, colour="debayer")).info["colour_shift_px"]
    assert abs(shift["red"][0] - 8) < 0.5 and abs(shift["blue"][0] + 8) < 0.5 and abs(shift["red"][1]) < 0.5
    same_side = Memory(rec.frames.copy(), bayer="RGGB")
    same_side.frames[:, 1::2, 1::2] = np.roll(rec.frames[:, 1::2, 1::2], 8, axis=2)  # blue 16 px over: now where red is
    shift = stack_recording(same_side, StackSettings(percent=100, colour="debayer")).info["colour_shift_px"]
    assert shift["red"] == [0.0, 0.0] and shift["blue"] == [0.0, 0.0]


# found by the review ----------------------------------------------------------------------------------------------------------


def test_a_disk_that_hardly_moves_has_no_crossings():
    """The box around the planet ends on another pixel now and then; the cells at the limb must not jump with it."""
    rng = np.random.default_rng(3)
    h, w, radius = 440, 460, 190.0
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)
    glow = 0.1 * np.exp(-np.clip(r - radius, 0, None) / 10.0) * (r >= radius)
    truth = 0.03 + 0.5 * (r < radius) * np.sqrt(np.clip(1 - (r / radius) ** 2, 0, 1)) ** 0.3 + glow
    truth *= 1 + 0.3 * cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 3)
    truth = cv2.GaussianBlur(truth.astype(np.float32), (0, 0), 3.0)
    frames = []
    for _ in range(240):
        f = see(truth, *rng.normal(0, 0.4, 2)) + 0.008 * rng.standard_normal((h, w)).astype(np.float32)
        frames.append(np.clip(np.round(f * 255), 0, 255).astype(np.uint8))
    a = analyse(Memory(np.array(frames)))
    assert not a.surface and a.good.all()
    assert a.crossed is None, np.nonzero(a.crossed.reshape(a.n, -1).any(1))[0]
    whole, _ = stacker.frame_weights(a, 100.0, same_frames=True)
    assert (whole > 0).all()  # (28 of the 240 frames were left out)
    for k, i in enumerate(range(80, 84)):  # and a real crossing is still seen
        cv2.line(frames[i], (60 + 90 * k, 300), (150 + 90 * k, 270), 12, 9)
    b = analyse(Memory(np.array(frames)))
    assert b.crossed is not None and np.nonzero(b.crossed.reshape(b.n, -1).any(1))[0].tolist() == [80, 81, 82, 83]


def test_the_halves_do_not_count_the_patches_at_the_same_time():
    """Two threads adding to the same array at once lose some of what they add (NumPy lets go of the GIL for long arrays)."""
    import time

    from planetary_stacker.jobs import Job

    class Watched(np.ndarray):
        inside = most = 0

        def __iadd__(self, other):
            Watched.inside += 1
            Watched.most = max(Watched.most, Watched.inside)
            time.sleep(0.003)
            out = super().__iadd__(other)
            Watched.inside -= 1
            return out

    rec, _, _ = recording(n=60)
    a = analyse(rec)
    run = stacker._Run(rec, StackSettings(), a, None, None)
    watch = run.watch_bending

    def watched(local: bool) -> None:
        watch(local)
        run.patch_off = run.patch_off.view(Watched)

    run.watch_bending = watched
    run.references(stacker.frame_weights(a, 100.0)[0], Job())
    assert Watched.most == 1


def test_of_two_objects_of_the_same_size_one_is_followed():
    """Now one is the larger, now the other: the frames jumped between them and the stack showed both laid on each other."""
    rng = np.random.default_rng(2)
    left, right = planet(rng, SIZE, radius=40), planet(np.random.default_rng(9), SIZE, radius=40)
    frames = []
    for i in range(120):
        jx, jy = rng.normal(0, 1, 2)
        wide = np.zeros((SIZE, 2 * SIZE), np.float32)
        wide[:, :SIZE] = see(left, jx, jy) * (1.0 + 0.08 * np.sin(i / 7))
        wide[:, SIZE:] = see(right, jx, jy) * (1.0 - 0.08 * np.sin(i / 7))
        frames.append(np.clip(np.round((wide + 0.01 * rng.standard_normal(wide.shape)) * 255), 0, 255).astype(np.uint8))
    rec = Memory(np.array(frames))
    a = analyse(rec)
    assert a.good.all() and np.ptp(a.x) < 12, (float(a.x.min()), float(a.x.max()))  # (they were 192 px apart)
    which = a.info["two_objects"]
    assert which in ("left", "right") and (a.x.mean() < SIZE) == (which == "left")
    st = stack_recording(rec, StackSettings(percent=100), analysis=a)
    assert st.info["notes"] == [f"Two objects of about the same size: the {which} one was followed"]
    mine, other = (left, right) if which == "left" else (right, left)
    x0 = int(round(a.x0 - (SIZE - 1) / 2))
    got = st.image[:, max(x0, 0):max(x0, 0) + SIZE]
    fine = lambda p: (cv2.GaussianBlur(p, (0, 0), 1) - cv2.GaussianBlur(p, (0, 0), 2.5))[50:-50, 50:-50].ravel()  # noqa: E731
    like, unlike = np.corrcoef(fine(got), fine(mine))[0, 1], np.corrcoef(fine(got), fine(other))[0, 1]
    assert like > 0.93 and like - unlike > 0.1, (like, unlike)  # (the belts are the same on both, the fine detail is not)
    # one object alone: nothing of this
    one = analyse(recording(n=40)[0])
    assert "two_objects" not in one.info and "notes" not in one.info


def test_surface_frames_that_show_another_place_are_left_out():
    """The mount was bumped: ten frames show a place that has nothing in common with the others. They were stacked in."""
    from test_core import digital, texture
    rng = np.random.default_rng(5)
    big = 0.3 + 0.08 * texture(rng, 700, 2) + 0.06 * texture(rng, 700, 8)
    moves = np.round(rng.uniform(-6, 6, (120, 2)))

    def cut(mx: float, my: float, blur: float = 0.0) -> np.ndarray:
        f = big[250 + int(my):450 + int(my), 250 + int(mx):450 + int(mx)]
        return cv2.GaussianBlur(f, (0, 0), blur) if blur else f

    def made(change) -> Memory:
        return Memory(np.array([digital(cut(*(change(i) if 50 <= i < 60 else moves[i])), rng, 0.01) for i in range(120)]))

    settings = StackSettings(percent=100, surface=True)
    away = stack_recording(made(lambda i: (moves[i, 0] + 220, moves[i, 1] - 150)), settings)
    lost = away.info["left_out"]
    assert lost.get("another place", 0) + lost.get("out of the picture", 0) == 10 and lost.get("another place", 0) >= 8
    assert away.frames_used == 110 and "another place" in away.info["notes"][0]
    # frames that are only out of focus, or moved a long way, are not that
    for change in (lambda i: (moves[i, 0], moves[i, 1], 6.0), lambda i: (moves[i, 0] + 70, moves[i, 1])):
        st = stack_recording(made(change), settings)
        assert st.frames_used == 120 and st.info["left_out"] == {} and st.info["notes"] == []


def test_one_usable_frame_is_said_plainly():
    rec, _, _ = recording(n=1)
    with pytest.raises(ValueError, match="Only one frame can be used, and a stack needs at least two"):
        stack_recording(rec)
    same = Memory(np.repeat(rec.frames, 30, 0))
    with pytest.raises(ValueError, match=r"Only one frame can be used.*\(29 double left out\)"):
        stack_recording(same)


@pytest.mark.parametrize("kind", ["mono", "colour"])
def test_the_stack_is_the_same_on_any_number_of_threads(kind, monkeypatch):
    rec = recording(n=60, noise=0.02)[0] if kind == "mono" else colour_recording(n=60)[0]
    a = analyse(rec)
    pictures = []
    for count in (1, 2, 4, 8, 16):
        monkeypatch.setenv("PLANETARY_STACKER_THREADS", str(count))
        monkeypatch.setattr(stacker, "TILE_PIXELS", 192 * (5 if count < 8 else 64))  # few rows at once, and many
        st = stack_recording(rec, StackSettings(colour="raw" if kind == "colour" else "auto"), analysis=a)
        assert st.info["threads"] == count
        pictures.append((st.image, st.half_a, st.half_b, st.frames_used, st.settings.percent))
    for image, half_a, half_b, used, percent in pictures[1:]:
        assert used == pictures[0][3] and percent == pictures[0][4]
        for got, first in ((image, pictures[0][0]), (half_a, pictures[0][1]), (half_b, pictures[0][2])):
            assert np.abs(got - first).max() < 2e-6  # the frames are added in another order: rounding only


def test_borrowed_memory_gives_the_same_field_and_frames():
    rng = np.random.default_rng(2)
    field = align.Field(SIZE, SIZE, 32, align.place_patches(planet(rng), 32, 0.01, 1, False, 0.1))
    v = rng.standard_normal((field.ny, field.nx)).astype(np.float32)
    kept = {}

    def room(high: int, wide: int) -> np.ndarray:
        kept["a"] = np.full((high + 3, wide + 5), np.nan, np.float32)
        return kept["a"][:high, :wide]

    for box in ((0, 0, SIZE, SIZE), (17, 40, 130, 99), (100, 3, SIZE, 60)):
        assert np.array_equal(field.dense_part(v, 1.0, box, room=room), field.dense_part(v, 1.0, box))
    rec = Memory(rng.integers(0, 256, (1, 40, 48)).astype(np.uint8), bayer="RGGB")
    src = Source(rec, None, np.zeros((0, 2), np.int32))
    f = src.frame(0)
    out = np.empty((40, 48), np.float32)
    assert src.luma(f, out) is out and np.array_equal(out, src.luma(f))
    assert src.as_float(f, 2.0, out) is out and np.array_equal(out, src.as_float(f, 2.0))


def test_the_mark_for_the_window_lies_around_what_flew_through():
    from planetary_stacker.gui import backend
    f = surface()
    ends = {i: ((20 + 60 * k, 150), (70 + 60 * k, 130)) for k, i in enumerate(range(50, 54))}
    for i, (start, end) in ends.items():
        cv2.line(f[i], start, end, 30, 7)
    a = analyse(Memory(f))
    at = backend.crossed_at(a)
    assert set(ends) <= set(at) and len(at) == a.info["crossed_frames"]
    for i, (start, end) in ends.items():
        x0, y0, x1, y1 = at[i]
        # (as fine as the cells are, and no larger than one more cell at each side)
        assert x0 - a.cell / 2 <= start[0] and end[0] <= x1 + a.cell / 2 and y0 - a.cell / 2 <= end[1] and start[1] <= y1 + a.cell / 2
        assert x1 - x0 <= 50 + 5 * a.cell and y1 - y0 <= 20 + 5 * a.cell and 0 <= x0 < x1 <= a.width and 0 <= y0 < y1 <= a.height
    a.crossed = None
    assert backend.crossed_at(a) == {}

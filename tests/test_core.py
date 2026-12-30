"""The core on small made-up recordings where the truth is known."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from planetary_stacker.core import align, stacker  # noqa: E402
from planetary_stacker.core.agree import band_powers, best_of, likeness, ring_correlation  # noqa: E402
from planetary_stacker.core.analyse import Analysis, analyse  # noqa: E402
from planetary_stacker.core.frames import Source  # noqa: E402
from planetary_stacker.core.stacker import halves, stack_percentages, stack_recording  # noqa: E402
from planetary_stacker.io.recording import Recording  # noqa: E402
from planetary_stacker.jobs import Job, Stopped  # noqa: E402
from planetary_stacker.model import Meta, StackSettings  # noqa: E402

SIZE = 192


class Memory(Recording):
    """A recording held in memory."""

    def __init__(self, frames: np.ndarray, bayer: str | None = None, full: float = 255.0,
                 times: np.ndarray | None = None) -> None:
        self.frames, self.bayer, self.full, self.times = frames, bayer, full, times
        self.path, self.meta, self.log = Path("made-up.ser"), Meta(), {}
        self.n, self.height, self.width = frames.shape[:3]
        self.colour = frames.ndim == 4

    def raw(self, i: int) -> np.ndarray:
        return self.frames[i]


def texture(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    t = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), sigma)
    return t / float(t.std())


def planet(rng: np.random.Generator, size: int = SIZE, radius: float = 60.0, detail: float = 0.12) -> np.ndarray:
    """A disk with a darker limb, belts and fine detail; 0.02 of sky. Values up to about 0.6."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c = (size - 1) / 2
    r2 = ((xx - c) ** 2 + (yy - c) ** 2) / radius ** 2
    disk = np.where(r2 < 1, np.sqrt(np.clip(1 - r2, 0, 1)) ** 0.4, 0).astype(np.float32)
    belts = 1 + 0.15 * np.sin((yy - c) / radius * 9)
    fine = 1 + detail * (0.6 * texture(rng, size, 1.6) + 0.4 * texture(rng, size, 4))
    return cv2.GaussianBlur(0.02 + 0.5 * disk * belts * fine, (0, 0), 0.8)


def bend_field(rng: np.random.Generator, size: int, amount: float, scale: int = 40) -> tuple[np.ndarray, np.ndarray]:
    n = size // scale + 3
    out = []
    for _ in range(2):
        g = cv2.resize(rng.standard_normal((n, n)).astype(np.float32), (n * scale, n * scale), interpolation=cv2.INTER_CUBIC)
        out.append(amount * g[scale:scale + size, scale:scale + size] / max(float(g.std()), 1e-6))
    return out[0], out[1]


def see(truth: np.ndarray, sx: float, sy: float, bx: np.ndarray | float = 0.0, by: np.ndarray | float = 0.0) -> np.ndarray:
    """The truth as a frame would show it: a point (x, y) of the truth is at (x + sx + bx(x, y), y + sy + by(x, y))."""
    h, w = truth.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    qx, qy = (xx - np.float32(sx)), (yy - np.float32(sy))  # first guess of the truth's point; one more step for the bending
    if not np.isscalar(bx):
        ex = cv2.remap(bx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ey = cv2.remap(by, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ex = cv2.remap(bx, qx - ex, qy - ey, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ey = cv2.remap(by, qx - ex, qy - ey, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        qx, qy = qx - ex, qy - ey
    return cv2.remap(truth, qx, qy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def mosaic(rgb: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    out = np.zeros(rgb.shape[:2], rgb.dtype)
    for k, ch in enumerate(pattern):
        dy, dx = divmod(k, 2)
        out[dy::2, dx::2] = rgb[dy::2, dx::2, "RGB".index(ch)]
    return out


def digital(frame: np.ndarray, rng: np.random.Generator, noise: float, full: float = 255.0) -> np.ndarray:
    f = frame + noise * rng.standard_normal(frame.shape).astype(np.float32)
    return np.clip(np.round(f * full), 0, full).astype(np.uint8 if full <= 255 else np.uint16)


def recording(seed: int = 1, n: int = 80, noise: float = 0.02, shake: float = 2.0, bend: float = 0.8, blur: bool = True,
              full: float = 255.0) -> tuple[Memory, np.ndarray, np.ndarray]:
    """A mono planet recording: the frames, the truth, and each frame's whole move (n, 2)."""
    rng = np.random.default_rng(seed)
    truth = planet(rng)
    moves = shake * rng.standard_normal((n, 2))
    frames = []
    for i in range(n):
        bx, by = bend_field(rng, SIZE, bend) if bend else (0.0, 0.0)
        f = see(truth, moves[i, 0], moves[i, 1], bx, by)
        if blur and i % 3:  # two of three frames are less sharp
            f = cv2.GaussianBlur(f, (0, 0), 1.0 + 0.5 * (i % 3))
        frames.append(digital(f, rng, noise, full))
    return Memory(np.array(frames), full=full, times=1.7e9 + np.arange(n) * 0.02), truth, moves


def disk_mask(radius: float = 50.0) -> np.ndarray:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    c = (SIZE - 1) / 2
    return (xx - c) ** 2 + (yy - c) ** 2 < radius ** 2


def placed(stack_image: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """How far the stack's content is from the truth's (the stack's own centre is free)."""
    a, b = (align.band(np.ascontiguousarray(p, np.float32), 1.5, 31) for p in (truth, stack_image))
    dx, dy, c = align.shift_between(a, b, (30, 30, SIZE - 30, SIZE - 30), reach=8)
    assert c > 0.5
    return dx, dy


def error_to(stack_image: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    dx, dy = placed(stack_image, truth)
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    back = cv2.warpAffine(stack_image, m, (SIZE, SIZE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    return float(np.sqrt(np.mean((back - truth)[mask] ** 2)))


# alignment --------------------------------------------------------------------------------------------------------------


def test_local_shifts_are_found_below_a_pixel():
    rng = np.random.default_rng(3)
    truth = planet(rng)
    patches = align.place_patches(truth, 32, 0.01, 1, False, 0.1)
    assert 20 < len(patches) < 200
    ref = align.Reference(truth, patches, 32, (30, 30, 162, 162))
    field = align.Field(SIZE, SIZE, 32, patches)
    errors = []
    for k in range(6):
        bx, by = bend_field(rng, SIZE, 0.8, 80)
        sx, sy = rng.uniform(-3, 3, 2)
        frame = see(truth, sx, sy, bx, by) + 0.01 * rng.standard_normal(truth.shape).astype(np.float32)
        ox, oy, c = ref.whole(frame, round(sx) + 1.0, round(sy) - 1.0)
        assert c > 0.5
        dx, dy, conf = ref.local(frame, ox, oy, 6)
        vx, vy, _ = field.nodes(dx, dy, conf)
        fx, fy = field.dense(vx, 1, SIZE, SIZE) + ox, field.dense(vy, 1, SIZE, SIZE) + oy
        inside = disk_mask(48)
        errors.append(np.sqrt(np.mean(((fx - sx - bx) ** 2 + (fy - sy - by) ** 2)[inside])))
    assert np.mean(errors) < 0.15, errors


def test_no_patches_on_empty_sky_or_on_a_disk_without_detail():
    flat = np.where(disk_mask(60), 0.4, 0.02).astype(np.float32)
    flat = cv2.GaussianBlur(flat, (0, 0), 1.5)
    patches = align.place_patches(flat, 32, 0.01, 10, False, 0.1)
    c = (SIZE - 1) / 2
    r = np.hypot(patches[:, 0] - c, patches[:, 1] - c)
    assert len(patches) > 0 and r.min() > 20  # at the limb only (the band-passed picture shows the limb a little way in)
    assert r.max() < 60 + 32
    assert len(align.place_patches(np.full((SIZE, SIZE), 0.02, np.float32), 32, 0.01, 10, False, 0.1)) == 0


def test_doubtful_patches_follow_their_neighbours():
    patches = np.array([[(i + 0.5) * 16 - 0.5, (j + 0.5) * 16 - 0.5, 32] for j in range(1, 6) for i in range(1, 6)], np.float32)
    field = align.Field(112, 112, 32, patches)
    dx, dy, conf = np.full(25, 1.0, np.float32), np.full(25, -0.5, np.float32), np.ones(25, np.float32)
    dx[12], conf[12] = 9.0, 0.9  # one patch found something else
    dx[7], conf[7] = 0.0, 0.0  # one found nothing
    vx, vy, known = field.nodes(dx, dy, conf)
    assert abs(vx[3, 3] - 1.0) < 0.05 and abs(vx[2, 3] - 1.0) < 0.05
    assert np.allclose(vy[1:6, 1:6], -0.5, atol=0.01)
    full = field.dense(vx, 1, 112, 112)
    assert np.abs(np.diff(full, axis=1)).max() < 0.1  # no step anywhere


# analysis ----------------------------------------------------------------------------------------------------------------


def test_analysis_finds_position_and_sharp_frames():
    rec, truth, moves = recording(n=60, bend=0.0)
    a = analyse(rec)
    assert not a.surface and a.good.all()
    assert np.std(a.x - moves[:, 0]) < 0.15 and np.std(a.y - moves[:, 1]) < 0.15
    sharp = np.arange(60) % 3 == 0
    assert a.quality[sharp].min() > a.quality[~sharp].max()
    assert a.outline is not None and abs(a.outline.radius - 60) < 5 and abs(a.outline.cx - a.x0) < 2
    assert 0 < a.suggested_percent <= 100
    assert len(a.patches) > 5 and a.reference.shape == (SIZE, SIZE)
    assert 0.5 < a.noise_level / 0.02 < 1.6


@pytest.mark.parametrize("radius", [6, 16])
def test_a_small_planet_in_a_large_frame_is_found(radius):
    """It covers less of the frame (0.05 and 0.35 %) than the share of px that tells how bright the object is."""
    rng = np.random.default_rng(3)
    truth, moves = planet(rng, 480, radius), 4 * rng.standard_normal((20, 2))
    frames = np.array([digital(see(truth, *m), rng, 0.02) for m in moves])
    frames[:, rng.integers(0, 480, 20), rng.integers(0, 480, 20)] = 255  # sensor pixels that are always bright are no planet
    a = analyse(Memory(frames))
    assert not a.surface and a.good.all() and abs(a.outline.radius - radius) < 2.5
    assert np.std(a.x - moves[:, 0]) < 0.25 and np.std(a.y - moves[:, 1]) < 0.25
    assert np.hypot(a.patches[:, 0] - a.outline.cx, a.patches[:, 1] - a.outline.cy).max() < 2 * radius + 24  # none on the sky


def test_the_noise_of_a_tiny_disk_is_a_number():
    rng = np.random.default_rng(3)
    a = analyse(Memory(np.array([digital(planet(rng, 64, 3.5), rng, 0.02) for _ in range(12)])))
    assert a.good.any() and 0.5 < a.noise_level / 0.02 < 1.6 and np.isfinite(a.noise[a.good]).all()


def test_analysis_can_be_saved_and_read(tmp_path):
    rec, _, _ = recording(n=30)
    a = analyse(rec)
    json.dumps(a.to_json())
    b = Analysis.load(a.save(tmp_path / "a.npz"))
    assert b.why == a.why and b.outline == a.outline and np.array_equal(b.local, a.local) and np.array_equal(b.quality,
                                                                                                             a.quality)


def test_bad_frames_are_left_out():
    rec, truth, _ = recording(n=60, blur=False)
    f = rec.frames.copy()
    f[10] = digital(see(truth, 70, 0), np.random.default_rng(0), 0.02)  # half out of the picture
    f[20, 96:] = np.roll(f[20, 96:], 14, axis=1)  # the lower half from another moment
    f[30] = digital(np.full_like(truth, 0.02), np.random.default_rng(0), 0.02)
    f[41] = f[40]
    f[50] = digital(0.3 * truth, np.random.default_rng(0), 0.02)
    a = analyse(Memory(f))
    assert a.why[10] == "planet cut off" and a.why[20] == "torn" and a.why[30] == "empty" and a.why[41] == "double" and a.why[50] == "clouds"
    assert a.good.sum() == 55 and a.info["left_out"]["torn"] == 1
    assert (halves(a)[~a.good] == -1).all()


def at_the_edge(whole: int, n: int = 80) -> tuple[Memory, np.ndarray]:
    """A planet of which a third is over the left edge, but for the first frames. And how it looks there."""
    rng = np.random.default_rng(3)
    truth = planet(rng)
    moves = np.where(np.arange(n) < whole, 0.0, -56.0) + rng.standard_normal(n)
    frames = np.array([digital(see(truth, x, 0.0), rng, 0.02) for x in moves])
    return Memory(frames, times=1.7e9 + np.arange(n) * 0.02), see(truth, -56.0, 0.0)


@pytest.mark.parametrize("whole", [0, 5])
def test_a_planet_that_is_always_cut_off_is_stacked_all_the_same(whole):
    from planetary_stacker.night.items import CUT
    from planetary_stacker.night.judge import look_at_stack
    rec, truth = at_the_edge(whole)
    a = analyse(rec)
    assert a.surface and a.good.sum() >= 80 - whole
    assert a.info["cut_off"].startswith("The planet is cut off at the left edge of the picture in " + (
        "75 of 80 frames, and the 5 whole ones are too few:" if whole else "every frame:"))
    st = stack_recording(rec, StackSettings(percent=50), analysis=a)
    mask = np.zeros((SIZE, SIZE), bool)
    mask[60:132, 12:80] = True
    assert error_to(st.image, truth, mask) < 0.03 and st.surface and st.outline is None
    assert [p.kind for p in look_at_stack(st)] == [CUT]
    a = analyse(rec, StackSettings(surface=False))  # (as a planet, because the user says so)
    assert not a.surface and a.good.sum() == whole and "cut_off" not in a.info


def test_whole_frames_are_better_than_cut_off_ones():
    a = analyse(at_the_edge(35, 200)[0])
    assert not a.surface and a.good.sum() == 35 and "cut_off" not in a.info and a.info["left_out"] == {"planet cut off": 165}


@pytest.mark.parametrize("at, kept", [(66, "before"), (31, "after"), (None, "")])
def test_frames_after_a_meridian_flip_are_not_added_to_those_before_it(at, kept):
    rec, truth, _ = recording(n=110)
    assert "turned_over" not in analyse(rec).info
    if at is None:
        return
    rec.frames[at:] = rec.frames[at:, ::-1, ::-1].copy()
    rec.meta.put("north_deg", 10.0, "imager")
    rec.meta.put("north_end_deg", 10.0, "imager")
    a = analyse(rec)
    over = a.info["turned_over"]
    assert over["kept"] == kept and abs(over["frame"] - at) <= 5 and "meridian flip" in a.info["notes"][0]
    mine = np.arange(110) < at if kept == "before" else np.arange(110) >= at
    assert not (a.good & ~mine).any() and (a.good & mine).sum() >= mine.sum() - 5
    assert a.info["left_out"] == {"upside down": int((~a.good).sum())}
    st = stack_recording(rec, StackSettings(percent=50), analysis=a)
    way_up = truth if kept == "before" else truth[::-1, ::-1]
    assert error_to(st.image, way_up, disk_mask()) < 0.03
    # north: nobody wrote down that the telescope turned over, so it may be that of either part ...
    assert st.meta.get_value("north_deg") == 10.0 and st.meta.known("north_deg") is None
    assert rec.meta.known("north_deg") == 10.0  # (the recording's own stays)
    rec.meta.put("turned_over_s", 0.02 * at, "imager")  # ... or it was: then it is that of the first part
    st = stack_recording(rec, StackSettings(percent=50), analysis=a)
    assert st.meta.known("north_deg") == (10.0 if kept == "before" else 190.0) == st.meta.known("north_end_deg")
    assert "turned_over_s" not in st.meta


@pytest.mark.parametrize("case", ["darker", "white first", "clouds"])
def test_an_exposure_changed_while_recording_is_no_cloud(case):
    """The planet is as good with another exposure: the part with more frames is used, unless it is white."""
    rec, truth, _ = recording(n=120, blur=False)
    rng, f = np.random.default_rng(4), rec.frames.copy()
    light = {"darker": lambda k: 1.0 if k < 40 else 0.4, "white first": lambda k: 3.0 if k < 70 else 0.9,
             "clouds": lambda k: 1.0 if k < 40 else 0.35 + 0.1 * np.sin(k / 6)}[case]
    for k in range(120):
        f[k] = digital(np.clip(light(k) * truth, 0, 1), rng, 0.01)
    a = analyse(Memory(f))
    if case == "clouds":
        assert a.good.sum() == 40 and set(a.info["left_out"]) == {"clouds"}
        return
    first = 40 if case == "darker" else 70
    assert (np.array(a.why[:first]) == "another exposure").all() and a.good[first:].all()
    assert f"the {first} frames that are much brighter than the others were left out" in a.info["notes"][0]


def test_a_flip_that_only_the_capture_program_knows_of():
    """A planet without detail looks the same upside down."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    disk = cv2.GaussianBlur((np.hypot(xx - 95.5, yy - 95.5) < 40).astype(np.float32), (0, 0), 1.5)
    rec = Memory(np.array([digital(0.02 + 0.5 * disk, rng, 0.02) for _ in range(60)]), times=1.7e9 + np.arange(60) * 0.02)
    assert "turned_over" not in analyse(rec).info
    rec.meta.put("turned_over_s", 0.79, "imager")
    a = analyse(rec)
    over = a.info["turned_over"]
    assert (over["frame"], over["kept"], round(over["time"] - 1.7e9, 3)) == (40, "before", 0.8)
    assert a.good[:40].all() and not a.good[40:].any()


def test_halves_take_turns_in_stretches_of_time():
    rec, _, _ = recording(n=64)
    a = analyse(rec)
    hv = halves(a)  # times not known: a few frames in a row each
    assert abs(int((hv == 0).sum()) - int((hv == 1).sum())) <= 6
    assert 8 <= int((np.diff(hv) != 0).sum()) <= 20
    times = 1.7e9 + np.arange(64) * 0.1
    hv = halves(a, times)  # 0.5 s each: five frames
    assert (hv[:5] == hv[0]).all() and (hv[5:10] == 1 - hv[0]).all()
    assert abs(int((hv == 0).sum()) - int((hv == 1).sum())) <= 5
    a.good[10:20] = False
    hv = halves(a, times)
    assert (hv[10:20] == -1).all() and abs(int((hv == 0).sum()) - int((hv == 1).sum())) <= 5


def test_surface_is_seen_and_its_jumps_followed():
    rng = np.random.default_rng(5)
    big = 0.3 + 0.08 * texture(rng, 360, 2) + 0.06 * texture(rng, 360, 8)
    moves = np.round(rng.uniform(-12, 12, (40, 2)))
    moves[20:] += (25, -18)  # the mount jumped
    frames = [digital(big[80 + int(my):80 + int(my) + 200, 80 + int(mx):80 + int(mx) + 200], rng, 0.01) for mx, my in moves]
    a = analyse(Memory(np.array(frames)))
    assert a.surface and a.good.all() and a.outline is None
    # the picture moves against the content: a point of the reference is found at -move in the frame
    assert np.abs((a.x - a.x[0]) + (moves[:, 0] - moves[0, 0])).max() < 1.0
    assert np.abs((a.y - a.y[0]) + (moves[:, 1] - moves[0, 1])).max() < 1.0
    st = stack_recording(Memory(np.array(frames)), StackSettings(percent=100))
    assert st.surface and st.weight.max() > 35
    covered = st.weight > 30
    x0, y0 = 80 + int(moves[0, 0] + round(a.x[0] - a.x0)), 80 + int(moves[0, 1] + round(a.y[0] - a.y0))
    # the crop is right to a pixel only
    assert float(np.corrcoef(st.image[covered], big[y0:y0 + 200, x0:x0 + 200][covered])[0, 1]) > 0.94


@pytest.mark.parametrize("first", [30, 70])
def test_a_long_jump_on_the_moon_keeps_the_place_of_most_frames(first):
    """Three fifths of the picture away, and three times darker there: that is no cloud."""
    rng = np.random.default_rng(6)
    big = (0.3 + 0.08 * texture(rng, 360, 2) + 0.06 * texture(rng, 360, 8)) * np.where(np.arange(360) < 200, 1.0, 0.25)
    moves = np.round(rng.uniform(-4, 4, (100, 2)))
    moves[first:, 0] += 120
    frames = [digital(big[80 + int(my):280 + int(my), 10 + int(mx):210 + int(mx)].astype(np.float32), rng, 0.005)
              for mx, my in moves]
    st = stack_recording(Memory(np.array(frames)), StackSettings(percent=100, surface=True))
    away = min(first, 100 - first)
    assert st.info["left_out"] == {"another place": away} and st.frames_used == 100 - away
    assert f"{away} frames show another place than the others and were left out" in st.info["notes"]


def test_a_moon_that_leaves_the_picture_is_compared_with_a_frame_that_shows_it():
    rng = np.random.default_rng(7)
    big = 0.3 + 0.08 * texture(rng, 260, 2) + 0.06 * texture(rng, 260, 8)
    moves = np.round(rng.uniform(-10, 10, (100, 2)))
    frames = np.array([digital(big[30 + int(my):230 + int(my), 30 + int(mx):230 + int(mx)], rng, 0.01) for mx, my in moves])
    frames[30:] = digital(np.zeros((70, 200, 200), np.float32), rng, 0.004)
    a = analyse(Memory(frames), StackSettings(surface=True))
    assert a.good[:30].all() and not a.good[30:].any() and a.info["anchor_frame"] < 30
    assert np.abs((a.x - a.x[0]) + (moves[:, 0] - moves[0, 0]))[:30].max() < 1.0
    assert a.info["notes"][0].startswith("Only 30 of 100 frames could be used. Left out: ")


def test_hot_pixels_are_found_and_do_not_reach_the_stack():
    rec, truth, _ = recording(n=120, shake=4.0, bend=0.0, blur=False, noise=0.01)
    f = rec.frames.copy()
    f[:, 96, 100] = 255
    f[:, 30, 30] = 200
    before = f.copy()
    a = analyse(Memory(f))
    assert {(96, 100), (30, 30)} <= {tuple(p) for p in a.hot.tolist()} and len(a.hot) < 6
    src = Source(Memory(f), None, a.hot)
    assert src.raw(0)[96, 100] < 0.9 and src.raw(0)[30, 30] < 0.2
    st = stack_recording(Memory(f), StackSettings(percent=100), analysis=a)
    clean = stack_recording(rec, StackSettings(percent=100))
    assert np.abs(st.image - clean.image).max() < 0.02
    assert np.array_equal(f, before)  # the recording is not written to


# stacking ----------------------------------------------------------------------------------------------------------------


def test_stack_is_close_to_the_truth_and_beats_moving_whole_frames():
    rec, truth, _ = recording(n=90, noise=0.02, bend=1.0, blur=False)
    a = analyse(rec)
    st = stack_recording(rec, StackSettings(percent=100), analysis=a)
    assert st.image.shape == (SIZE, SIZE) and st.frames_used == 90 and st.frames_total == 90 and not st.surface
    assert st.info["patches"] > 5
    whole = stack_recording(rec, StackSettings(percent=100),
                            analysis=Analysis(**{**a.__dict__, "patches": np.zeros((0, 3), np.float32)}))
    mask = disk_mask(54)
    e_patches, e_whole = error_to(st.image, truth, mask), error_to(whole.image, truth, mask)
    assert e_patches < 0.8 * e_whole, (e_patches, e_whole)
    assert e_patches < 0.012
    assert 60 < st.weight.max() <= 90.01 and st.half_a.shape == st.image.shape  # sharper frames weigh more, none more than 1
    assert st.time is not None and st.first <= st.time <= st.last
    assert st.outline is not None and abs(st.outline.radius - 60) < 5


def test_best_frames_make_a_sharper_stack_and_percentages_come_in_one_pass():
    rec, truth, _ = recording(n=120, noise=0.01, bend=0.5)
    few, all_ = stack_percentages(rec, StackSettings(), [33.0, 100.0])
    assert few.settings.percent == 33 and all_.settings.percent == 100 and few.frames_used < all_.frames_used
    mask = disk_mask(54)
    assert error_to(few.image, truth, mask) < error_to(all_.image, truth, mask)
    auto = stack_recording(rec)
    assert auto.settings.percent is not None and "percent_tried" in auto.info


def test_a_share_that_is_too_small_is_made_larger():
    rec, _, _ = recording(n=36, bend=0.0, blur=False)
    for i in set(range(36)) - {12, 13, 14}:  # one short steady moment: all of it is in one half
        rec.frames[i] = cv2.GaussianBlur(rec.frames[i], (0, 0), 2.0)
    a = analyse(Memory(rec.frames))
    assert a.good.all() and len(set(halves(a)[np.argsort(-a.quality)[:3]])) == 1
    st = stack_recording(Memory(rec.frames), StackSettings(percent=4, rounds=1), analysis=a)
    assert min(st.info["frames_in_a"], st.info["frames_in_b"]) >= 3 and 4 < st.settings.percent < 60
    assert st.info["notes"] == ["4 % of the frames is too few for a stack, so more were used"]
    st = stack_recording(Memory(rec.frames), StackSettings(percent=50, rounds=1), analysis=a)
    assert st.settings.percent == 50 and not st.info["notes"]


def test_halves_are_independent_on_pure_noise():
    rng = np.random.default_rng(7)
    frames = digital(np.full((200, 96, 96), 0.3, np.float32), rng, 0.05)
    st = stack_recording(Memory(frames), StackSettings(percent=100, surface=True))
    a, b = st.half_a - st.half_a.mean(), st.half_b - st.half_b.mean()
    inner = (slice(16, -16), slice(16, -16))
    r = float(np.corrcoef(a[inner].ravel(), b[inner].ravel())[0, 1])
    assert abs(r) < 0.06, r
    assert st.info["agreement"] < 0.05
    assert st.info["patches"] == 0
    with pytest.raises(ValueError, match="not enough usable frames"):  # no planet to be found in noise
        stack_recording(Memory(frames), StackSettings(percent=100, surface=False))


def test_empty_sky_stays_empty():
    rec, truth, _ = recording(n=100, noise=0.02, blur=False)
    st = stack_recording(rec, StackSettings(percent=100))
    sky = ~disk_mask(75) & (st.weight > 90)
    assert sky.sum() > 3000
    assert abs(float(st.image[sky].mean()) - 0.02) < 0.002
    assert float(st.image[sky].std()) < 0.02 / np.sqrt(100) * 2.0  # only the noise of 100 frames, nothing made up
    assert abs(st.black - 0.02) < 0.002


def test_weights_are_right_at_the_borders():
    """A picture that moves a lot: where only some frames reach, the brightness must still be right."""
    rng = np.random.default_rng(8)
    big = 0.3 + 0.08 * texture(rng, 400, 3)
    moves = np.round(rng.uniform(-25, 25, (60, 2)))
    frames = [np.round(255 * big[100 + int(my):300 + int(my), 100 + int(mx):300 + int(mx)]).astype(np.uint8) for mx,
              my in moves]
    rec = Memory(np.array(frames))
    st = stack_recording(rec, StackSettings(percent=100, surface=True))
    a = analyse(rec, StackSettings(surface=True))
    some = st.weight > 0.5
    few = some & (st.weight < 0.5 * st.weight.max())
    assert st.weight.max() > 55 and few.sum() > 500  # the edges have fewer frames
    x0 = 100 + int(round(a.x[0] - a.x0 + moves[0, 0]))
    y0 = 100 + int(round(a.y[0] - a.y0 + moves[0, 1]))
    want = big[y0:y0 + 200, x0:x0 + 200]
    dx, dy, c = align.shift_between(align.band(want, 1.5, 31), align.band(st.image, 1.5, 31), (40, 40, 160, 160))
    assert c > 0.9 and abs(dx) < 1 and abs(dy) < 1  # the stack's place is free within a pixel
    back = cv2.warpAffine(st.image, np.array([[1, 0, dx], [0, 1, dy]], np.float32), (200, 200),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    some[:3], some[-3:], some[:, :3], some[:, -3:] = False, False, False, False
    few &= some
    assert np.abs(back - want)[some].max() < 0.012
    assert abs(float((back - want)[few].mean())) < 0.001
    assert (st.image[st.weight == 0] == 0).all()


def test_stopping_works():
    rec, _, _ = recording(n=60)
    job = Job()
    seen = []

    def progress(done: float, text: str) -> None:
        seen.append((done, text))
        if text == "Stacking" and done > 0.5:
            job.stop()

    job._on = progress
    with pytest.raises(Stopped):
        stack_recording(rec, StackSettings(percent=100), job)
    assert any(t == "Measuring the frames" for _, t in seen) and seen[-1][0] < 1
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)  # progress never runs backwards
    job = Job()
    job.stop()
    with pytest.raises(Stopped):
        analyse(rec, job=job)


class Turning:
    """A made-up rotation: the inner part of the disk slides sideways with time."""

    def __init__(self, t0: float, speed: float) -> None:
        self.t0, self.speed = t0, speed

    def displacement(self, t: float, xs: np.ndarray, ys: np.ndarray):
        c = (SIZE - 1) / 2
        r2 = ((xs - c) ** 2 + (ys - c) ** 2) / 60.0 ** 2
        dx = self.speed * (t - self.t0) * np.clip(1 - r2, 0, 1)
        return dx.astype(np.float32), np.zeros_like(dx, dtype=np.float32), np.ones_like(dx, dtype=np.float32)


def test_geometry_moves_the_frames_as_told():
    rng = np.random.default_rng(9)
    truth = planet(rng, detail=0.0)
    cv2.circle(truth, (96, 110), 4, 0.15, -1)  # one dark spot that slides
    truth = cv2.GaussianBlur(truth, (0, 0), 1.2)
    n = 40
    times = 1.7e9 + np.arange(n) * 1.0
    turning = Turning(times[0], 0.25)  # up to 10 px during the recording
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    frames = []
    for t in times:
        dx, _, _ = turning.displacement(t, xx, yy)
        frames.append(digital(see(truth, 0, 0, dx, np.zeros_like(dx)), rng, 0.004))
    rec = Memory(np.array(frames), times=times)
    told = stack_recording(rec, StackSettings(percent=100, derotate="frames"), geometry=turning)
    untold = stack_recording(rec, StackSettings(percent=100), geometry=turning)  # derotate is off: geometry is not used
    assert told.info["derotated"] and not untold.info["derotated"]
    mask = disk_mask(50)
    e_told, e_untold = error_to(told.image, truth, mask), error_to(untold.image, truth, mask)
    assert e_told < 0.006 and e_told < 0.3 * e_untold, (e_told, e_untold)


@pytest.mark.parametrize("k", [1.5, 2.0, 3.0])
def test_enlargement_keeps_positions(k):
    rec, truth, _ = recording(n=40, noise=0.01, blur=False)
    a = analyse(rec)
    one = stack_recording(rec, StackSettings(percent=100), analysis=a)
    big = stack_recording(rec, StackSettings(percent=100, enlarge=k), analysis=a)
    assert big.image.shape == (round(SIZE * k), round(SIZE * k)) and big.weight.shape == big.image.shape
    assert big.outline == one.outline.scaled(k)

    def centre(img: np.ndarray) -> tuple[float, float]:
        m = cv2.moments(np.clip(img - 0.1, 0, 0.1))
        return m["m10"] / m["m00"], m["m01"] / m["m00"]

    (x1, y1), (xk, yk) = centre(one.image), centre(big.image)
    assert abs(xk - ((x1 + 0.5) * k - 0.5)) < 0.1 and abs(yk - ((y1 + 0.5) * k - 0.5)) < 0.1
    back = cv2.resize(big.image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    assert np.abs(back - one.image)[disk_mask(50)].max() < 0.02


def colour_recording(n: int = 120, shift_red: float = 1.5, noise: float = 0.01, seed: int = 11) -> tuple[Memory, np.ndarray]:
    """A colour sensor's recording; red is seen 1.5 px to the right of green, blue as much to the left."""
    rng = np.random.default_rng(seed)
    base = planet(rng)
    truth = np.dstack([0.9 * base, 0.7 * base, 0.45 * base]).astype(np.float32)
    frames = []
    for i in range(n):
        sx, sy = 2.5 * rng.standard_normal(2)
        bx, by = bend_field(rng, SIZE, 0.5)
        rgb = np.dstack([see(truth[..., 0], sx + shift_red, sy, bx, by), see(truth[..., 1], sx, sy, bx, by),
                         see(truth[..., 2], sx - shift_red, sy, bx, by)])
        frames.append(digital(mosaic(rgb), rng, noise))
    return Memory(np.array(frames), bayer="RGGB"), truth


@pytest.mark.parametrize("colour", ["debayer", "raw"])
def test_colour_stack_and_colour_shift(colour):
    rec, truth = colour_recording()
    st = stack_recording(rec, StackSettings(percent=100, colour=colour))
    assert st.image.shape == (SIZE, SIZE, 3) and st.colour and st.settings.colour == colour
    red, blue = st.info["colour_shift_px"]["red"], st.info["colour_shift_px"]["blue"]
    assert abs(red[0] - 1.5) < 0.15 and abs(red[1]) < 0.15 and abs(blue[0] + 1.5) < 0.15 and abs(blue[1]) < 0.15
    mask = disk_mask(52)
    dx, dy = placed(st.image[..., 1], truth[..., 1])
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    back = cv2.warpAffine(st.image, m, (SIZE, SIZE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    assert float(np.sqrt(np.mean((back - truth)[mask] ** 2))) < 0.012  # all three colours in place and of the right strength
    assert isinstance(st.black, list) and all(abs(b - 0.02 * f) < 0.004 for b, f in zip(st.black, (0.9, 0.7, 0.45)))
    off = stack_recording(rec, StackSettings(percent=100, colour=colour, align_colours=False))
    assert off.info["colour_shift_px"]["red"] == [0.0, 0.0]


def test_colour_raw_is_chosen_only_with_enough_frames():
    rec, _ = colour_recording(n=120)
    assert stack_recording(rec, StackSettings(percent=100)).settings.colour == "raw"
    rec, _ = colour_recording(n=40)
    assert stack_recording(rec, StackSettings(percent=100)).settings.colour == "debayer"


def test_sixteen_bit_with_a_black_level():
    rec, truth, _ = recording(n=50, noise=0.004, full=4095.0, blur=False)  # 12 real bits
    rec.frames = rec.frames + 256  # a black level
    st = stack_recording(rec, StackSettings(percent=100))
    off = 256 / 4095
    assert abs(st.black - (0.02 + off)) < 0.003
    assert error_to(st.image - off, truth, disk_mask(54)) < 0.01


# agreement ---------------------------------------------------------------------------------------------------------------


def test_ring_correlation():
    rng = np.random.default_rng(12)
    signal = texture(rng, 128, 2.0)
    a, b = signal + 0.02 * rng.standard_normal((128, 128)), signal + 0.02 * rng.standard_normal((128, 128))
    freq, frc, count = ring_correlation(a, b)
    assert frc[freq < 0.1].min() > 0.95 and abs(frc[freq > 0.4].mean()) < 0.2 and count.sum() > 4000
    noise_a, noise_b = rng.standard_normal((128, 128)), rng.standard_normal((128, 128))

    def score(a, b) -> float:
        return best_of([band_powers(a, b)])[1][0]

    assert score(noise_a, noise_b) < 0.03 and score(signal, signal) > 0.99
    assert score(a, b) > score(a + 0.3 * noise_a, b + 0.3 * noise_b)


def test_agreement_is_not_fooled_by_a_smooth_bright_shape():
    """The disk's own slow light is thousands of times stronger than the noise and the same in both halves: it must not count."""
    rng = np.random.default_rng(13)
    yy, xx = np.mgrid[:160, :160].astype(np.float32)
    r2 = ((xx - 80) ** 2 + (yy - 80) ** 2) / 70.0 ** 2
    shape = 0.5 * np.sqrt(np.clip(1 - r2, 0, 1)) ** 0.4 * (1 + 0.15 * np.sin(yy / 8))
    a, b = shape + 0.001 * rng.standard_normal(shape.shape), shape + 0.001 * rng.standard_normal(shape.shape)
    mask = r2 < 0.8 ** 2
    freq, frc, _ = ring_correlation(a, b, mask)
    assert np.abs(frc[freq > 0.1]).mean() < 0.1
    signal, noise, count = band_powers(a, b, mask)
    assert likeness(signal, noise, count)[:3].max() == 0  # the fine sizes; the two coarsest still hold some of the shape
    freq, frc, _ = ring_correlation(a, b, mask, slow=None)  # without that care it is fooled
    assert frc[freq > 0.1].mean() > 0.15


def test_a_disk_without_detail_gets_no_detail():
    """Patches that only match noise are dropped, and what is stacked inside the disk is as smooth as plain adding gives."""
    rng = np.random.default_rng(14)
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    c = (SIZE - 1) / 2
    r2 = ((xx - c) ** 2 + (yy - c) ** 2) / 60.0 ** 2
    truth = cv2.GaussianBlur((0.02 + 0.5 * np.sqrt(np.clip(1 - r2, 0, 1)) ** 0.4 * (r2 < 1)).astype(np.float32), (0, 0), 1.0)
    frames = np.array([digital(see(truth, *(1.5 * rng.standard_normal(2))), rng, 0.03) for _ in range(160)])
    st = stack_recording(Memory(frames), StackSettings(percent=100))
    inner = disk_mask(40)
    centres = st.info["patches"]
    freq, frc, _ = ring_correlation(st.half_a, st.half_b, inner)
    assert abs(float(frc[freq > 0.08].mean())) < 0.05  # the halves agree on nothing finer than the disk's own shading
    rest = (st.image - cv2.GaussianBlur(st.image, (0, 0), 3))[inner]
    assert float(rest.std()) < 1.5 * 0.03 / np.sqrt(160), (float(rest.std()), centres)  # the noise of 160 frames, not more
    assert error_to(st.image, truth, disk_mask(52)) < 0.004


def test_the_share_of_frames_is_chosen_where_blur_starts_to_cost_more_than_noise():
    from planetary_stacker.core.analyse import suggest_percent

    count = np.full(6, 500)
    # four stacks of 10, 25, 50, 100 % of the frames: the noise falls with the number, the fine detail fades
    fade = {10: 1.0, 25: 0.97, 50: 0.85, 100: 0.6}
    powers = [((1e-6 * np.array([f ** 4, f ** 3, f ** 2, f, 1, 1])), np.full(6, 4e-7 * 10 / p), count) for p, f in fade.items()]
    which, scores = best_of(powers)
    assert list(fade)[which] == 25 and len(scores) == 4
    # with much more noise, more frames are worth their blur
    noisy = [(s, 30 * n, c) for s, n, c in powers]
    assert list(fade)[best_of(noisy)[0]] >= 50
    # before stacking, from the frames' sharpness alone
    rng = np.random.default_rng(15)
    quality = np.sort(rng.uniform(0.1, 1.0, 1000)).astype(np.float32)
    good = np.ones(1000, bool)
    few, many = suggest_percent(quality, good, 0.05), suggest_percent(quality, good, 50.0)
    assert 2 <= few < many <= 100
    assert suggest_percent(np.full(1000, 0.8, np.float32), good, 1.0) == 100  # all frames alike: all of them


def test_dark_ground_is_not_black():
    """A plain on the Moon in full sunlight: its darkest part was taken for black, and it became black blotches."""
    rng = np.random.default_rng(4)
    n = cv2.GaussianBlur(rng.standard_normal((240, 280)).astype(np.float32), (0, 0), 5)
    ground = 0.55 + 0.05 * n / n.std()
    seen = SimpleNamespace(surface=True, background=float(np.quantile(ground, 0.01)))
    whole = np.ones(ground.shape, np.float32)
    assert stacker._black(ground, whole, seen) == 0.0
    assert stacker._black(np.dstack([ground] * 3), whole, seen) == 0.0
    # with a shadow its level is black, as before, in haze too
    with_shadow = ground.copy()
    with_shadow[60:110, 40:120] = 0.12
    with_shadow = cv2.GaussianBlur(with_shadow, (0, 0), 2) + 0.002 * rng.standard_normal(ground.shape).astype(np.float32)
    seen = SimpleNamespace(surface=True, background=float(np.quantile(with_shadow, 0.01)))
    assert stacker._black(with_shadow, whole, seen) == pytest.approx(0.12, abs=0.005)
    # shadows too small to show their level: the darkest place
    small = ground.copy()
    for y, x in rng.integers(10, 220, (6, 2)):
        small[y:y + 15, x:x + 15] = 0.03
    small = cv2.GaussianBlur(small, (0, 0), 2)
    seen = SimpleNamespace(surface=True, background=float(np.quantile(small, 0.01)))
    assert 0.02 < stacker._black(small, whole, seen) < 0.2
    # a planet's sky is no ground
    disk = np.zeros((100, 100), np.float32) + 0.05
    cv2.circle(disk, (50, 50), 25, 0.6, -1)
    assert stacker._black(disk, np.ones(disk.shape, np.float32), SimpleNamespace(surface=False, background=0.05)) == pytest.approx(0.05)

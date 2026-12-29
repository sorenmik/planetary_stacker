"""The live stack: a recording is written slowly by a thread, as the imager does it, and followed while it grows."""
from __future__ import annotations

import os
import struct
import threading
import time

import cv2
import numpy as np
import pytest
from planetary_imager.imaging.ser import HEADER_FMT, HEADER_SIZE, SerWriter

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.night import live as L

RNG = np.random.default_rng(5)
SIDE = 96


def ball(n: int = SIDE, x: float = 0.0, y: float = 0.0, blur: float = 1.0) -> np.ndarray:
    """A made-up planet with bands and spots, 0..1."""
    v, u = np.mgrid[:n, :n].astype(np.float32) - (n - 1) / 2
    u, v = u - x, v - y
    r2 = (u ** 2 + v ** 2) / (0.3 * n) ** 2
    spots = 0.15 * np.sin(u * 0.9) * np.sin(v * 1.3)
    return cv2.GaussianBlur(np.sqrt(np.clip(1 - r2, 0, 1)) * (0.55 + 0.1 * np.sin(v / 2) + spots), (0, 0), blur)


def ground(n: int = 200) -> np.ndarray:
    a = cv2.GaussianBlur(np.random.default_rng(3).standard_normal((n, n)).astype(np.float32), (0, 0), 2.5)
    return 0.4 + 0.1 * a / a.std()


def whole_numbers(a: np.ndarray, noise: float = 0.01) -> np.ndarray:
    return np.clip((a + RNG.normal(0, noise, a.shape)) * 60000 + 1000, 0, 65535).astype(np.uint16)


def frames(k: int = 40) -> list[np.ndarray]:
    return [whole_numbers(ball(x=3 * np.sin(i / 5), y=2 * np.cos(i / 4), blur=1.0 + (i % 4) * 0.6)) for i in range(k)]


# --- reading ------------------------------------------------------------------------------------------------------------------


def test_the_file_can_be_renamed_and_deleted_while_it_is_read(tmp_path):
    p = tmp_path / "a.ser.part"
    p.write_bytes(b"x" * 1000)
    with L.open_shared(p) as f:
        assert f.read(10) == b"x" * 10
        p.rename(tmp_path / "b.ser")
        assert f.read(10) == b"x" * 10
        with open(tmp_path / "b.ser", "ab") as other:  # and written to
            other.write(b"y")
        (tmp_path / "b.ser").unlink()
    with pytest.raises(FileNotFoundError):
        L.open_shared(p)


def test_only_whole_frames_are_counted(tmp_path):
    p, (one, two, three) = tmp_path / "a.ser.part", frames(3)
    w = SerWriter(p, SIDE, SIDE, "MONO", 16)
    g = L.GrowingSer(p)
    assert g.look() == 0
    w.write(one, 1e9)
    w.write(two, 1e9 + 1)
    assert g.look() >= 1  # (the header may be a second behind)
    with open(p, "ab") as f:
        f.write(three.tobytes()[:5000])  # half a frame
    assert g.look() == 2 and np.array_equal(g.raw(1), two)
    assert len(g.read([0, 1, 2])) == 2


def test_the_times_at_the_end_are_not_taken_for_a_frame(tmp_path):
    p = tmp_path / "a.ser"
    with SerWriter(p, 8, 8, "MONO", 8) as w:  # (64 bytes a frame, 8 a time: eight times look like a frame)
        for k in range(50):
            w.write(np.full((8, 8), k, np.uint8), 1e9 + k)
    g = L.GrowingSer(p)
    assert g.look() == 50 and g.complete


def test_programs_that_write_the_number_at_the_end(tmp_path):
    p = tmp_path / "Jup.ser"
    head = struct.pack(HEADER_FMT, b"LUCAM-RECORDER", 0, 101, 0, 8, 6, 12, 0, b"", b"", b"", 0, 0)
    p.write_bytes(head + np.arange(8 * 6 * 3 * 4, dtype="<u2").tobytes())
    g = L.GrowingSer(p)
    assert g.look() == 4 and not g.complete
    assert g.raw(0)[0, 0].tolist() == [2, 1, 0]  # blue, green, red in the file
    g.low_bits(g.read([0, 1]))
    assert g.full == 4095


@pytest.mark.parametrize("data", [b"", b"LUCAM", b"\0" * 400])
def test_what_is_no_recording(tmp_path, data):
    p = tmp_path / "a.ser"
    p.write_bytes(data)
    with pytest.raises(ValueError):
        L.GrowingSer(p)


# --- stacking -----------------------------------------------------------------------------------------------------------------


class Fake:
    """As much of a GrowingSer as LiveStack looks at."""

    def __init__(self, shape, bayer=None, full=65535.0) -> None:
        from planetary_stacker.model import Meta
        self.height, self.width = shape[:2]
        self.bayer, self.colour, self.full, self.n = bayer, len(shape) == 3, full, 0
        self.log = self.times = None
        self.meta = Meta()


def alike(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.shape[0], b.shape[0]) // 2 - 8
    a, b = (cv2.getRectSubPix(np.ascontiguousarray(v, np.float32), (2 * n, 2 * n), ((v.shape[1] - 1) / 2, (v.shape[0] - 1) / 2))
            for v in (a, b))
    a, b = (cv2.GaussianBlur(v, (0, 0), 1) - cv2.GaussianBlur(v, (0, 0), 6) for v in (a, b))
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    b = cv2.warpAffine(b, m, b.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    return float(np.corrcoef(a[9:-9, 9:-9].ravel(), b[9:-9, 9:-9].ravel())[0, 1])


def test_the_sharp_frames_are_laid_on_each_other():
    s = L.LiveStack(Fake((SIDE, SIDE)), "jupiter")
    for k in range(4):
        q = s.take(frames(40), 100.0)
        assert len(q) == 40
    st = s.stack()
    assert not st.surface and st.frames_total == 160 and 40 <= st.frames_used < 80
    assert st.half_a is not st.half_b and not np.array_equal(st.half_a, st.half_b)
    assert alike(st.image, ball(blur=1.0)) > 0.97
    assert (st.weight > 0).all() and st.image.shape == st.weight.shape


def test_frames_with_nothing_or_half_a_planet_are_left_out():
    s = L.LiveStack(Fake((SIDE, SIDE)), "jupiter")
    empty = whole_numbers(np.zeros((SIDE, SIDE)), 0.0)
    cut = whole_numbers(ball(x=40))
    assert s.take([empty, cut], 100.0) == [] and s.stack() is None
    assert len(s.take([empty, *frames(10), cut], 100.0)) == 10


@pytest.mark.parametrize("body", [None, "mars"])
def test_a_very_small_planet_in_a_large_frame(body):
    s, some = L.LiveStack(Fake((480, 640)), body), []
    for k in range(12):
        a = np.zeros((480, 640), np.float32)
        a[200 + k:250 + k, 300 - 2 * k:350 - 2 * k] = ball(50)  # (0.2 % of the frame)
        some.append(whole_numbers(a))
    assert len(s.take(some, 100.0)) == 12 and s.surface is False
    st = s.stack()
    assert max(st.image.shape) < 150 and alike(st.image, ball(50)) > 0.95


@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_a_drifting_piece_of_the_moon(bayer):
    whole = ground(420)
    s = L.LiveStack(Fake((320, 320), bayer), "moon")
    for turn in range(3):
        cut = [whole[20 + t // 2:340 + t // 2, 60 - t:380 - t] for t in range(turn * 15, turn * 15 + 15)]
        s.take([whole_numbers(c) for c in cut], 30.0)
    st = s.stack()
    assert st.surface and s.restarts == 0 and st.image.ndim == (3 if bayer else 2)
    lum = st.image if st.image.ndim == 2 else st.image.mean(2)
    # the reference is one of the first frames: found again in the whole picture
    part = lum[60:200, 60:200].astype(np.float32)
    assert cv2.minMaxLoc(cv2.matchTemplate(whole, part, cv2.TM_CCOEFF_NORMED))[1] > 0.97


def test_a_new_picture_when_another_place_is_in_view():
    a, b = ground(500)[:200, :200], ground(500)[:200, 200:400]
    s = L.LiveStack(Fake((200, 200)), "moon")
    whole = ground(500)
    s.take([whole_numbers(a)] * 6, 30.0)
    for x in range(0, 200, 8):  # on to another place
        s.take([whole_numbers(whole[:200, x:x + 200])] * 4, 30.0)
    s.take([whole_numbers(b)] * 6, 30.0)
    assert s.restarts >= 1


def test_large_frames_are_taken_in_small():
    s = L.LiveStack(Fake((1300, 1400), "GRBG"), "jupiter")
    assert s.f == 2
    big = [whole_numbers(cv2.resize(ball(x=k), (1400, 1300), interpolation=cv2.INTER_CUBIC)) for k in (0, 1, 2, 3)]
    s.take(big, 10.0)
    st = s.stack()
    assert st.image.shape[2] == 3 and st.image.shape[0] < 650
    assert np.allclose(st.image[..., 0].max(), st.image[..., 2].max(), rtol=0.05)


def test_old_groups_of_a_turning_planet_go(monkeypatch):
    s, clock = L.LiveStack(Fake((SIDE, SIDE)), "jupiter"), [1000.0]
    monkeypatch.setattr(L.time, "monotonic", lambda: clock[0])
    s.take(frames(20), 100.0)
    clock[0] += 100
    s.take(frames(20), 100.0)
    assert len(s.groups) == 4
    clock[0] += 100
    s.take(frames(20), 100.0)
    assert len(s.groups) == 4


def test_groups_are_put_together_when_there_are_many(monkeypatch):
    monkeypatch.setattr(L, "GROUPS", 0)
    s = L.LiveStack(Fake((SIDE, SIDE)), "jupiter")
    for _ in range(10):
        s.take(frames(12), 100.0)
    assert len(s.groups) == 8 and sum(g.frames for g in s.groups) == 40


# --- the air ------------------------------------------------------------------------------------------------------------------


def test_the_air_in_words():
    a = L.Air()
    assert a.words() == "" and a.now is None and a.trend == 0
    for t in range(0, 40, 2):
        a.add(t, [0.10, 0.11])
    assert a.trend == 0 and "steady" in a.words() and "as sharp as the best" in a.words()
    for t in range(40, 50, 2):
        a.add(t, [0.05])
    assert a.trend == -1
    assert a.words() == "The air is getting worse: the last frames have 48 % of the sharpness of the best ones"
    for t in range(50, 64, 2):
        a.add(t, [0.12])
    assert a.trend == 1 and a.now == 1.0
    assert max(q for _, q in a.curve()) == 1.0


# --- all of it, beside somebody who writes ------------------------------------------------------------------------------------


class Imager(threading.Thread):
    """Writes recordings the way the imager does."""

    def __init__(self, folder, recordings: int = 1, n: int = 120, fps: float = 100.0, abort: bool = False) -> None:
        super().__init__(daemon=True)
        self.folder, self.recordings, self.n, self.fps, self.abort = folder, recordings, n, fps, abort
        self.names, self.trouble = [], None
        self.go_on = threading.Event()  # for the second recording
        self.before_name = 0.0  # seconds between the end of the writing and the renaming
        self.last_ends = threading.Event()  # the last recording goes on until then
        self.last_ends.set()
        self.pictures = frames(40)

    def run(self) -> None:
        try:
            for k in range(self.recordings):
                if k:
                    self.go_on.wait(30)
                p = self.folder / f".recording-{int(time.time())}-{k}.ser.part"
                w = SerWriter(p, SIDE, SIDE, "MONO", 16)
                for i in range(self.n * (1 + 2 * k)):
                    w.write(self.pictures[i % 40], time.time())
                    time.sleep(1 / self.fps)
                if k == self.recordings - 1:
                    self.last_ends.wait(30)
                if self.abort:
                    w.abort()
                    continue
                w.close()
                time.sleep(self.before_name)
                name = self.folder / f"2024-10-29-062{k}_0-Jupiter.ser"
                p.rename(name)  # (once only: the imager tries again, but nobody may count on that)
                name.with_suffix(".txt").write_text("[Planetary Imager]\n", encoding="utf-8")
                self.names.append(name)
        except OSError as e:
            self.trouble = e


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "captures" / "Jupiter" / "2024-10-29"
    f.mkdir(parents=True)
    return f


def follow(where, imager=None, until=None, **more) -> list[L.LivePicture]:
    """live() until `until(picture)`; what it showed."""
    got, me = [], threading.get_ident()

    def looked(*_) -> None:  # (not before: on a busy computer the recording could be over before the first look)
        if imager is not None and imager.ident is None:
            imager.start()

    job = Job(looked)

    def show(e: L.LivePicture) -> None:
        assert threading.get_ident() == me
        got.append(e)
        if until is not None and until(e):
            job.stop()

    end = threading.Timer(40, job.stop)
    end.start()
    try:
        L.live(where, job, show, every=0.15, picture_every=0.3, **more)
    except Stopped:
        pass
    end.cancel()
    if imager is not None:
        imager.join(10)
        assert imager.trouble is None
    return got


def test_two_recordings_one_after_the_other(folder):
    before = cv2.getNumThreads()
    im = Imager(folder, 2)
    im.before_name = 0.8  # (the file is whole then, but has not got its name)
    im.last_ends.clear()

    def until(e) -> bool:
        if e.ended:
            im.go_on.set()
        elif e.image is not None:  # (a slow computer needs its time for the first one)
            im.last_ends.set()
        return e.ended and e.number == 2

    got = follow(folder.parents[1], im, until)
    ends = [e for e in got if e.ended]
    assert [e.recording for e in ends] == im.names and [e.number for e in ends] == [1, 2]
    assert [e.frames for e in ends] == [120, 360] and all(e.kept and e.object == "jupiter" for e in ends)
    assert ends[0].words.startswith("The recording is finished: 120 frames. The best ")
    assert any(not e.ended and e.image is not None for e in got)  # and there were some before the end
    for e in got:
        if e.image is not None:
            assert e.used <= e.seen <= e.frames and 0 <= e.image.min() and e.image.max() <= 1
            assert e.air is not None and e.words and e.stack.frames_used == e.used
    assert sorted(p.name for p in folder.iterdir()) == sorted(n for p in im.names for n in (p.name, p.with_suffix(".txt").name))
    assert cv2.getNumThreads() == before


def test_a_recording_that_is_thrown_away(folder):
    # (long enough to be seen before it goes, on a slow computer too)
    got = follow(folder, Imager(folder, n=500, abort=True), lambda e: e.ended)
    assert got[-1].ended and not got[-1].kept and got[-1].image is None
    assert "thrown away" in got[-1].words


def test_one_finished_file(folder):
    im = Imager(folder, n=60, fps=1000)
    im.run()
    got = follow(im.names[0])
    assert len(got) == 1 and got[0].ended and got[0].recording == im.names[0] and got[0].seen > 20


def test_it_stops_quickly_and_leaves_nothing_open(folder):
    im = Imager(folder, n=300)
    job, asked = Job(), []

    def show(e) -> None:
        if not asked:
            asked.append(time.monotonic())
            job.stop()

    im.start()
    with pytest.raises(Stopped):
        L.live(folder, job, show, every=0.15, picture_every=0.1)
    assert time.monotonic() - asked[0] < 3
    im.join(10)
    assert im.trouble is None
    os.unlink(im.names[0])


def test_nothing_is_there(tmp_path):
    job = Job()
    threading.Timer(0.5, job.stop).start()
    with pytest.raises(Stopped):
        L.live(tmp_path / "gone", job)


def test_an_empty_file_and_a_broken_one_are_passed_over(folder):
    (folder / ".recording-1.ser.part").write_bytes(b"")
    (folder / "foreign.ser").write_bytes(b"\0" * 5000)
    got = follow(folder, Imager(folder, n=300), lambda e: e.ended)
    assert got[-1].ended and got[-1].frames == 300


def test_dark_frames_say_so(folder):
    im = Imager(folder, n=300)
    im.pictures = [whole_numbers(np.zeros((SIDE, SIDE)), 0.0)] * 40
    got = follow(folder, im, lambda e: e.ended)
    assert got[-1].image is None and "Nothing to stack" in got[-1].words


def test_header_size():
    assert HEADER_SIZE == 178

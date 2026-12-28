"""Animations as files: right times, right order, right colours, nothing overwritten, nothing half written."""
from __future__ import annotations

import json
import subprocess
import sys
import tracemalloc

import cv2
import numpy as np
import pytest

from planetary_stacker.animate import save
from planetary_stacker.jobs import Job, Stopped

W, H, N = 121, 90, 5


def pictures(n: int = N, colour: bool = True) -> list[np.ndarray]:
    y, x = np.mgrid[:H, :W]
    out = []
    for i in range(n):
        r = np.hypot(x - 45 - 6 * i, y - 45) / 30
        g = np.clip(1.2 - r**2, 0, 1)
        img = np.stack([g * 230, g * 180, g * 120], -1) if colour else g * 230
        out.append((img + 0.5).astype(np.uint8))
    return out


PLAY = [(0, 0.5), (1, 1 / 24), (2, 1 / 24), (3, 1 / 24), (4, 0.75), (3, 1 / 24), (2, 1 / 24), (1, 1 / 24)]


@pytest.mark.parametrize("kind, quality, least", [("webp", 90, 38), ("webp", 100, 200), ("apng", 90, 200), ("gif", 90, 34)])
def test_read_back(tmp_path, kind, quality, least):
    pics = pictures()
    path = save.save_animation(tmp_path / "a", pics, PLAY, kind, quality, loops=3 if kind == "webp" else 0)
    assert path.suffix == save.FORMATS[kind].ending
    ok, a = cv2.imreadanimation(str(path))
    assert ok and len(a.frames) == len(PLAY) and a.loop_count == (3 if kind == "webp" else 0)
    assert abs(sum(int(d) for d in a.durations) - 1000 * sum(s for _, s in PLAY)) <= 10
    assert int(a.durations[0]) == 500 and int(a.durations[4]) in (740, 750, 760)
    for img, (i, _) in zip(a.frames, PLAY):
        assert cv2.PSNR(np.asarray(img)[..., :3], np.ascontiguousarray(pics[i][..., ::-1])) > least


@pytest.mark.parametrize("kind", list(save.FORMATS))
def test_the_first_picture_of_a_saved_one(tmp_path, kind):
    if kind in ("mp4", "webm") and not save.can_write_video():
        pytest.skip("no video on this computer")
    pics = [p[:, :120] for p in pictures()]  # (video has an even number of pixels)
    img = save.first_picture(save.save_animation(tmp_path / "a", pics, PLAY, kind))
    assert img.shape == pics[0].shape and cv2.PSNR(img, pics[0]) > 28 > cv2.PSNR(img, pics[3])
    (tmp_path / "broken.webp").write_bytes(b"RIFF")
    assert save.first_picture(tmp_path / "broken.webp") is None and save.first_picture(tmp_path / "gone.gif") is None


@pytest.mark.parametrize("end", ["back", "again", "pause"])
@pytest.mark.parametrize("kind", list(save.FORMATS))
def test_a_saved_one_can_be_played_here_again(tmp_path, kind, end):
    from planetary_stacker.animate.make import AnimationSettings, play_order
    from planetary_stacker.animate.opened import CannotOpenError, open_animation
    if kind in ("mp4", "webm") and not save.can_write_video():
        pytest.skip("no video on this computer")
    pics, s = [p[:, :120] for p in pictures()], AnimationSettings(fps=12, end=end)
    times = [f"2026-12-26T22:0{k}:00+00:00" for k in range(5)]
    path = save.save_animation(tmp_path / "a", pics, play_order(5, s), kind, info={
        "object": "jupiter", "settings": s.to_json(), "pictures": [{"time": t} for t in times]})
    film = open_animation(path)
    assert (len(film), film.end, film.fps, film.object) == (5, end, 12, "jupiter")  # (each once, however it is played)
    assert film.times[1] - film.times[0] == 60 and all(cv2.PSNR(a, b) > 28 for a, b in zip(film, pics))
    film.close()
    # without the file beside it: just what is in it
    path.with_name(path.name + ".json").unlink()
    film = open_animation(path)
    assert len(film) >= 5 and not film.times and cv2.PSNR(film[0], pics[0]) > 28
    film.close()
    with pytest.raises(CannotOpenError, match="not there any more"):
        open_animation(tmp_path / "gone.webp")


@pytest.mark.parametrize("kind", ["mp4", "webm"])
def test_a_video_with_a_pause_is_opened_right(tmp_path, kind):
    from planetary_stacker.animate.make import AnimationSettings, play_order
    from planetary_stacker.animate.opened import open_animation
    if not save.can_write_video():
        pytest.skip("no video on this computer")
    pics, s = [p[:, :120] for p in pictures()], AnimationSettings(fps=10, end="back", pause=0.5)
    path = save.save_animation(tmp_path / "a", pics, play_order(5, s), kind, info={
        "settings": s.to_json(), "pictures": [{"time": f"2026-12-26T22:0{k}:00+00:00"} for k in range(5)]})
    film = open_animation(path)
    assert len(film) == 5 and film.fps == 10 and all(cv2.PSNR(a, b) > 28 for a, b in zip(film, pics))
    film.close()
    # without the file beside it the video itself says how fast it is, and where it waits
    path.with_name(path.name + ".json").unlink()
    save.save_animation(tmp_path / "b", pics, play_order(5, AnimationSettings(fps=10, end="again")), kind)
    for name, long in (("a", 8 + 2 * 5), ("b", 5)):
        film = open_animation(tmp_path / f"{name}.{kind}")
        assert film.fps == pytest.approx(10, rel=0.01) and len(film) == long, name
        film.close()


def test_every_picture_is_packed_once(tmp_path):
    asked = []

    class Lazy(list):
        def __getitem__(self, i):
            asked.append(i)
            return super().__getitem__(i)
    save.save_animation(tmp_path / "a.webp", Lazy(pictures()), PLAY)
    assert sorted(asked) == [0, 1, 2, 3, 4]


@pytest.mark.skipif(not save.can_write_video(), reason="this OpenCV has no VP9")
@pytest.mark.parametrize("kind", ["mp4", "webm"])
def test_video(tmp_path, kind):
    pics = pictures()
    path = save.save_animation(tmp_path / "Jüpiter ø", pics, PLAY, kind)
    v = cv2.VideoCapture(str(path))
    if kind == "webm":  # every picture once, with its own time
        times = []
        for i, _ in PLAY:
            ok, img = v.read()
            assert ok and cv2.PSNR(img, np.ascontiguousarray(pics[i][:, :W - 1, ::-1])) > 34
            times.append(v.get(cv2.CAP_PROP_POS_MSEC))
        assert not v.read()[0]
        assert np.abs(np.array(times) - 1000 * np.cumsum([0, *(s for _, s in PLAY)])[:-1]).max() <= 1
        v.release()
        data = path.read_bytes()
        k = data.find(b"\x49\x83\x42")
        assert k > 0 and data[k + 3] >> 5 == 1
        return
    assert abs(v.get(cv2.CAP_PROP_FPS) - 24) < 0.01
    got = []
    while True:
        ok, img = v.read()
        if not ok:
            break
        got.append(img)
    v.release()
    assert len(got) == 12 + 3 + 18 + 3
    assert got[0].shape == (H, W - 1, 3)
    assert cv2.PSNR(got[0], np.ascontiguousarray(pics[0][:, :W - 1, ::-1])) > 34
    assert cv2.PSNR(got[20], np.ascontiguousarray(pics[4][:, :W - 1, ::-1])) > 34
    data = path.read_bytes()
    k = data.find(b"\x49\x83\x42")
    assert k > 0 and data[k + 3] >> 5 == 1  # the colours' rule (BT.601) is written down
    assert not list(tmp_path.glob("*part*"))


@pytest.mark.skipif(not save.can_write_video(), reason="this OpenCV has no VP9")
def test_video_says_nothing_on_the_screen(tmp_path):
    """FFmpeg writes past Python, so only another process shows what the user would see."""
    code = ("import sys, numpy as np\nfrom planetary_stacker.animate import save\n"
            "p = [np.full((64, 64, 3), 40 * i, np.uint8) for i in range(3)]\n"
            "for k in ('mp4', 'webm'):\n    save.save_animation(sys.argv[1] + '/a', p, [(0, .1), (1, .1), (2, .1)], k)\n")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout == done.stderr == ""


def test_single_pictures(tmp_path):
    deep = [p.astype(np.float32) / 255 for p in pictures(3)]
    path = save.save_animation(tmp_path / "night", pictures(3), [(0, 1), (1, 1), (2, 1), (1, 1)], "png", deep=lambda i: deep[i])
    files = sorted(path.iterdir())
    assert [f.name for f in files] == ["night-0001.png", "night-0002.png", "night-0003.png"]
    img = cv2.imread(str(files[1]), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint16
    np.testing.assert_allclose(img[..., ::-1] / 65535, deep[1], atol=1e-5)


def test_grey(tmp_path):
    pics = pictures(2, colour=False)
    path = save.save_animation(tmp_path / "a.png", pics, [(0, 0.1), (1, 0.1)])
    ok, a = cv2.imreadanimation(str(path))
    assert ok and np.array_equal(np.asarray(a.frames[1])[..., 0], pics[1])


def test_nothing_is_overwritten_and_info_is_beside(tmp_path):
    a = save.save_animation(tmp_path / "a.webp", pictures(2), [(0, 0.1), (1, 0.1)], info={"x": np.float32(0.5)})
    b = save.save_animation(tmp_path / "a.webp", pictures(2), [(0, 0.1), (1, 0.1)])
    assert (a.name, b.name) == ("a.webp", "a_2.webp")
    assert json.loads((tmp_path / "a.webp.json").read_text(encoding="utf-8")) == {"x": 0.5}


def test_stopped_or_failed_leaves_nothing(tmp_path):
    job = Job()

    def pics():
        class Stop(list):
            def __getitem__(self, i):
                if i == 2:
                    job.stop()
                return super().__getitem__(i)
        return Stop(pictures())
    for kind in ("webp", "gif", "png"):
        job.__init__()
        with pytest.raises(Stopped):
            save.save_animation(tmp_path / "a", pics(), [(i % 5, 0.1) for i in range(40)], kind, job=job, workers=1)
        assert not list(tmp_path.iterdir()), kind
    with pytest.raises(ValueError, match="one size"):
        two = [np.zeros((20, 20), np.uint8), np.zeros((20, 21), np.uint8)]
        save.save_animation(tmp_path / "a.webp", two, [(0, 0.1), (1, 0.1)])
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="saved as"):
        save.save_animation(tmp_path / "a.mkv", pictures(), PLAY)


def test_rounding_does_not_add_up():
    t = save.ticks([1 / 24] * 240, 0.01, 2)
    assert sum(t) == 1000 and set(t) == {4, 5}
    assert save.ticks([0.001] * 5, 0.01, 2) == [2] * 5


def test_memory_does_not_grow_with_the_number(tmp_path):
    class Many:
        def __getitem__(self, i):
            return np.full((400, 400, 3), i % 200, np.uint8)
    tracemalloc.start()
    save.save_animation(tmp_path / "a.webp", Many(), [(i, 0.04) for i in range(120)])
    top = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert top < 30 * 400 * 400 * 3  # 120 pictures, but only a few at a time


def test_palette_mixes_steadily():
    y, x = np.mgrid[:64, :256]
    ramp = np.dstack([x * 0.5, x * 0.6, x * 0.8]).astype(np.uint8)
    p = save.Palette(ramp.reshape(-1, 3))
    a, b = p.reduce(ramp), p.reduce(ramp)
    assert np.array_equal(a, b) and len(p.colours) <= 256
    soft = lambda v: cv2.blur(v.astype(np.float32), (16, 16))[8:-8, 8:-8]  # noqa: E731
    assert np.abs(soft(a) - soft(ramp)).max() < 3  # no bands: on average the colour is right
    black = np.zeros((16, 16, 3), np.uint8)
    assert not p.reduce(black).any()


def test_apng_long_pause_is_not_cut_short(tmp_path):
    """A picture shown for longer than 65.535 s cannot be said in milliseconds (16 bits): hundredths, not whole seconds cut
    off."""
    path = save.save_animation(tmp_path / "a", pictures(2), [(0, 0.04), (1, 100.9)], "apng")
    data, pos, shown = path.read_bytes(), 8, []
    while pos < len(data):  # the chunks themselves, not what a reader makes of them
        n = int.from_bytes(data[pos:pos + 4], "big")
        if data[pos + 4:pos + 8] == b"fcTL":
            num, den = int.from_bytes(data[pos + 28:pos + 30], "big"), int.from_bytes(data[pos + 30:pos + 32], "big")
            shown.append(num / den)
        pos += 12 + n
    assert shown[0] == 0.04 and abs(shown[1] - 100.9) <= 0.005


def test_colours_are_only_written_into_key_pictures(tmp_path):
    """The four bytes that begin a key picture also turn up by chance inside the packed pictures (once in some hundred films):
    nothing is changed there. A real key picture says the film's size next, the same every time."""
    start, size, other = b"\x82\x49\x83\x42", b"\x00\x07\x70\x05\x90", b"\x0c\xa1\x5e\x33\x08"
    data = b"head" + start + size + b"packed" * 9 + start + other + b"more" * 5 + start + size + b"end"
    path = tmp_path / "film.ivf"
    path.write_bytes(data)
    save._say_colours(path)
    want = data.replace(start + size, start + b"\x20" + size[1:])
    assert path.read_bytes() == want and want.count(start + other) == 1


@pytest.mark.parametrize("kind", ["webp", "gif", "apng", "png", "mp4", "webm"])
def test_the_window_knows_every_kind_as_an_animation(tmp_path, kind):
    from planetary_stacker.gui import backend
    if kind not in [f.key for f in save.available()]:
        pytest.skip("this computer cannot write it")
    path = save.save_animation(tmp_path / "a", pictures(3), [(i, 0.1) for i in range(3)], kind)
    assert backend.is_film(path)
    if kind == "png":
        assert not any(backend.is_film(p) for p in path.iterdir())


@pytest.mark.parametrize("kind", ["webp", "gif", "apng", "png", "mp4", "webm"])
def test_stopped_at_the_last_picture_leaves_nothing(tmp_path, kind):
    """Stopped is not raised with the finished film left behind under its real name."""
    if kind in ("mp4", "webm") and not save.can_write_video():
        pytest.skip("this OpenCV has no VP9")
    job = Job(lambda done, text: job.stop() if done >= 0.8 else None)
    with pytest.raises(Stopped):
        save.save_animation(tmp_path / "a", pictures(), [(i, 0.1) for i in range(5)], kind, job=job, info={"x": 1}, workers=1)
    assert not list(tmp_path.iterdir())

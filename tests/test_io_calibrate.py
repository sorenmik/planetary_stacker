"""Flats and darks: masters, taking them out of frames, and which of them belong to a recording."""
import numpy as np
import pytest
from test_io_recording import T0, to8, write_ser

from planetary_stacker.io import calibrate
from planetary_stacker.io.calibrate import Calibration, even_light, find_calibration, make_master
from planetary_stacker.io.recording import open_recording

W, H, BLACK = 48, 40, 0.04


@pytest.fixture(autouse=True)
def cache(tmp_path_factory, monkeypatch):
    folder = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("PLANETARY_STACKER_CACHE", str(folder))
    return folder


def sensor(w=W, h=H):
    """(what each pixel of a sensor gets of even light, what it shows without light)."""
    y, x = np.mgrid[:h, :w]
    light = 1.0 - 0.3 * np.hypot(x - w / 2, y - h / 2) / np.hypot(w / 2, h / 2)
    light[10:14, 20:25] *= 0.8  # (dust)
    dark = np.full((h, w), BLACK)
    dark[5, 7], dark[30, 40] = 0.5, 0.3  # (hot pixels)
    return light, dark


def text(name, kind=None, roi=(100, 60), **more):
    lines = {"Camera": "ZWO ASI290MM", "Target": "Jupiter", "Mid_UTC": "2024-10-29T06:21:08+00:00", "Exposure_ms": 10.0,
             "Gain": 200,
             "ROI": f"{roi[0]},{roi[1]},{W}x{H} bin1", "ROIMoves": 0, "Software": "Planetary Imager 0.4.0", "offset": 10} | more
    if kind:
        lines["Kind"] = kind
    return "\n".join(f"{k}={v}" for k, v in lines.items())


def record(folder, name, frames, info, colour=0, csv=None):
    folder.mkdir(parents=True, exist_ok=True)
    p = write_ser(folder / name, frames, colour, times=[T0 + 0.1 * i for i in range(len(frames))])
    p.with_suffix(".txt").write_text(info)
    if csv:
        p.with_suffix(".csv").write_text(csv)
    return p


def night(folder, scale=65520, colour=0, n=40, flat=None, dark=None, light=None):
    """A recording, its flat and its dark, made with the same sensor. Returns (path, what should come out)."""
    rng = np.random.default_rng(4)
    gets, shows = sensor()
    true = np.zeros((H, W))
    true[8:32, 10:38] = 0.4

    def frames(what, m):
        return (np.clip(what * gets + shows + rng.normal(0, 0.004, (m, H, W)), 0,
                        1) * scale).round().astype(np.uint16 if scale > 255 else np.uint8)
    lamp = np.full((H, W), 0.6)
    if colour:
        lamp[::2, ::2] = 0.3  # (the lamp is not white)
        lamp[1::2, 1::2] = 0.45
    p = record(folder, "2024-10-29-0621_1-Jupiter.ser", frames(true, 5), text("light", **(light or {})), colour)
    record(folder, "2024-10-29-0630_1-Jupiter-flat.ser", frames(lamp, n), text("flat", "flat", MadeFor=p.name, **(flat or {})),
           colour)
    record(folder, "2024-10-29-0632_1-Jupiter-dark.ser", frames(0.0, n), text("dark", "dark", MadeFor=p.name, **(dark or {})),
           colour)
    return p, true


@pytest.mark.parametrize("scale", [65520, 255])
@pytest.mark.parametrize("colour", [0, 8])
def test_dust_corners_and_hot_pixels_go(tmp_path, scale, colour):
    p, true = night(tmp_path, scale, colour)
    cal, why = find_calibration(p)
    assert not why and cal.flat_file.endswith("flat.ser") and cal.dark_file.endswith("dark.ser")
    assert cal.black == pytest.approx(BLACK, abs=0.003)
    with open_recording(p) as r:
        raw = [r.raw(i).astype(np.float32) / r.full for i in range(5)]
    before, after = np.mean(raw, 0), np.mean([cal.apply(f) for f in raw], 0)
    # on average a flat changes nothing: the even light that is left is the mean of what the sensor's pixels get
    inside = true > 0
    assert after[inside].std() < 0.0025 and before[inside].std() > 0.015
    assert abs(after[~inside].mean() - BLACK) < 0.003 and abs(after[5, 7] - BLACK) < 0.02 < before[5, 7]
    assert after.dtype == np.float32 and cal.apply(raw[0]) is not raw[0]


def test_only_one_of_the_two(tmp_path):
    p, true = night(tmp_path)
    cal, _ = find_calibration(p, dark=False)
    assert cal.dark is None and cal.flat is not None and cal.black == pytest.approx(BLACK, abs=0.004)
    with open_recording(p) as r:
        out = np.mean([cal.apply(r.raw(i).astype(np.float32) / r.full) for i in range(5)], 0)
    assert out[true > 0].std() < 0.0025 and out[5, 7] > 0.2  # (the hot pixel is still there)
    cal, _ = find_calibration(p, flat=False)
    assert cal.flat is None and cal.dark is not None
    assert find_calibration(p, flat=False, dark=False) == (None, [])


def test_the_master_forgets_what_strays():
    class Fake:
        n, width, height, full = 60, 20, 20, 255.0

        def spread(self, count):
            return list(range(60))

        def raw(self, i):
            a = np.random.default_rng(i).normal(100 * (1 + 0.1 * np.sin(i)), 1, (20, 20))
            if i == 30:
                a[4, 4] = 250
            return a.round().astype(np.uint8)
    m = make_master(Fake(), "flat")
    assert abs(m[4, 4] - m.mean()) < 1.0 and m.std() < 0.5  # (the lamp flickered by 10 %, a satellite went through)


def test_a_flat_of_a_lamp_with_a_colour_does_not_change_colours():
    rng = np.random.default_rng(1)
    lamp = np.ones((8, 8), np.float32)
    lamp[::2, ::2], lamp[1::2, 1::2] = 0.3, 0.5
    f = even_light(lamp * rng.uniform(0.99, 1.01, (8, 8)).astype(np.float32), 0.0, True)
    assert np.abs(f - 1).max() < 0.03
    assert np.ptp(even_light(lamp.copy(), 0.0, False)) > 0.5


def test_no_division_by_nearly_zero():
    flat = np.ones((10, 10), np.float32)
    flat[3, 3], flat[4, 4] = 0.0, -0.1
    out = Calibration(flat=flat).apply(np.full((10, 10), 0.5, np.float32))
    assert np.isfinite(out).all() and out.max() <= 2.5 + 1e-6


@pytest.mark.parametrize("change, kind, words", [
    ({"Gain": 100}, "flat", "gain 100"), ({"Gain": 100}, "dark", "gain 100"), ({"Exposure_ms": 20.0}, "dark", "20 ms"),
    ({"Camera": "ZWO ASI178MM"}, "dark", "another camera"),
    ({"offset": 30}, "dark", "offset 30"), ({"roi": (120, 60)}, "flat", "another part of the sensor"),
    ({"ROIMoves": 4}, "flat", "moved"), ({"ROIMoves": 4}, "dark", "moved"),
    ({"ROI": f"100,60,{W}x{H} bin2"}, "flat", "binning"), ({"FocalLength_mm": 2000}, "flat", "focal length"),
    ({"Filter": "G"}, "flat", "through the filter G")])
def test_one_that_does_not_fit_is_not_used_and_the_reason_is_told(tmp_path, change, kind, words):
    light = {k: v for k, v in {"FocalLength_mm": 4000, "Filter": "R"}.items() if k in change}
    p, _ = night(tmp_path, light=light, **{kind: change})
    cal, why = find_calibration(p)
    assert len(why) == 1 and words in why[0] and f"The {kind} " in why[0]
    assert getattr(cal, kind) is None and getattr(cal, "dark" if kind == "flat" else "flat") is not None


def test_the_stack_says_which_were_used(tmp_path):
    from types import SimpleNamespace

    from planetary_stacker import pipeline
    from planetary_stacker.model import StackSettings
    p, _ = night(tmp_path, dark={"Gain": 100})
    st, notes = pipeline.stack_file(p, StackSettings(percent=100.0))
    assert st.info["calibration"] == {"flat": "2024-10-29-0630_1-Jupiter-flat.ser"}
    none, _ = pipeline.stack_file(p, StackSettings(percent=100.0, use_flat=False, use_dark=False))
    assert none.info["calibration"] == {}
    # and the Stack tab reads it
    pytest.importorskip("PySide6")
    from planetary_stacker.gui.tabs.stack import StackTab

    def said(stack, why=()):
        return StackTab._calibration_text(SimpleNamespace(piece=SimpleNamespace(notes=list(why))), stack)

    assert said(st, notes).startswith("Used: the flat 2024-10-29-0630_1-Jupiter-flat.ser. The dark 2024-10-29-0632_1-Jupiter-dark")
    assert "gain 100" in said(st, notes) and said(none) == "None used: both are switched off."
    none.settings.use_dark = True
    assert "none beside the recording" in said(none) and "looked for when" in said(None)
    del none.info["calibration"]
    assert said(none) == ""  # (a stack of an earlier version)


def test_a_flat_may_have_another_exposure(tmp_path):
    p, _ = night(tmp_path, flat={"Exposure_ms": 700.0})
    assert find_calibration(p)[0].flat is not None


def test_one_that_is_no_flat_or_no_dark(tmp_path):
    gets, shows = sensor()
    p, _ = night(tmp_path)
    record(tmp_path, "2024-10-29-0630_1-Jupiter-flat.ser", np.full((10, H, W), 65520, np.uint16), text("flat", "flat"))
    record(tmp_path, "2024-10-29-0632_1-Jupiter-dark.ser", np.full((10, H, W), 40000, np.uint16), text("dark", "dark"))
    cal, why = find_calibration(p)
    assert cal is None and any("over-exposed" in x for x in why) and any("telescope covered" in x for x in why)


def test_a_picture_is_not_taken_for_a_dark(tmp_path):
    """Its name says dark, but it shows something: taken out of the recording it would leave a hole."""
    p, _ = night(tmp_path)
    (dark,) = tmp_path.glob("*dark.ser")
    with open_recording(p) as light:
        write_ser(dark, [light.raw(i) for i in range(5)], times=[T0 + 0.1 * i for i in range(5)])
    cal, why = find_calibration(p)
    assert cal.dark is None and cal.flat is not None and "shows a picture" in why[0]
    assert calibrate.kind_of(p.with_name("Moon-dark-side.ser")) == calibrate.kind_of(p.with_name("Moon_dark limb.ser")) == "light"
    assert calibrate.kind_of(p.with_name("Moon_dark_10ms.ser")) == calibrate.kind_of(p.with_name("darks.ser")) == "dark"


def test_the_image_area_moved(tmp_path):
    """The area follows the planet. Without the frame log nobody knows where to; with it each frame gets its own part."""
    p, _ = night(tmp_path, light={"ROIMoves": 3})
    cal, why = find_calibration(p)
    assert cal is None and len(why) == 2 and "no frame log" in why[0]
    rows = "".join(f"{i + 1},2024-10-29T06:21:08.{i}00+00:00,{0.1 * i:.4f},1,2,3,4,{100 + 2 * (i > 2)},60\n" for i in range(5))
    p.with_suffix(".csv").write_text("frame,utc,t_s,sharpness,x,y,level,roi_x,roi_y\n" + rows)
    cal, why = find_calibration(p)
    assert cal is not None and not why
    gets, shows = sensor()
    moved = np.zeros((H, W), np.float32) + BLACK
    moved[:, :-2] = 0.4 * gets[:, 2:] + shows[:, 2:]  # (a frame of an area two pixels further to the right)
    out = cal.apply(moved, (102, 60))
    assert out[:, :-2].std() < 0.01 and cal.apply(moved).std() > 0.02
    assert np.array_equal(cal.apply(moved, (float("nan"), 60)), cal.apply(moved))


def test_a_master_of_the_whole_sensor_fits_every_part():
    gets, shows = sensor(100, 80)
    cal = Calibration(flat=gets.astype(np.float32), dark=shows.astype(np.float32), black=BLACK, flat_at=(0, 0), dark_at=(0, 0),
                      at=(12, 4))
    frame = (0.5 * gets + shows).astype(np.float32)
    assert cal.apply(frame[4:34, 12:62]).std() < 1e-3 and cal.apply(frame[20:50, 31:81], (31, 20)).std() < 1e-3
    out = cal.apply(frame[60:80, 80:100], (90, 70))  # (half of it is off the sensor)
    assert np.isfinite(out).all()


def test_the_nearest_or_the_one_made_for_it(tmp_path):
    p, _ = night(tmp_path)
    gets, _ = sensor()
    other = record(tmp_path, "2024-10-29-0622_1-Jupiter-flat.ser", (np.full((20, H, W), 0.6) * 65520).astype(np.uint16),
                   text("flat", "flat", MadeFor="another.ser"))
    assert find_calibration(p)[0].flat_file == "2024-10-29-0630_1-Jupiter-flat.ser"
    q = record(tmp_path, "2024-10-29-0623_1-Jupiter.ser", np.full((3, H, W), 9000, np.uint16), text("light"))
    assert find_calibration(q)[0] is not None
    assert find_calibration(other) == (None, [])  # (a flat needs none)


def test_the_day_after_and_folders_of_their_own(tmp_path):
    a, b = tmp_path / "Jupiter" / "2024-10-28", tmp_path / "Jupiter" / "2024-10-29"
    p, _ = night(b)
    a.mkdir()
    light = record(a, "2024-10-28-2359_1-Jupiter.ser", np.full((3, H, W), 9000, np.uint16), text("light"))
    assert find_calibration(light)[0].flat is not None
    c = tmp_path / "other"
    light = record(c, "x.ser", np.full((3, H, W), 9000, np.uint16), text("light"))
    assert find_calibration(light) == (None, [])
    (c / "Darks").mkdir()
    for end in (".ser", ".txt"):
        (b / f"2024-10-29-0632_1-Jupiter-dark{end}").rename(c / "Darks" / f"d{end}")
    assert find_calibration(light)[0].dark is not None


def test_masters_are_kept_and_never_beside_the_recordings(tmp_path, cache, monkeypatch):
    p, _ = night(tmp_path)
    before = sorted(tmp_path.iterdir())
    a = find_calibration(p)[0]
    assert sorted(tmp_path.iterdir()) == before and len(list(cache.glob("*.npy"))) == 2 and not list(cache.glob("*.part"))
    monkeypatch.setattr(calibrate, "make_master", lambda *_: pytest.fail("made again"))
    b = find_calibration(p)[0]
    assert np.array_equal(a.flat, b.flat) and np.array_equal(a.dark, b.dark)


def test_nothing_there(tmp_path):
    p = write_ser(tmp_path / "a.ser", to8(np.zeros((3, H, W)) + 0.1))
    assert all(find_calibration(x) == (None, []) for x in (p, tmp_path, tmp_path / "no.ser"))
    frame = np.random.default_rng(0).random((5, 5), np.float32)
    out = Calibration().apply(frame)
    assert np.array_equal(out, frame) and out is not frame

"""SER files of every kind, whole and damaged; single pictures and FITS cubes; what the numbers in a file are."""
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetary_stacker.io import recording as R
from planetary_stacker.io.recording import RecordingError, SerRecording, look_at_numbers, open_recording, without_name
from planetary_stacker.io.save import save_linear, save_picture

T0 = 1_730_182_868.5  # 2024-10-29 06:21:08.5 UTC
W, H = 24, 18


def scene(n=6, w=W, h=H, planes=1, seed=1):
    """Frames from 0 to 1: a disk on a dark sky, with noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    disk = 0.05 + 0.6 * np.clip(1.6 - np.hypot(x - w / 2, y - h / 2) / (h / 4), 0, 1)
    if planes == 3:
        disk = disk[..., None] * np.array([1.0, 0.8, 0.5])
    return np.clip(disk + rng.normal(0, 0.01, (n, *disk.shape)), 0, 1)


def ticks(t):
    return int(round((t + R.TICKS_TO_UNIX) * 1e7))


def write_ser(path: Path, frames, colour=0, depth=None, n=None, times=None, big=False, header=None, texts=("", "", ""), utc=T0,
              local=None,
              size=None):
    """A SER file made by hand, so that it can be wrong in every way."""
    frames = np.asarray(frames)
    h, w = size or frames.shape[1:3]
    depth = depth if depth is not None else 8 * frames.dtype.itemsize
    head = struct.pack("<14s7i40s40s40sqq", b"LUCAM-RECORDER", 0, colour, 0, w, h, depth, len(frames) if n is None else n,
                       *(t.encode() if isinstance(t, str) else t for t in texts), ticks(local if local is not None else utc),
                       ticks(utc))
    data = frames.astype(frames.dtype.newbyteorder(">" if big else "<")).tobytes()
    tail = b"" if times is None else np.array([ticks(t) if t else 0 for t in times], "<i8").tobytes()
    path.write_bytes((header or head) + data + tail)
    return path


def to8(a):
    return (a * 255).round().astype(np.uint8)


@pytest.mark.parametrize("colour, bayer", [(0, None), (8, "RGGB"), (9, "GRBG"), (10, "GBRG"), (11, "BGGR")])
def test_8_bit_with_every_pattern(tmp_path, colour, bayer):
    a = to8(scene())
    times = [T0 + 0.02 * i for i in range(6)]
    r = open_recording(write_ser(tmp_path / "a.ser", a, colour, times=times))
    assert (r.n, len(r), r.width, r.height, r.bayer, r.colour, r.full) == (6, 6, W, H, bayer, False, 255.0)
    assert all(np.array_equal(r.raw(i), a[i]) for i in range(6)) and r.raw(0).dtype == np.uint8
    assert np.allclose(r.times, times,
                       atol=1e-5) and r.meta.source("mid") == "file" and r.meta.get_value("time_from") == "frames"
    assert not r.raw(0).flags.writeable
    with pytest.raises(IndexError):
        r.raw(6)
    r.close()
    (tmp_path / "a.ser").unlink()  # (nothing holds it any more)


@pytest.mark.parametrize("colour", [100, 101])
@pytest.mark.parametrize("kind", [np.uint8, np.uint16])
def test_colour_comes_out_red_green_blue(tmp_path, colour, kind):
    a = (scene(planes=3) * np.iinfo(kind).max).astype(kind)
    r = open_recording(write_ser(tmp_path / "a.ser", a if colour == 100 else a[..., ::-1], colour))
    assert r.colour and r.bayer is None and np.array_equal(r.raw(3), a[3]) and r.raw(3).dtype == kind


def test_other_colour_patterns_are_told(tmp_path):
    r = open_recording(write_ser(tmp_path / "a.ser", to8(scene()), 17))
    assert r.bayer is None and not r.colour and "treated as mono" in r.notes[0]
    r = open_recording(write_ser(tmp_path / "b.ser", to8(scene()), 55))
    assert r.bayer is None and "is not known" in r.notes[0]


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("bits, shifted", [(10, False), (12, False), (14, False), (10, True), (12, True), (14, True),
                                           (16, False)])
def test_byte_order_and_real_bits_are_found(tmp_path, big, bits, shifted):
    """The header says 16 bits and nothing true about the byte order. Bright enough to need the bits, as a planet is."""
    a = (np.clip(scene(8, 64, 48) * 1.6, 0, 1) * ((1 << bits) - 1)).round().astype(np.uint16) << (16 - bits if shifted else 0)
    r = SerRecording(write_ser(tmp_path / "a.ser", a, 8, 16, big=big))
    assert np.array_equal(r.raw(5), a[5]) and r.raw(5).dtype == np.uint16 and r.raw(5).dtype.isnative
    assert r.full == (65536 - (1 << 16 - bits) if shifted else (1 << bits) - 1)
    assert r.raw(5).max() == r.full and r.meta.get_value("bits") == bits


@pytest.mark.parametrize("big", [False, True])
def test_a_dark_has_its_byte_order_found_too(tmp_path, big):
    """Nothing but offset and noise around 256, where the high byte changes all the time."""
    a = np.random.default_rng(3).normal(256, 6, (8, 48, 64)).round().astype(np.uint16)
    r = SerRecording(write_ser(tmp_path / "a.ser", a, 0, 12, big=big))
    assert np.array_equal(r.raw(2), a[2]) and r.full == 4095
    left = a << 4
    r = SerRecording(write_ser(tmp_path / "b.ser", left, 0, 16, big=big))
    assert np.array_equal(r.raw(2), left[2]) and r.full == 65520


def test_the_camera_tells_what_dim_numbers_are():
    dim = (scene(4, 64, 48) * 3000).astype(np.uint16)
    assert look_at_numbers(dim, 16).full == 4095 and not look_at_numbers(dim, 16).sure
    assert look_at_numbers(dim, 16, camera_bits=14).full == 16383
    assert look_at_numbers(dim, 14).full == 16383  # (the header says so, and it can be)
    assert look_at_numbers(dim * 9, 12, camera_bits=12).full == 65535  # (a camera of 12 bits, changed by software)
    assert look_at_numbers(np.zeros((2, 8, 8), np.uint16), 16).full == 65535
    assert look_at_numbers((scene(4, 64, 48) * 255).astype(np.uint16), 8).full in (255, 4095)


def test_8_bits_shifted_up_to_16(tmp_path):
    a = to8(scene(4, 64, 48)).astype(np.uint16) << 8
    r = SerRecording(write_ser(tmp_path / "a.ser", a, 0, 16))
    assert np.array_equal(r.raw(1), a[1]) and r.full == 65280
    # (numbers below 256 could be the same in the other byte order, but a dim recording or a dark of 12 bits is far more likely)
    r = SerRecording(write_ser(tmp_path / "b.ser", a >> 8, 0, 16))
    assert np.array_equal(r.raw(1), a[1] >> 8) and r.full == 4095 and r.meta.source("bits") == "assumed"


def test_cut_off_by_a_crash(tmp_path):
    a = to8(scene())
    r = open_recording(write_ser(tmp_path / "a.ser", a, n=0))
    assert r.n == 6 and np.array_equal(r.raw(5), a[5]) and "holds 6" in r.notes[0]
    r = open_recording(write_ser(tmp_path / "b.ser", a, n=100))  # (the disk was full)
    assert r.n == 6 and r.meta.source("mid") == "assumed"
    p = write_ser(tmp_path / "c.ser", a, n=6)
    p.write_bytes(p.read_bytes()[:-100])  # (the last frame is not complete)
    assert open_recording(p).n == 5
    r = open_recording(write_ser(tmp_path / "d.ser", a, n=4))  # (the count is written once a second)
    assert r.n == 6 and np.array_equal(r.raw(5), a[5])


def test_a_count_that_was_never_written_beside_times(tmp_path):
    times = [T0 + i for i in range(6)]
    r = open_recording(write_ser(tmp_path / "a.ser", to8(scene()), n=0, times=times))
    assert r.n == 6 and np.allclose(r.times, times)


def test_only_some_of_the_times(tmp_path):
    p = write_ser(tmp_path / "a.ser", to8(scene()), times=[T0 + i for i in range(6)])
    p.write_bytes(p.read_bytes()[:-13])  # (one and a half are missing)
    r = open_recording(p)
    assert r.n == 6 and np.allclose(r.times, [T0 + i for i in range(6)]) and any("no time of their own" in x for x in r.notes)


def test_a_header_with_the_wrong_kind_is_put_right_by_the_size(tmp_path):
    a = (scene(6, 40, 30) * 65535).astype(np.uint16)
    r = open_recording(write_ser(tmp_path / "a.ser", a, 0, 8, times=[T0 + i for i in range(6)]))
    assert r.n == 6 and np.array_equal(r.raw(2), a[2]) and "16 bits" in r.notes[0]
    c = to8(scene(planes=3))
    r = open_recording(write_ser(tmp_path / "b.ser", c, 0, 8))
    assert r.colour and r.n == 6 and np.array_equal(r.raw(2), c[2][..., ::-1])


@pytest.mark.parametrize("what", ["empty", "short", "text", "sizes", "negative", "huge", "depth", "no frame"])
def test_damaged_files_are_refused_with_a_reason(tmp_path, what):
    p, a = tmp_path / "a.ser", to8(scene())
    if what == "empty":
        p.write_bytes(b"")
    elif what == "short":
        p.write_bytes(b"LUCAM-RECORDER" + b"\0" * 50)
    elif what == "text":
        p.write_text("Not a video at all. " * 100)
    elif what == "sizes":
        write_ser(p, a, size=(0, 24))
    elif what == "negative":
        write_ser(p, a, size=(-5, 24))
    elif what == "huge":
        write_ser(p, a, size=(2_000_000_000, 2_000_000_000))
    elif what == "depth":
        write_ser(p, a, depth=99, n=5)
    else:
        write_ser(p, a, size=(5000, 5000))
    with pytest.raises(RecordingError) as e:
        open_recording(p)
    assert "a.ser" in str(e.value) and isinstance(e.value, ValueError) and ("a.ser is empty" in str(e.value)) == (what == "empty")
    beside = without_name(str(e.value), "a.ser")
    assert "a.ser" not in beside and beside.startswith(("It ", "Its header")), beside


def test_damage_of_any_kind_never_ends_in_another_error(tmp_path):
    good = write_ser(tmp_path / "good.ser", (scene(5, 32, 20) * 4095).astype(np.uint16), 8,
                     times=[T0 + i for i in range(5)]).read_bytes()
    rng = np.random.default_rng(5)
    opened = 0
    for k in range(120):
        b = bytearray(good[:rng.integers(1, len(good))] if k % 4 == 0 else good)
        for _ in range(rng.integers(1, 6)):
            b[rng.integers(0, min(178, len(b)))] = rng.integers(0, 256)
        p = tmp_path / "x.ser"
        p.write_bytes(b)
        try:
            with open_recording(p) as r:
                assert r.raw(r.n - 1).shape[:2] == (r.height, r.width)
                opened += 1
        except RecordingError:
            pass
    assert opened > 15


def test_many_threads_read_at_the_same_time(tmp_path):
    a = to8(scene(60, 64, 48))
    r = open_recording(write_ser(tmp_path / "a.ser", a))
    with ThreadPoolExecutor(8) as ex:
        assert all(ex.map(lambda i: np.array_equal(r.raw(i % 60), a[i % 60]), range(600)))
    assert len(r._file._free) <= 8 and threading.active_count() < 50
    r.close()
    with pytest.raises(RecordingError):
        r.raw(0)


def test_texts_in_the_header(tmp_path):
    a = to8(scene())
    texts = ("Observer" + " " * 32, "ZWO ASI290MM", "C11 f=6250mm (2500mm x2.5)")
    r = open_recording(write_ser(tmp_path / "Mond.ser", a, texts=texts))
    m = r.meta
    assert "observer" not in m and m.get_value("object") == "moon"
    assert m.get_value("focal_mm") == 6250 and m.get_value("pixel_um") == 2.9
    assert m.get_value("scale") == pytest.approx(206.265 * 2.9 / 6250) and m.source("scale") == "file"
    texts = (b"\0x", b"ASI=ZWO ASI533MC Protemp=14.8\0\1", b"fps=50.00gain=374exp=16.78\0")
    r = open_recording(write_ser(tmp_path / "b.ser", a, texts=texts))
    m = r.meta
    assert (m.get_value("camera"), m.get_value("temperature_c"), m.get_value("gain"),
            m.get_value("exposure_ms")) == ("ZWO ASI533MC Pro", 14.8, 374, 16.78)
    assert np.allclose(np.diff(r.times), 0.02, atol=1e-5) and r.times[0] == pytest.approx(T0) and m.source("start") == "assumed"
    assert m.get_value("time_from") == "file's header"


def test_mono_that_is_colour_is_told_and_can_be_put_right(tmp_path):
    a = scene(4, 64, 48)
    a[:, ::2, ::2] *= 0.6
    a[:, 1::2, 1::2] *= 0.4
    p = write_ser(tmp_path / "a.ser", to8(a))
    r = open_recording(p)
    assert r.bayer is None and any("grid" in x for x in r.notes)
    assert open_recording(p, bayer="RGGB").bayer == "RGGB"
    assert not open_recording(write_ser(tmp_path / "b.ser", to8(scene(4, 64, 48)))).notes[1:]
    with pytest.raises(RecordingError):
        open_recording(p, bayer="XYZ")


def test_files_that_are_not_there_or_not_known(tmp_path):
    with pytest.raises(RecordingError, match="not there"):
        open_recording(tmp_path / "no.ser")
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(RecordingError, match="cannot be read"):
        open_recording(tmp_path / "a.mp4")
    with pytest.raises(RecordingError):
        open_recording([])


# --- pictures
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("end, bits", [(".png", 8), (".png", 16), (".tif", 16), (".tif", 8)])
def test_a_folder_of_pictures(tmp_path, end, bits):
    a = scene(12)
    for i in range(12):
        save_picture(tmp_path / f"Saturn_{i}{end}", a[i], bits)
    (tmp_path / "notes.txt").write_text("hello")
    save_picture(tmp_path / f"Saturn_3b{end}", np.zeros((5, 5)), bits)  # (one of another size)
    r = open_recording(tmp_path)
    assert r.n == 12 and (r.width, r.height) == (W, H) and any("another size" in x for x in r.notes)
    assert np.allclose(r.raw(10) / (255 if bits == 8 else 65535), a[10], atol=0.6 / (1 << bits)
                       + 1e-6)  # (10 comes after 9, not after 1)


def test_colour_pictures_and_a_list(tmp_path):
    a = scene(3, planes=3)
    files = [save_picture(tmp_path / f"{i}.png", a[i], 8) for i in range(3)]
    r = open_recording([files[2], files[0]])
    assert r.n == 2 and r.colour and np.array_equal(r.raw(0), to8(a[2]))
    assert open_recording(files[0]).n == 1


def fits_file(path, data, **cards):
    data = np.asarray(data)
    zero = {"BZERO": 32768} if data.dtype == np.uint16 else {}
    stored = (data ^ 0x8000).view(np.int16).astype(">i2") if zero else data.astype(data.dtype.newbyteorder(">"))
    bits = {"u1": 8, "i2": 16, "f4": -32, "f8": -64, "i4": 32}[stored.dtype.str[1:]]
    head = [("SIMPLE", "T"), ("BITPIX", bits), ("NAXIS", data.ndim)]
    head += [(f"NAXIS{i + 1}", d) for i, d in enumerate(data.shape[::-1])]
    text = "".join(f"{k:<8}= {v if not isinstance(v, str) or v == 'T' else repr(v):>20}".ljust(80)
                   for k, v in head + list((zero | cards).items()))
    text += "END".ljust(80)
    b = stored.tobytes()
    path.write_bytes(text.ljust(-(-len(text) // 2880) * 2880).encode() + b + b"\0" * (-len(b) % 2880))
    return path


def test_fits_pictures_know_their_times_and_settings(tmp_path):
    a = (scene(4) * 65535).astype(np.uint16)
    for i in range(4):
        cards = {"DATE-OBS": f"2024-10-29T06:21:0{i}.25", "EXPTIME": 0.5, "INSTRUME": "ZWO ASI290MM", "OBJECT": "Mars",
                 "BAYERPAT": "GRBG", "XPIXSZ": 5.8, "XBINNING": 2, "FOCALLEN": 2000}
        fits_file(tmp_path / f"f{i}.fits", a[i], **cards)
    r = open_recording(tmp_path)
    assert r.n == 4 and np.array_equal(r.raw(2), a[2]) and r.bayer == "GRBG" and np.allclose(np.diff(r.times), 1.0)
    m = r.meta
    assert m.get_value("exposure_ms") == 500 and m.get_value("object") == "mars"
    assert m.get_value("scale") == pytest.approx(206.265 * 5.8 / 2000)


def test_a_fits_cube(tmp_path):
    a = (scene(9) * 65535).astype(np.uint16)
    r = open_recording(fits_file(tmp_path / "cube.fits", a))
    assert r.n == 9 and np.array_equal(r.raw(7), a[7]) and r.full == 65535
    b = to8(scene(9))
    r = open_recording(fits_file(tmp_path / "cube8.fits", b, ROWORDER="BOTTOM-UP"))
    assert np.array_equal(r.raw(7), b[7][::-1]) and r.full == 255


def test_pictures_with_a_decimal_point(tmp_path):
    a = scene(3).astype(np.float32)
    for i in range(3):
        save_linear(tmp_path / f"{i}.fits", a[i])
    r = open_recording(tmp_path)
    assert r.raw(1).dtype == np.uint16 and np.allclose(r.raw(1) / r.full, a[1], atol=1e-5)


@pytest.mark.parametrize("name", ["a.png", "a.tif", "a.fits", "a.jpg"])
def test_damaged_pictures(tmp_path, name):
    p = tmp_path / name
    for b in (b"", b"II*\0\xff\xff\xff\x7f", b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + struct.pack(">II", 2**31 - 1, 2**31 - 1)
              + b"\0" * 9,
              b"SIMPLE  =                    T".ljust(80) + b"BITPIX  =                   16".ljust(80)
              + b"NAXIS   =                    2".ljust(80)
              + b"NAXIS1  =           2000000000".ljust(80) + b"NAXIS2  =           2000000000".ljust(80) + b"END".ljust(2480),
              b"\xff\xd8" + b"\0" * 60):
        p.write_bytes(b)
        with pytest.raises(RecordingError):
            open_recording(p)


def test_a_folder_without_pictures(tmp_path):
    with pytest.raises(RecordingError, match="no pictures"):
        open_recording(tmp_path)
    write_ser(tmp_path / "a.ser", to8(scene()))
    with pytest.raises(RecordingError, match="open one of them"):
        open_recording(tmp_path)


def test_names_of_cameras_objects_and_filters():
    from planetary_stacker.io.names import filter_of, object_of, sensor_of
    for camera, sensor in {"ZWO ASI290MM Mini": "IMX290", "ZWO ASI120MC-S": "AR0130", "QHY5III462C": "IMX462",
                           "ALTAIRH183M": "IMX183", "QHY5LII-M": "MT9M034",
                           "Apollo 428M MAX (IMX428)": "IMX428", "SKYRIS 236M": "IMX236", "Mars-C II": "IMX662",
                           "ZWO ASI1600MM Pro": "MN34230",
                           "Neptune-C": "IMX178", "GPCAMMT9M034M": "MT9M034", "ZWO ASI2600MM Pro": "IMX571",
                           "ZWO ASI220MM Mini": "SC2210", "QHY5III200M": "SC2210", "Neptune 664C": "IMX664", "Mars 662M": "IMX662",
                           "Apollo-M MAX": "IMX432"}.items():
        assert sensor_of(camera).name == sensor, camera
    assert sensor_of("Webcam 123") is None and sensor_of(None) is None and sensor_of("") is None
    for text, key in {"Jup_052514_201023": "jupiter", "2024-10-29-0621_6-Saturn-R": "saturn", "Måne": "moon",
                      "Mond Copernicus": "moon", "Venere": "venus",
                      "Sat 26 Dec 2026": None, "Sun, December 27, 2026": None, "Sun 26 Dec 2026": "sun", "Sat_26-12-2026": "saturn",
                      "Solen": "sun", "copernicus": "moon", "j2021-06-14": None, "Capture": None, "": None, None: None}.items():
        assert object_of(text) == key, text
    for text, short in {"IR685": "IR", "Red": "R", "CH4": "CH4", "H-alpha": "Ha", "UV/IR cut": "L", "L": "L", "Grün": "G",
                        "Baader 610": "Baader 610",
                        "": None, "-": None}.items():
        assert filter_of(text) == short, text


# --- real ones
# -----------------------------------------------------------------------------------------------------------------------

DATA = Path(__file__).parents[1] / "training_data"
VIDEOS = sorted(p for p in DATA.rglob("*") if p.suffix.lower() in (".ser", ".avi")) if DATA.is_dir() else []


@pytest.mark.real
@pytest.mark.skipif(not VIDEOS, reason="no training_data")
@pytest.mark.parametrize("path", VIDEOS, ids=lambda p: p.stem)
def test_every_real_recording_opens(path):
    with open_recording(path) as r:
        assert r.n >= 10 and r.times is not None and len(r.times) == r.n and np.all(np.diff(r.times) >= 0)
        folder = path.relative_to(DATA).parts[0].split("-")[0]  # ("sun-haynes-surface")
        assert folder in (r.meta.get_value("object"), "mixed")
        assert max(int(r.raw(i).max()) for i in r.spread(5)) <= r.full
        assert r.raw(r.n - 1).any()


@pytest.mark.real
@pytest.mark.skipif(not VIDEOS, reason="no training_data")
def test_what_is_special_about_some_of_them():
    def one(name):
        return next(p for p in VIDEOS if name in str(p))
    r = open_recording(one("0213_9"))
    assert any("6.0 minutes later" in x for x in r.notes)
    r = open_recording(one("copernicus"))
    assert r.full == 65520 and r.meta.get_value("bits") == 12
    r = open_recording(one("saturn-sample"))
    assert r.n == 2500 and r.colour and not any("1165" in x for x in r.notes)  # (that is the first piece's count)
    r = open_recording(one("Huffyuv"))
    assert r.n == 1723 and r.colour


def test_opencv_agrees_about_a_tiff(tmp_path):
    a = scene(1, planes=3)[0]
    p = save_picture(tmp_path / "a.tif", a, 16)
    assert np.array_equal(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1], (a * 65535 + 0.5).astype(np.uint16))


def test_opened_from_inside_its_folder_the_folders_still_tell(tmp_path, monkeypatch):
    folder = tmp_path / "Saturn" / "2024-01-18"
    folder.mkdir(parents=True)
    write_ser(folder / "20_36_08.ser", to8(scene()))  # (SharpCap: the object and the day are folders, the file has no times)
    monkeypatch.chdir(folder)
    with open_recording("20_36_08.ser") as near, open_recording(folder / "20_36_08.ser") as far:
        assert near.meta.get_value("object") == far.meta.get_value("object") == "saturn"
        assert near.meta.get_value("time_from") == far.meta.get_value("time_from")
        assert near.notes == far.notes

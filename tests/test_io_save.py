"""Saving: what is written can be read again (by OpenCV too), nothing is replaced, nothing is left half done."""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from planetary_stacker.io import save
from planetary_stacker.io.fits import read_header
from planetary_stacker.io.save import (SaveError, load_picture, load_settings, save_linear, save_picture, save_settings,
                                       winjupos_name)
from planetary_stacker.model import Meta

T = 1_730_182_898.605  # 2024-10-29 06:21:38.6 UTC


def picture(planes=3, h=37, w=52):
    a = np.random.default_rng(1).random((h, w, 3) if planes == 3 else (h, w), np.float32)
    a[0, 0] = 0
    a[1, 1] = 1
    return a


def about():
    m = Meta()
    for k, v in {"object": "jupiter", "camera": "ZWO ASI715MC", "telescope": "C11 f=6250mm", "scale": 0.0479, "start": T - 30,
                 "mid": T, "end": T + 30, "exposure_ms": 12.5,
                 "gain": 300, "pixel_um": 1.45, "binning": 2, "focal_mm": 6250.0, "filter": "IR",
                 "observer": "Nobody's business", "temperature_c": -3.5}.items():
        m.put(k, v, "imager")
    return m


@pytest.mark.parametrize("planes", [1, 3])
@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("end", [".png", ".tif", ".tiff"])
def test_pictures_come_back(tmp_path, planes, bits, end):
    a = picture(planes)
    p = save_picture(tmp_path / f"a{end}", a, bits, about())
    b = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    top = 2**bits - 1
    want = (a * top + 0.5).astype(np.uint16 if bits == 16 else np.uint8)
    assert b.dtype == want.dtype and np.array_equal(b if planes == 1 else b[..., ::-1], want)
    c, _ = load_picture(p)
    assert c.dtype == np.float32 and np.abs(c - a).max() < 0.51 / top + 1e-6
    assert os.listdir(tmp_path) == [p.name]


def test_jpeg_and_names_with_other_letters(tmp_path):
    a = cv2.GaussianBlur(picture(), (0, 0), 4)
    p = save_picture(tmp_path / "Måne ☾" / "Jupiter.jpg", a)
    assert np.abs(load_picture(p)[0] - a).max() < 0.05


@pytest.mark.parametrize("end", [".png", ".tif", ".jpg"])
def test_strange_numbers_are_made_harmless(tmp_path, end):
    a = picture()
    a[3, 3], a[4, 4], a[5, 5], a[6, 6] = np.nan, np.inf, -5, 7
    b, _ = load_picture(save_picture(tmp_path / f"a{end}", a.astype(np.float64), 16))
    if end != ".jpg":
        assert (b[3, 3] == 0).all() and (b[4, 4] == 1).all() and (b[5, 5] == 0).all() and (b[6, 6] == 1).all()


def test_the_text_in_a_png_and_a_tiff(tmp_path):
    b = save_picture(tmp_path / "a.png", picture(), meta=about()).read_bytes()
    at, seen = 8, {}
    while at < len(b):
        n, kind = struct.unpack(">I4s", b[at:at + 8])
        body = b[at + 8:at + 8 + n]
        assert struct.unpack(">I", b[at + 8 + n:at + 12 + n])[0] == zlib.crc32(kind + body)
        if kind == b"iTXt":
            seen[body.split(b"\0")[0]] = body.split(b"\0\0\0\0\0")[1].decode()
        at += 12 + n
    assert "Jupiter, 2024-10-29 06:21:38 UTC" in seen[b"Description"] and b"business" not in b
    t = save_picture(tmp_path / "a.tif", picture(), meta=about()).read_bytes()
    assert b"Jupiter, 2024-10-29 06:21:38 UTC" in t and b"Planetary Stacker" in t


@pytest.mark.parametrize("planes", [1, 3])
@pytest.mark.parametrize("end", [".fits", ".tif"])
def test_linear_pictures_keep_every_number(tmp_path, planes, end):
    a = picture(planes) * 3 - 1
    p = save_linear(tmp_path / f"a{end}", a, about())
    b, m = load_picture(p)
    assert np.array_equal(a, b)
    if end == ".tif":
        c = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(c if planes == 1 else c[..., ::-1], a)
        return
    for k in ("camera", "telescope", "scale", "exposure_ms", "gain", "pixel_um", "binning", "focal_mm", "filter",
              "temperature_c", "object"):
        assert m.get_value(k) == pytest.approx(about().get_value(k)) if k != "object" else m.get_value(k) == "jupiter", k
    assert m.get_value("mid") == pytest.approx(T, abs=1e-3) and m.get_value("start") == pytest.approx(T - 30, abs=1e-3)


def test_the_fits_header_is_right(tmp_path):
    m = about()
    m.put("telescope", "Müller's 11″ " + "x" * 90, "typed in")
    p = save_linear(tmp_path / "a.fits", picture(), m)
    b = p.read_bytes()
    assert len(b) % 2880 == 0
    f = read_header(p)
    assert all(32 <= c < 127 for c in b[:f.offset]) and f.offset % 2880 == 0
    cards = [b[i:i + 80].decode() for i in range(0, f.offset, 80)]
    assert cards[0] == "SIMPLE  =                    T / FITS standard".ljust(80)
    assert cards[1].startswith("BITPIX  =                  -32")
    assert [c[:8].strip() for c in cards[2:6]] == ["NAXIS", "NAXIS1", "NAXIS2", "NAXIS3"]
    assert f.shape == (3, 37, 52)
    assert f.cards["DATE-OBS"] == "2024-10-29T06:21:08.605" and f.cards["DATE-AVG"] == "2024-10-29T06:21:38.605"
    assert f.cards["TELESCOP"].startswith("M?ller's 11?") and "OBSERVER" not in f.cards and f.cards["XPIXSZ"] == 2.9
    assert np.array_equal(np.frombuffer(b, ">f4", 52, f.offset), picture()[0, :, 0])  # (the first row on top, red first)


def test_nothing_is_ever_replaced(tmp_path):
    names = [save_picture(tmp_path / "a.png", np.full((4, 4), i / 10)).name for i in range(3)]
    assert names == ["a.png", "a_2.png", "a_3.png"]
    assert [round(float(load_picture(tmp_path / n)[0][0, 0]), 1) for n in names] == [0.0, 0.1, 0.2]
    with ThreadPoolExecutor(8) as ex:
        many = list(ex.map(lambda i: save_settings(tmp_path / "s.json", {"i": i}), range(30)))
    assert len(set(many)) == 30 and sorted(load_settings(p)["i"] for p in many) == list(range(30))
    assert not [p for p in os.listdir(tmp_path) if "part" in p]


def test_a_failure_leaves_nothing(tmp_path):
    def bad(f):
        f.write(b"half")
        raise OSError(28, "No space left on device")
    with pytest.raises(SaveError, match="is full. Make room"):
        save.write_new(tmp_path / "a.png", bad)
    (tmp_path / "old.json").write_text("{}")
    with pytest.raises(RuntimeError):
        save.write_new(tmp_path / "old.json", lambda f: (_ for _ in ()).throw(RuntimeError("stop")), replace=True)
    assert os.listdir(tmp_path) == ["old.json"] and (tmp_path / "old.json").read_text() == "{}"


@pytest.mark.parametrize("name, image", [("a.gif", np.zeros((3, 3))), ("a.png", np.zeros((3, 3, 4))), ("a.png", np.zeros(5)),
                                         ("a.png", np.zeros((0, 4))), ("a", np.zeros((3, 3)))])
def test_what_cannot_be_saved_is_told(tmp_path, name, image):
    with pytest.raises(SaveError):
        save_picture(tmp_path / name, image)
    with pytest.raises(SaveError):
        save_linear(tmp_path / name, image)
    with pytest.raises(SaveError):
        save_picture(tmp_path / "b.png", np.zeros((3, 3)), bits=12)
    assert not os.listdir(tmp_path)


def test_a_folder_that_cannot_be_made_is_told(tmp_path):
    (tmp_path / "stacked").write_text("a file of this name")
    for folder in (tmp_path / "stacked", tmp_path / "stacked" / "more"):
        with pytest.raises(SaveError, match="a.png could not be saved in "):
            save.write_new(folder / "a.png", lambda f: f.write(b"1"))


def test_settings(tmp_path):
    d = {"stack": {"percent": 12.5, "patch": None}, "list": (1, 2), "number": np.float32(0.5), "array": np.arange(3),
         "nan": float("nan"), "text": "Müller ″"}
    p = save_settings(tmp_path / "a.json", d)
    e = load_settings(p)
    assert e["stack"] == d["stack"] and e["list"] == [1, 2] and e["number"] == 0.5 and e["array"] == [0, 1, 2]
    assert e["nan"] is None and e["text"] == d["text"]
    assert "Planetary Stacker" in e["program"]
    assert save_settings(p, {"x": 1}, replace=True) == p and load_settings(p)["x"] == 1
    for bad in ("", "[1]", "{", "\0"):
        p.write_text(bad)
        with pytest.raises(SaveError):
            load_settings(p)
    with pytest.raises(SaveError):
        load_settings(tmp_path / "no.json")


def test_names_for_winjupos():
    from planetary_imager.capture.naming import winjupos_stem
    assert winjupos_name(T, "jupiter") == "2024-10-29-0621_6-Jupiter" == winjupos_stem("Jupiter", T)
    assert winjupos_name(T, "Jupiter west", "derotated") == "2024-10-29-0621_6-Jupiter_west-derotated"


def test_a_large_picture_in_several_strips(tmp_path):
    a = np.random.default_rng(0).random((1500, 1100, 3), np.float32)
    p = save_picture(tmp_path / "a.tif", a, 16)
    assert np.array_equal(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1], (a * 65535 + 0.5).astype(np.uint16))

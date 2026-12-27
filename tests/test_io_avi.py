"""AVI files made by hand: every way the pixels can lie in them, several pieces, damaged ones."""
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetary_stacker.io.recording import RecordingError, open_recording

W, H, N = 22, 16, 7  # (rows of 22 bytes are filled up to 24)


def scene(n=N, planes=1, w=W, h=H):
    y, x = np.mgrid[:h, :w]
    a = 20 + 200 * np.exp(-((x - 9) ** 2 + (y - 5) ** 2) / 30)[None] * np.linspace(0.7, 1, n)[:, None, None]
    return np.stack([a, a * 0.7, a * 0.4], -1) if planes == 3 else a


def chunk(name: bytes, data: bytes) -> bytes:
    return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1)


def lst(name: bytes, data: bytes, kind=b"LIST") -> bytes:
    return kind + struct.pack("<I", len(data) + 4) + name + data


def rows(a, up, pad=4):
    """A frame as bytes: rows filled up to `pad` bytes, the bottom one first if `up`."""
    a = a[::-1] if up else a
    b = a.reshape(len(a), -1).view(np.uint8)
    fill = -b.shape[1] % pad
    return np.pad(b, ((0, 0), (0, fill)), constant_values=77).tobytes()


def write_avi(path: Path, frames: list[bytes], codec=b"\0\0\0\0", bits=8, w=W, h=H, pieces=1, said=None, palette=b"",
              fps=(25, 1), audio=False, name=b"00db", header=None, first=None, large=None):
    """said: the number of frames in all headers; first: another one in the main header (large files: that of the first piece);
    large: the one in the header that only large files have."""
    n = len(frames)
    avih = struct.pack("<10I16x", 40000, 0, 0, 16, first if first is not None else n if said is None else said, 0, 1, 0,
                       abs(w), abs(h))
    strh = b"vids" + codec + struct.pack("<IHHIIIIIIII8x", 0, 0, 0, 0, fps[1], fps[0], 0, n if said is None else said, 0,
                                           0xFFFFFFFF, 0)
    size = len(frames[0]) if frames else 0
    strf = struct.pack("<IiiHH4sIiiII", 40, w, h, 1, bits, codec, size, 0, 0, len(palette) // 4, 0) + palette
    streams = lst(b"strl", chunk(b"strh", b"auds" + b"\0" * 52) + chunk(b"strf", b"\1" * 18)) if audio else b""
    if header is None:
        header = chunk(b"avih", avih) + streams + lst(b"strl", chunk(b"strh", strh) + chunk(b"strf", strf))
        header += lst(b"odml", chunk(b"dmlh", struct.pack("<I", large) + b"\0" * 244)) if large is not None else b""
    head = lst(b"hdrl", header)
    per = -(-n // pieces)
    out = b""
    for k in range(pieces):
        some = frames[k * per:(k + 1) * per]
        body = b"".join((chunk(b"00wb", b"\5" * 33) if audio else b"") + chunk(name, f) for f in some)
        movi = lst(b"movi", body + (chunk(b"ix00", b"\0" * 32) if pieces > 1 else b""))
        out += lst(b"AVI ", head + chunk(b"JUNK", b"\0" * 40) + movi + chunk(b"idx1", b"\0" * 16 * len(some)),
                   b"RIFF") if k == 0 else lst(b"AVIX", movi, b"RIFF")
    path.write_bytes(out)
    return path


GREY = np.stack([np.arange(256)] * 3 + [np.zeros(256)], -1).astype(np.uint8).tobytes()


@pytest.mark.parametrize("codec, bayer", [(b"Y800", None), (b"Y8  ", None), (b"GREY", None), (b"RGGB", "RGGB"),
                                          (b"GRBG", "GRBG"), (b"BA81", "BGGR")])
@pytest.mark.parametrize("pad", [1, 4])
def test_8_bit_from_the_top(tmp_path, codec, bayer, pad):
    a = scene().astype(np.uint8)
    r = open_recording(write_avi(tmp_path / "a.avi", [rows(f, False, pad) for f in a], codec))
    assert (r.n, r.width, r.height, r.bayer, r.colour, r.full) == (N, W, H, bayer, False, 255.0)
    assert np.array_equal(np.stack([r.raw(i) for i in range(N)]), a)


@pytest.mark.parametrize("up", [True, False])
@pytest.mark.parametrize("palette", [b"", GREY, b"\0" * 1024])
def test_8_bit_with_a_table_of_greys(tmp_path, up, palette):
    a = scene().astype(np.uint8)
    r = open_recording(write_avi(tmp_path / "a.avi", [rows(f, up) for f in a], bits=8, h=H if up else -H, palette=palette))
    assert np.array_equal(r.raw(3), a[3])


def test_a_table_that_is_not_plain(tmp_path):
    a = scene().astype(np.uint8)
    upside = np.frombuffer(GREY, np.uint8).reshape(256, 4)[::-1].tobytes()
    r = open_recording(write_avi(tmp_path / "a.avi", [rows(f, True) for f in a], palette=upside))
    assert np.array_equal(r.raw(3), 255 - a[3])
    false = np.frombuffer(GREY, np.uint8).reshape(256, 4).copy()
    false[:, 0] = 9
    with pytest.raises(RecordingError, match="false colours"):
        open_recording(write_avi(tmp_path / "b.avi", [rows(f, True) for f in a], palette=false.tobytes()))


@pytest.mark.parametrize("bits", [24, 32])
@pytest.mark.parametrize("up", [True, False])
def test_colour_blue_first(tmp_path, bits, up):
    a = scene(planes=3).astype(np.uint8)
    b = np.concatenate([a[..., ::-1], np.full(a.shape[:3] + (1,), 9, np.uint8)], axis=3)  # (blue, green, red, nothing)
    r = open_recording(write_avi(tmp_path / "a.avi", [rows(f[..., :bits // 8].copy(), up) for f in b], b"DIB ", bits,
                                 h=H if up else -H))
    assert r.colour and all(np.array_equal(r.raw(i), a[i]) for i in range(N))


@pytest.mark.parametrize("big", [False, True])
def test_16_bit(tmp_path, big):
    a = (scene() / 255 * 4095).astype(np.uint16) << 4
    r = open_recording(write_avi(tmp_path / "a.avi", [rows((f.byteswap() if big else f).copy(), False) for f in a], b"Y16 ",
                                 16))
    assert np.array_equal(r.raw(2), a[2]) and r.full == 65520 and r.raw(2).dtype.isnative


def test_raw_colour_without_a_pattern(tmp_path):
    p = write_avi(tmp_path / "a.avi", [rows(f, False) for f in scene().astype(np.uint8)], b"BY8 ")
    assert open_recording(p).bayer is None and any("choose the colour pattern" in x for x in open_recording(p).notes)
    r = open_recording(p, bayer="GBRG")
    assert r.bayer == "GBRG"
    p.with_name("a.avi.txt").write_text("[ZWO ASI585MC]\nBin = 1\nCapture Area Size = 22 * 16\nColour Format = "
                                        "RAW8\nExposure = 0.015 Sec\nDebayer Type = RGGB\n")
    r = open_recording(p)
    assert r.bayer == "RGGB" and r.meta.get_value("exposure_ms") == 15 and not any("colour pattern" in x for x in r.notes)


@pytest.mark.parametrize("codec, to", [(b"YUY2", cv2.COLOR_RGB2YUV_YUY2), (b"UYVY", cv2.COLOR_RGB2YUV_UYVY),
                                       (b"I420", cv2.COLOR_RGB2YUV_I420)])
def test_half_colour(tmp_path, codec, to):
    a = scene(planes=3).astype(np.uint8)
    r = open_recording(write_avi(tmp_path / "a.avi", [cv2.cvtColor(f, to).tobytes() for f in a], codec, 12 if codec == b"I420"
                                 else 16))
    assert r.colour and np.abs(r.raw(2).astype(int) - a[2]).mean() < 4


@pytest.mark.parametrize("pieces", [2, 3])
def test_several_pieces_and_a_wrong_count(tmp_path, pieces):
    a = scene(12).astype(np.uint8)
    p = write_avi(tmp_path / "a.avi", [rows(f, False) for f in a], b"Y800", pieces=pieces, said=5)
    r = open_recording(p)
    assert r.n == 12 and all(np.array_equal(r.raw(i), a[i]) for i in (11, 0, 6, 5)) and "says 5 frames" in r.notes[0]


def test_the_count_of_the_first_piece_alone_is_no_reason_to_warn(tmp_path):
    f = [rows(x, False) for x in scene(12).astype(np.uint8)]
    for more in ({"large": 12}, {}):  # (OpenDML: the main header counts the first piece, the others the whole file)
        r = open_recording(write_avi(tmp_path / "a.avi", f, b"Y800", pieces=3, first=4, **more))
        assert r.n == 12 and not any("header says" in x for x in r.notes)
    # cut off after the first piece: the main header is right by chance, the others are not
    r = open_recording(write_avi(tmp_path / "a.avi", f[:4], b"Y800", said=12, first=4, large=12))
    assert r.n == 4 and "The header says 12 frames, the file holds 4" in r.notes[0]


def test_sound_and_other_things_between_the_frames(tmp_path):
    a = scene().astype(np.uint8)
    r = open_recording(write_avi(tmp_path / "a.avi", [rows(f, False) for f in a], b"Y800", audio=True, name=b"01db"))
    assert r.n == N and np.array_equal(r.raw(6), a[6])


def test_cut_off_and_never_finished(tmp_path):
    a = scene().astype(np.uint8)
    p = write_avi(tmp_path / "a.avi", [rows(f, False) for f in a], b"Y800")
    b = bytearray(p.read_bytes())
    at = b.index(b"movi")
    b[4:8] = b"\0\0\0\0"  # (the lengths are written at the end, which never came)
    b[at - 4:at] = b"\0\0\0\0"
    p.write_bytes(bytes(b[:at + 4 + 5 * (8 + 24 * H) + 100]) + b"\0" * 5)
    r = open_recording(p)
    assert r.n == 5 and np.array_equal(r.raw(4), a[4])
    p.write_bytes(bytes(b[:at + 4 + 5 * (8 + 24 * H)]) + b"\0" * 5000)  # (space kept free for the rest)
    assert open_recording(p).n == 5


def test_empty_frames_are_left_out(tmp_path):
    a = scene().astype(np.uint8)
    f = [rows(x, False) for x in a]
    f[3] = b""
    r = open_recording(write_avi(tmp_path / "a.avi", f, b"Y800"))
    assert r.n == N - 1 and np.array_equal(r.raw(3), a[4]) and any("left out" in x for x in r.notes)


@pytest.mark.parametrize("make", [
    lambda p: p.write_bytes(b""), lambda p: p.write_bytes(b"RIFF\0\0\0\0AVI "), lambda p: p.write_bytes(b"\0" * 1000),
    lambda p: write_avi(p, []), lambda p: write_avi(p, [b"\0" * 10] * 3, b"Y800"),
    lambda p: write_avi(p, [b"\0" * 400] * 3, b"H264"), lambda p: write_avi(p, [b"\0" * 400] * 3, b"Y800", w=-3),
    lambda p: write_avi(p, [b"\0" * 400] * 3, b"Y800", w=2**31 - 1, h=2**31 - 1),
    lambda p: write_avi(p, [b"\0" * 400] * 3, bits=16), lambda p: write_avi(p, [b"\0" * 400] * 3, header=b""),
    lambda p: write_avi(p, [b""] * 3, b"HFYU", bits=24), lambda p: write_avi(p, [b"\0" * 400] * 3, b"I420", w=21)])
def test_damaged_and_unknown_ones(tmp_path, make):
    p = tmp_path / "a.avi"
    make(p)
    with pytest.raises(RecordingError) as e:
        open_recording(p)
    assert "a.avi" in str(e.value)


def test_damage_of_any_kind_never_ends_in_another_error(tmp_path):
    good = write_avi(tmp_path / "g.avi", [rows(f, True) for f in scene().astype(np.uint8)], palette=GREY).read_bytes()
    rng, opened = np.random.default_rng(2), 0
    for k in range(120):
        b = bytearray(good[:rng.integers(1, len(good))] if k % 4 == 0 else good)
        for _ in range(rng.integers(1, 5)):
            b[rng.integers(0, min(330, len(b)))] = rng.integers(0, 256)
        if any(c in bytes(b).upper() for c in (b"HFYU", b"FFV", b"MJPG")):
            continue
        p = tmp_path / "x.avi"
        p.write_bytes(b)
        try:
            with open_recording(p) as r:
                assert r.raw(r.n - 1).shape[:2] == (r.height, r.width)
                opened += 1
        except RecordingError:
            pass
    assert opened > 15


@pytest.mark.parametrize("codec, exact", [("HFYU", True), ("FFV1", True), ("FFVH", True), ("MJPG", False)])
def test_compressed_kinds(tmp_path, codec, exact):
    a = scene(9, 3, 64, 48).astype(np.uint8)
    v = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*codec), 30, (64, 48))
    if not v.isOpened():
        pytest.skip(f"OpenCV cannot write {codec} here")
    for f in a:
        v.write(f[..., ::-1])
    v.release()
    r = open_recording(tmp_path / "a.avi")
    most = 0.01 if codec == "HFYU" else 5  # (OpenCV halves the colour when it writes the others)
    assert r.n == 9 and r.colour and np.abs(r.raw(4).astype(int) - a[4]).mean() < most
    assert any("compressed with loss" in x for x in r.notes) != exact

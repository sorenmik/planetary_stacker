"""A folder read as a night: made-up recordings as the imager writes them, foreign ones, broken ones."""
import json
import math
import os
import shutil
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from planetary_imager.capture.frame_log import FrameLog
from planetary_imager.capture.naming import winjupos_stem, write_sidecar
from planetary_imager.hardware.camera import Roi
from planetary_imager.imaging.ser import SerWriter

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.night import judge
from planetary_stacker.night.items import BROKEN, CLOUDS, CUT, DROPPED, FEW, FOCUS, OVER, PARTLY, TIMES
from planetary_stacker.night.quick import filter_in, read_item, stem_of
from planetary_stacker.night.scan import height_of, scan_folder
from planetary_stacker.night.watch import _being_written

T0 = datetime(2026, 12, 26, 21, 39, tzinfo=timezone.utc).timestamp()
SITE = (50.0, 10.0)  # made up


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds")


def record(folder: Path, t: float, seconds: float = 120.0, frames: int = 400, target: str = "Jupiter", tag: str = "",
           bayer: str = "RGGB",
           size: tuple[int, int] = (24, 32), sharp=0.01, level=100.0, name: str = "", txt: bool = True, log: bool = True,
           xy=(16.0, 12.0), disk: int = 120,
           **more) -> Path:
    """One recording as the imager leaves it: .ser with frame times, .csv and .txt. more: further lines of the .txt."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name or winjupos_stem(target, t + seconds / 2, tag)}.ser"
    times = np.linspace(t, t + seconds, frames)
    frame = np.full(size, 60, np.uint8)
    frame[8:16, 10:22] = disk
    rows = FrameLog(path.with_suffix(".csv")) if log else None
    with SerWriter(path, size[1], size[0], bayer, 8, instrument="ZWO ASI462MC" if bayer != "MONO" else "ZWO ASI290MM",
                   telescope="C11") as w:
        for k, u in enumerate(times):
            w.write(frame, u)
            if rows is not None:
                at = k / frames
                values = (sharp(at) if callable(sharp) else sharp, *(xy(at) if callable(xy) else xy), level(at)
                          if callable(level) else level)
                rows.add(u, values, Roi(0, 0, size[1], size[0], 1))
    if rows is not None:
        rows.close()
    if txt:
        lines = {"Camera": "ZWO ASI462MC" if bayer != "MONO" else "ZWO ASI290MM", "Target": target, "Object": target.lower(),
                 "Frames": frames,
                 "Dropped": 0, "Start_UTC": iso(t), "Mid_UTC": iso(t + seconds / 2), "End_UTC": iso(t + seconds),
                 "Exposure_ms": 5.0,
                 "Gain": 250, "Sensor": "mono" if bayer == "MONO" else "colour", "Bayer": bayer if bayer != "MONO" else "-",
                 "Telescope": "C11", "Software": "Planetary Imager 0.1.1", **more}
        write_sidecar(path.with_suffix(".txt"), {k: v for k, v in lines.items() if v is not None})
    return path


def sequence(folder: Path, n: int = 36, step: float = 240.0, t: float = T0, **more) -> list[Path]:
    return [record(folder, t + k * step, Sequence=f"{k + 1}/{n}", SequenceStart_UTC=iso(t), SequenceInterval_s=f"{step:g}",
                   Seeing_arcsec=f"{1.5 - 0.4 * math.exp(-((k - 10) / 5) ** 2):.2f}", **more) for k in range(n)]


def mosaic(folder: Path, t: float, cloudy: int | None = None, count: int = 17) -> Path:
    """The imager's tiles.json with its recordings; the cloudy tile was taken again at the end."""
    tiles = []
    for k in range(count):
        row, col = divmod(k, 4)
        more = {"MosaicTile": f"{k + 1}/{count}", "tag": f"mosaic-r{row:02d}c{col:02d}", "target": "Moon", "frames": 60,
                "seconds": 20}
        path = record(folder, t + 60 * k, **more)
        tiles.append({"index": k, "row": row, "col": col, "x": 100.0 * col, "y": 90.0 * row, "status": "done",
                      "mx": 100.0 * col + 1,
                      "my": 90.0 * row - 1, "score": 0.9, "file": f"D:\\captures\\Moon\\{path.name}", "rotation_deg": 0.0,
                      "clear": 1.0})
        if k == cloudy:
            again = record(folder, t + 60 * count + 600, **more)
            tiles[-1]["file"] = f"D:\\captures\\Moon\\{again.name}"
    out = folder / f"mosaic-{datetime.fromtimestamp(t - 30, timezone.utc):%Y%m%d-%H%M%S}-tiles.json"
    out.write_text(json.dumps({"started_utc": t - 30, "arcsec_per_px": 0.4, "tile_w": 32, "tile_h": 24, "tiles": tiles}))
    return out


def names(items) -> list[str]:
    return [i.path.name for i in items]


# --- what belongs together ----------------------------------------------------------------------------------------------------


def test_the_imagers_folder_with_everything_in_it(tmp_path):
    sequence(tmp_path / "Jupiter/2026-12-26")
    moon = tmp_path / "Moon/2026-12-26"
    mosaic(moon, T0 - 9000, cloudy=6)
    record(moon, T0 - 6900, 5, 50, "Moon", "flat", Kind="flat", MadeFor="2026-12-26-1909_1-Moon.ser", log=False)
    record(moon, T0 - 6800, 5, 50, "Moon", "dark", Kind="dark", log=False)
    n = scan_folder(tmp_path)
    assert len(n.recordings) == 36 + 18 + 2 and len(n.lights) == 54 and [i.kind for i in n.calibration] == ["flat", "dark"]
    assert list(n.objects()) == ["moon", "jupiter"] and len(n.nights) == 1 and n.nights[0].label == "2026-12-26"
    [s] = n.sequences
    assert len(s.items) == 36 and s.interval_s == 240 and s.planned == 36 and s.id
    [m] = n.mosaics
    assert len(m.tiles) == 17 and not m.missing and m.scale == 0.4
    seventh = m.tiles[6]
    assert len(seventh.items) == 2 and seventh.best is seventh.items[1] and (seventh.x, seventh.y) == (201.0, 89.0)
    j = n.objects()["jupiter"][0]
    assert j.name == f"Jupiter/2026-12-26/{j.path.name}" and j.target == "Jupiter" and j.frames == 400 and j.shape == (24, 32)
    assert j.start == pytest.approx(T0, abs=0.01) and j.mid == pytest.approx(T0 + 60, abs=0.01)
    assert j.seconds == pytest.approx(120, abs=0.01)
    assert j.seeing == pytest.approx(1.49, abs=0.02) and j.meta.source("seeing") == "imager" and not j.problems
    assert j.height is None
    assert len(j.curve.t) == 60 and j.curve.median == pytest.approx(0.01) and j.size > 400 * 24 * 32


def test_a_cut_capture_is_one_capture_and_no_sequence(tmp_path):
    for k in range(5):
        record(tmp_path, T0 + k * 120.05, 120, Segment=k + 1, SegmentLength_s=120)
    record(tmp_path, T0 + 1200, 60, Segment=1, SegmentLength_s=120)  # another one, not cut
    n = scan_folder(tmp_path)
    assert [len(c.items) for c in n.captures] == [5] and not n.sequences


def test_a_sequence_of_cut_captures_is_both(tmp_path):
    for k in range(3):
        for part in range(2):
            record(tmp_path, T0 + k * 600 + part * 120.05, 120, Segment=part + 1, SegmentLength_s=120, Sequence=f"{k + 1}/∞",
                   SequenceStart_UTC=iso(T0))
    n = scan_folder(tmp_path)
    assert [len(c.items) for c in n.captures] == [2, 2, 2] and len(n.sequences) == 1 and len(n.sequences[0].items) == 6
    assert n.sequences[0].interval_s == pytest.approx(600, abs=1) and n.sequences[0].planned is None


@pytest.mark.parametrize("order, sets", [("RGBRGB", ["RGB", "RGB"]), ("RRRGGGBBB", ["RGB"]), ("RGBBGR", ["RGB", "RGB"]),
                                         ("LRGBLRGB", ["LRGB", "LRGB"]), ("RGBRG", ["RGB", "RG"]), ("GGGG", [])])
def test_filters_taken_in_turn(tmp_path, order, sets):
    for k, f in enumerate(order):
        record(tmp_path, T0 + 100 * k, 90, target="Mars", tag=f, bayer="MONO", Filter=f)
    n = scan_folder(tmp_path)
    assert [sorted(s.by_filter) for s in n.filter_sets] == [sorted(s) for s in sets]
    assert sum(len(s.items) for s in n.filter_sets) == (len(order) if sets else 0)
    assert all(s.colour == ({"R", "G", "B"} <= set(s.by_filter)) for s in n.filter_sets)


def test_an_hour_between_the_filters_is_no_set(tmp_path):
    for k, f in enumerate("RGB"):
        record(tmp_path, T0 + 3600 * k, 90, target="Mars", tag=f, bayer="MONO", Filter=f)
    assert not scan_folder(tmp_path).filter_sets


def test_recordings_of_another_program_with_even_steps(tmp_path):
    steps = [0, 62, 123, 184, 246, 370, 431]  # (one is missing)
    for s in steps:
        record(tmp_path / "Jupiter evening", T0 + s, 60, txt=False, log=False, name=f"capture_{s:04d}")
    record(tmp_path / "Jupiter evening", T0 + 9000, 60, txt=False, log=False, name="later")
    [s] = scan_folder(tmp_path).sequences
    assert len(s.items) == 7 and s.interval_s == pytest.approx(61.5, abs=1) and s.id == "" and s.items[0].object == "jupiter"


def test_record_pressed_again_and_again(tmp_path):
    """The imager calls each of them "1 of 1", and each has a start of its own."""
    for k in range(5):
        t = T0 + 240 * k + (k % 2)
        record(tmp_path, t, 60, Sequence="1/1", SequenceStart_UTC=iso(t))
    [s] = scan_folder(tmp_path).sequences
    assert len(s.items) == 5 and s.interval_s == pytest.approx(240, abs=2) and not s.id


def test_uneven_recordings_are_no_sequence(tmp_path):
    for s in (0, 100, 420, 530, 1100, 1190):
        record(tmp_path, T0 + s, 60)
    assert not scan_folder(tmp_path).sequences


def test_a_mosaic_that_was_broken_off(tmp_path):
    mosaic(tmp_path, T0).unlink()
    [m] = scan_folder(tmp_path).mosaics
    assert m.file is None and len(m.tiles) == 17 and (m.tiles[5].index, m.tiles[5].row, m.tiles[5].col) == (5, 1, 1)


def test_two_mosaics_in_one_night(tmp_path):
    mosaic(tmp_path, T0, cloudy=2)
    mosaic(tmp_path, T0 + 5400, cloudy=3)
    a, b = scan_folder(tmp_path).mosaics
    assert len(a.items) == len(b.items) == 18 and len(a.tiles[2].items) == 2 and len(b.tiles[3].items) == 2


def test_a_damaged_list_of_tiles(tmp_path):
    mosaic(tmp_path, T0).write_text('{"tiles": [{"index"')
    n = scan_folder(tmp_path)
    assert "tiles.json" in n.notes[0] and len(n.mosaics) == 1 and n.mosaics[0].file is None
    # in plain words, once, and without Python's own ("Expecting ',' delimiter: line 1 column 20")
    assert len(n.notes) == 1 and "is damaged" in n.notes[0] and "Expecting" not in n.notes[0] and "column" not in n.notes[0]


def test_nights_are_split_at_long_breaks(tmp_path):
    for t in (T0, T0 + 3 * 3600, T0 + 20 * 3600, T0 + 21 * 3600):
        record(tmp_path, t)
    n = scan_folder(tmp_path)
    assert [(s.label, len(s.items)) for s in n.nights] == [("2026-12-26", 2), ("2026-12-27", 2)]


def test_the_day_is_a_night_of_its_own(tmp_path):
    """The Sun's, however short the break to the evening is. Its flat goes with it, and so does a file that does not say what it shows."""
    # (the path must not have "sun" in it: that would say what is in the files)
    noon = T0 - 9 * 3600
    record(tmp_path, noon - 4 * 3600)  # Jupiter in the morning: with the evening's it would be one night through the Sun's
    for t in (noon, noon + 4 * 3600):
        record(tmp_path, t, target="Sun")
    record(tmp_path, noon + 300, 5, 50, "Sun", "flat", Kind="flat", log=False)
    record(tmp_path, noon + 600, name="capture1", target="", txt=False, log=False)
    record(tmp_path, T0)
    record(tmp_path, T0 + 600, name="capture2", target="", txt=False, log=False)
    n = scan_folder(tmp_path)
    assert [(s.title, len(s.items)) for s in n.nights] == [("2026-12-26", 1), ("2026-12-26 · Sun", 4), ("2026-12-26", 2)]
    assert [i.path.stem for i in n.nights[1].items if not i.object] == ["capture1"]
    assert [i.path.stem for i in n.nights[2].items if not i.object] == ["capture2"]


def test_a_day_without_an_evening(tmp_path):
    record(tmp_path, T0, target="Sun")
    record(tmp_path, T0 + 3600, name="capture", target="", txt=False, log=False)
    assert [(s.sun, len(s.items)) for s in scan_folder(tmp_path).nights] == [(True, 2)]


# --- names --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stem, want", [("Jup_213045_R", "R"), ("2026-12-26-2139_5-Mars-IR685", "IR"), ("Mars-ch4", "CH4"),
                                        ("a_b_c", None),
                                        ("2026-12-26-2139_5-Venus", None), ("20_36_08_UV_IR-cut_L_Export", "L"),
                                        ("Sun_Ha", "Ha"),
                                        ("halpha-1", "Ha"), ("Mars_610_2", None), ("Moon UV-IR-cut", "L")])
def test_filters_in_file_names(stem, want):
    assert filter_in(stem) == want


def test_one_night_of_the_imager_tells_its_object_by_the_folder_above(tmp_path):
    record(tmp_path / "Saturn/2026-12-26", T0, txt=False, log=False, name="x1")
    assert scan_folder(tmp_path / "Saturn/2026-12-26").recordings[0].object == "saturn"


def test_an_unknown_object_is_called_after_its_folder(tmp_path):
    record(tmp_path / "Comet", T0, txt=False, log=False, name="x1")
    i = scan_folder(tmp_path).recordings[0]
    assert i.object is None and i.target == "Comet" and i.usable


# --- the same facts as when it is stacked -------------------------------------------------------------------------------------


def test_the_quick_reader_and_the_real_one_agree(tmp_path):
    from planetary_stacker.io.recording import open_recording
    p = record(tmp_path, T0, ClockError_s="+5.361", Seeing_arcsec=1.2, ImageScale_arcsec_px=0.08, Temperature_C=-3.5)
    q = record(tmp_path, T0 + 500, target="Mars", tag="R", bayer="MONO", txt=False)
    for path in (p, q):
        i = read_item(path, path.name)
        with open_recording(path) as rec:
            both = {k for k in rec.meta if k not in ("bits",)}
            assert {k: i.meta[k] for k in both} == {k: rec.meta[k] for k in both}
            assert (i.frames, i.shape) == (rec.n, (rec.height, rec.width))
    assert read_item(p, "p").start == pytest.approx(T0 - 5.361, abs=0.01)  # (taken out once)


# --- problems -----------------------------------------------------------------------------------------------------------------


def kinds(i) -> set[str]:
    return {p.kind for p in i.problems}


def test_problems_are_named(tmp_path):
    good = [record(tmp_path, T0 + 240 * k) for k in range(6)]
    passing = record(tmp_path, T0 + 1440, level=lambda at: 30.0 if at > 0.7 else 100.0)
    hazy = record(tmp_path, T0 + 1680, level=40.0)
    blurred = record(tmp_path, T0 + 1920, sharp=0.003)
    white = record(tmp_path, T0 + 2160, level=140.0, disk=255, Exposure_ms=50)
    gone = record(tmp_path, T0 + 2400, xy=lambda at: (None, None) if at > 0.8 else (16.0, 12.0))
    few = record(tmp_path, T0 + 2640, frames=40)
    slow = record(tmp_path, T0 + 2880, Dropped=300)
    n = scan_folder(tmp_path)
    of = {i.path: i for i in n.recordings}
    assert all(not of[p].problems for p in good)
    assert [kinds(of[p]) for p in (passing, hazy, blurred, white, gone, few, slow)] == [{CLOUDS}, {CLOUDS}, {FOCUS}, {OVER},
                                                                                        {CUT}, {FEW}, {DROPPED}]
    assert "30 % of the recording" in of[passing].problems[0] and "40 % as bright" in of[hazy].problems[0]
    assert "of the disk is over-exposed" in of[white].problems[0]
    order = judge.rank(n.recordings)
    assert set(order[:7]) == {of[p] for p in [*good, slow]} and order[-1] is of[blurred]
    # the comparison is made anew each time, not added up
    again = scan_folder(tmp_path, previous=n)
    assert [i.problems for i in again.recordings] == [i.problems for i in n.recordings]
    assert kinds(again.recordings[7]) == {CLOUDS}


def test_a_planet_that_was_away_and_cut_off(tmp_path):
    """Both are told, each as a share of the whole recording."""
    p = record(tmp_path, T0, ImageScale_arcsec_px=4.0,
               xy=lambda at: (None, None) if at < 0.25 else (2.0, 12.0) if at < 0.5 else (16.0, 12.0))
    [i] = scan_folder(tmp_path).recordings
    assert i.path == p and kinds(i) == {CUT} and len(i.problems) == 2 and i.clear == pytest.approx(0.5, abs=0.02)
    assert "not seen, for 25 %" in i.problems[0] and "left edge of the picture for 25 % of the recording" in i.problems[1]


def test_white_is_seen_where_the_planet_is(tmp_path):
    """The log only has the mean of a box with sky in it: the pixels tell. A frame without the planet has none that are lit."""
    gone = record(tmp_path, T0, level=lambda at: 140.0 if at > 0.7 else 5.0, disk=255,
                  xy=lambda at: (16.0, 12.0) if at > 0.7 else (None, None))
    bright = record(tmp_path, T0 + 240, level=140.0, disk=240)
    moon = record(tmp_path, T0 + 480, level=140.0, disk=255, target="Moon", xy=(None, None))
    of = {i.path: i for i in scan_folder(tmp_path).recordings}
    assert kinds(of[gone]) == {CUT, OVER} and not of[bright].problems
    assert "of the surface is over-exposed" in of[moon].problems[0]


def test_focus_lost_for_a_part_of_a_recording(tmp_path):
    """The sharp part can be used: it is told, and the recording is not thrown out like one that is blurred all the time."""
    rng = np.random.default_rng(2)
    air = lambda at: float(np.exp(0.5 * rng.standard_normal()))  # noqa: E731
    good = [record(tmp_path, T0 + 240 * k, sharp=lambda at: 0.03 * air(at)) for k in range(3)]
    late = record(tmp_path, T0 + 720, sharp=lambda at: (0.03 if at < 0.4 else 0.007) * air(at))
    early = record(tmp_path, T0 + 960, sharp=lambda at: (0.007 if at < 0.2 else 0.03) * air(at))
    moon = record(tmp_path, T0 + 1200, target="Moon", xy=(None, None), sharp=lambda at: 0.03 if at < 0.4 else 0.007)
    n = scan_folder(tmp_path)
    of = {i.path: i for i in n.recordings}
    assert all(not of[p].problems for p in [*good, moon])
    assert kinds(of[late]) == kinds(of[early]) == {PARTLY}
    assert "from 48 s after the start on" in of[late].problems[0] and "until 24 s after the start" in of[early].problems[0]
    assert len(judge.worth_adding([of[p] for p in [*good, late, early]])) == 5


def test_a_short_problem_does_not_throw_a_recording_out(tmp_path):
    """The frames with the problem are left out of its stack anyway: what counts is how many are left."""
    more = {"ImageScale_arcsec_px": 4.0}  # (Jupiter: radius some 5 px)
    good = [record(tmp_path, T0 + 240 * k, **more) for k in range(3)]
    gone, sky = (None, None), lambda at: 30.0 if at > 0.7 else 100.0  # (an empty picture is dark, and that is no cloud)
    left = record(tmp_path, T0 + 720, level=sky, xy=lambda at: gone if at > 0.7 else (16.0, 12.0), **more)
    cut = record(tmp_path, T0 + 960, xy=lambda at: (2.0, 12.0) if at < 0.5 else (16.0, 12.0), **more)
    passing = record(tmp_path, T0 + 1200, level=sky, **more)
    mostly = record(tmp_path, T0 + 1440, xy=lambda at: (2.0, 12.0) if at < 0.8 else (16.0, 12.0), **more)
    hazy = record(tmp_path, T0 + 1680, level=40.0, **more)
    n = scan_folder(tmp_path)
    of = {i.path: i for i in n.recordings}
    assert [kinds(of[p]) for p in (left, cut, passing, mostly, hazy)] == [{CUT}, {CUT}, {CLOUDS}, {CUT}, {CLOUDS}]
    assert [round(of[p].clear, 1) for p in (*good, left, cut, passing, mostly, hazy)] == [1, 1, 1, 0.7, 0.5, 0.7, 0.2, 0]
    assert {i.path for i in judge.worth_adding(n.recordings)} == {*good, left, cut, passing}


def test_the_moon_may_have_left_the_picture(tmp_path):
    """The imager writes no place for the Moon: a dark spell may be clouds, or the sky beside it."""
    p = record(tmp_path, T0, target="Moon", xy=(None, None), level=lambda at: 30.0 if at > 0.6 else 100.0)
    i = read_and_judge(tmp_path, p)
    assert i.problems[0].startswith("Clouds, or the Moon left the picture: 40 %") and round(i.clear, 1) == 0.6


def test_bad_seeing_is_not_called_out_of_focus(tmp_path):
    for k in range(5):
        record(tmp_path, T0 + 240 * k, sharp=0.003 if k == 2 else 0.01, Seeing_arcsec=2.4 if k == 2 else 1.2)
    n = scan_folder(tmp_path)
    assert not any(i.problems for i in n.recordings) and judge.rank(n.recordings)[-1] is n.recordings[2]


def test_a_planet_at_the_edge(tmp_path):
    p = record(tmp_path, T0, ImageScale_arcsec_px=2.0, xy=(6.0, 12.0))  # (Jupiter: radius some 11 px)
    assert "at the left edge of the picture all the time" in read_and_judge(tmp_path, p).problems[0]
    q = record(tmp_path, T0 + 500, ImageScale_arcsec_px=2.0, xy=lambda at: (16.0, 12.0) if at < 0.6 else (28.0, 12.0))
    assert "at the right edge of the picture for 40 % of" in read_and_judge(tmp_path, q).problems[0]


@pytest.mark.parametrize("north, sides", [(0.0, "left and right edges"), (90.0, ""), (None, "")])
def test_saturns_rings_reach_over_the_edge(tmp_path, north, sides):
    """The globe is well inside. The rings lie across the picture, or along it, or nobody knows how."""
    more = {} if north is None else {"NorthAtStart_deg": north, "NorthAtEnd_deg": north, "NorthFrom": "set by hand"}
    p = record(tmp_path, T0, target="Saturn", size=(60, 30), xy=(15.0, 30.0), ImageScale_arcsec_px=1.0, **more)
    i = read_and_judge(tmp_path, p)
    assert [sides in t for t in i.problems] == ([True] if sides else [])


def test_the_imager_says_in_which_frames_the_planet_is_cut_off(tmp_path):
    """Its word counts, not what the image scale and the place make likely."""
    def with_cut(t, column, **more):
        p = record(tmp_path, t, frames=400, log=False, **more)
        rows = [f"{k + 1},{iso(t + 0.3 * k)},{0.3 * k:.1f},0.01,16,12,100,0,0,{column(k)}" for k in range(400)]
        p.with_suffix(".csv").write_text("\n".join(["frame,utc,t_s,sharpness,x,y,level,roi_x,roi_y,cut", *rows]))
        return read_and_judge(tmp_path, p)
    i = with_cut(T0, lambda k: "left+top" if k < 240 else "no")  # (without an image scale)
    assert "cut off at the left and top edges of the picture for 60 %" in i.problems[0] and i.clear == pytest.approx(0.4)
    i = with_cut(T0 + 900, lambda k: "no", ImageScale_arcsec_px=0.5)  # (too large for the picture, says a wrong scale)
    assert not i.problems and i.clear == 1
    i = with_cut(T0 + 1800, lambda k: "no" if k < 200 else "?", ImageScale_arcsec_px=0.5)  # (where it does not say, the scale does)
    assert i.clear == pytest.approx(0.5)


def read_and_judge(folder, path):
    return next(i for i in scan_folder(folder).recordings if i.path == path)


def test_a_name_that_does_not_fit_the_times(tmp_path):
    p = record(tmp_path, T0, name="2026-12-26-2200_0-Jupiter", txt=False)
    q = record(tmp_path, T0 + 600, name="2026-12-26-2251_0-Jupiter", txt=False)  # local time
    n = scan_folder(tmp_path)
    assert kinds(n.find(p)) == {TIMES} and not n.find(q).problems and n.find(q).notes


def test_broken_and_cut_off_files(tmp_path):
    ok = record(tmp_path, T0)
    (tmp_path / "text.ser").write_bytes(b"this is not a video" * 100)
    (tmp_path / "empty.ser").write_bytes(b"")
    os.utime(tmp_path / "empty.ser", (T0, T0))
    os.utime(tmp_path / "text.ser", (T0, T0))
    cut = tmp_path / "cut.ser"
    cut.write_bytes(ok.read_bytes()[:178 + 100 * 24 * 32 + 50])
    os.utime(cut, (T0, T0))
    n = scan_folder(tmp_path)
    of = {i.path.name: i for i in n.recordings}
    assert not of["text.ser"].usable and not of["empty.ser"].usable and kinds(of["text.ser"]) == {BROKEN}
    assert of["cut.ser"].usable and of["cut.ser"].frames == 100 and "100" in of["cut.ser"].problems[0]
    assert ok.name in of and of[ok.name].usable


def test_a_recording_that_was_broken_off(tmp_path):
    p = record(tmp_path, T0, txt=False, log=False)
    raw = bytearray(p.read_bytes()[:178 + 250 * 24 * 32 + 11])
    raw[38:42] = struct.pack("<i", 249)  # the imager brings the number up to date every second
    p.unlink()
    part = tmp_path / ".recording-123.ser.part"
    part.write_bytes(raw)
    n = scan_folder(tmp_path)
    assert n.now == [part] and not n.recordings  # (written a moment ago: perhaps it is being recorded)
    os.utime(part, (time.time() - 600,) * 2)
    [i] = scan_folder(tmp_path).recordings
    assert i.usable and i.frames in (249, 250) and "broken off" in i.problems[0] and "Not known: its exposure" in i.problems[0]


def test_a_broken_off_recording_with_its_settings_and_times(tmp_path):
    p = record(tmp_path, T0, seconds=100.0, frames=401)
    raw = bytearray(p.read_bytes()[:178 + 401 * 24 * 32])
    raw[38:42] = struct.pack("<i", 393)
    part = tmp_path / ".recording-123.ser.part"
    part.write_bytes(raw)
    part.with_suffix(".txt").write_text("Camera=ZWO ASI462MC\nTarget=Jupiter\nExposure_ms=5\nGain=250\n"
                                        "Software=Planetary Imager 0.1.1\nUnfinished=True\n")
    lines = p.with_suffix(".csv").read_text().splitlines(keepends=True)
    (tmp_path / ".recording-123.csv.part").write_text("".join(lines[:394]) + lines[394][:20])
    for f in (p, p.with_suffix(".txt"), p.with_suffix(".csv")):
        f.unlink()
    os.utime(part, (time.time() - 600,) * 2)
    [i] = scan_folder(tmp_path).recordings
    assert i.frames == 401 and i.start == pytest.approx(T0, abs=0.01) and i.end == pytest.approx(T0 + 100, abs=0.05)
    assert "broken off" in i.problems[0] and "Not known" not in i.problems[0] and i.meta.get_value("gain") == 250


def test_the_imagers_second_name_for_a_growing_file(tmp_path):
    """Beside a file left behind from the same second the imager's file is called .recording-123.ser_1.part."""
    p = record(tmp_path, T0, txt=False, log=False)
    raw = p.read_bytes()[:178 + 250 * 24 * 32 + 11]
    p.unlink()
    part = tmp_path / ".recording-123.ser_1.part"
    part.write_bytes(raw)
    assert scan_folder(tmp_path).now == [part] and list(_being_written(tmp_path)) == [part]
    os.utime(part, (time.time() - 600,) * 2)
    [i] = scan_folder(tmp_path).recordings
    assert i.usable and "broken off" in i.problems[0] and stem_of(part) == ".recording-123"


# --- heights ------------------------------------------------------------------------------------------------------------------


def test_heights_when_the_site_is_known(tmp_path):
    sequence(tmp_path, 3)
    n = scan_folder(tmp_path, site=SITE)
    assert all(i.height == pytest.approx(height_of("jupiter", i.mid, SITE)) for i in n.recordings)
    assert 0 < n.recordings[0].height < 90
    south = scan_folder(tmp_path, previous=n, site=(-50.0, 190.0))
    assert south.recordings[0].height < 0 and "below the horizon" in south.recordings[0].problems[0]
    assert scan_folder(tmp_path, previous=south).recordings[0].height is None


# --- reading again ------------------------------------------------------------------------------------------------------------


def test_only_what_changed_is_read_again(tmp_path, monkeypatch):
    from planetary_stacker.night import scan
    paths = sequence(tmp_path, 5)
    n = scan_folder(tmp_path)
    read = []
    monkeypatch.setattr(scan, "read_item", lambda p, *a: read.append(p) or read_item(p, *a))
    write_sidecar(paths[1].with_suffix(".txt"), {"Camera": "x", "Exposure_ms": 5, "Mid_UTC": iso(T0), "Seeing_arcsec": 0.77})
    paths[4].unlink()
    new = record(tmp_path, T0 + 3000)
    m = scan_folder(tmp_path, previous=n)
    assert sorted(read) == sorted([paths[1], new]) and m.find(paths[1]).seeing == 0.77 and m.find(paths[4]) is None
    assert len(m.recordings) == 5


def test_files_that_change_while_they_are_read(tmp_path, monkeypatch):
    from planetary_stacker.night import scan
    grows, goes, stays = (record(tmp_path, T0 + 300 * k) for k in range(3))

    def read(path, *a):
        if path == goes:
            goes.unlink()
        item = read_item(path, *a)
        if path == grows:
            with open(grows, "ab") as f:
                f.write(b"x" * 100)
        return item

    monkeypatch.setattr(scan, "read_item", read)
    n = scan_folder(tmp_path)
    assert names(n.recordings) == [grows.name, stays.name] and "changed while" in n.recordings[0].notes[-1]
    assert not n.recordings[0].stamp
    monkeypatch.setattr(scan, "read_item", read_item)
    assert scan_folder(tmp_path, previous=n).recordings[0].stamp  # read again


def test_a_file_another_program_holds_is_tried_again(tmp_path, monkeypatch):
    from planetary_stacker.night import quick
    record(tmp_path, T0, 60, 30)

    def held(*_):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as m:
        m.setattr(quick, "_Headers", held)
        n = scan_folder(tmp_path)
    assert n.recordings[0].has(BROKEN) and "another program" in n.recordings[0].problems[0]
    n = scan_folder(tmp_path, previous=n)
    assert n.recordings[0].frames == 30 and not n.recordings[0].has(BROKEN)


def test_a_copy_that_is_not_whole_yet_is_left_out(tmp_path):
    data = record(tmp_path / "a", T0, 60, 30).read_bytes()
    zeros = bytes(len(data) - 9000)
    for name, part in (("begun.ser", data[:100]), ("half.ser", data[:9000]), ("full size.ser", data[:9000] + zeros),
                       ("whole.ser", data)):
        (tmp_path / name).write_bytes(part)
    n = scan_folder(tmp_path)
    assert sorted(p.name for p in n.now) == ["begun.ser", "full size.ser", "half.ser"] and len(n.recordings) == 2
    for p in n.now:  # nobody has written to them for a while
        os.utime(p, (time.time() - 600,) * 2)
    n = scan_folder(tmp_path)
    assert not n.now and len(n.recordings) == 5


def test_a_date_in_the_future_is_not_growing(tmp_path):
    """The clock of the computer that recorded was ahead: its files must not wait until this one's clock has caught up."""
    data = record(tmp_path / "a", T0, 60, 30).read_bytes()
    for name, part in (("film.avi", b"RIFF" + bytes(2000)), ("half.ser", data[:9000]), (".recording-7.ser.part", data)):
        (tmp_path / name).write_bytes(part)
        os.utime(tmp_path / name, (time.time() + 3 * 3600,) * 2)
    n = scan_folder(tmp_path)
    assert not n.now and len(n.recordings) == 4


def test_recordings_are_only_read(tmp_path):
    sequence(tmp_path, 3)
    mosaic(tmp_path, T0 - 7200)
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*")}
    scan_folder(tmp_path)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*")} == before


def test_stopping_and_a_missing_folder(tmp_path):
    sequence(tmp_path, 3)
    job = Job()
    job.stop()
    with pytest.raises(Stopped):
        scan_folder(tmp_path, job)
    with pytest.raises(NotADirectoryError, match="no folder"):
        scan_folder(tmp_path / "gone")
    assert scan_folder(tmp_path / "a" if (tmp_path / "a").mkdir() else tmp_path / "a").recordings == []


def test_results_are_no_recordings(tmp_path):
    p = record(tmp_path, T0)
    (tmp_path / "stacked").mkdir()
    shutil.copy(p, tmp_path / "stacked/copy.ser")
    assert names(scan_folder(tmp_path).recordings) == [p.name]


@pytest.mark.slow
def test_a_long_night_is_read_quickly(tmp_path):
    """Ten times the recordings are about ten times the work. Only the computing time of this program is compared: how long it takes
    by the clock depends on what else the computer does."""
    p = record(tmp_path / "one", T0, frames=12000, size=(16, 16))
    for count in (30, 300):
        (tmp_path / str(count)).mkdir()
        for k in range(count):
            for end in (".ser", ".csv", ".txt"):
                shutil.copy(p.with_suffix(end), tmp_path / str(count) / f"copy{k:03d}{end}")

    def work(count: int) -> float:
        began = time.process_time()
        n = scan_folder(tmp_path / str(count))
        spent = time.process_time() - began
        print(f"{count} recordings of 12,000 frames: {n.seconds:.1f} s by the clock, {spent:.1f} s of computing")
        assert len(n.recordings) == count
        return spent

    before, many, after = work(30), work(300), work(30)  # (a short measurement is not exact: the longer one of the two counts)
    assert many < 15 * max(before, after)


# --- real recordings ----------------------------------------------------------------------------------------------------------

REAL = Path(__file__).resolve().parents[1] / "training_data"


@pytest.mark.real
@pytest.mark.skipif(not REAL.is_dir(), reason="no training_data/")
def test_the_test_recordings():
    n = scan_folder(REAL)
    [s] = [s for s in n.sequences if "2024-10-29_astrocreation" in s.items[0].name]
    assert len(s.items) == 8 and 60 < s.interval_s < 63 and {i.object for i in s.items} == {"jupiter"}
    assert len(n.sequences) == 1 and not n.filter_sets and not n.mosaics and not n.calibration
    of = {i.name: i for i in n.recordings}
    borodog = [i for k, i in of.items() if "borodog" in k and i.path.suffix == ".ser" and i.object == "jupiter"]
    assert len(borodog) == 2 and all(kinds(i) == {TIMES} for i in borodog)
    unnamed = {i.path.name for i in n.recordings if i.object is None}  # nothing in these says what they show (it is the Moon)
    assert unnamed <= {"8bit_mono.ser", "16bit_mono.ser"}
    assert {i.object for i in n.recordings} - {None} == {"jupiter", "saturn", "mars", "moon", "sun"}
    assert all(i.usable for i in n.recordings)
    assert {i.filter for i in n.recordings if "halpha" in i.name} == {"Ha"}

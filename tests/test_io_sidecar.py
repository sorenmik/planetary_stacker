"""The settings files beside a recording, and the check of the frames' times."""
from datetime import datetime, timezone

import numpy as np
import pytest
from test_io_recording import T0, scene, to8, write_ser

from planetary_stacker.io import sidecar, times
from planetary_stacker.io.parts import Part
from planetary_stacker.io.recording import open_recording
from planetary_stacker.io.times import Said, settle, time_in_name


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc).timestamp()


IMAGER = """Camera=ZWO ASI585MC
Target=Jupiter west
Object=jupiter
Frames=6
Dropped=3
Duration_s=0.10
FPS=50.00
Start_UTC=2024-10-29T06:21:08.500+00:00
Mid_UTC=2024-10-29T06:21:08.550+00:00
End_UTC=2024-10-29T06:21:08.600+00:00
Exposure_ms=12.5
Gain=300
ROI=1388,920,24x18 bin2
Sensor=colour
Bayer=RGGB
Debayered=False
PixelSize_um=2.9
Binning=2
FocalLength_mm=6250
ImageScale_arcsec_px=0.19142
LookBack_s=2.50
MountType=altaz
NorthFrom=calibration
Mirrored=True
NorthAtStart_deg=12.50
NorthAtEnd_deg=13.25
Seeing_arcsec=1.20
SeeingBest_arcsec=0.90
StackSNR=88.1
ROIMoves=2
BitDepth=8
Telescope=C11 f=6250mm (2500mm x2.5)
Aperture_mm=280
Software=Planetary Imager 0.4.0
ClockError_s=+5.361
ClockChecked_UTC=2024-10-29T05:00:00+00:00
ClockServer=pool.ntp.org
SequenceStart_UTC=2024-10-29T06:00:00.000+00:00
SequenceInterval_s=120
Sequence=3/∞
MosaicTile=3/17
Segment=2
SegmentLength_s=60
FrameLog=a.csv
offset=10
wb_r=52
wb_b=95
Temperature_C=-3.5
"""
CSV = "frame,utc,t_s,sharpness,x,y,level,roi_x,roi_y\n" + "".join(
    f"{i + 1},2024-10-29T06:21:08.{500 + 20 * i}+00:00,{0.02 * i:.4f},"
    + (",,,," if i == 2 else f"0.01{i},{10 + i}.5,9.0,40.2,") + f"{100 + 2 * i},50\n" for i in range(6))


def recording(tmp_path, name="a.ser", times=True, colour=8, **files):
    p = write_ser(tmp_path / name, to8(scene()), colour, times=[T0 + 0.02 * i for i in range(6)] if times else None)
    for end, text in files.items():
        p.with_suffix("." + end).write_text(text, encoding="utf-8")
    return p


def test_everything_the_imager_wrote(tmp_path):
    r = open_recording(recording(tmp_path, txt=IMAGER, csv=CSV))
    m = r.meta
    want = {"camera": "ZWO ASI585MC", "target": "Jupiter west", "object": "jupiter", "dropped": 3, "exposure_ms": 12.5,
            "gain": 300, "pixel_um": 2.9,
            "binning": 2, "focal_mm": 6250, "scale": 0.19142, "lookback_s": 2.5, "mount": "altaz", "north_from": "calibration",
            "mirrored": True,
            "north_deg": 12.5, "north_end_deg": 13.25, "seeing": 1.2, "seeing_best": 0.9, "stack_snr": 88.1, "roi_moves": 2,
            "aperture_mm": 280,
            "software": "Planetary Imager 0.4.0", "clock_error_s": 5.361, "sequence": "2024-10-29T06:00:00.000+00:00",
            "sequence_index": 3,
            "sequence_interval_s": 120, "mosaic_tile": "3/17", "segment": 2, "segment_length_s": 60, "offset": 10, "wb_r": 52,
            "wb_b": 95,
            "temperature_c": -3.5, "roi": [1388, 920, 24, 18]}
    for k, v in want.items():
        assert m.get_value(k) == v and m.source(k) == "imager", k
    assert "sequence_count" not in m and m.source("mid") == "imager"
    # (the clock was 5.361 s fast, and the imager did not take that out: done here, and never twice)
    assert np.allclose(r.times, [T0 + 0.02 * i - 5.361 for i in range(6)],
                       atol=1e-4) and m.get_value("time_correction_s") == -5.361
    assert any("5.4 s fast" in x for x in r.notes)
    # (a row that is damaged does not move the others)
    p = recording(tmp_path, "b.ser", txt=IMAGER, csv=CSV.replace("0.0200,0.011,11.5,", "0.02"))
    assert np.isnan(open_recording(p).log["x"][1]) and np.array_equal(open_recording(p).log["x"][3:], r.log["x"][3:])
    assert np.isnan(r.log["x"][2]) and r.log["x"][3] == 13.5 and r.log["roi_x"][5] == 110
    assert all(len(v) == 6 for v in r.log.values())


def test_a_simulated_date_may_be_in_the_future(tmp_path):
    later = T0 + 40 * 365.25 * 86400
    p = write_ser(tmp_path / "a.ser", to8(scene()), 8, times=[later + 0.02 * i for i in range(6)])
    assert any("in the future" in x for x in open_recording(p).notes)
    p.with_suffix(".txt").write_text("Camera=ZWO ASI178MC (sim)\nObject=jupiter\nSimulatedDate=yes\n"
                                     f"TimeCorrection_s={later - T0:+.3f}\nSoftware=Planetary Imager 0.2.0\n", encoding="utf-8")
    r = open_recording(p)
    assert r.times[0] == pytest.approx(later, abs=1e-3) and not any("future" in x or "clock" in x for x in r.notes)


def test_times_the_imager_corrected_are_left_alone(tmp_path):
    r = open_recording(recording(tmp_path, txt=IMAGER + "TimeCorrection_s=-5.361\n"))
    assert np.allclose(r.times, [T0 + 0.02 * i for i in range(6)], atol=1e-4) and not any("clock" in x for x in r.notes)
    r = open_recording(recording(tmp_path, txt=IMAGER.replace("+5.361", "not checked")))
    assert np.allclose(r.times, [T0 + 0.02 * i for i in range(6)], atol=1e-4) and "clock_error_s" not in r.meta


def test_north_that_nobody_told(tmp_path):
    m = open_recording(recording(tmp_path, txt=IMAGER.replace("NorthFrom=calibration", "NorthFrom=assumed"))).meta
    assert m.source("north_deg") == m.source("mirrored") == "assumed" and m.get_value("north_from") == "assumed"
    m.put("north_deg", 40.0, "measured")
    assert m.get_value("north_deg") == 40.0


def test_a_meridian_flip_is_not_a_field_that_turns(tmp_path):
    text = IMAGER.replace("NorthAtStart_deg=12.5", "NorthAtStart_deg=10").replace("NorthAtEnd_deg=13.25", "NorthAtEnd_deg=190.5")
    r = open_recording(recording(tmp_path, txt=text.replace("MountType=altaz", "MountType=eq")))
    assert r.meta.get_value("north_end_deg") == 10.5 and any("meridian flip" in x for x in r.notes)
    r = open_recording(recording(tmp_path, txt=text))  # (near the zenith an alt-az mount can turn the field so far)
    assert r.meta.get_value("north_end_deg") == 190.5 and not any("meridian flip" in x for x in r.notes)


def test_parts_before_and_after_a_meridian_flip(tmp_path):
    text = (IMAGER.replace("NorthAtStart_deg=12.50", "NorthAtStart_deg=10").replace("NorthAtEnd_deg=13.25", "NorthAtEnd_deg=190")
            .replace("MountType=altaz", "MountType=eq") + "TurnedOver_s=0.05\n")
    r = open_recording(recording(tmp_path, txt=text))
    assert r.meta.get_value("turned_over_s") == 0.05 and r.meta.get_value("north_deg") == 10
    for a, b, north, turned in ((0, 2, 10, None), (3, 6, 190, None), (1, 5, 10, 0.03)):
        m = Part(r, a, b).meta
        assert m.get_value("north_deg") == m.get_value("north_end_deg") == north and m.source("north_deg") == "imager"
        assert m.get_value("turned_over_s") == (None if turned is None else pytest.approx(turned, abs=1e-4))


def test_older_files_of_the_imager(tmp_path):
    text = ("Camera=ZWO ASI178MC\nTarget=Måne\nFrames=6\nStart_UTC=2024-10-29T06:21:08.500+00:00\n"
            "Mid_UTC=2024-10-29T06:21:08.550+00:00\nEnd_UTC=2024-10-29T06:21:08.600+00:00\nExposure_ms=10.0\nGain=111\n"
            "ROI=1388,920,24x18 bin1\nTelescope=C11 f=6250mm (2500mm x2.5)\n"
            "Software=Planetary Imager 0.1.0\nSequence=1/4\n")
    csv = "frame,utc,t_s,sharpness,x,y,level\n1,2024-10-29T06:21:08.500+00:00,0.0,1,2,3,4\n1,2"
    m = open_recording(recording(tmp_path, txt=text, csv=csv)).meta
    assert m.get_value("focal_mm") == 6250 and m.source("focal_mm") == "imager"
    assert m.get_value("pixel_um") == 2.4 and m.source("pixel_um") == "file"
    assert m.get_value("scale") == pytest.approx(0.0792, abs=1e-4)
    assert m.source("scale") == "file"  # (as good as the weakest part of it)
    assert m.get_value("object") == "moon" and m.get_value("sequence_count") == 4 and "north_deg" not in m


def test_times_from_the_frame_log_when_the_video_lost_them(tmp_path):
    r = open_recording(recording(tmp_path, times=False, txt=IMAGER.replace("+5.361", "0"), csv=CSV))
    assert np.allclose(r.times, [T0 + 0.02 * i for i in range(6)], atol=1e-3) and r.meta.source("mid") == "imager"
    r = open_recording(recording(tmp_path, "b.ser", times=False, txt=IMAGER.replace("+5.361", "0")))
    assert np.allclose(r.times, [T0 + 0.02 * i for i in range(6)], atol=1e-3) and any("spread evenly" in x for x in r.notes)


def test_a_recording_that_was_broken_off(tmp_path):
    p = write_ser(tmp_path / ".recording-1730182868.ser.part", to8(scene()), 8, n=4)
    (tmp_path / ".recording-1730182868.csv.part").write_text(CSV)
    r = open_recording(p)
    assert r.n == 6 and r.log["roi_x"][5] == 110 and np.allclose(r.times, [T0 + 0.02 * i for i in range(6)], atol=1e-3)


def test_the_last_second_is_missing_in_the_frame_log(tmp_path):
    p = write_ser(tmp_path / ".recording-1730182868.ser.part", np.zeros((200, 8, 8), np.uint8), 8, n=150)
    true = T0 + 0.02 * np.arange(200)
    true[60:] += 3  # (a pause does not make the step longer)
    rows = [f"{i + 1},{datetime.fromtimestamp(t, timezone.utc).isoformat(timespec='milliseconds')},{t - T0:.4f},0.01,4,4,100" for i, t in enumerate(true)]
    log, early = tmp_path / ".recording-1730182868.csv.part", tmp_path / ".recording-1730182868.ser.txt"
    log.write_text("\n".join(["frame,utc,t_s,sharpness,x,y,level", *rows[:150], rows[150][:9]]))
    early.write_text("Camera=ZWO ASI585MC\nTarget=Jupiter\nExposure_ms=5\nSoftware=Planetary Imager 0.2.0\nUnfinished=True\n")
    r = open_recording(p)
    assert r.n == 200 and np.allclose(r.times, true, atol=2e-3) and r.meta.source("mid") == "imager"
    assert any("the last 50 of 200 frames are worked out" in x for x in r.notes)
    assert not any("no frame times" in x for x in r.notes)
    log.write_text("\n".join(["frame,utc,t_s,sharpness,x,y,level", *rows[:5]]))  # (too few to show how fast they came)
    r = open_recording(p)
    assert len(r.times) == 200 and any("no frame times" in x for x in r.notes)


def test_strange_text_does_no_harm(tmp_path):
    for text in ("", "hello\nworld", "=\n=\n==", "[x]\n", "Camera=\nExposure_ms=\nMid_UTC=\nROI=a,b\nNorthFrom=\nSequence=x",
                 "\0\0\0", "FireCapture v2\nDate=x\nStart=y",
                 "[cam]\nCapture Area=\nExposure=abc\nPan=\nTimeStamp=never", "[cam]\nCapture Area Size=1\nExposure=0\nBin=x"):
        r = open_recording(recording(tmp_path, txt=text, csv="frame,utc,t_s,x\n1,bad,worse,abc\n"))
        assert r.n == 6 and r.meta.source("mid") in ("file", "imager")
    (tmp_path / "a.txt").write_bytes(bytes(range(256)) * 100)
    assert open_recording(tmp_path / "a.ser").n == 6


FIRECAPTURE = """FireCapture v2.7 BETA Settings
------------------------------------
Observer=Somebody
Location=Somewhere
Scope=Celestron C8 EdgeHD
Camera=ZWO ASI290MM
Filter=IR685
Profile=Jupiter
Diameter=42.97"
FocalLength=6600mm (F/32)
Resolution=0.09"
Filename=a.ser
Date=2021_06_14
Start=23_59_15.579
Mid=00_00_30.579
End=00_01_45.579
Start(UT)=21_59_15.579
Duration=150.000s
Date_format=yyyy_MM_dd
Time_format=HH_mm_ss
LT=UT +2h
Frames captured=12495
File type=SER
Binning=1x1
ROI=664x672
ROI(Offset)=1128x408
FPS (avg.)=83
Shutter=12.00ms
Gain=320 (53%)
Sensor temperature=93.4°F
"""


def test_firecapture(tmp_path):
    p = recording(tmp_path, times=False, colour=0)
    p.with_suffix(".txt").write_bytes(FIRECAPTURE.encode("cp1252"))
    r = open_recording(p)
    m = r.meta
    want = {"camera": "ZWO ASI290MM", "telescope": "Celestron C8 EdgeHD", "filter": "IR", "object": "jupiter",
            "focal_mm": 6600, "exposure_ms": 12, "gain": 320,
            "temperature_c": 34.1, "roi": [1128, 408, 664, 672], "binning": 1, "software": "FireCapture v2.7 BETA"}
    for k, v in want.items():
        assert m.get_value(k) == v and m.source(k) == "capture program", k
    assert m.get_value("scale") == pytest.approx(206.265 * 2.9 / 6600)
    assert r.times[0] == pytest.approx(utc(2021, 6, 14, 21, 59, 15) + 0.579) and r.times[-1] - r.times[0] == pytest.approx(150)
    assert "Somewhere" not in str(m)


def test_firecapture_with_other_formats():
    side = sidecar.parse_settings("FireCapture v2.5 Settings\nDate=140520\nStart=101520.5\nMid=101550\nLT=UT\n"
                                  "Date_format=ddMMyy\nTime_format=HHmmss\nBinning=no\nShutter=12,5ms")
    assert side.when["start"] == pytest.approx(utc(2020, 5, 14, 10, 15, 20) + 0.5) and side.meta.get_value("binning") == 1
    assert side.meta.get_value("exposure_ms") == 12.5
    side = sidecar.parse_settings("FireCapture v2.5 Settings\nDate=140520\nStart=011520\nStart(UT)=231520\nMid=011550\n"
                                  "Date_format=ddMMyy\nTime_format=HHmmss")
    assert side.when["mid"] == utc(2020, 5, 13, 23, 15, 50)
    side = sidecar.parse_settings("FireCapture v2.5 Settings\nDate=140520\nStart=011520\nLT=UT "
                                  "-5:30\nDate_format=ddMMyy\nTime_format=HHmmss")
    assert side.when["start"] == utc(2020, 5, 14, 6, 45, 20)


@pytest.mark.parametrize("date, pattern", [("29Mai21", "ddMMMyy"), ("29 maj 2021", "dd MMM yyyy"), ("2021-mag-29", "yyyy-MMM-dd"),
                                           ("29.5.2021", "d.M.yyyy"), ("29.Mai.21", "dd.MMM.yy")])
def test_firecapture_in_other_languages(date, pattern):
    side = sidecar.parse_settings(f"FireCapture v2.6  Settings\nDate={date}\nStart=9.05.03,250\nLT=UT\nDate_format={pattern}\n"
                                  "Time_format=H.mm.ss")
    assert side.when == {"start": utc(2021, 5, 29, 9, 5, 3) + 0.25} and not side.notes
    # what cannot be read is told
    side = sidecar.parse_settings("FireCapture v2.6  Settings\nDate=29???21\nStart=090503\nLT=UT\nDate_format=ddMMMyy")
    assert not side.when and "29???21" in side.notes[0]


def test_the_names_of_the_months():
    told = [("Mär", 3), ("févr.", 2), ("juin", 6), ("juil.", 7), ("août", 8), ("Dez", 12), ("okt", 10), ("paź", 10), ("ago", 8)]
    assert [sidecar._month_as_number(f"01{name}21") for name, _ in told] == [f"01{k:02d}21" for _, k in told]


def firecapture_times(*lines):
    return sidecar.parse_settings("\n".join(("FireCapture v2.6  Settings", "Date_format=ddMMyy", "Time_format=HHmmss", *lines)))


def test_firecapture_lines_called_ut_count_for_more_than_its_time_zone():
    # (made up after a real file, whose clock was at UT although its "LT" says one hour ahead)
    side = firecapture_times("Date=030419", "Start=201000.500", "Mid=201100.500", "End=201200.500", "Start(UT)=201000.500",
                             "Mid(UT)=201100.500", "End(UT)=201200.500", "LT=UT +1h")
    assert side.when == {"start": utc(2019, 4, 3, 20, 10) + 0.5, "mid": utc(2019, 4, 3, 20, 11) + 0.5,
                         "end": utc(2019, 4, 3, 20, 12) + 0.5}
    assert len(side.notes) == 1 and "contradicts itself" in side.notes[0] and "1 hour ahead of UT" in side.notes[0]
    # nothing to tell when they agree, on both sides of midnight, and far from Greenwich
    side = firecapture_times("Date=040419", "Start=003000", "End=003200", "Start(UT)=233000", "End(UT)=233200", "LT=UT +1h")
    assert side.when == {"start": utc(2019, 4, 3, 23, 30), "end": utc(2019, 4, 3, 23, 32)} and not side.notes
    side = firecapture_times("Date=040419", "Start=005900", "End=010100", "Start(UT)=235900", "End(UT)=000100", "LT=UT +1h")
    assert side.when == {"start": utc(2019, 4, 3, 23, 59), "end": utc(2019, 4, 4, 0, 1)} and not side.notes
    side = firecapture_times("Date=040419", "Start=210000", "Start(UT)=070000", "LT=UT +14h")
    assert side.when == {"start": utc(2019, 4, 4, 7)} and not side.notes
    side = firecapture_times("Date=030419", "Start=200000", "Start(UT)=070000", "LT=UT -11h")
    assert side.when == {"start": utc(2019, 4, 4, 7)} and not side.notes
    # only UT lines, and a zone that says which day it was there
    side = firecapture_times("Date=030419", "Start(UT)=030000", "Mid(UT)=030100", "LT=UT -5h")
    assert side.when == {"start": utc(2019, 4, 4, 3), "mid": utc(2019, 4, 4, 3, 1)}


def test_a_name_that_does_not_fit_the_settings_file():
    side = {"start": T0, "mid": T0 + 30, "end": T0 + 60}
    name = times.NameTime(T0 + 30 + 3600, True, True)
    got = settle(None, 7, Said(side=side, name=name))
    assert got.times[0] == T0 and any("1.0 hours later" in n or "60.0 minutes later" in n for n in got.notes)
    assert len(settle(None, 7, Said(side=side, name=times.NameTime(T0 + 33, True, True))).notes) == 1


SHARPCAP = """[ZWO ASI715MC]
Output Format=SER file (*.ser)
Binning=1
Capture Area=640x480
Pan=1604
Tilt=800
Colour Space=RAW8
Temperature=21.3
Exposure=28.1860ms
Gain=162
Black Level=12
White Bal (R)=50
TimeStamp=2024-10-29T06:21:07.1244739Z
SharpCapVersion=4.1.12345.0
StartCapture=2024-10-29T06:21:08.5000000Z
MidCapture=2024-10-29T06:21:26.0000000Z
EndCapture=2024-10-29T06:21:43.5000000Z
Duration=35.000s
FrameCount=1239
ActualFrameRate=35.3962fps
"""


def test_sharpcap(tmp_path):
    p = recording(tmp_path)
    p.with_name("a.CameraSettings.txt").write_text(SHARPCAP)
    m = open_recording(p).meta
    want = {"camera": "ZWO ASI715MC", "exposure_ms": 28.186, "gain": 162, "offset": 12, "temperature_c": 21.3,
            "roi": [1604, 800, 640, 480], "wb_r": 50,
            "software": "SharpCap 4.1.12345.0"}
    for k, v in want.items():
        assert m.get_value(k) == v and m.source(k) == "capture program", k
    assert m.get_value("pixel_um") == 1.45 and m.source("mid") == "file"
    side = sidecar.parse_settings("[GPCAMMT9M034M]\nCapture Area=640x480\nExposure=221.307\nAnalogue Gain=700\n"
                                  "TimeStamp=2021-08-28T00:19:10.1244739Z")
    assert side.meta.get_value("exposure_ms") == 221.307 and side.meta.get_value("gain") == 700
    assert side.when == {"start": pytest.approx(utc(2021, 8, 28, 0, 19, 10) + 0.124474)}


def test_asiair(tmp_path):
    p = recording(tmp_path, colour=0)
    p.with_name("a.ser.txt").write_text("[ZWO ASI715MC]\nBin = 1\nCapture Area Size = 1280 * 720\nColour Format = "
                                        "RAW8\nExposure = 0.005 Sec\nFlip = None\nGain = 200\n"
                                        "StartX = 1292\nStartY = 736\nTemperature = 32.2 C\nBayer = RG\nDebayer Type = "
                                        "RGGB\nWhite Balance (B) = 80\n"
                                        "White Balance (R) = 55\nDuration=62 Sec\n")
    r = open_recording(p)
    want = {"camera": "ZWO ASI715MC", "exposure_ms": 5, "gain": 200, "temperature_c": 32.2, "roi": [1292, 736, 1280, 720],
            "wb_r": 55, "wb_b": 80}
    for k, v in want.items():
        assert r.meta.get_value(k) == v and r.meta.source(k) == "capture program", k
    assert r.bayer == "RGGB"


# --- times
# ------------------------------------------------------------------------------------------------------------------------------


def test_times_in_names(tmp_path):
    t = time_in_name("2024-10-29-0621_6-Jupiter.ser")
    assert t.winjupos and t.middle and t.t == utc(2024, 10, 29, 6, 21, 39)
    t = time_in_name("Saturn_2024-09-27-001234.avi")
    assert t.t == utc(2024, 9, 27, 0, 12, 34) and not t.winjupos
    assert time_in_name("SUN_IR720_105646_180517.ser").t == utc(2017, 5, 18, 10, 56, 46)
    assert time_in_name(tmp_path / "2024-01-18" / "Moon" / "20_36_08.ser").t == utc(2024, 1, 18, 20, 36, 8)
    for name in ("Jupiter.ser", "2024-13-45-9921_6.ser", "20_36_08.ser", "123456_999999.ser", "12345678901234567890.ser"):
        assert time_in_name(name) is None, name


def even(n=200, dt=0.02):
    return T0 + dt * np.arange(n)


def test_good_times_stay_as_they_are():
    t = even() + np.random.default_rng(1).normal(0, 0.002, 200)
    out = settle(t, 200, Said())
    assert np.array_equal(out.times, t) and not out.notes and (out.source, out.where) == ("file", "frames")


def test_gaps_are_told():
    t = even()
    t[80:] += 3.0
    out = settle(t, 200, Said())
    assert np.array_equal(out.times, t) and "longest pause is 3.0 s after frame 80" in out.notes[0]
    t = even()
    t[::10] += 0.0  # (nothing)
    assert not settle(t, 200, Said()).notes


def test_whole_seconds_are_spread():
    t = even(500)
    out = settle(np.floor(t), 500, Said())
    assert np.abs(out.times - t).max() < 0.03 and np.all(np.diff(out.times) > 0) and "whole seconds" in out.notes[0]
    slow = T0 // 1 + 2.0 * np.arange(20)  # (one every two seconds: nothing is wrong)
    assert not settle(slow, 20, Said()).notes


def test_the_clock_was_set_back():
    t = even()
    bad = t.copy()
    bad[:120] += 40.0
    out = settle(bad, 200, Said())
    assert np.allclose(out.times, t, atol=1e-3) and "set back by 40 s at frame 121" in out.notes[0]


def test_frames_out_of_order():
    t = even()
    bad = t.copy()
    bad[50], bad[120] = t[70], t[60]
    bad[150:152] = bad[151:149:-1]
    out = settle(bad, 200, Said())
    assert np.all(np.diff(out.times) >= 0) and np.abs(out.times - t).max() < 0.05 and "wrong order" in out.notes[0]


@pytest.mark.parametrize("frame, off", [(0, -86400 * 30), (0, 3600), (-1, 3600), (-1, -86400)])
def test_one_wrong_time_at_the_beginning_or_the_end(frame, off):
    """It must not move the middle of the whole recording, nor all the other frames."""
    t = T0 + np.arange(100) * 0.05
    wrong = t.copy()
    wrong[frame] += off
    s = settle(wrong, 100, Said())
    assert np.allclose(s.times, t) and len(s.notes) == 1 and "worked out from its neighbours" in s.notes[0]


def test_missing_and_senseless_times():
    t = even()
    t[:3], t[90:95], t[-4:] = 0.0 - times.EARLIEST, np.nan, np.nan
    out = settle(t, 200, Said())
    assert np.allclose(out.times, even(), atol=1e-4) and "12 of 200" in out.notes[0]
    out = settle(np.full(200, np.nan), 200, Said(start=T0, fps=50))
    assert np.allclose(out.times, even(), atol=1e-4) and out.source == "assumed" and "header" in out.notes[0]
    out = settle(np.full(200, T0), 200, Said(fps=50))
    assert np.allclose(out.times, even(), atol=1e-4) and "same time" in out.notes[0]
    assert np.all(np.diff(settle(np.random.default_rng(1).uniform(-1e12, 1e12, 200), 200, Said(start=T0, fps=50)).times) > 0)


def test_times_that_have_to_be_worked_out():
    name = time_in_name("2024-10-29-0621_6-Jupiter")
    out = settle(None, 101, Said(fps=10, name=name, file_date=T0 + 1e6))
    assert out.times[50] == pytest.approx(name.t) and "name" in out.notes[0]
    assert out.source == "assumed" and out.where == "file's name"
    out = settle(None, 101, Said(exposure_ms=100, file_date=T0))
    assert out.times[-1] == pytest.approx(T0) and out.where == "file's date"
    out = settle(None, 101, Said(file_date=T0))
    assert out.times is None and out.about == T0 and "how many frames" in out.notes[0]
    out = settle(None, 101, Said())
    assert out.times is None and "type the time in" in out.notes[0]
    out = settle(None, 101, Said(side={"mid": T0}, fps=10))
    assert out.times[50] == pytest.approx(T0) and out.source == "assumed"


def test_local_time_becomes_utc():
    out = settle(even() + 7200, 200, Said(start=T0, local=T0 + 7200))
    assert np.allclose(out.times, even()) and "local time" in out.notes[0]
    out = settle(even() - 5 * 3600, 200, Said(side={"start": T0}))
    assert np.allclose(out.times, even()) and "settings file" in out.notes[0]
    assert not settle(even(), 200, Said(start=T0, local=T0 + 7200)).notes


def test_a_name_that_does_not_fit():
    t = even(100, 1.8)
    ok = times.NameTime(t.mean() + 40, True, True)
    assert not settle(t, 100, Said(name=ok)).notes
    out = settle(t, 100, Said(name=times.NameTime(t.mean() + 360, True, True)))
    assert "6.0 minutes later" in out.notes[0] and "frames' times are used" in out.notes[0] and np.array_equal(out.times, t)
    assert "local time" in settle(t, 100, Said(name=times.NameTime(t.mean() + 7205, True, True))).notes[0]
    assert not settle(t, 100, Said(name=times.NameTime(t.mean() + 7205, False, False))).notes


def test_one_frame():
    out = settle(np.array([T0]), 1, Said())
    assert out.times.tolist() == [T0] and not out.notes

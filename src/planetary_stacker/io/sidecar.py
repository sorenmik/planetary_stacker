"""The settings files beside a recording, in the names of model.Meta: what Planetary Imager wrote (.txt and .csv), and those of
FireCapture (.txt), SharpCap (.CameraSettings.txt), ASICap and ASIAIR (.txt, .avi.txt).

The program is told by the text, not by the file's name. The three others do not document their files: they are read as samples
in forums show them, unknown lines are left alone, and a line that cannot be understood is as good as missing. FireCapture's
Location is not read: a result that is passed on must not say where somebody lives.
"""
from __future__ import annotations

import contextlib
import csv
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..model import Meta
from .names import filter_of, object_of
from .times import plausible

LARGEST = 1_000_000  # bytes of a settings file
LARGEST_LOG = 200_000_000
LOG_COLUMNS = ("sharpness", "x", "y", "level", "t_s", "roi_x", "roi_y")


@dataclass
class SideFiles:
    meta: Meta = field(default_factory=Meta)
    program: str | None = None  # "imager" | "FireCapture" | "SharpCap" | "ZWO"
    source: str = "capture program"
    when: dict = field(default_factory=dict)  # "start", "mid", "end": UTC seconds
    fps: float | None = None
    bayer: str | None = None
    log: dict = field(default_factory=dict)  # the columns of the .csv, as long as that is
    utc: np.ndarray | None = None  # its times
    notes: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)

    def log_for(self, n: int) -> dict[str, np.ndarray]:
        """The frame log with one value for each of the n frames in the video (NaN where the log is shorter)."""
        out = {}
        for k, v in self.log.items():
            out[k] = np.full(n, np.nan)
            out[k][:min(n, len(v))] = v[:n]
        return out

    def put(self, name: str, value) -> None:
        if value is not None and not (isinstance(value, float) and not math.isfinite(value)):
            self.meta.put(name, value, self.source)


def _read_text(path: Path) -> str | None:
    try:
        with open(path, "rb") as f:
            b = f.read(LARGEST + 1)
    except OSError:
        return None
    if len(b) > LARGEST or b.count(0) > 0 and not b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return None
    for code in ("utf-16",) if b.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return b.decode(code)
        except UnicodeDecodeError:
            continue
    return None


def candidates(path: Path) -> list[Path]:
    """Where the settings file of a recording may be, the most likely first."""
    return [path.with_suffix(".txt"), path.with_name(path.stem + ".CameraSettings.txt"), path.with_name(path.name + ".txt"),
            path.with_name(path.name + ".CameraSettings.txt")]


def read_side_files(path: str | Path) -> SideFiles | None:
    """What the files beside a recording say, or None when there are none that can be understood."""
    path = Path(path)
    out = None
    for p in candidates(path):
        if p.is_file() and p != path and (text := _read_text(p)) is not None and (out := parse_settings(text)) is not None:
            out.files.append(p)
            break
    # (beside ".recording-….ser.part", which was broken off, lies ".recording-….csv.part")
    log = path.with_name(path.name.replace(".ser", ".csv")) if path.name.lower().endswith(".part") else path.with_suffix(".csv")
    if log.is_file() and (out is None or out.program == "imager"):
        columns, utc = read_frame_log(log)
        if columns:
            out = out or SideFiles(program="imager", source="imager")
            out.log, out.utc = columns, utc
            out.files.append(log)
    return out


def parse_settings(text: str) -> SideFiles | None:
    lines = [s for s in (x.strip() for x in text.splitlines()) if s]
    if not lines:
        return None
    head = lines[0]
    values = {}
    for line in lines:
        k, eq, v = line.partition("=")
        if eq:
            values.setdefault(k.strip(), v.strip())
    if head.startswith("FireCapture"):
        return _firecapture(head, values)
    if values.get("Software", "").startswith("Planetary Imager") or {"Camera", "Exposure_ms", "Mid_UTC"} <= values.keys():
        return _imager(values)
    if m := re.fullmatch(r"\[(.+)\]", head):
        if any(k in values for k in ("Capture Area Size", "Colour Format", "Debayer Type")):
            return _zwo(m[1], values)
        if any(k in values for k in ("Capture Area", "Colour Space", "Output Format", "SharpCapVersion")):
            return _sharpcap(m[1], values)
    return None


# --- reading values -----------------------------------------------------------------------------------------------------------


def _num(text: str | None) -> float | None:
    """The first number in a text: "12.00ms", "320 (53%)", "+0.123", "12,5"."""
    m = re.search(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", text or "")
    return float(m[0].replace(",", ".")) if m else None


def _whole(text: str | None) -> int | None:
    v = _num(text)
    return None if v is None else int(round(v))


def _positive(text: str | None) -> float | None:
    v = _num(text)
    return v if v is not None and v > 0 else None


def _ms(text: str | None, unit: str = "ms") -> float | None:
    """An exposure in milliseconds: "12.00ms", "0.005 Sec", "500us", "1/100 s"."""
    t = (text or "").lower()
    v = _num(t)
    if m := re.search(r"(\d+)\s*/\s*(\d+)", t):
        v, unit = int(m[1]) / max(1, int(m[2])), "s"
    if v is None or v <= 0:
        return None
    if re.search(r"\d\s*(ms|milli)", t):
        unit = "ms"
    elif re.search(r"\d\s*(us|µs|μs|micro)", t):
        unit = "us"
    elif re.search(r"\d\s*(s|sec\w*)\b", t):
        unit = "s"
    return v * {"ms": 1.0, "us": 1e-3, "s": 1e3}[unit]


def _celsius(text: str | None) -> float | None:
    v = _num(text)
    if v is not None and re.search(r"\d\s*°?\s*F\b", text):
        v = (v - 32) / 1.8
    return None if v is None else round(v, 1)


def _size(text: str | None) -> tuple[int, int] | None:
    m = re.search(r"(\d+)\s*[x×*,]\s*(\d+)", text or "")
    return (int(m[1]), int(m[2])) if m else None


def _binning(text: str | None) -> int | None:
    v = _whole(text)
    return v if v and 1 <= v <= 16 else 1 if (text or "").lower() in ("no", "off", "none") else None


def _iso(text: str | None) -> float | None:
    """"2026-12-25T15:57:42.026+00:00", "2021-08-28T00:19:10.1244739Z"; without a zone it is UTC."""
    t = re.sub(r"(\.\d{6})\d+", r"\1", (text or "").strip()).replace("Z", "+00:00")
    try:
        d = datetime.fromisoformat(t)
    except ValueError:
        return None
    s = (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    return s if plausible(s) else None


# --- Planetary Imager ---------------------------------------------------------------------------------------------------------


def _imager(v: dict[str, str]) -> SideFiles:
    s = SideFiles(program="imager", source="imager")
    put = s.put
    for name, key in (("camera", "Camera"), ("target", "Target"), ("object", "Object"), ("telescope", "Telescope"),
                      ("software", "Software"),
                      ("made_for", "MadeFor"), ("kind", "Kind"), ("mosaic_tile", "MosaicTile"), ("mount", "MountType")):
        put(name, v.get(key) or None)
    put("filter", filter_of(v.get("Filter")))
    for name, key in (("exposure_ms", "Exposure_ms"), ("pixel_um", "PixelSize_um"), ("focal_mm", "FocalLength_mm"),
                      ("aperture_mm", "Aperture_mm"),
                      ("scale", "ImageScale_arcsec_px"), ("seeing", "Seeing_arcsec"), ("seeing_best", "SeeingBest_arcsec"),
                      ("sequence_interval_s", "SequenceInterval_s"), ("segment_length_s", "SegmentLength_s")):
        put(name, _positive(v.get(key)))
    if v.get("SimulatedDate") == "yes":
        put("simulated_date", True)
    for name, key in (("temperature_c", "Temperature_C"), ("clock_error_s", "ClockError_s"),
                      ("time_correction_s", "TimeCorrection_s"),
                      ("lookback_s", "LookBack_s"), ("stack_snr", "StackSNR")):
        put(name, _num(v.get(key)))  # (ClockError_s=not checked: nothing)
    for name, key in (("gain", "Gain"), ("dropped", "Dropped"), ("segment", "Segment"), ("offset", "offset"), ("wb_r", "wb_r"),
                      ("wb_b", "wb_b"),
                      ("roi_moves", "ROIMoves"), ("binning", "Binning")):
        put(name, _whole(v.get(key)))
    if m := re.match(r"(-?\d+),(-?\d+),(\d+)x(\d+)(?: bin(\d+))?", v.get("ROI", "")):
        put("roi", [int(x) for x in m.groups()[:4]])
        put("binning", int(m[5] or 1))
    if m := re.match(r"(\d+)/(\d+)?", v.get("Sequence", "")):  # ("3/∞" while nobody knows how many)
        put("sequence_index", int(m[1]))
        put("sequence_count", int(m[2]) if m[2] else None)
    put("sequence", v.get("SequenceStart_UTC") or None)
    if v.get("NorthFrom"):
        put("north_from", v["NorthFrom"])
        told = "assumed" if v["NorthFrom"] == "assumed" else "imager"
        north, end = _num(v.get("NorthAtStart_deg")), _num(v.get("NorthAtEnd_deg"))
        if v.get("MountType") == "eq" and None not in (north, end) and abs((end - north + 180.0) % 360.0 - 180.0) > 90:
            end = (end + 180.0) % 360.0  # (on such a mount the field does not turn: half a turn is the telescope's, all at once)
            s.notes.append("The telescope was turned over (meridian flip) while this was recorded: the frames after that are "
                           "upside down")
            put("turned_over_s", _num(v.get("TurnedOver_s")))
        s.meta.put("north_deg", north, told)
        s.meta.put("north_end_deg", end, told)
        if v.get("Mirrored") in ("True", "False"):
            s.meta.put("mirrored", v["Mirrored"] == "True", told)
    s.fps = _positive(v.get("FPS"))
    s.when = {k: t for k, key in (("start", "Start_UTC"), ("mid", "Mid_UTC"), ("end", "End_UTC")) if (t := _iso(v.get(key)))}
    if v.get("Bayer") in ("RGGB", "GRBG", "GBRG", "BGGR") and v.get("Debayered") != "True":
        s.bayer = v["Bayer"]
    return s


def read_frame_log(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """(the columns of numbers, the frames' times) of the imager's .csv; ({}, None) when it is some other file."""
    try:
        if path.stat().st_size > LARGEST_LOG:
            return {}, None
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            rows = csv.reader(f)
            head = next(rows, [])
            if head[:3] != ["frame", "utc", "t_s"]:
                return {}, None
            width = len(head)
            # (its last line is cut off when the program was killed)
            table = [r for r in rows if len(r) == width and r[0].isascii() and r[0].isdigit()]
    except (OSError, csv.Error):
        return {}, None

    def numbers(texts) -> np.ndarray:
        try:
            return np.array([float(x) if x else math.nan for x in texts])
        except ValueError:
            return np.array([_num(x) if _num(x) is not None else math.nan for x in texts], dtype=float)

    if not table:
        return {}, None
    # (by its number: a row that is missing must not move the others)
    at = np.array([min(int(r[0]), 1 << 40) for r in table]) - 1
    ok = (at >= 0) & (at < 2 * len(table) + 1000)
    if not ok.any():
        return {}, None

    def placed(v: np.ndarray) -> np.ndarray:
        out = np.full(int(at[ok].max()) + 1, math.nan)
        out[at[ok]] = v[ok]
        return out

    by_name = dict(zip(head, zip(*table)))
    columns = {k: placed(numbers(by_name[k])) for k in LOG_COLUMNS if k in by_name}
    return columns, placed(np.array([t if (t := _iso(x)) is not None else math.nan for x in by_name["utc"]]))


# --- FireCapture --------------------------------------------------------------------------------------------------------------


def _firecapture(head: str, v: dict[str, str]) -> SideFiles:
    s = SideFiles(program="FireCapture")
    put = s.put
    put("software", re.sub(r"\s*Settings\s*$", "", head))
    for name, key in (("camera", "Camera"), ("telescope", "Scope"), ("observer", "Observer")):
        put(name, v.get(key) if v.get(key) not in (None, "", "n/a") else None)
    put("filter", filter_of(v.get("Filter")))
    put("target", v.get("Profile") or None)
    put("object", object_of(v.get("Profile")))
    put("focal_mm", _positive(v.get("FocalLength")))
    put("binning", _binning(v.get("Binning")))
    put("exposure_ms", _ms(v.get("Shutter")))
    put("gain", _whole(v.get("Gain")))
    put("temperature_c", _celsius(v.get("Sensor temperature")))
    size, at = _size(v.get("ROI")), _size(v.get("ROI(Offset)"))
    if size:
        put("roi", [*(at or (0, 0)), *size] if at else None)
    s.fps = _positive(v.get("FPS (avg.)"))
    if not s.meta.get_value("focal_mm"):
        put("scale", _positive(v.get("Resolution")))  # (two digits only: the focal length is better)
    s.when, notes = _firecapture_times(v)
    s.notes += notes
    return s


_JAVA = {"yyyy": "%Y", "yy": "%y", "M": "%m", "d": "%d", "H": "%H", "m": "%M", "s": "%S"}
# How months begin, without accents, in English, German, French, Italian, Spanish, Portuguese, Dutch, Danish, Norwegian,
# Swedish and Polish: FireCapture writes them in the language of the computer
_MONTHS = ("jan gen ene sty", "feb fev lut", "mar mrz mrt", "apr avr abr kwi", "may mai maj mei mag", "jun juin giu cze",
           "jul juil lug lip", "aug aou ago sie", "sep set wrz", "oct okt ott out paz", "nov lis", "dec dez dic des gru")


def _pattern(java: str) -> str:
    """FireCapture's Date_format and Time_format, for strptime (a month's name as its number: see _month_as_number)."""
    return re.sub(r"yyyy|yy|MMMM?|MM?|dd?|HH?|mm?|ss?", lambda m: _JAVA.get(m[0]) or _JAVA[m[0][0]], java.replace("%", "%%"))


def _month_as_number(date_: str, java: str = "") -> str:
    """"29Mai21" -> "290521"; as it was when no month is named."""
    def number(m: re.Match) -> str:
        word = unicodedata.normalize("NFD", m[0].lower()).encode("ascii", "ignore").decode()
        return next((f"{k:02d}" for k, names in enumerate(_MONTHS, 1) if any(word.startswith(n) for n in names.split())), m[0])
    dot = "" if "MMM." in java else r"\.?"  # (some languages shorten a month with a dot of its own)
    return re.sub(r"[^\W\d_]{3,}" + dot, number, date_, count=1)


NOT_READ = "The date or the time in its settings file could not be read (“{}”)"


def _firecapture_times(v: dict[str, str]) -> tuple[dict[str, float], list[str]]:
    """(start, middle and end in UTC, what to tell). The date is the one of the local start. The lines that are called UT count
    for more than the time zone in "LT", which can be wrong: a real file has "LT=UT +1h", and the same times for both."""
    try:
        java = v.get("Date_format", "ddMMyy")
        day = datetime.strptime(_month_as_number(v["Date"], java), _pattern(java))
    except (KeyError, ValueError):
        return {}, [NOT_READ.format(v["Date"])] if v.get("Date") else []
    fmt, whole_day = _pattern(v.get("Time_format", "HHmmss")), timedelta(days=1)

    def clock(key: str) -> timedelta | None:
        text = v.get(key, "")
        m = re.fullmatch(r"(.+)[.,](\d+)", text)  # (parts of a second; "20.10.59" has none)
        for whole, part in ((text, "0"), m.groups() if m else ("", "0")):
            with contextlib.suppress(ValueError):
                d = datetime.strptime(whole, fmt)
                return timedelta(hours=d.hour, minutes=d.minute, seconds=d.second + float(f"0.{part}"))
        return None

    zone = v.get("LT", "")
    told = None  # local time minus UTC
    if zone.startswith("UT"):
        told = timedelta(hours=_num(zone[2:].replace(" ", "")) or 0.0)
        if m := re.search(r"([-+])\s*(\d+):(\d\d)", zone):
            told = (1 if m[1] == "+" else -1) * timedelta(hours=int(m[2]), minutes=int(m[3]))
    local = {name: clock(name) for name in ("Start", "Mid", "End")}
    ut = {name: clock(f"{name}(UT)") for name in local}
    offset, notes = told, []
    both = next(((local[k], ut[k]) for k in local if local[k] is not None and ut[k] is not None), None)
    if both is not None:  # (whole days cannot be seen in it: the one nearest to what is told, else -11 h .. +13 h)
        about = told if told is not None else timedelta(hours=1)
        offset = (both[0] - both[1] - about + whole_day / 2) % whole_day - whole_day / 2 + about
        if told is not None and abs(offset - told) > timedelta(minutes=2):
            notes.append(f"The settings file contradicts itself: its time zone says that the computer's clock was "
                         f"{_ahead(told)}, its times that it was {_ahead(offset)}. The times it calls UT are used. If they are "
                         f"wrong, type the time in")
    first = local["Start"]
    if first is None and ut["Start"] is not None and offset is not None:
        first = (ut["Start"] + offset) % whole_day
    if first is None or offset is None:
        said = v.get("Start") or v.get("Start(UT)")
        return {}, [NOT_READ.format(said)] if said and first is None else []
    out, start = {}, day + first - offset  # (in UTC from here on)
    midnight = datetime(start.year, start.month, start.day)
    for name in local:
        c = ut[name]
        if c is not None:
            at = midnight + c
        elif local[name] is not None:
            at = day + local[name] - offset
        else:
            continue
        at += whole_day * round((start - at) / whole_day)  # (past midnight)
        t = at.replace(tzinfo=timezone.utc).timestamp()
        if plausible(t):
            out[name.lower()] = t
    return out, notes


def _ahead(offset: timedelta) -> str:
    """What a clock shows against UTC: "1 hour ahead of UT"."""
    minutes = round(offset.total_seconds() / 60)
    if abs(minutes) <= 2:
        return "at UT"
    h, m = divmod(abs(minutes), 60)
    text = " ".join([f"{h} hour{'s' * (h != 1)}"] * bool(h) + [f"{m} minutes"] * bool(m))
    return f"{text} {'ahead of' if minutes > 0 else 'behind'} UT"


# --- SharpCap -----------------------------------------------------------------------------------------------------------------


def _sharpcap(camera: str, v: dict[str, str]) -> SideFiles:
    s = SideFiles(program="SharpCap")
    put = s.put
    put("camera", camera.strip())
    put("software", f"SharpCap {v['SharpCapVersion']}" if v.get("SharpCapVersion") else "SharpCap")
    put("binning", _binning(v.get("Binning")))
    put("exposure_ms", _ms(v.get("Exposure")))
    put("gain", _whole(v.get("Gain") or v.get("Analogue Gain")))
    put("offset", _whole(v.get("Black Level") or v.get("Offset") or v.get("Brightness")))
    put("temperature_c", _celsius(v.get("Temperature")))
    put("wb_r", _whole(v.get("White Bal (R)")))
    put("wb_b", _whole(v.get("White Bal (B)")))
    size, pan, tilt = _size(v.get("Capture Area")), _whole(v.get("Pan")), _whole(v.get("Tilt"))
    if size and pan is not None and tilt is not None:
        put("roi", [pan, tilt, *size])
    for key in ("Target Name", "TargetName", "Object"):
        put("target", v.get(key) or None)
    put("object", object_of(s.meta.get_value("target")))
    put("filter", filter_of(v.get("Filter") or v.get("Filter Wheel")))
    kind = v.get("Frame Type", v.get("FrameType", "")).lower().rstrip("s")
    put("kind", kind if kind in ("flat", "dark", "light") else None)
    s.fps = _positive(v.get("ActualFrameRate"))
    s.when = {k: t for k, key in (("start", "StartCapture"), ("mid", "MidCapture"), ("end", "EndCapture"))
              if (t := _iso(v.get(key)))}
    if not s.when and (t := _iso(v.get("TimeStamp"))):  # (older versions: when the file was begun)
        s.when = {"start": t}
    n, length = _whole(v.get("FrameCount")), _positive(v.get("Duration"))
    if s.fps is None and n and n > 1 and length:
        s.fps = (n - 1) / length
    return s


# --- ASICap and ASIAIR --------------------------------------------------------------------------------------------------------


def _zwo(camera: str, v: dict[str, str]) -> SideFiles:
    s = SideFiles(program="ZWO")
    put = s.put
    put("camera", camera.strip())
    put("binning", _binning(v.get("Bin") or v.get("Binning")))
    put("exposure_ms", _ms(v.get("Exposure"), "s"))
    put("gain", _whole(v.get("Gain")))
    put("offset", _whole(v.get("Offset") or v.get("Brightness")))
    put("temperature_c", _celsius(v.get("Temperature")))
    put("wb_r", _whole(v.get("White Balance (R)")))
    put("wb_b", _whole(v.get("White Balance (B)")))
    size, x, y = _size(v.get("Capture Area Size")), _whole(v.get("StartX")), _whole(v.get("StartY"))
    if size and x is not None and y is not None:
        put("roi", [x, y, *size])
    raw = v.get("Colour Format", "RAW").upper().startswith(("RAW", "MONO"))
    if raw and v.get("Debayer Type", "") in ("RGGB", "GRBG", "GBRG", "BGGR"):
        s.bayer = v["Debayer Type"]
    s.fps = _positive(v.get("FPS") or v.get("Frame Rate"))
    return s

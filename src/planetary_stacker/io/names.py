"""What names mean: cameras, objects and filters, as people and capture programs write them."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Sensor:
    name: str
    pixel_um: float
    bits: int  # what its converter gives at most
    width: int
    height: int


# Sensors used for planets, the Moon and the Sun, from their makers' public data sheets
SENSORS = {s.name: s for s in (
    Sensor("AR0130", 3.75, 12, 1280, 960), Sensor("MT9M034", 3.75, 12, 1280, 960), Sensor("MN34230", 3.8, 12, 4656, 3520),
    Sensor("ICX098", 5.6, 8, 640, 480), Sensor("ICX618", 5.6, 12, 640, 480), Sensor("ICX424", 7.4, 12, 640, 480),
    Sensor("ICX204", 4.65, 12, 1024, 768), Sensor("ICX274", 4.4, 12, 1600, 1200), Sensor("ICX285", 6.45, 12, 1360, 1024),
    Sensor("ICX445", 3.75, 12, 1280, 960),
    Sensor("IMX071", 4.78, 14, 4944, 3284), Sensor("IMX128", 5.97, 14, 6032, 4032), Sensor("IMX174", 5.86, 12, 1936, 1216),
    Sensor("IMX178", 2.4, 14, 3096, 2080), Sensor("IMX183", 2.4, 12, 5496, 3672), Sensor("IMX185", 3.75, 12, 1944, 1224),
    Sensor("IMX224", 3.75, 12, 1304, 976), Sensor("IMX226", 1.85, 12, 4072, 3046), Sensor("IMX236", 2.8, 12, 1920, 1200),
    Sensor("IMX249", 5.86, 12, 1936, 1216), Sensor("IMX250", 3.45, 12, 2464, 2056), Sensor("IMX252", 3.45, 12, 2064, 1544),
    Sensor("IMX253", 3.45, 12, 4112, 3008), Sensor("IMX264", 3.45, 12, 2464, 2056), Sensor("IMX265", 3.45, 12, 2064, 1544),
    Sensor("IMX273", 3.45, 12, 1456, 1088), Sensor("IMX287", 6.9, 12, 728, 544), Sensor("IMX290", 2.9, 12, 1936, 1096),
    Sensor("IMX291", 2.9, 12, 1936, 1096), Sensor("IMX294", 4.63, 14, 4144, 2822), Sensor("IMX304", 3.45, 12, 4112, 3008),
    Sensor("IMX327", 2.9, 12, 1936, 1096), Sensor("IMX334", 2.0, 12, 3864, 2180), Sensor("IMX385", 3.75, 12, 1936, 1096),
    Sensor("IMX410", 5.94, 14, 6072, 4042), Sensor("IMX415", 1.45, 12, 3864, 2192), Sensor("IMX428", 4.5, 12, 3216, 2208),
    Sensor("IMX429", 4.5, 12, 1944, 1472), Sensor("IMX430", 4.5, 12, 1624, 1240), Sensor("IMX432", 9.0, 12, 1608, 1104),
    Sensor("IMX455", 3.76, 16, 9576, 6388), Sensor("IMX461", 3.76, 16, 11656, 8750), Sensor("IMX462", 2.9, 12, 1936, 1096),
    Sensor("IMX464", 2.9, 12, 2712, 1538), Sensor("IMX482", 5.8, 12, 1936, 1096), Sensor("IMX485", 2.9, 12, 3864, 2180),
    Sensor("IMX533", 3.76, 14, 3008, 3008), Sensor("IMX571", 3.76, 16, 6248, 4176), Sensor("IMX585", 2.9, 12, 3856, 2180),
    Sensor("IMX662", 2.9, 12, 1936, 1100), Sensor("IMX664", 2.9, 12, 2704, 1540), Sensor("IMX676", 2.0, 12, 3552, 3552),
    Sensor("IMX678", 2.0, 12, 3856, 2180), Sensor("IMX715", 1.45, 12, 3864, 2192),
    Sensor("SC2210", 4.0, 12, 1920, 1080),
)}

# Cameras whose name does not hold the sensor's number
_BY_NAME = (
    (r"ASI\s*120", "AR0130"), (r"ASI\s*1600", "MN34230"), (r"ASI\s*2600", "IMX571"), (r"ASI\s*6200", "IMX455"),
    (r"ASI\s*2400", "IMX410"), (r"ASI\s*220|QHY\s*5\s*-?\s*III\s*-?\s*200", "SC2210"),
    (r"QHY\s*5\s*L", "MT9M034"), (r"GPCAM.*M034", "MT9M034"), (r"GPCAM.*0130", "AR0130"),
    (r"\bDMK\s*21\w*618|SKYRIS\s*618", "ICX618"), (r"SKYRIS\s*445", "ICX445"), (r"SKYRIS\s*274", "ICX274"),
    (r"TOUCAM|SPC\s*900", "ICX098"),
    # Player One names its cameras after planets
    (r"MARS-C\s*II", "IMX662"), (r"MARS-C\b", "IMX462"), (r"MARS-M\b", "IMX290"), (r"NEPTUNE-C\s*II", "IMX464"),
    (r"NEPTUNE-[CM]\b", "IMX178"), (r"URANUS-[CM]\b", "IMX585"), (r"SATURN-[CM]\b", "IMX533"), (r"POSEIDON", "IMX571"),
    (r"CERES-C", "IMX224"), (r"CERES-M", "IMX290"), (r"APOLLO-M\s*MAX", "IMX432"),
)


def sensor_of(camera: str | None) -> Sensor | None:
    """The sensor in a camera of this name ("ZWO ASI290MM", "QHY5III462C", "Apollo 428M MAX (IMX428)"), if it is known."""
    c = (camera or "").upper()
    m = re.search(r"IMX\s*(\d{3})", c)
    if m:
        return SENSORS.get(f"IMX{m[1]}")
    for pattern, name in _BY_NAME:
        if re.search(pattern, c):
            return SENSORS[name]
    if re.search(r"ASI|QHY|ALTAIR|GPCAM|HYPERCAM|SKYRIS|SV\s*\d{3}|TOUPTEK|G3M|APOLLO|MARS|NEPTUNE|RISINGCAM|OGMA", c):
        # (their numbers are the last three of the sensor's)
        for digits in re.findall(r"(?<!\d)(?:5III|5-III-)?(\d{3})(?!\d)", c):
            if f"IMX{digits}" in SENSORS:
                return SENSORS[f"IMX{digits}"]
    return None


OBJECTS = {
    "jupiter": "jup jupi jupiter giove júpiter jowisz jupiters",
    "saturn": "sat saturn saturne saturno saturnus saturns",
    "mars": "mars marte",
    "moon": "moon luna lune lunar mond måne månen maane maan mån luna ksiezyc księżyc",
    "sun": "sun sol solar sonne sole soleil solen zon sunspot sunspots halpha granulation prominence prominences protuberanz "
           "protuberanzen",
    "venus": "venus vénus venere wenus",
    "mercury": "mercury merkur mercure mercurio merkurius merkury",
    "uranus": "uranus urano ouranos",
    "neptune": "neptune neptun neptuno nettuno neptunus",
}
_OBJECT = {word: key for key, words in OBJECTS.items() for word in words.split()}
# Craters and seas that recordings are often called after
_LUNAR = frozenset("copernicus clavius tycho plato ptolemaeus alphonsus arzachel theophilus cyrillus catharina gassendi "
                   "aristarchus eratosthenes archimedes schiller moretus petavius langrenus posidonius hyginus triesnecker "
                   "maginus kopernikus terminator mare imbrium apenninus montes rupes sinus iridum vallis".split())


_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_WEEKDAY = re.compile(r"(?<![a-z])(sat|sun)(?=[\W_]+(?:(\d\d?)[\W_]*([a-z]{3})[a-z]*|([a-z]{3})[a-z]*[\W_]*(\d\d?))"
                      r"[\W_]+(\d{4})(?!\d))")


def _not_a_weekday(m: re.Match) -> str:
    """"Sat 26 Dec 2026" is a Saturday; when the date was another day of the week, it means Saturn."""
    short, day, month, month_first, day_after, year = m.groups()
    try:
        weekday = date(int(year), _MONTHS.index(month or month_first) + 1, int(day or day_after)).weekday()
    except ValueError:  # (no month, no such day)
        return short
    return "" if weekday == {"sat": 5, "sun": 6}[short] else short


def object_of(text: str | None) -> str | None:
    """The object a text or a file name means ("Jup_052514", "2024-10-29-0621_6-Saturn", "Måne"), as the imager's
    bodies.catalog calls it; None when it says nothing about it."""
    words = re.findall(r"[^\W\d_]+", _WEEKDAY.sub(_not_a_weekday, (text or "").lower()))
    for w in words:
        if w in _OBJECT:
            return _OBJECT[w]
    return "moon" if any(w in _LUNAR for w in words) else None


def kind_in_name(name: str) -> str | None:
    """"flat" or "dark" when a file's name says that the recording is one. (The dark side of the Moon is a picture.)"""
    words = set(re.findall(r"[a-z]+", re.sub(r"dark[\W_]*(side|limb|half|part|spots?)", "", name.lower())))
    return next((k for k in ("flat", "dark") if words & {k, k + "s", "master" + k}), None)


_FILTERS = (
    (r"CH4|METHAN\w*|89\d\s*NM|889", "CH4"), (r"H[\s_-]?(A|ALPHA|Α)|HALPHA|656(\.\d+)?\s*NM", "Ha"),
    (r"CA[\s_-]?[KH]|CALCIUM|393", "CaK"),
    (r"UV[\s_/-]*IR[\s_-]*(CUT|BLOCK\w*)?|IR[\s_/-]*(UV[\s_-]*)?(CUT|BLOCK\w*)|L(UM(INANCE)?)?|CLEAR|NONE|NO FILTER", "L"),
    (r"UV|U|VENUS", "UV"), (r"IR.*|NIR|(610|642|685|742|807|850)(\s*NM)?|PRO\s*PLANET.*", "IR"),
    (r"R(ED)?|ROT|ROUGE|RØD", "R"), (r"G(REEN)?|GR(Ü|UE)N|VERT|GRØN", "G"), (r"B(LUE)?|BLAU|BLEU|BLÅ", "B"),
    (r"RGB|COLOU?R", "RGB"),
)


def filter_of(text: str | None) -> str | None:
    """A filter's short name ("R", "G", "B", "L", "IR", "CH4", "Ha", ...); an unknown one stays as it was written."""
    t = (text or "").strip()
    if not t or t in ("-", "?") or t.lower() in ("unknown", "n/a"):
        return None
    for pattern, name in _FILTERS:
        if re.fullmatch(pattern, t, re.IGNORECASE):
            return name
    return t


FILTERS = {"R", "G", "B", "L", "IR", "UV", "CH4", "Ha", "CaK"}


def filter_in(stem: str) -> str | None:
    """The filter between the marks of a file name: "Jup_213045_R" -> "R", "…-Jupiter-IR685" -> "IR". One letter counts as a
    capital only, and numbers alone say nothing."""
    stem = re.sub(r"UV[ _/-]*IR[ _-]*(cut|block)([ _-]*L(?![a-z]))?", "L", stem, flags=re.IGNORECASE)
    for part in reversed(re.split(r"[ _.\-+()]+", stem)):
        # (that is an UV filter by one maker)
        if part.isdigit() or (len(part) == 1 and not part.isupper()) or object_of(part) == "venus":
            continue
        if filter_of(part) in FILTERS:
            return filter_of(part)
    return None


def filter_from_name(stack, *names: str) -> None:
    """Notes the filter of a mono stack in its `meta` when nobody wrote it down and the names of its recordings tell it, all of
    them the same."""
    if stack.image.ndim == 2 and not stack.meta.get_value("filter") and len(found := {filter_in(n) for n in names}) == 1:
        stack.meta.put("filter", found.pop(), "file")

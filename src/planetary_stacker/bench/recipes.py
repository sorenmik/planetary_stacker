"""The standard recordings of the test bench: always the same, by name. `make(name)` writes one into `out/bench/<name>/` if it
is not there.

All dates are real ones for the ephemeris, the site is made up. Changing a recipe makes its recording anew at the next `make`.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

from ..jobs import Job
from .scenes import Moon, Planet, Sun
from .seeing import Layer, Telescope
from .simulate import VERSION, Flash, Sensor, Shot, make_recording

OUT = Path(__file__).resolve().parents[3] / "out" / "bench"
INFO = "bench.json"


@dataclass(frozen=True)
class Recipe:
    name: str
    what: str
    shots: tuple[Shot, ...]


C11 = Telescope(0.28, 0.34, coma_nm=18, spherical_nm=15)
MONO = Sensor("Simulated mono camera", bayer=None, colour=(1.0, 1.0, 1.0))
# a night with much wind high up: patches of equal seeing are small
JET = (Layer(200.0, 0.40, 5.0, 25.0), Layer(4000.0, 0.25, 14.0, 80.0), Layer(11000.0, 0.35, 38.0, 41.0))



_JUPITER = Shot(partial(Planet, "jupiter"), "jupiter", "Jupiter", "2026-12-20T03:30:00", 60.0, 50.0, 8.0, (400, 400), 0.15, 1.0,
                telescope=C11, seed=101)
_MARS = Shot(partial(Planet, "mars", supersample=2), "mars", "Mars", "2027-02-11T03:30:00", 30.0, 60.0, 6.0, (240, 240), 0.10,
             1.1, telescope=C11,
             sensor=replace(MONO, level=0.62, hot=8), north_deg=-15.0, wander=8.0, seed=170)
_MOON = Shot(partial(Moon, 9.6, -20.1), "moon", "Moon", "2026-12-18T21:00:00", 20.0, 40.0, 6.0, (800, 600), 0.17, 1.3,
             telescope=C11, light="R",
             sensor=replace(MONO, level=1.5, black=0.015, hot=20, dust=4), north_deg=8.0, dispersion=1.0, drift=(14.0, 9.0),
             seed=180)

STANDARD = (
    Recipe("jupiter-good", "Jupiter in good seeing (1.0″), colour, 60 s", (_JUPITER,)),
    Recipe("jupiter-poor", "Jupiter low in the sky in poor seeing (2.2″), a high gain, hot pixels, colour fringes",
           (replace(_JUPITER, start="2026-12-20T00:10:00", seeing=2.2, latitude=57.0, dispersion=0.6, layers=JET, seed=110,
                    sensor=Sensor(full_e=450.0, read_e=1.1, level=0.6, hot=60, dust=3), exposure_ms=12.0),)),
    Recipe("jupiter-long", "Jupiter for 20 minutes, cut into 10 files, 10 frames a second",
           (replace(_JUPITER, start="2026-12-20T03:20:00", seconds=1200.0, fps=10.0, seeing=1.2, segment_s=120.0,
                    drift=(4.0, -2.0), every=5.0,
                    seed=120),)),
    Recipe("jupiter-altaz", "Jupiter high up on an alt-az mount: the picture turns; mirrored; 12 bit",
           (replace(_JUPITER, start="2026-12-20T04:12:00", seconds=80.0, fps=25.0, seeing=1.3, mount="altaz", latitude=22.0,
                    mirrored=True, north_deg=65.0,
                    sensor=Sensor(file_bits=16), seed=130),)),
    Recipe("jupiter-moon", "Io and Europa in front of Jupiter, and their shadows on it",
           (replace(_JUPITER, start="2026-12-19T00:49:00", seeing=1.1, seed=140),)),
    Recipe("jupiter-beside", "Io, Europa and Callisto beside Jupiter, a wide picture, seeing 1.5″",
           (replace(_JUPITER, start="2027-01-30T13:40:00", seconds=40.0, seeing=1.5, size=(640, 400), layers=JET, seed=145),)),
    Recipe("saturn", "Saturn with open rings: dim, long exposures, 14 bit converter",
           (Shot(partial(Planet, "saturn", supersample=2), "saturn", "Saturn", "2029-10-20T01:00:00", 80.0, 30.0, 25.0,
                 (560, 320), 0.13, 1.2,
                 telescope=C11, sensor=Sensor(bits=14, file_bits=8, full_e=420.0, read_e=1.0, level=0.5, hot=20,
                                              colour=(0.95, 1.0, 0.7)),
                 north_deg=-10.0, moments=3, every=8.0, seed=150),)),
    Recipe("mars-mono-rgb", "Mars with a mono camera through a red, a green and a blue filter, one after another",
           (replace(_MARS, light="R", tag="R"),
            replace(_MARS, light="G", tag="G", start="2027-02-11T03:31:00", sensor=replace(_MARS.sensor, level=0.95), seed=171),
            replace(_MARS, light="B", tag="B", start="2027-02-11T03:32:00",
                    sensor=replace(_MARS.sensor, level=1.35, full_e=500.0), seed=172))),
    Recipe("mars-soft-edge", "Mars near and high, colour, 8 minutes; its edge is softer than the detail on it",
           (replace(_MARS, scene=partial(Planet, "mars", supersample=2, soft_edge=0.45), start="2022-12-10T02:50:00", seconds=480.0,
                    fps=6.0, seeing=0.8, exposure_ms=8.0, size=(208, 208), scale=0.1445, light="colour", north_deg=-90.0,
                    drift=(0.0, 0.0), wander=4.0, every=20.0, sensor=Sensor(full_e=18000.0, level=0.62), seed=234),)),
    Recipe("moon-surface", "The Moon around Copernicus: two overlapping pieces, mono, red filter",
           (replace(_MOON, offset=(28.0, 8.0), tag="left"),
            replace(_MOON, offset=(-42.0, -6.0), tag="right", start="2026-12-18T21:00:40", seed=181))),
    Recipe("sun-surface", "A group of sunspots and granules in white light, 15 cm telescope",
           (Shot(Sun, "sun", "Sun", "2026-06-18T11:00:00", 25.0, 40.0, 2.0, (640, 480), 0.27, 1.5, moments=1,
                 telescope=Telescope(0.15, 0.0),
                 light="continuum", sensor=replace(MONO, level=0.62, full_e=4000.0, dust=8), dispersion=0.0, north_deg=2.0,
                 drift=(8.0, -5.0), seed=190),)),
    Recipe("clouds-and-trouble", "Jupiter with clouds, torn and doubled frames, jumps, cut off at the edge",
           (replace(_JUPITER, seconds=50.0, fps=40.0, seeing=1.4, trouble=True, seed=200, sensor=Sensor(hot=12)),)),
    Recipe("jupiter-impact", "Something hits Jupiter: a clear flash of 1.2 s",
           (replace(_JUPITER, seconds=30.0, seeing=1.1, seed=220, flashes=(Flash(16.0, 0.6, 1.2, x=7.0, y=-5.0),)),)),
    Recipe("jupiter-impact-faint", "A faint, short flash near Jupiter's edge, poor seeing",
           (replace(_JUPITER, seconds=30.0, seeing=1.6, seed=221, flashes=(Flash(11.0, 0.22, 0.7, x=-13.0, y=4.0),)),)),
    Recipe("saturn-impact", "A flash of 2 s on Saturn's dim disk",
           (Shot(partial(Planet, "saturn", supersample=2), "saturn", "Saturn", "2029-10-20T01:00:00", 40.0, 30.0, 25.0,
                 (560, 320), 0.13, 1.2, telescope=C11,
                 sensor=Sensor(bits=14, file_bits=8, full_e=420.0, read_e=1.0, level=0.5, hot=20, colour=(0.95, 1.0, 0.7)),
                 north_deg=-10.0, moments=3, every=8.0, seed=222, flashes=(Flash(20.0, 0.5, 2.0, x=3.0, y=3.5),)),)),
    Recipe("empty-disk", "A Jupiter without any markings: whatever a program finds there it has invented",
           (replace(_JUPITER, scene=partial(Planet, "jupiter", plain=True), seconds=40.0, seeing=1.3, seed=210,
                    sensor=Sensor(full_e=600.0, hot=25)),)),
)
RECIPES = {r.name: r for r in STANDARD}


def tiny(**kw) -> Shot:
    """A very small recording for tests: Mars, 128 x 128, 36 frames."""
    return replace(_MARS, size=(128, 128), scale=0.15, seconds=0.6, light="colour", sensor=Sensor(), drift=(0.0, 0.0),
                   wander=0.0, **kw)


def _key(recipe: Recipe, quick: bool) -> str:
    shots = [{k: v for k, v in asdict(s).items() if k != "scene" and not (k == "flashes" and not v)} for s in recipe.shots]
    return hashlib.sha256(json.dumps([VERSION, quick, shots], sort_keys=True).encode()).hexdigest()[:16]


def shot_of(info: dict) -> Shot:
    """The shot a truth's JSON is about."""
    from .simulate import _shorter

    if "recipe" not in info:
        raise ValueError("This recording was not made by one of the standard recipes: its truth is known for its middle "
                         "time only")
    shot = RECIPES[info["recipe"]].shots[info["shot_number"]]
    return _shorter(shot, 200) if info["quick"] else shot


def folder_of(name: str, quick: bool = False, out: Path | None = None) -> Path:
    out = Path(out or OUT)
    return (out / "quick" if quick else out) / name


def made(name: str, quick: bool = False, out: Path | None = None) -> dict | None:
    """What `make` wrote about this recording ("files": the names of each "ser", "truth", "json"), if it is there and up to
    date."""
    try:
        info = json.loads((folder_of(name, quick, out) / INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if info.get("key") == _key(RECIPES[name], quick) else None


def _away_with(folder: Path) -> None:
    """Windows does not delete a file that some program still reads: wait for it a while."""
    import time

    old = folder.with_name(f".old-{folder.name}")
    shutil.rmtree(old, ignore_errors=True)
    for wait in (0.5, 1, 2, 5, 10, 20, None):
        try:
            folder.rename(old)
            break
        except PermissionError:
            if wait is None:
                raise PermissionError(f"{folder} is in use by another program: close it, then make the recording "
                                      "again") from None
            time.sleep(wait)
    shutil.rmtree(old, ignore_errors=True)


def make(name: str, quick: bool = False, out: Path | None = None, job: Job | None = None, workers: int = 6, again: bool = False,
         say: Callable[[str], None] | None = None) -> dict:
    """The recording `name`, made if it is missing or its recipe has changed. The folder appears when everything in it is
    finished."""
    import time

    recipe = RECIPES[name]
    if not again and (info := made(name, quick, out)) is not None:
        return info
    job = job or Job()
    folder = folder_of(name, quick, out)
    work = folder.with_name(f".making-{name}")
    shutil.rmtree(work, ignore_errors=True)
    began = time.monotonic()
    files = []
    for i, shot in enumerate(recipe.shots):
        files += make_recording(shot, work, job.part(i / len(recipe.shots), (i + 1) / len(recipe.shots)), workers, quick,
                                {"recipe": name, "shot_number": i, "quick": quick})
    info = {"name": name, "what": recipe.what, "key": _key(recipe, quick), "quick": quick,
            "seconds": round(time.monotonic() - began, 1),
            "bytes": sum(p.stat().st_size for p in work.iterdir()), "files": files}
    (work / INFO).write_text(json.dumps(info, indent=1), encoding="utf-8")
    if folder.exists():
        if not (folder / INFO).exists():
            raise FileExistsError(f"{folder} is there and was not made by the test bench: move it away first")
        _away_with(folder)
    work.rename(folder)
    if say:
        say(f"{name}: {sum(f['frames'] for f in files)} frames in {len(files)} file(s), {info['bytes'] / 1e6:.0f} MB, "
            f"{info['seconds']:.0f} s")
    return info

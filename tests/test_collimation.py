"""The collimation check (core/collimation.py, core/optics.py) on made-up recordings of a star and of a moon, through the test
bench's air, with a known error of the telescope."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from planetary_stacker.bench.seeing import Air, Layer, Telescope  # noqa: E402
from planetary_stacker.core import collimation as C  # noqa: E402
from planetary_stacker.core import optics  # noqa: E402
from planetary_stacker.io.recording import Recording  # noqa: E402
from planetary_stacker.model import Meta, Value  # noqa: E402

APERTURE, SHADOW, SCALE, NM = 0.28, 0.34, 0.107, 540.0


def arrow(nm: float, deg: float) -> tuple[float, float]:
    return nm * math.cos(math.radians(deg)), nm * math.sin(math.radians(deg))


def light(n: int, seeing: float, coma=(0.0, 0.0), trefoil=(0.0, 0.0), defocus: float = 0.0, points: int = 96, seed: int = 1,
          disk: float = 0.0) -> np.ndarray:
    """(n, points, points): the star in each frame, its sum 1. seeing, disk (the moon's width): arcsec; the errors: nm rms."""
    air = Air(seeing, Telescope(APERTURE, SHADOW, 0.0, 15.0, defocus), SCALE, seed, (Layer(0.0, 1.0, 10.0, 17.0),), points=points, n=2048)
    shapes = optics.Opening(APERTURE, SHADOW, NM, SCALE, n=air.mask.shape[0]).shapes
    air.optics = air.optics + 1e-9 * sum(e * shapes[k] for e, k in zip((*coma, *trefoil), optics.KEYS)).astype(np.float32)
    f = np.fft.fftfreq(points)
    soft = np.sinc(f)[None] * np.sinc(f)[:, None] * optics.disk_transfer(np.hypot(f[None], f[:, None]), disk / 2 / SCALE)
    out = np.empty((n, points, points), np.float32)
    for i in range(n):
        wave = air.wavefronts(i * 0.35, np.zeros((1, 2)))[0]
        a = np.abs(np.fft.fft2(air.mask * np.exp(2j * np.pi * wave / (NM * 1e-9)), (points, points))) ** 2
        out[i] = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * soft).real) / a.sum()
    return out


class Star(Recording):
    """A recording of a star that wanders about, 8 bits, with noise."""

    def __init__(self, frames: np.ndarray, bayer: str | None = None, peak: float = 120.0, size: int | None = None, seed: int = 3,
                 middle: tuple[float, float] | None = None, **meta) -> None:
        n, p = frames.shape[:2]
        size = size or p + 40
        self.path, self.meta, self.log = Path("star.ser"), Meta(), {}
        self.n, self.bayer, self.bits, self.full, self.colour, self.width, self.height = n, bayer, 8, 255.0, False, size, size
        self.times = 1.8e9 + np.arange(n) / 50.0
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[:size, :size]
        seen = np.array([0.7, 1.0, 0.6])[np.array(["RGB".index(q) for q in bayer]).reshape(2, 2)[yy % 2, xx % 2]] if bayer else 1.0
        top = peak / float(np.median(frames.max((1, 2))))
        x, y = middle or ((size - p) / 2, (size - p) / 2)
        self.frames = []
        for f in frames:
            x, y = x + rng.normal(0, 0.7), y + rng.normal(0, 0.7)
            pic = cv2.warpAffine(f, np.array([[1, 0, x], [0, 1, y]]), (size, size), flags=cv2.INTER_LINEAR) * top * seen
            pic = 0.15 * rng.poisson(np.clip(pic, 0, None) / 0.15) + 6 + rng.normal(0, 1.2, pic.shape)
            self.frames.append(np.clip(np.round(pic), 0, 255).astype(np.uint8))
        for k, v in {"scale": SCALE, "aperture_mm": 1000 * APERTURE, "obstruction": SHADOW, **meta}.items():
            if v is not None:
                self.meta[k] = Value(v, "file")

    def raw(self, i: int) -> np.ndarray:
        return self.frames[i]


@pytest.fixture(scope="module")
def ring() -> np.ndarray:
    return light(120, 1.5, arrow(45, 250), arrow(12, 60), defocus=700.0, points=300)


@pytest.fixture(scope="module")
def focused() -> np.ndarray:
    return light(300, 1.5, arrow(45, 35))


def apart(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


# --------------------------------------------------------------------------------------------------------------- it is found
@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_a_ring_says_how_far_and_in_which_direction(ring, bayer):
    c = C.check(Star(ring, bayer))
    assert c.kind == "ring" and c.grade == "out" and not c.notes
    assert abs(c.coma_nm - 45) < 7 and apart(c.coma_deg, 250) < 8
    assert abs(c.trefoil_nm - 12) < 6
    assert c.unsure_nm < 9 and len(c.parts) == C.PARTS and c.frames == len(ring)
    assert c.ring.radius > c.ring.inner > 0
    # the shadow stands off the middle, away from the tail
    assert apart(math.degrees(math.atan2(c.ring.hole[1], c.ring.hole[0])), 250 + 180) < 12


def test_a_star_in_focus_says_it_too(focused):
    c = C.check(Star(focused, "RGGB"))
    assert c.kind == "star" and abs(c.coma_nm - 45) < 14 and apart(c.coma_deg, 35) < 10
    assert abs(c.coma_nm - 45) < 2 * c.unsure_nm


@pytest.mark.parametrize("defocus, points, n", [(700.0, 300, 100), (0.0, 96, 250)])
def test_a_telescope_in_collimation_is_told_so(defocus, points, n):
    c = C.check(Star(light(n, 1.5, defocus=defocus, points=points, seed=4)))
    assert c.grade == "good" and c.coma_nm < 8
    said = C.told(c)
    assert said[0].startswith("In collimation") and said[-1].startswith("Nothing to do")


def test_an_upside_down_picture_turns_the_direction(ring):
    c = C.check(Star(ring[:, ::-1, ::-1]))
    assert apart(c.coma_deg, 70) < 8


@pytest.mark.parametrize("error, angle, steps", [(0.0, 0.0, 250.0), (0.05, 30.0, 300.0), (0.10, 300.0, 500.0)])
def test_the_imagers_simulated_star_is_read_as_its_collimation_tab_reads_it(error, angle, steps):
    """Drawn by other code, with rays: where the shadow stands, and how far off, must be the same."""
    from planetary_imager.hardware.sim.camera import SimCamera
    from planetary_imager.hardware.sim.sky import SimSky
    sky = SimSky("star")
    o = sky.optics
    o.focus_pos, o.seeing_fwhm, o.adc_dispersion, o.drift_ra, o.drift_dec = o.best_focus + steps, 1.5, 0.0, 0.0, 0.0
    o.collimation_error, o.collimation_angle_deg = error, angle
    cam = SimCamera(sky, "ASI462MM", realtime=False)
    cam.open()
    cam.set_roi(cam.centered_roi(480, 400), 8)
    cam.set_control("exposure", 8000)
    cam.start()
    for gain in range(0, 400, 50):
        cam.set_control("gain", gain)
        if cam.read_frame().data.max() > 90:
            break
    rec = Star(np.zeros((1, 8, 8), np.float32) + 1, scale=sky.pixel_scale(cam.info), aperture_mm=o.aperture_mm)
    rec.frames = [np.array(cam.read_frame().data) for _ in range(80)]
    rec.n, (rec.height, rec.width) = len(rec.frames), rec.frames[0].shape
    rec.times = 1.8e9 + np.arange(rec.n) / 50
    cam.close()
    c = C.check(rec)
    off = math.hypot(*c.ring.hole) / c.ring.radius
    assert c.kind == "ring" and off == pytest.approx(error, abs=0.02)
    if error:
        assert apart(math.degrees(math.atan2(c.ring.hole[1], c.ring.hole[0])), angle) < 8
        assert apart(c.coma_deg, angle + 180) < 8  # (the tail is on the other side)


# --------------------------------------------------------------------------------------------------- what cannot be measured
def test_a_ring_that_is_partly_covered_is_refused(ring):
    some = np.ones(ring.shape[1:], np.float32)
    some[:, 212:] = 0  # (a little: it does no harm)
    c = C.check(Star(ring[:60] * cv2.GaussianBlur(some, (0, 0), 3)))
    assert abs(c.coma_nm - 45) < 12 and apart(c.coma_deg, 250) < 12
    some[:, 186:] = 0
    with pytest.raises(C.CannotTell, match="not round"):
        C.check(Star(ring[:60] * cv2.GaussianBlur(some, (0, 0), 3)))


def test_what_is_not_known_is_asked_for(focused):
    with pytest.raises(C.Missing) as e:
        C.check(Star(focused[:60], aperture_mm=None))
    assert e.value.what == "aperture_mm"
    with pytest.raises(C.Missing) as e:
        C.check(Star(focused[:60], scale=None))
    assert e.value.what == "scale"
    c = C.check(Star(focused, aperture_mm=None, scale=None), aperture_mm=280, scale=SCALE)
    assert c.aperture_mm == pytest.approx(280) and c.scale == pytest.approx(SCALE)


def test_too_little_defocus_is_neither(focused):
    with pytest.raises(C.CannotTell, match="neither in focus nor far enough"):
        C.check(Star(light(80, 1.2, defocus=300.0, points=200)))


def test_an_over_exposed_star_is_refused_and_a_ring_is_noted(focused, ring):
    with pytest.raises(C.CannotTell, match="over-exposed"):
        C.check(Star(focused[:80], peak=900.0))
    c = C.check(Star(ring[:80], peak=450.0))
    assert any("over-exposed" in n for n in c.notes)


def test_no_star_a_cut_off_star_and_too_few_frames(focused, ring):
    with pytest.raises(C.CannotTell, match="No star"):
        C.check(Star(focused[:60], peak=0.01))
    with pytest.raises(C.CannotTell, match="No star"):
        C.check(Star(ring[:60], middle=(-90.0, 20.0)))
    with pytest.raises(C.CannotTell, match="only 20 frames"):
        C.check(Star(focused[:20]))


def test_the_moon_and_the_sun_are_too_large(focused):
    with pytest.raises(C.CannotTell, match="too large"):
        C.check(Star(focused[:60], object="moon"))


# ------------------------------------------------------------------------------------------------------------------ a moon
def test_a_small_moon_is_a_star_with_a_disk():
    pictures = light(200, 1.5, arrow(60, 120), disk=1.0)
    n = pictures.shape[1]
    mean = pictures.mean(0)
    at = n // 2
    half = 22
    cut = mean[at - half:at + half + 1, at - half:at + half + 1]
    e = optics.from_spot(cut / cut.max(), 1.0, optics.Opening(APERTURE, SHADOW, NM, SCALE), 0.5 / SCALE)
    assert abs(e.coma_nm - 60) < 18 and apart(e.coma_deg, 120) < 10


# ---------------------------------------------------------------------------------------------------------------- in words
def answer(coma: float, deg: float = 0.0, unsure: float = 5.0, trefoil: float = 0.0, kind: str = "ring") -> C.Collimation:
    return C.Collimation(kind, "Europa" if kind == "moon" else "the star", coma, deg, trefoil, 0.0, unsure, frames=500)


@pytest.mark.parametrize("coma, unsure, grade", [(5, 4, "good"), (30, 6, "slight"), (60, 8, "out"), (120, 10, "far out"),
                                                 (30, 25, "unsure"), (10, 22, "unsure")])
def test_the_grades(coma, unsure, grade):
    assert answer(coma, unsure=unsure).grade == grade


def test_what_to_do_is_said_with_the_directions_of_the_picture():
    said = C.told(answer(60, 90.0))
    assert "broad at the bottom and narrow at the top" in said[2]
    assert "move it to the top with the mount" in said[-1] and "back to the middle with the collimation screws" in said[-1]
    said = C.told(answer(60, 180.0, kind="moon"))
    assert "Europa beside the planet" in said[1] and "a tail to the left" in said[2]


def test_trefoil_is_told_apart_from_coma():
    said = " ".join(C.told(answer(5, trefoil=45)))
    assert "45 nm of trefoil" in said and "Collimating does not take that out" in said


def test_directions_in_words():
    assert [C.side(d) for d in (0, 44, 90, 180, 271, 359, -45)] == ["right", "lower right", "bottom", "left", "top", "right", "upper right"]


def test_the_answer_as_json():
    j = answer(33.333, 12.34).to_json()
    assert j["kind"] == "ring" and j["coma_nm"] == 33.3 and j["grade"] == "slight" and "light" not in j

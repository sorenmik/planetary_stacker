"""Recordings that last longer than the planet's rotation allows: cut into pieces, which are turned and added up (long.py)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from planetary_stacker import long, pipeline
from planetary_stacker.geometry import simulate as sim
from planetary_stacker.geometry.derotate import _along
from planetary_stacker.geometry.planet import PlanetView, outline_for
from planetary_stacker.io.parts import Part
from planetary_stacker.io.recording import Recording
from planetary_stacker.jobs import Job
from planetary_stacker.model import Meta, StackSettings

T0 = sim.utc(2024, 10, 29, 6, 25)
SHAPE = (110, 120)
OUTLINE = outline_for("jupiter", T0, 0.5, 20.0, False, (60.0, 55.0))
CLOUDS = 0.06  # how much brighter or darker than the planet, on average


def _weather() -> np.ndarray:
    """Clouds of some 5° all over the globe, a map with one value for each degree."""
    a = np.random.default_rng(5).normal(size=(181, 360)).astype(np.float32)
    a = cv2.GaussianBlur(np.hstack([a, a, a]), (0, 0), 2.0)[:, 360:721]
    return a / a.std()


WEATHER = _weather()


def jupiter(time: float, body: str = "jupiter", clouds: float = CLOUDS) -> np.ndarray:
    """The planet as it is at this time, with clouds on it that turn with it."""
    img, view = sim.picture(body, time, OUTLINE, SHAPE, blur=0.0)
    lon, lat = view.lonlat(*np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[0])))
    lon, lat = np.nan_to_num(lon).astype(np.float32), np.nan_to_num(lat).astype(np.float32)
    seen = cv2.remap(WEATHER, lon, lat + 90.0, cv2.INTER_LINEAR)
    return cv2.GaussianBlur((img.mean(axis=2) * (1.0 + clouds * seen)).astype(np.float32), (0, 0), 1.2)


class Turning(Recording):
    """Jupiter for some minutes, kept in memory: it turns, trembles a little, and every frame is noisy."""

    def __init__(self, minutes: float, n: int, seed: int = 1, body: str = "jupiter") -> None:
        super().__init__(Path("turning.ser"))
        self.n, self.width, self.height, self.colour, self.full = n, SHAPE[1], SHAPE[0], False, 65535.0
        self.times = T0 + np.linspace(-30.0 * minutes, 30.0 * minutes, n)
        self.drawn = [jupiter(float(t), body) for t in np.linspace(self.times[0], self.times[-1], 41)]
        rng = np.random.default_rng(seed)
        self.move, self.seed = rng.integers(-2, 3, (n, 2)), seed
        for name, v in (("object", body), ("start", float(self.times[0])), ("mid", T0), ("end", float(self.times[-1])),
                        ("scale", 0.5), ("aperture_mm", 250.0), ("north_deg", 20.0), ("mirrored", False),
                        ("time_from", "frames")):
            self.meta.put(name, v, "imager")

    def raw(self, i: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, i])
        a = self.drawn[round(40 * i / max(1, self.n - 1))] + 0.02 + rng.normal(0, 0.03, SHAPE)
        a = np.roll(a, tuple(self.move[i]), (0, 1))
        return (np.clip(a, 0, 1) * 65535).astype(np.uint16)


def stacked(rec: Recording, analysis=None, **settings):
    return pipeline._stack(rec.path, rec, StackSettings(use_flat=False, use_dark=False, percent=60.0, **settings), Job(), analysis)


def kept(stack) -> float:
    """How much of the clouds' contrast in the middle of the disk is left in the stack: 1 is all of it."""
    def middle(a, cx, cy):
        move = np.float32([[1, 0, 60 - cx], [0, 1, 55 - cy]])
        a = cv2.warpAffine(np.asarray(a, np.float32), move, SHAPE[::-1], flags=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
        near = np.hypot(xx - 60, yy - 55) < 0.6 * OUTLINE.radius
        return _along(a / a[near].mean(), view)[near]  # (along the way it turns: the belts do not count)

    view = PlanetView.for_time("jupiter", stack.time, OUTLINE)
    bare = middle(jupiter(stack.time, clouds=0.0), OUTLINE.cx, OUTLINE.cy)
    is_ = middle(stack.image, stack.outline.cx, stack.outline.cy) - bare
    should = middle(jupiter(stack.time), OUTLINE.cx, OUTLINE.cy) - bare
    return float((is_ * should).sum() / (should ** 2).sum())


# --- when, and into what ----------------------------------------------------------------------------------------------


def test_a_recording_is_cut_only_when_it_lasts_much_longer_than_the_rotation_allows():
    meta = Meta()
    meta.put("aperture_mm", 250.0, "imager"), meta.put("scale", 0.2, "imager")
    limit = long.limit_s(meta, "jupiter", T0)
    assert 60 < limit < 180
    assert [long.pieces(k * limit, limit) for k in (1.9, 2.1, 10)] == [1, 3, 10]
    assert long.pieces(None, limit) == long.pieces(600.0, None) == 1
    assert long.pieces_for(meta, "jupiter", 1800.0, T0) > 10
    for body in ("moon", "sun", "venus", "uranus", None):  # nothing on them is seen to turn
        assert long.pieces_for(meta, body, 1800.0, T0) == 1
    assert long.pieces_for(meta, "mars", 120.0, T0) == 1


def test_the_pieces_are_all_of_the_recording_and_no_frame_is_in_two():
    rec = Turning(8, 403)
    parts = long.cut(rec, 4)
    assert len(parts) == 4 and sum(p.n for p in parts) == 403
    assert np.array_equal(np.concatenate([p.times for p in parts]), rec.times)
    assert np.array_equal(parts[2].raw(5), rec.raw(parts[0].n + parts[1].n + 5))
    rec.times[150:] += 600.0  # a pause of ten minutes: pieces without frames are left out
    parts = long.cut(rec, 6)
    assert len(parts) < 6 and all(p.n > 10 for p in parts)


def test_a_time_typed_in_stays_one_that_was_typed_in():
    rec = Turning(4, 40)
    rec.meta["mid"] = type(rec.meta["mid"])(T0, "typed in")
    assert Part(rec, 0, 20).meta.source("mid") == "typed in"


# --- what comes of it -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def twenty_minutes() -> Recording:
    return Turning(20, 500)


def test_a_long_recording_is_sharper_in_pieces_than_in_one_go(twenty_minutes, monkeypatch):
    # its frames were measured before: the impact seen then is taken over, and nothing is measured again at the cuts
    monkeypatch.setattr(long, "_at_cut", None)
    seen = {"frame": 30, "first": 28, "last": 33, "time": float(twenty_minutes.times[30]), "seconds": 1.0, "x": 9.0, "y": 9.0,
            "dx": 5.0, "dy": -4.0, "peak": 0.2, "size": 3.0, "sigma": 20.0}
    st, notes = stacked(twenty_minutes, SimpleNamespace(info={"impacts": [seen]}))
    assert notes.pop(0).startswith("Possible impact") and "latitude" in pipeline.impacts_told(st)[0]
    plain, why = stacked(twenty_minutes, derotate="off")
    assert kept(st) > 0.95 and kept(plain) < 0.85
    # it is about the whole recording
    assert st.frames_total == 500 and st.info["pieces"] >= 3 and st.info["derotated"] and abs(st.time - T0) < 20
    assert st.first < twenty_minutes.times[10] and st.last > twenty_minutes.times[-10]
    assert st.meta.get_value("start") == twenty_minutes.meta.get_value("start") and st.settings.derotate == "auto"
    assert st.outline is not None and st.has_halves
    # its pieces can be looked at one by one
    heads = st.singles.heads
    assert len(heads) == st.info["pieces"] and st.singles.what == "piece" and abs(sum(h["share"] for h in heads) - 1) < 1e-6
    assert [st.singles.load(k).time for k in range(len(heads))] == sorted(st.singles.load(k).time for k in range(len(heads)))
    assert "lasts 20 min" in notes[0] and f"{st.info['pieces']} pieces" in notes[0] and "Turning helped" in notes[1]
    assert any("switched off" in n for n in why) and "pieces" not in plain.info and plain.singles is None


class Over(Turning):
    """The telescope goes to the other side of the pier on the way: the picture is upside down from then on."""

    def __init__(self, at: int) -> None:
        super().__init__(20, 500)
        self.at = at

    def raw(self, i: int) -> np.ndarray:
        a = super().raw(i)
        return a[::-1, ::-1].copy() if i >= self.at else a


@pytest.mark.parametrize("at, told", [(300, False), (170, False), (300, True)])
def test_the_telescope_turned_over_during_a_long_recording(at, told):
    """Within a piece the frames tell, and the smaller part is left out; from piece to piece the stacks do."""
    rec = Over(at)
    if told:
        rec.meta.put("turned_over_s", float(rec.times[at] - rec.times[0]), "imager")
    st, notes = stacked(rec)
    upside = at < 250  # (the picture is laid like the piece in the middle)
    if upside:
        o = st.outline
        o = replace(o, cx=SHAPE[1] - 1 - o.cx, cy=SHAPE[0] - 1 - o.cy, pole_deg=(o.pole_deg + 180) % 360)
        st = replace(st, image=st.image[::-1, ::-1], outline=o)
    assert kept(st) > 0.9 and abs(st.outline.pole_deg - OUTLINE.pole_deg) < 3 and st.outline.mirrored == OUTLINE.mirrored
    assert any("Turning helped" in n for n in notes)
    if not told:
        minutes = {300: "about 12 min", 170: "6 min 4"}[at]  # (48 s; it is found to within a few frames)
        assert any(f"(meridian flip) {minutes}" in n and "The pieces after that were" in n for n in notes)
        assert st.meta.known("north_deg") is None and rec.meta.known("north_deg") == 20.0


def test_a_wrong_image_scale_is_told_once(twenty_minutes):
    rec = Part(twenty_minutes, 0, twenty_minutes.n)
    rec.meta["scale"] = type(rec.meta["scale"])(0.47, "imager")
    st, notes = stacked(rec)
    told, = [n for n in notes if "image scale" in n]
    assert st.info["pieces"] >= 3
    assert told.startswith("Jupiter is ") and "smaller" in told and "0.4700″ per pixel written" in told
    assert abs(st.outline.radius / OUTLINE.radius - 1) < 0.01 and "The measured scale is used" in told
    pieces = [st.singles.load(k) for k in range(len(st.singles.heads))]
    assert st.meta.source("scale") == "measured" and st.scale == pytest.approx(0.50, rel=0.01)
    assert st.scale == st.meta.get_value("scale") and {p.scale for p in pieces} == {st.scale}  # (one scale for all of it)


def test_a_short_recording_is_stacked_exactly_as_before(monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_THREADS", "1")  # (several add up in another order each time: the last digits differ)
    rec = Turning(1.5, 120)
    a, notes = stacked(rec)
    b, _ = stacked(rec, derotate="off")
    assert np.array_equal(a.image, b.image) and np.array_equal(a.half_a, b.half_a)
    assert not any("rotation" in n for n in notes) and "pieces" not in a.info


def test_without_a_date_it_is_stacked_in_one_go_and_says_so(twenty_minutes):
    rec = Part(twenty_minutes, 0, twenty_minutes.n)
    rec.meta["time_from"] = type(rec.meta["object"])("file's date", "file")
    st, notes = stacked(rec)
    assert "pieces" not in st.info and not any("rotation" in n for n in notes)
    assert "type in when it was recorded" in pipeline.look_at(st)[0]  # (a problem: the night tells it too)


def test_pieces_that_cannot_be_used_are_left_out(twenty_minutes, monkeypatch):
    from planetary_stacker.core import gpu, impact, stacker
    real, calls = stacker.stack_recording, []

    def some_clouds(rec, *a, **k):
        calls.append(rec)
        if len(calls) == 2:
            raise ValueError("no frame can be used")
        return real(rec, *a, **k)

    monkeypatch.setattr(stacker, "stack_recording", some_clouds)
    monkeypatch.setattr(gpu, "USE", "on")
    monkeypatch.setattr(gpu, "WORTH", 0)
    monkeypatch.setattr(gpu, "installed", lambda: False)
    monkeypatch.setattr(impact, "LOOK", False)
    st, notes = stacked(twenty_minutes)
    assert "impacts" not in st.info  # (not looked for: that is not "none found")
    assert st.info["pieces"] == len(calls) and any("(1 of them could not be used)" in n for n in notes)
    # what is said about the stacking of the pieces is told, once
    assert len(st.info["notes"]) == 1 and "graphics card" in st.info["notes"][0] and notes.count(st.info["notes"][0]) == 1


def test_an_impact_is_placed_on_the_stack_of_all_pieces():
    """Every piece has its own reference picture. The planet drifted, and the picture turned a little (alt-azimuth mount)."""
    from planetary_stacker.core.impact import place_on
    meta = Meta()
    meta.put("object", "jupiter", "imager")

    def stack(time, outline):
        return SimpleNamespace(time=time, outline=outline, settings=StackSettings(enlarge=1.5), meta=meta, info={})

    whole = stack(T0, OUTLINE.moved(100, 20).scaled(1.5))
    pieces = [stack(T0 - 300, OUTLINE), stack(T0 + 300, replace(OUTLINE, cx=90.0, pole_deg=OUTLINE.pole_deg + 5))]
    view = PlanetView.for_time("jupiter", T0 + 280, pieces[1].outline, "II")
    lon, lat = view.central_meridian + 20.0, -25.0
    x, y, _ = view.pixel(lon, lat)
    e = {"x": float(x), "y": float(y), "dx": float(x) - 90.0, "dy": float(y) - 55.0, "time": T0 + 280}
    for o in (pieces[1].outline, None):  # found in the piece; found at a cut
        whole.info["impacts"] = long._from_middle([e], o)
        long._place_impacts(whole, pieces)
        for _ in range(2):  # (and once more: the user typed in where north is)
            f, = whole.info["impacts"]
            assert abs((f["lon"] - lon + 180) % 360 - 180) < 0.3 and abs(f["lat"] - lat) < 0.3
            place_on(whole)


@pytest.mark.parametrize("minutes", [1.5, 20])
def test_what_does_not_fit_in_the_memory_is_told_before_a_frame_is_read(minutes, monkeypatch):
    rec, read = Turning(minutes, 300), []
    monkeypatch.setattr(rec, "raw", read.append)
    monkeypatch.setenv("PLANETARY_STACKER_MEMORY_GB", "0.000001")
    with pytest.raises(ValueError, match="not enough free memory"):
        stacked(rec)
    assert not read


def test_it_can_be_stopped_between_and_inside_the_pieces(twenty_minutes):
    from planetary_stacker.jobs import Stopped
    said = []

    def on(part, text):
        said.append(text)
        if any("Piece 2" in (t or "") for t in said):
            raise Stopped

    with pytest.raises(Stopped):
        pipeline._stack(twenty_minutes.path, twenty_minutes, StackSettings(use_flat=False, use_dark=False), Job(on), None)


# --- what was made before stays valid ---------------------------------------------------------------------------------


def test_short_recordings_are_the_same_work_as_before_there_was_auto():
    old, new = StackSettings(derotate="off"), StackSettings()
    assert long.settled(new, 1) == old and long.settled(new, 5) == new
    assert long.same_work(old.to_json(), new, 1) and not long.same_work(old, new, 5)
    assert not long.same_work(StackSettings(derotate="off", percent=20.0), new, 1)


def test_a_recipe_saved_before_there_was_auto_gets_it(tmp_path):
    from planetary_stacker.finish.recipe import Recipe, Store
    old = Recipe("Mine", "jupiter", stack=StackSettings(derotate="off", percent=30.0)).to_json()
    (tmp_path / "Mine.json").write_text(json.dumps(old), encoding="utf-8")
    store = Store(tmp_path)
    assert store.get("Mine").stack == StackSettings(percent=30.0)
    store.save(Recipe("Off", "jupiter", stack=StackSettings(derotate="off")))  # said on purpose now: it stays
    assert store.get("Off").stack.derotate == "off"


# --- in a batch -------------------------------------------------------------------------------------------------------


def test_a_batch_makes_a_picture_of_each_piece(twenty_minutes, tmp_path, monkeypatch):
    """From the file to the pictures, with nothing left out."""
    from planetary_imager.capture.naming import write_sidecar
    from planetary_imager.imaging.ser import SerWriter

    from planetary_stacker.night.batch import run_plan
    from planetary_stacker.night.plan import Options, make_plan
    from planetary_stacker.night.scan import scan_folder
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path / "user"))
    rec, path = twenty_minutes, tmp_path / "night" / "long.ser"
    path.parent.mkdir()
    with SerWriter(path, rec.width, rec.height, "MONO", 16, instrument="ZWO ASI290MM", telescope="C11") as w:
        for i in range(rec.n):
            w.write(rec.raw(i), float(rec.times[i]))
    write_sidecar(path.with_suffix(".txt"), {"Object": "jupiter", "Target": "Jupiter", "Sensor": "mono", "Telescope": "C11"})
    said = {"object": "jupiter", "scale": 0.5, "north_deg": 20.0, "mirrored": False}
    options = Options(make_pieces=True, page=False, said={path: said})
    plan = make_plan(scan_folder(path.parent), options)
    assert plan.rows[0].becomes == "5 pieces → 1 derotated"
    report = run_plan(plan, recording_now=lambda: False)
    assert [p.what for p in report.made] == ["picture", "pieces"], [p.problem for p in report.failed + report.left_out]
    whole, pieces = report.made
    stack = pipeline.open_project(whole.project)[0]
    times = [stack.singles.load(k).time for k in range(len(stack.singles))]
    assert len(pieces.files) == stack.info["pieces"] == 5 and long.turned(whole.notes)
    pictures = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in pieces.files.values()]
    assert all(p.dtype == np.uint16 and p.shape[:2] == stack.image.shape[:2] and p.max() > 20000 for p in pictures)
    assert all(np.abs(a.astype(int) - b).max() > 1000 for a, b in zip(pictures, pictures[1:]))  # (it has turned in between)
    assert times == sorted(times) and list(pieces.files) == sorted(pieces.files)
    assert not run_plan(make_plan(scan_folder(path.parent), options), recording_now=lambda: False).made

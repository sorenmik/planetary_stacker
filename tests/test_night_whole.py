"""A night from the folder to the finished files with the real stacking, joining and sharpening: a mosaic of the Moon and the
Sun in H-alpha, all made up and small."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache

import cv2
import numpy as np
import pytest
from planetary_imager.capture.naming import write_sidecar
from planetary_imager.imaging.ser import SerWriter
from test_night import iso

from planetary_stacker import pipeline
from planetary_stacker.jobs import Job
from planetary_stacker.model import FinishSettings, Picture, Stack
from planetary_stacker.night.batch import run_plan
from planetary_stacker.night.plan import WORK, Options, make_plan
from planetary_stacker.night.scan import scan_folder
from planetary_stacker.night.state import FILE

T0 = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc).timestamp()
W, H = 360, 300
AT = [(420, 500), (690, 508), (424, 730), (694, 736)]  # upper left corners of a 2 x 2 mosaic


@pytest.fixture(autouse=True)
def own_folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path_factory.mktemp("user")))
    monkeypatch.setenv("PLANETARY_STACKER_THREADS", "4")
    from planetary_stacker.night import watch as w
    monkeypatch.setattr(w, "imager_folder", lambda: None)


def film(path, clean: np.ndarray, t: float, frames: int, seed: int, **lines) -> None:
    """A recording of a picture (0..1) that trembles, with the imager's .txt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng, (h, w) = np.random.default_rng(seed), clean.shape
    with SerWriter(path, w - 16, h - 16, "MONO", 8) as out:
        for i in range(frames):
            dx, dy = rng.normal(0, 1.2, 2)
            f = cv2.warpAffine(clean, np.array([[1, 0, -8 + dx], [0, 1, -8 + dy]]), (w - 16, h - 16), flags=cv2.INTER_CUBIC)
            out.write(np.clip(f * 230 + 4 + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8), t + i / 10)
    end = t + (frames - 1) / 10
    write_sidecar(path.with_suffix(".txt"), {
        "Camera": "ZWO ASI290MM", "Frames": frames, "Dropped": 0, "Start_UTC": iso(t), "Mid_UTC": iso((t + end) / 2),
        "End_UTC": iso(end), "Exposure_ms": 5.0, "Gain": 100, "Sensor": "mono", "Bayer": "-",
        "Software": "Planetary Imager 0.1.1", **lines})


@lru_cache(1)
def _moon() -> np.ndarray:
    from planetary_stacker.mosaic.trial import moon_picture
    return moon_picture(1500)


def moon(folder, tries: bool = True, count: int = 4):
    """Four tiles; tries: the first was behind clouds and taken again at the end."""
    whole, tiles = _moon(), []
    for k, (x, y) in enumerate(AT[:count]):
        clean = cv2.GaussianBlur(whole[y - 8:y + H + 8, x - 8:x + W + 8], (0, 0), 1.2)
        for t, light in [(T0 + 60 * k, 0.4), (T0 + 400, 1.0)] if k == 0 and tries else [(T0 + 60 * k, 1.0)]:
            name = f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d-%H%M_%S}-Moon-mosaic-r{k // 2:02d}c{k % 2:02d}.ser"
            film(folder / name, clean * light, t, 14, k, Target="Moon", Object="moon", MosaicTile=f"{k + 1}/{count}")
        at = {"x": x + W / 2 - 750, "y": y + H / 2 - 750}
        tiles.append({"index": k, "row": k // 2, "col": k % 2, **at, "status": "done", "mx": at["x"] + 2, "my": at["y"] - 3,
                      "score": 0.9, "file": f"D:\\nowhere\\{name}", "rotation_deg": 0.0, "clear": 1.0})
    path = folder / "mosaic-2026-12-16-2000-tiles.json"
    path.write_text(json.dumps({"started_utc": T0 - 5, "arcsec_per_px": 0.6, "tile_w": W, "tile_h": H, "settings": {},
                                "tiles": tiles}))
    return path


@pytest.fixture
def stacked(monkeypatch):
    """The names of the recordings that are really stacked."""
    names, real = [], pipeline.stack_file

    def stack_file(path, *a, **k):
        names.append(path.name)
        return real(path, *a, **k)

    monkeypatch.setattr(pipeline, "stack_file", stack_file)
    return names


def files(folder) -> set[str]:
    return {p.name for p in folder.rglob("*") if p.is_file()}


def test_a_mosaic_stopped_and_gone_on_with(tmp_path, stacked):
    folder = tmp_path / "Moon" / "2026-12-16"
    moon(folder)
    before = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    options, job = Options(page=False, keep="pictures"), Job()

    def stop(e) -> None:
        if e.kind == "done" and len(stacked) == 2:
            job.stop()

    report = run_plan(make_plan(scan_folder(tmp_path), options), job, stop, recording_now=lambda: False)
    assert report.stopped and len(report.made) == 2 and len(stacked) == 2
    out = folder / "stacked"
    assert len(list((out / WORK).glob("*.stacker"))) == 2  # kept for the mosaic, though stacks are not wanted
    plan = make_plan(scan_folder(tmp_path), options)
    assert [p.state for p in plan.pieces] == ["before", "before", "waiting", "waiting", "waiting"]
    report = run_plan(plan, recording_now=lambda: False)
    assert not report.failed and not report.left_out and len(report.before) == 2 and len(stacked) == 4
    assert len(set(stacked)) == 4 and "2026-12-16-2000_00-Moon-mosaic-r00c00.ser" not in stacked  # (the one behind clouds)
    [last] = [p for p in report.made if p.what == "mosaic"]
    assert files(out) == {FILE, last.files["picture"].name} and "4 tiles joined" in " ".join(last.notes)
    h, w = cv2.imdecode(np.fromfile(last.files["picture"], np.uint8), cv2.IMREAD_UNCHANGED).shape[:2]
    assert abs(w - (694 - 420 + W)) < 6 and abs(h - (736 - 500 + H)) < 6
    assert {p: p.stat().st_mtime_ns for p in before} == before  # the recordings and the list are only read
    assert run_plan(make_plan(scan_folder(tmp_path), options), recording_now=lambda: False).made == [] and len(stacked) == 4


def test_a_mosaic_stopped_while_it_is_joined(tmp_path, stacked):
    folder = tmp_path / "Moon" / "2026-12-16"
    moon(folder, tries=False, count=2)
    job = Job(lambda done, text: job.stop() if "Sharpening the mosaic" in text else None)
    options = Options(page=False)
    report = run_plan(make_plan(scan_folder(tmp_path), options), job, recording_now=lambda: False)
    assert report.stopped and len(stacked) == 2
    assert not [n for n in files(folder / "stacked") if n.startswith("mosaic") or ".part" in n]
    report = run_plan(make_plan(scan_folder(tmp_path), options), recording_now=lambda: False)
    assert len(stacked) == 2 and [p.what for p in report.made] == ["mosaic"]
    st = Stack.load(report.made[0].files["project"])
    assert st.info["mosaic"]["tiles"] and st.scale == pytest.approx(0.6, abs=0.02)


def test_the_sun_in_halpha(tmp_path):
    from planetary_stacker.sun.rotation import Axis
    from planetary_stacker.sun.trial import SunView, draw, surface
    clean = draw(surface(3), SunView(168.0, 167.0, 125.0, Axis(15, 4)), (336, 336))
    for k in range(2):
        film(tmp_path / "Sun" / "2026-12-16" / f"2026-12-16-110{k}_0-Sun-Ha.ser", clean, T0 - 32400 + 60 * k, 20, k,
             Target="Sun", Object="sun", Filter="Ha")
    said = []
    plan = make_plan(scan_folder(tmp_path), Options())
    assert [p.what for p in plan.pieces] == ["picture"] * 2
    report = run_plan(plan, on_event=lambda e: said.append(str(e)), recording_now=lambda: False)
    assert not report.failed, said
    looks = []
    for p in report.made:
        head = pipeline.read_project_head(p.files["project"])
        assert head["recipe"]["object"] == "sun-halpha"
        a = cv2.imdecode(np.fromfile(p.files["picture"], np.uint8), cv2.IMREAD_UNCHANGED)
        assert a.ndim == 3 and a[140:200, 140:200, 2].mean() > 1.5 * a[140:200, 140:200, 0].mean()  # gold: more red than blue
        looks.append(a[140:200, 140:200].mean())
    assert max(looks) / min(looks) < 1.05
    text = report.page.read_text(encoding="utf-8")
    assert "Sun" in text and str(tmp_path) not in text and tmp_path.as_posix() not in text


def test_a_folder_that_cannot_be_written_is_told_before_the_work(monkeypatch, tmp_path):
    from planetary_stacker.finish.recipe import Recipe
    (tmp_path / "notes").write_text("a file, not a folder")

    def work(*_a, **_k):
        raise RuntimeError("stacking has begun")

    monkeypatch.setattr(pipeline, "stack_file", work)
    with pytest.raises(ValueError, match="cannot be saved in .*notes: a file is in the way. Choose another folder"):
        pipeline.process_recording(tmp_path / "a.ser", Recipe("a"), out_dir=tmp_path / "notes")
    with pytest.raises(RuntimeError):
        pipeline.process_recording(tmp_path / "a.ser", Recipe("a"), out_dir=tmp_path / "new" / "results")
    assert [p.name for p in tmp_path.iterdir()] == ["notes"]  # (nothing was made only to try)


def test_a_recording_stacked_alone_is_looked_at_too(monkeypatch, tmp_path):
    """Over-exposed was only said about a night's recordings, not about one that is stacked by itself."""
    from planetary_stacker.finish.recipe import Recipe
    y, x = np.mgrid[0:80, 0:80]
    disk = np.where(np.hypot(y - 40, x - 40) < 25, 1.0, 0.02).astype(np.float32)
    white = Stack(disk, disk, disk, np.ones_like(disk), black=0.02)
    monkeypatch.setattr(pipeline, "stack_file", lambda *_a, **_k: (white, ["something else"]))
    monkeypatch.setattr(pipeline, "finish_stack", lambda *_a, **_k: Picture(disk, FinishSettings()))
    monkeypatch.setattr(pipeline, "write_results", lambda *_a, **_k: None)
    made = pipeline.process_recording(tmp_path / "a.ser", Recipe("a"))
    assert made.notes[0].startswith("100 % of the disk is over-exposed") and made.notes[1:] == ["something else"]
    white.image = disk * 0.7
    assert pipeline.look_at(white) == []

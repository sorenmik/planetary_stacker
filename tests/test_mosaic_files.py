"""From the files of a mosaic to the finished picture: the imager's list, moved files, tries it has forgotten, stacks made
earlier."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from planetary_stacker import pipeline
from planetary_stacker.mosaic.make import MosaicOptions, make_mosaic
from planetary_stacker.mosaic.trial import moon_picture

T0 = 1.7974e9
W, H = 360, 300
AT = [(420, 500), (690, 508), (424, 730), (694, 736)]  # upper left corners of a 2 x 2 mosaic


def _record(path, moon, x, y, start, dim=1.0, frames=14, seed=0):
    from planetary_imager.imaging.ser import SerWriter
    rng = np.random.default_rng(seed)
    clean = cv2.GaussianBlur(moon[y - 8:y + H + 8, x - 8:x + W + 8], (0, 0), 1.2) * dim
    with SerWriter(path, W, H, "MONO", 8) as w:
        for i in range(frames):
            dx, dy = rng.normal(0, 1.2, 2)
            f = cv2.warpAffine(clean, np.array([[1, 0, -8 + dx], [0, 1, -8 + dy]]), (W, H), flags=cv2.INTER_CUBIC)
            w.write(np.clip(f * 230 + 4 + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8), start + i / 30)


def _name(k: int, start: float, end="") -> str:
    return f"{datetime.fromtimestamp(start, timezone.utc):%Y-%m-%d-%H%M_%S}-Moon-mosaic-r{k // 2:02d}c{k % 2:02d}{end}.ser"


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """Four tiles; the first was behind clouds and taken again. The list names files in a folder that is not there (it was
    copied)."""
    folder = tmp_path_factory.mktemp("night")
    moon = moon_picture(1500)
    tiles = []
    _record(folder / _name(0, T0 + 5), moon, *AT[0], T0 + 5, dim=0.4, seed=9)
    for k, (x, y) in enumerate(AT):
        start = T0 + 60 * (k + 1)
        name = _name(k, start)
        _record(folder / name, moon, x, y, start, seed=k)
        at = {"x": x + W / 2 - 750, "y": y + H / 2 - 750}
        tiles.append({"index": k, "row": k // 2, "col": k % 2, **at, "status": "done", "mx": at["x"] + 2, "my": at["y"] - 3,
                      "score": 0.9,
                      "file": f"D:\\nowhere\\{name}", "rotation_deg": 0.0, "clear": 1.0})
    _record(folder / _name(1, T0 + 80 * 3600), moon, *AT[1], T0 + 80 * 3600, seed=20)  # of another night: does not belong to it
    path = folder / "mosaic-2026-12-16-1200-tiles.json"
    path.write_text(json.dumps({"started_utc": T0, "arcsec_per_px": 0.6, "tile_w": W, "tile_h": H, "settings": {},
                                "tiles": tiles}))
    return folder, path


def test_the_list_is_enough(night):
    folder, path = night
    before = {p: (p.stat().st_size, p.stat().st_mtime) for p in folder.iterdir() if p.is_file()}
    said = []
    from planetary_stacker.jobs import Job
    made = make_mosaic([path], job=Job(lambda d, t: said.append((d, t))), options=MosaicOptions(on_map=False, workers=3))
    text = " ".join(made.notes)
    assert "Tile 1 was recorded twice: the second is used, the other was behind clouds." in text
    assert "4 tiles joined" in text and len(made.sources) == 5
    h, w = made.stack.image.shape
    assert abs(w - (694 - 420 + W)) < 6 and abs(h - (736 - 500 + H)) < 6
    assert made.picture.image.shape == (h, w) and made.stack.scale == pytest.approx(0.6, abs=0.01)
    assert set(made.files) == {"picture", "stack", "project"}
    assert all(f.exists() and f.parent == folder / "stacked" for f in made.files.values())
    assert made.files["project"].name == "mosaic-2026-12-16-1200.stacker"
    assert {p: (p.stat().st_size, p.stat().st_mtime) for p in before} == before
    assert all(a[0] <= b[0] + 1e-9 for a, b in zip(said, said[1:])) and any("Tile 2 of 5" in t for _, t in said)
    # opened again it still knows its tiles
    stack, recipe, _ = pipeline.open_project(made.files["project"])
    assert len([t for t in stack.info["mosaic"]["tiles"] if t["state"] == "placed"]) == 4 and stack.surface
    # the brightness is that of the Moon, joined without a step
    assert stack.info["mosaic"]["light_after"] < 0.01

    # a second time the tiles need not be stacked again; and as the batch does it: the list, and the tiles' stacks
    kept = sorted((folder / "stacked" / "mosaic-2026-12-16-1200-tiles").glob("*.stacker"))
    assert len(kept) == 5
    pipeline_stack, pipeline.stack_file = pipeline.stack_file, None
    try:
        again = make_mosaic([path], options=MosaicOptions(on_map=False, use={1: 1}))
        third = make_mosaic([path, *kept[1:]], folder / "out", None, MosaicOptions(on_map=False))
    finally:
        pipeline.stack_file = pipeline_stack
    assert any("the first is used, as you chose" in n for n in again.notes)
    assert again.files["project"].name == "mosaic-2026-12-16-1200_2.stacker"
    assert third.files["picture"].parent == folder / "out" and np.allclose(third.stack.image, made.stack.image, atol=1e-6)


def test_without_a_list_and_with_a_broken_file(night, tmp_path):
    folder, _ = night
    files = [folder / _name(k, T0 + 60 * (k + 1)) for k in range(2)]
    for f in files:
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "broken.ser").write_bytes(b"no recording at all")
    made = make_mosaic([tmp_path / files[0].name, tmp_path / "broken.ser", tmp_path / files[1].name],
                       options=MosaicOptions(on_map=False, keep_tiles=False))
    assert made.stack.image.shape[1] > 1.5 * W and any("broken.ser is left out" in n for n in made.notes)
    assert not list((tmp_path / "stacked").glob("*-tiles"))


def test_a_tile_with_brackets_in_its_name_is_stacked_once(night, tmp_path, monkeypatch):
    from planetary_stacker.jobs import Job
    from planetary_stacker.mosaic.make import _stack_tile
    file = tmp_path / "Moon [IR] 1.ser"
    file.write_bytes((night[0] / _name(0, T0 + 60)).read_bytes())
    s, _, _ = _stack_tile(file, tmp_path / "tiles", MosaicOptions(), Job())
    monkeypatch.setattr(pipeline, "stack_file", None)
    again, _, _ = _stack_tile(file, tmp_path / "tiles", MosaicOptions(), Job())
    assert np.array_equal(s.image, again.image) and len(list((tmp_path / "tiles").iterdir())) == 1


def test_what_cannot_be_done_is_said(tmp_path):
    bad = tmp_path / "mosaic-1-tiles.json"
    bad.write_text("{")
    with pytest.raises(ValueError, match="cannot be read"):
        make_mosaic([bad])
    bad.write_text(json.dumps({"tiles": [{"index": 0, "row": 0, "col": 0, "x": 0, "y": 0, "file": "gone.ser"}]}))
    with pytest.raises(ValueError, match="no recording"):
        make_mosaic([bad])


def test_enlarged_tiles_have_the_scale_of_their_own_px(night):
    """The list gives the recording's scale; a stack made twice as large has half as many arcseconds in a pixel."""
    from planetary_stacker.model import StackSettings
    folder, path = night
    made = make_mosaic([path], options=MosaicOptions(on_map=False, keep_tiles=False, stack=StackSettings(enlarge=2.0)))
    assert made.stack.image.shape[1] > 2 * 1.5 * W
    assert made.stack.scale == pytest.approx(0.3, rel=0.02)

import numpy as np
import pytest

from planetary_stacker.jobs import Job, Stopped
from planetary_stacker.model import FinishSettings, Meta, Outline, Stack, StackSettings


def test_a_better_source_wins_and_a_worse_one_does_not():
    m = Meta()
    m.put("scale", 0.1, "measured")
    m.put("scale", 0.2, "assumed")
    assert m.get_value("scale") == 0.1
    m.put("scale", 0.3, "imager")
    assert m.get_value("scale") == 0.3 and m.source("scale") == "imager"
    m.put("scale", None, "typed in")
    assert m.get_value("scale") == 0.3 and m.get_value("nothing", 7) == 7


def test_what_is_only_assumed_is_not_known():
    m = Meta()
    m.put("north_from", "assumed", "imager")
    m.put("north_deg", 0.0, "assumed")
    assert m.known("north_deg") is None and m.known("nothing") is None and m.get_value("north_deg") == 0.0
    m.put("north_deg", 0.0, "typed in")
    assert m.known("north_deg") == 0.0


def test_a_stack_comes_back_as_it_was(tmp_path):
    rng = np.random.default_rng(1)
    a, b = (rng.random((20, 30, 3), np.float32) for _ in range(2))
    m = Meta()
    m.put("object", "jupiter", "imager")
    s = Stack((a + b) / 2, a, b, np.ones((20, 30), np.float32), time=5.0, frames_used=3, frames_total=9, scale=0.1,
              outline=Outline(15, 10, 8, 0.93, 20.0), meta=m, settings=StackSettings(percent=12.0), info={"note": "è"})
    t = Stack.load(s.save(tmp_path / "x.npz"))
    assert np.array_equal(t.image, s.image) and np.array_equal(t.half_b, b) and t.outline == s.outline
    assert t.meta == m and t.settings == s.settings and t.info == s.info and t.colour and not list(tmp_path.glob("*.part"))


def test_a_damaged_project_file_is_one_plain_error(tmp_path):
    import zipfile

    from planetary_stacker import pipeline
    from planetary_stacker.finish.recipe import Recipe
    from planetary_stacker.io import singles
    from planetary_stacker.long import derotated_in
    a, path = np.zeros((8, 8), np.float32), tmp_path / "x.stacker"
    pipeline.save_project(path, Stack(a, a, a, a), Recipe("Mine"), [tmp_path / "x.ser"])
    whole = path.read_bytes()
    assert pipeline.open_project(path)[1].name == "Mine"
    for wrong in (whole[:-300], b"", b"something else", "{}", "[1]", '{"recipe": []}', '{"recipe": {}}'):
        if isinstance(wrong, bytes):
            path.write_bytes(wrong)
        else:
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("project.json", wrong)
        with pytest.raises(ValueError, match="x.stacker is damaged, or not a file of this program"):
            pipeline.open_project(path)
        assert not derotated_in(path) and not singles.lost(path)


def test_a_full_disk_is_left_without_half_a_file(tmp_path, monkeypatch):
    import zipfile

    from planetary_stacker.finish.recipe import Recipe
    from planetary_stacker.pipeline import save_project

    def full(*_a, **_k):
        raise OSError(28, "No space left on device")

    a = np.zeros((20, 30), np.float32)
    s = Stack(a, a, a, a)
    monkeypatch.setattr(zipfile.ZipFile, "writestr", full)  # (the stack is written, what belongs to it is not)
    with pytest.raises(OSError, match="No space"):
        save_project(tmp_path / "x.stacker", s, Recipe("a"), [])
    monkeypatch.setattr(np, "savez", lambda f, **_k: f.write(b"half") and full())
    with pytest.raises(OSError, match="No space"):
        save_project(tmp_path / "x.stacker", s, Recipe("a"), [])
    assert not list(tmp_path.iterdir())


def test_settings_of_a_newer_version_are_read(caplog):
    assert FinishSettings.from_json(FinishSettings(strength=0.5).to_json() | {"new": 1}).strength == 0.5
    assert StackSettings.from_json({"percent": 5, "new": 1}).percent == 5
    # a word that only the newer one knows: the usual one (the Sun could not be finished with it)
    s = FinishSettings.from_json({"sun_colour": "blue", "method": "new", "sun_light": "calcium", "gamma": 2.0})
    assert s == FinishSettings(gamma=2.0) and "sun_colour='blue'" in caplog.text and "calcium" in caplog.text
    assert StackSettings.from_json({"derotate": "new", "rounds": 3}) == StackSettings(rounds=3)
    a = np.zeros((8, 8), np.float32)
    head = Stack(a, a, a, a, outline=Outline(3, 4, 2), scale=0.1).head()
    head = head | {"new": 1, "outline": head["outline"] | {"new": 1}}
    s = Stack.from_head(head, image=a, half_a=a, half_b=a, weight=a)
    assert (s.outline, s.scale) == (Outline(3, 4, 2), 0.1)


def test_an_outline_on_an_enlarged_picture():
    o = Outline(9.5, 9.5, 5).scaled(2)  # (the middle of 20 px is the middle of 40 px)
    assert (o.cx, o.cy, o.radius) == (19.5, 19.5, 10)


def test_progress_of_parts_and_stopping():
    seen = []
    job = Job(lambda done, text: seen.append((round(done, 3), text)))
    p = job.part(0.5, 1.0).part(0.0, 0.5)
    p.step(0.5, "Aligning")
    p.step(2.0)
    assert seen == [(0.625, "Aligning"), (0.75, "Aligning")]
    job.stop()
    with pytest.raises(Stopped):
        p.step(0.9)

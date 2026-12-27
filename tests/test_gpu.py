"""Stacking on the graphics card. What needs a card is skipped where the package wgpu or a card is missing; that the processor
takes over whenever something is wrong is tested everywhere."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("PLANETARY_STACKER_THREADS", "4")

from test_core import Turning, colour_recording, recording  # noqa: E402

from planetary_stacker.core import gpu, stacker  # noqa: E402
from planetary_stacker.core.analyse import analyse  # noqa: E402
from planetary_stacker.jobs import Job, Stopped  # noqa: E402
from planetary_stacker.model import StackSettings  # noqa: E402


@pytest.fixture(autouse=True)
def small_ones_too(monkeypatch):
    monkeypatch.delenv("PLANETARY_STACKER_GPU", raising=False)
    monkeypatch.setattr(gpu, "WORTH", 0)


@pytest.fixture(scope="module")
def mono():
    rec, _, _ = recording(n=80)
    return rec, analyse(rec, StackSettings())


@pytest.fixture
def card():
    pytest.importorskip("wgpu")
    try:
        return gpu.card("on")
    except Exception as e:  # noqa: BLE001 (no driver, a computer without a screen ...)
        pytest.skip(f"no graphics card: {e}")


@pytest.fixture
def helper_that(monkeypatch):
    """Has the next helper process run other lines first (or only them)."""
    def runs(lines: str, then: str = "gpu_chip.helper()") -> None:
        text = f"import os, sys, time\nfrom planetary_stacker.core import gpu_chip\n{lines}\n{then}"
        monkeypatch.setattr(gpu, "installed", lambda: True)
        monkeypatch.setattr(gpu, "_command", lambda: [sys.executable, "-c", text])
        gpu._let_go()

    yield runs
    gpu._let_go()


def notes(st) -> list[str]:
    return [n for n in st.info["notes"] if "graphics card" in n]


def stack(rec, analysis, how: str, monkeypatch, settings: StackSettings | None = None, job: Job | None = None, **more):
    monkeypatch.setattr(gpu, "USE", how)
    return stacker.stack_recording(rec, settings or StackSettings(), job, analysis, **more)


def same_numbers(a, b) -> bool:
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("image", "half_a", "half_b", "weight"))


def same_picture(a, b) -> bool:
    """99.9 % of the pixels agree to 20 millionths of the brightness. At a frame's very edge the last digit of its position
    decides whether it counts for a pixel: single pixels may be further apart."""
    ok, bright = b.weight > 0.05 * b.weight.max(), float(np.quantile(b.image, 0.995))
    for k in ("image", "half_a", "half_b"):
        off = np.abs(getattr(a, k) - getattr(b, k))[ok] / bright
        if np.quantile(off, 0.999) > 2e-5 or off.max() > 1e-2:
            return False
    return True


# without a card -------------------------------------------------------------------------------------------------------------


def test_it_is_off_unless_asked_for(monkeypatch):
    assert gpu.USE == "off" and gpu.asked_for() == "off"
    for said, meant in (("1", "on"), ("ON", "on"), ("0", "off"), ("dx12", "d3d12"), ("Vulkan", "vulkan"), ("", "off")):
        monkeypatch.setenv("PLANETARY_STACKER_GPU", said)
        assert gpu.asked_for() == meant
    monkeypatch.setenv("PLANETARY_STACKER_GPU", "off")
    monkeypatch.setattr(gpu, "USE", "on")
    assert gpu.asked_for() == "off"


def test_the_command_line_asks_for_it(monkeypatch):
    from planetary_stacker import cli
    from planetary_stacker.__main__ import parser
    monkeypatch.setattr(gpu, "USE", "off")
    seen = []

    def stack(_a) -> int:
        """Stands in for the command."""
        seen.append(gpu.asked_for())
        return 0

    monkeypatch.setitem(cli.COMMANDS, "stack", stack)
    for more in ([], ["--graphics-card"]):
        assert cli.run(parser().parse_args(["stack", "video.ser", *more])) == 0
    assert seen == ["off", "on"]


def test_without_the_package_the_processor_does_it_and_says_so(mono, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_THREADS", "1")  # the order in which frames are added up is then always the same
    monkeypatch.setitem(sys.modules, "wgpu", None)  # as if it was not there
    settings = StackSettings(percent=60)
    off, on = (stack(*mono, how, monkeypatch, settings) for how in ("off", "on"))
    assert same_numbers(off, on)
    assert notes(on) == ["The graphics card was not used: the package wgpu is not installed. The processor did the work."]
    assert on.info["graphics_card"] is None and notes(off) == []


def test_small_recordings_do_not_wake_the_card(mono, monkeypatch):
    monkeypatch.setattr(gpu, "WORTH", 4e8)
    monkeypatch.setattr(gpu, "_start", lambda how: pytest.fail("the card was opened"))
    st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert st.info["graphics_card"] is None and notes(st) == []


@pytest.mark.parametrize("lines, said", [
    ("os._exit(3)", "it stopped working"),
    ("os.abort()", "it stopped working"),
    ("def no(how): raise gpu_chip.NotHere('no graphics card was found that can do this')\ngpu_chip.open_card = no",
     "no graphics card was found that can do this"),
    ("def no(how): raise RuntimeError('driver')\ngpu_chip.open_card = no", "it failed (RuntimeError)"),
    ("gpu_chip.open_card = lambda how: time.sleep(60)", "it did not answer")])
def test_whatever_happens_to_the_helper_the_processor_does_it(mono, monkeypatch, helper_that, lines, said):
    helper_that(lines)
    if "sleep" in lines:
        monkeypatch.setattr(gpu, "PATIENCE", 3)
    st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert notes(st) == [f"The graphics card was not used: {said}. The processor did the work."] and st.frames_used > 10
    assert not gpu._lock.locked() and gpu._helper is None


def test_a_busy_card_is_not_waited_for(mono, monkeypatch):
    with gpu._lock:
        st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert len(notes(st)) == 1 and "busy with another recording" in notes(st)[0]


# with a card ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("settings", [StackSettings(), StackSettings(percent=50, enlarge=1.5),
                                      StackSettings(percent=70, same_frames=True)])
def test_the_picture_is_the_processors(card, mono, monkeypatch, settings):
    on, off = (stack(*mono, how, monkeypatch, settings) for how in ("on", "off"))
    assert on.info["graphics_card"] == card, on.info["notes"]
    assert same_picture(on, off)
    assert on.frames_used == off.frames_used and abs(on.time - off.time) < 0.05
    assert on.info["match"] == pytest.approx(off.info["match"], abs=2e-3)
    assert on.settings.percent == off.settings.percent


@pytest.mark.parametrize("colour", ["raw", "debayer"])
def test_colour(card, monkeypatch, colour):
    rec, _ = colour_recording()
    settings = StackSettings(percent=80, colour=colour)
    a = analyse(rec, settings)
    on, off = (stack(rec, a, how, monkeypatch, settings) for how in ("on", "off"))
    assert on.info["graphics_card"] == card, on.info["notes"]
    assert same_picture(on, off)


def test_with_geometry(card, mono, monkeypatch):
    settings = StackSettings(percent=60, derotate="frames")
    turning = Turning(float(mono[0].times[0]), 2.0)  # up to 3 px during the recording
    on, off = (stack(*mono, how, monkeypatch, settings, geometry=turning) for how in ("on", "off"))
    assert on.info["derotated"]
    assert on.info["graphics_card"] == card, on.info["notes"]
    assert same_picture(on, off)


def test_sixteen_bits_and_floats(card, mono, monkeypatch):
    rec, a = mono

    class Sixteen(type(rec)):
        def __init__(self):
            self.__dict__.update(rec.__dict__)
            self.full = 65535.0

        def raw(self, i):
            return rec.raw(i).astype(np.uint16) * 257

    class Half:
        def apply(self, f, roi=None):
            return f * np.float32(0.5)

    settings = StackSettings(percent=60)
    for r, calibration in ((Sixteen(), None), (rec, Half())):
        on, off = (stack(r, a, how, monkeypatch, settings, calibration=calibration) for how in ("on", "off"))
        assert on.info["graphics_card"] == card, on.info["notes"]
        assert same_picture(on, off)


LOSES = """add = gpu_chip.Chip.add
def loses(self, slot, n, hf):
    self.batches = getattr(self, "batches", 0) + 1
    if self.batches == 3:
        self.d.destroy()
        {then}
    add(self, slot, n, hf)
gpu_chip.Chip.add = loses"""


@pytest.mark.parametrize("then, said", [
    ("pass", "it failed (GPUValidationError)"),
    # writing into memory that is gone: there wgpu's library ends the whole process instead of giving an error
    ("gone = self.ring.queue[0][0]; gone.destroy(); gone.write_mapped(b'1234', 0)", "it stopped working")])
def test_a_card_that_gets_lost(card, mono, monkeypatch, helper_that, then, said):
    helper_that(LOSES.format(then=then))
    monkeypatch.setattr(gpu, "BATCH_FRAMES", (2, 8))
    st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert notes(st) == [f"The graphics card was not used: {said}. The processor did the work."] and st.frames_used > 10
    assert not gpu._lock.locked()
    monkeypatch.undo()
    monkeypatch.setattr(gpu, "WORTH", 0)
    assert stack(*mono, "on", monkeypatch, StackSettings(percent=60)).info["graphics_card"] == card  # with a new helper


def test_another_picture_is_not_taken(card, mono, monkeypatch, helper_that):
    helper_that("sh = gpu_chip.sh\nsh.SMALL = sh.SMALL.replace('v / f32(G * G)', 'v / f32(G * G) + f32(x % 3)')")
    st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert len(notes(st)) == 1 and "was not the same" in notes(st)[0] and st.info["graphics_card"] is None


@pytest.fixture
def limited(card, monkeypatch):
    """A card that gives only so many bytes in one piece."""
    def to(size: int) -> None:
        gpu.card("on")
        monkeypatch.setattr(gpu._helper, "limits", {"max-buffer-size": size, "max-storage-buffer-binding-size": size})

    yield to


def test_a_small_card(card, mono, monkeypatch, limited):
    limited(10_000)
    st = stack(*mono, "on", monkeypatch, StackSettings(percent=60))
    assert len(notes(st)) == 1 and "too large for its memory" in notes(st)[0]


def test_shares_in_several_pieces_of_memory(card, mono, monkeypatch, limited):
    limited(2 * 2 * 4 * mono[0].width * mono[0].height + 100)
    on, off = (stack(*mono, how, monkeypatch) for how in ("on", "off"))
    assert on.info["graphics_card"] == card, on.info["notes"]
    assert len(on.info["percent_tried"]) > 2 and same_picture(on, off)


def test_the_helper_is_kept_and_the_program_never_loads_wgpu(card, mono, monkeypatch):
    before = gpu._helper.process.pid
    assert stack(*mono, "on", monkeypatch, StackSettings(percent=60)).info["graphics_card"] == card
    assert gpu._helper.process.pid == before and "wgpu.backends.wgpu_native" not in sys.modules


def test_stopping(card, mono, monkeypatch):
    seen = []

    def progress(done, text):
        seen.append(done)
        if text == "Stacking" and done > 0.3:
            job.stop()

    job = Job(progress)
    with pytest.raises(Stopped):
        stack(*mono, "on", monkeypatch, StackSettings(percent=60), job)
    assert not gpu._lock.locked() and seen and gpu._helper is None

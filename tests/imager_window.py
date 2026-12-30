"""No test: the real window of Planetary Imager, which records with its simulated camera for test_from_the_imager.py.

    python tests/imager_window.py CASE FOLDER

It runs as a program of its own, so that its settings, its clock and the end of the case "killed" touch nothing else. The
recordings go to FOLDER/captures. FOLDER/meant.json says what is true about them: read from the simulated sky, the simulated camera
and the clock, never from the files or from what writes them."""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

CASE, FOLDER = sys.argv[1], Path(sys.argv[2])
OUT = FOLDER / "captures"
os.environ["PLANETARY_IMAGER_DIR"] = str(FOLDER / "imager")  # its settings, not the user's
os.environ["QT_QPA_PLATFORM"] = "offscreen"


def _offline(*a, **k):
    raise OSError("no network in tests")


def _local_only(real):
    def f(self, *a):
        to = a[-1]
        return real(self, *a) if isinstance(to, (str, bytes)) or to[0] in ("127.0.0.1", "::1", "localhost") else _offline()
    return f


for _name in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, _name, _local_only(getattr(socket.socket, _name)))
socket.getaddrinfo = _offline

import planetary_imager.config as config  # noqa: E402
import planetary_imager.hardware.sim.camera as sim_camera  # noqa: E402
from planetary_imager.control.field import is_mirrored, north_angle_of  # noqa: E402
from planetary_imager.gui import main_window  # noqa: E402
from planetary_imager.hardware.cameras import registry  # noqa: E402
from planetary_imager.hardware.cameras.zwo.driver import ZwoCamera  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

assert FOLDER.resolve() in Path(config.SETTINGS_FILE).resolve().parents, config.SETTINGS_FILE
main_window.ask_close = main_window.ask_disconnect = lambda parent, what: True
ZwoCamera.hangs_after_s = 20.0  # (the first simulated picture takes its time)
_sim = registry.BACKENDS["sim"]
registry.backends = lambda: [_sim]  # (no camera that happens to be plugged in)
APP = QApplication([])


def wait(seconds: float, until=None) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        APP.processEvents()
        if until is not None and until():
            return
        time.sleep(0.005)
    if until is not None:
        raise SystemExit(f"{CASE}: waited {seconds:.0f} s in vain")


class Clock:
    """The computer's clock as the simulated camera sees it, set forward or back."""

    ahead = 0.0

    def __getattr__(self, name):
        return getattr(time, name)

    def time(self) -> float:
        return time.time() + Clock.ahead


class Window:
    def __init__(self, camera: str, **settings) -> None:
        self.w = main_window.MainWindow(config.Settings(**{
            "out_dir": str(OUT), "lookback_s": 0.0, "focal_mm": 2500.0, "barlow": 1.5, "aperture_mm": 254.0,
            "telescope": "Trial 254", "roi_size": "480x400", "roi_keeper": False, "exposure_ms": 8.0, "seconds_auto": False,
            "clock_check": False, "end_sound": False, "grs_auto": False, **settings}))
        self.w.show()
        self.w.cam_combo.setCurrentText(camera)
        self.w.cam_btn.setChecked(True)
        wait(60, lambda: self.w.ctx.engine is not None and self.w.ctx.engine.frames > 0)
        o = self.sky.optics
        o.focus_pos, o.seeing_fwhm, o.adc_dispersion, o.drift_ra, o.drift_dec = o.best_focus, 0.8, 0.0, 0.0, 0.0

    @property
    def sky(self):
        return self.w.ctx.sky

    def truth(self) -> dict:
        """What the sky and the camera are like now."""
        c, m = self.w.ctx.camera, self.sky._sensor_rotation()
        return {"camera": c.info.name, "exposure_ms": c.get_control("exposure") / 1000, "gain": c.get_control("gain"),
                "scale": self.sky.pixel_scale(c.info), "aperture_mm": self.sky.optics.aperture_mm,
                "north_deg": north_angle_of(m), "mirrored": is_mirrored(m)}

    def record(self, seconds: float, repeat: int = 1, act=None) -> dict:
        """Press Record. act(seconds since then) is called all the time."""
        s = self.w.sequence
        s.frames.setValue(0)
        s.seconds.setValue(seconds)
        s.repeat.setValue(repeat)
        s.interval.setValue(0)
        wait(1.0)
        true, began = {}, time.time()
        s.start()

        def over() -> bool:
            if not true and self.w.ctx.engine.recording:  # (not before: the exposure and the gain are held from now on)
                true.update(self.truth())
            if act is not None:
                act(time.time() - began)
            return time.time() - began > 1 and not self.w.ctx.sequencer.active and not self.w.ctx.engine.recording

        wait(60 + 2 * repeat * seconds, over)
        return true | {"after": began + Clock.ahead, "before": time.time() + Clock.ahead}


def whole() -> dict:
    """Two recordings of one sequence with everything set that can be told, the camera turned and north set by hand."""
    win = Window("Simulator ASI178MC", view_north_angle=335.0, view_mirrored=True)
    win.sky.optics.camera_angle_deg = 25.0
    return win.record(4, repeat=2)


def flip() -> dict:
    """An equatorial mount goes over to the other side of the pier after two thirds of the recording."""
    win = Window("Simulator ASI178MC")
    win.w.mount_combo.setCurrentText("Simulator")
    win.w.mount_btn.setChecked(True)
    wait(30, lambda: win.w.ctx.mount is not None and win.w.ctx.sky_angle is not None and win.w.ctx.sky_angle.read() is not None)
    flipped = []

    def act(t: float) -> None:
        if t > 4 and not flipped:
            flipped.append(time.time())
            win.w.simulator._flip()

    return win.record(6, act=act) | {"flipped": flipped[0]}


def night() -> dict:
    """Mono recordings through R, G and B on both sides of 0:00 UTC. R and G are picked as the filter, B is in the target's name."""
    win = Window("Simulator ASI462MM")
    sim_camera.time = Clock()
    glass, out, midnight = win.w.simulator.filter, {}, datetime(2026, 12, 31, tzinfo=timezone.utc)
    for name, minutes in (("R", -3), ("G", -1), ("B", 1)):
        Clock.ahead = (midnight + timedelta(minutes=minutes) - datetime.now(timezone.utc)).total_seconds()
        win.sky.time_offset, win.sky._scene = timedelta(seconds=Clock.ahead), None
        glass.setCurrentIndex(glass.findData(name))
        assert win.w.capture.filter_name() == name
        if name == "B":
            win.w.capture.filter.setCurrentText("")
            win.w.capture.target.setText("Jupiter B")
        wait(1.0)
        out[name] = win.record(3)
    return out


def killed() -> dict:
    """The program dies while it records."""
    win, began = Window("Simulator ASI178MC"), time.time()

    def act(t: float) -> None:
        if t > 4:
            (FOLDER / "meant.json").write_text(json.dumps(win.truth() | {"after": began, "before": time.time()}))
            os._exit(1)

    win.record(30, act=act)
    raise SystemExit("it did not die")


FOLDER.mkdir(parents=True, exist_ok=True)
meant = {"whole": whole, "flip": flip, "night": night, "killed": killed}[CASE]()
(FOLDER / "meant.json").write_text(json.dumps(meant))
os._exit(0)  # (the window need not close in good order)

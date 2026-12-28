"""Starts the window."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path


def run(paths: list[str]) -> int:
    """Open the window, with these folders or files (else the last night)."""
    from .. import report

    report.start()
    try:
        app = make_app()
        from .main_window import MainWindow
        from .settings import Settings

        settings = Settings.load()
        w = MainWindow(settings)
        report.on_error = lambda text: w.session._soon.emit(lambda: w.log_line("⚠ Something went wrong inside the program: "
                                                                               f"{text}"))
        w.showMaximized()
        if report.crashed_last_time():
            w.log_line("⚠ The program ended by itself the last time. “Report a problem” has the details")
        w.news.look()
        if paths:
            w.open_paths(paths)
        elif settings.open_last and settings.recent and Path(settings.recent[0]).exists():
            w.open_paths([settings.recent[0]])
        return app.exec()
    finally:
        report.stop()


def make_app():
    """The QApplication with the imager's look. Before any window is made."""
    import cv2
    from planetary_imager.gui import theme
    from PySide6.QtWidgets import QApplication

    from .widgets import MORE_STYLE

    # the program works in threads of its own; splitting small operations over all cores costs more than it saves
    cv2.setNumThreads(2)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Planetary Stacker")
    if not app.property("themed"):  # (again would mean: every widget there is gets its style anew)
        theme.apply(app)
        app.setStyleSheet(app.styleSheet() + MORE_STYLE)
        app.setProperty("themed", True)
    return app


def smoke_test() -> int:
    """The build's check: open the window, stack a small simulated recording, quit. 0: all well."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.environ["PLANETARY_STACKER_DIR"] = str(Path(tmp) / "user")
        try:
            return _smoke(Path(tmp))
        finally:
            os.environ.pop("PLANETARY_STACKER_DIR", None)


def _smoke(folder: Path) -> int:
    from .trial import small_night

    app = make_app()
    from .main_window import MainWindow
    from .settings import Settings

    small_night(folder / "night", recordings=1, frames=60)
    w = MainWindow(Settings(measure_at_once=False, check_updates=False))
    w.show()
    w.open_paths([str(folder / "night")])
    end, begun = time.monotonic() + 90, False
    code = 1
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
        p = w.session.current
        if p is not None and not begun:
            begun = True
            w.run_this()
        if p is not None and p.after is not None:
            code = 0
            break
        if p is not None and p.error:
            break
    print("smoke test: " + ("stacked and sharpened a small recording" if code == 0
                            else "no picture: " + (w.log.toPlainText() or "too slow")), flush=True)
    w.ask_close = lambda _what: True
    w.ask_unsaved = lambda _n: "discard"
    w.close()
    app.processEvents()
    return code

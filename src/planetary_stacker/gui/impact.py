"""Tells the user that something may have hit the planet: a window that comes up by itself, plays the small animation of the flash
and leads to its frames. All impacts that are found while it is open are in the same window."""
from __future__ import annotations

import html
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from planetary_imager.gui import theme
from PySide6.QtWidgets import QApplication, QFrame, QLabel

from . import backend
from .viewer import Viewer
from .widgets import tip

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .session import Piece

GUIDE = "user-guide.md#13-a-possible-impact"


class ImpactWindow(Viewer):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win)
        self.of: dict[str, tuple[str, dict]] = {}  # the animation's file -> (the recording's key, the impact)
        self._told: set[tuple[str, int]] = set()  # (recording, frame // 100): each is told once
        self._scratch: tempfile.TemporaryDirectory | None = None
        self.head = QLabel("")
        self.head.setWordWrap(True)
        self.head.setContentsMargins(14, 10, 14, 10)
        self.head.setFrameShape(QFrame.Shape.NoFrame)
        self.head.linkActivated.connect(lambda _: self.win.show_help(GUIDE))
        self.layout().insertWidget(0, self.head)
        self.work_b.setText("Show the frames")
        win.session.night_changed.connect(self._can_show)

    def tell(self, p: Piece, events: Sequence[dict], again: bool = False) -> None:
        """Makes the animations that are not there yet, then comes up. again: also when it was told before (the user asks)."""
        new = [e for e in events if again or (p.key, e["frame"] // 100) not in self._told]
        if not new or p.path is None:
            return
        for e in new if not again else ():
            self.win.log_line(f"⚠ {p.title}: {backend.impact_text(e)}")
        self._told |= {(p.key, e["frame"] // 100) for e in new}
        if self._scratch is None:
            self._scratch = tempfile.TemporaryDirectory(prefix="impact", ignore_cleanup_errors=True)
        s = self.win.session
        path, folder, scratch = p.path, backend.results_folder(p.path, s.settings, s.night), Path(self._scratch.name)
        if p.key not in s.pieces and p.project is not None:  # (its folder is closed: the night is another one now)
            folder = p.project.parent

        def make(job) -> list[Path]:
            n = len(new)
            return [backend.impact_film(path, e, folder, p.file_name, scratch, job.part(k / n, (k + 1) / n))
                    for k, e in enumerate(new)]

        def made(files: list[Path]) -> None:
            if p.key not in s.pieces:  # (another folder was opened meanwhile: the window would come up over something else)
                self._told -= {(p.key, e["frame"] // 100) for e in new}  # (it does so when its folder is open again)
                for f in files:
                    kept = "" if f.parent == folder else " (until this program is closed)"
                    self.win.log_line(f"The animation of the possible impact in {path.name}: {f}{kept}")
                return
            for f, e in zip(files, new):
                self.of[str(f)] = p.key, e
            items = [(f, "possible impact") for f in self.of]
            quiet = not self.win.isActiveWindow()
            if self.isVisible() and not again:  # (what is being looked at stays)
                self.items = items
                self.next_b.setEnabled(self.at < len(items) - 1)
            else:
                self.look_at(items, str(files[0]))
            if quiet:
                QApplication.alert(self)

        def failed(text: str) -> None:
            self.win.log_line(f"⚠ The animation of the possible impact could not be made: {text}")

        work, key = self.win.work, f"impact {p.key}"
        if not work.ahead(key, make, made, failed):  # (beside a batch that runs; else after what waits)
            work.start("Making the animation of the impact", make, made, failed, key=key)

    def _load(self) -> None:
        super()._load()
        _, e = self.of[str(self.file())]
        self.setWindowTitle(f"Possible impact · {self.file().name}")
        self.head.setText(
            f"<b>{html.escape(backend.impact_text(e))}.</b><br>It may be an impact, or a satellite that flashed in the sunlight. "
            "The curve below the picture shows how bright the marked place was. "
            f"<a href='guide' style='color:{theme.ORANGE_HI}'>What to do now</a>")
        self.work_b.setText("Show the frames")
        self._can_show()

    def _can_show(self) -> None:
        """The frames can be looked at while the folder of the recording is open."""
        if self.at < 0:
            return
        there = self.of[str(self.file())][0] in self.win.session.pieces
        self.work_b.setEnabled(there)
        tip(self.work_b, "Go through the frames around the flash on the Quality tab, with the place marked." if there else
            "The folder with this recording is not open any more. Open it again to look at the frames.")

    def _film_picture(self, i: int) -> None:
        super()._film_picture(i)
        self.view.title = ""  # (the time stands in the picture, and the file's name below it)

    def _work_on(self) -> None:
        key, _ = self.of[str(self.file())]
        self.close()
        self.win.show_impact_frames(key)

    def clean_up(self) -> None:
        self._let_go()
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None

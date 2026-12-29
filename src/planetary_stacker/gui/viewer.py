"""A window of its own to look at what is finished: a picture, or an animation that plays. It comes up when one of the finished
pictures on the Batch tab is clicked, and goes through all of them."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

from . import backend
from .picture import PictureBar, PictureView
from .player import Player
from .widgets import button, tip

if TYPE_CHECKING:
    from .main_window import MainWindow


class Viewer(QDialog):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setWindowTitle("Finished pictures")
        self.resize(max(720, round(win.width() * 0.7)), max(560, round(win.height() * 0.85)))
        self.items: list[tuple[str, str]] = []  # (file, what stands under it on the Batch tab)
        self.at = -1
        self.film: backend.Film | None = None
        self.view = tip(PictureView(), "Mouse wheel: zoom around the pointer. Drag: move it when it is larger than the window. "
                                       "Double-click: the whole picture, or 100 %.")
        self.bar = PictureBar(self.view)
        self.bar.compare_b.hide()  # (there is one picture, and nothing is drawn over it)
        self.bar.marks_b.hide()
        self.player = Player(self.view)
        self.player.shown.connect(self._film_picture)
        self.back_b = button("◀", "The finished picture before.\nKey: ←", lambda: self.go(-1))
        self.back_b.setAccessibleName("The one before")
        self.next_b = button("▶", "The next finished picture.\nKey: →", lambda: self.go(1))
        self.next_b.setAccessibleName("The next one")
        self.name = QLabel("")
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.work_b = button("Edit on the Sharpen tab", "", self._work_on)
        self.other_b = button("Open in another program", "Open the file with the program your computer has for it.",
                              lambda: self._open(self.file()))
        self.folder_b = button("Open the folder", "Show the folder with the results.", lambda: self._open(self.file().parent))
        self.close_b = button("Close", "Key: Esc", self.close)
        row = QHBoxLayout()
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(8)
        for w in (self.back_b, self.next_b):
            row.addWidget(w)
        row.addSpacing(6)
        row.addWidget(self.name, 1)
        for w in (self.work_b, self.folder_b, self.other_b, self.close_b):
            row.addWidget(w)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)
        for keys, do in ((("Space",), lambda: self.player.toggle() if self.film is not None else None),
                         (("+", "="), lambda: self.view.step_zoom(1)), (("-",), lambda: self.view.step_zoom(-1)),
                         (("Z",), self.view.toggle_fit), (("Left",), lambda: self.go(-1)), (("Right",), lambda: self.go(1))):
            for k in keys:
                QShortcut(QKeySequence(k), self).activated.connect(do)

    # -- what it shows -------------------------------------------------------------------------
    def file(self) -> Path:
        return Path(self.items[self.at][0])

    def look_at(self, items: Sequence[tuple[str, str]], file: str) -> None:
        """items: (file, what it is) of all that are finished; file: the one that was clicked."""
        self.items = list(items)
        self.at = next((k for k, i in enumerate(self.items) if i[0] == file), 0)
        self.view.set_zoom("fit")
        self.show()
        self.raise_()
        self.activateWindow()
        self._load()

    def go(self, d: int) -> None:
        if 0 <= self.at + d < len(self.items):
            self.at += d
            self._load()

    def _load(self) -> None:
        file, what = self.file(), self.items[self.at][1].removeprefix("▶ ")
        film = backend.is_film(file)
        self._let_go()
        self.view.clear()
        self.view.empty_text = "Opening the animation …" if film else "Opening …"
        self.bar.hide()
        self.back_b.setEnabled(self.at > 0)
        self.next_b.setEnabled(self.at < len(self.items) - 1)
        piece = backend.piece_number(file) is not None
        self.work_b.setText("Open on the Animate tab" if film else "Open on the Derotate tab" if piece else "Edit on the Sharpen tab")
        tip(self.work_b, "Play it on the Animate tab, where you can create another one." if film else
            "Show this piece on the Derotate tab, with its noise, its finest detail and how much it counts in the sum." if piece
            else "Open it on the Sharpen tab, to change its sharpening and its colours.")
        self.work_b.setEnabled(film or self.win.project_of(file) is not None)
        self.name.setText(file.name)
        self.name.setToolTip(str(file))
        self.setWindowTitle(f"{what[:1].upper()}{what[1:]} · {file.name}")

        def done(got) -> None:
            if not self.isVisible() or self.at < 0 or self.file() != file:
                if film:
                    got.close()
                return
            if film:
                self._play(got)
            else:
                self.view.set_picture(got)
            self.bar.setVisible(True)
            self.bar.show_state()

        def failed(text: str) -> None:
            if self.at >= 0 and self.file() == file:
                self.view.empty_text = text
                self.view.update()

        self.win.work.preview(f"viewer {type(self).__name__}",  # (the window about an impact is one of these too)
                              lambda job: backend.open_film(file, job) if film else backend.open_picture(file),
                              done, failed, title=f"Opening {file.name}")

    def _play(self, film: backend.Film) -> None:
        self.film = film
        self.player.end = film.of.end
        self.player.set_speed(film.of.fps)
        self.player.set_pictures(film.pictures)
        self.player.show_up(True)
        self.player.play()

    def _film_picture(self, i: int) -> None:
        if self.film is not None and i < len(self.film.pictures):
            self.view.title = self.film.title(i)
            self.view.set_picture(self.film.pictures[i])

    def _let_go(self) -> None:
        self.player.stop()
        self.player.show_up(False)
        self.player.pictures = ()
        film, self.film = self.film, None
        if film is not None:
            film.close()

    # -- what can be done with it ------------------------------------------------------------------
    def _work_on(self) -> None:
        file = self.file()
        self.close()
        self.win.work_on(file)

    def _open(self, path: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def done(self, result: int) -> None:  # (Esc, and Close)
        self._let_go()
        self.view.clear()
        super().done(result)

    def closeEvent(self, e) -> None:  # noqa: N802
        self._let_go()
        self.view.clear()
        super().closeEvent(e)

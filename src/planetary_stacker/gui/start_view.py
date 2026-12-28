"""What is there before a night is open: how to begin, the folders of the last times, and a simulated night to try it with
(tryit.py)."""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from planetary_imager.gui import theme
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout, QWidget

from .. import tryit
from .widgets import button, clear_layout, elided_path, note, style, tip

TRY, STOP = "Try it with a simulated night", "■ Stop"
KEY = "try it"  # of its work
TWICE_S = 0.8


class StartView(QWidget):
    def __init__(self, folder: Callable[[], None], files: Callable[[], None], paths: Callable[[list[str]], None]) -> None:
        super().__init__()
        self.paths = paths
        self._making = None  # the work that makes the simulated night
        self._began = 0.0
        style(self, "start", "background: #000000;")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        out = QVBoxLayout(self)
        out.addStretch(1)
        box = QFrame()
        style(box, "startView", f"background: rgba(10, 10, 12, 235); border: 1px solid {theme.BORDER}; border-radius: 8px;")
        box.setFixedWidth(430)
        out.addWidget(box, 0, Qt.AlignmentFlag.AlignHCenter)
        out.addStretch(1)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(6)
        title = QLabel("Open a night")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style(title, "startTitle", "font-size: 15pt; border: none;")
        lay.addWidget(title)
        lay.addWidget(self._line("Drop a folder with recordings on this window, or"))
        self.folder_b = button("Open a folder…", "All recordings in it are shown on a timeline: of one evening, or of many.",
                               folder, main=True)
        self.folder_b.setStyleSheet(theme.action_button_stylesheet() + "QPushButton { font-size: 13pt; padding: 12px; }")
        lay.addSpacing(6)
        lay.addWidget(self.folder_b)
        self.files_b = button("Single recordings, or a picture made earlier…",
                              "SER and AVI files, a .stacker file to go on with, or a finished stack of another program: "
                              "linear, not sharpened yet, as .tif, .png or .fits.", files)
        lay.addWidget(self.files_b)
        lay.addSpacing(8)
        self.recent_head = self._line("The last ones")
        lay.addWidget(self.recent_head)
        self.recent = QVBoxLayout()
        self.recent.setSpacing(2)
        lay.addLayout(self.recent)
        lay.addSpacing(8)
        lay.addWidget(self._line("No recordings yet?"))
        self.try_b = button(TRY, "", self._try)
        lay.addWidget(self.try_b)
        self.try_note = self._line("")
        lay.addWidget(self.try_note)
        lay.addSpacing(4)
        lay.addWidget(self._line("The recordings are only read, never changed."))
        self.guide_b = button("User guide", "From the first night to the finished animation, step by step.\nIt is in Help too, "
                                            "at the top right.", lambda: self.window().show_help("User guide"))
        self.guide_b.setFlat(True)
        lay.addWidget(self.guide_b, 0, Qt.AlignmentFlag.AlignHCenter)
        self._show_try()
        self.fill([])

    # -- a simulated night -----------------------------------------------------------------
    def _show_try(self) -> None:
        """The button and the line below it, while it is made and otherwise."""
        t, where = self._making, tryit.night_folder()
        self.try_b.setText(STOP if t else TRY)
        if t:
            tip(self.try_b, "Stop making the simulated night. The recordings that are finished stay; the next time it goes on "
                            "from there.")
            self.try_note.setText(f"{t.text or 'Making a simulated night'}: {t.at * 100:.0f} %")
            return
        tip(self.try_b, f"Makes the recordings of a simulated evening and opens them: the half Moon in {tryit.TILES} "
                        f"overlapping pictures, Jupiter {tryit.JUPITERS} times within an hour, Saturn, and clouds in two of "
                        "them. The next time the same recordings are opened.\n"
                        f"They need about {tryit.SIZE_MB} MB in the folder {where}. Delete it when you no longer want it.")
        self.try_note.setText("Jupiter, Saturn and the Moon. Nothing is needed for it.")

    def _try(self) -> None:
        win = self.window()
        if self._making is not None:
            if time.monotonic() - self._began > TWICE_S:  # (the second click of a double-click is not "Stop")
                win.work.stop(KEY)
            return
        self._began = time.monotonic()

        def done(folder: Path) -> None:
            win.log_line(f"The simulated night is in {folder} (about {tryit.SIZE_MB} MB). Delete the folder when you no longer "
                         "want it")
            if self.isVisible():  # (not when something else was opened meanwhile)
                self.paths([str(folder)])

        def ended() -> None:
            self._making = None
            win.work.changed.disconnect(self._show_try)
            self._show_try()

        self._making = win.work.start("Making a simulated night", lambda job: tryit.make_night(job=job), done,
                                      lambda text: win.log_line("⚠ " + text), ended, key=KEY)
        win.work.changed.connect(self._show_try)
        self._show_try()

    @staticmethod
    def _line(text: str) -> QLabel:
        lab = note(text)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        style(lab, "startNote", f"color: {theme.MUTED}; border: none;")
        return lab

    def fill(self, recent: list[str]) -> None:
        clear_layout(self.recent)
        some = [p for p in recent if Path(p).exists()][:5]
        for p in some:
            b = tip(QPushButton(elided_path(p, 52)), p)
            b.setFlat(True)
            b.setStyleSheet("QPushButton { border: none; background: transparent; padding: 3px; } QPushButton:hover { color: "
                            "#ffa333; }")
            b.clicked.connect(lambda _=False, p=p: self.paths([p]))
            self.recent.addWidget(b)
        self.recent_head.setVisible(bool(some))

"""What is there before a night is open: how to begin, and the folders of the last times."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from planetary_imager.gui import theme
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout, QWidget

from .widgets import button, clear_layout, elided_path, note, style, tip


class StartView(QWidget):
    def __init__(self, folder: Callable[[], None], files: Callable[[], None], paths: Callable[[list[str]], None]) -> None:
        super().__init__()
        self.paths = paths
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
                              "SER and AVI files, or a .stacker file to go on with.", files)
        lay.addWidget(self.files_b)
        lay.addSpacing(8)
        self.recent_head = self._line("The last ones")
        lay.addWidget(self.recent_head)
        self.recent = QVBoxLayout()
        self.recent.setSpacing(2)
        lay.addLayout(self.recent)
        lay.addSpacing(4)
        lay.addWidget(self._line("The recordings are only read, never changed."))
        self.fill([])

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

"""The line under the timeline: what is being done, how far it is and how long it still takes; green when it is done."""
from __future__ import annotations

from dataclasses import dataclass

from planetary_imager.gui import theme
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from .widgets import tip

GROUND = {"working": "#1b4356", "night": theme.RECORDING, "done": theme.SAVED, "failed": "#5b1f1f"}


@dataclass(frozen=True)
class Line:
    kind: str = "off"  # "off" | "working" | "night" | "done" | "failed"
    text: str = ""
    right: str = ""  # its parts are joined by " · "; the last go first when there is no room
    at: float = 1.0  # how much of the line is filled


class ProgressLine(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.line = Line()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.fontMetrics().height() + 12)
        self.setAccessibleName("Progress")
        tip(self, "What is being done, how far it is and how long it still takes. Green: done. Red: the whole night is being "
                  "made.\n"
                  "S/N: how far the fine detail stands above the noise. Detail: the finest that is real.")

    def show_line(self, line: Line) -> None:
        if line != self.line:
            self.line = line
            self.setAccessibleDescription(f"{line.text} {line.right}")
            self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        s, p = self.line, QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.PANEL))
        if s.kind in GROUND:
            p.fillRect(QRectF(0, 0, w * min(1.0, max(0.0, s.at)), h), QColor(GROUND[s.kind]))
        p.setPen(QColor(theme.MUTED if s.kind == "off" else theme.TEXT))
        area, fm = self.rect().adjusted(10, 0, -10, 0), self.fontMetrics()
        p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   fm.elidedText(s.text, Qt.TextElideMode.ElideRight, area.width()))
        room = area.width() - fm.horizontalAdvance(s.text) - 20
        parts = s.right.split(" · ") if s.right else []
        while parts and fm.horizontalAdvance(" · ".join(parts)) > room:
            parts.pop()
        p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, " · ".join(parts))

"""Choose by eye: six versions of the same place beside each other. Click the best one, or press 1 to 6."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .picture import BOX, Pixels
from .widgets import BAD_RED, OK_GREEN

GAP = 6


class Version:
    def __init__(self, name: str, image: np.ndarray, settings: object = None, remark: str = "", good: bool = True) -> None:
        self.name, self.pixels, self.settings, self.remark, self.good = name, Pixels(image), settings, remark, good


class ChooseView(QWidget):
    picked = Signal(int)  # 0..5: this one was clicked
    taken = Signal(int)  # double-clicked: use it

    def __init__(self) -> None:
        super().__init__()
        self.versions: list[Version] = []
        self.chosen = -1
        self.scale = 1.0  # screen px per px of the picture
        self.centre: QPointF | None = None  # the place all of them show, px of the picture
        self._press: QPointF | None = None
        self._from = QPointF()
        self._dragged = False
        self._hover = -1
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(320, 220)
        self.setAccessibleName("Six versions to choose from")
        self.setAccessibleDescription("Click the version that looks best, or press 1 to 6. Drag to look around, wheel to zoom.")

    def set_versions(self, versions: Sequence[Version], chosen: int = -1) -> None:
        old = self.versions[0].pixels.shape if self.versions else None
        self.versions, self.chosen = list(versions), chosen
        if self.versions and (self.centre is None or self.versions[0].pixels.shape != old):
            h, w = self.versions[0].pixels.shape
            self.centre = QPointF(w / 2, h / 2)
            cell = self._cells()[0]
            self.scale = max(1.0, min(cell.width() / w, cell.height() / h) * 1.7) / self.devicePixelRatioF()
        self.update()

    def choose(self, i: int) -> None:
        if 0 <= i < len(self.versions):
            self.chosen = i
            self.update()
            self.picked.emit(i)

    def _cells(self) -> list[QRectF]:
        w, h = (self.width() - 4 * GAP) / 3, (self.height() - 3 * GAP) / 2
        return [QRectF(GAP + (k % 3) * (w + GAP), GAP + (k // 3) * (h + GAP), w, h) for k in range(6)]

    def _at(self, pos: QPointF) -> int:
        return next((k for k, c in enumerate(self._cells()) if c.contains(pos) and k < len(self.versions)), -1)

    # -- the mouse ---------------------------------------------------------------------
    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.centre is not None:
            self._press, self._from, self._dragged = e.position(), QPointF(self.centre), False

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._press is None:
            k = self._at(e.position())
            if k != self._hover:
                self._hover = k
                self.setCursor(Qt.CursorShape.PointingHandCursor if k >= 0 else Qt.CursorShape.ArrowCursor)
                self.update()
            return
        d = e.position() - self._press
        if abs(d.x()) + abs(d.y()) > 5:
            self._dragged = True
        if self._dragged:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.centre = self._inside(self._from - d / self.scale)
            self.update()

    def _inside(self, c: QPointF) -> QPointF:
        h, w = self.versions[0].pixels.shape
        cell = self._cells()[0]
        mx, my = min(w / 2, cell.width() / 2 / self.scale), min(h / 2, cell.height() / 2 / self.scale)
        return QPointF(min(w - mx, max(mx, c.x())), min(h - my, max(my, c.y())))

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._press is None:
            return
        self._press = None
        k = self._at(e.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if k >= 0 else Qt.CursorShape.ArrowCursor)
        if not self._dragged and k >= 0:
            self.choose(k)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        k = self._at(e.position())
        if k >= 0:
            self.choose(k)
            self.taken.emit(k)

    def leaveEvent(self, _e) -> None:  # noqa: N802
        self._hover = -1
        self.update()

    def wheelEvent(self, e) -> None:  # noqa: N802
        if self.centre is not None and self.versions:
            k = 1.25 if e.angleDelta().y() > 0 else 0.8
            self.scale = min(16.0, max(0.2, self.scale * k))
            self.centre = self._inside(self.centre)
            self.update()
        e.accept()

    # -- drawing --------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))
        if not self.versions:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "The six versions are being made …")
            return
        dpr = self.devicePixelRatioF()
        bold = QFont(self.font())
        bold.setBold(True)
        for k, (cell, v) in enumerate(zip(self._cells(), self.versions)):
            h, w = v.pixels.shape
            s, c = self.scale, self.centre
            x0, y0 = c.x() - cell.width() / 2 / s, c.y() - cell.height() / 2 / s
            x1, y1 = x0 + cell.width() / s, y0 + cell.height() / s
            p.save()
            p.setClipRect(cell)
            p.fillRect(cell, QColor(0, 0, 0))
            if x1 > 0 and y1 > 0 and x0 < w and y0 < h:
                img, at = v.pixels.cut(max(0.0, x0), max(0.0, y0), min(w, x1), min(h, y1), s * dpr, None)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s * dpr < 3)
                p.drawImage(QRectF(cell.x() + (at.x() - x0) * s, cell.y() + (at.y() - y0) * s, at.width() * s, at.height() * s),
                            img)
            p.restore()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            on = k == self.chosen
            edge = theme.ORANGE if on else "#7a4510" if k == self._hover else "#1c1712"
            p.setPen(QPen(QColor(edge), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(cell.adjusted(1, 1, -1, -1), 4, 4)
            colour = theme.ORANGE_HI if on else theme.TEXT
            r = self._tag(p, bold, f"{k + 1}", cell.topLeft() + QPointF(7, 7), colour, more=v.name)
            if v.remark:
                w_ = p.fontMetrics().horizontalAdvance(v.remark) + 16
                if r.right() + w_ + 12 < cell.right():
                    self._tag(p, self.font(), v.remark, QPointF(cell.right() - w_ - 7, cell.top() + 7), OK_GREEN if v.good
                              else BAD_RED)
        text = f"{self.scale * dpr * 100:.0f} % · all six show the same place · drag to look around"
        p.setFont(self.font())
        w_ = p.fontMetrics().horizontalAdvance(text) + 16
        self._tag(p, self.font(), text, QPointF(self.width() - w_ - 12, self.height() - p.fontMetrics().height() - 18),
                  theme.TEXT)

    def _tag(self, p: QPainter, font: QFont, text: str, at: QPointF, colour: str, more: str = "") -> QRectF:
        """A text on a dark ground; more: a second one behind it in the normal font."""
        p.setFont(font)
        w = p.fontMetrics().horizontalAdvance(text)
        p.setFont(self.font())
        fm = p.fontMetrics()
        extra = fm.horizontalAdvance(more) + 10 if more else 0
        r = QRectF(at.x(), at.y(), w + extra + 16, fm.height() + 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(BOX)
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor(colour))
        base = r.top() + 3 + fm.ascent()
        if more:
            p.drawText(QPointF(r.left() + 8 + w + 10, base), more)
        p.setFont(font)
        p.drawText(QPointF(r.left() + 8, base), text)
        return r

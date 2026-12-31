"""Is the telescope in collimation? A window that measures the recording in the picture (core/collimation.py) and says what to do. It
stays open while one collimates: record, check, turn a screw, record again."""
from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from . import backend
from .widgets import AutoSpin, Card, Elided, button, combo, copy_tips_to_labels, note, tip

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .session import Piece

GUIDE = "user-guide.md#14-is-the-telescope-in-collimation"
HOW_TO = ("Record a bright star out of focus for a minute: it must be a ring with a clear shadow in its middle, and not white. A star "
          "in focus will do too, and so will a planet with a small moon beside it.")


class LightView(QWidget):
    """The average picture of the star, with the ring that was measured and an arrow to where the star has to be moved."""

    def __init__(self) -> None:
        super().__init__()
        self.answer = None
        self._img: QImage | None = None
        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_answer(self, c) -> None:
        self.answer, self._img = c, None
        if c is not None and c.light is not None:
            grey = np.ascontiguousarray((255 * np.clip(c.light, 0, 1) ** (0.8 if c.kind == "ring" else 0.5)).astype(np.uint8))
            h, w = grey.shape
            self._img = QImage(grey.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        self.update()

    def arrow(self) -> float | None:
        """Its direction, degrees; None: nothing to do."""
        c = self.answer
        return (c.coma_deg + 180) % 360 if c is not None and c.grade in ("slight", "out", "far out") else None

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG))
        if self._img is None:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Not checked yet")
            return
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        size = min(self.width(), self.height())
        at = QRectF((self.width() - size) / 2, (self.height() - size) / 2, size, size)
        p.drawImage(at, self._img)
        k, c = size / self._img.width(), self.answer
        middle = at.center()
        p.setBrush(Qt.BrushStyle.NoBrush)
        far = 0.30 * size
        if c.ring is not None:
            p.setPen(QPen(QColor(theme.ORANGE), 1.2))
            middle = at.topLeft() + QPointF(c.ring.x + 0.5, c.ring.y + 0.5) * k
            p.drawEllipse(middle, c.ring.radius * k, c.ring.radius * k)
            p.drawEllipse(middle + QPointF(*c.ring.hole) * k, c.ring.inner * k, c.ring.inner * k)
            far = c.ring.radius * k + 6
        a = self.arrow()
        if a is None:
            return
        to = QPointF(math.cos(math.radians(a)), math.sin(math.radians(a)))
        side = QPointF(-to.y(), to.x())
        start, tip_ = middle + to * far, middle + to * min(far + 0.17 * size, 0.49 * size)
        p.setPen(QPen(QColor(theme.ORANGE_HI), 3))
        p.drawLine(start, tip_ - to * 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ORANGE_HI))
        p.drawPolygon(QPolygonF([tip_, tip_ - to * 13 + side * 7, tip_ - to * 13 - side * 7]))


class CollimationWindow(QDialog):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win, Qt.WindowType.Window)
        self.win = win
        self.setWindowTitle("Collimation")
        self.resize(820, 520)
        self.answers: dict[str, object] = {}  # the recording's key -> Collimation, or why it cannot be told
        self.piece: Piece | None = None
        self.running = ""  # the key of the one that is being checked
        self.name = Elided()
        self.view = tip(LightView(), "The average of all frames of the star, or of the moon beside the planet. The circles are the ring "
                                     "and the shadow in its middle, as they were measured. The arrow points to where the star has to be "
                                     "moved with the mount before you turn the screws.")
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.what = combo([("As the recording says", None), ("A star", "star"), ("A moon of Jupiter", "jupiter"),
                           ("A moon of Saturn", "saturn")],
                          "What is measured. Choose it when the recording does not say what it shows, or says it wrongly.")
        self.aperture = AutoSpin(20, 2000, "How wide the opening of the telescope is. Planetary Imager writes it into the recording's "
                                           "text file; other programs often do not.", 1, 0, " mm")
        self.obstruction = AutoSpin(0, 70, "How wide the shadow of the secondary mirror is, in percent of the aperture: about 34 % in "
                                           "most Schmidt-Cassegrains, 20 to 25 % in many Newtonians. A star out of focus shows it by "
                                           "itself. For a star in focus and a moon the answer is surer when you type it in.", 1, 0, " %")
        self.scale = AutoSpin(0.01, 5, "How much sky one pixel sees. Known from the text file of the recording. With a moon it is "
                                       "measured on the planet.", 0.01, 3, " ″/px")
        card = Card("What is measured")
        card.field("Measure", self.what)
        card.field("Aperture", self.aperture)
        card.field("Obstruction", self.obstruction)
        card.field("Image scale", self.scale)
        copy_tips_to_labels(card)
        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(self.name)
        right.addWidget(self.text, 1)
        right.addWidget(card)
        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self.view, 1)
        body.addLayout(right, 1)
        self.check_b = button("Check the collimation", "Measure the recording that is in the picture. A star takes some seconds, a moon "
                                                       "up to a minute.", self.check, main=True)
        self.help_b = button("How to collimate", "Open the user guide where it says how to record the star and which way to turn.",
                             lambda: self.win.show_help(GUIDE))
        foot = QHBoxLayout()
        for w in (self.check_b, self.help_b):
            foot.addWidget(w)
        foot.addStretch(1)
        foot.addWidget(button("Close", "Key: Esc", self.close))
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(note("Directions are those of the picture, as the recording has it."))
        lay.addLayout(foot)
        win.session.current_changed.connect(self.fill)
        win.session.night_changed.connect(self.fill)

    def open(self) -> None:  # noqa: A003
        self.fill()
        self.show()
        self.raise_()
        self.activateWindow()

    def fill(self) -> None:
        """What is known of the recording that is in the picture now, and its answer if it was checked before."""
        p = self.win.session.current
        self.piece = p = p if p is not None and p.kind == "recording" and p.path is not None else None
        meta = p.meta if p is not None else None
        shadow = meta.get_value("obstruction") if meta else None
        for spin, found in ((self.aperture, meta and meta.get_value("aperture_mm")), (self.obstruction, shadow and 100 * shadow),
                            (self.scale, meta and meta.get_value("scale"))):
            spin.set(spin.value(), found or None)  # (what was typed stays: it is the same telescope)
        self.name.setText(p.title if p is not None else "")
        self._show()

    def _show(self) -> None:
        p = self.piece
        got = self.answers.get(p.key) if p is not None else None
        good = got is not None and not isinstance(got, str)
        self.view.show_answer(got if good else None)
        if p is None:
            self.text.setText("Choose a recording on the timeline.")
        elif self.running == p.key:
            self.text.setText("Measuring …")
        elif got is None:
            self.text.setText(html.escape(HOW_TO))
        elif not good:
            self.text.setText(f"<b>It cannot be told.</b><br><br>{html.escape(got)}")
        else:
            first, *more = backend.collimation_text(got)
            rest = "".join(f"<br><br>{html.escape(t)}" for t in [*more, *(f"⚠ {n}." for n in got.notes)])
            self.text.setText(f"<b>{html.escape(first)}</b>{rest}")
        self.check_b.setEnabled(p is not None and not self.running)

    def check(self) -> None:
        p = self.piece
        if p is None or self.running:
            return
        shadow = self.obstruction.value()
        typed = {"aperture_mm": self.aperture.value(), "obstruction": None if shadow is None else shadow / 100,
                 "scale": self.scale.value() or p.typed.get("scale"), "body": self.what.currentData() or p.object}
        path, self.running = p.path, p.key
        self._show()

        def done(got) -> None:
            self.answers[p.key] = got
            self.win.log_line(f"Collimation, {p.title}: {got if isinstance(got, str) else backend.collimation_text(got)[0]}")

        def failed(text: str) -> None:
            self.answers[p.key] = text

        def ended() -> None:
            self.running = ""
            self._show()

        self.win.work.start("Checking the collimation", lambda job: backend.collimation(path, job, **typed), done, failed, ended,
                            key="collimation")

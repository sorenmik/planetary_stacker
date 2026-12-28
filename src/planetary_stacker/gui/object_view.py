"""The Object view, as in Planetary Imager: a small drawing of the planet, the Moon or the Sun at the top right of the picture, as
it looked when the picture was taken, and turned as the picture is. Below it stand its size, its height, the central meridian and
so on.

The imager draws it (its gui/object_view.py: the body, the axis, the way it turns, the moons' names). Here it is told another time
and direction: those of what is in the picture, which can be a frame, a stack, one piece of a long recording, or a picture of an
animation. What it draws is worked out in backend.sky_of; it is drawn beside everything else, and never keeps the picture waiting.
"""
from __future__ import annotations

import html
import time
from typing import TYPE_CHECKING

import numpy as np
from planetary_imager.gui import theme
from planetary_imager.gui.object_view import CANVAS, _Canvas, picture
from planetary_imager.gui.widgets import style
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout

from . import backend
from .widgets import tip

if TYPE_CHECKING:
    from .main_window import MainWindow

EVERY_S = 1.0  # it is not drawn more often than this: an animation shows many moments a second
SOON_MS = 300  # after this it is tried again, when there was no room for its work
QWIDGETSIZE_MAX = 16777215  # Qt's own "any height"
EDGE = 8  # px, from the edge of the picture


def draw(sky: backend.Sky):
    """(what the canvas needs, the drawing, [(name, text, one of the main facts?), ...]). Nothing is asked of the internet."""
    from planetary_imager.bodies.moons import satellites

    from ..geometry import facts
    bv = facts.body_at(sky.object, sky.time, sky.site)
    jupiter = sky.object == "jupiter"
    spot = facts.red_spot(sky.time) if jupiter else 0.0
    maps = backend.moon_maps() if sky.object == "moon" else None
    state, img = picture(bv, facts.orientation(bv, sky.pole, sky.north, sky.mirrored), spot, satellites(bv), None, maps)
    rows = facts.facts(bv, sky.site, sky.aperture_mm, sky.scale, spot if jupiter else None,
                       facts.moon_events(sky.time) if jupiter else None)
    return state, img, [(a, b, a in facts.KEY_ROWS) for a, b in rows]


def _as_high_as_its_text(w: QLabel) -> None:
    """(A layout gives text that wraps too little height, and the height of before would count as the least.)"""
    w.setMinimumHeight(0)
    w.setMaximumHeight(QWIDGETSIZE_MAX)
    w.setFixedHeight(w.heightForWidth(CANVAS))


class ObjectView(QFrame):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win.view)
        self.win = win
        self.manual = False  # (asked by the canvas: it is never turned by hand)
        self.sky: backend.Sky | None = None  # what is wanted
        self.drawn: backend.Sky | None = None  # what is on it
        self.rows: list[tuple[str, str, bool]] = []
        self._busy: backend.Sky | None = None
        self._last = 0.0
        self._had = (0, 0)  # the room when it was filled
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        style(self, "objectView", f"background: rgba(10, 10, 12, 225); border: 1px solid {theme.BORDER}; border-radius: 4px;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(3)
        head = QHBoxLayout()
        head.setSpacing(2)
        self.title = QToolButton()
        style(self.title, "objectViewTitle", f"color: {theme.ORANGE}; font-weight: bold; border: none; padding: 0; background: transparent;")
        self.title.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.title.setCursor(Qt.CursorShape.PointingHandCursor)
        tip(self.title, "The object and the time (UTC) it is drawn for: that of the picture. Click to fold the Object view up to "
                        "this line, or to open it again.")
        self.title.clicked.connect(lambda: self.fold(self.win.settings.object_view_open))
        head.addWidget(self.title)
        head.addStretch(1)
        self.details_b = self._button("ⓘ", "Object view details", "Everything about the object, with its distance, its "
                                      "brightness, the axis and what Jupiter's moons did in the hours around. Off: only the main facts.")
        self.details_b.setCheckable(True)
        self.details_b.setChecked(win.settings.object_view_details)
        self.details_b.toggled.connect(self._details)
        self.fold_b = self._button("–", "Fold the Object view", "Fold the Object view up to its title, or open it again.")
        self.fold_b.clicked.connect(lambda: self.fold(self.win.settings.object_view_open))
        head.addWidget(self.details_b)
        head.addWidget(self.fold_b)
        lay.addLayout(head)
        self.canvas = _Canvas(self)
        tip(self.canvas, "The object as it looked at that time, turned and mirrored as the picture is. Dashed: its axis of "
                         "rotation (N: the north pole). Arrow: the way it turns. N and E in the corner: north and east in the sky.")
        lay.addWidget(self.canvas, 0, Qt.AlignmentFlag.AlignHCenter)
        self.facts = self._text("objectViewFacts", "color: #e8e2dc; font-size: 8pt;")
        tip(self.facts, "How the object stood at that time. “Longest recording”: how long one may last before the rotation "
                        "moves its detail by the finest that the telescope shows.")
        self.source = self._text("objectViewSource", f"color: {theme.MUTED}; font-size: 7pt;")
        tip(self.source, "How the program knows which way up the picture is.")
        lay.addWidget(self.facts)
        lay.addWidget(self.source)
        self.setFixedWidth(CANVAS + 14)
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.timeout.connect(self._draw)
        win.view.installEventFilter(self)
        self.hide()

    def _text(self, name: str, css: str) -> QLabel:
        w = QLabel("")
        w.setWordWrap(True)
        w.setTextFormat(Qt.TextFormat.RichText)
        w.setFixedWidth(CANVAS)
        style(w, name, css + " border: none;")
        return w

    def _button(self, text: str, name: str, about: str) -> QToolButton:
        b = QToolButton()
        style(b, "objectView" + "".join(w.title() for w in name.split()[:2]),
              f"padding: 0; border: none; background: transparent; color: {theme.MUTED}; font-size: 11pt;")
        b.setText(text)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setFixedSize(20, 20)
        b.setAccessibleName(name)
        return tip(b, about)

    # -- from the window ---------------------------------------------------------------------------------------
    def show_for(self, sky: backend.Sky | None) -> None:
        """What is in the picture now. None: nothing that could be drawn."""
        s = self.win.settings
        if sky is None or not s.object_view:
            self.sky = None
            self.hide()
            self.win.view.keep_beside(0)
            return
        new, self.sky = sky != self.sky, sky
        if new or not self.isVisibleTo(self.win.view) or self._room() != self._had:
            self._title()
            self.setVisible(True)
            self._fill()
        if sky.time is not None and s.object_view_open and sky != self.drawn:
            self._draw()

    def fold(self, up: bool) -> None:
        self.win.settings.object_view_open = not up
        self._title()
        self._fill()
        if not up and self.sky is not None and self.sky.time is not None and self.sky != self.drawn:
            self._draw()

    def _details(self, on: bool) -> None:
        self.win.settings.object_view_details = on
        self._fill()

    def _room(self) -> tuple[int, int]:
        """(its top, how high it may be): below the picture's buttons, above the zoom and every bar that reaches under it."""
        view, bar = self.win.view, self.win.bar
        top = bar.y() + bar.height() + 6 if bar.isVisibleTo(view) else EDGE
        left, end = view.width() - self.width() - EDGE, view.height() - view.fontMetrics().height() - 20
        for w in (*view.bars(), self.win.dimmer):
            if w.isVisibleTo(view) and w.geometry().right() + 6 > left:
                end = min(end, w.y() - 6)
        return top, end - top

    # -- what it says -------------------------------------------------------------------------------------------
    def _title(self) -> None:
        is_open, s = self.win.settings.object_view_open, self.sky
        self.fold_b.setText("–" if is_open else "+")
        self.fold_b.setAccessibleName("Fold the Object view" if is_open else "Open the Object view")
        if s is not None:
            at = f" · {backend.hm(s.time)} UTC" if s.time is not None else ""
            self.title.setText(f"{'▾' if is_open else '▸'} {backend.body_name(s.object) or 'Object not known'}{at}")

    def _fill(self) -> None:
        """The parts below the title, as far as there is room for them."""
        s, is_open = self.sky, self.win.settings.object_view_open
        if s is None:
            return
        known, everything = s.time is not None, self.win.settings.object_view_details
        self.details_b.setVisible(is_open and known)
        self.canvas.setVisible(is_open and known)
        self.source.setText(html.escape(s.turned))
        self.source.setStyleSheet(self.source.styleSheet().replace(theme.MUTED, theme.ORANGE) if not s.sure else
                                  self.source.styleSheet().replace(theme.ORANGE, theme.MUTED))
        _as_high_as_its_text(self.source)
        self.source.setVisible(is_open)
        rows = [(a, b) for a, b, key in self.rows if key or everything] if is_open and known else []
        self._say(rows)
        self._had = top, room = self._room()
        # a low window: first the smallest line goes, then the last facts, then the drawing. Who asks for all of the facts gets
        # them without the drawing
        if self.height() > room and known:
            self.source.hide()
            self._fit()
        if self.height() > room and everything and rows:
            self.canvas.hide()
            self._fit()
        few = list(rows)
        while self.height() > room and few:
            few.pop()
            self._say(few)
        if self.height() > room and rows and self.canvas.isVisibleTo(self):
            self.canvas.hide()
            self._say(rows)
            while self.height() > room and rows:
                rows.pop()
                self._say(rows)
        self.move(self.win.view.width() - self.width() - EDGE, top)
        self.win.view.keep_beside(self.width() + 2 * EDGE if is_open else 0)

    def _say(self, rows: list[tuple[str, str]]) -> None:
        self.facts.setText("<table cellspacing='0' cellpadding='0'>" + "".join(
            f"<tr><td style='color:{theme.MUTED}; padding-right:6px' valign='top'>{html.escape(a)}</td>"
            f"<td>{html.escape(b)}</td></tr>" for a, b in rows) + "</table>")
        _as_high_as_its_text(self.facts)
        self.facts.setVisible(bool(rows))
        self._fit()

    def _fit(self) -> None:
        """As high as what is in it, now: a layout would do it only after everything that waits."""
        self.layout().invalidate()
        self.layout().activate()
        self.resize(self.width(), self.layout().sizeHint().height())

    def eventFilter(self, _view, e) -> bool:  # noqa: N802
        if e.type() == e.Type.Resize and self.isVisibleTo(self.win.view):
            self._fill()
            QTimer.singleShot(0, self, self._moved)  # (the bars take their new places after this one)
        return False

    def _moved(self) -> None:
        if self.isVisibleTo(self.win.view) and self._room() != self._had:
            self._fill()

    # -- the drawing ---------------------------------------------------------------------------------------------
    def _draw(self) -> None:
        sky = self.sky
        if sky is None or sky.time is None or sky == self.drawn or self._busy is not None or self._soon.isActive():
            return  # (one at a time: when it is done, it looks whether something else is wanted)
        wait = EVERY_S - (time.monotonic() - self._last)
        if wait > 0 and self.drawn is not None and sky.object == self.drawn.object:
            self._soon.start(int(1000 * wait) + 1)
            return
        if self.drawn is not None and sky.object != self.drawn.object:  # (never one planet under the name of another)
            self.canvas.pixmap, self.rows = None, []
            self.canvas.update()
            self._fill()

        def done(got) -> None:
            state, img, rows = got
            rgb = np.ascontiguousarray((np.clip(img[..., ::-1], 0, 1) * 255).astype(np.uint8))
            q = QImage(rgb.data, CANVAS, CANVAS, 3 * CANVAS, QImage.Format.Format_RGB888).copy()
            self.canvas.pixmap, self.canvas.state = QPixmap.fromImage(q), state
            self.canvas.update()
            self.drawn, self.rows = sky, rows
            self._fill()

        def failed(text: str) -> None:
            self.drawn = sky  # (not again and again)
            self.win.log_line(f"⚠ The Object view cannot be drawn: {text}")

        def ended() -> None:
            self._busy, self._last = None, time.monotonic()
            self._draw()

        self._busy = sky
        if not self.win.work.ahead("object view", lambda _job: draw(sky), done, failed, ended):
            self._busy = None
            self._soon.start(SOON_MS)

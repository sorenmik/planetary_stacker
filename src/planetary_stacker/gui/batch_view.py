"""The whole night as a table: what each object becomes, how far it is, and the pictures finished so far. It stands where the
picture is while the Batch tab is up."""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView, QLabel, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .backend import piece_number
from .widgets import BAD_RED, OK_GREEN, note, style, tip

log = logging.getLogger(__name__)

HEADS = ("", "", "Object", "Time (UTC)", "Recorded", "Size", "Becomes", "Takes about", "Progress")
ON, THUMB, OBJECT, TIME, RECORDED, SIZE, BECOMES, TAKES, PROGRESS = range(9)
WIDE, NARROW, ENOUGH = 190, 120, 1000  # px: the progress in a wide table and in a narrow one, and how wide a wide one is
SMALL, GAP = 112, 7  # px: a finished picture, and between two of them
MOST = 60  # so many of them are shown, the last ones
AT_ONCE = 6  # so many of them are read, then they are shown
SOON_MS = 300  # ... and when everything beside is busy, it is tried again after this
BADGE = 22  # px: the small icon in the corner of each, which says what it is
KINDS = {"single": "A single stack", "derotated": "Derotated: several stacks, derotated to one moment and stacked",
         "animation": "An animation", "colour": "A colour picture, joined from recordings through different filters",
         "mosaic": "A mosaic, joined from several tiles",
         "impact": "A possible impact on the planet: a small animation of the flash"}


class Output(NamedTuple):
    """One finished picture or animation, as it is shown."""

    file: str
    text: str  # below it
    picture: QPixmap | None = None
    kind: str = ""  # one of KINDS
    pile: str = ""  # those with the same one lie on one pile: the pieces of a recording
    near: QPixmap | None = None  # only the planet, square, for the pile


class Cell(NamedTuple):
    """What stands in one place: a finished picture, or a pile of them."""

    outputs: list[Output]
    pile: str = ""  # its key; "": one picture
    out: str = ""  # laid out: the pile this one was taken from


def kind_of(p) -> str:
    """What a piece of the night's work gives. (A long recording is stacked in pieces: its picture is derotated too.)"""
    if p.what in KINDS:
        return p.what
    return "derotated" if p.derotated else "single"


def around_planet(img: np.ndarray) -> np.ndarray:
    """The part of a picture with the planet in it, square, with a little sky."""
    light = cv2.GaussianBlur(img if img.ndim == 2 else img.max(axis=2), (0, 0), 4)
    ys, xs = np.nonzero(light > 0.3 * float(light.max()))
    if not len(xs):
        return img
    half = max(8.0, 0.75 * float(max(np.ptp(xs), np.ptp(ys))))
    side = round(2 * half)
    move = np.float32([[1, 0, half - (xs.min() + xs.max()) / 2], [0, 1, half - (ys.min() + ys.max()) / 2]])
    return cv2.warpAffine(img, move, (side, side))


def for_a_tile(img: np.ndarray) -> np.ndarray:
    """The whole picture; of a small planet in a large picture only the part around it, or it would be a dot in its tile."""
    part = around_planet(img)
    return part if part.shape[0] < 0.6 * min(img.shape[:2]) else img


def draw_pile(p: QPainter, r: QRectF, some: list[Output], out: bool) -> None:
    """Three sheets on each other, seen from the side, with the first picture on top. out: they are laid out beside it."""
    n, a, b, step = 3, 52.0, 26.0, 14.0  # (a, b: half the width and half the height of a sheet)
    p.save()
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    for k in reversed(range(n)):
        x, y = r.center().x(), r.center().y() + (k - (n - 1) / 2) * step
        sheet = QPolygonF([QPointF(x, y - b), QPointF(x + a, y), QPointF(x, y + b), QPointF(x - a, y)])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0))
        p.setOpacity(1.0)
        p.drawPolygon(sheet)
        p.setOpacity(0.45 if out else 1.0)
        one = some[k * (len(some) - 1) // (n - 1)]
        if (pm := one.near or one.picture) is not None:
            w, h = pm.width() / pm.devicePixelRatio(), pm.height() / pm.devicePixelRatio()
            p.save()
            p.setTransform(QTransform(a / SMALL, -b / SMALL, a / SMALL, b / SMALL, x - a, y), True)
            p.drawPixmap(QPointF((SMALL - w) / 2, (SMALL - h) / 2), pm)
            p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.TEXT if k == 0 else theme.MUTED), 1.3))
        p.drawPolygon(sheet)
    p.restore()
    # an arrow: to lay them out, or to put them back
    x, y, d = r.right() - 13, r.y() + 14, -4.0 if out else 4.0
    p.setPen(QPen(QColor(theme.ORANGE_HI), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(x - d / 2, y - 5), QPointF(x + d / 2, y), QPointF(x - d / 2, y + 5)]))


def draw_badge(p: QPainter, kind: str, corner: QPointF) -> None:
    """The icon of a kind on a dark plate, so that it is seen on the bright Moon as well."""
    p.save()
    p.translate(corner)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(20, 18, 16, 215))
    p.drawRoundedRect(QRectF(0, 0, BADGE, BADGE), 4, 4)
    p.translate((BADGE - 16) / 2, (BADGE - 16) / 2)  # (all of them are drawn on 16 x 16)
    ink = QColor(theme.TEXT if kind == "single" else theme.ORANGE_HI)
    p.setPen(QPen(ink, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)

    def shape(*points: tuple[float, float]) -> QPolygonF:
        return QPolygonF([QPointF(x, y) for x, y in points])
    if kind == "single":  # sheets on each other
        p.drawPolygon(shape((8, 1.5), (14.5, 5), (8, 8.5), (1.5, 5)))
        for y in (8, 11):
            p.drawPolyline(shape((1.5, y), (8, y + 3.5), (14.5, y)))
    elif kind == "derotated":  # a planet, and an arrow around it
        p.drawArc(QRectF(2, 2, 12, 12), 60 * 16, 290 * 16)
        p.setBrush(ink)
        p.drawEllipse(QPointF(8, 8), 1.9, 1.9)
        p.drawPolygon(shape((9.9, 4.5), (13.6, 4.3), (11.8, 1.1)))
    elif kind == "animation":  # a screen that plays
        p.drawRoundedRect(QRectF(1.2, 2.5, 13.6, 11), 2, 2)
        p.setBrush(ink)
        p.drawPolygon(shape((6.6, 5.6), (6.6, 10.4), (10.6, 8)))
    elif kind == "colour":  # three colours that overlap
        for (x, y), c in zip(((8, 5.4), (5.2, 10.2), (10.8, 10.2)), ("#ff6b5e", "#6fd66f", "#6fa8ff")):
            p.setPen(QPen(QColor(c), 1.4))
            p.drawEllipse(QPointF(x, y), 3.9, 3.9)
    elif kind == "impact":  # a flash
        for k in range(8):
            a, r0 = math.pi * k / 4, 2.6 if k % 2 else 0.0
            p.drawLine(QPointF(8 + r0 * math.cos(a), 8 + r0 * math.sin(a)),
                       QPointF(8 + (5.2 if k % 2 else 7) * math.cos(a), 8 + (5.2 if k % 2 else 7) * math.sin(a)))
    elif kind == "mosaic":  # tiles
        for x, y in ((1.8, 1.8), (8.8, 1.8), (1.8, 8.8), (8.8, 8.8)):
            p.drawRect(QRectF(x, y, 5.4, 5.4))
    p.restore()


def pixmap(img: np.ndarray, side: int, dpr: float = 1.0) -> QPixmap:
    """A uint8 picture (grey or red, green, blue), made to fit a black square."""
    p = QPixmap.fromImage(made_small(img, side, dpr))
    p.setDevicePixelRatio(dpr)
    return p


def made_small(img: np.ndarray, side: int, dpr: float) -> QImage:
    """The same on any thread."""
    px = max(8, round(side * dpr))
    h, w = img.shape[:2]
    k = px / max(h, w)
    small = np.ascontiguousarray(cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                                            interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR))
    kind = QImage.Format.Format_Grayscale8 if small.ndim == 2 else QImage.Format.Format_RGB888
    return QImage(small.data, small.shape[1], small.shape[0], small.strides[0], kind).copy()


def read_small(path: Path, film: bool, near: bool, dpr: float) -> tuple[QImage | None, QImage | None]:
    """A finished picture, or the first one of a film, and with `near` only its planet. On a thread."""
    from ..animate.save import first_picture
    try:
        img = first_picture(path) if film else cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None, None
        img = img if film else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return made_small(for_a_tile(img), SMALL, dpr), made_small(around_planet(img), SMALL, dpr) if near else None
    except Exception as e:  # noqa: BLE001  (a damaged file has no picture here; a click on it says why)
        log.info("%s: %s", path, e)
        return None, None


class Progress(QWidget):
    """One row's progress: a text above a thin bar."""

    def __init__(self) -> None:
        super().__init__()
        self.at, self.text, self.colour, self.bar = 0.0, "", theme.MUTED, theme.ORANGE
        self.setMinimumWidth(130)

    def set(self, at: float, text: str, colour: str, bar: str) -> None:
        self.at, self.text, self.colour, self.bar = at, text, colour, bar
        self.setAccessibleName(text)
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = p.fontMetrics()
        y = (self.height() - fm.height() - 10) / 2
        p.setPen(QColor(self.colour))
        p.drawText(QRectF(8, y, self.width() - 16, fm.height()), Qt.AlignmentFlag.AlignLeft,
                   fm.elidedText(self.text, Qt.TextElideMode.ElideRight, self.width() - 16))
        p.setPen(Qt.PenStyle.NoPen)
        r = QRectF(8, y + fm.height() + 4, self.width() - 16, 5)
        p.setBrush(QColor("#24221f"))
        p.drawRoundedRect(r, 2.5, 2.5)
        if self.at > 0:
            p.setBrush(QColor(self.bar))
            p.drawRoundedRect(QRectF(r.x(), r.y(), max(5.0, r.width() * min(1.0, self.at)), r.height()), 2.5, 2.5)


class Finished(QWidget):
    """The finished pictures of one object, in as many rows as they need. A click opens one. The pieces of a long recording
    lie on a pile: a click on it lays them out, and another one puts them back."""

    clicked = Signal(str)
    folded = Signal()  # a pile was laid out or put back: more or fewer rows

    def __init__(self) -> None:
        super().__init__()
        self.items: list[Output] = []
        self.cells: list[Cell] = []  # as they are seen
        self.out: set[str] = set()  # the piles that are laid out
        self.columns = 1
        self.setMouseTracking(True)
        self.setAccessibleName("Finished pictures")

    def set_items(self, items: list[Output]) -> None:
        self.items = items
        self._lay_out()

    def _lay_out(self) -> None:
        self.cells = []
        for pile, some in groupby(self.items, key=lambda o: o.pile):
            some = list(some)
            if not pile or len(some) < 2:
                self.cells += [Cell([o]) for o in some]
                continue
            self.cells.append(Cell(some, pile, pile if pile in self.out else ""))
            if pile in self.out:
                self.cells += [Cell([o], out=pile) for o in some]
        self.resize(self.sizeHint())
        self.update()

    def turn_pile(self, pile: str) -> None:
        """Lay it out, or put it back."""
        self.out ^= {pile}
        self._lay_out()
        self.folded.emit()

    def arrange(self, width: int) -> None:
        """As many side by side as fit into this width."""
        self.columns = max(1, (width + GAP) // (SMALL + GAP))
        self.resize(self.sizeHint())
        self.update()

    def row_height(self) -> int:
        return SMALL + self.fontMetrics().height() + 8

    def sizeHint(self) -> QSize:  # noqa: N802
        rows = max(1, -(-len(self.cells) // self.columns))
        return QSize(self.columns * (SMALL + GAP), rows * self.row_height())

    def place(self, k: int) -> QRectF:
        """Where the picture of this one is (of the cells)."""
        row, column = divmod(k, self.columns)
        return QRectF(column * (SMALL + GAP), row * self.row_height(), SMALL, SMALL)

    def at(self, pos) -> int | None:
        """Which one is here."""
        column, row = int(pos.x() // (SMALL + GAP)), int(pos.y() // self.row_height())
        k = row * self.columns + column
        return k if 0 <= column < self.columns and 0 <= k < len(self.cells) else None

    def mousePressEvent(self, e) -> None:  # noqa: N802
        k = self.at(e.position())
        if k is None:
            return
        if self.cells[k].pile:
            self.turn_pile(self.cells[k].pile)
        else:
            self.clicked.emit(self.cells[k].outputs[0].file)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        k = self.at(e.position())
        self.setCursor(Qt.CursorShape.ArrowCursor if k is None else Qt.CursorShape.PointingHandCursor)
        self.setToolTip("" if k is None else self._said(self.cells[k]))

    @staticmethod
    def _said(c: Cell) -> str:
        if c.pile:
            return ("Click to put the pieces back on their pile." if c.out else
                    f"The {len(c.outputs)} pieces of a long recording, a single stack each. Click to lay them out.")
        said = KINDS.get(c.outputs[0].kind, "")
        return f"{said}. Click to look at it." if said else ""

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for k, c in enumerate(self.cells):
            r = self.place(k)
            text, pm, kind = c.outputs[0].text, c.outputs[0].picture, c.outputs[0].kind
            p.setPen(Qt.PenStyle.NoPen)
            if c.out:  # (a strip behind all that belong to the pile)
                p.setBrush(QColor(theme.ORANGE_TINT))
                p.drawRect(QRectF(r.x() - GAP / 2, r.y(), SMALL + GAP, self.row_height() - 2))
            if c.pile:
                draw_pile(p, r, c.outputs, bool(c.out))
                text, pm = "close the pile" if c.out else f"{len(c.outputs)} pieces", None
            else:
                p.setBrush(QColor(0, 0, 0))
                p.drawRoundedRect(r, 4, 4)
            if pm is not None:
                w, h = pm.width() / pm.devicePixelRatio(), pm.height() / pm.devicePixelRatio()
                p.drawPixmap(QRectF(r.center().x() - w / 2, r.center().y() - h / 2, w, h).topLeft(), pm)
            if kind:
                draw_badge(p, kind, r.topLeft() + QPointF(4, 4))
            if k == len(self.cells) - 1:
                p.setPen(QPen(QColor(theme.ORANGE), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(r.x(), r.bottom() + 3, SMALL, p.fontMetrics().height() + 2), Qt.AlignmentFlag.AlignHCenter, text)


class Shelf(QScrollArea):
    """Holds the finished pictures: as wide as there is room, no higher than they need, and one scrolls when that is too much."""

    def __init__(self, finished: Finished) -> None:
        super().__init__()
        self.finished = finished
        self.setWidget(finished)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(finished.row_height())
        self.arrange()

    def arrange(self) -> None:
        # (the scroll bar's place is always kept free: else it would come and go with the number of rows)
        self.finished.arrange(self.width() - self.verticalScrollBar().sizeHint().width())
        self.setMaximumHeight(self.finished.height())

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.arrange()
        super().resizeEvent(e)


class BatchView(QWidget):
    row_picked = Signal(str)  # a row's object: the timeline follows
    file_wanted = Signal(str)  # a finished picture was clicked: its file

    def __init__(self, session, thumb_of: Callable[[str], np.ndarray | None]) -> None:
        """thumb_of: a recording's path -> a small picture of it, or None."""
        super().__init__()
        self.session, self.thumb_of = session, thumb_of
        self.pictures: dict[str, QPixmap | None] = {}  # finished ones, by file
        self.near: dict[str, QPixmap | None] = {}  # the same of the pieces, only the planet
        self._loading = False
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.timeout.connect(self._show_finished)
        self._row_id = ""
        self._filling = False
        self._follow = True
        style(self, "batchView", f"background: {theme.PANEL};")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(4)
        self.todo_head = self._head("TO DO")
        lay.addWidget(self.todo_head)
        self.table = t = QTableWidget(0, len(HEADS))
        t.setHorizontalHeaderLabels(HEADS)
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        t.setAccessibleName("What will be made")
        t.setWordWrap(True)
        t.setStyleSheet(f"QTableWidget {{ background: transparent; border: none; }}"
                        f"QHeaderView::section {{ background: transparent; border: none; color: {theme.MUTED}; padding: 2px "
                        f"8px; }}"
                        "QTableWidget::item { padding: 0 8px; border-bottom: 1px solid #221e1a; }"
                        f"QTableWidget::item:selected {{ background: {theme.ORANGE_TINT}; color: {theme.TEXT}; }}")
        h = t.horizontalHeader()
        h.setHighlightSections(False)
        h.setMinimumSectionSize(20)
        h.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for c in range(len(HEADS)):
            h.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(BECOMES, QHeaderView.ResizeMode.Stretch)
        for c, width in ((ON, 40), (THUMB, 66), (PROGRESS, WIDE)):
            h.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            t.setColumnWidth(c, width)
        tip(t, "One line for each object of the night. Switch off what you do not want, then press “Run batch”.")
        t.itemSelectionChanged.connect(self._picked)
        lay.addWidget(t, 3)
        self.about = note()
        lay.addWidget(self.about)
        self.done_head = self._head("FINISHED SO FAR")
        lay.addWidget(self.done_head)
        self.finished = Finished()
        self.finished.clicked.connect(self.file_wanted)
        self.scroll = Shelf(self.finished)
        self.finished.folded.connect(self.scroll.arrange)
        lay.addWidget(self.scroll, 2)
        lay.addStretch(0)
        self._show_finished()

    @staticmethod
    def _head(text: str) -> QLabel:
        lab = QLabel(text)
        style(lab, "batchHead", f"color: {theme.ORANGE}; font-weight: bold;")
        return lab

    # -- what it shows -------------------------------------------------------------------------
    def refresh(self) -> None:
        plan = self.session.plan
        rows = plan.rows if plan is not None else []
        t = self.table
        self._filling = True
        if [t.item(k, OBJECT).data(Qt.ItemDataRole.UserRole) for k in range(t.rowCount())] != [r.id for r in rows]:
            t.setRowCount(0)
            t.setRowCount(len(rows))
            for k, r in enumerate(rows):
                self._new_row(k, r)
            if rows and self._row_id not in {r.id for r in rows}:
                self._row_id = rows[0].id
            t.setMaximumHeight(t.horizontalHeader().sizeHint().height() + 55 * len(rows) + 4)
            self._select()
        self._follow_work(rows)
        for k, r in enumerate(rows):
            self._fill(k, r)
        self._filling = False
        self._widths()
        self.about.setText(self._about(plan))
        pieces = plan.pieces if plan is not None else []
        self.todo_head.setText("BEING MADE" if self.session.running else
                               "ALL DONE" if pieces and all(p.ended for p in pieces) else "TO DO")
        self._show_finished()

    def _widths(self) -> None:
        """Room for the column that says what becomes of the recordings: it gets what the others leave."""
        t = self.table
        t.setColumnHidden(TAKES, not any(t.item(k, TAKES).text() for k in range(t.rowCount())))
        t.setColumnWidth(PROGRESS, WIDE if t.viewport().width() >= ENOUGH else NARROW)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._widths()

    def _select(self) -> None:
        for k in range(self.table.rowCount()):
            if self.table.item(k, OBJECT).data(Qt.ItemDataRole.UserRole) == self._row_id:
                self.table.selectRow(k)

    def show_object(self, key: str) -> None:
        """The row of this object in front (the Object box says it), without telling anybody."""
        plan = self.session.plan
        row = next((r for r in plan.rows if r.object == key), None) if plan is not None and key else None
        if row is not None and row.id != self._row_id:
            self._row_id = row.id
            self._filling = True
            self._select()
            self._filling = False
            self._show_finished()

    def _follow_work(self, rows) -> None:
        """The object that is being worked on is in front, until the user picks another."""
        if not self.session.running:
            self._follow = True
            return
        now = next((r for r in rows if any(p.state == "running" for p in r.pieces)), None)
        if self._follow and now is not None and now.id != self._row_id:
            self._row_id = now.id
            self._select()
            self.row_picked.emit(now.object or "")

    def _new_row(self, k: int, r) -> None:
        t = self.table
        for c in range(len(HEADS)):
            it = QTableWidgetItem("")
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            t.setItem(k, c, it)
        t.item(k, OBJECT).setData(Qt.ItemDataRole.UserRole, r.id)
        f = QFont(self.font())
        f.setBold(True)
        t.item(k, OBJECT).setFont(f)
        t.item(k, SIZE).setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for c in (BECOMES, TAKES):
            t.item(k, c).setForeground(QColor(theme.MUTED))
        box = tip(QCheckBox(), "Make this. Off: it is left out.")
        box.setAccessibleName(f"Make {r.name}")
        box.toggled.connect(lambda on, i=r.id: self._switch(i, on))
        holder = style(QWidget(), "batchBox", "background: transparent;")
        lay = QHBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(box)
        lay.addStretch(1)
        t.setCellWidget(k, ON, holder)
        pic = QLabel()
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setCellWidget(k, THUMB, pic)
        t.setCellWidget(k, PROGRESS, Progress())
        t.setRowHeight(k, 55)

    def _fill(self, k: int, r) -> None:
        from ..night.items import utc_hm
        from ..night.plan import size_text, time_text

        t = self.table
        box = t.cellWidget(k, ON).findChild(QCheckBox)
        box.blockSignals(True)
        box.setChecked(r.on)
        box.setEnabled(not self.session.running)
        box.blockSignals(False)
        pic: QLabel = t.cellWidget(k, THUMB)
        if pic.pixmap().isNull():
            img = next((a for a in (self.thumb_of(str(i.path)) for i in r.items) if a is not None), None)
            if img is not None:
                pic.setPixmap(pixmap(img, 46, self.devicePixelRatioF()))
        when = f"{utc_hm(r.start)} – {utc_hm(r.end)}" if r.start is not None else ""
        todo = [p for p in r.pieces if p.on and not p.ended]
        for c, text in ((OBJECT, r.name), (TIME, when), (RECORDED, r.recorded), (SIZE, size_text(r.size)), (BECOMES, r.becomes),
                        (TAKES, time_text(r.seconds) if todo and r.on else "")):
            if t.item(k, c).text() != text:
                t.item(k, c).setText(text)
                if c == BECOMES:
                    t.item(k, c).setToolTip(text)
        at, text = r.progress()
        again = [p for p in todo if p.why]
        if not self.session.running and text == "Waiting":
            text = "To do" if at == 0 else "Partly done"
            if again and len(again) == len(todo):  # (all that is left of it was made before)
                hows = {p.how for p in again}
                text = "Stack again" if "stack" in hows else "Sharpen again" if "sharpen" in hows else "Make again"
        warning = r.warning
        colour = (BAD_RED if warning or "failed" in text else OK_GREEN if text == "Done" else
                  theme.ORANGE_HI if 0 < at < 1 else theme.MUTED)
        t.cellWidget(k, PROGRESS).set(at if r.on else 0.0, f"{text}. {warning}" if warning and text not in ("To do", "Done")
                                      else warning or text, colour,
                                      "#2e7d32" if at >= 1 else theme.ORANGE)
        said = [f"{p.title}: {p.problem}" for p in r.pieces if p.problem]
        said += [f"Made again, as {why}." for why in dict.fromkeys(p.why for p in again)] if not self.session.running else []
        t.cellWidget(k, PROGRESS).setToolTip("\n".join(said) or warning)

    def _about(self, plan) -> str:
        if plan is None:
            return "" if self.session.night is None else "Looking at the night …"
        if not plan.rows:
            return "There are no recordings here that can be used."
        lines = [f'<span style="color:{BAD_RED}">{plan.space_problem()}</span>' if plan.space_problem() else ""]
        lines += [f"{i.name}: {why}" for i, why in plan.left_out[:4]]
        if not self.session.running:
            lines += [f"{line}." for line in plan.what_happens() if "again" in line or "window" in line]
        if any(not p.ended for p in plan.pieces):
            lines += plan.notes[:3]
        return "<br>".join(x for x in lines if x)

    def _row(self):
        plan = self.session.plan
        return plan.row(self._row_id) if plan is not None else None

    def _show_finished(self) -> None:
        r = self._row()
        done = [p for p in r.pieces if p.state in ("done", "before") and (p.pictures or p.flashes or p.files.get("animation"))
                ] if r is not None else []
        # (first the single ones, then what was made from several of them; the pieces of a recording are its first)
        done.sort(key=lambda p: (p.what not in ("pieces", "picture"), p.sources[0].start or 0.0, p.what != "pieces"))
        more = r is not None and self.session.running and any(p.state in ("waiting", "running") for p in r.pieces)
        self.done_head.setText(f"{r.name.upper()}: {'FINISHED SO FAR' if more else 'FINISHED'}" if r is not None else "")
        for w in (self.done_head, self.scroll):
            w.setVisible(bool(done))
        from ..night.items import utc_hm

        there: list[tuple[Path, str, str, str]] = []  # (file, what stands below it, its kind, its pile)
        for p in done:
            if film := p.files.get("animation"):
                there.append((film, "animation", "animation", ""))
            for when, f in p.pictures:
                n = piece_number(f)
                there.append((f, f"piece {n + 1} · {when[:5]}" if n is not None else p.what if p.what != "picture" else
                              f"{utc_hm(p.sources[0].mid)}{' derotated' if p.derotated else ''}", kind_of(p),
                              str(f.parent) if n is not None else ""))
            there += [(f, "possible impact", "impact", "") for f in p.flashes]
        there = there[-MOST:]
        items = [Output(str(f), text, self.pictures.get(str(f)), kind, pile, self.near.get(str(f))) for f, text, kind, pile in there]
        if items != self.finished.items:
            others = [i.file for i in items] != [i.file for i in self.finished.items]
            self.finished.set_items(items)
            self.scroll.arrange()
            if others:
                bar = self.scroll.verticalScrollBar()
                bar.setValue(bar.maximum())
        self._load([(f, kind in ("animation", "impact"), bool(pile)) for f, _text, kind, pile in reversed(there)
                    if str(f) not in self.pictures][:AT_ONCE])

    def _load(self, todo: list[tuple[Path, bool, bool]]) -> None:
        """The small pictures of these files (a film? only the planet too?), read beside everything else: a large one takes
        half a second."""
        if not todo or self._loading:
            return
        dpr = self.devicePixelRatioF()

        def run(job) -> dict:
            out = {}
            for k, (path, film, near) in enumerate(todo):
                job.step(k / len(todo))
                out[str(path)] = read_small(path, film, near, dpr)
            return out

        def done(out: dict) -> None:
            for f, both in out.items():
                for where, img in zip((self.pictures, self.near), both):
                    where[f] = None if img is None else QPixmap.fromImage(img)
                    if img is not None:
                        where[f].setDevicePixelRatio(dpr)

        def ended() -> None:
            self._loading = False
            self._show_finished()  # (and on with the next ones)

        self._loading = self.session.work.ahead("finished pictures", run, done, ended=ended)
        if not self._loading:
            self._soon.start(SOON_MS)

    # -- what the user does ----------------------------------------------------------------------
    def _switch(self, id_: str, on: bool) -> None:
        plan = self.session.plan
        r = plan.row(id_) if plan is not None else None
        if r is not None:
            r.on = on
            self.refresh()
            self.session.plan_changed.emit()  # (the line under the timeline counts the rows that are on)

    def _picked(self) -> None:
        if self._filling:
            return
        k = self.table.currentRow()
        plan = self.session.plan
        if plan is not None and 0 <= k < len(plan.rows):
            self._row_id, self._follow = plan.rows[k].id, False
            self._show_finished()
            self.row_picked.emit(plan.rows[k].object or "")

    def summary(self) -> tuple[str, str] | None:
        """For the line under the timeline, before it starts and after it is done."""
        from ..night.plan import size_text, time_text

        plan = self.session.plan
        if plan is None or not plan.rows:
            return None
        todo = [p for p in plan.pieces if not p.ended]
        if not todo:
            return "Done: everything in this night is made. “Run batch” asks whether to make it again", ""
        pieces = "1 piece" if len(todo) == 1 else f"{len(todo)} pieces"
        again, stay = sum(bool(p.why) for p in todo), len(plan.pieces) - len(todo)
        whys = list(dict.fromkeys(p.why for p in todo if p.why))
        why = whys[0] if len(whys) == 1 else "settings changed"  # (each of them is on the Batch tab)
        more = f", {again} of them again, as {why}" if 0 < again < len(todo) else ""
        more = f", made again, as {why}" if again == len(todo) else more
        more += f". {stay} finished {'stays' if stay == 1 else 'stay'}" if stay else ""
        return (f"{pieces} of work, about {time_text(plan.seconds)}{more}. Press “Run batch” to begin",
                f"results: about {size_text(plan.bytes)}")

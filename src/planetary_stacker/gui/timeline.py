"""The night on a time axis, under the picture: the seeing, the planet's height and every recording. Click one to see it; Ctrl
+ click or drag over several to choose them for derotating or animating. Long stretches without a recording are folded
together."""
from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from .graphs import time_step
from .widgets import SKY

COLOURS = {"done": "#2e7d32", "waiting": "#2a2622", "problem": "#5c2020", "working": theme.ORANGE, "old": "#2f7396"}
STATE_TEXT = {"done": "Stacked", "waiting": "Not stacked yet", "problem": "Problem", "working": "Being worked on",
              "old": "Stacked, but with other settings than now"}
MADE_TEXT = {"derotated": "⟳ Derotated", "mosaic": "▦ Mosaic", "colour": "RGB Colour", "film": "▶ Animation"}
MADE_PX = 17  # the height of a row of what was made from several recordings
MADE_ROWS = 3  # so many of them at most
SIGNS = {"done": "✓", "problem": "!", "working": "…", "old": "↻"}  # (told apart without colour: night mode is all red)
GAP_PX = 30  # a long gap is folded to this width
BLOCK_MIN = 9  # px: narrower blocks cannot be hit
BLOCK_MAX = 22


@dataclass
class Block:
    """One recording, as the timeline needs it."""

    key: str
    first: float  # UTC seconds
    last: float
    seeing: float | None = None  # arcsec
    height: float | None = None  # degrees above the horizon
    state: str = "waiting"  # a key of COLOURS
    problem: str = ""  # clouds, over-exposed ...: red, with this text
    title: str = ""  # the first line of the tooltip
    lines: tuple[str, ...] = ()  # more lines for the tooltip
    thumb: QImage | None = None

    @property
    def mid(self) -> float:
        return (self.first + self.last) / 2

    @property
    def shown_state(self) -> str:
        return "problem" if self.problem and self.state in ("waiting", "problem") else self.state


@dataclass
class Made:
    """A picture or a film made from several recordings: a bar above them."""

    key: str
    first: float  # UTC seconds: from the first to the last of its recordings
    last: float
    kind: str = "derotated"  # a key of MADE_TEXT
    title: str = ""  # the first line of the tooltip
    lines: tuple[str, ...] = ()


def hm(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M")


class Axis:
    """Time to pixels: a straight line, but for the long gaps, which are folded to GAP_PX."""

    def __init__(self, blocks: Sequence[Block], left: float, width: float) -> None:
        runs: list[list[float]] = []
        mids = [b.mid for b in blocks]
        steps = np.diff(mids) if len(mids) > 1 else np.array([60.0])
        usual = float(np.median(steps)) if len(steps) else 60.0
        limit = max(600.0, 5 * usual)
        for b in blocks:
            if runs and b.first - runs[-1][1] <= limit:
                runs[-1][1] = max(runs[-1][1], b.last)
            else:
                runs.append([b.first, b.last])
        pad = max(10.0, min(120.0, 0.6 * usual))
        self.runs = [(a - pad, b + pad) for a, b in runs]
        total = sum(b - a for a, b in self.runs) or 1.0
        room = max(50.0, width - GAP_PX * max(0, len(self.runs) - 1))
        self.px_per_s = room / total
        self.starts = []
        x = left
        for a, b in self.runs:
            self.starts.append(x)
            x += (b - a) * self.px_per_s + GAP_PX
        self.left, self.right = left, x - GAP_PX

    def x(self, t: float) -> float:
        for (a, b), x0 in zip(self.runs, self.starts):
            if t <= b:
                return x0 + max(0.0, t - a) * self.px_per_s
        return self.right

    def gaps(self) -> list[float]:
        """Where the folds are (their middle)."""
        return [x - GAP_PX / 2 for x in self.starts[1:]]


class Timeline(QWidget):
    current_changed = Signal(str)  # another recording is to be shown
    chosen_changed = Signal(list)  # keys, in the order of time
    activated = Signal(str)  # double-click
    made_picked = Signal(str)  # a bar of what was made from several recordings was clicked: its key

    LEFT, RIGHT = 92, 12

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[Block] = []
        self.made: list[Made] = []
        self.current_made = ""  # the one in the picture
        self._lane: dict[str, int] = {}  # the row of each of them
        self._lanes = 0
        self.current = ""
        self.chosen: list[str] = []
        self.timed = True  # the times are known: else no clock below the blocks
        self.note = ""  # below "Recordings": "13 of 36 done"
        self._press: QPointF | None = None
        self._band: tuple[float, float] | None = None
        self._anchor = ""  # where Shift + click counts from
        self._scroll = 0.0
        self._axis: Axis | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("The night")
        self.setAccessibleDescription("Every recording of the night on a time axis. Arrow keys: the one before or after.")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(600, self.fontMetrics().height() * 2 + 92 + MADE_PX * self._lanes)

    minimumSizeHint = sizeHint  # noqa: N815

    # -- what it shows -----------------------------------------------------------------
    def set_blocks(self, blocks: Sequence[Block]) -> None:
        self.blocks = sorted(blocks, key=lambda b: b.first)
        keys = {b.key for b in self.blocks}
        self.chosen = [k for k in self.chosen if k in keys]
        if self.current not in keys:
            self.current = ""
        self._layout()
        self.update()

    def set_made(self, made: Sequence[Made], current: str = "") -> None:
        """What was made from several recordings, and which of them is in the picture."""
        had = self._lanes
        self.made, self.current_made = sorted(made, key=lambda m: (m.first, m.last)), current
        ends: list[float] = []  # those that share a time lie below each other: a row for each, three at most
        self._lane = {}
        for m in self.made:
            lane = next((k for k, end in enumerate(ends) if m.first > end), len(ends))
            ends[lane:lane + 1] = [m.last]
            self._lane[m.key] = min(lane, MADE_ROWS - 1)
        self._lanes = min(len(ends), MADE_ROWS)
        if had != self._lanes:
            self.updateGeometry()
        self.update()

    def made_rects(self) -> list[tuple[Made, QRectF]]:
        """Where the bars are. Those that would lie on each other share the row's height."""
        if self._axis is None or not self.made:
            return []
        low, top = self._rows()
        half, out = self._width_of() / 2, []
        h = (top - low - 5) / max(1, self._lanes)
        for m in self.made:
            a, b = self._axis.x(m.first) - self._scroll - half, self._axis.x(m.last) - self._scroll + half
            out.append((m, QRectF(a, low + 3 + self._lane.get(m.key, 0) * h, max(8.0, b - a), h - 1)))
        return out

    def _made_at(self, pos: QPointF) -> Made | None:
        return next((m for m, r in reversed(self.made_rects()) if r.adjusted(-2, -2, 2, 2).contains(pos)
                     and pos.x() >= self.LEFT - 6), None)

    def block(self, key: str) -> Block | None:
        return next((b for b in self.blocks if b.key == key), None)

    def refresh(self) -> None:
        self.update()

    def show_current(self, key: str) -> None:
        """Mark it, without telling anybody."""
        self.current = key if self.block(key) else ""
        if self.current:
            self._anchor = key
            self._bring_into_view()
        self.update()

    def show_chosen(self, keys: Sequence[str]) -> None:
        self.chosen = [b.key for b in self.blocks if b.key in set(keys)]
        self.update()

    # -- where things are ----------------------------------------------------------------
    def _layout(self) -> None:
        room = max(100, self.width() - self.LEFT - self.RIGHT)
        self._axis = None
        if self.blocks:
            ax = Axis(self.blocks, self.LEFT, room)
            mids = sorted(ax.x(b.mid) for b in self.blocks)
            nearest = min((b - a for a, b in zip(mids, mids[1:]) if b - a > 0.01), default=99.0)
            if nearest < BLOCK_MIN + 1:  # too many for the width: wider than the window, and it scrolls
                usual = float(np.median(np.diff(mids)))
                wide = room * min(40.0, (BLOCK_MIN + 1) / max(0.2, min(usual, nearest * 4)))
                ax = Axis(self.blocks, self.LEFT, max(room, wide))
            self._axis = ax
        self._scroll = min(max(0.0, self._scroll), self._scroll_max())

    def _scroll_max(self) -> float:
        return 0.0 if self._axis is None else max(0.0, self._axis.right - (self.width() - self.RIGHT))

    def _bring_into_view(self) -> None:
        b = self.block(self.current)
        if b is None or self._axis is None:
            return
        x = self._axis.x(b.mid) - self._scroll
        if x < self.LEFT + 20:
            self._scroll = max(0.0, self._scroll + x - self.LEFT - 60)
        elif x > self.width() - self.RIGHT - 20:
            self._scroll = min(self._scroll_max(), self._scroll + x - self.width() + self.RIGHT + 60)

    def _width_of(self) -> float:
        """How wide a block is: all the same, as wide as the narrowest space between two allows."""
        if self._axis is None:
            return BLOCK_MAX
        mids = [self._axis.x(b.mid) for b in self.blocks]
        steps = [b - a for a, b in zip(mids, mids[1:])]
        usual = float(np.median(steps)) if steps else 200.0
        return min(4 * BLOCK_MAX, max(BLOCK_MIN, min(usual * 0.74 if usual < 40 else usual - 10, self.height() - 66)))

    def rect_of(self, b: Block) -> QRectF:
        w = self._width_of()
        x = self._axis.x(b.mid) - self._scroll
        top = self._rows()[1]
        return QRectF(x - w / 2, top, w, self.height() - top - self.fontMetrics().height() - 6)

    def _rows(self) -> tuple[float, float]:
        """The bottom of the curves, the top of the blocks."""
        extra = MADE_PX * self._lanes
        h = self.height() - extra
        return h * 0.40, h * 0.45 + extra

    def _hit(self, pos: QPointF) -> Block | None:
        """The recording under the pointer: the nearest one, also a little beside its block."""
        if self._axis is None or pos.x() < self.LEFT - 6:
            return None
        best = min(self.blocks, key=lambda b: abs(self.rect_of(b).center().x() - pos.x()))
        return best if abs(self.rect_of(best).center().x() - pos.x()) <= max(8.0, self._width_of() * 0.75) else None

    # -- the mouse and the keyboard ------------------------------------------------------
    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._press, self._band = e.position(), None

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._press is None:
            self.setCursor(Qt.CursorShape.PointingHandCursor if self._made_at(e.position()) or self._hit(e.position())
                           else Qt.CursorShape.ArrowCursor)
            return
        if self._band is not None or abs(e.position().x() - self._press.x()) > 6:
            self._band = (self._press.x(), e.position().x())
            self._choose(self._under_band(), tell=False)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() != Qt.MouseButton.LeftButton or self._press is None:
            return
        band, self._press, self._band = self._band, None, None
        if band is not None:
            self.chosen_changed.emit(list(self.chosen))
            if self.chosen and self.current not in self.chosen:
                self._go(self.chosen[len(self.chosen) // 2])
            self.update()
            return
        if (m := self._made_at(e.position())) is not None:
            self.made_picked.emit(m.key)
            return
        b = self._hit(e.position())
        if b is None:
            return
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            keys = set(self.chosen or ([self.current] if self.current else []))
            keys ^= {b.key}
            self._choose([k.key for k in self.blocks if k.key in keys])
            self._anchor = b.key
        elif e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self._anchor:
            self._choose(self._between(self._anchor, b.key))
        else:
            self._choose([])
            self._go(b.key)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        b = self._hit(e.position()) if self._made_at(e.position()) is None else None
        if b is not None:
            self.activated.emit(b.key)

    def wheelEvent(self, e) -> None:  # noqa: N802
        if self._scroll_max() > 0:
            d = e.angleDelta().y() or e.angleDelta().x()
            self._scroll = min(self._scroll_max(), max(0.0, self._scroll - d * 0.6))
            self.update()
            e.accept()
        else:
            e.ignore()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if not self.step(e.key(), bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier),
                         bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)):
            super().keyPressEvent(e)

    def step(self, key: int, shift: bool = False, ctrl: bool = False) -> bool:
        """What a key does here (the picture passes its arrow keys on). False: nothing."""
        if not self.blocks:
            return False
        if ctrl and key == Qt.Key.Key_A:
            self._choose([b.key for b in self.blocks])
            return True
        if key == Qt.Key.Key_Escape and self.chosen:
            self._choose([])
            return True
        i = next((k for k, b in enumerate(self.blocks) if b.key == self.current), -1)
        to = {Qt.Key.Key_Left: i - 1 if i >= 0 else 0, Qt.Key.Key_Right: i + 1, Qt.Key.Key_Home: 0,
              Qt.Key.Key_End: len(self.blocks) - 1}.get(key)
        if to is None:
            return False
        to = min(len(self.blocks) - 1, max(0, to))
        anchor = self._anchor
        if shift and anchor:
            self._choose(self._between(anchor, self.blocks[to].key))
        elif self.chosen:
            self._choose([])
        if to != i:
            self._go(self.blocks[to].key)
        if shift:
            self._anchor = anchor
        return True

    def _go(self, key: str) -> None:
        if key != self.current:
            self.show_current(key)
            self.current_changed.emit(key)

    def _choose(self, keys: Sequence[str], tell: bool = True) -> None:
        if list(keys) != self.chosen:
            self.chosen = list(keys)
            if tell:
                self.chosen_changed.emit(list(keys))
        self.update()

    def _between(self, a: str, b: str) -> list[str]:
        keys = [x.key for x in self.blocks]
        i, j = sorted((keys.index(a) if a in keys else 0, keys.index(b)))
        return keys[i:j + 1]

    def _under_band(self) -> list[str]:
        a, b = sorted(self._band)
        return [k.key for k in self.blocks if a <= self.rect_of(k).center().x() <= b]

    # -- drawing -------------------------------------------------------------------------
    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._layout()
        self._bring_into_view()

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            m = self._made_at(QPointF(e.pos()))
            b = self._hit(QPointF(e.pos()))
            QToolTip.showText(e.globalPos(), self.tip_for_made(m) if m is not None else self.tip_for(b), self)
            return True
        return super().event(e)

    def tip_for(self, b: Block | None) -> str:
        if b is None:
            text = ("Every recording of the night. Click one to see it, double-click to stack it. Drag over several, or Ctrl "
                    "+ click, to choose them for derotating or animating. Arrow keys: the one before or after.\nGreen ✓: "
                    "stacked. Grey: not yet. Orange …: being worked on. Blue ↻: stacked with other settings than now. Red !: "
                    "clouds or another problem.\nThe bars above them: what was made from several recordings. Click one to "
                    "see it.")
            return "<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>"
        lines = [f"<b>{html.escape(b.title or hm(b.mid))}</b>", *(html.escape(x) for x in b.lines)]
        if b.seeing is not None:
            lines.append(f"Seeing {b.seeing:.1f}″")
        if b.height is not None:
            lines.append(f"{b.height:.0f}° above the horizon")
        lines.append(STATE_TEXT[b.state])
        if b.problem:
            lines.append(f'<span style="color:#ff9d9d">{html.escape(b.problem)}</span>')
        return "<qt>" + "<br>".join(lines) + "</qt>"

    @staticmethod
    def tip_for_made(m: Made) -> str:
        lines = [f"<b>{html.escape(m.title or MADE_TEXT.get(m.kind, ''))}</b>", *(html.escape(x) for x in m.lines)]
        return "<qt>" + "<br>".join(lines) + "</qt>"

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(theme.BG))
        big, little = QFont(self.font()), QFont(self.font())
        big.setPointSizeF(big.pointSizeF() - 0.5)
        little.setPointSizeF(little.pointSizeF() - 1.5)
        low, top = self._rows()
        seeing = [b.seeing for b in self.blocks if b.seeing is not None]
        said = f"{min(seeing):.1f} – {max(seeing):.1f}″" if len(seeing) > 1 else f"{seeing[0]:.1f}″" if seeing else "not known"
        self._label(p, big, little, 8, "Seeing", said if self.blocks else "", theme.ORANGE if seeing else theme.MUTED)
        self._label(p, big, little, top + 2, "Recordings", self.note, theme.TEXT)
        if self.made:
            p.setFont(little)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QPointF(6, low + 3 + p.fontMetrics().ascent()), "Made of them")
        if self._axis is None:
            p.setFont(big)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(self.LEFT, 0, w - self.LEFT, h), Qt.AlignmentFlag.AlignCenter,
                       "The recordings of the night appear here. Drop a folder on the window, or press Open…")
            return
        ax, dx = self._axis, -self._scroll
        p.save()
        p.setClipRect(QRectF(self.LEFT - 8, 0, w - self.LEFT + 8, h))
        self._draw_time(p, ax, dx, big)
        self._draw_chosen(p)
        self._draw_curves(p, ax, dx, low, little, seeing)
        for b in self.blocks:
            r = self.rect_of(b)
            if r.right() >= self.LEFT - 8 and r.left() <= w:
                self._draw_block(p, b, r)
        p.setFont(little)
        for m, r in self.made_rects():
            if r.right() >= self.LEFT - 8 and r.left() <= w:
                self._draw_made(p, m, r)
        if self._band is not None:
            a, b = sorted(self._band)
            p.setPen(QPen(QColor(theme.ORANGE), 1, Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(a, 3, b - a, h - self.fontMetrics().height() - 6))
        p.restore()
        if self._scroll_max() > 0:  # where the window is in the whole night
            total = self._scroll_max() + w - self.LEFT
            x0 = self.LEFT + (w - self.LEFT) * self._scroll / total
            p.fillRect(QRectF(x0, h - 2, (w - self.LEFT) ** 2 / total, 2), QColor("#4a3520"))

    def _label(self, p: QPainter, big: QFont, little: QFont, y: float, head: str, sub: str, colour: str) -> None:
        p.setFont(big)
        p.setPen(QColor(colour))
        y += p.fontMetrics().ascent()
        p.drawText(QPointF(6, y), head)
        p.setFont(little)
        p.setPen(QColor(theme.MUTED))
        fm = p.fontMetrics()
        p.drawText(QPointF(6, y + fm.height()), fm.elidedText(sub, Qt.TextElideMode.ElideRight, self.LEFT - 14))

    def _draw_time(self, p: QPainter, ax: Axis, dx: float, font: QFont) -> None:
        h = self.height()
        p.setFont(font)
        fm = p.fontMetrics()
        step = time_step(max(60.0, (self.width() - self.LEFT) / ax.px_per_s), max(2, int((self.width() - self.LEFT) / 90)))
        step = max(60.0, step)
        last = -1e9
        for (a, b) in ax.runs:
            t = np.ceil(a / step) * step
            marks = []
            while t <= b:
                marks.append(float(t))
                t += step
            if not marks:  # a short run between two gaps: its middle
                marks = [(a + b) / 2]
            for t in marks:
                x, text = ax.x(t) + dx, hm(t)
                half = fm.horizontalAdvance(text) / 2
                p.setPen(QPen(QColor("#241c15"), 1))
                p.drawLine(QPointF(x, 6), QPointF(x, h - fm.height() - 3))
                at = min(x, self.width() - half - 3)
                if at - half > last + 6 and self.timed:
                    p.setPen(QColor(theme.MUTED))
                    p.drawText(QPointF(at - half, h - fm.descent() - 2), text)
                    last = at + half
        p.setPen(QPen(QColor("#4a3520"), 1.4))
        for x in ax.gaps():
            for d in (-3, 3):
                p.drawLine(QPointF(x + dx + d - 3, h * 0.62), QPointF(x + dx + d + 3, h * 0.38))

    def _draw_chosen(self, p: QPainter) -> None:
        """The frame round the current recording, or round each group of neighbours that are chosen."""
        keys = set(self.chosen) or {self.current}
        groups: list[QRectF] = []
        before = False
        for b in self.blocks:
            if b.key in keys:
                r = self.rect_of(b)
                r = QRectF(r.left() - 4, 4, r.width() + 8, r.bottom() + 1)
                if before:
                    groups[-1] = groups[-1].united(r)
                else:
                    groups.append(r)
            before = b.key in keys
        p.setPen(QPen(QColor(theme.ORANGE), 1))
        p.setBrush(QColor(255, 138, 0, 28))
        for r in groups:
            p.drawRoundedRect(r, 4, 4)

    def _draw_curves(self, p: QPainter, ax: Axis, dx: float, low: float, font: QFont, seeing: list[float]) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setFont(font)
        fm = p.fontMetrics()
        up = 12.0
        heights = [b.height for b in self.blocks if b.height is not None]
        if heights:
            lo, hi = min(heights), max(heights)
            span = max(12.0, hi - lo)

            def y(v: float) -> float:
                return low - 2 - (v - lo) / span * (low - up - 8)

            p.setPen(QPen(QColor(SKY), 1.2, Qt.PenStyle.DashLine))
            for run in self._runs(lambda b: b.height):
                p.drawPolyline(QPolygonF([QPointF(ax.x(b.mid) + dx, y(b.height)) for b in run]))
            known = [b for b in self.blocks if b.height is not None]
            p.setPen(QColor(SKY))
            first, end = known[0], known[-1]
            p.drawText(QPointF(ax.x(first.mid) + dx + 2, y(first.height) - 3), f"height {first.height:.0f}°")
            if end is not first:
                t = f"{end.height:.0f}°"
                p.drawText(QPointF(ax.x(end.mid) + dx - fm.horizontalAdvance(t), y(end.height) - 3), t)
        if seeing:
            best, worst = min(seeing), max(max(seeing), min(seeing) + 0.4)
            p.setPen(QPen(QColor(theme.ORANGE), 1.6))
            for run in self._runs(lambda b: b.seeing):
                pts = [QPointF(ax.x(b.mid) + dx, low - (b.seeing - best) / (worst - best) * (low - up)) for b in run]
                if len(pts) == 1:
                    p.drawEllipse(pts[0], 1.5, 1.5)
                p.drawPolyline(QPolygonF(pts))

    def _runs(self, what) -> list[list[Block]]:
        """Neighbours that have the value, not across a fold."""
        out: list[list[Block]] = []
        going, run_of = False, -1
        for b in self.blocks:
            k = next((i for i, (_, end) in enumerate(self._axis.runs) if b.mid <= end), 0)
            if what(b) is None:
                going = False
                continue
            if not going or k != run_of:
                out.append([])
            out[-1].append(b)
            going, run_of = True, k
        return out

    def _draw_made(self, p: QPainter, m: Made, r: QRectF) -> None:
        now = m.key == self.current_made
        p.setPen(QPen(QColor(theme.ORANGE if now else "#3f8f45"), 1))
        p.setBrush(QColor(255, 138, 0, 60) if now else QColor("#16301a"))
        p.drawRoundedRect(r, 3, 3)
        fm = p.fontMetrics()
        text = MADE_TEXT.get(m.kind, "")
        if fm.horizontalAdvance(text) > r.width() - 6:
            text = text.split(" ")[0]  # (its sign alone)
        if fm.horizontalAdvance(text) <= r.width() - 2 and fm.height() <= r.height() + 3:
            p.setPen(QColor(theme.TEXT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_block(self, p: QPainter, b: Block, r: QRectF) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(COLOURS[b.shown_state]))
        p.drawRoundedRect(r, 2, 2)
        if b.thumb is not None and r.width() >= 12:
            side = min(r.width() - 2, r.height() - 8)
            img = QRectF(r.center().x() - side / 2, r.top() + min(8.0, (r.height() - side) / 2), side, side)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(img, b.thumb)
        if b.problem and b.state != "waiting" and b.state != "problem":  # stacked all the same: a red line at its foot
            p.fillRect(QRectF(r.left(), r.bottom() - 3, r.width(), 3), QColor("#c62828"))
        sign = SIGNS.get(b.shown_state, "")
        if sign and r.width() >= 12:  # a small sign in the corner: the state without its colour
            f = QFont(self.font())
            f.setPointSizeF(max(6.0, f.pointSizeF() - 2.5))
            f.setBold(True)
            p.setFont(f)
            side = p.fontMetrics().height()
            spot = QRectF(r.right() - side, r.bottom() - side, side, side)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(spot, 2, 2)
            p.setPen(QColor("#ffffff"))
            p.drawText(spot, Qt.AlignmentFlag.AlignCenter, sign)

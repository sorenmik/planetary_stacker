"""The picture: zoom and drag as in the imager's live view, before and after beside a line to drag, single colours, and what is
drawn over it (the alignment patches, the planet's outline and grid, the tiles of a mosaic). Only the part that is seen is
scaled, from a copy already made smaller when there is one, so that a mosaic of 100 million pixels moves as smoothly as a small
planet."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from planetary_imager.gui import theme
from planetary_imager.gui.live_view import DRAG_PX, SAY_MS, ZOOM_STEPS, fmt_zoom, zoom_steps
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QToolButton, QToolTip, QWidget

from ..model import Outline
from .widgets import style, tip

if TYPE_CHECKING:
    from .moon import Written

FOUND, LINES, AXIS = QColor("#6fe08a"), QColor("#7fd0ff"), QColor(theme.ORANGE)
LETTERS = 15  # px on the screen: the height of a line of names on the Moon, with a little air
BOX = QColor(27, 27, 29, 217)  # behind texts on the picture
CHANNELS = (("Colour", None), ("Red", 0), ("Green", 1), ("Blue", 2))
GRAB_PX = 9  # so near to the line between before and after a press takes hold of it


@dataclass
class Tile:
    points: np.ndarray  # its corners on the picture, (4, 2)
    label: str = ""
    kind: str = "good"  # "good" | "again" (taken again) | "bad"
    key: str = ""
    text: str = ""  # said while the mouse rests on it


@dataclass
class Marks:
    """What is drawn over the picture. Everything in pixels of the picture."""

    patches: np.ndarray | None = None  # (n, 4): centre x, y, side, how good 0..1
    chosen_patch: int = -1
    outline: Outline | None = None
    lines: list[np.ndarray] = field(default_factory=list)  # latitude and longitude: each (n, 2)
    axis: bool = False
    north: str = "N"  # the letter at the end of the axis: "N?" when it may be the other one
    east: tuple[float, float] | None = None  # where the letter E stands
    tiles: list[Tile] = field(default_factory=list)
    moon: Written | None = None  # names of craters, latitude and longitude
    seams: list[np.ndarray] = field(default_factory=list)  # where the tiles of a mosaic meet: each (n, 2)
    km_px: float | None = None  # with this, a scale bar in km is drawn
    legend: list[tuple[str, QColor, str]] = field(default_factory=list)  # (symbol, colour, text)

    def any(self) -> bool:
        return bool(self.patches is not None or self.outline is not None or self.tiles or self.moon or self.lines
                    or self.seams or self.km_px)


# -- geometry of the lines -----------------------------------------------------------------------
def on_disk(o: Outline, u, v) -> np.ndarray:
    """Points on the picture from (u, v): u equatorial radii to the right of the pole's direction, v of them towards the pole
    (of a round disk)."""
    a = math.radians(o.pole_deg)
    u, v = np.asarray(u, float) * o.radius, np.asarray(v, float) * o.radius
    return np.stack([o.cx + u * math.cos(a) + v * math.sin(a), o.cy + u * math.sin(a) - v * math.cos(a)], axis=-1)


def ellipse(o: Outline, n: int = 120) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n + 1)
    return on_disk(o, np.cos(t), o.ratio * np.sin(t))


# -- pixels to the screen --------------------------------------------------------------------------
class Pixels:
    """A picture for the screen: uint8, (h, w) or (h, w, 3) red, green, blue, with smaller copies made when they are first
    needed."""

    def __init__(self, image: np.ndarray) -> None:
        assert image.dtype == np.uint8, image.dtype
        self.levels = [image]

    @property
    def shape(self) -> tuple[int, int]:
        return self.levels[0].shape[:2]

    @property
    def grey(self) -> bool:
        return self.levels[0].ndim == 2

    def level(self, k: int) -> np.ndarray:
        """Halved k times."""
        while len(self.levels) <= k:
            a = self.levels[-1]
            self.levels.append(cv2.resize(a, (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2)), interpolation=cv2.INTER_AREA))
        return self.levels[k]

    def cut(self, x0: float, y0: float, x1: float, y1: float, scale: float, channel: int | None) -> tuple[QImage, QRectF]:
        """The part x0..x1, y0..y1 (picture px) at `scale` screen px per picture px, and which part it is exactly."""
        h, w = self.shape
        k = 0
        while scale * 2 ** (k + 1) <= 1.0 and min(h, w) >> (k + 1) >= 64:
            k += 1
        a = self.level(k)
        fx, fy = a.shape[1] / w, a.shape[0] / h
        i0, i1 = max(0, math.floor(x0 * fx)), min(a.shape[1], math.ceil(x1 * fx))
        j0, j1 = max(0, math.floor(y0 * fy)), min(a.shape[0], math.ceil(y1 * fy))
        part = a[j0:max(j0 + 1, j1), i0:max(i0 + 1, i1)]
        if channel is not None and part.ndim == 3:
            part = part[..., channel]
        at = QRectF(i0 / fx, j0 / fy, part.shape[1] / fx, part.shape[0] / fy)
        size = max(1, round(at.width() * scale)), max(1, round(at.height() * scale))
        if size[0] < part.shape[1] or size[1] < part.shape[0]:
            part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
        part = np.ascontiguousarray(part)
        kind = QImage.Format.Format_Grayscale8 if part.ndim == 2 else QImage.Format.Format_RGB888
        return QImage(part.data, part.shape[1], part.shape[0], part.strides[0], kind).copy(), at


def to_screen(image: np.ndarray) -> np.ndarray:
    """A finished picture, 0..1, as 8 bits."""
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    return cv2.convertScaleAbs(np.clip(np.ascontiguousarray(image), 0, 1), alpha=255)


class PictureView(QWidget):
    clicked = Signal(float, float)  # px of the picture
    patch_clicked = Signal(int)
    tile_clicked = Signal(str)
    zoom_changed = Signal(object)
    split_changed = Signal(float)
    key_pressed = Signal(int, bool, bool)  # arrows and so on, for the timeline: key, Shift, Ctrl

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._before: Pixels | None = None
        self._after: Pixels | None = None
        self.names = ("Stack", "Sharpened")
        self.compare = "split"  # "split" | "after" | "before"
        self.split = 0.5  # the line between before and after: 0 the left edge, 0.5 the picture's middle, 1 the right edge
        self.channel: int | None = None
        self.zoom: float | str = "fit"
        self.below = 0  # px at the bottom that are kept free of it
        self.beside = 0  # px at the right where something lies on it: it moves to the left, as far as there is room
        self._bars: dict[QWidget, int] = {}
        self._pan = QPointF(0, 0)
        self._wheel = 0
        self._press: QPointF | None = None
        self._press_pan = QPointF(0, 0)
        self._dragging = self._on_split = self._no_click = False
        self._cache: dict[int, tuple[tuple, QImage, QRectF]] = {}
        self._click_at: QPointF | None = None
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self._emit_click)
        self._names_soon = QTimer(self)
        self._names_soon.setSingleShot(True)
        self._names_soon.setInterval(120)
        self._names_soon.timeout.connect(self._more_names)
        self.arcsec_per_px: float | None = None
        self.marks = Marks()
        self.show_marks = True
        self.title = ""  # top left
        self.empty_text = ""
        self.hint = ""  # below the legend's marks: "Drag: before and after"
        self.night, self.night_light, self.night_red = False, 1.0, False  # (the imager's Night and Dimmer set them)
        self.said = ""
        self._say_timer = QTimer(self)
        self._say_timer.setSingleShot(True)
        self._say_timer.timeout.connect(lambda: self.say(""))
        self.setAccessibleName("The picture")

    # -- what it shows -----------------------------------------------------------------
    def set_picture(self, after: np.ndarray | None, before: np.ndarray | None = None,
                    names: tuple[str, str] = ("Stack", "Sharpened"),
                    scale: float | None = None) -> None:
        """uint8 pictures. With `before`, both are shown beside the line. scale: arcseconds per pixel."""
        old = self._after.shape if self._after is not None else None
        self._after = None if after is None else Pixels(after)
        self._before = None if before is None or after is None or before.shape[:2] != after.shape[:2] else Pixels(before)
        self.names, self.arcsec_per_px = names, scale
        self._cache.clear()
        if old is not None and self._after is not None and self.zoom != "fit" and any(
                abs(a - b) > 0.1 * b for a, b in zip(self._after.shape, old)):  # (the live picture changes by some pixels)
            self._pan = QPointF(0, 0)
        self._update_cursor()
        self.update()

    def clear(self) -> None:
        self.marks, self.title = Marks(), ""
        self.set_picture(None)

    def set_marks(self, marks: Marks) -> None:
        self.marks = marks
        self.update()

    def has_picture(self) -> bool:
        return self._after is not None

    def shape(self) -> tuple[int, int] | None:
        return self._after.shape if self._after is not None else None

    def grey(self) -> bool:
        """There are no colours to be shown one by one."""
        return self._after is not None and self._after.grey and (self._before is None or self._before.grey)

    def two(self) -> bool:
        return self._before is not None

    def set_channel(self, channel: int | None) -> None:
        self.channel = channel
        self._cache.clear()
        self.update()

    def say(self, text: str) -> None:
        """A short line on the picture for a moment: what a key has done."""
        self.said = text
        if text:
            self._say_timer.start(SAY_MS)
        self.update()

    # -- places -------------------------------------------------------------------------
    def _fit_scale(self) -> float:
        h, w = self.shape()
        return min(self.width() / w, max(40, self.height() - self.below) / h)

    def _scale(self) -> float:
        """Widget px per px of the picture."""
        return self._fit_scale() if self.zoom == "fit" else float(self.zoom) / 100 / self.devicePixelRatioF()

    def zoom_percent(self) -> float | None:
        return None if self._after is None else self._scale() * self.devicePixelRatioF() * 100

    def _geometry(self) -> tuple[float, float, float]:
        """(scale, left, top) of the picture in the widget."""
        h, w = self.shape()
        s = self._scale()
        self._pan = self._clamp(self._pan, s)
        if self.zoom == "fit":
            left = min((self.width() - w * s) / 2, self.width() - self.beside - w * s)
            return s, max(0.0, left), (self.height() - self.below - h * s) / 2
        return s, (self.width() - w * s) / 2 + self._pan.x(), (self.height() - h * s) / 2 + self._pan.y()

    def keep_free(self, bar: QWidget, px: int) -> None:
        """So many px at the bottom stay free of a picture that is shown whole: these buttons lie there."""
        self._bars[bar] = px
        if self.below != (most := max(self._bars.values())):
            self.below = most
            self.update()

    def keep_beside(self, px: int) -> None:
        """So many px at the right are covered: a picture that is shown whole goes to the left of it, without getting smaller."""
        if self.beside != px:
            self.beside = px
            self.update()

    def bars(self) -> list[QWidget]:
        """The bars that lie on it now."""
        return [bar for bar, px in self._bars.items() if px]

    def _clamp(self, pan: QPointF, s: float) -> QPointF:
        if self.zoom == "fit" or self._after is None:
            return QPointF(0, 0)
        h, w = self.shape()
        mx, my = max(0.0, (w * s - self.width()) / 2), max(0.0, (h * s - self.height()) / 2)
        return QPointF(min(mx, max(-mx, pan.x())), min(my, max(-my, pan.y())))

    def to_widget(self, x: float, y: float) -> QPointF:
        s, ox, oy = self._geometry()
        return QPointF(ox + (x + 0.5) * s, oy + (y + 0.5) * s)

    def to_picture(self, pos: QPointF) -> tuple[float, float] | None:
        """None: beside the picture."""
        if self._after is None:
            return None
        s, ox, oy = self._geometry()
        x, y = (pos.x() - ox) / s - 0.5, (pos.y() - oy) / s - 0.5
        h, w = self.shape()
        return (x, y) if -0.5 <= x < w - 0.5 and -0.5 <= y < h - 0.5 else None

    def pannable(self) -> bool:
        if self._after is None or self.zoom == "fit":
            return False
        (h, w), s = self.shape(), self._scale()
        return w * s > self.width() + 0.5 or h * s > self.height() + 0.5

    def set_zoom(self, zoom: float | str, at: QPointF | None = None, tell: bool = False) -> None:
        """"fit" or percent, keeping the point under `at` (default: the middle) where it is."""
        if zoom != "fit":
            zoom = min(max(float(zoom), 1.0), 6400.0)
        if self._after is None:
            self.zoom, self._pan = zoom, QPointF(0, 0)
            return
        s0, ox, oy = self._geometry()
        at = at if at is not None else QPointF(self.width() / 2, self.height() / 2)
        fx, fy = (at.x() - ox) / s0, (at.y() - oy) / s0
        self.zoom = zoom
        h, w = self.shape()
        s = self._scale()
        self._pan = self._clamp(QPointF(at.x() - fx * s - (self.width() - w * s) / 2,
                                        at.y() - fy * s - (self.height() - h * s) / 2), s)
        self._update_cursor()
        self.update()
        if tell:
            self.zoom_changed.emit(self.zoom)

    def toggle_fit(self, at: QPointF | None = None) -> None:
        self.set_zoom(100.0 if self.zoom == "fit" else "fit", at, tell=True)

    def step_zoom(self, steps: int, at: QPointF | None = None) -> None:
        pct = self.zoom_percent()
        if pct is None or not steps:
            return
        fit = self._fit_scale() * self.devicePixelRatioF() * 100
        stops = zoom_steps(fit)
        sizes = [fit if v == "fit" else v for v in stops]
        if steps > 0:
            i = min(len(stops) - 1, next((k for k, v in enumerate(sizes) if v > pct * 1.001), len(stops)) + steps - 1)
        else:
            i = max(0, next((k for k in reversed(range(len(stops))) if sizes[k] < pct / 1.001), -1) + steps + 1)
        self.set_zoom(stops[i], at, tell=True)

    def zoom_text(self) -> str:
        pct = self.zoom_percent()
        if pct is None:
            return ""
        t = f"Fit · {fmt_zoom(pct)}" if self.zoom == "fit" else fmt_zoom(pct)
        if self.arcsec_per_px:
            per = self.arcsec_per_px / (pct / 100)
            return t + (f" · {per:.3f}″ per screen px" if per < 1 else f" · {per:.1f}″ per screen px")
        h, w = self.shape()
        return t + f" · {w:,} × {h:,} px"

    # -- the mouse and the keyboard --------------------------------------------------------
    def _middle(self) -> float:
        """Where the picture's middle is when it is shown whole: it may stand beside the Object view."""
        if self.zoom != "fit" or self._after is None:
            return self.width() / 2
        s, left, _ = self._geometry()
        return left + self.shape()[1] * s / 2

    def split_x(self) -> float:
        """The place of the line between before and after, in the widget."""
        return float(np.interp(self.split, (0, 0.5, 1), (0, self._middle(), self.width())))

    def _near_split(self, pos: QPointF) -> bool:
        return self.two() and self.compare == "split" and abs(pos.x() - self.split_x()) <= GRAB_PX

    def wheelEvent(self, e) -> None:  # noqa: N802
        self._wheel += e.angleDelta().y()
        steps = int(self._wheel / 120)
        if steps:
            self._wheel -= steps * 120
            self.step_zoom(steps, e.position())
        e.accept()

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and not self._near_split(e.position()):
            self._click_timer.stop()
            self._click_at, self._no_click = None, True
            self.toggle_fit(e.position())

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() != Qt.MouseButton.LeftButton or self._after is None:
            return
        self._on_split = self._near_split(e.position())
        self._press, self._press_pan, self._dragging = e.position(), QPointF(self._pan), False

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._press is None:
            self._update_cursor(e.position())
            return
        if self._on_split:
            self.split = float(np.interp(e.position().x(), (0, self._middle(), self.width()), (0, 0.5, 1)))
            self.update()
            return
        d = e.position() - self._press
        if not self._dragging and abs(d.x()) + abs(d.y()) > DRAG_PX:
            self._dragging = True
            self._update_cursor()
        if self._dragging and self.pannable():
            self._pan = self._press_pan + d
            self.update()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() != Qt.MouseButton.LeftButton or self._press is None:
            return
        was_drag, was_split = self._dragging, self._on_split
        self._press, self._dragging, self._on_split = None, False, False
        self._update_cursor(e.position())
        if was_split:
            self.split_changed.emit(self.split)
        elif was_drag or self._no_click:
            self._no_click = False
        else:
            self._click_at = e.position()
            self._click_timer.start(QApplication.doubleClickInterval())

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip and (t := self._tile_at(QPointF(e.pos()))) is not None and t.text:
            QToolTip.showText(e.globalPos(), t.text, self)
            return True
        return super().event(e)

    def _emit_click(self) -> None:
        at, self._click_at = self._click_at, None
        where = self.to_picture(at) if at is not None else None
        if where is None:
            return
        x, y = where
        m = self.marks
        if self.show_marks and m.patches is not None and len(m.patches):
            p = m.patches
            inside = np.flatnonzero((abs(p[:, 0] - x) <= p[:, 2] / 2) & (abs(p[:, 1] - y) <= p[:, 2] / 2))
            if len(inside):
                self.patch_clicked.emit(int(inside[np.argmin(np.hypot(p[inside, 0] - x, p[inside, 1] - y))]))
                return
        if (t := self._tile_at(at)) is not None:
            self.tile_clicked.emit(t.key or t.label)
            return
        self.clicked.emit(x, y)

    def _tile_at(self, at: QPointF) -> Tile | None:
        where = self.to_picture(at) if self.show_marks and self.marks.tiles else None
        return next((t for t in reversed(self.marks.tiles) if cv2.pointPolygonTest(
            t.points.astype(np.float32).reshape(-1, 1, 2), where, False) >= 0), None) if where is not None else None

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End):
            mods = e.modifiers()
            self.key_pressed.emit(e.key(), bool(mods & Qt.KeyboardModifier.ShiftModifier),
                                  bool(mods & Qt.KeyboardModifier.ControlModifier))
        else:
            super().keyPressEvent(e)

    def _update_cursor(self, pos: QPointF | None = None) -> None:
        if pos is not None and self._near_split(pos):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self.pannable():
            self.setCursor(Qt.CursorShape.ClosedHandCursor if self._dragging else Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._update_cursor()

    # -- drawing -------------------------------------------------------------------------------
    def _ink(self, c: QColor | str) -> QColor:
        c = QColor(c)
        return QColor(max(c.red(), c.green()), 0, 0, c.alpha()) if self.night else c

    def _draw_pixels(self, p: QPainter, which: Pixels, slot: int, clip: QRectF) -> None:
        s, ox, oy = self._geometry()
        h, w = self.shape()
        seen = QRectF(ox, oy, w * s, h * s).intersected(QRectF(self.rect())).intersected(clip)
        if seen.isEmpty():
            return
        dpr = self.devicePixelRatioF()
        # (the whole visible part, not only the clip: dragging the line then changes nothing in the cache)
        full = QRectF(ox, oy, w * s, h * s).intersected(QRectF(self.rect()))
        part = tuple(round(v, 3) for v in ((full.left() - ox) / s, (full.top() - oy) / s, (full.right() - ox) / s,
                                           (full.bottom() - oy) / s))
        key = (part, round(s * dpr, 6), self.channel)
        hit = self._cache.get(slot)
        if hit is None or hit[0] != key:
            img, at = which.cut(*part, s * dpr, self.channel)
            hit = self._cache[slot] = (key, img, at)
        _, img, at = hit
        p.save()
        p.setClipRect(clip)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s * dpr < 3)
        p.drawImage(QRectF(ox + at.x() * s, oy + at.y() * s, at.width() * s, at.height() * s), img)
        p.restore()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self._after is None:
            p.setPen(self._ink(theme.MUTED))
            p.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.empty_text)
            self._draw_said(p)
            return
        whole = QRectF(self.rect())
        x = round(self.split_x())
        split = self.two() and self.compare == "split"
        if split:
            self._draw_pixels(p, self._before, 0, QRectF(0, 0, x, self.height()))
            self._draw_pixels(p, self._after, 1, QRectF(x, 0, self.width() - x, self.height()))
        elif self.two() and self.compare == "before":
            self._draw_pixels(p, self._before, 0, whole)
        else:
            self._draw_pixels(p, self._after, 1, whole)
        if self.night and self.night_light < 1:
            p.fillRect(self.rect(), QColor(0, 0, 0, round(255 * (1 - self.night_light))))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_marks:
            self._draw_marks(p)
        if split:
            self._draw_split(p, x)
        elif self.two():
            self._tag(p, self.names[0 if self.compare == "before" else 1], QPointF(self.width() / 2, 8), "middle",
                      theme.TEXT if self.compare == "before" else theme.ORANGE_HI)
        self._draw_corners(p)
        self._draw_said(p)

    def _draw_split(self, p: QPainter, x: int) -> None:
        p.fillRect(QRectF(x - 1, 0, 2, self.height()), self._ink(AXIS))
        mid = QPointF(x, self.height() / 2)
        p.setPen(QPen(self._ink(AXIS), 2))
        p.setBrush(self._ink(theme.ORANGE_TINT))
        p.drawEllipse(mid, 13, 13)
        p.setPen(QPen(self._ink(theme.ORANGE_HI), 1.6))
        p.drawLine(mid + QPointF(-5, 0), mid + QPointF(5, 0))
        for d in (-1, 1):
            for up in (-3, 3):
                p.drawLine(mid + QPointF(6 * d, 0), mid + QPointF(3 * d, up))
        fm = p.fontMetrics()
        if x > fm.horizontalAdvance(self.names[0]) + 40:
            self._tag(p, self.names[0], QPointF(x - 12, 8), "right", theme.TEXT)
        if self.width() - x > fm.horizontalAdvance(self.names[1]) + 40:
            self._tag(p, self.names[1], QPointF(x + 12, 8), "left", theme.ORANGE_HI)

    def _tag(self, p: QPainter, text: str, at: QPointF, side: str, colour: str, font: QFont | None = None) -> QRectF:
        """A small text on a dark ground. at: its top, at the left end, the middle or the right end."""
        p.setFont(font or self.font())
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 16, fm.height() + 6
        r = QRectF(at.x() - {"left": 0, "middle": w / 2, "right": w}[side], at.y(), w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._ink(BOX))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(self._ink(colour))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        return r

    def _draw_corners(self, p: QPainter) -> None:
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSizeF(self.font().pointSizeF())
        if self.title:
            p.setFont(mono)
            room = self.width() - 24
            if self.two() and self.compare == "split":  # (not under the tags beside the line)
                room = max(120, round(self.split_x()) - p.fontMetrics().horizontalAdvance(self.names[0]) - 60)
                if self.split_x() < 200:
                    room = self.width() - 24
            self._tag(p, p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(room)), QPointF(8, 8), "left",
                      "#ffe08a", mono)
        z = self.zoom_text()
        if z:
            p.setFont(self.font())
            self._tag(p, z, QPointF(self.width() - 8, self.height() - p.fontMetrics().height() - 14), "right", theme.TEXT)
        items = list(self.marks.legend) if self.show_marks else []
        if self.two() and self.compare == "split":
            items.insert(0, ("split", AXIS, "Drag: before and after"))
        if self.hint:
            items.append(("", AXIS, self.hint))
        if items:
            self._draw_legend(p, items)

    def _draw_legend(self, p: QPainter, items: Sequence[tuple[str, QColor, str]]) -> None:
        p.setFont(self.font())
        fm = p.fontMetrics()
        line, sym = fm.height() + 3, 20
        w = max(fm.horizontalAdvance(t) + (sym if s else 0) for s, _, t in items) + 18
        h = line * len(items) + 10
        x0, y0 = 8, self.height() - h - 8
        for bar, px in self._bars.items():  # (above a bar that would lie on it, in a small window)
            if px and bar.isVisibleTo(self) and QRectF(bar.geometry()).adjusted(-6, -6, 6, 6).intersects(QRectF(x0, y0, w, h)):
                y0 = min(y0, bar.y() - h - 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._ink(BOX))
        p.drawRoundedRect(QRectF(x0, y0, w, h), 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i, (s, col, text) in enumerate(items):
            c = QPointF(x0 + 15, y0 + 5 + line * (i + 0.5))
            p.setPen(QPen(self._ink(col), 1.6, Qt.PenStyle.DashLine if s == "dash" else Qt.PenStyle.SolidLine))
            if s == "box":
                p.drawRoundedRect(QRectF(c.x() - 5, c.y() - 5, 10, 10), 2, 2)
            elif s == "ring":
                p.drawEllipse(c, 5, 5)
            elif s == "dash":
                p.drawLine(c + QPointF(-7, 0), c + QPointF(7, 0))
            elif s == "split":
                p.drawLine(c + QPointF(-6, 0), c + QPointF(6, 0))
                for d in (-1, 1):
                    for up in (-3, 3):
                        p.drawLine(c + QPointF(7 * d, 0), c + QPointF(4 * d, up))
            elif s == "dot":
                p.setBrush(self._ink(col))
                p.drawEllipse(c, 2.5, 2.5)
                p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(self._ink(theme.TEXT))
            p.drawText(QPointF(x0 + 9 + (sym if s else 0), c.y() + (fm.ascent() - fm.descent()) / 2), text)

    def _draw_said(self, p: QPainter) -> None:
        if self.said:
            f = QFont(self.font())
            f.setPointSizeF(f.pointSizeF() + 3)
            p.setFont(f)
            text = p.fontMetrics().elidedText(self.said, Qt.TextElideMode.ElideRight, self.width() - 60)
            self._tag(p, text, QPointF(self.width() / 2, 44), "middle", theme.TEXT, f)

    def _poly(self, pts: np.ndarray) -> QPolygonF:
        s, ox, oy = self._geometry()
        return QPolygonF([QPointF(ox + (x + 0.5) * s, oy + (y + 0.5) * s) for x, y in pts])

    def _draw_marks(self, p: QPainter) -> None:
        m = self.marks
        s, ox, oy = self._geometry()
        p.setBrush(Qt.BrushStyle.NoBrush)
        if m.patches is not None:
            view = QRectF(self.rect())
            for i, (x, y, side, q) in enumerate(m.patches):
                r = QRectF(ox + (x + 0.5 - side / 2) * s, oy + (y + 0.5 - side / 2) * s, side * s, side * s)
                if not r.intersects(view):
                    continue
                c = QColor.fromHslF(min(1.0, max(0.0, float(q))) * 125 / 360, 0.65, 0.58, 0.78)
                if i == m.chosen_patch:
                    p.setPen(QPen(self._ink(theme.TEXT), 2.4))
                else:
                    p.setPen(QPen(self._ink(c), 1.3))
                p.drawRoundedRect(r, 3, 3)
        for lines, colour, alpha, width in ((m.lines, LINES, 0.5, 1.0), (m.seams, AXIS, 0.9, 1.4)):
            c = QColor(colour)
            c.setAlphaF(alpha)
            p.setPen(QPen(self._ink(c), width))
            for line in lines:
                p.drawPolyline(self._poly(line))
        if m.outline is not None:
            p.setPen(QPen(self._ink(FOUND), 1.6))
            p.drawPolyline(self._poly(ellipse(m.outline)))
            if m.axis:
                self._draw_axis(p, m)
        for t in m.tiles:
            c = {"good": FOUND, "again": AXIS, "bad": QColor("#ff6b6b")}[t.kind]
            line = QColor(c)
            line.setAlphaF(0.6 if t.kind == "good" else 1.0)
            p.setPen(QPen(self._ink(line), 1.4))
            fill = QColor(c)
            fill.setAlphaF(0.13)
            p.setBrush(fill if t.kind != "good" else Qt.BrushStyle.NoBrush)
            poly = self._poly(t.points)
            p.drawPolygon(poly)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if t.label:
                corner = min(poly, key=lambda q: q.x() + q.y())
                p.setPen(self._ink(c))
                p.drawText(corner + QPointF(7, 7 + p.fontMetrics().ascent()), t.label)
        if m.moon is not None:
            self._draw_moon(p, m.moon, s)
        if m.km_px:
            self._draw_km(p, m.km_px / s)

    def _draw_moon(self, p: QPainter, moon: Written, s: float) -> None:
        """Names, rims and lines, with letters of the window's size at every zoom."""
        size = LETTERS / s
        o = moon.at(size, now=False)
        if not moon.ready(size):  # (once the wheel rests)
            self._names_soon.start()

        def pen(kind: str, alpha: float, width: float = 1.0) -> QPen:
            return QPen(self._ink(QColor.fromRgbF(*moon.ink[kind], alpha)), width)

        h, w = self.shape()
        s, ox, oy = self._geometry()
        p.save()
        p.setClipRect(QRectF(ox, oy, w * s, h * s), Qt.ClipOperation.IntersectClip)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(pen("grid", 0.5))
        for line in o.lines:
            p.drawPolyline(self._poly(line.points))
        for c in o.circles:
            p.setPen(pen(c.kind, 0.6))
            p.drawPolygon(self._poly(c.points))
        p.setFont(self.font())
        fm, view = p.fontMetrics(), QRectF(self.rect())
        bar = self._km_bar(self.marks.km_px / s)[1] if self.marks.km_px else QRectF()
        for t in o.texts:
            w = fm.horizontalAdvance(t.text) + 4
            r = QRectF(0, 0, w, fm.height())
            r.moveCenter(self.to_widget(t.x, t.y))
            if not r.intersects(view) or r.intersects(bar):
                continue
            p.setPen(QColor(0, 0, 0, 210))
            for d in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                p.drawText(r.translated(*d), Qt.AlignmentFlag.AlignCenter, t.text)
            p.setPen(pen(t.kind, 1.0))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, t.text)
        p.restore()

    def _more_names(self) -> None:
        if self.marks.moon is not None:
            self.marks.moon.at(LETTERS / self._geometry()[0])
            self.update()

    def _km_bar(self, km: float) -> tuple[float, QRectF]:
        """The scale bar at the bottom: how many km, and where it is with its text. km: one pixel of the screen."""
        most = km * min(220, self.width() / 4)
        step = 10 ** math.floor(math.log10(most))
        length = max(k * step for k in (1, 2, 5) if k * step <= most)
        w = length / km
        return length, QRectF((self.width() - w) / 2, self.height() - 50, w, 38)

    def _draw_km(self, p: QPainter, km: float) -> None:
        length, r = self._km_bar(km)
        w, y, x = r.width(), self.height() - 16, r.center().x()
        p.setPen(QPen(self._ink(theme.TEXT), 2))
        p.drawLine(QPointF(x - w / 2, y), QPointF(x + w / 2, y))
        for at in (x - w / 2, x + w / 2):
            p.drawLine(QPointF(at, y - 5), QPointF(at, y))
        self._tag(p, f"{length:g} km", QPointF(x, y - 34), "middle", theme.TEXT)

    def _draw_axis(self, p: QPainter, m: Marks) -> None:
        o = m.outline
        n0, n1, s0, s1 = (self.to_widget(*on_disk(o, 0, v * o.ratio)) for v in (1, 1.2, -1, -1.16))
        p.setPen(QPen(self._ink(AXIS), 1.8, Qt.PenStyle.DashLine))
        p.drawLine(n0, n1)
        p.drawLine(s0, s1)
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() + 2)
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()

        def letter(at: QPointF, text: str, colour) -> None:
            p.setPen(self._ink(colour))
            p.drawText(QRectF(at.x() - 20, at.y() - fm.height() / 2, 40, fm.height()), Qt.AlignmentFlag.AlignCenter, text)

        d = n1 - n0
        k = max(1.0, math.hypot(d.x(), d.y()))
        letter(n1 + QPointF(d.x() / k * 12, d.y() / k * 12), m.north, AXIS)
        if m.east is not None:
            letter(self.to_widget(*m.east), "E", theme.MUTED)
        p.setFont(self.font())


class PictureBar(QFrame):
    """On the picture, at the top right: one colour alone, before / after, and the marks on or off."""

    def __init__(self, view: PictureView) -> None:
        super().__init__(view)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        style(self, "pictureBar", "background: rgba(27, 27, 29, 217); border-radius: 4px;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(3)
        self.channels: list[tuple[QToolButton, int | None]] = []
        for text, c in CHANNELS:
            b = self._button("RGB" if c is None else text[0], "The picture in all its colours." if c is None
                             else f"Only {text.lower()}, as grey.",
                             "C")
            b.setAccessibleName(text)
            b.clicked.connect(lambda _=False, c=c: self.set_channel(c))
            self.channels.append((b, c))
            lay.addWidget(b)
        lay.addSpacing(6)
        self.compare_b = self._button("◧", "Before and after beside each other, with a line to drag. Off: only the result.",
                                      "B")
        self.compare_b.setAccessibleName("Before and after")
        self.compare_b.clicked.connect(lambda on: self.set_compare("split" if on else "after"))
        self.marks_b = self._button("▦", "What is drawn over the picture: patches, outline, grid, tiles.", "O")
        self.marks_b.setAccessibleName("Marks")
        self.marks_b.clicked.connect(self.set_marks)
        for b in (self.compare_b, self.marks_b):
            lay.addWidget(b)
        self.show_state()
        view.installEventFilter(self)

    def _button(self, text: str, tooltip: str, key: str) -> QToolButton:
        b = QToolButton()
        b.setText(text)
        b.setCheckable(True)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setStyleSheet("QToolButton { padding: 1px 6px; min-width: 14px; }")
        return tip(b, f"{tooltip}\nKey: {key}")

    def set_channel(self, c: int | None) -> None:
        self.view.set_channel(c)
        self.show_state()

    def next_channel(self, step: int) -> str:
        k = next(i for i, (_, c) in enumerate(CHANNELS) if c == self.view.channel)
        text, c = CHANNELS[(k + step) % len(CHANNELS)]
        self.set_channel(c)
        return text

    def set_compare(self, how: str) -> None:
        self.view.compare = how
        self.view.update()
        self.show_state()

    def set_marks(self, on: bool) -> None:
        self.view.show_marks = on
        self.view.update()
        self.show_state()

    def show_state(self) -> None:
        for b, c in self.channels:
            b.setChecked(c == self.view.channel)
            b.setVisible(not self.view.grey())
        self.compare_b.setChecked(self.view.compare == "split")
        self.marks_b.setChecked(self.view.show_marks)
        self.place()

    def place(self) -> None:
        self.adjustSize()
        self.move(self.view.width() - self.width() - 8, 8)

    def eventFilter(self, _view, e) -> bool:  # noqa: N802
        if e.type() in (e.Type.Resize, e.Type.Show):
            self.place()
        return False


__all__ = ["ZOOM_STEPS", "Marks", "PictureBar", "PictureView", "Pixels", "Tile", "ellipse", "on_disk", "to_screen"]

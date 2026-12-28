"""The graphs in the tabs, drawn by hand so that they look alike and can be dragged: which frames are used, how the quality
went through the recording, what is real detail, and the histogram."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from .widgets import BAD_RED, SKY, tip

USED, UNUSED = QColor(theme.ORANGE), QColor("#4a3a2a")
FILL, NOISE = QColor("#5a390e"), QColor(198, 40, 40, 51)
GRID = QColor("#241c15")
SHARED = QColor("#b3906c")  # what both halves share without its being real detail


def clock(s: float) -> str:
    """0:07, 1:50, 1:02:03."""
    s = max(0, int(s + 0.5))
    h, m = s // 3600, s // 60 % 60
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


def nice_step(span: float, about: int, steps=(1, 2, 5, 10)) -> float:
    """A round distance between marks, for about so many of them."""
    raw = max(span, 1e-12) / max(1, about)
    p = 10.0 ** math.floor(math.log10(raw))
    return next((s * p for s in steps if s * p >= raw), steps[-1] * p)


def time_step(span_s: float, about: int) -> float:
    for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600):
        if span_s / s <= about:
            return float(s)
    return 43200.0


def fmt_detail(v: float, unit: str) -> str:
    """0.31″, 1.3″, 12 px"""
    return (f"{v:.2f}" if v < 0.995 else f"{v:.1f}" if v < 9.95
            else f"{v:.0f}").removesuffix(".0") + ("″" if unit == "″" else f" {unit}")


class Graph(QWidget):
    """The frame of a graph: a black area with room for the numbers below."""

    L, T, R, B = 30, 8, 18, 20  # px around the drawing area

    def __init__(self, height: int, tooltip: str, name: str) -> None:
        super().__init__()
        self._h = self.least = height
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(name)
        tip(self, tooltip)

    def set_height(self, height: int) -> None:
        """As high as there is room for."""
        height = max(self.least, height)
        if height != self._h:
            self._h = height
            self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(300, self._h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(180, self._h)

    def area(self) -> QRectF:
        return QRectF(self.L, self.T, max(10, self.width() - self.L - self.R), max(10, self.height() - self.T - self.B))

    def begin(self) -> tuple[QPainter, QRectF]:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.BG))
        f = QFont(self.font())
        f.setPointSizeF(max(6.5, f.pointSizeF() - 0.5))
        p.setFont(f)
        return p, self.area()

    def below(self, p: QPainter, x: float, text: str, colour: str = theme.MUTED) -> None:
        """A number below the graph at x, kept inside the widget."""
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text)
        x = min(max(2.0, x - w / 2), self.width() - w - 2.0)
        p.setPen(QColor(colour))
        p.drawText(QPointF(x, self.height() - self.B + 3 + fm.ascent()), text)

    def empty(self, p: QPainter, text: str) -> None:
        p.setPen(QColor(theme.MUTED))
        p.drawText(self.rect().adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)


class SortedGraph(Graph):
    """The frames from the sharpest to the blurriest, with a line to drag: how many of them are used."""

    moved = Signal(float)  # percent, while it is dragged
    let_go = Signal(float)

    def __init__(self) -> None:
        super().__init__(118,
                         "The frames, from the sharpest on the left to the blurriest on the right. Drag the line: the frames "
                         "left of it are stacked. Arrow keys: one percent more or less.", "Frame selection")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.percent: float | None = None
        self.auto: float | None = None  # what the program would take
        self.place: float | None = None  # 0..1: where the frame in the picture is
        self.n = 0
        self._curve = np.zeros(0)
        self._drag = False
        self.empty_text = "The frames are not measured yet"

    def set_quality(self, quality: np.ndarray | None) -> None:
        q = np.zeros(0) if quality is None else np.asarray(quality, float)
        q = np.sort(q[np.isfinite(q)])[::-1]
        self.n = len(q)
        if self.n:
            lo, hi = np.percentile(q, 1), q[0]
            at = np.linspace(0, self.n - 1, min(self.n, 240))
            self._curve = 0.08 + 0.92 * np.clip((np.interp(at, np.arange(self.n), q) - lo) / max(hi - lo, 1e-12), 0, 1)
        else:
            self._curve = q
        self.update()

    def set_percent(self, percent: float | None, auto: float | None = None) -> None:
        if not self._drag:
            self.percent = percent
        self.auto = auto
        self.update()

    def set_place(self, place: float | None) -> None:
        if place != self.place:
            self.place = place
            self.update()

    def _at(self, u: float) -> float:
        return float(np.interp(u, np.linspace(0, 1, len(self._curve)), self._curve))

    def _x_to_percent(self, x: float) -> float:
        a = self.area()
        return float(round(min(100.0, max(1.0, (x - a.left()) / a.width() * 100))))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self.n:
            self._drag = True
            self._to(self._x_to_percent(e.position().x()))

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag:
            self._to(self._x_to_percent(e.position().x()))

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._drag:
            self._drag = False
            self.let_go.emit(self.percent)

    def _to(self, percent: float) -> None:
        if percent != self.percent:
            self.percent = percent
            self.update()
            self.moved.emit(percent)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        step = {Qt.Key.Key_Right: 1, Qt.Key.Key_Left: -1}.get(e.key())
        if step and self.percent is not None:
            self._to(min(100.0, max(1.0, self.percent + step)))
            self.let_go.emit(self.percent)
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, a = self.begin()
        if not self.n:
            self.empty(p, self.empty_text)
            return

        def pt(u: float, v: float) -> QPointF:
            return QPointF(a.left() + u * a.width(), a.bottom() - v * a.height())

        us = np.linspace(0, 1, len(self._curve))
        line = QPolygonF([pt(u, v) for u, v in zip(us, self._curve)])
        if self.percent is not None:
            u0 = self.percent / 100
            path = QPainterPath(pt(0, 0))
            for u, v in zip(us, self._curve):
                if u >= u0:
                    break
                path.lineTo(pt(u, v))
            path.lineTo(pt(u0, self._at(u0)))
            path.lineTo(pt(u0, 0))
            p.fillPath(path, FILL)
        if self.auto is not None and (self.percent is None or abs(self.auto - self.percent) > 0.6):
            p.setPen(QPen(QColor(theme.MUTED), 1, Qt.PenStyle.DashLine))
            p.drawLine(pt(self.auto / 100, 0), pt(self.auto / 100, 1))
        p.setPen(QPen(USED, 2))
        p.drawPolyline(line)
        fm = p.fontMetrics()
        for u in (0, 0.25, 0.5, 0.75, 1):
            self.below(p, pt(u, 0).x(), f"{u * 100:.0f} %")
        if self.percent is not None:
            u0 = self.percent / 100
            p.setPen(QPen(QColor(theme.TEXT), 1))
            p.drawLine(pt(u0, 0), QPointF(pt(u0, 0).x(), a.top() - 3))
            p.setBrush(USED)
            p.drawEllipse(pt(u0, self._at(u0)), 5, 5)
            text = f"{self.percent:.0f} %: {max(1, round(self.n * u0)):,} frames"
            x = pt(u0, 0).x() + 8
            if x + fm.horizontalAdvance(text) > self.width() - 4:
                x = pt(u0, 0).x() - 8 - fm.horizontalAdvance(text)
            p.fillRect(QRectF(x - 3, a.top(), fm.horizontalAdvance(text) + 6, fm.height()), QColor(theme.BG))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QPointF(x, a.top() + fm.ascent()), text)
        if self.place is not None:
            p.setPen(QPen(QColor(theme.TEXT), 2))
            p.setBrush(QColor(theme.BG))
            p.drawEllipse(pt(self.place, self._at(self.place)), 4, 4)


class TimeGraph(Graph):
    """The quality through the recording, the frames that are used in orange. Click: see that frame."""

    picked = Signal(int)  # a frame

    B = 18

    def __init__(self) -> None:
        super().__init__(96,
                         "How sharp the frames were through the recording. Orange: used. Red: left out (a cloud, a torn "
                         "frame, the planet cut off). Blue: from before Record was pressed. Click or drag to look at a frame.",
                         "Quality through the recording")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._q = np.zeros(0)
        self._used = self._bad = np.zeros(0, bool)
        self._times: np.ndarray | None = None
        self.lookback_s = 0.0
        self.frame: int | None = None
        self.empty_text = ""

    def set_frames(self, quality: np.ndarray | None, used: np.ndarray | None = None, good: np.ndarray | None = None,
                   times: np.ndarray | None = None, lookback_s: float = 0.0) -> None:
        q = np.zeros(0) if quality is None else np.asarray(quality, float)
        n = len(q)
        ok = np.isfinite(q)
        lo, hi = (np.percentile(q[ok], 1), np.percentile(q[ok], 99.8)) if ok.any() else (0.0, 1.0)
        self._q = np.where(ok, 0.08 + 0.92 * np.clip((np.where(ok, q, lo) - lo) / max(hi - lo, 1e-12), 0, 1), 0.0)
        self._used = np.zeros(n, bool) if used is None else np.asarray(used, bool)
        self._bad = np.zeros(n, bool) if good is None else ~np.asarray(good, bool)
        self._times = times if times is not None and len(times) == n and n > 1 and times[-1] > times[0] else None
        self.lookback_s = lookback_s or 0.0
        self.update()

    def set_frame(self, i: int | None) -> None:
        self.frame = i
        self.update()

    def _pick(self, x: float) -> None:
        a, n = self.area(), len(self._q)
        if n:
            self.picked.emit(int(min(n - 1, max(0, (x - a.left()) / a.width() * n))))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._pick(e.position().x())

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._pick(e.position().x())

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, a = self.begin()
        n = len(self._q)
        if not n:
            self.empty(p, self.empty_text)
            return
        span = float(self._times[-1] - self._times[0]) if self._times is not None else 0.0
        if span and self.lookback_s > 0:
            w = a.width() * min(1.0, self.lookback_s / span)
            p.fillRect(QRectF(a.left(), a.top() - 4, w, a.height() + 4), QColor(47, 115, 150, 85))
        bars = max(1, min(n, int(a.width() / 2)))
        at = (np.arange(n) * bars) // n
        count = np.maximum(1, np.bincount(at, minlength=bars))
        high = np.bincount(at, self._q, bars) / count
        used = np.bincount(at, self._used, bars) / count
        bad = np.bincount(at, self._bad, bars) / count
        high /= max(float(high.max()), 1e-6)  # (each is the average of many frames: together they use the whole height)
        w = a.width() / bars
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        red = QColor(theme.RECORDING)
        for i in range(bars):
            k = min(1.0, float(used[i]) * 1.6)
            c = red if bad[i] > 0.5 else QColor(*(round(u + (v - u) * k) for u,
                                                  v in zip(UNUSED.getRgb()[:3], USED.getRgb()[:3])))
            h = max(1.5, float(high[i]) * a.height())
            p.fillRect(QRectF(a.left() + i * w, a.bottom() - h, max(1.0, w - 0.4), h), c)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.frame is not None:
            x = a.left() + (self.frame + 0.5) / n * a.width()
            p.setPen(QPen(QColor(theme.TEXT), 1))
            p.drawLine(QPointF(x, a.top() - 4), QPointF(x, a.bottom()))
        if span:
            step = time_step(span, 5)
            for k in range(int(span / step + 0.02) + 1):
                self.below(p, a.left() + min(1.0, k * step / span) * a.width(), clock(k * step))
        else:
            for u in (0, 0.5, 1):
                self.below(p, a.left() + u * a.width(), f"{max(1, round(u * n)):,}" + (" frames" if u == 1 else ""))


class DetailGraph(Graph):
    """What is real detail: how far two stacks, made of different frames, agree at each detail size."""

    def __init__(self) -> None:
        super().__init__(106,
                         "Two stacks are made from different halves of the frames. Where the orange line is high, both show "
                         "the same: that detail is real. Where it is low, they differ: that is noise. The sharpening goes as "
                         "far as the dashed line.\nA thin line above the orange one: both halves share more there, but the "
                         "blur lets no detail that fine through. It is the pattern of the camera, or a trace of the aligning.",
                         "Real detail and noise")
        self._x = self._y = self._single = self._shared = np.zeros(0)
        self.from_blur = False  # the blur ends the real detail, not the noise
        self.unit, self.detail, self.goal = "″", None, None

    def set_curve(self, curve: dict | None, scale: float | None, detail: float | None) -> None:
        """curve: Picture.curve; scale: arcsec per px of the stack (None: sizes in px); detail: the finest both halves agree
        on."""
        c = curve or {}
        k = scale or 1.0
        x = np.asarray(c.get("period_px") or [], float) * k
        y = np.asarray(c.get("agreement") or [], float)
        s = np.asarray(c.get("single") or [], float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) if len(x) == len(y) else np.zeros(0, bool)
        order = np.argsort(-x[ok]) if ok.any() else np.zeros(0, int)
        self._x, self._y = (x[ok][order], y[ok][order]) if ok.any() else (np.zeros(0), np.zeros(0))
        self._single = s[ok][order] if ok.any() and len(s) == len(x) else np.zeros(0)
        both = np.asarray(c.get("agreement_halves") or [], float)
        self.from_blur = c.get("limit_from") == "blur"
        self._shared = both[ok][order] if self.from_blur and ok.any() and len(both) == len(x) else np.zeros(0)
        self.unit, self.detail = "″" if scale else "px", detail
        self.goal = c.get("limit")
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, a = self.begin()
        if len(self._x) < 2:
            self.empty(p, "It is there as soon as there is a stack")
            return
        small = self._x[-1]
        big = min(self._x[0], small * 24)  # (what is coarser is real in every stack)
        span = math.log(big / small)

        def fx(size: float) -> float:
            return a.left() + a.width() * min(1.0, max(0.0, math.log(big / size) / span))

        def line(ys: np.ndarray) -> QPolygonF:
            return QPolygonF([QPointF(fx(x), a.bottom() - a.height() * min(1.0, max(0.0, float(y))))
                              for x, y in zip(self._x, ys) if x <= big * 1.001])

        fm = p.fontMetrics()
        d = self.detail
        if d is not None and small * 1.001 < d < big:
            p.fillRect(QRectF(fx(d), a.top(), a.right() - fx(d), a.height()), NOISE)
        step = [s * 10.0 ** k for k in range(-2, 4) for s in (1, 2, 5)]
        taken = [fx(d)] if d is not None else []
        for s in reversed([s for s in step if small <= s <= big]):
            x = fx(s)
            if all(abs(x - t) > fm.horizontalAdvance("0.02″") + 6 for t in taken):
                taken.append(x)
                p.setPen(QPen(GRID, 1))
                p.drawLine(QPointF(x, a.top()), QPointF(x, a.bottom()))
                self.below(p, x, fmt_detail(s, self.unit))
        if len(self._single):
            p.setPen(QPen(QColor(theme.MUTED), 1.2, Qt.PenStyle.DashLine))
            p.drawPolyline(line(self._single))
        if len(self._shared):
            p.setPen(QPen(SHARED, 1.2))
            p.drawPolyline(line(np.nan_to_num(self._shared)))
        p.setPen(QPen(USED, 2))
        p.drawPolyline(line(self._y))
        p.setPen(QColor(theme.MUTED))
        p.drawText(QPointF(a.left() + 6, a.bottom() - 8), "real detail")
        if d is not None:
            x = fx(d)
            p.setPen(QPen(QColor(theme.TEXT), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, a.top()), QPointF(x, a.bottom()))
            self.below(p, x, fmt_detail(d, self.unit), theme.TEXT)
            what = "not real" if self.from_blur else "noise"
            if a.right() - x > fm.horizontalAdvance(what) + 8:
                p.setPen(QColor(BAD_RED))
                at = a.bottom() - 8 if self.from_blur else a.top() + fm.ascent() + 1  # (not on the thin line)
                p.drawText(QPointF(x + 6, at), what)


class AirGraph(QWidget):
    """The live picture's small curve: how sharp the frames were in the last minutes."""

    LAST_S = 180.0

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(132, 38)
        self.setAccessibleName("Sharpness of the last frames")
        tip(self, "How sharp the frames were, up to now at the right end. The top is the sharpest so far of this object. "
                  "Refocus when it falls and does not come back.")
        self.points: list[tuple[float, float]] = []

    def set_points(self, points: Sequence[tuple[float, float]]) -> None:
        """(seconds, sharpness 0..1)"""
        if len(points) != len(self.points) or points[-1:] != self.points[-1:]:
            self.points = list(points)
            self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.BG))
        a = QRectF(self.rect()).adjusted(4, 5, -6, -5)
        p.setPen(QPen(GRID, 1))
        for v in (0.0, 0.5, 1.0):
            p.drawLine(QPointF(a.left(), a.bottom() - v * a.height()), QPointF(a.right(), a.bottom() - v * a.height()))
        some = [(t, q) for t, q in self.points if t >= self.points[-1][0] - self.LAST_S]
        if len(some) < 2:
            return
        t1, span = some[-1][0], max(30.0, some[-1][0] - some[0][0])
        line = QPolygonF([QPointF(a.right() - (t1 - t) / span * a.width(), a.bottom() - q * a.height()) for t, q in some])
        p.setPen(QPen(USED, 1.8))
        p.drawPolyline(line)
        p.setBrush(USED)
        p.drawEllipse(line[-1], 2.6, 2.6)


class Histogram(Graph):
    """How much of the picture is how bright, with two handles: what becomes black, and what becomes white."""

    moved = Signal(float, float)  # black, white
    let_go = Signal(float, float)

    L, R = 10, 10

    def __init__(self) -> None:
        super().__init__(104,
                         "How much of the picture is how bright, for red, green and blue. Drag the left handle to what shall "
                         "be black, and the right one to what shall be white.", "Histogram")
        self._bins = np.zeros((0, 0))
        self.top = 1.0  # the brightness at the right end
        self.black, self.white = 0.0, 1.0
        self._drag = 0  # 1: black, 2: white

    @staticmethod
    def every(shape: tuple[int, ...]) -> int:
        """Of a picture of this size one pixel out of so many each way is enough."""
        return max(1, int(math.sqrt(shape[0] * shape[1] / 400_000)))

    def set_image(self, image: np.ndarray | None) -> None:
        """A linear picture, (h, w) or (h, w, 3), or only the pixels that are needed (`every`)."""
        if image is None:
            self._bins = np.zeros((0, 0))
        else:
            step = self.every(image.shape)
            a = image[::step, ::step]
            a = a.reshape(-1, 1) if a.ndim == 2 else a.reshape(-1, a.shape[2])
            self.top = max(1e-6, float(a.max()) * 1.08)
            self._bins = np.stack([np.histogram(a[:, c], 128, (0.0, self.top))[0] for c in range(a.shape[1])]).astype(float)
        self.update()

    def set_ends(self, black: float, white: float) -> None:
        if not self._drag:
            self.black, self.white = black, white
            self.update()

    def _x(self, v: float) -> float:
        a = self.area()
        return a.left() + a.width() * min(1.0, max(0.0, v / self.top))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton and self._bins.size:
            x = e.position().x()
            self._drag = 1 if abs(x - self._x(self.black)) < abs(x - self._x(self.white)) else 2
            self._to(x)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag:
            self._to(e.position().x())

    def mouseReleaseEvent(self, _e) -> None:  # noqa: N802
        if self._drag:
            self._drag = 0
            self.let_go.emit(self.black, self.white)

    def _to(self, x: float) -> None:
        a = self.area()
        v = min(1.0, max(0.0, (x - a.left()) / a.width())) * self.top
        if self._drag == 1:
            self.black = min(v, self.white - 0.01 * self.top)
        else:
            self.white = max(v, self.black + 0.01 * self.top)
        self.update()
        self.moved.emit(self.black, self.white)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p, a = self.begin()
        if not self._bins.size:
            self.empty(p, "It is there as soon as there is a stack")
            return
        k = np.sqrt(self._bins)  # (the black sky would flatten everything else)
        top = max(1.0, float(np.percentile(k[:, 3:], 99.5)))
        colours = ["#e05a4a", "#58b868", "#5b8fdc"] if len(k) == 3 else [theme.MUTED]
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for row, col in zip(k, colours):
            path = QPainterPath(a.bottomLeft())
            for i, v in enumerate(row):
                path.lineTo(a.left() + (i + 0.5) / len(row) * a.width(), a.bottom() - a.height() * min(1.0, v / top))
            path.lineTo(a.bottomRight())
            c = QColor(col)
            c.setAlpha(150)
            p.fillPath(path, c)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        for v, name in ((self.black, "black"), (self.white, "white")):
            x = self._x(v)
            p.setPen(QPen(QColor(theme.TEXT), 1))
            p.drawLine(QPointF(x, a.top() - 3), QPointF(x, a.bottom()))
            p.setBrush(USED)
            p.drawPolygon(QPolygonF([QPointF(x, a.bottom() - 7), QPointF(x - 6, a.bottom() + 3),
                                     QPointF(x + 6, a.bottom() + 3)]))
            self.below(p, x, name)



KEY = (f'<span style="color:{theme.ORANGE}">━</span> this stack')
KEY_SHARED = (f'{KEY} &nbsp;<span style="color:{SHARED.name()}">━</span> shared, but not real')
KEY_USED = f'Through the recording &nbsp;<span style="color:{theme.ORANGE}">▮</span> used'
KEY_EARLY = f'{KEY_USED} &nbsp;<span style="color:{SKY}">▮</span> before Record'  # (Planetary Imager can keep some of those)

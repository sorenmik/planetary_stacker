"""On the picture, at the bottom: the player of an animation, and the same bar for stepping through the frames of a
recording. (The line of the live picture, in live.py, lies there too.)"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from planetary_imager.gui import theme
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QWidget

from .widgets import style, tip

PAUSE_S = 1.0  # at the ends, when that is chosen
# the slider through the frames while none of them is in the picture
RESTING = (f"QSlider::sub-page:horizontal {{ background: {theme.FIELD}; }} "
           f"QSlider::handle:horizontal {{ background: {theme.MUTED}; }}")


class Strip(QFrame):
    """A bar that lies on the picture, at the bottom."""

    def __init__(self, view: QWidget) -> None:
        super().__init__(view)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        style(self, "playBar", "background: rgba(27, 27, 29, 225); border-radius: 6px;")
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(12, 7, 12, 7)
        self.lay.setSpacing(8)
        self.hide()
        view.installEventFilter(self)

    def _button(self, text: str, name: str, tooltip: str) -> QPushButton:
        b = QPushButton(text)
        b.setAccessibleName(name)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setAutoDefault(False)
        b.setStyleSheet("QPushButton { padding: 4px 9px; }")
        return tip(b, tooltip)

    def place(self) -> None:
        w = min(self.view.width() - 24, 570)
        w = max(240, w)
        self.setFixedWidth(w)
        if self.lay.hasHeightForWidth():  # (text that wraps)
            self.setFixedHeight(self.lay.totalHeightForWidth(w))
        self.adjustSize()
        # above night mode's own slider, and above the zoom when there is no room beside it
        up = 64 if getattr(self.view, "night", False) else 44 if self.view.width() - self.width() < 460 else 10
        self.move((self.view.width() - self.width()) // 2, self.view.height() - self.height() - up)
        self.view.keep_free(self, self.height() + up + 4)

    def eventFilter(self, _view, e) -> bool:  # noqa: N802
        if e.type() in (QEvent.Type.Resize, QEvent.Type.Show) and self.isVisibleTo(self.view):
            self.place()
        return False

    def show_up(self, on: bool) -> None:
        if on:
            self.place()
        self.setVisible(on)
        self.raise_()
        if not on:
            self.view.keep_free(self, 0)


class Bar(Strip):
    """A slider between two buttons."""

    def __init__(self, view: QWidget, first: tuple[str, str, str], last: tuple[str, str, str]) -> None:
        """first, last: (text, name, tooltip) of the buttons at its ends."""
        super().__init__(view)
        self.first_b, self.last_b = (self._button(*b) for b in (first, last))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.text = QLabel("")
        self.lay.addWidget(self.first_b)
        self.lay.addWidget(self.last_b)
        self.lay.addWidget(self.slider, 1)
        self.lay.addWidget(self.text)


class FrameBar(Bar):
    """Step through the frames of a recording. It is there before one is looked at: then it rests, grey, and the first touch
    brings a frame into the picture."""

    frame_wanted = Signal(int)
    closed = Signal()

    def __init__(self, view: QWidget) -> None:
        super().__init__(view, ("◀", "Frame before", "The frame before.\nKey: Shift + F"),
                         ("▶", "Next frame", "The next frame.\nKey: F"))
        tip(self.slider, "Drag to look through the recording, frame by frame.")
        self.close_b = self._button("✕", "Back to the picture", "Back to the picture.\nKey: Esc")
        stay = self.close_b.sizePolicy()
        stay.setRetainSizeWhenHidden(True)  # (the slider must not change its length under the pointer that drags it)
        self.close_b.setSizePolicy(stay)
        self.lay.addWidget(self.close_b)
        self._of: tuple[str, int] = ("", 0)  # the recording and how many frames it has
        self.resting = False
        self.first_b.clicked.connect(lambda: self.step(-1))
        self.last_b.clicked.connect(lambda: self.step(1))
        self.slider.valueChanged.connect(self.frame_wanted)
        self.slider.sliderPressed.connect(self._touched)
        self.close_b.clicked.connect(self.closed)
        for b in (self.first_b, self.last_b):
            b.setAutoRepeat(True)
            b.setAutoRepeatInterval(70)

    def begin(self, key: str, n: int) -> None:
        """For this recording. It begins in its middle; when one comes back to it, where it was left."""
        if self._of == (key, n):
            return
        self._of = key, n
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.setPageStep(max(1, n // 50))
        self.slider.setValue(n // 2)
        self.slider.blockSignals(False)
        self.text.setMinimumWidth(self.text.fontMetrics().horizontalAdvance(f"frame {n:,} of {n:,} · 00:00:00.00"))
        self.resting = False
        self.rest()

    def rest(self) -> None:
        """There is no frame in the picture."""
        if not self.resting:
            self.resting = True
            self.slider.setStyleSheet(RESTING)
            self.close_b.hide()
        self.text.setText(f"{self._of[1]:,} frames")

    def set_frame(self, i: int, text: str) -> None:
        """This one is in the picture."""
        if self.resting:
            self.resting = False
            self.slider.setStyleSheet("")
            self.close_b.show()
        if not self.slider.isSliderDown():  # (a dragged one is further on already)
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        self.text.setText(text)

    def step(self, d: int) -> None:
        if self.resting:
            self.frame_wanted.emit(self.slider.value())
        else:
            self.slider.setValue(self.slider.value() + d)

    def _touched(self) -> None:
        if self.resting:
            self.frame_wanted.emit(self.slider.value())


class Player(Bar):
    """Plays pictures: there and back, again and again, or with a pause at the ends."""

    shown = Signal(int)  # this picture is to be shown

    def __init__(self, view: QWidget) -> None:
        super().__init__(view, ("⏮", "First picture", "To the first picture, and stop."),
                         ("⏭", "Last picture", "To the last picture, and stop."))
        self.play_b = self._button("▶ Play", "Play", "Play the animation, or stop it.\nKey: Space")
        self.play_b.setStyleSheet(theme.action_button_stylesheet())
        self.play_b.setMinimumWidth(self.play_b.fontMetrics().horizontalAdvance("❚❚ Pause") + 34)
        self.lay.insertWidget(1, self.play_b)
        tip(self.slider, "Drag to go to a picture.")
        self.pictures: Sequence[np.ndarray] = ()
        self.fps, self.end = 24.0, "back"
        self.i, self._step, self._wait = 0, 1, 0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._next)
        self.play_b.clicked.connect(self.toggle)
        self.first_b.clicked.connect(lambda: self.go(0, stop=True))
        self.last_b.clicked.connect(lambda: self.go(len(self.pictures) - 1, stop=True))
        self.slider.valueChanged.connect(lambda i: self.go(i, stop=True))

    def set_pictures(self, pictures: Sequence[np.ndarray]) -> None:
        self.stop()
        self.pictures = pictures
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(pictures) - 1))
        self.slider.blockSignals(False)
        self.i = 0
        if len(pictures):
            self.go(0)

    def set_speed(self, fps: float) -> None:
        self.fps = max(1.0, fps)
        if self._timer.isActive():
            self._timer.start(round(1000 / self.fps))
        self._tell()

    def playing(self) -> bool:
        return self._timer.isActive()

    def toggle(self) -> None:
        self.stop() if self.playing() else self.play()

    def play(self) -> None:
        if len(self.pictures) > 1:
            self._wait = 0
            self._timer.start(round(1000 / self.fps))
            self.play_b.setText("❚❚ Pause")
            self.play_b.setAccessibleName("Pause")

    def stop(self) -> None:
        self._timer.stop()
        self.play_b.setText("▶ Play")
        self.play_b.setAccessibleName("Play")

    def go(self, i: int, stop: bool = False) -> None:
        if stop:
            self.stop()
        if not len(self.pictures):
            return
        self.i = min(len(self.pictures) - 1, max(0, i))
        self.slider.blockSignals(True)
        self.slider.setValue(self.i)
        self.slider.blockSignals(False)
        self._tell()
        self.shown.emit(self.i)

    def order(self) -> list[int]:
        """The pictures in the order they are shown in one round."""
        n = len(self.pictures)
        return [*range(n), *range(n - 2, 0, -1)] if self.end == "back" else list(range(n))

    def seconds(self) -> float:
        """How long one round takes."""
        extra = PAUSE_S if self.end == "pause" else 0.0
        return len(self.order()) / self.fps + extra

    def _next(self) -> None:
        n = len(self.pictures)
        if n < 2:
            self.stop()
            return
        if self._wait > 0:
            self._wait -= 1
            return
        i = self.i + self._step
        if self.end == "back":
            if not 0 <= i < n:
                self._step = -self._step
                i = self.i + self._step
        else:
            self._step = 1
            if i >= n:
                i = 0
            if self.end == "pause" and i == n - 1:
                self._wait = round(PAUSE_S * self.fps)
        self.go(i)

    def _tell(self) -> None:
        if len(self.pictures):
            n = len(self.pictures)
            self.text.setText(f"{self.i / self.fps:.1f} of {(n - 1) / self.fps:.1f} s")

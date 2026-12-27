"""The recording that is being made right now, as a stack that grows: the switch “Live” in the toolbar, its line on the picture
with the sharpness of the last frames, and Stop. The work itself is in night/live.py."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout

from . import backend
from .graphs import AirGraph
from .player import Strip
from .widgets import style, tip

if TYPE_CHECKING:
    from ..night.live import LivePicture
    from .main_window import MainWindow
    from .picture import PictureView

WAITING = "Waiting for a recording to begin"  # (as night/live.py says it)
LOOK_MS = 500  # how often its line looks how many frames there are


class LiveBar(Strip):
    """On the picture, at the bottom: how it is going, the curve, and Stop."""

    def __init__(self, view: PictureView) -> None:
        super().__init__(view)
        self.head, self.more = QLabel(""), QLabel("")
        style(self.head, "liveHead", "font-weight: 600; background: transparent;")
        for w in (self.head, self.more):
            w.setWordWrap(True)
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(self.head)
        words.addWidget(self.more)
        self.curve = AirGraph()
        self.stop_b = self._button("■ Stop", "Stop the live picture", "Leave the live picture. The recording goes on: only "
                                                                     "looking at it ends.\nKey: Esc")
        self.lay.addLayout(words, 1)
        self.lay.addWidget(self.curve)
        self.lay.addWidget(self.stop_b)

    def say(self, head: str, more: str, tooltip: str) -> None:
        if (head, more) == (self.head.text(), self.more.text()):
            return
        self.head.setText(head)
        self.more.setText(more)
        self.more.setVisible(bool(more))
        for w in (self.head, self.more):
            tip(w, tooltip)
        if self.isVisibleTo(self.view):
            self.place()


class Live(QObject):
    """While it is on, the picture belongs to it."""

    changed = Signal()  # it was switched on or off
    _got = Signal(object, object, object)  # which run, a LivePicture, the same for the screen

    def __init__(self, win: MainWindow) -> None:
        super().__init__(win)
        self.win = win
        self.on = False
        self.folder: Path | None = None
        self.now: LivePicture | None = None
        self.screen: np.ndarray | None = None
        self.scale: float | None = None
        self._run: object | None = None
        self._task = None
        self.bar = LiveBar(win.view)
        self.bar.stop_b.clicked.connect(self.stop)
        self._got.connect(self._take, Qt.ConnectionType.QueuedConnection)
        self._look = QTimer(self)
        self._look.setInterval(LOOK_MS)
        self._look.timeout.connect(self.tell)

    def start(self, folder: Path) -> None:
        """Watch this folder and the ones in it, until `stop`."""
        if self.on:
            return
        mine = self._run = object()
        self.on, self.folder, self.now, self.screen = True, folder, None, None

        def show(e) -> None:
            image = e.image
            try:
                self._got.emit(mine, e, None if image is None else backend._as_screen(image))
            except RuntimeError:  # (the window is gone)
                pass

        def ended() -> None:
            if self._run is mine:
                self._off()

        self._task = self.win.work.beside("The live picture", lambda job: backend.live(folder, job, show), None,
                                          lambda text: self.win.log_line("⚠ " + text), ended)
        self._look.start()
        self.tell()
        self.bar.show_up(True)
        self.changed.emit()

    def stop(self) -> None:
        if self.on:
            self.win.work.stop_beside()
            self._off()

    def _off(self) -> None:
        self.on, self._run, self._task, self.now, self.screen = False, None, None, None, None
        self._look.stop()
        self.bar.show_up(False)
        self.changed.emit()

    def _take(self, run: object, e: LivePicture, screen: np.ndarray | None) -> None:
        if run is not self._run:
            return
        another = self.now is None or e.number != self.now.number
        self.now = e
        if screen is not None:
            self.screen, self.scale = screen, e.stack.scale if e.stack is not None else None
        elif another:  # (nothing of this one yet: the one before is not it)
            self.screen = None
        self.tell()
        self.win.redraw()
        if e.ended:
            self.win.live_ended(e)

    # -- what it says ------------------------------------------------------------------
    def words(self) -> tuple[str, str]:
        """(how many frames and how the air is, more about it)"""
        e, doing = self.now, self._task.text if self._task is not None else ""
        if doing and not doing.startswith("Live"):  # waiting, or the folder is not there
            return f"Live: {doing[0].lower()}{doing[1:]}", e.words if e is not None else ""
        if e is None or e.ended:
            return doing or "Live", "The first picture comes after some seconds" if doing else ""
        air, _, more = e.words.partition(": ")
        if not air.startswith("The air"):
            air, more = "", e.words
        head = f"Live: {e.frames:,} frames"
        return (f"{head}, {air[0].lower()}{air[1:]}" if air else head), more[:1].upper() + more[1:]

    def tell(self) -> None:
        e, facts = self.now, []
        if e is not None:
            facts = [f"{e.frames:,} frames are in the file, {e.seen:,} were looked at, the best {e.used:,} are in the picture.",
                     f"{e.fps:.0f} frames a second." if e.fps else ""]
        self.bar.say(*self.words(), "\n".join(["It is a quick picture, not the result: the finished recording is stacked "
                                               "properly afterwards.", *(f for f in facts if f)]))
        points = e.curve if e is not None else []
        self.bar.curve.setVisible(len(points) > 1)
        self.bar.curve.set_points(points)

    def title(self) -> str:
        name = backend.body_name(self.now.object) if self.now is not None and self.now.object else ""
        return f"Live: {name}" if name else "Live"

    def empty_text(self) -> str:
        if self.now is not None and not self.now.ended:
            return self.now.words
        return f"{WAITING}.\nPress Record in Planetary Imager, or in another program that writes SER files."

"""On the Derotate tab: the stacks that the picture was turned and added up from, one by one in the picture. They are the pieces
of a long recording, or the recordings of a night (io/singles.py).

To sharpen one takes a second or two. So that nobody waits for it, all of them are made ready as soon as the tab is open, those
beside the shown one first, and one that is not ready yet is shown as it was stacked until it is."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject

from ..pipeline import look_of_singles
from . import backend
from .player import SinglesBar

if TYPE_CHECKING:
    from .main_window import MainWindow

KEPT = 60  # finished ones, for the screen
MOST = 0.4e9  # bytes: when all of them take more, only those that are looked at are made
AT_ONCE = 3  # more at a time are not faster


class OneByOne(QObject):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win)
        self.win, self.session = win, win.session
        self.bar = SinglesBar(win.view)
        self.bar.frame_wanted.connect(self.want)
        self.bar.closed.connect(self.leave)
        self.at: int | None = None  # the one that is wanted; None: the whole picture
        self.shown: backend.Single | None = None  # the one in the picture: `at`, as soon as it can be shown
        self._made: dict[tuple, backend.Single] = {}
        self._making: set[tuple] = set()
        self._cannot: dict[tuple, str] = {}  # why
        self._later: tuple[Path, int] | None = None  # (a stack's file, the one to show of it once it is open)

    def of(self):
        """io.singles.Singles of what is in the picture, None: there are none."""
        p = self.session.current
        some = p.stack.singles if p is not None and p.stack is not None else None
        return some if some is not None and len(some) > 1 else None

    def show_when_open(self, project: Path, i: int) -> None:
        """This one, as soon as the stack in this file is in the picture."""
        self._later = project, i

    def here(self) -> bool:
        """They can be looked at now."""
        w = self.win
        return w.tab is w.derotate and not w.live.on and self.of() is not None

    def show_bar(self) -> None:
        on = self.here()
        if on:
            some = self.of()
            self.bar.begin(f"{self.session.current_key} {id(some)}", len(some), some.what)
            if self.at is None:
                self.bar.rest()
        if on != self.bar.isVisibleTo(self.win.view):
            self.bar.show_up(on)
        if on and self._later is not None and self._later[0] in self._files():
            (_, i), self._later = self._later, None
            self.want(i)
            return
        self._go_ahead()

    def _files(self) -> list[Path]:
        p = self.session.current
        return [p.project, *p.finished_files[-1:]] if p.project is not None else p.finished_files[-1:]

    def step(self, d: int) -> None:
        self.bar.step(d)

    def _look(self):
        """How they are finished: (settings, their name in the keys). None: it is not known yet, the picture of them all is
        still being finished."""
        p = self.session.current
        if p is None or p.picture is None:
            return None
        # (each by itself: sharpened as far as its own halves allow, but with the picture's colours and tone)
        look = look_of_singles(p.finish_settings, p.picture.settings)
        return look, repr(look)

    def want(self, i: int) -> None:
        some = self.of()
        if some is None:
            return
        self.at = i = min(len(some) - 1, max(0, int(i)))
        look = self._look()
        key = (id(some), i, look[1]) if look is not None else None
        if key in self._made:
            self._show(self._made[key])
        elif key in self._cannot:
            self._failed(self._cannot[key])
            return
        elif self.shown is None or self.shown.number != i:  # (else: this one, with the settings from before)
            p = self.session.current
            used = p.picture.settings if p.picture is not None else None

            def done(got: backend.Single) -> None:
                if self.at == i and self.of() is some and key not in self._made:
                    self._show(got)

            self.win.work.preview("single", lambda _job: backend.soft_single(some, i, used), done, self._failed, patience_s=2.0)
        self._go_ahead()

    def _go_ahead(self) -> None:
        """Make the others ready, those beside the wanted one first."""
        some, look = self.of(), self._look()
        if look is None or not self.here():
            return
        n, (settings, name) = len(some), look
        self.win.work.stop_ahead(lambda key: not key.startswith(f"{id(some)} {name} "))  # (what is of no use any more)
        size = self.session.current.after.nbytes if self.session.current.after is not None else 0
        all_of_them = n <= KEPT and n * size <= MOST
        middle = self.at if self.at is not None else self.bar.slider.value()
        for k in sorted(range(n), key=lambda k: (abs(k - middle), -k)):
            key = (id(some), k, name)
            if key in self._made or key in self._making or key in self._cannot:
                continue
            if k != self.at and (not all_of_them or len(self._making) >= AT_ONCE):
                return
            if not self._make(some, k, settings, key):
                return

    def _make(self, some, k: int, settings, key: tuple) -> bool:
        def done(got: backend.Single) -> None:
            self._making.discard(key)
            if self.of() is not some:
                return
            if len(self._made) >= KEPT:
                self._made.pop(next(iter(self._made)))
            self._made[key] = got
            if self.at == k and (look := self._look()) is not None and look[1] == key[2]:
                self._show(got)
            self._go_ahead()

        def failed(text: str) -> None:
            self._making.discard(key)
            self._cannot[key] = text
            if self.at == k and self.of() is some:
                self._failed(text)
            self._go_ahead()

        def ended() -> None:
            if key in self._making:  # (stopped: there is room again)
                self._making.discard(key)
                self._go_ahead()

        if not self.win.work.ahead(f"{key[0]} {key[2]} {k}", lambda job: backend.single(some, k, settings, job), done, failed,
                                   ended):
            return False
        self._making.add(key)
        return True

    def _failed(self, text: str) -> None:
        self.win.log_line("⚠ " + text)
        self.leave()

    def _show(self, one: backend.Single) -> None:
        self.shown = one
        self.bar.set_frame(one.number, f"{self.of().what} {one.number + 1} of {len(self.of())} · {backend.hms(one.time)}")
        self.win.redraw()
        self.win.derotate.refresh()

    def leave(self, redraw: bool = True) -> None:
        """Back to the whole picture."""
        if self.at is None:
            return
        self.at = self.shown = None
        self.win.work.drop("single")
        if self.bar.isVisibleTo(self.win.view):
            self.bar.rest()
        if redraw:
            self.win.redraw()
            self.win.derotate.refresh()

    def forget(self) -> None:
        """Something else is in the picture."""
        self.leave(redraw=False)
        self.win.work.stop_ahead()
        self._made.clear()
        self._cannot.clear()

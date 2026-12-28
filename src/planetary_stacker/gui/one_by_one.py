"""On the Derotate tab: the stacks that the picture was turned and added up from, one by one in the picture. They are the pieces
of a long recording, or the recordings of a night (io/singles.py)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject

from . import backend
from .player import SinglesBar

if TYPE_CHECKING:
    from .main_window import MainWindow

KEPT = 60  # finished ones, for the screen
AHEAD = 0.4e9  # bytes: when all of them take less, they are made ready while the first is looked at


class OneByOne(QObject):
    def __init__(self, win: MainWindow) -> None:
        super().__init__(win)
        self.win, self.session = win, win.session
        self.bar = SinglesBar(win.view)
        self.bar.frame_wanted.connect(self.want)
        self.bar.closed.connect(self.leave)
        self.at: int | None = None  # the one that is wanted; None: the whole picture
        self.shown: backend.Single | None = None  # the one in the picture: `at`, as soon as it is ready
        self._made: dict[tuple, backend.Single] = {}
        self._cannot: set[tuple] = set()

    def of(self):
        """io.singles.Singles of what is in the picture, None: there are none."""
        p = self.session.current
        some = p.stack.singles if p is not None and p.stack is not None else None
        return some if some is not None and len(some) > 1 else None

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

    def step(self, d: int) -> None:
        self.bar.step(d)

    def want(self, i: int) -> None:
        p, some = self.session.current, self.of()
        if some is None:
            return
        self.at = i = min(len(some) - 1, max(0, int(i)))
        # (each by itself: sharpened as far as its own halves allow, but with the picture's colours and tone)
        look = backend.look_of_singles(p.finish_settings, p.picture.settings if p.picture is not None else None)
        key = (id(some), i, repr(look))
        self.win.work.drop("single ahead")
        if key in self._made:
            self._show(self._made[key])
            self._go_ahead(some, look)
            return

        def done(got) -> None:
            self._keep(key, got)
            if self.at == i and self.of() is some:
                self._show(got)
                self._go_ahead(some, look)

        def failed(text: str) -> None:
            self.win.log_line("⚠ " + text)
            self.leave()

        self.win.work.preview("single", lambda job: backend.single(some, i, look, job), done, failed, patience_s=2.0)

    def _keep(self, key: tuple, got: backend.Single) -> None:
        if len(self._made) >= KEPT:
            self._made.pop(next(iter(self._made)))
        self._made[key] = got

    def _go_ahead(self, some, look) -> None:
        """Make the others ready too, the nearest first: each takes a second or two, and then the slider shows it at once."""
        n = len(some)
        if self.shown is None or n > KEPT or n * self.shown.picture.nbytes > AHEAD:
            return
        left = [k for k in range(n) if (key := (id(some), k, repr(look))) not in self._made and key not in self._cannot]
        if not left:
            return
        k = min(left, key=lambda k: (abs(k - self.at), -k))
        key = (id(some), k, repr(look))

        def still() -> bool:
            return self.at is not None and self.of() is some

        def done(got) -> None:
            if still():
                self._keep(key, got)
                self._go_ahead(some, look)

        def failed(_text: str) -> None:  # (said when it is asked for)
            self._cannot.add(key)
            if still():
                self._go_ahead(some, look)

        self.win.work.preview("single ahead", lambda job: backend.single(some, k, look, job), done, failed)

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
        self.win.work.drop("single ahead")
        if self.bar.isVisibleTo(self.win.view):
            self.bar.rest()
        if redraw:
            self.win.redraw()
            self.win.derotate.refresh()

    def forget(self) -> None:
        """Something else is in the picture."""
        self.leave(redraw=False)
        self._made.clear()
        self._cannot.clear()

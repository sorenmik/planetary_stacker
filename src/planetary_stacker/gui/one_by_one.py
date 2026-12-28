"""The stacks that the picture was turned and added up from, one by one in the picture. They are the pieces of a long recording,
or the recordings of a night (io/singles.py). The Derotate tab has a slider for them, and a list on the picture is on every tab
that works on the picture (Tab.one_by_one): what is chosen there stays from one of these tabs to the next.

To sharpen one takes a second or two. So that nobody waits for it, all of them are made ready as soon as the tab is open, those
beside the shown one first, and one that is not ready yet is shown as it was stacked until it is."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QComboBox

from ..pipeline import look_of_singles
from . import backend
from .player import SinglesBar
from .widgets import combo, pick

if TYPE_CHECKING:
    from .main_window import MainWindow

KEPT = 60  # finished ones, for the screen
MOST = 0.6e9  # bytes: no more of them are kept, and when all of them take more, only those that are looked at are made
AT_ONCE = 3  # more at a time are not faster
AHEAD = "single"  # what their work in the background is called: nothing else is stopped with it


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
        self.box = combo((), "What is in the picture: the derotated one, or one of its single stacks. This is only "
                             "for looking: the settings count for all of them, and the derotated one is saved.", self._chosen)
        self.box.setParent(win.view)
        self.box.setAccessibleName("What is in the picture")
        self.box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.box.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # (the keys stay the picture's)
        self.box.setCursor(Qt.CursorShape.ArrowCursor)
        self.box.setMaxVisibleItems(24)
        self.box.hide()
        self._listed: tuple | None = None  # what the list was filled for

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
        return w.tab.one_by_one and not w.live.on and self.of() is not None

    def show_bar(self) -> None:
        here = self.here()
        on = here and self.win.tab is self.win.derotate
        self._show_box(here and self.win.frame is None)
        if here:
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

    def _show_box(self, on: bool) -> None:
        if on:
            some, p, tab = self.of(), self.session.current, self.win.tab
            # (the Quality and the Align tab show what the frames were compared with, as long as it is known)
            compared = tab in (self.win.quality, self.win.align) and p.measured is not None and p.measured.reference is not None
            if (now := (id(some), compared)) != self._listed:
                self._listed = now
                self.box.blockSignals(True)
                self.box.clear()
                self.box.addItem("Reference" if compared else f"Derotated: all {len(some)} {some.what}s", None)
                for k, head in enumerate(some.heads):
                    t = head["stack"].get("time")
                    self.box.addItem(f"{some.what.capitalize()} {k + 1}" + (f" · {backend.hms(t)}" if t is not None else ""), k)
                self.box.blockSignals(False)
            pick(self.box, self.at)
            self.box.adjustSize()
            self.box.move(8, self.box.fontMetrics().height() + 20)  # (below the title)
        self.box.setVisible(on)

    def _chosen(self, i: int | None) -> None:
        if i is None:
            self.leave()
        else:
            self.want(i)

    def step(self, d: int) -> None:
        self.bar.step(d)

    def title(self) -> str:
        """Of the one in the picture: "Piece 3 of 17 · 23:21:05 UTC · CM I ..." """
        one, some = self.shown, self.of()
        words = [f"{some.what.capitalize()} {one.number + 1} of {len(some)}", f"{backend.hms(one.time)} UTC",
                 "" if one.sharp else "being sharpened …", backend.meridians(self.session.current.object, one.time)]
        return " · ".join(w for w in words if w)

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
        self.win.leave_frames(redraw=False)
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
        """Make the others ready, those beside the wanted one first. (All of them on the Derotate tab only: elsewhere the computer
        has the picture itself to work on, with every move of a slider.)"""
        some, look, all_wanted = self.of(), self._look(), self.win.tab is self.win.derotate
        if look is None or not self.here() or (self.at is None and not all_wanted):
            return
        n, (settings, name) = len(some), look
        mine = f"{AHEAD} {id(some)} {name} "  # (what is of no use any more is stopped)
        self.win.work.stop_ahead(lambda key: key.startswith(AHEAD) and not key.startswith(mine))
        # (each has its picture, that before the sharpening, and how certain it is)
        size = 3 * self.session.current.after.nbytes if self.session.current.after is not None else 0
        all_of_them = n <= KEPT and n * size <= MOST
        middle = self.at if self.at is not None else self.bar.slider.value()
        for k in sorted(range(n), key=lambda k: (abs(k - middle), -k)):
            key = (id(some), k, name)
            if key in self._made or key in self._making or key in self._cannot:
                continue
            if k != self.at and (not all_of_them or len(self._making) >= AT_ONCE or not all_wanted and abs(k - middle) > 1):
                return
            if not self._make(some, k, settings, key):
                return

    def _make(self, some, k: int, settings, key: tuple) -> bool:
        def done(got: backend.Single) -> None:
            self._making.discard(key)
            if self.of() is not some:
                return
            self._made[key] = got
            while len(self._made) > 1 and (len(self._made) > KEPT or sum(one.bytes() for one in self._made.values()) > MOST):
                self._made.pop(next(iter(self._made)))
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

        if not self.win.work.ahead(f"{AHEAD} {key[0]} {key[2]} {k}", lambda job: backend.single(some, k, settings, job), done,
                                   failed, ended):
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
        self.win.work.stop_ahead(lambda key: key.startswith(AHEAD))
        self._made.clear()
        self._cannot.clear()
        self._listed = None

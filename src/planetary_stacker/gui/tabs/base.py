"""What every tab has: the window it belongs to, cards from top to bottom, and `refresh`, which shows the state of the
session."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ...model import FinishSettings, StackSettings
from ..picture import Marks
from ..widgets import Card

if TYPE_CHECKING:
    from ..main_window import MainWindow
    from ..session import Piece


@dataclass
class Shown:
    """What a tab puts in the picture. With `before`, both stand beside the line to drag."""

    after: np.ndarray | None = None
    before: np.ndarray | None = None
    names: tuple[str, str] = ("Stack", "Sharpened")
    empty: str = ""  # said instead of a picture
    title: str | None = None  # top left; None: the object and its time


class Tab(QWidget):
    title = ""
    tab_tip = ""
    stage = "picture"  # what stands where the picture is: "picture" | "choose" | "batch"
    strip = True  # the timeline is shown
    frames = False  # the slider through the frames lies on the picture as soon as a recording is in it
    one_by_one = False  # the stacks that a derotated picture was added up from can be looked at (gui/one_by_one.py)

    def __init__(self, win: MainWindow) -> None:
        super().__init__()
        self.win, self.session, self.settings = win, win.session, win.settings
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(10, 0, 10, 10)
        self.lay.setSpacing(0)
        self.build()
        self.lay.addStretch(1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """No height: Qt would ask for what the texts need in a narrow column, and a tab that fits would scroll. The scroll area
        asks for the height at its own width as well (heightForWidth), and that is the right one."""
        s = super().minimumSizeHint()
        return QSize(s.width(), 0) if self.hasHeightForWidth() else s

    def card(self, title: str) -> Card:
        c = Card(title)
        self.lay.addWidget(c)
        return c

    # -- for the tabs to fill in -----------------------------------------------------
    def build(self) -> None:
        raise NotImplementedError

    def refresh(self) -> None:
        """Show what the session knows. Called when the tab comes up, and when something changed while it is up."""

    def shown(self) -> None:
        """The tab came up."""

    def hidden(self) -> None:
        """Another tab came up."""

    def picture(self) -> Shown:
        """What is in the picture while this tab is up: the finished picture beside its stack, or whatever is there."""
        p = self.piece
        if p is None:
            return Shown(empty="Choose a recording on the timeline")
        if (one := self.one_shown()) is not None:
            return Shown(one.picture, one.before, title=self.win.singles.title())
        if p.after is not None:
            return Shown(p.after, p.before)
        return self.raw(p)

    def one_shown(self):
        """The one of several stacks that is looked at (backend.Single), None: the picture that was made of them all."""
        one = self.win.singles
        return one.shown if one.here() else None

    def raw(self, p: Piece) -> Shown:
        """Before there is a stack: a quick one, the reference, or one frame."""
        if p.first is not None:
            return Shown(p.first, title="Preview, the full stack is being made" if self.session.work.busy(f"stack {p.key}")
                         else "Preview, from a few of the frames")
        if p.measured is not None and p.measured.reference is not None:
            return Shown(p.measured.reference, empty="")
        if p.peek is not None:
            return Shown(p.peek)
        return Shown(empty=p.error or "Opening the recording …")

    def marks(self) -> Marks:
        """What is drawn over it: on the Moon the names of craters and what else is wanted."""
        return Marks(**self.win.on_moon.marks())

    # (the reference with the patches on it: for the Quality and the Align tab)
    def reference(self) -> Shown:
        p = self.piece
        m = p.measured if p is not None else None
        if m is None or m.reference is None or self.one_shown() is not None:
            return Tab.picture(self)
        n = m.n_reference
        return Shown(m.reference, title=f"Reference: the best {n:,} frames" if n else None)

    def patches(self) -> Marks:
        p = self.piece
        m = p.measured if p is not None else None
        if m is None or m.patches is None or m.reference is None or self.one_shown() is not None:
            return Marks()
        return Marks(patches=m.patches, chosen_patch=self.win.patch, legend=[
            ("box", QColor("#6fe08a"), "Alignment patch: many sharp frames here"),
            ("box", QColor("#e0776f"), "Few sharp frames here"),
            ("", QColor(), "Click a patch: its own best frames")])

    def frames_measured(self) -> tuple[str, str] | None:
        p = self.piece
        m = p.measured if p is not None else None
        if m is None or p.stack is not None:
            return None
        took = f" in {m.seconds:.0f} s" if m.seconds >= 1 else ""
        return f"Frames measured: {len(m.quality):,}{took}", (f"each part of the picture: its best {m.percent:.0f} %"
                                                              if m.percent
                                                                    else "")

    def progress(self) -> tuple[str, str] | None:
        """The line under the timeline while nothing runs: (left, right); None: what the window says by itself."""
        return None

    # -- short names -------------------------------------------------------------------
    @property
    def piece(self) -> Piece | None:
        return self.session.current

    @property
    def stacking(self) -> StackSettings:
        p = self.piece
        return p.stack_settings if p is not None else StackSettings()

    @property
    def finishing(self) -> FinishSettings:
        p = self.piece
        return p.finish_settings if p is not None else FinishSettings()

    def from_recipe(self, name: str) -> bool:
        """This setting of the finish is as the recipe for the object has it (True), as the whole night found it ("night"), or
        where the AI has set it ("ai")."""
        p = self.piece
        if p is not None and (p.recipe_name == self.session.AI_NAME or p.advice is not None and
                              getattr(p.advice.settings, name) == getattr(p.finish_settings, name)):
            return "ai"
        same = p is not None and p.given is not None and getattr(p.given, name) == getattr(p.finish_settings, name)
        return "night" if same and p.night_look else same

    @property
    def used(self) -> FinishSettings:
        """The settings of the finished picture, with what the program found by itself filled in."""
        p = self.piece
        return p.picture.settings if p is not None and p.picture is not None else self.finishing

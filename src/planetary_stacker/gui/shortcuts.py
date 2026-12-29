"""The keyboard shortcuts of the window, by the imager's rule: the letter is more, Shift + the letter is less.

They are plain letters, for one hand in the dark, so they must not get in the way of typing: a text field keeps every letter, a
number box (which takes no letters) lets them through, and an open list uses them to find an entry."""
from __future__ import annotations

import html
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit

if TYPE_CHECKING:
    from .main_window import MainWindow


@dataclass(frozen=True)
class Key:
    keys: tuple[str, ...]  # as Qt writes them
    shown: str
    does: str  # the method of Shortcuts
    text: str
    hold: bool = False  # goes on while the key is held down
    group: str = "The work"


KEYS = (
    Key(("R",), "R", "this_one", "Stack recording: stack and sharpen the one in the picture"),
    Key(("W",), "W", "whole_night", "Run batch: make everything that is ticked"),
    Key(("Esc",), "Esc", "stop", "Stop what is being done; leave “Choose by eye” or the frames"),
    Key(("Ctrl+Z",), "Ctrl + Z", "undo", "Undo", hold=True),
    Key(("Ctrl+Y", "Ctrl+Shift+Z"), "Ctrl + Y", "redo", "Redo", hold=True),
    Key(("Ctrl+O",), "Ctrl + O", "open", "Open a folder"),
    Key(("F5",), "F5", "look_again", "Look into the folder again for new recordings"),
    Key(("L",), "L", "live", "Live: the recording that is being made right now, on or off"),
    Key(("Ctrl+S",), "Ctrl + S", "save", "Save the picture"),
    Key(("S",), "S", "sharper", "Sharper", hold=True, group="The picture"),
    Key(("Shift+S",), "Shift + S", "softer", "Softer", hold=True, group="The picture"),
    Key(("A",), "A", "ask_ai", "Ask the AI: it sets the controls", group="The picture"),
    Key(("P",), "P", "more_frames", "Use more frames", hold=True, group="The picture"),
    Key(("Shift+P",), "Shift + P", "fewer_frames", "Use fewer frames", hold=True, group="The picture"),
    Key(("F",), "F", "next_frame", "The next frame (Quality, Align, Stack), or the next piece (Derotate, Sharpen, Colour)", hold=True, group="The picture"),
    Key(("Shift+F",), "Shift + F", "frame_before", "The frame or the piece before", hold=True, group="The picture"),
    Key(("Space",), "Space", "play", "Play the animation, or pause", group="The picture"),
    Key(("1", "2", "3", "4", "5", "6"), "1 – 6", "pick", "Choose by eye: this version", group="The picture"),
    Key(("Return", "Enter"), "Enter", "take", "Choose by eye: use the chosen version", group="The picture"),
    Key(("B",), "B", "compare", "Before and after beside each other, or only the result", group="What you see"),
    Key(("C",), "C", "next_colour", "One colour alone: red, green, blue, all", group="What you see"),
    Key(("Shift+C",), "Shift + C", "colour_before", "The same, backwards", group="What you see"),
    Key(("O",), "O", "marks", "Patches, outline, grid or tiles on or off", group="What you see"),
    Key(("+", "="), "+", "zoom_in", "Zoom in", hold=True, group="What you see"),
    # (=: the same key without Shift on an English keyboard)
    Key(("-",), "−", "zoom_out", "Zoom out", hold=True, group="What you see"),
    Key(("Z",), "Z", "fit", "Zoom: the whole picture, or 100 %", group="What you see"),
    Key(("N",), "N", "night", "Night mode: everything in red, or back", group="What you see"),
    Key(("F1",), "F1", "show_list", "Open or close this list", group="What you see"),
)
LETTERS = {Qt.Key(ord(k.keys[0][-1])) for k in KEYS if len(k.keys[0].split("+")[-1]) == 1 and k.keys[0][-1].isalpha()
           and "Ctrl" not in k.keys[0]}


def list_html() -> str:
    """The Shortcuts tab of the Help window."""
    out = ["<h2>Keyboard shortcuts</h2>"]
    for group in dict.fromkeys(k.group for k in KEYS):
        rows = "".join(f'<tr><td style="padding: 3px 24px 3px 0;"><b>{html.escape(k.shown)}</b></td>'
                       f'<td style="padding: 3px 0;">{html.escape(k.text)}</td></tr>' for k in KEYS if k.group == group)
        out.append(f"<h3>{group}</h3><table>{rows}</table>")
    out.append("<h3>On the timeline</h3><table>"
               + "".join(f'<tr><td style="padding: 3px 24px 3px 0;"><b>{a}</b></td><td style="padding: 3px 0;">{b}</td></tr>'
                         for a, b in (
                   ("← →", "The recording before or after"), ("Shift + ← →", "Choose more of them"), ("Ctrl + A", "Choose all"),
                   ("Drag", "Choose several"), ("Ctrl + click", "Choose or leave out one"), ("Double-click", "Stack this one")))
               +
               "</table><p>One rule: the letter is more, Shift + the letter is less.</p><p>In a text field the letters are "
               "text. Press Enter or click the picture to leave the field.</p>")
    return "\n".join(out)


class _NumberBox(QObject):
    """A number box takes no letters, but keeps them from the shortcuts."""

    def eventFilter(self, _w, e) -> bool:  # noqa: N802
        if (e.type() == QEvent.Type.ShortcutOverride and e.key() in LETTERS
                and not e.modifiers() & ~Qt.KeyboardModifier.ShiftModifier):
            e.ignore()
            return True
        return False


class _EnterLeaves(QObject):
    """Enter ends the typing: the box takes what is in it, and lets the keyboard go."""

    def eventFilter(self, w, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            QTimer.singleShot(0, w.clearFocus)  # (once the box has done its own with the key)
        return False


class _OpenList(QObject):
    """An open list finds an entry by its first letter: no shortcuts until it closes."""

    def eventFilter(self, _w, e) -> bool:  # noqa: N802
        if e.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            self.parent().enable(e.type() == QEvent.Type.Hide)
        return False


class Shortcuts(QObject):
    """Made last, when the window has all its tabs."""

    def __init__(self, win: MainWindow) -> None:
        super().__init__(win)
        self.win = win
        self._all: list[QShortcut] = []
        self._by_eye: list[QShortcut] = []  # only while there is something to choose
        for k in KEYS:
            for i, keys in enumerate(k.keys):
                s = QShortcut(QKeySequence(keys), win)
                s.setAutoRepeat(k.hold)
                s.activated.connect(partial(self.press, k, i))
                self._all.append(s)
                if k.does in ("pick", "take"):
                    self._by_eye.append(s)
        number, enter, opened = _NumberBox(self), _EnterLeaves(self), _OpenList(self)
        for w in win.findChildren(QAbstractSpinBox):
            w.installEventFilter(number)
            w.installEventFilter(enter)
        for w in win.findChildren(QLineEdit):
            if not isinstance(w.parent(), (QAbstractSpinBox, QComboBox)):
                w.installEventFilter(enter)
        for w in win.findChildren(QComboBox):
            w.view().installEventFilter(opened)
        self.enable(True)

    def enable(self, on: bool) -> None:
        for s in self._all:
            s.setEnabled(on and (s not in self._by_eye or self.win.sharpen.choosing))

    def press(self, k: Key, i: int = 0) -> None:
        if QApplication.activePopupWidget() is not None:  # (a menu is open)
            return
        do = getattr(self, k.does)
        do(i) if k.does == "pick" else do()

    # -- what the keys do --------------------------------------------------------------
    def this_one(self) -> None:
        self.win.run_this()

    def whole_night(self) -> None:
        self.win.run_night()

    def stop(self) -> None:
        self.win.escape()

    def undo(self) -> None:
        self.win.undo()

    def redo(self) -> None:
        self.win.redo()

    def open(self) -> None:
        self.win.open_folder_dialog()

    def look_again(self) -> None:
        self.win.refresh_night()

    def live(self) -> None:
        self.win.live_b.click()

    def save(self) -> None:
        self.win.save_tab.save()

    def ask_ai(self) -> None:
        self.win.ask_ai()

    def _sharpness(self, d: float) -> None:
        p = self.win.session.current
        if p is None or p.stack is None:
            busy = p is not None and self.win.session.work.busy(f"stack {p.key}")
            self.win.say("Sharpness: wait until the recording is stacked" if busy else
                         "Sharpness: stack the recording first (R)")
            return
        if self.win.sharpen.by_layers():
            back = "Auto gives" if p.finish_settings.method != "none" else "another method than Layers only gives"
            self.win.say(f"Sharpness: set by hand with the layers (Sharpen tab); {back} these keys back")
            return
        self.win.sharpen.step(d)
        v = p.finish_settings.strength
        self.win.say("Sharpness: as found by the program" if v == 0 else f"Sharpness {v:+.1f}".replace("-", "−"))

    def sharper(self) -> None:
        self._sharpness(0.1)

    def softer(self) -> None:
        self._sharpness(-0.1)

    def _frames(self, d: float) -> None:
        p = self.win.session.current
        if p is None or p.kind != "recording":
            self.win.say("Choose a recording first")
            return
        self.win.quality.step(d)
        self.win.say(f"Use the best {p.stack_settings.percent:.0f} % of the frames")

    def more_frames(self) -> None:
        self._frames(1)

    def fewer_frames(self) -> None:
        self._frames(-1)

    def next_frame(self) -> None:
        self.win.step_frame(1)

    def frame_before(self) -> None:
        self.win.step_frame(-1)

    def play(self) -> None:
        if self.win.player.isVisible():
            self.win.player.toggle()

    def pick(self, i: int) -> None:
        self.win.choose_view.choose(i)

    def take(self) -> None:
        self.win.sharpen._use()

    def compare(self) -> None:
        view = self.win.view
        if not self._picture():
            return
        self.win.bar.set_compare("after" if view.compare == "split" else "split")
        self.win.say("Before and after" if view.compare == "split" else "Only the result")

    def _picture(self) -> bool:
        """Is there a picture that these keys can change the view of?"""
        if self.win.stage.currentWidget() is self.win.view and self.win.view.has_picture():
            return True
        self.win.say("There is no picture yet")
        return False

    def _colour(self, step: int) -> None:
        if not self._picture():
            return
        self.win.say("This picture has no colours" if self.win.view.grey() else self.win.bar.next_channel(step))

    def next_colour(self) -> None:
        self._colour(1)

    def colour_before(self) -> None:
        self._colour(-1)

    def marks(self) -> None:
        self.win.bar.set_marks(not self.win.view.show_marks)

    def zoom_in(self) -> None:
        self.win.view.step_zoom(1)

    def zoom_out(self) -> None:
        self.win.view.step_zoom(-1)

    def fit(self) -> None:
        self.win.view.toggle_fit()

    def night(self) -> None:
        self.win.night_b.toggle()

    def show_list(self) -> None:
        self.win.toggle_help("Shortcuts")

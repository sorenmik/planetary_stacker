"""The small pieces every tab is made of, in the imager's look: cards, labelled rows, a number box that can be automatic, notes.
What the imager has already (tips, number boxes, wheel handling) is taken from there."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from planetary_imager.gui import theme
from planetary_imager.gui.widgets import (  # noqa: F401  (the tabs take them from here)
    PointSpinBox, copy_tips_to_labels, style, tip, wheel_scrolls_only, wide_list,
)
from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)

LABEL_W = 92  # px: the labels of all forms, so that the fields of all cards start in one line
OFF = "#5c5650"  # what cannot be used now, as on the imager's buttons
# What the imager's theme has no look for: a checkbox, a card's title and a text that cannot be used now
MORE_STYLE = f"""
QCheckBox::indicator:disabled {{ border-color: #3a342e; }}
QCheckBox::indicator:checked:disabled {{ background: #3a342e; border-color: #3a342e; }}
QGroupBox::title:disabled {{ color: {OFF}; }}
QLabel:disabled {{ color: {OFF}; }}
"""
OK_GREEN, BAD_RED, SKY = "#7ccf80", "#ff9d9d", "#5b8fb0"  # found / problem / look back and the planet's height


class Card(QGroupBox):
    """A group: a caption in capitals above a card. `v` is its layout."""

    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(10, 2, 10, 8)
        self.v.setSpacing(7)
        self._form: QFormLayout | None = None

    def add(self, *what: QWidget | QLayout | None, stretch: Sequence[int] = ()) -> QHBoxLayout | None:
        """One thing fills the row; several stand beside each other (None: the space between them)."""
        self._form = None
        if len(what) == 1:
            w = what[0]
            self.v.addLayout(w) if isinstance(w, QLayout) else self.v.addWidget(w)
            return None
        r = row(*what, stretch=stretch)
        self.v.addLayout(r)
        return r

    def field(self, label: str, *what: QWidget | QLayout | None) -> QLabel:
        """A labelled row. The label takes the tooltip of its control (copy_tips_to_labels)."""
        if self._form is None:
            f = self._form = QFormLayout()
            f.setContentsMargins(0, 0, 0, 0)
            f.setHorizontalSpacing(10)
            f.setVerticalSpacing(7)
            f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            self.v.addLayout(f)
        lab = QLabel(label)
        lab.setFixedWidth(LABEL_W)
        one = what[0] if len(what) == 1 else row(*what)
        self._form.addRow(lab, one)
        if isinstance(one, QWidget):
            lab.setBuddy(one)
        return lab


def row(*what: QWidget | QLayout | None, stretch: Sequence[int] = ()) -> QHBoxLayout:
    r = QHBoxLayout()
    r.setContentsMargins(0, 0, 0, 0)
    r.setSpacing(8)
    for i, w in enumerate(what):
        k = stretch[i] if i < len(stretch) else 0
        if w is None:
            r.addStretch(1)
        elif isinstance(w, QLayout):
            r.addLayout(w, k)
        else:
            r.addWidget(w, k, Qt.AlignmentFlag.AlignVCenter)
    return r


def note(text: str = "", muted: bool = True, colour: str = "") -> QLabel:
    """A text that wraps. HTML is understood."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.TextFormat.RichText)
    colour = colour or (theme.MUTED if muted else "")
    if colour:
        style(lab, "note", f"color: {colour};")
        lab.setStyleSheet(lab.styleSheet() + f" #note:disabled {{ color: {OFF}; }}")
    p = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    p.setHeightForWidth(True)
    lab.setSizePolicy(p)
    return lab


def small(text: str = "") -> QLabel:
    """A muted remark at the end of a row. Never the reason for a wider window: what does not fit is in the tooltip."""
    return Elided(text)


class Elided(QLabel):
    """One line that is cut off with … when there is no room; the whole text is then the tooltip."""

    cut = Qt.TextElideMode.ElideRight  # (a path is cut in its middle: its end says most)

    def __init__(self, text: str = "", colour: str = theme.MUTED) -> None:
        super().__init__()
        self._full = ""
        style(self, "small", f"color: {colour};")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(20)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text
        self._fit()

    def fullText(self) -> str:  # noqa: N802
        return self._full

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.fontMetrics().horizontalAdvance(self._full) + 4, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(20, super().minimumSizeHint().height())

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit()

    def _fit(self) -> None:
        shown = self.fontMetrics().elidedText(self._full, self.cut, max(20, self.width()))
        if shown != self.text():
            super().setText(shown)
        self.setToolTip(self._full if shown != self._full else "")


def check(text: str, tooltip: str, on: bool = False, changed: Callable[[bool], None] | None = None) -> QCheckBox:
    c = tip(QCheckBox(text), tooltip)
    c.setChecked(on)
    if changed is not None:
        c.toggled.connect(changed)
    return c


def button(text: str, tooltip: str, clicked: Callable[[], None] | None = None, main: bool = False) -> QPushButton:
    b = tip(QPushButton(text), tooltip)
    b.setAutoDefault(False)
    if main:
        b.setStyleSheet(theme.action_button_stylesheet())
    if clicked is not None:
        b.clicked.connect(lambda: clicked())
    return b


def combo(items: Sequence[tuple[str, object]], tooltip: str, changed: Callable[[object], None] | None = None) -> QComboBox:
    c = tip(QComboBox(), tooltip)
    for text, data in items:
        c.addItem(text, data)
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(6)
    c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    wide_list(c)
    if changed is not None:
        c.currentIndexChanged.connect(lambda _: changed(c.currentData()))
    return c


def pick(c: QComboBox, data: object) -> None:
    """Show this entry, without telling anybody."""
    i = next((k for k in range(c.count()) if c.itemData(k) == data), -1)
    if i >= 0 and i != c.currentIndex():
        c.blockSignals(True)
        c.setCurrentIndex(i)
        c.blockSignals(False)


def tick(c: QCheckBox | QPushButton, on: bool) -> None:
    """The same for a check box."""
    c.blockSignals(True)
    c.setChecked(on)
    c.blockSignals(False)


class Choice(QWidget):
    """Buttons beside each other, one of which is on ("Auto | By hand")."""

    changed = Signal(object)

    def __init__(self, items: Sequence[tuple[str, object, str]]) -> None:
        """items: (text, value, tooltip)"""
        super().__init__()
        self._group = QButtonGroup(self)
        self._buttons: list[tuple[QPushButton, object]] = []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        for text, value, t in items:
            b = tip(QPushButton(text), t)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, v=value: self.changed.emit(v))
            self._group.addButton(b)
            self._buttons.append((b, value))
            lay.addWidget(b)
        self._buttons[0][0].setChecked(True)

    def value(self) -> object:
        return next((v for b, v in self._buttons if b.isChecked()), None)

    def none(self) -> None:
        """None of them is on."""
        self._group.setExclusive(False)
        for b, _ in self._buttons:
            b.setChecked(False)
        self._group.setExclusive(True)

    def set(self, value: object) -> None:
        """Show it, without telling anybody."""
        for b, v in self._buttons:
            if v == value:
                b.setChecked(True)

    def button(self, value: object) -> QPushButton:
        return next(b for b, v in self._buttons if v == value)


def badge(b: QPushButton, auto: bool, tooltip: str, text: str = "BY HAND") -> None:
    """The small orange AUTO behind a value that the program found, or another text (BY HAND) without the orange."""
    b.setObjectName("badge")
    b.setText("AUTO" if auto else text)
    look = (f"color: #0b0b0b; background: {theme.ORANGE}; border: 1px solid {theme.ORANGE};" if auto else
            f"color: {theme.MUTED}; background: transparent; border: 1px solid #5c5650;")
    b.setStyleSheet(f"QPushButton#badge {{ {look} border-radius: 3px; font-size: 7pt; font-weight: bold; padding: 1px 5px; }}"
                    f"QPushButton#badge:hover {{ border-color: {theme.ORANGE_HI}; }}")
    tip(b, tooltip)


class AutoSpin(QWidget):
    """A number that the program finds by itself until the user types one. The orange AUTO badge says so; pressing it gives the
    number back to the program. `changed` is told the new number, or None for automatic."""

    changed = Signal(object)

    def __init__(self, lo: float, hi: float, tooltip: str, step: float = 1, decimals: int = 0, suffix: str = "",
                 width: int = 88) -> None:
        super().__init__()
        self.box = PointSpinBox() if decimals else QSpinBox()
        if decimals:
            self.box.setDecimals(decimals)
        self.box.setRange(lo, hi)
        self.box.setSingleStep(step)
        self.box.setSuffix(suffix)
        self.box.setKeyboardTracking(False)
        self.box.setMinimumWidth(width)
        self.box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.badge = QPushButton("AUTO")
        self.badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.badge.setAutoDefault(False)
        self.note = small()
        tip(self.box, tooltip)
        self.setToolTip(self.box.toolTip())
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        for w in (self.box, self.badge):
            lay.addWidget(w)
        lay.addWidget(self.note, 1)
        self._auto = True
        self._known = self._recipe = False
        self._touched = False
        self.box.valueChanged.connect(self._typed)
        self.box.lineEdit().textEdited.connect(self._begun)
        self.box.editingFinished.connect(self._ended)
        self.badge.clicked.connect(self._back)
        self._show()

    def value(self) -> float | None:
        """None: automatic."""
        return None if self._auto else self.box.value()

    def set(self, value: float | None, found: float | None = None, remark: str | None = None,
            recipe: bool | str = False) -> None:
        """value: what the user typed, None: automatic. found: what the program found, to show then. recipe: the value comes
        from the object's recipe (True), from the look the whole night found ("night"), or from the AI ("ai"). Tells nobody."""
        self._auto, self._recipe = value is None, recipe if value is not None else False
        shown = found if value is None else value
        self._known = shown is not None
        self.box.blockSignals(True)
        self.box.setSpecialValueText("" if self._known else "–")  # (not known yet: no number that means nothing)
        if shown is None:
            self.box.setValue(self.box.minimum())
        else:
            self.box.setValue(shown if isinstance(self.box, PointSpinBox) else round(shown))
        self.box.blockSignals(False)
        if remark is not None:
            self.note.setText(remark)
        self._show()

    def _begun(self, _text: str) -> None:
        self._touched = True

    def _ended(self) -> None:
        """The number that is shown already, typed in, counts as well: then it stays, whatever the program would find."""
        if self._touched and self._auto and self._known:
            self._typed(self.box.value())
        self._touched = False

    def _typed(self, v: float) -> None:
        self._touched = False
        self._auto, self._known, self._recipe = False, True, False
        self.box.setSpecialValueText("")
        self._show()
        self.changed.emit(v)

    def _back(self) -> None:
        if self._auto and not self._known:
            return
        self._auto, self._recipe = not self._auto, False
        self._show()
        self.changed.emit(None if self._auto else self.box.value())

    def _show(self) -> None:
        badge(self.badge, self._auto, "Found by the program. Type a number to choose it yourself." if self._auto else
              "Set by the AI. Type another number to change it, or press to let the program find it instead." if
              self._recipe == "ai" else
              "Set by the batch: found on the best recording of this object and used for all of them, so that they "
              "can be compared. Press to let the program find it for this one instead." if self._recipe == "night" else
              "From the recipe for this object. Press to let the program find it instead." if self._recipe else
              "Chosen by you. Press to let the program find it again.",
              {"night": "BATCH", "ai": "AI", True: "RECIPE"}.get(self._recipe, "BY HAND"))


class Slider(QSlider):
    """A slider for numbers with a point: lo..hi in steps. `moved` while it is dragged, `let_go` when the value stands.
    `number` makes the box that belongs beside it: every setting can be read, and typed in again."""

    moved = Signal(float)
    let_go = Signal(float)

    def __init__(self, lo: float, hi: float, value: float, tooltip: str, step: float = 0.01) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.lo, self.step = lo, step
        self.box: PointSpinBox | None = None
        self.setRange(0, round((hi - lo) / step))
        self.setPageStep(max(1, self.maximum() // 10))
        self.setMinimumWidth(60)
        self.setStyleSheet("QSlider { background: transparent; }")  # (it lies on a card)
        tip(self, tooltip)
        self.set(value)
        self.valueChanged.connect(self._changed)
        self.sliderReleased.connect(lambda: self.let_go.emit(self.get()))

    def number(self, width: int = 48) -> PointSpinBox:
        """The box with the slider's number: it shows it, takes another one, and is off or hidden when the slider is."""
        b = self.box = PointSpinBox()
        b.setDecimals(2)
        b.setSingleStep(self.step)
        b.setKeyboardTracking(False)
        b.setButtonSymbols(PointSpinBox.ButtonSymbols.NoButtons)
        b.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        b.setFixedWidth(width)
        b.setStyleSheet("QDoubleSpinBox { padding: 1px 4px; }")
        b.setRange(self.lo, self.get_end())
        b.setValue(self.get())
        b.setEnabled(self.isEnabled())
        b.setToolTip(self.toolTip())
        b.setAccessibleDescription(self.accessibleDescription())
        b.valueChanged.connect(self._typed)
        return b

    def get_end(self) -> float:
        return round(self.lo + self.maximum() * self.step, 6)

    def _typed(self, v: float) -> None:
        self.setValue(round((v - self.lo) / self.step))
        self._show_number()  # (the nearest that the slider can stand at)

    def _show_number(self) -> None:
        if self.box is not None:
            self.box.blockSignals(True)
            self.box.setValue(self.get())
            self.box.blockSignals(False)

    def changeEvent(self, e) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == QEvent.Type.EnabledChange and self.box is not None:
            self.box.setEnabled(self.isEnabled())

    def setVisible(self, on: bool) -> None:  # noqa: N802
        super().setVisible(on)
        if getattr(self, "box", None) is not None:
            self.box.setVisible(on)

    def setToolTip(self, text: str) -> None:  # noqa: N802
        super().setToolTip(text)
        if self.box is not None:
            self.box.setToolTip(text)

    def setAccessibleDescription(self, text: str) -> None:  # noqa: N802
        super().setAccessibleDescription(text)
        if self.box is not None:
            self.box.setAccessibleDescription(text)

    def setAccessibleName(self, name: str) -> None:  # noqa: N802
        super().setAccessibleName(name)
        if self.box is not None:
            self.box.setAccessibleName(name)

    def set_end(self, hi: float) -> None:
        """Another right end."""
        if not self.isSliderDown() and round((hi - self.lo) / self.step) != self.maximum():
            self.blockSignals(True)
            self.setMaximum(round((hi - self.lo) / self.step))
            self.blockSignals(False)
            if self.box is not None:
                self.box.blockSignals(True)
                self.box.setMaximum(self.get_end())
                self.box.blockSignals(False)

    def get(self) -> float:
        return self.lo + self.value() * self.step

    def set(self, value: float) -> None:
        """Show it, without telling anybody (and not while the user drags it)."""
        if not self.isSliderDown():
            self.blockSignals(True)
            self.setValue(round((value - self.lo) / self.step))
            self.blockSignals(False)
            self.update()
            self._show_number()

    def _changed(self, _v: int) -> None:
        self._show_number()
        self.moved.emit(self.get())
        if not self.isSliderDown():
            self.let_go.emit(self.get())


def elided_path(path: str, most: int = 34) -> str:
    """A folder's path shortened in the middle: its disk, and its end."""
    if len(path) <= most:
        return path
    parts = path.replace("\\", "/").split("/")
    end = parts[-1]
    for p in reversed(parts[1:-1]):
        if len(parts[0]) + len(p) + len(end) + 5 > most:
            break
        end = f"{p}/{end}"
    return f"{parts[0]}/…/{end}"


def clear_layout(lay: QLayout) -> None:
    while lay.count():
        it = lay.takeAt(0)
        if it.widget() is not None:
            it.widget().deleteLater()
        elif it.layout() is not None:
            clear_layout(it.layout())

"""What can be written on a picture of the Moon: names of craters, latitude and longitude, a scale in km. The same card on two
tabs, and what it puts over the picture on every tab that shows the finished one."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QGridLayout

from . import backend
from .widgets import AutoSpin, Card, check, note, tick

if TYPE_CHECKING:
    from .main_window import MainWindow

SWITCHES = (("moon_names", "Names of craters", "The names of seas, craters and mountains."),
            ("moon_grid", "Latitude and longitude", "Lines of latitude and longitude on the Moon."),
            ("moon_km", "Scale in km", "A line that says how large things are on the Moon."))


class Written:
    """Names, lines and craters' rims for one picture. The further one looks in, the more names there are: they are worked out
    for each zoom (in steps of 1.4) when it is first needed, which takes about a tenth of a second."""

    def __init__(self, stack, names: bool, grid: bool) -> None:
        self.stack, self.names, self.grid = stack, names, grid
        self.ink = backend.moon_ink()
        self._made: dict[int, object] = {}

    def _step(self, size: float) -> int:
        return round(2 * math.log2(max(0.5, size)))

    def ready(self, size: float) -> bool:
        return self._step(size) in self._made

    def at(self, size: float, now: bool = True):
        """The overlay for letters of this height, px of the picture. now False: the one that is there and fits best."""
        k = self._step(size)
        if k not in self._made and (now or not self._made):
            self._made[k] = backend.moon_overlay(self.stack, self.names, self.grid, 2 ** (k / 2))
        return self._made[min(self._made, key=lambda i: abs(i - k))]


class OnTheMoon:
    """What is drawn over the picture, worked out once for each stack and choice."""

    def __init__(self, win: MainWindow) -> None:
        self.win = win
        self._made: tuple = (None, {})

    def wanted(self) -> bool:
        return any(getattr(self.win.settings, k) for k, *_ in SWITCHES)

    def marks(self) -> dict:
        """moon and km_px for picture.Marks; empty when nothing is wanted, or its place is not known."""
        p, s = self.win.session.current, self.win.settings
        if p is None or p.stack is None or p.object != "moon" or not p.stack.info.get("moon") or not self.wanted():
            return {}
        want = (id(p.stack), str(p.stack.info["moon"]), s.moon_names, s.moon_grid, s.moon_km)
        if self._made[0] != want:
            self._made = want, {"moon": Written(p.stack, s.moon_names, s.moon_grid) if s.moon_names or s.moon_grid else None,
                                "km_px": backend.km_per_px(p.stack) if s.moon_km else None}
        return self._made[1]


class MoonCard(Card):
    def __init__(self, win: MainWindow) -> None:
        super().__init__("On the picture")
        self.win = win
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(7)
        self.boxes = {}
        for k, (name, text, t) in enumerate(SWITCHES):
            w = self.boxes[name] = check(text, t + " The program looks for the place on the Moon's map when you ask for it the "
                                         "first time. The Save tab can write it into the file.", getattr(win.settings, name),
                                         lambda on, name=name: self._set(name, on))
            g.addWidget(w, k // 2, k % 2)
        self.add(g)
        self.said = note()
        self.add(self.said)
        self.scale = AutoSpin(0.02, 20.0, "How large a pixel is on the sky, in arcseconds: 206 × pixel size in µm / focal "
                                          "length in mm. 3 % off is near enough, the rest is measured.", step=0.01, decimals=3,
                              suffix="″/px", width=104)
        self.scale.changed.connect(self._scale)
        self.scale_label = self.field("Pixel size", self.scale)

    def _set(self, name: str, on: bool) -> None:
        setattr(self.win.settings, name, on)
        self.refresh()
        if on:  # (key O may have hidden everything that is drawn over the picture)
            self.win.bar.set_marks(True)
        self.win.refresh_marks()

    def _scale(self, v: float | None) -> None:
        p = self.win.session.current
        if p is not None:
            self.win.session.set_known([p], "scale", v)

    def refresh(self) -> None:
        p, s = self.win.session.current, self.win.settings
        for name, w in self.boxes.items():
            tick(w, getattr(s, name))
        moon = p is not None and p.object == "moon"
        self.setVisible(p is None or moon)
        if not moon:
            return
        wanted, stacked = self.win.on_moon.wanted(), p.stack is not None
        if wanted and stacked:
            self.win.session.find_on_moon()
        found = stacked and bool(p.stack.info.get("moon"))
        self.said.setText("" if found or not wanted else p.moon_note if stacked else
                          "Once the recording is stacked and found on the Moon's map.")
        self.said.setVisible(bool(self.said.text()))
        typed = p.typed.get("scale")
        known = p.meta.get_value("scale") if p.meta.source("scale") != "typed in" else None
        ask = typed is not None or (wanted and stacked and not found and p.moon_tried and not self.win.work.busy("moon"))
        for w in (self.scale, self.scale_label):
            w.setVisible(ask)
        self.scale.set(typed, known)

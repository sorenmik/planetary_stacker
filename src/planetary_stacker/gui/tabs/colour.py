"""Colour: white balance, strength of the colours, black, white and brightness in between, contrast."""
from __future__ import annotations

import numpy as np

from .. import backend
from ..graphs import Histogram
from ..widgets import AutoSpin, Choice, Slider, check, note, tick
from .base import Tab


class ColourTab(Tab):
    title = "Colour"
    tab_tip = "White balance, strength of the colours, black and white, brightness and contrast."

    def build(self) -> None:
        self.balance_card = c = self.card("White balance")
        self.how = Choice((("Auto", True, "The colour that this object is known to have. For an unknown one: the brightest "
                                          "places become white."),
                           ("By hand", False, "Set red, green and blue yourself.")))
        self.how.changed.connect(self._how)
        c.add(self.how, None)
        self.factors: list[Slider] = []
        self.values = []
        for name in ("Red", "Green", "Blue"):
            s = Slider(0.3, 3.0, 1.0, f"How much {name.lower()} there is in the picture.", 0.01)
            s.setAccessibleName(name)
            s.moved.connect(lambda _x: self._balance())
            v = note("1.00", muted=False)
            v.setWordWrap(False)
            v.setFixedWidth(38)
            self.factors.append(s)
            self.values.append(v)
            c.field(name, s, v)
        self.fringes = check("Lay red and blue onto green",
                             "Low in the sky the air splits the light like a prism: one edge of the planet gets a red rim, "
                             "the other a blue one. This puts the colours back on each other.", True,
                             lambda on: self.session.change("Colour fringes", finish={"align_colours": on}))
        c.add(self.fringes)

        c = self.card("Strength of the colours")
        self.saturation = Slider(0, 2.5, 1, "Left end: grey. 1: as they were recorded.", 0.01)
        self.saturation.moved.connect(lambda x: self.session.change("Strength of the colours",
                                                                    finish={"saturation": round(x, 2)}))
        c.add(note("Grey"), self.saturation, note("Strong"), stretch=(0, 1, 0))
        self.colour_cards = (self.balance_card, c)

        c = self.card("Black and white")
        self.hist = Histogram()
        self.hist.let_go.connect(lambda b, w: self._ends(b, w))
        self.hist.moved.connect(lambda b, w: self._ends(b, w))
        c.add(self.hist)
        self.black = AutoSpin(-10, 100, "What becomes black, in percent of the camera's full scale. Auto: the sky beside the "
                                        "planet.", step=0.1, decimals=2,
                              suffix=" %")
        self.black.changed.connect(lambda v: self.session.change("Black", finish={"black": None if v is None else v / 100}))
        c.field("Black", self.black)
        self.white = AutoSpin(0.1, 400,
                              "What becomes white, in percent of the camera's full scale. Auto: a little above the brightest "
                              "place, so that nothing is burnt out.", step=0.5, decimals=2, suffix=" %")
        self.white.changed.connect(lambda v: self.session.change("White", finish={"white": None if v is None else v / 100}))
        c.field("White", self.white)
        self.gamma = AutoSpin(0.4, 5.0, "How bright the middle tones are. 1: as the camera saw it; more: the dark parts become "
                                        "brighter.", step=0.05,
                              decimals=2)
        self.gamma.changed.connect(lambda v: self.session.change("Brightness", finish={"gamma": v}))
        c.field("Middle tones", self.gamma)

        c = self.card("Contrast")
        self.local = Slider(0, 1, 0, "Lifts the difference between neighbouring places: belts, ovals, the Moon's plains.", 0.01)
        self.local.moved.connect(lambda x: self.session.change("Local contrast", finish={"local_contrast": round(x, 2)}))
        c.field("Local contrast", self.local)
        self.even = Slider(0, 1, 0, "A planet and the Sun are darker towards their edge. This evens it out, so that the edge "
                                    "shows as much as the middle.", 0.01)
        self.even.moved.connect(lambda x: self.session.change("Darker edge", finish={"even_limb": round(x, 2)}))
        self.even_label = c.field("Even the edge", self.even)

    # -- the controls --------------------------------------------------------------------
    def _how(self, auto: bool) -> None:
        self.session.change("White balance",
                            finish={"balance": None if auto else [round(float(v), 3) for v in self._balance_now()]})

    def _balance_now(self) -> list[float]:
        b = self.used.balance or self.finishing.balance
        return [float(v) for v in b] if b is not None else [1.0, 1.0, 1.0]

    def _balance(self) -> None:
        self.session.change("White balance", finish={"balance": [round(s.get(), 3) for s in self.factors]})

    def _ends(self, black: float, white: float) -> None:
        self.session.change("Black and white", finish={"black": round(black, 5), "white": round(max(white, black + 1e-4), 5)})

    # -- what is shown ----------------------------------------------------------------------
    def refresh(self) -> None:
        s, p, used = self.finishing, self.piece, self.used
        stack = p.stack if p is not None else None
        colour = stack is None or stack.colour
        for c in self.colour_cards:
            c.setVisible(colour)
        self.how.set(s.balance is None)
        now = self._balance_now()
        for w, v, x in zip(self.factors, self.values, now):
            w.set(x)
            v.setText(f"{x:.2f}")
        tick(self.fringes, s.align_colours)
        self.saturation.set(s.saturation)
        self.hist.set_image(None if stack is None else self._light(stack, now))
        black = used.black if used.black is not None else 0.0
        white = used.white if used.white is not None else 1.0
        self.hist.set_ends(black, white)
        ready = p is not None and p.picture is not None
        self.black.set(None if s.black is None else 100 * s.black, 100 * black if ready else None,
                       recipe=self.from_recipe("black"))
        self.white.set(None if s.white is None else 100 * s.white, 100 * white if ready else None,
                       recipe=self.from_recipe("white"))
        self.gamma.set(s.gamma, used.gamma if ready else None, recipe=self.from_recipe("gamma"))
        self.local.set(s.local_contrast)
        self.even.set(s.even_limb)
        for w in (self.even, self.even_label):
            w.setVisible(stack is None or stack.outline is not None)
        for w in (self.how, *self.factors, self.fringes, self.saturation, self.black, self.white, self.gamma, self.local,
                  self.even):
            w.setEnabled(p is not None)

    @staticmethod
    def _light(stack, balance: list[float]) -> np.ndarray:
        """The stack as black and white are applied to it: without the sky, in balance."""
        return backend.light_of(stack, balance)

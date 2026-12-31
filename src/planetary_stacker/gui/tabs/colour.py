"""Colour: white balance, strength of the colours, black, white and brightness in between, contrast; and what only the Sun and
only the Moon have."""
from __future__ import annotations

import math

from .. import backend
from ..graphs import Histogram
from ..moon import MoonCard
from ..widgets import AutoSpin, Choice, Slider, check, combo, note, pick, row, small, tick
from .base import Tab

USUAL = {True: "gold", False: "yellow"}  # the Sun's usual colour in H-alpha and in white light
NO_EDGE = "No edge of the Sun is in this picture, so there are no prominences and no darker edge."


class ColourTab(Tab):
    title = "Colour"
    one_by_one = True
    tab_tip = "White balance, saturation, levels, gamma and contrast."

    def build(self) -> None:
        self._build_sun()
        self.balance_card = c = self.card("White balance")
        self.how = Choice((("Auto", True, "The colour that this object is known to have. For an unknown one: its average "
                                          "becomes grey."),
                           ("By hand", False, "Set red, green and blue yourself.")))
        self.how.changed.connect(self._how)
        c.add(self.how, None)
        self.factors: list[Slider] = []
        for name in ("Red", "Green", "Blue"):
            s = Slider(0.3, 3.0, 1.0, f"How much {name.lower()} there is in the picture.", 0.01)
            s.setAccessibleName(name)
            s.moved.connect(lambda _x: self._balance())
            self.factors.append(s)
            c.field(name, row(s, s.number(), stretch=(1, 0)))
        self.fringes = check("Align red and blue to green",
                             "Low in the sky the air splits the light like a prism: one edge of the planet gets a red rim, "
                             "the other a blue one. This puts the colours of the finished stack back on each other. The Align "
                             "tab does it in every frame.", True,
                             lambda on: self.session.change("RGB alignment", finish={"align_colours": on}))
        c.add(self.fringes)
        self.smear = check("Correct dispersion within each colour",
                           "Low in the sky the air spreads every colour by itself as well, blue the most: a blur in one "
                           "direction, up and down as seen from the horizon. This takes it out as far as that can be done.",
                           True, lambda on: self.session.change("Dispersion", finish={"smear": on}))
        self.smear_note = note()
        c.add(self.smear)
        c.add(self.smear_note)

        c = self.card("Saturation")
        self.saturation = Slider(0, 2.5, 1, "Left end: grey. 1: as they were recorded. Above 1 belts and spots get stronger "
                                            "colours, and the planet's average colour stays as the white balance sets it.",
                                 0.01)
        self.saturation.moved.connect(lambda x: self.session.change("Saturation",
                                                                    finish={"saturation": round(x, 2)}))
        c.add(note("Grey"), self.saturation, note("Strong"), self.saturation.number(), stretch=(0, 1, 0, 0))
        self.strength_card = c

        c = self.card("Levels")
        self.hist = Histogram()
        self.hist.let_go.connect(lambda b, w: self._ends(b, w))
        self.hist.moved.connect(lambda b, w: self._ends(b, w))
        c.add(self.hist)
        self.black = AutoSpin(-10, 100, "What becomes black, in percent of the camera's full scale. Auto: the sky beside the "
                                        "planet, or a shadow on the Moon.", step=0.1, decimals=2,
                              suffix=" %")
        self.black.changed.connect(self._black)
        c.field("Black point", self.black)
        self.white = AutoSpin(0.1, 400,
                              "What becomes white, in percent of the camera's full scale. Auto: a little above the brightest "
                              "place, so that nothing is burnt out.", step=0.5, decimals=2, suffix=" %")
        self.white.changed.connect(lambda v: self.session.change(
            "White point", finish={"white": None if v is None else round(max(1e-4, v / 100 - self._black_now()), 5)}))
        c.field("White point", self.white)
        self.gamma = AutoSpin(0.4, 5.0, "How bright the middle tones are. 1: as the camera saw it; more: the dark parts become "
                                        "brighter.", step=0.05,
                              decimals=2)
        self.gamma.changed.connect(lambda v: self.session.change("Gamma", finish={"gamma": v}))
        c.field("Gamma", self.gamma)

        c = self.card("Contrast")
        self.local = Slider(0, 1, 0, "Lifts the difference between neighbouring places: belts, ovals, the Moon's plains.", 0.01)
        self.local.moved.connect(lambda x: self.session.change("Local contrast", finish={"local_contrast": round(x, 2)}))
        c.field("Local contrast", row(self.local, self.local.number(), stretch=(1, 0)))
        self.even = Slider(0, 1, 0, "A planet and the Sun are darker towards their edge. This evens it out, so that the edge "
                                    "shows as much as the middle.", 0.01)
        self.even.moved.connect(lambda x: self.session.change("Flatten limb", finish={"even_limb": round(x, 2)}))
        self.even_label = c.field("Flatten limb", row(self.even, self.even.number(), stretch=(1, 0)))

        self.moon_card = c = self.card("The Moon")
        self.dark = Slider(0, 1, 0, "Lifts the dark ground along the line between day and night, so that its craters show. "
                                    "Bright craters and rays stay as they are. Left end: as it was recorded.", 0.01)
        self.dark.moved.connect(lambda x: self.session.change("Terminator", finish={"terminator": round(x, 2)}))
        c.field("Terminator", row(self.dark, self.dark.number(), stretch=(1, 0)))
        self.on_moon = MoonCard(self.win)
        self.lay.addWidget(self.on_moon)

    def _build_sun(self) -> None:
        self.sun_card = c = self.card("The Sun")
        self.light = Choice((("White light", "white", "Recorded through a white-light filter: spots and granulation."),
                             ("H-alpha", "halpha", "Recorded in the red light of hydrogen: filaments, and prominences beside "
                                                   "the disk.")))
        self.light.changed.connect(self._sunlight)
        c.add(self.light, None)
        self.tint = combo((("As usual", "auto"), ("None", "none"), ("Gold", "gold"), ("Red", "red"), ("Yellow", "yellow")),
                          "The colour the Sun gets. Its light has one colour only, so this is a matter of taste. As usual: "
                          "gold in H-alpha, yellow in white light.",
                          self._tint)
        self.tint_note = small()
        c.field("Colour", self.tint, self.tint_note)
        self.prominences = Slider(0, 2, 1, "Prominences are a hundred times fainter than the disk. Left end: as faint as they "
                                           "are; further right they become brighter. The disk stays as it is.", 0.02)
        self.prominences.moved.connect(self._prominent)
        self.prominences_label = c.field("Prominences", row(self.prominences, self.prominences.number(), stretch=(1, 0)))
        self.negative = check("The disk as a negative", "Dark becomes bright and bright becomes dark on the disk, as some like "
                                                        "it for H-alpha. The prominences stay as they are.", False,
                              lambda on: self.session.change("Negative", finish={"invert": on}))
        c.add(self.negative)
        self.sun_note = note(NO_EDGE)
        c.add(self.sun_note)

    # -- the controls --------------------------------------------------------------------
    def _sunlight(self, light: str) -> None:
        self.session.change("The Sun's light", finish=self._for_light(light))

    def _for_light(self, light: str) -> dict:
        """The contrast and the darker edge go along, when they are still those of the recipe for the other light."""
        s, new = self.finishing, {"sun_light": light}
        was, now = (backend.built_in("sun-halpha" if x == "halpha" else "sun").finish for x in (self._sun_light(), light))
        return new | {k: getattr(now, k) for k in ("local_contrast", "even_limb") if getattr(s, k) == getattr(was, k)}

    def _prominent(self, x: float) -> None:
        """White light shows none: who moves this has a picture in H-alpha that no file says so of."""
        new = {"prominences": round(x, 2)}
        self.session.change("Prominences", finish=new if self._sun_light() == "halpha" else self._for_light("halpha") | new)

    def _tint(self, colour: str) -> None:
        grey = self.finishing.saturation == 0 and colour not in ("none", "auto")
        self.session.change("The Sun's colour", finish={"sun_colour": colour, **({"saturation": 1.0} if grey else {})})

    def _sun_light(self) -> str:
        p = self.piece
        if self.finishing.sun_light or p is None:
            return self.finishing.sun_light or "white"
        found = p.picture.info.get("halpha") if p.picture is not None else None
        return "halpha" if (found if found is not None else backend.recipe_key(p.object, p.meta, p.title) == "sun-halpha"
                            ) else "white"

    def _how(self, auto: bool) -> None:
        self.session.change("White balance",
                            finish={"balance": None if auto else [round(float(v), 2) for v in self._balance_now()]})

    def _balance_now(self) -> list[float]:
        b = self.used.balance or self.finishing.balance
        return [float(v) for v in b] if b is not None else [1.0, 1.0, 1.0]

    def _balance(self) -> None:
        self.session.change("White balance", finish={"balance": [round(s.get(), 2) for s in self.factors]})

    # (`white` of the settings is how far above black it lies; here both are shown as levels of the camera)
    def _ends(self, black: float, white: float) -> None:
        self.session.change("Levels", finish={"black": round(black, 5), "white": round(max(white - black, 1e-4), 5)})

    def _black_now(self) -> float:
        """What was typed, or found on the finished picture. (Typed counts first: the picture may still be on its way.)"""
        black = self.finishing.black if self.finishing.black is not None else self.used.black
        return black if black is not None else 0.0

    def _black(self, v: float | None) -> None:
        new = {"black": None if v is None else round(v / 100, 5)}
        if v is not None and self.finishing.white is not None:  # (it stays where it is)
            new["white"] = round(max(1e-4, self._black_now() + self.finishing.white - v / 100), 5)
        self.session.change("Black point", finish=new)

    # -- what is shown ----------------------------------------------------------------------
    def refresh(self) -> None:
        s, p, used = self.finishing, self.piece, self.used
        stack = p.stack if p is not None else None
        pic = p.picture if p is not None else None
        sun, moon = (p is not None and p.object == k for k in ("sun", "moon"))
        colour = stack is None or stack.colour
        self.balance_card.setVisible(colour and not sun)
        self.strength_card.setVisible(s.sun_colour != "none" if sun else colour)
        self.sun_card.setVisible(sun)
        self.moon_card.setVisible(moon)
        self.dark.set(s.terminator)
        self.on_moon.setVisible(moon)
        if moon:
            self.on_moon.refresh()
        if sun:
            self._show_sun(pic)
        self.how.set(s.balance is None)
        now = self._balance_now()
        for w, x in zip(self.factors, now):
            w.set(x)
        tick(self.fringes, s.align_colours)
        tick(self.smear, s.smear)
        self._show_smear(pic, stack)
        self.saturation.set(s.saturation)
        self.hist.set_image(None if stack is None else backend.in_balance(stack, pic, self.hist.every(stack.image.shape)))
        black = self._black_now()
        white = black + (used.white if used.white is not None else 1.0)
        self.hist.set_ends(black, white)
        ready = pic is not None
        self.black.set(None if s.black is None else 100 * s.black, 100 * black if ready else None,
                       recipe=self.from_recipe("black"))
        self.white.set(None if s.white is None else 100 * (black + s.white), 100 * white if ready else None,
                       recipe=self.from_recipe("white"))
        self.gamma.set(s.gamma, used.gamma if ready else None, recipe=self.from_recipe("gamma"))
        self.local.set(s.local_contrast)
        self.even.set(s.even_limb)
        for w in (self.even, self.even_label):
            w.setVisible(stack is None or stack.outline is not None or sun and self._edge(pic))
        for w in (self.how, *self.factors, self.fringes, self.smear, self.saturation, self.black, self.white, self.gamma,
                  self.local, self.even, self.dark):
            w.setEnabled(p is not None)

    def _show_smear(self, pic, stack) -> None:
        """How long the smear is that was found in blue."""
        long = [math.hypot(*v) for v in pic.info.get("smear_px") or ()] if pic is not None else []
        self.smear_note.setVisible(self.finishing.smear and len(long) == 3)
        if len(long) == 3:
            wide = long[2]
            self.smear_note.setText("Here it is too small to matter." if max(long) < backend.least_smear() else
                                    f"Blue is smeared over {wide * stack.scale:.1f}″ here." if stack.scale else
                                    f"Blue is smeared over {wide:.1f} px here.")

    @staticmethod
    def _edge(pic) -> bool:
        """The Sun's edge is in the picture (or nobody has looked yet)."""
        return pic is None or bool(pic.info.get("circle"))

    def _show_sun(self, pic) -> None:
        s, light = self.finishing, self._sun_light()
        self.light.set(light)
        pick(self.tint, s.sun_colour)
        self.tint_note.setText(USUAL[light == "halpha"] if s.sun_colour == "auto" else "")
        edge = self._edge(pic)
        sky = edge and (pic is None or "prominences_top" in pic.info)
        self.prominences.set(s.prominences)
        for w in (self.prominences, self.prominences_label):
            w.setVisible(sky)
        said = pic.info.get("notes", []) if pic is not None else []
        self.sun_note.setText(NO_EDGE if not edge else "\n".join(said).partition(" (command line")[0])
        self.sun_note.setVisible(not edge or bool(said))
        tick(self.negative, s.invert)

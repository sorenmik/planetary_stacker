"""Sharpen: how sharp, what is real detail, the blur, the layers; and choosing by eye among six versions."""
from __future__ import annotations

import html
from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from ...finish.moons import SWITCH
from ...model import FinishSettings
from .. import backend
from ..choose import Version
from ..graphs import KEY, KEY_SHARED, DetailGraph, fmt_detail
from ..picture import FOUND, Marks
from ..widgets import AutoSpin, Card, Choice, Slider, button, check, combo, note, pick, row, style, tick, tip
from .base import Shown, Tab

WHAT = (("Sharpness", "sharpness", "From softer to sharper than the program would do it."),
        ("Noise", "noise", "How much of the noise is taken out."),
        ("Contrast", "contrast", "How strongly light and dark places differ."),
        ("Colour", "colour", "From pale to strong colours."))
MORE = 0.55  # each "six more like it" lies so much nearer around the chosen one
LAYERS = 6


SOFTER_SHARPER = ("A little softer or sharper than the program found. The middle is what it found.\nKeys: S sharper, Shift + S "
                  "softer")
BLUR = ("How wide a star would look on this stack, at half its height. That blur is taken out. Auto: measured on the planet's "
        "edge and on the detail.")
DENOISE = "How much of the noise is taken out in all layers. The middle: as much as was measured."
# why these are off
BY_HAND = ("By hand, the layers below do the sharpening. They began with the picture that Auto made with this value. Press Auto to "
           "change it.")
LAYERS_ONLY = "With the method Layers only, the layers below do the sharpening. Choose another method to change this."
AS_STACKED = ("With Auto and the method Layers only the stack is shown as it is. Move a layer or choose another method, then this "
              "takes noise out.")
NOTHING_TO_CLEAN = ("With Auto and the method Layers only the stack is shown as it is. Move a layer or choose another method, then "
                    "this can be used.")
LIMB = "Sharpening makes a false ring where the bright planet meets the black sky. This keeps it away."
MOONS = ("A moon is hardly wider than the blur, and the planet's sharpening makes a coloured blob of it. This finishes each moon by "
         "itself: a disk of its known size with a clean edge, lit as that moon is. Its brightness and colours are measured in the "
         "stack, and its dark and bright regions are shown as far as the stack holds them. Off: the moons are sharpened like the "
         "clouds.")


ASK_AI = ("An AI looks at the stack and sets Sharpness, Blur and Denoise all here, and the Black point on the Colour tab: a darker "
          "sky takes haze away. Colours, gamma, contrast and white stay as you have them. Only a white point on Auto goes up "
          "when a sharper place would burn out. Sharpness stays too on Saturn and the Moon, and Blur on Mars, Uranus and "
          "Neptune: there the program's own values are better.\n"
          "It never touches the picture. That is made from the controls as always, so the same numbers set by hand give exactly "
          "the same picture, and you can change each of them afterwards.\nIt runs on this computer, nothing is sent anywhere.\nKey: A")


class SharpenTab(Tab):
    title = "Sharpen"
    one_by_one = True
    tab_tip = "How sharp the picture is made, and how much of what it shows is real."

    def build(self) -> None:
        self.main, self.eye = (style(QWidget(), "sharpenPage", "background: transparent;") for _ in range(2))
        for w, fill in ((self.main, self._build_main), (self.eye, self._build_eye)):
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(0)
            fill(v)
            self.lay.addWidget(w)
        self.eye.hide()
        self.choosing = False
        self._rounds: list[tuple[list[Version], int, float, FinishSettings]] = []  # for Back
        self._around: FinishSettings | None = None  # the six are made around this one ...
        self._spread = 1.0  # ... and differ so much
        self.win.choose_view.picked.connect(self._picked)
        self.win.choose_view.taken.connect(self._use)

    def _card(self, v: QVBoxLayout, title: str) -> Card:
        c = Card(title)
        v.addWidget(c)
        return c

    def _build_main(self, v: QVBoxLayout) -> None:
        c = self._card(v, "Sharpening")
        self.how = Choice((("Auto", True, "As sharp as the frames allow: what both halves of them show is real, the rest "
                                          "stays out."),
                           ("By hand", False, "Set the layers yourself.")))
        self.how.changed.connect(self._how)
        self.eye_b = button("Choose by eye…", "Six versions beside each other: click the one that looks best.",
                            self.start_choosing)
        self.ai_b = button("Ask the AI", ASK_AI, self.session.ask_ai)
        c.add(self.how, None, self.ai_b, self.eye_b)
        self.strength = Slider(-1, 1, 0, SOFTER_SHARPER, 0.02)
        self.strength.moved.connect(lambda x: self.session.change("Sharpness", finish={"strength": round(x, 2)}))
        c.add(note("Softer"), self.strength, note("Sharper"), self.strength.number(), stretch=(0, 1, 0, 0))
        self.ai_note = note("", muted=False)
        c.add(self.ai_note)
        self.about = note("", muted=False)
        c.add(self.about)

        self.detail_card = c = self._card(v, "Real detail and noise")
        self.detail = DetailGraph()
        c.add(self.detail)
        self.key = note(KEY)
        c.add(self.key)
        self.sure = check("Mark uncertain detail on the picture",
                          "Colours the picture red where the two halves of the frames do not agree on its fine detail: what "
                          "you see there may be noise. Only on the screen.", False, lambda _on: self.win.redraw())
        c.add(self.sure)

        c = self._card(v, "Deconvolution")
        self.blur = AutoSpin(0.0, 20.0, BLUR, step=0.02, decimals=2, suffix="″")
        self.blur.changed.connect(lambda x: self.session.change("Blur", finish={"psf_fwhm": x}))
        c.field("Blur", self.blur)
        # (the usual remarks are never cut off; a longer one is, with the whole text as its tooltip)
        self.blur.note.setMinimumWidth(self.fontMetrics().horizontalAdvance("measured on the detail") + 8)
        self.method = combo((("Deconvolution, then layers", "wiener"), ("Deconvolution in steps (Richardson-Lucy)",
                                                                        "richardson-lucy"),
                             ("Layers only", "none")),
                            "Deconvolution takes out the blur of telescope and air as exactly as the noise allows. The layers "
                            "then lift detail of each size. In steps: gentler at the bright edge, and slower.",
                            lambda x: self.session.change("Method", finish={"method": x}))
        self.method_label = c.field("Method", self.method)

        self.layers_card = c = self._card(v, "Layers")
        self.six = style(QWidget(), "six", "background: transparent;")
        g = QGridLayout(self.six)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(7)
        g.setColumnMinimumWidth(0, 60)
        g.setColumnStretch(1, 5)
        g.setColumnStretch(3, 3)
        for k, text in ((0, "Detail"), (1, "Amount"), (3, "Denoise")):
            head = note(text)
            head.setWordWrap(False)
            g.addWidget(head, 0, k)
        self.sizes: list[QLabel] = []
        self.amounts: list[Slider] = []
        self.quiets: list[Slider] = []
        for k in range(LAYERS):
            lab = QLabel("")
            a = Slider(0, 5, 1, "How much detail of this size is lifted. At 1 it stays as it is.", 0.01)
            d = Slider(0, 2, 0, "How much noise of this size is taken out.", 0.01)
            a.moved.connect(lambda x, k=k: self._layer(k, 0, x))
            d.moved.connect(lambda x, k=k: self._layer(k, 1, x))
            for col, w in enumerate((lab, a, a.number(40), d, d.number(40))):
                g.addWidget(w, k + 1, col, Qt.AlignmentFlag.AlignVCenter)
            self.sizes.append(lab)
            self.amounts.append(a)
            self.quiets.append(d)
        c.add(self.six)
        self.linked = check("Linked",
                            "Each layer works on what the finer layers have made already, as “linked wavelets” in other "
                            "programs: a little more fine detail then lifts the coarser detail too. Off: every layer works on "
                            "the stack itself. With Auto the picture stays the same, only the numbers of the layers "
                            "change.", False,
                            lambda on: self.session.change("Linked layers", finish={"linked": on}))
        c.add(self.linked)
        self.denoise = Slider(0, 2, 1, DENOISE, 0.05)
        self.denoise.moved.connect(lambda x: self.session.change("Noise", finish={"denoise": round(x, 2)}))
        self.denoise_label = c.field("Denoise all", row(self.denoise, self.denoise.number(), stretch=(1, 0)))

        self.trained = check("Trained noise remover",
                             "A small neural network decides how much of each layer is noise, place by place, instead of the "
                             "usual formula. It has learned from simulated planets. It can only take away, never add, and the "
                             "saved picture says that it was used. Works with Auto. It is slower: on a very large mosaic it "
                             "can take minutes.", False,
                             lambda on: self.session.change("Trained noise remover", finish={"trained_noise": on}))
        c.add(self.trained)

        self.edge_card = c = self._card(v, "Limb and moons")
        self.limb = check("Prevent ringing at the limb", LIMB, True,
                          lambda on: self.session.change("Ringing at the limb", finish={"clean_limb": on}))
        c.add(self.limb)
        self.moons = check("Clean moons beside the planet", MOONS, True,
                           lambda on: self.session.change("Clean moons", finish={"clean_moons": on}))
        c.add(self.moons)
        self.moons_note = note()  # what of them is worked out and not seen
        c.add(self.moons_note)

        c = self._card(v, "Reuse these settings")
        self.night_b = button("Apply to the whole night",
                              "Give all recordings of this object in this night the same sharpening and colours, so that they "
                              "can be compared. It is for the pictures you open and save here. The batch does not follow it: "
                              "that takes the recipe (“Save as recipe…”).", lambda: self.session.use_for_night())
        self.recipe_b = button("Save as recipe…",
                               "Save these settings as a recipe: the next recordings of this object with this telescope and "
                               "camera begin with them.", self.win.save_recipe)
        c.add(self.night_b, self.recipe_b, None)
        self.copy_b = button("Copy the settings",
                             "Copies every setting of this picture as text, by the names of the controls: to write down, or to "
                             "send to somebody. Whoever sets the same controls to the same numbers for this stack gets the "
                             "same picture.", self._copy)
        c.add(self.copy_b, None)

    def _copy(self) -> None:
        p = self.piece
        if p is not None:
            QGuiApplication.clipboard().setText(backend.settings_text(p.finish_settings, p.picture.settings if p.picture else None,
                                                                      p.stack))
            self.win.say("The settings are copied")

    def _build_eye(self, v: QVBoxLayout) -> None:
        c = self._card(v, "Choose by eye")
        c.add(note("Which one looks best to you? Click it, or press <b>1</b> to <b>6</b>. The next six are then nearer to it, "
                   "so two or three clicks are enough.", muted=False))
        self.use_b = button("Use number 1", "Take this version, and go back to the picture.\nKey: Enter, or a double-click",
                            self._use, main=True)
        self.more_b = button("Six more like it", "Six new versions around the chosen one, with smaller steps.", self._more)
        self.back_b = button("Back", "The six versions before; at the first six: back to the picture as it was.", self._back)
        c.add(self.use_b, self.more_b, self.back_b, None)
        c = self._card(v, "Compare")
        self.what = Choice(WHAT)
        self.what.changed.connect(self._other_what)
        c.add(self.what, None)
        c.add(note("Only this changes from picture to picture. The rest stays as it is.", muted=False))
        self.eye_detail_card = c = self._card(v, "Real detail and noise")
        self.eye_detail = DetailGraph()
        c.add(self.eye_detail)
        self.past = note()
        c.add(self.past)
        c = self._card(v, "Reuse these settings")
        self.eye_night = check("Apply to the whole night",
                               "The chosen version's settings are used for all recordings of this object in this night, when "
                               "you open and save them here. The batch takes the recipe instead.\n"
                               "Off: only for this picture.", False)
        self.eye_recipe = check("Save as recipe", "Save the settings as a recipe for this object, telescope and camera.", False)
        c.add(self.eye_night)
        c.add(self.eye_recipe)

    # -- the controls -------------------------------------------------------------------
    def _how(self, auto: bool) -> None:
        if auto:
            self.session.change("Auto", finish={"auto": True, "layers": None})
        else:
            self.session.change("By hand", finish={"auto": False, "layers": self._layers_now()})

    def _layers_now(self) -> list:
        """The layers as the finished picture has them: where working by hand begins. As the boxes show them, so that the
        same numbers typed in again make the same picture."""
        known = self.used.layers or self.finishing.layers
        return [[round(float(a), 2), round(float(d), 2)] for a, d in known] if known else [[1.0, 0.0]] * LAYERS

    def _layer(self, k: int, which: int, x: float) -> None:
        """One slider was moved: the other layers stay exactly as they are."""
        layers = self._layers_now()
        layers[k][which] = round(x, 2)
        self.session.change("Layers", finish={"auto": False, "layers": layers})

    def step(self, d: float) -> None:
        self.session.change("Sharpness", finish={"strength": round(min(1.0, max(-1.0, self.finishing.strength + d)), 2)})

    # -- choosing by eye ------------------------------------------------------------------
    def start_choosing(self) -> None:
        p = self.piece
        if p is None or p.stack is None:
            self.win.say("Choose by eye: stack the recording first")
            return
        self.choosing, self._rounds, self._spread, self._around = True, [], 1.0, self.finishing
        colour = p.picture.image.ndim == 3 if p.picture is not None else p.stack.colour
        self.what.button("colour").setVisible(colour)  # a grey picture has none to choose
        sharp, noise = self.what.button("sharpness"), self.what.button("noise")
        sharp.setEnabled(not self.by_layers())
        tip(sharp, WHAT[0][2] if sharp.isEnabled() else "The layers do the sharpening: By hand, or with the method Layers only, "
                                                        "there is nothing to compare here.")
        noise.setEnabled(not self._as_stacked())
        tip(noise, WHAT[1][2] if noise.isEnabled() else "With Auto and the method Layers only the stack is shown as it is: there "
                                                        "is nothing to compare here.")
        if not self.what.button(self.what.value()).isEnabled() or not colour and self.what.value() == "colour":
            self.what.set("sharpness" if sharp.isEnabled() else "noise" if noise.isEnabled() else "contrast")
        self._set_page()
        self._make_six(-1)

    def _make_six(self, chosen: int) -> None:
        p, view = self.piece, self.win.choose_view
        view.set_versions([])
        what, around, spread, look = self.what.value(), self._around, self._spread, p.look

        def run(_job):
            made = look.versions(what, around, spread)
            nearest = min(range(len(made)), key=lambda k: _far(made[k][1], around)) if made else -1
            out = []
            for k, (name, sett, pic) in enumerate(made):
                name, remark, good = _remark(name, pic, k == nearest)
                out.append(Version(name, backend._as_screen(pic.image), sett, remark, good))
            return out

        def done(versions) -> None:
            if not self.choosing or p is not self.piece:
                return
            at = min(range(len(versions)), key=lambda k: _far(versions[k].settings, around)) if versions else -1
            view.set_versions(versions, at)
            self._say_chosen()

        def failed(text: str) -> None:
            self.win.log_line("⚠ " + text)
            self.stop_choosing()

        self.win.work.preview("finish", run, done, failed, title="Making six versions")
        self._say_chosen()

    def _picked(self, _i: int) -> None:
        self._say_chosen()

    def _say_chosen(self) -> None:
        view = self.win.choose_view
        k = view.chosen
        ready = bool(view.versions) and k >= 0
        self.use_b.setText(f"Use number {k + 1}" if ready else "Use it")
        self.use_b.setEnabled(ready)
        self.more_b.setEnabled(ready)
        past = [str(i + 1) for i, v in enumerate(view.versions) if not v.good]
        many = len(past) > 1
        which = f"Numbers {', '.join(past[:-1])} and {past[-1]} go" if many else f"Number {past[0]} goes" if past else ""
        self.past.setText(f"{which} past the line: part of what {'they show' if many else 'it shows'} is noise. "
                          f"{'They' if many else 'It'} can still look good on a small picture." if past else "")
        self.past.setVisible(bool(past))

    def _more(self) -> None:
        view = self.win.choose_view
        if view.versions and view.chosen >= 0:
            self._rounds.append((view.versions, view.chosen, self._spread, self._around))
            self._around = view.versions[view.chosen].settings
            self._spread *= MORE
            self._make_six(view.chosen)

    def _back(self) -> None:
        if not self._rounds:
            self.stop_choosing()
            return
        versions, chosen, self._spread, self._around = self._rounds.pop()
        self.win.work.drop("finish")
        self.win.choose_view.set_versions(versions, chosen)
        self._say_chosen()

    def _other_what(self, _w: str) -> None:
        view = self.win.choose_view
        if view.versions and view.chosen >= 0:
            self._around = view.versions[view.chosen].settings  # (what was chosen so far stays)
        self._rounds, self._spread = [], 1.0
        self._make_six(-1)

    def _use(self, _i: int = -1) -> None:
        view = self.win.choose_view
        if not self.choosing or not view.versions or view.chosen < 0:
            return
        chosen = view.versions[view.chosen].settings
        self.stop_choosing()
        self.session.change("Choose by eye", finish=chosen.__dict__)
        if self.eye_night.isChecked():
            self.session.use_for_night(tell=False, same_step=True)
        if self.eye_recipe.isChecked():
            self.win.remember_recipe()

    def stop_choosing(self) -> None:
        if self.choosing:
            self.choosing = False
            self.win.work.drop("finish")
            self.win.choose_view.set_versions([])
            self._set_page()
            if self.piece is not None and self.piece.behind:  # (put aside for the six)
                self.session.refinish()

    def _set_page(self) -> None:
        self.stage = "choose" if self.choosing else "picture"
        self.main.setVisible(not self.choosing)
        self.eye.setVisible(self.choosing)
        self.win.redraw()
        self.refresh()

    def hidden(self) -> None:
        self.stop_choosing()

    # -- what is shown -----------------------------------------------------------------------
    @staticmethod
    def _how_sharp(finest: str, careful: bool, from_blur: bool) -> str:
        """from_blur: the halves agree on finer detail too, but that is the camera's pattern."""
        if from_blur:
            return (f"As sharp as the frames allow: the blur let nothing finer than {finest} through. What the two halves of "
                    "the frames still share there is the pattern of the camera, so it stays out."
                    if careful else
                    f"The blur let nothing finer than {finest} through: sharpened this much, part of what you see is noise and "
                    "the pattern of the camera.")
        return (f"As sharp as the frames allow: detail finer than {finest} differs between the two halves of the frames, so it "
                "is noise and stays out." if careful else
                f"Detail finer than {finest} differs between the two halves of the frames: sharpened this much, part of it is "
                "noise.")

    def refresh(self) -> None:
        s, p, used = self.finishing, self.piece, self.used
        if self.choosing and (p is None or p.stack is None):
            self.stop_choosing()
            return
        pic = p.picture if p is not None else None
        scale = p.stack.scale if p is not None and p.stack is not None else None
        if p is not None and p.stack is None and p.meta.get_value("scale"):  # (not stacked yet: as it will be)
            scale = p.meta.get_value("scale") / (p.stack_settings.enlarge or 1.0)
        unit = "″" if scale else "px"
        self.how.set(s.auto)
        self.strength.set(s.strength)
        self._by_what()
        self.eye_b.setEnabled(p is not None and p.stack is not None)
        why = backend.ai_cannot(p.stack if p is not None else None)
        self.ai_b.setEnabled(not why)
        tip(self.ai_b, ASK_AI if not why else f"{why}\n\n{ASK_AI}")
        self._show_advice(p)
        detail = pic.detail_arcsec if pic is not None else None
        if pic is None:
            self.about.setText("Stack the recording first; then every change here is shown at once." if p is not None
                               and p.stack is None else "")
        elif not pic.info.get("halves", True):
            self.about.setText("A finished stack from another program: which of its detail is real cannot be tested. How far it "
                               "is sharpened is guessed from its finest grain, so look closely.")
        elif self._as_stacked():
            self.about.setText("Not sharpened: with Auto and the method Layers only you see the stack as it is. Move a layer or "
                               "choose another method.")
        elif detail:
            self.about.setText(self._how_sharp(f"<b>{fmt_detail(detail, unit)}</b>", s.auto and s.strength <= 0.3,
                                               pic.info.get("detail_limit_from") == "blur"))
        else:
            self.about.setText("The two halves of the frames could not be compared here.")
        self.key.setText(KEY_SHARED if pic is not None and pic.curve and pic.curve.get("limit_from") == "blur" else KEY)
        for graph in (self.detail, self.eye_detail):
            graph.set_curve(pic.curve if pic is not None else None, scale, detail)
        self.blur.box.setSuffix("″" if scale or pic is None else " px")
        found = used.psf_fwhm if pic is not None else None
        if found is None and pic is not None and pic.info.get("blur_px"):  # (the Sun)
            found = pic.info["blur_px"] * (scale or 1.0)
        self.blur.set(s.psf_fwhm, found, _blur_from(pic) if s.psf_fwhm is None else "", recipe=self.from_recipe("psf_fwhm"))
        pick(self.method, s.method)
        self._show_layers(p, scale)
        tick(self.linked, s.linked)
        tick(self.trained, s.trained_noise)
        self.trained.setEnabled(s.auto and s.method != "none")
        self._only_what_works(p, pic)
        self.denoise.set(s.denoise)
        tick(self.limb, s.clean_limb)
        tick(self.moons, s.clean_moons)
        self.sure.setEnabled(pic is not None and pic.certainty is not None)
        n = len(self.session.same_object())
        self.night_b.setEnabled(p is not None and n > 1)
        self.recipe_b.setEnabled(p is not None)
        self.copy_b.setEnabled(p is not None)
        name = backend.body_name(p.object) if p is not None else ""
        self.eye_night.setVisible(n > 1)
        name = f"the {name}" if p is not None and p.object in ("sun", "moon") else name
        self.eye_recipe.setText(f"Save as recipe for {name or 'such recordings'} with this telescope and camera")

    def _show_advice(self, p) -> None:
        """What the AI has moved, as long as its settings stand: from where to where."""
        there = p is not None and p.advice is not None and p.finish_settings == p.advice.settings
        self.ai_note.setVisible(there)
        if there:
            name = backend.part("finish.numbers", "The settings").NAME
            rows = "".join(f"<tr><td>{name[k]}</td><td align='right'>&nbsp;&nbsp;{old}</td><td>&nbsp;→&nbsp;</td>"
                           f"<td align='right'><b>{new}</b></td></tr>" for k, old, new in p.advice.changed)
            self.ai_note.setText("The AI has set these controls. Black and white point are on the Colour tab. Everything else stays as "
                                 f"it was.{' ' + p.advice.note if p.advice.note else ''}<table cellspacing='0'>{rows}</table>" if rows else
                                 "The AI would leave the controls where the recipe has them."
                                 + (f" {p.advice.note}" if p.advice.note else ""))

    def by_layers(self) -> str:
        """Why Sharpness and Blur are off; empty: they are not. By hand they stay as they were for the picture that the layers
        began with."""
        s, p = self.finishing, self.piece
        if p is not None and p.object == "sun":  # (it has no layers)
            return ""
        return LAYERS_ONLY if s.method == "none" else "" if s.auto else BY_HAND

    def _as_stacked(self) -> bool:
        """Nothing is sharpened, and no noise taken out."""
        return self.finishing.auto and self.by_layers() == LAYERS_ONLY

    def _by_what(self) -> None:
        why, as_is = self.by_layers(), self._as_stacked()
        for w, text, off in ((self.strength, SOFTER_SHARPER, why), (self.blur, BLUR, why),
                             (self.denoise, DENOISE, AS_STACKED if as_is else ""),
                             (self.limb, LIMB, NOTHING_TO_CLEAN if as_is else ""),
                             (self.moons, MOONS, NOTHING_TO_CLEAN if as_is else "")):
            w.setEnabled(not off)
            tip(w, off or text)

    def _only_what_works(self, p, pic) -> None:
        """The Sun is finished in its own way: without the six layers, and without a graph."""
        sun = p is not None and p.object == "sun"
        for w in (self.how, self.method, self.method_label, self.six, self.linked, self.trained):
            w.setVisible(not sun)
        self.layers_card.setTitle("NOISE" if sun else "LAYERS")
        self.denoise_label.setText("Denoise" if sun else "Denoise all")
        graph = not sun or pic is not None and bool(pic.curve)
        self.detail_card.setVisible(graph)
        # (no edge in the picture: nothing to keep clean)
        edge = not (self.finishing.clean_limb and pic is not None and pic.info.get("clean_edges") == "none")
        moons = not self.finishing.clean_moons or pic is not None and bool(pic.info.get("moons"))
        self.limb.setVisible(edge)
        self.moons.setVisible(moons)
        said = next((n for n in (pic.info.get("notes", []) if pic is not None else []) if n.endswith(SWITCH)), "")
        self.moons_note.setText(html.escape(said.removesuffix(SWITCH).strip()))
        self.moons_note.setVisible(bool(said))
        self.edge_card.setVisible(not sun and (edge or moons))
        self.eye_detail_card.setVisible(graph)

    def _show_layers(self, p, scale: float | None) -> None:
        sizes = backend.layer_sizes(p.stack if p is not None else None)  # (the same before and after stacking)
        layers = self._layers_now()
        most = max(a for a, _d in layers)  # (what the program found can lie beyond the usual 5)
        for k in range(LAYERS):
            self.amounts[k].set_end(next((e for e in (5, 10, 20) if most <= e), most))
            there = k < len(layers) and k < len(sizes)
            for w in (self.sizes[k], self.amounts[k], self.quiets[k]):
                w.setVisible(there)
                w.setEnabled(p is not None and p.stack is not None)
            if there:
                self.sizes[k].setText(fmt_detail(sizes[k] * (scale or 1.0), "″" if scale else "px"))
                self.amounts[k].setAccessibleName(f"Amount at {self.sizes[k].text()}")
                self.quiets[k].setAccessibleName(f"Noise out at {self.sizes[k].text()}")
                self.amounts[k].set(layers[k][0])
                self.quiets[k].set(layers[k][1])

    def _certainty(self):
        if not self.sure.isChecked():
            return None
        if (one := self.one_shown()) is not None:
            return None if one.certainty is None else one.certainty.astype(np.float32)
        pic = self.piece.picture if self.piece is not None else None
        return pic.certainty if pic is not None else None

    def picture(self) -> Shown:
        s, sure = super().picture(), self._certainty()
        if sure is None or s.after is None or self.piece.after is None:
            return s
        return replace(s, after=backend.show_certainty(s.after, sure), names=("Stack", "Where it is certain"))

    def marks(self) -> Marks:
        p, one = self.piece, self.one_shown()
        o = one.outline if one is not None else p.stack.outline if p is not None and p.stack is not None else None
        legend = [("dot", FOUND, f"Limb found: {2 * o.radius:.0f} px across")] if o is not None else []
        if self._certainty() is not None:
            legend.append(("dot", QColor("#d04040"), "Red: noise, or not compared"))
        return Marks(legend=legend, **self.win.on_moon.marks())


def _remark(name: str, pic, middle: bool) -> tuple[str, str, bool]:
    """(name, what stands in the corner, whether all it shows is real) of a version. middle: the one the others are made
    around."""
    name = name.split(": past")[0]
    if pic.info.get("past_agreement"):
        return name, "noise as detail", False
    fine = f"to {pic.detail_arcsec:.2f}{'″' if pic.info.get('scale') else ' px'}" if middle and pic.detail_arcsec else ""
    return ("Auto" if name.startswith("As far as") else name), fine, True


def _far(a: FinishSettings, b: FinishSettings) -> float:
    """How different two settings are, roughly."""
    x, y = a.__dict__, b.__dict__
    out = 0.0
    for k in x:
        if isinstance(x[k], (int, float)) and isinstance(y[k], (int, float)):
            out += abs(float(x[k]) - float(y[k]))
        elif x[k] != y[k]:
            out += 0.3
    return out


def _blur_from(pic) -> str:
    where = str(pic.info.get("blur_from", "")) if pic is not None else ""
    return {"limb": "from the limb", "detail": "from the detail", "limb and detail": "from limb and detail",
            "soft limb": "from the soft limb", "telescope": "from the telescope", "assumed": "a guess"}.get(where, html.escape(where))

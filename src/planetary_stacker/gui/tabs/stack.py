"""Stack: how the frames are added up."""
from __future__ import annotations

import html

from planetary_imager.bodies.info import fmt_duration

from .. import backend
from ..widgets import Choice, button, check, combo, note, pick, tick
from .base import Tab

FINEST = 206265 * 500e-6  # / the aperture in mm: the finest period a telescope shows at 500 nm, arcsec
OVER = 1.5  # times the pixels that are needed (2 across the finest detail): from here on it is called oversampled


class StackTab(Tab):
    title = "Stack"
    frames = True
    one_by_one = True
    tab_tip = "How the frames are added up: size, colour, flats and darks."

    def build(self) -> None:
        c = self.card("Size")
        self.size = Choice(tuple((f"{v:g}×", v, "As large as the recording." if v == 1 else
                                  f"The picture becomes {v:g} times as large. This shows more only when the recording is "
                                  "undersampled: the pixels are too large for the finest detail of the telescope.")
                                 for v in (1.0, 1.5, 2.0, 3.0)))
        self.size.changed.connect(lambda v: self.session.change("Size", stack={"enlarge": v}))
        c.add(self.size, None)
        self.size_note = note()
        c.add(self.size_note)

        c = self.card("Colour")
        self.colour = combo((("Auto", "auto"), ("Bayer drizzle", "raw"), ("Debayer every frame", "debayer")),
                            "A colour camera sees only red, green or blue in each pixel: the Bayer pattern. This is how it "
                            "becomes a colour picture.\n"
                            "Auto: Bayer drizzle when there are enough frames for it, else every frame is debayered.\n"
                            "Bayer drizzle: each raw pixel is added up where it belongs, in its own colour only. Nothing is "
                            "interpolated, so it is a little sharper, but it needs 100 frames or more.\n"
                            "Debayer every frame: the two missing colours of each pixel are interpolated from its neighbours, "
                            "before stacking. The usual way, and the better one for few frames.",
                            lambda v: self.session.change("Debayering", stack={"colour": v}))
        c.field("Debayering", self.colour)
        self.colour_note = note()
        c.add(self.colour_note)

        c = self.card("Long recordings")
        self.turn = check("Split into smaller pieces for derotation",
                          "The planet rotates while it is recorded, and that smears a long recording. With this it is split "
                          "into short pieces. Each piece is stacked, and the stacks are derotated to the middle of the "
                          "recording and added up. Shorter recordings are stacked in one go, with or without this.", True,
                          lambda on: self.session.change("Long recordings", stack={"derotate": "auto" if on else "off"}))
        c.add(self.turn)
        self.turn_note = note()
        c.add(self.turn_note)

        c = self.card("Flats and darks")
        self.flat = check("Use a flat when one fits",
                          "A flat takes out the shadows of dust and dark corners. It is found by itself beside the recording, "
                          "and used only when it was made with the same part of the sensor and the same settings.",
                          True,
                          lambda on: self.session.change("Flat", stack={"use_flat": on}))
        self.dark = check("Use a dark when one fits",
                          "A dark takes out hot pixels and the sensor's glow. It is found by itself beside the recording, and "
                          "used only when exposure and gain are the same.", True,
                          lambda on: self.session.change("Dark", stack={"use_dark": on}))
        c.add(self.flat, self.dark, None)
        self.cal_note = note()
        c.add(self.cal_note)

        c = self.card("Result")
        self.result = note("", muted=False)
        c.add(self.result)
        self.notes = note()
        c.add(self.notes)
        self.go = button("▶ Stack recording", "Stack and sharpen this recording (or all that are chosen on the timeline) with "
                                              "these settings: the same as the button in the toolbar.\nKey: R", self.win.run_this,
                         main=True)
        c.add(self.go, None)

    def refresh(self) -> None:
        s, p = self.stacking, self.piece
        self.size.set(s.enlarge)
        self.size_note.setText(self._size_text())
        pick(self.colour, s.colour)
        self.colour_note.setText(self._colour_text())
        tick(self.turn, s.derotate != "off")
        tick(self.flat, s.use_flat)
        tick(self.dark, s.use_dark)
        limit = backend.rotation_limit_s(p.meta, p.object, p.time) if p is not None else None
        length = getattr(p.info, "seconds", None) if p is not None else None
        if limit and length:
            count = backend.pieces_of(p.meta, p.object, length, p.time)
            self.turn_note.setText(f"This recording lasts {fmt_duration(length)}. The rotation smears its finest detail after "
                                   f"{fmt_duration(limit)}, so "
                                   + ("it is stacked in one go." if count < 2 else "it will be smeared." if s.derotate == "off"
                                      else f"it is split into about {count} pieces."))
        else:
            self.turn_note.setText("It is used when a recording lasts more than twice as long as the rotation allows (Quality "
                                   "tab).")
        st = p.stack if p is not None else None
        info = st.info if st is not None else {}
        self.cal_note.setText(html.escape(self._calibration_text(st)))
        if st is None:
            self.result.setText("This recording is not stacked yet." if p is not None else "Choose a recording first.")
        else:
            h, w = st.image.shape[:2]
            text = backend.frames_text(st, p.made_with, p.measured, bold=True)
            parts = [f"Stacked from {text}" if st.frames_total else text.capitalize(), f"{w} × {h} px"]
            if p.look is not None and p.look.clean:
                parts.append(f"S/N {p.look.clean:.0f}")
            old = "<br><span style='color:#5fa8cc'>The settings have changed since. Stack it again to use them.</span>"
            self.result.setText(" · ".join(parts) + (old if p.old() else ""))
        self.notes.setText("<br>".join(html.escape(n) for n in (p.notes if p is not None else [])))
        self.notes.setVisible(bool(self.notes.text()))
        self.go.setEnabled(self.win.this_b.isEnabled())
        self.go.setText(self.win.this_b.text())  # (one thing, one name: "▶ Stack 3 recordings")

    def _calibration_text(self, st) -> str:
        """Which flat and dark are in this stack, or why there are none."""
        if st is None:
            return "They are looked for when the recording is stacked."
        used = st.info.get("calibration")
        if used is None:  # (made from others, or by an earlier version)
            return ""
        if used:
            text = "Used: " + ", ".join(f"the {kind} {name}" for kind, name in used.items()) + "."
        elif st.settings is not None and not (st.settings.use_flat or st.settings.use_dark):
            text = "None used: both are switched off."
        else:
            text = "None used: there is none beside the recording that fits."
        return " ".join([text, *(n for n in self.piece.notes if n.startswith(("The flat ", "The dark ")))])

    def _size_text(self) -> str:
        p = self.piece
        scale, d = (p.meta.get_value(k) for k in ("scale", "aperture_mm")) if p is not None else (None, None)
        if not scale or not d:
            which = (f"At {scale:.3g}″ per pixel, that takes a telescope of more than {FINEST / (2 * scale):.0f} mm." if scale else
                     "The program can tell which it is when it knows the scale and the telescope.")
            return ("Larger than 1× helps only when the recording is <b>undersampled</b>: fewer than 2 pixels across the finest "
                    f"detail that the telescope can show. {which} When it is <b>oversampled</b>, 1× shows everything.")
        finest = FINEST / d
        k = finest / (2 * scale)
        wide = f"the finest detail of the telescope, {finest:.2f}″, is"
        if k >= 1:
            return (f"<b>{'Oversampled' if k >= OVER else 'Well sampled'}</b>: {wide} {2 * k:.1f} pixels wide, and 2 are enough. "
                    "1× shows everything.")
        return (f"<b>Undersampled</b>: {wide} only {2 * k:.1f} pixels wide, and 2 are needed. {'1.5×' if k > 0.67 else '2×'} can "
                "show more, with many frames.")

    def _colour_text(self) -> str:
        """What was done with the colours of this stack, or what the choice means."""
        p, how = self.piece, self.stacking.colour
        done = p.stack.info.get("colour") if p is not None and p.stack is not None and not p.old() else None
        why = " Auto chose this" + (": there are enough frames." if done == "raw" else ": there are too few frames for Bayer "
                                    "drizzle, or the picture moved too little between them.") if how == "auto" else ""
        return {"raw": "This stack is made with Bayer drizzle: nothing is interpolated between the pixels." + why,
                "debayer": "Every frame of this stack was debayered first." + why,
                "as recorded": "The frames are mono, or have full colour already: there is nothing to debayer."}.get(done) or {
            "raw": "Each raw pixel is added up in its own colour only. It needs 100 frames or more.",
            "debayer": "The two missing colours of each pixel are interpolated from its neighbours."}.get(
            how, "Bayer drizzle when there are enough frames, else every frame is debayered. Mono recordings need neither.")

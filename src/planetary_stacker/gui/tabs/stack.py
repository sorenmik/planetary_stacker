"""Stack: how the frames are added up."""
from __future__ import annotations

import html

from planetary_imager.bodies.info import fmt_duration

from .. import backend
from ..widgets import Choice, button, check, combo, note, pick, tick
from .base import Tab


class StackTab(Tab):
    title = "Stack"
    frames = True
    one_by_one = True
    tab_tip = "How the frames are added up: size, colour, flats and darks."

    def build(self) -> None:
        c = self.card("Size")
        self.size = Choice(tuple((f"{v:g}×", v, "As large as the recording." if v == 1 else
                                  f"The picture becomes {v:g} times as large. This shows more only when the camera's pixels "
                                  "were too large for the telescope.")
                                 for v in (1.0, 1.5, 2.0, 3.0)))
        self.size.changed.connect(lambda v: self.session.change("Size", stack={"enlarge": v}))
        c.add(self.size, None)
        self.size_note = note()
        c.add(self.size_note)

        c = self.card("Colour")
        self.colour = combo((("Find out by itself", "auto"), ("From full colour frames", "debayer"),
                             ("From the raw pixels", "raw")),
                            "A colour camera sees one colour in each pixel. From full colour frames: the other two are "
                            "guessed in every frame first. From the raw pixels: every pixel is put where it belongs, and "
                            "nothing is guessed; it needs many frames.",
                            lambda v: self.session.change("Colour", stack={"colour": v}))
        c.field("Made", self.colour)

        c = self.card("Long recordings")
        self.turn = check("Turn the planet back in long recordings",
                          "The planet rotates while it is recorded. A recording that lasts too long for that is stacked in "
                          "several short pieces, which are turned to its middle and added up. Shorter recordings are stacked "
                          "in one go, with or without this.", True,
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

        c = self.card("This stack")
        self.result = note("", muted=False)
        c.add(self.result)
        self.notes = note()
        c.add(self.notes)
        self.go = button("▶ This one", "Stack and sharpen this recording (or all that are chosen on the timeline) with these "
                                       "settings: the same as the button in the toolbar.\nKey: R", self.win.run_this,
                         main=True)
        c.add(self.go, None)

    def refresh(self) -> None:
        s, p = self.stacking, self.piece
        self.size.set(s.enlarge)
        self.size_note.setText(self._size_text())
        pick(self.colour, s.colour)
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
                                      else f"it is stacked in about {count} pieces."))
        else:
            self.turn_note.setText("It is used when a recording lasts more than twice as long as the rotation allows (Quality "
                                   "tab).")
        st = p.stack if p is not None else None
        info = st.info if st is not None else {}
        cal = info.get("calibration") or info.get("flat") or ""
        self.cal_note.setText(html.escape(str(cal)) if cal else "They are looked for when the recording is stacked.")
        if st is None:
            self.result.setText("Not stacked yet.")
        else:
            h, w = st.image.shape[:2]
            parts = [backend.frames_text(st, p.made_with, p.measured, bold=True), f"{w} × {h} px"]
            if p.look is not None and p.look.clean:
                parts.append(f"S/N {p.look.clean:.0f}")
            old = "<br><span style='color:#5fa8cc'>The settings have changed since. Stack it again to use them.</span>"
            self.result.setText(" · ".join(parts) + (old if p.old() else ""))
        self.notes.setText("<br>".join(html.escape(n) for n in (p.notes if p is not None else [])))
        self.notes.setVisible(bool(self.notes.text()))
        self.go.setEnabled(self.win.this_b.isEnabled())
        self.go.setText(self.win.this_b.text())  # (one thing, one name: "▶ This one", "▶ These 3")

    def _size_text(self) -> str:
        p = self.piece
        scale, d = (p.meta.get_value(k) for k in ("scale", "aperture_mm")) if p is not None else (None, None)
        if not scale or not d:
            return "Larger than 1× helps only when the camera's pixels were too large for the telescope."
        finest = 206265 * 500e-6 / d  # the finest period the telescope shows at 500 nm, arcsec
        k = finest / (2 * scale)
        if k >= 1:
            return (f"The telescope's finest detail is {finest:.2f}″, {finest / scale:.1f} pixels wide: the pixels are small "
                    "enough, 1× shows everything.")
        return (f"The telescope could show {finest:.2f}″, but a pixel is {scale:.2f}″ wide. {'1.5×' if k > 0.67 else '2×'} "
                "can show more, with many frames.")

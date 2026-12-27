"""Align: what holds the frames in place, and the patches that follow the turbulence."""
from __future__ import annotations

from ..picture import Marks
from ..widgets import AutoSpin, check, combo, note, pick, tick
from .base import Shown, Tab


class AlignTab(Tab):
    title = "Align"
    tab_tip = "How the frames are laid on each other: the whole planet first, then patch by patch."

    def build(self) -> None:
        c = self.card("What to hold on to")
        self.mode = combo((("Find out by itself", None), ("A planet: its disk", False),
                           ("A surface: the Moon or the Sun close up", True)),
                          "What the frames are aligned on first. A planet: the middle of its disk. A surface: a place with "
                          "much detail that is found again in every frame.", lambda v: self.session.change("What to align on",
                                                                                       stack={"surface": v}))
        c.field("Object", self.mode)
        self.rounds = AutoSpin(0, 6,
                               "The frames are compared with a reference picture. It is made from the best frames, and then "
                               "again from the stack, so many times. Two are nearly always enough.", width=60)
        self.rounds.badge.hide()
        self.rounds.changed.connect(lambda v: self.session.change("Rounds", stack={"rounds": int(v)}))
        c.field("Reference", self.rounds)

        c = self.card("Alignment patches")
        self.count = note("", muted=False)
        c.field("Patches", self.count)
        self.size = AutoSpin(8, 400,
                             "How wide a patch is. Small ones follow the turbulence better, large ones are surer. Auto: from "
                             "the seeing and from how much detail there is.", step=4, suffix=" px")
        self.size.changed.connect(lambda v: self.session.change("Size of the patches",
                                                                stack={"patch": None if v is None else int(v)}))
        c.field("Size", self.size)
        self.own = check("Each patch picks its own best frames",
                         "The air is steady here and wild there at the same moment. So every place of the planet is made from "
                         "the frames that were sharp there. Off: the same frames for the whole picture, which is better when "
                         "clouds passed.", True, lambda on: self.session.change("Best frames of each patch",
                                                                                stack={"same_frames": not on}))
        c.add(self.own)
        self.show_them = check("Show the patches on the picture",
                               "Green: many sharp frames there. Red: few. Click a patch to see how good it "
                               "is.\nKey: O", True, self.win.bar.set_marks)
        c.add(self.show_them)
        self.about = note("Between the patches the picture bends smoothly, so there are no seams.")
        c.add(self.about)

        c = self.card("How")
        self.method = combo((("Patches", "patches"), ("Flowing (experiment)", "flow"), ("Every sharp piece (experiment)",
                                                                                        "maximum")),
                            "Patches: the proven way. Flowing: every place moves on its own. Every sharp piece: from each "
                            "frame only the detail that was sharp in it. The experiments are slower, and not always better.",
                            lambda v: self.session.change("Method", stack={"method": v}))
        c.field("Method", self.method)
        self.colours = check("Lay red and blue onto green",
                             "Low in the sky the air splits the light like a prism: red and blue are shifted. This puts them "
                             "back.", True, lambda on: self.session.change("Colour fringes", stack={"align_colours": on}))
        c.add(self.colours)

    def refresh(self) -> None:
        s, p = self.stacking, self.piece
        pick(self.mode, s.surface)
        self.rounds.set(s.rounds, remark="rounds")
        m = p.measured if p is not None else None
        rows = m.patches if m is not None else None
        scale = p.meta.get_value("scale") if p is not None else None

        def wide(px: float) -> str:
            return f"{px * scale:.1f}″" if scale else f"{px:.0f} px"

        if rows is None:
            self.count.setText("not placed yet")
            self.size.set(s.patch, remark="from the seeing and the detail")
        else:
            lo, hi = rows[:, 2].min(), rows[:, 2].max()
            self.count.setText(f"<b>{len(rows)}</b>, {wide(lo)}" + (f" to {wide(hi)}" if hi > lo * 1.02 else "") + " wide")
            self.size.set(s.patch, lo, remark=f"{lo * scale:.1f}″ on the sky" if scale else "")
        tick(self.own, not s.same_frames)
        tick(self.show_them, self.win.view.show_marks)
        tick(self.colours, s.align_colours)
        pick(self.method, s.method)
        for w in (self.mode, self.rounds, self.size, self.own, self.method, self.colours):
            w.setEnabled(p is not None and p.kind == "recording")

    def picture(self) -> Shown:
        return self.reference()

    def marks(self) -> Marks:
        return self.patches()

    def progress(self) -> tuple[str, str] | None:
        return self.frames_measured()

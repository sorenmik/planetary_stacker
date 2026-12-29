"""Derotate: several recordings of a planet derotated to one moment and stacked."""
from __future__ import annotations

import html
import re

from planetary_imager.bodies.info import fmt_duration
from PySide6.QtWidgets import QLineEdit, QPushButton

from .. import backend
from ..backend import hms
from ..picture import AXIS, FOUND, LINES, Marks
from ..widgets import AutoSpin, badge, button, check, combo, note, pick, row, small, tip
from .base import Shown, Tab


def time_near(text: str, near: float) -> float | None:
    """ "22:15" or "22:15:30" as a moment of this night: the one nearest to `near`. None: it is no time."""
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{2})(?:[:.](\d{2}))?\s*", text)
    if not m or int(m[1]) > 23 or int(m[2]) > 59 or int(m[3] or 0) > 59:
        return None
    s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3] or 0)
    day = near - near % 86400
    return min((day + d * 86400 + s for d in (-1, 0, 1)), key=lambda t: abs(t - near))


MIDDLE = "The middle of the recordings. Type a time to choose it yourself."
FAR_APART_S = 12 * 3600.0  # (geometry.derotate refuses stacks further apart: they are of different nights)


class DerotateTab(Tab):
    title = "Derotate"
    one_by_one = True
    tab_tip = "Derotate several recordings of a planet to one moment and stack them: less noise, and nothing smeared."

    def build(self) -> None:
        self.time: float | None = None  # None: the middle
        self._typed_for: tuple = ()  # the night and the object that it was typed for
        c = self.card("Recordings")
        self.what = note("", muted=False)
        c.add(self.what)
        self.weigh = check("Weight by sharpness and noise",
                           "Each recording counts as much as its sharpness and its noise deserve.", True)
        self.leave = check("Leave out clouds and very poor seeing",
                           "Recordings with clouds or another problem, and those with much worse seeing than the others, are "
                           "not used.", True, lambda _on: self.refresh())
        c.add(self.weigh)
        c.add(self.leave)
        self.limit = note()
        c.add(self.limit)

        self.single_card = c = self.card("Single stacks")
        self.singles = note("", muted=False)
        c.add(self.singles)
        self.single = note()
        c.add(self.single)

        c = self.card("Derotate to")
        self.when = tip(QLineEdit(), "The moment the picture shall show (Universal Time), as 22:15 or 22:15:30. Auto: the "
                                     "middle of the recordings.")
        self.when.setFixedWidth(88)
        self.when.editingFinished.connect(self._typed)
        self.when_auto = QPushButton()
        badge(self.when_auto, True, MIDDLE)
        self.when_auto.setAutoDefault(False)
        self.when_auto.clicked.connect(self._time_auto)
        self.when_note = small("the middle")
        c.field("Time (UTC)", row(self.when, self.when_auto, self.when_note, stretch=(0, 0, 1)))
        self.facing = note("", muted=False)
        self.facing.setToolTip("The longitude in the middle of the disk at that moment, in the planet's systems.")
        c.field("Central meridian", self.facing)

        c = self.card("Disk and orientation")
        self.found = note("", muted=False)
        c.field("Outline", self.found)
        self.north = AutoSpin(-360, 360,
                              "Where the sky's north is on the picture, in degrees clockwise from up. Auto: from the imager, "
                              "else from the belts and from the way the planet turns.", step=0.5, decimals=1, suffix="°")
        self.north.changed.connect(self._north)
        c.field("North", self.north)
        self.mirror = combo((("Auto", None), ("No", False), ("Yes", True)),
                            "Whether the picture is mirrored, as with a star diagonal. Auto: from the way the "
                            "planet turns.", self._mirrored)
        c.field("Mirrored", self.mirror)
        self.lines = check("Latitude, longitude and axis on the picture",
                           "Draws the lines of latitude and longitude, every 20°, and the axis of rotation over the planet. Only "
                           "on the screen, never in what is saved. The program remembers it. ▦ on the picture (key O) hides the "
                           "outline too.", self.win.settings.planet_lines, self._lines)
        c.add(self.lines)

        c = self.card("Rotation")
        self.systems = check("Use System I and II for Jupiter",
                             "System I near the equator, System II everywhere else: the two speeds that visual observers "
                             "use. Off: every latitude turns at its own measured speed, which is more exact.", False)
        c.add(self.systems)
        self.moons = check("Derotate moons and their shadows separately",
                           "Jupiter's moons and their shadows are put where they were at that moment. Off: they become a "
                           "short trail.", True)
        c.add(self.moons)
        self.helps = check("Keep the best single stack when it is better",
                           "The derotated stack is compared with the best single one. When derotation did not make it "
                           "better, the single one is kept.", True)
        c.add(self.helps)

        c = self.card("Result")
        self.go = button("⟳ Derotate and stack", "Derotate the chosen recordings to this moment and stack them. Those that are "
                                                 "not stacked yet are stacked first.",
                         self.run, main=True)
        self.go_note = small()
        self.back = button("Show derotated picture", "Go back to the derotated picture made last, after you looked at a single "
                                                     "recording.",
                           lambda: self.session.show(self._made()) if self._made() else None)
        c.add(self.go, self.back, self.go_note, stretch=(0, 0, 1))
        self.result = note()
        c.add(self.result)

    # -- the controls ------------------------------------------------------------------------
    def _typed(self) -> None:
        span = self._span()
        if span is None or not self.when.isModified():
            return
        self.when.setModified(False)
        t = time_near(self.when.text(), sum(span) / 2)
        if t is None:
            self.win.say("A time is written as 22:15 or 22:15:30")
        else:
            self.time = t
        self.refresh()

    def _time_auto(self) -> None:
        span = self._span()
        if self.time is None and span is not None:
            self.time = float(round(sum(span) / 2))
        else:
            self.time = None
        self.refresh()

    def _north(self, v: float | None) -> None:
        self.session.set_known(self._pieces(), "north_deg", v)
        self.refresh()

    def _mirrored(self, v: bool | None) -> None:
        self.session.set_known(self._pieces(), "mirrored", v)
        self.refresh()

    def _pieces(self) -> list:
        p = self.piece
        if p is not None and p.kind == "derotated" and not self.session.chosen:
            return [self.session.pieces[str(s)] for s in p.sources if str(s) in self.session.pieces]
        return [q for q in self.session.chosen_pieces() if q.kind == "recording"]

    def _used(self) -> tuple[list, list]:
        """(those that are added up, those that are left out)"""
        some = [p for p in self._pieces() if p.time is not None]
        if not self.leave.isChecked() or len(some) < 2:
            return some, []
        bad = {p.key for p in some if backend.serious(p.info) or p.error}
        seeing = sorted(p.info.seeing for p in some if p.info is not None and p.info.seeing and p.key not in bad)
        if len(seeing) > 2:
            most = 1.6 * seeing[len(seeing) // 2]
            bad |= {p.key for p in some if p.info is not None and (p.info.seeing or 0) > most}
        return [p for p in some if p.key not in bad], [p for p in some if p.key in bad]

    def _span(self) -> tuple[float, float] | None:
        times = [p.time for p in self._used()[0]]
        return (min(times), max(times)) if times else None

    def _made(self) -> str | None:
        """The derotated picture made last, when something else is in the picture."""
        s = self.session
        return next((k for k in reversed(s.extras) if k in s.pieces and s.pieces[k].kind == "derotated"
                     and k != s.current_key), None)

    def run(self) -> None:
        some, _ = self._used()
        self.session.derotate(some, self.time, moons=self.moons.isChecked(), systems=self.systems.isChecked(),
                              weigh=self.weigh.isChecked(),
                              only_if_better=self.helps.isChecked())

    # -- what is shown --------------------------------------------------------------------------
    def refresh(self) -> None:
        some, left = self._used()
        span, p = self._span(), self.piece
        n = len(some)
        if span is None:
            self.what.setText("Choose recordings: drag over the timeline, or Ctrl + click single ones.")
        elif n == 1:
            self.what.setText(f"<b>1 recording, {hms(span[0])[:5]}</b>. Drag over the timeline to choose more of them.")
        else:
            text = f"<b>{n} recordings, {hms(span[0])[:5]} – {hms(span[1])[:5]}</b> (drag over the timeline to choose)"
            if left:
                text += f"<br>Left out: {', '.join(hms(q.time)[:5] for q in left)}"
            self.what.setText(text)
        obj = some[0].object if some else p.object if p is not None else None
        self.limit.setText(self._limit_text(some, span, obj))
        self.limit.setVisible(bool(self.limit.text()))
        self._refresh_singles(p)

        if (now := (self.session.opened, self.session.span, obj)) != self._typed_for:  # (a time is of one night)
            self.time, self._typed_for = None, now
        when = self.time if self.time is not None else sum(span) / 2 if span is not None else None
        if not self.when.hasFocus():
            self.when.setText(hms(when) if when is not None else "")
            self.when.setModified(False)
        badge(self.when_auto, self.time is None, MIDDLE if self.time is None else
              "Typed by you. Press for the middle of the recordings.")
        self.when_note.setText("the middle" if self.time is None else "")
        self.facing.setText(backend.facing(obj, when) or "not known")

        o = p.stack.outline if p is not None and p.stack is not None else None
        if o is not None:
            self.found.setText(f'<span style="color:#7ccf80">✓</span> {2 * o.radius:.1f} '
                               'px across' + (f", {o.ratio * 2 * o.radius:.1f} px high"
                                                                                                      if o.ratio < 0.985
                                            else ""))
        elif p is not None and p.stack is not None:
            self.found.setText('<span style="color:#ff9d9d">Not found on this picture</span>')
        else:
            self.found.setText("Found when the recordings are stacked")
        meta = p.meta if p is not None else None
        of = next(iter(self._pieces()), p)  # (typed for these: a derotated picture's own recordings)
        typed = of.typed if of is not None else {}
        north = typed.get("north_deg")
        self.north.set(north, meta.known("north_deg") if meta is not None else None,
                       "" if north is not None else self._north_from(meta))
        pick(self.mirror, typed.get("mirrored"))
        self.systems.setVisible(obj == "jupiter")
        self.moons.setVisible(obj == "jupiter")

        self.back.setVisible(self._made() is not None)
        turns = backend.turns(obj)
        self.go.setEnabled(n > 1 and turns and not self.session.work.busy("derotate"))
        todo = n - sum(q.stack is not None or bool(q.finished_files) for q in some)
        self.go_note.setText("" if n < 2 else f"{todo} of {n} recordings must be stacked first" if todo else
                             f"all {n} recordings are stacked" if turns else "")
        if n > 1 and not turns:
            self.go_note.setText("only for planets with detail that turns" if obj else
                                 "first say which planet it is (⚙ in the toolbar, “This is …”)")
        objects = sorted({backend.body_name(q.object) or q.object for q in some if q.object})
        if n > 1 and len(objects) > 1:  # (geometry.derotate would refuse them, after stacking them all)
            self.go.setEnabled(False)
            self.go_note.setText(f"these are different objects ({', '.join(objects)}): choose recordings of one planet")
        elif n > 1 and turns and span[1] - span[0] > FAR_APART_S:
            self.go.setEnabled(False)
            self.go_note.setText("these are more than 12 hours apart: choose recordings of one night")
        r = p.stack.info.get("derotation") if p is not None and p.stack is not None else None
        self.result.setText(self._result_text(r, p))
        self.result.setVisible(bool(self.result.text()))

    def _lines(self, on: bool) -> None:
        self.win.settings.planet_lines = on
        self.win.redraw()

    def _refresh_singles(self, p) -> None:
        """The pieces of a long recording, or the recordings: how many, how to look at them, and what the shown one is like."""
        stack, view = p.stack if p is not None else None, self.win.singles
        cut = stack.info.get("pieces") if stack is not None and p.kind != "derotated" else None
        some = view.of()
        self.single_card.setVisible(some is not None or bool(cut))
        if some is not None:
            what = f"{len(some)} {some.what}s"
            if cut and cut > len(some):
                what += f" ({cut - len(some)} more could not be used)"
            self.singles.setText(f"<b>{what}</b>, derotated to {hms(stack.time)} and stacked. The slider at the bottom of the "
                                 f"picture shows them one by one (keys F and Shift + F).")
        elif cut:
            self.singles.setText(f"<b>{cut} pieces</b>, derotated to {hms(stack.time)} and stacked. They were not kept in this "
                                 f"file, which is an older one. Stack the recording again to look at them.")
        one = view.shown if some is not None else None
        self.single.setText(self._about_single(one, some.what) if one is not None else "")
        self.single.setVisible(one is not None)

    @staticmethod
    def _about_single(one, what: str) -> str:
        words = [f"{one.frames_used:,} of {one.frames_total:,} frames" if one.frames_total else "",
                 f"S/N {one.clean:.0f}" if one.clean else "",
                 f"detail to {one.detail}" if one.detail else "" if one.sharp else "being sharpened …",
                 f"{100 * one.share:.0f} % of the sum" if one.share is not None else ""]
        name = f", {html.escape(one.name)}" if one.name else ""
        return f"<b>{what.capitalize()} {one.number + 1}</b>, {hms(one.time)}{name}: " + " · ".join(w for w in words if w)

    def _limit_text(self, some: list, span, obj: str | None) -> str:
        if not some or span is None:
            return ""
        limit = backend.rotation_limit_s(some[0].meta, obj, some[0].time)
        if not limit:
            return ""
        text = f"One recording may last {fmt_duration(limit)} before the rotation smears detail."
        if len(some) > 1:
            text += (f" These {len(some)} are {fmt_duration(span[1] - span[0])}: with derotation the detail stays, and there "
                     f"is up to {len(some) ** 0.5:.1f}× less noise.")
        return text

    @staticmethod
    def _north_from(meta) -> str:
        if meta is None or meta.known("north_deg") is None:
            return "from its turning"
        if meta.source("north_deg") == "typed in":  # (when it was stacked: the picture was opened from its file)
            return "typed in"
        how = meta.get_value("north_from")
        return {"plate solve": "from the stars", "calibration": "from the imager",
                "by hand": "set in the imager"}.get(how, "from the imager")

    @staticmethod
    def _result_text(r: dict | None, p) -> str:
        if not r:
            return ""
        text = [html.escape((r.get("helped") or {}).get("sentence", ""))]
        text += [html.escape(n) for n in p.notes]
        return "<br>".join(t for t in dict.fromkeys(text) if t)

    def picture(self) -> Shown:
        p, s = self.piece, super().picture()
        if self.one_shown() is None and p is not None and p.kind == "derotated" and p.time is not None:
            s.title = f"Derotated to {hms(p.time)} UTC · {backend.meridians(p.object, p.time)}".rstrip(" ·")
        s.before = None  # (the lines are what matters here)
        return s

    def marks(self) -> Marks:
        p, one = self.piece, self.win.singles.shown
        o, time = (one.outline, one.time) if one is not None else (None, None) if p is None or p.stack is None else (
            p.stack.outline, p.time)
        if o is None:
            return Marks()
        lines, east = backend.lines_on(o, p.object, time) if self.win.settings.planet_lines else ([], None)
        found = p.stack.info.get("outline") or {}
        sure = bool(found.get("north_known", True)) and bool(found.get("mirrored_known", True))
        legend = [("ring", FOUND, "The planet's outline")]
        if lines:
            legend += [("ring", LINES, "Latitude and longitude, every 20°"),
                       ("dash", AXIS, "Axis of rotation" if sure else "Axis of rotation. N?: north may be the other end")]
        return Marks(outline=o, lines=lines, axis=bool(lines), north="N" if sure else "N?", east=east if sure else None,
                     legend=legend)


"""Quality: which frames are used."""
from __future__ import annotations

import html

import numpy as np
from planetary_imager.bodies.info import fmt_duration
from planetary_imager.gui import theme
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QGridLayout, QLabel

from .. import backend
from ..graphs import KEY_EARLY, KEY_USED, SortedGraph, TimeGraph
from ..picture import Marks
from ..widgets import Choice, button, note, small, tip
from .base import Shown, Tab

HOW = "how-it-works.md#how-auto-chooses-the-number-of-frames"
FRAMES, PLAY = "Show the frames", "Play the animation"  # of a possible impact
HIGHEST = 300  # px, of a graph: they share the room that the window has, up to this
AUTO_TIP = ("More frames take away noise, but they are less sharp, so they add blur.\n"
            "1. Every frame is measured: how much fine detail does it show? From that comes a first guess.\n"
            "2. Several stacks are made in one go, from about a quarter of the guess up to twice as many frames.\n"
            "3. Each stack is made in two halves. What both show is detail, what differs is noise. Detail that is weaker than "
            "in the sharpest stack was lost to blur.\n"
            "4. The stack with the least noise and blur together is kept.")


def shares(some: list[float]) -> str:
    """ "4, 8 and 11 %" """
    words = [f"{x:.0f}" for x in some]
    return (f"{', '.join(words[:-1])} and {words[-1]}" if len(words) > 1 else words[0]) + " %"


SOURCES = {"imager": "Planetary Imager wrote it down.", "measured": "Measured on the picture.", "typed in": "You typed it in.",
           "capture program": "The capture program wrote it down.", "file": "From the file itself.",
           "assumed": "Nobody told: assumed."}


class QualityTab(Tab):
    title = "Quality"
    frames = True
    one_by_one = True
    tab_tip = "Which frames of the recording are used: only the sharp ones."

    def build(self) -> None:
        c = self.card("Frame selection")
        self.how = Choice((("Auto", "auto", "The program finds out how many frames give the best picture."),
                           ("By hand", "hand", "Choose how many of the frames are used.")))
        self.how.changed.connect(self._how)
        from ..widgets import AutoSpin

        self.use = AutoSpin(1, 100, "How many of the frames are stacked, the sharpest first.\nKeys: P more, Shift + P fewer",
                            suffix=" %", width=76)
        self.use.badge.hide()
        self.use.note.hide()
        self.use.changed.connect(lambda v: self._percent(v))
        lab = QLabel("Use")
        lab.setBuddy(self.use)
        c.add(self.how, None, lab, self.use)
        self.why = tip(note("", muted=False), AUTO_TIP)
        self.why.linkActivated.connect(lambda _: self.win.show_help(HOW))
        c.add(self.why)
        self.sorted = SortedGraph()
        self.sorted.moved.connect(self._drag)
        self.sorted.let_go.connect(self._percent)
        c.add(self.sorted)
        self.key = note(KEY_USED)
        c.add(self.key)
        self.through = TimeGraph()
        self.through.picked.connect(self.win.show_frame)
        c.add(self.through)
        self.measure_b = button("Measure frames",
                                "Look at every frame: how sharp it is, and where the planet is in it. This is done by itself "
                                "before stacking.", lambda: self.session.measure())
        c.add(self.measure_b, None)
        keys = ("The slider at the bottom of the picture goes on from there.\nKeys: F next, Shift + F the one before, Esc back to "
                "the picture")
        self.order = Choice((("In time", "time", f"Show single frames, one after the other as they were recorded. {keys}"),
                             ("Sharpest first", "sharp", "Show single frames, from the sharpest to the worst. Those that are left "
                                                         f"out come last. {keys}")))
        self.order.changed.connect(self.win.look_through)
        c.field("Look through", self.order)

        self.known = self.card("Recording details")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.grid, self.names = grid, {}  # (only what is known has a place in it)
        self.facts: dict[str, QLabel] = {}
        for k, (key, name) in enumerate((("seeing", "Seeing"), ("exposure", "Exposure"), ("rotation", "Rotation"),
                                         ("lost", "Lost"),
                                         ("scale", "Scale"), ("camera", "Camera"), ("north", "North"),
                                         ("telescope", "Telescope"))):
            head = self.names[key] = note(name)
            head.setWordWrap(False)
            grid.addWidget(head, k // 2, 2 * (k % 2))
            v = self.facts[key] = small()
            v.setStyleSheet("")
            v.setAccessibleName(name)
            grid.addWidget(v, k // 2, 2 * (k % 2) + 1)
        self.known.add(grid)
        self.unknown = tip(note(), "The recording's files do not say it. Planetary Imager writes all of it beside its recordings.")
        self.known.add(self.unknown)
        self.crossed = tip(note(), "A place that is suddenly brighter or darker than in the frames before and after. Whatever flew "
                                   "through a frame shows like this, but a jump of the air at the planet's edge can do it too.\n"
                                   "The frames are shown with a mark around the place. ▦ on the picture (key O) hides it.")
        self.crossed.linkActivated.connect(lambda _: self.win.look_through("crossed"))
        self.known.add(self.crossed)
        self.impact = tip(note("", muted=False), "A round spot that lit up and went out again at one place of the planet. The "
                                                 "search for them is switched on and off in the settings (⚙).")
        self.impact.linkActivated.connect(self._impact_link)
        self.known.add(self.impact)
        self.problems = note()
        self.known.add(self.problems)

    # -- the graphs take the room that is left ------------------------------------------
    def shown(self) -> None:
        self.parentWidget().removeEventFilter(self)  # (never twice)
        self.parentWidget().installEventFilter(self)
        self._fit()

    def eventFilter(self, _view, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.Resize:
            self._fit()
        return False

    def _fit(self) -> None:
        graphs, room = (self.sorted, self.through), self.parentWidget().size()
        rest = self.heightForWidth(room.width()) - sum(g.sizeHint().height() for g in graphs)
        for g in graphs:
            g.set_height(min(HIGHEST, (room.height() - rest) // 2))

    # -- what the controls do ----------------------------------------------------------
    def _how(self, how: str) -> None:
        self._percent(None if how == "auto" else self._found() or 20.0)

    def _percent(self, v: float | None) -> None:
        self.session.change("How many frames", stack={"percent": v})

    def _drag(self, v: float) -> None:
        """While the line is dragged: only the graphs follow."""
        self.use.set(v)
        self._mark(v)

    def step(self, d: float) -> None:
        now = self.stacking.percent or self._found() or 20.0
        self._percent(min(100.0, max(1.0, now + d)))

    def _found(self) -> float | None:
        p = self.piece
        if p is None:
            return None
        if (share := backend.share_found(p.stack)) is not None:
            return share.percent
        if p.measured is not None and p.measured.percent:
            return p.measured.percent
        return p.stack.settings.percent if p.stack is not None and p.stack.frames_total else None

    def _about_auto(self) -> str:
        """How Auto chose the number of frames, or how it is going to: with the numbers of this recording."""
        p = self.piece
        m, share = (p.measured, backend.share_found(p.stack)) if p is not None else (None, None)
        more = f' <a href="how" style="color:{theme.ORANGE_HI}">More about it</a>'
        if share is not None and share.pieces:
            few, most = min(share.pieces), max(share.pieces)
            took = f"{few:.0f} to {most:.0f} %" if round(few) != round(most) else f"{few:.0f} %"
            return (f"<b>How Auto chose:</b> each of the {len(share.pieces)} pieces of this recording was stacked from several "
                    f"shares of its best frames, between {share.tried[0]:.0f} and {share.tried[-1]:.0f} %. The stack with the "
                    f"least noise and blur together was kept: <b>{took}</b>.{more}")
        if share is not None and len(share.tried) > 1:
            return (f"<b>How Auto chose:</b> it stacked the best {shares(share.tried)} of the frames in one go, and kept the stack "
                    f"with the least noise and blur together: <b>{share.percent:.0f} %</b>.{more}")
        count = backend.pieces_of(p.meta, p.object, getattr(p.info, "seconds", None), p.time) if p is not None else 0
        cut = count > 1 and self.stacking.derotate != "off"
        tries = backend.shares_to_try(m) if m is not None and not cut else []
        what = f"the best {shares(tries)} of the frames" if len(tries) > 1 else "several shares of the best frames"
        for_each = f"for each of about {count} pieces of this recording " if cut else ""
        guess = (f" The {m.percent:.0f} % is a first guess{' for all frames together' if cut else ''}, until it is stacked."
                 if m is not None and m.percent else "")
        return (f"<b>How Auto chooses:</b> {for_each}it stacks {what} in one go, and keeps the stack with the least noise and blur "
                f"together.{guess}{more}")

    # -- what is shown --------------------------------------------------------------------
    def refresh(self) -> None:
        p = self.piece
        s, found = self.stacking, self._found()
        made = p is not None and p.kind != "recording"  # (nothing to choose: its frames were chosen when it was stacked)
        several = made and len(p.sources) > 1
        self.how.set("auto" if s.percent is None or made else "hand")
        self.use.set(None if made else s.percent, found)
        self.why.setText("This picture was made from several recordings: the frames were chosen in each of them." if several
                         else "This picture is stacked already: its frames were chosen then."
                              + ("<br>" + self._about_auto() if backend.share_found(p.stack) is not None else "") if made
                         else self._about_auto() if s.percent is None or found is None
                         else f"Chosen by hand. Auto took <b>{found:.0f} %</b>." if backend.share_found(p.stack) is not None
                         else f"Chosen by hand. Auto would begin with <b>{found:.0f} %</b>, and try fewer and more.")
        m = p.measured if p is not None else None
        for w in (self.how, self.use):
            w.setEnabled(p is not None and p.kind == "recording")
        self.sorted.empty_text = ("Choose a recording on the timeline" if p is None else
                                  "Being measured …" if self.session.work.busy(f"measure {p.key}") else
                                  "This picture was made from several recordings" if several else
                                  "Open its recording to see its frames" if made else
                                  "The frames are not measured yet")
        self.sorted.set_quality(m.quality if m is not None else None)
        self._mark(s.percent or found)
        self.measure_b.setVisible(m is None)
        self.measure_b.setEnabled(p is not None and p.path is not None and not self.session.work.busy(f"measure {p.key}"))
        self.order.setEnabled(p is not None and p.path is not None)
        self.order.button("sharp").setEnabled(m is not None)
        self.order.none()  # (as when it goes through the frames with a jump of light)
        self.order.set(self.win.frame_order())
        self._facts()
        self._fit()  # (the texts may have more or fewer lines now)

    def _mark(self, percent: float | None) -> None:
        p = self.piece
        m = p.measured if p is not None else None
        early = p.meta.get_value("lookback_s") or 0.0 if m is not None else 0.0
        self.key.setText(KEY_EARLY if early else KEY_USED)
        if m is None:
            self.sorted.set_percent(percent)
            self.through.set_frames(None)
            return
        self.sorted.set_percent(percent, m.percent)
        self.through.set_frames(m.quality, backend.used_frames(m, percent, self.win.patch), m.good, self.win.frame_times(),
                                early)
        self.show_place(self.win.frame)

    def show_place(self, frame: int | None) -> None:
        """Where the frame in the picture is, in both graphs."""
        self.through.set_frame(frame)
        m = self.piece.measured if self.piece is not None else None
        q = m.quality if m is not None else np.zeros(0)
        known = frame is not None and frame < len(q) and np.isfinite(q[frame])
        self.sorted.set_place(float((q > q[frame]).sum() / max(1, np.isfinite(q).sum() - 1)) if known else None)

    def _facts(self) -> None:
        p = self.piece
        meta = p.meta if p is not None else None
        g = (lambda k: None) if meta is None else meta.get_value
        limit = backend.rotation_limit_s(meta, p.object, p.time) if p is not None else None
        north = g("north_deg")
        values = {
            "seeing": (f"{g('seeing'):.1f}″" + (f", best {g('seeing_best'):.1f}″" if g("seeing_best") else "") if g("seeing")
                       else None, "seeing"),
            "exposure": (", ".join(x for x in (f"{g('exposure_ms'):.3g} ms" if g("exposure_ms") else "",
                                               f"gain {g('gain'):g}" if g("gain") is not None else "") if x) or None,
                         "exposure_ms"),
            "rotation": (f"limit {fmt_duration(limit)}" if limit else None, ""),
            "lost": (f"{g('dropped'):,} frames" if g("dropped") is not None else None, "dropped"),
            "scale": (f"{g('scale'):.4f}″/px" if g("scale") else None, "scale"),
            "camera": (g("camera"), "camera"), "telescope": (g("telescope"), "telescope"),
            "north": (f"{north:.1f}°" + (", mirrored" if g("mirrored") else "") if north is not None else None, "north_deg"),
        }
        known = [k for k, (text, _name) in values.items() if text]
        for k in values:
            for w in (self.names[k], self.facts[k]):
                self.grid.removeWidget(w)
                w.setVisible(k in known)
        for at, k in enumerate(known):
            self.grid.addWidget(self.names[k], at // 2, 2 * (at % 2))
            self.grid.addWidget(self.facts[k], at // 2, 2 * (at % 2) + 1)
        missing = ["lost frames" if k == "lost" else self.names[k].text().lower() for k in values if k not in known]
        self.unknown.setText(f"Not known: {', '.join(missing)}." if missing and p is not None else "")
        self.unknown.setVisible(bool(self.unknown.text()))
        for k, (text, name) in values.items():
            lab = self.facts[k]
            lab.setText(text or "")
            source = meta.source(name) if meta is not None and name else None
            t = {"rotation": "How long one recording may last before the planet's rotation smears its finest "
                             "detail."}.get(k, "")
            t = t or SOURCES.get(source, "")
            lab.setToolTip(f"{html.escape(text)}<br>{t}" if text else "")
        n = len(p.measured.crossed) if p is not None and p.measured is not None else 0
        self.crossed.setText(f"In {n:,} frame{'s' if n != 1 else ''} the light jumped in one place: a satellite, a plane or a "
                             "bird, or only the air. These places are left out of the stack. "
                             f'<a href="look" style="color:{theme.ORANGE_HI}">{"Look at them" if n != 1 else "Look at it"}</a>')
        self.crossed.setVisible(n > 0)
        hits = backend.impacts_of(p.stack, p.measured) if p is not None and p.path is not None else []
        link = f'style="color:{theme.ORANGE_HI}"'
        self.impact.setText("<br>".join(f"⚠ {html.escape(backend.impact_text(e))}." for e in hits)
                            + f' <a href="look" {link}>{FRAMES}</a> · <a href="play" {link}>{PLAY}</a>')
        self.impact.setVisible(bool(hits))
        problems = [str(x) for x in getattr(p.info, "problems", [])] if p is not None else []
        bad = p.measured.why if p is not None and p.measured is not None else []
        if bad and not problems:
            left = int((~np.asarray(p.measured.good, bool)).sum())
            problems = [f"{left:,} frames are left out"] if left else []
        self.problems.setText("<br>".join(f'<span style="color:#ff9d9d">{html.escape(x)}</span>' for x in problems))
        self.problems.setVisible(bool(problems))

    def _impact_link(self, what: str) -> None:
        p = self.piece
        if p is None:
            return
        if what == "look":
            self.win.show_impact_frames(p.key)
        else:
            self.win.show_impact(p, backend.impacts_of(p.stack, p.measured), again=True)

    def picture(self) -> Shown:
        return self.reference()

    def marks(self) -> Marks:
        return self.patches()

    def progress(self) -> tuple[str, str] | None:
        return self.frames_measured()

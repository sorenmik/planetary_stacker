"""Quality: which frames are used."""
from __future__ import annotations

import html

import numpy as np
from planetary_imager.bodies.info import fmt_duration
from PySide6.QtWidgets import QGridLayout, QLabel

from .. import backend
from ..graphs import KEY_USED, SortedGraph, TimeGraph
from ..picture import Marks
from ..widgets import Choice, button, note, small
from .base import Shown, Tab

AUTO_TEXT = "With more frames the stack gets blurrier faster than it gets cleaner. With fewer, noise takes the fine detail."
SOURCES = {"imager": "Planetary Imager wrote it down.", "measured": "Measured on the picture.", "typed in": "You typed it in.",
           "capture program": "The capture program wrote it down.", "file": "From the file itself.",
           "assumed": "Nobody told: assumed."}


class QualityTab(Tab):
    title = "Quality"
    frames = True
    one_by_one = True
    tab_tip = "Which frames of the recording are used: only the sharp ones."

    def build(self) -> None:
        c = self.card("Which frames")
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
        self.why = note(AUTO_TEXT, muted=False)
        c.add(self.why)
        self.sorted = SortedGraph()
        self.sorted.moved.connect(self._drag)
        self.sorted.let_go.connect(self._percent)
        c.add(self.sorted)
        c.add(note(KEY_USED))
        self.through = TimeGraph()
        self.through.picked.connect(self.win.show_frame)
        c.add(self.through)
        self.measure_b = button("Measure the frames",
                                "Look at every frame: how sharp it is, and where the planet is in it. This is done by itself "
                                "before stacking.", lambda: self.session.measure())
        self.frames_b = button("Look at the frames", "Step through the recording, frame by frame.\nKeys: F next, Shift + F the "
                                                     "one before",
                               lambda: self.win.show_frame(None))
        c.add(self.measure_b, self.frames_b, None)

        self.known = self.card("What the imager knew")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.facts: dict[str, QLabel] = {}
        for k, (key, name) in enumerate((("seeing", "Seeing"), ("exposure", "Exposure"), ("rotation", "Rotation"),
                                         ("lost", "Lost"),
                                         ("scale", "Scale"), ("camera", "Camera"), ("north", "North"),
                                         ("telescope", "Telescope"))):
            head = note(name)
            head.setWordWrap(False)
            grid.addWidget(head, k // 2, 2 * (k % 2))
            v = self.facts[key] = small()
            v.setStyleSheet("")
            v.setAccessibleName(name)
            grid.addWidget(v, k // 2, 2 * (k % 2) + 1)
        self.known.add(grid)
        self.crossed = note()
        self.known.add(self.crossed)
        self.problems = note()
        self.known.add(self.problems)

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
        if p.measured is not None and p.measured.percent:
            return p.measured.percent
        if p.stack is not None and p.stack.frames_total:
            return 100.0 * p.stack.frames_used / p.stack.frames_total
        return None

    # -- what is shown --------------------------------------------------------------------
    def refresh(self) -> None:
        p = self.piece
        s, found = self.stacking, self._found()
        made = p is not None and p.kind != "recording"  # (nothing to choose: its frames were chosen when it was stacked)
        several = made and len(p.sources) > 1
        self.how.set("auto" if s.percent is None or made else "hand")
        self.use.set(None if made else s.percent, found)
        self.why.setText("This picture was made from several recordings: the frames were chosen in each of them." if several
                         else "This picture is stacked already: its frames were chosen then." if made
                         else AUTO_TEXT if s.percent is None or found is None else
                         f"Chosen by hand. The program would take <b>{found:.0f} %</b>.")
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
        self.frames_b.setEnabled(p is not None and p.path is not None)
        self._facts()

    def _mark(self, percent: float | None) -> None:
        p = self.piece
        m = p.measured if p is not None else None
        if m is None:
            self.sorted.set_percent(percent)
            self.through.set_frames(None)
            return
        self.sorted.set_percent(percent, m.percent)
        self.through.set_frames(m.quality, backend.used_frames(m, percent, self.win.patch), m.good, self.win.frame_times(),
                                p.meta.get_value("lookback_s") or 0.0)
        self.through.set_frame(self.win.frame)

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
        for k, (text, name) in values.items():
            lab = self.facts[k]
            lab.setText(text or "not known")
            source = meta.source(name) if meta is not None and name else None
            t = {"rotation": "How long one recording may last before the planet's rotation smears its finest "
                             "detail."}.get(k, "")
            t = t or (SOURCES.get(source, "") if text else "The recording's files do not say it.")
            lab.setToolTip(f"{html.escape(text or '')}<br>{t}" if text else t)
            lab.setStyleSheet("" if text else "color: #5c5650;")
        from_imager = meta is not None and any(v.source == "imager" for v in meta.values())
        self.known.setTitle("WHAT THE IMAGER KNEW" if from_imager else "WHAT IS KNOWN")
        n = p.measured.crossed if p is not None and p.measured is not None else 0
        self.crossed.setText(f"Something flew through {n:,} frame{'s' if n != 1 else ''}: a satellite, a plane or a bird. "
                             "Those places are left out of the stack.")
        self.crossed.setVisible(n > 0)
        problems = [str(x) for x in getattr(p.info, "problems", [])] if p is not None else []
        bad = p.measured.why if p is not None and p.measured is not None else []
        if bad and not problems:
            left = int((~np.asarray(p.measured.good, bool)).sum())
            problems = [f"{left:,} frames are left out"] if left else []
        self.problems.setText("<br>".join(f'<span style="color:#ff9d9d">{html.escape(x)}</span>' for x in problems))
        self.problems.setVisible(bool(problems))

    def picture(self) -> Shown:
        return self.reference()

    def marks(self) -> Marks:
        return self.patches()

    def progress(self) -> tuple[str, str] | None:
        return self.frames_measured()

"""Batch: what is made of the whole night, and how."""
from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel

from .. import backend
from ..widgets import button, check, combo, note, pick, small, tick, tip
from .base import Tab

FOLDER = "folder"
LOOKS = {"object": "The best recording of each object is worked out first. Its sharpening and colours are then used for the "
                   "others, so that they can be compared.",
         "each": "Every recording gets the sharpening and colours that suit it best. They then differ a little from picture to "
                 "picture."}


class BatchTab(Tab):
    title = "Batch"
    tab_tip = "Make everything of the night while you do something else."
    stage = "batch"

    def build(self) -> None:
        s = self.settings
        c = self.card("This night")
        self.happens = note(muted=False)
        c.add(self.happens)
        self.again = button("Make finished pictures again…",
                            "Make again what is finished and ticked in the table: pictures, animations and mosaics. It asks "
                            "first whether to sharpen them again from the stacks that are kept, or to stack the recordings "
                            "again, and says how long each takes. To make only some of them again, untick the other lines "
                            "of the table.", self.win.make_again)
        c.add(self.again, None)
        c = self.card("Outputs")
        self.makes: list = []
        self.nothing: dict[str, QLabel] = {}  # under each: why nothing comes of it tonight
        for name, text, t in (
                ("make_pictures", "A sharpened picture of every recording", "Off: only what is made from several recordings."),
                ("make_pieces", "Long recordings: a picture of each piece too",
                 "A recording that lasts too long for the planet's rotation is stacked in pieces, which are derotated and stacked. "
                 "This saves every piece as a picture of its own as well, in a folder beside the others. They are the pieces "
                 "that the Derotate tab shows. It takes a second or so for each."),
                ("make_derotated", "Recordings close in time: derotate and stack",
                 "Recordings of a planet within some 20 minutes are derotated to one moment and stacked."),
                ("make_animation", "An animation of 2 or more recordings", "A film of the planet's rotation, "
                 "made as the Animate tab says. It lasts a second or more: from very few recordings, more pictures are made in "
                 "between. Of what does not turn, as the Moon, it takes 10 recordings."),
                ("make_long_animation", "An animation of one long recording",
                 "A recording of 10 minutes or more is cut into pieces, and they become a film of the planet's rotation, as "
                 "the Animate tab says. The pieces are stacked for it, so it takes a little longer than the picture does."),
                ("make_colour", "R, G and B recordings: combine into a colour picture",
                 "For a mono camera with red, green and blue filters."),
                ("make_mosaic", "Mosaic tiles: stitch into one mosaic", "The tiles of the Moon or the Sun are joined.")):
            self.makes.append(check(text, t, getattr(s, name), lambda on, n=name: self._set(n, on)))
            c.add(self.makes[-1])
            self.nothing[name] = note()
            self.nothing[name].setContentsMargins(22, 0, 0, 0)  # (it belongs to the line above)
            c.add(self.nothing[name])
            if name == "make_long_animation":
                self.clock = check("with date and time in the picture",
                                   "Writes when each picture was taken into a corner of both animations, in UTC. It is the "
                                   "same choice as on the Animate tab.", "time" in s.anim_text, self._clock)
                row = QHBoxLayout()
                row.setContentsMargins(22, 0, 0, 0)
                row.addWidget(self.clock)
                c.add(row)

        c = self.card("Sharpening and colours")
        self.look = combo((("The same for all recordings of an object", "object"), ("Separate for every recording", "each")),
                          "How the sharpening and the colours are chosen.",
                          lambda v: self._set("same_look", v))
        c.field("Settings", self.look)
        self.look_note = note()
        c.add(self.look_note)
        c.add(note("The batch stacks and sharpens with the recipe of each object. What you set by hand on the other tabs "
                   "counts for the picture that is open only, also after “Apply to the whole night”. “Save as recipe…” on "
                   "the Sharpen tab makes it the recipe, and “Run batch” then makes the finished pictures again with it."))
        self.ai = check("Let the AI set the controls",
                        "As “Ask the AI” on the Sharpen tab: it sets sharpness, blur, noise and the black point, and never touches "
                        "the picture. On Saturn and the Moon sharpness stays, on Mars, Uranus and Neptune the blur: there the "
                        "program's own values are better. The look stays as the recipe has it. With one look for each object it "
                        "is asked about the best recording, and the others follow. The Sun keeps its recipe.",
                        s.ai, lambda on: self._set("ai", on))
        c.add(self.ai)

        c = self.card("Automation")
        self.watch = check("Watch the folder: process what is new",
                           "Goes on looking into this folder, and works on every recording as soon as it is finished. For the "
                           "time while the imager records.", s.watch, lambda on: self._set("watch", on))
        self.slow = check("Slow down while Planetary Imager records",
                          "Uses fewer processor cores and makes pauses, so that no frame is lost.", s.slow_down,
                          lambda on: self._set("slow_down", on))
        self.off = check("Shut the computer down at the end",
                         "When everything is finished, this time only. You can still say no within a minute.", s.shut_down,
                         lambda on: self._set("shut_down", on))
        for w in (self.watch, self.slow, self.off):
            c.add(w)

        c = self.card("Output folder")
        self.where = combo((("Beside the recordings, in “stacked”", "beside"), ("In another folder …", FOLDER)),
                           "Where the results are written.", self._where)
        c.field("Results", self.where)
        self.folder = small()
        self.change = button("Change…", "Choose another folder.", lambda: self._pick_folder())
        self.folder_label = c.field("Folder", self.folder, self.change)
        self.keep = combo((("Stacks (16 bit) and finished pictures", "stacks"), ("Finished pictures only", "pictures")),
                          "Stacks can be opened again and sharpened in another way, here and in other programs. They need "
                          "more room.",
                          lambda v: self._set("keep", v))
        c.field("Keep", self.keep)
        c.add(note("The recordings are only read, never changed or deleted."))
        self.page = button("Open night report",
                           "Opens in your browser: a table of the night with its finished pictures, the seeing and what went "
                           "wrong.", self._open_page)
        c.add(self.page, None)

    # -- the controls ------------------------------------------------------------------------
    def _set(self, name: str, value) -> None:
        setattr(self.settings, name, value)
        self.refresh()
        self.session.plan_again()

    def _clock(self, on: bool) -> None:
        self._set("anim_text", [*["time"] * on, *(k for k in self.settings.anim_text if k != "time")])

    def _where(self, v: str) -> None:
        if v == FOLDER and not self._pick_folder():
            pick(self.where, self.settings.results)
            return
        self._set("results", v)

    def _pick_folder(self) -> bool:
        folder = self.win.ask_folder("Where shall the results go?", self.settings.results_folder)
        if folder:
            self.settings.results_folder = folder
            self._set("results", FOLDER)
        return bool(folder)

    def _open_page(self) -> None:
        page = backend.night_page(self.session.plan) if self.session.plan is not None else None
        if page is not None:
            self.win.open_folder(page)

    def shown(self) -> None:
        self.session.plan_again()

    def refresh(self) -> None:
        s = self.settings
        pick(self.look, s.same_look)
        self.look_note.setText(LOOKS.get(s.same_look, ""))
        pick(self.where, s.results)
        pick(self.keep, s.keep)
        self.folder.setText(s.results_folder)
        plan = self.session.plan
        self.happens.setText(self._happens(plan))
        self.again.setEnabled(not self.session.running and plan is not None and
                              any(p.state in ("done", "before") for p in plan.pieces))
        why = backend.nothing_to_make(plan) if plan is not None else {}
        for name, line in self.nothing.items():
            text = why.get(name, "") if getattr(s, name) else ""  # (the plan is made anew after each click, a moment later)
            line.setText(text)
            line.setVisible(bool(text))
        self.page.setVisible(plan is not None and not self.session.running and backend.night_page(plan) is not None)
        for w in (self.folder_label, self.folder, self.change):
            w.setVisible(s.results == FOLDER)
        for w, on in ((self.watch, s.watch), (self.slow, s.slow_down), (self.off, s.shut_down),
                      (self.clock, "time" in s.anim_text), (self.ai, s.ai)):
            tick(w, on)
        self.watch.setEnabled(backend.has("night.watch") and not self.session.running)
        self.off.setEnabled(not s.watch)
        tip(self.off, "When everything is finished, this time only. You can still say no within a minute." if not s.watch else
            "Not while the folder is watched: that goes on until you press Stop, so there is no end to shut down at.")
        for w in (*self.makes, self.look, self.ai, self.where, self.keep, self.change):  # (the night that runs has taken them already)
            w.setEnabled(not self.session.running)
        self.clock.setEnabled((s.make_animation or s.make_long_animation) and not self.session.running)

    def _happens(self, plan) -> str:
        """What “Run batch” will do, before it is pressed."""
        if self.session.running:
            return "The batch is running."
        if plan is None:
            return "No recordings are open." if self.session.night is None else "Looking at the night …"
        if not plan.rows:
            return "There are no recordings here that can be used."
        works = list(plan.pieces)
        todo = [p for p in works if not p.ended]
        if not works:
            return "Nothing is ticked in the table."
        n = "1 piece of work" if len(works) == 1 else f"{len(works)} pieces of work"
        if not todo:
            return (f"Everything that is ticked is made: {n}. “Run batch” asks whether to make "
                    f"{'it' if len(works) == 1 else 'them'} again.")
        lines = backend.what_happens(plan)
        if not lines:
            return f"Nothing is made yet: {n} to do."
        left = "1 piece of work" if len(todo) == 1 else f"{len(todo)} pieces of work"
        return "<br>".join([f"“Run batch” has {left} to do:", *(f"• {line}." for line in lines)])

    def progress(self) -> tuple[str, str] | None:
        return self.win.batch_view.summary()

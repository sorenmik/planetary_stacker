"""Animate: a planet's rotation, or anything that changes through the night, as a film."""
from __future__ import annotations

import html
from dataclasses import replace

from PySide6.QtWidgets import QGridLayout, QSpinBox

from .. import backend
from ..picture import Marks
from ..widgets import button, check, combo, note, pick, small, tick, tip
from .base import Shown, Tab

SIZES = (("As large as the pictures", 0), ("At most 1080 px", 1080), ("At most 720 px", 720), ("At most 480 px", 480))
ENDS = (("There and back", "back"), ("Begin again", "again"), ("Pause, then begin again", "pause"))
EACH = (("One recording", 1), ("3 recordings", 3), ("5 recordings", 5))
TEXTS = (("time", "Date and time (UTC)", "When each picture was taken."), ("meridian", "Central meridian",
                                                                          "The longitude in the middle of the disk."),
         ("moons", "Moons' names", "The names of the moons in the picture."), ("telescope", "Telescope and camera",
                                                                               "What it was recorded with."))


class AnimateTab(Tab):
    title = "Animate"
    tab_tip = "Play the recordings of a night one after the other, and save them as a film."

    def build(self) -> None:
        s = self.settings
        c = self.card("Pictures")
        self.what = note("", muted=False)
        c.field("From", self.what)
        self.between = self._spin(0, 20, s.anim_between,
                                  "Pictures made between each two recordings, so that the film runs smoothly. The planet is "
                                  "turned to each moment; nothing is faded.", "anim_between")
        self.between_note = small("pictures, by the rotation")
        self.between_label = c.field("In between", self.between, self.between_note)
        self.each = combo(EACH, "Each picture of the film can be made of several neighbouring recordings, derotated and added "
                                "up: less noise.",
                          lambda v: self._set("anim_each", v))
        self.each_note = small()
        self.each_label = c.field("Each made of", self.each, self.each_note)

        c = self.card("Play")
        self.fps = self._spin(1, 60, s.anim_fps, "Pictures in a second.", "anim_fps")
        self.fps_note = small()
        c.field("Speed", self.fps, self.fps_note)
        self.end = combo(ENDS, "What happens after the last picture.", lambda v: self._set("anim_end", v))
        c.field("At the end", self.end)

        c = self.card("The same look in every picture")
        self.same = check("One sharpening for all", "The best recording says how the pictures are sharpened and coloured. Off: "
                                                    "each one gets its own.", s.anim_same,
                          lambda on: self._set("anim_same", on))
        self.even = check("Even out brightness and colour",
                          "Haze and the changing height make the recordings differ. In the film every picture is as bright as "
                          "the next, so nothing flickers.", s.anim_even, lambda on: self._set("anim_even", on))
        self.fill = check("Fill in recordings lost to clouds",
                          "Pictures of recordings with clouds are made from the ones beside them.", s.anim_fill,
                          lambda on: self._set("anim_fill", on))
        self.hold = check("Hold the planet still, north up", "The disk stays in one place, equally large, with north up.",
                          s.anim_hold,
                          lambda on: self._set("anim_hold", on))
        for w in (self.same, self.even, self.fill, self.hold):
            c.add(w)

        c = self.card("Written on the picture")
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(7)
        self.texts = {}
        for k, (key, text, t) in enumerate(TEXTS):
            w = self.texts[key] = check(text, t, key in s.anim_text, lambda _on: self._texts())
            g.addWidget(w, k // 2, k % 2)
        c.add(g)

        c = self.card("Do it")
        self.make_b = button("▶ Put it together", "Make all pictures of the film and play it here. Recordings that are not "
                                                  "stacked yet are stacked first.",
                             self.make, main=True)
        self.make_note = small()
        c.add(self.make_b, self.make_note, stretch=(0, 1))
        self.result = note()
        c.add(self.result)

        c = self.card("Save as")
        self.format = combo([(f.name, f.key) for f in backend.animation_formats()], "The kind of file.",
                            lambda v: self._set("anim_format", v))
        c.field("File", self.format)
        self.format_note = note()
        c.add(self.format_note)
        self.size = combo(SIZES, "How large the film is: its longer side in pixels at most. The shape of the pictures stays.",
                          lambda v: self._set("anim_size", v))
        c.field("Size", self.size)
        self.save_b = button("Save animation", "Write the film into the folder with the results. An older one is never "
                                               "replaced.", lambda: self.save(), main=True)
        self.pictures_b = button("Save the pictures", "Write every picture of the film as a 16-bit PNG, for other programs.",
                                 lambda: self.save("png"))
        self.open_b = button("Open the folder", "Show the folder with the results.", self._open)
        c.add(self.save_b, self.pictures_b, self.open_b, None)
        self.saved = note()
        c.add(self.saved)
        self.win.player.set_speed(s.anim_fps)
        self.win.player.end = s.anim_end

    def _spin(self, lo: int, hi: int, value: int, tooltip: str, name: str) -> QSpinBox:
        b = tip(QSpinBox(), tooltip)
        b.setRange(lo, hi)
        b.setValue(value)
        b.setFixedWidth(76)
        b.setKeyboardTracking(False)
        b.valueChanged.connect(lambda v: self._set(name, v))
        return b

    # -- the controls ------------------------------------------------------------------------
    def _set(self, name: str, value) -> None:
        setattr(self.settings, name, value)
        player = self.win.player
        player.end = self.settings.anim_end
        player.set_speed(self.settings.anim_fps)
        self.refresh()
        self.win._show_line()  # (its right end says how long the film plays)

    def _texts(self) -> None:
        self._set("anim_text", [k for k, w in self.texts.items() if w.isChecked()])

    def _pieces(self) -> list:
        """The chosen recordings; without a choice of several, all of this object."""
        some = [p for p in self.session.chosen_pieces() if p.kind == "recording"]
        if len(some) < 2:
            some = self.session.same_object()
        return [p for p in some if p.time is not None]

    def make(self) -> None:
        self.session.animate(self._pieces())

    def save(self, format_: str = "") -> None:
        self.session.save_animation(format_ or self.settings.anim_format)

    def _folder(self):
        film = self.session.film
        if film is not None and film.saved:
            return film.saved[-1].parent
        some = self._pieces()
        if not some or some[0].path is None:
            return None
        return backend.results_folder(some[0].path, self.settings, self.session.night)

    def _open(self) -> None:
        folder = self._folder()
        if folder is not None and folder.is_dir():
            self.win.open_folder(folder)

    # -- what is shown -----------------------------------------------------------------------------
    def shown(self) -> None:
        self._play_state()

    def hidden(self) -> None:
        self.win.player.stop()
        self.win.player.show_up(False)

    def _play_state(self) -> None:
        film = self.session.film
        player = self.win.player
        if film is None or self.win.live.on:
            player.stop()
            player.show_up(False)
        elif player.pictures is not film.pictures:
            player.set_pictures(film.pictures)
            player.show_up(True)
            player.play()
        else:
            player.show_up(True)

    def refresh(self) -> None:
        s, some, film = self.settings, self._pieces(), self.session.film
        n = len(some)
        first, last = (min(p.time for p in some), max(p.time for p in some)) if some else (None, None)
        self.what.setText(f"<b>{n} recordings, {backend.hm(first)} – {backend.hm(last)}</b> <span style='color:#8a8a8a'>(drag "
                          f"on the timeline)</span>" if n > 1 else
                          "Drag over at least two recordings on the timeline.")
        planet = backend.turns(some[0].object if some else None)
        for w in (self.between_label, self.between, self.between_note, self.each_label, self.each, self.each_note, self.hold):
            w.setEnabled(planet)
        for key, w in self.texts.items():  # (date and time can be chosen on the Batch tab too)
            tick(w, key in s.anim_text)
        pick(self.each, s.anim_each)
        self.each_note.setText(f"up to {s.anim_each ** 0.5:.1f}× less noise" if s.anim_each > 1 else "")
        pick(self.end, s.anim_end)
        pick(self.format, s.anim_format)
        pick(self.size, s.anim_size)
        self.format_note.setText(next((f.note for f in backend.animation_formats() if f.key == self.format.currentData()), ""))
        count = len(film.pictures) if film is not None else backend.film_length(n, s.anim_between if planet else 0)
        seconds = max(0, count - 1) / max(1, s.anim_fps)
        real = (last - first) / seconds if n > 1 and seconds else 0
        self.fps_note.setText(f"a second: {seconds:.1f} s" + (f", {real:,.0f}× faster" if real else ""))
        busy = self.session.work.busy("animate")
        lost = {p.key for p in some if s.anim_fill and backend.lost(p.info)}  # (these are filled in, not stacked)
        todo = sum(p.stack is None and not p.finished_files and p.key not in lost for p in some)
        self.make_b.setEnabled(n > 1 and not busy)
        self.make_b.setText("▶ Put it together again" if film is not None else "▶ Put it together")
        self.make_note.setText(f"{todo} of {n} are stacked first" if todo and n > 1 and not busy else "")
        for b in (self.save_b, self.pictures_b):
            b.setEnabled(film is not None and not busy and not self.session.work.busy("save film"))
        notes = list(film.notes) if film is not None else []
        if film is not None and not busy and self._other_pictures(film):
            notes.insert(0, "<b>Some settings have changed since it was put together.</b> Press “Put it together again” to use "
                            "them: only Speed, At the end and File count at once.")
        self.result.setText("<br>".join(notes))
        self.result.setVisible(bool(self.result.text()))
        folder = self._folder()
        self.open_b.setEnabled(folder is not None and folder.is_dir())
        files = film.saved if film is not None else []
        earlier = f" (and {len(files) - 1} before it)" if len(files) > 1 else ""
        self.saved.setText(f'<span style="color:#7ccf80">✓</span> Saved: {html.escape(files[-1].name)}{earlier}'
                           f"<br>in {html.escape(str(files[-1].parent))}" if files else
                           "Not saved yet." if film is not None else "")
        self.saved.setVisible(bool(self.saved.text()))
        if self.win.tab is self:
            self._play_state()

    def _other_pictures(self, film) -> bool:
        """The tab asks for other pictures than the film has: what is saved would not be what the tab says."""
        old = getattr(film.of, "settings", None)
        if old is None:
            return False
        try:
            now = backend.film_settings(self.settings)
            return replace(now, fps=old.fps, end=old.end, format=old.format) != old
        except (backend.PlainError, TypeError, ValueError):
            return False

    def picture(self) -> Shown:
        film = self.session.film
        if film is None or not len(film.pictures):
            s = super().picture()
            s.before = None
            return s
        i = min(self.win.player.i, len(film.pictures) - 1)
        return Shown(film.pictures[i], title=film.title(i))

    def marks(self) -> Marks:
        return Marks()

    def progress(self) -> tuple[str, str] | None:
        film = self.session.film
        if film is None:
            return None
        n = len(film.pictures)
        return f"{n} pictures ready to play", f"{(n - 1) / self.settings.anim_fps:.1f} s at {self.settings.anim_fps} a second"

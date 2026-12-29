"""Animate: a planet's rotation, or anything that changes through the night, as a film."""
from __future__ import annotations

import html
from dataclasses import replace

from planetary_imager.bodies.info import fmt_duration
from PySide6.QtWidgets import QGridLayout, QSpinBox

from .. import backend
from ..picture import Marks
from ..widgets import Card, button, check, combo, note, pick, small, tick, tip
from .base import Shown, Tab

SIZES = (("As large as the pictures", 0), ("At most 1080 px", 1080), ("At most 720 px", 720), ("At most 480 px", 480))
ENDS = (("Back and forth", "back"), ("Repeat", "again"), ("Pause, then repeat", "pause"))
EACH = (("1 recording", 1), ("3 recordings", 3), ("5 recordings", 5))
CREATE = "▶ Create animation"
FROM = (("Several recordings", False), ("One long recording", True))
TEXTS = (("time", "Date and time (UTC)", "When each picture was taken."), ("meridian", "Central meridian",
                                                                          "The longitude in the middle of the disk."),
         ("moons", "Moons' names", "The names of the moons in the picture."), ("telescope", "Telescope and camera",
                                                                               "What it was recorded with."))


class AnimateTab(Tab):
    title = "Animate"
    tab_tip = "Play the recordings of a night one after the other, or the pieces of a long one, and save them as a film."

    def build(self) -> None:
        s = self.settings
        self._one, self._one_for = None, ()  # what the user chose at "Source", and for which recordings; None: found by itself
        c = self.frames = self.card("Frames")
        self.source = combo(FROM, "Several recordings: the chosen ones, or all of this object. Each gives one frame.\nOne "
                                  "long recording: the one in the picture is split into pieces, and each gives one frame.",
                            self._from)
        c.field("Source", self.source)
        self.what = note("", muted=False)
        c.add(self.what)
        self.piece_s = self._spin(5, 600, s.anim_piece,
                                  "How long each piece is. Longer pieces have less noise. In too long ones the planet's "
                                  "rotation smears the detail (Quality tab: rotation limit).", "anim_piece")
        self.every_s = self._spin(5, 600, s.anim_every,
                                  "So long after the start of one piece the next one starts. Less than the length of a piece: "
                                  "they overlap. That gives more frames, and takes longer.", "anim_every")
        rows = (("Piece length", self.piece_s, small("seconds")), ("Piece interval", self.every_s, small("seconds")))
        self.piece_row = [w for label, box, unit in rows for w in (c.field(label, box, unit), box, unit)]
        self.between = self._spin(0, 20, s.anim_between,
                                  "Frames calculated between each two recordings or pieces, so that the animation runs smoothly. "
                                  "A planet is derotated to each moment, and nothing is faded. The Moon, the Sun, Venus and "
                                  "Mercury cannot be derotated: each recording fades into the next.", "anim_between")
        self.between_note = small("frames between each two")
        self.between_label = c.field("Interpolate", self.between, self.between_note)
        self.each = combo(EACH, "Each frame of the animation can be a stack of several neighbouring recordings or pieces, "
                                "derotated to the same moment: less noise.",
                          lambda v: self._set("anim_each", v))
        self.each_note = small()
        self.each_label = c.field("Stack per frame", self.each, self.each_note)

        c = self.card("Playback")
        self.fps = self._spin(1, 60, s.anim_fps, "Frames per second.", "anim_fps")
        self.fps_note = small()
        c.field("Speed", self.fps, self.fps_note)
        self.end = combo(ENDS, "What happens after the last frame.", lambda v: self._set("anim_end", v))
        c.field("Loop", self.end)

        c = self.card("Consistency")
        self.same = check("Same sharpening and colours for all frames",
                          "The settings of the best recording are used for every frame. Off: each gets its own.", s.anim_same,
                          lambda on: self._set("anim_same", on))
        self.even = check("Match brightness and colour",
                          "Haze and the changing height make the recordings differ. In the animation every frame is as bright "
                          "as the next, so nothing flickers.", s.anim_even, lambda on: self._set("anim_even", on))
        self.fill = check("Replace cloudy recordings",
                          "The frame of a recording with clouds is interpolated from the ones beside it.", s.anim_fill,
                          lambda on: self._set("anim_fill", on))
        self.hold = check("Centre the planet and keep its size", "The disk stays in one place, equally large, without trembling.",
                          s.anim_hold, lambda on: self._set("anim_hold", on))
        self.north = check("North up", "A planet is turned so that north is up and east is left, and turned over when the "
                                       "telescope shows it mirrored. Off: the animation has the orientation of the finished "
                                       "pictures.", s.anim_north, lambda on: self._set("anim_north", on))
        for w in (self.same, self.even, self.fill, self.hold, self.north):
            c.add(w)

        c = self.card("Text overlay")
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(7)
        self.texts = {}
        for k, (key, text, t) in enumerate(TEXTS):
            w = self.texts[key] = check(text, t, key in s.anim_text, lambda _on: self._texts())
            g.addWidget(w, k // 2, k % 2)
        c.add(g)

        c = self.card("Result")
        self.make_b = button(CREATE, "Make all frames of the animation and play it here. Recordings and pieces that are not "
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
        self.size = combo(SIZES, "How large the animation is: its longer side in pixels at most. The proportions stay.",
                          lambda v: self._set("anim_size", v))
        c.field("Size", self.size)
        self.save_b = button("Save animation", "Write the animation into the folder with the results. An older one is never "
                                               "replaced.", lambda: self.save(), main=True)
        self.pictures_b = button("Save single frames", "Write every frame of the animation as a 16-bit PNG, for other programs.",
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

    def _chosen(self) -> tuple:
        """For which recordings the choice at "From" was made: another night, or others dragged over, and it is found anew."""
        some = [p.key for p in self.session.chosen_pieces()]
        return tuple(self.session.opened), self.session.span, tuple(some) if len(some) > 1 else ()

    def _from(self, one: bool) -> None:
        self._one, self._one_for = one, self._chosen()
        self.refresh()
        self.win._show_line()

    def _long(self):
        """The one recording that is cut into pieces; None: the film is made of several."""
        p = self.session.current
        if p is None or p.kind != "recording" or p.path is None or p.info is None:
            return None
        one = self._one if self._one is not None and self._one_for == self._chosen() else None
        if one is None:
            one = len(self._pieces()) < 2
        return p if one else None

    def make(self) -> None:
        one = self._long()
        if one is not None:
            self.session.animate_one(one)
        else:
            self.session.animate(self._pieces())

    def save(self, format_: str = "") -> None:
        self.session.save_animation(format_ or self.settings.anim_format)

    def _folder(self):
        film = self.session.film
        if film is not None and film.saved:
            return film.saved[-1].parent
        one = self._long()
        some = self._pieces() if one is None else [one]
        if not some or some[0].path is None:
            return None
        return backend.results_folder(some[0].path, self.settings, self.session.night)

    def _open(self) -> None:
        folder = self._folder()
        if folder is not None and folder.is_dir():
            self.win.open_folder(folder)

    # -- what is shown -----------------------------------------------------------------------------
    def shown(self) -> None:
        self.session.look_for_film()
        self._play_state()

    def hidden(self) -> None:
        self.win.player.stop()
        self.win.player.show_up(False)

    def _play_state(self) -> None:
        """The player is always there, also before there is something to play."""
        film = self.session.film
        player = self.win.player
        if self.win.live.on or self.session.current is None:
            player.stop()
            player.show_up(False)
        elif film is None:
            player.nothing("Opening it …" if self.session.opening_film else "No animation yet")
            player.show_up(True)
        elif player.pictures is not film.pictures:
            player.set_pictures(film.pictures)
            player.show_up(True)
            player.play()
        else:
            player.show_up(True)

    def refresh(self) -> None:
        s, some, film, one = self.settings, self._pieces(), self.session.film, self._long()
        n = len(some)
        first, last = (min(p.time for p in some), max(p.time for p in some)) if some else (None, None)
        if one is not None:
            some, first, (n, why) = [one], one.time, backend.pieces_in_film(one.info, s)
            if first is None:
                n, why = 1, "It is not known when this recording was made. Type it in: ⚙ above."
            self.what.setText(why or self._about(one, n))
        else:
            self.what.setText(f"<b>{n} recordings, {backend.hm(first)} – {backend.hm(last)}</b> <span style='color:#8a8a8a'>"
                              f"(drag on the timeline)</span>" if n > 1 else
                              "Drag over at least two recordings on the timeline, or choose “One long recording”.")
        for c in self.findChildren(Card):  # (first of all: a button in a card that is off counts as off)
            c.setEnabled(c is self.frames or n > 1 or film is not None)
        pick(self.source, one is not None)
        for w in self.piece_row:
            w.setEnabled(one is not None)
        what = some[0].object if some else None
        planet = backend.turns(what)
        self.hold.setEnabled(planet)
        # (pictures of the Moon and the Sun lie on each other, so they can be stacked)
        for w in (self.each_label, self.each, self.each_note):
            w.setEnabled(planet or what in ("moon", "sun"))
        for key, w in self.texts.items():  # (date and time can be chosen on the Batch tab too)
            tick(w, key in s.anim_text)
        for k, (text, _) in enumerate(EACH):
            self.each.setItemText(k, text if one is None else text.replace("recording", "piece"))
        pick(self.each, s.anim_each)
        self.each_note.setText(f"up to {s.anim_each ** 0.5:.1f}× less noise" if s.anim_each > 1 else "")
        pick(self.end, s.anim_end)
        pick(self.format, s.anim_format)
        pick(self.size, s.anim_size)
        self.format_note.setText(next((f.note for f in backend.animation_formats() if f.key == self.format.currentData()), ""))
        count = len(film.pictures) if film is not None else backend.film_length(n, s.anim_between)
        seconds = max(0, count - 1) / max(1, s.anim_fps)
        span = (n - 1) * s.anim_every if one is not None else last - first if n > 1 else 0
        real = span / seconds if n > 1 and seconds else 0
        self.fps_note.setText("fps" + (f", lasts {seconds:.1f} s" if seconds else "")
                              + (f", {real:,.0f}× real time" if real else ""))
        busy = self.session.work.busy("animate")
        lost = {p.key for p in some if s.anim_fill and backend.lost(p.info)}  # (these are filled in, not stacked)
        todo = sum(p.stack is None and not p.finished_files and p.key not in lost for p in some)
        if one is not None:
            todo = 0 if self.session.is_cut(one) else n
        # (an animation of these would be refused, after stacking them all)
        why = backend.why_not_one_film([p for p in some if p.key not in lost]) if one is None and n > 1 else ""
        self.make_b.setEnabled(n > 1 and not busy and not why)
        self.make_b.setText(f"{CREATE} again" if film is not None else CREATE)
        self.make_note.setText(why or ("" if not todo or n < 2 or busy else f"{n} pieces must be stacked first" if one is not None
                                       else f"{todo} of {n} recordings must be stacked first"))
        for b in (self.save_b, self.pictures_b):
            b.setEnabled(film is not None and film.opened is None and not busy and not self.session.work.busy("save film"))
        notes = list(film.notes) if film is not None else []
        if film is not None and not busy and self._other_pictures(film):
            count_at_once = "Speed and Loop" if film.opened is not None else "Speed, Loop and File"
            notes.insert(0, "<b>Some settings have changed since this animation was created.</b> Press “Create animation again” to "
                            f"use them. Only {count_at_once} count at once.")
        self.result.setText("<br>".join(notes))
        self.result.setVisible(bool(self.result.text()))
        folder = self._folder()
        self.open_b.setEnabled(folder is not None and folder.is_dir())
        files = film.saved if film is not None else []
        earlier = f" (and {len(files) - 1} before it)" if len(files) > 1 else ""
        again = "<br>To save it in another format, create it again." if film is not None and film.opened else ""
        self.saved.setText(f'<span style="color:#7ccf80">✓</span> Saved: {html.escape(files[-1].name)}{earlier}'
                           f"<br>in {html.escape(str(files[-1].parent))}{again}" if files else
                           "Not saved yet." if film is not None else "")
        self.saved.setVisible(bool(self.saved.text()))
        if self.win.tab is self:
            self._play_state()

    @staticmethod
    def _about(p, n: int) -> str:
        """In words: the one recording, and into what it is cut."""
        a, b = (backend.hm(p.time + k * p.info.seconds / 2) for k in (-1, 1))
        return (f"<b>{n} pieces, {a} – {b}</b> <span style='color:#8a8a8a'>(the recording in the picture, "
                f"{fmt_duration(p.info.seconds)})</span>")

    def _other_pictures(self, film) -> bool:
        """The tab asks for other pictures than the film has: what is saved would not be what the tab says."""
        old = getattr(getattr(film, "of", None), "settings", None)
        if old is None:
            return False
        try:
            now = backend.film_settings(self.settings)
            if not getattr(film, "cut", False):  # (it has no pieces)
                now = replace(now, piece=old.piece, every=old.every)
            # (seconds: the batch has made a very short one longer)
            return replace(now, fps=old.fps, end=old.end, format=old.format, seconds=old.seconds) != old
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

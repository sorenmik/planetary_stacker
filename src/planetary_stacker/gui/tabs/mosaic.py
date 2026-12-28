"""Mosaic: the tiles of the Moon or the Sun joined to one picture."""
from __future__ import annotations

import html

from planetary_imager.gui import theme

from .. import backend
from ..moon import MoonCard
from ..picture import AXIS, FOUND, Marks, Tile
from ..widgets import Card, button, check, combo, note, pick, row, small
from .base import Shown, Tab


class MosaicTab(Tab):
    title = "Mosaic"
    tab_tip = "Join the tiles of the Moon or the Sun to one large picture."

    @property
    def strip(self) -> bool:
        return self.piece is None or self.piece.kind != "mosaic"  # (a mosaic has the room of the timeline too)

    def build(self) -> None:
        self.no_need = note("", muted=False)
        self.top = row(self.no_need, stretch=(1,))
        self.lay.addLayout(self.top)
        c = self.card("Tiles")
        self.which = combo((), "Which mosaic of this night.", lambda _: self.refresh())
        self.which_label = c.field("Mosaic", self.which)
        self.tiles = note("", muted=False)
        c.add(self.tiles)
        self.show_them = check("Show the tiles", "The edges of the tiles over the picture. Click a tile to see it "
                                                 "alone.", True, self._drawn)
        self.show_seams = check("Show the seams", "Where one tile ends and the next begins.", False, self._drawn)
        c.add(self.show_them, self.show_seams, None)
        self.twice = note()
        self.twice.linkActivated.connect(self._other_try)
        self.twice.setToolTip("Which recording of a tile is used. Then press Make the mosaic.")
        c.add(self.twice)

        c = self.card("Join")
        self.even = check("Even out the brightness between tiles",
                          "Thin clouds and the changing height make tiles differ. Every tile is matched to "
                          "its neighbours.", True)
        self.seams = check("Lay the seams where nothing shows them",
                           "The seams follow dark or empty places, and near them the two tiles run into each other.", True)
        self.place = check("Bend the tiles so that craters meet",
                           "The air moves craters by a few pixels. Neighbouring tiles are bent a little until they meet.",
                           True)
        self.on_map = check("Put craters where the Moon's map has them",
                            "The finished mosaic is laid on the map of the Moon that Planetary Imager uses. It then has the "
                            "right shape and size, and north is known.", True)
        for w in (self.even, self.seams, self.place, self.on_map):
            c.add(w)

        self.north = check("North up", "The mosaic is turned while it is joined, and turned over when the telescope "
                                       "mirrors it.", True)
        c.add(self.north)

        self.moon = MoonCard(self.win)
        self.lay.addWidget(self.moon)

        c = self.card("Flats and darks")
        self.flats = note()
        c.add(self.flats)

        c = self.card("Do it")
        self.go = button("▦ Make the mosaic", "Stack the tiles that are not stacked yet, and join them all.", self.run,
                         main=True)
        self.go_note = small()
        self.back = button("Show the mosaic", "The joined picture again, after you looked at a tile alone.",
                           lambda: self.session.show(self._made()) if self._made() else None)
        c.add(self.go, self.back, self.go_note, stretch=(0, 0, 1))
        self.result = note()
        c.add(self.result)

    def _mosaics(self) -> list:
        return list(getattr(self.session.night, "mosaics", []) or [])

    def _mosaic(self):
        k = self.which.currentData()
        all_ = self._mosaics()
        return all_[k] if isinstance(k, int) and k < len(all_) else None

    def _drawn(self, on: bool) -> None:
        if on:  # (key O may have hidden everything that is drawn over the picture)
            self.win.bar.set_marks(True)
        self.win.refresh_marks()

    def _made(self) -> str | None:
        """The mosaic made last, when something else is in the picture."""
        s = self.session
        return next((k for k in reversed(s.extras) if k in s.pieces and s.pieces[k].kind == "mosaic"
                     and k != s.current_key), None)

    def run(self) -> None:
        m = self._mosaic()
        some = [p for p in self.session.chosen_pieces() if p.kind == "recording"] if m is None else []
        self.session.make_mosaic(m, some, even=self.even.isChecked(), seams=self.seams.isChecked(), bend=self.place.isChecked(),
                                 on_map=self.on_map.isChecked(), north_up=self.north.isChecked())

    def _planet(self) -> str:
        """The name of what is chosen when it is a planet: that fits into one picture, and there is nothing to join. "": there
        may be, with the Moon, the Sun, something that is not known, or a mosaic that is there already."""
        some = self.session.chosen_pieces() or [p for p in [self.piece] if p is not None]
        if (not some or self._mosaics() or self._made() is not None
                or any(p.kind == "mosaic" or p.object in (None, "", "moon", "sun") for p in some)):
            return ""
        return backend.body_name(some[0].object) or "This object"

    def refresh(self) -> None:
        planet = self._planet()
        self.no_need.setText(f"<b>{html.escape(planet)}</b> needs no mosaic: a planet fits into one picture. Mosaics are for the "
                             "Moon and the Sun." if planet else "")
        self.no_need.setVisible(bool(planet))
        self.top.setContentsMargins(4, 16 if planet else 0, 4, 0)
        self.tiles.setVisible(not planet)
        for c in self.findChildren(Card):  # (first of all: a button in a card that is off counts as off)
            c.setEnabled(not planet)
        all_ = self._mosaics()
        names = [f"{backend.body_name(m.items[0].object) or 'Mosaic'} {backend.hm(m.items[0].start)}, {len(m.tiles)} tiles"
                 if m.items else "Mosaic" for m in all_]
        if [self.which.itemText(i) for i in range(self.which.count())] != names:
            now = self.which.currentData()
            self.which.blockSignals(True)
            self.which.clear()
            for k, t in enumerate(names):
                self.which.addItem(t, k)
            self.which.blockSignals(False)
            pick(self.which, now)
        for w in (self.which, self.which_label):
            w.setVisible(len(all_) > 1)
        m = self._mosaic()
        chosen = [p for p in self.session.chosen_pieces() if p.kind == "recording"] if m is None else []
        busy = self.session.work.busy("mosaic")
        if m is None:
            self.tiles.setText("There is no list of tiles (tiles.json) from the imager in this folder. Choose the recordings "
                               "that belong together: drag over the timeline."
                               + (f" <b>{len(chosen)} are chosen.</b>" if len(chosen) > 1 else ""))
            self.twice.hide()
            self.go.setEnabled(len(chosen) > 1 and not busy)
        else:
            there = [t for t in m.tiles if self.session.try_of(t) >= 0]
            missing = [str(t.index + 1) for t in m.missing]
            text = f"<b>{len(there)} of {len(m.tiles)}</b>" + (", placed by the imager's list (tiles.json) and then exactly, "
                                                               "crater by crater." if m.file else "")
            if missing:
                text += f'<br><span style="color:#ff9d9d">Missing: {", ".join(missing)}</span>'
            self.tiles.setText(text)
            self.twice.setText("<br>".join(self._twice_text(k, t) for k, t in enumerate(m.tiles) if len(t.items) > 1))
            self.twice.setVisible(bool(self.twice.text()))
            self.go.setEnabled(len(there) > 1 and not busy)
        cal = [i.path.stem.split(".")[0] for i in getattr(self.session.night, "calibration", []) or []]
        self.flats.setText(f'<span style="color:#7ccf80">✓</span> In this folder: <b>{html.escape(", ".join(cal[:4]))}</b>. '
                           f'Used for the tiles they fit.' if cal else
                           "There are none in this folder. A flat takes out dust and dark corners, which show as a pattern in "
                           "a mosaic.")
        p = self.piece
        self.go_note.setText("" if backend.has("mosaic.make") else "not available yet in this version")
        self.go.setEnabled(self.go.isEnabled() and backend.has("mosaic.make"))
        self.moon.refresh()
        self.back.setVisible(self._made() is not None)
        self.on_map.setVisible(p is None or p.object in (None, "", "moon"))
        self.result.setText("<br>".join(html.escape(n) for n in p.notes) if p is not None and p.kind == "mosaic" else "")
        self.result.setVisible(bool(self.result.text()))

    def _twice_text(self, at: int, t) -> str:
        """Which recording of a tile is used, and links to use another one."""
        k, best = self.session.try_of(t), t.items.index(t.best) if t.best in t.items else -1
        times = "twice" if len(t.items) == 2 else f"{len(t.items)} times"
        why = "none is good enough" if k < 0 else f"number {k + 1} is used, " + ("the sharpest without clouds" if k == best
                                                                              else "as you chose")
        links = [f'<a href="{at}:{i}" style="color:{theme.ORANGE_HI}">Use number {i + 1}</a>' for i in range(len(t.items))
                 if i != k]
        return f"Tile {t.index + 1} was recorded {times}, {why}. " + " · ".join(links)

    def _other_try(self, link: str) -> None:
        at, k = map(int, link.split(":"))
        m = self._mosaic()
        if m is not None and at < len(m.tiles):
            t = m.tiles[at]
            self.session.use_try(t, None if t.best in t.items and t.items.index(t.best) == k else k)
            self.win.say(f"Tile {t.index + 1}: number {k + 1} is used in the next mosaic")

    def picture(self) -> Shown:
        s = super().picture()
        p = self.piece
        if p is not None and p.kind == "mosaic":
            s.before = None
        return s

    def marks(self) -> Marks:
        p = self.piece
        if p is None or p.stack is None:
            return Marks()
        moon = self.win.on_moon.marks()
        if p.kind != "mosaic" or not p.tiles:
            return Marks(**moon)
        tiles: list[Tile] = p.tiles if self.show_them.isChecked() else []
        seams = backend.seams_of(p.stack) if self.show_seams.isChecked() else []
        legend = [("box", FOUND, "Tile, in its place")] if tiles else []
        if again := [t.label for t in tiles if t.kind == "again"]:
            legend.append(("box", AXIS, f"Tile {', '.join(again)}: taken again"))
        return Marks(tiles=tiles, legend=legend, seams=seams, **moon)

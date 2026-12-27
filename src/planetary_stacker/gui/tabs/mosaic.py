"""Mosaic: the tiles of the Moon or the Sun joined to one picture."""
from __future__ import annotations

import html

from PySide6.QtWidgets import QGridLayout

from .. import backend
from ..picture import AXIS, FOUND, Marks, Tile
from ..widgets import button, check, combo, note, pick, small
from .base import Shown, Tab


class MosaicTab(Tab):
    title = "Mosaic"
    tab_tip = "Join the tiles of the Moon or the Sun to one large picture."

    @property
    def strip(self) -> bool:
        return self.piece is None or self.piece.kind != "mosaic"  # (a mosaic has the room of the timeline too)

    def build(self) -> None:
        self._moon: tuple = (None, ([], [], None))
        c = self.card("Tiles")
        self.which = combo((), "Which mosaic of this night.", lambda _: self.refresh())
        self.which_label = c.field("Mosaic", self.which)
        self.tiles = note("", muted=False)
        c.add(self.tiles)
        self.show_them = check("Show the tiles", "The edges of the tiles over the picture. Click a tile to see it "
                                                 "alone.\nKey: O", True, self.win.bar.set_marks)
        self.show_seams = check("Show the seams", "Where one tile ends and the next begins.", False,
                                lambda _: self.win.refresh_marks())
        c.add(self.show_them, self.show_seams, None)
        self.twice = note()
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

        c = self.card("On the picture")
        self.names = check("Names of craters", "The names of seas, craters and mountains. They are only drawn over the "
                                               "picture here.", False)
        self.grid = check("Latitude and longitude", "Lines of latitude and longitude on the Moon.", False)
        self.km = check("Scale in km", "A line that says how large things are on the Moon.", False)
        for w in (self.names, self.grid, self.km):
            w.toggled.connect(lambda _on: self.win.refresh_marks())
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(7)
        for k, w in enumerate((self.names, self.grid, self.km)):
            g.addWidget(w, k // 2, k % 2)
        c.add(g)
        self.map_note = note()
        c.add(self.map_note)

        c = self.card("Flats and darks")
        self.flats = note()
        c.add(self.flats)

        c = self.card("Do it")
        self.go = button("▦ Make the mosaic", "Stack the tiles that are not stacked yet, and join them all.", self.run,
                         main=True)
        self.go_note = small()
        c.add(self.go, self.go_note, stretch=(0, 1))
        self.result = note()
        c.add(self.result)

    def _mosaics(self) -> list:
        return list(getattr(self.session.night, "mosaics", []) or [])

    def _mosaic(self):
        k = self.which.currentData()
        all_ = self._mosaics()
        return all_[k] if isinstance(k, int) and k < len(all_) else None

    def run(self) -> None:
        m = self._mosaic()
        some = [p for p in self.session.chosen_pieces() if p.kind == "recording"] if m is None else []
        self.session.make_mosaic(m, some, even=self.even.isChecked(), seams=self.seams.isChecked(), bend=self.place.isChecked(),
                                 on_map=self.on_map.isChecked(), north_up=self.north.isChecked())

    def refresh(self) -> None:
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
            there = [t for t in m.tiles if t.best is not None]
            missing = [str(t.index + 1) for t in m.missing]
            text = f"<b>{len(there)} of {len(m.tiles)}</b>" + (", placed by the imager's list (tiles.json) and then exactly, "
                                                               "crater by crater." if m.file else "")
            if missing:
                text += f'<br><span style="color:#ff9d9d">Missing: {", ".join(missing)}</span>'
            self.tiles.setText(text)
            again = [t for t in m.tiles if len(t.items) > 1]
            self.twice.setText("<br>".join(self._twice_text(t) for t in again))
            self.twice.setVisible(bool(again))
            self.go.setEnabled(len(there) > 1 and not busy)
        cal = [i.path.stem.split(".")[0] for i in getattr(self.session.night, "calibration", []) or []]
        self.flats.setText(f'<span style="color:#7ccf80">✓</span> In this folder: <b>{html.escape(", ".join(cal[:4]))}</b>. '
                           f'Used for the tiles they fit.' if cal else
                           "There are none in this folder. A flat takes out dust and dark corners, which show as a pattern in "
                           "a mosaic.")
        p = self.piece
        self.go_note.setText("" if backend.has("mosaic.make") else "not available yet in this version")
        self.go.setEnabled(self.go.isEnabled() and backend.has("mosaic.make"))
        known = p is not None and p.stack is not None and bool(p.stack.info.get("moon"))
        for w in (self.names, self.grid, self.km):
            w.setEnabled(known)
        self.map_note.setText("" if known else "This mosaic was not found on the Moon's map." if p is not None
                              and p.kind == "mosaic" else
                              "Once a mosaic is made and found on the Moon's map.")
        self.map_note.setVisible(not known)
        self.result.setText("<br>".join(html.escape(n) for n in p.notes) if p is not None and p.kind == "mosaic" else "")
        self.result.setVisible(bool(self.result.text()))

    @staticmethod
    def _twice_text(t) -> str:
        k = t.items.index(t.best) + 1 if t.best in t.items else len(t.items)
        times = "twice" if len(t.items) == 2 else f"{len(t.items)} times"
        return f"Tile {t.index + 1} was recorded {times}. Number {k} is used, the sharpest without clouds."

    def picture(self) -> Shown:
        s = super().picture()
        p = self.piece
        if p is not None and p.kind == "mosaic":
            s.before = None
        return s

    def _on_moon(self) -> tuple:
        """What is written on the Moon, worked out once for each choice."""
        st = self.piece.stack
        want = (id(st), self.names.isChecked(), self.grid.isChecked())
        if self._moon[0] != want:
            self._moon = want, backend.moon_on(st, *want[1:])
        return self._moon[1]

    def marks(self) -> Marks:
        p = self.piece
        if p is None or p.stack is None:
            return Marks()
        names, lines, km = self._on_moon()
        km = km if self.km.isChecked() else None
        if p.kind != "mosaic" or not p.tiles:
            return Marks(names=names, lines=lines, km_px=km)
        tiles: list[Tile] = p.tiles
        seams = backend.seams_of(p.stack) if self.show_seams.isChecked() else []
        legend = [("box", FOUND, "Tile, in its place")]
        if again := [t.label for t in tiles if t.kind == "again"]:
            legend.append(("box", AXIS, f"Tile {', '.join(again)}: taken again"))
        return Marks(tiles=tiles, legend=legend, names=names, lines=lines, km_px=km, seams=seams)

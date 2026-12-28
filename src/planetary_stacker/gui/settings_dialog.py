"""The settings that belong to no tab: what happens by itself, the Object view, impacts, the graphics card, where the telescope
stands."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout

from . import backend
from .widgets import Card, PointSpinBox, check, copy_tips_to_labels, note, tip


class SettingsDialog(QDialog):
    def __init__(self, parent, settings) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Settings")
        self.resize(520, 700)
        lay = QVBoxLayout(self)
        lay.setSpacing(0)
        c = Card("AUTOMATIC")
        self.boxes = {}
        for name, text, t in (
                ("measure_at_once", "Measure a recording as soon as it is chosen",
                 "Its frames are looked at in the background, so that the quality graph and the patches are there when you "
                 "want them."),
                ("save_at_once", "Save the files after stacking",
                 "“Stack recording” writes the picture, the stack and the settings into the folder with the results."),
                ("open_last", "Open the last night at the start", "The folder you worked on last is opened again."),
                ("end_sound", "A sound when long work is done", "After work of more than half a minute."),
                ("check_updates", "Look for a newer version once a day",
                 "Asks GitHub which version is the newest. Nothing else is sent.")):
            self.boxes[name] = check(text, t, getattr(settings, name))
            c.add(self.boxes[name])
        lay.addWidget(c)
        c = Card("PICTURE")
        self.boxes["object_view"] = check(
            "Object view: draw the planet beside the picture",
            "A small drawing at the top right of the picture: the planet, the Moon or the Sun as it looked at the time of the "
            "picture, with its axis, its moons and the main facts.", settings.object_view)
        c.add(self.boxes["object_view"])
        lay.addWidget(c)
        c = Card("IMPACTS")
        self.boxes["look_for_impacts"] = check(
            "Look for impacts on planets",
            "A small body that hits Jupiter or Saturn is seen as a flash of one or two seconds. Every frame is looked at for "
            "such a flash while it is measured or stacked, which takes hardly any time. When there is one, you are told, and "
            "shown the frames and a small animation.", settings.look_for_impacts)
        c.add(self.boxes["look_for_impacts"])
        lay.addWidget(c)
        c = Card("SPEED")
        why = backend.no_graphics_card()
        self.boxes["graphics_card"] = check(
            "Stack on the graphics card",
            "About four times as fast where it was measured, and the same picture: the first frames of every recording are also "
            "stacked by the processor and compared. When the card cannot be used, the processor takes over and a note says why. "
            "Small recordings are left to the processor, which is as fast there." + (f"\n{why}" if why else ""),
            settings.graphics_card and not why)
        self.boxes["graphics_card"].setEnabled(not why)
        c.add(self.boxes["graphics_card"])
        if why:
            c.add(note(why))
        lay.addWidget(c)
        c = Card("OBSERVING SITE")
        self.site = check("Show how high the planet stood",
                          "For the dashed line on the timeline and the Object view. The place stays on this computer: it is never written into a "
                          "picture.", settings.site_known, lambda on: [w.setEnabled(on) for w in (self.lat, self.lon)])
        c.add(self.site)
        self.lat = tip(PointSpinBox(), "Degrees north of the equator; south is negative. One decimal is enough.")
        self.lat.setRange(-90, 90)
        self.lon = tip(PointSpinBox(), "Degrees east of Greenwich; west is negative. One decimal is enough.")
        self.lon.setRange(-180, 180)
        for w, v, name in ((self.lat, settings.latitude, "Latitude"), (self.lon, settings.longitude, "Longitude")):
            w.setDecimals(1)
            w.setSuffix("°")
            w.setValue(v)
            w.setEnabled(settings.site_known)
            c.field(name, w)
        lay.addWidget(c)
        lay.addWidget(note("Where the results go and what is kept is on the Batch and Save tabs."))
        lay.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        tip(buttons.button(QDialogButtonBox.StandardButton.Ok), "Use these settings.")
        tip(buttons.button(QDialogButtonBox.StandardButton.Cancel), "Leave everything as it was.")
        lay.addWidget(buttons)
        copy_tips_to_labels(self)

    def accept(self) -> None:
        s = self.settings
        for name, w in self.boxes.items():
            if w.isEnabled():
                setattr(s, name, w.isChecked())
        s.site_known, s.latitude, s.longitude = self.site.isChecked(), self.lat.value(), self.lon.value()
        super().accept()

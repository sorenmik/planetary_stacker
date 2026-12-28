"""Save: the finished picture and what is kept beside it."""
from __future__ import annotations

import html
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit

from .. import backend
from ..widgets import button, check, combo, note, pick, row, small, tick, tip
from .base import Shown, Tab

FORMATS = (("png16", "PNG, 16 bit", "Nothing lost; most programs open it."),
           ("tif16", "TIFF, 16 bit", "Nothing lost; for Photoshop, WinJUPOS and others."),
           ("jpg", "JPEG", "Small, for forums and mail. Loses a little."),
           ("fits32", "FITS, 32 bit", "For astronomy programs."))
NOT_IN_NAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]')  # (Windows; a file goes from one computer to another)


class SaveTab(Tab):
    title = "Save"
    tab_tip = "Write the finished picture, and everything that is needed to open it again and change it."

    def build(self) -> None:
        s = self.settings
        c = self.card("Picture formats")
        self.formats = {}
        for key, text, t in FORMATS:
            if key in backend.picture_formats():
                w = self.formats[key] = check(text, t, key in s.formats, lambda _on: self._formats())
                c.add(w)
        self.named = check("Also with names, grid and scale (PNG)",
                           "A second picture of the Moon, with what is chosen on the Colour tab written into it: names of "
                           "craters, latitude and longitude, the scale in km.", s.save_named, self._named)
        c.add(self.named)
        c = self.card("Project and stack")
        self.keep_project = check("Project: the stack and all settings (.stacker)",
                                  "The stack, its two halves and all settings in one file. Open it here again and change what "
                                  "you like, without the recording.", True, lambda on: self._beside("project", on))
        self.keep_stack = check("Unsharpened stack (TIFF, 16 bit)", "Linear, for other programs.", s.keep == "stacks",
                                lambda on: self._beside("stack", on))
        c.add(self.keep_project)
        c.add(self.keep_stack)

        c = self.card("Name and folder")
        self.name = tip(QLineEdit(), "The name of the files. A file that is there already is never replaced: the new one gets "
                                     "a number. A character that no file's name can have becomes a “-”.")
        c.field("Name", self.name)
        self.winjupos_b = button("Use WinJUPOS name", "Date and time in the way WinJUPOS reads them from the name.",
                                 self._winjupos)
        c.field("", row(self.winjupos_b, None))
        self.where = combo((("Beside the recordings, in “stacked”", "beside"), ("In another folder …", "folder")),
                           "Where the files are written.", self._where)
        c.field("Folder", self.where)
        self.folder = small()
        self.folder.cut = Qt.TextElideMode.ElideMiddle
        c.add(self.folder)
        self.at_once = check("Save automatically after stacking",
                             "“Stack recording” then writes the files as soon as the picture is ready, in the formats that are "
                             "ticked above. The second picture of the Moon, with names, is written by “Save” alone. Later "
                             "changes are saved here, under a new name.", s.save_at_once, lambda on: setattr(s, "save_at_once", on))
        c.add(self.at_once)

        c = self.card("Save")
        self.save_b = button("Save", "Write the files.\nKey: Ctrl + S", self.save, main=True)
        self.open_b = button("Open the folder", "Show the folder with the results.", self._open)
        c.add(self.save_b, self.open_b, None)
        self.state = note()
        c.add(self.state)
        self._for = ""  # the piece whose name stands in the field

    def _formats(self) -> None:
        self.settings.formats = [k for k, w in self.formats.items() if w.isChecked()]
        self.refresh()

    def _beside(self, what: str, on: bool) -> None:
        self.session.beside[what] = on
        self.refresh()

    def _named(self, on: bool) -> None:
        s = self.settings
        s.save_named = on
        if on and not self.win.on_moon.wanted():
            s.moon_names = s.moon_km = True
        self.refresh()
        self.win.refresh_marks()

    def _where(self, v: str) -> None:
        if v == "folder":
            folder = self.win.ask_folder("Where shall the results go?", self.settings.results_folder)
            if not folder:
                pick(self.where, self.settings.results)
                return
            self.settings.results_folder = folder
        self.settings.results = v
        self.refresh()

    def _winjupos(self) -> None:
        p = self.piece
        if p is not None:
            self.name.setText(backend.winjupos_name(p.object, p.time) or self.name.text())

    def _open(self) -> None:
        folder = self._folder()
        if folder is not None:
            self.win.open_folder(folder)

    def _folder(self):
        p = self.piece
        return backend.results_folder(p.sources[0], self.settings, self.session.night) if p is not None and p.sources else None

    def save(self) -> None:
        p = self.piece
        if p is None or p.stack is None:
            self.win.say("There is nothing to save yet: stack the recording first")
            return
        keep = self.session.keep()
        if not keep:
            self.win.say("Choose what to save first")
            return
        self.name.setText(NOT_IN_NAMES.sub("-", self.name.text()).strip(" ."))
        self.session.save(p, None, self.name.text(), keep, lambda _files: self.refresh())

    def refresh(self) -> None:
        p, s = self.piece, self.settings
        if p is not None and self._for != p.key:
            self._for = p.key
            self.name.setText(p.file_name)
        elif p is None:
            self._for = ""
            self.name.clear()
        moon = p is not None and p.object == "moon"
        self.named.setVisible(moon)
        for w, on in ((self.named, s.save_named), (self.at_once, s.save_at_once), (self.keep_stack, "stack" in self.session.keep())):
            tick(w, on)  # (it can be said on the Batch tab and in the settings too)
        if moon and s.save_named:
            self.session.find_on_moon()
        pick(self.where, s.results)
        folder = self._folder()
        self.folder.setText(str(folder) if folder is not None else "")
        ready = p is not None and p.stack is not None
        self.save_b.setEnabled(ready and not self.session.work.busy("save"))
        self.open_b.setEnabled(folder is not None and folder.is_dir())
        self.winjupos_b.setEnabled(p is not None and p.time is not None)
        files = self.session.written(p) if p is not None else []
        if ready and p.unsaved:
            self.state.setText("Not saved yet with these settings.")
        elif files:
            self.state.setText('<span style="color:#7ccf80">✓</span> Saved: ' + "<br>".join(html.escape(f.name) for f in files))
        elif not ready:
            self.state.setText("Stack the recording first.")
        elif p.project is not None or p.finished_files:
            self.state.setText("Saved. A changed picture gets a new name; the older one stays.")
        else:
            self.state.setText("Saved.")

    def picture(self) -> Shown:
        s = super().picture()
        s.before = None
        return s


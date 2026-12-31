"""The main window: the toolbar, the picture, the night on its timeline, the messages, and the tabs. It puts the parts
together; what is known and done is in session.py, and every tab says itself what it shows."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from planetary_imager.gui import collector, theme
from planetary_imager.gui.night import Dimmer, Night
from planetary_imager.gui.tab_rows import TabRows
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMenu, QMessageBox,
    QPlainTextEdit, QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QToolBar, QToolButton, QVBoxLayout, QWidget,
)

from .. import report, update
from . import backend
from .again_dialog import AgainDialog
from .batch_view import BatchView
from .choose import ChooseView
from .collimation import CollimationWindow
from .help_dialog import HelpDialog
from .impact import ImpactWindow
from .live import Live
from .moon import OnTheMoon
from .object_view import ObjectView
from .one_by_one import OneByOne
from .picture import AXIS, Marks, PictureBar, PictureView
from .player import FrameBar, Player
from .progress import Line, ProgressLine
from .report_dialog import ReportDialog
from .session import Piece, Session
from .settings import Settings
from .settings_dialog import SettingsDialog
from .shortcuts import Shortcuts
from .start_view import StartView
from .tabs.align import AlignTab
from .tabs.animate import AnimateTab
from .tabs.base import Shown, Tab
from .tabs.batch import BatchTab
from .tabs.colour import ColourTab
from .tabs.derotate import DerotateTab
from .tabs.mosaic import MosaicTab
from .tabs.quality import QualityTab
from .tabs.save import SaveTab
from .tabs.sharpen import SharpenTab
from .tabs.stack import StackTab
from .timeline import Block, Made, Timeline
from .viewer import Viewer
from .widgets import button, combo, copy_tips_to_labels, elided_path, style, tip, wheel_scrolls_only, wide_list
from .work import Task, Work

log = logging.getLogger(__name__)
messages = logging.getLogger("planetary_stacker.messages")  # (the message list, in the log file too)

MEASURE_AFTER_MS = 700  # a recording is measured by itself when it stayed in the picture for so long
THUMB_PX = 96
THUMBS_AT_ONCE = 6
SOUND_AFTER_S = 30.0
# said behind the number of frames
ORDERS = {"sharp": ", sharpest first", "crossed": " with a jump of light", "lit": " around a possible impact"}
OPEN = "__open__"  # the last entry of the Night list


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        collector.only_on_this_thread()
        self.settings = settings
        backend.use_graphics_card(settings.graphics_card)
        backend.look_for_impacts(settings.look_for_impacts)
        self.setWindowTitle(f"Planetary Stacker {update.version_text()}")
        self.resize(1600, 900)
        self.setAcceptDrops(True)
        self.work = Work(self)
        self.session = Session(settings, self.work, self)
        self.on_moon = OnTheMoon(self)
        self._keep_live = False  # the night is read again: that alone does not leave the live picture
        self.thumbs: dict[str, np.ndarray | None] = {}
        self._thumb_of: dict[str, object] = {}  # what each was made from: None, a frame; the picture's file; a weak reference to it
        self.frame: int | None = None  # the frame in the picture, None: not looking at frames
        self._frame_time = ""  # when it was made
        self._order = "time"  # how the slider goes through the frames: "time" | "sharp" | "crossed" | "lit"
        self._lit_wanted = ""  # the recording whose frames around a possible impact are shown as soon as it is measured
        self._in_order: tuple | None = None  # (what was measured, the order, the frames' numbers in it)
        self._frame_picture: np.ndarray | None = None
        self._frame_stretch = None
        # ((key, the time typed in), the open recording), only touched by the preview thread
        self._rec: tuple[tuple[str, float | None], object] | None = None
        self._result_of = ""  # the recording whose picture is shown as soon as it is stacked
        self._failed = ""  # why the last work failed: in the line until something else is done
        self.patch = -1  # the alignment patch that was clicked
        self._help: HelpDialog | None = None
        self._shown_working: set[str] = set()
        self._closing = False
        self._before_night: tuple[str, str] | None = None  # the object and recording shown when the whole night began
        self._after_saving = None  # what to do once the pictures with changes are saved: close, or open another night

        self._build_left()
        self._build_toolbar()
        self._build_tabs()
        self._build_status()
        self._connect()
        self.shortcuts = Shortcuts(self)
        self.night_b.setChecked(settings.night_mode)
        self._show_night()
        self._tab_changed()

    # -- building ----------------------------------------------------------------------------
    def _build_left(self) -> None:
        s = self.settings
        self.view = PictureView()
        self.view.set_zoom(s.view_zoom)
        self.view.split = min(0.95, max(0.05, s.split_at))
        tip(self.view,
            "The picture.\nMouse wheel: zoom around the pointer, from Fit to 1600 % (100 %: one pixel of the picture is one "
            "of the screen). Drag: move it when it is larger than the window. Double-click: Fit ↔ 100 %.\nDrag the orange "
            "line to compare before and after.")
        self.bar = PictureBar(self.view)
        self.dimmer = Dimmer(self.view, s)
        tip(self.dimmer.slider, "How bright the picture is in night mode. Only on the screen: the files are not changed.")
        tip(self.dimmer.red, "The picture in red too, like the rest: best for your eyes. Only on the screen.")
        self.dimmer.findChild(QLabel).setText("Picture's brightness")
        self.player, self.frames = Player(self.view), FrameBar(self.view)
        self.singles = OneByOne(self)
        self.object_view = ObjectView(self)
        self._viewer: Viewer | None = None
        self._impact: ImpactWindow | None = None
        self._collimation: CollimationWindow | None = None
        self.live = Live(self)
        self.choose_view = ChooseView()
        self.stage = QStackedWidget()
        self.batch_view = BatchView(self.session, lambda key: self.thumbs.get(key))
        self.start = StartView(self.open_folder_dialog, self.open_files_dialog, self.open_paths)
        self.start_page = QScrollArea()  # (it is higher than the room on a small screen)
        self.start_page.setWidgetResizable(True)
        self.start_page.setFrameShape(QFrame.Shape.NoFrame)
        self.start_page.setWidget(self.start)
        for w in (self.view, self.choose_view, self.batch_view, self.start_page):
            self.stage.addWidget(w)
        self.timeline = Timeline()
        self.line = ProgressLine()
        self.log = tip(QPlainTextEdit(), "Messages: what was found, what was made and where it is, and what went wrong.")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        top = QWidget()
        v = QVBoxLayout(top)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.stage, 1)
        v.addWidget(self.timeline)
        v.addWidget(self.line)
        self.left = QSplitter(Qt.Orientation.Vertical)
        self.left.addWidget(top)
        self.left.addWidget(self.log)
        self.left.setStretchFactor(0, 1)
        self.left.setStretchFactor(1, 0)
        self.left.setSizes([820, 62])
        self.left.setCollapsible(0, False)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Night")
        tb.setMovable(False)
        tb.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(tb)
        self.object_box = tip(QComboBox(), "Which object of the night. The timeline shows its recordings only.")
        self.object_box.setMinimumWidth(92)
        self.night_box = tip(QComboBox(), "The night, and the folders you opened before.")
        self.night_box.setMinimumWidth(170)
        self.night_box.setMaximumWidth(260)
        self.night_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.night_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.again_b = button("⟳", "Look into the folder again: recordings that came since then appear.\nKey: F5",
                              self.refresh_night)
        self.again_b.setAccessibleName("Look again")
        self.open_b = QToolButton()
        self.open_b.setText("Open…")
        self.open_b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.open_b.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        tip(self.open_b, "Open a night (a folder), single recordings, a picture made earlier, or a finished stack of another "
                         "program (.tif, .png, .fits). You can also drop them on the "
                         "window.\nKey: Ctrl + O")
        m = QMenu(self.open_b)
        m.addAction("A folder with recordings…", self.open_folder_dialog)
        m.addAction("Recordings, or finished stacks…", self.open_files_dialog)
        self.open_b.setMenu(m)
        self.live_b = button("Live", "Watch the recording that is being made right now: its best frames so far, stacked and "
                                     "sharpened anew every ten seconds, and whether the air gets better.\nOnly while Planetary "
                                     "Imager, or another program that writes SER files, records into the open folder or one "
                                     "below it. Its file is only read, and the recording always comes first.\nKey: L")
        self.live_b.setCheckable(True)
        self.live_b.clicked.connect(self.switch_live)
        self.recipe_box = combo((),
                                "Which settings the stacking and sharpening begin with. “Auto”: those that suit the object. "
                                "Your own are saved with the telescope and camera they are for.", self._recipe_picked)
        self.recipe_box.setMinimumWidth(130)
        self.recipe_box.setMaximumWidth(200)
        self.gear_b = QToolButton()
        self.gear_b.setText("⚙")
        self.gear_b.setAccessibleName("Settings and recipes")
        self.gear_b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.gear_b.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        tip(self.gear_b, "Save the settings as a recipe, say what was recorded, and the program's own settings.")
        self.gear_menu = QMenu(self.gear_b)
        self.gear_menu.aboutToShow.connect(self._fill_gear)
        self.gear_b.setMenu(self.gear_menu)
        self.this_b = button("▶ Stack recording", "Stack and sharpen the recording in the picture (or all that are chosen on "
                                                  "the timeline).\nKey: R", self.run_this)
        self.this_b.setStyleSheet(theme.record_button_stylesheet())
        self.night_run_b = button("▶ Run batch",
                                  "Make everything that is ticked on the Batch tab: pictures, derotated ones, animations, "
                                  "mosaics. What is finished stays; what was made with other settings is made again. "
                                  "When everything is made, it asks whether to sharpen or stack it again.\nKey: W", self.run_night)
        self.night_run_b.setStyleSheet(theme.record_button_stylesheet())
        self.stop_b = button("■ Stop", "Stop the work. What is finished stays.\nKey: Esc", self.stop)
        self.stop_b.setCheckable(True)
        self.stop_b.setChecked(True)
        self.stop_b.setStyleSheet(theme.record_button_stylesheet())
        self.undo_b = button("Undo", "Nothing to undo.", self.undo)
        self.redo_b = button("Redo", "Nothing to redo.", self.redo)
        self.help_b = button("Help", "User guide, how it works, keyboard shortcuts, about the program and its licences."
                                     "\nKey: F1 (the shortcuts)", lambda: self.show_help("User guide"))
        gap, spread = QWidget(), QWidget()
        gap.setFixedWidth(10)
        spread.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        names = [QLabel(f" {t} ") for t in ("Object", "Night", "Recipe")]
        for w in (names[0], self.object_box, names[1], self.night_box, self.again_b, self.open_b,
                  self.live_b, names[2], self.recipe_box, self.gear_b,
                  gap, self.this_b, self.night_run_b):
            tb.addWidget(w)
        self._names = [a for a in tb.actions() if tb.widgetForAction(a) in names]
        self._stop_action = tb.addWidget(self.stop_b)
        self._run_actions = [a for a in tb.actions() if tb.widgetForAction(a) in (self.this_b, self.night_run_b)]
        for w in (spread, self.undo_b, self.redo_b, self.help_b):
            tb.addWidget(w)
        self._redo_action = next(a for a in tb.actions() if tb.widgetForAction(a) is self.redo_b)
        self._stop_action.setVisible(False)
        if (more := tb.findChild(QToolButton, "qt_toolbar_ext_button")) is not None:  # (Qt's own » in a very narrow window)
            tip(more, "Show the buttons that do not fit in the window.")
        for c in (self.object_box, self.night_box):
            wide_list(c)
        self.object_box.activated.connect(self._object_picked)
        self.night_box.activated.connect(self._night_picked)

    def _fit_toolbar(self) -> None:
        """In a narrow window the lists get narrower, then their names go, so that no button falls out at the right."""
        tb = self.night_box.parentWidget()
        lists, names = (self.object_box, self.night_box, self.recipe_box), [tb.widgetForAction(a) for a in self._names]
        every = [w for a in tb.actions() if (w := tb.widgetForAction(a)) not in (None, self.stop_b, *lists, *names)]
        inside = tb.layout().contentsMargins()
        fixed = (sum(max(w.minimumWidth(), w.minimumSizeHint().width()) for w in every) + inside.left() + inside.right()
                 + (len(every) + 6) * tb.layout().spacing())
        named = sum(w.sizeHint().width() for w in names)
        night = max(170, min(self.night_box.maximumWidth(), self.night_box.sizeHint().width()))
        for widths, with_names in (((92, night, 130), True), ((92, 170, 130), True), ((84, 110, 115), True),
                                   ((84, 110, 115), False), ((70, 80, 80), False)):
            if fixed + sum(widths) + named * with_names <= self.width():
                break
        for w, px in zip(lists, widths):
            w.setMinimumWidth(px)
        for a in self._names:
            a.setVisible(with_names)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._fit_toolbar()

    def _build_tabs(self) -> None:
        self.quality, self.align, self.stacking = QualityTab(self), AlignTab(self), StackTab(self)
        self.derotate, self.mosaic = DerotateTab(self), MosaicTab(self)
        self.sharpen, self.colour, self.animate = SharpenTab(self), ColourTab(self), AnimateTab(self)
        self.batch, self.save_tab = BatchTab(self), SaveTab(self)
        rows = ((self.quality, self.align, self.stacking, self.derotate, self.mosaic),
                (self.sharpen, self.colour, self.animate, self.batch, self.save_tab))
        self.pages: list[Tab] = [t for r in rows for t in r]
        self.tabs = TabRows(2, QWidget())
        self._scroll: dict[Tab, QScrollArea] = {}
        for k, r in enumerate(rows):
            for t in r:
                sc = QScrollArea()
                sc.setWidgetResizable(True)
                sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                sc.setWidget(t)
                self._scroll[t] = sc
                self.tabs.setTabToolTip(self.tabs.addTab(sc, t.title, k), t.tab_tip)
                copy_tips_to_labels(t)
                theme.caps_group_titles(t)
                wheel_scrolls_only(t)
        self.tab: Tab = next((t for t in self.pages if t.title == self.settings.tab), self.quality)
        self.tabs.setCurrentWidget(self._scroll[self.tab])
        self.split = QSplitter()
        self.split.addWidget(self.left)
        self.split.addWidget(self.tabs)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setCollapsible(0, False)
        self._side_dragged = False
        self.split.splitterMoved.connect(lambda *_: setattr(self, "_side_dragged", True))
        self.news = NewsBar(self)
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.news)
        v.addWidget(self.split, 1)
        self.setCentralWidget(central)

    def _build_status(self) -> None:
        self.facts = tip(QLabel(""), "The picture in short: the planet's width, the scale, the moment it shows, and what does "
                                     "the work.")
        self.night_b = button("Night mode", "Everything in red, so that your eyes stay used to the dark. The picture keeps its "
                                            "colours, dimmed.\nKey: N")
        self.night_b.setCheckable(True)
        self.report_b = button("Report a problem",
                               "Write to the makers of the program: something wrong, missing or confusing. You see the text "
                               "before anything is sent.", self.report_problem)
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        for w in (self.facts, self.night_b, self.report_b):
            bar.addPermanentWidget(w)
        self.night = Night(self.view)

    def _connect(self) -> None:
        s, t = self.session, self.timeline
        s.night_changed.connect(self._show_night)
        s.current_changed.connect(self._current_changed)
        s.chosen_changed.connect(self._chosen_changed)
        s.measured_changed.connect(self._shown_changed)
        s.stack_changed.connect(self._stack_changed)
        s.picture_changed.connect(self._shown_changed)
        s.settings_changed.connect(self._settings_changed)
        s.states_changed.connect(self._states_changed)
        s.undo_changed.connect(self._show_undo)
        self._show_undo()
        s.told.connect(self.log_line)
        s.plan_changed.connect(self._plan_changed)
        s.film_changed.connect(self._shown_changed)
        s.made_changed.connect(self._show_made)
        s.watched.connect(self.refresh_night)
        s.impact.connect(self.show_impact)
        s.measured_changed.connect(self._lit_measured)
        t.made_picked.connect(self.show_made)
        t.current_changed.connect(self._timeline_picked)
        self.live.changed.connect(self._live_changed)
        t.chosen_changed.connect(s.choose)
        t.activated.connect(lambda key: (self._timeline_picked(key), self.run_this()))
        self.view.key_pressed.connect(lambda k, shift, ctrl: t.step(k, shift, ctrl))
        self.view.zoom_changed.connect(lambda z: setattr(self.settings, "view_zoom", z))
        self.view.split_changed.connect(lambda x: setattr(self.settings, "split_at", x))
        self.view.patch_clicked.connect(self._patch_clicked)
        self.view.tile_clicked.connect(self._tile_clicked)
        self.tabs._stack.currentChanged.connect(lambda _: self._tab_changed())
        self.player.shown.connect(self._film_picture)
        self.frames.frame_wanted.connect(self._want_place)
        self.frames.closed.connect(self.leave_frames)
        self.batch_view.row_picked.connect(self._batch_object)
        self.batch_view.file_wanted.connect(self.show_finished)
        self.work.changed.connect(self._work_changed)
        self.work.finished.connect(self._work_finished)
        self.night_b.toggled.connect(self._set_night_mode)
        self._measure_soon = QTimer(self)
        self._measure_soon.setSingleShot(True)
        self._measure_soon.setInterval(MEASURE_AFTER_MS)
        self._measure_soon.timeout.connect(self._measure_now)

    # -- messages ---------------------------------------------------------------------------------
    def log_line(self, text: str) -> None:
        messages.info(text)
        self.log.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def say(self, text: str) -> None:
        """A short line on the picture for a moment: what a key has done, or why not."""
        if self.stage.currentWidget() is self.view:
            self.view.say(text)
        else:
            self.statusBar().showMessage(text, 4000)

    # -- opening ------------------------------------------------------------------------------------
    def ask_folder(self, title: str, at: str = "") -> str:
        return QFileDialog.getExistingDirectory(self, title, at or (self.settings.recent[0] if self.settings.recent else ""))

    def open_folder_dialog(self) -> None:
        folder = self.ask_folder("Open a folder with recordings")
        if folder:
            self.open_paths([folder])

    def open_files_dialog(self) -> None:
        at = str(Path(self.settings.recent[0])) if self.settings.recent else ""
        files, _ = QFileDialog.getOpenFileNames(self, "Open recordings, or finished stacks", at,
                                                "Recordings and stacks (*.ser *.avi *.fit *.fits *.fts *.stacker *.npz *.tif "
                                                "*.tiff *.png);;All files (*)")
        if files:
            self.open_paths(files)

    def open_paths(self, paths: list[str]) -> None:
        """A folder (a night, or the single pictures of one recording), recordings, or finished stacks: pictures made earlier
        (.stacker), and those of other programs (.tif, .png, .fits)."""
        paths = [str(Path(p)) for p in paths]
        made = backend.finished_stacks(paths)
        rest = [p for p in paths if p not in made]
        folders = [p for p in rest if Path(p).is_dir()]
        if folders:
            rest = folders[:1]  # (one night at a time)
        if rest and rest != self.session.opened:
            if lost := self.session.lost_when_closed():
                if not self.ask_open(lost[0].title):
                    return
                for t in lost:
                    self.work.stop(t.key)
            if not self._settle_unsaved(lambda: self.open_paths(paths)):
                return
        self.live.stop()
        self._failed = ""  # (what was opened before is no longer what the line is about)
        self._show_line()
        if rest:
            self._read_night(rest)
        for p in made:
            self._open_stack(Path(p))
        if sum(Path(p).suffix.lower() not in backend.STACKS for p in made) > 1:
            self.log_line("Each of these pictures is opened as a finished stack. If they are the frames of one recording, open "
                          "the folder with the single pictures instead")

    def _read_night(self, paths: list[str], again: bool = False, finished: Path | None = None) -> None:
        """again: the same as before, for what is new in it. finished: a recording that has just been made, to turn to."""
        settings, previous = self.settings, self.session.night if again else None

        def done(night) -> None:
            if not night.recordings:
                if self.live.on:  # (the first one is being made)
                    return
                if night.now:
                    self.log_line(f"{night.now[0].name} is being recorded now. Press Live to watch it")
                    return
                self.log_line(f"⚠ There are no recordings (SER, AVI, or a folder of single pictures) in {paths[0]}")
                not_opened()
                return
            if not again:
                self.leave_frames()
                readable = any(not backend.lost(i) or i.frames for i in night.recordings)
                if (Path(paths[0]).is_dir() or len(paths) == 1) and readable:  # (not a file that cannot be read)
                    settings.opened(paths[0])
            old = len(self.session.pieces)
            self._keep_live = True
            try:
                self.session.set_night(night, paths)
                if finished is not None and str(finished) in self.session.pieces:
                    self.session.find(finished)
                elif not self.session.current and self.session.order:
                    self.session.show(self.session.order[0])
            finally:
                self._keep_live = False
            n = len(night.recordings)
            if not again:
                self.log_line(f"{Path(paths[0]).name if len(paths) == 1 else 'Files'}: {n} recording{'s' if n > 1 else ''}, "
                              f"{night.size / 1e9:.1f} GB")
                if unknown := sum(not i.object and not i.meta.get_value("target") for i in night.recordings):
                    of_them = f" for {unknown} of them" if 1 < n != unknown else ""
                    self.log_line(f"What was recorded is not known{of_them}: choose it in the menu behind ⚙, “This is …”")
                bad = [(i.path.name, p) for i in night.recordings for p in i.problems if p.kind == "broken"]
                if len(bad) == 1:
                    self.log_line(f"⚠ {bad[0][0]} cannot be used. {bad[0][1]}")
                elif bad:
                    names = ", ".join(name for name, _ in bad[:4]) + (" ..." if len(bad) > 4 else "")
                    self.log_line(f"⚠ {len(bad)} recordings cannot be used: {names}. The Batch tab says why")
            elif n > old:
                self.log_line(f"{n - old} new")
            for t in night.notes:
                self.log_line(t)
            for path in night.now if not self.live.on else ():
                self.log_line(f"{path.name} is being recorded now: press Live to watch it, or ⟳ (F5) when it is finished")

        def not_opened() -> None:
            """Say it where the user looks: the line, not only the list of messages."""
            if not again:
                self._failed = f"Opening {Path(paths[0]).name}"
                self._show_line()

        def failed(text: str) -> None:
            self.log_line("⚠ " + text)
            not_opened()

        self.work.preview("scan", lambda job: backend.scan(paths, job, settings, previous), done, failed,
                          title="Reading the night")

    # -- the recording that is being made ---------------------------------------------------------------
    def switch_live(self, on: bool = True) -> None:
        """The switch “Live”: watch the open folder; without one, ask where the recordings are written."""
        if not on:
            self.live.stop()
            return
        folder = next((Path(p) if Path(p).is_dir() else Path(p).parent for p in self.session.opened), None)
        if folder is None:
            chosen = self.ask_folder("Which folder are the recordings written to?")
            if not chosen:
                self.live_b.setChecked(False)
                return
            folder = Path(chosen)
            self.open_paths([chosen])
        self.sharpen.stop_choosing()
        self.leave_frames(redraw=False)
        self.live.start(folder)

    def _live_changed(self) -> None:
        self.live_b.setChecked(self.live.on)
        self.timeline.show_current("" if self.live.on else self.session.current_key)  # (a click on any block leaves it)
        if self.tab is self.animate:
            self.animate.shown()
        self.redraw()
        self._show_facts()
        self._show_line()
        self._measure_soon.start()  # (not while it was on)

    def live_ended(self, e) -> None:
        """A recording is finished: it gets its place on the timeline, and the live picture waits for the next one."""
        self.log_line(f"{e.recording.stem}: {e.words[0].lower()}{e.words[1:]}" if e.kept else e.words)
        opened = self.session.opened
        if e.kept and (not opened or Path(opened[0]).is_dir()):
            self._read_night(opened or [str(self.live.folder)], again=bool(opened), finished=Path(e.recording))

    def _timeline_picked(self, key: str) -> None:
        self._before_night = None  # (the user's own choice stays at the end of the night)
        self.live.stop()
        self.session.show(key)

    def refresh_night(self) -> None:
        if self.session.opened:
            self._read_night(self.session.opened, again=True)
        else:
            self.open_folder_dialog()

    def _open_stack(self, path: Path) -> None:
        there = self.session.pieces.get(str(path))
        if there is not None and (there.unsaved or path.suffix.lower() == backend.PROJECT):
            # (a second time: what was changed stays. A picture of another program may have been written anew)
            self.session.show(there.key)
            self.log_line(f"{path.name} is open already")
            return

        def run(_job):
            stack, recipe, head = backend.open_stack(path)
            return stack, recipe, head

        def done(got) -> None:
            stack, recipe, head = got
            folder = path.parent.parent if path.parent.name == "stacked" else path.parent
            kind = backend.made_kind(head, path)
            sources = [p for p in (folder / n for n in head.get("sources", [])) if p.exists() or kind in backend.SEVERAL]
            p = self.session.add_extra(str(path), path.stem, stack, kind if kind in ("derotated", "mosaic") else "stack",
                                       sources, recipe.object if recipe is not None else None,
                                       recipe.finish if recipe is not None else None)
            p.project, p.sources, p.stem = path, p.sources or [path], path.stem  # (its own name, spaces and all)
            p.saved_finish = recipe.finish if recipe is not None else None
            if recipe is not None and backend.night_look(head):
                p.given, p.night_look = recipe.finish, True
            if self.stage.currentWidget() is self.start_page:
                self._tab_changed()
            if self.session.current_key == p.key:  # (read again)
                self.session.current_key = ""
            self.session.show(p.key)
            self.log_line(f"{path.name} opened: it can be changed and saved under a new name")
            if path.suffix.lower() != backend.PROJECT:
                p.notes = list(head.get("notes", []))
                for n in p.notes:
                    self.log_line(n)

        self.work.preview(f"open stack {path}", run, done, lambda text: self.log_line("⚠ " + text),
                          title=f"Opening {path.name}")

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        self.open_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def open_folder(self, folder: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # -- the toolbar's lists ----------------------------------------------------------------------------
    def _show_night(self) -> None:
        s = self.session
        night = s.night
        self.object_box.clear()
        for key in s.objects():
            self.object_box.addItem(backend.body_name(key) or key, key)
        if len(s.objects()) != 1:
            self.object_box.insertItem(0, "All" if s.objects() else "–", "")
        self.object_box.setCurrentIndex(max(0, self.object_box.findData(s.object)))
        box = self.night_box
        box.clear()
        if night is not None:
            for k, span in enumerate(night.nights):
                n = sum(i.light for i in span.items)
                box.addItem(f"{span.title} · {n} recording{'s' if n != 1 else ''}", k)
            if not night.nights:
                box.addItem(Path(night.folder).name or str(night.folder), 0)
            box.setCurrentIndex(max(0, box.findData(s.span)))
        else:
            box.addItem("No night is open", None)
        recent = [p for p in self.settings.recent if p not in s.opened]
        if recent:
            box.insertSeparator(box.count())
            for p in recent[:8]:
                box.addItem(elided_path(p), p)
                box.setItemData(box.count() - 1, p, Qt.ItemDataRole.ToolTipRole)
        box.insertSeparator(box.count())
        box.addItem("Open another folder…", OPEN)
        self.again_b.setEnabled(night is not None)
        self._fill_timeline()
        self._load_thumbs()
        self._fill_recipes()
        self._buttons()
        if night is None and s.current is None:
            self.start.fill(self.settings.recent)
        if s.current_key not in s.order and s.order and s.current is not None and s.current.kind == "recording":
            s.show(s.order[0])
        if night is not None:
            if self.stage.currentWidget() is self.start_page:
                self._tab_changed()
            s.plan_again()
        self._refresh_tab()

    def _object_picked(self, i: int) -> None:
        self._before_night = None
        self.session.pick_object(self.object_box.itemData(i) or "")

    def _batch_object(self, key: str) -> None:
        if not self.batch_view._follow:  # (a row picked by the user, not the table following the work)
            self._before_night = None
        if key and key in self.session.objects() and len(self.session.objects()) > 1:
            self.session.pick_object(key)

    def _night_picked(self, i: int) -> None:
        self._before_night = None
        d = self.night_box.itemData(i)
        if d == OPEN:
            self._show_night()
            self.open_folder_dialog()
        elif isinstance(d, str):
            self.open_paths([d])
        elif d is not None:
            self.session.pick_span(d)

    def _fill_recipes(self) -> None:
        p, box = self.session.current, self.recipe_box
        box.blockSignals(True)
        box.clear()
        if self.tab is self.batch and len(self.session.objects()) > 1:
            box.addItem("Each object's own", None)
        elif p is None:
            box.addItem("Auto", None)
        else:
            best = self.session.recipe_of(p)
            name = best.name if best is not None else "Auto"
            box.addItem(f"{name} (auto)" if best is None or best.built_in else name, ("best", ""))
            own = self.session.recipes()
            for r in own.all() if own is not None else []:
                if best is None or r.name != best.name:
                    box.addItem(r.name, ("own", r.name))
            for r in backend.built_in_recipes(p.object):
                if best is None or not best.built_in or r.name != best.name:
                    box.addItem(r.name, ("built in", r.name))
            if best is not None and not self._like(p, best):
                now = next((k for k in range(1, box.count()) if box.itemData(k)[1] == p.recipe_name), -1)
                if p.night_look and p.given is not None and p.finish_settings == p.given:
                    box.addItem("Set by the batch", ("night", ""))  # (found by the batch, typed by nobody)
                    now = box.count() - 1
                elif p.recipe_name == self.session.AI_NAME:
                    box.addItem(p.recipe_name, ("ai", ""))
                    now = box.count() - 1
                elif now < 0:
                    box.addItem("By hand", ("hand", ""))
                    now = box.count() - 1
                box.setCurrentIndex(now)
        box.setEnabled(p is not None)
        box.blockSignals(False)

    @staticmethod
    def _like(p: Piece, r) -> bool:
        if p.kind != "recording":  # (made from others: only its look can be set)
            return p.finish_settings == r.finish
        return p.stack_settings == r.stack and p.finish_settings == r.finish

    def _recipe_picked(self, d) -> None:
        p = self.session.current
        if p is None or d is None or d[0] in ("hand", "night", "ai"):
            return
        r = (self.session.recipe_of(p) if d[0] == "best" else self.session.recipes().get(d[1]) if d[0] == "own" else
             next((s for s in backend.built_in_recipes(p.object) if s.name == d[1]), None))
        if r is not None:
            # (of what is made already only the look can be set)
            stack = dict(r.stack.__dict__) if p.kind == "recording" else None
            p.given = r.finish
            self.session.change("Recipe", stack=stack, finish=dict(r.finish.__dict__), recipe_name=d[1])

    def ask_ai(self) -> None:
        """The key A: as the button on the Sharpen tab, which comes up to show what was set."""
        p = self.session.current
        if why := backend.ai_cannot(p.stack if p is not None else None):
            self.say(f"The AI: {why[0].lower() + why[1:] if why.startswith('Stack') else why}")
            return
        if self.tab not in (self.sharpen, self.colour):
            self.show_tab(self.sharpen)
        self.session.ask_ai()

    def _fill_gear(self) -> None:
        m, p = self.gear_menu, self.session.current
        m.clear()
        m.addAction("Save these settings as a recipe…", self.save_recipe).setEnabled(p is not None)
        m.addAction("Back to the automatic settings", lambda: self._recipe_picked(("best", ""))).setEnabled(p is not None)
        store = self.session.recipes()
        mine = store.all() if store is not None else []
        if mine:
            sub = m.addMenu("Delete a recipe")
            for r in mine:
                sub.addAction(r.name, lambda n=r.name: self._delete_recipe(n))
        m.addSeparator()
        sub = m.addMenu("This is …")
        sub.setEnabled(p is not None)
        from planetary_imager.bodies.catalog import BODIES, ORDER

        for key in ORDER:
            a = sub.addAction(BODIES[key].name, lambda k=key: self._set_object(k))
            a.setCheckable(True)
            a.setChecked(p is not None and p.object == key)
        m.addAction("The time it was recorded…", self.ask_time).setEnabled(p is not None and p.kind == "recording")
        m.addAction("Check the collimation…", self.show_collimation).setEnabled(p is not None and p.kind == "recording")
        m.addSeparator()
        m.addAction("Settings…", self.show_settings)

    def _set_object(self, key: str) -> None:
        some = self.session.chosen_pieces() or ([self.session.current] if self.session.current else [])
        self.session.set_object(some, key)
        self._fill_recipes()
        self.redraw()

    def ask_time(self) -> None:
        """Another time than the file says, for the recording in the picture; the others that are chosen move with it."""
        p = self.session.current
        if p is None or p.kind != "recording":
            return
        now = f"{datetime.fromtimestamp(p.time, timezone.utc):%Y-%m-%d %H:%M:%S}" if p.time is not None else ""
        others = [q for q in self.session.chosen_pieces() if q is not p and q.kind == "recording"]
        text, ok = QInputDialog.getText(self, "The time it was recorded",
                                        f"The middle of {p.title}, in UTC. It matters for turning a planet to one moment."
                                        + (f"\nThe {len(others)} other chosen ones move with it." if others else ""), text=now)
        if ok and text.strip() and text.strip() != now:
            self.set_time([p, *others], text)

    def set_time(self, pieces: list[Piece], text: str) -> None:
        try:
            t = backend.read_time(text, pieces[0].time)
        except backend.PlainError as e:
            self.log_line(f"⚠ {e}")
            return
        self.session.set_time(pieces, t)
        said = f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d %H:%M:%S} UTC"
        self.log_line(f"{pieces[0].title}: recorded at {said}, as you say")
        if self.frame is not None:  # (its time stands on the slider)
            self._want_frame(self.frame)
        self.redraw()

    def _delete_recipe(self, name: str) -> None:
        try:
            gone = self.session.recipes().delete(name)
            self.log_line(f"The recipe “{name}” is deleted" if gone else f"The recipe “{name}” was not there any more")
        except OSError as e:
            self.log_line(f"⚠ The recipe “{name}” could not be deleted: {e.strerror or e}")
        self._fill_recipes()

    def _recipe_name(self) -> str:
        p = self.session.current
        parts = [backend.body_name(p.object) or "My settings", p.meta.get_value("telescope"), p.meta.get_value("camera")]
        return ", ".join(str(x) for x in parts if x)

    def save_recipe(self) -> None:
        if self.session.current is None:
            return
        name, ok = QInputDialog.getText(self, "Save as a recipe",
                                        "These settings are used from now on for this object with this telescope and "
                                        "camera.\nName:",
                                        text=self._recipe_name())
        if ok and name.strip():
            self.remember_recipe(name.strip())

    def remember_recipe(self, name: str = "") -> None:
        p, store = self.session.current, self.session.recipes()
        if p is None or store is None:
            return
        name = name or self._recipe_name()
        r = backend.make_recipe(backend.recipe_key(p.object, p.meta, p.title), p.stack_settings, p.finish_settings, name)
        r.telescope, r.camera = p.meta.get_value("telescope"), p.meta.get_value("camera")
        try:
            store.save(r)
        except OSError as e:
            self.log_line(f"⚠ The recipe could not be saved: {e.strerror or e}")
            return
        p.recipe_name = name
        self.log_line(f"Saved as the recipe “{name}”")
        self._fill_recipes()

    def show_settings(self) -> None:
        d = SettingsDialog(self, self.settings)
        if d.exec():
            self.settings.save()
            backend.use_graphics_card(self.settings.graphics_card)
            backend.look_for_impacts(self.settings.look_for_impacts)
            self.object_view.show_for(self._sky())
            self._refresh_tab()
            if self.session.opened:
                self.refresh_night()

    # -- the timeline ------------------------------------------------------------------------------------
    def _fill_timeline(self) -> None:
        s = self.session
        blocks, last = [], None
        for key in s.order:
            p = s.pieces[key]
            i = p.info
            start = i.start if i.start is not None else i.mid
            timed = start is not None
            if not timed:  # (no clock: one after the other)
                start = (last + 60.0) if last is not None else 0.0
            end = i.end if i.end is not None else start + 30.0
            last = end
            m = i.meta.get_value
            lines = [f"{i.frames:,} frames" + (f", {i.seconds:.0f} s" if i.seconds else ""),
                     ", ".join(str(x) for x in (backend.body_name(i.object) or i.target, i.filter, f"{m('exposure_ms'):.3g} ms"
                                                if m("exposure_ms") else "") if x)]
            when = datetime.fromtimestamp(start, timezone.utc).strftime("%H:%M:%S UTC · ") if timed else ""
            blocks.append(Block(key, start, max(end, start + 1.0), i.seeing, i.height, s.state_of(key), backend.serious(i),
                                when + p.title,
                                tuple(x for x in lines if x), self._thumb(key)))
        self.timeline.timed = any(s.pieces[k].info.start is not None or s.pieces[k].info.mid is not None for k in s.order)
        self.timeline.set_blocks(blocks)
        self.timeline.show_chosen(s.chosen)
        self.timeline.show_current("" if self.live.on else s.current_key)
        self._show_made()
        self._show_note()

    def _show_made(self) -> None:
        """The bars above the recordings: what was made from several of them."""
        if self.tab is self.animate:
            self.session.look_for_film()
        s = self.session
        self.timeline.set_made([Made(t.key, t.first, t.last, t.kind, t.title, t.lines) for t in s.made_things()],
                               "" if self.live.on or s.current is None or s.current.kind == "recording" else s.current_key)

    def show_made(self, key: str) -> None:
        """A picture made from several recordings into the picture (opened from its file when it is not here yet); a film
        plays on the Animate tab."""
        s = self.session
        thing = next((t for t in s.made_things() if t.key == key), None)
        if thing is None:
            return
        self.live.stop()
        if key in s.pieces:
            s.show(key)
        elif thing.kind == "film":
            self._play_film(thing)
        elif thing.file is not None:
            self._open_stack(thing.file)

    def _play_film(self, thing) -> None:
        s = self.session
        if s.current_key not in thing.keys:
            s.show(thing.keys[0])
        if s.film is None or s.film.opened is not None:
            s.open_film(thing.file)
        elif thing.file not in s.film.saved:  # (one that was put together here is on the tab: it stays)
            self.show_finished(str(thing.file))
            return
        self.show_tab(self.animate)

    def show_finished(self, file: str) -> None:
        """A finished item of the whole night was clicked: it is shown in a window of its own, where one can go through all
        that are finished."""
        items = [(o.file, o.text) for o in self.batch_view.finished.items]
        if file not in (f for f, _ in items):
            items = [(file, "animation" if backend.is_film(Path(file)) else "picture")]
        if self._viewer is None:
            self._viewer = Viewer(self)
        self._viewer.look_at(items, file)

    def show_impact(self, p, events, again: bool = False) -> None:
        """Something may have hit the planet: the window with the animation comes up."""
        if self._closing:
            return
        if self._impact is None:
            self._impact = ImpactWindow(self)
        self._impact.tell(p, events, again)

    def show_collimation(self) -> None:
        """Whether the telescope is in collimation, from the recording in the picture."""
        if self._collimation is None:
            self._collimation = CollimationWindow(self)
        self._collimation.open()

    def show_impact_frames(self, key: str) -> None:
        """The frames around the possible impacts of this recording, on the Quality tab. It is measured first if need be."""
        s = self.session
        if key not in s.pieces:  # (its folder is not open any more)
            return
        if s.current_key != key:
            s.show(key)
        self.show_tab(self.quality)
        p = s.current
        if p is None:
            return
        if p.measured is None:
            self._lit_wanted = key
            self.say("The frames are measured first")
            s.measure(p)
            return
        self.look_through("lit")

    def _lit_measured(self) -> None:
        p = self.session.current
        if p is not None and p.key == self._lit_wanted and p.measured is not None:
            self._lit_wanted = ""
            if p.measured.lit and self.tab is self.quality:
                self.look_through("lit")

    @staticmethod
    def project_of(path: Path) -> Path | None:
        """The stack that a finished picture was made of, when it lies beside it. That of a piece lies beside its folder."""
        beside = [path.with_suffix(backend.PROJECT), path.with_name(path.name.split(".")[0] + backend.PROJECT)]
        if backend.piece_number(path) is not None:
            beside = [path.parent.with_name(path.parent.name.rpartition(backend.PIECES)[0] + backend.PROJECT)]
        return next((p for p in beside if p.is_file()), None) if path.suffix.lower() in (".png", ".tif", ".tiff", ".jpg") else None

    def work_on(self, path: Path) -> None:
        """A finished picture, to change it on the Sharpen tab; the piece of a recording, on the Derotate tab; an animation, on
        the Animate tab."""
        project = self.project_of(path)
        if project is None:
            thing = next((t for t in self.session.made_things() if t.file == path), None)
            if thing is not None and thing.keys:
                self._play_film(thing)
            return
        key = next((k for k, p in self.session.pieces.items() if project in p.finished_files or p.project == project), "")
        piece = backend.piece_number(path)
        if piece is not None:
            self.singles.show_when_open(project, piece)
            self.show_tab(self.derotate)
        elif self.tab is self.batch:
            self.show_tab(self.sharpen)  # (the Batch tab has its table where the picture is)
        if key:
            self.session.show(key)
            self.singles.show_bar()  # (it may be there already)
        else:
            self._open_stack(project)

    def _show_note(self) -> None:
        s = self.session
        n = len(s.order)
        done = sum(s.state_of(k) in ("done", "old") for k in s.order)
        self.timeline.note = f"{len(s.chosen)} chosen" if len(s.chosen) > 1 else f"{done} of {n} done" if n else ""

    def _states_changed(self) -> None:
        s = self.session
        for b in self.timeline.blocks:
            if b.key in s.pieces:
                b.state = s.state_of(b.key)
                b.problem = backend.serious(s.pieces[b.key].info) or s.pieces[b.key].error
                b.thumb = self._thumb(b.key)
        self._show_note()
        self.timeline.refresh()
        self._load_thumbs()
        self._shown_working = set(s.working)
        self._show_line()

    def _thumb(self, key: str) -> QImage | None:
        a = self.thumbs.get(key)
        if a is None:
            return None
        a = np.ascontiguousarray(a)
        kind = QImage.Format.Format_Grayscale8 if a.ndim == 2 else QImage.Format.Format_RGB888
        return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], kind).copy()

    def _picture_for_thumb(self, key: str):
        """The finished picture of a recording: that in the memory, or its file. None: there is none, a frame will do."""
        p = self.session.pieces[key]
        if p.after is not None:
            return p.after
        return p.finished_files[-1].with_suffix(".png") if p.finished_files else None

    def _load_thumbs(self) -> None:
        """A small picture of each recording: the finished one, or one of its frames. A few at a time, so that other things get
        their turn."""
        of = {k: self._picture_for_thumb(k) for k in self.session.order}

        def stale(k: str) -> bool:
            was = self._thumb_of.get(k)
            was = was() if isinstance(was, weakref.ref) else was
            return k not in self.thumbs or (of[k] is not was if isinstance(of[k], np.ndarray) or isinstance(was, np.ndarray)
                                            else of[k] != was)

        todo = [k for k in self.session.order if stale(k)][:THUMBS_AT_ONCE]
        if not todo:
            return

        def run(job) -> dict:
            out = {}
            for k, key in enumerate(todo):
                job.step(k / len(todo))
                out[key] = None
                try:
                    done = of[key] if isinstance(of[key], np.ndarray) else read_picture(of[key]) if of[key] else None
                    if done is not None:
                        out[key] = small_square(done, THUMB_PX)
                        continue
                    with backend.open_file(key) as rec:
                        img, _ = backend.frame_picture(rec, rec.n // 2)
                    out[key] = small_square(img, THUMB_PX)
                except Exception as e:  # noqa: BLE001  (a file that cannot be read has no picture; the scan has said why)
                    log.info("%s: %s", key, e)
            return out

        def done(out: dict) -> None:
            self.thumbs.update(out)
            self._thumb_of.update({k: weakref.ref(of[k]) if isinstance(of[k], np.ndarray) else of[k] for k in out})
            for b in self.timeline.blocks:
                if b.key in out:
                    b.thumb = self._thumb(b.key)
            self.timeline.refresh()
            if self.tab is self.batch:
                self.batch_view.refresh()
            self._load_thumbs()

        self.work.preview("thumbs", run, done)

    def _chosen_changed(self) -> None:
        self.timeline.show_chosen(self.session.chosen)
        self._buttons()
        self._refresh_tab()

    # -- the current one ------------------------------------------------------------------------------------
    def _current_changed(self) -> None:
        if not self._keep_live:
            self.live.stop()
        self.sharpen.stop_choosing()  # (the six are of the recording before)
        self.leave_frames(redraw=False)
        self.singles.forget()
        p = self.session.current
        self._failed, self.patch = "", -1
        s = self.session
        if p is not None and p.kind != "recording" and s.object and p.object and p.object != s.object:
            # (a picture of another object, opened from Batch or from a file: the Object box and the timeline go with it)
            s.pick_object(p.object if p.object in s.objects() else "")
        if p is not None and p.kind == "recording" and not self.live.on:
            self.timeline.show_current(p.key)
        else:
            self.timeline.show_current("")
        self._show_made()
        self._fill_recipes()
        self._buttons()
        self._refresh_tab()
        self.redraw()
        self._show_facts()
        self._show_line()
        if p is not None and p.path is not None and p.stack is None and p.peek is None:
            self._peek(p)
        self._measure_soon.start()

    def _peek(self, p: Piece) -> None:
        def run(_job):
            with backend.open_file(p.path) as rec:
                return backend.frame_picture(rec, rec.n // 2)[0]

        def done(img) -> None:
            p.peek = img
            if p is self.session.current:
                self.redraw()

        def failed(text: str) -> None:
            p.error = text
            self.log_line("⚠ " + text)
            self.session.states_changed.emit()
            if p is self.session.current:
                self.redraw()

        self.work.preview("peek", run, done, failed)

    def _measure_now(self) -> None:
        """Measure what is in the picture, and stop measuring what was in it before."""
        p = self.session.current
        for t in self.work.long_tasks():
            if t.key.startswith("measure ") and (p is None or t.key != f"measure {p.key}"):
                self.work.stop(t.key)
        if (self.settings.measure_at_once and not self.live.on and not self.session.running and self.tab is not self.batch
                and p is not None and p.kind == "recording" and p.measured is None and p.stack is None
                and not p.finished_files and not p.error):
            self.session.measure(p, quiet=True)

    def _stack_changed(self) -> None:
        self.singles.forget()
        p = self.session.current
        if p is not None and p.stack is not None and p.key == self._result_of:
            self._result_of = ""
            if self.tab in (self.quality, self.align) and self.frame is None:
                self.show_tab(self.sharpen)  # (these two show the reference with its patches, not the result)
        self._show_facts()
        self._buttons()

    def _shown_changed(self) -> None:
        if self.singles.at is not None:  # (with the settings of now)
            self.singles.want(self.singles.at)
        self._refresh_tab()
        self.redraw()
        self._show_facts()
        self._show_line()

    def _settings_changed(self) -> None:
        self._refresh_tab()
        self._fill_recipes()
        self._show_line()

    def _plan_changed(self) -> None:
        if self.tab is self.batch:
            self.batch_view.refresh()
            self.batch.refresh()
        self._buttons()
        self._show_line()

    def _show_undo(self) -> None:
        for b, what, word, key in ((self.undo_b, self.session.can_undo(), "Undo", "Ctrl + Z"),
                                   (self.redo_b, self.session.can_redo(), "Redo", "Ctrl + Y")):
            b.setEnabled(bool(what))
            tip(b, f"{word}: {what}\nKey: {key}" if what else f"Nothing to {word.lower()}.\nKey: {key}")
        self._redo_action.setVisible(bool(self.session.can_redo()))

    # -- the tabs and the picture ----------------------------------------------------------------------------
    def _tab_changed(self) -> None:
        new = next((t for t, sc in self._scroll.items() if sc is self.tabs.widget(self.tabs.currentIndex())), self.quality)
        if new is not self.tab:
            self.tab.hidden()
            self.leave_frames(redraw=False)
            if not new.one_by_one:
                self.singles.leave(redraw=False)
        self.tab, self.settings.tab = new, new.title
        new.refresh()
        new.shown()
        self._fill_recipes()
        self.redraw()
        self._show_line()

    def show_tab(self, tab: Tab) -> None:
        self.tabs.setCurrentWidget(self._scroll[tab])

    def _refresh_tab(self) -> None:
        self._show_note()
        self.tab.refresh()

    def redraw(self) -> None:
        """Put what the tab wants to show where the picture is, and the object beside it."""
        self._redraw()
        self.object_view.show_for(self._sky())

    def _sky(self) -> backend.Sky | None:
        """What is in the picture: which object, at what time, and which way up. None: no picture, or no body of the sky."""
        p, s = self.session.current, self.settings
        if self.stage.currentWidget() is not self.view or not self.view.has_picture() or not s.object_view:
            return None
        if self.live.on:
            st = self.live.now.stack if self.live.now is not None else None
            return backend.sky_of(self.live.now.object, st.time, st.meta, s, st.outline, st.info) if st is not None else None
        film = self.session.film if self.tab is self.animate else None
        if film is not None and len(film.pictures):
            return backend.sky_of_film(film, min(self.player.i, len(film.pictures) - 1), s)
        if p is None:
            return None
        time, outline, info = p.time, None, {}
        if p.stack is not None:
            outline, info = p.stack.outline, p.stack.info
        if self.frame is not None and p.times is not None and self.frame < len(p.times):
            time = float(p.times[self.frame])
        elif self.frame is None and self.singles.shown is not None:
            time, outline = self.singles.shown.time, self.singles.shown.outline
        return backend.sky_of(p.object, time, p.meta, s, outline, info, p.typed)

    def _redraw(self) -> None:
        nothing = self.session.night is None and self.session.current is None and not self.live.on
        kind = "start" if nothing else self.tab.stage
        self.stage.setCurrentWidget({"picture": self.view, "choose": self.choose_view, "batch": self.batch_view,
                                     "start": self.start_page}[kind])
        self.timeline.setVisible(self.tab.strip and not nothing)
        self.shortcuts.enable(True) if hasattr(self, "shortcuts") else None
        if kind == "batch":
            self.batch_view.refresh()
        if kind != "picture":
            return
        self._show_frame_bar()
        self.singles.show_bar()
        p, view = self.session.current, self.view
        frames = p is not None and p.path is not None and (getattr(p.info, "frames", 0) or 0) > 1
        if (frames or self.singles.of() is not None) and not any(b.isVisibleTo(view) for b in view.bars()):
            self.frames.place()  # (its room is kept: the picture has the same size on the tabs without a slider)
        if self.live.on:
            view.empty_text = self.live.empty_text()
            view.set_picture(self.live.screen, scale=self.live.scale)
            view.set_marks(Marks())
            view.title = self.live.title()
            self.bar.setVisible(view.has_picture())
            self.bar.show_state()
            return
        if self.frame is not None and self._frame_picture is not None:
            view.set_picture(self._frame_picture, scale=p.meta.get_value("scale") if p is not None else None)
            view.set_marks(self._frame_marks(p))
            view.title = self._frame_title(p)
            return
        s: Shown = self.tab.picture()
        view.empty_text = s.empty
        view.set_picture(s.after, s.before, s.names, self._scale_of(p, s))
        view.set_marks(self.tab.marks() if s.after is not None else Marks())
        view.title = s.title if s.title is not None else self._title(p)
        self.bar.setVisible(s.after is not None)
        self.bar.show_state()

    def refresh_marks(self) -> None:
        """Only what is drawn over the picture has changed."""
        if self.stage.currentWidget() is self.view and self.view.has_picture() and self.frame is None and not self.live.on:
            self.view.set_marks(self.tab.marks())

    @staticmethod
    def _scale_of(p: Piece | None, s: Shown) -> float | None:
        if p is None:
            return None
        if p.stack is not None and s.after is not None and s.after.shape[:2] == p.stack.image.shape[:2]:
            return p.stack.scale
        return p.meta.get_value("scale")

    @staticmethod
    def _title(p: Piece | None) -> str:
        """ "Jupiter: 22:15 UTC · CM I 73° II 85° III 69°" """
        if p is None:
            return ""
        name = backend.body_name(p.object) or p.meta.get_value("target") or p.title
        if p.time is None:
            return str(name)
        if p.meta.get_value("time_from") == "file's date":  # (copied files have the date of the copy)
            return f"{name}: {backend.hm(p.time)} UTC, by the file's date"
        return " · ".join(x for x in (f"{name}: {backend.hm(p.time)} UTC", backend.meridians(p.object, p.time)) if x)

    def _patch_clicked(self, i: int) -> None:
        """Show which frames are the best at this patch; a second click on it shows the whole again."""
        m = self.view.marks.patches
        if m is None or not 0 <= i < len(m):
            return
        self.patch = i if i != self.patch else -1
        self.view.marks.chosen_patch = self.patch
        self.view.update()
        self._refresh_tab()
        if self.patch >= 0:
            q = float(m[i, 3])
            self.say(f"Patch {i + 1}: " + ("many sharp frames" if q > 0.66 else "some sharp frames" if q > 0.33
                                           else "few sharp frames")
                     + (". The graph shows its own best frames" if self.tab is self.quality else ""))

    def _tile_clicked(self, key: str) -> None:
        """Look at the recording of a tile alone."""
        if key in self.session.pieces:
            self.session.show(key)

    # -- the frames of a recording ----------------------------------------------------------------------------
    def frame_times(self) -> np.ndarray | None:
        p = self.session.current
        return p.times if p is not None else None

    def frame_order(self) -> str:
        """How the slider goes through the frames of this recording now: by their sharpness only when that is known."""
        return "time" if self._numbers() is None else self._order

    def _numbers(self) -> np.ndarray | None:
        """The frames' numbers in the order of the slider. None: one after the other, as they were recorded."""
        p = self.session.current
        m = p.measured if p is not None else None
        if (self._order == "time" or m is None or len(m.quality) != (getattr(p.info, "frames", 0) or 0)
                or self._order == "crossed" and not m.crossed or self._order == "lit" and not m.lit):
            return None
        if self._in_order is None or self._in_order[0] is not m or self._in_order[1] != self._order:
            some = {"crossed": m.crossed, "lit": m.lit}.get(self._order)
            self._in_order = m, self._order, backend.sharpest_first(m) if some is None else np.array(sorted(some))
        return self._in_order[2]

    def _place(self, i: int) -> int:
        """Where on the slider this frame is."""
        numbers = self._numbers()
        return i if numbers is None else int(np.flatnonzero(numbers == i)[0])

    def look_through(self, order: str) -> None:
        """Go through the frames in this order. It begins with the first one, by the time with the one that is in the picture."""
        self._order = order
        self.show_frame(self.frame if self.frame_order() == "time" else None)
        if self.tab is self.quality:
            self.quality.refresh()

    def show_frame(self, i: int | None) -> None:
        """Look at one frame of the recording. None: the one where the slider stands."""
        p = self.session.current
        if p is None or p.path is None:
            self.say("Choose a recording first")
        elif i is None:
            self._begin_frames(p)
            self._want_place(self.frames.slider.value())
        else:
            numbers = self._numbers()
            if numbers is not None and i not in numbers:  # (it is not one of those that are gone through)
                self._order = "time"
                self.quality.refresh()
            self._want_frame(i)

    def _begin_frames(self, p: Piece) -> int:
        """The slider for the frames of this recording, in their order. How many there are."""
        numbers = self._numbers()
        n = (getattr(p.info, "frames", 0) or 0) if numbers is None else len(numbers)
        self.frames.begin(p.key, n, "" if numbers is None else ORDERS[self._order])
        return n

    def _show_frame_bar(self) -> None:
        """The slider through the frames: while one is in the picture, and on the tabs that have it as soon as the picture is
        that of a recording."""
        p = self.session.current
        n = (getattr(p.info, "frames", 0) or 0) if p is not None and p.path is not None else 0
        on = n > 1 and not self.live.on and (self.frame is not None or self.tab.frames)
        if on:
            self._begin_frames(p)
            if self.frame is None:
                self.frames.rest()
            elif self.frames.resting and self._frame_picture is not None:  # (they were put into another order meanwhile)
                self._tell_frame()
        if on != self.frames.isVisibleTo(self.view):
            self.frames.show_up(on)

    def step_frame(self, d: int) -> None:
        if self.stage.currentWidget() is not self.view:
            return
        if self.singles.here() and not self.tab.frames:
            self.singles.step(d)
        elif not self.tab.frames:
            self.say("The single frames are on the Quality, Align and Stack tabs")
        elif self.frame is None:
            self.show_frame(None)
        else:
            self._want_place(self._place(self.frame) + d)

    def _want_place(self, k: int) -> None:
        """The frame at this place of the slider."""
        numbers = self._numbers()
        self._want_frame(k if numbers is None else int(numbers[min(len(numbers) - 1, max(0, int(k)))]))

    def _tell_frame(self) -> None:
        """Which frame it is, on the slider and in the graphs."""
        k, n, by_time = self._place(self.frame), self.frames.slider.maximum() + 1, self.frame_order() == "time"
        self.frames.set_frame(k, f"{'frame' if by_time else 'no.'} {k + 1:,} of {n:,}{self._frame_time}")
        if self.tab is self.quality:
            self.quality.show_place(self.frame)

    def _frame_marks(self, p: Piece | None) -> Marks:
        """Where something may have flown through this frame, or hit the planet."""
        m = p.measured if p is not None else None
        hit = m is not None and self.frame in m.lit
        at = None if m is None else m.lit[self.frame] if hit else m.crossed.get(self.frame)
        if at is None:
            return Marks()
        x0, y0, x1, y1 = (v - 0.5 for v in at)
        return Marks(seams=[np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])],
                     legend=[("box", AXIS, "Possible impact" if hit else "The light jumped here")])

    def _frame_title(self, p: Piece | None) -> str:
        """ "Frame 53,983 · sharper than 97 % of the frames" """
        about = backend.about_frame(p.measured if p is not None else None, self.frame)
        return f"Frame {self.frame + 1:,}" + (f" · {about}" if about else "")

    def _want_frame(self, i: int) -> None:
        p = self.session.current
        n = getattr(p.info, "frames", 0) if p is not None else 0
        if not n or p.path is None:
            self.say("This recording has no frames that can be read")
            return
        i = min(n - 1, max(0, int(i)))
        self.live.stop()
        if self.frame is None:
            self.player.show_up(False)
            self._frame_stretch = None
        self.frame = i
        self.singles.leave(redraw=False)
        self._show_frame_bar()
        key, path, stretch, mid = p.key, p.path, self._frame_stretch, p.typed.get("mid")

        def run(_job):
            if self._rec is None or self._rec[0] != (key, mid):
                self._close_recording()
                self._rec = ((key, mid), backend.open_file(path))
                if mid is not None:  # (its frames move with it, as when they are measured)
                    backend.part("pipeline", "Opening a recording").tell(self._rec[1], {"mid": (mid, "typed in")})
            rec = self._rec[1]
            img, used = backend.frame_picture(rec, i, stretch)
            t = float(rec.times[i]) if rec.times is not None and i < len(rec.times) else None
            return img, used, t

        def done(got) -> None:
            img, used, t = got
            if self.frame is None or key != self.session.current_key:
                return
            self._frame_picture, self._frame_stretch = img, used
            self._frame_time = f" · {datetime.fromtimestamp(t, timezone.utc):%H:%M:%S.%f}"[:-4] if t else ""
            self._tell_frame()
            self.redraw()

        self.work.preview("frame", run, done, lambda text: self.log_line("⚠ " + text), patience_s=2.0)

    def _close_recording(self) -> None:
        """On the preview thread: let go of the file."""
        if self._rec is not None:
            self._rec[1].close()
            self._rec = None

    def leave_frames(self, redraw: bool = True) -> None:
        if self.frame is None:
            return
        self.frame, self._frame_picture = None, None
        if self._order in ("crossed", "lit"):  # (only a look: the slider has all frames again)
            self._order = "time"
            self._refresh_tab()
        self._show_frame_bar()
        self.quality.show_place(None)
        self.work.preview("frame", lambda _job: self._close_recording())
        if self.tab is self.animate:
            self.animate.shown()
        if redraw:
            self.redraw()

    def _film_picture(self, i: int) -> None:
        film = self.session.film
        if film is not None and self.tab is self.animate and i < len(film.pictures) and not self.live.on:
            self.view.title = film.title(i)
            self.view.set_picture(film.pictures[i])
            self.object_view.show_for(self._sky())

    # -- the work ------------------------------------------------------------------------------------------------
    def run_this(self) -> None:
        if self.session.running:
            self.say("The batch is running")
            return
        some = [p for p in self.session.chosen_pieces() if p.kind == "recording"]
        if not some and self.session.current is not None and self.session.current.path is not None:
            some = [self.session.current]
        if not some:
            made = self.session.current is not None and self.session.current.stack is not None
            self.say("This picture is made already: its recording is not open, so only Sharpen and Colour can change it"
                     if made else "Choose a recording first")
            return
        self.live.stop()
        self.leave_frames()
        self._failed = ""
        if len(some) > 1:  # (what is there already, with these settings, is not made again; all of it when nothing is left)
            some = [p for p in some if self.session.state_of(p.key) != "done"] or some
        self._result_of = self.session.current_key
        self.session.stack_these(some)
        self._work_changed()

    def run_night(self, again: str = "") -> None:
        """again: "sharpen" or "stack": what is finished is made again in this way."""
        s = self.session
        if s.night is None or s.running:
            return
        if not again and backend.all_made(s.plan):  # (nothing is left to do: it can only be made again)
            self.make_again()
            return
        self.leave_frames()
        self._failed = ""
        self.show_tab(self.batch)
        self._before_night = (s.object, s.current_key)
        s.run_night(self._night_ended, again)
        self._work_changed()

    def make_again(self) -> None:
        """Ask whether what is finished and ticked shall be made again, with the time each way takes; then do it."""
        s = self.session
        if s.night is None or s.running:
            return
        self.show_tab(self.batch)

        def known(plans: dict) -> None:
            how = self.ask_again(plans)
            if how:
                self.run_night(how)

        s.plans_again(known)

    def ask_again(self, plans: dict) -> str:
        """ "sharpen" | "stack" | "": not at all. plans: what each way would do (Session.plans_again)."""
        d = AgainDialog(self, plans)
        d.exec()
        return d.choice

    def _night_ended(self, well: bool) -> None:
        before, self._before_night = self._before_night, None
        s = self.session
        if s.nothing_left:  # (it found everything made, which the table did not know yet: no dead end)
            self.log_line("Everything is made already. Press “Run batch” again to sharpen or stack it again")
        if before is not None and s.night is not None and before[0] in ("", *s.objects()):
            # (the timeline followed the work from object to object: back to what the user was looking at)
            s.pick_object(before[0])
            if before[1] in s.pieces:
                s.show(before[1])
            self.batch_view.show_object(s.object or (s.current.object if s.current is not None else "") or "")
        if well and self.settings.shut_down:
            self.shut_down()

    def stop(self) -> None:
        self.work.stop()
        self.stop_b.setChecked(True)
        self.log_line("Stopping. What is finished stays")

    def escape(self) -> None:
        """Esc: the nearest thing that can be left."""
        if self.sharpen.choosing:
            self.sharpen.stop_choosing()
        elif self.frame is not None:
            self.leave_frames()
        elif self.singles.at is not None:
            self.singles.leave()
        elif self.work.now() is not None:
            self.stop()
        else:
            self.live.stop()

    def undo(self) -> None:
        what = self.session.undo()
        self.say(f"Undone: {what}" if what else "Nothing to undo")

    def redo(self) -> None:
        what = self.session.redo()
        self.say(f"Done again: {what}" if what else "Nothing to redo")

    def _buttons(self) -> None:
        # (measuring is not in the way, Esc stops it; but what was asked for may wait behind it)
        now = any(not t.quiet and not t.key.startswith("measure ") for t in self.work.long_tasks())
        for a in self._run_actions:
            a.setVisible(not now)
        self._stop_action.setVisible(now)
        self.stop_b.setChecked(True)
        s = self.session
        self.this_b.setEnabled(bool(s.chosen) or s.current is not None and s.current.path is not None)
        n = len(s.chosen)
        self.this_b.setText(f"▶ Stack {n} recordings" if n > 1 else "▶ Stack recording")
        self._fit_toolbar()
        if self.tab is self.stacking:
            self.stacking.refresh()
        self._show_line()
        self.night_run_b.setEnabled(s.night is not None)

    def _work_changed(self) -> None:
        self._buttons()
        self._show_line()
        if self.session.working != self._shown_working:
            self._states_changed()

    def _work_finished(self, t: Task) -> None:
        if t.quiet or self._closing:
            return
        if t.state == "failed":
            self._failed = t.title
        elif t.state == "stopped" and t.key.startswith("measure "):
            return  # (only because another recording was chosen)
        elif t.state == "stopped" and t.key == "night":
            pass  # (the night says itself where it stopped, and that the next run goes on from there)
        elif t.state == "stopped":
            self.log_line(f"Stopped: {t.title}")
        else:
            self._failed = ""  # (what did not work before is no longer what the line is about)
            if self.settings.end_sound and t.began and time.monotonic() - t.began > SOUND_AFTER_S and self.work.now() is None:
                QApplication.beep()
        self._refresh_tab()
        self._show_line()
        if self.work.now() is None and self._after_saving is not None:
            self._saved_all()

    def _show_line(self) -> None:
        """The line under the timeline."""
        t = self.work.now()
        if t is not None:
            gone, left = time.monotonic() - t.began if t.began else 0.0, t.time_left()
            night = t.key == "night"
            if night and backend.waiting(t.text):  # (watching the folder: no share of anything is done, and no time counts)
                self.line.show_line(Line("working", f"● {t.title}   {t.text}. Stop ends the watching", "", 0.004))
                return
            words = [f"{t.title}  {100 * t.at:.0f} %"]
            if t.text and t.text not in t.title:
                words.append(t.text)
            words.append(f"{clock(left)} left" if left is not None else clock(gone))
            n = self.work.waiting()
            self.line.show_line(Line("working", ("● " if night else "") + "   ".join(words),
                                     f"{n} more waiting" if n else t.right, max(t.at, 0.004)))
            return
        if self.live.on:
            self.line.show_line(Line("off", "Live: the recording that is being made. Click a block on the timeline to leave it"
                                     if self.timeline.blocks else "Live: the recording that is being made"))
            return
        if self._failed:
            self.line.show_line(Line("failed", f"{self._failed}: this did not work. The messages below say why"))
            return
        own = self.tab.progress()
        if own is not None:
            done = own[0].startswith(("Done", "Frames measured")) or self.tab is self.animate
            self.line.show_line(Line("done" if done else "off", *own))
            return
        p = self.session.current
        if p is None:
            self.line.show_line(Line("off", "Open a night to begin" if self.session.night is None
                                     else "Choose a recording on the timeline"))
        elif p.stack is None:
            text = "Opening …" if p.finished_files and not p.error else f"Not stacked yet. Press {self.this_b.text()} (key R)"
            self.line.show_line(Line("off", p.error or text))
        else:
            self.line.show_line(self._done_line(p))

    @staticmethod
    def _done_line(p: Piece) -> Line:
        st, pic = p.stack, p.picture
        what = {"derotated": f"Done: {len(p.sources)} recordings derotated to one moment and stacked",
                "mosaic": f"Done: {len(p.sources)} tiles joined"}.get(p.kind)
        what = what or f"Done: stacked and sharpened from {backend.frames_text(st, p.made_with, p.measured)}"
        right = []
        d = pic.detail_arcsec if pic is not None else None
        if d:
            right.append(f"detail to {d:.2f}″" if st.scale else f"detail to {d:.1f} px")
        if p.look is not None and p.look.clean:
            right.insert(0, f"S/N {p.look.clean:.0f}")
        if (joined := st.info.get("mosaic")) and p.kind == "mosaic":
            right = [f"seams {joined.get('apart_px', 0):.1f} px", f"brightness {100 * joined.get('light_after', 0):.1f} %"]
        if p.old():
            how = "Press ▶ Stack recording (key R) to use them" if p.path is not None else "Its recording is not here to use them"
            return Line("off", f"The settings have changed since it was stacked. {how}", " · ".join(right))
        return Line("done", what, " · ".join(right))

    def _show_facts(self) -> None:
        p = self.session.current
        parts = []
        if p is not None and not self.live.on:
            st = p.stack
            if st is not None and st.outline is not None:
                parts.append(f"{2 * st.outline.radius:.0f} px across")
            scale = st.scale if st is not None else p.meta.get_value("scale")
            if scale:
                parts.append(f"{scale:.4f}″/px")
            if p.time is not None:
                parts.append(f"{datetime.fromtimestamp(p.time, timezone.utc):%H:%M:%S} UTC")
        self.facts.setText(" · ".join(parts))

    # -- night mode, help, report ----------------------------------------------------------------------------------
    def _set_night_mode(self, on: bool) -> None:
        self.settings.night_mode = on
        self.view.night = on
        self.night.set(on)
        self.night_b.setText("Leave night mode" if on else "Night mode")
        self.dimmer.pop_up()
        self.view.update()

    def show_help(self, page: str = "User guide") -> None:
        if self._help is None:
            self._help = HelpDialog(self)
        self._help.open(page)

    def toggle_help(self, page: str) -> None:
        if self._help is not None and self._help.isVisible() and self._help.page() == page:
            self._help.hide()
        else:
            self.show_help(page)

    def report_facts(self) -> list[str]:
        """What helps to find a cause; without the site, the observer and the folders."""
        s, p = self.session, self.session.current
        out = [f"Tab: {self.tab.title}"]
        if s.night is not None:
            out.append(f"Night: {len(s.night.recordings)} recordings, objects: "
                       f"{', '.join(backend.body_name(k) or k for k in s.objects()) or 'none known'}")
        if p is not None and p.info is not None:
            i = p.info
            out.append(f"Recording: {i.shape[1] if i.shape else '?'} x {i.shape[0] if i.shape else '?'}, {i.sensor}, {i.bits} "
                       f"bit, {i.frames} frames, {p.meta.get_value('software') or 'unknown program'}")
        if p is not None and p.stack is not None:
            out.append(f"Stack: {p.stack.image.shape}, {p.stack.frames_used} of {p.stack.frames_total} frames, info "
                       f"{p.stack.info}"[:900])
            out.append(f"Finish: {p.finish_settings}"[:600])
        return out

    def report_problem(self) -> None:
        ReportDialog(self, self.report_facts(), self.log.toPlainText().splitlines()[-25:]).exec()

    def shut_down(self) -> None:
        """After the whole night, if the user wants it: with a minute to say no. Not while pictures have changes that are
        in no file: nobody is there to answer the question about them."""
        if n := len(self.unsaved()):
            self.log_line(f"The computer stays on: {n} picture{' has' if n == 1 else 's have'} changes that are not saved")
            return
        box = QMessageBox(QMessageBox.Icon.Information, "Everything is finished", "The computer shuts down in 60 seconds.",
                          parent=self)
        no = box.addButton("Leave it on", QMessageBox.ButtonRole.RejectRole)
        now = box.addButton("Shut down now", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(no)
        left = [60]
        timer = QTimer(box)

        def tick() -> None:
            left[0] -= 1
            box.setText(f"The computer shuts down in {left[0]} seconds.")
            if left[0] <= 0:
                now.click()

        timer.timeout.connect(tick)
        timer.start(1000)
        box.exec()
        timer.stop()
        if box.clickedButton() is now:
            self.close()
            subprocess.Popen(["shutdown", "/s", "/t", "5"] if sys.platform == "win32" else ["shutdown", "-h", "now"],
                             env=os.environ)  # noqa: S603, S607

    # -- the window itself -----------------------------------------------------------------------------------------------
    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            QTimer.singleShot(0, self._fit_side)

    def _fit_side(self) -> None:
        """The side pane just wide enough for the tabs and every page."""
        if self._side_dragged:
            return
        bar = self._scroll[self.quality].verticalScrollBar().sizeHint().width()
        need = max(self.tabs.head_width(), min(470, round(0.3 * self.width())),
                   max(t.minimumSizeHint().width() for t in self.pages) + bar + 4)
        total = sum(self.split.sizes())
        need = self.settings.side_width if self.settings.side_width else min(need, total - 400)
        self.split.setSizes([total - need, need])

    def focusNextPrevChild(self, forward: bool) -> bool:  # noqa: N802
        """A button that is greyed or hidden while it has the keyboard hands it to the picture, not to the next control
        (which would be a tab, and look chosen)."""
        f = self.focusWidget()
        if f is not None and (not f.isEnabled() or not f.isVisibleTo(self)):
            self.view.setFocus(Qt.FocusReason.OtherFocusReason)
            return True
        return super().focusNextPrevChild(forward)

    def unsaved(self) -> list[Piece]:
        """The pictures with changes that are in no file."""
        return [p for p in self.session.pieces.values() if p.unsaved]

    def _settle_unsaved(self, then) -> bool:
        """Before the pictures are let go of (closing, another night): ask about those with changes that are not saved.
        True: go on now. False: not now; after "Save", `then` is called once everything is written."""
        some = self.unsaved()
        if not some or self._closing:
            return True
        answer = self.ask_unsaved(len(some))
        if answer == "discard":
            for p in some:
                p.unsaved = False
            return True
        if answer == "save":
            for p in some:
                self.session.save(p)
            self._after_saving = then
            self._work_changed()
        return False

    def _saved_all(self) -> None:
        """The work is over: go on with what waited for the saving, unless something could not be saved."""
        then, self._after_saving = self._after_saving, None
        if then is None:
            return
        if self.unsaved():
            self.log_line("⚠ Not everything could be saved, so nothing was closed. The messages above say why")
            return
        QTimer.singleShot(0, then)

    def ask_unsaved(self, n: int) -> str:
        """ "save" | "discard" | "cancel" """
        box = QMessageBox(QMessageBox.Icon.Question, "Save the changes?",
                          "1 picture has changes that are not saved." if n == 1 else
                          f"{n} pictures have changes that are not saved.", parent=self)
        box.setInformativeText("Saving writes each of them under a new name; nothing older is replaced.")
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton("Don't save", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        return "save" if box.clickedButton() is save else "discard" if box.clickedButton() is no else "cancel"

    def closeEvent(self, e) -> None:  # noqa: N802
        now = self.work.now()
        if now is not None and not self.ask_close(now.title):
            e.ignore()
            return
        if now is not None and self.unsaved():
            self.work.stop()
        if not self._settle_unsaved(self.close):
            e.ignore()
            return
        self._closing = True
        report.on_error = None
        for w in (self._help, self._viewer, self._impact, self._collimation):
            if w is not None:
                w.close()
        if self._impact is not None:
            self._impact.clean_up()
        self._measure_soon.stop()
        self.player.stop()
        if self._side_dragged:
            self.settings.side_width = self.split.sizes()[1]
        steps = (self.work.close, self._close_recording, self.session.close_film, self.settings.save,
                 lambda: self.night.set(False))
        for step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001
                log.exception("closing")
        super().closeEvent(e)

    def ask_close(self, what: str) -> bool:
        return self._ask_stop("Close the program?", what, "Closing the program stops it. What is finished stays, and the next "
                              "time the batch goes on from there.", "Stop and close")

    def ask_open(self, what: str) -> bool:
        return self._ask_stop("Open another folder?", what, "Opening another folder stops it, and what it has made is not "
                              "saved.", "Stop and open")

    def _ask_stop(self, title: str, what: str, then: str, button_text: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, title, f"“{what}” is still running.", parent=self)
        box.setInformativeText(then)
        yes = box.addButton(button_text, QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton("Go on", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(no)
        box.setEscapeButton(no)
        box.exec()
        return box.clickedButton() is yes


class NewsBar(QFrame):
    """A thin line above the picture: a newer version is out."""

    def __init__(self, win: MainWindow) -> None:
        super().__init__()
        self.win, self.url, self.version = win, "", ""
        style(self, "newsBar", f"background: {theme.ORANGE_TINT}; border-bottom: 1px solid {theme.ORANGE};")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 3, 6, 3)
        self.text = QLabel("")
        lay.addWidget(self.text, 1)
        lay.addWidget(button("What's new / download", "Open the page of the new version in the browser.",
                             lambda: QDesktopServices.openUrl(QUrl(self.url))))
        lay.addWidget(button("Skip this version", "No reminder for this version; the next one is shown.", self._skip))
        lay.addWidget(button("✕", "Hide until the program is started again.", self.hide))
        self.hide()

    def look(self) -> None:
        """Ask GitHub once a day, in the background."""
        s = self.win.settings
        self._show()
        if update.due(s):
            def done(release) -> None:
                update.remember(s, release)
                self._show()

            self.win.work.preview("update", lambda _job: update.latest_release(), done,
                                  lambda text: log.info("the check for a new version: %s", text))

    def _show(self) -> None:
        r = update.news(self.win.settings)
        if r is not None:
            self.url, self.version = r.url, r.version
            self.text.setText(f"Planetary Stacker {update.version_text(r.version)} is available (you have "
                              f"{update.version_text()}).")
        self.setVisible(r is not None)

    def _skip(self) -> None:
        self.win.settings.update_skip = self.version
        self.hide()


def clock(s: float) -> str:
    """0:07, 1:50, 1:02:03."""
    s = max(0, int(s + 0.5))
    h, m = s // 3600, s // 60 % 60
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


def read_picture(path: Path) -> np.ndarray | None:
    """A finished picture from its file, 8 bits. None: it is not there, or cannot be read."""
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def small_square(img: np.ndarray, side: int) -> np.ndarray:
    """The bright object of a frame, cut out as a square and made small: for the timeline and the tables."""
    g = img if img.ndim == 2 else img.max(axis=2)
    k = max(1, max(g.shape) // 200)
    m = g[::k, ::k] > max(24, int(g.max()) // 4)
    h, w = g.shape
    if m.any() and m.mean() < 0.6:
        ys, xs = np.nonzero(m)
        (x0, x1), (y0, y1) = np.percentile(xs, (1, 99)) * k, np.percentile(ys, (1, 99)) * k
        r = max(8, int(0.58 * max(x1 - x0, y1 - y0)))
        cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
    else:
        r, cx, cy = min(h, w) // 2, w // 2, h // 2
    out = np.zeros((2 * r, 2 * r) + img.shape[2:], np.uint8)
    a0, a1, b0, b1 = max(0, cx - r), min(w, cx + r), max(0, cy - r), min(h, cy + r)
    out[b0 - (cy - r):b1 - (cy - r), a0 - (cx - r):a1 - (cx - r)] = img[b0:b1, a0:a1]
    return cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA if 2 * r > side else cv2.INTER_LINEAR)

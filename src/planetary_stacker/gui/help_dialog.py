"""The Help window: the first steps, the keyboard shortcuts (F1), about the program, and the licences."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPlainTextEdit, QTabWidget, QTextBrowser, QVBoxLayout

from .. import credits, update
from . import shortcuts

STEPS = """<h2>First steps</h2>
<p><b>1. Open a night.</b> Drop the folder with your recordings on the window, or press <b>Open…</b>. SER files of any
program work. Those of Planetary Imager come with a text file beside them, which tells the scale, north and the times,
so more is found by itself.</p>
<p><b>2. Look at the timeline.</b> Under the picture every recording is a block at its time. The orange line is the
seeing (high is bad), the dashed one how high the planet stood. Red blocks had clouds or another problem. Click a block
to see the recording.</p>
<p><b>3. Press ▶ This one</b> (key R). The best frames are found, laid on each other and added up, and the result is
sharpened as far as its detail is real. The files are written into a folder called “stacked” beside the recording. The
recording itself is never changed.</p>
<p><b>4. Make it yours.</b> Drag the line in the picture to compare before and after. On the <b>Sharpen</b> tab move the
slider, or press <b>Choose by eye…</b>: six versions, click the one you like. Every change is shown at once and can be
undone.</p>
<p><b>5. Less noise.</b> A planet turns while you record. Drag over several blocks on the timeline and press <b>Turn and
add up</b> on the <b>Derotate</b> tab.</p>
<p><b>6. The whole night</b> (key W) makes everything at once: pictures, derotated ones, animations, mosaics. The
<b>Batch</b> tab shows beforehand what that will be, and how long it takes. You can stop at any moment; the next time it
goes on from there.</p>
<h3>What the colours of the blocks mean</h3>
<p><span style="color:#5cb860">Green</span>: stacked. <span style="color:#a59a90">Grey</span>: not yet. <span
style="color:#ff8a00">Orange</span>: being worked on. <span style="color:#5fa8cc">Blue</span>: stacked, but with other
settings than now. <span style="color:#ff6b6b">Red</span>: clouds or another problem.</p>
<h3>Words</h3>
<p><b>Stack</b>: many frames added up; the noise averages out. <b>Patch</b>: a small square that is aligned on its own,
because the air bends every place of the picture differently. <b>Limb</b>: the edge of the planet's disk. <b>Seeing</b>:
how wide the air smears a star, in arc seconds; small is good. <b>Derotate</b>: turn pictures of a planet to one moment,
so that recordings of many minutes can be added up. <b>CM</b>: the longitude in the middle of the disk.</p>"""


def about_html() -> str:
    e = html.escape
    parts = [f"<h2>Planetary Stacker {e(update.version_text())}</h2>",
             "<p>Turns the recordings of the planets, the Moon and the Sun into finished pictures and animations. It belongs "
             f'to <a href="{credits.IMAGER}">Planetary Imager</a>.</p>',
             f"<p>Free and open source under the MIT licence (the Licences tab).<br>{e(credits.COPYRIGHT)}<br>"
             f'<a href="{credits.HOMEPAGE}">{e(credits.HOMEPAGE.removeprefix("https://"))}</a></p>',
             "<h3>Data</h3><ul>" + "".join(f"<li>{e(t)}</li>" for t in credits.data_credits()) + "</ul>",
             "<h3>Built with</h3><ul>" + "".join(f"<li>{e(name)}{' ' + e(v) if v else ''} ({e(lic)})</li>"
                                                 for name, v, lic in credits.built_with()) + "</ul>"]
    if credits.library_licences():
        parts.append('<p>Qt is used unchanged under the LGPL v3; its source code is at '
                     '<a href="https://download.qt.io/archive/qt/">download.qt.io</a>.</p>')
    return "\n".join(parts)


class HelpDialog(QDialog):
    def __init__(self, parent=None) -> None:
        # Tool: above the main window, which can be used meanwhile, and it leaves the keyboard there
        super().__init__(parent, Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Help")
        self.resize(640, 620)
        self.tabs = QTabWidget()
        for title, text in (("First steps", STEPS), ("Shortcuts", shortcuts.list_html()), ("About", about_html())):
            b = QTextBrowser()
            b.setOpenExternalLinks(True)
            b.setHtml(text)
            self.tabs.addTab(b, title)
        licences = QPlainTextEdit("\n".join(f"{'=' * 78}\n{t}\n{'=' * 78}\n\n{text}\n" for t, text in credits.licence_texts()))
        licences.setReadOnly(True)
        licences.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.tabs.addTab(licences, "Licences")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        lay.addWidget(buttons)

    def page(self) -> str:
        return self.tabs.tabText(self.tabs.currentIndex())

    def open(self, page: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == page:
                self.tabs.setCurrentIndex(i)
        self.show()
        self.raise_()

"""The Help window (at the right end of the toolbar): the user guide, the keyboard shortcuts (F1; from `shortcuts`), how the
program works, about the program, and the licences. The two documents are in the package (`help/`), and are drawn by the
imager's `doc_view`, so that they look and work as its own guide does: links, contents, back, find."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QFontDatabase, QImage, QTextDocument
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPlainTextEdit, QTabWidget, QTextBrowser, QVBoxLayout
from planetary_imager.gui.doc_view import PICTURE_W, DocView

from .. import credits, update
from .. import help as documents
from ..help import GUIDE, HOW
from . import shortcuts

USER_GUIDE, KEYS, HOW_IT_WORKS = "User guide", "Shortcuts", "How it works"
NAMES = {GUIDE: USER_GUIDE, HOW: HOW_IT_WORKS, "First steps": USER_GUIDE}  # what a link or a caller may say for a page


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


class _Browser(QTextBrowser):
    def loadResource(self, kind: int, url: QUrl):  # noqa: N802
        """A picture of the document, made small enough for the window. Nothing else is loaded, from anywhere."""
        if kind != QTextDocument.ResourceType.ImageResource.value or url.scheme():
            return None
        img, dpr = QImage(str(documents.folder() / url.path())), self.devicePixelRatioF()
        if img.width() > PICTURE_W * dpr:
            img = img.scaledToWidth(round(PICTURE_W * dpr), Qt.TransformationMode.SmoothTransformation)
        img.setDevicePixelRatio(dpr)
        return img


class Document(DocView):
    """One of the program's own documents, drawn as the imager draws its guide."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        view = _Browser()
        view.setOpenLinks(False)
        view.anchorClicked.connect(self._link)
        self.layout().replaceWidget(self.view, view)
        self.view.setParent(None)  # (at once: until it is deleted it would lie over the search)
        self.view.deleteLater()
        self.view = view

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            text = documents.text(self.name)
        except OSError as e:
            self.view.setMarkdown(f"This document is not here ({e.strerror}). Installing the program again brings it back. "
                                  f"[The program's page on the internet]({credits.HOMEPAGE})")
            return
        self.view.setMarkdown(text)
        self._finish(self.view.document())


class HelpDialog(QDialog):
    def __init__(self, parent=None) -> None:
        # Tool: above the main window, which can be used meanwhile, and it leaves the keyboard there
        super().__init__(parent, Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Help")
        self.resize(640, 620)
        self.tabs = QTabWidget()
        self.guide, self.how = Document(GUIDE), Document(HOW)
        keys, about = QTextBrowser(), QTextBrowser()
        keys.setOpenLinks(False)
        keys.setHtml(shortcuts.list_html())
        about.setOpenExternalLinks(True)
        about.setHtml(about_html())
        licences = QPlainTextEdit("\n".join(f"{'=' * 78}\n{t}\n{'=' * 78}\n\n{text}\n" for t, text in credits.licence_texts()))
        licences.setReadOnly(True)
        licences.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        for w, title in ((self.guide, USER_GUIDE), (keys, KEYS), (self.how, HOW_IT_WORKS), (about, "About"),
                         (licences, "Licences")):
            self.tabs.addTab(w, title)
        for d in (self.guide, self.how):
            d.other.connect(self.open)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Close).setAutoDefault(False)  # (Enter in the search is the next one)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        lay.addWidget(buttons)

    def page(self) -> str:
        return self.tabs.tabText(self.tabs.currentIndex())

    def open(self, page: str) -> None:
        """A page by its title, or by a link of the documents: "user-guide.md#7-the-files-it-writes"."""
        name, _, heading = page.partition("#")
        name = NAMES.get(name, name)
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == name:
                self.tabs.setCurrentIndex(i)
                if heading and isinstance(self.tabs.widget(i), Document):
                    self.tabs.widget(i).go(heading)
        self.show()
        self.raise_()

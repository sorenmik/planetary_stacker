"""Report a problem: a text with what the program knows, to read, edit and post (report.py). Nothing is sent from here:
GitHub's page opens in the browser with the text filled in, or the text is copied for the forum."""
from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QPlainTextEdit, QVBoxLayout

from .. import report
from .widgets import button, note, tip


class ReportDialog(QDialog):
    def __init__(self, parent, facts: list[str], messages: list[str]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Report a problem")
        self.resize(720, 560)
        lay = QVBoxLayout(self)
        lay.addWidget(note("Something wrong, missing or confusing? Write it at the top, and look through the rest: it helps "
                           "to find the cause. The program sends nothing by itself.", muted=False))
        self.text = tip(QPlainTextEdit(report.compose(facts, messages)),
                        "The report. Everything can be changed or deleted before you post it.")
        lay.addWidget(self.text)
        self.state = note(muted=False)
        lay.addWidget(self.state)
        row = QHBoxLayout()
        self.github_b = button("Open GitHub",
                               "Open a new issue on the project's GitHub page in the browser, with this text filled in. You "
                               "need a (free) GitHub account, and everybody can read what you post.", self._github, main=True)
        self.copy_b = button("Copy", "Copy the text, for example to paste it in the forum where you found the program. No "
                                     "account on GitHub needed.", self._copy)
        self.folder_b = button("Open log folder", "Open the folder with the log file (app.log) and the settings.",
                               open_log_folder)
        for b in (self.github_b, self.copy_b, self.folder_b):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(button("Close", "Close without reporting.", self.reject))
        lay.addLayout(row)
        self.text.setFocus()

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.text.toPlainText())
        self.state.setText("Copied. Paste it in the forum where you found the program.")

    def _github(self) -> None:
        text = self.text.toPlainText()
        QApplication.clipboard().setText(text)  # (a long text does not fit in the address)
        QDesktopServices.openUrl(QUrl(report.issue_url(text)))
        self.state.setText("GitHub opens in your browser. Give the issue a title and press Submit there. The text is also on "
                           "your clipboard.")


def open_log_folder() -> None:
    report.config_dir().mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(report.config_dir())))

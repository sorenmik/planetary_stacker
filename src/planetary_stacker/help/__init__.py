"""The program's own documents, shown in the Help window: the user guide and how it works. They are part of the package, so
that they are there without the internet and always belong to the version that is running.

In the user guide **bold** means: this is written in the window, exactly so. tests/test_help.py looks for every one of these
names in the window's code, and for every control of a tab in the tab's chapter."""
from __future__ import annotations

from pathlib import Path

GUIDE, HOW = "user-guide.md", "how-it-works.md"


def folder() -> Path:
    return Path(__file__).parent


def text(name: str) -> str:
    """One of the documents, as Markdown. OSError when it is not there."""
    return (folder() / name).read_text(encoding="utf-8")

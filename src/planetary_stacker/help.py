"""The program's own documents, shown in the Help window: the user guide and how it works. They are in the `docs` folder of the
repository and are packed with the download, so that they are there without the internet and belong to the version that is running.

In the user guide **bold** means: this is written in the window, exactly so. tests/test_help.py looks for every one of these
names in the window's code, and for every control of a tab in the tab's chapter."""
from __future__ import annotations

from pathlib import Path

GUIDE, HOW = "user-guide.md", "how-it-works.md"


def folder() -> Path:
    """Beside the program's own files in a download, the repository's docs folder when it runs from source."""
    package = Path(__file__).resolve().parent
    packed = package / "docs"
    return packed if packed.is_dir() else package.parents[1] / "docs"


def text(name: str) -> str:
    """One of the documents, as Markdown. OSError when it is not there."""
    return (folder() / name).read_text(encoding="utf-8")

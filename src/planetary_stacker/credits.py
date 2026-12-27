"""Who and what Planetary Stacker builds on, for the About window: the data that comes with it, the libraries it is built with and
their licences. No Qt here, so it can be tested and used without the window. Adapted from Planetary Imager's credits.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HOMEPAGE = "https://github.com/sorenmik/planetary_stacker"
IMAGER = "https://github.com/sorenmik/planetary_imager"
COPYRIGHT = "Copyright (c) 2026 sorenmik"


def program_dir() -> Path:
    """Folder of the downloaded program, or the project's folder when running from source."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]  # src/planetary_stacker/credits.py


def data_credits() -> list[str]:
    """The data that comes with the program, as its sources ask to be credited."""
    from planetary_imager.lunar import maps

    return [maps.CREDIT]


def built_with() -> list[tuple[str, str, str]]:
    """(name, version, licence) of the main libraries the program runs on; the version is "" when unknown."""
    import platform

    def version(module: str) -> str:
        try:
            return str(__import__(module).__version__)
        except Exception:  # noqa: BLE001 - not installed, or no version: shown without one
            return ""

    return [("Planetary Imager", version("planetary_imager"), "MIT"),
            ("Python", platform.python_version(), "PSF License"),
            ("Qt", _qt_version(), "LGPL v3"),
            ("Qt for Python (PySide6)", version("PySide6"), "LGPL v3"),
            ("NumPy", version("numpy"), "BSD"),
            ("OpenCV", version("cv2"), "Apache 2.0"),
            ("pyqtgraph", version("pyqtgraph"), "MIT")]


def _qt_version() -> str:
    try:
        from PySide6.QtCore import qVersion

        return qVersion()
    except Exception:  # noqa: BLE001
        return ""


def app_licence() -> str:
    """The text of the program's own licence (LICENSE in a source checkout, LICENSE.txt next to the program)."""
    for name in ("LICENSE", "LICENSE.txt"):
        p = program_dir() / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace").strip()
    return f"MIT License\n\n{COPYRIGHT}\n\nThe full text: {HOMEPAGE}/blob/main/LICENSE"


def library_licences() -> list[tuple[str, str]]:
    """(title, licence texts) of the libraries inside the downloaded program (Qt, Python, OpenCV ...), from the
    THIRD-PARTY-NOTICES.txt next to it (written by scripts/third_party_notices.py). Empty in a source checkout,
    which contains none of them: there they are separate Python packages, each with its own licence."""
    p = program_dir() / "THIRD-PARTY-NOTICES.txt"
    if not p.is_file():
        return []
    rule = re.escape("=" * 78)
    parts = re.split(rf"^{rule}\n(.+)\n{rule}\n", p.read_text(encoding="utf-8", errors="replace"), flags=re.M)
    return [(t, b.strip()) for t, b in zip(parts[1::2], parts[2::2], strict=True)]


def licence_texts() -> list[tuple[str, str]]:
    """(title, text) of every licence to show: the program's own, then the libraries'."""
    return [("Planetary Stacker", app_licence()), *library_licences()]

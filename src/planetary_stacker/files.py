"""Putting a finished file into its place, and taking one away, while somebody may be reading it."""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

WAITS = 0.05, 0.1, 0.2, 0.4  # seconds


def _patiently(do: Callable[[], object]) -> None:
    """Windows replaces and deletes no file that is open: a virus scanner may hold it for a moment, or this program itself,
    which reads recipes and finished pictures on other threads. Elsewhere a refusal is meant, and waiting changes nothing."""
    for wait in WAITS if os.name == "nt" else ():
        try:
            do()
            return
        except PermissionError:
            time.sleep(wait)
    do()


def put(part: Path, path: Path) -> None:
    """The finished file `part` gets the name `path`; a file of that name is replaced, in one go."""
    _patiently(lambda: part.replace(path))


def remove(path: Path) -> None:
    """Deletes the file. None there: nothing to do."""
    _patiently(lambda: path.unlink(missing_ok=True))

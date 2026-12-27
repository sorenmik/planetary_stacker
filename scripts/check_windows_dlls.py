"""Windows: does the program run on a computer without Microsoft's C++ runtime installed?

    python scripts/check_windows_dlls.py dist/planetary-stacker

Every .exe, .dll and .pyd in the build is read: each file it needs must be in the build or be part of Windows itself.
Most developers' computers have the runtime installed, so a missing file does not show when the program is tried there.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

#: not part of Windows, although an installed program has usually put them in System32
RUNTIME = re.compile(r"(vcruntime|msvcp|msvcr|vcomp|vccorlib|vcamp|concrt|mfc|atl)\d+[^/\\]*\.dll$", re.I)
#: Windows' own names for its interfaces: no files
VIRTUAL = ("api-ms-win-", "ext-ms-")


def needs(path: Path) -> set[str]:
    """The names (lower case) of the DLLs that a program or library loads at its start or on first use."""
    import pefile

    pe = pefile.PE(str(path), fast_load=True)
    try:
        pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                                   pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
        found = getattr(pe, "DIRECTORY_ENTRY_IMPORT", []) + getattr(pe, "DIRECTORY_ENTRY_DELAY_IMPORT", [])
        return {e.dll.decode(errors="replace").lower() for e in found}
    finally:
        pe.close()


def missing(dist: Path, system: Path) -> list[str]:
    """What the build needs and has not got. ``system``: Windows' System32."""
    files = sorted(p for p in dist.rglob("*") if p.suffix.lower() in (".exe", ".dll", ".pyd"))
    there = {p.name.lower() for p in files}
    return [f"{p.relative_to(dist)} needs {name}" for p in files for name in sorted(needs(p))
            if not name.startswith(VIRTUAL) and name not in there and (RUNTIME.match(name) or not (system / name).exists())]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    wrong = missing(Path(sys.argv[1]), Path(os.environ["SystemRoot"]) / "System32")
    for m in wrong:
        print(f"not in the build and not part of Windows: {m}", file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

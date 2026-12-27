"""PyInstaller entry point (PyInstaller needs a script, not ``-m package``)."""
import os
import sys


def _fix_windowed_streams() -> None:
    # A windowed (no console) build has no stdout/stderr: send them to the log file instead,
    # so logging and --version output are not lost.
    if sys.stdout is None or sys.stderr is None:
        from planetary_stacker.report import open_log

        f = open_log() or open(os.devnull, "w")  # noqa: SIM115
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f


def _check_modules() -> int:
    """For scripts/make_executable.sh: does every module of ours and of the imager that is in the build find what it needs?
    (The window would only say that a part is not available.) And does Qt start, without showing anything? 0: yes."""
    import importlib
    import pkgutil
    import traceback

    failed = 0
    try:  # the check for a new version needs HTTPS
        import ssl  # noqa: F401
    except ImportError as e:
        failed += 1
        print(f"no HTTPS (ssl does not import: {e})", flush=True)
    for package in ("planetary_stacker", "planetary_imager"):
        for m in pkgutil.walk_packages(importlib.import_module(package).__path__, f"{package}."):
            if not m.name.endswith("__main__"):
                try:
                    importlib.import_module(m.name)
                except Exception:  # noqa: BLE001 - whatever it is, it is told
                    failed += 1
                    print(f"{m.name} cannot be imported in the build:\n{traceback.format_exc()}", flush=True)
    from PySide6.QtWidgets import QApplication

    print(f"Qt runs on '{QApplication([]).platformName()}'", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    _fix_windowed_streams()
    if sys.argv[1:] == ["--check-modules"]:
        sys.exit(_check_modules())
    from planetary_stacker.__main__ import main

    sys.exit(main())

"""Entry point: `planetary-stacker` opens the window, `planetary-stacker stack FILE` and the other commands work without one."""
from __future__ import annotations

import argparse
import sys

from . import __version__

EPILOG = """examples:
  planetary-stacker                                     open the window
  planetary-stacker D:/captures/Jupiter/2026-12-26      open the window with this night
  planetary-stacker stack video.ser                     one recording, from the file to the finished picture
  planetary-stacker night D:/captures/Jupiter/2026-12-26  everything in the folder
  planetary-stacker try                                 make a small simulated night to try the program with
"""


def parser() -> argparse.ArgumentParser:
    from . import cli
    ap = argparse.ArgumentParser(prog="planetary-stacker", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG,
                                 description="Align, stack, derotate and sharpen recordings of the planets, the Moon "
                                             "and the Sun")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    # the build's check: open the window, stack a small simulated recording, quit (exit 0 = all well)
    ap.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    cli.add_commands(ap.add_subparsers(dest="command", metavar="COMMAND"))
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):  # a Windows console in an old code page must not stop the work over a ″
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    from . import cli
    paths = [a for a in argv if not a.startswith("-")]
    if not argv or (paths and paths[0] not in cli.COMMANDS and not any(a in ("-h", "--help") for a in argv)):
        return _window(paths, smoke="--smoke-test" in argv)
    args = parser().parse_args(argv)
    if args.command is None:
        return _window([], smoke=args.smoke_test)
    return cli.run(args)


def _window(paths: list[str], smoke: bool = False) -> int:
    try:
        from .gui import app
    except ImportError as e:
        if (e.name or "").split(".")[0] not in ("PySide6", "pyqtgraph"):
            raise
        print("The window needs PySide6 and pyqtgraph: pip install planetary-stacker[gui]\n"
              "Without them the commands still work: planetary-stacker --help", file=sys.stderr)
        return 2
    return app.smoke_test() if smoke else app.run(paths)


if __name__ == "__main__":
    sys.exit(main())

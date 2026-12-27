"""The log file, errors nobody caught, the text of a problem report, and what the About window shows."""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

import pytest

from planetary_stacker import credits, report


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path))
    return tmp_path


def _run(tmp_path, code):
    """The code in a program of its own (the hooks and the log are the whole process's), its folder is tmp_path."""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=60,
                       stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return r, (tmp_path / "config" / "app.log").read_text(encoding="utf-8")


def test_uncaught_errors_are_logged_and_told_once(folder):
    """An error in the window's code or in a thread is in the log file, and the user hears of it once; one that comes
    back with every frame neither fills the disk nor the message list. No bug: a caught file or network error."""
    r, text = _run(folder, """
import logging, sys, threading
from planetary_stacker import report
report.start()
told = []
report.on_error = told.append
def broken():
    raise ValueError("bad value")
for _ in range(50):
    try:
        broken()
    except ValueError:
        sys.excepthook(*sys.exc_info())
t = threading.Thread(target=lambda: 1 / 0); t.start(); t.join()
for _ in range(50):
    try:
        raise OSError("the disk is full")
    except OSError:
        logging.getLogger("x").exception("saving")
from planetary_imager.notices import OutsideError
try:
    raise OutsideError("the maps are damaged")
except OutsideError:
    logging.getLogger("x").exception("maps")
logging.getLogger("x").info("the end")
print("TOLD", told)
report.stop()
""")
    assert r.returncode == 0, r.stderr
    assert "Planetary Stacker 0" in text.splitlines()[0]
    assert text.count("ValueError: bad value") == report.MAX_SAME_ERROR and "ZeroDivisionError" in text and "the end" in text
    assert text.count("OSError: the disk is full") == report.MAX_SAME_ERROR and "the maps are damaged" in text
    told = next(line for line in r.stdout.splitlines() if line.startswith("TOLD"))
    assert told.count("ValueError") == 1 and told.count("ZeroDivisionError") == 1
    assert "disk" not in told and "maps" not in told
    assert not (folder / "config" / "crash.log").exists()  # it ended normally


def test_a_crash_is_noticed_at_the_next_start(folder):
    r, _ = _run(folder, "from planetary_stacker import report; report.start(); assert not report.crashed_last_time()\n"
                        "import faulthandler; faulthandler._sigsegv()")
    assert r.returncode != 0
    _, text = _run(folder, "from planetary_stacker import report; report.start(); print(report.crashed_last_time())\n"
                           "report.stop()")
    assert "the program crashed the last time" in text
    r, _ = _run(folder, "from planetary_stacker import report; report.start(); print(report.crashed_last_time())")
    assert r.stdout.strip().endswith("False")


def test_a_long_log_is_put_aside():
    p = report.log_file()
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x" * (report.MAX_LOG_BYTES + 1))
    f = report.open_log()
    f.write("new\n")
    f.close()
    assert p.read_text() == "new\n" and p.with_name("app.log.1").stat().st_size > report.MAX_LOG_BYTES


@pytest.mark.parametrize(("text", "left"), [
    (r"Saved D:\Astro\Ann Smith\Jupiter 2026\2215_0-Jupiter.png and E:\x\b.ser.", "Saved …/2215_0-Jupiter.png and …/b.ser."),
    (r"Opened \\nas\ann\night\a.ser", "Opened …/a.ser"),
    ("No space on /media/ann/My Disk/Jupiter/a.ser, stopped", "No space on …/a.ser, stopped"),
    (r"Reading C:\Users\ANNSMI~1\Temp\a.ser", "Reading …/a.ser"),
    (r"[Errno 2] No such file or directory: 'D:\\Astro\\Ann Smith'", "[Errno 2] No such file or directory: '…'"),
    ("cannot open '/home/other/Ann Smith' (gone)", "cannot open '…' (gone)"),
    (r'  File "C:\src\ann\planetary_stacker\src\planetary_stacker\gui\app.py", line 3, in run',
     '  File "…/planetary_stacker/gui/app.py", line 3, in run'),
    ('  File "/home/other/.venv/lib/python3.14/site-packages/numpy/_core/x.py", line 3',
     '  File "…/site-packages/numpy/_core/x.py", line 3'),
    # and what is no path stays
    ("https://github.com/sorenmik/planetary_stacker/issues, 27/12/2026, 8 / 16 bit, and/or 3 km/s, N/A, 12:30",) * 2,
])
def test_the_report_leaves_out_folders(text, left):
    assert report.private(text) == left


def test_the_report_leaves_out_the_users_name():
    home = Path.home()
    text = report.private(f"Saved {home / 'Videos' / 'a.ser'} and {str(home).replace(os.sep, '/')}/b/c.png in {home}")
    assert text == "Saved …/a.ser and …/c.png in ~"


def test_the_report_has_the_last_errors():
    report.log_file().parent.mkdir(parents=True)
    old = "".join(f"2026-12-23 10:00:0{i},000 ERROR a: error {i}\nTraceback:\n" + "  line\n" * 60 + f"Bad: {i}\n"
                  for i in range(5))
    report.log_file().write_text(old + "2026-12-23 10:01:00,000 INFO a: fine\n", encoding="utf-8")
    text = report.compose(["Recording: 640 x 480"], ["10:00:00  hello"])
    assert "Bad: 4" in text and "error 4" in text and "Bad: 1" not in text and "fine" not in text
    assert text.count("  line") < 100  # (long tracebacks are shortened)
    assert "Recording: 640 x 480" in text and "10:00:00  hello" in text and report.update.version_text() in text


def test_issue_address():
    """GitHub's page with the text filled in; a long text is cut to what an address may hold."""
    url = report.issue_url("Ring of Saturn: ü & #1\nline 2")
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert url.startswith("https://github.com/sorenmik/planetary_stacker/issues/new?")
    assert q["body"] == ["Ring of Saturn: ü & #1\nline 2"]
    long = report.issue_url("start " + "é\n" * 20000)
    body = urllib.parse.parse_qs(urllib.parse.urlsplit(long).query)["body"][0]
    assert report.MAX_URL - 20 < len(long) <= report.MAX_URL and body.startswith("start é") and "clipboard" in body


def test_the_window_and_the_log_use_the_same_folder(monkeypatch):
    settings = pytest.importorskip("planetary_stacker.gui.settings")
    assert settings.config_dir() == report.config_dir()
    monkeypatch.delenv("PLANETARY_STACKER_DIR")
    assert settings.config_dir() == report.config_dir() and "tacker" in str(report.config_dir())


def test_the_programs_licence_is_the_projects():
    assert credits.COPYRIGHT in credits.app_licence() and "MIT License" in credits.app_licence()
    names = [name for name, _, licence in credits.built_with() if licence]
    assert "Planetary Imager" in names and "OpenCV" in names
    assert any("NASA" in c for c in credits.data_credits())


def test_the_downloaded_programs_licences_are_read_back(tmp_path, monkeypatch):
    rule = "=" * 78
    monkeypatch.setattr(credits, "program_dir", lambda: tmp_path)
    assert credits.library_licences() == []  # from source: nothing is included
    (tmp_path / "THIRD-PARTY-NOTICES.txt").write_text(
        f"head\n\n{rule}\nNumPy 1 - BSD\n{rule}\n\nits text\n\n{rule}\nQt\n{rule}\n\nLGPL\n", encoding="utf-8")
    assert credits.licence_texts()[1:] == [("NumPy 1 - BSD", "its text"), ("Qt", "LGPL")]

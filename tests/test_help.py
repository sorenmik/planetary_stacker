"""The program's own documents must be true: every name in them is in the window, every control of a tab is explained, the keys,
numbers and commands are those of the code, and links and pictures are there."""
import ast
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

import planetary_stacker
from planetary_stacker import help as documents

PACKAGE = Path(planetary_stacker.__file__).parent
GUI = PACKAGE / "gui"
GUIDE, HOW = documents.text(documents.GUIDE), documents.text(documents.HOW)
BOTH = pytest.mark.parametrize("text", [GUIDE, HOW], ids=["guide", "how it works"])
TABS = ("Quality", "Align", "Stack", "Derotate", "Mosaic", "Sharpen", "Colour", "Animate", "Batch", "Save")


def one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chapter(text: str, heading: str) -> str:
    """What stands under a heading, as far as the next one of its level or above."""
    m = re.search(rf"^(#+) (?:\d+\. )?{re.escape(heading)}$", text, re.MULTILINE)
    assert m, f"no chapter “{heading}”"
    rest = text[m.end():]
    end = re.search(rf"^#{{1,{len(m[1])}}} ", rest, re.MULTILINE)
    return rest[:end.start()] if end else rest


def names(text: str) -> list[str]:
    """What is bold and no sentence: by the guide's own rule, a name in the window."""
    text = re.sub(r"^( {4}.*|```.*?```)$", "", text, flags=re.MULTILINE)
    found = [one_line(b) for b in re.findall(r"\*\*(.+?)\*\*", text, re.DOTALL)]
    return [b for b in dict.fromkeys(found) if b[-1] not in ".?" and b != "bold"]


def slug(heading: str) -> str:  # as gui/doc_view of the imager and GitHub do it
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


# --- what the window's code says --------------------------------------------------------------------------------------------
def written_in(tree: ast.AST) -> tuple[set[str], list[re.Pattern]]:
    """The texts of some code, without its docstrings, and a pattern for each text with a value in it."""
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            skip.add(id(node.body[0].value))
        if isinstance(node, ast.JoinedStr):
            skip.update(id(v) for v in node.values)
    texts, patterns = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            texts.add(one_line(re.sub(r"<[^>]+>", "", node.value)))
        elif isinstance(node, ast.JoinedStr):
            fixed = "".join(v.value if isinstance(v, ast.Constant) else "" for v in node.values)
            if len(re.sub(r"\W", "", fixed)) >= 3:
                patterns.append(re.compile("".join(re.escape(v.value) if isinstance(v, ast.Constant) else ".+"
                                                   for v in node.values)))
    return texts, patterns


@pytest.fixture(scope="module")
def window_says() -> tuple[set[str], list[re.Pattern]]:
    texts, patterns = set(), []
    for f in GUI.rglob("*.py"):
        if f.name in ("trial.py", "help_dialog.py"):
            continue
        t, p = written_in(ast.parse(f.read_text(encoding="utf-8")))
        texts |= t
        patterns += p
    from planetary_stacker.night.plan import ANIMATE
    texts.add(f"An animation of {ANIMATE} or more recordings")
    sizes = re.search(r"for v in \(([\d., ]+)\)", (GUI / "tabs" / "stack.py").read_text(encoding="utf-8"))[1]
    texts |= {f"{float(v):g}×" for v in sizes.split(",")}
    return texts, patterns


def controls(tab: str) -> list[str]:
    """The names of a tab's cards, fields, check boxes and buttons, as its code makes them."""
    out = []
    for node in ast.walk(ast.parse((GUI / "tabs" / f"{tab.lower()}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if called in ("card", "field", "check", "button") and str(node.args[0].value).strip(" –+−"):
                out.append(node.args[0].value)
    return list(dict.fromkeys(out))


# --- names ----------------------------------------------------------------------------------------------------------------
@BOTH
def test_every_name_is_in_the_window(text, window_says):
    texts, patterns = window_says
    lost = [n for n in names(text) if n not in texts and not any(p.fullmatch(n) for p in patterns)]
    assert not lost, f"The window has no such name (any more): {lost}"


def test_the_check_of_names_finds_a_wrong_one(window_says):
    texts, _patterns = window_says
    assert "Sharpen" in texts and "Sharpening wheel" not in texts
    assert names("**Sharpen** and **It is so.** and **two\n  lines**") == ["Sharpen", "two lines"]


def test_the_tabs_are_those_of_the_window():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from planetary_stacker.gui import main_window
    order = [t.title for row in getattr(main_window, "TABS", ()) for t in (row if isinstance(row, (list, tuple)) else (row,))]
    files = {f.stem.capitalize() for f in (GUI / "tabs").glob("*.py") if f.stem not in ("__init__", "base")}
    assert files == set(TABS), "another tab: write its chapter"
    assert not order or tuple(order) == TABS
    first, second = (re.findall(r"\*\*(\w+)\*\*", x) for x in
                     chapter(GUIDE, "The tabs one by one").split("Changes in the second")[0].split("The second row"))
    assert tuple(first + second) == TABS


@pytest.mark.parametrize("tab", TABS)
def test_every_control_of_a_tab_is_explained(tab):
    there = controls(tab)
    assert len(there) >= 4
    text = one_line(chapter(GUIDE, tab)).lower()
    if tab == "Colour":  # its card “On the picture” is the Mosaic tab's
        text += one_line(chapter(GUIDE, "Mosaic")).lower()
    missing = [c for c in there if one_line(c).lower().strip("⟳▶▦ ") not in text]
    assert not missing, f"The chapter “{tab}” says nothing about {missing}"


def test_the_keys_are_those_of_the_window():
    pytest.importorskip("PySide6")
    from planetary_stacker.gui.shortcuts import KEYS, list_html
    known = {k.shown for k in KEYS} | {"1", "6"}
    said = re.findall(r"\b[Kk]eys? ((?:Shift \+ |Ctrl \+ )?\w+)(?: and ((?:Shift \+ )?\w+))?", GUIDE)
    used = {k for pair in said for k in pair if k} - {"are"}
    assert len(used) >= 6
    assert used <= known, used - known
    for combined in set(re.findall(r"Ctrl \+ [A-Z]\b", GUIDE)):
        assert combined in known or combined in list_html() or combined == "Ctrl + C", combined  # (C: stops a command)


# --- numbers --------------------------------------------------------------------------------------------------------------
def seconds(text: str) -> float:
    return sum(float(n) * {"min": 60, "s": 1}[u] for n, u in re.findall(r"(\d+) (min|s)", text))


def test_the_longest_recordings():
    from planetary_imager.bodies.ephemeris import view
    from planetary_imager.bodies.info import resolution_arcsec, rotation_limit_s
    at = {"Jupiter": datetime(2026, 1, 10), "Saturn": datetime(2025, 9, 21), "Mars": datetime(2025, 1, 16),
          "Sun": datetime(2026, 6, 1)}
    bodies = {k: view(k.lower(), t.replace(tzinfo=timezone.utc)) for k, t in at.items()}
    rows = re.findall(r"^\| (\d+) mm \|(.+)\|$", GUIDE, re.MULTILINE)
    assert len(rows) >= 5
    for mm, cells in rows:
        for name, cell in zip(at, cells.split("|")):
            true = rotation_limit_s(bodies[name], resolution_arcsec(float(mm)))
            assert seconds(cell) == pytest.approx(true, rel=0.06), f"{name}, {mm} mm: {true:.0f} s"


def test_the_numbers_are_those_of_the_code():
    from planetary_stacker import tryit
    from planetary_stacker.finish.detail import LIMIT
    from planetary_stacker.night import judge, plan
    text, how = one_line(GUIDE), one_line(HOW)
    assert f"Below {judge.FEWEST_PLANET} frames of a planet, or {judge.FEWEST['moon']} of the Moon" in text
    assert plan.TOGETHER_S["jupiter"] == 20 * 60 and "within 20 minutes" in text and "about 20 minutes" in text
    assert f"about {tryit.SIZE_MB} MB" in text
    assert "Jupiter ten times" in text and tryit.JUPITERS == 10
    assert f"The usual limit is {LIMIT}" in how
    derotate = (GUI / "tabs" / "derotate.py").read_text(encoding="utf-8")
    assert "more than 1.6 times" in text and "1.6 * seeing" in derotate


def test_what_the_documents_say_has_no_effect_has_none():
    """The methods of aligning that lost on the bench: when one comes back, the Align tab needs a choice again, and the guide a
    sentence."""
    work = [f for folder in ("core", "geometry", "finish") for f in (PACKAGE / folder).glob("*.py")] + [PACKAGE / "pipeline.py"]
    code = {f.name: f.read_text(encoding="utf-8") for f in work}
    stacking = "".join(c for f, c in code.items() if (PACKAGE / "core" / f).exists() or f == "pipeline.py")
    assert not re.search(r"\b(s|settings|stack)\.method\b", stacking), "there are several methods of aligning now"


# --- the command line -----------------------------------------------------------------------------------------------------
def commands() -> list[str]:
    out = re.findall(r"`(planetary-stacker[^`]*)`", GUIDE) + re.findall(r"^    (planetary-stacker.*)$", GUIDE, re.MULTILINE)
    assert len(out) > 12
    return list(dict.fromkeys(out))


@pytest.mark.parametrize("line", commands())
def test_the_commands_are_understood(line):
    from dataclasses import fields

    from planetary_stacker import cli
    from planetary_stacker.__main__ import parser
    from planetary_stacker.animate.make import AnimationSettings
    from planetary_stacker.model import FinishSettings
    args = line.split()[1:]
    if not args or args == ["FOLDER"] or "--help" in args:
        return  # the window; the help of a command
    if args[0] == "try" and "try" not in cli.COMMANDS:
        pytest.skip("the command is not in cli.py yet")
    got = parser().parse_args(args)
    assert got.command in cli.COMMANDS
    known = {f.name for f in fields(AnimationSettings if got.command == "animate" else FinishSettings)}
    known = set(cli.NIGHT_SETTINGS) if got.command == "night" else known
    for a, b in zip(args, args[1:]):
        if a == "--set":
            assert b.split("=")[0] in known


def test_every_command_is_in_the_guide():
    from planetary_stacker import cli
    text = chapter(GUIDE, "The command line")
    assert not [c for c in cli.COMMANDS if f"`planetary-stacker {c}" not in text]


# --- links, pictures, style ---------------------------------------------------------------------------------------------------
@BOTH
def test_links_lead_somewhere(text):
    there = {documents.GUIDE: GUIDE, documents.HOW: HOW}
    links = re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text)
    assert len(links) >= 10
    for link in links:
        if re.match(r"https?://", link):  # (opens in the browser)
            continue
        name, _, heading = link.partition("#")
        target = there[name] if name else text
        if heading:
            assert heading in {slug(h) for h in re.findall(r"^#+ (.+)$", target, re.MULTILINE)}, link


def test_the_readme_leads_somewhere_and_shows_its_pictures():
    root = documents.folder().parent
    if not (root / "README.md").exists():
        pytest.skip("the documents of an installed program")
    text = (root / "README.md").read_text(encoding="utf-8")
    for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        if re.match(r"https?://", link):
            continue
        name, _, heading = link.partition("#")
        assert not name or (root / name).exists(), link
        if heading:
            target = (root / name).read_text(encoding="utf-8") if name else text
            assert heading in {slug(h) for h in re.findall(r"^#+ (.+)$", target, re.MULTILINE)}, link
    shown = set(re.findall(r"!\[[^\]]+\]\(docs/readme/([^)]+)\)", text))  # (each with words for those who cannot see it)
    files = {f.name: f.stat().st_size for f in (root / "docs" / "readme").iterdir()}
    assert shown == set(files) and sum(files.values()) < 6_000_000


@BOTH
def test_the_contents_are_the_chapters(text):
    chapters = re.findall(r"^## (\d+)\. (.+)$", text, re.MULTILINE)
    assert re.findall(r"^(\d+)\. \[(.+?)\]\(#", chapter(text, "Contents"), re.MULTILINE) == chapters


def test_pictures_are_there_small_and_used():
    used = set(re.findall(r"!\[[^\]]+\]\((media/[^)]+)\)", GUIDE + HOW))
    files = {f"media/{f.name}": f.stat().st_size for f in (documents.folder() / "media").iterdir()}
    assert used == set(files)
    assert sum(files.values()) < 1_000_000


@BOTH
def test_style(text):
    assert "—" not in text and "–" not in text
    assert text.count("\n# ") == 0 and text.startswith("# ")
    assert max(len(line) for line in text.splitlines() if not line.startswith("|")) <= 130


# --- the window -----------------------------------------------------------------------------------------------------------
@pytest.fixture
def dialog(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("PLANETARY_STACKER_DIR", str(tmp_path))
    from planetary_stacker.gui.app import make_app
    from planetary_stacker.gui.help_dialog import HelpDialog
    app = make_app()
    d = HelpDialog()
    yield d
    d.close()
    d.deleteLater()
    app.processEvents()


def test_pages(dialog):
    titles = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
    assert titles == ["User guide", "Shortcuts", "How it works", "About", "Licences"]
    for page in titles:
        dialog.open(page)
        assert dialog.isVisible() and dialog.page() == page
    dialog.open("First steps")  # as the window called it before
    assert dialog.page() == "User guide"


def test_the_guide_is_drawn_with_its_pictures(dialog):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QTextDocument
    for d, text in ((dialog.guide, GUIDE), (dialog.how, HOW)):
        d.load()
        assert "Contents" in d.view.toPlainText() and "**" not in d.view.toPlainText()
        for name in re.findall(r"\((media/[^)]+)\)", text):
            img = d.view.loadResource(QTextDocument.ResourceType.ImageResource.value, QUrl(name))
            assert not img.isNull() and img.width() <= 540 * d.devicePixelRatioF() + 1, name
    picture = QTextDocument.ResourceType.ImageResource.value
    assert dialog.guide.view.loadResource(picture, QUrl("https://example.org/a.png")) is None


def test_links_and_search(dialog):
    from PySide6.QtCore import QUrl
    dialog.open("User guide")
    for w in (dialog.guide.back_b, dialog.guide.top_b, dialog.guide.find):  # (nothing lies over them)
        assert dialog.guide.childAt(w.geometry().center()) is w
    dialog.guide.view.anchorClicked.emit(QUrl("#7-the-files-it-writes"))
    at = dialog.guide.view.verticalScrollBar().value()
    assert at > 0 and dialog.guide.back_b.isEnabled()
    dialog.guide.back()
    assert dialog.guide.view.verticalScrollBar().value() == 0
    dialog.guide.view.anchorClicked.emit(QUrl("how-it-works.md#14-known-limits"))
    assert dialog.page() == "How it works" and dialog.how.view.verticalScrollBar().value() > 0
    dialog.how.view.anchorClicked.emit(QUrl("user-guide.md"))
    assert dialog.page() == "User guide"
    dialog.guide.find.setText("onion")
    dialog.guide.find_next()
    assert dialog.guide.view.textCursor().selectedText().lower() == "onion"


def test_a_missing_document_says_so(dialog, monkeypatch):
    def gone(_name):
        raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(documents, "text", gone)
    dialog.guide.load()
    assert "This document is not here" in dialog.guide.view.toPlainText()

"""What the builds and releases are made with: licences, what goes into the program, Windows' files, the release scripts' checks."""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tpn, dlls = _script("third_party_notices"), _script("check_windows_dlls")


# ------------------------------------------------------------------ licences
def _build(tmp_path, files=(), modules=()):
    """PyInstaller's lists of a small build: (name in the build, source)."""
    build = tmp_path / "build"
    build.mkdir(exist_ok=True)
    (build / "COLLECT-00.toc").write_text(repr(([(d, str(s), "BINARY") for d, s in files],)), encoding="utf-8")
    (build / "PYZ-00.toc").write_text(repr((str(build / "PYZ-00.pyz"), [(d, str(s), "PYMODULE") for d, s in modules])),
                                      encoding="utf-8")
    return build


def _titles(text):
    return [ln.strip() for ln in text.split("its own licence:\n\n")[1].split("\n\n")[0].splitlines()]


def test_every_part_of_the_program_with_its_licence_text(tmp_path):
    import cv2
    import numpy
    import planetary_imager

    text, wrong = tpn.notices(_build(
        tmp_path, [("cv2\\cv2.pyd", next(Path(cv2.__file__).parent.glob("cv2*.*"))), ("planetary_stacker\\x.svg", ROOT / "x.svg")],
        [("numpy", numpy.__file__), ("planetary_imager", planetary_imager.__file__), ("json", Path(sys.base_prefix) / "json"),
         ("setuptools._x", "-")]))
    assert not wrong
    titles = _titles(text)
    assert [t.split()[0] for t in titles] == ["NumPy", "OpenCV", "Planetary", "Python"]
    assert f"NumPy {numpy.__version__} - BSD" in titles
    for words in ("Apache License", "The Planetary Imager contributors", "NumPy Developers", "PYTHON SOFTWARE FOUNDATION LICENSE",
                  "The OpenSSL license", "libffi", "Zstandard", "NASA"):
        assert words.lower() in text.lower(), words


def test_ffmpeg_comes_with_its_licence_and_its_source(tmp_path, monkeypatch):
    """On Windows its plugin is left out; on Linux OpenCV cannot do without it."""
    lib = tmp_path / "libavcodec-1a2b.so.63.1.102"
    lib.write_bytes(b"x")
    monkeypatch.setattr(tpn, "package_files", lambda: {lib.resolve(): "opencv-python-headless"})
    text, wrong = tpn.notices(_build(tmp_path, [(f"opencv_python_headless.libs/{lib.name}", lib)]))
    assert not wrong and [t.split()[0] for t in _titles(text)] == ["FFmpeg", "OpenCV"]
    for words in ("FFmpeg is redistributed", "GNU LESSER GENERAL PUBLIC LICENSE", "https://ffmpeg.org/releases/", "libaom", "WebM Project"):
        assert words in text, words


def test_qt_comes_with_the_lgpl_its_source_and_its_own_third_parties(tmp_path):
    PySide6, shiboken6 = pytest.importorskip("PySide6"), pytest.importorskip("shiboken6")
    text, wrong = tpn.notices(_build(tmp_path, [], [("PySide6", PySide6.__file__), ("shiboken6", shiboken6.__file__)]))
    assert not wrong
    assert len(_titles(text)) == 1  # its two packages: one entry
    for words in ("GNU LESSER GENERAL PUBLIC LICENSE", "GNU GENERAL PUBLIC LICENSE", "download.qt.io/archive/qt/",
                  "FreeType", "HarfBuzz", "libpng", "PCRE2", "libtiff", "WebP", "Planetary Stacker uses Qt"):
        assert words in text, words
    assert "commercial licence" not in text.lower()


def test_microsofts_runtime_is_named(tmp_path):
    dll = tmp_path / "VCRUNTIME140.dll"
    dll.write_bytes(b"x")
    text, wrong = tpn.notices(_build(tmp_path, [("VCRUNTIME140.dll", dll)]))
    assert not wrong and _titles(text) == ["Microsoft Visual C++ runtime"]


def test_the_build_stops_on_what_has_no_licence(tmp_path, monkeypatch, capsys):
    pytest.importorskip("_pyinstaller_hooks_contrib")  # (only where the program is built)
    stray = tmp_path / "somewhere" / "stray.dll"
    stray.parent.mkdir()
    stray.write_bytes(b"x")
    build, out = _build(tmp_path, [("stray.dll", stray)]), tmp_path / "out.txt"
    monkeypatch.setattr(sys, "argv", ["x", str(build), str(out)])
    assert tpn.main() == 1 and not out.exists()
    assert "stray.dll" in capsys.readouterr().err
    # a package that brings no licence text
    monkeypatch.setattr(tpn, "package_files", lambda: {stray.resolve(): "pyinstaller-hooks-contrib"})
    monkeypatch.setattr(tpn, "package_texts", lambda name, files: [])
    monkeypatch.setattr(tpn.metadata, "version", lambda name: "1")
    assert any("no licence text: PyInstaller's start-up code" in w for w in tpn.notices(build)[1])
    (tmp_path / "empty").mkdir()
    assert tpn.notices(tmp_path / "empty")[1]  # nothing to read: not "nothing to tell"


def test_the_systems_libraries_are_not_pythons():
    usr, tools = PurePosixPath("/usr"), PurePosixPath("/opt/python/3.14/x64")
    for p in ("/usr/lib/python3.14/lib-dynload/_ssl.so", "/usr/lib/x86_64-linux-gnu/libpython3.14.so.1.0"):
        assert tpn.of_python(PurePosixPath(p), usr), p
    assert not tpn.of_python(PurePosixPath("/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0.0.0"), usr)
    assert tpn.of_python(tools / "lib/libsomething.so", tools)
    assert not tpn.of_python(PurePosixPath("/usr/lib/libxcb.so.1"), tools)


def test_parts_of_qt_under_other_licences_stop_the_build():
    for name in ("Qt6VirtualKeyboard.dll", "qtvirtualkeyboardplugin.dll", "libQt6Charts.so.6", "Qt6Quick3D.dll"):
        assert tpn.QT_GPL_ONLY.match(name), name
    for name in ("Qt6Pdf.dll", "Qt6WebEngineCore.dll", "libQt6Qml.so.6", "Qt6Multimedia.dll"):
        assert tpn.QT_NOT_COVERED.match(name), name
    for name in ("Qt6Core.dll", "Qt6Svg.dll", "QtWidgets.pyd", "qtuiotouchplugin.dll", "libQt6WaylandClient.so.6"):
        assert not tpn.QT_GPL_ONLY.match(name) and not tpn.QT_NOT_COVERED.match(name), name


# ------------------------------------------------------------------ what goes in
def _of_spec(name: str):
    """A constant of packaging/planetary-stacker.spec (which only PyInstaller can run)."""
    tree = ast.parse((ROOT / "packaging" / "planetary-stacker.spec").read_text(encoding="utf-8"))
    value = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == name)
    return eval(compile(ast.Expression(value), "spec", "eval"), {"re": re})  # noqa: S307 - our own file


def test_what_is_left_out_of_the_build():
    out = _of_spec("LEAVE_OUT")
    for name in ("cv2/opencv_videoio_ffmpeg510_64.dll", "PySide6/opengl32sw.dll", "PySide6/translations/qt_de.qm",
                 "PySide6/Qt/translations/qt_de.qm", "PySide6/plugins/imageformats/qpdf.dll", "PySide6/Qt/plugins/imageformats/libqpdf.so",
                 "PySide6/Qt/plugins/platforminputcontexts/libqtvirtualkeyboardplugin.so", "PySide6/Qt6QmlModels.dll", "libQt6Pdf.so.6",
                 "PySide6/Qt/lib/libQt6VirtualKeyboardSettings.so.6", "PySide6/Qt6Quick.dll"):
        assert out.fullmatch(name), name
    for name in ("cv2/cv2.pyd", "PySide6/Qt6Core.dll", "PySide6/plugins/imageformats/qwebp.dll", "PySide6/Qt/lib/libQt6Gui.so.6",
                 "PySide6/Qt/plugins/platforminputcontexts/libibusplatforminputcontextplugin.so", "libQt6XcbQpa.so.6",
                 "opencv_python_headless.libs/libavcodec-1.so.63"):
        assert not out.fullmatch(name), name


def _imports():
    """(file, module) of everything this program imports, also inside its functions, with full names."""
    for f in sorted((ROOT / "src").rglob("*.py")):
        package = f.relative_to(ROOT / "src").parent.parts
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                yield from ((f, a.name) for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                above = package[:len(package) - n.level + 1] if n.level else ()
                yield f, ".".join([*above, *([n.module] if n.module else [])])


def test_the_program_uses_nothing_that_is_left_out():
    """The modules the build does not get, such as the imager's window and camera drivers, are not imported by this program."""
    left_out = set(_of_spec("EXCLUDES"))
    assert "planetary_imager.hardware.ascom" in left_out
    for f, name in _imports():
        used = {name.rsplit(".", k)[0] for k in range(name.count(".") + 1)}
        assert not used & left_out, f"{f.name} imports {name}: take it out of EXCLUDES in packaging/planetary-stacker.spec"


def test_every_part_that_is_imported_is_there():
    """Many imports are inside functions, where a part that is missing shows only when it is used."""
    src = ROOT / "src"
    missing = {f"{f.relative_to(src).as_posix()} imports {name}" for f, name in _imports() if name.startswith("planetary_stacker.")
               and not (src / f"{name.replace('.', '/')}.py").is_file() and not (src / name.replace(".", "/") / "__init__.py").is_file()}
    assert not missing


# ------------------------------------------------------------------ Windows without Microsoft's runtime
def test_runtime_files_are_missing_even_if_this_computer_has_them(tmp_path, monkeypatch):
    system, dist = tmp_path / "System32", tmp_path / "dist"
    needs = {"planetary-stacker.exe": ["kernel32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"], "_internal/VCRUNTIME140.dll": [],
             "_internal/a.pyd": ["vcruntime140.dll", "mfc140u.dll", "kernel32.dll"], "_internal/x.dll": ["other.dll"]}
    for f in needs:
        (dist / f).parent.mkdir(parents=True, exist_ok=True)
        (dist / f).write_bytes(b"x")
    system.mkdir()
    for n in ("kernel32.dll", "mfc140u.dll"):  # (the last one: installed by some other program)
        (system / n).write_bytes(b"x")
    monkeypatch.setattr(dlls, "needs", lambda p: set(needs[p.relative_to(dist).as_posix()]))
    missing = dlls.missing(dist, system)
    assert [m.split(" needs ")[1] for m in missing] == ["mfc140u.dll", "other.dll"]


# ------------------------------------------------------------------ the shell scripts
def _bash() -> str | None:
    found = shutil.which("bash")  # (Windows' own bash.exe is that of its Linux system)
    return None if found is None or re.search(r"system32|windowsapps", found, re.I) else found


def _sh(folder: Path, code: str):
    return subprocess.run([_bash(), "-c", f"source scripts/common.sh; {code}"], cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", stdin=subprocess.DEVNULL, timeout=60)


@pytest.fixture
def repo(tmp_path):
    """A small repository of its own, as from GitHub, with the scripts."""
    if _bash() is None or shutil.which("git") is None:
        pytest.skip("needs bash and git")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "common.sh", tmp_path / "scripts")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## 0.2.0 — unreleased\n\nNew: a.\n\n## 0.1.0 — 2027-01-01\n\nOld.\n", encoding="utf-8")

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-b", "main")
    git("remote", "add", "origin", "https://github.com/owner/project.git")
    git("config", "user.name", "owner")
    git("config", "user.email", "owner@example.org")
    git("commit", "--allow-empty", "-m", "first")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    return tmp_path, git


def test_the_changelogs_text_of_one_version(repo):
    folder, _ = repo
    assert _sh(folder, "release_notes 0.2.0").stdout.strip() == "New: a."
    assert _sh(folder, "release_notes 0.1.0").stdout.strip() == "Old."
    assert _sh(folder, "release_notes 0.2").stdout.strip() == ""


def test_the_release_page_gets_no_line_breaks_inside_a_sentence(repo):
    """GitHub shows every line break of a release's text; the changelog is wrapped."""
    folder, _ = repo
    text = ("# Changelog\n\n## 0.3.0 — unreleased\n\nThe third\nversion.\n\n**New**\n\n* **One** that is\n  long.\n* Two\n  - below\n    it\n\n"
            "1. First\n2. Second\n\n| a | b |\n|---|---|\n| c | d |\n\n```\nas\n  it is\n```\n\n## 0.2.0 — 2027-01-01\n\nOld.\n")
    (folder / "CHANGELOG.md").write_text(text, encoding="utf-8")
    assert _sh(folder, "release_notes 0.3.0").stdout.strip("\n") == (
        "The third version.\n\n**New**\n\n* **One** that is long.\n* Two\n  - below it\n\n1. First\n2. Second\n\n"
        "| a | b |\n|---|---|\n| c | d |\n\n```\nas\n  it is\n```")


def test_a_release_only_as_the_repositorys_owner(repo):
    """The computer's Git may be set to another account."""
    folder, git = repo
    git("commit", "--allow-empty", "-m", "second")
    r = _sh(folder, "check_identity && echo fine")
    assert r.stdout.strip() == "fine", r.stderr
    git("config", "user.name", "somebody")
    r = _sh(folder, "check_identity && echo fine")
    assert r.returncode == 1 and "as somebody" in r.stderr and "not as owner" in r.stderr
    git("commit", "--allow-empty", "-m", "third")
    git("config", "user.name", "owner")
    r = _sh(folder, "check_identity && echo fine")
    assert r.returncode == 1 and "somebody" in r.stderr and "fine" not in r.stdout


def test_the_workflows_use_what_is_there():
    for f in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = f.read_text(encoding="utf-8")
        for name in re.findall(r"\bscripts/[\w.]+", text) + re.findall(r"uses: \./(\S+)", text):
            assert (ROOT / name).is_file(), f"{f.name}: {name}"
        assert "secrets." not in text  # (only the standard token)
        assert "permissions:\n  contents: read" in text
        assert "branches:" not in text and "pull_request" not in text  # (a push alone starts nothing: only a tag, or by hand)


def test_the_imager_is_at_a_fixed_commit():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'"planetary-imager @ git\+https://github\.com/sorenmik/planetary_imager@[0-9a-f]{40}"', text)


def _newer_than_311(source: str) -> list[int]:
    """The lines with f-strings that only Python 3.12 and newer can read: a quote of the string's own kind, a backslash, a
    comment or a line break inside the braces."""
    import io
    import tokenize
    lines, open_ = [], []  # open_: [its quote, how many braces are open] of each f-string we are in
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            quote = tok.string.lstrip("rRfF")
            if open_ and open_[-1][1] and quote[0] == open_[-1][0][0]:
                lines.append(tok.start[0])
            open_.append([quote, 0])
        elif tok.type == tokenize.FSTRING_END:
            open_.pop()
        elif open_ and tok.type == tokenize.OP and tok.string in "{}":
            open_[-1][1] += 1 if tok.string == "{" else -1
        elif open_ and open_[-1][1] and tok.type != tokenize.FSTRING_MIDDLE:
            quote = open_[-1][0]
            text = tok.string.lstrip("rRbBuU")
            if (tok.type == tokenize.STRING and (text[0] == quote[0] or "\\" in tok.string)) or tok.type == tokenize.COMMENT \
                    or (tok.type == tokenize.NL and len(quote) == 1):
                lines.append(tok.start[0])
    return lines


def test_the_code_can_be_read_by_python_3_11():
    """pyproject.toml and README.md promise 3.11; the tests on GitHub run with a newer one."""
    assert 'requires-python = ">=3.11"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info < (3, 12):
        pytest.skip("this Python has read the code already")
    assert _newer_than_311('f"{a["k"]}"') and _newer_than_311('f"{a(1,\n 2)}"') and _newer_than_311('f"{f"{a}"}"')
    assert not _newer_than_311("f\"{a['k']} {f'{a}'} {{}}\"\nf'''{a(1,\n 2)}'''")
    wrong = []
    for folder in ("src", "scripts", "packaging", "tests"):
        for p in sorted((ROOT / folder).rglob("*.py")):
            source = p.read_text(encoding="utf-8")
            ast.parse(source, feature_version=(3, 11))
            wrong += [f"{p.relative_to(ROOT).as_posix()}:{n}" for n in _newer_than_311(source)]
    assert not wrong, f"only Python 3.12 and newer can read these f-strings: {', '.join(wrong)}"


def test_what_the_build_leaves_out_is_not_needed():
    """The window, its Help and the command line import none of the modules that the build leaves out. (A build without a module of
    the imager's that its Help window needs could not open the window at all.)"""
    spec = (ROOT / "packaging" / "planetary-stacker.spec").read_text(encoding="utf-8")
    tree = ast.parse(spec)
    left_out = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "EXCLUDES")
    names = [n.value for n in ast.walk(left_out) if isinstance(n, ast.Constant) and n.value.startswith("planetary_imager.")]
    assert "planetary_imager.gui.main_window" in names
    code = ("import sys, planetary_stacker.cli, planetary_stacker.gui.main_window, planetary_stacker.gui.help_dialog; "
            f"print([m for m in {names!r} if m in sys.modules])")
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"

"""Fetch the licence texts that the libraries' own packages leave out, into packaging/licences/.

    python scripts/update_licences.py [qt.txt ...]       all of them, or the ones named

Most Python packages bring their licence, and scripts/third_party_notices.py takes it from there. These do not:

  qt.txt        Qt and Qt for Python: LGPL v3 with the GPL v3 it refers to (their wheels hold only the commercial one),
                and the notices of the third-party code inside Qt (its qt_attribution.json files)
  python.txt    the libraries in Python's own downloads (OpenSSL, libffi, expat, zlib ...), xz and Zstandard
  icu.txt       ICU, which the Linux wheels of Qt bring along
  ffmpeg.txt    where the source code of the FFmpeg inside OpenCV's package is, and the licences of the video coders in it that
                OpenCV's own list leaves out
  wgpu.txt      wgpu-native, the library inside the package wgpu, and the Rust packages (crates) it is built from

The files are in git. Run this again when Qt, Python or OpenCV goes to a new version (the build warns about it): it takes
the texts for the versions installed in .venv, from the projects' own repositories.
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import platform
import posixpath
import re
import sys
import tarfile
import tomllib
import urllib.request
from importlib import metadata
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "packaging" / "licences"
RAW = "https://raw.githubusercontent.com"
#: the Qt repositories whose libraries or plugins go into the build
QT_REPOS = ("qtbase", "qtsvg", "qtimageformats")
#: attributions that no program built with Qt contains (Qt's build system, other systems, its tests)
QT_LEAVE_OUT = {"android-native-style", "android-gradle-wrapper", "cocoa-platform-plugin", "dejayvu", "sqlite",
                "cmake-runcmake-test-modules", "qeventdispatcher_cf"}
RULE = "-" * 78


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - fixed https addresses
        return r.read()


def text(url: str) -> str:
    return get(url).decode("utf-8", errors="replace").replace("\r\n", "\n").strip("\n")


def as_list(v) -> list:
    return v if isinstance(v, list) else [v] if v else []


def qt_attributions(repo: str, tag: str) -> list[tuple[dict, list[str]]]:
    """(attribution, addresses of its licence texts) of the third-party code in one of Qt's repositories."""
    tree = json.loads(get(f"https://api.github.com/repos/qt/{repo}/git/trees/{tag}?recursive=1"))
    if tree.get("truncated"):
        raise SystemExit(f"{repo}: the list of files is cut short")
    paths = {e["path"] for e in tree["tree"]}
    base = f"{RAW}/qt/{repo}/{tag}/"
    files = sorted(p for p in paths if p.endswith("/qt_attribution.json") and not p.startswith(("tests/", "cmake/")))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda p: get(base + p), files))
    out = []
    for path, raw in zip(files, texts, strict=True):
        for a in as_list(json.loads(raw, strict=False)):
            if a["Id"] in QT_LEAVE_OUT or "libs" not in a.get("QtParts", ["libs"]):
                continue
            own = [posixpath.normpath(posixpath.join(posixpath.dirname(path), f))
                   for f in as_list(a.get("LicenseFile")) + as_list(a.get("LicenseFiles"))]
            if not own:  # no file of its own: the licence's general text
                own = [f"LICENSES/{n}.txt" for n in a["LicenseId"].replace("(", " ").replace(")", " ").split()
                       if n not in ("AND", "OR", "WITH")]
            missing = [f for f in own if f not in paths]
            if missing:
                raise SystemExit(f"{repo} {tag}: {a['Id']}: no such licence file: {', '.join(missing)}")
            out.append((a, [base + f for f in own]))
    return out


def qt(version: str) -> str:
    tag = f"v{version}"
    found = [a for repo in QT_REPOS for a in qt_attributions(repo, tag)]
    urls = sorted({u for _, us in found for u in us})
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        texts = dict(zip(urls, pool.map(text, urls), strict=True))
    groups: dict[tuple[str, ...], list[dict]] = {}  # the same licence text: printed once, under all its names
    for a, us in found:
        groups.setdefault(tuple(dict.fromkeys(texts[u] for u in us)), []).append(a)
    lic = f"{RAW}/qt/qtbase/{tag}/LICENSES"
    parts = [f"Qt {version}", "",
             "Planetary Stacker uses Qt and Qt for Python (PySide6, Shiboken) under the GNU Lesser General Public "
             "License,\nversion 3. They are unchanged, as published by The Qt Company:\n",
             f"  Qt's source code:             https://download.qt.io/archive/qt/{version.rsplit('.', 1)[0]}/{version}/",
             f"  Qt for Python's source code:  https://download.qt.io/official_releases/QtForPython/pyside6/"
             f"PySide6-{version}-src/\n",
             "Copyright (C) The Qt Company Ltd. and other contributors.\n",
             "You may replace them with your own build of the same version: they are separate files in the program's\n"
             "folder (_internal/PySide6 and _internal/shiboken6). Planetary Stacker's own source code, with the script\n"
             "that builds the program, is at https://github.com/sorenmik/planetary_stacker.\n",
             RULE, "", text(f"{lic}/LGPL-3.0-only.txt"), "", RULE, "", text(f"{lic}/GPL-3.0-only.txt"), "", RULE, "",
             "Third-party code inside Qt", ""]
    for body, attributions in groups.items():
        parts.append(RULE)
        for a in attributions:
            c = "\n    ".join(x.strip() for x in "\n".join(as_list(a.get("Copyright"))).splitlines() if x.strip())
            parts.append(f"{a['Name']} ({a['License']})" + (f"\n    {c}" if c else ""))
        parts += ["", "\n\n".join(body), ""]
    return "\n".join(parts)


def python(version: str) -> str:
    return "\n".join([
        f"Python {version}: the software it includes (from its documentation, Doc/license.rst)", "",
        text(f"{RAW}/python/cpython/v{version}/Doc/license.rst"), "", RULE, "XZ Utils (liblzma, in _lzma)", "",
        text(f"{RAW}/tukaani-project/xz/v5.8.1/COPYING"), "", RULE, "Zstandard (in _zstd)", "",
        text(f"{RAW}/facebook/zstd/v1.5.7/LICENSE"), ""])


def ffmpeg(version: str) -> str:
    build = version.rsplit(".", 1)[1]  # (opencv-python names its releases by the last number)
    aom = "https://aomedia.googlesource.com/aom/+/refs/tags/v3.15.3"
    return "\n".join([
        f"FFmpeg, inside OpenCV {version}", "",
        "OpenCV's Python package contains FFmpeg (libavcodec, libavformat, libavutil, libswscale and others) under the GNU Lesser\n"
        "General Public License, version 2.1 or later, built without its GPL parts. The licence's text is in the part on OpenCV. The\n"
        "libraries are unchanged. They are separate files in the program's folder (_internal/cv2 on Windows,\n"
        "_internal/opencv_python_headless.libs on Linux), and you may replace them with your own build of the same version.\n",
        "  FFmpeg's source code:           https://ffmpeg.org/releases/ (the version is named in the scripts below)",
        f"  How it was built for Linux:     https://github.com/opencv/opencv-python/tree/{build}/docker",
        "  How it was built for Windows:   https://github.com/opencv/opencv_3rdparty/tree/ffmpeg/5.x_20261026/ffmpeg", "",
        "It uses these libraries for single kinds of video:", "",
        RULE, "libvpx (VP8, VP9)", "", text(f"{RAW}/webmproject/libvpx/v1.15.2/LICENSE"), "",
        text(f"{RAW}/webmproject/libvpx/v1.15.2/PATENTS"), "",
        RULE, "libaom (AV1)", "", *(base64.b64decode(get(f"{aom}/{f}?format=TEXT")).decode().strip() + "\n" for f in ("LICENSE", "PATENTS")),
        RULE, "dav1d (AV1)", "", text("https://code.videolan.org/videolan/dav1d/-/raw/1.5.4/COPYING"), ""])


def crate(name: str, version: str) -> tuple[str, str, list[str]]:
    """(its line in the list, its licence, the licence texts it brings) of a Rust package. Where there is a choice, MIT is taken."""
    with tarfile.open(fileobj=io.BytesIO(get(f"https://static.crates.io/crates/{name}/{name}-{version}.crate")), mode="r:gz") as t:
        files = {m.name.split("/", 1)[1]: m for m in t.getmembers() if m.isfile() and "/" in m.name}

        def read(f: str) -> str:
            return t.extractfile(files[f]).read().decode("utf-8", errors="replace").replace("\r\n", "\n").strip()

        about = tomllib.loads(read("Cargo.toml"))["package"]
        licence = about.get("license", "").replace("/", " OR ")
        mine = [f for f in files if re.match(r"(licen[cs]e|copying|copyright|notice|unlicense)", f, re.I)]
        choice = [f for f in mine if "mit" in f.lower()] if re.search(r"\bMIT\b", licence) and " AND " not in licence else []
        texts = [read(f) for f in sorted(choice or mine)]
    who = ", ".join(re.sub(r"\s*<[^>]*>", "", a) for a in about.get("authors", []))
    return f"{name} {version} ({licence or 'see the text'})" + (f", by {who}" if who else ""), licence, texts


def wgpu(version: str) -> str:
    source = Path(str(metadata.distribution("wgpu").locate_file("wgpu/backends/wgpu_native/__init__.py")))
    native = re.search(r'__version__ = "([\d.]+)"', source.read_text(encoding="utf-8"))[1]
    base = f"{RAW}/gfx-rs/wgpu-native/v{native}"
    lock = tomllib.loads(text(f"{base}/Cargo.lock"))["package"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda p: crate(p["name"], p["version"]), (p for p in lock if "source" in p)))
    groups: dict[tuple[str, ...], list[str]] = {}
    for line, licence, texts in got:
        if not texts:  # it names its licence, and brings no text: the general one
            first = next((n for n in ("MIT", "Apache-2.0", "Zlib", "BSD-3-Clause", "ISC", "CC0-1.0", "Unlicense") if n in licence), None)
            if first is None:
                raise SystemExit(f"no licence text: {line}")
            texts = [text(f"{RAW}/spdx/license-list-data/main/text/{first}.txt")]
        groups.setdefault(tuple(texts), []).append(line)
    parts = [f"wgpu-native {native}, inside wgpu {version}", "",
             "The library is under the Apache License 2.0 or the MIT licence, whichever you choose. It is unchanged, as published by the\n"
             "wgpu project (https://github.com/gfx-rs/wgpu-native).", "", text(f"{base}/LICENSE.MIT"), "", RULE, "",
             "The Rust packages it is built from (all that its list names, also those that only other systems or its building need):", ""]
    for texts, lines in sorted(groups.items(), key=lambda kv: kv[1][0]):
        parts += [RULE, *lines, "", "\n\n".join(texts), ""]
    return "\n".join(parts)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"qt.txt": lambda: qt(metadata.version("PySide6")),
            "python.txt": lambda: python(platform.python_version()),
            "icu.txt": lambda: text(f"{RAW}/unicode-org/icu/release-73-2/icu4c/LICENSE") + "\n",
            "ffmpeg.txt": lambda: ffmpeg(metadata.version("opencv-python-headless")),
            "wgpu.txt": lambda: wgpu(metadata.version("wgpu"))}
    for name in sys.argv[1:] or jobs:
        body = jobs[name]()
        (OUT / name).write_text(body, encoding="utf-8", newline="\n")
        print(f"{name}: {len(body) / 1000:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

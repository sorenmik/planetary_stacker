# -*- mode: python ; coding: utf-8 -*-
"""What goes into the downloaded program. Run by scripts/make_executable.sh, which makes the Moon maps first and tries the result.

On Windows there are two programs in the folder, with everything else shared: planetary-stacker.exe opens the window, and
planetary-stacker-cli.exe is for the command line (a program without a console of its own cannot write to the terminal)."""
import re
import sys
from pathlib import Path

import planetary_imager
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
IMAGER = Path(planetary_imager.__file__).parent
MOON_MAPS = ROOT / "build" / "moon-maps"  # scripts/make_moon_maps.py
NAME = "planetary-stacker"
VERSION = re.search(r'^__version__ = "(.*)"', (ROOT / "src/planetary_stacker/__init__.py").read_text(encoding="utf-8"), re.M)[1]

#: never used, or not wanted in the program
EXCLUDES = [
    "tkinter", "matplotlib", "pytest", "_pytest", "setuptools", "pygments",  # (pulled in by the libraries' own tests and examples)
    "PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtTest", "PySide6.QtNetwork",
    # the imager is only a library here. Its window, cameras and mounts are named in what we use of it, for type checking or for
    # buttons that this program does not have
    "planetary_imager.gui.main_window", "planetary_imager.gui.tabs", "planetary_imager.hardware.cameras", "planetary_imager.hardware.detect",
    "planetary_imager.hardware.connections",
    *(f"planetary_imager.hardware.{m}" for m in ("alpaca", "ascom", "ascom_common", "indi", "ioptron", "lx200", "nexstar", "synscan",
                                                "synscan_altaz")),
    "serial", "win32com", "pythoncom", "pywintypes", "win32api", "win32pdh", "win32ui", "pywin",
]

#: Windows: OpenCV's FFmpeg plugin (41 MB, 17 MB in the .zip). Only for saving MP4 and WebM and for reading some compressed AVI files; without
#: it the program does not offer the first and says what to do about the second. It may go in (LGPL v2.1, its notice is ready in
#: packaging/licences/ffmpeg.txt). On Linux OpenCV does not start without FFmpeg, so there it is always in
FFMPEG_ON_WINDOWS = True

#: files left out of what PyInstaller collects: that plugin, Qt's software OpenGL, its translations (the program is in English), and the
#: Qt Quick / QML / PDF / virtual keyboard libraries that only the PDF image plugin and the virtual keyboard input plugin pull in (the
#: virtual keyboard is only free under the GPL). The smoke test starts the program without them, so anything still needed shows up there
LEAVE_OUT = re.compile(
    r"(cv2/opencv_videoio_ffmpeg[^/]*\.dll|PySide6/opengl32sw\.dll|PySide6/(Qt/)?translations/.*"
    r"|.*/imageformats/(lib)?qpdf\.(dll|so)|.*/platforminputcontexts/(lib)?qtvirtualkeyboardplugin\.(dll|so)"
    r"|(.*/)?(lib)?Qt6(Pdf|VirtualKeyboard\w*|Quick|Qml|QmlMeta|QmlModels|QmlWorkerScript)\.(dll|so(\.\d+)*))", re.I)


def wanted(entry) -> bool:
    name = entry[0].replace("\\", "/")
    return not LEAVE_OUT.fullmatch(name) or (FFMPEG_ON_WINDOWS and "opencv_videoio_ffmpeg" in name)


def modules(package: str, *without: str) -> list[str]:
    return collect_submodules(package, filter=lambda name: not name.startswith(tuple(f"{package}.{w}" for w in without)))


datas = [
    (str(IMAGER / "gui" / "icons"), "planetary_imager/gui/icons"),  # the theme's arrows
    (str(IMAGER / "lunar" / "data" / "moon_features.csv"), "planetary_imager/lunar/data"),  # IAU lunar feature names
    (str(IMAGER / "bodies" / "data"), "planetary_imager/bodies/data"),  # fitted orbits of moons
    (str(MOON_MAPS / "*.npz"), "planetary_imager/lunar/data"),  # NASA's maps, public domain
    *collect_data_files("pyqtgraph", excludes=["examples/*", "examples/**/*"]),
    *collect_data_files("planetary_stacker"),  # whatever lies beside our modules (pictures, recipes)
    *[(str(ROOT / "docs" / name), "planetary_stacker/docs") for name in ("user-guide.md", "how-it-works.md")],  # for the Help window
    (str(ROOT / "docs" / "media" / "*.webp"), "planetary_stacker/docs/media"),  # their pictures
]
# what is imported by name, or only when it is needed. (bench: the test bench, for developers)
hidden = modules("pyqtgraph", "examples", "opengl", "jupyter") + modules("planetary_stacker", "bench")

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT / "src"), str(IMAGER.parent)],
    datas=datas,
    hiddenimports=hidden,
    excludes=EXCLUDES,
)
a.binaries = [e for e in a.binaries if wanted(e)]
a.datas = [e for e in a.datas if wanted(e)]
pyz = PYZ(a.pure)


def version_info(file: str, what: str):
    """The version in the .exe's Properties → Details (and in crash reports)."""
    if sys.platform != "win32":
        return None
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct,
                                                     VSVersionInfo)

    nums = tuple(int(n) for n in re.match(r"(\d+)\.(\d+)\.(\d+)", VERSION).groups()) + (0,)
    strings = {"CompanyName": "", "FileDescription": what, "FileVersion": VERSION, "InternalName": NAME, "LegalCopyright": "MIT licence",
               "OriginalFilename": file, "ProductName": "Planetary Stacker", "ProductVersion": VERSION}
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
        kids=[StringFileInfo([StringTable("040904B0", [StringStruct(k, v) for k, v in strings.items()])]),
              VarFileInfo([VarStruct("Translation", [1033, 1200])])])


def program(name: str, console: bool, what: str):
    return EXE(pyz, a.scripts, exclude_binaries=True, name=name, console=console, upx=False, version=version_info(f"{name}.exe", what))


if sys.platform == "win32":
    programs = [program(NAME, False, "Planetary Stacker"), program(f"{NAME}-cli", True, "Planetary Stacker, command line")]
else:
    programs = [program(NAME, True, "Planetary Stacker")]
COLLECT(*programs, a.binaries, a.datas, upx=False, name=NAME)

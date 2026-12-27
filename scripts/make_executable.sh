#!/usr/bin/env bash
# Build the stand-alone program with PyInstaller for the current OS (Windows or Linux) and processor (x64 or ARM64).
# PyInstaller cannot cross-compile: run this on Windows for the .exe, on Linux for the Linux build, on ARM64 Linux for that one.
#
#   scripts/make_executable.sh                 folder + archive in dist/
#   scripts/make_executable.sh --no-window     do not open the window in the smoke test (while it cannot run yet)
#
# Python: $PLANETARY_PYTHON, .venv or the imager's .venv, as in scripts/py.sh; when none of them has what it takes, .venv is made.
# What goes in: packaging/planetary-stacker.spec. Output: dist/planetary-stacker-<version>-<os>-<arch>.zip (Windows) or .tar.gz (Linux).
# The last line printed is the path of the archive (used by make_release.sh).
set -euo pipefail
source "$(dirname "$0")/common.sh"

WINDOW=1
for a in "$@"; do
    case "$a" in
        --no-window) WINDOW=0 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) die "unknown option: $a" ;;
    esac
done

OS="$(detect_os)"
ARCH="$(detect_arch)"
[ "$OS" = windows ] || [ "$OS" = linux ] || warn "untested platform: $OS"

ensure_python "gui,build,gpu"
check_imager_version
VERSION="$(app_version)"
NAME="planetary-stacker"
STEM="$NAME-$VERSION-$OS-$ARCH"
DIST="dist/$NAME"
BUILD="build/$NAME"
cd "$REPO_ROOT"

info "Building $NAME $VERSION for $OS/$ARCH"
rm -rf "$BUILD" "$DIST"
# the Moon maps (from NASA, public domain)
run_py scripts/make_moon_maps.py || die "could not make the Moon maps"

# offscreen: PyInstaller imports pyqtgraph's modules to list them, and one of its examples opens a Qt application, which
# aborts on a Linux machine without a screen (GitHub's)
QT_QPA_PLATFORM=offscreen run_py -c '
import os, sys
if sys.platform == "win32":
    # PyInstaller takes a DLL from the first PATH folder that has one, and other programs put their own copies on
    # PATH: a build got OpenSSL from HP One Agent (and lost HTTPS), another from a MySQL server. So it only sees
    # the folders of Python and of Windows. (Without an OpenSSL there, Qt uses that of Windows; our downloads use Python.)
    win = os.environ["SYSTEMROOT"]
    os.environ["PATH"] = ";".join([os.path.join(sys.base_prefix, "DLLs"), sys.base_prefix, os.path.join(win, "System32"), win])
from PyInstaller.__main__ import run
run(sys.argv[1:])' --noconfirm --clean --log-level WARN --distpath dist --workpath build "packaging/$NAME.spec"

# --- locate the result -------------------------------------------------------------
# CLI: the program that writes to the terminal (Windows has one of its own for that)
EXE="$DIST/$NAME"
CLI="$EXE"
[ "$OS" = windows ] && { EXE="$DIST/$NAME.exe"; CLI="$DIST/$NAME-cli.exe"; }
for f in "$EXE" "$CLI"; do [ -f "$f" ] || die "PyInstaller did not produce $f"; done

# --- smoke test: the frozen app must start and report its version --------------------
# (with settings and a log of its own, not those of the person who builds, nor the imager's)
SMOKE_DIR="$(mktemp -d)"
export PLANETARY_STACKER_DIR="$SMOKE_DIR" PLANETARY_IMAGER_DIR="$SMOKE_DIR/imager"
if [ "$OS" = windows ]; then
    PLANETARY_STACKER_DIR="$(cygpath -w "$SMOKE_DIR")"
    PLANETARY_IMAGER_DIR="$PLANETARY_STACKER_DIR\\imager"
    info "Looking for files that a clean Windows does not have"
    run_py scripts/check_windows_dlls.py "$DIST" ||
        die "the build needs files that are neither in it nor part of Windows (scripts/check_windows_dlls.py)"
fi
touch "$SMOKE_DIR/before"
info "Smoke test: $CLI --version"
out="$("$CLI" --version </dev/null)" || die "frozen executable failed to start"
echo "    $out"
[[ "$out" == *"$VERSION"* ]] || die "unexpected version output: $out"
"$CLI" stack --help </dev/null >/dev/null || die "frozen executable failed to show the help of a command"
# (with the real screen on Windows: nothing is shown, and Qt's part for it is tried. A Linux build machine may have none)
[ "$OS" = windows ] || export QT_QPA_PLATFORM=offscreen
"$CLI" --check-modules </dev/null || die "the build lacks something that is imported (packaging/planetary-stacker.spec)"
# ... and open its window and stack a small simulated recording (offscreen, no window shown)
if [ $WINDOW = 1 ]; then
    info "Smoke test: $EXE --smoke-test"
    QT_QPA_PLATFORM=offscreen timeout 300 "$EXE" --smoke-test </dev/null || {
        code=$?
        cat "$SMOKE_DIR/config/app.log" 2>/dev/null || true   # (a windowed build has no console)
        die "frozen executable failed the smoke test (exit code $code)"
    }
else
    warn "the window was not tried (--no-window)"
fi
# settings and results in the program's folder would be lost with the next version
written="$(find "$DIST" -newer "$SMOKE_DIR/before" -type f)"
[ -z "$written" ] || die "the program wrote into its own folder: $written"
unset PLANETARY_STACKER_DIR PLANETARY_IMAGER_DIR
rm -rf "$SMOKE_DIR"

# --- archive -----------------------------------------------------------------------
# the licence of everything in the build that is not our own; stops when something has none
NOTICES="$BUILD/THIRD-PARTY-NOTICES.txt"
run_py scripts/third_party_notices.py "$BUILD" "$NOTICES" ||
    die "the build contains something without a licence text (scripts/third_party_notices.py)"

README_TXT="$BUILD/README.txt"
if [ "$OS" = windows ]; then
    cat > "$README_TXT" <<TXT
Planetary Stacker $VERSION ($OS/$ARCH)

Start: $NAME.exe
On the command line: $NAME-cli.exe stack video.ser   ($NAME-cli.exe --help lists the commands)

Results go to a folder "stacked" beside the recordings. Settings and log: %LOCALAPPDATA%\\Planetary Stacker\\config.
TXT
else
    cat > "$README_TXT" <<TXT
Planetary Stacker $VERSION ($OS/$ARCH)

Start: ./$NAME
On the command line: ./$NAME stack video.ser   (./$NAME --help lists the commands)

Results go to a folder "stacked" beside the recordings. Settings and log: ~/.local/share/planetary-stacker/config.
TXT
fi
cat >> "$README_TXT" <<TXT
This folder can be deleted when you have a newer version: nothing of yours is kept in it.

The licences of the software in it: LICENSE.txt and THIRD-PARTY-NOTICES.txt.
TXT

ARCHIVE="dist/$STEM.tar.gz"
[ "$OS" = windows ] && ARCHIVE="dist/$STEM.zip"
rm -f "$ARCHIVE"
cp "$README_TXT" "$DIST/README.txt"
cp LICENSE "$DIST/LICENSE.txt"
cp "$NOTICES" "$DIST/"
# python's modules keep executable bits in tar and work the same on both OSes
run_py -c '
import sys, tarfile, zipfile
from pathlib import Path
folder, archive, stem = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if archive.endswith(".zip"):
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, Path(stem, f.relative_to(folder)))
else:
    with tarfile.open(archive, "w:gz") as t:
        t.add(folder, stem)' "$DIST" "$ARCHIVE" "$STEM"
SIZE="$(du -h "$ARCHIVE" | cut -f1)"
info "Done: $ARCHIVE ($SIZE)"
echo "$ARCHIVE"

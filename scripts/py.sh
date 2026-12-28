#!/usr/bin/env bash
# Run Python for this project: scripts/py.sh -m planetary_stacker ..., scripts/py.sh -m pytest tests/test_x.py
# Uses $PLANETARY_PYTHON, else this folder's .venv, else the .venv of Planetary Imager beside this folder (nothing is installed).
# Packages that environment lacks can lie in .packages: pip install --target .packages wgpu
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"
imager="$(cd "$root/../planetary_imager" 2>/dev/null && pwd || true)"
for p in "$PLANETARY_PYTHON" "$root/.venv/Scripts/python.exe" "$root/.venv/bin/python" "$imager/.venv/Scripts/python.exe" "$imager/.venv/bin/python"; do
  if [ -n "$p" ] && [ -x "$p" ]; then python="$p"; break; fi
done
[ -n "$python" ] || { echo "No Python environment found: see README.md" >&2; exit 1; }
if command -v cygpath >/dev/null; then sep=";"; w() { cygpath -w "$1"; }; else sep=":"; w() { echo "$1"; }; fi
path="$(w "$root/src")"
[ -d "$imager/src" ] && path="$path$sep$(w "$imager/src")"
[ -d "$root/.packages" ] && path="$path$sep$(w "$root/.packages")"
export PYTHONPATH="$path${PYTHONPATH:+$sep$PYTHONPATH}" PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
exec "$python" "$@"

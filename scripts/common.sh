# Shared helpers for scripts/make_executable.sh, make_release.sh and draft_release.sh (sourced, not executed).
# Works in bash on Linux and in Git Bash / MSYS2 on Windows.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv"

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# windows | linux | macos
detect_os() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) echo windows ;;
        Linux*)               echo linux ;;
        Darwin*)              echo macos ;;
        *)                    echo unknown ;;
    esac
}

detect_arch() {
    case "$(uname -m)" in
        x86_64|amd64) echo x64 ;;
        aarch64|arm64) echo arm64 ;;
        armv7l) echo armv7 ;;
        *) uname -m ;;
    esac
}

venv_python() {
    if [ "$(detect_os)" = windows ]; then echo "$VENV/Scripts/python.exe"; else echo "$VENV/bin/python"; fi
}

# A system python >= 3.11 (the Windows Store "python3" stub is skipped because it fails --version checks).
find_python() {
    local c
    for c in python3.14 python3.13 python3.12 python3.11 python3 python py; do
        if command -v "$c" >/dev/null 2>&1 &&
           "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' </dev/null >/dev/null 2>&1; then
            echo "$c"; return 0
        fi
    done
    return 1
}

# Python for this project, with whatever environment scripts/py.sh finds: $PLANETARY_PYTHON, .venv, or the imager's beside this folder
run_py() { bash "$REPO_ROOT/scripts/py.sh" "$@" </dev/null; }

# ensure_python "<extras>"  e.g. ensure_python "gui,dev"  or  ensure_python "gui,build"
# When run_py has everything, nothing is installed. Else .venv is made and filled; $PLANETARY_PYTHON is never changed.
ensure_python() {
    local extras="$1" py check="import planetary_stacker, planetary_imager, cv2"
    case ",$extras," in *,gui,*)   check="$check, PySide6, pyqtgraph" ;; esac
    case ",$extras," in *,dev,*)   check="$check, pytest" ;; esac
    case ",$extras," in *,build,*) check="$check, PyInstaller" ;; esac
    if run_py -c "$check" >/dev/null 2>&1; then
        case ",$extras," in *,gpu,*)
            run_py -c "import wgpu" >/dev/null 2>&1 || warn "the package wgpu is not there: this will not use graphics cards" ;;
        esac
        return 0
    fi
    [ -z "${PLANETARY_PYTHON:-}" ] || die "\$PLANETARY_PYTHON lacks something of planetary-stacker[$extras]: $(run_py -c "$check" 2>&1 | tail -n 1)"
    py="$(venv_python)"
    if [ ! -x "$py" ]; then
        info "Creating virtual environment in .venv"
        if command -v uv >/dev/null 2>&1; then
            uv venv "$VENV" >/dev/null || die "uv venv failed"
        else
            local sys_py
            sys_py="$(find_python)" || die "Python >= 3.11 not found. Install it (or uv) first."
            "$sys_py" -m venv "$VENV" || die "python -m venv failed"
        fi
    fi
    info "Installing planetary-stacker[$extras] into .venv"
    if command -v uv >/dev/null 2>&1; then
        (cd "$REPO_ROOT" && uv pip install --python "$py" -q -e ".[$extras]") || die "install failed"
    else
        "$py" -m pip install -q --upgrade pip >/dev/null
        (cd "$REPO_ROOT" && "$py" -m pip install -q -e ".[$extras]") || die "install failed"
    fi
    run_py -c "$check" || die "the installation in .venv is not complete"
}

# The imager in use must be the one pyproject.toml names. A folder beside this one goes before the installed one (scripts/py.sh).
check_imager_version() {
    local beside="$REPO_ROOT/../planetary_imager" pinned used
    pinned="$(sed -n 's/.*planetary_imager@\([0-9a-f]\{40\}\)".*/\1/p' "$REPO_ROOT/pyproject.toml")"
    [ -n "$pinned" ] || die "pyproject.toml does not name a commit of planetary_imager"
    [ -d "$beside/src" ] || return 0   # (pip has installed the one that is named)
    used="$(git -C "$beside" rev-parse HEAD 2>/dev/null || echo unknown)"
    [ "$used" = "$pinned" ] || warn "this uses ../planetary_imager at ${used:0:7}, but pyproject.toml names ${pinned:0:7}"
    [ -z "$(git -C "$beside" status --porcelain -- src 2>/dev/null)" ] || warn "../planetary_imager/src has changes that are not committed"
}

app_version() {
    sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO_ROOT/src/planetary_stacker/__init__.py" | tr -d '\r'
}

# The text of a version's section in CHANGELOG.md: release_notes 0.2.0
# Every paragraph and every point of a list on one line: on the page of a release GitHub breaks a line wherever the text does.
release_notes() {
    awk -v v="## $1" '{ sub(/\r$/, "") }
        index($0, v) == 1 && (length($0) == length(v) || substr($0, length(v) + 1, 1) == " ") { f = 1; next }
        f && /^## / { exit } f' "$REPO_ROOT/CHANGELOG.md" |
    awk 'function out() { if (n) print text; n = 0 }
        /^[ \t]*```/ { out(); print; code = !code; next }
        code { print; next }
        /^[ \t]*$/ { out(); print; next }
        n && !/^[ \t]*([*+-] |[0-9]+\. |#|\||>)/ { sub(/^[ \t]+/, ""); text = text " " $0; next }
        { out(); text = $0; n = 1 }
        END { out() }'
}

# The GitHub account the repository belongs to: the only one that commits and releases here
repo_owner() { git -C "$REPO_ROOT" remote get-url origin | sed -E 's#\.git$##; s#^.*[:/]([^/]+)/[^/]+$#\1#'; }

# Stop unless the next commit, and every commit that is not pushed yet, comes from the repository's owner. (A computer's Git often
# has another account set for everything.)
check_identity() {
    local owner id others
    owner="$(repo_owner)"
    for id in GIT_AUTHOR_IDENT GIT_COMMITTER_IDENT; do
        [[ "$(git -C "$REPO_ROOT" var $id)" == "$owner <"* ]] ||
            die "Git would commit here as $(git -C "$REPO_ROOT" var $id | sed 's/ [0-9]* [-+0-9]*$//'), not as $owner. Set it: git config --local user.name $owner (and user.email)"
    done
    others="$(git -C "$REPO_ROOT" log --format='%h %an | %cn' origin/main..HEAD | awk -v o="$owner" '$0 != $1 " " o " | " o')"
    [ -z "$others" ] || die "commits that are not from $owner: $others"
}

#!/usr/bin/env bash
# Set a version, test, tag and push it. GitHub Actions (.github/workflows/release.yml) then builds for Windows and
# Linux and makes a DRAFT release, which stays private until you publish it by hand on GitHub.
#
#   scripts/make_release.sh 0.2.0                 bump to 0.2.0, test, commit, tag v0.2.0, push
#   scripts/make_release.sh 0.2.0 --upload-only   without GitHub Actions: build here and add this OS's archive to
#                                           the draft v0.2.0 (created if missing); needs the tag checked out
#   --skip-tests   do not run pytest first      --yes   do not ask before pushing or uploading
#
# Before a release: write what is new under "## 0.2.0 — unreleased" in CHANGELOG.md; the script puts in the date.
#
# Needs: a clean git working tree, a remote called "origin" on GitHub, and Git set to commit as the repository's owner;
# for --upload-only also the GitHub CLI (gh), logged in as the owner (gh auth login).
set -euo pipefail
source "$(dirname "$0")/common.sh"

VERSION=""
UPLOAD_ONLY=0
SKIP_TESTS=0
YES=0
while [ $# -gt 0 ]; do
    case "$1" in
        --upload-only) UPLOAD_ONLY=1 ;;
        --skip-tests) SKIP_TESTS=1 ;;
        --yes|-y) YES=1 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        -*) die "unknown option: $1" ;;
        *) [ -z "$VERSION" ] || die "version given twice"; VERSION="${1#v}" ;;
    esac
    shift
done

if [ -z "$VERSION" ]; then
    read -r -p "Version to release (current $(app_version)): " VERSION
    VERSION="${VERSION#v}"
fi
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-.+][0-9A-Za-z.]+)?$ ]] || die "not a semantic version: $VERSION"
TAG="v$VERSION"
cd "$REPO_ROOT"

# --- preconditions -------------------------------------------------------------------
command -v git >/dev/null || die "git not found"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "not a git repository"
git remote get-url origin >/dev/null 2>&1 || die "no git remote 'origin' - add one: git remote add origin https://github.com/<you>/<repo>.git"
git rev-parse HEAD >/dev/null 2>&1 || die "the repository has no commits yet"

confirm() {
    [ $YES = 1 ] && return 0
    read -r -p "$1 [y/N] " a
    [[ "$a" =~ ^[Yy]$ ]] || die "aborted"
}

# --- upload-only: attach this platform's build to an existing release ---------------
if [ $UPLOAD_ONLY = 1 ]; then
    command -v gh >/dev/null || die "GitHub CLI 'gh' not found - install it from https://cli.github.com and run 'gh auth login'"
    [ "$(gh api user --jq .login 2>/dev/null)" = "$(repo_owner)" ] || die "gh is not logged in as $(repo_owner) - run 'gh auth login'"
    git fetch --tags origin >/dev/null 2>&1 || true
    [ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}" 2>/dev/null)" ] ||
        die "HEAD is not at $TAG - run: git checkout $TAG"
    [ "$(app_version)" = "$VERSION" ] || die "source version $(app_version) != $VERSION"
    ARCHIVE="$(bash "$REPO_ROOT/scripts/make_executable.sh" | tail -n 1)"
    confirm "Upload $ARCHIVE to the draft release $TAG?"
    bash "$REPO_ROOT/scripts/draft_release.sh" "$VERSION" "$ARCHIVE"
    exit 0
fi

[ -z "$(git status --porcelain)" ] || die "working tree is not clean - commit or stash first"
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && die "tag $TAG already exists locally"
git ls-remote --exit-code --tags origin "refs/tags/$TAG" >/dev/null 2>&1 && die "tag $TAG already exists on origin"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$BRANCH" != HEAD ] || die "detached HEAD - check out a branch first"
check_identity
check_imager_version

# --- what is new: CHANGELOG.md section -------------------------------------------------
VERSION_RE="${VERSION//./\\.}"
grep -qE "^## ${VERSION_RE}( |$)" CHANGELOG.md ||
    die "CHANGELOG.md has no section '## $VERSION — unreleased': write what is new first"
release_notes "$VERSION" | grep -q '[^[:space:]]' || die "the section '## $VERSION' in CHANGELOG.md is empty"

# --- bump version (rolled back if anything fails before the commit) ------------------
OLD_VERSION="$(app_version)"
INIT=src/planetary_stacker/__init__.py
COMMITTED=0
rollback() {
    if [ $COMMITTED = 0 ] && [ -n "$(git status --porcelain -- "$INIT" CHANGELOG.md)" ]; then
        warn "rolling back the version and date changes"
        git checkout HEAD -- "$INIT" CHANGELOG.md  # (HEAD: they may be staged already)
    fi
}
trap rollback EXIT

if [ "$OLD_VERSION" != "$VERSION" ]; then
    info "Version $OLD_VERSION -> $VERSION"
    sed -i.bak "s/^__version__ = \".*\"/__version__ = \"$VERSION\"/" "$INIT" && rm -f "$INIT.bak"
    [ "$(app_version)" = "$VERSION" ] || die "failed to write version"
else
    info "Version is already $VERSION"
fi

# --- test ----------------------------------------------------------------------
if [ $SKIP_TESTS = 0 ]; then
    ensure_python "gui,dev"
    info "Running tests"
    run_py -m pytest -q || die "tests failed - not releasing"
fi

# --- commit, tag, push ----------------------------------------------------------
echo
info "Ready to push:"
echo "    version : $VERSION  (tag $TAG on branch $BRANCH)"
echo "    remote  : $(git remote get-url origin)"
echo "    as      : $(git var GIT_AUTHOR_IDENT | sed 's/ [0-9]* [-+0-9]*$//')"
confirm "Commit the version bump, push $BRANCH + $TAG to origin (GitHub then builds a draft release)?"

TODAY="$(date +%Y-%m-%d)"
sed -i.bak -E "s/^(## ${VERSION_RE}) — unreleased/\1 — $TODAY/" CHANGELOG.md && rm -f CHANGELOG.md.bak
git add "$INIT" CHANGELOG.md
git diff --cached --quiet || git commit -q -m "Release $TAG"
COMMITTED=1
git tag -a "$TAG" -m "Planetary Stacker $VERSION"
git push origin "$BRANCH"
git push origin "$TAG"

SITE="https://github.com/$(repo_owner)/planetary_stacker"
info "Pushed $TAG. GitHub now tests and builds it: $SITE/actions"
echo "Then try the files of the draft on $SITE/releases and press 'Publish release' there."
echo "Until you do, only people with write access can see it."

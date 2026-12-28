# Build and release

For the maintainer: how a new version is built, checked and published.

```bash
scripts/make_executable.sh             # PyInstaller build for this OS -> dist/planetary-stacker-<ver>-<os>-<arch>.zip|.tar.gz
scripts/make_release.sh 0.2.0          # set version, test, tag v0.2.0, push; GitHub builds a draft release
scripts/make_release.sh 0.2.0 --upload-only   # by hand: build here, add it to the draft (needs gh)
```

The version lives in one place, `__version__` in `src/planetary_stacker/__init__.py`. From there it reaches the window title, the files the program saves, the
archive and folder names, the Windows file properties and the git tag `v<version>`.

## Make a release

1. **The imager's version.** [pyproject.toml](../pyproject.toml) names the commit of Planetary Imager that goes into the build. Is it the one you tested
   with? The scripts warn when the `planetary_imager` folder beside this one is at another commit, or has changes that are not committed.
2. **The changelog.** Write what is new under `## 0.2.0 — unreleased` in [CHANGELOG.md](../CHANGELOG.md). This section becomes the text of the release, so
   links in it must be whole addresses.
3. **`scripts/make_release.sh 0.2.0`** checks that the working tree is clean and that every commit comes from the repository's owner. It sets the version,
   runs the tests, puts today's date into the changelog, commits, tags `v0.2.0` and pushes. It asks before it pushes.
4. **GitHub builds.** The tag starts [GitHub Actions](https://github.com/sorenmik/planetary_stacker/actions), which tests and builds on Windows, Linux x64 and
   Linux ARM64 and puts the three archives in a **draft** release. Only people with write access to the repository see a draft.
5. **Try the archives** from the draft on the [releases page](https://github.com/sorenmik/planetary_stacker/releases): start each one, press *Try it with a
   simulated night*, run the batch. Then press *Edit* and *Publish release*. Nothing publishes it for you. Running copies of the program find it with
   their daily update check.

**For the first release** also: change two sentences of the README, "There is no release yet" at its top and "There is nothing to download yet" under
[Installation](../README.md#installation), and the first lines of the changelog.

**Betas.** Everything before 1.0.0 is a beta, and the release's title says so by itself. Give each one the next number: 0.1.0, then 0.1.1 for fixes or 0.2.0
for new features. Never publish the same number twice: users are told about a new version only when its number is higher.

**If the draft is no good**, delete it and its tag (`git push --delete origin v0.2.0 && git tag -d v0.2.0`), fix the problem and run step 3 again. After
publishing, fix it in a new version instead.

**To try the builds without a release**: *Actions → Release → Run workflow*. The archives are at the bottom of the run's page for 7 days.

## What the build does

`scripts/make_executable.sh` builds for the system it runs on. [packaging/planetary-stacker.spec](../packaging/planetary-stacker.spec) says what goes in and what is
left out. The script then checks the result:

1. On Windows: does every file it needs come with it? (`scripts/check_windows_dlls.py`)
2. Does it start, say its version, and find all its modules?
3. Does the window open, and does it stack a small simulated recording? (`--smoke-test`)
4. Has it written anything into its own folder? That would be lost with the next version, so the build stops.
5. Has everything in it a licence text? (`scripts/third_party_notices.py`)

**Two programs on Windows.** `planetary-stacker.exe` opens the window, `planetary-stacker-cli.exe` is for the command line. A program without a console
cannot write to the terminal. On Linux one program does both.

**The Moon maps** (`scripts/make_moon_maps.py`) are made from about 115 MB downloaded from NASA, or taken from the imager on this computer. On GitHub a
job of its own makes them and keeps them for the next runs. If NASA's server does not answer, run that job again.

**Each archive is built on its own system**, as PyInstaller cannot build for another one. A Linux archive needs a system at least as new as the one it was built
on: Ubuntu 22.04 (glibc 2.35) for x64, Ubuntu 24.04 (glibc 2.39) for ARM64, because current PySide6 packages for ARM need that. Without GitHub
Actions: on each system `git checkout v0.2.0 && scripts/make_release.sh 0.2.0 --upload-only`.

**A Windows without Microsoft's C++ runtime.** Most developers' computers have it installed, so a missing file does not show there. That is what the first check
is for. PyInstaller only sees Python's folders and Windows' own, so that no library of another program on the building computer gets in.

**Licences.** The build stops when something in it has no licence text, comes from an unknown place, or is a part of Qt that is only free under the GPL. The texts
that the packages leave out are in `packaging/licences/`. When the build warns that they are for another version, run
`python scripts/update_licences.py` and commit the result. FFmpeg is in the build for MP4 and WebM (LGPL, without GPL parts), so there is no H.264.

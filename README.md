# Planetary Stacker

Turns the recordings of [Planetary Imager](https://github.com/sorenmik/planetary_imager) into finished pictures and animations of the
planets, the Moon and the Sun: align, stack, derotate, sharpen, animate. For one recording or a whole night.

**In development. There is no release yet.**

## Installation

**There is nothing to download yet.** The first release will be on the
[releases page](https://github.com/sorenmik/planetary_stacker/releases), for Windows 10 / 11, Linux (x64) and Linux on ARM, to unpack and
start without Python. What is new in it will be in the [changelog](CHANGELOG.md).

### From source

You need Python 3.11 or newer and Git (Planetary Imager, which this program uses, is fetched from its repository):

    git clone https://github.com/sorenmik/planetary_stacker
    cd planetary_stacker
    python -m venv .venv
    .venv/Scripts/activate        # Linux: source .venv/bin/activate
    pip install -e ".[gui,dev]"
    planetary-stacker             # the window; planetary-stacker --help lists the commands that work without one
    python -m pytest              # the tests

`scripts/py.sh` runs Python for this project without installing it, with a `planetary_imager` folder beside this one.

`scripts/make_executable.sh` builds the stand-alone program for the system it runs on, into `dist/`.

### Settings and privacy

Settings and the log file are in your user folder: `%LOCALAPPDATA%\Planetary Stacker` on Windows, `~/.local/share/planetary-stacker` on
Linux. The environment variable `PLANETARY_STACKER_DIR` chooses another folder. At most once a day the window asks GitHub whether a newer
version is out. Nothing about you or your computer is sent with it, and it can be switched off.

## Licence

[MIT](LICENSE). A build contains other software under licences of its own, listed in its `THIRD-PARTY-NOTICES.txt`.

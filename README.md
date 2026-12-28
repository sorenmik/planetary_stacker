# Planetary Stacker

**Turns recordings of the planets, the Moon and the Sun into finished pictures and animations**: align, stack, derotate, sharpen,
animate. For one recording or for a whole night. For Windows and Linux.

![Planetary Stacker with a simulated Jupiter: before and after sharpening, the night on the timeline below](src/planetary_stacker/help/media/window.webp)

It is the next step after [Planetary Imager](https://github.com/sorenmik/planetary_imager) and looks and works like it. It reads the
time of every frame, the scale, the direction of north, the seeing and the tiles of a mosaic from the imager's files, so there is
nothing to type in. Recordings of FireCapture, SharpCap and other programs work too (SER, AVI, folders of FITS, TIFF or PNG).

**In development. There is no release yet.**

**[User guide](src/planetary_stacker/help/user-guide.md)** · **[How it works](src/planetary_stacker/help/how-it-works.md)** ·
**[Test results](test-results/README.md)** · **[Installation](#installation)** · **[Changelog](CHANGELOG.md)**

## What it does

![One frame, the stack, and the finished picture](src/planetary_stacker/help/media/steps.webp)

* **Finds the sharp frames and lays them on each other**, piece by piece, because the air bends each part of the picture
  differently. It suggests how many frames to use.
* **Sharpens by itself, as far as the detail is real.** Every stack is made twice, from two halves of the frames. What both halves
  show is detail and is sharpened. What only one shows is noise and is left alone. One slider makes it softer or sharper, *Choose by
  eye* shows six versions to click on, and by hand there are deconvolution and layers as in RegiStax.
* **An AI that sets the controls, and nothing else.** Press *Ask the AI*, and a small network looks at the stack and puts sharpness, blur,
  noise, contrast, colours and brightness where it thinks they are best. It never touches the picture: every number can be read, changed
  and copied, and whoever sets the same numbers by hand gets the same picture, bit for bit.
* **A clean edge**: no bright or dark ring around the planet.
* **Clean moons.** A moon beside the planet is followed by itself through the frames and finished by itself, so it is a round disk
  and not a coloured blob. Its brightness and colours are measured. Its edge is worked out from its known size: the picture's notes say
  so, and a switch turns it off.
* **Turns the planet back.** Jupiter turns visibly within two minutes. Several recordings, also through red, green and blue filters,
  are turned to one moment and added up.
* **Animations** of a rotating planet, of the Sun or of a moving shadow: smooth in-between pictures, one brightness, no wobble. Of
  many recordings or of a single long one, as GIF, WebP, APNG or video.
* **Mosaics of the Moon** from the imager's list of tiles or from loose recordings, with the names of the craters.
* **The Sun** in white light and in H-alpha, with prominences.
* **A whole night by itself**: every recording stacked, what belongs together turned and added up or joined, animations made, and one
  page about the night. Stop at any time: it goes on from there. It can also stack live, while the imager records.
* **Without the window**: `planetary-stacker night FOLDER` and seven more commands.

Your recordings are only read: never changed, moved or deleted. No network in it draws. One sets the controls,
when you ask it to; another, an option that is off, tells noise from detail and can only take away. Both learned from simulated planets,
run on your computer and send nothing. How close the pictures come to the truth is
[measured on simulated recordings](test-results/README.md).

**No recordings yet?** Press **Try it with a simulated night** in the window, or run `planetary-stacker try FOLDER`.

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
Packages which that Python lacks can lie in `.packages`. For stacking on the graphics card:
`pip install --target .packages wgpu`, with the same version of Python.

`scripts/make_executable.sh` builds the stand-alone program for the system it runs on, into `dist/`.

### Settings and privacy

Settings and the log file are in your user folder: `%LOCALAPPDATA%\Planetary Stacker` on Windows, `~/.local/share/planetary-stacker` on
Linux. The environment variable `PLANETARY_STACKER_DIR` chooses another folder. At most once a day the window asks GitHub whether a newer
version is out. Nothing about you or your computer is sent with it, and it can be switched off.

## Licence

[MIT](LICENSE). A build contains other software under licences of its own, listed in its `THIRD-PARTY-NOTICES.txt`.

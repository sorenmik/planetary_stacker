# Planetary Stacker

**Turns recordings of the planets, the Moon and the Sun into finished pictures and animations**: align, stack, derotate, sharpen,
animate. For one recording or for a whole night. For Windows and Linux.

![Planetary Stacker with a simulated Jupiter: before and after sharpening, the night on the timeline below](src/planetary_stacker/help/media/window.webp)

It is the next step after [Planetary Imager](https://github.com/sorenmik/planetary_imager) and looks and works like it. It reads the
time of every frame, the scale, the direction of north, the seeing and the tiles of a mosaic from the imager's files, so there is
nothing to type in. Recordings of FireCapture, SharpCap and other programs work too (SER, AVI, folders of FITS, TIFF or PNG).

**In development. There is no release yet**, but it [runs from source](#from-source).

**[Installation](#installation)** · **[User guide](docs/user-guide.md)** ·
**[How it works](src/planetary_stacker/help/how-it-works.md)** · **[Test results](test-results/README.md)** ·
**[Changelog](CHANGELOG.md)** · **[For developers](#for-developers)**

---

## Contents

* [What it does](#what-it-does)
  * [From a recording to a picture](#from-a-recording-to-a-picture)
  * [Sharpening, as far as the detail is real](#sharpening-as-far-as-the-detail-is-real)
  * [Derotation](#derotation)
  * [Animations](#animations)
  * [Mosaics of the Moon, and the Sun](#mosaics-of-the-moon-and-the-sun)
  * [A whole night by itself](#a-whole-night-by-itself)
  * [And also](#and-also)
* [What it never does](#what-it-never-does)
* [Installation](#installation)
* [For developers](#for-developers)
* [Licence](#licence)

---

## What it does

### From a recording to a picture

![One frame, the stack, and the finished picture](src/planetary_stacker/help/media/steps.webp)

It finds the sharp frames and lays them on each other, piece by piece, because the air bends each part of the picture differently. It
works out by itself how many frames to use. A moon beside the planet is followed by itself, and becomes a round disk and not a coloured
blob.

More: [user guide](src/planetary_stacker/help/user-guide.md#3-from-a-night-to-the-finished-animation) ·
[how it works](src/planetary_stacker/help/how-it-works.md#2-finding-the-sharp-frames)

### Sharpening, as far as the detail is real

![The same stack three times: not sharpened, as the program chose it, and too sharp](src/planetary_stacker/help/media/sharpness.webp)

Every stack is made twice, from two halves of the frames. What both halves show is detail and is sharpened. What only one shows is noise
and is left alone. No bright or dark ring grows around the planet. You can change the result in four ways:

* **One slider** makes it softer or sharper.
* **Choose by eye** shows six versions. Click the best one.
* **Ask the AI** lets a small network set the controls: sharpness, blur, noise, contrast, colours and brightness. It never touches the picture.
  Whoever sets the same numbers by hand gets the same picture, bit for bit.
* **By hand** there are deconvolution and six layers, as in RegiStax.

More: [user guide](src/planetary_stacker/help/user-guide.md#sharpen) ·
[how it works](src/planetary_stacker/help/how-it-works.md#4-two-halves-what-is-real)

### Derotation

Jupiter turns visibly within two minutes. Several recordings, also through red, green and blue filters, are turned to one moment and added up.
A single recording that is too long is cut into pieces by itself, which are turned too. The program measures whether it helped, and tells you.

More: [user guide](src/planetary_stacker/help/user-guide.md#derotate) ·
[how it works](src/planetary_stacker/help/how-it-works.md#8-derotation)

### Animations

A rotating planet, a moving shadow, the Sun: from several recordings, or from a single long one. For the pictures in between the planet is turned, so a
spot moves and does not fade from one place to the next. As GIF, WebP, APNG or video.

More: [user guide](src/planetary_stacker/help/user-guide.md#animate) ·
[how it works](src/planetary_stacker/help/how-it-works.md#9-animations)

### Mosaics of the Moon, and the Sun

![A mosaic of the simulated Moon](src/planetary_stacker/help/media/mosaic.webp)

Tiles are joined from the imager's list or from loose recordings, with the names of the craters if you like. The Sun is finished in white light and in
H-alpha, with prominences.

More: [user guide](src/planetary_stacker/help/user-guide.md#mosaic) ·
[how it works](src/planetary_stacker/help/how-it-works.md#10-mosaics-of-the-moon)

### A whole night by itself

![The timeline of a simulated night: the seeing, and every recording as a block](src/planetary_stacker/help/media/timeline.webp)

Press **Run batch**: every recording is stacked, what belongs together is turned and added up or joined, animations are made, and one page tells about
the night. Stop at any time: it goes on from there. It can also watch the folder and work while the imager records.

More: [user guide](src/planetary_stacker/help/user-guide.md#batch)

### And also

* **Live**: the recording that is being made right now, as a picture that gets better every ten seconds.
* **Finished stacks of other programs**, such as AutoStakkert: open them to sharpen, colour and save them.
* **Every setting can be repeated**: a box for the exact number beside each slider, *Copy the settings*, recipes for each object, undo without limit.
* **Faster with a graphics card**, when you switch it on: about four times on the laptop where it was measured, with the same picture.
* **Without the window**: `planetary-stacker night FOLDER` and [seven more commands](src/planetary_stacker/help/user-guide.md#10-the-command-line).

---

## What it never does

* **It never changes your recordings.** They are only read: not changed, not moved, not deleted.
* **It never draws detail with a network.** There are two small ones. One sets the controls when you ask it to. The other is off, and can only take
  noise away. Both learned from simulated planets and run on your computer.
* **It never hides what it worked out.** Two edges are drawn from what is known, the planet's and a moon's. The picture's notes tell about the moon's,
  and both can be switched off.

How close the pictures come to the truth is [measured on simulated recordings](test-results/README.md). They have not been compared with those of other
programs yet.

---

## Installation

**There is nothing to download yet.** The first release will be on the
[releases page](https://github.com/sorenmik/planetary_stacker/releases), for Windows 10 / 11, Linux (x64) and Linux on ARM, to unpack and
start without Python.

### From source

You need Python 3.11 or newer and Git (Planetary Imager, which this program uses, is fetched from its repository):

```bash
git clone https://github.com/sorenmik/planetary_stacker
cd planetary_stacker
python -m venv .venv
.venv/Scripts/activate        # Linux: source .venv/bin/activate
pip install -e ".[gui,dev]"
planetary-stacker             # the window; planetary-stacker --help lists the commands
```

**No recordings yet?** Press **Try it with a simulated night** in the window, or run `planetary-stacker try FOLDER`.

Something wrong, missing or confusing? **Report a problem**, at the bottom right of the window, or an
[issue](https://github.com/sorenmik/planetary_stacker/issues).

### Settings and privacy

Settings and the log file are in your user folder: `%LOCALAPPDATA%\Planetary Stacker` on Windows, `~/.local/share/planetary-stacker` on
Linux. At most once a day the window asks GitHub whether a newer version is out. Nothing about you or your computer is sent with it, and it can be
switched off.

## For developers

| | |
|---|---|
| [Development](docs/development.md) | Installing from source, running without installing, tests, the test bench |
| [Design](docs/design.md) | How the program is built, what was tried and left out, what is not done yet |
| [Build and release](docs/releasing.md) | The stand-alone program for each system, and a new version |

## Licence

[MIT](LICENSE). Free to use, change and share; no warranty. A build contains other software under licences of its own, listed in its
`THIRD-PARTY-NOTICES.txt`.

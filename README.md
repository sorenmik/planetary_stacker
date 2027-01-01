# Planetary Stacker

**Turns recordings of the planets, the Moon and the Sun into finished pictures and animations**: align, stack, derotate, sharpen,
animate. For one recording or for a whole night. For Windows and Linux.

> [!IMPORTANT]
> **All images on this page are SIMULATED.** The planets, the Moon, the Sun, the moons and the impacts come from recordings that were
> made by a computer. None of them was taken through a telescope. What you see is what the program made of these recordings.

![The window: a line is drawn across Jupiter, from the plain stack to the sharpened picture. The night is on the timeline below](docs/readme/window.webp)

It is the next step after [Planetary Imager](https://github.com/sorenmik/planetary_imager) and looks and works like it. It reads the
time of every frame, the scale, the direction of north, the seeing and the tiles of a mosaic from the imager's files, so there is
nothing to type in. Recordings of FireCapture, SharpCap and other programs work too (SER, AVI, folders of FITS, TIFF or PNG).

**[⬇ Download](#installation)** for Windows, Linux and Linux on ARM. The first versions are betas: they work, and there is still a lot to
improve.

**[Installation](#installation)** · **[User guide](docs/user-guide.md)** ·
**[How it works](docs/how-it-works.md)** · **[Test results](test-results/README.md)** ·
**[Changelog](CHANGELOG.md)** · **[For developers](#for-developers)**

---

## Contents

* [What it does](#what-it-does)
  * [It finds impacts on Jupiter and Saturn](#it-finds-impacts-on-jupiter-and-saturn)
  * [From a recording to a picture](#from-a-recording-to-a-picture)
  * [Sharpening, as far as the detail is real](#sharpening-as-far-as-the-detail-is-real)
  * [Derotation](#derotation)
  * [Animations](#animations)
  * [What you are looking at](#what-you-are-looking-at)
  * [Mosaics of the Moon](#mosaics-of-the-moon)
  * [The Sun](#the-sun)
  * [A whole night by itself](#a-whole-night-by-itself)
  * [And also](#and-also)
* [What it never does](#what-it-never-does)
* [Installation](#installation)
* [For developers](#for-developers)
* [Licence](#licence)

---

## What it does

The images are made from simulated recordings because there the true planet is known, so the result can be checked. Moving pictures
play by themselves.

### It finds impacts on Jupiter and Saturn

![The window that comes up after a possible impact: the flash plays inside a mark, first at normal speed and then slower, with a curve of its brightness below](docs/readme/impact.webp)

Now and then something hits Jupiter, and the flash lasts a second or two. It is easy to miss: a stack of the sharpest frames may not show it at
all. So the program looks for a flash in **every frame** of a planet that it stacks, without being asked.

When there is one, a window comes up with the time, an animation of the flash and a curve of its brightness. **Show the frames** leads to the
frames themselves, with the place marked:

![The frames around the flash, gone through with a slider. A square marks the place](docs/readme/impact-frames.webp)

It says "possible impact", because a satellite that flashes in the sunlight can look the same. The guide tells how to find out, and
[whom to tell](docs/user-guide.md#13-a-possible-impact). So far it has been tested on simulated impacts, not on a real one.

More: [user guide](docs/user-guide.md#13-a-possible-impact) ·
[how it works](docs/how-it-works.md#flashes-of-impacts)

### From a recording to a picture

![One frame, the stack, and the finished picture](docs/media/steps.webp)

It finds the sharp frames and lays them on each other, piece by piece, because the air bends each part of the picture differently. It
works out by itself how many frames to use, and tells how.

![Jupiter with three moons beside it and the shadow of one on its clouds. Every moon is a small round disk](docs/readme/moons.webp)

**Moons** move against the planet while you record. Each is followed by itself in every frame, and becomes a round disk and not a blurred spot.

More: [user guide](docs/user-guide.md#3-from-a-night-to-the-finished-animation) ·
[how it works](docs/how-it-works.md#2-finding-the-sharp-frames)

### Sharpening, as far as the detail is real

![The same stack three times: not sharpened, as the program chose it, and too sharp](docs/media/sharpness.webp)

Every stack is made twice, from two halves of the frames. What both halves show is detail and is sharpened. What only one shows is noise
and is left alone. No bright or dark ring grows around the planet. You can change the result in four ways:

* **One slider** makes it softer or sharper.
* **Choose by eye** shows six versions. Click the best one:

![Six versions of the same Jupiter beside each other, from the softest to the sharpest. Those that show noise as detail say so](docs/readme/eye.webp)

* **Ask the AI** lets a small network set sharpness, blur, noise and how dark the sky is. Your colours and contrast stay, and it never touches the picture.
  Whoever sets the same numbers by hand gets the same picture, bit for bit.
* **By hand** there are deconvolution and six layers, as in RegiStax.

More: [user guide](docs/user-guide.md#sharpen) ·
[how it works](docs/how-it-works.md#4-two-halves-what-is-real)

### Derotation

![Three details of the same Jupiter: one recording; ten recordings added up as they are, smeared by the rotation; and the ten derotated, with the finest clouds](docs/readme/derotated.webp)

*Left: one recording. Middle: ten recordings within 20 minutes, added up as they are. Right: the ten derotated first.*

Jupiter turns visibly within two minutes. Several recordings, also through red, green and blue filters, are derotated to one moment and stacked.
A single recording that is too long is split into pieces automatically, which are derotated too. The program measures whether it helped, and tells you.

More: [user guide](docs/user-guide.md#derotate) ·
[how it works](docs/how-it-works.md#8-derotation)

### Animations

![Jupiter turns through an hour, with the Great Red Spot and the shadow of Io moving across](docs/readme/jupiter.webp)

A rotating planet, a moving shadow, the Sun: from several recordings, or from a single long one. This hour is ten recordings, one of them lost to
clouds. For the pictures in between the planet is turned, so a spot moves and does not fade from one place to the next. As GIF, WebP, APNG or video.

More: [user guide](docs/user-guide.md#animate) ·
[how it works](docs/how-it-works.md#9-animations)

### What you are looking at

![Ten recordings of Jupiter shown one after the other. At the top right a drawing of the planet turns with them, with its moons and numbers](docs/readme/night.webp)

At the top right the planet is drawn as it was at that moment, turned as on your picture: its axis, its moons, the central meridian, and when the
Great Red Spot is in the middle. Below are all recordings of the night in the order of time, with the seeing above them and what was made of them.

More: [user guide](docs/user-guide.md#the-object-view)

### Mosaics of the Moon

![A mosaic of the simulated Moon, with the names of craters and seas, the lines of latitude and longitude, and a scale](docs/readme/moon.webp)

Tiles are joined from the imager's list or from loose recordings. The program finds the place on a map of the Moon, so it can add names, latitude and
longitude, and a scale in km.

More: [user guide](docs/user-guide.md#mosaic) ·
[how it works](docs/how-it-works.md#10-mosaics-of-the-moon)

### The Sun

![The simulated Sun in H-alpha. Left the grey stack, right the finished picture: orange, with prominences at its edge](docs/readme/sun.webp)

In white light and in H-alpha. Uneven light is evened out, and the faint prominences are brought up beside the bright disk.

More: [how it works](docs/how-it-works.md#11-the-sun)

### A whole night by itself

![The Batch tab with everything that was made of the night. A click on the animation plays it](docs/readme/batch.webp)

Press **Run batch**: every recording is stacked, what belongs together is derotated or joined, animations are made, and one page tells about
the night. Click a result to look at it. Stop at any time: it goes on from there. It can also watch the folder and work while the imager records.

More: [user guide](docs/user-guide.md#batch)

### And also

* **Live**: the recording that is being made right now, as a picture that gets better every ten seconds.
* **The frames one by one**, in time or the sharpest first, to see what was used.
* **Finished stacks of other programs**, such as AutoStakkert: open them to sharpen, colour and save them.
* **Is the telescope in collimation?** Record a star out of focus: the program measures the coma and says [which way to turn](docs/user-guide.md#14-is-the-telescope-in-collimation).
* **Every setting can be repeated**: a box for the exact number beside each slider, *Copy the settings*, recipes for each object, undo without limit.
* **Faster with a graphics card**, when you switch it on: about four times on the laptop where it was measured, with the same picture.
* **Without the window**: `planetary-stacker night FOLDER` and [eight more commands](docs/user-guide.md#10-the-command-line).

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

**[⬇ Download Planetary Stacker](https://github.com/sorenmik/planetary_stacker/releases)**: open the newest release and pick the file for
your computer under *Assets*. There is nothing to install or build, and you do not need Python.

| Your computer | File | Start it |
|---|---|---|
| **Windows** 10 / 11 | `planetary-stacker-<version>-windows-x64.zip` | Right-click the file → *Extract All*, then open `planetary-stacker.exe` in the new folder |
| **Linux** (x64, Ubuntu 22.04 or newer) | `planetary-stacker-<version>-linux-x64.tar.gz` | `tar -xzf planetary-stacker-*.tar.gz`, then run `./planetary-stacker` in the new folder |
| **Linux on ARM** (64-bit, Ubuntu 24.04 or newer, Raspberry Pi OS 13 *Trixie*) | `planetary-stacker-<version>-linux-arm64.tar.gz` | The same as Linux above. Not yet tried on a real Raspberry Pi |

* Put the folder wherever you like. Settings are kept elsewhere ([where](#settings-and-privacy)), so a new version finds them, and an old
  folder can be deleted.
* Windows may say it *protected your PC*, because the program is not signed: *More info* → *Run anyway*.

**No recordings yet?** Press **Try it with a simulated night** in the window, or run `planetary-stacker try FOLDER`.

Something wrong, missing or confusing? **Report a problem**, at the bottom right of the window, or an
[issue](https://github.com/sorenmik/planetary_stacker/issues).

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

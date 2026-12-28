# Changelog

What is new in each release, newest first. Downloads will be on the
[releases page](https://github.com/sorenmik/planetary_stacker/releases); there is none yet.

Versions are `major.minor.patch` ([semantic versioning](https://semver.org)): a new minor version adds
features, a new patch version only fixes bugs. Before 1.0.0 settings and file formats may still change
between minor versions.

## 0.1.0 — unreleased

The first version. In development; not yet compared with other programs on the same recordings.

* Reads SER, AVI and folders of FITS, TIFF or PNG, with the `.txt`, `.csv` and `tiles.json` of Planetary Imager and the text files of
  FireCapture and SharpCap.
* Goes on with finished stacks of other programs (one TIFF, PNG or FITS picture).
* Aligns and stacks in patches, for planets and for surfaces; colour and mono; flats and darks.
* Sharpens by itself as far as two halves of the frames agree; also by eye, or by hand with deconvolution and layers.
* Follows the moons beside the planet by themselves in every frame and finishes them by themselves, as clean disks of their known
  size with the measured brightness and colours. The picture's notes say so, and a switch turns it off. Jupiter's moons also tell
  where north is and whether the picture is mirrored.
* *Ask the AI* sets the controls of the Sharpen and Colour tabs for the stack at hand. It never touches the picture: the same numbers
  typed in by hand give the same picture. Every slider has a box for the exact number, and *Copy the settings* writes them all out.
* An option that is off: a trained noise remover, which can only take away.
* Can stack on the graphics card, when you switch it on in the settings: about four times as fast on the computer it was measured on, with
  the same picture.
* Derotates Jupiter, Saturn, Mars, Uranus and Neptune, and joins red, green and blue recordings. A recording that lasts too long for
  the planet's rotation is cut into pieces by itself, which are turned and added up.
* Mosaics of the Moon and the Sun; crater names; white light and H-alpha.
* Animations as GIF, WebP, APNG, MP4, WebM or single pictures, of many recordings or of one long one. The same way up as the
  finished pictures, or with north up.
* A whole night in one go, with a page about it, and with an animation from two recordings of a planet on, or from one long one. The
  *Batch* tab says what is missing for the things a night cannot have. If you like, also with a picture of every piece that a long
  recording was stacked in.
* A slider under the picture goes through the frames of the recording. On the *Derotate* tab it goes through the single stacks that
  the picture was added up from: the pieces of a long recording, or the recordings. The lines of latitude and longitude and the axis
  over the planet can be switched off there. A list on the picture chooses between them and the derotated picture on the *Quality*,
  *Align*, *Stack*, *Sharpen* and *Colour* tabs too.
* Finished pictures and animations of a batch are looked at in a window of the program. A small icon on each says whether it is a
  single stack, a derotated picture, an animation, a colour picture or a mosaic. The pieces of a long recording lie on one pile, and
  a click lays them out. The *Animate* tab plays saved animations too.
* Live stacking while recording; recipes; a command line; a simulated night to try it.

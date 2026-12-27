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
* Aligns and stacks in patches, for planets and for surfaces; colour and mono; flats and darks.
* Sharpens by itself as far as two halves of the frames agree; also by eye, or by hand with deconvolution and layers.
* Derotates Jupiter, Saturn, Mars, Uranus and Neptune, single long recordings too, and joins red, green and blue recordings.
* Mosaics of the Moon and the Sun; crater names; white light and H-alpha.
* Animations as GIF, WebP, APNG, MP4, WebM or single pictures.
* A whole night in one go, with a page about it; live stacking while recording; recipes; a command line; a simulated night to try it.

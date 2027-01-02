# Changelog

What is new in each release, newest first. Downloads are on the
[releases page](https://github.com/sorenmik/planetary_stacker/releases).

Versions are `major.minor.patch` ([semantic versioning](https://semver.org)): a new minor version adds
features, a new patch version fixes bugs and adds small things. Before 1.0.0 settings and file formats may still change
between minor versions. The program shows its version in the window title, writes it into the files it saves, and
(if allowed in the settings) tells you when a newer one is out.

## 0.2.0 — unreleased

- **Is the telescope in collimation?** *Check the collimation…* in the menu behind ⚙ measures it on a recording of a star out of focus, a
  star in focus, or a planet with a small moon beside it. It says how far out the telescope is, and an arrow shows which way to move the star before
  you turn the screws. On the command line: `planetary-stacker collimation star.ser`.
- **Jupiter is no longer too yellow.** The automatic white balance now gives a planet its known colour as the screen shows it, and
  **Saturation** makes the belts stronger without tinting the whole planet. Pictures made earlier look different when they are
  opened and finished again.
- **A new look for every target**, measured on the pictures of one of the best planetary photographers. The middle tones are darker,
  the planet's edge fades into the sky, and the belts have clearer colours and more contrast. Saturn's globe is warmer and its rings
  are grey. Mars has orange deserts and grey-brown plains, and its polar caps and clouds are white, no longer blue. The Moon is grey and no longer
  brown, with deep shadows. The Sun in H-alpha goes from deep orange to cream, and its edge is darker. To get the old look of Jupiter
  back, set **Gamma** 1.35, **Saturation** 1.3 and **Local contrast** 0.3. Your own recipes do not change.
- **Sharper by itself.** The automatic sharpening threw away fine detail that is really in the recording, because it took it for a
  pattern of the camera. On a real Jupiter it now shows detail down to 0.53″ instead of 0.62″. When you moved **Sharpness** to the
  right to make up for this, try 0 again.
- **Mars is no longer sharpened too much.** The program reads the blur from the planet's edge. On some recordings that edge is softer
  than the detail on the disk, and then dark and bright rims stood beside every dark area. The detail now has a say in how wide the
  blur can be. Most other pictures stay as they were.
- **Mars has a soft edge.** The haze over the edge of Mars is real, so it now fades out softly and slightly bluish. Before, the edge was
  cut off sharply and had the colour of the ground beside it. A small Mars in haze gains most: its edge no longer looks torn, and it is
  sharpened less. This also works when the file does not say that the planet is Mars.
- **The image scale in the file is kept when it is right.** On small or blurred planets, Mars above all, the program often took the planet
  for larger than it is, and then put a wrong scale in place of the right one. Now it knows how far its own measurement can be off. A
  scale that is clearly wrong is still replaced, and you are told so.
- **Saturn with its rings seen from the side**, as in 2025 and 2026, is found at its right size. Its thin rings could be too faint to
  be noticed, and the globe was then taken for globe and rings together.
- **No second rim on Jupiter.** Weeks away from opposition the Sun lights a planet a little from the side, and the sharpening made a dark and
  a bright line inside the edge of that. The edge is now worked out with the Sun where it stood on that day.
- **The shadow of a moon on Jupiter is black**, no longer grey. What keeps dark lines away from strong edges took it for one of them.
- **The Moon is sharper.** Recordings of the Moon that do not say how good the seeing was, such as those of other programs, came out
  too soft. Those with the seeing measured by Planetary Imager do not change.
- **Run the batch again.** *▶ Run batch* on a finished night used to say that everything was finished before, and stop. Now it asks
  whether to sharpen the pictures again from the stacks that are kept, which is fast, or to stack the recordings again, and says how long
  each takes. With another recipe, or other *Sharpening and colours* on the Batch tab, it makes the pictures again by itself, and the Batch
  tab says so before. Until now the single pictures silently stayed as they were, and the others got a second file with `_2`. New files
  take the place of those the batch wrote before; a file that you changed or saved yourself always stays. Nights made with an older version
  are sharpened again from their stacks the next time you run their batch, so they get the new look. On the command line:
  `planetary-stacker night FOLDER --again sharpen` or `--again stack`.
- **Moons beside the planet look like moons**, no longer like drawn circles. Each is lit as that moon is: Io and Europa get darker
  towards their edge, and the side towards the Sun is a little brighter. The dark and bright regions of a moon are shown when the
  recording holds them, which needs a moon clearly wider than the blur: Ganymede or Callisto in good seeing. On a real Ganymede
  they agree with the spacecraft's map of that side. Nothing is taken from a map, and a smaller moon stays plain.
- **Ask the AI leaves the look alone.** It now sets only **Sharpness**, **Blur**, **Denoise all** and the **Black point**, which takes haze
  away. Saturation, gamma, local contrast and the white point stay as you or the recipe have set them. Until now it changed them too, which
  made Saturn too bright and Mars pale.
- **Ask the AI has been taught again**, on surfaces as strong as the real ones. Before, it had learned on invented ones with too much
  detail. Tried on maps of spacecraft and of the Hubble telescope, it made 28 % of the pictures worse; now it is 6 %. It helps most on
  the Moon and on Saturn. Small planets in much blur, such as most Uranus and Neptune, it leaves as they are, because the program's
  own settings are better there.
- **Ask the AI leaves more alone.** **Sharpness** stays on Saturn and the Moon, and **Blur** on Mars, Uranus and Neptune: there the
  program's own values are better. Everywhere else, a blur that it does not want to move now stays on **Auto**: until now it was rounded, and
  that alone could change the picture a little. When it moves nothing at all, the picture stays as it is to the last digit.
- **Ask the AI no longer raises the Black point too far.** It stays below half the brightness of the planet's edge, or of the darkest
  ground on the Moon. Small planets keep their size, and a picture of the Moon that has real black shadow is not made darker.
- **Ask the AI no longer burns out the brightest places.** A **White point** on **Auto** goes up when a place that got sharper would
  become plain white.
- **Uranus, Neptune and a distant Mars come out at their right size.** The program often did not find the edge of a planet that is only
  a few times as wide as the blur, and left it as a large pale blob, or drew coloured rings into it. Now it reads the blur from
  the edge there too. On simulated pictures of planets less than 24 px wide that brings 17 points of 100 on average. Larger planets stay as
  they were.
- **Small, very blurred planets**, such as Uranus or a thin Mercury in poor air, could get a blur of nearly 100 px, which spoiled the
  picture. Now they are finished like the others.
- **A very blurred planet** could stop the sharpening with an error. Now it is finished like the others.

## 0.1.1 — 2026-12-30

- **A meridian flip during a recording** no longer smears the picture. The frames from before and after it were added up, upright
  and upside down. Now the longer part is used, and the notes say when the telescope turned over. A long recording that is stacked
  in pieces loses nothing: the pieces after the flip are turned round.
- **A planet that is cut off by the edge all the time** gives a picture of the part that was recorded. Before, there was none, even if
  only the tips of Saturn's rings were missing. The night's list says for how much of a recording the planet was cut off.
- **A planet that is only just cut off**, and Saturn's rings, are noticed in recordings of Planetary Imager 0.1.1, which writes down in
  which frames it saw that.
- **A short problem no longer costs a whole recording.** Clouds for a while, or a planet that left the picture, kept a recording out of
  the derotated picture. Now it counts how many good frames are left.
- **The Moon after a jump of the mount**: the place with the most frames becomes the picture. Before, nearly all frames were left out.
- **An exposure that was changed during a recording**, as some programs allow, is no longer taken for clouds. The part with more frames
  is used, unless it is white, and the notes say so.
- **The notes tell when fewer than half of the frames could be used**, and why.
- **Recordings started by hand at even steps** count as a sequence, also when Planetary Imager made them.
- **No more false "Clouds"** when the planet was not in the picture for a while.
- **Focus lost during a recording** is told in the night's list, with the moment when it happened.
- **A planet that is white in a recording** is called over-exposed in the night's list. Before, that was said only after stacking, as
  the frame log has the mean of the planet with the sky around it.
- **The filter** that Planetary Imager 0.1.1 writes down is used to put R, G and B together. A flat that was taken through another
  filter than the recording is left out.
- **A recording that was broken off by a crash** keeps the times of its frames, also when those of the last second are missing. The
  night's list says what is not known about it. Planetary Imager 0.1.1 saves the settings and the times while it records.
- **Recordings of Planetary Imager's simulator** at another date have that date in 0.1.1. One in the future is no longer taken for a
  wrong clock.

## 0.1.0 — 2026-12-29

The first version, a beta, for Windows (x64), Linux (x64) and Linux on ARM64. Which file to take and how to start it is under
[Installation](https://github.com/sorenmik/planetary_stacker#installation). The
[user guide](https://github.com/sorenmik/planetary_stacker/blob/main/docs/user-guide.md) is in the program too.

It is tested on simulated recordings and on some real ones. It has not been compared with other programs on the same recordings yet, and
the search for impacts has not met a real one.

**From a recording to a picture**

* **Reads** SER, AVI and folders of FITS, TIFF or PNG, with the `.txt`, `.csv` and `tiles.json` of Planetary Imager and the text files of
  FireCapture, SharpCap, ASICap and ASIAIR. The recordings are only read.
* **Finished stacks of other programs** can be sharpened, coloured and saved (one TIFF, PNG or FITS picture).
* **Aligns and stacks** in patches, for planets and for surfaces; colour and mono; flats and darks. It works out how many frames to use, and tells how.
* **Sharpens by itself**, as far as two halves of the frames agree; also by eye among six versions, or by hand with deconvolution and
  layers. No bright or dark ring at the planet's edge.
* **Colour** from what is known about each planet. The colour fringes of a planet low in the sky are taken out, and part of the smear
  inside each colour.
* **Moons beside the planet** are followed by themselves in every frame and finished by themselves, as clean disks of their known
  size with the measured brightness and colours. The picture's notes say so, and a switch turns it off. Jupiter's moons also tell
  where north is and whether the picture is mirrored.
* **Ask the AI** sets the controls of the *Sharpen* and *Colour* tabs for the stack at hand. It never touches the picture: the same numbers
  typed in by hand give the same picture. Every slider has a box for the exact number, and *Copy the settings* writes them all out.
* **A trained noise remover**, which can only take away. It is off until you tick it.
* **Impacts on planets**: every frame is searched for the flash of a body that hits Jupiter or Saturn. When there is one, a window tells you, plays
  a small animation and leads to the frames. It can be switched off in the settings.
* **Stacking on the graphics card**, when you switch it on in the settings: about four times as fast on the computer it was measured on, with
  the same picture.

**From several recordings, or a long one**

* **Derotation** of Jupiter, Saturn, Mars, Uranus and Neptune, with the measured winds of Jupiter and Saturn. Red, green and blue recordings are
  joined. The program measures whether it helped.
* **Long recordings**: one that lasts too long for the planet's rotation is split into pieces automatically, which are derotated and stacked.
* **Animations** as GIF, WebP, APNG, MP4, WebM or single pictures, of many recordings or of one long one. The same way up as the
  finished pictures, or with north up.
* **Mosaics** of the Moon and the Sun, with the names of craters, a grid and a scale. **The Sun** in white light and H-alpha.

**The night**

* **Run batch** makes everything of a night in one go, with a night report. An animation is made from two recordings of a planet on, or from one
  long one. The *Batch* tab says what is missing for the things a night cannot have. If you like, also with a picture of every piece that
  a long recording was stacked in. It goes on where it was after a stop or a crash.
* **Results in the window**: finished pictures and animations open in a window of the program. A small icon on each says whether it is a
  single stack, a derotated picture, an animation, a colour picture or a mosaic. The pieces of a long recording lie on one pile, and
  a click lays them out. The *Animate* tab plays saved animations too.
* **Live** stacking while the imager records, and a batch that watches the folder.

**The window**

* **The night on a timeline**: the seeing, the planet's height, every recording and what was made of them.
* **A slider through the frames** under the picture: as they were recorded, from the sharpest to the worst, or only those in which
  something may have flown through, with a mark around the place. On the *Derotate* tab it goes through the single stacks
  of the picture: the pieces of a long recording, or the recordings. A list on the picture chooses between them and the
  derotated picture on the *Quality*, *Align*, *Stack*, *Sharpen* and *Colour* tabs too. The lines of latitude and longitude and the axis
  over the planet can be switched off.
* **Object view**: at the top right of the picture the planet is drawn as it looked at that time, turned as the picture is, with its axis,
  its moons and the main facts, as in Planetary Imager.
* **Recipes** for each object, undo without limit, keyboard shortcuts, night mode.
* **Help** in the program, without internet: the user guide, how it works, the shortcuts, the licences.
* **Report a problem** makes a text that you read, change and post yourself. The program sends nothing.
* **Try it with a simulated night**, for those who have no recordings yet.

**Without the window**: a command line for everything important, for scripts and for computers without a screen.

# Planetary Stacker – Design

How the program is built: its parts, what they hand to each other, the way from a recording to a picture, the window, the
test bench. It is for people who want to change the code or know why it is the way it is.

* How to *use* it: the [user guide](user-guide.md).
* What it does to a recording, explained without code, with the measured numbers and the papers:
  [How it works](how-it-works.md). That page is also in the program's Help. It is not repeated here.
* How to install it from source and run the tests: [development.md](development.md).

## Contents

1. [Scope](#1-scope)
2. [Technology](#2-technology)
3. [Architecture](#3-architecture)
   [Package layout](#package-layout) · [What comes from Planetary Imager](#what-comes-from-planetary-imager)
4. [What the parts hand to each other](#4-what-the-parts-hand-to-each-other)
5. [Reading recordings](#5-reading-recordings)
   [What the imager writes](#what-the-imager-writes) · [Times](#times) · [Flats and darks](#flats-and-darks)
6. [From frames to a stack](#6-from-frames-to-a-stack)
   [Two halves](#two-halves) · [How many frames](#how-many-frames) · [Alignment](#alignment) · [Memory](#memory) ·
   [The graphics card](#the-graphics-card)
7. [From a stack to a picture](#7-from-a-stack-to-a-picture)
   [The two networks](#the-two-networks) · [The same picture from its numbers](#the-same-picture-from-its-numbers)
8. [Geometry and derotation](#8-geometry-and-derotation)
   [Long recordings](#long-recordings)
9. [Animations](#9-animations)
10. [Mosaics and the Sun](#10-mosaics-and-the-sun)
11. [The night](#11-the-night)
    [Batch](#batch) · [Watching the folder and Live](#watching-the-folder-and-live)
12. [Files](#12-files)
13. [The window](#13-the-window)
    [Threads](#threads)
14. [The test bench](#14-the-test-bench)
15. [Tried and left out](#15-tried-and-left-out)
16. [Tests](#16-tests)
17. [Versions and the update check](#17-versions-and-the-update-check)
18. [Not done yet](#18-not-done-yet)

---

## 1. Scope

| In scope | Not in scope |
|---|---|
| Recordings of the planets, the Moon and the Sun: align, stack, sharpen, colour | Deep sky, star alignment, long exposures |
| Derotation, animations, mosaics, R, G and B from a mono camera | Recording: [Planetary Imager](https://github.com/sorenmik/planetary_imager) does that |
| A whole night in one go, or live while it is recorded | Detail made by a network. Two edges are worked out from known sizes, the planet's limb and a moon's |
| Recordings and finished stacks of other programs | Most kinds of compressed video |
| Windows (x64) and Linux (x64 and ARM64) | macOS |

Four rules decide most questions:

* **The recordings are only read.** Nothing changes, moves or deletes a `.ser`, `.txt`, `.csv` or `tiles.json`.
* **Nothing to type.** What the capture program knew is taken from its files, and every value remembers where it came from.
* **What is real is measured.** Every stack is made twice, from different frames. Only what both show is sharpened.
* **"Better" is measured too.** A change to the processing stays when the [test bench](#14-the-test-bench) says so, not because
  one picture looks nicer.

---

## 2. Technology

* **Python ≥ 3.11**, **NumPy** and **OpenCV** (≥ 5.1) for all image work. No SciPy, no scikit-image, no Pillow.
* **PySide6** (Qt 6) and **pyqtgraph** for the window only. Everything outside `gui/` works without them.
* **[Planetary Imager](https://github.com/sorenmik/planetary_imager) as a library**, at the commit that
  [pyproject.toml](../pyproject.toml) names ([what comes from it](#what-comes-from-planetary-imager)).
* **wgpu** (WebGPU) for stacking on the graphics card. Optional: without it, or without a card, the processor does the work.
* The two small networks are plain NumPy: their weights are in `finish/ai.npz` and `finish/trained_noise.npz`. No machine
  learning library is needed, not even to teach them.

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph In["io: reading"]
        Rec["Recording<br/>.ser, .avi, pictures"]
        Side["settings files<br/>.txt, .csv"]
        Cal["flats and darks"]
    end
    subgraph Core["core: stacking"]
        An["analyse<br/>place, sharpness, bad frames"]
        St["stacker<br/>align, bend, add up: two halves"]
    end
    Stack[("Stack<br/>linear, two halves")]
    Geo["geometry<br/>outline, derotation, R + G + B"]
    Mos["mosaic<br/>tiles to one picture"]
    Fin["finish, sun<br/>sharpen, colour, light"]
    Pic[("Picture")]
    Ani["animate"]
    Pipe["pipeline<br/>the steps in order, the files"]
    Night["night<br/>scan, plan, batch, watch, live"]
    Gui["gui (Qt)"]
    Cli["cli"]

    Side --> Rec --> An --> St --> Stack --> Fin --> Pic
    Cal --> St
    Stack <--> Geo
    Stack <--> Mos
    Pic --> Ani
    Geo --> Ani
    Pipe -. calls .-> In & Core & Geo & Fin
    Night --> Pipe
    Gui --> Pipe & Night
    Cli --> Pipe & Night
```

The window, the command line and the batch call the same functions with the same settings, so they make the same picture.

### Package layout

```
src/planetary_stacker/
  model.py          what the parts hand to each other: Meta, Outline, Stack, Picture, the settings
  jobs.py           Job: how far a long work is, and stopping it
  pipeline.py       from a recording to finished files; the .stacker project file
  long.py           a recording longer than the planet's rotation allows: cut into pieces
  cli.py            the commands (every one is also a button)
  report.py         the log file, errors nobody caught, the text of a problem report
  update.py         is there a newer version on GitHub?
  tryit.py          the simulated night of "Try it"
  credits.py        what the About window says
  io/
    recording.py    Recording, open_recording(), SER; what the numbers in a file really are
    avi.py          uncompressed AVI (a reader of our own), a few compressed kinds
    pictures.py     a folder of FITS, TIFF or PNG files as a recording; FITS cubes
    ready.py        finished stacks of other programs
    sidecar.py      the settings files of Planetary Imager, FireCapture, SharpCap, ASICap and ASIAIR
    times.py        the frames' times: checked, put right, or worked out
    calibrate.py    flats and darks: masters, and which belong to a recording
    parts.py        some frames of a recording as a recording of their own
    singles.py      the single stacks a picture was added up from, kept in its project file
    save.py, fits.py, names.py    writing pictures; FITS; what names mean
  core/
    analyse.py      the first pass: where the object is, how sharp each frame is, bad frames, hot pixels
    align.py        one move for the frame, one for each patch, a smooth bending between them
    stacker.py      the halves, the references, the choice of frames, the adding up
    agree.py        how well two pictures agree at each size of detail
    moons.py        moons beside the planet, followed by themselves
    impact.py       flashes of impacts on a planet
    collimation.py, optics.py    is the telescope in collimation? From a star or a small moon; the optics behind it
    frames.py       frames made ready; the work shared out over threads; free memory
    gpu.py, gpu_chip.py, gpu_shaders.py    the stacking pass on the graphics card
  finish/
    finish.py       Finisher: from a stack to a picture, step by step
    which.py        finisher_for(stack): the right way for a planet, the Sun, a mosaic
    detail.py       what is real: the two halves compared
    blur.py, disk.py, wavelets.py, smear.py, moons.py    the blur, the limb, the layers, the colour smear, the moons
    colour.py, light.py    known colours; black, white, middle tones, local contrast
    ai.py, trained_noise.py    the two networks
    recipe.py, numbers.py    recipes; the settings in words
  geometry/         planet.py, fit.py, limb.py, derotate.py, winds.py, moons.py, saturn.py, mono.py, frames.py, facts.py
  mosaic/           place.py, light.py, blend.py, moonmap.py, names.py, lunar_light.py, large.py, make.py
  sun/              limb.py, light.py, finish.py, rotation.py, series.py
  animate/          choose.py, shots.py, steady.py, paint.py, make.py, pieces.py, text.py, save.py, opened.py, flash.py
  night/            scan.py, groups.py, judge.py, plan.py, batch.py, state.py, watch.py, live.py, report.py, speed.py ...
  gui/              the window: main_window.py, session.py, backend.py, work.py, timeline.py, picture.py, tabs/ ...
  help.py           finds the user guide and "How it works" for the Help window: in `docs/`, or packed with the download
  bench/            the test bench, and the lessons for the two networks (not in the download)
```

Files called `trial.py` or `simulate.py` make small pictures with a known truth, for the tests. Every module says at its top what it
does and which paper its method comes from.

### What comes from Planetary Imager

The imager is a sister program with the same author and licence. It is used, not copied, so that both agree on the sky:

| From the imager | Used for |
|---|---|
| Ephemeris, the planets' data, moons' orbits, the rotation limit | geometry, notes for the user, the height on the timeline |
| Its renderer and simulated scenes, the SER writer, file names | the test bench, *Try it*, the tests |
| Moon maps, crater names, plate solver, mosaic planner | mosaics of the Moon |
| Theme, widgets, night mode, the two rows of tabs, the document view, the drawing of the Object view | the window: both programs look and work alike |
| Update check (called with this program's name) | [versions](#17-versions-and-the-update-check) |

Its camera and mount drivers and its main window are left out of the build. `gui` parts of it may be imported in our `gui/` only.

---

## 4. What the parts hand to each other

Agreed in [model.py](../src/planetary_stacker/model.py). Everything else may change.

* **Pictures** are `float32` and linear (twice the light is twice the number), 1.0 is the sensor's full scale. The shape is
  `(h, w)` or `(h, w, 3)` in the order red, green, blue. OpenCV and the imager use blue first: turn them at the border.
* **Pixel centres** are at whole numbers, x to the right, y down.
* **Times** are UTC seconds, of the middle of the exposure where that is known.
* **Angles on a picture** are degrees clockwise from up.

| Type | What it is |
|---|---|
| `Meta` | What is known about a recording, name → `Value(value, source)`. The sources in order of trust: *typed in, imager, capture program, measured, file, assumed*. `put` keeps the better one |
| `StackSettings` | What can be chosen for a stack. `None` or `"auto"`: found by itself |
| `Stack` | Linear, not sharpened: the picture, `half_a` and `half_b`, the weight of each pixel, the time it shows, black level, scale, outline, `Meta`, notes |
| `FinishSettings` | From a stack to a picture. All of it can be changed without stacking again |
| `Picture` | Finished, 0..1 for the screen, with the settings as used, the finest real detail and a map of how sure it is |
| `Outline` | The planet's disk on a picture: centre, radius, flattening, where north is, mirrored or not |

`None` means "found by itself" in the settings, everywhere. After the work the settings in the result have the number that was
found, so the window can show it with the mark AUTO.

**Long work** takes a `Job` ([jobs.py](../src/planetary_stacker/jobs.py)) and calls `job.step(done, text)` a few times a second.
That reports the progress, and it is also where the work stops: `step` raises `Stopped` after `job.stop()`. `job.part(0.2, 0.7)`
gives a step of the work its share of the whole.

---

## 5. Reading recordings

`open_recording(path)` chooses the reader and returns a `Recording`: frames by number, their times, a `Meta` and notes for the user.

* **SER** of every kind: 8 and 16 bit, mono, all Bayer patterns, colour, larger than the memory, cut off by a crash. The header is
  often wrong, so byte order and real bit depth are found from the pixels of a few frames. After a crash the frames' times come from the
  imager's frame log. It is written every second, so the last second is continued in the step of the others (`times.continued`).
* **AVI** without compression has a reader of our own. OpenCV's crashes on some of these files and believes wrong frame counts.
  HuffYUV, FFV1 and MJPEG go through OpenCV, whole and at once.
* **Single pictures**: a folder of FITS, TIFF or PNG files is one recording. So is a FITS cube.
* **Finished stacks** of other programs (`io/ready.py`) are read as a `Stack`. They have no halves, `Stack.has_halves` is false,
  the noise is guessed from the finest grain, and the user is told.

Files are read with plain reads and not mapped into memory. On Windows that is 2 to 3 times faster when the file is not in the
cache yet, and a drive that is unplugged gives an error instead of ending the program.

### What the imager writes

| From | Used for |
|---|---|
| `.ser`: the time of every frame | derotation, animation, field rotation |
| `.csv`: place, sharpness and brightness for every frame, whether the planet was cut off, and where the image area was on the sensor | the first judgement of a night, clouds, flats when the area moved |
| `.txt`: exposure, gain, bit depth, camera, telescope, scale | matching flats and darks, blur, rotation limit |
| `.txt`: north at the start and at the end, mirrored or not, and how that is known | derotation; `NorthFrom=assumed` means that nobody told the imager, so it is measured |
| `.txt`: the filter that the user picked (since 0.1.1; before that it can only be in the file's name) | colour pictures from R, G and B, matching flats |
| `.txt`: seeing, clock error, object, sequence, segment | the timeline, right times, what belongs together |
| `mosaic-…-tiles.json`: place, score and file of every tile | the mosaic starts nearly in place |

Everything is optional. FireCapture, SharpCap, ASICap and ASIAIR do not document their settings files. They are read as samples show
them, and a line that is not understood counts as missing. FireCapture's *Location* is not read on purpose: a result that is passed on
must not say where somebody lives.

### Times

A recording that is some minutes wrong cannot be turned to the same moment as another. `times.settle` gives every frame a time that
never runs backwards, and says how far it can be trusted. The computer clock's error is taken out here, once: the imager says whether
it did that already. When only the file's date is known, the planet's position is not worked out, because a copied file carries the day
of the copy.

### Flats and darks

They are found beside the recording, in `flats`, `darks` or `calibration`, and in the folders of the days before and after. They are
used only when they show the same sensor pixels, taken in the same way, and the reason is told when not. Masters are made from at most
300 frames and kept in the cache folder, never beside the recordings.

---

## 6. From frames to a stack

```mermaid
flowchart LR
    F["frames<br/>dark, flat, hot pixels"] --> A["analyse<br/>place, sharpness by cell,<br/>bad frames, crossings"]
    A --> H{"two halves<br/>by stretches of time"}
    H --> R1["reference 1"] --> S1["stack, half 1"]
    H --> R2["reference 2"] --> S2["stack, half 2"]
    S1 & S2 --> C["several shares of the frames:<br/>keep the best"] --> M["moons beside<br/>the planet"] --> O["outline, north, scale"]
```

`analyse` reads every frame once: where the object is, how sharp it is place by place, the noise. Empty, double, torn, clouded,
cut-off and upside-down frames are left out, and so are the cells of a frame that a satellite or a bird flew through. A rare jump of the air is taken for one too: in a real
Jupiter 5 of 107,965 frames were marked, and nothing flew through any of them.

How bright the object is decides what is planet and what is sky (`frames.bright_level`): the level that 0.5 % of the picture reaches. A planet that
covers less than that would be lost in the sky's noise, so there it is a part of what 50 px of the recording reach. Simulated planets are found down to
a radius of 5 px in a frame of 640 × 480; from 0.8 % of the frame on, and in nine real recordings, the stack stays the same. Live tells it the same way.

**A planet that is cut off nearly all the time** leaves no whole frames. From 30 whole ones on, only they are used. With fewer,
and four times as many cut ones, the recording is stacked like the Moon close up, which needs no whole disk. Such a stack has no outline: no
clean edge, no position, no derotation, and the notes say so. Jupiter in a window that cut away 5 to 80 % of it was followed to 0.3 to 0.7 px
(median). Whole frames win early because few are enough: 5 of them already agree with the full stack to 0.98 (bright simulated planets).

**Two places on the Moon.** After a jump of the mount by more than 0.4 of the picture the frames show another landscape, brighter or darker.
Clouds are looked for only among the frames of one place, and the place with the most frames is kept. In a simulated jump by 300 px, 789 of 1,390
frames are used (9 before, as the two places were judged by one brightness). A shift of more than a fifth of the picture is checked where the
pictures overlap: the phase correlation cannot tell 0.6 to the left from 0.4 to the right. The notes tell how many frames show the other place, and when fewer
than half of all frames could be used.

**A meridian flip** turns the camera by 180° while it records. `core/turned.py` divides the good frames into ten stretches and
compares the best frames of each with those of the stretch before, as they are and turned. On 27 recordings without a flip, 10 of them
real, every stretch was more like the one before as it is, by 0.03 or more in correlation. With flips put into nine of them at ten places
each, all but those in the last 5 % were found (one of 8 % in a small Saturn was not), to within some 5 good frames. The part with fewer good
frames is left out, and north is that of the part that is kept. When the frames do not tell (a planet without detail) the imager's
`TurnedOver_s` counts. A long recording is stacked in pieces, and those after the flip are turned back like the others.
When nobody wrote the flip down, the pieces' stacks are compared in the same way, and both halves have to say so. In seven
series, two of them real, the next stack was more like the one before as it is by 0.08 or more. Two real recordings without a
sure time were alike neither way: then nothing is turned.

**A changed exposure** is a jump between two levels that are both steady to a few per cent. On 13 real recordings the brightness of
a planet spreads by 1 % at most, and clouds are never that even. The part with more frames is used, unless it is white.

**Impacts.** During the same pass `core/impact.py` keeps a small picture of every frame of a planet and looks for a round flash that comes and goes at
one place of it ([how](how-it-works.md#flashes-of-impacts)). What it finds is in `info["impacts"]` of the analysis and of the stack: frames, time,
place on the picture, brightness, and longitude and latitude once the outline is known. `long.py` joins what the pieces found and looks at the cuts
again, unless the whole recording was measured before. `animate/flash.py` writes the small animation. The limit (7 times a cell's own flicker) was chosen on made-up flashes in real and simulated
recordings: at 9 the search misses a third of those with 8 % of the disk's brightness, at 6 there are twice as many wrong candidates to look at.

**Collimation.** `core/collimation.py` reads the coma of the telescope from a star out of focus, a star in focus or a small moon, only when it is asked
to ([how](how-it-works.md#the-telescopes-collimation)). `core/optics.py` has the two fits. A star's frames are laid on each other by the middle of all
their light, not by their sharpest speck: the model of the air is about that average, and with the other one 50 nm came out as 9 to 54. A moon is found
through `analyse`, a stack and the orbits, and only one up to 3.1 wavelengths over the aperture is taken. A ring shows the telescope's obstruction. For
the others 30 % is taken when nobody says it, 20 and 40 % are tried as well, and what that changes counts as doubt.

**Every frame is moved once.** The move of the whole frame, the bending by the air, the colour shift and the enlargement are added up
into one map, and the raw frame is resampled with it a single time.

### Two halves

The frames go to the halves in turn, in stretches of half a second. Frames taken in the same moment must be in the same half: the air
bends them alike, and both halves would otherwise agree on what the air did. Each half has its own reference. The stack is the two
together, so the test costs no light.

The halves cannot see what both have: a dust shadow, a stripe of the sensor. Such a pattern is about as strong at every size, so
`finish/detail.py` measures it at the finest sizes, where the blur has left nothing, and takes one and a half times that off everywhere.

### How many frames

`suggest_percent` reckons from the measured sharpness and noise where more frames add more blur than they take away noise. With
**Auto**, several shares around this one are stacked in one pass over the file, and the one with the least blur and noise together is
kept. Every place chooses its own frames, and sharper frames weigh more, so there is no hard border.

### Alignment

Patches in three sizes are placed where there is detail, none on empty sky. They are compared with the reference by normalised
correlation, to a part of a pixel. A patch that says little follows its neighbours, and one that is off its neighbours on average is
dropped. The reference is made anew from the stack, twice by default.

Colour from the raw pixels is classic drizzle: every raw pixel goes to its place with a fixed footprint and its frame's weight, and
counts for its own colour only. It needs at least 100 frames, well spread over the colour pattern. Otherwise the frames are debayered
first.

Moons beside the planet get small stacks of their own (`core/moons.py`), as no patch holds them. A result is kept only when the moon
came out sharper.

### Memory

A recording is never loaded whole. `fit_in_memory` works out how many shares and threads fit into 80 % of the free memory, and a job that
is too large is refused before it begins, with a plain sentence. `preview` gives a first stack of about 120 frames within seconds while
the full one is made.

### The graphics card

Off until it is switched on. The pass that places, bends and adds up the frames runs in WGSL shaders, in batches. Measuring the frames
stays on the processor.

* **It runs in a process of its own** (`gpu_chip.py`), and the frames go there through shared memory. When a card is lost or its driver
  crashes, the library ends the whole process it is in, and Python cannot catch that.
* **The processor is the measure of what is right.** The first frames of every recording are stacked both ways and compared. When they
  differ, or anything else is unusual, the processor does the work and a note says why. So a change in `align.py` or `stacker.py` has to be
  made in the shaders too, or the card is no longer used.
* Short recordings are left to the processor: it is done before the card has started.

Measured on a laptop (AMD Ryzen AI 7 PRO 450, Radeon 860M), 12,000 frames of 640 × 600 in colour, from the file to the stack: 150 to
230 s on the processor, 36 to 53 s with the card. On the processor more than 6 threads bring nothing: the memory's speed is the limit.

---

## 7. From a stack to a picture

`finisher_for(stack)` gives the right one: `Finisher` for planets and the Moon, one for the Sun, one that fills the empty places of a mosaic
first, and `mosaic/large.py`, which works block by block from 24 million pixels on. All have the same three functions: `finish`,
`versions` (*Choose by eye*) and `before` (the same light and colour, not sharpened).

The steps of `Finisher`:

1. **Prepare.** The sky's level is taken out, the colours are laid on each other, the colour smear inside each channel is taken out, the
   disk and its limb are fitted.
2. **Take the moons out** that stand free of the planet.
3. **Measure.** The two halves are compared at each size of detail (Fourier ring correlation, limit 0.143). That gives the power of the real
   detail and of the noise. The blur comes from the limb, from how fast the detail fades, or from the seeing. At the limb a glow of haze is
   fitted beside the blur (`disk.fit_limb`), so that it does not pass for blur. A blur from the limb is taken 5 % narrower than it says
   (`LIMB_BLUR`): on 21 simulated stacks of Jupiter and Mars that wins 1.1 points of 100 on average (2.8 at best, 0.6 lost at worst). At 8 %
   it wins as much, but loses more in poor seeing. The limb can be softer than the detail (it was on all three real recordings looked at), so
   the fading of the detail is a check on it: fitted with a power that falls by k^-2 only (`FLATTER` than usual), it says how wide the blur is
   at most, and where that is less than the limb says, it counts. It needs 7.5 sizes clear of the noise (`SIZES_TO_TELL`). On 30 drawn
   planets with 8 or more, most of them with a glow, that limit was 1.11 times the true blur or more; with fewer than 7 it was down to 0.4. On
   ground rougher than usual it can be far too low in spite of many sizes (on a simulated Mars it said "no air at all" and cost 3.5 points), so it
   takes no more than a quarter off the limb's blur (`LEAST_OF_LIMB`). With 5.5 to 7.5 sizes (`SIZES_FOR_ROOM`) and no glow, 1.25 times the
   blur that the detail says with its usual fall is the most (`ROOM_ABOVE`), and no more than 15 % is taken off (`LEAST_FROM_FEW`). Without
   that, two simulated Mars with a soft limb lost 11 and 13 points, finished. With 5 sizes or fewer small noisy disks got worse, so there the
   limb is believed. Saturn's blur comes from the seeing of the frames and is right as it is.
   *A disk that is small beside its blur* (Uranus, Neptune, a distant Mars) has only its limb to tell the blur. Four things went wrong there
   until January 2027. `sharp_limb`, which asks whether the light ends alike all the way round, looked for the brightness inside the edge
   further in than its rays reached, and said "no limb" on 18 of 20 disks with a radius under 6 px. The table of the model (`_hankel`) ended
   1.6 radii from the middle, with up to 8 % of the disk's brightness where it is dark, and the sky is measured further out: now
   `_hankel_far` goes to 10 radii for disks up to 60 px (`NEAR_DISK`), right to 0.3 %. The stacker's outline holds all the blurred light
   and can be twice too large: `find_outline` tries again from 0.65 times of it. And many limbs fit equally well, so slope, darkening and
   size of each colour stay within what large disks were found to have (`SLOPES`, `APART`, fading out between 3 and 6 blurs of radius,
   `SMALL`); a limb fitted more than 0.4 radii away from the outline is none (`FARTHEST`). On 772 simulated planets up to 62 px of radius on
   real ground, finished, in points:

   | Radius | Stacks | Before | Now | Under 50 points, before and now |
   |---|---|---|---|---|
   | up to 6 px | 57 | 33.1 | 84.2 | 47, 0 |
   | 6 to 8 px | 74 | 71.5 | 81.1 | 10, 2 |
   | 8 to 12 px | 119 | 73.4 | 79.4 | 10, 7 |
   | 12 to 20 px | 167 | 72.4 | 77.0 | 18, 5 |
   | 20 to 40 px | 205 | 75.8 | 77.4 | 12, 6 |
   | 40 to 62 px | 150 | 76.2 | 76.5 | 4, 4 |

   Larger disks and the bench stay as they were (75.7). Of the 772, 50 % win and 14 % lose more than half a point, most of these at a radius of 6 to 40 px.
   A glow round a disk under 60 px is also measured better with the longer table: a quarter of the light was read as 0.47, now as 0.25.

   A surface without
   the seeing in its file has only the fading of the detail: its power is taken to fall as k^-2.4 on the Moon (`MOON_FALLS`), k^-3 on planets
   (`FALLS`) and k^-1.7 on the Sun (`sun/finish.py`). The Moon's value is a middle one: NASA's maps give 2.2 to 3.3 from place to place.
4. **Sharpen** with a Wiener filter: each size is brought back as far as the blur made it weak, and kept by the share of it that is real.
   The fitted disk is taken out before and put back with a clean edge, so no ring can grow there. How much came through the blur is
   corrected by the detail itself (`Detail.trust`, `more`): its power follows a power law seen through the blur, fitted where the signal is
   far above the noise and mostly where the blur left more than a fifth (`MODEL_HOLDS`). What is real beyond that was blurred less than
   the model says, by up to 8 times. With that known, `DOUBT` can be 0.02. Where too few sizes are sure enough to know it, it stays at
   0.04 (`DOUBT_ROUGH`). Lines beside a strong edge inside the object are bent back (`_held`), but a dark spot narrower than the
   blur, a moon's shadow, may go deeper than it looks in the stack, by twice the depth that is seen (`HIDDEN`).
   The disk is lit from the Sun's direction (`Limb.sun`): Minnaert's law with the phase angle of the recording's time, worked out for 21
   directions as profiles across the limb, inside the fit, so that it moves with the edge. Which of the four directions that north and a
   mirror leave open it is, the plain fit's leftover says, and the fit with that light counts when it leaves no more than 1.05 times what
   the plain one does. It costs 0.3 s. A line along the limb that is finer than 0.4 blurs (`RIND_FINE`) goes into the model on planets
   without ground (`NO_GROUND`).
5. **Take out the noise** that is left, layer by layer, colour noise more firmly than brightness noise.
6. **Put the moons back**, each finished as a disk of its known size, lit as that moon is (`LIKE_THE_MOON`), with the measured brightness and colour,
   and with the dark and bright regions that stand above the false signal beside the disk (`_markings` in `finish/moons.py`).
7. **Colour and light**: the balance from the planet's known colour, then black, white, middle tones and local contrast. The
   balance aims at the known colour as a screen shows it after the picture's gamma (`colour.on_screen`), and stronger colours are
   made around the planet's average colour, not around grey (`colour.average`). Before, Jupiter came out twice as yellow as it is
   (Lab b 11 for 4.7). The bench could not see that: it fits gamma and each colour's brightness before it compares.

**The look** is taste, so it has a model: the pictures that Damian Peach published in 2025 and 2026 (damianpeach.com). They were only
measured, none is in this repository. Gamma, saturation and local contrast in the recipes are those with which our pictures come nearest
to the numbers of his:

| Jupiter | His four newest | Ours with gamma 1.35, saturation 1.3 | Ours with 0.9 and 1.5 |
|---|---|---|---|
| Brightness in the middle of the disk (Lab L) | 68 to 76 | 82 | 75 |
| Near the limb, as a part of that | 0.42 to 0.49 | 0.60 | 0.47 |
| How much the colours differ (Lab) | 4.4 to 6.0 | 4.0 | 6.1 |
| Contrast of the belts (7 to 14 % of the radius) | 2.7 to 3.4 | 2.4 | 3.0 |

The same gamma fits Saturn and the Moon. The Moon's average is grey, as in 25 of his 29 pictures of 2026. The colours of the Sun in H-alpha
follow three of his of July 2026. What is not copied: his sky beside the Sun is dark red, ours black, as the program takes the scattered
light away. The bench sees no difference in the look (within 0.6 points on 13 simulated recordings), but for Saturn, where more local contrast
shifts the rings against the globe and costs 2 points: it stays at 0.2.

**Mars** has a gamma of 0.8, and its colours are made stronger around grey: around its average the dark plains turn blue and the deserts stay
pale. It is also the only planet with something white on it. A balance that gives the known average at a low gamma turns a white polar cap
strongly blue (Lab b -24 to -48). So the balance is made for a gamma nearer to the screen's (`BETWEEN`), and the colours are weakened until the
average is right again (`eased`).

A colour camera's filters overlap, so its deserts and plains come out nearly alike: in the raw light of the real recording below, red
against green differs by only 3 % between them. A stronger saturation lifts both. So each place's colour is strengthened by how strong it is
already, as a part of the average (`deserts`): the average stays about the same, and white stays white. Its strongest colours come to at
most 1.5 times the average, as in his pictures (1.3 to 1.6), and a recording that is there already is left alone (a real one of 2007 has
1.8).

| Mars (Lab) | His six newest | Before | Now |
|---|---|---|---|
| How much the colours differ | 8.7 to 14.1 | 6.2 | 9.0 |
| The deserts' strongest red / yellow (95 %) | 23 to 32 / 35 to 42 | 20 / 31 | 23 / 36 |
| Average red / yellow | 13 to 21 / 19 to 30 | 15 / 26 | 17 / 28 |
| Brightness in the middle | 45 to 67 | 68 | 67 |

His plains are greyer or greener still. A full colour matrix would bring that, but it makes the noise four times as strong, and its numbers
would hold for one camera only. *Ask the AI* does as well on Mars as before (1.3 points on 24 simulated stacks).

The sharpness was measured on a recording of 10 December 2022 (11 inch, 9 minutes) against his picture of the same side ten
days before, turned onto it as a sphere:

| Detail of | 0.4″ | 0.8″ | 1.6″ |
|---|---|---|---|
| Alike (correlation), our automatic picture from 40 % of the frames | 0.62 | 0.81 | 0.84 |
| The same from 67 % of the frames | 0.62 | 0.81 | 0.84 |
| The picture sharpened by hand that came with the recording | 0.56 | 0.77 | 0.80 |

So the fine detail is real, and more frames bring nothing. These numbers do not see how *strong* the detail is, and it was too strong: the
blur was read from a limb softer than the detail. Strength of the detail in green against his picture, with the detail of 2.4″ set to 1:

| Detail of | 0.8″ | 0.9″ | 1.1″ | 1.6″ |
|---|---|---|---|---|
| Our finished picture before | 1.50 | 1.39 | 1.32 | 1.12 |
| With the detail as a check on the limb's blur | 1.04 | 0.98 | 1.00 | 1.00 |

The limb of Mars has its own rule (`AIRY`), as its haze is real: no hard edge, and bluish. The clean edge is `AIRY_EDGE` of the blur wide
(of the measured one, also when another is typed in) and `_plain_rim` leaves it alone. The three colours' edges may then lie only as far apart as they do on
recordings whose colours fit (`RIM_APART`); from `RIM_LOST` on the rim is coloured as on other planets. The finished picture of the same
recording against his six (the edge in % of the radius from 80 to 20 % of the brightness, the colours at 0.97 of the radius as a part of
those half way out):

| Limb of Mars | His six | Before | Now |
|---|---|---|---|
| Width of the edge | 3.0 to 7.5, average 5.1 | 3.0 | 4.0 |
| Red left at the rim | -0.21 to 0.59, middle 0.34 | 0.50 | 0.28 |
| Yellow left at the rim | 0.33 to 0.67, middle 0.45 | 0.63 | 0.47 |

On 15 simulated recordings it cost 0.1 points of 100 on average and 0.3 at most. An edge as soft as 0.8 of the blur comes nearer to his width
(about 5 %) and costs up to 0.5. Without the model of the disk the real edge looks much the same, but a ring stands round it.

A small Mars in haze (30 to 60 px wide) needed two more things. Its edge was held to the finest detail and to 6 px at most, and that was
the larger fault: with the true blur put in by hand the pictures were no better. And a part of the softness went into the blur. The sign
for it is `Blur.shape` above `AIRY_SHAPE`: the fitted blur has hardly any wings, where the air leaves wide ones. Then `AIRY_BLUR` of the
blur is taken, where the disk is small in blurs (`AIRY_SMALL`) but not a dot (`AIRY_LEAST`) and the detail cannot tell. The same sign
gives a planet without a name the soft edge. The limits come from 140 simulated pictures (48 recordings) and both halves of them agree, but
only ten recordings decide `AIRY_SMALL`: seven on one side, three on the other.

*Ask the AI* was taught again with this look and today's sharpening, see [the two networks](#the-two-networks).

`Finisher` keeps the result of every step and repeats only what a changed setting needs. That is what makes the sliders live.

**Recipes** (`recipe.py`) hold only what an object needs differently, for example its look, or gentler sharpening for Uranus. Everything else is `None`
and found by itself. The user's recipes are small JSON files, kept with the telescope and camera they were made for.

### The two networks

Neither draws anything. How they were taught and how well they do is in
[How it works](how-it-works.md#12-the-two-trained-networks).

* **Ask the AI** (`ai.py`) gets 73 numbers about the stack, never the picture. It scores many settings and moves four controls: sharpness,
  blur, noise and black, which it only raises (`FREE`), but not all of them on every object (`STAYS`). Ten networks have to agree. It holds
  back where they do not, where there is less than 0.3 points of 100 to win, and on stacks unlike those it has learned from.
  * *Two files.* `ai.npz` is for everything but the Moon, taught in January 2027 with 3,754 lessons. `ai_moon.npz` is the Moon's, from
    December 2026 (section 15 says why).
  * *The look is left to the recipe.* The networks know all eight controls. Moving them all won 2.8 points instead of 2.5 on the lessons of
    December 2026, but it undid the look: a real Saturn's globe came to a Lab L of 77, where the recipe gives 71 and the pictures it was
    measured on have 70 to 73. Without black only 1.1 points were left: most of the gain is haze taken out.
  * *Whoever takes the best of many guesses takes one that is thought too well of.* So some of the settings in the lessons are those that
    networks taught before would choose themselves (`--ask` in `teach.py`). Without that, the same lessons won 0.3 points less (± 0.2, on
    498 stacks), made 9 % worse, and lost 29 points at worst instead of 10.
  * *The ground has to be as strong as the real one.* The AI tells the blur by how strong the detail of each size is. The detail of
    `scenes.jupiter_map` is 1.6 to 2.1 times as strong as on Hubble's maps at every size from 0.35 to 12 degrees, that of `scenes.saturn_map`
    three to five times up to 1.5 degrees. Taught on these, it took calm real clouds for a wide blur: on Jupiter it made the blur wider in
    84 % of the stacks, hoped for 1.7 points from that and lost 0.5. Now the lessons have their own ground (`teach_ground.py`).
  * *The examination* is 1,127 stacks of simulated recordings of maps of the real surfaces, which are in no lesson. It won 3.7 points instead
    of 0.9, and made 11 % worse by more than half a point instead of 28 %. Since the recipe's own pictures of small disks got better (section 7)
    it wins 1.0 and makes 6 % worse. The table of today is in
    [How it works](how-it-works.md#12-the-two-trained-networks). On the bench's richer ground it wins less than before: 1.8 points instead
    of 2.5, and 10 % get worse instead of 4 %.
  * *What to leave alone* was chosen on the recordings with the first half of the seeds, with a loss counted twice, and checked on the other half.
  * *Uranus and Neptune* got worse in 69 % and 42 % of the stacks before. In some old lessons the truth of a very small planet was drawn too
    small, so darkening its edge was rewarded. A lesson whose truth does not fit the outline in the stack is now refused (`teach_recorded.py`).
  * *White* stays where it was typed. One that was found on the recipe's picture goes up when the sharper picture would burn out. Held, it
    burnt out more than 1 % of the disk on 49 % of the Neptunes, now on 27 %. Letting it rise brings 1.0 of the points, most of it on Neptune
    (14.8 points instead of 8.1).
  * *Black* stays below half the brightness of the darkest place that belongs to the object (`most_black`): the 75th percentile of the brightness
    along a planet's edge (the median of a crescent's edge is dark), or the 0.1st of a piece of the Moon. Before, black was raised far above
    the light that really lay beside small disks, and ate into them. 450 limits of this kind were compared on one half of the recordings.
    The best lie on a flat top (half, the 75th to 95th percentile, at the edge itself), and the other half agrees: Uranus 20 % worse instead of
    24 %, Neptune 8 instead of 13, disks under 16 px 11 instead of 18, and no planet loses more than 0.02 points. On the Moon it costs 0.1 points, with 16 % worse instead of 21 %.
  * *Small, blurred planets* it leaves alone: those whose radius is less than 6 times the blur (`FEW_BLURS`). It had learned to add much
    strength there, which made up for a blur that was read too narrow. With the blur right, its steps win nothing (0.02 points less on average) and
    make 14 % of all pictures worse instead of 6 %. The limit was chosen on one half of the recordings and holds on the other (5 and 7 % worse).
    The networks still learned from lessons finished with the wrong blur: teaching them again may win something back there.
  * *Still weak:* the Moon gets worse in 16 %, mostly by black, and Venus in 13 %.
  * It has to be taught again when the look or the automatic sharpening changes much. After the changes of December 2026 the first networks
    made 24 % of the lessons' stacks worse, the ones taught again 6 %.
  * The recipe itself is right on real ground: strength ± 0.15, or a blur 6 % narrower or wider, win nothing on Jupiter or Saturn and lose up
    to 1.8 points. A blur that is not moved stays on Auto: written out to the step of its control (0.02″) it cost two bench Jupiters 0.5
    points each.
* **The trained noise remover** (`trained_noise.py`, off by default) multiplies each layer, place by place, by a number from 0 to 1. So it can
  only take away. A picture made with it says so in the file.

### The same picture from its numbers

A picture is made from its `FinishSettings` alone. The AI only writes numbers that its controls can show (`ai.STEPS`), so whoever sets the
same numbers by hand gets the same picture, bit for bit. `numbers.py` writes them out for *Copy the settings* and for the command line, and
the PNG carries them. A change that breaks this breaks a promise to the user, and a test.

---

## 8. Geometry and derotation

`PlanetView` joins the body, the time and the outline on the picture. It says which pixel shows which longitude and latitude, and back.

* **Outline** (`fit.py`): a globe as the ephemeris says it looked, darkened toward the limb and blurred, is laid on the stack and changed
  until it fits. Saturn is drawn with its rings. It is fitted on a stack, not on frames: from single frames north is off by degrees.
  When the size surely does not fit the written image scale (more than 2 %, on Mars 12 %, 3 sigma and 0.8 × blur / radius), the measured
  scale is used for everything, unless the user typed one in. When the two differ by less, the planet is drawn with the written size. The fit
  mixes up three things on a blurred disk: its size, its blur and how dark its limb is. So the limb darkening is held to what sharp real
  pictures show (`MOST_DARK`), the blur may grow with the disk (`_most_blur`), and a fit that leaves too much of the light unexplained does
  not count (`UNEXPLAINED`). Of 721 simulated stacks with the right scale written, 40 lost it before this and 5 after; the disk was more than
  5 % off on 118 and on 5. Of 1,058 with a scale 20 % too small or 25 % too large, 928 were found out before and 922 after. The finished
  pictures stayed as they were on average, but for a Saturn with its rings from the side. Without a written scale Mars is still typically
  5 % off (10 % before), Neptune 9 %. Giving the fitted blur wide wings was tried and did not help. With a written scale of half the true one the bench's Jupiter had 57 points and has 73,
  as with the right one; Mars 45 and 84, Saturn 62 and 83. A scale written too large had cost less, or even helped a little.
* **North and mirrored**: from the imager; else from the way the detail moves between two stacks; else from the places of Jupiter's moons,
  for which one picture is enough. What cannot be known is said and not guessed.
* **Turning** (`derotate.py`): the light on the globe is divided out, the flat surface is turned, the light of the target moment is put back. The
  picture is resampled once. A stack counts at each place by how well it saw that place, so the limb comes from the recordings that
  saw it best.
* **Winds** (`winds.py`): every latitude turns at its own measured speed. System I and II, or one rigid speed, can be chosen instead.
* **Moons and shadows** are cut out of every stack and put back once, on their own orbits. Saturn's rings, what is behind them and their shadow
  stay where they are.
* **Did it help?** `helped` compares the sum with the best single stack, by the halves of both. When it did not help, the best single one is
  kept and the user is told.
* **R, G and B** (`mono.py`) are turned to one moment, then put together. Infrared or luminance can give the detail.

### Long recordings

`long.py` cuts a recording of Jupiter, Saturn or Mars that lasts longer than twice the
[rotation limit](user-guide.md#6-how-to-record-for-the-best-result)
into pieces of at most that limit. The pieces are stacked, turned to the middle and added up. This is `StackSettings.derotate = "auto"`, the default.

| 20 simulated minutes of Jupiter | Points of 100, finished |
|---|--:|
| In pieces (`auto`) | 72.7 |
| Every frame turned before it is added (`frames`) | 71.7 |
| In one go (`off`) | 61.7 |

At 1.3 times the limit cutting costs 0.6 points, at 1.75 times it makes no difference, at 3 times it wins 5: that is why it begins at
twice the limit. Turning every frame is as sharp in the middle, but tears the limb after many minutes: there the clouds' path and the still
outline are less than a pixel apart, and the grid that bends the frames is far coarser.

The single stacks stay in the `.stacker` file (`io/singles.py`), so that they can be looked at one by one. They are stored in steps of a quarter
of their noise, which takes about a tenth of the full room.

---

## 9. Animations

1. `choose.py` judges each recording against its neighbours. Those lost to clouds are left out and their moments filled in.
2. `steady.py` compares every picture with its neighbours in time and solves for all small errors of place, size, direction and colour
   together, so that nothing trembles and nothing drifts.
3. `paint.py` makes the picture of any moment by turning the nearest recordings to it from both sides. Pictures are never faded into each
   other, except of objects that cannot be turned. The notes say so then.
4. `save.py` writes one picture at a time, so the memory does not grow with their number. OpenCV packs the pictures, and the containers
   (WebP, GIF, APNG) are written here: OpenCV's own writer keeps all pictures in memory, rounds a GIF's times and shows bands in its
   colours.

MP4 and WebM hold VP9. H.264 is left out, because the free encoder is GPL.

One long recording becomes a film too: `pieces.py` cuts it, by default into pieces of 60 s with a new one every 60 s. The `.json` file beside an
animation lists for every picture which recordings it was made from.

---

## 10. Mosaics and the Sun

**A mosaic** is a `Stack` like any other, with its two halves joined in exactly the same way, so the check of what is real still works.

* `place.py`: craters are recognised in neighbouring tiles, then hundreds of small patches in the overlaps are compared, then all tiles are placed at
  once. What is left is bent away softly.
* `light.py`: the same ground is made equally bright in all tiles. What the overlaps do not ask for is not corrected.
* `blend.py`: the seam runs where two tiles differ least. Coarse brightness is blended wide, fine detail narrow.
* `make.py` may take 8 GB, or 80 % of the free memory when that is less. What does not fit is kept on the disk.
* `moonmap.py`: the mosaic is compared with NASA's map of the Moon. The map gives place, north and names, and no detail is taken from it. The maps
  come with the download or from the imager and are never fetched by this program.

**The Sun** has a way of its own in `sun/`: a limb that is found from a piece of it, Newton's rings and uneven light, a separate brightness curve for
the prominences, false colour. In a series the surface is turned back so that spots stand still.

---

## 11. The night

| Step | Module | What it does |
|---|---|---|
| Read | `scan.py`, `quick.py` | Headers, times, `.txt` and `.csv` only: a few milliseconds for each recording |
| Group | `groups.py` | Nights (a break of 6 hours begins a new one; the Sun has its own), sequences, cut captures, filter sets, mosaics |
| Judge | `judge.py` | Clouds, over-exposed, cut off, out of focus, too few frames; which recording is best |
| Plan | `plan.py`, `speed.py`, `why.py` | One row for each object, with the time and disk space it needs, and why something cannot be made. The speed is learnt from the last pieces of work on this computer: seconds that always pass and seconds for each pixel, with the graphics card and without |
| Do | `batch.py`, `state.py` | The plan carried out |
| Tell | `report.py` | One `.html` page without scripts, folder names or anything from the internet |

Clouds for a while, or a planet that left the picture, do not keep a recording out of the derotated picture: the stack leaves those frames out
anyway. It counts how many good ones are left, by the `.csv`. Measured on the 20-minute Jupiter: three whole recordings and one of which only the
first frames were used. The score of the stack went from 72.5 to 72.3 and from 74.0 to 74.6 with 300 frames, to 72.6 and 74.3 with 100, and stayed the
same with 30, as each counts by its sharpness and noise. The limit is 100. With all its 1,200 frames it was 74.5.

What is made without asking: recordings of one planet that are close in time are added up (Jupiter 20 minutes, Saturn 30, Mars 40). An animation
is made from two recordings of a planet on, from ten of anything else, and from one recording of ten minutes or more.

### Batch

* **One failed file does not stop the rest.** Its reason is kept in plain words.
* **Finished work is not done again.** A work is known by a key made of its files (name, size, date), its settings, its flats and darks and the
  program's version. `planetary-stacker-night.json` in the results folder holds the keys. After a crash, a restart or *Stop*, the same call goes
  on where it was.
* **Other settings make it again, and so does the user.** A work with another key that was made before from the same recordings is made again,
  and the plan says why. A second key, of the files and the stacking settings alone, tells whether its stack is still right: then it is only
  sharpened again from its `.stacker` file, and nothing is stacked. A list of an older version has no second key; the stacking settings in the
  `.stacker` file are compared instead. A new version of the program changes the first key and not the second, so old nights get the new looks
  from their stacks. `Options.again` ("sharpen" or "stack", `--again` on the command line, a question in the window when nothing is left to do)
  makes again what is finished and switched on. It is noted in the list before anything is made, so a run that is stopped goes on with it.
* **A new file replaces only the batch's own.** The list notes size and time of every file that the batch wrote. The new files are written under
  a free name first and take the place of the old ones when the work is complete, and only where size and time are still the same. If one file of
  a work was changed, all its new files keep their `_2`, so a picture never lies beside a stack that it was not made from. For a list of an older
  version, a file is the batch's own when its `.stacker` file names the batch's key and it is no newer than the note. What was made in the window
  counts as finished and is never replaced.
* **The best recording of each object comes first.** The look found on it is used for the others. Blur, black and white stay with each picture.
* A lock file keeps a second program out of the same results folder.

### Watching the folder and Live

`watch.py` looks at the folder every few seconds, which also works on network drives. While the imager records, the batch pauses between its
steps. `live.py` follows the recording that is being written: whole frames, no patches, each read once, for at most a part of the time. The
recording always comes first. The file is opened so that it can be renamed or deleted at any moment.

---

## 12. Files

The [user guide](user-guide.md#7-the-files-it-writes) lists what is written for the user. The rules behind it, in
`io/save.py`: an existing file is never replaced (a free name is found), and a file is complete or not there at all (it is written under another
name first).

**The `.stacker` file** is a ZIP:

| Inside | What |
|---|---|
| `image.npy`, `half_a.npy`, `half_b.npy`, `weight.npy` | The stack and its halves |
| `head.npy` | Everything about the stack that is not a picture, as JSON |
| `project.json` | The recipe, the settings as used, the names of the recordings, notes, the program's version |
| the singles | The stacks it was added up from, when there are several |

It is read with `allow_pickle=False`: a file from somebody else cannot run code. Unknown settings are ignored and an unknown word becomes the usual one
(the log says which), so files of older and newer versions open.

**The program's own folder** (`%LOCALAPPDATA%\Planetary Stacker`, on Linux `~/.local/share/planetary-stacker`):

| | |
|---|---|
| `config/settings.json` | What the window remembers |
| `config/app.log` | The log, for *Report a problem* |
| `data/speed.json` | How large the last pieces of work of each kind were, and how long they took |

The masters of flats and darks are in the cache folder (`…\Planetary Stacker\cache`, on Linux `~/.cache/planetary-stacker`).

---

## 13. The window

The picture is on the left with the night on a timeline below it, and two rows of tabs are on the right in the order of the work. How it is used is
in the [user guide](user-guide.md).

| Module | Its part |
|---|---|
| `main_window.py` | Puts the pieces together: toolbar, picture, timeline, messages, tabs |
| `session.py` | What the window works on: the night, the recording in the picture, settings, undo. No widgets |
| `backend.py` | The only door to the rest of the program. Its functions may be called from any thread and know nothing of Qt |
| `work.py` | Everything that takes a while, beside the window |
| `tabs/` | One file for each tab. A tab shows the state of the session (`refresh`) and changes it through its methods |
| `picture.py`, `timeline.py`, `graphs.py`, `player.py` | Drawn by hand. The picture scales only the part that is seen, so 100 million pixels move smoothly |
| `object_view.py` | The planet as it looked at the time of the picture (`geometry/facts.py` has the words). Drawn beside everything else, one at a time |
| `batch_view.py`, `viewer.py`, `impact.py` | The table of the night, its finished pictures, the window to look at them, and the one that tells of a possible impact |
| `collimation.py` | The window that checks the telescope's collimation, with the arrow |
| `help_dialog.py`, `report_dialog.py`, `settings_dialog.py` | Help, *Report a problem*, settings |

Rules for anything new in it: the same words, theme and widgets as the imager, plain English, a tooltip on every control, a control only on the
tab where it belongs. A message says what happened and what to do.

### Threads

| Thread | What it does |
|---|---|
| The window's (Qt) | Widgets only. Results come back to it through a queued signal |
| `work` | Long work, one after the other: stacking, derotating, the batch |
| `preview` | What a slider wants to see at once. Only the newest counts, and an older one with the same key is stopped |
| `ahead` (4) | What will be wanted soon, for example the pieces of a derotated picture |
| `live` | The live picture, which goes on for hours |
| Thread pools | Inside the heavy parts, up to 16 threads (the window asks for at most 6). NumPy and OpenCV let go of Python's lock |
| The graphics card's helper | A process of its own ([why](#the-graphics-card)) |

Closing the window stops all of them through their `Job` and waits for them. Python's garbage is collected on the window's thread only, with the
imager's `collector`: a Qt object that is deleted on another thread can end the program.

---

## 14. The test bench

A sharper picture can be a wrong one. So `bench/` makes **recordings whose truth is known**, and scores what the program makes of them.

* `scenes.py`: planets, Moon and Sun with invented detail finer than any telescope of the bench can show.
* `seeing.py`: thin layers of turbulence, each blown along by its own wind. Every part of the picture gets its own shift and blur, as in reality.
* `simulate.py`: a camera with noise, hot pixels, dust and a colour pattern. The imager's own code writes the files, and the true picture lies beside
  them.
* `score.py`: lays a result on the truth and gives one number from 0 to 100, for the stack and for the finished picture. It also measures the ring at
  the limb, invented detail and wrong places. The number is nearly blind to a picture that is sharpened too much (a Jupiter with a blur 20 % too wide
  goes from 82.0 to 82.2), so three more stand beside it: how strong the fine detail is (`strength`, 1 = as in reality), the `rims` beside edges,
  and the `noise` after sharpening. `compare` warns when a result has more points but also more noise.
* `check.py`: is the picture still the same, and how fast is it? A minute or two, against this computer's baseline.
* `real.py`: real recordings, judged by how well their two halves agree. They belong to other people and are not in the repository.

The results are in [test-results](../test-results/README.md), with what they cannot tell. The commands are in
[development.md](development.md#the-test-bench).

A change to the processing should be tried on three things, as each has shown faults that the others hid: the bench, simulated recordings that the
change was not made with, and real recordings looked at by eye.

`teach.py`, `teach_recorded.py` and `teach_noise.py` teach the two networks from the same simulated scenes. The ground of the
AI's lessons is its own (`teach_ground.py`), because that of the scenes was drawn to look rich. On maps of the real surfaces it was measured how
strong the detail of each size is, and the invented ground is brought to that, a little stronger or weaker every time and another one for every 24
lessons. Only these few numbers come from the real maps. None of them is in a lesson, so they stay an honest examination. The Moon's
lessons are drawn as in the scenes.

---

## 15. Tried and left out

Measured on the bench and on two real recordings, and not kept. Whoever wants to try them again should know what happened.

| Method | Result | Why |
|---|---|---|
| From each frame and patch only the sizes of detail that were sharp in it (Garrel, Guyon & Baudoz 2012) | 1 to 6 points worse, 2 to 3 times more invented detail | At fine sizes the signal of one planetary frame is a hundredth to a thousandth of its noise, so the ranking ranks noise. The method is made for bright stars |
| Dense bending (optical flow) instead of patches | 1 to 2 points worse, 20 to 80 times slower | It follows the noise: 1.6 px of bending on an empty disk |
| Sharpening from several classes of frames at once | +1.0 point in the stack, nothing left of it after sharpening | The best frames are only 1.3 to 1.5 times as sharp as the average |
| Richardson-Lucy as the usual sharpening | Not better, and slower (2 to 14 s) | The Wiener filter already has the measured noise. It can still be chosen |
| Turning every frame inside the stack, for long recordings | A ragged limb after half an hour | [Long recordings](#long-recordings). It can still be chosen on the command line |
| Saturn's rings as a model: circles in their known plane, one brightness for each distance from the axis, fitted through the blur (least squares), taken out before sharpening and put back with clean edges, as the disk of a planet is | With the recording's own blur: the mark in the gap gone, the whole picture's error 4.1 to 3.5 % of the globe's brightness and 83.3 to 83.7 points on the bench's Saturn, but 74.4 to 72.2 points on the short one (gap 4.2 to 6.3 %), and finishing took 3 s for 1 s | The faint C ring beside a bright edge cannot be told from the wing of the blur, so the fit puts light into the gap whenever the blur's shape is a little off. The blur measured from the rings themselves had the right width to 5 % on drawn Saturns of 60 px and more, but too little wing (shape 1.07 for 0.92), and was 45 % too narrow on one of 35 px; the outline's size is 0.2 to 0.3 % off, a third of a pixel at the rings' edges |
| Moons: showing what both halves of the stack share inside the disk, pixel by pixel, where it is clearly stronger than what they share just outside (until December 2026) | Nothing passed on any of five real stacks, and on simulated moons with 12 % regions what was shown agreed with the truth by 0.74 only | The gate was all or nothing, and the fitted blur was round, so every lopsided blur had to be ruled out by the gate. What it compared also held the fit's sky, 1.2 % of the brightness, as if it were false signal |
| Moons: the blur as a free small picture, fitted together with the regions | Rings and false regions of 3 to 8 % on moons without any | As many unknowns as pixels with light: a region and a bump in the blur fit equally well. Kept: the blur as the fitted round one times a polynomial of order 5 in the detail's size and direction, 20 unknowns for each colour |
| Moons: that polynomial alone, without the false signal beside the disk as the measure | A moon without regions behind a telescope with coma got regions of 3 % | A strong coma is not a polynomial of order 5. What is left of it beside the disk tells, and 15 % of the lopsided light that the fit explained counts as false too |
| Moons: one gate for all shapes together, and showing all that was found (no shrinking) | Ganymede in the real recording: 10.2 % shown, agreement with the map +0.71, third of 48 sides. With each size of shape shown by how far it stands above three times the false signal: 5.2 %, +0.92, first of 48 | The finest shapes hold most of the false signal and little of the moon |
| Moons: regions on Europa and Io in the real recordings, 6 to 10 px wide in a blur of 4.5 to 8.4 px, shown without the gate | Agreement with the map of the right side no better than with wrong ones: 11th and 18th of 48 | A moon as wide as the blur holds one or two shapes at most, and the false light beside it is 0.1 to 0.3 % of its brightness, as strong as they are |
| Moons: each moon stacked from its own sharpest frames, not from the planet's | The blur of three real moons got 19 to 29 % narrower with the sharpest 12 % of the frames (Ganymede 5.8 to 4.7 px, Europa 5.4 to 3.8 px), but the regions shown got less true: on Ganymede the error against the map grew from 23.9 to 25 to 28 % of its brightness, and plain simulated moons got false regions of up to 7 %, where the planet's frames gave none on 24 moons. With a milder choice (25 to 40 %) one-minute simulated moons came 4 % closer to the truth, the real Ganymede did not | With less blur from the air, the telescope's own lopsided blur is a larger part of what is left, and it looks like a region. Worth trying again once that blur can be measured, for example on a second moon in the same recording |
| Telling it the telescope's central obstruction (34 % on the bench), which it takes for none | Finished pictures 0.2 points better on average over eight recordings, from 2.0 worse (the Sun) to 1.7 better (Jupiter on an alt-az mount) | The blur is measured from the picture, whatever the telescope is. The imager does not ask for it |
| Taking the telescope's coma out of the finished picture, measured on the planet itself | Up to 12 points better on the bench with a telescope far out of collimation, nothing to see by eye at the 20 to 45 nm of real telescopes | The planet alone told the coma clearly for one real telescope of seven. Collimating brings back contrast, software does not: hence the check of the collimation |
| Smoothing the bending of the air over the two frames before and after | The bending 23 % closer to the truth. Worth as much as 15 to 50 % more frames in simulated recordings, 0 to 14 % in seven real ones with 30 to 70 frames a second, 43 % in one with 92. Not more with drizzle | Nobody sees the difference, and up to three times as many frames have to be aligned. To be looked at again with more real recordings at 100 and more frames a second |
| Drizzle for one-colour recordings: each raw pixel dropped at its place on the finer grid | 0.2 to 0.6 points *less* detail in the stack than enlarging each frame, at 0.30″ and 0.45″ per pixel | Probably because thousands of frames that wander have all the places in between already |
| Trusting nothing that is more than three times stronger than the blur's model lets through, as a guard against the camera's pattern (until December 2026) | The finished pictures of 13 simulated recordings had 74.3 points instead of 76.1. In seven real recordings it cut off detail that the first and the second part in time, stacked apart, both show | What it took for a pattern was the planet, seen through the narrow middle of the blur. Against a strong pattern that is not even at all sizes it did protect: the lessons of the AI have one in two stacks of three, and there the new rule is 0.4 ± 0.2 points worse. No real recording showed one |
| For the Moon without the seeing: reading how fast its detail falls from the picture together with the blur, leaning on a usual value more or less firmly, instead of taking 2.4 for all | On 196 simulated pieces of the Moon 2.6 to 4.3 points better than the 3.0 of planets, against 3.1 for the fixed 2.4. But 4 to 14 % of them lost more than a point (3 % with the fixed one), and up to 31 points instead of 14 | Blur and fall look alike in one picture |
| For the Moon without the seeing: a value below 2.4 | Simulated pieces gain more, 4.3 points at 2.2 and 5.1 at 2.0 instead of 3.3 | On two real recordings the shadows beside bright ground then become darker than black, more than they do with the right blur on a simulated one (one of the two a little at 2.4 already) |
| At the limb: a blur whose width changes slowly with the direction (up to four waves round the disk), as a telescope out of collimation has | In three real recordings the limb asks for it, 20 % wider on one side and 25 % narrower on the other. But in simulated ones with a round blur it finds 20 to 70 % as well, and the limb of Mars comes out up to three times further from the truth | Belts, plains and a cap at the limb look like another blur. The thin line it leaves is taken out by itself |
| The blur from the frames instead of the limb: how much single frames differ from their mean, by size of detail, says how strong the air was (speckle imaging; the planet itself drops out) | On 16 simulated stacks 16 % off on average, mostly too narrow; the limb with the detail as a check is 7 % off. On a real Jupiter 40 % too narrow | It sees only what changes from frame to frame. Coma, a wrong focus and the movement within an exposure are the same in all of them |
| Small disks: the limb held to one shape for all colours | 0.7 points worse on average on real ground, mostly Uranus; fine on Mars | The colours of Uranus do end differently. A narrow room for each colour (`APART`) keeps that and no coloured rings |
| Small disks: only the slope held back, not each colour's size and darkening | No better and no worse in points | A coloured ring comes from a size or a darkening of its own in one colour. The points hardly see it, the eye does |
| Small disks: the planet's size from the date and the scale instead of from the fit | Right to 1 %, and no better once the model's table reached far enough | The fit then finds the size by itself |
| Small disks: looking for the limb 12 px further along each ray | No better | The model ended too near, not the look |
| Small disks: a Mars without its soft rim | 1 to 1.5 points worse | The soft rim is real there too |
| The mean of the limb's blur and the one from the fading of the detail | 10 % off on 14 simulated stacks, where today's rule is 7 % off; no answer on two small or noisy ones | The fading of the detail needs a guess at the planet's own detail. As an upper limit it does not |
| Twice as many frames as reckoned | Finished pictures 0.4 points worse on average | See `suggest_percent` |
| Each size of detail from as many frames as serve it best: stacks of six shares of the frames (2 to 100 %), joined with the best weight at each size, as sharp as the usual stack | Signal against noise 1.2 to 2.2 times as good. Yet on nine simulated recordings, with the same blur taken out, six finished pictures lose 0.4 to 1.0 points, one loses 6.9, one wins 0.7 and a dim Saturn wins 9.0. On a real Jupiter no better than one stack of 36 % of the frames | Noise is not what limits these pictures. Sharpening groups of frames by their own blur and adding them up is the same arithmetic |
| *Ask the AI* taught again only because the blur from the limb was made 5 % narrower: from nothing with 4,200 lessons, with 7,300, or the old networks going on with the new lessons | On 288 stacks of 96 recordings never seen 0.3 points worse, 0.4 worse, and the same (0.06 worse, ± 0.10). On the bench the first came to 74.4, the last to 74.5, the old ones to 74.6 | It moves the controls away from what was measured, so a small change of the measured blur alters little |
| *Ask the AI*: lessons on a Moon whose small craters are less steep than the bench's | On 141 stacks of real ground it won 2.2 points instead of 3.5 | Nearly every piece of the bench's Moon has black shadow, so it should have taught that a picture without black is hazy. Why calmer ground does worse was not found |
| *Ask the AI*: one set of networks for the planets and the Moon, the Moon's lessons as before | As good on the maps (3.5 points), but a real photograph got a black of 7.7 % of white instead of 3.7 %, and ground beside the terminator was lost | Not found. The Moon kept the networks of December 2026 |
| *Ask the AI*: one upper limit for black, the same for every picture (0 to 10 % of white instead of 15 %) | No better on 1,127 stacks, a loss counted twice: 3.0 points at most on planets, as without it | The largest steps win the most where there is haze. What is too much depends on the picture |
| *Ask the AI*: black only as far as its networks agree on it (1 to 8 times their spread taken off) | On planets 0.1 points at best, on the Moon 0.2 better on one half of the recordings and 0.2 worse on the other | They agree with each other where they are wrong |
| *Ask the AI* with white free too, beside sharpness, blur, noise and black | On the same 288 stacks 3.0 points instead of 2.5 | It makes a real Saturn as much too bright as all eight controls do |
| *Ask the AI* more careful, or less, when it moved eight controls: 1, 3 or 4 times the spread between its networks taken off instead of 2, or nothing done below 2 points instead of 1 | On 210 stacks of 70 recordings the more careful ones win 0.2 to 0.4 points less, the less careful one the same with more pictures made worse | Taught on its own choices, it already knows well enough how much it wins |
| For the trained noise remover: a network twice as large in each layer, or the second layer looked at px by px as the finest is | The same score on 200 simulated stacks (within 0.05 points), three times the time to ask | What it is told decides, not its size |
| For the trained noise remover: not asking where a layer is far stronger than its noise | Not possible | It takes away there too: down to a tenth of a layer that is 50 times as strong as the noise |

---

## 16. Tests

`python -m pytest` runs without a screen, without recordings and without the internet. Everything it needs is made up on the spot.

| Files | Cover |
|---|---|
| `test_io_*`, `test_ready` | Every kind of file, whole and damaged; settings files and times; flats and darks; nothing replaced or half written |
| `test_core*`, `test_gpu`, `test_moons`, `test_impact`, `test_long`, `test_singles` | Alignment and stacking against a known truth; the processor taking over from the card; moons; flashes of impacts, and what is none; long recordings and their pieces |
| `test_collimation` | A known coma found again in made-up stars, in and out of focus; what cannot be measured is said |
| `test_finish*`, `test_which`, `test_beyond_smear`, `test_ai`, `test_trained_noise` | Sharpening against a known truth, the hard cases, recipes; the AI only moves controls; the noise remover only takes away |
| `test_geometry*`, `test_facts` | Every sign and convention against the imager's renderer; the outline; winds, moons, rings, filters |
| `test_mosaic*`, `test_sun*` | Tiles, seams, the Moon's map; the Sun's edge, prominences and series |
| `test_animate*` | Every moment against what the planet really looked like; the file formats |
| `test_night*` | Scan, plan and batch with stand-ins and with the real stacking; watching; live |
| `test_from_the_imager` | From the Record button of the imager's real window (`imager_window.py` runs it, with its simulated camera) to the stack: what is true arrives here; also with a meridian flip, on both sides of 0:00 UTC, and when the imager dies |
| `test_gui_*` | The window with a small made-up night, and what a tired user does |
| `test_help` | The guide is true: every name in **bold** is in the window, every control of a tab is explained, links and pictures exist |
| `test_cli`, `test_report`, `test_update`, `test_tryit`, `test_model` | Commands, log and problem report, update check, the simulated night, the shared types |
| `test_bench*` | The bench itself: its air behaves like the textbook's, and its scores go up when a picture gets better |
| `test_release` | Licences, what goes into the download, Windows' files, the release scripts |

GitHub runs them before it builds a release, on Windows, Ubuntu 22.04, Ubuntu 24.04 with Python 3.11, and Linux on ARM64. A push alone starts
nothing there: run them here first, or press *Actions → Tests → Run workflow*.

---

## 17. Versions and the update check

The version lives in one place, `__version__` in `src/planetary_stacker/__init__.py`. How a release is made is in [releasing.md](releasing.md).

At most once a day, and only while that is switched on, the window asks GitHub's public list of releases whether a newer one is out. No account,
nothing about the user or the computer. That is the only time the program uses the internet by itself. *Report a problem* makes a text that the user
reads, edits and posts.

---

## 18. Not done yet

A list, not a promise. The limits that a user notices are in [How it works](how-it-works.md#14-known-limits).

| | What is missing |
|---|---|
| **Comparison with other programs** | The bench can score their results (`bench others`) and `geometry/compare.py` prepares one with WinJUPOS. Somebody has to run them by hand |
| **More real recordings** | Mono through R, G and B filters, mosaics with the imager's list, Mars with a large polar cap, a dated Saturn, planets low in the sky. These parts were tried on simulated recordings only |
| **The graphics card elsewhere** | Tried on one AMD chip. NVIDIA, Intel, Linux and the Raspberry Pi are open. So is measuring the frames on the card |
| **Row and column noise** | Not found in the recording itself, so stripes need a flat |
| **Enlarging** | Never chosen by itself. The *Stack* tab only tells when it is worth a try |
| **A limb softer than the detail** | Why it is so on real recordings is not known. Ruled out by simulation: a glow of 6 % of the light, nine minutes of rotation, colours spread by the air. Where fewer than 5.5 sizes are sure (a small or noisy disk) the limb's blur is still taken, and may be too wide: on one simulated, hazy Mars with a radius of 20 px it was 9.7 px where 6 is best, and cost 11 points. Of 41 such Mars with a radius of 16 to 28 px, 15 lost by the longer table of January 2027, one of them 33 points, though they win 0.9 on average |
| **Small disks lit from the side** | Mercury and Mars of a few pixels far from opposition sometimes get a wrong limb, and lose a few points |
| **Blur in haze** | With a third to a half of the light in the glow it comes out within a quarter of the truth on most simulated stacks, and 40 % off on one in ten. The goal was a tenth. On small disks and on planets lit from the side no glow is looked for. The bench has no hazy recording yet, and no real one was tried |
| **The trained noise remover** | On a large mosaic in colour it takes 1.8 times as long as the usual one. It wins a third of a point, of one point that is there to win |
| **Saturn** | Its faint inner ring is often missing, and the edges of the rings have the largest errors. A model of the rings would need the blur's wings to a few per cent (section 15) |
| **Moons** | Regions show on a moon wider than about two blurs only, and at a third of their true contrast on the one real Ganymede that was tried. No real Callisto and no Io wider than the blur was tried. The moons of the bench are flat disks, so it counts the shading of a real moon as an error (up to 0.9 %). The shading itself rests on the spacecraft papers and was not measured in a recording. Not tried: one moon as the measure of the blur for another, a moon's own choice of frames, a finer grid for its stack. Close to the limb they are left as they are. Saturn's are not drawn as points. The bench blurs a moon once more before it compares, and counts the recipe's stronger colours as an error: its number for moons says too little |
| **Impacts** | No recording of a real one was tried. A satellite that shines up twice on its way is told as two possible impacts, and a light that comes or goes in the middle of the disk can be told as one. The Moon's dark side, where impacts flash too, is not looked at |
| **Collimation** | No real recording of a star was tried. While one turns the screws, the imager's Collimation tab is there: its simulated ring is read alike here, and the two could share the fit |
| **Long recordings** | The size of the pieces was tried on Jupiter only |
| **A planet that is cut off all the time** | It gets no clean edge and is not derotated. Its outline could be fitted to the part of the limb that is there, with the size known from the scale and the date |
| **Two places on the Moon** | After a jump of the mount only the place with the most frames becomes a picture |
| **The bench's own code** | The review of December 2026 left out `bench/` |
| **A damaged SER header** | A file whose header names half as many frames as it holds is read as another type of pixels: it looks exactly like a header with a wrong type, which is more common and is put right. A note says that something is odd |

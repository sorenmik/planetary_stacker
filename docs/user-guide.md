# Planetary Stacker: user guide

This program turns recordings of the planets, the Moon and the Sun into finished pictures and animations. A recording is a
short video of thousands of frames. Most frames are blurred by the air, a few are sharp, and all are noisy. The program finds
the sharp ones, lays them exactly on each other and adds them up. Then it brings out the detail that is really there.

You need no knowledge of stacking to begin. Everything has an automatic setting, and it is a good one to start with. Words in
**bold** are written in the window exactly as here. Rest the pointer on any control to read what it does.

## Contents

1. [First steps](#1-first-steps)
2. [The window](#2-the-window)
3. [From a night to the finished animation](#3-from-a-night-to-the-finished-animation)
4. [The tabs one by one](#4-the-tabs-one-by-one)
5. [When something looks wrong](#5-when-something-looks-wrong)
6. [How to record for the best result](#6-how-to-record-for-the-best-result)
7. [The files it writes](#7-the-files-it-writes)
8. [Recordings of other programs](#8-recordings-of-other-programs)
9. [Recipes and settings](#9-recipes-and-settings)
10. [The command line](#10-the-command-line)
11. [What the program never does](#11-what-the-program-never-does)
12. [Words](#12-words)
13. [A possible impact](#13-a-possible-impact)
14. [Is the telescope in collimation?](#14-is-the-telescope-in-collimation)

## 1. First steps

![One frame, the stack, and the finished picture](media/steps.webp)

*One frame of a recording, the stack of the best frames, and the finished picture. All pictures in this guide are made from
simulated recordings.*

**You have recordings.** Press **Open a folder…** and choose the folder of a night, or drop it on the window. Click a recording
on the timeline, then press **▶ Stack recording**. After some seconds to a few minutes the finished picture is there, and it is
saved. Of a long recording you see a quick preview first. Your recordings are only read.

**You have none yet.** Press **Try it with a simulated night**. The program makes the recordings of a simulated evening and
opens them: the half Moon in overlapping pictures, Jupiter ten times within an hour, Saturn, and clouds in two of them. That
takes less than a minute, and about 280 MB in the folder that the message tells you. The next time the same recordings are
opened. Delete the folder when you no longer want it.

## 2. The window

![The window with a stacked Jupiter](media/window.webp)

* At the top: which **Object** and which **Night** you see, **Open…**, **Live** ([see below](#live-while-you-record)), the
  **Recipe** (the settings to begin with), and the two buttons that do the work: **▶ Stack recording** and **▶ Run batch**.
  While something is being made, **■ Stop** takes their place. What is finished stays.
  A break of more than six hours begins a new night. The Sun by day has one of its own, apart from the planets of that evening.
* In the middle: the picture. Turn the mouse wheel to zoom, and drag to move it. A double-click changes between the whole
  picture and 100 %. Drag the orange line to compare before and after.
* At the top right of the picture: the [Object view](#the-object-view).
* Below the picture: the timeline.
* At the bottom: how far the work is, and the messages: what was found, what was saved and where, and what went wrong.
* On the right: ten tabs, in the order of the work.

**Undo** and **Redo** go back and forth through your changes. When you close the window or open another night while pictures
have changes that are not saved, the program asks first: **Save**, **Don't save** or **Cancel**. Work that still runs goes on
when another night is opened, and saves its files. Work that would save nothing, an animation for example, is asked about.
**Night mode** turns everything red, for your eyes at the telescope.
The keyboard shortcuts are on their own page of this Help window (key F1).

### The Object view

A small drawing of the planet, the Moon or the Sun as it looked at the time of the picture, as in Planetary Imager. It is turned
and mirrored as the picture is, so you can compare the two.

* The planet with its phase and its tilt, Jupiter's Great Red Spot and the shadows of its moons, Saturn's rings, the Moon with its
  light and shadow. The Sun is a plain disk.
* The dashed line is the axis of rotation, with N at the north pole. The arrow shows which way the planet turns. The moons have
  their names, and an arrow at the edge points to a moon outside the drawing. N and E in the corner are north and east in the sky.
* Below it: the size, the phase, the height above the horizon (when the [settings](#9-recipes-and-settings) know where the
  telescope stood), the central meridian, the Great Red Spot, Saturn's rings, and how long a recording may last. ⓘ shows more: the
  distance, the brightness, the axis, and what Jupiter's moons did in the hours around. All times are UTC.
* It follows what is in the picture: a frame, one piece of a long recording, or an animation while it plays.
* When neither the files nor the folder tell what was recorded, it says so. Choose it in the menu behind ⚙, **This is …**

Click its title to fold it up to one line, and again to open it. The program remembers that.
**Object view: draw the planet beside the picture** in the settings takes it away.

A line in orange says when it is not known which way up the picture is. The drawing can then be upside down or mirrored. Say where
north is on the **Derotate** tab. When nobody knows when the recording was made, nothing is drawn until you type in the time (⚙).
The Great Red Spot wanders, so its place is some degrees off in recordings that are years old.

### The timeline

![The timeline of the simulated night](media/timeline.webp)

Every recording is a block at its time. The orange line above is the seeing that Planetary Imager wrote down: high is bad. A
dashed line shows how high the planet stood, when the program knows where the telescope is
([Settings](#9-recipes-and-settings)).

| Colour of the block | What it means |
|---|---|
| Grey | Not stacked yet |
| Orange | Being worked on |
| Green | Stacked |
| Blue | Stacked, but with other settings than now |
| Red | Clouds, over-exposed, cut off or another problem. Rest the pointer on it to read which |

Each block also carries a small sign, so that night mode, where every colour is red, tells them apart: ✓ stacked, … being
worked on, ↻ stacked with other settings, ! a problem. A green block with ! was stacked although something is wrong with
the recording: rest the pointer on it to read what.

Click a block to see the recording. Drag over several, or hold Ctrl and click, to choose them for derotation or an animation.
Long breaks are folded together.

If Planetary Imager or the computer stopped while it recorded, the recording is still in the list, marked with a problem, and
it can be stacked. Planetary Imager offers to finish it the next time you start it. Then the recording gets its proper name.

What was made of several recordings has its own thin row below the blocks, **Results**: a bar from the first to the last
recording that went into a derotated picture, a mosaic, a colour picture from filters or an animation. Rest the pointer on a
bar to read which recordings it was made of. Click it to see the picture, to change it on the **Sharpen** and **Colour** tabs
and to save it. An animation plays on the **Animate** tab. The bars are there again when you open the night another day.

### Live: while you record

Open the folder that Planetary Imager records into, and press **Live** (key L). When a recording begins, its best frames so far
are stacked and sharpened, and the picture gets better every ten seconds. The line on the picture says how many frames there
are and whether the air gets better or worse. The small curve shows how sharp the last frames were: when it falls and does not
come back, look at the focus. When the recording ends, its block appears on the timeline.

It is a quick picture to judge the air and the focus by, and it is not saved. Stack the recording afterwards. **■ Stop**, the
key Esc or a click on the timeline ends it. The recording is only read, and recording comes first: when frames come faster than
the program can look at them on the side, it looks at fewer.

## 3. From a night to the finished animation

This is the whole way once, with Jupiter. You can stop at any step and have a good picture.

1. **Open the night.** Press **Open…** or drop the folder on the window. The program reads the times, the scale and the
   direction of north from the files, and shows the recordings on the timeline. Red blocks had a problem.
2. **Stack one.** Click a good recording: one where the orange line is low. Press **▶ Stack recording**. The best frames are
   found, laid on each other and added up. The result is sharpened as far as its detail is real, and shown on the **Sharpen** tab.
3. **Make it yours.** On the **Sharpen** tab, move the slider between softer and sharper. Or press **Ask the AI** (key A): it
   sets the controls for you. Or press **Choose by eye…**: six versions appear beside each other. Click the one you like, then
   press the button that takes it ("Use number 2"). Every change is shown at once and can be undone.
4. **Less noise.** Jupiter turns so fast that one recording may last only about two minutes. But you can add up several: drag
   over three or four blocks that lie within 20 minutes, and press **⟳ Derotate and stack** on the **Derotate** tab. Each
   recording is derotated to the same moment before it is added.
5. **The animation.** Choose Jupiter under **Object** at the top, so that the timeline shows nothing else. Click the timeline
   and press Ctrl + A: all are chosen. On the **Animate** tab, press **▶ Create animation**. It plays in the window. **Save
   animation** writes the file.
6. **Or everything at once.** The **Batch** tab shows what will be made of the night, how long it takes and how much room it
   needs. Switch off what you do not want, then press **▶ Run batch**. You can stop at any time. The next time it goes on from
   there. To make a finished night again with other settings, see [Running the batch again](#running-the-batch-again).

For the Moon, step 4 is a mosaic instead: open the folder with the tiles and press **▦ Create mosaic** on the **Mosaic** tab.

## 4. The tabs one by one

The first row is about the stack: **Quality**, **Align**, **Stack**, **Derotate**, **Mosaic**. The second row is about the
finished picture: **Sharpen**, **Colour**, **Animate**, **Batch**, **Save**. Changes in the second row are shown at once. After
a change on **Quality**, **Align** or **Stack** the recording has to be stacked again: press **▶ Stack recording**.

A number that the program has found by itself has a small **AUTO** beside it. Type another number to choose it yourself, and
press **AUTO** to go back.

### Quality

**Frame selection** decides how many of the frames are used, the sharpest first.

* **Auto**: several stacks are made from more and fewer frames in one go, and the one with the least noise and blur together
  is kept. The text below tells which shares were tried and which one was taken. Before the recording is stacked, the number
  is only a first guess. How it is done is in "How it works", chapter 2.
* The percent count for each part of the picture, not for the whole frame: every part is made of the frames in which *it* was
  sharpest. So the message "the best 25 % of each part of the picture: 76 of 120 frames in all" means that every part comes
  from its 30 best frames, and that 76 different frames gave at least one part.
* **By hand** and **Use**: you say how many percent. The keys P and Shift + P change it too. A stack needs some frames in each of
  its two halves: when the percent give fewer, more frames are used, and the log says so.

The upper graph shows all frames, sorted from sharp to blurred. Drag its line to choose. The lower graph shows the same frames
in the order of time, so you see when the air was steady.

**Measure frames** looks at every frame without stacking. This happens by itself before a stack.

**Look through** shows single frames in the picture. **In time** goes through them as they were recorded. **Sharpest first**
goes from the sharpest to the worst, and those that are left out come last. The title at the top left tells how sharp the frame
is among the others, or why it is left out. A small ring in the upper graph and a line in the lower one show where it is.

The slider at the bottom of the picture goes from frame to frame. It is there on **Quality**, **Align** and **Stack**. Drag it,
or press ◀ and ▶ (keys Shift + F and F). A click in the lower graph shows the frame of that moment. ✕ or Esc goes back to the
picture.

The card **Recording details** shows what is known about the recording, most of it from the files of Planetary Imager:
**Seeing**, **Exposure**, **Rotation** (how long a recording may last before the planet's rotation smears it), **Lost** frames,
**Scale**, **Camera**, **North** and **Telescope**. Rest the pointer on a value to read where it comes from. A
satellite, a plane or a bird that flies through the picture makes the light jump in one place. A line says in how many frames
that happened, and these places are left out of the stack. Press **Look at them** to go through these frames, with a mark around
the place. In a long recording a few of them are nearly always only the air. When something flashed on a planet, a line with
**Show the frames** and **Play the animation** says so: see [A possible impact](#13-a-possible-impact).

### Align

The air bends the picture, each place differently. So the picture is aligned in many small squares, the patches.

* **Global alignment**: **Object** says whether the frames are aligned on a planet's disk or on a surface with detail, as on
  the Moon. **Reference** says how often the comparison picture is made again from the stack. Two rounds are nearly always
  enough.
* **Alignment patches**: **Patches** tells how many were placed, **Size** how wide they are. With **Each patch picks its own
  best frames** every place is made from the frames that were sharp there. Switch it off when clouds passed. **Show the patches
  on the picture** (key O) colours them: green where many frames were sharp, red where few were.
* **RGB alignment**: **Align red and blue in every frame** takes away colour fringes from the air (atmospheric dispersion)
  before the frames are added up. The **Colour** tab does it once more with the finished stack.

### Stack

* **Size**: **1×** is right for most recordings. **1.5×**, **2×** and **3×** make a larger picture. It shows more only when the
  recording is undersampled: fewer than 2 pixels lie across the finest detail that the telescope can show. An oversampled
  recording gains nothing. The line below tells which it is, as far as the scale and the telescope are known.
* **Colour**: a colour camera sees only red, green or blue in each pixel, in the Bayer pattern. **Debayering** is how that
  becomes a colour picture. **Bayer drizzle** adds up each raw pixel in its own colour only. Nothing is interpolated, but it
  needs 100 frames or more. **Debayer every frame** interpolates the two missing colours from the neighbours before stacking.
  It is better for few frames. **Auto** takes Bayer drizzle when there are enough frames. The line below says what was done.
* **Long recordings**: with **Split into smaller pieces for derotation**, a recording of Jupiter, Saturn or Mars that lasts more
  than twice as long as the rotation limit on the **Quality** tab is split into short pieces. Each piece is stacked, and the
  stacks are derotated to the middle of the recording and added up. This happens by itself, here and in a batch. The line below
  says how many pieces it will be. The program must know when the recording was made: without a date it is stacked in one go,
  and you are told.
* **Flats and darks**: **Use a flat when one fits** and **Use a dark when one fits**. They are looked for beside the recording,
  in a folder called `flats`, `darks` or `calibration` there, and in the folders of the days before and after. They are used
  only when they fit: the same camera, gain, binning and place on the sensor, and for a dark the same exposure. The card says
  what was used, or why not.
* **Result**: how many frames are in the stack, and its size. The button is the same as the one at the top, with the same words:
  **▶ Stack recording**, or "▶ Stack 3 recordings" when several are chosen on the timeline.

### Derotate

A planet turns while you record it. Here several recordings are derotated to one moment and stacked. This gives less noise,
and nothing is smeared. Choose the recordings on the timeline first.

* **Recordings**: **Weight by sharpness and noise** lets better recordings count more. **Leave out clouds and very
  poor seeing** drops recordings that are over-exposed or out of focus, and those with a seeing of more than 1.6 times the
  usual one. Clouds, or a planet that left the picture for a while, only count when fewer than 100 good frames are left.
* **Derotate to**: **Time (UTC)** is the moment the picture will show. **AUTO** takes the middle of the recordings.
  **Central meridian** tells the longitude in the middle of the disk then.
* **Disk and orientation**: **Outline** is the disk as it was found. **North** and **Mirrored** come from Planetary Imager.
  Without them they are found from the way the detail moves from one recording to the next, or from the places of Jupiter's
  moons. Correct them here when they are wrong. **Latitude, longitude and axis on the picture** draws those lines over the
  planet, only on the screen. The program remembers whether you want them. ▦ on the picture (key O) hides the outline too.
* **Rotation**: every latitude turns at its own measured speed. With **Use System I and II for Jupiter** two speeds are used
  instead, as visual observers do. **Derotate moons and their shadows separately** keeps them round. **Keep the best single
  stack when it is better** compares the derotated stack with the best single one, and keeps the better of the two.
* **Result**: press **⟳ Derotate and stack**. Recordings that are not stacked yet are stacked first. A sentence tells whether
  it helped, with numbers. **Show derotated picture** brings it back after you looked at a single recording.
* **Single stacks**: the slider at the bottom of the picture shows the single stacks one by one, before they were
  turned: the recordings, or the pieces that one long recording was cut into. (Keys F and Shift + F; ✕ or Esc goes back to the
  picture.) The card tells the time of each, its noise, its finest detail and how much it counts in the sum. Each is sharpened
  as far as its own frames allow, so it is softer than the picture. The program begins to sharpen them when you open the tab.
  One that is not ready yet is shown unsharpened at once, and gets sharp a moment later. They are kept in the `.stacker` file.
  A file from before they were kept says so: stack the recording again to look at them.

The list at the top left of the picture does the same on the **Quality**, **Align**, **Stack**, **Sharpen** and **Colour** tabs:
choose there whether you see the derotated picture or one of the single stacks. Your choice stays when you change between
these tabs. It is only for looking: the settings count for all of them, and what is saved is the derotated picture.

### Mosaic

Several pictures of the Moon or the Sun become one large one. A planet fits into one picture: with a planet in the picture
everything on this tab is grey.

* **Tiles**: **Mosaic** chooses between the mosaics of the night. Planetary Imager writes a list of the tiles, and the program
  uses it. Without a list, choose the recordings of the tiles on the timeline. A tile that was recorded twice, because of clouds
  perhaps, is used once: the better one. **Show the tiles** and **Show the seams** draw them over the picture.
* **Stitching**: **Match the brightness of the tiles**, **Hide the seams in dark or empty places** and **Warp the tiles so that
  craters line up** should stay on. **Fit the mosaic to the map of the Moon** uses NASA's map of the Moon, so that the shape is
  right and north is known. **North up** turns it.
* **On the picture**: **Names of craters**, **Latitude and longitude**, **Scale in km**. They are drawn over the picture only.
  The **Save** tab can write a second file with them. **Pixel size** is asked for when no file tells it.
* **Flats and darks**: which of them the folder has.
* **Result**: press **▦ Create mosaic**. **Show the mosaic** brings it back after you looked at a tile alone.

The names, the grid, the scale in km and **Fit the mosaic to the map of the Moon** need the maps of the Moon. Planetary
Imager fetches them once, when the Moon is picked in it. Without them on this computer the program says so, and the mosaic is
joined without the map.

![The mosaic of the simulated Moon](media/mosaic.webp)

### Sharpen

* **Sharpening**: with **Auto** the program sharpens as far as the frames allow. The slider makes it a little **Softer** or
  **Sharper** than that (keys S and Shift + S). **By hand** lets you set the layers below. It begins with the same picture as
  **Auto**, made with the slider and the **Blur** as they stand, and from there only the layers change it. **Ask the AI** lets a
  trained network set the controls, and **Choose by eye…** shows six versions. Both are explained below.
* **Real detail and noise**: the program always makes two stacks from different frames. Where both show the same, the detail is
  real. The graph shows how well they agree, from coarse detail to fine. Where the line falls, noise begins. Sometimes a second,
  thin line runs above it: both stacks share more there, but finer than the blur lets through. That is the pattern of the
  camera, not detail, and it is left out. **Mark uncertain detail on the picture** colours those places red.
* **Deconvolution**: **Blur** is how wide a star would look on this stack. It is measured on the planet's edge and on its
  detail. **Method**: **Deconvolution, then layers** is the best for most pictures. **Deconvolution in steps (Richardson-Lucy)**
  is slower and was not better in our tests. **Layers only** is what RegiStax does. **Sharpness** and **Blur** are off then, and
  with **Auto** you see the stack as it is until you move a layer.
* **Layers**: six sizes of **Detail**, the finest first. **Amount** lifts it, **Denoise** takes noise out of it. With
  **Linked** each layer works on what the finer ones have made. **Denoise all** changes all of them together. **Trained
  noise remover** is off. It lets a [small network](how-it-works.md#12-the-two-trained-networks) say how much of each layer is
  noise. It can only take away, and the saved picture says that it was used. It is slower than the usual way: on a very large
  mosaic it can take minutes.
* **Limb and moons**: **Prevent ringing at the limb** keeps the planet's edge clean. Leave it on for planets. **Clean moons
  beside the planet** finishes each moon by itself, as a disk of its known size, lit as that moon is. It is there when the
  picture has such a moon. The moon's edge and its shading are then worked out and not seen, and the picture's notes say so.
  Its brightness, its colours and its dark and bright regions are measured. Regions show only on a moon that is clearly wider
  than the blur, such as Ganymede in good seeing. Switched off, the moons are sharpened like the clouds and look like soft
  blobs. [How it works](how-it-works.md#moons-beside-the-planet).
* **Reuse these settings**: **Apply to the whole night** gives all recordings of this object the same sharpening and colours,
  also those stacked on another day that you have not opened yet. When you close the window, you are asked whether to save them.
  **Save as recipe…** keeps them as a [recipe](#9-recipes-and-settings) for other nights. **Copy the settings** copies every
  setting of the picture as text, by the names of the controls. When it says **By hand**, set **Sharpness** and **Blur** first,
  with **Auto**, and then the layers.

**Ask the AI** (key A) sets four controls: **Sharpness**, **Blur** and **Denoise all** here, and **Black point** on the
**Colour** tab: a darker sky takes haze away. A small network has learned from thousands of simulated stacks which settings bring
a picture nearest to the truth. The look stays yours: **Saturation**, **Gamma**, **Local contrast** and **White point** stay as
you or the recipe have set them. Only a **White point** on **Auto** goes up when a place that got sharper would burn out. The
**Black point** never goes higher than half the brightness of the planet's edge, or of the darkest ground on the Moon. On Saturn
and the Moon **Sharpness** stays too, and on Mars, Uranus and Neptune **Blur**: there the program's own values are better.

* It never touches the picture. The picture is made from the controls, as always. If you set the same controls to the same
  numbers by hand, you get exactly the same picture.
* The tab lists what was changed, from which number to which. You can change each of them afterwards, and **Undo** takes the
  whole answer back.
* It can go sharper than the recipe, even so far that the tab says that part of what you see is noise. Then it expects that the
  detail which becomes visible is worth more than the grain. If you see it differently, move **Sharpness** back.
* The same stack with the same recipe gets the same answer every time. It works on this computer, and nothing is sent.
  [What it has learned, and how well it does](how-it-works.md#12-the-two-trained-networks).
* A small planet in much blur, such as most pictures of Uranus and Neptune, it leaves as it is, and says so: nothing that it
  knows is better there than the program's own values.
* It has not learned the Sun, and very large mosaics are too large for it.

**Choose by eye** works like this. Six versions are shown, or fewer when the control stands at its end and nothing goes further.
Click the best one, or press 1 to 6. **Six more like it** makes six new ones around it with smaller steps. **Use number 1** (or
the number you clicked, key Enter) takes it, and **Back** goes back.
Under **Compare** you say what differs between them: **Sharpness**, **Noise**, **Contrast** or **Colour**. The choice counts
for this picture. Tick **Apply to the whole night** or **Save as recipe** first to keep it for more. The line under the graph
warns when a version shows more than the frames contain.

### Colour

* **White balance**: with **Auto** the planet gets the colour that it is known to have. **By hand** gives you **Red**,
  **Green** and **Blue**. **Align red and blue to green** takes away a red rim on one side and a blue one on the other.
  **Correct dispersion within each colour** sharpens what the air has spread inside each colour, low in the sky. The line
  below says how much that is in blue.
* **Saturation**: how strong the colours are, from grey to strong. Above 1 the belts and spots get stronger colours, and the
  planet's average colour stays as the white balance sets it. To change that one, set **White balance** to **By hand**. Mars gets
  more colour as a whole, and its deserts get more than its dark plains.
* **Levels**: **Black point** and **White point** say what becomes black and white. **Gamma** makes the dark parts brighter
  without burning out the bright ones. By itself the program takes the sky for black, or a shadow on the Moon. A plain in full
  sunlight has neither, and is left as bright as it is. If it looks flat, as it does in haze, raise **Black point** a little.
* **Contrast**: **Local contrast** lifts belts and plains. **Flatten limb** makes the darker edge of a planet or of the Sun as
  bright as the middle.
* **The Moon** (only for the Moon): **Terminator** lifts the ground along the line between day and night.
* **On the picture** (only for the Moon): the same names, grid and scale as on the **Mosaic** tab.
* **The Sun** (only for the Sun): **White light** or **H-alpha**; under **Colour**: **As usual**, **None**, **Gold**, **Red** or
  **Yellow**; **Prominences** makes them brighter without changing the disk; **The disk as a negative** turns the disk's
  brightness over. When neither a settings file nor the name says "H-alpha", the Sun is finished as white light, with a black
  sky, and a line tells you when something beside the disk looks like prominences. Choose **H-alpha** then, or move
  **Prominences**: that does the same.

### Animate

* **Frames**: **Source** says what the animation is made of. **Several recordings** are the chosen ones, or all of this
  object: each gives one frame. **One long recording** is the one in the picture. It is split into pieces, and each piece
  gives one frame. When a night has only one recording of an object, and it is long enough, this is chosen by itself.
* **Piece length** and **Piece interval** are for one long recording: how many seconds each piece lasts, and how many seconds
  after its start the next one starts. 60 and 60 are right for most: ten minutes give ten pieces. With 30 at **Piece
  interval** there are twice as many, which overlap, and it takes twice as long. The pieces are stacked once: other settings
  of the animation use them again.
* **Interpolate** is how many frames are calculated between two recordings or pieces. A planet is derotated to each moment, one
  frame is not faded into the next. The Moon, the Sun, Venus and Mercury cannot be derotated: there each recording fades into the
  next, and with 0 it changes at once. **Stack per frame** says how many of them are stacked for every frame: more means less
  noise. Where a planet turned by more than 50 degrees between two recordings, nothing is calculated: the animation jumps there,
  and a line says so. Jupiter needs 80 minutes for that, Mars more than three hours. An animation of the Moon or the Sun jumps
  over every gap that is more than five times as long as the usual distance of its recordings.
* **Playback**: **Speed** in frames per second. **Loop**: **Back and forth**, **Repeat** or **Pause, then repeat**.
* **Consistency**: **Same sharpening and colours for all frames**, **Match brightness and colour**, **Replace cloudy
  recordings**, **Centre the planet and keep its size**. Leave them on, and nothing flickers or trembles. **North up** is off
  at first: the animation then has the orientation of the finished pictures. Tick it, and a planet is turned with north up and
  east to the left.
* **Text overlay**: **Date and time (UTC)**, **Central meridian**, **Moons' names**, **Telescope and camera**.
* **Result**: **▶ Create animation** makes it and plays it. The player is at the bottom of the picture: **▶ Play** (key
  Space) and a slider to go through it by hand. An animation that is saved already, by **▶ Run batch** for example, is opened by
  itself and can be played at once. An animation shows one object, all in colour or all in mono: with other recordings the
  button is off, and the line beside it says why.
* **Save as**: **File** and **Size** say what is written: the size is the longer side in pixels at most.
  **Save animation** writes the file, **Save single frames** every frame as a 16-bit PNG. The line below names the
  files and their folder, and **Open the folder** shows them.

**Speed**, **Loop** and **File** count at once. Everything else is part of the frames: after a change the tab says so, and
**▶ Create animation again** uses it.

WebP is the best choice for the web. GIF works everywhere, but has only 256 colours. APNG loses nothing and makes large files.
"Single pictures" writes a folder with every picture, for other programs. The videos, MP4 and WebM, hold the VP9 kind of
video: browsers and VLC play it, some phone apps do not. They are offered only when this computer can write them.

### Batch

* **This night** says what **▶ Run batch** will do before you press it: how much is new, how much is finished and stays, and
  how much is made again and why. **Make finished pictures again…** is described
  [below](#running-the-batch-again).
* **Outputs**: **A sharpened picture of every recording**; **Recordings close in time: derotate and stack**; **An animation of
  2 or more recordings**; **An animation of one long recording**, of 10 minutes or more; **R, G and B recordings: combine into
  a colour picture**, for a mono camera with filters; **Mosaic tiles: stitch into one mosaic**. The animations are made as the
  **Animate** tab says; **with date and time in the picture** is the same choice as there. From very few recordings more
  pictures are made in between, so that the film lasts a second or more. Recordings of Jupiter may lie up to 80 minutes apart
  for it. Of what does not turn, as the Moon, an animation takes 10 recordings. The table beside it has one line for each
  object of the night. Switch off what you do not want. Where the night has not the recordings for something, the line below
  it says what is missing.
* **Long recordings: a picture of each piece too**: a recording that lasts too long for the planet's rotation is stacked in
  pieces, which are derotated and stacked. Tick this to get every piece as a picture of its own as well. Half an hour of Jupiter
  then becomes some 17 pieces, one derotated picture and one animation. It is off until you tick it. The pieces are kept in the
  `.stacker` file, so you can tick it later too: nothing is stacked again, unless an older version made the file.
* **Sharpening and colours**: **Settings** are **The same for all recordings of an object**, found on the best one, so that
  the pictures can be compared. Or they are **Separate for every recording**. **Let the AI set the controls** does for the
  whole night what **Ask the AI** does for one picture. With one look for each object it is asked about the best recording,
  and the others follow. The night report says to which numbers the controls were set. The batch stacks and sharpens with the
  recipe of each object. What you set by hand on the other tabs counts for the picture that is open only, also after **Apply
  to the whole night**: **Save as recipe…** on the **Sharpen** tab makes it the recipe.
* **Automation**: **Watch the folder: process what is new** works on every recording as soon as it is finished: it
  gets its block on the timeline and its line in the table when it comes, until you press **■ Stop**. **Slow down while
  Planetary Imager records** leaves the computer to the camera. **Shut the computer down at the end** asks a last time for one
  minute, and is off again the next time you start the program. It cannot be chosen while the folder is watched, because
  watching has no end. The computer stays on while pictures have changes that are not saved.
* **Output folder**: **Results** are written beside the recordings or in another folder, which **Change…** chooses. **Keep**
  says whether the stacks stay. **Open night report** opens a page in your browser with the pictures, the seeing and what went
  wrong.

The finished pictures of the chosen object are shown below the table as they are made, and the animations too. The small icon in
the corner says what each one is: sheets on each other for a single stack, a planet with an arrow around it for a derotated
picture, a screen for an animation, three circles for a colour picture made through filters, four squares for a mosaic, a flash
for a [possible impact](#13-a-possible-impact).

The pieces of a long recording lie on one pile. Click the pile to lay them out, and click it again to put them back.

Click one to look at it in a window of its own: a picture can be zoomed, an animation plays. ◀ and ▶ (the arrow keys) go on to
the others.

#### Running the batch again

Finished work is not done twice. But the batch notices when something that counts has changed since, and makes those pictures
again by itself the next time you press **▶ Run batch**. **This night**, the table and the line under the timeline say so
before:

* Another recipe for the object (**Save as recipe…**), other **Sharpening and colours** on the **Batch** tab, or a newer
  version of the program: the pictures are sharpened again from their stacks. That is fast, as nothing is stacked. The table
  says **Sharpen again**.
* Other stacking settings in the recipe, a recording that has changed, or stacks that were not kept: the recordings are
  stacked again. The table says **Stack again**.
* Other settings on the **Animate** tab: the animations are made again from the stacks. The table says **Make again**.

When everything is made and nothing has changed, **▶ Run batch** asks whether to make it again anyway, and says how long each
way takes: **Sharpen the pictures again** from the stacks that are kept, or **Stack the recordings again**. Sharpening again
is not possible when **Keep** was **Finished pictures only**, as there are no stacks then. **Make finished pictures again…**
on the **Batch** tab asks the same at any time. To make only some objects again, untick the other lines of the table first.
If you stop such a run, the next one goes on with it.

The new files take the place of the old ones, under the same names, as soon as they are complete. That is so only for files
that the batch wrote itself and that nobody has changed since. A picture that you have retouched, and everything you saved in
the window, stays as it is: the new file then gets `_2` at the end of its name. A recording that you stacked and saved in the
window with the same stacking settings counts as finished, and the batch leaves it alone unless you ask for everything again.
**Edit on the Sharpen tab** opens the picture there, **Open on the Animate tab** does the same for an animation and **Open on
the Derotate tab** for a piece of a long recording. **Open in another program** gives the file to the program your computer has
for it.

### Save

* **Picture formats**: **PNG, 16 bit**; **TIFF, 16 bit**; **JPEG**; **FITS, 32 bit** (this one holds the stack, not
  sharpened, for astronomy programs); for the Moon **Also with names, grid and scale (PNG)**.
* **Project and stack**: **Project: the stack and all settings (.stacker)** is the file to go on with. Open it later and change
  what you like, without the recording. **Unsharpened stack (TIFF, 16 bit)** is for other programs.
* **Name and folder**: **Name**, and **Use WinJUPOS name** for the way that program reads the time. **Folder**. **Save
  automatically after stacking** writes the files as soon as a picture is ready, in the formats that are ticked. The picture
  of the Moon with names is written by **Save** alone.
* **Save** (Ctrl + S) writes the picture as you see it now. **Open the folder** shows the files. Pressed again when nothing
  has changed, it writes nothing a second time and says so.

## 5. When something looks wrong

### A bright or dark ring at the edge

![Without and with the clean edge](media/edge.webp)

*One stack, sharpened with a blur that was set far too wide by hand. Left, with* **Prevent ringing at the limb** *off: a
dark gap and a bright ring around the planet. Right, with it on: the ring is gone. The doubled belts come from the wrong blur
too, and stay.*

Sharpening makes a false ring where the bright planet meets the black sky.

* See that **Prevent ringing at the limb** is on (**Sharpen** tab).
* The program needs the outline for it. If the planet is cut off by the picture's edge, or very small, the outline may not be
  found. Frames in which it is cut off are left out as long as there are at least 30 whole ones.
* A blur that is typed in too wide makes a ring too when that box is off. Press **AUTO** beside **Blur**.
* The faint inner ring of Saturn is missing when only pieces of it stand out. That is a [known
  limit](how-it-works.md#14-known-limits).
* A thin bright line at the edge of Mars comes from the telescope itself. Sharpening makes it stronger.

### Onion rings

Even steps in the smooth parts of the planet, like the skins of an onion, or a net of lines all over it.

* It is sharpened too much. Go back to **Auto** on the **Sharpen** tab, and move the slider to the middle.
* Steps in the brightness come from too dark a recording: the camera then used only a few of its brightness values. Record
  brighter, or with more bits.
* JPEG and GIF make steps of their own. Look at the PNG.

### Noisy

* Use more frames: **By hand** and a higher number at **Use** on the **Quality** tab.
* Stack several recordings: the **Derotate** tab. Four recordings have half the noise of one.
* Turn up **Denoise all** on the **Sharpen** tab a little.
* Very few frames, or a very dark recording, stay noisy. The red text on the **Quality** tab tells you so.

### Soft

* Look at the seeing. In bad air no program finds fine detail. Try the recording where the orange line is lowest.
* Move the slider on the **Sharpen** tab to the right. When the graph's line has already fallen there, you sharpen noise.
* Use fewer frames: a lower number at **Use**.
* The recording was much longer than the rotation limit: see that **Split into smaller pieces for derotation** is on (**Stack**
  tab), and that the time of the recording is right.
* Out of focus: all recordings of the night are then equally soft. That cannot be put right afterwards.
* The telescope is out of collimation: that makes every night softer. [Check it](#14-is-the-telescope-in-collimation) with a
  star.
* **Show the patches on the picture**: many red patches mean that few frames were sharp there.

### Colour fringes: red on one side, blue on the other

* The air does this when the planet is low. See that **Align red and blue in every frame** is on (**Align** tab), and **Align red
  and blue to green** (**Colour** tab).
* What is left is a smear inside each colour, blue the most. See that **Correct dispersion within each colour** is on
  (**Colour** tab). It takes out much of it, but not all: what the smear has wiped out is gone. An atmospheric dispersion
  corrector in front of the camera prevents it.

### The derotated picture does not fit

Doubled spots, or the sentence that turning did not help.

* **The time is wrong.** See [below](#the-time-is-wrong). A shared error of all recordings does little harm here. An error that
  differs between them does.
* **North or mirrored is wrong.** Look at the **Derotate** tab. The imager's `.txt` says `NorthFrom=assumed` when nobody told
  it. Clear **North** with **AUTO** and set **Mirrored** to **Auto**.
* **The outline is wrong.** The **Outline** line tells the size that was found. A planet that is cut off gives a wrong one.
* **The scale is wrong.** Perhaps Planetary Imager was not told of a Barlow lens. The planet then has another size than it
  should. The program says so and uses the scale that it measured. A scale that you typed in is kept.
* **The recordings are too far apart.** On Jupiter keep to about 20 minutes, else one side has turned out of view.
* One recording is much worse than the others. Leave it out on the timeline (Ctrl + click).

### The picture is mirrored

A star diagonal mirrors the picture. Left and right are then exchanged, and no turning puts that right.

* Planetary Imager writes into the `.txt` whether the picture is mirrored, once lock-on is calibrated.
* Without that, **Mirrored** on the **Derotate** tab finds it out from two or more recordings. Where moons stand beside Jupiter,
  one recording is enough, if its time is right. Check it: with north up and not mirrored, spots on Jupiter move from left to
  right.
* Animations are shown right way round when it is known. Single pictures are saved as they were recorded.

### The time is wrong

The time matters for derotation, for the longitudes and for the moons.

* The program checks the times in the file. When it had to correct or guess something, a message says so.
* Choose the recording and **The time it was recorded…** in the menu behind **⚙**. Type the middle of the recording in UTC. The
  other chosen recordings move with it.
* One hour off is nearly always summer time: the recording program wrote local time as if it were UTC.

### The program names the wrong planet, or none

Choose it under **This is …** in the menu behind **⚙**. The planet's name in the name of the file or of its folder is enough for
the next time.

## 6. How to record for the best result

**How long.** A planet turns, and its detail moves. A recording is too long when a spot in the middle of the disk has moved by
the finest detail that the telescope shows. These are the lengths with the planets at their largest:

| Telescope | Jupiter | Saturn | Mars | Sun |
|---|---|---|---|---|
| 100 mm | 4 min 40 s | 12 min | 38 min | 7 min 40 s |
| 150 mm | 3 min | 8 min | 25 min | 5 min |
| 200 mm | 2 min 20 s | 6 min | 19 min | 3 min 50 s |
| 250 mm | 1 min 50 s | 5 min | 15 min | 3 min |
| 280 mm | 1 min 40 s | 4 min 20 s | 14 min | 2 min 40 s |
| 350 mm | 1 min 20 s | 3 min 30 s | 11 min | 2 min 10 s |

The Moon has no such limit: one minute is plenty. Planetary Imager works the length out for tonight and sets it by itself.

* **Many short ones are better than one long one.** Record again and again at the limit. Add the good ones up on the
  **Derotate** tab. For an animation record every three to five minutes, for as long as you can. (One long recording works as
  well: it is cut into pieces. But you cannot leave out the bad minutes.)
* **Enough frames.** Below 300 frames of a planet, or 50 of the Moon, the program warns you. Several thousand are better.
* **Bright enough, not too bright.** The brightest part of the planet at 70 to 80 % of full scale ("Peak" in Planetary Imager).
  What is white in the recording has no detail.
* **Short exposures.** Ten milliseconds or less freeze the air. More gain is better than a longer exposure.
* **Room around the planet.** The whole disk must stay in the picture. Keep a margin of a quarter of the disk.

**Set the clock.** The picture's time must be right to some seconds. Jupiter's spots move by the finest detail in about two
minutes, and all longitudes come from the time. Let the computer set its clock over the internet. Planetary Imager checks it and
writes the error into the `.txt`. This program then takes the error out.

**Tell it where north is.** Press Calibrate on the Mount tab of Planetary Imager, and again whenever you have turned the camera.
The imager then knows where north is on the picture, also while the sky turns, and whether the picture is mirrored. It writes
both into the `.txt`, and derotation begins with the right directions.

**Tell it the telescope.** Aperture and focal length on the Setup tab of Planetary Imager. From them come the scale and the blur
of the telescope.

**Mosaics of the Moon.** Neighbouring tiles should overlap by 20 %, the imager's usual value. The craters in the overlap put the
tiles in place. Use the same exposure and gain for every tile. A tile that was cloudy can be recorded again: the better one is
used.

**Flats.** Dust and stripes on the sensor look like detail to a stacker. A flat with the same place on the sensor, gain, binning
and focal length takes them out.

## 7. The files it writes

Results go into a folder called `stacked` beside the recordings, or into the folder you chose. In a folder of your own they are
sorted as the recordings are: a folder for each object, and in it one for each night. A file that is there already is never
replaced: the new one gets `_2`, `_3` and so on at the end of its name. Only the night report and the list of what is
finished are written anew by the next run, and a batch that makes its own pictures again puts them in the place of the old
ones, unless they were changed since ([Running the batch again](#running-the-batch-again)).

| File | What is in it |
|---|---|
| `NAME.png` | The finished picture, 16 bit |
| `NAME-stack.tif` | The stack before sharpening, 16 bit, for other programs. It is linear: twice the light is twice the number. It looks dark and soft, and that is right |
| `NAME.stacker` | Everything needed to go on later: the stack, its two halves and all settings, and the single stacks when it was added up from several. It is a ZIP file with number tables (NumPy) and the settings as text (JSON) |
| `NAME-pieces/DATE-TIME-OBJECT-piece-01.png` … | The pieces of a long recording, each as a finished picture, 16 bit. Only when you ticked it on the **Batch** tab |
| `DATE-TIME-OBJECT-derotated` … | The same three, from several recordings derotated to one moment |
| `DATE-TIME-OBJECT-animation.webp` | The animation, or another ending for another kind of file |
| `NAME-impact-HHMMSS.webp` | A small animation of a [possible impact](#13-a-possible-impact), with the time (UTC) at which it was brightest |
| `DATE-TIME-OBJECT-animation.webp.json` | What it was made from: the recordings, the times, what was left out or filled in |
| `night-DATE.html` | The night report, a page for your browser. It is one file with everything in it, and it does not name your folders or your place |
| `planetary-stacker-night.json` | What a batch has finished, so that it can go on |

`NAME` is the name of the recording. What is made from several recordings is named by the date, the time it shows and the
object, in the way WinJUPOS reads them: `2026-12-26-2215_4-Jupiter-derotated`.

Settings, recipes and the log are in the program's own folder, never beside your
recordings.

**With other programs.** Open the `-stack.tif` in RegiStax or waveSharp to sharpen it yourself. Press **Use WinJUPOS name**
for WinJUPOS: it reads the date and the middle time from the name.

## 8. Recordings of other programs

SER files of every program can be read: 8 and 16 bit, mono, colour and raw colour. So can AVI files that are not compressed. Of
the compressed AVI kinds, HuffYUV, FFV1 and MJPEG work.

Single pictures work too: FITS, TIFF or PNG files, one for each frame. Put the pictures of one recording into a folder of their
own and open that folder, or drop it on the window. All its pictures of the kind that it has most of are then one recording. A
folder with several such folders in it opens them all. A FITS file with many frames in it opens like a video.

These settings files are read when they lie beside the recording:

| Program | Files |
|---|---|
| Planetary Imager | `.txt` and `.csv`: everything the program can use |
| FireCapture | `.txt` |
| SharpCap | `.CameraSettings.txt` |
| ASICap, ASIAIR | `.txt` |

Without a settings file the program finds out what it can: the planet from the names, the colour pattern from the pixels, the
size and the scale from the planet's disk, the times from the file. What it could not find it says. Look at these three things
then:

* **Object** in the toolbar. If it is wrong: **This is …** behind **⚙**.
* The time. Most SER files hold a time for each frame, most AVI files do not. The program then uses the time in the file's name.
* **North** and **Mirrored** on the **Derotate** tab.

### Finished stacks of other programs

A stack that AutoStakkert, Siril or another program has made can be sharpened, coloured and saved here. It is one picture in one
file: `.tif`, `.png` or `.fits`. Press **Open…** and choose the file, or drop it on the window. (A *folder* of pictures is taken
for the frames of one recording.) Several stacks of one planet can be derotated to one moment and stacked, tiles of the Moon
joined, and pictures animated: for now with the [commands](#10-the-command-line) `derotate`, `mosaic` and `animate`.

Give it the plain stack:

* *Not sharpened yet*: no wavelets, no "sharpened" copy (AutoStakkert's file with `conv` in its name is one).
* *Linear*: not stretched, no gamma, no curves.
* *16 bit* or more. A picture of 8 bit shows steps soon.

The program cannot see for certain whether a file is like that. A picture that was sharpened before gets rings and hard grains.

Of its own stacks the program keeps two halves, and only what both show is sharpened. Such a file has none: nobody can test
what in it is real. The program guesses the noise from the finest grain and says so. Look closely, and turn the strength down
when in doubt. When you still have the recording, open that instead.

The object, the time and the filter come from the file's name or the FITS header: `2026-12-26-2134_5-R-Jupiter.tif` (UTC, the
middle of the recording, in tenths of a minute) tells all three. Without the time a planet can be sharpened, but not turned.

## 9. Recipes and settings

A recipe is a set of settings for one object with one telescope and camera. **Auto** in the **Recipe** list uses the one that
suits the object. The program brings one for every planet, the Moon and the Sun. After **▶ Run batch** the list says "Set by
the batch" and the values carry the mark BATCH: they were found on the best recording of the object and used for all of
them. Nobody typed them. After **Ask the AI** the list says "Set by the AI" and the mark is AI.

In the menu behind **⚙**:

* **Save these settings as a recipe…** keeps your settings for the next recordings of this object with this telescope and
  camera. [The command line](#10-the-command-line) uses your recipes too.
* **Back to the automatic settings** forgets your changes to this recording.
* **Delete a recipe** is for those you saved. A recipe file that is damaged, or that needs a newer version of the program, is
  not in the list. The log names it.
* **This is …** and **The time it was recorded…** correct what the files say.
* **Check the collimation…** tells from a recording [whether the telescope is in
  collimation](#14-is-the-telescope-in-collimation).
* **Settings…** opens the program's own settings: **Measure a recording as soon as it is chosen**, **Save the files after
  stacking**, **Open the last night at the start**, **A sound when long work is done**, **Look for a newer version once a day**,
  **Object view: draw the planet beside the picture**, **Look for impacts on planets**, **Stack on the graphics card**, and
  **Show how high the planet stood** with **Latitude** and **Longitude**. The place stays on your computer. It is never written
  into a picture.

**Stack on the graphics card** is off at first. On a long recording it can be about four times as fast, with [the same
picture](how-it-works.md#3-laying-the-frames-on-each-other). When the card cannot be used, the processor does the work, and a
note in the log says why. Short recordings are left to the processor. If the computer screen flickers or freezes while it
works, switch it off again and press **Report a problem**. On the command line it is `--graphics-card`. When the switch is
grey, the program was started from its source code without the Python package `wgpu`; the ready-made program has it.

## 10. The command line

Everything important works without the window too, for scripts and for computers without a screen.

In the Windows download the commands belong to `planetary-stacker-cli.exe` in the program's folder: write
`planetary-stacker-cli.exe stack video.ser` where this page says `planetary-stacker stack video.ser`. The other program,
`planetary-stacker.exe`, opens the window and writes nothing into the terminal. In the Linux download one program does both.

| Command | What it does |
|---|---|
| `planetary-stacker` | Open the window |
| `planetary-stacker FOLDER` | Open the window with this night |
| `planetary-stacker info video.ser` | What is known about a recording, and where each value came from |
| `planetary-stacker stack video.ser` | One recording to a finished picture |
| `planetary-stacker finish picture.stacker` | Sharpen a stack again, with other settings |
| `planetary-stacker finish stack.tif` | Sharpen a [stack of another program](#finished-stacks-of-other-programs) |
| `planetary-stacker derotate a.stacker b.stacker c.stacker` | Derotate several to one moment and stack them |
| `planetary-stacker night FOLDER` | Everything in the folder |
| `planetary-stacker night FOLDER --again sharpen` | A finished night again, from the stacks that are kept |
| `planetary-stacker animate a.stacker b.stacker c.stacker` | An animation |
| `planetary-stacker animate video.ser` | An animation of one long recording, cut into pieces |
| `planetary-stacker mosaic FOLDER` | The tiles of a mosaic to one picture |
| `planetary-stacker collimation star.ser` | [Is the telescope in collimation?](#14-is-the-telescope-in-collimation) |
| `planetary-stacker try FOLDER` | Make the simulated night in this folder |

Some examples:

    planetary-stacker stack video.ser --percent 25 --out D:/results
    planetary-stacker stack video.ser --enlarge 1.5 --graphics-card
    planetary-stacker finish picture.stacker --set strength=0.3 --set saturation=1.2
    planetary-stacker finish picture.stacker --ai
    planetary-stacker night D:/captures/Jupiter/2026-12-26 --dry-run
    planetary-stacker night D:/captures --watch
    planetary-stacker night D:/captures --again stack --dry-run
    planetary-stacker night D:/captures --set anim_text=none --set make_mosaic=false
    planetary-stacker night D:/captures --set make_pieces=true
    planetary-stacker animate stacked/ --set seconds=5 --set format=gif
    planetary-stacker animate long.ser --set piece=60 --set every=60
    planetary-stacker collimation star.ser --aperture 280 --scale 0.11

* `derotate` makes one colour picture of stacks through red, green and blue filters. The filter is read from the recording's
  name (`Jup_2130_R.ser`) when nothing else tells it. `animate` uses only the stacks of one filter.
* `--dry-run` shows what would be made of a night, and stops there.
* `--watch` keeps looking for new recordings. Ctrl + C ends it.
* `--again sharpen` makes a finished night again from the stacks that are kept, with the recipes of now: nothing is stacked.
  `--again stack` makes everything anew from the recordings. Both are described in
  [Running the batch again](#running-the-batch-again); with `--dry-run` they only show what would be made.
* `--only-picture` keeps only the finished picture.
* `--ai` lets the AI set the controls (`stack`, `finish`, `derotate`, `mosaic` and `night`). For a single picture it prints
  the settings. With `finish` and these settings instead of `--ai` you get the same picture again.
* `piece=60` and `every=60` are seconds: a long recording is cut into pieces of one minute, and a new one begins every minute.
* `--no-impacts` does not look for [impacts](#13-a-possible-impact).
* `--json` prints the result for other programs (`info`, `stack` and `collimation`).
* `planetary-stacker stack --help` lists all settings of a command. `anim_text=none` writes no date and time in a night's
  animations.

A batch that was stopped goes on where it was. Finished work is not done again, unless settings that count for it have
changed, or `--again` asks for it.

## 11. What the program never does

* **It never changes your recordings.** The `.ser`, `.txt`, `.csv` and `tiles.json` files are only read: not changed, not moved,
  not deleted.
* **It never replaces a picture.** A new one gets a new name.
* **It never invents detail.** Sharpening brings out what the frames contain. What only one half of the frames shows counts as
  noise. No trained network draws anything into a picture. There are two in the program. The one behind **Ask the AI** moves the
  controls, as you could, and you see each number. The **Trained noise remover** is off until you tick it, and can only take
  away.
* **It sends nothing.** The only thing it asks the internet is which version is the newest, once a day, and you can switch that
  off. A problem report is a text that you read, change and post yourself.

## 12. Words

| Word | Meaning |
|---|---|
| Frame | One picture of the recording |
| Stack | Many frames added up. The noise averages out, the detail stays |
| Seeing | How wide the air smears a star, in arc seconds. Small is good: 1″ is a very good night, 3″ a poor one |
| Patch | A small square that is aligned on its own |
| Limb | The edge of the planet's disk |
| Collimation | How well the telescope's mirrors or lenses are in line. Screws put it right |
| Coma | What a telescope out of collimation does to a star: its light gets a tail to one side. Counted in nm (millionths of a mm) |
| Terminator | The line between day and night on the Moon or a planet |
| Derotate | Turn pictures of a planet to one moment, so that recordings of many minutes can be added up |
| Central meridian | The longitude in the middle of the disk |
| Rotation limit | How long one recording may last before the planet's rotation smears its finest detail |
| Scale | How much sky one pixel shows, in arc seconds |
| UTC | Universal time, the same everywhere on Earth. Recordings and pictures use it |

## 13. A possible impact

Now and then a body of some ten metres hits Jupiter and burns up. From the Earth it is a small round flash of one or two seconds.
Most of those that are known were found by amateurs in their own recordings. So the program looks at every frame of a planet for
such a flash while it measures or stacks the recording.

When it finds one, a window comes up by itself. It says when it happened and where on the planet, and plays a small animation:
once at the real speed, then three times slower. Four short lines point at the place, and the curve below the picture shows how
bright it was. **Show the frames** leads to the frames on the **Quality** tab, with the place marked. The same is said there
under **Recording details**, in the notes of the picture, in the log and in the night report. When the results are saved, the
animation is saved beside them. On the **Batch** tab it has a small flash as its icon. If another folder was opened meanwhile,
no window comes up: the log says it, and where the animation is.

**It is only a possible impact.** A satellite that flashes in the sunlight while it seems to stand in front of the planet can look
just the same. What to do now:

1. Keep the recording, all of it. The frames are the proof, the animation is not.
2. Look at the frames. An impact is a round spot that gets bright within a few frames, fades more slowly, and stays at one
   place of the planet, while the picture trembles. A spot that wanders is a satellite or a plane.
3. Note the time in UTC, as exactly as you can, and whether the clock of your computer was right.
4. Ask whether others recorded the planet at that second. A flash seen from two places far from each other was on the planet. A
   satellite is seen in front of it from one place only.
5. Report it soon, for example to the project [DeTeCt](http://www.astrosurf.com/planetessaf/doc/project_detect.php), which
   collects impacts and looks through recordings for them. Others can then look for a mark on the planet in the next days. The
   program itself sends nothing.

No flash found does not mean that there was none: a faint one is lost in the trembling of the air, and one at the very edge of
the planet is not looked for. How it is done, and how faint a flash is still found, is in [How it
works](how-it-works.md#flashes-of-impacts). If you do not want it, switch off **Look for impacts on planets** in the settings
(⚙).

## 14. Is the telescope in collimation?

In a telescope out of collimation every star has a small tail to one side. A planet gets softer by it, and no program brings
that back. The program can measure it from a recording, and says which way to turn.

Planetary Imager has a Collimation tab, which shows the error live while you turn the screws, and can learn what each screw does.
Use that at the telescope. The check here is for afterwards: it adds up a whole minute, says how large the error is and how
sure that is, tells coma from trefoil, and works on recordings that you have already.

**What to record.** The best is a star out of focus (a "donut"):

1. Let the telescope cool down. Point it at a bright star that stands high, with everything in place as for the planets: the
   same Barlow, filter and camera.
2. Put the star in the middle of the picture, and turn the focuser until the star is a ring with a clear shadow in its middle.
   In a telescope of 280 mm at 0.1″ in a pixel it should be 100 to 250 pixels wide.
3. Choose the exposure and gain so that no part of the ring is white. Short exposures are best, 20 ms or less.
4. Record for one minute.

A star in focus will do too, when it is not white. So will a recording of Jupiter or Saturn that you have already, when a
small moon stands clear of the planet. It is less exact. Large moons do not count, as their dark and bright places look like
an error of the telescope: in a telescope of 280 mm Io and Europa are small enough, Ganymede and Callisto are too large.

**Check it.** Click the recording on the timeline and choose **Check the collimation…** in the menu behind **⚙**. A window
opens. Press **Check the collimation** in it. When the recording does not say how large the telescope is, or how much sky a
pixel shows, type it in at **Aperture** and **Image scale**, and press again. **Obstruction** is how wide the shadow of the
secondary mirror is, about 34 % in most Schmidt-Cassegrains. A ring shows it by itself. For a star in focus or a moon type it
in if you know it. **Measure** is for recordings that do not say what they show, or say it wrongly.

The first line has the answer:

| Coma | What it means |
|---|---|
| Below 20 nm | In collimation. Nothing to do |
| 20 to 40 nm | A little out. Hard to see in a picture |
| 40 to 80 nm | Out of collimation. Fine detail loses contrast |
| Above 80 nm | Far out. The picture is visibly softer |

"Give or take" says how far off the number can be. When the parts of the recording do not agree, the program says that it
cannot tell. The air changes from minute to minute, so check a second recording before you turn anything.

**Turn the screws.** The arrow points to the narrow side of the ring.

1. Put the star in the middle of the picture. Then move it with the mount in the direction of the arrow, about a quarter of
   the picture. Do not turn the camera between recording and collimating.
2. Turn the collimation screws until the star is back in the middle. Small turns, an eighth at a time. If the star goes the
   wrong way, turn that screw back. In a Schmidt-Cassegrain these are the three screws in front of the secondary mirror. Never
   loosen all three, or the mirror can fall off.
3. Focus again, record a new minute and check that. **How to collimate** in the window opens this page.

Two or three rounds are usual. A telescope that is far out is put roughly right by eye first.

Trefoil is light with three corners. When there is much of it, the program says so. Collimating does not take it out. It comes
from a mirror that is squeezed in its holder, or that has not cooled down yet.

So far this was tried on made-up stars, and on four real recordings of Jupiter with a moon, not on a real recording of a star.
How it is measured, and how exactly, is in [How it works](how-it-works.md#the-telescopes-collimation).

How all this is done, and how well, is on the page [How it works](how-it-works.md).

# How it works

This page says what the program does to your recordings, why, and how well it does it. The numbers were measured while the
program was made. "Simulated" means: on made-up recordings, where the true picture is known. "Real" means: on recordings from a
telescope, where nobody knows the truth, so that only the agreement of independent pictures can be tested.

How to use the program is in the [user guide](user-guide.md).

## Contents

1. [The idea](#1-the-idea)
2. [Finding the sharp frames](#2-finding-the-sharp-frames)
3. [Laying the frames on each other](#3-laying-the-frames-on-each-other)
4. [Two halves: what is real?](#4-two-halves-what-is-real)
5. [Sharpening by itself](#5-sharpening-by-itself)
6. [The clean edge](#6-the-clean-edge)
7. [Colour](#7-colour)
8. [Derotation](#8-derotation)
9. [Animations](#9-animations)
10. [Mosaics of the Moon](#10-mosaics-of-the-moon)
11. [The Sun](#11-the-sun)
12. [The two trained networks](#12-the-two-trained-networks)
13. [The numbers you see](#13-the-numbers-you-see)
14. [Known limits](#14-known-limits)
15. [Papers](#15-papers)

## 1. The idea

The air above the telescope is never still. It bends the light, a hundred times a second, and each time differently. Most short
frames are smeared. Now and then one is nearly as sharp as the telescope allows. This is called lucky imaging.

One frame also holds little light, so it is noisy. When a hundred frames are added up, the detail stays and the noise shrinks to
a tenth. That is stacking. The air's smear that is left can partly be undone afterwards, because it is known well what a blur
does. How far it can be undone depends on the noise. That is sharpening.

## 2. Finding the sharp frames

Every frame is measured: how much fine detail it shows in each part of the picture, and how bright it is. Frames that are empty,
double, torn, cut off or clouded are left out. When the telescope turned over to the other side of the pier meanwhile (a meridian
flip), the picture is upside down from then on. The program sees that, uses the longer part, and says so. When a long recording is
stacked in pieces, the pieces after the flip are turned round instead. The program also uses the longer part when
the brightness jumps to another steady level: then the exposure or the gain was changed. Clouds are never that even.

If the planet is cut off by the edge of the picture in nearly every frame, those frames are stacked after all. The picture then
shows the part that was recorded. It gets no clean edge and cannot be derotated, because both need the whole outline.

Few frames give a sharp and noisy stack, many give a smooth and soft one. The best number differs from one recording to the
next. With **Auto** the program makes several stacks and keeps the best one.

Sharp frames count more than less sharp ones, so there is no hard border between used and not used.

### How Auto chooses the number of frames

1. **A first guess.** The frames are sorted from sharp to blurred. The best 100 frames have less noise than the best 10, but on
   average they are less sharp. The program works out for every number of frames how much noise is left and how much sharpness
   is lost. The number where both together are least is the first guess. Nothing is stacked for it.
2. **A trial.** Up to six stacks are made in one go, while the recording is read once: from about a quarter, a half, 0.7 times,
   once, 1.4 times and twice the guess. Every part of the picture is made of its own sharpest frames.
3. **A comparison.** Each stack is made in two halves, from different frames (chapter 4). What both halves show is detail, and
   what differs between them is noise. Detail that is weaker than in the sharpest of the stacks was lost to blur. Lost
   detail counts as an error, just like noise. This is measured for six sizes of detail, from the finest that the telescope
   can show to eight times that, and each size counts the same.
4. **The choice.** The stack with the smallest error is kept. Its two halves are added up, so no light is lost.

This is how it went for one minute and 46 seconds of a real Jupiter, 6,350 frames. 1 would be a perfect stack, and 21 % won:

| Best frames | 4 % | 8 % | 11 % | 15 % | 21 % | 30 % |
|---|---|---|---|---|---|---|
| Score | 0.696 | 0.725 | 0.737 | 0.747 | 0.751 | 0.748 |

A long recording of a planet is stacked in pieces (chapter 8), and each piece chooses for itself. If the best number were more
than twice the first guess, Auto would not find it. The scores usually change little around the best one, so that costs little.

### Flashes of impacts

A body that hits Jupiter or Saturn is a round flash of one or two seconds at one place of the planet. The air makes every place of
a planet flicker all the time, and at the edges of dark belts most of all. So brightness alone says nothing. For planets the
program looks in two steps, while the frames are measured:

1. **In small.** Every frame is made small, about 64 cells across the planet, laid on the planet's middle, and averaged over an
   eighth of a second. Each cell is compared with what it usually shows in the 24 seconds around, and with the ring of cells
   around it, because haze and gusts change more than one cell. What is left is counted in units of the cell's own flicker. A
   cell that goes beyond 7 of them, for a quarter of a second to two seconds, is looked at more closely.
2. **In full.** The frames around that moment are read again. It is told only when a round spot comes and goes, stays at its place
   on the planet while the picture trembles, does not sit on one pixel of the camera, and lasts 0.2 to 8 seconds. A gap in which
   the camera recorded nothing is not counted. A spot that is as bright on one side of the place just before, and on the other
   side just after, flies through. So do three or more lights in a row on a straight line, at one speed.

A long recording is stacked in pieces, and nine seconds on each side of every cut are looked at once more.

**How faint a flash it finds.** Flashes were added to real and simulated recordings, each as bright as a part of the planet's
disk. The first step finds:

| Brightness of the flash | 5 % | 8 % | 12 % | 20 % |
|---|---|---|---|---|
| Found | 9 % | 68 % | 84 % | 98 % |

**False alarms.** There was none in the 16 real recordings of Jupiter and Saturn it was tried on, one of them of half an hour with
107,965 frames. No recording of a real impact has been tried yet, only simulated ones. The search takes about 0.4 thousandths of a
second for each frame, and does not change the stack.

### The telescope's collimation

A telescope out of collimation has coma: each star gets a tail to one side. The air smears a star too, but to all sides alike
once many frames are added up. So what is lopsided in the average picture belongs to the telescope. This is measured only when
you [ask for it](user-guide.md#14-is-the-telescope-in-collimation), and changes no picture.

*A star out of focus* is a picture of the telescope's opening: a ring, with the shadow of the secondary mirror in its middle.
Coma moves the shadow off the middle, by the same amount whatever the focus and the seeing are. The frames are added up with
the middle of all their light on each other. Then the ring is worked out from the waves of the light in three colours, blurred
as the air does it, and fitted: its place, its focus, coma, trefoil, astigmatism, the shadow and the air.

*A star in focus* is fitted in the same way with the finest picture the telescope can make, and *a moon* with its own disk,
whose size is known. The recording is cut into four parts, and each is measured alone. How far they differ says how sure the
answer is.

Measured on made-up recordings of a telescope of 280 mm, with noise and in 8 bits:

| Coma put in | Seeing | Out of focus | In focus |
|---|---|---|---|
| 0 nm | 1.2″ | 0.5 nm | 0.8 nm |
| 30 nm | 1.5″ | 28 nm, 2° off | 29 nm, 4° off |
| 60 nm | 2.0″ | 56 nm, 1° off | 54 nm, right to 1° |
| 45 nm | 3.0″ | 44 nm, 1° off | 52 nm, 16° off |

On a moon the direction is as good, but the amount comes out 10 to 20 % too low.

A ring shows how wide the shadow of the secondary mirror is. For a star in focus and a moon that matters, and has to be known.
When it is not, 30 % is taken, 20 and 40 % are tried as well, and "give or take" gets larger by what that changes.

**Large moons mislead.** Ganymede and Callisto have dark and bright places, and those are lopsided as well. In a real
recording with a telescope of 280 mm Europa gave 4 to 10 nm, and Ganymede, in the same frames, 24 to 28 nm. With a map of
Ganymede put into the fit, 3 nm were left of those. So only moons up to about three times the finest detail of the telescope
are measured.

## 3. Laying the frames on each other

First the whole frame is moved to its place. Then it is divided into small squares, the patches, and each is compared with a
comparison picture (the reference). Between the patches the picture is bent smoothly. The reference is made from the sharpest
frames, and then again from the better stack.

The comparison is the common one of lucky imaging: normalised correlation, to a small part of a pixel. Patches come in three
sizes. In places with little detail a larger one is used, and a patch that nothing can be read from follows its neighbours.

Every place of the picture chooses its own best frames, as the air is sharp here at one moment and there at another. Every frame
is moved only once: all movements are added up first. Moving a picture blurs it a little, and doing it three times would blur it
three times.

A colour camera sees only one colour in each pixel. The usual way, debayering, interpolates the two others from the pixels
around. **Bayer drizzle** does not: each pixel is put where it belongs, for its own colour only. The frames wander a little, so in
the end every place has all three. "Drizzle" was made for the Hubble telescope.

Measured, simulated: detail lies within 0.02 to 0.03 pixels of its true place. The patches bring 2 to 13 points of 100 over
moving whole frames. Letting each place choose its frames brings about 1 point, raw colour 0.2 to 0.5.

**And the moons beside the planet?** They are followed by themselves. The patches lie on the planet, and a moon beside it dances
in the air in its own way. It also moves along its orbit. So its place is looked for in every frame, and it is laid on its own
middle. Where a moon is too faint for a single frame, only its path is followed. The result is kept only when the moon came out
sharper. Measured on two real recordings: the moons danced by 1.05 pixels against the planet, and Io became 13 % narrower.

With **Stack on the graphics card** in the settings the same steps are worked out for many frames at once. 12,000 frames
took 36 to 53 seconds instead of 150 to 230 on the laptop where it was measured (AMD Radeon 860M, with other work going on).
Finding the sharp frames stays with the processor. The picture is the same: 99.9 % of the pixels agree to 0.002 % of the
brightness. The program does not take that for granted. It stacks the first frames of every recording both ways and compares
them. When they differ, or the card stops, the processor does the work, and a note says so.

## 4. Two halves: what is real?

![How well the two halves agree](media/agreement.webp)

*Coarse detail on the left, fine detail on the right. Where the line falls to the dashed limit, the two halves no longer show
the same.*

Is that small spot on Jupiter a cloud, or noise? One picture cannot tell. So the program always makes two stacks. The recording
is cut into short stretches of time, and they go in turn to the one half and the other. Each half is stacked for itself, with
its own reference. They never see each other.

What both halves show is real. What only one shows is noise. This is measured for every size of detail, from coarse to fine. The
method comes from electron microscopy, where the question is the same, and is called Fourier ring correlation. An agreement of 1
means: the same in both. 0 means: nothing in common. The usual limit is 0.143. There the whole stack, which has twice the light
of a half, agrees half with the truth.

The picture you get is made from both halves together. Nothing is thrown away for the test.

**What it cannot see.** A dust shadow or a stripe of the camera is in both halves, so the halves agree on it. Such a pattern is
about as strong at every size, down to the finest, where the blur has left nothing of the planet. There the program measures it,
and takes it off everywhere. A flat, and a planet that wanders over the sensor a little, are the better cure.

The program used to be stricter: it believed nothing that was much stronger than the measured blur should have let through.
That was wrong. Seven real recordings were cut in two in the middle, the first part and the second were stacked apart, and
they agreed on that detail as well as the two halves did. On one Jupiter the program had stopped at 0.62″, and the planet was
there down to 0.57″.

Stacks of other programs come without halves. The program then takes the finest grain of the picture for its noise. That is a
guess, and it says so. On the simulated recordings the pictures came out as good as with halves.

## 5. Sharpening by itself

![Too soft, right, and too sharp](media/sharpness.webp)

*The same stack: not sharpened, as the program chose it, and with the slider at its sharp end and no noise taken out. The net of
fine lines on the right is not on the planet. It is noise.*

First the blur is measured. It is described as the blur of the telescope (from its aperture, and the shadow of its second
mirror) and the blur of the air. How wide it is can be seen at two places: at the planet's edge, which is sharp in truth, and in
how fast the detail fades towards the fine sizes. When it is read from the edge, the blur that is taken out is 5 % narrower
than the edge says. On 21 simulated recordings of Jupiter and Mars that came nearer to the truth: by 1.1 points of 100 on
average and by 2.8 at best. Three of them lost something, 0.6 points at most.

On real recordings the edge can be softer than the detail inside. Then the picture is sharpened too much, and dark and
bright rims stand beside every edge on the planet. So the detail has a say as well. How fast it fades tells how wide the
blur can be at most, even when the planet itself has as little coarse detail as is likely. Where that is less than the
edge says, it counts. This needs many sizes of detail that stand clear of the noise. With fewer the detail may take less
off, 15 % at most. From only a few the answer can be that there is no blur at all, and then the edge is believed. The
detail never takes off more than a quarter. On a Mars of
December 2022 the blur came down from 4.1 to 3.3 pixels. Before, the detail of 0.8 to 1.1″ was 1.3 to 1.5 times as strong,
next to the coarse detail, as in Damian Peach's picture of the same side; now it is as strong as there. On 13 simulated
recordings nothing got worse.

On Uranus, Neptune or a distant Mars the whole planet is often only a few times as wide as the blur, and nothing but the edge can
tell how wide the blur is. Until January 2027 the program often did not find the edge of such a planet. It then took a blur of
1 or 2 pixels where it was 5 to 9, and the planet stayed a pale blob, up to twice too large. Now it looks for the edge further
in and further out, and knows how dark the sky has to be many widths away from a small planet. There is a risk: many edges look
the same when they are so blurred, and the one that fits best by chance can have a dark middle or a coloured ring. So on a
small planet the edge may only be what the edges of large ones were found to be. Measured on 250 simulated pictures of planets
less than 24 pixels wide, made from maps of the real surfaces: 81 points of 100 on average instead of 64. Before, 67 of
them had less than 50 points, now 9. One in seven lost more than half a point.

On a small Mars in haze the edge itself is soft, and a part of that passes for blur. On a large disk the two can be told apart,
on a small one they cannot. So where the edge looks like that (see *Mars ends softly* below), the disk is less than eight blurs
wide and the detail cannot say how wide the blur is, 0.7 of the blur is taken. On 11 of 56 simulated Mars of 30 to 60 pixels
that made the picture better by more than half a point, by 5.4 at most, and it made none worse. Disks less than 28 pixels wide
are left out, as their edge does not tell what shape the blur has.

A piece of the Moon has no such edge. When the recording says how good the seeing was, the program uses that. Planetary Imager
writes it down when it has measured it. Otherwise only the fading of the detail is left, and then the program has to know how
fast the detail would fade without any blur. The Moon, with its craters and shadows, has more fine detail than a planet. When
it was taken for a planet, its pictures came out too soft. Measured on two simulated recordings without the seeing: 57.7 and
62.0 points of 100 before, 67.6 and 73.6 now. With the seeing they get 83. So for the Moon it is worth measuring the seeing.

Thin cloud, haze, dew and dust do something else: they spread a part of the light far around the planet, as a glow. The glow
is wide and weak, the blur narrow. So the edge is fitted twice, once with the blur alone and once with a glow beside it. How
much glow there is, is read from the light outside the edge, beyond the reach of the blur. Where there is glow and the fit
with it is clearly the better one, it counts: the glow is taken out of the picture together with the blur, and the blur
stays as wide as the edge itself says. In thick haze few sizes of detail stand clear of the noise, so the detail has no say.
What the fitted glow leaves in the sky further out (a glow can reach further than the edge can tell) is taken out as well:
the middle brightness at each distance from the planet, so that a moon stays.

Measured on nine simulated recordings, from the recording to the finished picture, in points of 100, before the glow was looked
for and today: with half of the light in the glow Jupiter went from 13 to 64 and Mars from 46 to 78. With a tenth to a third
of it, the change lies between 2 points less and 2 points more. No real recording in thick haze has been tried yet.

Then each size of detail is made as strong again as the blur made it weak, but only as far as it is real. If half of what is
there is noise, half is kept. Where the two halves stop agreeing, nothing is made stronger. This is called a Wiener filter. The
program has nothing to guess: the blur and the noise are both measured.

A stack holds sharp frames and less sharp ones. So its blur has a narrow middle that lets fine detail through, and the
planet's edge shows mostly the wide part. How much more came through is read from the detail itself: a planet's detail
grows weaker towards the fine sizes at an even pace, and what is stronger than that pace and the blur together was blurred
less. So it is sharpened less. Where the stack is too small or too noisy to read this, the program is more careful
everywhere.

On 13 simulated recordings the finished pictures went from 74.3 to 76.1 points of 100 with this. Twelve became better, by
4.0 points at most, and one stayed the same.

Whether the strength is right can be tested directly. One half is sharpened and compared with the other half, which it has never
seen. Too soft or too sharp, and the difference grows. On simulated planets the strength that the program chose was the best one
or the one next to it.

The slider on the **Sharpen** tab goes to both sides of this point. To the right of it you see more, but not more that is true.
The noise that is left is then taken out layer by layer, stronger where there is more of it, and colour noise more than
brightness noise. Where the blur is many pixels wide, colour noise is taken out of coarser layers too: it would show as blotches.

The six layers are the ones that RegiStax made popular (wavelets). They are there for your taste. **By hand** begins with the
picture that **Auto** made. From there only the layers change it.

## 6. The clean edge

A planet's edge is a step from bright to black. Every method of sharpening makes a bright and a dark ring beside such a step.
The program therefore draws a smooth disk with the measured size, brightness and darkening towards the edge, and takes it away
from the stack. What is left has no step. That is sharpened. Then the disk is put back with a clean edge.

Measured, simulated: rings of 5 to 11 % of the disk's brightness shrink to about 1 %.

**The disk is lit from where the Sun stood.** At opposition the Sun shines on Jupiter from right behind us. Two or three months
earlier or later it shines from up to 11.6° beside us. Then one side of the disk ends sharply and the other fades out within a
few pixels. A disk drawn the same all the way round does not fit that, and sharpening made a second, dark line inside the edge
of what was left over. The date of the recording says how far from the side the Sun shone. From which side is read from the
picture, because the picture may be turned or mirrored. If the picture shows no such light, the date is taken to be wrong, and
the disk is drawn as at opposition.

No telescope blurs exactly as the program reckons, so a thin line along the edge can still be left. On Jupiter, Uranus and
Neptune a line that is finer than the blur and follows the edge over 10° and more is not taken for a cloud. It is taken out
before sharpening. On Mars it stays, as the edge of a dark plain can lie there.

Measured: on Jupiters of six real nights the lines along the edge became 34 to 72 % weaker, and about 70 % where the Sun shone
from 8° or more beside us. On simulated Jupiters the disk's middle is found to 0.1 pixels instead of 2, and the picture near the
sunlit edge is a fifth closer to the truth.

**Mars ends softly.** The clean edge of other planets is about half as wide as the finest detail, and its rim takes its colour
from the disk just inside it, because a colour that is blurred more than the others would leave a coloured ring. On Mars haze
lies over the edge. It is real, bluish, and fades out. So its edge is made 0.6 of the blur wide, however fine the detail on the
disk is, and the rim keeps its own colour. When a lens draws one colour larger than the others, that difference is
taken out at the rim. When the colours do not fit each other at all, the rim is coloured as on other planets.

Measured when this was built: on 15 simulated recordings of Mars no result lost more than 0.3 points of 100. Where the edge
itself is soft, the false bright ring inside it fell from 2.5 to 4.5 % of the disk's brightness to 0.7 to 1.4 %. Where there is
haze, blue at the edge is 1.6 times as strong as red there, compared with the middle of the disk; in truth it is 1.7 times, and
it was 1.4 before.

Until January 2027 the edge was never made softer than the finest detail or than 6 pixels. On a Mars of 30 to 60 pixels in haze
that cut it off too hard, and the worst pictures had a torn rim. Measured on 56 simulated pictures of that size, made from
NASA's map, together with the narrower blur of section 5: 73.7 points of 100 on average instead of 70.9. Eighteen became better
by more than half a point and one worse, by 0.7. The worst of them went from 20 points to 45. On all 140 simulated pictures of
Mars the average rose from 70.8 to 72.0; six lost more than half a point, 5.1 at
most. The largest losses are on large, very blurred disks.

A file of another program does not always say which planet it shows. The edge itself can tell: the air leaves wide wings around
every point, and a soft edge of the planet's own does not. Where the blur read from the edge has no such wings, the planet gets
the soft edge as well. Of 26 simulated Mars like that, 25 had haze. A few other planets look like it too. On 80 stacks without
a name that were not Mars, two got better by more than half a point and one worse, by 1.6.

A strong edge inside the planet, such as the edge of a polar cap, gets such lines too. They are held back there. But the shadow
of a moon is no such line: it is a black spot smaller than the blur, and the blur has filled it with light. So a small dark
spot may become darker than it is in the stack. On a simulated Jupiter the shadows of Io and Europa have 5 % of the brightness
around them. The stack shows 54 and 61 %. The finished picture showed 22 and 11 %, and now it shows them black.

### Moons beside the planet

A moon of Jupiter is a disk of a few pixels, hardly wider than the blur. Sharpening that is made for clouds turns it into a
coloured blob. But more is known about a moon than about a cloud: its place and its size, from its orbit. So the program takes
each moon out of the stack and finishes it by itself:

1. It looks for the blur that makes a round disk of the known size look like the moon in the stack, in each colour. The colours
   are laid on each other.
2. It draws the disk with a clean edge, as soft as the planet's, and lit as that moon is. Io and Europa get darker towards
   their edge, Ganymede and Callisto hardly: that is known from the spacecraft. The side towards the Sun is a little brighter.
   **The edge and the shading are worked out and not seen.** The picture's notes say so, and **Clean moons beside the planet** on
   the **Sharpen** tab switches it off.
3. Brightness and colour are measured: all the light of the moon in the stack, spread over the disk.
4. Dark and bright regions are shown as far as the stack holds them. They are a few smooth shapes on the disk, as many as
   the moon is wide in blurs. No map is used, and nothing is drawn that was not measured.

**What is a region, and what is the telescope?** A telescope a little out of collimation, or the air that draws the colours
apart, makes a moon brighter on one side. That looks like a region and is the same in both halves of the stack. So the regions
are fitted together with everything else that the blur can be: wider, drawn out one way, heavier on one side. Then the program
looks beside the disk, where no moon is. What both halves still show alike there is false, and the regions must stand clearly
above that: about three times. Shapes of one size that do not are left out, the others are shown a little weaker than found. A
moon narrower than 1.2 blurs gets none.

A moon close to the planet's edge, in front of the planet, at the border of the picture, or smaller than 1.4 pixels across is left
as it was.

**Is it real?** Jupiter's large moons always turn the same side to the planet, so the time tells which side was seen. For the
test only, the maps of the U.S. Geological Survey from Voyager and Galileo were turned to that side and blurred as the telescope
blurs. Ganymede, 14 pixels wide in a real recording with a blur of 6 pixels: what the program shows agrees with the map by
+0.92 (1 is the same, 0 is nothing in common). Against 47 wrong sides, turned and mirrored, it is +0.33 on average and
+0.85 at most. It shows about a third of the map's contrast, 5 % of the brightness where the map has 19 %: the rest is not sure
enough. Europa and Io in four other real recordings are 6 to 10 pixels wide, as wide as the blur or narrower. They hold nothing
that stands above the false light, and they stay plain. That is the usual case: only a moon wider than about two blurs shows
regions, which means Ganymede or Callisto in good seeing.

Measured, simulated, against the true picture: the error of the moons fell from 37 to 9 % in good seeing, and from 49 to 21 % in
poor seeing, with the clean edge alone. What is left in poor seeing is the soft edge and not the light or the place: see
[Known limits](#14-known-limits). With the shading and the regions, on 84 made-up moons with and without regions, in good and poor
seeing, with coma, astigmatism and colours drawn apart: a moon with regions is 5.1 % from the truth instead of 6.4 %, and what
is shown agrees with the true regions by 0.88 instead of 0.74. A moon without regions is 3.2 % off instead of 3.5 %, and none
of them got a region. No case got worse by more than 0.1 %. These made-up moons are lit as the program takes moons to be lit, so
the numbers of the plain ones say only that nothing was spoiled. In nine whole simulated recordings the moons are flat disks
without any shading. There the bench's number stayed as it was: 31.0 % after 31.2 %, between 0.9 % worse (Io, now darker towards
its edge) and 1.4 % better. No moon without regions got one, and the planet did not change by a single value.

## 7. Colour

Nothing on a planet is white, so "make the white white" does not work. But the colour of every planet as a whole is known from
measurements. The program sets red, green and blue so that the whole disk has this colour, as seen in sunlight. That is good to
a few per cent. Your taste may differ, and **By hand** is there for it.

What counts is the colour on the screen. Planets are finished with a lower gamma than a screen expects, as that gives more
contrast, but it also makes every colour stronger. The program reckons with that. A **Saturation** above 1 makes the belts and
spots differ more in colour, and the average colour of the planet stays. On Saturn that makes the globe warmer and the rings
greyer. Mercury, Venus, Uranus and Neptune have hardly any coloured detail, so there the whole disk gets the stronger colour.

On Mars the whole disk gets more colour too, and the deserts get more of it than the dark plains. The filters of a colour camera
overlap, so deserts and plains come out nearly alike in colour. The more colour a place has, the more it is strengthened, until
the deserts stand out as they do in the pictures of a master. A recording that shows them so already is left alone. White polar
caps and clouds stay nearly white.

The Moon is the exception: its average is made grey. In truth it is a warm brown, but nobody shows it so. A higher **Saturation**
brings out its bluish and brownish plains.

How dark, how colourful and how contrasty a picture is by itself is taste. The program's settings for each target were chosen so
that its pictures measure like those of a master of the field.

The air also spreads the colours: blue stands a little higher than red. The three colours are laid on each other by the planet's
edge and by the detail they show. The edge alone can be wrong: light that spreads to one side in one colour moves the edge, but
not the clouds. Inside each colour the spread is a small blur in one direction. With a colour camera the program takes out a part
of it.

## 8. Derotation

Jupiter turns once in less than ten hours. In two or three minutes a spot in the middle of its disk moves by the finest detail
that a 20 cm telescope shows. So the time for one recording is short, and the noise is what it is. Derotation adds up several.

**Where is the planet?** A globe is drawn as it looked at that time: flattened, tilted, with its phase, darker towards the edge.
It is laid on the stack and changed until it fits: the middle, the size, the direction of the axis. On Jupiter and Saturn the
belts tell the direction as well. Saturn is drawn with its rings.

**How large is it?** The size in pixels also tells how much sky one pixel shows, as the planet's real size that night is known.
But in bad air a slightly larger disk with a darker edge looks almost like a smaller one that is blurred more. So the program
reckons with how far off it can be: by 2 % on a sharp picture, by more in bad air, and always by 12 % on Mars, where haze and
dark plains lie at the edge. Only when the scale in the file is further off than that is the measured one used, and you are
told. Otherwise the file counts.

Measured on 721 simulated stacks with the right scale in the file: it was replaced by a wrong one on 40 of them before January
2027, on 5 now. Of 1,058 stacks with a scale 20 % too small or 25 % too large, 922 were found out, 928 before. A scale that is
wrong by a few percent only shows on a sharp picture.

**Which way does it turn?** Planetary Imager writes down where north is and whether the picture is mirrored. When that is
missing, two stacks of one night tell it: the detail must move the right way from one to the other. One picture of Jupiter is
enough when moons stand beside it: their places are known for every minute, and they fit only one way. Without moons, one picture
cannot tell which end is north.

**How fast?** A planet of gas has no single day. Each latitude has its own wind. The program uses measured winds: Jupiter's from
the Hubble telescope, Saturn's from the Voyager probes. Mars turns as the solid body it is.

**All together.** Every stack is turned to the same moment, laid onto the others by its detail, and added up. (Saturn's
stacks are not moved: its rings do not turn, so each stays where its outline was found. All of them get the same size, as nearly
closed rings do not tell it exactly.) A better stack counts more. What has turned into view only in one of them comes from that
one. Moons and their shadows move at their own speed. They are cut out of each stack and put back once, where they were at that
moment.

**Did it help?** The result is compared with the best single stack, again by the two halves: is the detail still there, and is
it further out of the noise? If not, the best single stack is kept, and you are told.

A recording of many minutes is cut into pieces no longer than the planet's rotation allows. Each is stacked for itself, and
the stacks are turned to the middle and added up as above. This begins at twice the time the rotation allows. Below that, one
stack of everything was as good or better. Turning every single frame before it is added (`--stack-set derotate=frames`) is as
sharp in the middle, but tears the planet's edge after many minutes.

Measured, a simulated Jupiter of 20 minutes, points of 100 for the finished picture: 72.7 in pieces, 71.7 with every frame
turned, 61.7 in one go. A real Jupiter of 30 minutes came out sharp with a clean edge from 17 pieces.

Measured, simulated: the middle of Jupiter is found within 0.03 pixels, its size within 0.08 %, its axis within 0.06°. Real:
eight stacks of Jupiter turned to one moment kept 98 % of the fine detail of the best one, with 0.42 times its noise. Two real
stacks 34 minutes apart fitted with the measured winds. Turned as a solid ball they were half a pixel apart.

## 9. Animations

Between two recordings, the pictures in between are made by turning the planet, from both sides, not by fading one picture into
the next. Fading makes a spot vanish in one place and appear in another. Turning makes it move.

When north is not known for some of the recordings, each of them is compared with the nearest one for which it is, both ways up: a
German mount turns the picture over when the planet crosses the meridian. The others stay as they are.

Neighbouring pictures are compared, and small errors of place, size, direction, brightness and colour are taken out together. A
real change stays: a bright zone that turns into view still makes the planet brighter. All pictures are sharpened with the same
settings.

Measured, simulated: the pictures in between are off by 0.35 % in fine detail, against 1.0 % with fading. At moons and shadows
it is 1.4 % against 7.7 %. Jumps are 0.005 pixels, flicker is 0.004 %. Eight real pictures of Jupiter jumped by 0.055 pixels in
green and red, and by 0.2 in blue.

A picture in between is worked out from its neighbours. It is not a recording of its own. The `.json` file beside the animation
lists for every picture which recordings it was made from.

## 10. Mosaics of the Moon

Each tile is stacked. Then craters that two tiles both show are found, and many small patches in the overlap are compared. All
tiles are placed at once, so that all pairs fit as well as they can together. What is left is bent away softly, half from each
side.

The tiles are made equally bright from what they show of the same ground. The seam is laid along the line where the two tiles
differ least. Coarse brightness is blended wide and fine detail narrow, so that nothing is doubled.

With NASA's map of the Moon, which Planetary Imager uses too, the program finds out which crater is where. That gives north, the
scale, names and a grid. The map is only used to place the picture. No detail is taken from it.

Measured, simulated: tiles within 0.2 pixels, steps at the seams below 1 %.

## 11. The Sun

The Sun's edge is found also when only a piece of it is in the picture. The darker edge can be evened out. Light from one side
and the stripes called Newton's rings are taken out, as far as they are regular. In H-alpha the prominences beside the disk are
a hundred times fainter than the disk, so they get a brightness of their own. In a series the surface is turned back, faster at
the equator than near the poles, so that spots stay in place.

The colour is painted on. A picture through an H-alpha filter has only one colour, and gold is a custom, not a measurement.

## 12. The two trained networks

Neither of them draws anything. One moves the controls, the other says how much of the noise to take away. Both are small, work
on your computer, and have learned from simulated stacks only: planets and pieces of the Moon whose true look is known, spoiled
as a telescope, the air, haze and a camera would.

### The AI that sets the controls

**Ask the AI** does what somebody with much practice would do: look at the stack, and turn the controls. It is told 73 numbers
about the stack: how much the two halves agree at each size of detail, the noise, the blur, how bright and how colourful the
picture is, how much light lies beside the planet. It never gets the picture, and it gives no picture back. Its answer is four
numbers, each one that the control can show: **Sharpness**, **Blur**, **Denoise all** and **Black point**. A higher black point
makes the sky darker and takes haze away; the AI never makes the sky lighter. The look is not its business: **Saturation**,
**Gamma**, **Local contrast** and **White point** stay as they are. On some objects it leaves one of the four alone
as well, see below.

It has learned like this. A simulated stack is finished with 48 different settings, and each result is compared with the truth
finished in the look of the recipe. The network learns how many points each setting wins or loses. For your stack it is asked
about many settings, and the best answer counts. There are ten networks, taught apart from each other. Where they do not agree,
the controls stay near the recipe. The networks know what all these eight controls bring, and the first ones moved them all.
That won 0.3 points more, but it changed the look: a Saturn became too bright, and Mars paler than the recipe wants it. In the
lessons, some of the 48 settings are those that networks taught before would have chosen. That shows them where they hope
for too much.

The ground in the lessons is invented, but it is as strong as the real one. That matters, because the AI tells the blur by how
strong the detail is at each size. Until January 2027 it had learned on the pictures of the test bench, whose clouds are about
twice as strong as the real ones on Jupiter, and the fine ones on Saturn three to five times. It took the calmer real clouds for
a wider blur, and sharpened too much. Now the strength of every size was measured on maps of the real surfaces, and every 24
lessons have a ground of their own. The maps themselves are in no lesson, so they can be the exam.

This is how it does on real ground: simulated recordings of maps that the Hubble telescope and spacecraft have made, all of them
with telescopes, air and cameras that it has never seen. Points are of 100, against the recipe's own settings. "Better" and
"worse" are by more than half a point.

| Real ground | Stacks | Points won on average | Got better | Got worse | Worst |
|---|---|---|---|---|---|
| Mercury | 127 | 1.7 | 17 % | 2 % | −3.7 |
| Venus | 144 | 0.9 | 23 % | 13 % | −7.2 |
| Mars | 140 | 0.1 | 3 % | 1 % | −0.8 |
| Jupiter | 144 | 0.5 | 28 % | 2 % | −0.8 |
| Saturn | 144 | 1.4 | 41 % | 10 % | −3.9 |
| Uranus | 143 | 0.0 | 0 % | 0 % | 0.0 |
| Neptune | 144 | 0.0 | 0 % | 0 % | 0.0 |
| The Moon | 141 | 3.7 | 67 % | 16 % | −9.7 |
| All | 1,127 | 1.0 | 22 % | 6 % | −9.7 |

The AI as it was taught in December 2026 made 28 % of these pictures worse. Look at the result, and press **Undo** when you
like the recipe better.

A planet whose radius is less than six times the width of its blur it leaves alone, and says so. That is nearly every Uranus
and Neptune, and every second planet in this table. Until January 2027 it won much there, up to 15 points on Neptune, but only
because the recipe's pictures of small planets were poor. Now the program reads their blur from the edge, and there is nothing
left to win: with its steps 14 % of all pictures got worse, without them 6 %.

It leaves **Sharpness** alone on Saturn and the Moon, and **Blur** on Mars, Uranus and Neptune. There it lost more than it won
with them. That was chosen on one half of the recordings and holds on the other. Uranus and Neptune did badly before because of a
mistake in their lessons: the truth that the AI learned from was sometimes too small, so it learned to make their sky, and with
it their edge, too dark.

A white point that the program has found itself goes up when a place that got sharper would burn out. On large planets and the
Moon that is 1 or 2 %, which nobody sees.

The Moon has networks of its own, those of December 2026. New ones, taught together with the planets, won as much on the maps,
but made a real photograph so dark that ground beside the terminator was lost.

The **Black point** never goes higher than half the brightness of the darkest place that belongs to the object: the lit edge of
a planet, or the darkest ground on a piece of the Moon. Higher up it takes away the object and not the haze. Without this limit
21 % of the pictures of the Moon got worse. Where a piece of the Moon has real black shadow, there is no haze left to take out,
and black stays.

What still goes wrong: on the Moon the black point is still often a little too high, as a plain in even light looks like haze in
the numbers that the AI gets. On Venus it now and then takes away too much sharpness.

On the bench's own richer ground, as in the lessons of December 2026, it now wins less: 1.8 points instead of 2.5 on 288 stacks
of 96 recordings, and 10 % get worse instead of 4 %. On 11 pictures of the test bench the average stays at 75.7 points; the AI of
December 2026 brought it to 76.2, mostly by one picture of Mars.

The maps: Jupiter, Saturn, Uranus and Neptune from Hubble's OPAL programme (A. Simon, doi 10.17909/T9G593, CC BY 4.0), Mars and
Mercury from NASA's Mars Global Surveyor and MESSENGER, the Moon from the wide angle camera of Lunar Reconnaissance Orbiter
(NASA/GSFC/Arizona State University), and the clouds of Venus from the ultraviolet camera of Akatsuki (JAXA/ISAS, doi
10.17597/isas.darts/vco-00016).

It holds back in two cases. Where it expects to win less than 0.3 points, the recipe's settings stay. And on a stack that is
very different from all it has learned from, it goes only a part of the way, or leaves the controls where they are, and says so.
That is always so for finished stacks of other programs: they have no halves, which tell it how much of the detail is real.

### The trained noise remover

It is off, and stays off until you tick it on the **Sharpen** tab. The picture is split into layers by the size of the detail,
as always. The usual remover works out from one formula how much of a layer is noise at each place. The trained one gets the
same measurements and some more: is there detail in the finer and the coarser layer too, does the pattern run in one direction
as an edge does, how large is it beside the blur? It answers with a number from 0 (take it away) to 1 (keep it all), and the
layer is multiplied by it. So it can only take away. A pattern that is not in the stack cannot appear.

On 200 simulated stacks that it had never seen, the finished picture won 0.3 points of 100 on average against the usual
remover: better on 108, worse on 36, by 1.7 points at most. Jupiter gains most (0.4), the Moon 0.3, Mars 0.2 and Saturn 0.1.
That is little, because a noise remover cannot bring more: one that knew the truth would win about 1 point on
average. In a noisy stack you see it most, as less grain between the belts. On the 11 recordings of the test bench it made no
difference (0.1 points less).

The network is small: 14 numbers in, two hidden layers of 12 and 6, one number out. One twice as large in each layer scored
the same on these stacks and takes three times as long to ask. It is asked for every px of the finest layer, for every second
px of the next two and for every fourth of the coarsest, and only where the answer is used: not in the emptied sky. Its answers
are kept, so moving **Denoise all** afterwards only multiplies. On the bench's stacks it adds less than 0.1 s to the first
picture and nothing you notice after that. A mosaic of 27 million px took 8.5 s with it against 6.0 s with the usual remover in
one colour, and 29 s against 16 s in three (a busy laptop, the fastest of several runs).

A picture made with it says so: in the file's description, and in its settings.

## 13. The numbers you see

| Number | What it is | How it is found |
|---|---|---|
| Detail, in ″ | The finest pattern that both halves show, from one bright stripe to the next | The two halves |
| Blur | How wide a star would look on the stack, at half its height | The planet's edge and its detail |
| Seeing | How wide the air smeared a star during the recording | Written down by Planetary Imager |
| Rotation limit | The time in which the middle of the disk moves by the finest detail of the telescope | Aperture, size of the planet and its rotation. The finest detail is 116″ divided by the aperture in mm (Dawes), or one pixel where that is more |
| Scale | Sky in one pixel | The files. Without them, or when the planet surely has another size than they say, the planet's size on the picture and in the sky |
| Noise, "times less" | The noise of the result against the best single stack | The difference between the halves |

Rest the pointer on a value on the **Quality** tab to read whether it was written by the imager, measured, or typed in by you.

## 14. Known limits

### What the program cannot do

* Detail that no frame shows cannot come back. Poor seeing stays poor.
* Dust shadows and stripes of the camera need a flat. The two halves can agree on them, because both have them.
* The colour smear inside each colour, low in the sky, is taken out in part only. An atmospheric dispersion corrector prevents
  it. With a mono camera nothing is taken out.
* Only Jupiter, Saturn, Mars, Uranus and Neptune can be turned. On Venus and Mercury ordinary light shows nothing that
  is known to move with them. The Moon needs no turning, and the Sun is held still in animations only.
* Satellites and birds that cross the picture are left out only when they are easy to see.
* Video in H.264 is not written, as its licence is not free. Some players will therefore not show the MP4.

### Where it is weaker

* Without an image scale in the file, the size of a small or blurred planet is not exact: typically 5 % off on Mars and Uranus
  and 9 % on Neptune, in simulated recordings. Where the blur is as wide as half the disk it can be a third and more. Type the
  scale in when you know it.
* Saturn's faint inner ring (the C ring) is often missing. Its light is hard to tell from the blur of the bright ring beside it.
  When it stands out in a good part of the gap between the globe and the bright rings, it stays. When only pieces of it do, the
  gap is emptied as the sky is, and only what is brighter than 15 % of the globe stays. Measured, simulated: the gap is then 2.5
  to 3.5 % of the globe's brightness from the truth.
* Saturn's rings have the largest errors of all: 4 to 6 % of the globe's brightness along their edges, against 2 to 3 % on the
  globe. With open rings there is no free piece of the globe's limb to fit a clean disk to, so the edges are only held back,
  not modelled as a planet's limb is. A model of the rings as circles in their known plane was tried and left out (see the
  design).
* In haze the blur is less sure than in a clear night. The glow around the planet is fitted beside the blur. With a third to a
  half of the light in the glow, the blur comes out within a quarter of the truth on most simulated stacks, and 40 % off on
  one in ten. No glow is looked for on a disk that is smaller than ten widths of its blur, on a planet lit from the side
  (Venus, Mars far from opposition), on Saturn when the glow is less than a fifth of the light, and in a picture without sky.
  There the glow can still pass for blur. If the picture is too sharp: move the slider to **Softer**, or type in the **Blur**
  of another recording of the same evening.
* A small Mars in haze has a soft edge of its own, and a part of that is taken for blur. The program makes up for it, but not in
  full: in one simulated recording it takes 6.9 pixels where the true blur is 4. The same help: **Softer**, or a **Blur** typed
  in. No real recording of a small Mars in haze has been tried yet.
* In poor seeing the bench says that the moons beside the planet are further from the truth: 21 to 25 % against 5 to 9 %. Nearly
  all of that is the way of measuring. A moon's light is right to 1 to 4 % and its place to 0.05 arc seconds in any seeing. Its
  edge is drawn as soft as the planet's limb, which in poor seeing is about as soft as the telescope's own limit. The bench then
  blurs the picture once more before it compares. Compared as it is, the moon is 10 to 15 % from the truth in good and in poor
  seeing alike. Stronger colours (at saturation 1.3) make the bench count up to 15 % more: that is taste, not error.
* A moon or its shadow that is just crossing the planet's edge is a little smeared in a derotated picture. A few minutes later
  it is right.
* One recording of many minutes: beside a strong spot close to the planet's edge, faint arcs can stay where the pieces were added
  up. The size of a piece was tried on Jupiter only, not on Saturn or Mars.
* Mars: its size is found less exactly, 0.4 to 1.2 % off, because its edge is bright and hazy. The same goes for very small
  disks.
* A larger picture (**1.5×** and more) is never chosen by itself. The **Stack** tab only tells when it is worth a try.
* Weak or wide Newton's rings stay.

### What has not been tested enough

* The search for impacts was tried on simulated flashes only. On real recordings it was tried for false alarms.
* Mono recordings through red, green and blue filters, and mosaics with the imager's list of tiles, were tried on simulated
  recordings only.
* The check of the collimation was tried on made-up stars, and on four real recordings of Jupiter with a moon. No real recording
  of a star was tried, and no telescope was collimated with it yet.
* The results have not been compared with those of WinJUPOS yet.
* Stacking on the graphics card was tried on one computer only, with an AMD Radeon 860M. Cards of NVIDIA and Intel, Linux and the
  Raspberry Pi are untested. It is off until you switch it on.

If you find a recording that goes wrong, press **Report a problem** at the bottom of the window.

## 15. Papers

The methods were written from these papers, not from other programs.

### Frames and stacks

* D. L. Fried 1966, "Optical resolution through a randomly inhomogeneous medium for very long and very short exposures", J. Opt.
  Soc. Am. 56, 1372
* J. P. Lewis 1995, "Fast normalized cross-correlation", Vision Interface
* A. S. Fruchter, R. N. Hook 2002, "Drizzle: a method for the linear reconstruction of undersampled images", PASP 114, 144

### Impacts

* R. Hueso and others 2010, "First Earth-based detection of a superbolide on Jupiter", Astrophysical Journal Letters 721, L129
* R. Hueso and others 2018, "Small impacts on the giant planet Jupiter", Astronomy & Astrophysics 617, A68
* K. Arimatsu and others 2022, "Detection of an extremely large impact flash on Jupiter by high-cadence multiwavelength
  observations", Astrophysical Journal Letters 933, L5

### What is real, and sharpening

* W. O. Saxton, W. Baumeister 1982, "The correlation averaging of a regularly arranged bacterial cell envelope protein", J.
  Microsc. 127, 127
* P. B. Rosenthal, R. Henderson 2003, "Optimal determination of particle orientation, absolute hand, and contrast loss in
  single-particle electron cryomicroscopy", J. Mol. Biol. 333, 721
* M. van Heel, M. Schatz 2005, "Fourier shell correlation threshold criteria", J. Struct. Biol. 151, 250
* S. H. W. Scheres, S. Chen 2012, "Prevention of overfitting in cryo-EM structure determination", Nat. Methods 9, 853
* N. Wiener 1949, "Extrapolation, Interpolation, and Smoothing of Stationary Time Series"
* W. H. Richardson 1972, J. Opt. Soc. Am. 62, 55, and L. B. Lucy 1974, Astron. J. 79, 745: deconvolution in steps
* J. W. Goodman, "Introduction to Fourier Optics": the blur of a telescope
* J.-L. Starck, F. Murtagh, "Astronomical Image and Data Analysis": the layers
* M. Minnaert 1941, "The reciprocity principle in lunar photometry", Astrophys. J. 93, 403: the darkening towards the edge
* F. Zernike 1934, Physica 1, 689: the smooth shapes on a disk
* W. James, C. Stein 1961, "Estimation with quadratic loss", Proc. Fourth Berkeley Symp. 1, 361: showing less of what is
  not sure

### The planets

* E. Karkoschka 1998, "Methane, ammonia, and temperature measurements of the Jovian planets and Titan from
  CCD-spectrophotometry", Icarus 133, 134: colours of Jupiter, Saturn, Uranus and Neptune
* A. Mallama, B. Krobusek, H. Pavlov 2017, "Comprehensive wide-band magnitudes and albedos for the planets", Icarus 282, 19:
  colours of Mercury, Venus and Mars
* H. H. Kieffer, T. C. Stone 2005, "The spectral irradiance of the Moon", Astron. J. 129, 2887
* S. W. Squyres, J. Veverka 1981, "Voyager photometry of surface features on Ganymede and Callisto", Icarus 46, 137;
  B. Buratti, J. Veverka 1983, "Voyager photometry of Europa", Icarus 55, 93; D. P. Simonelli, J. Veverka 1986, "Disk-resolved
  photometry of Io", Icarus 66, 403: how the moons of Jupiter get darker towards their edge
* E. García-Melendo, A. Sánchez-Lavega 2001, "A study of the stability of Jovian zonal winds from HST images: 1995-2000", Icarus
  152, 316
* A. Sánchez-Lavega, J. F. Rojas, P. V. Sada 2000, "Saturn's zonal winds at cloud level", Icarus 147, 405

### Mosaics and the Sun

* D. G. Lowe 2004, "Distinctive image features from scale-invariant keypoints", Int. J. Comput. Vis. 60, 91
* M. A. Fischler, R. C. Bolles 1981, "Random sample consensus", Commun. ACM 24, 381
* P. J. Burt, E. H. Adelson 1983, "A multiresolution spline with application to image mosaics", ACM Trans. Graphics 2, 217
* T. F. Chan, S. Esedoglu, M. Nikolova 2006, "Algorithms for finding global minimizers of image segmentation and denoising
  models", SIAM J. Appl. Math. 66, 1632
* E. H. Land, J. J. McCann 1971, "Lightness and retinex theory", J. Opt. Soc. Am. 61, 1
* H. B. Snodgrass 1983, "Magnetic rotation of the solar photosphere", Astrophys. J. 270, 288
* J. R. Kuhn, H. Lin, D. Loranz 1991, "Gain calibrating nonuniform image-array data using only the image data", PASP 103, 1097

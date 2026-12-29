# Review of the whole program

Made in the night of 28 to 29 December 2026. This page lists what was found, and what has been done about it.

**How it was done.** The program was used in a real window as a new user would, with recordings of Jupiter, Saturn and the Sun
from other programs, damaged files, an empty folder, four window sizes and night mode. A script looked at every tab for texts that
are cut off, controls without a tooltip and things that cover each other. Six reviewers (AI agents) read the code, each a part of
it, and proved what they could with small scripts. What they came across while they put things right was added to the lists and
put right too. The parts for tests on simulated planets (`bench/`) were not reviewed.

**How to read it.** *High*: a wrong picture, lost work or a crash in ordinary use. *Medium*: the same in unusual use, or clearly
misleading. *Low*: the rest. *Done*: put right in its own commit, which names it (`git log --grep "Review W1:"`), nearly always
with a test that fails without it. *Left*: it stays as it is, and the reason is given.

| Part | Findings | Done |
|---|---|---|
| W: using the window | 28 | 28 |
| B: batch, command line, release | 25 | 25 |
| C: measuring and stacking | 19 | 19 |
| F: sharpening, colour, the Sun | 24 | 24 |
| A: animations and mosaics | 23 | 23 |
| G: geometry, recordings and files | 16 | 15 (G9 was left) |
| V: the window's code | 24 | 24 |

## W: using the window

| | | What is wrong | State |
|---|---|---|---|
| W1 | High | After **Stack recording** on the Quality or Align tab the picture is still the blurry reference. "Done" is written below it, but the result is not to be seen until one finds the right tab | done |
| W2 | High | In a low window (1280 × 720) the slider through the frames lies over the texts of the Object view, and the Object view over the zoom | done |
| W3 | Medium | The Object view covers a part of the planet although there is room beside it | done |
| W4 | Medium | In a window 1024 px wide, **Run batch**, **Undo** and **Help** are outside the window | done |
| W5 | Medium | When the planet is not known, the folder's name is taken for it. Nothing says so, nor why there is no derotation and no Object view | done |
| W6 | Medium | On the Batch tab a small planet on a large picture is a dot in its tile | done |
| W7 | Medium | Opening the saved picture of the whole Sun (2100 × 2100 px) takes 14 seconds | done |
| W8 | Low | The same moment is 18:09 in the title and 18:10 in the Object view | done |
| W9 | Low | The Derotate tab draws N as if it were certain, while the Object view says that north is not known | done |
| W10 | Low | "An animation of 2 or more recordings": "it needs 10 or more recordings of one object that does not turn" | done |
| W11 | Low | "Finished in a minute" after 6 seconds of work, in the log and in the night report | done |
| W12 | Low | "Jupiter: finished so far" when everything is finished | done |
| W13 | Low | The recipe of a batch is called "The night's look", which says nothing | done |
| W14 | Low | The graph on the Quality tab explains "before Record" for recordings that have no such frames | done |
| W15 | Low | Damaged recordings are named on the Batch tab only, with their name twice ("a.ser: a.ser is not a SER file"). An empty file is "not a SER file" too | done |
| W16 | Low | The red line about a folder that could not be opened stays when the next folder is opened and holds only recordings that are still being made | done |
| W17 | Low | The timeline and the batch's table show the raw, bluish frame also when the picture is finished | done |
| W18 | Low | Texts that are cut off: "measured on the limb a…" on the Sharpen tab, "1 recordin" in the list of nights | done |
| W19 | Low | The Animate tab looks usable when nothing can be animated. The Mosaic tab turns grey in that case | done |
| W20 | Low | "The phase shows where the Sun is, so either north is as found and the picture is not mirrored, or …" is hard to understand | done |
| W21 | Low | **Change it …** in the viewer does not say what happens, and the timeline's row **Made of them** does not say what is in it | done |
| W22 | Low | The Stack tab says that flats and darks "are looked for when the recording is stacked" also after it has been stacked without one | done |
| W23 | Low | The picture changes its size between tabs with and without the slider below it, which makes comparing hard | done |
| W24 | Low | For recordings of other programs the recording's details are mostly a list of "not known" | done |
| W25 | Low | Two different switches have the same name, **Align red and blue to green**: one for the frames, one for the finished stack | done |
| W26 | Low | The button that shows what does not fit on the toolbar has no tooltip | done |
| W27 | Medium | On Windows a recipe or a finished picture sometimes cannot be saved or deleted, because the program itself is reading the file at that moment | done |
| W28 | Low | On the command line a setting can be turned on with "true" only, not with "on" or "yes" | done |

## B: batch, command line, release

| | | What is wrong | State |
|---|---|---|---|
| B1 | High | After a crash or Ctrl + C, the next batch deletes pictures that the user made in the meantime from the same recording | done |
| B2 | Medium | With "Finished pictures only", recordings are stacked twice when the batch watches the folder or gets one more recording, and every picture is there twice | done |
| B3 | Medium | `derotate stacked/` takes every stack twice, and the old derotated result as well | done |
| B4 | Medium | The command line never uses the user's own recipes | done |
| B5 | Medium | A finished picture that was deleted is never made again: "Everything is made already" | done |
| B6 | Medium | A damaged `.stacker` file or recipe ends the command line with a Python traceback | done |
| B7 | Medium | The guide's commands show nothing in the Windows download, where they are in `planetary-stacker-cli.exe` | done |
| B8 | Medium | With one folder for all results, the report of one night replaces that of another planet from the same date | done |
| B9 | Low | Changing what is kept stacks the whole night again, though the stacks are there | done |
| B10 | Low | The hidden folder `stacked/.work` can stay for good, with large files in it | done |
| B11 | Low | `night` says nothing when a folder holds no recordings | done |
| B12 | Low | One damaged file ends `info FOLDER` | done |
| B13 | Low | A mosaic of which only one tile was recorded gives no picture and no reason | done |
| B14 | Low | Two nights that began on the same UTC date share the settings that were found on the first | done |
| B15 | Low | `night -o FOLDER` does not look at what is in that folder already | done |
| B16 | Low | `mosaic FOLDER` takes flats and darks for tiles | done |
| B17 | Low | The release script cannot undo its changes when the commit fails, and the release guide leaves out a sentence of the README | done |
| B18 | Medium | When a picture was deleted and its `.stacker` file is damaged, the recording is stacked again, but the damaged file is kept as if it were right | done |
| B19 | Low | When the user has a picture `X.png` of their own in the results folder, the stack that is written later is called `X.stacker`, as if it belonged to that picture | done |
| B20 | Low | When the program is ended just before it notes what it has made, the next batch writes some of the files a second time under another name | done |
| B21 | Low | `stack stacked/` takes the finished pictures in a results folder for the frames of one recording | done |
| B22 | Low | When only the picture was missing, the time that the stacking took is replaced by the few seconds of writing it | done |
| B23 | Low | One test of the batch fails about one time in ten, depending on the clock | done |
| B24 | Low | A test allows 20 s for reading a long night, which a busy computer does not keep | done |
| B25 | Medium | Live takes a very small planet in a large frame for a surface (as C1) | done |

## F: sharpening, colour, the Sun

| | | What is wrong | State |
|---|---|---|---|
| F1 | High | Saving a recipe replaces another one without a word when their names differ only in a special character or in capital letters | done |
| F2 | High | On the Sun, "As it is" in **Choose by eye…**, **Contrast** makes the picture darker: it uses the planets' gamma | done |
| F3 | Medium | The automatic white balance has no limit. When a colour is almost missing, its noise is made a thousand times brighter | done |
| F4 | Medium | An animation of the Sun fails when the circle of its middle picture is measured wrong | done |
| F5 | Medium | The copied line "The same picture again" gives another picture for Venus, Uranus and Jupiter when a control stands where the program's default is | done |
| F6 | Medium | Copied settings leave out **Sharpness** and **Blur** under **By hand**, although the picture depends on them | done |
| F7 | Medium | One damaged recipe file can make all recipes unusable, and the window's list of recipes with them | done |
| F8 | Medium | On the Sun a typed **Blur** means something else than the one that is shown | done |
| F9 | Medium | The copied **White point** is wrong when **Black point** is automatic and **White point** was typed | done |
| F10 | Low | A saved file says that the trained network took noise out also when it did not | done |
| F11 | Low | **Choose by eye…** can go past the ends of the sliders | done |
| F12 | Low | `--recipe FILE` reads a recipe of an older version differently from the window | done |
| F13 | Low | `--set` takes values that make no sense, such as `gamma=-1` | done |
| F14 | Low | "The recipe is deleted" is written also when it could not be deleted | done |
| F15 | Low | For an object without a recipe of its own, one that was saved for another telescope and camera can be chosen | done |
| F16 | Low | Leftovers: a class that nothing uses, and a reference to a document that is gone | done |
| F17 | Low | With the method **Layers only**, Sharpness and Blur can be moved although they change nothing | done |
| F18 | Low | The trained noise remover does nothing on a very large mosaic, and nobody says so | done |
| F19 | Low | A stack from a newer version of the program with an unknown colour for the Sun cannot be finished | done |
| F20 | Low | A test points to a document that does not exist | done |
| F21 | Low | Functions for the Sun that only tests use | done |
| F22 | Medium | Newton's rings are "found" on simulated Suns that have none | done |
| F23 | Low | With Auto and the method **Layers only** nothing is sharpened, but the Sharpen tab says "As sharp as the frames allow", and the two switches for the limb and the moons can be ticked without any effect | done |
| F24 | Low | The simulated Sun: a filament that crosses the edge of the map is drawn as a straight line around the whole Sun | done |

## V: the window's code

| | | What is wrong | State |
|---|---|---|---|
| V1 | High | A control moved while a recording is being stacked is ignored: the picture and the file are made without it, and nothing says that they are not saved | done |
| V2 | High | **Apply to the whole night** is lost for every recording that is not open at that moment. So is a change made while a finished file is still being opened | done |
| V3 | High | The memory limit counts a fourteenth of what is held. On a long night the program can take 20 GB | done |
| V4 | High | **Undo** on another recording changes it without marking it as not saved | done |
| V5 | Medium | Opening the same file a second time throws the changes away and leaves an empty picture | done |
| V6 | Medium | When a recording is stacked again or another one is clicked at a bad moment, the picture shown can belong to older settings | done |
| V7 | Medium | **Choose by eye…** goes on when another recording is clicked, and gives that one the settings of the first | done |
| V8 | Medium | A derotation or mosaic that ends after another folder was opened lands in that folder's window | done |
| V9 | Medium | A time typed on the Derotate tab is kept for the next night, with the old date | done |
| V10 | Medium | A saved project can name stacking settings that its stack was not made with | done |
| V11 | Medium | After **Stop**, a recording can stay "Being worked on" | done |
| V12 | Medium | Saving automatically ignores the picture formats that are ticked | done |
| V13 | Low | **North** and **Mirrored** jump back after typing when a derotated picture is in view | done |
| V14 | Low | The Save tab says "Saved" after the picture has been changed, and two of its boxes can show an old state | done |
| V15 | Low | Recordings of different objects are all stacked before the animation is refused | done |
| V16 | Low | Names with a colon or a question mark give an unclear error, or an empty file | done |
| V17 | Low | Large pictures are worked on in the window's own thread: the window can stand still for seconds | done |
| V18 | Low | The Object view can report an error of the program when the time of a picture is not known | done |
| V19 | Low | A damaged settings file can keep the program from starting | done |
| V20 | Medium | The window about a possible impact can come up for a folder that was closed meanwhile, and "Show the frames" then shows another recording | done |
| V21 | Low | The popup for the finished pictures and the window about an impact can stop each other from opening | done |
| V22 | Low | Derotated pictures and mosaics made in the window stay in the memory until the program is closed | done |
| V23 | Low | After a time was typed in, the title of a single frame still shows the file's time | done |
| V24 | Medium | Recordings through red, green and blue filters that only the file names tell apart flash in an animation made in the window | done |

## A: animations and mosaics

| | | What is wrong | State |
|---|---|---|---|
| A1 | High | A mosaic whose tiles fall into two groups that do not touch (a missing row) gets one group nearly black | done |
| A2 | High | One recording whose north is not known turns the others upside down in an animation, also those whose north is known | done |
| A3 | Medium | Two recordings of a planet hours apart, or several with the same long gaps, are filled in with invented rotation, without a word | done |
| A4 | Medium | An animation of the Moon or the Sun fills the hours between two nights with thousands of pictures | done |
| A5 | Medium | Two mosaics chosen together lose tiles: the same number is taken for the same tile | done |
| A6 | Medium | After the Moon's maps have been fetched, the program says that they are missing until it is started again | done |
| A7 | Medium | For the Moon the Animate tab says 10 pictures, and 37 are made | done |
| A8 | Medium | An animation saved as APNG is shown as a still picture | done |
| A9 | Medium | A large mosaic does not look at how much memory is free | done |
| A10 | Low | With as many red as green and blue recordings, chance decides which filter is animated | done |
| A11 | Low | The steadying of an animation is wrong when its first recording has another image scale | done |
| A12 | Low | One empty stack ends the whole animation with an error message of a library | done |
| A13 | Low | Notes about tiles that are wrong: "missing" for tiles that were not chosen, and an exposure that no tile had | done |
| A14 | Low | Some saved videos play at a wrong speed when they are opened again | done |
| A15 | Low | On the command line a long recording is cut into four times as many pieces as the design says | done |
| A16 | Low | The file beside a saved animation can name an old length | done |
| A17 | Low | Tiles with square brackets in their name are stacked again every time | done |
| A18 | Low | Recordings in colour and in mono are all stacked before the animation of them is refused | done |
| A19 | Medium | North that was typed in counts as not known in animations, mosaics and on the Moon's map when the imager had only assumed one | done |
| A20 | Low | A recording at a much finer scale than the others is left out of an animation as "in very bad seeing" | done |
| A21 | Low | Two recordings with the same time are told to have no times | done |
| A22 | Low | "Does not fit to its neighbours" is said also of pictures beyond a jump | done |
| A23 | Low | A test that cannot fail, and a function that only a test uses | done |

## C: measuring and stacking

| | | What is wrong | State |
|---|---|---|---|
| C1 | High | A very small planet in a large frame (less than about 0.5 % of it) is taken for a surface, or is placed wrong and gets blurred | done |
| C2 | Medium | The time of a possible impact does not follow when the time of the recording is corrected | done |
| C3 | Medium | In a long recording, a possible impact can get a wrong place on the planet, or none | done |
| C4 | Medium | A small share of the frames can be refused with "not enough usable frames", which is not true | done |
| C5 | Medium | Work that is too large for the memory is refused only after all frames were measured | done |
| C6 | Medium | A results folder that cannot be written is noticed only when all the work is done | done |
| C7 | Medium | Notes about the stacking (graphics card not used, two objects) are not told for long recordings | done |
| C8 | Medium | A `.stacker` file of a newer version cannot be opened when it has one more field | done |
| C9 | Low | A failed write (full disk) leaves its half file, as large as the stack | done |
| C10 | Low | Two works beside each other can leave the program on one processor thread until it is closed | done |
| C11 | Low | Long recordings measure 18 seconds of frames at every cut again, only to look for impacts, and cannot be stopped there | done |
| C12 | Low | With **Look for impacts on planets** off, a long recording says "looked, none found" | done |
| C13 | Low | The noise of a very small disk is not a number | done |
| C14 | Low | An empty `.stacker` file raises an error that is not caught | done |
| C15 | Low | A function that only a test uses | done |
| C16 | Low | For a long recording nobody says that the planet's size does not fit the image scale | done |
| C17 | Low | A gap in the times of the frames right after a flash is counted as a part of the flash | done |
| C18 | Medium | A light that crosses the planet slowly (a high satellite) is told as several possible impacts in a row | done |
| C19 | Low | A note says that the measured scale is used, but only a part of the program uses it | done |

## G: geometry, recordings and files

| | | What is wrong | State |
|---|---|---|---|
| G1 | High | When the picture does not show which end is north, the stacks of one night can get opposite ends, and then they are said to disagree: no derotation although it would help | done |
| G2 | High | Saturn's place and size are up to 1 px wrong when the picture's size does not divide evenly, and derotating pictures of different sizes blurs the rings | done |
| G3 | Medium | Derotating Saturn leaves rows of light and dark dots along the edges of the rings and of the shadow on the globe, up to 9 % of the brightness | done |
| G4 | Medium | "Mirrored" and north that the user typed can be overruled when several stacks are derotated | done |
| G5 | Medium | A wrong time on the first or the last frame is not noticed. The planet is then derotated for the wrong moment | done |
| G6 | Medium | A recording with "dark" anywhere in its name is used as a dark frame: "Moon-dark-side.ser" spoils "Moon-limb.ser" | done |
| G7 | Low | When an equatorial mount flips during a recording, the jump of north by 180° is read as an even turn | done |
| G8 | Low | Some forms of date and time in FireCapture's settings files are not understood, and nothing says so | done |
| G9 | Low | A SER file whose header names half as many frames as it holds is read as another type of pixels | left: it looks exactly like a header with a wrong type of pixels, which is more common and is put right; a note says that something is odd |
| G10 | Low | "Sat 26 Dec" in a name is taken for Saturn and "Sun 27 Dec" for the Sun | done |
| G11 | Low | When the folder for the results cannot be made, the message is the bare one of the system | done |
| G12 | Low | Unused code (`geometry/maps.py` and parts of others), a comment about winds that is no longer true, and pictures for WinJUPOS that are listed as written without looking | done |
| G13 | Low | The pixel size of five cameras is not known (ZWO ASI220MM, QHY5III200M, Player One Neptune 664C, Mars 662M and Apollo-M MAX), so the image scale cannot be worked out from the focal length | done |
| G14 | Low | A north that the imager had only assumed is told as "from the imager" | done |
| G15 | Low | Saturn's size is found up to 1 % too small when the rings are nearly closed, and differs from stack to stack | done |
| G16 | Medium | Which way the planet turns is not found on a much enlarged picture | done |

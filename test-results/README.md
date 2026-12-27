# How good is it? Measured, not claimed

Nobody knows how Jupiter really looked in a recording, so a sharper picture can also be a wrong one. Planetary Stacker is therefore
tested with **simulated recordings, whose truth is known**: an invented planet with fine detail, seen through moving layers of
turbulent air, a telescope with small faults and a camera with noise, hot pixels and dust. The program gets the recording. Its
result is laid on the truth and the difference is measured.

![Four simulated recordings: the sharpest frame, the stack, the finished picture, the truth through a perfect telescope, and the truth](simulated.webp)

From left to right: the sharpest single frame, the stack, the finished picture, the truth as a perfect telescope of this size would
show it in still air, and the truth itself. Everything was made with the automatic settings: no slider was touched.

## Results

Version 0.1.0, 27 December 2026.

| Recording | Stack | Perfect alignment | Finished | Finest detail | Telescope's limit | Invented |
|---|--:|--:|--:|--:|--:|--:|
| Jupiter, good air (1.0″) | 78 | 81 | 73 | 0.55″ | 0.40″ | 2.4 % |
| Jupiter low in the sky, bad air (2.2″), hot pixels | 22 | 27 | 41 | 1.11″ | 0.40″ | 1.8 % |
| Jupiter, one of ten recordings in 20 minutes | 71 | 75 | 71 | 0.60″ | 0.40″ | 2.2 % |
| – all ten turned to one moment and added up | 76 | – | 73 | 0.56″ | 0.40″ | 2.3 % |
| Jupiter on an alt-az mount: the picture turns | 69 | 70 | 69 | 0.60″ | 0.40″ | 2.1 % |
| Io, Europa and their shadows on Jupiter | 76 | 80 | 72 | 0.57″ | 0.40″ | 2.5 % |
| Jupiter with clouds, torn and doubled frames, jumps | 63 | 71 | 65 | 0.66″ | 0.40″ | 2.2 % |
| Saturn, dim, long exposures | 81 | 80 | 83 | 0.47″ | 0.40″ | 4.1 % |
| Mars through a red filter | 70 | 70 | 84 | 0.56″ | 0.47″ | 1.8 % |
| Mars through a green filter | 72 | 72 | 80 | 0.46″ | 0.39″ | 1.9 % |
| Mars through a blue filter | 69 | 72 | 80 | 0.40″ | 0.34″ | 2.6 % |
| The Moon, one tile | 82 | 87 | 81 | 0.56″ | 0.47″ | 7.5 % |
| – the next tile | 82 | 86 | 81 | 0.56″ | 0.47″ | 4.8 % |
| – both joined | 82 | – | 82 | 0.56″ | 0.47″ | 4.8 % |
| Sunspots and granules, 15 cm telescope | 88 | 95 | 78 | 0.88″ | 0.74″ | 1.4 % |
| A Jupiter without any markings | – | – | – | – | 0.40″ | 0.1 % |

* **Stack**, 0 to 100: how much of the detail a perfect sharpening could still get out of it. **Perfect alignment** is the same for
  a stack of the same frames that was put together with the true shifts, which only a simulation knows: more can hardly be had from
  the recording.
* **Finished**, 0 to 100: how much of the detail is there, at the right strength. It is another question than the one asked of the
  stack, so the two columns cannot be compared with each other, and neither can two different recordings.
* **Finest detail**: the smallest size where picture and truth still agree. The telescope's limit is wavelength divided by aperture.
* **Invented**: structure that is not in the truth, in per cent of the disk's brightness, noise included. On the Moon most of it is at
  the hard edges of crater shadows.

What the table does not show:

* **No ring at the edge** of Jupiter and Mars: outside of it no light rises again in any of the pictures. Just inside they are up to
  3 % brighter than the truth when both are matched at the belts. That is a wide, smooth difference in tone: the brightness falls all
  the way to the edge.
* **A Jupiter without markings stays without markings**: 0.1 % of invented structure.
* **Saturn's rings** have the largest errors, along the sharp edges between ring, gap and globe.

## What these numbers cannot tell

* A simulation is not the sky. The detail is invented, the air is simpler than real air, and the program was improved with these very
  recordings. Real recordings are used too, but their truth is not known and they belong to other people.
* **There is no comparison with other programs yet.** They have to be run by hand, by someone who knows them well. The test bench can
  score their results: see the last command below.

## Do it yourself

The recordings are made by the program, always the same ones. From the source ([installation](../README.md#from-source)):

    python -m planetary_stacker.bench list                      # the recordings, and how long each takes to make
    python -m planetary_stacker.bench run jupiter-good          # make it (500 MB, about 5 minutes), stack, finish, score
    python -m planetary_stacker.bench run                       # all of them: 6 GB, and more than an hour the first time
    python -m planetary_stacker.bench others                    # how to score what another program made of them

The report is written to `out/bench/report.md`, with a strip of pictures like the ones above beside each result. How the score is
worked out is explained at the top of [score.py](../src/planetary_stacker/bench/score.py), the air in
[seeing.py](../src/planetary_stacker/bench/seeing.py).

# Install from the source code

**This page is for developers, and others who want to do more than just use the program**, such as changing it or trying the
newest code.

## Install

You need Python 3.11 or newer and Git. [Planetary Imager](https://github.com/sorenmik/planetary_imager), which this program uses as a
library, is fetched from its repository at the commit that [pyproject.toml](../pyproject.toml) names.

```bash
git clone https://github.com/sorenmik/planetary_stacker
cd planetary_stacker
python -m venv .venv
.venv/Scripts/activate                  # Linux: source .venv/bin/activate
pip install -e ".[gui,dev]"             # add gpu for stacking on the graphics card: ".[gui,dev,gpu]"
```

| Extra | Brings |
|---|---|
| `gui` | PySide6 and pyqtgraph: the window. The commands work without it |
| `gpu` | wgpu: stacking on the graphics card, when it is switched on in the settings |
| `dev` | pytest |
| `build` | PyInstaller ([releasing.md](releasing.md)) |

## Run

```bash
planetary-stacker                       # the window
planetary-stacker FOLDER                # the window with this night
planetary-stacker try FOLDER            # make a simulated night to work with (about 280 MB)
planetary-stacker --help                # the commands that work without a window
```

**Without installing**, with a `planetary_imager` folder beside this one:

```bash
scripts/run.sh                          # the window
scripts/py.sh -m planetary_stacker --help
```

`scripts/py.sh` runs Python with this folder's code. It takes the first environment it finds: `$PLANETARY_PYTHON`, `.venv` here, `.venv` of the
imager beside this folder. A `planetary_imager` folder beside this one goes before the installed imager, so that both can be changed together.
Packages that the environment lacks can lie in `.packages`: `pip install --target .packages wgpu`, with the same version of Python.

## Test

```bash
python -m pytest                        # everything
python -m pytest tests/test_core.py     # one part
python -m pytest -m "not slow"          # without the tests that take more than about 10 seconds
```

After a change of the commit of Planetary Imager in `pyproject.toml`, or of the files it writes, run `tests/test_from_the_imager.py`. It
records with the imager's real window.

The tests need no screen, no recordings and no internet. Those marked `real` use recordings in `training_data/`, which is not in the repository,
and skip themselves without it. [What each file covers](design.md#16-tests).

## The test bench

It makes recordings whose truth is known, and scores what the program makes of them ([how](design.md#14-the-test-bench)). Everything goes to `out/`,
which is not in Git.

```bash
python -m planetary_stacker.bench list                      # the recordings
python -m planetary_stacker.bench run jupiter-good          # make it, stack, finish, score
python -m planetary_stacker.bench run --as sharper --finish strength=0.3
python -m planetary_stacker.bench compare now sharper       # two results side by side
python -m planetary_stacker.bench check --baseline          # before a change: keep what it makes, and how fast
python -m planetary_stacker.bench check                     # after it: exit code 1 when something is worse
```

Three of the recordings have an impact, to try the alert with: `python -m planetary_stacker.bench make jupiter-impact` (or
`jupiter-impact-faint`, `saturn-impact`) writes one to `out/bench/`. Open it in the window like any other recording.

`python -m planetary_stacker.bench --quick run …` uses short recordings of 200 frames. All recordings in full length need 6 GB and more than an
hour the first time.

## Environment variables

| Name | What it does |
|---|---|
| `PLANETARY_STACKER_DIR` | Another folder for settings, log and data |
| `PLANETARY_STACKER_CACHE` | Another folder for the masters of flats and darks |
| `PLANETARY_STACKER_THREADS` | How many threads the stacking uses |
| `PLANETARY_STACKER_MEMORY_GB` | How much free memory it reckons with, in GB |
| `PLANETARY_STACKER_GPU` | `on`, `off`, or a way to the card: `vulkan`, `d3d12`, `metal`. It goes before the setting |
| `PLANETARY_PYTHON` | The Python that `scripts/py.sh` uses |

## Before you change something

* **The recordings are only read.** Nothing changes, moves or deletes a recording or the files beside it.
* **"Better" is measured.** A change to the processing needs numbers from the bench, the bad ones too, and a look at the pictures.
  "Faster" must not mean "different".
* **No Qt outside `gui/`.** Everything works without the window. Long functions take a `Job`, report their progress and can be stopped.
* **What the parts hand to each other** is agreed in [model.py](../src/planetary_stacker/model.py). A new field there needs a default.
* **MIT licence.** Several other stacking programs are GPL: read about how they work, never copy or translate their code. Methods from papers are fine:
  name the paper at the top of the module. Check the licence of a library or a data file at its source before you add it.
* **Words.** Plain English in everything the user sees. A tooltip on every control. A message says what happened and what to do.
* **Style.** Type hints, lines of up to 128 characters, comments only for what the code does not say.
* **Privacy.** No names of people, addresses, home folders or places in the code, the tests or the files the program writes. Recordings of other people
  stay out of the repository, and so do pictures made from them.

## The documents

| File | For | Checked by a test |
|---|---|---|
| [user-guide.md](user-guide.md) | Users. The program shows it in its Help | Yes: every name in **bold** must be in the window, and every control in its tab's chapter |
| [how-it-works.md](how-it-works.md) | Users who want to know why. Also in the Help | Links and pictures |
| [design.md](design.md), this page, [releasing.md](releasing.md) | Developers | No |
| [test-results](../test-results/README.md) | Everyone | No: measure again when the processing changes |
| [CHANGELOG.md](../CHANGELOG.md) | Users. Its newest section becomes the text of the release | The release script wants it filled |

A new or renamed control means a change in the user guide too. `python -m pytest tests/test_help.py` says what is missing.

How the program works inside: [design.md](design.md). Building and releasing: [releasing.md](releasing.md).

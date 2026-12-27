# Planetary Stacker

Turns the recordings of [Planetary Imager](https://github.com/sorenmik/planetary_imager) into finished pictures and animations of the
planets, the Moon and the Sun: align, stack, derotate, sharpen, animate. For one recording or a whole night.

**In development. There is no release yet.**

## From source

Python 3.11 or newer:

    git clone https://github.com/sorenmik/planetary_stacker
    cd planetary_stacker
    python -m venv .venv
    .venv/Scripts/activate        # Linux: source .venv/bin/activate
    pip install -e ".[gui,dev]"
    planetary-stacker

`scripts/py.sh` runs Python for this project without installing it, with a `planetary_imager` folder beside this one.

## Licence

[MIT](LICENSE)

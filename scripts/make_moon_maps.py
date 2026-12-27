"""Make the Moon maps that go into the downloaded program: build/moon-maps/moon_near_side_v3.npz.

    bash scripts/py.sh scripts/make_moon_maps.py [FOLDER]       make the file, unless it is there and in order

The imager's code makes and reads it (planetary_imager/lunar/maps.py): two public-domain maps from NASA, about 115 MB to
download, or the maps the imager has already on this computer. The file is not in git; scripts/make_executable.sh runs this.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from planetary_imager.lunar import maps

FOLDER = Path(__file__).resolve().parents[1] / "build" / "moon-maps"


def main() -> int:
    out = (Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER) / maps.CACHE_NAME
    if out.exists():
        try:
            maps.read(out)
            print(f"Moon maps: {out.name} is there ({out.stat().st_size / 1e6:.0f} MB)")
            return 0
        except Exception as e:  # noqa: BLE001
            print(f"Moon maps: {out.name} is damaged ({e}): making it again")
    if maps.get() is not None:  # the imager has them
        maps.save(out, *maps.read(maps._files()[0]))
    else:
        with tempfile.TemporaryDirectory() as t:  # (the download is not needed afterwards)
            os.environ["PLANETARY_IMAGER_DIR"] = t
            if maps.ensure(print) is None:
                return 1
            maps.save(out, *maps.read(maps.cache_path()))
    maps.read(out)  # (it can be read back)
    print(f"Moon maps: made {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

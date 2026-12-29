"""What the window remembers from one start to the next: one JSON file in the user's own folder, never beside the program or the
recordings. No Qt here.

  Windows: %LOCALAPPDATA%\\Planetary Stacker\\config\\settings.json      Linux:
  ~/.local/share/planetary-stacker/config/settings.json

PLANETARY_STACKER_DIR chooses another folder (a second set of settings, a USB stick, the tests)."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields

from ..files import put
from ..report import config_dir

log = logging.getLogger(__name__)

RECENT = 12  # folders kept in the Night list


@dataclass
class Settings:
    # the window
    recent: list = field(default_factory=list)  # folders and files opened, the newest first
    open_last: bool = True  # open the last night again at the start
    tab: str = "Quality"
    side_width: int = 0  # 0: as wide as the tabs need
    view_zoom: object = "fit"  # "fit" or percent
    split_at: float = 0.5  # where the line between before and after is, 0..1 of the view
    night_mode: bool = False
    night_preview: int = 60  # percent: how bright the picture is in night mode
    night_red: bool = False
    # over a picture of the Moon
    moon_names: bool = False
    moon_grid: bool = False
    moon_km: bool = False
    save_at_once: bool = True  # write the files as soon as a recording is stacked
    measure_at_once: bool = True  # measure a recording's frames as soon as it is chosen
    end_sound: bool = True
    look_for_impacts: bool = True  # a flash on a planet (core/impact.py)
    # a newer version (update.py)
    check_updates: bool = True
    update_checked_at: float = 0.0
    update_latest: str = ""
    update_latest_url: str = ""
    update_skip: str = ""
    # the work
    graphics_card: bool = False  # stack on it (core/gpu.py)
    recipe: str = ""  # the last one used
    # where the telescope stood, for the planet's height (only kept on this computer)
    site_known: bool = False
    latitude: float = 50.0
    longitude: float = 10.0  # east positive
    # where the results go
    results: str = "beside"  # "beside" (a folder "stacked" beside the recordings) | "folder"
    results_folder: str = ""
    keep: str = "stacks"  # "stacks" (stacks and finished pictures) | "pictures"
    formats: list = field(default_factory=lambda: ["png16"])  # of the finished picture
    save_named: bool = False  # a second picture of the Moon, with its names, grid and scale
    object_view: bool = True  # the drawing of the planet at the top right of the picture
    object_view_open: bool = True  # not folded up
    object_view_details: bool = False  # all the facts, not only the main ones
    planet_lines: bool = True  # latitude, longitude and the axis over the planet, on the Derotate tab
    # the whole night: what to make
    make_pictures: bool = True
    make_pieces: bool = False  # of a long recording that is stacked in pieces: a picture of each
    make_derotated: bool = True
    make_animation: bool = True
    make_long_animation: bool = True
    make_colour: bool = True
    make_mosaic: bool = True
    same_look: str = "object"  # "object" (found once for each object) | "each" (for every recording)
    ai: bool = False  # the AI sets the controls for the whole night
    watch: bool = False
    slow_down: bool = True
    shut_down: bool = False
    # animations
    anim_between: int = 3
    anim_each: int = 3
    anim_fps: int = 24
    anim_end: str = "back"  # "back" (there and back) | "again" | "pause"
    anim_format: str = "webp"
    anim_size: int = 0  # 0: as large as the picture
    anim_text: list = field(default_factory=lambda: ["time"])
    anim_same: bool = True  # one sharpening for all pictures
    anim_even: bool = True  # brightness and colour the same in every picture
    anim_fill: bool = True  # recordings lost to clouds are filled in
    anim_hold: bool = True  # the planet held still
    anim_north: bool = False  # turned north up; off: the same way up as the finished pictures
    anim_piece: int = 60  # one long recording: seconds of each piece it is cut into ...
    anim_every: int = 60  # ... and from the start of one to the start of the next

    @classmethod
    def load(cls) -> Settings:
        s = cls()
        try:
            data = json.loads((config_dir() / "settings.json").read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"there is a {type(data).__name__} in the file")
        except FileNotFoundError:
            return s
        except (OSError, ValueError) as e:
            log.warning("the settings could not be read, so the standard ones are used: %s", e)
            return s
        for f in fields(cls):
            v = data.get(f.name)
            if v is not None and (f.name == "view_zoom" or isinstance(v, type(getattr(s, f.name)))
                                  or (isinstance(v, int) and isinstance(getattr(s, f.name), float))):
                setattr(s, f.name, v)
        s.shut_down = False  # meant for the one night it was ticked for: never a computer that goes off by surprise
        return s

    def save(self) -> str:
        """Returns why it could not be saved, "" when it was."""
        path = config_dir() / "settings.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
            put(part, path)
        except OSError as e:
            log.warning("could not save the settings: %s", e)
            return str(e)
        return ""

    def opened(self, path: str) -> None:
        """Put a folder or file at the top of the list of recent ones."""
        self.recent = ([path] + [p for p in self.recent if p != path])[:RECENT]

"""Recipes: the settings that suit an object, kept with the telescope and camera they were made for. And undo without limit.

A recipe is a small JSON file. The program brings one for each kind of object; the user's own are kept in a folder that the
caller names. `Store.best` gives the one that fits a recording best.
"""
from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np

from ..model import FinishSettings, StackSettings

log = logging.getLogger(__name__)

VERSION = 2  # of the user's recipe files. 2: long recordings are stacked in pieces ("auto")
# what a setting in a file can be, where its kind alone does not say it (model.py). A newer version may know more words
WORDS = {"colour": ("auto", "debayer", "raw"), "derotate": ("auto", "off", "frames"),
         "method": ("wiener", "richardson-lucy", "none"), "sun_light": (None, "halpha", "white"),
         "sun_colour": ("auto", "none", "gold", "red", "yellow")}
SHAPES = {"layers": (6, 2), "balance": (3,)}


@dataclass
class Recipe:
    name: str
    object: str | None = None  # the imager's key: "jupiter", "moon", ...; None: for anything
    telescope: str | None = None
    camera: str | None = None
    stack: StackSettings = field(default_factory=StackSettings)
    finish: FinishSettings = field(default_factory=FinishSettings)
    note: str = ""  # one line for the user: what it is for
    built_in: bool = field(default=False, compare=False)

    def to_json(self) -> dict:
        return {"name": self.name, "object": self.object, "telescope": self.telescope, "camera": self.camera,
                "stack": self.stack.to_json(), "finish": self.finish.to_json(), "note": self.note}

    @classmethod
    def from_json(cls, d: dict) -> Recipe:
        return cls(name=str(d.get("name", "")), object=d.get("object"), telescope=d.get("telescope"), camera=d.get("camera"),
                   stack=StackSettings.from_json(d.get("stack", {})), finish=FinishSettings.from_json(d.get("finish", {})),
                   note=str(d.get("note", "")))


def _recipe(name: str, obj: str | None, note: str, stack: dict | None = None, finish: dict | None = None) -> Recipe:
    return Recipe(name, obj, None, None, StackSettings(**(stack or {})), FinishSettings(**(finish or {})), note, True)


# Everything not named here is found by itself (None) or is the usual value. Only what an object really needs differs.
_BUILT_IN: dict[str, Recipe] = {r.object or "": r for r in (
    _recipe("General", None, "For anything: sharpening as far as the two halves agree."),
    _recipe("Jupiter", "jupiter", "Belts and festoons; colour from Jupiter's known colour.",
            finish={"saturation": 1.3, "local_contrast": 0.3, "gamma": 1.35}),
    _recipe("Saturn", "saturn", "Globe and rings; a little more colour.",
            finish={"saturation": 1.25, "local_contrast": 0.2, "gamma": 1.35}),
    _recipe("Mars", "mars", "Small disk with a bright edge: the limb is kept clean.",
            finish={"saturation": 1.2, "local_contrast": 0.3, "gamma": 1.4}),
    _recipe("Venus", "venus", "A bright crescent without surface detail: gentle sharpening.",
            finish={"strength": -0.3, "saturation": 0.8}),
    _recipe("Mercury", "mercury", "Tiny and low in the sky: gentle sharpening.", finish={"strength": -0.3}),
    _recipe("Uranus", "uranus", "Tiny and faint: gentle sharpening, more noise taken out.",
            finish={"strength": -0.3, "denoise": 1.3}),
    _recipe("Neptune", "neptune", "Tiny and faint: gentle sharpening, more noise taken out.",
            finish={"strength": -0.3, "denoise": 1.3}),
    _recipe("Moon", "moon", "Surface: no disk to find, some local contrast, colour left nearly grey.",
            stack={"surface": True}, finish={"local_contrast": 0.25, "saturation": 1.0, "clean_limb": True}),
    _recipe("Sun, white light", "sun", "Surface with spots and granulation; the darker limb evened out a little.",
            stack={"surface": True}, finish={"local_contrast": 0.2, "even_limb": 0.35, "sun_light": "white"}),
    _recipe("Sun, H-alpha", "sun-halpha",
            "Whole disk or surface in H-alpha: one colour, strong local contrast, limb evened out.",
            stack={"surface": True}, finish={"local_contrast": 0.5, "even_limb": 0.8, "sun_light": "halpha"}),
)}
_SAME = {"sun_halpha": "sun-halpha", "sun h-alpha": "sun-halpha", "halpha": "sun-halpha", "sun-ha": "sun-halpha"}


def _key(obj: str | None) -> str:
    k = (obj or "").strip().lower()
    return _SAME.get(k, k)


def built_in(object: str | None = None) -> Recipe:
    """The program's own recipe for an object ("jupiter", "saturn", "mars", "venus", "mercury", "uranus", "neptune", "moon",
    "sun", "sun-halpha"). None or an unknown object: the general one. A copy: changing it changes nothing else."""
    return copy.deepcopy(_BUILT_IN.get(_key(object), _BUILT_IN[""]))


def built_ins() -> list[Recipe]:
    return [copy.deepcopy(r) for r in _BUILT_IN.values()]


def _check(d: Any, cls: type) -> None:
    """ValueError when a setting in `d` is something it cannot be. Names that are not known are fine: they are left out."""
    if not isinstance(d, dict):
        raise ValueError(f"{d!r} is not a set of settings")
    for name, kind in get_type_hints(cls).items():
        v = d.get(name, getattr(cls, name))
        if type(v) is int and isinstance(0.0, kind):
            v = float(v)  # (2 is written for 2.0 too)
        if (not isinstance(v, kind) or v not in WORDS.get(name, (v,))
                or v is not None and name in SHAPES and np.asarray(v, float).shape != SHAPES[name]):
            raise ValueError(f"{name} cannot be {v!r}")


def read(path: str | Path) -> Recipe:
    """The recipe in a file, of this version or an older one. ValueError or TypeError: the file is damaged, or it holds
    something that only a newer version knows."""
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))  # (some editors put a mark before the text)
    if not isinstance(d, dict) or not all(isinstance(d.get(k), str | None) for k in ("name", "object", "telescope", "camera")):
        raise ValueError("this is not a recipe")
    if d.get("version", 1) < VERSION and isinstance(d.get("stack"), dict) and d["stack"].get("derotate") == "off":
        d["stack"]["derotate"] = "auto"  # (there was no "auto" when it was saved, and "off" was the usual)
    _check(d.get("stack", {}), StackSettings)
    _check(d.get("finish", {}), FinishSettings)
    return Recipe.from_json(d)


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.strip().lower() == b.strip().lower()


class Store:
    """The user's recipes: one JSON file each, in `folder` (made when the first is saved)."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self._told: set[Path] = set()  # files that were left out, each said once

    def _files(self) -> list[tuple[Path, Recipe]]:
        """Every recipe with its file. Files that cannot be read are left out, and the log says so."""
        out = []
        for p in sorted(self.folder.glob("*.json")) if self.folder.is_dir() else ():
            try:
                out.append((p, read(p)))
            except (OSError, ValueError, TypeError) as e:
                if p not in self._told:
                    self._told.add(p)
                    log.warning("The recipe %s is left out: %s", p.name, e)
        return out

    def _path(self, name: str) -> Path:
        """The file that holds the recipe of this name, else a free one: "Jupiter 2x/3x" and "Jupiter 2x+3x" would get the
        same file, on Windows "Mars" and "mars" too."""
        for p, r in self._files():
            if r.name == name:
                return p
        safe = re.sub(r"[^\w\-. ]+", "_", name.strip()).strip(". ") or "recipe"
        path, n = self.folder / f"{safe}.json", 1
        while path.exists():
            n += 1
            path = self.folder / f"{safe} {n}.json"
        return path

    def all(self) -> list[Recipe]:
        """The saved recipes, by name. Files that cannot be read are left out."""
        return sorted((r for _, r in self._files()), key=lambda r: r.name.lower())

    def save(self, recipe: Recipe) -> Path:
        """Kept under its name; one of the same name is replaced."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(recipe.name)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps({"version": VERSION, **recipe.to_json()}, indent=1), encoding="utf-8")
        part.replace(path)
        return path

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if path.is_file():
            path.unlink()
            return True
        return False

    def get(self, name: str) -> Recipe | None:
        for r in self.all():
            if r.name == name:
                return r
        return None

    def best(self, object: str | None = None, telescope: str | None = None, camera: str | None = None) -> Recipe:
        """The saved recipe that fits best: the object must be the same (or the recipe is for anything), then the telescope
        counts more than the camera. Nothing saved for this object, or only for another telescope and camera: the built-in one."""
        want = _key(object)
        best, score = None, -1.0
        for r in self.all():
            have = _key(r.object)
            if have and have != want:
                continue
            base = 4.0 if have else 0.0
            s = base + 2.0 * _same(r.telescope, telescope) + 1.0 * _same(r.camera, camera)
            # a recipe made for another telescope or camera fits less well than one that names none
            s -= 0.5 * bool(r.telescope and telescope and not _same(r.telescope, telescope))
            s -= 0.25 * bool(r.camera and camera and not _same(r.camera, camera))
            if s > score and s >= base:
                best, score = r, s
        if best is None or (score < 4.0 and _key(object) in _BUILT_IN and want):
            return built_in(object)
        return best


class Undo:
    """Every state the settings went through, without limit. `push` after each change; `undo` and `redo` give the state to show.

    A state is anything that can be copied (FinishSettings, a dict, a tuple of both)."""

    def __init__(self, first: Any = None) -> None:
        self._states: list[Any] = []
        self._at = -1
        if first is not None:
            self.push(first)

    def push(self, state: Any) -> None:
        """A new state. What was undone before is dropped: there is one line of history. The same state twice counts once."""
        if self._at >= 0 and self._states[self._at] == state:
            return
        del self._states[self._at + 1:]
        self._states.append(copy.deepcopy(state))
        self._at = len(self._states) - 1

    @property
    def can_undo(self) -> bool:
        return self._at > 0

    @property
    def can_redo(self) -> bool:
        return self._at < len(self._states) - 1

    @property
    def current(self) -> Any:
        return copy.deepcopy(self._states[self._at]) if self._at >= 0 else None

    def undo(self) -> Any:
        """One step back; the state it is at now (the first one when there is nothing to undo)."""
        if self.can_undo:
            self._at -= 1
        return self.current

    def redo(self) -> Any:
        if self.can_redo:
            self._at += 1
        return self.current

    def __len__(self) -> int:
        return len(self._states)

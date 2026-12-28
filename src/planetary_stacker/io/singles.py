"""The single stacks that a picture was turned and added up from: the pieces of a long recording, or the recordings of a night.
They stay with the picture, in its `.stacker` file, so that they can be looked at one by one (the Derotate tab).

They need not be exact to the last bit, only far finer than their own noise. Each is kept as whole numbers whose step is a quarter
of the noise in the sky, packed as PNG without further loss: that takes about a tenth of the room of a stack in full. For each
there are the picture, half the difference of its two halves (the noise, from which the sharpening finds out what is real) and
its weight."""
from __future__ import annotations

import json
import logging
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..model import Stack

log = logging.getLogger(__name__)

HEAD, FOLDER = "singles.json", "singles"
FINE = 0.25  # the step of the numbers, as part of the noise
MIDDLE = 32768  # stands for 0 where numbers can be below it
PIECE, RECORDING = "piece", "recording"  # what they are, for the texts
WORKERS = 4


class Singles:
    """What is known about each of them, and their pictures: packed, or still in the file."""

    def __init__(self, what: str, heads: list[dict], packed: Callable[[str], bytes]) -> None:
        """packed: a name in the file -> its bytes."""
        self.what, self.heads, self._packed = what, heads, packed

    def __len__(self) -> int:
        return len(self.heads)

    @classmethod
    def of(cls, stacks: Sequence[Stack], what: str = PIECE, names: Sequence[str] = (),
           shares: Sequence[float] = ()) -> Singles:
        """names: what each is called. shares: how much of the picture each one is, 0..1."""
        with ThreadPoolExecutor(WORKERS) as pool:
            got = list(pool.map(_pack, stacks))
        heads, files = [], {}
        for k, (head, some) in enumerate(got):
            head["name"] = names[k] if k < len(names) else ""
            head["share"] = round(float(shares[k]), 4) if k < len(shares) else None
            heads.append(head)
            files |= {_name(k, part): data for part, data in some.items()}
        return cls(what, heads, files.__getitem__)

    @classmethod
    def in_file(cls, path: str | Path) -> Singles | None:
        """Those in a project file; None: it has none. Their pictures are read when they are asked for."""
        path = Path(path)

        def packed(name: str) -> bytes:
            with zipfile.ZipFile(path) as z:
                return z.read(name)

        try:
            with zipfile.ZipFile(path) as z:
                if HEAD not in z.namelist():
                    return None
                about = json.loads(z.read(HEAD).decode("utf-8"))
            return cls(about["what"], about["singles"], packed)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:  # (the picture itself is worth more than these)
            log.info("%s: its single stacks cannot be read: %s", path.name, e)
            return None

    def write(self, z: zipfile.ZipFile) -> None:
        """Into an open project file."""
        try:
            files = {_name(k, part): self._packed(_name(k, part)) for k, h in enumerate(self.heads) for part in h["parts"]}
        except (OSError, KeyError, zipfile.BadZipFile) as e:  # (the file they were in is not there any more)
            log.info("the single stacks are not saved again: %s", e)
            return
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr(HEAD, json.dumps({"what": self.what, "singles": self.heads}, default=str))

    def load(self, k: int) -> Stack:
        """One of them, to be finished like any stack."""
        head = self.heads[k]
        got = {part: _open(self._packed(_name(k, part))) for part in head["parts"]}
        step, low = head["step"], head["low"]
        image = got["image"].astype(np.float32) * step + low
        noise = (got["noise"].astype(np.float32) - MIDDLE) * step if "noise" in got else 0.0
        weight = got["weight"].astype(np.float32) * head["weight_step"]
        return Stack.from_head(head["stack"], image=image, half_a=image + noise, half_b=image - noise, weight=weight)

    def bytes(self) -> int:
        """In memory or in the file."""
        return sum(sum(h["parts"].values()) for h in self.heads)


def keep(result: Stack, stacks: Sequence[Stack], what: str = PIECE, names: Sequence[str] = ()) -> None:
    """The picture remembers what it was added up from."""
    used = (result.info.get("derotation") or {}).get("stacks") or []
    shares = [s.get("weight", 0.0) for s in used] if len(used) == len(stacks) else ()
    result.singles = Singles.of(stacks, what, names, shares)


def lost(path: str | Path) -> bool:
    """Whether a project file holds a recording that was stacked in pieces, but not the pieces: an older version made it."""
    if Singles.in_file(path) is not None:
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return bool(json.loads(str(z["head"]))["info"].get("pieces"))
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def _name(k: int, part: str) -> str:
    return f"{FOLDER}/{k:03d}-{part}.png"


def _pack(s: Stack) -> tuple[dict, dict[str, bytes]]:
    image = np.nan_to_num(np.asarray(s.image, np.float32))
    noise = 0.5 * np.nan_to_num(np.asarray(s.half_a, np.float32) - np.asarray(s.half_b, np.float32))
    low, high = float(image.min()), float(image.max())
    most = max(high - low, 2.05 * float(np.abs(noise).max()), 1e-9)
    step = max(FINE * 1.4826 * float(np.median(np.abs(noise))), most / 65000.0)
    weight = np.nan_to_num(np.asarray(s.weight, np.float32))
    weight_step = max(float(weight.max()), 1e-9) / 255.0
    parts = {"image": _png(np.rint((image - low) / step).astype(np.uint16)),
             "weight": _png(np.ceil(weight / weight_step - 1e-4).clip(0, 255).astype(np.uint8))}
    if s.has_halves:
        parts["noise"] = _png((np.rint(noise / step) + MIDDLE).astype(np.uint16))
    head = {"stack": json.loads(json.dumps(s.head(), default=str)), "step": step, "low": low, "weight_step": weight_step,
            "parts": {k: len(v) for k, v in parts.items()}}
    return head, parts


def _png(a: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise ValueError("A picture could not be packed")
    return data.tobytes()


def _open(data: bytes) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("A single stack in this file is damaged")
    return a

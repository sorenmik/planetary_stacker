"""A recording to read frames from, whatever file it is in. `open_recording(path)` chooses the reader."""
from __future__ import annotations

import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..model import Meta

SER_HEADER = 178
SER_COLOURS = {0: None, 8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR", 100: "RGB", 101: "BGR"}
TICKS_TO_UNIX = 62135596800.0  # seconds from the year 1 to 1970: SER counts 100 ns from the year 1


class RecordingError(Exception):
    """The file cannot be used; the text says why, for the user."""


class Recording:
    """Frames of one recording, read from the disk when asked for. Safe to read from several threads.

    path; n, width, height; bayer: "RGGB", "GRBG", "GBRG", "BGGR" or None; colour: the frames are red, green, blue already;
    full: the number that is 1.0 (the largest the data can have, by its real bit depth); times: UTC seconds of each frame
    or None; meta: what is known about it (model.Meta); log: the imager's frame log (.csv), name -> array of n, or {}."""

    path: Path
    n: int
    width: int
    height: int
    bayer: str | None = None
    colour: bool = False
    full: float = 255.0
    times: np.ndarray | None = None
    meta: Meta
    log: dict[str, np.ndarray]

    def raw(self, i: int) -> np.ndarray:
        """Frame i as it was recorded: uint8 or uint16, (h, w), or (h, w, 3) red, green, blue. Not to be written to."""
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __len__(self) -> int:
        return self.n

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class SerRecording(Recording):
    def __init__(self, path: str | Path) -> None:
        self.path, self.meta, self.log = Path(path), Meta(), {}
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            h = f.read(SER_HEADER)
        if len(h) < SER_HEADER or h[:14] != b"LUCAM-RECORDER":
            raise RecordingError(f"{self.path.name} is not a SER file")
        _, colour, _, self.width, self.height, depth, n = struct.unpack("<7i", h[14:42])
        kind = SER_COLOURS.get(colour)
        self.colour, self._bgr = colour in (100, 101), colour == 101
        self.bayer = None if self.colour else kind
        self._shape = (self.height, self.width, 3) if self.colour else (self.height, self.width)
        self._type = np.dtype("<u2") if depth > 8 else np.dtype("u1")
        self.full = 65535.0 if depth > 8 else 255.0
        frame = int(np.prod(self._shape)) * self._type.itemsize
        self.n = min(n, (size - SER_HEADER) // frame)
        self._map = np.memmap(self.path, self._type, "r", SER_HEADER, (self.n, *self._shape))
        after = SER_HEADER + n * frame
        if self.n == n and size >= after + 8 * n and n:
            t = np.fromfile(self.path, "<i8", n, offset=after)
            if t[0] > 0:
                self.times = t / 1e7 - TICKS_TO_UNIX

    def raw(self, i: int) -> np.ndarray:
        a = np.asarray(self._map[i])
        return a[..., ::-1] if self._bgr else a

    def close(self) -> None:
        self._map = None


def open_recording(path: str | Path) -> Recording:
    p = Path(path)
    if p.suffix.lower() == ".ser":
        return SerRecording(p)
    raise RecordingError(f"{p.name}: this kind of file cannot be read")


def utc_text(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

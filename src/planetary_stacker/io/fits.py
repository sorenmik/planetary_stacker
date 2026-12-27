"""FITS files, the format of astronomy: a small reader and writer (one picture or a cube of them, not compressed).

Our pictures have the first row on top, like the other programs for amateurs write them; ROWORDER says so. A colour picture is
three planes: red, green, blue.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np

BLOCK = 2880
MOST_BLOCKS = 2000  # of one header
TYPES = {8: "u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}


class FitsError(ValueError):
    """The file cannot be read; the text says why, for the user."""


@dataclass
class Fits:
    """Where the picture lies in the file, and the header's cards."""

    cards: dict = field(default_factory=dict)
    offset: int = 0
    shape: tuple[int, ...] = ()  # (rows, columns), (planes, rows, columns)
    type: str = "u1"

    @property
    def zero(self) -> float:
        return float(self.cards.get("BZERO", 0.0) or 0.0)

    @property
    def scale(self) -> float:
        return float(self.cards.get("BSCALE", 1.0) or 1.0)

    @property
    def upside_down(self) -> bool:
        return str(self.cards.get("ROWORDER", "")).upper() == "BOTTOM-UP"


def _value(text: str):
    text = text.strip()
    if text.startswith("'"):
        m = re.match(r"'((?:[^']|'')*)'", text)
        return m[1].replace("''", "'").rstrip() if m else text[1:].rstrip()
    text = text.split("/")[0].strip()
    if text in ("T", "F"):
        return text == "T"
    for kind in (int, float):
        try:
            return kind(text.replace("D", "E") if kind is float else text)
        except ValueError:
            pass
    return text or None


def _header(f: BinaryIO, name: str) -> dict:
    cards: dict = {}
    for _ in range(MOST_BLOCKS):
        block = f.read(BLOCK)
        if len(block) < BLOCK:
            raise FitsError(f"{name}: its FITS header is damaged or cut off")
        for i in range(0, BLOCK, 80):
            card = block[i:i + 80].decode("latin-1")
            key = card[:8].strip()
            if key == "END":
                return cards
            if card[8:10] == "= " and key not in cards:
                cards[key] = _value(card[10:])
    raise FitsError(f"{name}: its FITS header has no end")


def read_header(path: str | Path) -> Fits:
    """The first picture in the file: its header and where it lies. The sizes are checked against the file."""
    path = Path(path)
    size, name = path.stat().st_size, path.name
    with open(path, "rb") as f:
        if f.read(6) != b"SIMPLE":
            raise FitsError(f"{name} is not a FITS file")
        f.seek(0)
        for _ in range(100):  # (the first part of the file may be empty)
            cards = _header(f, name)
            at = f.tell()
            axes = _int(cards.get("NAXIS"))
            dims = [cards.get(f"NAXIS{i + 1}", 0) for i in range(axes)] if axes <= 8 else [-1]
            bits = cards.get("BITPIX")
            if any(not isinstance(d, int) or d < 0 for d in dims) or bits not in TYPES:
                raise FitsError(f"{name}: its FITS header is damaged")
            total = abs(bits) // 8 * int(np.prod(dims, dtype=object)) if dims else 0
            total = (total + _int(cards.get("PCOUNT")))
            if cards.get("ZIMAGE") is True:
                raise FitsError(f"{name} is a compressed FITS file. Save it without compression")
            if total and "BINTABLE" not in str(cards.get("XTENSION", "")) and "TABLE" not in str(cards.get("XTENSION", "")):
                shape = tuple(reversed(dims))
                while len(shape) > 2 and shape[0] == 1:
                    shape = shape[1:]
                if len(shape) not in (2, 3) or at + total > size:
                    raise FitsError(f"{name} is cut off, or holds no picture" if len(shape) in (2, 3)
                                    else f"{name} holds no picture")
                return Fits(cards, at, shape, TYPES[bits])
            f.seek(at + (total + BLOCK - 1) // BLOCK * BLOCK)
            if f.tell() >= size:
                break
    raise FitsError(f"{name} holds no picture")


def _int(v) -> int:
    return v if isinstance(v, int) and v >= 0 else 0


def true_values(a: np.ndarray, fits: Fits) -> np.ndarray:
    """What the stored numbers mean: uint8 or uint16 where that is exact, else float32."""
    kind = fits.type
    if kind == "u1" and (fits.zero, fits.scale) == (0.0, 1.0):
        return a.astype(np.uint8, copy=False)
    if kind == ">i2" and (fits.zero, fits.scale) == (32768.0, 1.0):
        return a.astype("=i2").view(np.uint16) ^ np.uint16(0x8000)
    if kind == ">i2" and (fits.zero, fits.scale) == (0.0, 1.0) and a.min(initial=0) >= 0:
        return a.astype(np.uint16)
    out = a.astype(np.float64 if kind in (">i4", ">f8") else np.float32)
    if fits.scale != 1.0 or fits.zero:
        out = out * fits.scale + fits.zero
    return out.astype(np.float32, copy=False)


def read_fits(path: str | Path) -> tuple[np.ndarray, Fits]:
    """The first picture of a FITS file, first row on top: (h, w), or (h, w, 3) when it has three planes or colours; more planes
    stay (planes, h, w). Values: see true_values."""
    fits = read_header(path)
    a = np.fromfile(path, fits.type, int(np.prod(fits.shape)), offset=fits.offset).reshape(fits.shape)
    a = true_values(a, fits)
    if a.ndim == 3 and a.shape[0] == 3:
        a = np.ascontiguousarray(a.transpose(1, 2, 0))
    elif not (a.ndim == 3 and a.shape[2] == 3):
        if fits.upside_down:
            a = np.ascontiguousarray(a[..., ::-1, :])
        return a, fits
    return (np.ascontiguousarray(a[::-1]) if fits.upside_down else a), fits


def _card(key: str, value, comment: str = "") -> bytes:
    if isinstance(value, bool):
        text = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, np.integer)):
        text = f"{int(value):>20}"
    elif isinstance(value, (float, np.floating)):
        text = repr(float(value)).upper()
        text = f"{text if '.' in text or 'E' in text else text + '.0':>20}"
    else:
        plain = "".join(c if 32 <= ord(c) < 127 else "?" for c in str(value)).replace("'", "''")[:66]
        if len(plain) - len(plain.rstrip("'")) & 1 and len(plain) == 66:  # (half of a doubled quote was cut off)
            plain = plain[:-1]
        text = f"'{plain:<8}'"
    card = f"{key:<8}= {text}"
    if comment and len(card) + 3 + len(comment) <= 80:
        card += f" / {comment}"
    return f"{card:<80}"[:80].encode("ascii")


def fits_bytes(image: np.ndarray, cards: Sequence[tuple] = ()) -> tuple[bytes, np.ndarray]:
    """(the header, the picture as it is stored) of a 32-bit file. image: (h, w) or (h, w, 3); cards: (key, value, comment)."""
    a = np.asarray(image, np.float32)
    if a.ndim == 3:
        a = a.transpose(2, 0, 1)
    head = [_card("SIMPLE", True, "FITS standard"), _card("BITPIX", -32, "32-bit numbers"), _card("NAXIS", a.ndim)]
    head += [_card(f"NAXIS{i + 1}", d) for i, d in enumerate(reversed(a.shape))]
    head += [_card("ROWORDER", "TOP-DOWN", "the first row is the top one")]
    head += [_card(*c) for c in cards if c[1] is not None]
    text = b"".join(head) + b"END".ljust(80)
    return text.ljust((len(text) + BLOCK - 1) // BLOCK * BLOCK), np.ascontiguousarray(a, ">f4")

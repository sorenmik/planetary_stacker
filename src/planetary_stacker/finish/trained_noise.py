"""A noise remover that has learned what is noise. An option that is off (FinishSettings.trained_noise).

It works where the usual one works (finish._denoised): the sharpened picture is split into layers by the size of the detail, and at
each place a layer is multiplied by a number from 0 (it is all noise) to 1 (keep it all). The usual remover takes this number
from one formula, the local strength against the noise measured between the two halves. Here a small network gives it. It is told
the same strengths and some more: those of the finer and the coarser layer at the place, in a narrower and a wider
neighbourhood, whether the pattern has a direction as an edge has, how large the detail is beside the blur and beside the finest
size on which the halves agree.

So it can only take away. It never sees the picture itself, only these numbers, and it has nothing to draw with: a pattern that
is not in the stack cannot appear. What it has learned comes from simulated planets (bench/teach_noise.py).

The work is in two steps. `measure` asks the network, which takes nearly all of the time; `taken` multiplies the layers. Who
keeps what `measure` gave can change the amount without asking again.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import wavelets
from .together import together

FILE = Path(__file__).with_name("trained_noise.npz")
LAYERS = 4  # the finest ones; coarser noise is taken out by the sharpening's filter already
FEATURES = 14
STEPS = (1, 1, 2, 4)  # see `step_of`
ROWS = 400_000  # so many places at a time (`Net.__call__`)
ROWS_AT_ONCE = 1 << 16  # so many px at a time in `_places`
# ... and so few where it has to be quick (`Net.keep`): what is worked out for them stays in the processor's own memory, and
# the library that multiplies does not start threads of its own for so little. That made it five times as much work for
# the processor, on 1.8 million places, as when our own threads each take some pieces.
PLACES = 2048
PIECES = 16  # so many of them for a thread at a time
# Of the numbers that the network is told, these differ from place to place. The others are one number for a whole layer.
VARY = (0, 1, 2, 3, 4, 5, 6, 11)
# (between which values each of them lies, in the order of VARY)
_RANGE = ((-3.0, 8.0), (-3.0, 8.0), (-3.0, 8.0), (-5.0, 8.0), (-3.0, 8.0), (0.0, 1.0), (0.0, 2.8), (-3.0, 8.0))


def _flat(a: np.ndarray) -> np.ndarray:
    """(OpenCV takes a plain number for the first colour only: three colours are handed to it as one wide picture.)"""
    return a.reshape(a.shape[0], -1)


def _ln(a: np.ndarray) -> np.ndarray:
    return cv2.log(cv2.max(_flat(a), 1e-30)).reshape(a.shape)


def _between(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return cv2.min(cv2.max(_flat(a), lo), hi).reshape(a.shape)


def _smaller(a: np.ndarray, step: int) -> np.ndarray:
    """The averages of squares of step x step px. The last ones are filled up with their own last row and column: so a place
    of the smaller grid is the same px whatever part of the picture is looked at, the whole or a block of it."""
    if step == 1:
        return a
    h, w = a.shape[:2]
    if h % step or w % step:
        a = cv2.copyMakeBorder(a, 0, -h % step, 0, -w % step, cv2.BORDER_REPLICATE)
    return cv2.resize(a, (-(-w // step), -(-h // step)), interpolation=cv2.INTER_AREA)


def step_of(level: int) -> int:
    """The number changes slowly in the coarser layers: there it is worked out on every second, or fourth, place."""
    return STEPS[level]


def powers(layers: list[np.ndarray]) -> list[np.ndarray]:
    return [wavelets.local_power(v, j) for j, v in enumerate(layers)]


def _places(layers: list[np.ndarray], power: list[np.ndarray], quiet: list[np.ndarray], level: int,
            bright: np.ndarray | None = None, part: tuple[slice, slice] | None = None, first: bool = False) -> np.ndarray:
    """What differs from place to place of what the network is told about one layer: (len(VARY), height, width) or, for the
    three colours at once, (len(VARY), height, width, 3), on the smaller grid of `step_of`. bright: the first of these numbers
    of the brightness, when these are the layers of the colours. part: of these rows and columns of the picture only
    (`_part`). first: the first of the numbers only.

    What is worked out px by px is done some rows at a time: a whole picture does not fit into the processor's own memory,
    and then each step waits for the picture to come by again. The numbers are the same."""
    step, size = step_of(level), 2.0 ** level
    part = (slice(None), slice(None)) if part is None else part
    lay = layers[level][part]
    h, w = lay.shape[:2]
    grid = (-(-h // step), -(-w // step), *lay.shape[2:])
    told = np.empty((1 if first else len(VARY), *grid), np.float32)
    rows = max(1, ROWS_AT_ONCE // max(1, lay[0].size) // step) * step
    # (on the smaller grid the strengths are averaged first and smoothed there: a wide smoothing needs no more)
    noise, less, xx, yy, xy = (np.empty(grid, np.float32) for _ in range(5))

    def beside(j: int, y: slice) -> np.ndarray:
        return _ln(_smaller(power[j][part][y], step)) - _ln(_smaller(quiet[j][part][y], step))

    for y0 in range(0, h, rows):
        y, g = slice(y0, min(h, y0 + rows)), slice(y0 // step, -(-min(h, y0 + rows) // step))
        noise[g] = _ln(_smaller(quiet[level][part][y], step))
        told[0, g] = _between(_ln(_smaller(power[level][part][y], step)) - noise[g], -3.0, 8.0)
        if first:
            continue
        told[1, g] = _between(beside(level + 1, y), -3.0, 8.0) if level + 1 < len(layers) else told[0, g]
        told[2, g] = _between(beside(level - 1, y), -3.0, 8.0) if level > 0 else told[0, g]
        square = cv2.multiply(lay[y], lay[y])
        less[g] = _smaller(square, step)
        alone = cv2.min(cv2.divide(_flat(square), cv2.max(_flat(quiet[level][part][y]), 1e-30)), 60.0)
        told[6, g] = _smaller(cv2.sqrt(cv2.sqrt(alone)).reshape(square.shape), step)
        # does it run in one direction (an edge, a belt, a ring), or in none? (With the row before and the row after)
        above = min(1, y0)
        near = lay[y0 - above:y.stop + 1]
        gx, gy = (cv2.Sobel(near, cv2.CV_32F, *d)[above:above + y.stop - y0] for d in ((1, 0), (0, 1)))
        xx[g], yy[g] = _smaller(cv2.multiply(gx, gx), step), _smaller(cv2.multiply(gy, gy), step)
        xy[g] = _smaller(cv2.multiply(gx, gy, scale=2.0), step)
    if first:
        return told
    narrow = cv2.GaussianBlur(less, (0, 0), (0.6 * size + 0.3) / step)
    wide = cv2.GaussianBlur(less, (0, 0), (4.0 * size + 2.0) / step)
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), (1.5 * size + 1.0) / step) for v in (xx, yy, xy))
    rows = max(1, ROWS_AT_ONCE // max(1, told[0, 0].size))
    for y0 in range(0, grid[0], rows):
        g = slice(y0, y0 + rows)
        told[3, g] = _between(_ln(narrow[g]) - noise[g], -5.0, 8.0)
        told[4, g] = _between(_ln(wide[g]) - noise[g], -3.0, 8.0)
        both = cv2.max(_flat(cv2.add(xx[g], yy[g])), 1e-30)
        told[5, g] = cv2.divide(cv2.magnitude(_flat(cv2.subtract(xx[g], yy[g])), _flat(xy[g])), both).reshape(xy[g].shape)
    told[7] = told[0] if bright is None else (bright if bright.ndim == told[0].ndim else bright[..., None])
    return told


def _part(needed: np.ndarray | None, level: int) -> tuple[slice, slice] | None:
    """The rows and columns of the picture that a layer is looked at in, when its answer is needed only at some places: these
    and as far around them as the widest smoothing reaches, so that the numbers there are the same as from the whole picture.
    It begins at a whole place of the smaller grid. None: all of the picture."""
    if needed is None:
        return None
    step = step_of(level)
    reach = math.ceil(4 * (4.0 * 2.0 ** level + 2.0)) + 2 * step + 2
    out = []
    for axis, n in ((1, needed.shape[0]), (0, needed.shape[1])):
        at = np.flatnonzero(needed.any(axis=axis))
        if not len(at):
            return None
        first, last = max(0, int(at[0]) - reach) // step * step, min(n, -(-(int(at[-1]) + 1 + reach) // step) * step)
        out.append(slice(first, last))
    return None if all(v.start == 0 and v.stop == n for v, n in zip(out, needed.shape)) else (out[0], out[1])


def _whole(told: np.ndarray) -> list[float]:
    """One number for a layer as a whole (for each colour of it): how strong it is beside the noise, where it is at all."""
    first = told[0] if told[0].ndim == 3 else told[0][..., None]
    out = []
    for c in range(first.shape[2]):
        v = np.ascontiguousarray(first[..., c])
        there = cv2.compare(v, 0.7, cv2.CMP_GT)
        out.append(float(cv2.mean(v, there)[0]) if cv2.countNonZero(there) else 0.7)
    return out


def _same(level: int, blur_px: float, detail_px: float, colours: bool, whole: float, surface: bool) -> dict[int, float]:
    """What the network is told that is the same at every place of a layer: {which number: its value}."""
    size = 2.0 ** level
    return {7: math.log(size / max(blur_px, 0.3)), 8: math.log(size / max(detail_px, 0.5)), 9: float(level), 10: float(colours),
            12: whole, 13: float(surface)}


def describe(layers: list[np.ndarray], power: list[np.ndarray], quiet: list[np.ndarray], level: int, blur_px: float,
             detail_px: float, bright: np.ndarray | None = None, surface: bool = False, whole: float | None = None) -> np.ndarray:
    """What the network is told about each place of one layer (one colour): (height, width, FEATURES), on the smaller grid of
    `step_of`. layers: those of the picture, finest first; power: their local strength (`powers`), quiet: that of the noise's
    layers. bright: the same number 0 of the brightness, when this is a layer of the colours. surface: a piece of the Moon.
    whole: the number before the last, when this is only a block of the picture."""
    told = _places(layers, power, quiet, level, bright)
    same = _same(level, blur_px, detail_px, bright is not None, _whole(told)[0] if whole is None else whole, surface)
    out = np.empty((*told.shape[1:], FEATURES), np.float32)
    for i in range(FEATURES):
        out[..., i] = told[VARY.index(i)] if i in VARY else same[i]
    return out


class Net:
    """Numbers in, two hidden layers, one number from 0 to 1 out. act: what a hidden layer does with its sums, "tanh" or
    "hard" (cut off at -1 and 1, which costs a tenth of the time)."""

    def __init__(self, middle: np.ndarray, spread: np.ndarray, weights: list[np.ndarray], about: str = "",
                 act: str = "tanh") -> None:
        self.middle, self.spread, self.weights, self.about, self.act = middle, spread, weights, about, act
        # for `keep`: the first layer takes the numbers as they are, and the others are turned for places that lie in columns
        vary = list(VARY)
        self._first = np.ascontiguousarray((weights[0][vary] / np.asarray(spread, np.float32)[vary, None]).T, np.float32)
        self._next = [np.ascontiguousarray(weights[i].T, np.float32) for i in (2, 4)]
        self._limits = [(float(middle[i] - 4 * spread[i]), float(middle[i] + 4 * spread[i])) for i in vary]

    def __call__(self, f: np.ndarray) -> np.ndarray:
        rows, out = f.reshape(-1, f.shape[-1]), np.empty(f.shape[0] * f.shape[1], np.float32)
        for i in range(0, len(rows), ROWS):
            x = np.clip((rows[i:i + ROWS] - self.middle) / self.spread, -4, 4).astype(np.float32)
            out[i:i + ROWS] = forward(self.weights, x, self.act)[-1][:, 0]
        return out.reshape(f.shape[:2])

    def keep(self, told: np.ndarray, same: dict[int, float], needed: np.ndarray | None = None) -> np.ndarray:
        """As `__call__`, of what `_places` and `_same` give for one colour: the same answers but for the last digits, several
        times sooner. The numbers that are the same everywhere are counted once, the others are not laid out anew, and several
        threads work. needed: only these places are asked for (the others get 1)."""
        shape = told.shape[1:]
        out = np.ones(shape, np.float32)
        told = told.reshape(len(VARY), -1)
        at = None
        if needed is not None:
            at = np.flatnonzero(needed)
            if len(at) < 0.85 * needed.size:
                told = told[:, at]
            else:
                at = None
        if at is None and not told.flags.c_contiguous:
            told = np.ascontiguousarray(told)
        if not told.shape[1]:
            return out
        for i, ((lo, hi), (least, most)) in enumerate(zip(self._limits, _RANGE)):
            if lo > least or hi < most:  # (as the network has learned: nothing further than four spreads from the middle)
                told[i] = np.clip(told[i], lo, hi)
        w = self.weights
        x = np.zeros(FEATURES, np.float32)
        for i, v in same.items():
            x[i] = min(4.0, max(-4.0, (v - float(self.middle[i])) / float(self.spread[i])))
        for i in VARY:
            x[i] = -float(self.middle[i]) / float(self.spread[i])
        first = (x @ w[0] + w[1]).astype(np.float32)[:, None]
        second, last = w[3][:, None], w[5][:, None]
        got = out.reshape(-1) if at is None else np.empty(len(at), np.float32)

        def some(start: int) -> None:
            for i in range(start, min(len(got), start + PIECES * PLACES), PLACES):
                one(i)

        def one(i: int) -> None:
            a = self._first @ told[:, i:i + PLACES]
            a += first
            _act(a, self.act)
            b = self._next[0] @ a
            b += second
            _act(b, self.act)
            c = self._next[1] @ b
            c += last
            np.clip(c, -30, 30, out=c)
            np.negative(c, out=c)
            np.exp(c, out=c)
            c += 1.0
            np.reciprocal(c, out=c)
            got[i:i + PLACES] = c[0]

        together([lambda i=i: some(i) for i in range(0, len(got), PIECES * PLACES)])
        if at is not None:
            out.reshape(-1)[at] = got
        return out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, middle=self.middle, spread=self.spread, about=self.about, act=self.act,
                            **{f"w{i}": v.astype(np.float16) for i, v in enumerate(self.weights)})

    @classmethod
    def load(cls, path: Path) -> Net:
        with np.load(path, allow_pickle=False) as d:
            return cls(d["middle"], d["spread"], [d[f"w{i}"].astype(np.float32) for i in range(6)], str(d["about"]),
                       str(d["act"]) if "act" in d else "tanh")  # (the first network's file does not say)


def _act(a: np.ndarray, act: str) -> np.ndarray:
    """What a hidden layer does with its sums, in their place."""
    return np.tanh(a, out=a) if act == "tanh" else np.clip(a, -1.0, 1.0, out=a)


def forward(w: list[np.ndarray], x: np.ndarray, act: str = "tanh") -> list[np.ndarray]:
    a = _act(x @ w[0] + w[1], act)
    b = _act(a @ w[2] + w[3], act)
    return [a, b, 1.0 / (1.0 + np.exp(-np.clip(b @ w[4] + w[5], -30, 30)))]


def slope(a: np.ndarray, act: str = "tanh") -> np.ndarray:
    """How fast a hidden layer's answer a changes with its sum (for teaching)."""
    return 1 - a * a if act == "tanh" else (np.abs(a) < 1).astype(np.float32)


@lru_cache(maxsize=1)
def net() -> Net | None:
    return Net.load(FILE) if FILE.exists() else None


def layers_of(v: np.ndarray, noise: np.ndarray) -> tuple:
    """(layers, the rest, their local strength, the rest of the noise, the local strength of its layers) of a picture and of
    its noise, (h, w) or (h, w, 3): what `measure` works with."""
    lay, rest = wavelets.split(np.ascontiguousarray(v), LAYERS)
    nlay, nrest = wavelets.split(np.ascontiguousarray(noise), LAYERS)
    return lay, rest, powers(lay), nrest, powers(nlay)


def _four(lay: list, rest: np.ndarray, power: list, nrest: np.ndarray, npower: list) -> tuple[list, list, list]:
    """The first LAYERS layers, their strength and the noise's, of what `layers_of` gives or of fewer layers made the same
    way: these are split further, which gives the very same numbers as splitting anew."""
    lay, power, npower = list(lay[:LAYERS]), list(power[:LAYERS]), list(npower[:LAYERS])
    for j in range(len(lay), LAYERS):
        nxt, nnxt = wavelets.smooth(rest, j), wavelets.smooth(nrest, j)
        lay.append(rest - nxt)
        power.append(wavelets.local_power(lay[j], j))
        npower.append(wavelets.local_power(nrest - nnxt, j))
        rest, nrest = nxt, nnxt
    return lay, power, npower


def _needed(needed: np.ndarray, step: int, grid: tuple[int, int]) -> np.ndarray:
    """Which places of a smaller grid are needed for these px: their own and those around, that the px between are made of."""
    if step > 1:
        needed = cv2.resize(needed.astype(np.float32), (grid[1], grid[0]), interpolation=cv2.INTER_AREA) > 0
        needed = cv2.dilate(needed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return needed


def measure(parts: list[tuple], blur_px: float, detail_px: float, surface: bool = False, use: Net | None = None,
            whole: dict | None = None, needed: np.ndarray | None = None) -> list[tuple[list, list, list]]:
    """How much of each layer stays at each place. parts: what `layers_of` gives for the brightness or the one colour (h, w)
    and, of a picture in colour, for what each colour has more than the brightness (h, w, 3). For each part (its layers, the
    kept part of each from 0 to 1 on the smaller grid of `step_of`, the rows and columns that this is of): what `taken` asks
    for. whole: what the network is told about each layer as a whole. An empty one is filled in; given for the blocks of a
    large picture, it makes them all alike. needed: (h, w), where the answer is used at all (not in the emptied sky, not in the
    margin of a block); elsewhere nothing is worked out, and nothing is taken out."""
    use = use or net()
    whole = {} if whole is None else whole
    out, bright = [], {}
    for k, given in enumerate(parts):
        lay, power, quiet = _four(*given)
        many = 1 if lay[0].ndim == 2 else lay[0].shape[2]
        kept, where = [], []
        for j in range(LAYERS):
            part = _part(needed, j)
            if any((k + c, j) not in whole for c in range(many)):  # (of the whole picture, wherever the answer is needed)
                for c, v in enumerate(_whole(_places(lay, power, quiet, j, first=True))):
                    whole.setdefault((k + c, j), v)
            told = _places(lay, power, quiet, j, bright[j] if k else None, part)
            if not k:
                bright[j] = told[0].copy()
            same = [_same(j, blur_px, detail_px, bool(k), whole[k + c, j], surface) for c in range(many)]
            if isinstance(use, Net):
                on = None if needed is None else _needed(needed if part is None else needed[part], step_of(j), told.shape[1:3])
                keep = use.keep(told, same[0], on) if many == 1 else \
                    np.dstack([use.keep(told[..., c], same[c], on) for c in range(many)])
            else:  # (whatever stands in for the network in a test: asked as the network was asked at first)
                full = np.empty((*told.shape[1:3], FEATURES), np.float32)
                keep = np.empty(told.shape[1:], np.float32).reshape(*told.shape[1:3], many)
                for c in range(many):
                    for i in range(FEATURES):
                        full[..., i] = told[VARY.index(i)].reshape(*full.shape[:2], many)[..., c] if i in VARY else same[c][i]
                    keep[..., c] = use(full)
                keep = keep.reshape(told.shape[1:])
            kept.append(keep)
            where.append((slice(None), slice(None)) if part is None else part)
        out.append((lay, kept, where))
    return out


def taken(x: np.ndarray, found: list[tuple[list, list, list]], amount: float) -> np.ndarray:
    """The picture x with the noise taken out, as `measure` found it. amount 1: as learned; 0: nothing is taken out; 2: twice
    (the kept part squared)."""
    if amount <= 0:
        return x
    out = np.array(x, np.float32)
    for lays, kept, where in found:
        gone = np.zeros(lays[0].shape, np.float32)
        for lay, keep, part in zip(lays, kept, where):
            lay = lay[part]
            if amount != 1:
                keep = cv2.pow(keep, amount)
            if keep.shape[:2] != lay.shape[:2]:
                step = -(-lay.shape[0] // keep.shape[0])
                keep = cv2.resize(keep, (keep.shape[1] * step, keep.shape[0] * step), interpolation=cv2.INTER_LINEAR)
                keep = keep[:lay.shape[0], :lay.shape[1]]
            # (whatever the network says: never more than the layer, and never the other way)
            lost = cv2.subtract(1.0, _between(keep, 0.0, 1.0).reshape(lay.shape[0], -1), dtype=cv2.CV_32F)
            gone[part] += cv2.multiply(_flat(lay), lost).reshape(lay.shape)
        out -= gone.reshape(out.shape) if gone.ndim == 3 or out.ndim == 2 or out.shape[2] == 1 else gone[..., None]
    return out


def clean(x: np.ndarray, noise: np.ndarray, amount: float, blur_px: float, detail_px: float, surface: bool = False,
          use: Net | None = None, whole: dict | None = None, needed: np.ndarray | None = None) -> np.ndarray:
    """x: the sharpened picture (h, w) or (h, w, 3), linear and balanced; noise: the noise alone, treated in the same way.
    amount: see `taken`; whole, needed: see `measure`."""
    use = use or net()
    if amount <= 0 or use is None:
        return x
    if x.ndim == 3 and x.shape[2] == 3:
        lum, nlum = x.mean(axis=2), noise.mean(axis=2)
        parts = [layers_of(lum, nlum), layers_of(x - lum[..., None], noise - nlum[..., None])]
    else:
        parts = [layers_of(x.reshape(x.shape[:2]), noise.reshape(x.shape[:2]))]
    return taken(x, measure(parts, blur_px, detail_px, surface, use, whole, needed), amount)

"""An AI that sets the controls. It never touches the picture.

A small neural network looks at what is known about a stack (how much detail its two halves agree on, the noise, the blur, how
bright and colourful the picture is) and says where four controls should stand: sharpness, blur, noise out, and how dark the sky
is (the black point, which takes haze away). On Saturn and the Moon it leaves the sharpness alone, on Mars, Uranus and Neptune the
blur (`STAYS`). The look is not its business: strength of the colours, middle tones, local contrast and white stay as the recipe
or the user has them. (A white that the program found goes up when a sharper place would burn out.) The picture is then made from
these numbers alone, by the same code as always. So whoever sets the controls to the same numbers by hand gets the same picture,
bit for bit, and every number can be changed afterwards. That is also why each number is one
that its control can show (`STEPS`).

**What it has learned.** `bench/teach.py` draws planets and pieces of the Moon whose true look is known, spoils them
as a telescope, the air, haze and a camera would, and finishes each with many settings. The network learns how much nearer to the
truth each setting brings such a picture (the truth finished with the look of the object's own recipe). Here it is asked about
many settings for the stack at hand, and the best answer counts. Several networks, taught apart from each other, have to agree:
where they do not, the settings stay near those of the recipe. The same when a stack is unlike all that it has learned from
(`Nets.strange`): then it goes only a part of the way, or stays, and says so. A planet that is small beside its blur
(`FEW_BLURS`) it leaves as the recipe has it.

No picture of anybody's went into it, and nothing is sent anywhere.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..model import FinishSettings, Picture, Stack
from . import light, numbers, recipe
from .colour import LUMA

FILE = Path(__file__).with_name("ai.npz")
MOON = Path(__file__).with_name("ai_moon.npz")  # (taught earlier: new ones made a real Moon too dark)
NAME = "Set by the AI"  # in place of the recipe's name, in the window and in the project file
# the steps in which the controls show their numbers
STEPS = {"strength": 0.02, "psf_fwhm": 0.02, "denoise": 0.05, "local_contrast": 0.01, "saturation": 0.01, "gamma": 0.05,
         "black": 0.0001, "white": 0.0001, "balance": 0.01}
KINDS = ("jupiter", "saturn", "mars", "venus", "uranus", "moon", "")
_KIND = {"mercury": "venus", "neptune": "uranus"}
FREQS = tuple(float(v) for v in np.geomspace(0.02, 0.5, 11))

# the settings as the network sees them: how far they are from those of the recipe's picture. (lowest, highest, step)
MOVES = {"strength": (-1.0, 1.0, 0.04), "blur": (-0.5, 0.4, 0.04), "denoise": (-1.0, 1.0, 0.1), "local": (-0.3, 0.5, 0.03),
         "saturation": (-0.4, 0.6, 0.04), "gamma": (-0.4, 0.6, 0.05), "black": (-0.03, 0.15, 0.005), "white": (-0.3, 0.3, 0.02)}
NAMES = tuple(MOVES)
# The networks have learned what all of these bring, but only these are moved: the others make the look, and that was chosen (on the
# pictures of a master, or by the user). The sky is only made darker: a lighter one shows grey.
FREE = {n: MOVES[n] for n in ("strength", "blur", "denoise")} | {"black": (0.0, *MOVES["black"][1:])}
# What it leaves alone on one kind of object, because it does not do it well enough there. Chosen on simulated recordings of the
# real surfaces (maps of spacecraft and of the Hubble telescope), with a loss counted twice, and checked on others: on Mars,
# Uranus and Neptune the blur that is read from the edge is better than what it tells from the detail
STAYS = {"saturn": ("strength",), "moon": ("strength",), "mars": ("blur",), "uranus": ("blur",)}


@dataclass
class Advice:
    settings: FinishSettings  # what it sets is typed in, as a number that the control can show
    start: FinishSettings  # those of the recipe's picture, with what was found on it
    gain: float  # by how many points of 100 the picture should come nearer to the truth than the recipe's
    moves: dict = field(default_factory=dict)
    changed: list = field(default_factory=list)  # (setting, what the recipe gave, what the AI chose), as the controls show it
    note: str = ""  # why it was careful, for the user
    white_asked: float | None = None  # the white that the user had typed, which stays; None: what was found on the picture


# --- what the network is told about a stack -----------------------------------------------------------------------------------


def _kind(stack: Stack) -> str:
    """Which of `KINDS` the object is."""
    obj = str(stack.meta.get_value("object") or "")
    kind = _KIND.get(obj, obj)
    return kind if kind in KINDS else ""


def features(stack: Stack, pic: Picture) -> np.ndarray:
    """pic: the stack finished with its recipe. Only numbers that do not depend on how large the frame around the object is."""
    info, curve, s = pic.info, pic.curve, pic.settings
    kind = _kind(stack)
    out = [1.0 if kind == k else 0.0 for k in KINDS]
    blur = float(info.get("blur_px") or 3.0)
    detail = float(info.get("detail_px") or 2.0)
    out += [math.log(max(blur, 0.3)), math.log(detail), math.log(float(info.get("detail_px_halves") or detail)),
            math.log(detail / max(blur, 0.3))]
    period = np.asarray(curve.get("period_px") or [2.0], np.float64)
    signal, noise = (np.asarray(curve.get(k) or [1.0] * len(period), np.float64) for k in ("signal", "noise"))
    agree = np.asarray(curve.get("agreement") or [0.0] * len(period), np.float64)
    freq = 1.0 / period
    order = np.argsort(freq)
    ratio = np.clip(np.log10(np.maximum(signal, 1e-30) / np.maximum(noise, 1e-30)), -2.0, 5.0)
    out += [float(v) for v in np.interp(FREQS, freq[order], ratio[order])]
    out += [float(v) for v in np.interp(FREQS[3:], freq[order], np.clip(agree, 0, 1)[order])]
    # the same as seen through the blur: sizes counted in widths of the blur, not in pixels
    out += [float(v) for v in np.interp(np.geomspace(0.15, 1.2, 7) / max(blur, 0.3), freq[order], ratio[order])]
    cv = info.get("cross_validation") or {}
    error = np.asarray(cv.get("error") or [1.0, 1.0, 1.0], np.float64)
    out += [float(cv.get("best") or 0.0), math.log(max(error[0], 1e-9) / max(error.min(), 1e-9)),
            math.log(max(error[-1], 1e-9) / max(error.min(), 1e-9))]
    image = pic.image if pic.image.ndim == 3 else np.repeat(pic.image[..., None], 3, axis=2)
    colour = pic.image.ndim == 3
    white = max(float(s.white or 1.0), 1e-9)
    black = float(s.black or 0.0)
    out += [float(np.clip(np.log10(max(float(info.get("noise") or 0.0), 1e-9) / white), -6, 0)),
            float(np.clip(black / (black + white), -0.2, 1.0)), 1.0 if colour else 0.0, 1.0 if stack.surface else 0.0,
            1.0 if info.get("halves", True) else 0.0, 1.0 if info.get("limb_model") else 0.0]
    lum = np.ascontiguousarray(image @ LUMA, np.float32)
    soft = cv2.GaussianBlur(lum, (0, 0), max(1.5, 0.7 * blur))
    lit = soft > 0.25 * float(np.percentile(soft, 99.5)) if not stack.surface else soft > 0.02
    if lit.sum() < 50:
        lit = np.ones_like(lit)
    size = math.sqrt(float(lit.sum()) / math.pi)
    out += [math.log(min(size, 400.0) / max(blur, 0.3)) if not stack.surface else 5.0]
    p = np.percentile(lum[lit], (2, 10, 25, 50, 75, 90, 98))
    out += [float(v) for v in p]
    # how strong light and dark differ at each size, against the brightness
    level = max(float(p[3]), 0.05)
    before = lum
    for k in range(5):
        after = cv2.GaussianBlur(lum, (0, 0), 0.5 * blur * 2.0 ** (0.8 * k))
        inner = cv2.erode(lit.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(np.clip(blur, 1, 12))) > 0
        inner = inner if inner.sum() > 50 else lit
        out.append(math.log10(max(float(np.std((before - after)[inner])) / level, 1e-5)))
        before = after
    rest = image - lum[..., None]
    out += [float(np.mean(np.abs(rest[lit])) / level), float(np.std(rest[..., 0][lit]) / level), float(np.std(rest[..., 2][lit])
                                                                                                    / level)]
    # light beside the object: haze, glow
    away = cv2.distanceTransform((~lit).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / max(blur, 0.5)
    for near, far in ((1.5, 3.0), (3.0, 6.0), (6.0, 12.0)):
        ring = (away > near) & (away <= far)
        out.append(float(np.mean(lum[ring])) if ring.sum() > 30 and not stack.surface else 0.0)
    smear = [math.hypot(*v) for v in info.get("smear_px") or ()] or [0.0]
    shift = [math.hypot(*v) for v in info.get("colour_shift_px") or ()] or [0.0]
    out += [max(smear) / max(blur, 0.3), max(shift) / max(blur, 0.3)]
    look = s
    out += [float(look.saturation), float(look.local_contrast), float(look.gamma or light.GAMMA), float(look.denoise),
            float(look.strength), float(look.even_limb)]
    out = np.nan_to_num(np.asarray(out, np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
    return np.clip(out, -20, 20)


# --- from moves to settings ---------------------------------------------------------------------------------------------------


def _shown(name: str, value: float) -> float:
    """The nearest number that the control can show."""
    step = STEPS[name]
    return round(round(value / step) * step, 6)


def typed(start: Picture, moves: dict | None = None, asked: FinishSettings | None = None) -> FinishSettings:
    """Settings with the numbers of `SETS` written out, `moves` away from those of the picture `start` (its `settings` say what was used).
    asked: the settings it was made with, for what the AI leaves as it is. (The blur too, when it is not moved: on Auto it is finer
    than the steps of its control, and written out it cost a simulated Jupiter half a point of 100.)"""
    m = {k: 0.0 for k in NAMES} | (moves or {})
    u = start.settings
    s = asked or u
    white, black = float(u.white or 1.0), float(u.black or 0.0)
    new_black = _shown("black", black + m["black"] * white)
    # (white is counted from black: shown is their sum)
    new_white = _shown("white", new_black + white * math.exp(m["white"]) * (1 - m["black"])) - new_black
    found = float(u.psf_fwhm)
    blur = _shown("psf_fwhm", float(np.clip(found * math.exp(m["blur"]), 0.02, 20.0)))
    if asked is not None and (not m["blur"] or blur == _shown("psf_fwhm", found)):
        blur = asked.psf_fwhm
    colour = start.image.ndim == 3
    return replace(
        s, auto=True, layers=None, strength=_shown("strength", float(np.clip(u.strength + m["strength"], -1, 1))),
        psf_fwhm=blur,
        denoise=_shown("denoise", float(np.clip(u.denoise + m["denoise"], 0, 2))),
        local_contrast=_shown("local_contrast", float(np.clip(u.local_contrast + m["local"], 0, 1))),
        saturation=_shown("saturation", float(np.clip(u.saturation * math.exp(m["saturation"]), 0, 2.5))) if colour
        else u.saturation,
        gamma=_shown("gamma", float(np.clip(float(u.gamma or light.GAMMA) * math.exp(m["gamma"]), 0.4, 5))),
        black=new_black, white=round(max(new_white, 1e-4), 5),
        balance=[_shown("balance", float(np.clip(v, 0.3, 3.0))) for v in s.balance] if s.balance else None)


# --- the networks -------------------------------------------------------------------------------------------------------------


@dataclass
class Nets:
    """Several small networks of the same shape: numbers in, two hidden layers, one number out."""

    middle: np.ndarray  # of each feature in the lessons ...
    spread: np.ndarray  # ... and how much it varied
    unit: np.ndarray  # one step of each move
    weights: list  # for each network: [w1, b1, w2, b2, w3]
    about: dict = field(default_factory=dict)

    def gains(self, x: np.ndarray, moves: np.ndarray) -> np.ndarray:
        """(networks, tries): how many points each network expects from each row of `moves` for the stack with features x."""
        f = np.clip((x - self.middle) / self.spread, -4, 4)
        still = np.zeros((1, moves.shape[1]), np.float32)
        m = np.vstack([still, moves]) / self.unit
        rows = np.hstack([np.broadcast_to(f, (len(m), len(f))), m]).astype(np.float32)
        out = np.stack([forward(w, rows)[-1][:, 0] for w in self.weights])
        return out[:, 1:] - out[:, :1]

    def strange(self, x: np.ndarray) -> np.ndarray:
        """How unlike the lessons a stack with the features x is (or many, one in each row): 0 not at all; one lesson in
        twenty is above 0.6."""
        far = np.abs((x - self.middle) / self.spread)[..., len(KINDS):]
        return np.sqrt(np.mean(np.maximum(far - 2.0, 0) ** 2, axis=-1))

    def save(self, path: Path) -> None:
        parts = {f"n{i}_{j}": v.astype(np.float16) for i, w in enumerate(self.weights) for j, v in enumerate(w)}
        np.savez_compressed(path, middle=self.middle, spread=self.spread, unit=self.unit, about=json.dumps(self.about), **parts)

    @classmethod
    def load(cls, path: Path) -> Nets:
        with np.load(path, allow_pickle=False) as d:
            count = 1 + max(int(k[1:].split("_")[0]) for k in d.files if k.startswith("n"))
            weights = [[d[f"n{i}_{j}"].astype(np.float32) for j in range(5)] for i in range(count)]
            return cls(d["middle"], d["spread"], d["unit"], weights, json.loads(str(d["about"])))


def forward(w: list, x: np.ndarray) -> list[np.ndarray]:
    """What each layer gives: [first sum, first, second sum, second, out]."""
    a = x @ w[0] + w[1]
    h = np.tanh(a)
    b = h @ w[2] + w[3]
    g = np.tanh(b)
    return [a, h, b, g, g @ w[4]]


@lru_cache(maxsize=2)
def _learned(file: Path) -> Nets | None:
    return Nets.load(file) if file.exists() else None


def nets(kind: str = "") -> Nets | None:
    """What was learned for this kind of object (`KINDS`); None when the file is not there."""
    return _learned(MOON if kind == "moon" else FILE)


# --- the best settings --------------------------------------------------------------------------------------------------------
DOUBT = 1.0  # where the networks do not agree, so many times their spread is taken off
EFFORT = 0.10  # points that moving a control from one end of its usual range to the other must bring
LEAST = 0.3  # points of 100: with less to win, the recipe's settings stay
FEW_BLURS = 6.0  # a planet whose radius is fewer widths of its blur is left alone: nothing that the AI knows makes it better
STRANGE = (0.7, 1.3)  # (`Nets.strange`) from here on it goes only a part of the way; and from here on it moves nothing


def free(x: np.ndarray, stays: dict | None = None) -> dict[str, tuple]:
    """The controls that are moved for a stack with the features x. stays: what it leaves alone on each kind, `STAYS`."""
    kind = KINDS[int(np.argmax(x[:len(KINDS)]))]
    return {n: reach for n, reach in FREE.items() if n not in (STAYS if stays is None else stays).get(kind, ())}


def most_black(stack: Stack, light_: np.ndarray) -> float:
    """How far black may go up, in parts of white: half way to the darkest place that belongs to the object. That is the lit edge
    of a planet, or the darkest ground of a piece of the Moon (none of it is in full shadow when there is haze to take out).
    Higher up it takes away the object itself. light_: the recipe's picture with its light as it is (white = 1, gamma 1)."""
    lum = np.ascontiguousarray(light_ if light_.ndim == 2 else light_ @ LUMA, np.float32)
    o = stack.outline
    if o is None:
        there = stack.weight > 0.5 * float(stack.weight.max())
        return 0.5 * max(float(np.percentile(lum[there], 0.1)), 0.0) if there.any() else 0.0
    a, pole = np.arange(0, 2 * math.pi, 1 / max(8.0, o.radius)), math.radians(o.pole_deg)
    across, along = o.radius * np.cos(a), o.radius * o.ratio * np.sin(a)
    x, y = o.cx + across * math.cos(pole) + along * math.sin(pole), o.cy + across * math.sin(pole) - along * math.cos(pole)
    edge = cv2.remap(lum, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    return 0.5 * max(float(np.percentile(edge, 75)), 0.0)  # (half of the edge of a crescent is in the dark)


def best_moves(x: np.ndarray, net: Nets, doubt: float = DOUBT, stays: dict | None = None,
               black: float | None = None) -> tuple[dict, float]:
    """The moves that the networks think best for a stack, and the points they expect from them. One control after the other is
    tried at every place, until none of them wants to move. stays: as `free`. black: how far it may go up, `most_black`."""
    able = free(x, stays)
    if black is not None and "black" in able:
        lo, hi, step = able["black"]
        able["black"] = (lo, min(hi, black), step)
    grid = {n: np.append(np.arange(lo, hi + 1e-6, step), 0.0).astype(np.float32) for n, (lo, hi, step) in able.items()}
    reach = np.array([MOVES[n][1] - MOVES[n][0] for n in NAMES], np.float32)

    def worth(m: np.ndarray) -> np.ndarray:
        g = net.gains(x, m)
        return g.mean(axis=0) - doubt * g.std(axis=0) - EFFORT * np.abs(m / reach).sum(axis=1)
    starts = [np.zeros(len(NAMES), np.float32)]
    rng = np.random.default_rng(0)  # (always the same: the same stack gets the same answer)
    some = np.zeros((400, len(NAMES)), np.float32)
    for n, (lo, hi, _) in able.items():
        some[:, NAMES.index(n)] = rng.uniform(0.6 * lo, 0.6 * hi, len(some))
    starts += list(some[np.argsort(-worth(some))[:3]])
    found = []
    for now in starts:
        value = float(worth(now[None])[0])
        for _ in range(12):
            before = value
            for n, places in grid.items():
                k = NAMES.index(n)
                tries = np.repeat(now[None], len(places), axis=0)
                tries[:, k] = places
                w = worth(tries)
                if w.max() > value + 1e-4:
                    value, now = float(w.max()), tries[int(np.argmax(w))]
            if value - before < 1e-3:
                break
        found.append((value, now))
    value, now = max(found, key=lambda v: v[0])
    if value <= 0:
        return {}, 0.0
    moves = {n: round(float(v), 4) for n, v in zip(NAMES, now) if abs(v) > 1e-6}
    return moves, float(net.gains(x, now[None]).mean())


# --- for the rest of the program ----------------------------------------------------------------------------------------------
SETS = ("strength", "psf_fwhm", "denoise", "black")  # what the user reads about


def told(settings: FinishSettings, stack: Stack, moved: bool = True) -> str:
    """For who was not there when it was asked: the page of the night, the notes in a file."""
    if not moved:
        return "The AI has left the controls where the recipe has them."
    return f"The AI has set the controls: {numbers.in_a_row(SETS, settings, stack)}."


class CannotSay(ValueError):
    """The AI has not learned this kind of picture; the text says so."""


def can_say(stack: Stack | None) -> str:
    """Why the AI cannot set the controls for this stack; "" when it can."""
    if stack is None:
        return "Stack the recording first."
    if stack.meta.get_value("object") == "sun":
        return "The AI knows the planets and the Moon. It has not learned the Sun yet."
    if nets(_kind(stack)) is None:
        return "The file with what the AI has learned is missing in this copy of the program."
    from ..mosaic.large import is_large
    return "This mosaic is too large for the AI. Set the controls yourself." if is_large(stack) else ""


def leaves_alone(stack: Stack) -> tuple:
    """Which of the controls that it knows it does not set for this object: what the user has typed there stays."""
    return STAYS.get(_kind(stack), ())


def suggest(stack: Stack, look: FinishSettings | None = None, finisher=None, job=None, moves: dict | None = None) -> Advice:
    """The controls for this stack. look: the recipe for the object, with the look that the user likes and all else that the AI
    leaves alone. The same stack and the same recipe always give the same answer. finisher: one that has the
    stack already. moves: do not ask, take these (for the recordings of one night: the same steps away from what is found on
    each). CannotSay."""
    from ..jobs import Job
    from .which import finisher_for
    if why := can_say(stack):
        raise CannotSay(why)
    job = job or Job()
    look = look or recipe.built_in(stack.meta.get_value("object")).finish
    # (what belongs to one picture alone is found anew, unless it is left alone)
    asked = replace(look, auto=True, method="wiener", layers=None, black=None)
    if "blur" not in leaves_alone(stack):
        asked = replace(asked, psf_fwhm=None)
    f = finisher or finisher_for(stack)
    start = f.finish(asked, job.part(0.0, 0.9))
    if look.white is not None and look.black is not None:  # (white counts from black: its level stays where the user put it)
        asked = replace(asked, white=max(look.black + look.white - float(start.settings.black or 0.0), 1e-4))
        start = f.finish(asked)
    job.step(0.9, "Asking the AI")
    gain, note = 0.0, ""
    most = most_black(stack, f.finish(replace(asked, gamma=1.0, local_contrast=0.0)).image)
    o = stack.outline
    if moves is None and o is not None and not stack.surface and o.radius < FEW_BLURS * float(start.info.get("blur_px") or 0.0):
        moves, note = {}, "This planet is so small and blurred that nothing is better than the normal settings, so the AI left them alone."
    elif moves is None:
        x = features(stack, start)
        net = nets(_kind(stack))
        moves, gain = best_moves(x, net, black=most)
        if gain < LEAST:
            moves, gain = {}, 0.0
        part = float(np.clip((STRANGE[1] - net.strange(x)) / (STRANGE[1] - STRANGE[0]), 0, 1))
        if part < 1 and moves:
            moves, gain = {k: round(v * part, 4) for k, v in moves.items() if v * part}, gain * part
            note = "This stack is unlike those the AI has learned from, so it " + (
                "moved the controls only a part of the way." if part > 0.05 else "left them alone.")
            moves = moves if part > 0.05 else {}
    elif moves.get("black", 0.0) > most:  # (the steps of another recording)
        moves = moves | {"black": most}
    # (when nothing is moved, nothing is written down either: the picture stays as it is to the last digit)
    settings, was = typed(start, moves, asked) if moves else asked, typed(start)
    names = SETS
    if moves and asked.white is None:
        # (sharper or with less blur, a small planet's middle rises above the white that was found before: it goes up with it)
        found = float(f.finish(replace(settings, white=None), job.part(0.92, 1.0)).settings.white)
        higher = round(_shown("white", settings.black + found) - settings.black, 5)
        if higher > settings.white:
            settings, names = replace(settings, white=higher), (*SETS, "white")
    changed = [(n, numbers.shown(n, was, stack), numbers.shown(n, settings, stack)) for n in names
               if getattr(settings, n) not in (getattr(was, n), getattr(asked, n))]
    job.step(1.0)
    return Advice(settings, start.settings, gain, moves, changed, note, asked.white)

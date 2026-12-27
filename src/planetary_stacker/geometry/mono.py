"""One colour picture from stacks taken through filters one after another (task E10).

A mono camera records red, then green, then blue (and perhaps infrared, methane, luminance). The planet turns meanwhile, so
laid over each other as they are the colours would not fit: every stack is first turned to one moment (derotate.py), drawn on
the same picture, then the three become the red, green and blue of one stack. Its two halves are put together the same way.

Luminance: a sharper stack (infrared in poor seeing, or L) can give the detail while R, G and B give the colour. Each colour
is multiplied by the same factor, sharp / brightness of the colours, so the hues stay as they were.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..jobs import Job
from ..model import Meta, Stack
from .derotate import _body_of, belong_together, derotate
from .limb import luminance

FILTER_NAMES = {"r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B", "l": "L", "lum": "L", "luminance": "L",
                "ir": "IR", "infrared": "IR", "ir-pass": "IR", "ch4": "CH4", "methane": "CH4", "uv": "UV"}


def filter_of(stack: Stack) -> str | None:
    """The stack's filter in our spelling ("R", "G", "B", "L", "IR", "CH4", "UV"), or None."""
    f = stack.meta.get_value("filter")
    if f is None:
        return None
    t = str(f).strip().lower()
    if t in FILTER_NAMES:
        return FILTER_NAMES[t]
    for word in t.replace("-", " ").replace("_", " ").split():
        if word in FILTER_NAMES:
            return FILTER_NAMES[word]
    return str(f).strip().upper()


def _mono(stack: Stack) -> Stack:
    if not stack.colour:
        return stack
    out = Stack(*(np.ascontiguousarray(luminance(getattr(stack, n))) for n in ("image", "half_a", "half_b")), stack.weight)
    for n in ("time", "first", "last", "frames_used", "frames_total", "scale", "outline", "surface", "meta", "settings",
              "info"):
        setattr(out, n, getattr(stack, n))
    out.black = float(np.mean(stack.black))
    return out


def combine_filters(stacks: list[Stack], time: float | None = None, job: Job | None = None,
                    channels: tuple[str, str, str] = ("R", "G", "B"),
                    sharp: str | None = None, sharp_amount: float = 1.0, body=None, rotation=None, moons: bool = True) -> Stack:
    """Stacks taken through filters, turned to one moment and put into one colour stack.

    Every stack needs its filter in `meta` (see filter_of), its time and its outline. channels: which filters become red,
    green and blue (("IR", "G", "B") is common too). Several stacks through the same filter are added up. sharp: "L" or
    "IR": that filter's stacks give the brightness and the detail, the three colours only the colour; sharp_amount 0..1
    mixes it with the colours' own brightness. time: None is the middle of all the stacks used.

    The result is drawn on the picture of the stack nearest to `time`. Its `info["filters"]` says what went where."""
    job = job or Job()
    groups: dict[str, list[Stack]] = {}
    for s in stacks:
        f = filter_of(s)
        if f is not None:
            groups.setdefault(f, []).append(_mono(s))
    wanted = list(channels) + ([sharp] if sharp else [])
    missing = [c for c in wanted if c not in groups]
    if missing:
        found = ", ".join(sorted(groups)) or "none"
        raise ValueError(f"There is no stack through the filter {', '.join(missing)}. Found: {found}.")
    used = [s for c in dict.fromkeys(wanted) for s in groups[c]]
    times = [s.time for s in used]
    if any(t is None for t in times):
        raise ValueError("A stack has no time: the planet cannot be turned.")
    if time is None:
        time = 0.5 * (min(times) + max(times))
    belong_together(used, _body_of(used, body), time)
    onto = min(used, key=lambda s: abs(s.time - time))
    turned: dict[str, Stack] = {}
    names = list(dict.fromkeys(wanted))
    for i, c in enumerate(names):
        turned[c] = derotate(groups[c], time, job.part(i / len(names), (i + 1) / len(names)), body=body, rotation=rotation,
                             moons=moons, onto=onto)
    blacks = [float(np.mean(turned[c].black)) for c in channels]
    out = {n: np.dstack([getattr(turned[c], n) for c in channels]).astype(np.float32) for n in ("image", "half_a", "half_b")}
    if sharp:
        lum_stack = turned[sharp]
        lb = float(np.mean(lum_stack.black))
        level = None
        for n in ("image", "half_a", "half_b"):
            rgb = out[n] - np.asarray(blacks, np.float32)
            own = rgb.mean(axis=2)
            lum = getattr(lum_stack, n) - lb
            if level is None:  # the sharp stack brought to the colours' brightness, once for all three pictures
                bright = own > 0.3 * float(np.percentile(own, 99.5))
                level = float(np.median(own[bright]) / max(np.median(lum[bright]), 1e-9))
            # the colour of each place from a slightly smoothed picture, so that the colours' noise does not come back
            soft = cv2.GaussianBlur(rgb, (0, 0), 1.5)
            soft_own = np.maximum(soft.mean(axis=2), 1e-4 * float(own.max()))
            target = (1.0 - sharp_amount) * own + sharp_amount * lum * level
            floor = 0.02 * float(np.percentile(own, 99.5))
            on = np.clip(soft_own / floor - 0.5, 0.0, 1.0)[..., None]  # (on the sky there is no colour to keep)
            out[n] = (on * soft / soft_own[..., None] * target[..., None] + (1.0 - on) * rgb + np.asarray(blacks,
                                                                                                          np.float32)).astype(np.float32)
    first = turned[channels[0]]
    meta = Meta(first.meta)
    meta.pop("filter", None)
    info = {"filters": {"red": channels[0], "green": channels[1], "blue": channels[2], "sharp": sharp,
                        "stacks": {c: len(groups[c]) for c in names}},
            "derotation": {c: turned[c].info.get("derotation") for c in names}}
    weight = np.sum([turned[c].weight for c in channels], axis=0).astype(np.float32)
    return Stack(out["image"], out["half_a"], out["half_b"], weight, time=float(time),
                 first=min(s.first or s.time for s in used),
                 last=max(s.last or s.time for s in used), frames_used=sum(s.frames_used for s in used),
                 frames_total=sum(s.frames_total for s in used), black=blacks, scale=onto.scale, outline=first.outline,
                 surface=False,
                 meta=meta, settings=onto.settings, info=info)

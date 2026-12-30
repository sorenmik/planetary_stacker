"""N6: which recordings are good, and what is wrong with the others, in plain words.

Before stacking: from the frame log (.csv), the seeing the imager wrote down, and the recordings made just before and after with
the same settings (`look`, `rank`). After stacking: from the stack itself and the agreement of its two halves
(`look_at_stack`)."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from statistics import median

import numpy as np

from ..model import Picture, Stack
from .items import BROKEN, CLOUDS, CUT, DIM, FEW, FOCUS, OVER, SMEARED, Curve, Item, Night, Problem, plural

NEAR_S = 45 * 60.0  # recordings this near in time are compared
FEWEST = {"moon": 50, "sun": 50}  # frames
FEWEST_PLANET = 300
SPOILT = (BROKEN, OVER, FOCUS)  # all frames of such a recording have the problem
LEFT = 100  # usable frames: with fewer, a recording with clouds or a planet that left the picture is not added up
MUCH_WORSE = 1.6  # times the usual seeing of the group: not added up
RINGS = 2.27  # Saturn's rings: the outer edge, in radii of the globe
WHITE = 0.97  # of full scale: a pixel of the stack this bright was at the end of the scale in most frames


# --- before stacking ----------------------------------------------------------------------------------------------------------


def look(night: Night) -> None:
    """Adds to each recording's `problems` what shows only in comparison."""
    lights = [i for i in night.lights if i.usable]
    groups: dict[tuple, list[Item]] = {}
    for i in lights:
        groups.setdefault(i.setup, []).append(i)
    sizes: dict[tuple, object] = {}  # (the planets as they were seen that night)
    for i in lights:
        i.problems += _alone(i, sizes)
        i.problems += _against(i, groups[i.setup])


def _alone(i: Item, sizes: dict) -> list[Problem]:
    out = []
    fewest = FEWEST.get(i.object, FEWEST_PLANET)
    if i.frames < fewest:
        out.append(Problem(f"Very few frames ({i.frames}): the picture stays noisy", FEW))
    c = i.curve
    if c is None:
        return out
    full = 65535.0 if i.bits > 8 else 255.0
    if c.bright > 0.85 * full:
        out.append(Problem("Over-exposed: most of the picture is white, and there is no detail in white", OVER))
    elif 0 < c.bright < 0.02 * full:
        out.append(Problem(f"Too dark: the planet reaches only {100 * c.bright / full:.1f} % of the brightness the camera can "
                           f"record. "
                           "More gain or a longer exposure would have given less noise", DIM))
    over, sides = _cut(i, sizes)
    share = float(over.mean()) if len(over) else 0.0
    i.clear = _clear(c, over)
    if share > 0.1 and not i.has(CUT):
        often = "all the time" if share > 0.98 else f"for {100 * share:.0f} % of the recording"
        out.append(Problem(f"The planet was cut off at the {' and '.join(sides)} edge{'s' if len(sides) > 1 else ''} of the "
                           f"picture {often}", CUT))
    return out


def _clear(c: Curve, over: np.ndarray) -> float:
    """How much of the recording can be used: the planet is seen, whole and not behind clouds."""
    if c.dark is None or not len(c.dark):
        return 1.0
    good = ~c.dark
    if c.places is not None:
        there = np.isfinite(c.places[:, 0])
        good &= there
        if len(over):
            good[there] &= ~over
    return float(good.mean())


def _cut(i: Item, sizes: dict) -> tuple[np.ndarray, list[str]]:
    """In which of the logged frames that show the planet it reaches over the picture's edge, and at which edges: as the imager saw
    it, else from its place and size. Nothing: it is not known how large it is, or where."""
    if i.shape is None or i.curve is None or i.curve.places is None:
        return np.zeros(0, bool), []
    there = np.isfinite(i.curve.places[:, 0])
    seen = i.curve.cut[there] if i.curve.cut is not None else np.full(int(there.sum()), np.nan)
    told = np.isfinite(seen)
    far = _reach_px(i, sizes) if not told.all() else (0.0, 0.0)
    if far is None and not told.any():
        return np.zeros(0, bool), []
    over = np.zeros((4, len(seen)), bool)
    if far is not None:
        x, y = i.curve.places[there].T
        h, w = i.shape
        over = np.stack([x - far[0] < 0, x + far[0] > w - 1, y - far[1] < 0, y + far[1] > h - 1])
    over[:, told] = seen[told].astype(int) & np.array([[1], [2], [4], [8]]) > 0
    each = over.mean(1)
    return over.any(0), [s for s, v in zip(("left", "right", "top", "bottom"), each) if v and v >= min(0.1, each.max())]


def _reach_px(i: Item, sizes: dict) -> tuple[float, float] | None:
    """How far the planet reaches from its middle in the recording, sideways and up and down: from the image scale and how large
    it was then. Saturn with its rings, when it is known how they lie in the picture."""
    scale = i.meta.get_value("scale")
    if not scale or i.mid is None or i.object in (None, "moon", "sun"):
        return None
    key = (i.object, int(i.mid // 86400))
    if key not in sizes:
        from datetime import datetime, timezone

        from planetary_imager.bodies.ephemeris import view
        try:
            sizes[key] = view(i.object, datetime.fromtimestamp(i.mid, timezone.utc))
        except (KeyError, ValueError):
            sizes[key] = None
    seen = sizes[key]
    if seen is None:
        return None
    r, north = seen.radius_arcsec / float(scale), i.meta.known("north_deg")
    if i.object != "saturn" or north is None:
        return r, r
    from ..geometry.planet import pole_deg_for
    turn = math.radians(pole_deg_for(seen, north, bool(i.meta.get_value("mirrored"))))
    long, short = RINGS * r, RINGS * r * abs(math.sin(math.radians(seen.sub_obs_lat_c)))
    return (max(r, math.hypot(long * math.cos(turn), short * math.sin(turn))),
            max(r, math.hypot(long * math.sin(turn), short * math.cos(turn))))


def _against(i: Item, same: list[Item]) -> list[Problem]:
    """Compared with the recordings made shortly before and after with the same settings."""
    c = i.curve
    if c is None or i.mid is None or i.has(CLOUDS):
        return []
    near = [o for o in same if o is not i and o.curve is not None and o.mid is not None and abs(o.mid - i.mid) < NEAR_S]
    if len(near) < 2:
        return []
    bright = median(o.curve.bright for o in near)
    if bright > 0 and c.bright < 0.6 * bright:
        i.clear = 0.0
        return [Problem(f"Clouds or haze: only {100 * c.bright / bright:.0f} % as bright as the recordings before and after",
                        CLOUDS)]
    sharp = median(o.curve.median for o in near)
    if sharp > 0 and c.median < 0.5 * sharp:
        seen = [o.seeing for o in near if o.seeing]
        if i.seeing and seen and i.seeing > 1.25 * median(seen):
            return []  # (bad air explains it, and the seeing says so already)
        return [Problem(f"Much less sharp than the recordings before and after ({100 * c.median / sharp:.0f} %): "
                        "out of focus, or a spell of bad air", FOCUS)]
    return []


def worth_adding(items: Sequence[Item]) -> list[Item]:
    """Those of some recordings that are turned and added up: not the ones that are broken, over-exposed or out of focus, nor
    those with much worse seeing than the others. One with clouds, or with a planet that left the picture for a while, is good
    enough as long as enough of its frames are: the others are left out of its stack. The rule of the Derotate tab ("Leave out
    clouds and very poor seeing")."""
    good = [i for i in items if not any(p.kind in SPOILT for p in i.problems)
            and (i.frames * i.clear >= LEFT or not (i.has(CLOUDS) or i.has(CUT)))]
    seeing = sorted(i.seeing for i in good if i.seeing)
    if len(seeing) > 2:
        most = MUCH_WORSE * seeing[len(seeing) // 2]
        good = [i for i in good if (i.seeing or 0) <= most]
    return good


def score(i: Item, among: Sequence[Item] = ()) -> float:
    """0..1: how good a stack this recording promises, against the others of the same object. Only for the order."""
    if not i.usable:
        return 0.0
    seen = [o.seeing for o in among if o.seeing]
    sharp = [o.curve.median for o in among if o.curve is not None and o.setup == i.setup]
    if i.seeing and seen:
        s = min(seen) / i.seeing
    elif i.curve is not None and sharp and max(sharp) > 0:
        s = i.curve.median / max(sharp)
    elif i.sharp and (peeked := [o.sharp for o in among if o.sharp]):
        s = i.sharp / max(peeked)
    else:
        s = 0.5
    if i.height is not None:
        s *= 0.6 + 0.4 * math.sin(math.radians(max(0.0, i.height)))
    most = max((o.frames for o in among), default=i.frames)
    s *= 0.6 + 0.4 * math.sqrt(min(1.0, i.frames / max(1, most)))
    if i.curve is not None:
        s *= 1.0 - 0.8 * max(i.curve.dim_share, i.curve.lost_share)
    for kind, factor in ((CLOUDS, 0.4), (OVER, 0.4), (CUT, 0.6), (FOCUS, 0.5), (DIM, 0.8)):
        if i.has(kind):
            s *= factor
    return s


def rank(items: Iterable[Item]) -> list[Item]:
    """The best first."""
    items = list(items)
    return sorted(items, key=lambda i: (-round(score(i, items), 4), i.start or 0.0))


def peek(path: Path, frames: int = 24) -> float | None:
    """How sharp the better ones of a few frames are, for recordings of other programs that nobody has measured: the strength of
    the fine detail against the light. Can be compared between recordings of one object with one telescope and camera."""
    import cv2

    from ..io.recording import open_recording
    found = []
    with open_recording(path) as rec:
        for k in rec.spread(frames):
            img = np.asarray(rec.raw(k), np.float32)
            if img.ndim == 3:
                img = img.mean(axis=2)
            elif rec.bayer:
                img = img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]
                img = (img[::2, ::2] + img[1::2, ::2] + img[::2, 1::2] + img[1::2, 1::2]) / 4
            img = cv2.GaussianBlur(img, (0, 0), 1.2) - cv2.GaussianBlur(img, (0, 0), 3.0), img - np.percentile(img, 10)
            light = float((img[1] ** 2).mean())
            if light > 0:
                found.append(math.sqrt(float((img[0] ** 2).mean()) / light))
    return float(np.percentile(found, 75)) if found else None


# --- after stacking -----------------------------------------------------------------------------------------------------------


def look_at_stack(stack: Stack) -> list[Problem]:
    """What the finished stack shows: over-exposed, too dark, cut off, smeared by the planet's rotation."""
    img = stack.image if stack.image.ndim == 3 else stack.image[..., None]
    seen = stack.weight > 0
    if not seen.any():
        return [Problem("Nothing came out of the stack: no frame could be used", BROKEN)]
    black = np.asarray(stack.black, np.float32).reshape(-1)
    light = (img - black).max(axis=2)
    top = float(np.percentile(light[seen], 99.8))
    out = []
    if top < 0.06:
        out.append(Problem(f"Too dark: the brightest part reaches only {100 * max(top, 0):.0f} % of what the camera can "
                           f"record. More gain "
                           "or a longer exposure would have given less noise", DIM))
    lit = seen & (light > 0.2 * top)
    white = float((img.max(axis=2)[lit] >= WHITE).mean()) if lit.any() else 0.0
    if white > 0.002:
        what = "surface" if stack.surface else "disk"
        out.append(Problem(f"{100 * white:.{0 if white > 0.1 else 1}f} % of the {what} is over-exposed. There is no detail in "
                           f"the white "
                           "part", OVER))
    o = stack.outline
    if o is not None and not stack.surface:
        h, w = stack.weight.shape
        up = o.radius * o.ratio  # (the smaller radius: which way it lies does not matter for a warning)
        sides = [side for side, over in (("left", o.cx - up < 0), ("right", o.cx + up > w - 1), ("top", o.cy - up < 0),
                                         ("bottom", o.cy + up > h - 1)) if over]
        if sides:
            out.append(Problem(f"The planet is cut off at the {' and '.join(sides)} edge of the picture", CUT))
    if stack.info.get("cut_off"):  # (analyse.py: nearly all the time, so that it was stacked like the Moon close up)
        out.append(Problem(stack.info["cut_off"], CUT))
    if stack.info.get("smeared"):  # (long.py: it lasted too long, and could not be turned back)
        out.append(Problem(stack.info["smeared"], SMEARED))
    return out


def detail_text(picture: Picture | None, stack: Stack | None) -> str:
    """"detail to 0.31″"."""
    if picture is None or not picture.detail_arcsec or not math.isfinite(picture.detail_arcsec):
        return ""
    known = stack is not None and stack.scale
    return f"detail to {picture.detail_arcsec:.2f}″" if known else f"detail to {picture.detail_arcsec:.1f} px"


def summary(items: Sequence[Item]) -> str:
    """One sentence about a group of recordings: what is wrong with how many."""
    kinds: dict[str, int] = {}
    for i in items:
        for k in {p.kind for p in i.problems}:
            kinds[k] = kinds.get(k, 0) + 1
    if not kinds:
        return ""
    return ", ".join(f"{k}: {plural(n, 'recording')}" for k, n in sorted(kinds.items(), key=lambda x: -x[1]))

"""Colour: each object's own known colour as the aim of the balance, the colours laid exactly on each other, saturation.

**Why not "white is white".** A planet has no white in it, and "the average is grey" makes Jupiter grey-blue and Mars pale. But
the colour of each planet's whole disk is known from photometry: it is the sunlight it reflects, so its red : green : blue
is its reflectivity (geometric albedo) at those wavelengths, for a camera that shows sunlight as white. The balance is set so
that the light added up over the disk has that ratio. The camera's own colour response, the air's reddening near the horizon
and a wrong white balance in the capture program all drop out, since only the ratio counts.

**As the screen shows it.** A screen shows light as it is when the picture was made with a gamma of about 2.2 (`SCREEN`).
Planets are finished with less, for more contrast, and that makes every colour stronger: Jupiter's faint yellow came out twice
as strong as it is. So the ratio aimed at is the one that gives the known colour after the gamma of the picture (`on_screen`).
And colours made stronger are made so around the planet's average colour (`average`), not around grey: the belts and the spots
stand out more, the planet as a whole keeps its colour. (Not on Mars and the planets without coloured detail: `WHOLE_DISK`. On Mars the deserts get
the stronger colours, and the dark plains and white things do not: `deserts`.)

**Where the numbers come from** (blue about 460 nm, green 530 nm, red 620 nm, each as a band of some 50 nm):

* Jupiter, Saturn (the globe), Uranus, Neptune: Karkoschka (1998, Icarus 133, 134), "Methane, ammonia, and temperature
  measurements of the Jovian planets and Titan from CCD-spectrophotometry": the full-disk albedo spectra of 1995, averaged
  over 435-485, 505-555 and 595-645 nm: Jupiter 0.464 / 0.520 / 0.527, Saturn 0.363 / 0.461 / 0.535, Uranus 0.583 / 0.542 /
  0.367, Neptune 0.570 / 0.480 / 0.291.
* Mercury, Venus, Mars: Mallama, Krobusek & Pavlov (2017, Icarus 282, 19), "Comprehensive wide-band magnitudes and albedos for
  the planets": geometric albedos in B (436 nm), V (549 nm) and Cousins R (641 nm): Mercury 0.105 / 0.142 / 0.158, Venus
  0.658 / 0.689 / 0.658, Mars 0.088 / 0.170 / 0.250, read off at the camera's three wavelengths along straight lines between
  the bands. (The same paper gives for Jupiter B-V = 0.86 and for the Sun 0.65: 0.82 of the green in blue, against 0.89 from
  the spectrum; the B band reaches further into the violet, where Jupiter is darker.)
* The Moon has no aim of its own: its average is taken as grey. In truth it is a warm brown (Kieffer & Stone 2005, AJ 129,
  2887: 1.17 : 1 : 0.86 near full Moon), but nobody shows it so, and around grey the bluish and the brownish plains stand out.
* The Sun is white by definition.

A real camera's colours are wider and overlap, and Saturn's rings are greyer than its globe, so this is good to a few per cent,
not exact: it gives a natural picture without a setting, and the user can change it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# red, green, blue of the whole disk for a camera to which sunlight is white; green = 1
DISK_COLOUR: dict[str, tuple[float, float, float]] = {
    "jupiter": (0.527 / 0.520, 1.0, 0.464 / 0.520),
    "saturn": (0.535 / 0.461, 1.0, 0.363 / 0.461),
    "uranus": (0.367 / 0.542, 1.0, 0.583 / 0.542),
    "neptune": (0.291 / 0.480, 1.0, 0.570 / 0.480),
    "mercury": (1.13, 1.0, 0.83),
    "venus": (0.97, 1.0, 0.97),
    "mars": (1.49, 1.0, 0.67),
    "sun": (1.0, 1.0, 1.0),
}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)  # how bright red, green and blue look (Rec. 709, linear light)
SCREEN = 2.2  # the gamma of a picture that a screen shows as it is
# Stronger colours mean the colour of the whole disk here: these have hardly any coloured detail. And Mars: around its
# average, the dark plains would turn blue and the deserts stay pale
WHOLE_DISK = ("mercury", "venus", "uranus", "neptune", "mars")
# There are white things on it, polar caps and clouds. A balance made for the gamma of the picture turns them blue, the balance
# of sunlight keeps them white, but thin clouds brownish. So it gets one in between (`_aimed`), and its colours are made weaker
# instead (`eased`)
WITH_WHITE = ("mars",)
BETWEEN = 0.35  # 0: as in sunlight, 1: as for the gamma of the picture. Measured on a real Mars, see section 7 of the design
# Mars: the filters of a colour camera overlap, so its deserts and its dark plains come out nearly alike in colour. How strong the
# colour of the deserts is, as a part of the average, in the pictures that the look was measured on (1.3 to 1.6); and the
# most that is done to get there (`deserts`): 1 squares the differences
DESERT, MOST = 1.5, 1.0


def disk_colour(obj: str | None) -> tuple[float, float, float] | None:
    return DISK_COLOUR.get((obj or "").strip().lower())


def on_screen(ratio: tuple[float, float, float], gamma: float) -> tuple[float, ...]:
    """The red : green : blue in linear light that looks like `ratio` once the picture is made with this gamma."""
    return tuple(float(v) ** (gamma / SCREEN) for v in ratio)


def _aimed(obj: str | None, gamma: float) -> float:
    """The gamma that the balance is made for."""
    return SCREEN * (gamma / SCREEN) ** BETWEEN if (obj or "").strip().lower() in WITH_WHITE else gamma


def eased(obj: str | None, gamma: float) -> float:
    """What a saturation is multiplied by, so that 1 gives the known colour on the screen: for an object of WITH_WHITE less than
    1 with a low gamma, for all others 1."""
    target = disk_colour(obj)
    if target is None or _aimed(obj, gamma) == gamma:
        return 1.0
    given, shown = (np.array(v) / float(np.dot(v, LUMA)) - 1.0 for v in (on_screen(target, _aimed(obj, gamma)),
                                                                        on_screen(target, gamma)))
    return float(np.dot(given, shown) / np.dot(given, given))


def balance(means: np.ndarray, obj: str | None, noise: np.ndarray | float = 0.0,
            gamma: float = SCREEN) -> tuple[list[float], str]:
    """Factors for red, green and blue that give the object's light (means: its red, green, blue added up over the lit part,
    sky taken out) the object's known colour; and where the aim came from. The brightness stays about the same.
    gamma: of the picture that is made with them, see `on_screen`; not for an object of WITH_WHITE, see `eased`.
    An unknown object: the average becomes grey ("grey world"), the best guess without knowledge.
    noise: what the noise of a pixel would add up to in the same way. A colour that is far weaker than the others and has less
    light than noise (a red filter before a colour camera) is left as it is: made as bright as it should be, only its noise
    would be seen, all over the sky too."""
    target = disk_colour(obj)
    source = "the object's known colour" if target else "the average is taken as grey"
    t = np.array(on_screen(target or (1.0, 1.0, 1.0), _aimed(obj, gamma)), np.float64)
    m = np.asarray(means, np.float64)
    lost = (m <= noise) & (m < 0.1 * m.max())
    m = np.where(lost, 0.0, np.maximum(m, 1e-12))
    f = np.where(lost, 0.0, t / np.maximum(m, 1e-12))
    f = f / float(np.dot(f * m, LUMA) / np.dot(m, LUMA))  # the luminance of the disk stays
    return [float(v) for v in np.where(lost, 1.0, f)], source + ("; a colour without light is left as it is" if lost.any() else "")


def average(means: np.ndarray, factors: list[float] | None, obj: str | None) -> np.ndarray | None:
    """The average colour of the balanced object, with brightness 1: what `saturate` leaves as it is. means: as for `balance`;
    factors: the balance used. None: grey, for the objects in WHOLE_DISK and one without light."""
    if factors is None or (obj or "").strip().lower() in WHOLE_DISK:
        return None
    c = np.maximum(np.asarray(means, np.float64) * np.asarray(factors, np.float64), 0.0)
    lum = float(np.dot(c, LUMA))
    return c / lum if lum > 0 else None


def deserts(img: np.ndarray, amount: float, means: np.ndarray, factors: list[float] | None, obj: str | None,
            radius: float) -> np.ndarray | None:
    """How much stronger than the rest the colour of each place is to be made, so that the deserts of Mars stand out from its
    dark plains: 1 where the colour is as strong as the average, more where it is stronger, less where it is weaker. So the
    average stays about as it is, and a white cap stays white. A camera whose colours differ enough already gets none of it
    (DESERT). None: nothing to do; for all other objects, and for an amount of 1 or less.
    img: balanced, linear light; amount: the saturation asked for; means, factors: as for `average`; radius: of the disk, px."""
    if img.ndim == 2 or factors is None or amount <= 1.0 or (obj or "").strip().lower() not in WITH_WHITE:
        return None
    usual = np.maximum(np.asarray(means, np.float64) * np.asarray(factors, np.float64), 0.0)
    if (lum := float(np.dot(usual, LUMA))) <= 0:
        return None
    usual = usual / lum - 1.0
    if (size := float(np.dot(usual, usual))) < 1e-4:  # (grey as a whole)
        return None
    # the colour of a place, as a part of the average one. Without the finest detail, or the noise would be made stronger too
    img, sigma = img.astype(np.float32, copy=False), max(1.0, radius / 50)
    light = img @ LUMA
    near = cv2.GaussianBlur(np.maximum(light, 0.0), (0, 0), sigma)
    if (most := float(near.max())) <= 0:
        return None
    own = cv2.GaussianBlur((img - light[..., None]) @ usual.astype(np.float32), (0, 0), sigma)
    own = own / np.maximum(near, 1e-4 * most) / size
    lit = near > 0.3 * float(np.percentile(near[near > 0.1 * most], 95))
    strongest = float(np.percentile(own[lit], 95))
    power = min(MOST, 2.0 * (amount - 1.0), math.log(DESERT) / math.log(max(strongest, 1.01)) - 1.0)
    return np.clip(own, 0.3, 3.0) ** np.float32(power) if power > 0 else None


def saturate(img: np.ndarray, amount: float | np.ndarray, around: np.ndarray | None = None) -> np.ndarray:
    """Colours stronger (above 1) or weaker (0: grey), the brightness kept. Linear light in and out.
    amount: one for the picture, or one for each place (then around grey).
    around: the colour that stays when the others get stronger (`average`); None: grey."""
    if isinstance(amount, np.ndarray) and img.ndim == 3:
        lum = (img @ LUMA)[..., None]
        return np.maximum(lum + amount[..., None] * (img - lum), 0.0)
    if img.ndim == 2 or abs(amount - 1.0) < 1e-6:
        return img
    stays = np.ones(3) if around is None or amount < 1.0 else np.asarray(around, np.float64)
    if img.dtype != np.float32:
        lum = (img @ LUMA)[..., None] * stays
        return np.maximum(lum + amount * (img - lum), 0.0)
    # each colour: amount * itself + (1 - amount) * what a place of this brightness has in the colour that stays
    m = (amount * np.eye(3) + (1.0 - amount) * stays[:, None] * np.asarray(LUMA, np.float64)[None, :]).astype(np.float32)
    return cv2.max(cv2.transform(img, m), 0.0)


# The air bends blue more than red: against green, blue moves one way and red the other, blue 1.22 times as far (the
# refractivity of air goes about as 1 / wavelength^2: 1/0.46^2 - 1/0.53^2 against 1/0.53^2 - 1/0.62^2).
BLUE_OVER_RED = 1.22
RULE = 0.1  # how far a colour that was measured is pulled to where the air's rule puts it
# How sure a colour's shift is, as parts of the disk's radius (measured where a moon beside the planet, or a simulation, says
# what is right): from the limb, when the disk has the same size in both colours, and from the clouds
LIMB_SURE, DETAIL_SURE = 0.0006, 0.0017
ALIKE = 0.5  # colours whose detail is less alike than this (a correlation) say nothing about each other's place


def channel_shifts(img: np.ndarray, inside: np.ndarray | None = None, outlines: list | None = None,
                   taken: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    """How far red and blue still lie from green, px (x, y), for each colour (green: 0, 0). A stack usually has this taken
    out already; then the answer is near zero.

    outlines: the disk's outline found in each colour by itself (model.Outline, or None): the centres are compared, and each
    colour's disk is laid on the green one. A planet darkens towards the limb differently in each colour, which changes its
    size in that colour but not its centre. (Measured on real stacks: the centres are what the eye sees as coloured rims,
    and they do not always follow the air's rule below, as the stacking has moved the colours too.) A centre further off
    than a tenth of the radius is no shift but another shape in that colour: left alone.
    With `inside` too, the detail of the disk has a say (`_by_detail`): light that glows out on one side of the disk in one
    colour moves that colour's limb, but not its clouds. It also makes the disk larger in that colour, so the limb counts
    the less the more the sizes differ. (A real Jupiter, blue against green: 1.4 px by the limb, whose sizes differed by
    1.1 px; 0.2 px by the clouds and by Io beside it.)
    Without outlines the detail inside the soft window `inside` is compared by phase correlation (Kuglin & Hines 1975), red
    and blue each for itself. The air's rule (red and blue moved in opposite directions along one line, blue further) holds
    for the whole shift only: for what the stacker took out already (taken: of red, green and blue, px of this picture)
    plus what is found here. It pulls the two a little towards each other, and stands in for a colour whose detail is too
    weak to measure."""
    if img.ndim == 2:
        return [(0.0, 0.0)]
    h, w = img.shape[:2]
    raw = {}
    if outlines is not None and all(o is not None for o in outlines):
        for c in (0, 2):
            raw[c] = (float(outlines[c].cx - outlines[1].cx), float(outlines[c].cy - outlines[1].cy))
            if math.hypot(*raw[c]) > 0.1 * outlines[1].radius:
                raw[c] = (0.0, 0.0)
            elif inside is not None and (seen := _by_detail(img, c, outlines[1], inside)) is not None:
                size = [o.radius * math.sqrt(o.ratio) for o in outlines]
                limb = 1.0 / ((LIMB_SURE * size[1]) ** 2 + (size[c] - size[1]) ** 2)
                clouds = 1.0 / max(DETAIL_SURE * size[1], 0.15) ** 2
                raw[c] = tuple(float((limb * a + clouds * b) / (limb + clouds)) for a, b in zip(raw[c], seen))
        return [raw[0], (0.0, 0.0), raw[2]]
    win = inside if inside is not None else cv2.createHanningWindow((w, h), cv2.CV_32F)

    def detail(c: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(c)
        d = (cv2.GaussianBlur(c, (0, 0), 1.2) - cv2.GaussianBlur(c, (0, 0), 6.0)) * win
        return d / max(float(np.sqrt(np.mean(d * d))), 1e-12)

    g = detail(img[..., 1])
    sure = {}
    for c in (0, 2):
        (dx, dy), strength = cv2.phaseCorrelate(g, detail(img[..., c]))
        sure[c] = strength > 0.2 and abs(dx) < 0.05 * w and abs(dy) < 0.05 * h
        raw[c] = (dx, dy) if sure[c] else (0.0, 0.0)
    if not (sure[0] or sure[2]):
        return [(0.0, 0.0)] * 3
    took = taken if taken is not None and len(taken) == 3 else [(0.0, 0.0)] * 3
    whole = {c: (took[c][0] + raw[c][0], took[c][1] + raw[c][1]) for c in (0, 2)}
    # the one vector v with red = -v and blue = BLUE_OVER_RED * v that fits the whole shifts that are sure best
    if sure[0] and sure[2]:
        v = [(-whole[0][i] + BLUE_OVER_RED * whole[2][i]) / (1 + BLUE_OVER_RED ** 2) for i in (0, 1)]
    elif sure[0]:
        v = [-whole[0][0], -whole[0][1]]
    else:
        v = [whole[2][0] / BLUE_OVER_RED, whole[2][1] / BLUE_OVER_RED]
    rule = {0: (-v[0], -v[1]), 2: (BLUE_OVER_RED * v[0], BLUE_OVER_RED * v[1])}
    out = {c: tuple(raw[c][i] + (RULE if sure[c] else 1.0) * (rule[c][i] - whole[c][i]) for i in (0, 1)) for c in (0, 2)}
    for c in (0, 2):
        if not sure[c] and math.hypot(*out[c]) > 2.0 * math.hypot(*out[2 - c]) + 1.0:
            out[c] = (0.0, 0.0)  # (the stacker took out something that the air's rule does not explain: leave it)
    return [out[0], (0.0, 0.0), out[2]]


def _by_detail(img: np.ndarray, c: int, o, inside: np.ndarray) -> tuple[float, float] | None:
    """How far the clouds in colour `c` lie from those in green, px (x, y), from the pictures' slopes inside the disk `o`.
    None: they are too few, or not alike in the two colours."""
    from ..geometry.derotate import shift_between
    size = o.radius * math.sqrt(o.ratio)
    y, x = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    r = np.hypot(x - o.cx, y - o.cy) / size
    where = (r < 0.72) & (inside > 0.5)
    if where.sum() < 500:
        return None
    disk = np.clip((0.95 - r) / 0.1, 0, 1).astype(np.float32)
    fine = max(1.2, size / 90)

    def smooth(v: np.ndarray, sigma: float) -> np.ndarray:  # (without looking at the limb and beyond)
        return cv2.GaussianBlur(v * disk, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(disk, (0, 0), sigma), 1e-3)

    def detail(v: np.ndarray) -> np.ndarray:
        v = np.ascontiguousarray(v, np.float32)
        d = smooth(v, fine) / np.maximum(smooth(v, 6 * fine), 1e-6) - 1
        return (d / max(float(d[where].std()), 1e-9)).astype(np.float32)

    green, other = detail(img[..., 1]), detail(img[..., c])
    dx, dy = shift_between(green, other, where)
    if math.hypot(dx, dy) > 0.1 * o.radius:
        return None
    alike = np.corrcoef(green[where], shift_channel(other, dx, dy)[where])[0, 1]
    return (dx, dy) if alike > ALIKE else None


def shift_channel(c: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The picture moved by (-dx, -dy): what lay at (x + dx, y + dy) comes to (x, y)."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return c
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(c, m, (c.shape[1], c.shape[0]), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)

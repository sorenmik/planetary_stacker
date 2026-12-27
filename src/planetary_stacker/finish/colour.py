"""Colour: each object's own known colour as the aim of the balance, the colours laid exactly on each other, saturation.

**Why not "white is white".** A planet has no white in it, and "the average is grey" makes Jupiter grey-blue and Mars pale. But
the colour of each planet's whole disk is known from photometry: it is the sunlight it reflects, so its red : green : blue
is its reflectivity (geometric albedo) at those wavelengths, for a camera that shows sunlight as white. The balance is set so
that the light added up over the disk has that ratio. The camera's own colour response, the air's reddening near the horizon
and a wrong white balance in the capture program all drop out, since only the ratio counts.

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
* The Moon: Kieffer & Stone (2005, AJ 129, 2887), the ROLO model of the whole Moon's reflectance, evaluated at 7 degrees from
  full: 0.084 near 470 nm, 0.098 near 550 nm, 0.123 at 665 nm.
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
    "moon": (1.17, 1.0, 0.86),
    "sun": (1.0, 1.0, 1.0),
}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)  # how bright red, green and blue look (Rec. 709, linear light)


def disk_colour(obj: str | None) -> tuple[float, float, float] | None:
    return DISK_COLOUR.get((obj or "").strip().lower())


def balance(means: np.ndarray, obj: str | None) -> tuple[list[float], str]:
    """Factors for red, green and blue that give the object's light (means: its red, green, blue added up over the lit part,
    sky taken out) the object's known colour; and where the aim came from. The brightness stays about the same.
    An unknown object: the average becomes grey ("grey world"), the best guess without knowledge."""
    target = disk_colour(obj)
    source = "the object's known colour" if target else "the average is taken as grey"
    t = np.array(target or (1.0, 1.0, 1.0), np.float64)
    m = np.maximum(np.asarray(means, np.float64), 1e-12)
    f = t / m
    f = f / float(np.dot(f * m, LUMA) / np.dot(m, LUMA))  # the luminance of the disk stays
    return [float(v) for v in f], source


def saturate(img: np.ndarray, amount: float) -> np.ndarray:
    """Colours stronger (above 1) or weaker (0: grey), the brightness kept. Linear light in and out."""
    if img.ndim == 2 or abs(amount - 1.0) < 1e-6:
        return img
    if img.dtype != np.float32:
        lum = (img @ LUMA)[..., None]
        return np.maximum(lum + amount * (img - lum), 0.0)
    # each colour: amount * itself + (1 - amount) * the brightness
    m = (amount * np.eye(3) + (1.0 - amount) * np.asarray(LUMA, np.float64)[None, :]).astype(np.float32)
    return cv2.max(cv2.transform(img, m), 0.0)


# The air bends blue more than red: against green, blue moves one way and red the other, blue 1.22 times as far (the
# refractivity of air goes about as 1 / wavelength^2: 1/0.46^2 - 1/0.53^2 against 1/0.53^2 - 1/0.62^2).
BLUE_OVER_RED = 1.22
RULE = 0.1  # how far a colour that was measured is pulled to where the air's rule puts it


def channel_shifts(img: np.ndarray, inside: np.ndarray | None = None, outlines: list | None = None,
                   taken: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]:
    """How far red and blue still lie from green, px (x, y), for each colour (green: 0, 0). A stack usually has this taken
    out already; then the answer is near zero.

    outlines: the disk's outline found in each colour by itself (model.Outline, or None): the centres are compared, and each
    colour's disk is laid on the green one. A planet darkens towards the limb differently in each colour, which changes its
    size in that colour but not its centre. (Measured on real stacks: the centres are what the eye sees as coloured rims,
    and they do not always follow the air's rule below, as the stacking has moved the colours too.) A centre further off
    than a tenth of the radius is no shift but another shape in that colour: left alone.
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
    out = {}
    for c in (0, 2):
        pull = RULE if sure[c] else 1.0
        out[c] = tuple(raw[c][i] + pull * (rule[c][i] - whole[c][i]) for i in (0, 1))
        if not sure[c] and math.hypot(*out[c]) > 2.0 * math.hypot(*out[2 - c]) + 1.0:
            out[c] = (0.0, 0.0)  # (the stacker took out something that the air's rule does not explain: leave it)
    return [out[0], (0.0, 0.0), out[2]]


def shift_channel(c: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The picture moved by (-dx, -dy): what lay at (x + dx, y + dy) comes to (x, y)."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return c
    m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(c, m, (c.shape[1], c.shape[0]), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)

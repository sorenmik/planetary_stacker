"""The colour smear inside one colour channel, low in the sky, and how to take it out.

The air lifts blue light more than red (dispersion). Between the colour channels that shows as a shift, which the stacker and
`finish` take out. But every channel sees a range of wavelengths too, and inside it the same spreading is a blur in one
direction, along the line to the zenith: at 22 degrees of altitude about 1.5 arcsec in blue, 0.9 in green and 0.7 in red,
several times the finest detail of a 28 cm telescope.

The blur is a short line. Its direction is the direction of the shift between red and blue. Its length follows from that
shift for a colour camera (the air's dispersion fixes the ratio between the spread inside a channel and the shift between
channels, whatever the altitude), or from the altitude and the filter for a mono camera.

Measured on a simulated Jupiter at 22 degrees without a dispersion corrector (test bench, picture number): 58.0 as it is,
65.9 with the smear taken out, 69.5 for the same recording made without any dispersion. With the length wrong by 20 % or the
direction by 10 degrees it still gains 3 to 6 points; beyond that the blue channel gets worse than untouched.
It must be taken out before the stack is measured (limb, blur, the two halves): inside the sharpening filter it lost 2.7.
A smear several times longer than the finest detail cannot be undone: Mars in blue at 24 degrees gained 2.4 of 22 lost.

Refractive index of air: Filippenko 1982, "The importance of atmospheric differential refraction in spectrophotometry",
PASP 94, 715 (the formula of Edlen 1953 for dry air at sea level).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..model import Stack

# the wavelengths a channel sees, nm: between the half heights of a usual colour sensor or filter set
BANDS_NM = {"R": (585.0, 690.0), "G": (490.0, 575.0), "B": (420.0, 505.0), "L": (420.0, 690.0), "IR": (690.0, 820.0),
            "CH4": (881.0, 897.0), "Ha": (653.0, 659.0), "UV": (330.0, 390.0)}
ARCSEC = math.pi / 180 / 3600
# The line's length and evenness are known roughly, so nothing is made more than 1 / (2 * DOUBT) = 2 times stronger.
# Measured on the bench: 0.25 is best (65.9); 0.15 gives 62.4 and 0.4 gives 62.8.
DOUBT = 0.25
LEAST = 0.6  # px: a shorter smear is not worth touching the picture for
# From the altitude the length is only as good as the filter's listed band. Too long does harm, too short only helps less
# (a simulated Mars in blue at 24 degrees, 44.2 untouched: 46.6 with the true length, 46.5 with 0.8 of it, 38.4 with 1.2).
CAREFUL = 0.85
PAD = 32

Vector = tuple[float, float]


def air_index(nm: float) -> float:
    """Refractive index of air minus one, at sea level."""
    s2 = (1000.0 / nm) ** 2
    return (64.328 + 29498.1 / (146 - s2) + 255.4 / (41 - s2)) * 1e-6


def spread_arcsec(nm_from: float, nm_to: float, altitude_deg: float) -> float:
    """How far apart the air puts two wavelengths, arcsec along the line to the zenith (the shorter wave is the higher)."""
    return (air_index(nm_from) - air_index(nm_to)) * math.tan(math.radians(90.0 - altitude_deg)) / ARCSEC


def _mid(band: tuple[float, float]) -> float:
    return 0.5 * (band[0] + band[1])


def from_colour_shift(blue_minus_red: Vector, bands: dict | None = None) -> list[Vector]:
    """The smear of red, green and blue of a colour camera, px (x, y) each.

    blue_minus_red: where blue lies against red in the stack before the colours were laid on each other, px (x, y)."""
    bands = bands or BANDS_NM
    between = air_index(_mid(bands["B"])) - air_index(_mid(bands["R"]))
    out = []
    for name in ("R", "G", "B"):
        k = (air_index(bands[name][0]) - air_index(bands[name][1])) / between
        out.append((k * blue_minus_red[0], k * blue_minus_red[1]))
    return out


def from_altitude(altitude_deg: float, scale_arcsec: float, zenith_deg: float, filter_name: str = "L", left: float = 1.0,
                  bands: dict | None = None) -> Vector:
    """The smear of one channel, px (x, y; y down): from the object's altitude, the picture's scale, the direction to the
    zenith on the picture (degrees clockwise from up) and the filter. left: what a dispersion corrector left of it (1: there
    is none)."""
    lo, hi = (bands or BANDS_NM).get(filter_name, BANDS_NM["L"])
    length = left * spread_arcsec(lo, hi, altitude_deg) / scale_arcsec
    a = math.radians(zenith_deg)
    return length * math.sin(a), -length * math.cos(a)


def of_stack(stack: Stack, shifts: list[Vector] | None = None) -> list[Vector]:
    """The smear of each colour of a stack, px (x, y) of the stack's picture; (0, 0) where it is not known.

    A colour stack: from the shift between red and blue, which is what the stacker took out (stack.info["colour_shift_px"],
    px of the recording) plus what `finish` found left (shifts: of red, green and blue against green, px of the stack).
    A stack of one colour: from stack.meta "altitude_deg", "zenith_deg" (the direction to the zenith on the picture, degrees
    clockwise from up), "filter" (a name in BANDS_NM) and the scale, when all of them are known."""
    if stack.image.ndim == 3:
        took = stack.info.get("colour_shift_px") or {}
        red, blue = took.get("red") or (0.0, 0.0), took.get("blue") or (0.0, 0.0)
        k = float(stack.settings.enlarge or 1.0)
        left = shifts if shifts is not None and len(shifts) == 3 else [(0.0, 0.0)] * 3
        between = (k * (blue[0] - red[0]) + left[2][0] - left[0][0], k * (blue[1] - red[1]) + left[2][1] - left[0][1])
        return from_colour_shift(between)
    altitude, zenith = stack.meta.get_value("altitude_deg"), stack.meta.get_value("zenith_deg")
    scale, filter_name = stack.scale or stack.meta.get_value("scale"), stack.meta.get_value("filter")
    # (without the filter's name the length could be wrong by a factor of two, which does harm: then nothing is done)
    if altitude is None or zenith is None or not scale or filter_name not in BANDS_NM or not 3.0 < float(altitude) < 90.0:
        return [(0.0, 0.0)]
    return [from_altitude(float(altitude), float(scale), float(zenith), filter_name, left=CAREFUL)]


def otf(shape: tuple[int, int], vector: Vector) -> np.ndarray:
    """What an even smear along `vector` (px) leaves of each pattern: for numpy.fft.rfft2 of a picture of `shape`."""
    h, w = shape
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    return np.sinc(kx * vector[0] + ky * vector[1]).astype(np.float32)


def undo_gain(shape: tuple[int, int], vector: Vector, doubt: float | None = None) -> np.ndarray:
    """The filter that takes the smear out again as far as that can be done: 1 / otf where much is left, less where little
    is, nothing where the smear has wiped a pattern out. For numpy.fft.rfft2 of a picture of `shape`."""
    doubt = DOUBT if doubt is None else doubt
    d = otf(shape, vector)
    return (d / (d * d + doubt * doubt) * (1.0 + doubt * doubt)).astype(np.float32)  # (1 for the slow patterns)


def take_out(img: np.ndarray, vector: Vector, doubt: float | None = None) -> np.ndarray:
    """One colour (h, w) with its smear along `vector` (px) taken out; the picture itself when the smear is too short to
    matter. A linear filter: applied to both half stacks alike, they can still be compared."""
    if math.hypot(*vector) < LEAST:
        return img
    h, w = img.shape
    H, W = cv2.getOptimalDFTSize(h + 2 * PAD), cv2.getOptimalDFTSize(w + 2 * PAD)
    W += W % 2
    big = cv2.copyMakeBorder(np.asarray(img, np.float32), PAD, H - h - PAD, PAD, W - w - PAD, cv2.BORDER_REFLECT)
    out = np.fft.irfft2(np.fft.rfft2(big) * undo_gain((H, W), vector, doubt), s=(H, W))
    return out[PAD:PAD + h, PAD:PAD + w].astype(np.float32)

"""Checking our derotation against WinJUPOS on the same pictures (task E12).

WinJUPOS cannot be run from here: it is a Windows program worked by hand. This module prepares the comparison and measures
it once a person has done the WinJUPOS part. The steps:

1. `export_for_winjupos(stacks, folder)` writes every stack as a 16-bit PNG named the way WinJUPOS reads the time from
   ("2024-10-29-0621_6-jupiter.png": date, UT in hours and minutes, then the tenths of a minute), with a text file of what we
   measured on each: centre, radius, pole direction, the three central meridians and the tilt.
2. In WinJUPOS: Recording, Image measurement, open each PNG, press F11 for the automatic outline, save the measurement
   (.ims). Then Tools, De-rotation of images: add the .ims files, leave "LD value" at its default, compile, save as PNG.
   On the way, read off for each picture the central meridians (CM1, CM2, CM3) that WinJUPOS shows, and its outline's
   radius and "P" angle.
3. `compare_values(ours, theirs)` takes the numbers read off: the central meridians must agree to 0.1 degrees (that
   is 0.2 px at the middle of a disk 440 px across; WinJUPOS shows them to 0.1) and the outline to a pixel.
4. `compare_pictures(our_result, "winjupos.png")` lays the WinJUPOS picture over ours and gives numbers: how far the detail
   of one is shifted against the other, how alike the detail is, how the limb differs, and the noise of both.

What to expect, and what a difference means:

* A shift along the planet's rotation of more than about 0.3 px: the times or the central meridian differ. WinJUPOS takes
  the time from the file name as the middle of the recording; so do we (Stack.time).
* A shift along the axis, or detail alike in the middle but not toward the limbs: the outlines differ (centre, radius or
  pole direction). Ours is fitted with the blur and limb darkening in the model (fit.py); F11 follows the visible edge.
* The limb: WinJUPOS darkens it with one "LD value" for all pictures, we fit Minnaert's law to each stack and colour. A
  brighter or darker rim in the difference is expected; a seam or a doubled edge in either is a fault.
* Winds: we turn each latitude at its own measured speed, WinJUPOS only when it is given a drift profile. Turn ours with
  rotation="systems" to compare the two alike (winds.py). Over less than half an hour neither matters.

Nothing here has been run against a real WinJUPOS result yet: the task is prepared, not done.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..io.save import save_picture
from ..model import Stack
from .derotate import measure_detail, shift_between, view_of
from .limb import luminance
from .planet import PlanetView, as_datetime


def winjupos_name(time: float, body: str) -> str:
    """The file name WinJUPOS reads the time from: date and UT with tenths of a minute."""
    d = as_datetime(round(time / 6.0) * 6.0)  # to the nearest tenth of a minute
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}-{d.hour:02d}{d.minute:02d}_{d.second // 6}-{body}"


def our_values(stack: Stack, body=None) -> dict:
    """What WinJUPOS's image measurement should show for this stack, if both programs agree."""
    v = view_of(stack, body)
    cm = v.central_meridians()
    o = v.outline
    return {"time_utc": as_datetime(stack.time).isoformat(timespec="seconds"), "centre_x": o.cx, "centre_y": o.cy,
            "radius_px": o.radius,
            "polar_radius_px": o.radius * v.ratio, "pole_deg_clockwise_from_up": o.pole_deg, "mirrored": o.mirrored,
            "north_deg_clockwise_from_up": v.north_deg, "cm1": cm.get("I"), "cm2": cm.get("II"), "cm3": cm.get("III"),
            "tilt_deg": v.tilt, "pole_position_angle": v.bv.pole_pa, "phase_angle": v.phase_angle,
            "equatorial_diameter_arcsec": v.bv.diameter_arcsec, "arcsec_per_px": v.scale}


def export_for_winjupos(stacks: list[Stack], folder: str | Path, body=None) -> list[Path]:
    """Each stack as a 16-bit PNG with a WinJUPOS file name, and `our-values.json` beside them. Returns the files written.
    Existing files are not replaced."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written, values = [], {}
    for s in stacks:
        v = view_of(s, body)
        path = folder / (winjupos_name(s.time, v.body.key) + ".png")
        img = s.image - np.asarray(s.black, np.float32)
        top = float(np.percentile(img, 99.99)) or 1.0
        if not path.exists():
            written.append(save_picture(path, img * (0.9 / top)))
        values[path.name] = our_values(s, body)
    note = folder / "our-values.json"
    if not note.exists():
        note.write_text(json.dumps(values, indent=1), encoding="utf-8")
        written.append(note)
    return written


def compare_values(ours: dict, theirs: dict, radius_px: float | None = None) -> dict:
    """Our numbers against those read off WinJUPOS for one picture. theirs: any of "cm1", "cm2", "cm3" (degrees),
    "radius_px", "pole_deg_clockwise_from_up", "centre_x", "centre_y". Returns the differences (ours minus theirs), what
    each means in pixels at the middle of the disk, and `agree`."""
    out: dict = {}
    radius = radius_px or ours.get("radius_px") or 0.0
    ok = True
    for k in ("cm1", "cm2", "cm3", "pole_deg_clockwise_from_up"):
        if theirs.get(k) is not None and ours.get(k) is not None:
            d = (ours[k] - theirs[k] + 180.0) % 360.0 - 180.0
            out[k] = d
            out[k + "_px"] = math.radians(d) * radius
            ok = ok and abs(d) <= (0.15 if k.startswith("cm") else 1.0)
    for k in ("radius_px", "centre_x", "centre_y"):
        if theirs.get(k) is not None and ours.get(k) is not None:
            out[k] = ours[k] - theirs[k]
            ok = ok and abs(out[k]) <= max(1.0, 0.005 * radius)
    out["agree"] = bool(ok)
    return out


def compare_pictures(ours: Stack, theirs, body=None) -> dict:
    """Our derotated stack against a picture made by another program from the same stacks (a file name or an array, the same
    size and place as ours). Numbers, all on the luminance and with the other picture brought to our brightness:

    shift_along_px, shift_axis_px   how far their detail is from ours, along the rotation and along the axis
    detail_alike                    correlation of the fine detail inside the disk, 1 = the same
    detail_ratio                    how strong their fine detail is against ours (above 1: theirs is sharper, or noisier)
    limb_difference                 mean of (theirs - ours) / disk brightness in the outermost 7 % of the disk and just beyond
    rms_difference                  of the whole disk, as a part of the disk's brightness
    """
    if isinstance(theirs, (str, Path)):
        img = cv2.imdecode(np.fromfile(theirs, np.uint8), cv2.IMREAD_UNCHANGED)  # (imread fails at letters such as å)
        if img is None:
            raise ValueError(f"{theirs} could not be read as a picture.")
        img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
        theirs = img[..., 2::-1] if img.ndim == 3 else img
    a = luminance(ours.image).astype(np.float32) - float(np.mean(ours.black))
    b = luminance(np.asarray(theirs, np.float32))
    if a.shape != b.shape:
        raise ValueError(f"The pictures are not the same size: ours {a.shape[1]} x {a.shape[0]}, theirs {b.shape[1]} x {b.shape[0]}.")
    v: PlanetView = view_of(ours, body)
    xs, ys = v.grid(a.shape)
    rho = v.body_points(xs, ys)[2]
    inside, limb, disk = rho < 0.8, (rho > 0.93) & (rho < 1.05), rho < 1.05
    b = b - float(np.median(b[rho > 1.3])) if (rho > 1.3).any() else b
    level = float(np.median(a[inside]))
    b = b * (level / max(float(np.median(b[inside])), 1e-9))

    def fine(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 4.0)

    fa, fb = fine(a), fine(b)
    dx, dy = shift_between(fa, fb, inside)
    ax = v._axes
    x, y = fa[inside].astype(np.float64), fb[inside].astype(np.float64)
    return {"shift_along_px": float(dx * ax[0, 0] + dy * ax[1, 0]), "shift_axis_px": float(dx * ax[0, 1] + dy * ax[1, 1]),
            "detail_alike": float(np.corrcoef(x, y)[0, 1]),
            "detail_ratio": float(math.sqrt((y * y).mean() / max((x * x).mean(), 1e-30))),
            "limb_difference": float((b - a)[limb].mean() / level),
            "rms_difference": float(math.sqrt(((b - a)[disk] ** 2).mean()) / level),
            "our_detail": measure_detail(ours.half_a, ours.half_b, v, ours.black).period_px}

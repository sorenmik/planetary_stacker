"""Is the telescope in collimation? How far out is it, and in which direction?

Three kinds of recordings can tell (what is measured on them, and why that does not hang on the seeing: optics.py):

1. **A star out of focus**: the best. A minute of a bright star, out of focus until it is a ring with a clear shadow in its
   middle. All frames are laid on each other by their light, and the ring is fitted.
2. **A star in focus**, not over-exposed. Its frames are added up on a finer grid, also with the middle of all their light on each
   other: that is the picture which the model of the air (optics.py) is about. Laid on each other by their brightest speck, as one
   would for a sharp picture, 50 nm of coma came out as 9 to 54.
3. **A moon beside the planet**, in any recording that has one. As a star, but with the moon's own disk, whose size is known, and laid
   on each other by its shape: the planet's glow does not let one take the middle of the light. So its coma comes out 10 to 20 % low.
   Only a moon that is small for the telescope will do: a large one shows its dark plains and its night side, and those are
   lopsided too. Ganymede in a 280 mm telescope looked like 26 nm of coma where Europa, in the same frames, had 4 to 10; with
   Ganymede's real face put into the fit, 3 nm were left.

The recording is cut into four parts, each is measured by itself, and how far they differ says how sure the answer is. What
was found on made-up recordings is added to that (SURE_*)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import cv2
import numpy as np

from ..io.recording import Recording
from ..jobs import Job
from . import optics
from .frames import Some, Source, each_frame

MOST_FRAMES = 1600  # evenly spread over the recording; more bring nothing
FEWEST_FRAMES = 40
PARTS = 4
MOON_SECONDS = 180.0  # of a longer recording only so much is looked at for a moon: it moves on
LARGEST_MOON = 3.1  # wavelengths over the aperture: on a larger one its markings look like coma (up to 10 nm at this size, 30 at 3.8)
RING_LEAST = 12.0  # wavelengths over the aperture: a ring with a smaller radius is no clear ring yet
OVER = 0.97  # of full scale
# of the diameter: the obstruction when nobody says it, and how far it may be from that. A ring shows its own. A star in focus and a
# moon are fitted with all three then, and what that changes is added to how unsure the answer is: Europa in a real recording gave 12 to
# 18 nm with 0.2 to 0.4, but 55 with none
USUAL_SHADOW, OTHER_SHADOWS = 0.30, (0.20, 0.40)
# of what was found on made-up recordings, nm and as a part of the coma: what the answer can be off by, beside chance
SURE_RING, SURE_STAR, SURE_MOON = (3.0, 0.08), (5.0, 0.15), (6.0, 0.20)
WORST_FIT = 0.07  # of the brightest place: a star or moon that the model fits worse than this is something else
WORST_RING = 0.12  # the same for a ring. (0.03 on our waves, 0.06 to 0.08 on the imager's simulated ring, which is drawn with rays)
OVAL = 0.11  # of the ring's radius: with a side cut off so far that its edge is more oval, the coma was wrong (35 nm for none)
# nm of coma, rms: up to here it is ...
GOOD, SLIGHT, OUT = 20.0, 40.0, 80.0
LIGHT = {"L": (550.0, 220.0), "R": (620.0, 90.0), "G": (530.0, 80.0), "B": (460.0, 80.0), "IR": (800.0, 200.0),
         "CH4": (889.0, 18.0), "Ha": (656.0, 5.0), "UV": (360.0, 60.0)}  # the filter's middle and width, nm


class CannotTell(ValueError):
    """The recording does not say it: the reason, for the user."""


class Missing(CannotTell):
    """Something about the telescope has to be typed in first. `what`: "aperture_mm" | "scale" | "object"."""

    def __init__(self, what: str, text: str) -> None:
        super().__init__(text)
        self.what = what


@dataclass
class Collimation:
    """The answer. Directions: degrees on the picture, 0 to the right, 90 down."""

    kind: str  # "ring" | "star" | "moon"
    name: str  # "Europa", or "the star"
    coma_nm: float
    coma_deg: float  # where the tail points
    trefoil_nm: float
    trefoil_deg: float
    unsure_nm: float  # the coma may be off by so much
    parts: list = field(default_factory=list)  # the coma of each part: [x, y] nm
    frames: int = 0
    aperture_mm: float = 0.0
    scale: float = 0.0  # arcsec per px of the recording
    light: np.ndarray | None = None  # the average picture that was measured, 0..1
    step: float = 1.0  # px of the recording for a px of `light`
    ring: optics.Ring | None = None  # on `light`
    notes: list = field(default_factory=list)

    @property
    def grade(self) -> str:
        """"good" | "slight" | "out" | "far out" | "unsure" (the answer is no better than a guess)."""
        if self.unsure_nm > max(GOOD, 0.6 * self.coma_nm):
            return "unsure"
        return "good" if self.coma_nm < GOOD else "slight" if self.coma_nm < SLIGHT else "out" if self.coma_nm < OUT else "far out"

    @property
    def lost(self) -> float:
        """The part of the light that coma takes out of the sharpest point, 0..1 (Marechal; green light)."""
        return 1.0 - math.exp(-(2 * math.pi * self.coma_nm / 540.0) ** 2)

    def to_json(self) -> dict:
        return {"kind": self.kind, "name": self.name, "grade": self.grade, "coma_nm": round(self.coma_nm, 1),
                "coma_deg": round(self.coma_deg, 1), "unsure_nm": round(self.unsure_nm, 1),
                "trefoil_nm": round(self.trefoil_nm, 1), "trefoil_deg": round(self.trefoil_deg, 1), "lost": round(self.lost, 3),
                "parts": [[round(float(v), 1) for v in p] for p in self.parts], "frames": self.frames,
                "aperture_mm": self.aperture_mm, "scale": round(self.scale, 5), "notes": list(self.notes)}


# ----------------------------------------------------------------------------------------------------------------- in words
SIDES = ("right", "lower right", "bottom", "lower left", "left", "upper left", "top", "upper right")


def side(deg: float) -> str:
    """The direction on the picture in words."""
    return SIDES[int(round((deg % 360.0) / 45.0)) % 8]


def told(c: Collimation) -> list[str]:
    """The answer in a few sentences: the first says it all, the last says what to do."""
    much = f"{c.coma_nm:.0f} nm of coma, give or take {c.unsure_nm:.0f}"
    on = {"ring": "the ring of a star out of focus", "star": "a star in focus", "moon": f"{c.name} beside the planet"}[c.kind]
    if c.grade == "unsure":
        return [f"This recording cannot tell well: {much}.",
                f"Measured on {on}, {c.frames} frames. The parts of the recording do not agree well enough.",
                "Record a bright star out of focus for a minute: that says it best."]
    out = [{"good": f"In collimation: {much}.", "slight": f"A little out of collimation: {much}.",
            "out": f"Out of collimation: {much}.", "far out": f"Far out of collimation: {much}."}[c.grade],
           f"Measured on {on}, {c.frames} frames."]
    if c.trefoil_nm > max(GOOD, 2 * c.unsure_nm):
        out.append(f"There is also {c.trefoil_nm:.0f} nm of trefoil (light with three corners). Collimating does not take that out: a "
                   "mirror is squeezed somewhere, or had not cooled down yet.")
    if c.grade == "good":
        out.append("Nothing to do: a picture gains nothing from collimating better.")
        return out
    tail, other = side(c.coma_deg), side(c.coma_deg + 180)
    seen = f"The ring is broad at the {tail} and narrow at the {other}" if c.kind == "ring" else f"The light has a tail to the {tail}"
    out.append(f"{seen}. That takes {100 * c.lost:.0f} % of the light out of the sharpest point"
               + (", which is hard to see in a picture." if c.grade == "slight" else "."))
    out.append(f"What to do: with a star in the middle of this same picture, move it to the {other} with the mount, then bring it "
               "back to the middle with the collimation screws. Small turns; then record and check again.")
    return out


# ----------------------------------------------------------------------------------------------------------------- the check
def check(rec: Recording, job: Job | None = None, *, aperture_mm: float | None = None, obstruction: float | None = None,
          scale: float | None = None, body: str | None = None) -> Collimation:
    """aperture_mm, obstruction (of the diameter), scale (arcsec per px of the recording), body (a planet of bodies.catalog, or
    "star"): what was typed in; None: what the recording says. Raises CannotTell with a plain reason, Missing when something has to be
    typed in."""
    job = job or Job()
    m = rec.meta
    given = SimpleNamespace(
        aperture=float(aperture_mm or m.get_value("aperture_mm") or 0.0) * 1e-3,
        obstruction=obstruction if obstruction is not None else m.get_value("obstruction"),
        scale=float(scale or m.get_value("scale") or 0.0), body=body or m.get_value("object"),
        light=LIGHT["G"] if rec.bayer or rec.colour else LIGHT.get(m.get_value("filter") or "L", LIGHT["L"]))
    given.known, given.doubt = given.obstruction is not None, 0.0
    given.obstruction = float(np.clip(given.obstruction, 0.0, 0.7)) if given.known else USUAL_SHADOW
    if not given.aperture:
        raise Missing("aperture_mm", "The recording does not say how large the telescope is. Type in its aperture.")
    if rec.n < FEWEST_FRAMES:
        raise CannotTell(f"There are only {rec.n} frames: at least {FEWEST_FRAMES} are needed, better 1,000.")
    chosen = np.unique(np.linspace(0, rec.n - 1, min(rec.n, MOST_FRAMES)).astype(np.int64))
    from planetary_imager.bodies.catalog import BODIES
    if given.body in BODIES:
        if given.body in ("moon", "sun"):
            raise CannotTell(f"The {BODIES[given.body].name} is too large for this. Record a bright star out of focus.")
        return _by_moon(rec, chosen, given, job)
    return _by_star(rec, chosen, given, job)


# ------------------------------------------------------------------------------------------------------------------ a star
def _by_star(rec: Recording, chosen: np.ndarray, given: SimpleNamespace, job: Job) -> Collimation:
    if not given.scale:
        raise Missing("scale", "The recording does not say how large a pixel is on the sky. Type in the image scale.")
    src = Source(rec)
    wide = 206265.0 * given.light[0] * 1e-9 / given.aperture / given.scale  # wavelength over aperture, px

    small = max(1, min(rec.width, rec.height) // 256)
    gap = 2 * int(round(0.04 * min(rec.width, rec.height) / small)) + 1
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))

    def place(i: int) -> tuple | None:
        """About where the star is and how large. In one frame a star out of focus is a heap of bright grains: they are joined."""
        lum = cv2.medianBlur(np.ascontiguousarray(src.luma(src.frame(int(i))), np.float32), 3)  # (no hot pixels)
        lum = cv2.GaussianBlur(cv2.resize(lum, None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA) if small > 1 else lum,
                               (0, 0), 1.0)
        low, sky = np.percentile(lum[::2, ::2], (2.5, 20))  # (a large ring may cover more than half of the picture)
        top = float(lum.max() - sky)
        if top < 12 * float(sky - low) or top <= 0:
            return None
        light = np.where(lum - sky > max(0.1 * top, 5 * float(sky - low)), lum - sky, 0.0)
        _, labels = cv2.connectedComponents(cv2.dilate((light > 0).astype(np.uint8), near), connectivity=8)
        light = np.where(labels == 1 + int(np.argmax(np.bincount(labels.ravel(), light.ravel())[1:])), light, 0.0)
        across, down = np.nonzero(light.any(0))[0], np.nonzero(light.any(1))[0]
        if across[0] == 0 or down[0] == 0 or across[-1] == lum.shape[1] - 1 or down[-1] == lum.shape[0] - 1:
            return None  # (cut off)
        total = float(light.sum())
        x = float((light.sum(0) * np.arange(light.shape[1])).sum()) / total
        y = float((light.sum(1) * np.arange(light.shape[0])).sum()) / total
        raw = rec.raw(int(i))[down[0] * small:(down[-1] + 1) * small, across[0] * small:(across[-1] + 1) * small]
        return (int(i), (x + 0.5) * small - 0.5, (y + 0.5) * small - 0.5,
                max(np.ptp(across), np.ptp(down)) * small / 2 + small / 2, float(raw.max()) / rec.full)

    found = [p for p in each_frame(chosen, place, job.part(0.0, 0.35), "Looking for the star") if p is not None]
    if len(found) < max(FEWEST_FRAMES, 0.3 * len(chosen)):
        raise CannotTell("No star was found that stands whole and by itself in the picture.")
    at = np.array(found)
    size = float(np.median(at[:, 3]))
    at = at[np.abs(at[:, 3] - size) < 0.5 * size + 2]  # (a cloud, an aeroplane)
    if size * given.scale > 90 or 2 * size > 0.9 * min(rec.width, rec.height):
        raise Missing("object", "This is too large for a star. If it is a planet with a moon beside it, say which planet.")
    notes = []
    over = float((at[:, 4] > OVER).mean())
    if over > 0.2:
        notes.append("The star is over-exposed: record it with a shorter exposure or less gain")
    reach = int(math.ceil(1.6 * size + 8 + 2 * wide))
    sums, counts = _added(src, at, size, reach, job.part(0.35, 0.7))
    whole = sums.sum(0) / counts.sum()
    ring = optics.find_ring(whole)
    if ring is not None and ring.radius > RING_LEAST * wide:
        return _ring(ring, sums, counts, given, notes, job.part(0.7, 1.0))
    if ring is not None or size > 9 * wide + 2.5 / given.scale:
        text = ("The star is neither in focus nor far enough out of it. Turn the focuser until it is a ring with a clear shadow in its "
                f"middle, at least {2 * RING_LEAST * wide:.0f} pixels wide. (A refractor has no shadow: focus the star.)")
        raise CannotTell(text) if given.body else Missing("object", f"{text} If it is a planet with a moon beside it, say which planet.")
    if over > 0.2:
        raise CannotTell("The star is over-exposed. Record it with a shorter exposure or less gain, or out of focus.")
    pieces = _pieces(src, at[:, 0].astype(int), at[:, 1:3], min(reach, 40), job.part(0.7, 0.8))
    e, parts, unsure, light, step, frames = _spot(pieces, given, 0.0, 1e9, SURE_STAR, job.part(0.8, 1.0), laid=True)
    return _answer("star", "the star", e, parts, unsure, frames, given, light, step, None, notes)


def _added(src: Source, at: np.ndarray, size: float, reach: int, job: Job) -> tuple[np.ndarray, np.ndarray]:
    """The frames added up with the middle of the star's light on their middle, in four parts one after the other. Green, or the
    one colour. at: (frame, x, y, ...), changed to the places found here; size: the star's radius, px."""
    n = 2 * reach + 1
    part_of = np.minimum(np.arange(len(at)) * PARTS // len(at), PARTS - 1)
    wide = 1.3 * size + 4
    yy, xx = np.mgrid[:src.height, :src.width].astype(np.float32)

    def some(js: np.ndarray) -> tuple:
        s = np.zeros((n, n), np.float64)
        for j in js:
            pic = src.planes(src.frame(int(at[j, 0])))
            pic = np.asarray(np.ascontiguousarray(pic[..., 1]) if pic.ndim == 3 else pic, np.float32)
            x, y = at[j, 1:3]
            for _ in range(3):  # (all of its light counts, the faint too: that is where the slope of the wave sends it on average)
                far = np.hypot(xx - x, yy - y)
                on = far < wide
                sky = float(np.median(pic[~on][::3])) if (~on).sum() > 300 else float(np.percentile(pic, 2))
                light = (pic - sky) * on
                total = float(light.sum())
                if total <= 0:
                    break
                x, y = float((light * xx).sum()) / total, float((light * yy).sum()) / total
            at[j, 1:3] = x, y
            a = np.array([[1.0, 0, x - reach], [0, 1.0, y - reach]])
            s += cv2.warpAffine(pic, a, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=sky) - sky
        return int(part_of[js[0]]), s, len(js)

    sums, counts = np.zeros((PARTS, n, n)), np.zeros(PARTS)
    work = [g for k in range(PARTS) for g in np.array_split(np.nonzero(part_of == k)[0], 6) if len(g)]
    for k, s, m in each_frame(work, some, job, "Adding up the star"):
        sums[k] += s
        counts[k] += m
    return sums, counts


def _ring(ring: optics.Ring, sums: np.ndarray, counts: np.ndarray, given: SimpleNamespace, notes: list, job: Job) -> Collimation:
    job.step(0.0, "Measuring the ring")
    if math.hypot(*ring.oval) > OVAL * ring.radius:
        raise CannotTell("The ring is not round. Something covers a part of the telescope's opening: a tree, a roof or the dew cap?")
    whole = sums.sum(0) / counts.sum()
    try:
        e, fitted, numbers = optics.from_ring(whole, ring, given.aperture, given.scale, *given.light)
    except ValueError as why:
        raise CannotTell(f"{why}. Turn the focuser back until the ring is half as wide.") from None
    if e.misfit > WORST_RING:
        raise CannotTell("The ring is not clear enough to measure. Is something in front of the telescope, or is dew on it?")
    parts = []
    for k in range(PARTS):
        job.step(0.4 + 0.15 * k)
        parts.append(optics.from_ring(sums[k] / counts[k], ring, given.aperture, given.scale, *given.light, start=numbers)[0].coma)
    if given.known and abs(fitted.inner / fitted.radius - given.obstruction) > 0.12:
        notes.append(f"The shadow is {100 * fitted.inner / fitted.radius:.0f} % of the ring's width, but the telescope's obstruction is "
                     f"written as {100 * given.obstruction:.0f} %")
    top = float(whole.max())
    return _answer("ring", "the star", e, parts, _unsure(e.coma_nm, parts, SURE_RING), int(counts.sum()), given,
                   np.clip(whole / top, 0, 1).astype(np.float32), 1.0, fitted, notes)


# ------------------------------------------------------------------------------------------------- a moon beside the planet
def _by_moon(rec: Recording, chosen: np.ndarray, given: SimpleNamespace, job: Job) -> Collimation:
    from ..geometry.derotate import view_of
    from ..geometry.moons import find_on_picture, moons_at
    from ..model import StackSettings
    from ..pipeline import place
    from .analyse import analyse
    from .stacker import stack_recording
    star = "Record a bright star out of focus instead: that says it best."
    if rec.times is not None and float(rec.times[-1] - rec.times[0]) > MOON_SECONDS:
        t = np.asarray(rec.times, np.float64)
        near = np.nonzero(np.abs(t - 0.5 * (t[0] + t[-1])) <= MOON_SECONDS / 2)[0]
        if len(near) >= FEWEST_FRAMES:
            chosen = near[np.unique(np.linspace(0, len(near) - 1, min(len(near), MOST_FRAMES)).astype(np.int64))]
    some = Some(rec, chosen)
    settings = StackSettings(percent=50.0, surface=False, same_frames=True, derotate="off")
    a = analyse(some, settings, job.part(0.0, 0.4))
    stack = stack_recording(some, settings, job.part(0.4, 0.75), analysis=a)
    stack.meta.put("object", given.body, "typed in")
    told_ = place(stack)
    try:
        view = view_of(stack)
    except ValueError:
        raise CannotTell(f"{told_[-1] if told_ else 'The planet could not be measured'}. {star}") from None
    given.scale = float(stack.scale or given.scale)
    lum = stack.image.mean(axis=2) if stack.image.ndim == 3 else stack.image
    h, w = lum.shape
    wide = 206265.0 * given.light[0] * 1e-9 / given.aperture / given.scale  # wavelength over aperture, px
    beside = [m for m in moons_at(view) if m.kind == "moon" and m.visible and not m.on_disk and 8 < m.x < w - 9 and 8 < m.y < h - 9]
    there = [(f, m) for m in beside if (f := find_on_picture(lum, m, view, max(1.0, 0.6 * wide))[0]) is not None]
    if not there:
        raise CannotTell(f"No moon stands clear beside the planet in this recording. {star}")
    small = [f for f, _ in there if 2 * f.radius <= LARGEST_MOON * wide]
    if not small:
        names = " and ".join(f.name for f, _ in there)
        raise CannotTell(f"{names} {'is' if len(there) == 1 else 'are'} too large for this telescope: the dark and bright places on a large "
                         f"moon look like coma. {star}")
    good = np.nonzero(a.good)[0]
    ox, oy = a.offsets()
    src = Source(some)
    best = None
    for k, f in enumerate(small):
        part = job.part(0.75 + 0.25 * k / len(small), 0.75 + 0.25 * (k + 1) / len(small))
        gap = math.hypot(f.x - view.outline.cx, f.y - view.outline.cy) - view.outline.radius
        others = [math.hypot(f.x - g.x, f.y - g.y) - g.radius for g, _ in there if g is not f]
        room = min([gap, f.x, f.y, w - 1 - f.x, h - 1 - f.y, *others])
        if room < f.radius + 3 * wide:
            continue
        start = np.stack([f.x + ox[good], f.y + oy[good]], 1)
        pieces = _pieces(src, good, start, int(min(40, room, 3 * f.radius + 5 * wide + 8)), part.part(0.0, 0.5), look=True)
        try:
            e, parts, unsure, light, step, frames = _spot(pieces, given, f.radius, 0.7 * room, SURE_MOON, part.part(0.5, 1.0))
        except CannotTell:
            continue
        marks = 10.0 * min(1.0, (2 * f.radius / wide / LARGEST_MOON) ** 3)
        c = _answer("moon", f.name, e, parts, math.hypot(unsure, marks), frames, given, light, step, None, [])
        if best is None or c.unsure_nm < best.unsure_nm:
            best = c
    if best is None:
        raise CannotTell(f"The moon beside the planet is too faint, or too near to its light. {star}")
    return best


# --------------------------------------------------------------------------------- the average picture of a small bright spot
@dataclass
class _Pieces:
    """The pixels of one colour round the spot, of every frame."""

    data: np.ndarray  # (frames, pixels)
    px: np.ndarray  # where these pixels are in their piece
    py: np.ndarray
    at: np.ndarray  # (frames, 2): the spot's place in the piece
    reach: int


def _pieces(src: Source, frames: np.ndarray, start: np.ndarray, reach: int, job: Job, look: bool = False) -> _Pieces:
    """start: (frames, 2), where the spot is in the frame, x and y. look: it is only about there, and is looked for."""
    n = 2 * reach + 2
    x0, y0 = ((np.round(start[:, c] - reach) // 2 * 2).astype(np.int64) for c in (0, 1))  # (even: the colours stay in their places)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + n <= src.width) & (y0 + n <= src.height)
    if ok.sum() < FEWEST_FRAMES:
        raise CannotTell("The spot stands too near to the edge of the picture.")
    frames, start, x0, y0 = frames[ok], start[ok], x0[ok], y0[ok]
    yy, xx = np.mgrid[:n, :n]
    if src.bayer:
        from .frames import cfa_colours
        green = cfa_colours(src.bayer)[yy % 2, xx % 2] == 1
    else:
        green = np.ones((n, n), bool)
    px, py = xx[green], yy[green]
    data = np.empty((len(frames), len(px)), np.float32)
    at = start - np.stack([x0, y0], 1)

    def one(j: int) -> None:
        f = src.part(int(frames[j]), int(x0[j]), int(y0[j]), int(x0[j]) + n, int(y0[j]) + n)
        a = src.as_float(f)
        if look:
            lum = cv2.GaussianBlur(src.luma(np.ascontiguousarray(f)), (0, 0), 1.6)
            far = np.hypot(xx - at[j, 0], yy - at[j, 1])
            k = int(np.argmax(np.where(far < 0.45 * reach, lum, -1)))
            at[j] = k % n, k // n
        data[j] = (a[..., 1] if a.ndim == 3 else a)[green]

    for _ in each_frame(range(len(frames)), one, job, "Reading the frames"):
        pass
    return _Pieces(data, px, py, at.astype(np.float64), reach)


def _grid(p: _Pieces, at: np.ndarray, height: np.ndarray, sky: np.ndarray, half: float, fine: int, some=slice(None)) -> np.ndarray:
    """The frames `some` added up on a grid of `fine` places to a pixel, `half` px to each side, the spot in its middle: each pixel
    a small Gaussian."""
    n = 2 * int(round(half * fine)) + 1
    u = np.round((p.px[None] - at[some, 0, None]) * fine).astype(np.int64) + n // 2
    v = np.round((p.py[None] - at[some, 1, None]) * fine).astype(np.int64) + n // 2
    on = (u >= 0) & (v >= 0) & (u < n) & (v < n)
    where = (v * n + u)[on]
    y = ((p.data[some] - sky[some, None]) * height[some, None])[on]
    g = np.broadcast_to((height[some] ** 2)[:, None], on.shape)[on]
    num = np.bincount(where, y, n * n).reshape(n, n)
    den = np.bincount(where, g, n * n).reshape(n, n)
    s = optics.SPREAD * fine
    return cv2.GaussianBlur(num, (0, 0), s) / np.maximum(cv2.GaussianBlur(den, (0, 0), s), 1e-9 * max(den.max(), 1e-12))


def _laid(p: _Pieces, half: float, fine: int, rounds: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every frame laid on the average of all, by least squares: (the spot's places, how bright it is in each frame, the sky, which
    frames count)."""
    at = p.at.copy()
    m = len(at)
    sky = np.median(p.data, axis=1)
    height = np.ones(m)
    n = 2 * int(round(half * fine)) + 1
    axis = (np.arange(n) - n // 2) / fine
    good = np.ones(m, bool)
    for r in range(rounds):
        t = _grid(p, at, np.where(good, height, 0.0), sky, half, fine)
        top = float(t.max())
        w = np.clip(t - 0.3 * top, 0, None)
        middle = np.array([(w.sum(0) * axis).sum(), (w.sum(1) * axis).sum()]) / max(w.sum(), 1e-12)
        if r < 2:  # (then its place is kept: everything is fitted against it)
            at += middle
            t = _grid(p, at, np.where(good, height, 0.0), sky, half, fine)
        soft = cv2.GaussianBlur(t, (0, 0), 0.5 * fine).astype(np.float32)
        gy, gx = (g.astype(np.float32) * fine for g in np.gradient(soft))
        for _ in range(2):
            u = ((p.px[None] - at[:, :1]) * fine + n // 2).astype(np.float32)
            v = ((p.py[None] - at[:, 1:]) * fine + n // 2).astype(np.float32)
            on = np.hypot(u - n // 2, v - n // 2) < (half - 1.5) * fine
            b, bx, by = (cv2.remap(q, u, v, cv2.INTER_LINEAR) * on for q in (soft, gx, gy))
            a = np.stack([b, on.astype(np.float32), -height[:, None] * bx, -height[:, None] * by], 2).astype(np.float64)
            ata = np.einsum("mpi,mpj->mij", a, a) + 1e-9 * np.eye(4)
            s = np.linalg.solve(ata, np.einsum("mpi,mp->mi", a, p.data * on)[..., None])[..., 0]
            height, sky = np.maximum(s[:, 0], 0.02), s[:, 1]
            at += np.clip(s[:, 2:], -1.0, 1.0)
        usual = float(np.median(height))
        good = (height > 0.4 * usual) & (height < 2.5 * usual) & (np.hypot(*(at - p.at).T) < 0.5 * p.reach)
    return at, height, sky, good


def _spot(p: _Pieces, given: SimpleNamespace, radius: float, most: float, sure: tuple, job: Job, laid: bool = False) -> tuple:
    """(errors, the coma of each part, how unsure, the average picture, its step, how many frames). laid: the places in `p` are the
    middle of all the light already."""
    job.step(0.0, "Laying the frames on each other")
    first = _grid(p, p.at, np.ones(len(p.at)), np.median(p.data, axis=1), p.reach - 1, 2)
    first = cv2.GaussianBlur(first, (0, 0), 1.0)
    level = float(np.median(first))
    broad = math.sqrt(float((first > level + 0.5 * (first.max() - level)).sum()) / math.pi) / 2  # px: half its width
    half = float(np.clip(2.4 * broad + 3, 7, min(p.reach - 2, most)))
    fine = int(np.clip(round(14 / broad), 1, 4)) if broad > 0 else 4
    if laid:
        far = np.hypot(p.px[None] - p.at[:, :1], p.py[None] - p.at[:, 1:]) > p.reach - 4
        sky = np.array([float(np.median(d[f])) for d, f in zip(p.data, far)])
        at, height, good = p.at, np.ones(len(p.at)), np.ones(len(p.at), bool)
    else:
        at, height, sky, good = _laid(p, half, fine)
    if good.sum() < FEWEST_FRAMES:
        raise CannotTell("The frames could not be laid on each other: the star is too faint, or it moves too much.")
    job.step(0.5, "Measuring its light")
    opening = optics.Opening(given.aperture, given.obstruction, given.light[0], given.scale)
    numbers = np.nonzero(good)[0]

    def fitted(some: np.ndarray) -> tuple[optics.Errors, np.ndarray]:
        t = _grid(p, at, height, sky, half, fine, some)
        t = t / t.max()
        return optics.from_spot(t, 1 / fine, opening, radius), t

    e, light = fitted(numbers)
    given.doubt = 0.0 if given.known else max(math.dist(e.coma, optics.from_spot(light, 1 / fine, optics.Opening(
        given.aperture, o, given.light[0], given.scale), radius).coma) for o in OTHER_SHADOWS)
    if e.misfit > WORST_FIT:
        raise CannotTell("The light does not look like that of a star in focus. Focus it, or turn the focuser until it is a clear ring.")
    parts = []
    for k, some in enumerate(np.array_split(numbers, PARTS)):
        job.step(0.6 + 0.1 * k)
        parts.append(fitted(some)[0].coma)
    unsure = math.hypot(_unsure(e.coma_nm, parts, sure), given.doubt)
    return e, parts, unsure, np.clip(light, 0, 1).astype(np.float32), 1 / fine, len(numbers)


def _unsure(coma_nm: float, parts: list, sure: tuple[float, float]) -> float:
    v = np.array(parts, np.float64)
    off = v - v.mean(0)
    chance = math.sqrt(float((off ** 2).sum()) / (len(v) * (len(v) - 1)))
    return math.sqrt(chance ** 2 + sure[0] ** 2 + (sure[1] * coma_nm) ** 2)


def _answer(kind: str, name: str, e: optics.Errors, parts: list, unsure: float, frames: int, given: SimpleNamespace, light: np.ndarray,
            step: float, ring: optics.Ring | None, notes: list) -> Collimation:
    if kind != "ring" and given.doubt > 5:
        notes.append("The telescope's obstruction is not known: type it in, and the answer gets surer")
    return Collimation(kind, name, e.coma_nm, e.coma_deg, e.trefoil_nm, e.trefoil_deg, unsure, [list(p) for p in parts], frames,
                       given.aperture * 1000, given.scale, light, step, ring if ring is None else replace(ring), notes)

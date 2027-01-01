"""How close a stack or a finished picture comes to the truth.

    truth = Truth.load("out/bench/jupiter-good/2026-12-20-0330_4-Jupiter.ser")
    s = score(stack, truth)          # a model.Stack, a model.Picture, an array, or the file name of a TIFF or PNG
    print(s.table()); s.number; s.to_json()
    print(compare({"before": s1, "after": s2}))

The result is first laid on the truth: shift, turn, size (and mirroring, for files of other programs) are found; then the
brightness is fitted, for finished pictures with a gamma. What is left is the difference that counts:

* **likeness** (-1..1) at each size of detail: the correlation of the Fourier rings of both pictures inside the disk (van Heel
  1982). It asks only whether the detail is right, not how strong it is. **contrast**: how strong it is (1 = as in reality).
  **error**: what is wrong in all, against the detail that is there (0 = perfect, 1 = as good as a blank).
* **number**, 0..100, the one to look at. For a stack: how much of the detail a perfect sharpening could still get out of it
  (likeness squared, averaged over the sizes from the telescope's limit to eight times that). For a finished picture: how much
  of the detail is there with the right strength (1 - error, over the same sizes).
* **detail_arcsec**: the finest size where the likeness is above 0.5.
* **strength**: how strong the fine detail is, 1.4 to 4 times the telescope's limit; 1 = as in reality, 0.8 is usual after
  sharpening. **rims**: light beside the bright side of edges on the disk and dark beside their dark side that are not there in
  truth, % of the disk's brightness. The number hardly sees a picture that is sharpened too much; these two do.
* **noise** (only for our own pictures, by `run.noise_left`): the noise after sharpening, % of the brightness. Of two ways to
  sharpen, the one with more noise has not won by its number alone.
* **ring_in, ring_out**: too much light just inside the limb; light that rises again outside of it. In % of the disk's
  brightness.
* **seam**: the largest straight step in the difference, %, and `seam_sure`: how far it stands above the other places (over
  SEAM: a seam). In a finished picture a sharpened hard edge (a sunspot's, the limb's) can look like one: look at it.
* **invented**: structure that is not in the truth, % of the disk, of the sizes one to eight times the limit; noise included. On
  `empty-disk` it is all there is to say, and `number` is None.
* **noise_disk, noise_sky**: %, of the pixels of the result itself.
* **position**, and `position_map`: how far places of the picture are shifted against the truth (arcsec rms, on the inner 80 %
  of the disk).
* **colour_shift**: red and blue against green, arcsec.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..model import Outline, Picture, Stack

LIMIT = 0.5  # of the likeness
RIMS_AT = (0.6, 2.5)  # telescope's limits beside an edge: there the rims are looked for
SEAM = 6.5  # of seam_sure; clean stacks have 3 to 6, a step of 1 % over a smooth disk has 6 to 7: smaller ones cannot be told
# sizes of detail (a full wave) in units of the telescope's limit, wavelength / aperture
STEPS = (1.0, 1.4, 2.0, 2.8, 4.0, 5.7, 8.0, 16.0)
COUNTED = 6  # the first so many bands make the number
_K = math.pi / 180 / 3600


@dataclass
class Truth:
    """The true pictures beside a simulated recording."""

    path: Path
    perfect: np.ndarray
    diffraction: np.ndarray
    enlarge: int
    scale: float  # arcsec per pixel of the recording
    time: float
    outline: Outline | None  # in pixels of the recording's size (the picture's middle = the frame's)
    info: dict
    frames: dict = field(repr=False)  # time, x, y, strehl, light, kind, shift, shift_x, shift_y

    @classmethod
    def load(cls, path: str | Path) -> Truth:
        """path: of the recording (.ser), of the .truth.npz or of the .truth.json."""
        p = Path(path)
        stem = p.name.removesuffix(".truth" + p.suffix) if ".truth." in p.name else p.stem
        npz = p.with_name(stem + ".truth.npz")
        if not npz.exists():
            raise FileNotFoundError(f"There is no truth beside {p.name}: only recordings of the test bench have one")
        info = json.loads(p.with_name(stem + ".truth.json").read_text(encoding="utf-8"))
        with np.load(npz) as z:
            d = {k: z[k] for k in z.files}
        o = info["outline"]
        return cls(npz, d.pop("perfect"), d.pop("diffraction"), int(d.pop("enlarge")), info["scale"], info["time"],
                   Outline(**o) if o else None, info, d)

    @property
    def surface(self) -> bool:
        return bool(self.info["surface"])

    @property
    def colour(self) -> bool:
        return self.perfect.ndim == 3

    @property
    def limit(self) -> float:
        """The telescope's limit, arcsec: wavelength / aperture, for the middle of the light used."""
        nm = float(np.mean([w["nm"] for w in self.info["waves"]]))
        return nm * 1e-9 / self.info["air"]["telescope"]["aperture"] / _K

    @property
    def empty(self) -> bool:
        """There is no detail in it."""
        return bool(self.info.get("empty", False))

    def at(self, t: float) -> Truth:
        """The truth at another moment of the same recording (a derotated stack may show another one)."""
        from dataclasses import replace

        from .recipes import shot_of
        from .simulate import Frames, Truths

        f = Frames(shot_of(self.info), screens=False)
        perfect, diffraction, outline = Truths(f.shot, f.scene, f.geometry, f.waves, f.channels, f.gains).at(t)
        return replace(self, perfect=perfect, diffraction=diffraction, outline=outline, time=t)


def load_picture(path: str | Path) -> np.ndarray:
    """A TIFF or PNG of any program (8, 16 bit or float), as float32, red-green-blue or one plane; whole numbers become 0..1."""
    data = np.fromfile(str(path), np.uint8)  # (cv2.imread does not take every file name on Windows)
    a = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f"{Path(path).name} cannot be read as a picture (TIFF and PNG with 8, 16 or 32 bit can)")
    full = {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}.get(a.dtype, 1.0)
    a = a.astype(np.float32) / np.float32(full)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[2] == 1 else a[..., 2::-1].copy()
        if a.ndim == 3 and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]):
            a = a[..., 0].copy()  # (a mono picture saved as colour)
    return a


@dataclass
class Score:
    kind: str  # "stack" or "picture"
    number: float | None
    detail_arcsec: float | None
    bands: list[dict]  # size_arcsec (from, to), likeness, contrast, error, signal, wrong (% of the disk)
    ring_in: float | None
    ring_out: float | None
    seam: float
    seam_sure: float  # see has_seam
    invented: float
    noise_disk: float
    noise_sky: float | None
    position: float  # arcsec rms
    position_max: float
    colour_shift: dict  # "red", "blue": (x, y) arcsec against green, on the truth's picture
    found: dict  # shift, turn_deg, size (against what was expected), mirrored, gamma
    colours: dict = field(default_factory=dict)  # "red", "green", "blue": number of each channel
    moons: dict = field(default_factory=dict)  # the moons that stand free beside the planet, see _moons
    strength: float | None = None
    rims: float | None = None
    noise: float | None = None
    # (h, w, 2) px of the truth's picture, x and y; nan outside
    position_map: np.ndarray | None = field(default=None, repr=False)
    # the result laid on the truth, straightened, each colour's brightness fitted
    aligned: np.ndarray | None = field(default=None, repr=False)

    @property
    def has_seam(self) -> bool:
        """A step that is no accident. (In a very smooth picture anything stands out, so it must be large enough to see,
        too.)"""
        return self.seam_sure > SEAM and self.seam > 0.7

    @property
    def moon_error(self) -> float | None:
        """The mean error of the moons beside the planet, %. None: there is none."""
        return float(np.mean([m["error"] for m in self.moons.values()])) if self.moons else None

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("position_map", "aligned")}
        return json.loads(json.dumps(d, default=float))

    @classmethod
    def from_json(cls, d: dict) -> Score:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def table(self) -> str:
        return compare({self.kind: self})


ROWS = (("number (0..100)", "number", "{:.1f}"), ("finest detail, ″", "detail_arcsec", "{:.2f}"),
        ("strength of fine detail", "strength", "{:.2f}"), ("rims beside edges, %", "rims", "{:.1f}"),
        ("noise after sharpening, %", "noise", "{:.2f}"),
        ("ring inside the limb, %", "ring_in", "{:.1f}"),
        ("ring outside the limb, %", "ring_out", "{:.1f}"), ("largest seam, %", "seam", "{:.2f}"),
        ("  how sure (>6.5: real)", "seam_sure", "{:.1f}"),
        ("invented or noise, %", "invented", "{:.2f}"), ("noise on the disk, %", "noise_disk", "{:.2f}"),
        ("noise in the sky, %", "noise_sky", "{:.3f}"),
        ("places shifted, ″ rms", "position", "{:.3f}"), ("  at most, ″", "position_max", "{:.3f}"),
        ("moons' error, %", "moon_error", "{:.1f}"))


def compare(scores: dict[str, Score]) -> str:
    """Several results of the same recording side by side."""
    names = list(scores)
    wide = max(24, max(len(n) for n in names) + 2 if names else 0)
    wide = min(wide, 28)
    lines = [" " * 26 + "".join(f"{n[:wide - 1]:>{wide}}" for n in names)]

    def cell(v, fmt: str) -> str:
        return f"{'–' if v is None else fmt.format(v):>{wide}}"

    for title, key, fmt in ROWS:
        lines.append(f"{title:<26}" + "".join(cell(getattr(s, key), fmt) for s in scores.values()))
    lines += ["", f"{'detail of (″)':<26}" + "".join(f"{'likeness contrast error':>{wide}}" for _ in names)]
    for i, b in enumerate(next(iter(scores.values())).bands if scores else []):
        row = f"  {b['size_arcsec'][0]:5.2f} to {b['size_arcsec'][1]:5.2f}{'':<10}"
        for s in scores.values():
            c = s.bands[i]
            said = f"{c['likeness']:.3f}     {c['contrast']:.2f}  {c['error']:.2f}" if c["signal"] > 0 else "–"
            row += f"{said:>{wide}}"
        lines.append(row)
    return "\n".join(lines + unfair(scores))


def unfair(scores: dict[str, Score], more: float = 1.1) -> list[str]:
    """What to say about results that are better than the first by their number, but noisier too."""
    (first, a), *others = scores.items() or [("", None)]
    if a is None or not a.noise or a.number is None:
        return []
    return [f"{n}: {s.number - a.number:+.1f} points against {first}, but {s.noise / a.noise:.1f} times the noise: compare "
            "them at the same noise" for n, s in others
            if s.noise and s.number is not None and s.number > a.number and s.noise > more * a.noise]


# --- laying the result on the truth ---------------------------------------------------------------------------------


def _luma(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=2, dtype=np.float32) if a.ndim == 3 else a


def _warp(a: np.ndarray, m: np.ndarray, shape: tuple[int, int], fill: float = 0.0,
          method: int = cv2.INTER_LANCZOS4) -> np.ndarray:
    """m (2 x 3): from the truth's pixels to those of a."""
    return cv2.warpAffine(a, np.asarray(m, np.float64), (shape[1], shape[0]), flags=method | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(float(fill),) * 3)


def _similar(x: float, y: float, angle: float, size: float, mirrored: bool, about: tuple[float, float]) -> np.ndarray:
    """The matrix that takes the truth's place `about` to (x, y), turned and enlarged."""
    c, s = math.cos(angle) * size, math.sin(angle) * size
    a = np.array([[c, -s], [s, c]]) @ (np.diag([-1.0, 1.0]) if mirrored else np.eye(2))
    return np.hstack([a, (np.array([x, y]) - a @ np.array(about))[:, None]])


def _levels(a: np.ndarray) -> tuple[float, float]:
    """(sky, bright)."""
    v = a[::3, ::3].ravel()
    v = np.partition(v, (int(0.02 * v.size), int(0.98 * v.size)))
    return float(v[int(0.02 * v.size)]), float(v[int(0.98 * v.size)])


def _planet_box(a: np.ndarray) -> tuple[float, float, float]:
    """(x, y, size) of the bright thing: middle and square root of its area."""
    lo, hi = _levels(a)
    s = cv2.GaussianBlur(a, (0, 0), 2.0)
    m = (s > lo + 0.3 * (hi - lo)).astype(np.uint8)
    n, _, stats, centre = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    return float(centre[k][0]), float(centre[k][1]), math.sqrt(float(stats[k, cv2.CC_STAT_AREA]))


def _smaller(a: np.ndarray, k: int) -> np.ndarray:
    """k times smaller; what does not fill a whole pixel at the right and lower edge is left out."""
    h, w = a.shape[0] // k, a.shape[1] // k
    return a if k == 1 else cv2.resize(a[:h * k, :w * k], (w, h), interpolation=cv2.INTER_AREA)


def _from_smaller(k: int) -> np.ndarray:
    """The matrix from the pixels of `_smaller` to those of the whole picture."""
    return np.array([[k, 0, (k - 1) / 2], [0, k, (k - 1) / 2], [0, 0, 1.0]])


def _refine(ref: np.ndarray, a: np.ndarray, m: np.ndarray, weight: np.ndarray, blurs: tuple[float, ...],
            turn_and_size: bool = True,
            gamma: float | None = None) -> tuple[np.ndarray, float | None]:
    """Gauss-Newton: shift, turn and size of a that fit ref best (brightness factor and offset fitted along); with gamma (a
    first guess), that too: a brightness curve moves the limb, so size and gamma can only be found together."""
    if gamma:
        a = np.maximum(a, 0) / max(float(a.max()), 1e-9)
        log = np.log(np.maximum(a, 1e-4))
    unit = 100.0  # turn and size in units that are like pixels
    for blur in blurs:
        k = max(1, int(blur / 2))
        r = cv2.GaussianBlur(_smaller(ref, k), (0, 0), blur / k)
        wt = np.sqrt(_smaller(weight, k)).ravel()
        size = math.sqrt(abs(np.linalg.det(m[:, :2])))
        soft = max(0.3, blur * size)
        s = cv2.GaussianBlur(a, (0, 0), soft)
        h, w = r.shape
        cx, cy = (w - 1) / 2, (h - 1) / 2
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x, y = (xx - np.float32(cx)) / np.float32(unit), (yy - np.float32(cy)) / np.float32(unit)
        m = m @ _from_smaller(k)
        A = np.empty((h * w, (6 if turn_and_size else 4) + bool(gamma)), np.float32)
        goal = r.ravel() * wt
        for _ in range(12):
            if gamma:
                power = a ** np.float32(gamma)
                s = cv2.GaussianBlur(power, (0, 0), soft)
            q = _warp(s, m, r.shape, float(s.min()), cv2.INTER_CUBIC)
            gx, gy = cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8), cv2.Sobel(q, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
            cols = [q, np.ones_like(q), gx, gy] + ([gy * x - gx * y, gx * x + gy * y] if turn_and_size else [])
            if gamma:
                cols.append(_warp(cv2.GaussianBlur(power * log, (0, 0), soft), m, r.shape, 0.0, cv2.INTER_LINEAR))
            for i, c in enumerate(cols):
                A[:, i] = c.ravel() * wt
            B = A.astype(np.float64)
            p = np.linalg.lstsq(B.T @ B, B.T @ goal, rcond=1e-12)[0]
            if abs(p[0]) < 1e-9:
                break
            d = p[2:] / p[0]
            t, z = (d[2] / unit, d[3] / unit) if turn_and_size else (0.0, 0.0)
            # the truth's pixel x is found at x + d + t R x + z x of the present warp
            local = np.array([[1 + z, -t, d[0] + t * cy - z * cx], [t, 1 + z, d[1] - t * cx - z * cy], [0, 0, 1.0]])
            m = m @ local
            if gamma:
                step = float(np.clip(p[-1] / p[0], -0.5, 0.5))
                gamma = float(np.clip(gamma + step, 0.3, 4.0))
                if abs(step) > 2e-3:
                    continue
            if np.hypot(d[0], d[1]) * k < 1e-3 and abs(t) * w * k < 1e-3 and abs(z) * w * k < 1e-3:
                break
        m = m @ np.linalg.inv(_from_smaller(k))
    return m, gamma


def _not_empty(a: np.ndarray) -> np.ndarray:
    """1 where a has a picture; 0 for places that are exactly 0 and hang together with the edge (the corners of a mosaic)."""
    n, label = cv2.connectedComponents((a == 0).astype(np.uint8))
    if n == 1:
        return np.ones(a.shape, np.float32)
    edge = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    empty = np.isin(label, edge[edge > 0])
    return (~empty).astype(np.float32)


def _likeness(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> float:
    s = weight.sum()
    a, b = a - (a * weight).sum() / s, b - (b * weight).sum() / s
    return float((a * b * weight).sum() / math.sqrt(float((a * a * weight).sum() * (b * b * weight).sum()) + 1e-30))


def align(a: np.ndarray, truth: Truth, scale: float | None = None, foreign: bool = False, turn: float = 0.0,
          bent: bool = False, there: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The matrix (2 x 3) from the truth's pixels to those of a. scale: arcsec per pixel of a, if known. foreign: it may be
    turned or mirrored in any way.
    turn: a guess, degrees clockwise. bent: its brightness may have a gamma, which is found, too."""
    ref = _luma(truth.diffraction)
    lum = _luma(a)
    fine = truth.scale / truth.enlarge
    h, w = ref.shape
    weight = np.ones_like(ref)
    if truth.surface:
        m = _find_surface(ref, lum, fine / scale if scale else 1 / truth.enlarge)
    else:
        rx, ry, rs = _planet_box(ref)
        ax, ay, as_ = _planet_box(lum)
        size = fine / scale if scale else as_ / rs
        tries = [(0.0, False)] + ([(math.radians(turn), False)] if abs(turn) > 2 else [])
        if foreign:
            tries = [(math.radians(d), mir) for mir in (False, True) for d in range(0, 360, 4)]
        k = max(1, int(max(h, w) / 200))
        if len(tries) > 1:
            size = as_ / rs
            small = cv2.GaussianBlur(_smaller(ref, k), (0, 0), 2.0)
            blurred = cv2.GaussianBlur(lum, (0, 0), max(0.5, 2.0 * k * size))
            best = []
            for angle, mir in tries:
                mm = _similar(ax, ay, angle, size, mir, (rx, ry)) @ _from_smaller(k)
                best.append((_likeness(small, _warp(blurred, mm, small.shape, float(lum.min()), cv2.INTER_LINEAR),
                                       np.ones_like(small)), angle, mir))
            best.sort(key=lambda b: b[0], reverse=True)
            tries = [(b[1], b[2]) for b in best[:2]]
        ms = [_refine(ref, lum, _similar(ax, ay, angle, size, mir, (rx, ry)), weight, (6.0,))[0] for angle, mir in tries]
        m = max(ms, key=lambda mm: _likeness(ref, _warp(lum, mm, ref.shape, float(lum.min()), cv2.INTER_LINEAR), weight))
    inside = _warp(np.ones_like(lum) if there is None else there, m, ref.shape, 0.0, cv2.INTER_LINEAR)
    weight = (cv2.erode(inside, np.ones((9, 9))) > 0.99).astype(np.float32)
    m, gamma = _refine(ref, lum, m, weight, (4.0, 2.0), gamma=1.0 if bent else None)
    det = np.linalg.det(m[:, :2])
    size = math.sqrt(abs(det))
    mirrored = det < 0
    a2 = m[:, :2] @ (np.diag([-1.0, 1.0]) if mirrored else np.eye(2))
    at = m @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
    return m, {"middle_at": [float(at[0]), float(at[1])], "turn_deg": math.degrees(math.atan2(a2[1, 0], a2[0, 0])),
               "mirrored": bool(mirrored),
               "size": size / (fine / scale) if scale else None, "arcsec_per_px": fine / size,
               "gamma": gamma or 1.0}


def _find_surface(ref: np.ndarray, a: np.ndarray, size: float) -> np.ndarray:
    """A first guess: only the shift, by the correlation of the coarse detail."""
    h, w = ref.shape
    ah, aw = a.shape
    same = cv2.warpAffine(a, np.array([[size, 0, 0], [0, size, 0]], np.float64), (int(aw / size), int(ah / size)),
                          flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    H, W = cv2.getOptimalDFTSize(max(h, same.shape[0]) * 2), cv2.getOptimalDFTSize(max(w, same.shape[1]) * 2)

    def detail(p: np.ndarray) -> np.ndarray:
        d = cv2.GaussianBlur(p, (0, 0), 3.0) - cv2.GaussianBlur(p, (0, 0), 14.0)
        d = d * cv2.createHanningWindow((p.shape[1], p.shape[0]), cv2.CV_32F) ** 0.5
        return cv2.dft(cv2.copyMakeBorder(d / (d.std() + 1e-12), 0, H - p.shape[0], 0, W - p.shape[1], cv2.BORDER_CONSTANT))

    c = cv2.dft(cv2.mulSpectrums(detail(same), detail(ref), 0, conjB=True),
                flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    dy, dx = y - H if y > H // 2 else y, x - W if x > W // 2 else x
    return np.array([[size, 0, dx * size], [0, size, dy * size]], np.float64)


# --- brightness -----------------------------------------------------------------------------------------------------


def _fit_tone(a: np.ndarray, ref: np.ndarray, mask: np.ndarray, gammas: tuple[float, ...],
              blur: float) -> tuple[np.ndarray, float]:
    """factor * a^gamma + offset (each colour its own factor and offset), as near to ref as possible where only structure
    coarser than `blur` px, which every picture has, is compared."""
    n = max(1, int(blur / 3))
    k = _smaller(mask.astype(np.float32), n)
    use = k > 0.99
    under = np.maximum(cv2.GaussianBlur(k, (0, 0), blur / n), 1e-3)

    def coarse(p: np.ndarray) -> np.ndarray:
        return (cv2.GaussianBlur(p * k, (0, 0), blur / n) / under)[use]

    # (the power of a mean is not the mean of the powers: made smaller by n, coarse detail hardly feels it)
    planes = [_smaller(p, n) for p in cv2.split(np.maximum(a, 0))]
    goals = [coarse(_smaller(p, n)) for p in cv2.split(ref)]
    best = None
    for g in gammas:
        e, ps = 0.0, []
        for p, y in zip(planes, goals):
            x = coarse(p if g == 1.0 else p ** np.float32(g))
            A = np.stack([x, np.ones_like(x)], axis=1).astype(np.float64)
            q, *_ = np.linalg.lstsq(A, y, rcond=None)
            e += float(((A @ q - y) ** 2).sum())
            ps.append(q)
        if best is None or e < best[0]:
            best = e, g, ps
    _, g, ps = best
    out = [(p if g == 1.0 else np.maximum(p, 0) ** np.float32(g)) * np.float32(q[0]) + np.float32(q[1])
           for p, q in zip(cv2.split(a), ps)]
    return (cv2.merge(out) if a.ndim == 3 else out[0]).astype(np.float32), g


# --- the regions ----------------------------------------------------------------------------------------------------


def _radius_map(o: Outline, shape: tuple[int, int]) -> np.ndarray:
    """Distance from the middle in units of the outline's radius in that direction (1 at the limb)."""
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    x, y = x - np.float32(o.cx), y - np.float32(o.cy)
    a = math.radians(o.pole_deg)
    along = x * math.sin(a) - y * math.cos(a)
    across = x * math.cos(a) + y * math.sin(a)
    return np.hypot(across, along / o.ratio).astype(np.float32) / np.float32(o.radius)


def _soft_mask(m: np.ndarray, soft: float) -> np.ndarray:
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (0.5 - 0.5 * np.cos(np.pi * np.clip(d / soft, 0, 1))).astype(np.float32)


def _region(truth: Truth, covered: np.ndarray) -> np.ndarray:
    """Where the detail is compared, with soft edges: the globe without its rim, Saturn with its rings, a surface where the
    result has it."""
    fine = truth.scale / truth.enlarge
    soft = max(6.0, 3 * truth.limit / fine)
    if truth.surface:
        return _soft_mask(covered, 2 * soft)
    r = _radius_map(truth.outline.scaled(truth.enlarge), covered.shape)
    m = r < 0.95
    if truth.info["shot"]["key"] == "saturn":
        lum = _luma(truth.diffraction)
        m = lum > 0.12 * lum.max()
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
        return cv2.GaussianBlur((m & covered).astype(np.float32), (0, 0), soft / 3)
    return _soft_mask(m & covered, soft)


# --- the measures ---------------------------------------------------------------------------------------------------


def _bands(a: np.ndarray, ref: np.ndarray, mask: np.ndarray, arcsec: float, limit: float) -> tuple[list[dict], np.ndarray]:
    """Fourier rings of a and ref inside the mask. Also the difference a - contrast * ref of the counted sizes, as a picture
    (without the mask's edge)."""
    ys, xs = np.nonzero(mask > 0)
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    m = mask[box]
    H, W = cv2.getOptimalDFTSize(m.shape[0]), cv2.getOptimalDFTSize(m.shape[1])

    def coarse_out(p: np.ndarray) -> np.ndarray:
        """Without what is coarser than the coarsest band: seen through the mask only, so that the limb does not count."""
        s = STEPS[-1] * limit / arcsec / 2.5
        p, k = p[box], (m > 0.02).astype(np.float32)
        return (p - cv2.GaussianBlur(p * k, (0, 0), s) / np.maximum(cv2.GaussianBlur(k, (0, 0), s), 1e-3)) * m

    fa, fb = (np.fft.rfft2(coarse_out(p), (H, W)) for p in (a, ref))
    f = np.hypot(np.fft.rfftfreq(W)[None, :], np.fft.fftfreq(H)[:, None]) / arcsec  # waves per arcsec
    twice = np.full(f.shape, 2.0)
    twice[:, 0] = 1.0
    if W % 2 == 0:
        twice[:, -1] = 1.0
    norm = H * W * float((m * m).sum())
    disk = float((ref[box] * m).sum() / m.sum())
    out, wrong = [], np.zeros_like(fa)
    for i, (p0, p1) in enumerate(zip(STEPS[:-1], STEPS[1:])):
        ring = (f <= 1 / (p0 * limit)) & (f > 1 / (p1 * limit))
        # (inside a band the finer half is much weaker: every ring of it counts by itself)
        edges = np.geomspace(1 / (p1 * limit), 1 / (p0 * limit), 4)
        aa = bb = ab = dd = 0.0
        like = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            r = (f > lo) & (f <= hi)
            if not r.any():
                continue
            t = twice[r]
            saa, sbb = float((np.abs(fa[r]) ** 2 * t).sum()), float((np.abs(fb[r]) ** 2 * t).sum())
            sab = float(((fa[r] * np.conj(fb[r])).real * t).sum())
            aa, bb, ab = aa + saa, bb + sbb, ab + sab
            dd += float((np.abs(fa[r] - fb[r]) ** 2 * t).sum())
            like.append(sab / math.sqrt(saa * sbb + 1e-60))
            if i < COUNTED:
                wrong[r] = fa[r] - (sab / (sbb + 1e-60)) * fb[r]
        signal = 100 * math.sqrt(bb / norm) / disk
        gain = ab / (bb + 1e-60)
        out.append({"size_arcsec": [round(p0 * limit, 3), round(p1 * limit, 3)],
                    "likeness": float(np.mean(like)) if like else 0.0, "contrast": gain,
                    "error": dd / (bb + 1e-60), "signal": signal if ring.any() else 0.0,
                    "wrong": 100 * math.sqrt(max(0.0, aa - 2 * gain * ab + gain * gain * bb) / norm) / disk})
    rest = np.zeros_like(a)
    rest[box] = np.fft.irfft2(wrong, (H, W))[:m.shape[0], :m.shape[1]]
    return out, rest


def _finest(bands: list[dict]) -> float | None:
    """Where the likeness falls through LIMIT, from the coarse side, between the bands' middles."""
    mids = [math.sqrt(b["size_arcsec"][0] * b["size_arcsec"][1]) for b in bands]
    like = [b["likeness"] for b in bands]
    last = None
    for i in reversed(range(len(bands))):
        if bands[i]["signal"] <= 0:
            continue
        if like[i] < LIMIT:
            if last is None:
                return None
            j = last
            k = (like[j] - LIMIT) / max(1e-9, like[j] - like[i])
            return float(math.exp(math.log(mids[j]) + k * (math.log(mids[i]) - math.log(mids[j]))))
        last = i
    return None if last is None else mids[last]


def _limb(a: np.ndarray, truth: Truth, r: np.ndarray, disk: float) -> tuple[float, float]:
    """(too much light inside the limb, light that rises again outside), % of the disk's brightness."""
    o = truth.outline.scaled(truth.enlarge)
    n = 72
    angle = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    radii = np.arange(0.55, 1.35, 1.0 / o.radius)
    t = math.radians(o.pole_deg)
    across, along = np.cos(angle), np.sin(angle) * o.ratio
    ux, uy = across * math.cos(t) + along * math.sin(t), across * math.sin(t) - along * math.cos(t)
    mx = (o.cx + o.radius * radii[:, None] * ux[None, :]).astype(np.float32)
    my = (o.cy + o.radius * radii[:, None] * uy[None, :]).astype(np.float32)
    p, q, d = (cv2.remap(s, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
               for s in (a, _luma(truth.perfect), _luma(truth.diffraction)))
    p, q, d = (s.reshape(len(radii), n, -1).mean(axis=2) for s in (p, q, d))  # 72 directions
    # moons beside the disk, and frames that end there, are not the limb's fault
    h, w = a.shape
    ok = ((mx > 1) & (my > 1) & (mx < w - 2) & (my < h - 2)).reshape(len(radii), n, -1).all(axis=2)
    clean = np.where((radii > 1.03)[:, None], q, 0).max(axis=0) < 0.02 * disk
    if truth.info["shot"]["key"] == "saturn":  # only where the rings are not
        clean &= False
    inner, outer = [], []
    core = (radii > 0.6) & (radii < 0.78)
    for j in np.flatnonzero(clean):
        k = p[core, j].mean() / max(q[core, j].mean(), 1e-6)
        zone = (radii > 0.82) & (radii < 0.99)
        inner.append((p[zone, j] - k * q[zone, j]))
        zone = (radii > 1.0) & (radii < 1.3) & ok[:, j]
        if zone.sum() > 8:
            v, e = p[zone, j], d[zone, j]
            rise = (v - np.minimum.accumulate(v)).max() - (e - np.minimum.accumulate(e)).max()
            outer.append(max(0.0, rise))
    if not inner:
        return 0.0, 0.0
    return 100 * max(0.0, float(np.mean(inner, axis=0).max())) / disk, 100 * float(np.median(outer)) / disk if outer else 0.0


def _strength(bands: list[dict]) -> float:
    """The contrast of the fine detail against the truth's: the geometric mean of the bands from 1.4 to 4 times the telescope's
    limit. (Always the same bands: with only those where the detail is right, it jumps when one of them comes or goes. In the
    finest band there is hardly any detail.)"""
    return float(np.exp(np.mean([math.log(max(b["contrast"], 1e-3)) for b in bands[1:4]])))


def _rims(a: np.ndarray, perfect: np.ndarray, region: np.ndarray, limit: float, disk: float) -> float | None:
    """How much brighter than the truth a is beside the bright side of the strongest edges, and how much darker beside their
    dark side, where that is most; % of the disk's brightness. limit: the telescope's, px. None: too little to see."""
    ref = cv2.GaussianBlur(perfect, (0, 0), limit / 2.3548)
    gx, gy = (cv2.GaussianBlur(cv2.Sobel(ref, cv2.CV_32F, *d, ksize=3, scale=1 / 8), (0, 0), 0.5 * limit)
              for d in ((1, 0), (0, 1)))
    steep = np.hypot(gx, gy)
    on = region > 0.6
    if on.sum() < 200 or steep[on].max() <= 1e-4 * disk / limit:
        return None
    y, x = np.nonzero(on & (steep >= np.percentile(steep[on], 97)))
    ux, uy = gx[y, x] / steep[y, x], gy[y, x] / steep[y, x]  # towards the bright side

    def beside(p: np.ndarray, far: float) -> np.ndarray:
        mx, my = (x + far * ux).astype(np.float32), (y + far * uy).astype(np.float32)
        # (in pieces: OpenCV takes 32,766 rows at most, and a picture of the Moon has more such places)
        return np.concatenate([cv2.remap(p, mx[i:i + 30000], my[i:i + 30000], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE).ravel() for i in range(0, len(mx), 30000)])
    ridge = steep[y, x] >= np.maximum(beside(steep, 1.0), beside(steep, -1.0))
    x, y, ux, uy = x[ridge], y[ridge], ux[ridge], uy[ridge]
    if len(x) < 10:
        return None
    wrong = a - perfect
    at = np.arange(RIMS_AT[0], RIMS_AT[1] + 0.05, 0.2) * limit
    return 100 * max(0.0, *(0.5 * float(beside(wrong, far).mean() - beside(wrong, -far).mean()) for far in at)) / disk


def _moons(a: np.ndarray, truth: Truth, covered: np.ndarray) -> dict:
    """For each moon that stands free beside the planet: "error", how far its picture is from the true one, all colours together, in
    % of the true one's light (root mean square; 0 the same, 100 as far off as no moon at all); "light", how much light it has
    against the truth; "off", how far its middle lies from the right place, arcsec.

    Both pictures are looked at as sharp as the telescope could show them: finer than that nothing is asked for. The sky's
    level round the moon does not count."""
    if truth.surface or truth.outline is None or truth.empty:
        return {}
    from ..geometry.moons import moons_at
    from ..geometry.planet import PlanetView
    fine = truth.scale / truth.enlarge
    o = truth.outline.scaled(truth.enlarge)
    limit = truth.limit / fine
    try:
        there = moons_at(PlanetView.for_time(truth.info["shot"]["key"], truth.time, o))
    except (KeyError, ValueError):
        return {}
    ref = truth.perfect
    a, ref = (v[..., None] if v.ndim == 2 else v for v in (a, ref if a.ndim == 3 else _luma(ref)))
    out = {}
    for p in there:
        reach = p.radius + 3.0 * limit
        if p.kind != "moon" or not p.visible or p.on_disk or math.hypot(p.x - o.cx, p.y - o.cy) < o.radius + 1.6 * reach:
            continue
        r = int(math.ceil(1.6 * reach)) + 1
        x0, y0 = int(round(p.x)) - r, int(round(p.y)) - r
        if x0 < 0 or y0 < 0 or x0 + 2 * r + 1 > a.shape[1] or y0 + 2 * r + 1 > a.shape[0]:
            continue
        here = np.s_[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
        if not covered[here].all():
            continue
        yy, xx = np.mgrid[here]
        far = np.hypot(xx - p.x, yy - p.y)
        ring, disk = far > 1.25 * reach, far <= reach

        def seen(v: np.ndarray) -> np.ndarray:
            v = cv2.GaussianBlur(v[here].astype(np.float32), (0, 0), limit / 2.355)
            v = v.reshape(*far.shape, -1)
            return v - np.median(v[ring], axis=0)

        have, want = seen(a), seen(ref)
        light = float(want[disk].sum())
        if light <= 0:
            continue

        def middle(v: np.ndarray) -> np.ndarray:
            v = np.maximum(v.sum(axis=2), 0) * disk
            v = np.where(v > 0.3 * v.max(), v, 0)
            return np.array([(v * xx).sum(), (v * yy).sum()]) / max(float(v.sum()), 1e-12)

        out[p.name] = {"error": round(100 * math.sqrt(float(((have - want)[disk] ** 2).sum() / (want[disk] ** 2).sum())), 2),
                       "light": round(float(have[disk].sum()) / light, 3),
                       "off": round(float(np.hypot(*(middle(have) - middle(want)))) * fine, 3)}
    return out


def _positions(a: np.ndarray, ref: np.ndarray, mask: np.ndarray, window: float) -> np.ndarray:
    """(h, w, 2): how far each place of a lies from where it is in ref, px (Lucas & Kanade 1981, with a Gauss window). nan where
    nothing tells."""
    d = np.zeros((*a.shape, 2), np.float32)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    a, ref = cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(ref, (0, 0), 1.5)
    m = (mask > 0.5).astype(np.float32)

    def around(p: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(p * m, (0, 0), window)

    for _ in range(3):
        q = cv2.remap(a, xx + d[..., 0], yy + d[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        gx, gy = cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8), cv2.Sobel(q, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
        e = ref - q
        e = e - around(e) / np.maximum(around(np.ones_like(e)), 1e-3)
        xxs, xys, yys, ex, ey = (around(v) for v in (gx * gx, gx * gy, gy * gy, gx * e, gy * e))
        lam = 0.02 * float(np.median((xxs + yys)[m > 0])) if (m > 0).any() else 1.0
        xxs, yys = xxs + lam, yys + lam
        det = xxs * yys - xys * xys
        d[..., 0] += np.clip((yys * ex - xys * ey) / det, -2, 2)
        d[..., 1] += np.clip((xxs * ey - xys * ex) / det, -2, 2)
    d[m == 0] = np.nan
    return d


def _seam(rest: np.ndarray, mask: np.ndarray, length: int, finest: float, unseen: float) -> tuple[float, float]:
    """(the largest step across a straight upright or level line of this length, how far it stands above the usual). A step is
    as sharp as the pixels are; what comes through a telescope is never sharper than `finest` px a wave, so only what is sharper
    than that counts.
    unseen: a difference that nobody can see, added to the usual."""
    m = mask > 0.5
    worst, sure = 0.0, 0.0
    for p, k in ((rest, m), (rest.T, m.T)):
        line = cv2.blur(p, (1, length))  # the mean along the line
        side = cv2.blur(line, (3, 1))
        step = np.zeros_like(p)
        step[:, 2:-2] = side[:, 3:-1] - side[:, 1:-3]
        sharp = _sharper_than(line, finest)
        reach = int(finest) | 1
        whole = cv2.erode(k.astype(np.uint8), np.ones((length, 2 * reach + 1), np.uint8)) > 0
        if whole.sum() < 100:
            continue
        # beside a step the sharp part swings up and down: the whole swing
        swing = np.where(whole, cv2.dilate(sharp, np.ones((1, 5))) - cv2.erode(sharp, np.ones((1, 5))), 0.0)
        usual = float(np.median(swing[whole])) + unseen
        y, x = np.unravel_index(int(np.argmax(swing)), swing.shape)
        if swing[y, x] / usual > sure:
            sure = float(swing[y, x] / usual)
            worst = float(np.abs(step[y, max(0, x - 3):x + 4]).max())
    return worst, sure


def _sharper_than(p: np.ndarray, finest: float) -> np.ndarray:
    """What of the rows of p is made of waves shorter than `finest` px."""
    n = p.shape[1]
    f = np.fft.rfftfreq(n)
    k = np.clip((f * finest - 1.0) / 0.1, 0, 1)
    return np.fft.irfft(np.fft.rfft(p, axis=1) * k, n, axis=1).astype(np.float32)


def score(result: Stack | Picture | np.ndarray | str | Path, truth: Truth | str | Path, *, scale: float | None = None,
          kind: str | None = None,
          outline: Outline | None = None, there: np.ndarray | None = None, same_time: bool = True) -> Score:
    """How close `result` comes to the truth. scale: arcsec per pixel of a plain array or file (found by itself when not given).
    kind: "stack" (linear, not sharpened) or "picture" (sharpened; its brightness may be bent by a gamma); by itself for our own
    types, "picture" for files.
    outline: of the planet on the result, when known (a Stack has it): only its pole is used, to find a picture that was turned.
    there: (h, w), more than 0 where the result has a picture (a Stack has its weight; otherwise an empty border is found by
    itself).
    same_time: the truth is turned to the stack's own time when that differs by more than 2 s."""
    if not isinstance(truth, Truth):
        truth = Truth.load(truth)
    foreign = isinstance(result, (str, Path))
    if isinstance(result, Stack):
        image, scale, kind = result.image, scale or result.scale, kind or "stack"
        if same_time and result.time and abs(result.time - truth.time) > 2.0 and not truth.surface:
            truth = truth.at(result.time)
    elif isinstance(result, Picture):
        image, kind = result.image, kind or "picture"
    elif foreign:
        image, kind = load_picture(result), kind or "picture"
    else:
        image, kind = result, kind or "stack"
    image = np.ascontiguousarray(np.nan_to_num(image), np.float32)
    if isinstance(result, Stack):
        outline, there = outline or result.outline, result.weight if there is None else there
    turn = (outline.pole_deg - truth.outline.pole_deg + 180) % 360 - 180 if outline and truth.outline else 0.0
    if image.ndim == 3 and not truth.colour:
        image = _luma(image)
    if there is not None:
        there = (there > 0).astype(np.float32)
    else:  # (a planet's sky may well be exactly 0)
        there = _not_empty(_luma(image)) if truth.surface else np.ones(image.shape[:2], np.float32)
    m, found = align(image, truth, scale, foreign, turn, bent=kind == "picture", there=there)
    shape = truth.perfect.shape[:2]
    fine = truth.scale / truth.enlarge
    perfect, blurred = _luma(truth.perfect), _luma(truth.diffraction)
    covered = cv2.erode(_warp(there, m, shape, 0.0, cv2.INTER_LINEAR), np.ones((7, 7))) > 0.99
    region = _region(truth, covered)
    body = (region > 0.02) & covered
    # (near the limb the light of a blurred picture has leaked out)
    tone = body if truth.surface else body & (_radius_map(truth.outline.scaled(truth.enlarge), shape) < 0.85)
    laid = _warp(image, m, shape, float(np.percentile(_luma(image)[::4, ::4], 1)))
    gammas = (1.0,) if kind == "stack" else tuple(found["gamma"] + np.arange(-0.2, 0.21, 0.05))
    fitted, gamma = _fit_tone(laid, truth.perfect if image.ndim == 3 else perfect, tone, gammas, 3 * truth.limit / fine)
    lum = _luma(fitted)
    found["gamma"] = float(gamma)
    disk = float((perfect * region).sum() / region.sum())
    bands, rest = _bands(lum, perfect, region, fine, truth.limit)
    number = None if truth.empty else _number(bands, kind)

    ring_in = ring_out = noise_sky = None
    if not truth.surface:
        r = _radius_map(truth.outline.scaled(truth.enlarge), shape)
        if truth.info["shot"]["key"] != "saturn":
            ring_in, ring_out = _limb(lum, truth, r, disk)
        sky = (r > (2.6 if truth.info["shot"]["key"] == "saturn" else 1.3)) & covered & (blurred < 0.01 * disk)
        if sky.sum() > 400:
            flat = lum - cv2.GaussianBlur(lum, (0, 0), 12.0)
            v = flat[sky]
            noise_sky = 100 * 1.4826 * float(np.median(np.abs(v - np.median(v)))) / disk

    # the truth with the contrast the result has at each size: what is left are noise, seams and shifted places
    like_it = _with_contrast(perfect, bands, fine)
    left = (lum - like_it) * body
    left = left - cv2.GaussianBlur(left, (0, 0), 12.0)
    noise_disk = 100 * _noise_of(lum, region) / disk
    invented = 100 * math.sqrt(float((rest ** 2).sum() / (region ** 2).sum())) / disk
    # hard edges of the truth (rings, craters), a little out of place, would look like seams
    edges = (np.abs(perfect - cv2.GaussianBlur(perfect, (0, 0), 3.0)) > 0.12 * disk).astype(np.uint8)
    calm = region * (cv2.dilate(edges, np.ones((9, 9), np.uint8)) == 0)
    seam, sure = _seam(left, calm, max(12, int(round(6 * truth.limit / fine))), min(truth.limit / fine, 2.7 * truth.enlarge),
                       1e-5 * disk)
    window = max(6.0, 5 * truth.limit / fine)
    if truth.empty:
        places = np.full((*shape, 2), np.nan, np.float32)
        position = position_max = 0.0
    else:
        places = _positions(lum, like_it, region, window)
        # (a blurred limb looks shifted when nothing is: only the inner disk counts. And a shift of everything is no error)
        inner = region > 0.5
        if not truth.surface and truth.info["shot"]["key"] != "saturn":
            inner &= _radius_map(truth.outline.scaled(truth.enlarge), shape) < 0.8
        places -= np.median(places[inner], axis=0)
        v = np.hypot(places[..., 0], places[..., 1])[inner] * fine
        position, position_max = float(np.sqrt(np.mean(v ** 2))), float(np.percentile(v, 99))
    colours, colour_shift = {}, {}
    if fitted.ndim == 3:
        green = None
        for c, name in ((1, "green"), (0, "red"), (2, "blue")):
            one = np.ascontiguousarray(fitted[..., c])
            if not truth.empty:
                colours[name] = round(_number(_bands(one, truth.perfect[..., c], region, fine, truth.limit)[0], kind), 1)
            mm = _refine(truth.diffraction[..., c], one, np.array([[1.0, 0, 0], [0, 1.0, 0]]), covered.astype(np.float32),
                         (3.0,), turn_and_size=False)[0]
            at = mm[:, 2] * fine
            if green is None:
                green = at
            else:
                colour_shift[name] = [round(float(v), 3) for v in at - green]
    return Score(kind, number, None if truth.empty else _finest(bands), bands, ring_in, ring_out, 100 * seam / disk, sure,
                 invented, noise_disk, noise_sky,
                 position, position_max, colour_shift, found, colours, _moons(fitted, truth, covered),
                 None if truth.empty else _strength(bands),
                 None if truth.empty else _rims(lum, perfect, region, truth.limit / fine, disk), None, places, fitted)


def _number(bands: list[dict], kind: str) -> float:
    use = [b for b in bands[:COUNTED] if b["signal"] > 0]
    if not use:
        return 0.0
    if kind == "stack":
        return 100 * float(np.mean([max(0.0, b["likeness"]) ** 2 for b in use]))
    return 100 * float(np.mean([min(1.0, max(0.0, 1 - b["error"])) for b in use]))


def _noise_of(a: np.ndarray, region: np.ndarray) -> float:
    """Pixel noise from the finest structure (Immerkaer 1996), which on the truth's finer pixels holds no detail; as if it were
    white."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    v = cv2.filter2D(a, cv2.CV_32F, k)[region > 0.5]
    return float(1.4826 * np.median(np.abs(v)) / 6)


def _with_contrast(perfect: np.ndarray, bands: list[dict], fine: float) -> np.ndarray:
    h, w = perfect.shape
    H, W = cv2.getOptimalDFTSize(h + 32), cv2.getOptimalDFTSize(w + 32)
    f = np.hypot(np.fft.fftfreq(W)[None, :], np.fft.fftfreq(H)[:, None]) / fine
    use = [b for b in bands if b["signal"] > 0]
    x = [1 / math.sqrt(b["size_arcsec"][0] * b["size_arcsec"][1]) for b in use][::-1]
    y = [float(np.clip(b["contrast"], 0, 1.5)) if b["likeness"] > 0.2 else 0.0 for b in use][::-1]
    k = np.interp(f, [0.0, *x, 1.15 / use[0]["size_arcsec"][0] if use else 1.0], [1.0, *y, 0.0])
    kernel = cv2.dft(np.fft.ifft2(k).real.astype(np.float32))
    big = cv2.copyMakeBorder(perfect, 16, H - h - 16, 16, W - w - 16, cv2.BORDER_REFLECT)
    return cv2.dft(cv2.mulSpectrums(cv2.dft(big), kernel, 0),
                   flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)[16:16 + h, 16:16 + w]


# --- recordings without a truth -------------------------------------------------------------------------------------


def halves(stack: Stack, limit: float = 0.5) -> dict:
    """How well the two halves of a stack agree: for recordings whose truth nobody knows. "curve": [period px, likeness of the
    halves] from fine to coarse; "detail_px" (and "detail_arcsec"): the finest size on which they agree better than `limit`;
    "number" 0..100: the likeness of the whole stack to an endless one that follows from the halves (2 c / (1 + c)), averaged
    over the sizes from 2.5 to 20 px of the recording."""
    from ..core.agree import ring_correlation

    lum = _luma(stack.image)
    enlarge = float(stack.settings.enlarge or 1.0)
    if stack.surface or stack.outline is None:
        some = stack.weight[stack.weight > 0]
        mask = stack.weight > 0.5 * float(np.median(some)) if some.size else np.ones(lum.shape, bool)
        mask = cv2.erode(np.pad(mask.astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
    else:
        mask = _radius_map(stack.outline, lum.shape) < 0.92
    a, b = (_flat(_luma(p), mask, 20 * enlarge) for p in (stack.half_a, stack.half_b))
    freq, frc, _ = ring_correlation(a, b, mask)
    period = 1 / freq
    k = 3
    smooth = np.convolve(np.pad(frc, k // 2, "edge"), np.ones(k) / k, "valid")
    good = smooth >= limit
    below = np.flatnonzero(~good & (period < 40 * enlarge))
    detail = float(period[max(0, below[0] - 1)] if len(below) else period[-1])
    use = (period >= 2.5 * enlarge) & (period <= 20 * enlarge)
    c = np.clip(smooth[use], 0, 1)
    out = {"number": 100 * float(np.average(2 * c / (1 + c), weights=1 / freq[use])), "detail_px": detail / enlarge,
           "curve": [[round(float(p), 2), round(float(v), 4)] for p, v in zip(period[::-1], smooth[::-1])]}
    if stack.scale:
        out["detail_arcsec"] = detail * stack.scale
    return out


def _flat(p: np.ndarray, mask: np.ndarray, size: float) -> np.ndarray:
    k = mask.astype(np.float32)
    return p - cv2.GaussianBlur(p * k, (0, 0), size) / np.maximum(cv2.GaussianBlur(k, (0, 0), size), 1e-3)

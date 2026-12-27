"""Where each part of a frame belongs on the reference picture: one move for the whole frame, then one for each alignment
patch, then a smooth bending between the patches.

The method is the common one of lucky imaging (patches matched by normalised cross-correlation, Lewis 1995, "Fast normalized
cross-correlation"; a peak found below a pixel by a parabola), written from the papers and from scratch."""
from __future__ import annotations

import cv2
import numpy as np

from ..model import Outline
from .frames import band, noise_gain

SIGMA = 1.5  # smoothing before matching, px
GLOBAL_SIDE = 160  # the whole-frame move is found on a picture of about this size
GLOBAL_REACH = 3  # ... within this many of its pixels around the first guess
MIN_MATCH = 0.15  # a match below this says nothing
HALF_FROM = 64  # patches from this side on are matched at half size
AIM = 0.4  # px: how surely a patch must be placed in one frame to be used
SURE = 6.5  # the expected error of a patch is this many times the least possible for noise that differs from pixel to pixel:
# after the smoothing the noise of neighbours is alike, and the 3 x 3 fit adds its own (measured on made-up frames)
FOLLOW = 0.15  # how much a patch follows its neighbours: 0 not at all, 1 as much as itself when its own match is perfect


def auto_patch(surface: bool, outline: Outline | None, h: int, w: int) -> int:
    """Side of the smallest alignment patches when the user did not choose: a tenth of the planet, a twentieth of a surface
    picture. Where so small a patch cannot be placed surely, larger ones are used (place_patches)."""
    p = min(h, w) / 20 if surface or outline is None else 2 * outline.radius / 10
    return int(np.clip(8 * round(p / 8), 24, 64))


def whole_size(size: float) -> int:
    """A patch side the program can use: a multiple of 8, at least 16."""
    return max(16, int(size) // 8 * 8)


def wide_for(size: int) -> int:
    return max(15, size) | 1


def grid(h: int, w: int, step: int) -> tuple[int, int]:
    """Number of grid points down and across. Point k is at (k + 0.5) * step - 0.5."""
    return -(-h // step), -(-w // step)


def place_patches(ref: np.ndarray, size: int, noise: float, frames: int, bayer: bool, object_level: float,
                  errors: bool = False) -> np.ndarray:
    """Alignment patches where a single frame can be matched to the reference: (m, 3) of centre x, centre y, side.

    For each place the smallest patch is taken, of `size`, twice or four times that, whose place in a frame can be found to
    AIM pixels in spite of the frame's noise: the more detail a patch holds, the smaller it can be. How well follows from
    the detail's steepness and the noise (the least error any method can reach for a shift: Kay 1993, "Fundamentals of
    statistical signal processing: estimation theory", for a known shape in noise). A patch must also lie on the object by
    a third at least. errors: also give the expected error of each patch, px (m, 4)."""
    size = whole_size(size)
    h, w = ref.shape
    step = size // 2
    wide = wide_for(size)
    b = band(ref, SIGMA, wide)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8
    noise_power = noise_gain(bayer, SIGMA, wide) * noise * noise
    slope_noise = noise_slope(bayer, SIGMA, wide) * noise * noise / max(frames, 1)  # the reference's own noise looks like detail
    smooth = cv2.GaussianBlur(ref, (0, 0), 2)
    obj = (smooth > object_level).astype(np.float32)
    floor = (0.002 * float(np.quantile(smooth, 0.995))) ** 2
    ny, nx = grid(h, w, step)
    free = np.ones((ny, nx), bool)
    out = []
    for mult in (1, 2, 4):
        side = size * mult
        if side > 0.8 * min(h, w) and mult > 1:
            break
        area = float(side * side)
        xx = cv2.boxFilter(gx * gx, -1, (side, side), normalize=False) - area * slope_noise
        yy = cv2.boxFilter(gy * gy, -1, (side, side), normalize=False) - area * slope_noise
        xy = cv2.boxFilter(gx * gy, -1, (side, side), normalize=False)
        top = 0.5 * (xx + yy) + np.sqrt(0.25 * (xx - yy) ** 2 + xy * xy)  # in the direction the patch holds best
        share = cv2.blur(obj, (side, side))
        for j in range(0, ny, mult):
            for i in range(0, nx, mult):
                cx, cy = (i + mult / 2) * step - 0.5, (j + mult / 2) * step - 0.5  # in the middle of the grid points it covers
                x0, y0 = int(cx + 0.5) - side // 2, int(cy + 0.5) - side // 2
                if x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h or not free[j:j + mult, i:i + mult].all():
                    continue
                t = float(top[int(cy + 0.5), int(cx + 0.5)])
                if t <= area * floor / 16 or share[int(cy + 0.5), int(cx + 0.5)] < 0.3:
                    continue
                error = SURE * (noise_power / t) ** 0.5
                if error <= AIM:
                    out.append((cx, cy, side, error))
                    free[j:j + mult, i:i + mult] = False
    out = np.array(out, np.float32).reshape(-1, 4)
    return out if errors else np.ascontiguousarray(out[:, :3])


def noise_slope(bayer: bool, sigma: float, wide: int) -> float:
    """How much of the pixel noise's power shows up as slope after luma() and band(): measured on made-up noise."""
    from .frames import _SMOOTH
    rng = np.random.default_rng(2)
    f = rng.standard_normal((256, 256)).astype(np.float32)
    if bayer:
        f = cv2.sepFilter2D(f, cv2.CV_32F, _SMOOTH, _SMOOTH)
    g = cv2.Sobel(band(f, sigma, wide), cv2.CV_32F, 1, 0, ksize=3) / 8
    return float(np.mean(g[32:-32, 32:-32] ** 2))


def peak(res: np.ndarray) -> tuple[float, float, float, bool]:
    """The highest point of a correlation surface, below a pixel: x, y, height, and whether it is inside (not on the rim).

    A curved surface (with its tilt between x and y, so that a slanted ridge is found too) is laid through the 3 x 3 values
    around the highest one by least squares."""
    _, c, _, (px, py) = cv2.minMaxLoc(res)
    h, w = res.shape
    if px < 1 or py < 1 or px > w - 2 or py > h - 2:
        return float(px), float(py), float(c), False
    (a00, a01, a02), (a10, a11, a12), (a20, a21, a22) = res[py - 1:py + 2, px - 1:px + 2].tolist()  # plain numbers: much quicker
    left, mid, right = a00 + a10 + a20, a01 + a11 + a21, a02 + a12 + a22
    top, row, bottom = a00 + a01 + a02, a10 + a11 + a12, a20 + a21 + a22
    b, cc = (right - left) / 6, (bottom - top) / 6
    d, f = (left + right - 2 * mid) / 6, (top + bottom - 2 * row) / 6
    e = (a00 + a22 - a02 - a20) / 4
    det = 4 * d * f - e * e
    if d < 0 and f < 0 and det > 1e-12:
        dx, dy = (-2 * f * b + e * cc) / det, (-2 * d * cc + e * b) / det
        if abs(dx) <= 1 and abs(dy) <= 1:
            return px + dx, py + dy, float(c), True
    dx = 0.5 * (a10 - a12) / min(a10 - 2 * a11 + a12, -1e-9)
    dy = 0.5 * (a01 - a21) / min(a01 - 2 * a11 + a21, -1e-9)
    return px + min(0.5, max(-0.5, dx)), py + min(0.5, max(-0.5, dy)), float(c), True


def shift_between(a: np.ndarray, b: np.ndarray, box: tuple[int, int, int, int], reach: int = 4) -> tuple[float, float, float]:
    """Where the content of `a` inside box (x0, y0, x1, y1) is found in `b`: dx, dy and how good the match is (0..1)."""
    x0, y0, x1, y1 = box
    h, w = a.shape
    x0, y0, x1, y1 = max(x0, reach), max(y0, reach), min(x1, w - reach), min(y1, h - reach)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0, 0.0, 0.0
    res = cv2.matchTemplate(b[y0 - reach:y1 + reach, x0 - reach:x1 + reach], a[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    px, py, c, inside = peak(res)
    if not inside or not np.isfinite(c):
        return 0.0, 0.0, 0.0
    return px - reach, py - reach, c


class Reference:
    """A reference picture made ready for matching frames to it."""

    def __init__(self, lum: np.ndarray, patches: np.ndarray, size: int, box: tuple[int, int, int, int] | None = None) -> None:
        """lum: the reference, (h, w). patches: (m, 3) centre x, centre y, side. box: where the object is (x0, y0, x1, y1),
        None: the middle of the picture."""
        h, w = lum.shape
        self.h, self.w, self.size = h, w, size
        self.wide = wide_for(size)
        self.lum = lum
        self.bp = band(lum, SIGMA, self.wide)
        self.bp2 = self._half(lum)
        self.gf = max(1, round(max(h, w) / GLOBAL_SIDE))
        self.sw, self.sh = w // self.gf, h // self.gf
        self.swide = max(9, self.wide // self.gf) | 1
        self.small = self._small(lum)
        if box is None:
            box = (int(0.15 * w), int(0.15 * h), int(0.85 * w), int(0.85 * h))
        self.box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
        g = self.gf
        self.sbox = (self.box[0] // g, self.box[1] // g, -(-self.box[2] // g), -(-self.box[3] // g))
        self.patches = np.asarray(patches, np.float32).reshape(-1, 3)
        self.tpl = []
        for cx, cy, side in self.patches:
            side = int(side)
            x0, y0 = int(cx + 0.5) - side // 2, int(cy + 0.5) - side // 2
            f = 2 if side >= HALF_FROM else 1  # large patches are matched on the half-size picture: as exact, and quicker
            src = self.bp2 if f == 2 else self.bp
            self.tpl.append((x0 // f, y0 // f, side // f, f, np.ascontiguousarray(src[y0 // f:(y0 + side) // f, x0 // f:(x0 + side) // f])))
        self.hold = np.array([_hold(t[4]) for t in self.tpl], np.float32).reshape(-1, 3)
        self.factors = {t[3] for t in self.tpl}

    def _half(self, lum: np.ndarray) -> np.ndarray:
        """The picture the patches are matched on: half the size (the smoothing leaves nothing finer), with the slow
        changes of brightness taken out."""
        h2, w2 = self.h // 2, self.w // 2
        g = cv2.GaussianBlur(lum, (0, 0), SIGMA)
        s = cv2.resize(g[:h2 * 2, :w2 * 2], (w2, h2), interpolation=cv2.INTER_AREA)
        return band(s, 0, self.wide // 2)

    def _small(self, lum: np.ndarray) -> np.ndarray:
        s = cv2.resize(lum[:self.sh * self.gf, :self.sw * self.gf], (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        return band(s, 1.0, self.swide)

    def whole(self, lum: np.ndarray, ox: float, oy: float, fine: bool = False) -> tuple[float, float, float]:
        """The move of the whole frame: a point (x, y) of the reference is at (x + ox, y + oy) in the frame. Given the first
        guess; gives the better one and how good the match is (0 when the guess was kept)."""
        g, r = self.gf, GLOBAL_REACH
        fs = self._small(lum)
        nx, ny = int(round(ox / g)), int(round(oy / g))
        x0, y0 = max(self.sbox[0], r - nx), max(self.sbox[1], r - ny)
        x1, y1 = min(self.sbox[2], self.sw - r - nx), min(self.sbox[3], self.sh - r - ny)
        c = 0.0
        if x1 - x0 >= 12 and y1 - y0 >= 12:
            res = cv2.matchTemplate(fs[y0 + ny - r:y1 + ny + r, x0 + nx - r:x1 + nx + r], self.small[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
            px, py, c, inside = peak(res)
            if inside and c >= MIN_MATCH:
                ox, oy = (nx + px - r) * g, (ny + py - r) * g
            else:
                c = 0.0
        if fine and g > 1:
            r = 2
            nx, ny = int(round(ox)), int(round(oy))
            x0, y0 = max(self.box[0], r - nx), max(self.box[1], r - ny)
            x1, y1 = min(self.box[2], self.w - r - nx), min(self.box[3], self.h - r - ny)
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                fb = band(lum[y0 + ny - r:y1 + ny + r, x0 + nx - r:x1 + nx + r], SIGMA, self.wide)
                res = cv2.matchTemplate(fb, self.bp[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
                px, py, c2, inside = peak(res)
                if inside and c2 >= MIN_MATCH:
                    ox, oy, c = nx + px - r, ny + py - r, c2
        return float(ox), float(oy), float(c)

    def local(self, lum: np.ndarray, ox: float, oy: float, reach: int, pdx: np.ndarray | None = None, pdy: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each patch: how far it is from where the whole-frame move (and the expected extra move pdx, pdy) puts it,
        and how good the match is (0: none)."""
        m = len(self.tpl)
        dx, dy, conf = np.zeros(m, np.float32), np.zeros(m, np.float32), np.zeros(m, np.float32)
        if m == 0:
            return dx, dy, conf
        pics = {f: (self._half(lum) if f == 2 else band(lum, SIGMA, self.wide)) for f in self.factors}
        for k, (x0, y0, side, f, tpl) in enumerate(self.tpl):
            fb = pics[f]
            h, w = fb.shape
            r = -(-reach // f)
            ex = ox + (0.0 if pdx is None else float(pdx[k]))
            ey = oy + (0.0 if pdy is None else float(pdy[k]))
            nx, ny = int(round(ex / f)), int(round(ey / f))
            wx, wy = x0 + nx - r, y0 + ny - r
            if wx < 0 or wy < 0 or wx + side + 2 * r > w or wy + side + 2 * r > h:
                continue
            res = cv2.matchTemplate(fb[wy:wy + side + 2 * r, wx:wx + side + 2 * r], tpl, cv2.TM_CCOEFF_NORMED)
            px, py, c, inside = peak(res)
            if inside and c >= MIN_MATCH:
                dx[k], dy[k], conf[k] = f * (nx + px - r) - ex, f * (ny + py - r) - ey, c * c
        return dx, dy, conf


def _hold(tpl: np.ndarray) -> tuple[float, float, float]:
    """In which directions a patch can be placed: (xx, xy, yy) of a 2 x 2 table, 1 in the direction it holds best. A patch on
    the limb holds across the limb and hardly along it (structure tensor: Foerstner 1986; Harris & Stephens 1988)."""
    gx, gy = cv2.Sobel(tpl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tpl, cv2.CV_32F, 0, 1, ksize=3)
    xx, xy, yy = float((gx * gx).sum()), float((gx * gy).sum()), float((gy * gy).sum())
    top = 0.5 * (xx + yy) + (0.25 * (xx - yy) ** 2 + xy * xy) ** 0.5
    return (xx / top, xy / top, yy / top) if top > 0 else (1.0, 0.0, 1.0)


def _solve(axx: np.ndarray, axy: np.ndarray, ayy: np.ndarray, bx: np.ndarray, by: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    det = np.maximum(axx * ayy - axy * axy, 1e-12)
    return (ayy * bx - axy * by) / det, (axx * by - axy * bx) / det


_K3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16


class Field:
    """The bending between the patches: values on a coarse grid, smooth in between."""

    def __init__(self, h: int, w: int, size: int, patches: np.ndarray) -> None:
        self.h, self.w, self.step = h, w, whole_size(size) // 2
        self.ny, self.nx = grid(h, w, self.step)
        p = np.asarray(patches, np.float32).reshape(-1, 3)
        # a patch of 2 or 4 times the smallest side speaks for the 2 x 2 or 4 x 4 grid points around its middle
        self.j, self.i, self.k = [], [], []
        for k, (cx, cy, side) in enumerate(p):
            m = max(1, int(round(side / (2 * self.step))))
            i0, j0 = int(round((cx + 0.5) / self.step - m / 2)), int(round((cy + 0.5) / self.step - m / 2))
            for dj in range(m):
                for di in range(m):
                    if 0 <= j0 + dj < self.ny and 0 <= i0 + di < self.nx:
                        self.j.append(j0 + dj)
                        self.i.append(i0 + di)
                        self.k.append(k)
        self.j, self.i, self.k = (np.array(v, np.int64) for v in (self.j, self.i, self.k))
        self.m = len(p)
        self.per_patch = np.maximum(np.bincount(self.k, minlength=self.m), 1)
        self.xs, self.ys = np.meshgrid(((np.arange(self.nx) + 0.5) * self.step - 0.5).astype(np.float32),
                                       ((np.arange(self.ny) + 0.5) * self.step - 0.5).astype(np.float32))

    def at_patches(self, a: np.ndarray) -> np.ndarray:
        """Grid values averaged over each patch."""
        return (np.bincount(self.k, a[self.j, self.i], self.m) / self.per_patch).astype(np.float32)

    def nodes(self, dx: np.ndarray, dy: np.ndarray, conf: np.ndarray, hold: np.ndarray | None = None, limit: float = 1.5
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Patch moves put on the grid: each patch counts in the directions it can hold (`hold`, from the reference), doubtful
        patches follow their neighbours, points without a patch are filled in from the patches around and fade to no move far
        from any. Gives x, y and how well each grid point is known."""
        shape = (self.ny, self.nx)
        vx, vy, c, hxx, hxy, hyy = (np.zeros(shape, np.float32) for _ in range(6))
        k = self.k
        vx[self.j, self.i], vy[self.j, self.i], c[self.j, self.i] = dx[k], dy[k], conf[k]
        if hold is None:
            hxx[self.j, self.i] = hyy[self.j, self.i] = 1
        else:
            hxx[self.j, self.i], hxy[self.j, self.i], hyy[self.j, self.i] = hold[k, 0], hold[k, 1], hold[k, 2]

        def blur(a: np.ndarray) -> np.ndarray:
            return cv2.filter2D(a, -1, _K3, borderType=cv2.BORDER_CONSTANT)

        for turn in range(3):
            axx, axy, ayy = c * hxx, c * hxy, c * hyy
            bx, by = axx * vx + axy * vy, axy * vx + ayy * vy
            n = blur(c)
            nxx, nxy, nyy = blur(axx) + 1e-4, blur(axy), blur(ayy) + 1e-4
            sx, sy = _solve(nxx, nxy, nyy, blur(bx), blur(by))
            ex, ey = vx - sx, vy - sy
            far = (hxx * ex * ex + 2 * hxy * ex * ey + hyy * ey * ey > limit * limit) & (c > 0)
            if turn == 2 or not far.any():
                break
            c[far] = 0
        lam = FOLLOW
        vx, vy = _solve(axx + lam, axy, ayy + lam, bx + lam * sx, by + lam * sy)
        known = np.minimum(c + n, 1.0)
        if (known < 1e-3).any():
            wide = cv2.GaussianBlur(known, (0, 0), 1.5, borderType=cv2.BORDER_CONSTANT)
            fx = cv2.GaussianBlur(known * vx, (0, 0), 1.5, borderType=cv2.BORDER_CONSTANT) / (wide + 0.03)
            fy = cv2.GaussianBlur(known * vy, (0, 0), 1.5, borderType=cv2.BORDER_CONSTANT) / (wide + 0.03)
            vx, vy = known * vx + (1 - known) * fx, known * vy + (1 - known) * fy
        return vx, vy, known

    def dense(self, v: np.ndarray, enlarge: float, out_h: int, out_w: int, smooth: bool = True) -> np.ndarray:
        """Grid values on every pixel of a picture `enlarge` times the recording's size."""
        s = self.step * enlarge
        full = cv2.resize(v, (int(round(self.nx * s)), int(round(self.ny * s))),
                          interpolation=cv2.INTER_CUBIC if smooth else cv2.INTER_LINEAR)
        if full.shape[0] < out_h or full.shape[1] < out_w:
            full = cv2.copyMakeBorder(full, 0, max(0, out_h - full.shape[0]), 0, max(0, out_w - full.shape[1]), cv2.BORDER_REPLICATE)
        return full[:out_h, :out_w]

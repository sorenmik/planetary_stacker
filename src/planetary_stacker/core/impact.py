"""Something hit the planet: a flash of light of a second or two, at one place of the disk.

Several times a decade somebody records one on Jupiter: a body of some 10 m burns up in its atmosphere. In the recording a spot
as small as the seeing allows gets brighter within some tenths of a second, fades a little slower, and is gone after 1 to 6
seconds. It is not seen in the stack (a second of three minutes), and hardly while recording. So `analyse` lets every frame be
looked at here on its way.

How (all of it our own; the program DeTeCt by Marc Delcroix, which does the same for whole archives, was not copied from):

1. Every frame is made small (`Watch.small`): the planet is laid on the same cells in every frame, about as large as the
   seeing's blur, and divided by the frame's brightness. Frames are averaged over BIN_S seconds.
2. Each cell is compared with itself: with its median over the seconds around (WINDOW_S), so what is always there (belts,
   moons, their shadows, dust) and what changes slowly (rotation, clouds, focusing) drops out. What a cell gained is compared
   with the ring of cells around it, as a flash is a point, and with how much this cell flickers anyway (`_search`).
3. What stands out is looked at in the full frames (`_look_closer`): it must be a round spot that comes and goes, stays where it
   is on the planet, and is neither fixed on the sensor nor many times larger than the blur.

It finds a flash, not its reason: an impact is only sure when somebody else recorded it as well. That is why it is called "possible
impact" everywhere."""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

LOOK = True  # the window's setting "Look for impacts"; the command line has --no-impacts
CELLS = 64  # across the planet
BIN_S = 0.12
WINDOW_S = 24.0  # a cell's usual light is its median over so many seconds ...
STEP_S = 10.0  # ... which are searched in steps of so many, with the rest before and after
LENGTHS_S = (0.24, 0.72, 2.0)  # a flash is looked for as a mean over each of these
SIGMA = 7.0  # times a cell's usual flicker
LEAST = 0.015  # of the disk's brightness: fainter is not looked at, however quiet the cell is
ALONE = 1.5  # times what stands out anywhere else on the disk at the same moment: the seeing changes many places at once
SHORTEST_S, LONGEST_S = 0.2, 8.0  # at half of its height
FEWEST = 4  # frames at half of its height
GAP_S = 0.5  # a longer step from one frame to the next is a gap: what happened in it is not known
MOST = 5  # in one recording; when there are more, something else is wrong with it
MOST_FRAMES = 600  # that are looked at closer
LARGEST = 0.16  # of the diameter: a larger spot is no flash (the blur is some 0.02 to 0.06)
LONGER = 1.8  # times as long as wide is no spot
STILL_LIT = 0.45  # a flash is darker than this part of itself just before it or just after it; what flies through is not
ROW_S = 30.0  # lights in a row on a straight line within so many seconds are one that flies through


class Watch:
    """Looks at the frames of one recording as they come by."""

    def __init__(self, x0: float, y0: float, diameter: float, times: np.ndarray | None, n: int, fps: float | None) -> None:
        """x0, y0, diameter: the planet on the reference picture, px (a rough diameter will do)."""
        self.x0, self.y0, self.diameter = float(x0), float(y0), float(diameter)
        self.cell = max(1, int(round(diameter / CELLS)))
        self.side = int(math.ceil(1.16 * diameter / self.cell)) | 1  # cells: the planet and a little sky
        self.t = np.asarray(times, np.float64) if times is not None else np.arange(n) / float(fps or 30.0)
        self.found: list[dict] = []
        self._maps: list[np.ndarray] = []  # the averages over BIN_S ...
        self._at: list[float] = []  # ... their times ...
        self._sum: np.ndarray | None = None
        self._count, self._began, self._time, self._done = 0, 0.0, 0.0, -math.inf
        self._bright: list[float] = []
        self._lock = threading.Lock()

    def small(self, lum: np.ndarray, cx: float, cy: float, low: float, brightness: float) -> np.ndarray | None:
        """The planet of one frame on the cells, 1.0 = the disk's mean brightness (called in several threads)."""
        if not brightness > 0:
            return None
        s = self.side * self.cell
        p = cv2.getRectSubPix(lum, (s, s), (float(cx), float(cy)))
        m = cv2.resize(p, (self.side, self.side), interpolation=cv2.INTER_AREA)
        return cv2.addWeighted(m, 1.0 / brightness, m, 0.0, -low / brightness)

    def add(self, i: int, small: np.ndarray | None, brightness: float) -> None:
        """The frames in their order."""
        if small is None:
            return
        self._bright.append(brightness)
        if len(self._bright) > 200:
            del self._bright[:100]
        if brightness < 0.5 * float(np.median(self._bright)):  # a cloud: mostly noise
            return
        t = float(self.t[i])
        if self._count and not 0 <= t - self._began < BIN_S:
            self._close()
        if not self._count:
            self._sum, self._began, self._time = np.zeros_like(small), t, 0.0
        self._sum += small
        self._count += 1
        self._time += t

    def _close(self) -> None:
        self._maps.append(self._sum / self._count)
        self._at.append(self._time / self._count)
        self._count = 0
        while self._at[-1] - self._at[0] >= WINDOW_S:
            self._block(last=False)

    def _block(self, last: bool) -> None:
        """Searches the oldest seconds that are kept, and lets go of those that are not needed any more."""
        at = np.array(self._at)
        inside = at < at[0] + WINDOW_S if not last else np.ones(len(at), bool)
        margin = (WINDOW_S - STEP_S) / 2
        until = math.inf if last else at[0] + WINDOW_S - margin
        for f in search(np.stack(self._maps)[inside], at[inside]):
            if self._done <= f["t"] < until:
                self.found.append(f)
        self._done = until
        if not last:
            drop = int(np.searchsorted(at, at[0] + STEP_S))
            del self._maps[:drop], self._at[:drop]

    def finish(self) -> list[dict]:
        """What stood out, as `search` describes it."""
        if self._count:
            self._maps.append(self._sum / self._count)
            self._at.append(self._time / self._count)
            self._count = 0
        if self._maps:
            self._block(last=True)
        self._maps, self._at = [], []
        return self.found


def _spread(a: np.ndarray) -> np.ndarray:
    """The usual size of what varies around 0 along the first axis."""
    return 1.4826 * np.median(np.abs(a), axis=0)


def _running(a: np.ndarray, k: int) -> np.ndarray:
    """The mean of k values in a row, along the first axis; as many as there were (fewer values count at the ends)."""
    if k <= 1:
        return a
    c = np.cumsum(np.concatenate([np.zeros_like(a[:1], np.float64), a.astype(np.float64)]), axis=0)
    n = len(a)
    lo = np.clip(np.arange(n) - (k - 1) // 2, 0, n)
    hi = np.clip(np.arange(n) + k // 2 + 1, 0, n)
    return ((c[hi] - c[lo]) / (hi - lo).reshape(-1, *[1] * (a.ndim - 1))).astype(np.float32)


def _gaps(at: np.ndarray, each: float) -> np.ndarray:
    """Which steps between these times are gaps. each: the usual step, s (that of a slow camera is no gap)."""
    return np.diff(at) > max(GAP_S, 3 * each)


def _lasted(at: np.ndarray, each: float) -> float:
    """From the first of these times to the last, s: a gap counts as one usual step, for nobody saw what was there."""
    return float(np.where(_gaps(at, each), each, np.diff(at)).sum())


def points(maps: np.ndarray) -> np.ndarray:
    """What each cell gained against its usual light, less what the ring around it gained: (m, g, g)."""
    d = maps - np.median(maps, axis=0)
    out = np.empty_like(d)
    for k in range(len(d)):  # 3 x 3 against the ring from there to 9 x 9
        inner, outer = cv2.blur(d[k], (3, 3)), cv2.blur(d[k], (9, 9))
        out[k] = inner - (81 * outer - 9 * inner) / 72
    return out


def search(maps: np.ndarray, at: np.ndarray) -> list[dict]:
    """maps: (m, g, g), at: their times, s. Every place that lit up and went out again: "t" (its brightest moment), "x", "y"
    (cells), "seconds" (at half of its height), "peak" (of the disk's brightness, on a cell), "sigma"."""
    m = len(maps)
    if m < 12 or at[-1] - at[0] < 2.0:
        return []
    each = float(np.median(np.diff(at)))
    level = np.median(maps, axis=0)
    disk = cv2.dilate((level > 0.2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # (and the blur beyond the limb)
    d = points(maps)
    found: list[dict] = []
    for length in LENGTHS_S:
        k = max(1, int(round(length / each)))
        if k > 1 and k > m // 4:
            continue
        r = _running(d, k)
        r = r - np.median(r, axis=0)
        noise = _spread(r)
        noise = np.maximum(noise, 0.5 * float(np.median(noise[disk])) if disk.any() else 0.0) + 1e-6
        s = np.where(disk, r / noise, 0.0)
        for _ in range(MOST + 1):
            j = int(np.argmax(np.where(r >= LEAST, s, 0.0)))
            i, y, x = np.unravel_index(j, s.shape)
            top = float(s[i, y, x])
            if top < SIGMA or r[i, y, x] < LEAST:
                break
            near = np.zeros(disk.shape, bool)
            near[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = True
            elsewhere = float(np.where(near, 0.0, np.abs(s[max(0, i - k):i + k + 1]).max(0)).max())
            curve = _running(d[:, y, x], max(1, k // 2))
            f = _curve(curve, at, i)
            if f is not None and top >= ALONE * elsewhere:
                found.append({**f, "x": float(x), "y": float(y), "sigma": top})
            s[max(0, i - int(6 / each)):i + int(6 / each) + 1, near] = 0.0
    # the same flash found with several lengths: the clearest counts
    best: list[dict] = []
    for f in sorted(found, key=lambda f: -f["sigma"]):
        if not any(abs(f["t"] - b["t"]) < 4.0 and math.hypot(f["x"] - b["x"], f["y"] - b["y"]) < 6 for b in best):
            best.append(f)
    return best


def _curve(curve: np.ndarray, at: np.ndarray, i: int) -> dict | None:
    """The light of one place around its brightest moment i, if it came and went: "t", "seconds", "peak"."""
    near = np.abs(at - at[i]) < 1.0
    i = int(np.argmax(np.where(near, curve, -np.inf)))
    top = float(curve[i])
    if top <= 0:
        return None
    a = b = i
    while a > 0 and curve[a - 1] > 0.5 * top:
        a -= 1
    while b < len(curve) - 1 and curve[b + 1] > 0.5 * top:
        b += 1
    if a == 0 or b == len(curve) - 1:  # it was there from the start, or until the end: not known what it is
        return None
    each = float(np.median(np.diff(at)))
    seconds = _lasted(at[a:b + 1], each) + each
    # back to where it was, on both sides
    reach = max(1.5 * seconds, 1.0)
    before, after = curve[(at < at[a] - 0.7 * seconds) & (at > at[a] - 0.7 * seconds - reach)], \
        curve[(at > at[b] + 1.5 * seconds) & (at < at[b] + 1.5 * seconds + reach)]
    usual = [float(np.median(v)) for v in (before, after) if len(v) >= 2]
    if not usual or max(abs(v) for v in usual) > 0.35 * top \
            or not SHORTEST_S <= seconds <= LONGEST_S:
        return None
    return {"t": float(at[i]), "seconds": seconds, "peak": top}


def look_closer(src, event: dict, watch: Watch, x: np.ndarray, y: np.ndarray, good: np.ndarray, brightness: np.ndarray,
                low: np.ndarray) -> dict | None:
    """The full frames around what `search` found. None: that was no spot of light on the planet. Else it is told for good:

    "moves" (it flies through: no impact), "frame" (the brightest), "first", "last" (at half of its height), "time" (of the
    brightest, as the recording's times are), "seconds" (at half of its height), "x", "y" (on the reference picture), "dx",
    "dy" (from the planet's middle, as `analyse` measures it in every frame), "peak" (how much brighter than the disk's mean the
    spot was, 1.0 = as bright again), "size" (px, the spot at half of its height), "sigma"."""
    t, sec = event["t"], max(event["seconds"], 0.25)
    side = (watch.side - 1) / 2
    px, py = watch.x0 + (event["x"] - side) * watch.cell, watch.y0 + (event["y"] - side) * watch.cell
    reach = 1.5 * sec + max(2.0 * sec, 1.5)
    a, b = np.searchsorted(watch.t, (t - reach, t + reach))
    use = np.arange(a, b)
    use = use[good[a:b] & (brightness[a:b] > 0)]
    if len(use) < 12:
        return None
    if len(use) > MOST_FRAMES:  # fast cameras: enough of them, evenly
        use = use[np.unique(np.linspace(0, len(use) - 1, MOST_FRAMES).astype(int))]
    half = int(np.clip(7 * watch.cell, 12, 90))
    s = 2 * half + 1
    on_planet, on_sensor = np.empty((len(use), s, s), np.float32), np.empty((len(use), s, s), np.float32)
    mid = int(np.argmin(np.abs(watch.t[use] - t)))
    fixed = (px + float(x[use[mid]]) - watch.x0, py + float(y[use[mid]]) - watch.y0)
    for k, i in enumerate(use):
        lum = src.luma(src.frame(int(i)))
        at = px + float(x[i]) - watch.x0, py + float(y[i]) - watch.y0
        for out, (cx, cy) in ((on_planet, at), (on_sensor, fixed)):
            out[k] = (cv2.getRectSubPix(lum, (s, s), (cx, cy)) - low[i]) / brightness[i]
    u = watch.t[use]
    far = np.abs(u - t) > 1.5 * sec
    near = np.abs(u - t) <= 0.5 * sec
    if far.sum() < 4 or near.sum() < 2:
        return None
    gain = cv2.GaussianBlur(on_planet[near].mean(0) - on_planet[far].mean(0), (0, 0), 1.0)
    gain -= float(np.median(gain))
    core = gain[half - half // 2:half + half // 2 + 1, half - half // 2:half + half // 2 + 1]
    top = float(core.max())
    if top <= 0:
        return None
    qy, qx = (int(v) + half - half // 2 for v in np.unravel_index(int(np.argmax(core)), core.shape))
    count, label, stats, mids = cv2.connectedComponentsWithStats((gain > 0.5 * top).astype(np.uint8), connectivity=4)
    k = int(label[qy, qx])
    middle = mids[k]
    area, wide, high = (int(stats[k, c]) for c in (cv2.CC_STAT_AREA, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    size = 2 * math.sqrt(area / math.pi)
    edge = stats[k, cv2.CC_STAT_LEFT] == 0 or stats[k, cv2.CC_STAT_TOP] == 0 or stats[k, cv2.CC_STAT_LEFT] + wide == s \
        or stats[k, cv2.CC_STAT_TOP] + high == s
    if edge or size > LARGEST * watch.diameter or max(wide, high) > LONGER * min(wide, high) + 1.5 \
            or area < 0.45 * wide * high:
        return None  # a patch, a streak, a crescent (the limb, sharper for a moment): not a spot
    other = np.abs(gain)
    cv2.circle(other, (qx, qy), int(math.ceil(1.6 * size + 2)), 0.0, -1)
    if float(other.max()) > 0.6 * top:
        return None  # as much is going on beside it
    # fixed on the sensor (a hot pixel, dust under a planet that jumped)? Then it is sharper there than on the planet
    moved = np.hypot(x[use[near]] - np.mean(x[use[near]]), y[use[near]] - np.mean(y[use[near]]))
    if float(np.max(moved)) > 1.5:
        there = cv2.GaussianBlur(on_sensor[near].mean(0) - on_sensor[far].mean(0), (0, 0), 1.0)
        if float(there.max() - np.median(there)) > 1.25 * top:
            return None
    # its light, frame by frame: what is inside the spot against the ring around it
    yy, xx = np.mgrid[:s, :s].astype(np.float32)
    away = np.hypot(yy - middle[1], xx - middle[0])
    r = max(1.0, 0.5 * size)
    inside, ring = away <= r, (away > 2.2 * r + 1) & (away <= 4 * r + 2)
    curve = on_planet[:, inside].mean(1) - on_planet[:, ring].mean(1)
    curve = curve - float(np.median(curve[far]))
    each = max(float(np.median(np.diff(u))), 1e-3)
    many = max(1, int(round(max(0.08, 0.25 * sec) / each)))  # (the seeing makes it flicker)
    parts = np.split(curve, np.flatnonzero(_gaps(u, each)) + 1)  # (so that no light gets across a gap)
    soft = np.concatenate([_running(p, many) for p in parts])
    k = int(np.argmax(np.where(np.abs(u - t) <= sec, soft, -np.inf)))
    peak = float(soft[k])
    if peak < 5 * float(_spread(soft[far])) or peak <= 0:
        return None
    a = b = k
    while a > 0 and soft[a - 1] > 0.5 * peak:
        a -= 1
    while b < len(u) - 1 and soft[b + 1] > 0.5 * peak:
        b += 1
    seconds = _lasted(u[a:b + 1], each)
    if b - a + 1 < FEWEST or not SHORTEST_S <= seconds <= LONGEST_S:
        return None

    def spot(part: slice) -> tuple[int, int, float]:
        """Where these frames are brightest near the place, and how bright."""
        g = cv2.GaussianBlur(on_planet[part].mean(0) - on_planet[far].mean(0), (0, 0), max(1.0, 0.3 * size))
        g = np.where(away <= max(3 * size, 6), g - float(np.median(g[ring])), -np.inf)
        j, i = np.unravel_index(int(np.argmax(g)), g.shape)
        return int(j), int(i), float(g[j, i])

    # does it stay where it is? A satellite, a bird or an insect moves on: while it is lit ...
    lit = b - a + 1
    third = max(1, lit // 3)
    (y1, x1, _), (y2, x2, _) = spot(slice(a, a + third)), spot(slice(b + 1 - third, b + 1))
    moves = math.hypot(y1 - y2, x1 - x2) > max(1.2 * size, 3.0)
    if a >= 2 and len(u) - b > 3:  # ... and just before and after it is as bright on one side of the place and on the other
        (y1, x1, v1), (y2, x2, v2) = spot(slice(max(0, a - lit), a)), spot(slice(b + 1, b + 1 + lit))
        moves |= min(v1, v2) > STILL_LIT * spot(slice(a, b + 1))[2] and math.hypot(y1 - y2, x1 - x2) > max(0.8 * size, 2.0)
    bright = float(on_planet[max(a, k - 1):min(b, k + 1) + 1].mean(0)[inside].mean() - on_planet[far].mean(0)[inside].mean())
    mx, my = (float(v) - half for v in middle)
    return {"moves": bool(moves), "frame": int(use[k]), "first": int(use[a]), "last": int(use[b]), "time": float(u[k]),
            "seconds": round(seconds, 2), "x": round(px + mx, 2), "y": round(py + my, 2),
            "dx": round(px + mx - watch.x0, 2), "dy": round(py + my - watch.y0, 2),
            "peak": round(bright, 3), "size": round(size, 1), "sigma": round(float(event["sigma"]), 1)}


def find(src, watch: Watch, x: np.ndarray, y: np.ndarray, good: np.ndarray, brightness: np.ndarray,
         low: np.ndarray) -> list[dict]:
    """The possible impacts of a recording that `watch` has seen, the brightest first."""
    seen = [s for e in watch.finish() if (s := look_closer(src, e, watch, x, y, good, brightness, low))]
    row = in_a_row(seen)
    seen = [s for s, r in zip(seen, row) if not (s.pop("moves") or r)]
    return sorted(seen, key=lambda s: -s["sigma"]) if len(seen) <= MOST else []


def in_a_row(events: list[dict]) -> list[bool]:
    """Which of these are one light that flies through the picture and is seen here and there: three or more of them on a
    straight line, at one speed. Of two nobody can say."""
    row = [False] * len(events)
    if any(e["time"] is None for e in events):
        return row
    for i, a in enumerate(events):
        for j, b in enumerate(events):
            took, x, y = b["time"] - a["time"], b["dx"] - a["dx"], b["dy"] - a["dy"]
            if not 0 < took <= ROW_S or math.hypot(x, y) < 2 * max(a["size"], b["size"]):
                continue
            for k, e in enumerate(events):
                part = (e["time"] - a["time"]) / took
                if 0 < part < 1 and math.hypot(a["dx"] + part * x - e["dx"], a["dy"] + part * y - e["dy"]) <= max(e["size"], 3.0):
                    row[i] = row[j] = row[k] = True
    return row


# --- what is told about them --------------------------------------------------------------------------------------------------


def place_on(stack) -> None:
    """The latitude and longitude of the impacts in `stack.info`, once the planet's outline is known."""
    from ..geometry.planet import PlanetView
    from ..geometry.winds import DEFAULT_SYSTEM
    o, body = stack.outline, stack.meta.get_value("object")
    k = float(stack.settings.enlarge or 1.0)
    for e in stack.info.get("impacts") or []:
        for name in ("lon", "lat", "system"):  # (of the time, north or object before)
            e.pop(name, None)
        if o is None or not body or e.get("time") is None or not (stack.info.get("outline") or {}).get("turn_known", True):
            continue
        system = DEFAULT_SYSTEM.get(body)
        try:
            view = PlanetView.for_time(body, e["time"], o, system)
            lon, lat = view.lonlat(np.array([(e["x"] + 0.5) * k - 0.5]), np.array([(e["y"] + 0.5) * k - 0.5]), clamp=True)
        except (KeyError, ValueError):
            continue
        if np.isfinite(lon[0]) and np.isfinite(lat[0]):
            e.update(lon=round(float(lon[0]) % 360.0, 1), lat=round(float(lat[0]), 1), system=system)


def clock(e: dict) -> str:
    """When it was brightest: "2026-12-20 03:30:16.1 UTC", or the frame when the recording says no time."""
    from datetime import datetime, timezone
    if e.get("time") is None:
        return f"frame {e['frame'] + 1:,}"
    d = datetime.fromtimestamp(round(e["time"], 1), timezone.utc)
    return f"{d:%Y-%m-%d %H:%M:%S}.{d.microsecond // 100000} UTC"


def mark(e: dict) -> str:
    """The same for a file's name: "033016", or "frame-805"."""
    from datetime import datetime, timezone
    if e.get("time") is None:
        return f"frame-{e['frame'] + 1}"
    return f"{datetime.fromtimestamp(e['time'], timezone.utc):%H%M%S}"


def where(e: dict) -> str:
    """"latitude -12.3°, longitude 210.4° (System II)", "" when it is not known."""
    if e.get("lat") is None:
        return ""
    system = f" (System {e['system']})" if e.get("system") else ""
    return f"latitude {e['lat']:.0f}°, longitude {e['lon']:.0f}°{system}"


SAID = "Possible impact"


def told(e: dict) -> str:
    """One sentence for the user."""
    place = f", at {where(e)}" if where(e) else ""
    return (f"{SAID} at {clock(e)}: a flash of about {max(e['seconds'], 0.1):.1f} s, {100 * e['peak']:.0f} % brighter than the disk"
            f"{place}. Frames {e['first'] + 1:,} to {e['last'] + 1:,}")


def joined(parts: list[tuple[int, list[dict]]]) -> list[dict]:
    """The impacts of the pieces of one recording, (first frame of the piece, its impacts): each is told once."""
    out: list[dict] = []
    for start, some in parts:
        for e in some:
            e = {**e, "frame": e["frame"] + start, "first": e["first"] + start, "last": e["last"] + start}
            if not any(e["first"] <= o["last"] and o["first"] <= e["last"] and math.hypot(e["dx"] - o["dx"], e["dy"] - o["dy"]) < 12
                       for o in out):
                out.append(e)
    out = [e for e, r in zip(out, in_a_row(out)) if not r]  # (something may have flown through while one piece ended)
    return sorted(out, key=lambda e: e["frame"])

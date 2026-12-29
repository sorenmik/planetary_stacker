"""N8: a page about the night: one .html file with everything in it, to look at, keep or send.

    write_page(plan, report)            # beside the results
    write_page(plan, path="x.html")     # also without a run: what is in the folder, and what was made earlier

No scripts, nothing from the internet, and no folder names of this computer. Every name that comes from a file is escaped."""
from __future__ import annotations

import base64
import hashlib
import html
import itertools
import math
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .. import __version__
from ..core import impact
from ..files import put
from ..long import told as in_pieces
from .items import SERIOUS, Item, Night, plural, utc_date, utc_hm
from .judge import rank, score
from .plan import Piece, Plan, Row, size_text, time_text

MARK = '<meta name="generator" content="Planetary Stacker'
OF = '<meta name="planetary-stacker-night" content="'  # which folder of recordings it is about
# px: the longer side of the first picture of an object, of the first one beside an animation, and of the others
LARGE, BESIDE, SMALL = 760, 520, 170
FILM_BYTES = 12e6  # a larger animation is not put into the page
W, LEFT, RIGHT = 1100, 88, 14  # the timeline
LANE = 40  # px: height of the seeing's and of the height's lane
GAP = 14

CSS = """
:root { --bg:#070707; --panel:#0f0f10; --card:#131315; --border:#2b2118; --text:#fff; --muted:#a59a90; --orange:#ff8a00;
  --orange-hi:#ffa333; --tint:#24170a; --sky:#5b8fb0; --bad:#ff9d9d; --ok:#7ccf80; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 14px/20px "Segoe UI", "DejaVu Sans", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 24px 20px 60px; }
h1 { font-size: 26px; line-height: 32px; margin: 0 0 4px; font-weight: 600; }
h2 { color: var(--orange); font-size: 18px; margin: 40px 0 4px; }
h3 { color: var(--orange); font-size: 13px; text-transform: uppercase; margin: 22px 0 6px; }
p { margin: 4px 0; } .muted { color: var(--muted); } .bad { color: var(--bad); } .ok { color: var(--ok); }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; }
.pics { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-start; }
figure { margin: 0; }
figcaption { color: var(--muted); font-size: 12px; line-height: 16px; padding-top: 4px; text-align: center; }
img { display: block; background: #000; border-radius: 4px; max-width: 100%; }
.wide { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
th { color: var(--muted); font-weight: 400; text-align: left; }
th, td { padding: 5px 9px; vertical-align: top; white-space: nowrap; }
td.why { white-space: normal; min-width: 260px; } tbody tr + tr td { border-top: 1px solid #1c1712; } .r { text-align: right; }
svg { display: block; width: 100%; min-width: 760px; height: auto; }
svg text { font: 11px "Segoe UI", "DejaVu Sans", sans-serif; fill: var(--muted); }
svg .name { fill: var(--text); }
.key { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin: 0 5px 0 14px;
  vertical-align: -1px; }
@media print { body { print-color-adjust: exact; -webkit-print-color-adjust: exact; } }
"""

BLOCK = {"done": ("#2e7d32", "Finished"), "problem": ("#a03030", "Finished, or left out, with a problem"),
         "wait": ("#4a423b", "Not worked on")}


def write_page(plan: Plan, report=None, path: str | Path | None = None) -> Path:
    """The page's file. Without `path`: in the results folder of the night, `night-2026-12-26.html`; an older page about the
    same folder is replaced, any other file of that name is not."""
    text = page(plan, report)
    path = Path(path) if path is not None else _place(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    put(part, path)
    return path


def _place(plan: Plan) -> Path:
    from ..pipeline import results_folder
    o, n = plan.options, plan.night
    folders = {p.folder for r in plan.rows for p in r.pieces}
    folder = Path(o.results) if o.results else next(iter(folders)) if len(folders) == 1 else results_folder(n.folder / "x")
    dates = _dates(plan)
    stem = f"night-{dates[0]}" + (f"-to-{dates[-1]}" if len(dates) > 1 else "") if dates else "night"
    k, path = 1, folder / f"{stem}.html"
    while path.exists() and not is_about(path, n.folder):
        k += 1
        path = folder / f"{stem}_{k}.html"
    return path


def _dates(plan: Plan) -> list[str]:
    return sorted({r.night for r in plan.rows if r.start is not None})


def is_about(path: Path, folder: Path) -> bool:
    """Whether it is a page of ours about this folder of recordings: another planet's may lie in the same folder of results.
    (Pages of the first versions do not say it.)"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            top = f.read(2000)
    except OSError:
        return False
    return MARK in top and (OF not in top or f"{OF}{_folder_mark(folder)}" in top)


def _folder_mark(folder: Path) -> str:
    """It says nothing about the folder, only whether it is the same."""
    return hashlib.sha256(os.path.normcase(os.path.abspath(folder)).encode()).hexdigest()[:12]


def page(plan: Plan, report=None) -> str:
    n = plan.night
    dates = _dates(plan)
    title = f"The night of {dates[0]}" if len(dates) == 1 else f"{len(dates)} nights" if dates else "Recordings"
    items = {id(i): i for r in plan.rows for i in r.items}.values()
    names = list(dict.fromkeys(r.name for r in plan.rows))
    facts = [plural(len(items), "recording"), ", ".join(names), size_text(sum(i.size for i in items))]
    facts.append(_made(plan, report))
    out = [f"<h1>{_t(title)}</h1><p class=muted>{_t(' · '.join(f for f in facts if f))}</p>"]
    if report is not None and report.halted:
        out.append(f"<p class=bad>{_t(report.halted)}</p>")
    out += [_row(r, n) for r in plan.rows]
    bad = [(p.title, p.problem) for r in plan.rows for p in r.pieces if p.state in ("failed", "left out")]
    bad += [(i.path.name, why) for i, why in plan.left_out]
    if bad:
        out.append("<h2>What could not be made</h2><div class=card>" + "".join(f"<p><b>{_t(a)}</b>: {_t(b)}</p>" for a,
                                                                               b in bad) + "</div>")
    if n.calibration:
        out.append("<h2>Flats and darks</h2><div class='card wide'>" + _table(n.calibration, {}) + "</div>")
    if n.notes:
        out.append("<h2>Notes</h2><div class=card>" + "".join(f"<p>{_t(t)}</p>" for t in n.notes) + "</div>")
    out.append(f"<p class=muted style='margin-top:40px'>Made with Planetary "
               f"Stacker {_t(__version__)} on {utc_date(time.time())}. "
               "All times are UTC.</p>")
    return (f"<!DOCTYPE html>\n<html lang=en><head><meta charset=utf-8>{MARK} {_t(__version__)}\">{OF}{_folder_mark(n.folder)}\">"
            f"<meta name=viewport content=\"width=device-width, "
            f"initial-scale=1\"><title>{_t(title)}</title><style>{CSS}</style></head>\n"
            f"<body><main>\n{chr(10).join(out)}\n</main></body></html>\n")


def _made(plan: Plan, report) -> str:
    """"8 pictures and an animation, 5 of them made in this run": what there is to look at, not the stacks on the way to it
    (a mosaic's tiles), and whenever it was made."""
    there = [p for r in plan.rows for p in r.pieces if p.state in ("done", "before") and p.files]
    stills = sum(len(p.pictures) for p in there)
    films = sum(p.what == "animation" for p in there)
    parts = [plural(stills, "picture")] if stills else []
    parts += ["an animation" if films == 1 else f"{films} animations"] if films else []
    new = sum(1 if p.what == "animation" else len(p.pictures) for p in there if p.state == "done")
    if not parts or report is None or not new:
        return " and ".join(parts)
    how = f"made in {time_text(report.seconds)}" if new == stills + films else f"{new} of them made in this run"
    return f"{' and '.join(parts)}, {how}"


# --- one object ---------------------------------------------------------------------------------------------------------------


def _row(r: Row, n: Night) -> str:
    of = {p.sources[0].name: p for p in r.pieces if p.what == "picture"}
    head = f"<h2>{_t(r.name)}{'' if r.mosaic is None else ' (mosaic)'}</h2>"
    when = f"{r.night}, {r.when} UTC" if r.start is not None else ""
    out = [head, f"<p class=muted>{_t(' · '.join(t for t in (when, r.recorded, size_text(r.size), r.becomes) if t))}</p>"]
    out.append(_impacts(r))
    out.append(_pictures(r))
    if r.start is not None:
        out.append(f"<h3>The recordings</h3><div class='card wide'>{timeline(r, of)}{_legend(r.items, of)}</div>")
    out.append(f"<div class='card wide' style='margin-top:10px'>{_table(r.items, of, r.clock)}</div>")
    return "\n".join(t for t in out if t)


def _film(path: Path) -> str | None:
    """An animation as text for the page. None: browsers do not play it like a picture, it is too large, or not there any more."""
    kind = {".webp": "webp", ".gif": "gif", ".png": "png", ".apng": "png"}.get(path.suffix.lower())
    if kind is None or not path.is_file() or path.stat().st_size > FILM_BYTES:
        return None
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _impacts(r: Row) -> str:
    """Something may have hit the planet: that comes before everything else."""
    out = []
    for p in r.pieces:
        for e, f in itertools.zip_longest(p.impacts, p.flashes):
            text = _t(impact.told(e) if e is not None else p.title)
            src = _film(f) if f is not None else None
            out.append(f"<figure><img src=\"{src}\" alt=\"{text}\"><figcaption>{text}</figcaption></figure>" if src else
                       f"<p><b>{text}</b></p>")
    return f"<h3 class=bad>Possible impact</h3><div class=pics>{''.join(out)}</div>" if out else ""


def _pictures(r: Row) -> str:
    """The best first and large: a mosaic, else the picture made from the most, else the best recording's."""
    films = [p for p in r.pieces if p.what == "animation" and p.files]
    still = [p for p in r.pieces if p.what != "animation" and "picture" in p.files]
    order = {"mosaic": 0, "derotated": 1, "colour": 2, "picture": 3}
    still.sort(key=lambda p: order[p.what])  # (inside each kind the best one comes first already)
    out = []
    for p in films:
        f = next(iter(p.files.values()))
        if src := _film(f):
            out.append(_figure(src, p, "large"))
        else:
            out.append(f"<figure><figcaption>{_t(p.title)}: {_t(f.name)}, too large for this page</figcaption></figure>")
    shown = {}
    for k, p in enumerate(still):
        large = k == 0 and (not films or p.what != "picture")
        src = _jpeg(p.files["picture"], SMALL if not large else BESIDE if films else LARGE, whole=large or p.what == "mosaic")
        if src:
            shown[id(p)] = _figure(src, p, "large" if large else "small")
    first = [shown.pop(id(still[0]))] if still and (not films or still[0].what != "picture") and id(still[0]) in shown else []
    out += first
    # how the joined ones were made; of the single ones the table tells
    told = [t for p in [*films, *(still[:1] if first and still[0].what != "picture" else [])] for t in p.notes]
    if first and still[0].what == "picture":
        told += in_pieces(still[0].notes) + [t for t in still[0].notes if t.startswith("The AI ")]
    lines = "".join(f"<p class=muted>{_t(t)}</p>" for t in told)
    small = [shown[id(p)] for p in sorted(still, key=lambda p: (order[p.what], p.sources[0].start or 0.0)) if id(p) in shown]
    text = f"<div class=pics>{''.join(out)}</div>{lines}" if out else ""
    text += f"<div class=pics style='margin-top:10px'>{''.join(small)}</div>" if small else ""
    return text + "".join(_pieces(p) for p in r.pieces if p.what == "pieces" and p.files)


def _pieces(p: Piece) -> str:
    """The pieces that a long recording was stacked in, one beside the other."""
    shown = [f'<figure><img src="{src}" alt="{_t(p.title)}, {_t(when)}"><figcaption>{_t(when)}</figcaption></figure>'
             for when, f in p.pictures if (src := _jpeg(f, SMALL, whole=False))]
    told = "".join(f"<p class=muted>{_t(t)}</p>" for t in (f"{p.title}: {t}" for t in p.notes))
    return f"{told}<div class=pics>{''.join(shown)}</div>" if shown else ""


def _figure(src: str, p: Piece, how: str) -> str:
    detail = f" · detail to {p.detail:.{1 if p.detail_px else 2}f}{' px' if p.detail_px else '″'}" if p.detail else ""
    text = p.title + detail if how == "large" else p.title.partition(" ")[2] or p.title
    return f'<figure><img src="{src}" alt="{_t(p.title)}"><figcaption>{_t(text)}</figcaption></figure>'


def _jpeg(path: Path, side: int, whole: bool = True) -> str | None:
    """The picture made small, as text for the page; not whole: only the planet. None: it is not there any more, or cannot be
    read."""
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    if img is None:
        return None
    if not whole:
        img = _planet(img)
    k = side / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}" if ok else None


def _planet(img: np.ndarray) -> np.ndarray:
    """The square around the largest bright thing; the whole picture when that fills most of it."""
    grey = cv2.GaussianBlur(img.max(axis=2), (0, 0), 2.0)
    _, _, stats, _ = cv2.connectedComponentsWithStats((grey > max(12, 0.25 * int(grey.max()))).astype(np.uint8))
    if len(stats) < 2:
        return img
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    side = round(1.35 * max(w, h))
    if side >= 0.9 * max(img.shape[:2]):
        return img
    a, b = max(0, y + h // 2 - side // 2), max(0, x + w // 2 - side // 2)
    return img[a:a + side, b:b + side]


# --- the timeline -------------------------------------------------------------------------------------------------------------


def _state(i: Item, of: dict[str, Piece]) -> str:
    p = of.get(i.name)
    if any(q.kind in SERIOUS for q in i.problems) or (p is not None and p.state in ("failed", "left out")):
        return "problem"
    return "done" if (p is not None and p.state in ("done", "before")) or i.finished else "wait"


def timeline(row: Row, of: dict[str, Piece]) -> str:
    """Seeing (or sharpness), height and the recordings, one lane each on the same time axis."""
    items = [i for i in row.items if i.start is not None]
    a, b = min(i.start for i in items), max(i.end or i.start for i in items)
    pad = max(20.0, 0.02 * (b - a))
    a, b = a - pad, b + pad

    def x(t: float) -> float:
        return LEFT + (t - a) / (b - a) * (W - LEFT - RIGHT)

    lanes = []
    seeing = [(i.mid, i.seeing) for i in items if i.seeing and i.mid]
    sharp = [(i.mid, i.curve.median) for i in items if i.curve is not None and i.mid]
    if len(seeing) > 1:
        lanes.append(("Seeing", seeing, "var(--orange)", "″", 1, True))
    elif len(sharp) > 1 and len({i.setup for i in items}) == 1:
        top = max(v for _, v in sharp) or 1.0
        lanes.append(("Sharpness", [(t, 100 * v / top) for t, v in sharp], "var(--orange)", " %", 0, False))
    height = [(i.mid, i.height) for i in items if i.height is not None and i.mid]
    if len(height) > 1:
        lanes.append(("Height", height, "var(--sky)", "°", 0, False))
    blocks_y = 8 + len(lanes) * (LANE + GAP)
    bottom = blocks_y + 34
    out = [f'<svg viewBox="0 0 {W} {bottom + 20}" role="img" aria-label="The recordings on a time axis">']
    step, ticks = _ticks(a, b)
    for t in ticks:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="4" y2="{bottom}" stroke="#241c15"/>'
                   f'<text x="{x(t):.1f}" y="{bottom + 14}" text-anchor="middle">{utc_hm(t, step < 60)}</text>')
    for k, (name, points, colour, unit, digits, less_is_better) in enumerate(lanes):
        out.append(_lane(name, points, colour, unit, digits, less_is_better, 8 + k * (LANE + GAP), x, row.clock))
    out.append(f'<text class=name x="4" y="{blocks_y + 14}">Recordings</text>')
    for i in items:
        state = _state(i, of)
        left, right = x(i.start), x(i.end or i.start)
        w = max(4.0, right - left - 2)  # (2 px of the ground between two that follow each other)
        tip = [f"{i.path.name}, {row.clock(i.mid or i.start)}", f"{i.frames:,} frames"]
        tip += [f"seeing {i.seeing:.1f}″"] if i.seeing else []
        tip += [f"{i.height:.0f}° high"] if i.height is not None else []
        tip = " · ".join([*tip, BLOCK[state][1], *i.problems[:2]])
        out.append(f'<g><title>{_t(tip)}</title><rect x="{(left + right) / 2 - w / 2:.1f}" y="{blocks_y}" width="{w:.1f}" '
                   f'height="28" rx="2" fill="{BLOCK[state][0]}"/>'
                   + (f'<text class=name x="{(left + right) / 2:.1f}" y="{blocks_y + 19}" text-anchor="middle" '
                      f'font-weight="700">!</text>'
                      if state == "problem" else "") + "</g>")
    return "".join(out) + "</svg>"


def _lane(name: str, points: list[tuple[float, float]], colour: str, unit: str, digits: int, less_is_better: bool, y0: float, x,
          clock) -> str:
    values = [v for _, v in points]
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1

    def y(v: float) -> float:
        up = (hi - v if less_is_better else v - lo) / (hi - lo)  # (up is always better)
        return y0 + LANE - 4 - up * (LANE - 10)

    first, last = (f"{v:.{digits}f}{unit}" for v in ((min(values), max(values))))
    line = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in points)
    dots = "".join(f'<g><title>{clock(t)}: {v:.{digits}f}{unit}</title><circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="7" '
                   f'fill="transparent"/>'
                   f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="1.8" fill="{colour}"/></g>' for t, v in points)
    return (f'<text class=name x="4" y="{y0 + 14}">{name}</text><text x="4" '
            f'y="{y0 + 29}">{first if first == last else f"{first} to {last}"}</text>'
            f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>{dots}')


def _ticks(a: float, b: float) -> tuple[int, list[float]]:
    """(seconds between two, their times)"""
    for step in (10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 43200, 86400):
        if (b - a) / step <= 14:
            break
    return step, [k * step for k in range(math.ceil(a / step), math.floor(b / step) + 1)]


def _legend(items: list[Item], of: dict[str, Piece]) -> str:
    states = {_state(i, of) for i in items}
    return "<p class=muted style='font-size:12px'>" + "".join(
        f"<span class=key style='background:{c}'></span>{_t(text)}" for k, (c, text) in BLOCK.items() if k in states) + "</p>"


# --- the table ----------------------------------------------------------------------------------------------------------------


def _table(items: list[Item], of: dict[str, Piece], clock=None) -> str:
    """The recordings with their settings. Columns nobody knows anything about are left out. No clock: flats and darks."""
    plain, clock = clock is None, clock or utc_hm
    usable = [i for i in items if i.usable]
    place = {i.name: k + 1 for k, i in enumerate(rank(usable))}
    measured = len({round(score(i, usable), 3) for i in usable}) > 1
    pieces = {i.name: of.get(i.name) for i in items}

    def meta(name: str, form: str):
        def get(i: Item) -> str:
            v = i.meta.get_value(name)
            return "" if v is None else form.format(v)
        return get

    def detail(i: Item) -> str:
        p = pieces[i.name]
        return "" if p is None or not p.detail else f"{p.detail:.1f} px" if p.detail_px else f"{p.detail:.2f}″"

    def why(i: Item) -> str:
        p = pieces[i.name]
        bad = list(i.problems) + ([f"Failed: {p.problem}"] if p is not None and p.state == "failed" else [])
        return "<br>".join(f"<span class=bad>{_t(t)}</span>" for t in bad)

    columns = [
        ("Time", "", lambda i: clock(i.mid or i.start)), ("Recording", "", lambda i: i.path.name),
        ("Kind", "", lambda i: i.kind if plain else ""), ("Filter", "", lambda i: i.filter or ""),
        ("Length", "r", lambda i: f"{i.seconds:.0f} s" if i.seconds else ""), ("Frames", "r", lambda i: f"{i.frames:,}"),
        ("Exposure", "r", meta("exposure_ms", "{:.4g} ms")), ("Gain", "r", meta("gain", "{}")),
        ("Size", "r", lambda i: f"{i.shape[1]} × {i.shape[0]}" if i.shape else ""),
        ("Seeing", "r", lambda i: f"{i.seeing:.1f}″" if i.seeing else ""),
        ("Height", "r", lambda i: f"{i.height:.0f}°" if i.height is not None else ""),
        ("Detail", "r", detail), ("Place", "r", lambda i: str(place.get(i.name, "")) if measured and not plain else "")]
    rows = [[f(i) for _, _, f in columns] for i in items]
    used = [k for k in range(len(columns)) if any(r[k] for r in rows)]
    notes = [why(i) for i in items]
    head = "".join(f"<th class={columns[k][1] or 'l'}>{columns[k][0]}</th>" for k in used)
    head += "<th>Problems</th>" if any(notes) else ""
    body = "".join("<tr>" + "".join(f"<td class={columns[k][1] or 'l'}>{_t(r[k])}</td>" for k in used)
                   + (f"<td class=why>{w}</td>" if any(notes) else "") + "</tr>" for r, w in zip(rows, notes))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# the folders in front of a name, and the drive or computer: "C:\\a\\b.ser", "\\\\nas\\a\\b.ser", "/a/b.ser"
FOLDERS = re.compile(r"""(?<![\w.:/\\])(?:(?:[A-Za-z]:[\\/]|\\\\)(?:[^\\/:*?"<>|\r\n]+[\\/])*|/(?:[^/\s:"]+/)+)(?=[^\s\\/])""")


def _t(s) -> str:
    """Any text as it goes into the page: escaped, and with nothing of this computer's folders in it but the last name."""
    return html.escape(FOLDERS.sub("", str(s)), quote=True)

"""Why nothing comes of something that is ticked under "Outputs": a night often has not the recordings for all of it."""
from __future__ import annotations

from ..long import START, TURNING, limit_s
from .items import body_name
from .plan import (ANIMATE, LONG_S, SERIES, TOGETHER_ELSE_S, TOGETHER_S, Plan, Row, _lasts, _steps, _timed, _turns, film_gap_s,
                   no_film, whole_recordings)


def nothing_to_make(plan: Plan) -> dict[str, str]:
    """By the name of the option (`Options.make_...`): what it needs and what is here, one sentence each. Only for what is ticked
    and gets no piece of work in this plan."""
    o = plan.options
    alone = [r for r in plan.rows if r.mosaic is None]
    if not plan.rows:
        return {}  # (there is nothing at all: that is said elsewhere)
    made = {"make_long_animation" if p.cut else f"make_{p.what}" for r in plan.rows for p in r.pieces}
    # (stacks that are only needed on the way to something else are no pictures)
    made |= {"make_pictures"} if any(p.what == "picture" and p.keep and not p.tile for r in plan.rows for p in r.pieces) else set()
    why = {"make_pictures": lambda: "the recordings here are all tiles of a mosaic",
           "make_pieces": lambda: _pieces(alone),
           "make_derotated": lambda: _derotated(alone, plan), "make_animation": lambda: _animation(alone, plan),
           "make_long_animation": lambda: _long(alone, plan),
           "make_colour": lambda: "it needs recordings of a planet through red, green and blue filters",
           "make_mosaic": lambda: "it needs 2 or more tiles of a mosaic of the Moon or the Sun"}
    return {name: f"Not here: {say()}." for name, say in why.items() if getattr(o, name) and name not in made}


def _most(rows: list[Row]) -> int:
    return max((len(r.items) for r in rows), default=0)


def _times_known(rows: list[Row], plan: Plan, least: int) -> bool:
    return any(sum(_timed(i, plan.options) for i in r.items) >= least for r in rows)


def _pieces(rows: list[Row]) -> str:
    needs = "it needs a recording of Jupiter, Saturn or Mars that lasts too long for the planet's rotation"
    limits = [(i.seconds or 0.0, START * t) for r in rows for i in r.items
              if i.object in TURNING and (t := limit_s(i.meta, i.object, i.mid))]
    if not limits:
        return needs
    longest, limit = max(limits)
    if longest <= limit:
        return f"{needs}: here more than {_steps(limit)}, and the longest lasts {_steps(longest)}"
    return "the long recordings here have too few frames to be stacked in pieces, or the recipe says not to"


def _derotated(rows: list[Row], plan: Plan) -> str:
    planets = [r for r in rows if _turns(r.object)]
    if not planets:
        return "it needs recordings of a planet"
    if _most(planets) < 2:
        return "it needs 2 or more recordings of one planet. A single long one is derotated by itself"
    if not _times_known(planets, plan, 2):
        return "it is not known when the recordings were made"
    longest = max(TOGETHER_S.get(r.object or "", TOGETHER_ELSE_S) for r in planets if len(r.items) > 1)
    return f"it needs 2 or more good recordings of one planet, made in the same way within {_steps(longest)}"


def _animation(rows: list[Row], plan: Plan) -> str:
    if not rows:
        return "the recordings here are all tiles of a mosaic"
    gaps = {id(r): film_gap_s(r.object, r.start) for r in rows}
    turning = [r for r in rows if gaps[id(r)] is not None]
    rows, least = (turning, ANIMATE) if turning else (rows, SERIES)
    needs = f"it needs {least} or more recordings of one planet" if turning else _still(rows)
    most = _most(rows)
    if most < least:
        return f"{needs}, and the most is {most}"
    if not _times_known(rows, plan, least):
        return "it is not known when the recordings were made"
    if not turning:
        return f"{needs}, made in the same way one after the other"
    longest = max(gaps[id(r)] for r in rows if len(r.items) >= least)
    return f"{needs}, made in the same way and no more than {_steps(longest)} apart"


def _still(rows: list[Row]) -> str:
    """Why 2 recordings, as the option says, are not enough here."""
    body = max(rows, key=lambda r: len(r.items)).object
    name = {"moon": "the Moon", "sun": "the Sun"}.get(body or "") or body_name(body)
    why = f"{name} shows no rotation" if name else "it is not known what the recordings show"
    return f"{why}, so an animation of it needs {SERIES} or more recordings"


def _long(rows: list[Row], plan: Plan) -> str:
    needs = f"it needs a recording of {_steps(LONG_S)} or more"
    every = [some for r in rows for some in whole_recordings(r, plan.night)]
    if not every:
        return needs
    why = no_film(max(every, key=_lasts), plan.options)
    return f"{needs}, and {why}" if why else "the long recordings are put together with others already"

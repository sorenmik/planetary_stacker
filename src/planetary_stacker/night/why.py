"""Why nothing comes of something that is ticked under "What to make": a night often has not the recordings for all of it."""
from __future__ import annotations

from .plan import ANIMATE, LONG_S, TOGETHER_ELSE_S, TOGETHER_S, Plan, Row, _lasts, _steps, _timed, _turns, no_film, whole_recordings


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
           "make_derotated": lambda: _derotated(alone, plan), "make_animation": lambda: _animation(alone, plan),
           "make_long_animation": lambda: _long(alone, plan),
           "make_colour": lambda: "it needs recordings of a planet through red, green and blue filters",
           "make_mosaic": lambda: "it needs the tiles of a mosaic of the Moon or the Sun"}
    return {name: f"Not here: {say()}." for name, say in why.items() if getattr(o, name) and name not in made}


def _most(rows: list[Row]) -> int:
    return max((len(r.items) for r in rows), default=0)


def _times_known(rows: list[Row], plan: Plan, least: int) -> bool:
    return any(sum(_timed(i, plan.options) for i in r.items) >= least for r in rows)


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
    most = _most(rows)
    if most < ANIMATE:
        return f"it needs {ANIMATE} or more recordings of one object, and the most is {most}"
    if not _times_known(rows, plan, ANIMATE):
        return "it is not known when the recordings were made"
    return f"it needs {ANIMATE} or more recordings of one object, made in the same way one after the other"


def _long(rows: list[Row], plan: Plan) -> str:
    needs = f"it needs a recording of {_steps(LONG_S)} or more"
    every = [some for r in rows for some in whole_recordings(r, plan.night)]
    if not every:
        return needs
    why = no_film(max(every, key=_lasts), plan.options)
    return f"{needs}, and {why}" if why else "the long recordings are put together with others already"

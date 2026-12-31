"""“Run batch” when everything is made already: make it again? From the stacks that are kept, or from the recordings."""
from __future__ import annotations

from typing import NamedTuple

from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QVBoxLayout

from .widgets import button, note

SHARPEN, STACK = "sharpen", "stack"  # night.plan.Options.again
FILES = ("The new files take the place of those that the batch wrote before. A file that you have changed or saved yourself "
         "stays, and the new one gets _2 in its name. The recordings are only read.")


class Way(NamedTuple):
    """One way of making it again, as the question tells it."""

    works: int  # pieces of work that are made again
    seconds: float
    stay: list[tuple[int, str]]  # (so many finished pieces of work, why they are not made again)


def way_of(plan) -> Way:
    """plan: night.plan.Plan with `Options.again` set."""
    todo = [p for p in plan.pieces if not p.ended]
    stays = [p.stays for p in plan.pieces if p.ended and p.stays]
    return Way(len(todo), plan.seconds, [(stays.count(why), why) for why in dict.fromkeys(stays)])


def about(plan) -> str:
    """What is finished, and how much of the night that is."""
    from ..night.items import plural
    on, off = [r for r in plan.rows if r.on and r.pieces], [r for r in plan.rows if not r.on]
    works = plural(len(plan.pieces), "piece of work", "pieces of work")
    names = ", ".join(dict.fromkeys(r.name for r in on))
    if not off:
        return f"Everything of this night is made: {works} ({names})."
    rest = plural(len(off), "line of the table is not ticked, and stays as it is",
                  "lines of the table are not ticked, and stay as they are")
    return f"Everything that is ticked is made: {works} ({names}). {rest}."


def sharpen_text(way: Way) -> str:
    from ..night.items import plural
    from ..night.plan import time_text
    if not way.works:
        why = "; ".join(dict.fromkeys(why for _n, why in way.stay)) or "no stack was kept"
        return (f"Not possible: {why}. The batch keeps the stacks when “Keep” on the Batch tab says “Stacks (16 bit) and "
                f"finished pictures”.")
    text = (f"With the recipes and the Batch tab's settings of now, from the stacks that are kept. Nothing is stacked. "
            f"{plural(way.works, 'piece of work', 'pieces of work')}, about {time_text(way.seconds)}.")
    stay = " ".join(f"{plural(n, 'stays', 'stay')} as {'it is' if n == 1 else 'they are'}: {why}." for n, why in way.stay)
    return f"{text} {stay}".strip()


def stack_text(way: Way) -> str:
    from ..night.items import plural
    from ..night.plan import time_text
    return (f"Everything anew from the recordings: stacked, derotated and sharpened with the recipes of now. "
            f"{plural(way.works, 'piece of work', 'pieces of work')}, about {time_text(way.seconds)}.")


class AgainDialog(QDialog):
    """`choice` is "sharpen", "stack" or "" at the end."""

    def __init__(self, parent, plans: dict) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run the batch again?")
        self.choice = ""
        sharpen, stack = way_of(plans[SHARPEN]), way_of(plans[STACK])
        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        self.head = note(about(plans[STACK]) + " It can be made again:", muted=False)
        lay.addWidget(self.head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        self.sharpen_b = button("Sharpen the pictures again",
                                "Sharpens every finished picture again from its stack, and makes the animations and mosaics "
                                "again from the stacks. For new recipes, or other settings on the Batch tab. Fast: no "
                                "recording is stacked.", lambda: self._choose(SHARPEN), main=True)
        self.sharpen_b.setEnabled(bool(sharpen.works))
        self.sharpen_note = note(sharpen_text(sharpen), muted=not sharpen.works)
        self.stack_b = button("Stack the recordings again",
                              "Makes everything anew from the recordings, as in the first run. For other stacking settings in "
                              "a recipe, or when the stacks were not kept.", lambda: self._choose(STACK))
        self.stack_b.setEnabled(bool(stack.works))
        self.stack_note = note(stack_text(stack), muted=False)
        for k, (b, text) in enumerate(((self.sharpen_b, self.sharpen_note), (self.stack_b, self.stack_note))):
            b.setMinimumWidth(210)
            text.setMinimumWidth(430)
            grid.addWidget(b, k, 0)
            grid.addWidget(text, k, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        lay.addWidget(note(FILES))
        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_b = button("Cancel", "Leave everything as it is.\nKey: Esc", self.reject)
        row.addWidget(self.cancel_b)
        lay.addLayout(row)
        (self.sharpen_b if sharpen.works else self.cancel_b).setFocus()

    def _choose(self, how: str) -> None:
        self.choice = how
        self.accept()

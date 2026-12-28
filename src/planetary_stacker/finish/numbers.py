"""Every setting behind a finished picture in words: by the name of its control, on which tab, with the number that the control
shows. Whoever sets the same controls to the same numbers gets the same picture (what says "auto" stays on Auto).

`as_text` is what "Copy the settings" copies; `as_options` is the same for the command line."""
from __future__ import annotations

import json
from dataclasses import replace

from ..model import FinishSettings, Stack

# (the setting, the control's name, the tab), in the order of the window
CONTROLS = (
    ("auto", "Sharpening", "Sharpen"), ("strength", "Sharpness", "Sharpen"), ("psf_fwhm", "Blur", "Sharpen"),
    ("method", "Method", "Sharpen"), ("layers", "Layers", "Sharpen"), ("linked", "Linked", "Sharpen"),
    ("denoise", "Denoise all", "Sharpen"), ("trained_noise", "Trained noise remover", "Sharpen"),
    ("clean_limb", "Prevent ringing at the limb", "Sharpen"),
    ("clean_moons", "Clean moons beside the planet", "Sharpen"),
    ("sun_light", "The Sun", "Colour"), ("sun_colour", "Colour", "Colour"), ("prominences", "Prominences", "Colour"),
    ("invert", "The disk as a negative", "Colour"),
    ("balance", "White balance", "Colour"), ("align_colours", "Align red and blue to green", "Colour"),
    ("smear", "Correct dispersion within each colour", "Colour"), ("saturation", "Saturation", "Colour"),
    ("black", "Black point", "Colour"), ("white", "White point", "Colour"), ("gamma", "Gamma", "Colour"),
    ("local_contrast", "Local contrast", "Colour"), ("even_limb", "Flatten limb", "Colour"),
    ("terminator", "Terminator", "Colour"))
NAME = {k: name for k, name, _tab in CONTROLS}
TAB = {k: tab for k, _name, tab in CONTROLS}
_SUN = ("sun_light", "sun_colour", "prominences", "invert")
_NOT_SUN = ("trained_noise", "auto", "method", "layers", "linked", "clean_limb", "clean_moons", "balance", "align_colours",
            "smear")
_COLOUR = ("balance", "align_colours", "smear", "saturation")
WORDS = {"wiener": "Deconvolution, then layers", "richardson-lucy": "Deconvolution in steps (Richardson-Lucy)",
         "none": "Layers only", "halpha": "H-alpha", "white": "White light"}


def shown(name: str, s: FinishSettings, stack: Stack | None = None) -> str:
    """One setting as its control shows it."""
    v = getattr(s, name)
    if name == "auto":
        return "Auto" if v else "By hand"
    if v is None:
        return "auto"
    if name in ("black", "white"):  # (`white` is how far above black it lies; the control shows its level)
        return f"{100 * (v + ((s.black or 0.0) if name == 'white' else 0.0)):.2f} %"
    if name == "psf_fwhm":
        return f"{v:.2f}″" if stack is not None and (stack.scale or stack.meta.get_value("scale")) else f"{v:.2f} px"
    if name == "balance":
        return "red {:.2f}, green {:.2f}, blue {:.2f}".format(*v)
    if name == "layers":
        return "; ".join(f"{a:.2f} (denoise {d:.2f})" for a, d in v)
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, str):
        return {"auto": "As usual", "none": "None"}.get(v, v.capitalize()) if name == "sun_colour" else WORDS.get(v, v)
    return f"{v:.2f}"


def in_a_row(names, s: FinishSettings, stack: Stack | None = None) -> str:
    """"Sharpness 0.12, Blur 0.60″, ..."."""
    grey = stack is not None and not stack.colour
    return ", ".join(f"{NAME[n]} {shown(n, s, stack)}" for n in names if not (grey and n in _COLOUR))


def _tidy(v: float) -> float:
    """0.6 for 0.6000003, what a number becomes on its way through pixels and back; every other number as it is."""
    short = round(v, 4)
    return short if abs(v - short) <= 2e-6 * abs(v) else v


def as_text(asked: FinishSettings, used: FinishSettings | None = None, stack: Stack | None = None) -> str:
    """All settings that count for this picture, one to a line, tab by tab. used: with what the program found by itself, which
    is told behind "auto". By hand too the Sharpness and the Blur count: with them the picture was made that the layers begin
    with."""
    kind = stack.meta.get_value("object") if stack is not None else None
    sun, moon = kind == "sun", kind == "moon"
    colour = stack is None or stack.colour
    out, tab = [], ""
    for name, words, where in CONTROLS:
        if (name in (_NOT_SUN if sun else _SUN) or name == "terminator" and not moon or name == "clean_moons" and moon
                or name in _COLOUR and not colour and not sun
                or name == "layers" and asked.auto):
            continue
        if where != tab:
            tab = where
            out.append(f"{tab}:")
        # (the white point is told from the black one, also when the program has found that)
        there = replace(asked, black=used.black) if name == "white" and asked.black is None and used is not None else asked
        v = shown(name, there, stack)
        if v == "auto" and used is not None and getattr(used, name) is not None:
            v = f"auto ({shown(name, used, stack)})"
        out.append(f"  {words}: {v}")
    return "\n".join(out)


def as_options(s: FinishSettings, recipe: FinishSettings | None = None) -> str:
    """The same for the command line, "--set strength=0.16 --set ..."; what is as usual is left out. recipe: what the command
    line begins with. Where that says something else than usual, the setting is written also when it is as usual."""
    usual, out = FinishSettings(), []
    for name, v in s.to_json().items():
        if v != getattr(usual, name) or v != getattr(recipe or usual, name):
            v = _tidy(v) if isinstance(v, float) else v
            word = str(v).lower() if isinstance(v, bool) else json.dumps(v).replace(" ", "") if isinstance(v, list) else str(v)
            out.append(f"--set {name}={word}")
    return " ".join(out)

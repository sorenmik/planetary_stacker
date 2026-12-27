"""Where the planet is on a picture, how it turns, and pictures turned to one moment: what WinJUPOS does, by itself.

planet.py     PlanetView: body + time + outline; picture px <-> longitude and latitude; light and viewing angles
fit.py        find_outline: centre, radius, pole direction found on a stack; find_orientation: north from two stacks
limb.py       the light on a plain globe (limb darkening, phase, blur), fitted, taken out and put back
derotate.py   turn (one picture to another moment), derotate (several stacks to one), helped (was it worth it)
frames.py     FrameGeometry: where each spot is in every single frame, for turning inside the stack; field rotation
winds.py      Rotation: Systems I, II, III and the wind of each latitude
moons.py      Jupiter's moons and their shadows: found, cut out, put back on their own paths
saturn.py     the rings: what they hide, where their shadow falls, what does not turn
mono.py       combine_filters: R, G, B (IR, L) stacks taken one after another into one colour stack
maps.py       cylindrical and polar maps from many stacks, and a globe drawn from a map for any moment
compare.py    the comparison with WinJUPOS, prepared
simulate.py   planets drawn by the imager's renderer as pictures and stacks: known truth for tests

No Qt in here. Nothing is imported until asked for: `from planetary_stacker.geometry.derotate import derotate`.
"""

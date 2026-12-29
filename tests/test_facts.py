"""What the Object view says about a planet, and that it is turned as the picture is."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from planetary_stacker.geometry import facts
from planetary_stacker.gui import backend
from planetary_stacker.model import Meta, Outline

T = 1735773200.0  # 2025-01-01 23:13:20 UTC
SITE = (50.0, 10.0)


def rows(key, time=T, **more):
    bv = facts.body_at(key, time, more.get("site"))
    return dict(facts.facts(bv, **more))


def test_the_facts_of_jupiter():
    r = rows("jupiter", site=SITE, aperture_mm=203.0, scale=0.12, grs=60.0, events=facts.moon_events(T))
    assert r["Size"] == "47.0″ × 43.9″" and r["Central meridian"].startswith("I 34") and " II 12" in r["Central meridian"]
    assert r["Height"] == "54°; highest 62° at 21:19 UTC"
    assert r["Longest recording"].startswith("2 min") and "blurs 0.57″" in r["Longest recording"]
    assert "Europa in Jupiter's shadow" in r["Moons"]
    assert set(facts.KEY_ROWS) & set(r) == {"Size", "Height", "Central meridian", "Great Red Spot", "Longest recording"}


def test_what_is_not_known_is_left_out():
    r = rows("jupiter")
    assert not {"Height", "Great Red Spot", "Longest recording", "Moons"} & set(r)


@pytest.mark.parametrize("off, says", [(0, "in the middle of the disk"), (-30, "50 min past the middle of the disk"),
                                       (30, "50 min before the middle of the disk"), (170, "on the far side")])
def test_where_the_red_spot_was(off, says):
    """It comes to the middle when the central meridian has grown to its longitude."""
    cm2 = facts.body_at("jupiter", T).extras["cm2"]
    assert rows("jupiter", grs=(cm2 + off) % 360)["Great Red Spot"].startswith(says)


def test_a_planet_below_the_horizon_is_told():
    assert "is the time right?" in rows("mercury", site=SITE)["Height"]


@pytest.mark.parametrize("key", ["saturn", "mars", "venus", "mercury", "uranus", "neptune", "moon", "sun"])
def test_every_body_has_facts(key):
    r = rows(key, site=SITE, aperture_mm=150.0, scale=0.2)
    assert r["Size"] and r["Axis"] and ("Rings" in r) == (key == "saturn") and ("Season" in r) == (key == "mars")
    assert all(b and "nan" not in b for b in r.values())


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("key, deg", [("jupiter", 0.0), ("jupiter", 200.0), ("saturn", 75.0)])
def test_the_pole_points_where_it_does_on_the_picture(key, deg, mirrored):
    bv = facts.body_at(key, T)
    to_picture = np.linalg.inv(facts.orientation(bv, deg, None, mirrored))  # sky (east, north) -> x, y down
    x, y = to_picture @ np.asarray(bv.pole_sky()[:2], float)
    assert abs((math.degrees(math.atan2(x, -y)) - deg + 180) % 360 - 180) < 0.05
    (ex, ey), (nx, ny) = to_picture @ [1.0, 0.0], to_picture @ [0.0, 1.0]
    assert (ex * ny - ey * nx > 0) != mirrored  # (north up, east left, y down: not mirrored)


def settings(**more):
    return SimpleNamespace(site_known=False, latitude=1.0, longitude=2.0, **more)


def known(**values) -> Meta:
    m = Meta()
    for k, v in values.items():
        m.put(k, v, "imager")
    return m


def test_the_picture_says_how_it_is_turned():
    outline = Outline(50, 50, 20, 0.95, 33.0, True)
    s = backend.sky_of("jupiter", T, known(aperture_mm=200.0), settings(), outline,
                       {"outline": {"north_known": True, "mirrored_known": True}})
    assert (s.pole, s.mirrored, s.sure, s.site, s.aperture_mm) == (33.0, True, True, None, 200.0)
    s = backend.sky_of("jupiter", T, known(), settings(), outline, {"outline": {"north_known": False, "mirrored_known": False}})
    assert not s.sure and "not known" in s.turned
    # without a stack: as the files say, and what was typed goes before them
    m = known(north_deg=12.0, north_from="calibration", mirrored=True)
    s = backend.sky_of("jupiter", T, m, settings())
    assert (s.pole, s.north, s.mirrored, s.sure) == (None, 12.0, True, True)
    s = backend.sky_of("jupiter", T, m, settings(), typed={"north_deg": 90.0, "mirrored": False})
    assert (s.north, s.mirrored, s.sure) == (90.0, False, True)
    m = known(north_from="assumed")
    m.put("north_deg", 12.0, "assumed")
    s = backend.sky_of("jupiter", T, m, settings())
    assert s.north == 0.0 and not s.sure and "north up" in s.turned
    m.put("north_deg", 90.0, "typed in")  # (a saved stack in which it was typed)
    s = backend.sky_of("jupiter", T, m, settings())
    assert s.north == 90.0 and s.sure


def test_nothing_is_drawn_for_a_time_that_nobody_knows():
    copied = known(time_from="file's date")
    for t, m in ((None, known()), (T, copied)):
        s = backend.sky_of("mars", t, m, settings())
        assert s.time is None and not s.sure and "not known" in s.turned
    assert backend.sky_of("mars", T, copied, settings(), typed={"mid": T}).time is not None
    s = backend.sky_of(None, T, known(), settings())  # (nobody knows what it is: it is asked for)
    assert s.object == "" and s.time is None and "This is …" in s.turned and not s.sure
    assert backend.sky_of(None, T, known(target="ISS"), settings()) is None and backend.sky_of("comet", T, known(), settings()) is None


def test_of_an_animation():
    film = backend.Film([None] * 3, [T, T + 600, T + 1200], "jupiter")
    film.of = SimpleNamespace(info={"pole_deg": 40.0, "mirrored": True, "north_known": True})
    s = backend.sky_of_film(film, 1, settings())
    assert abs(s.time - T - 600) <= 5 and (s.pole, s.mirrored, s.sure) == (40.0, True, True)
    film.of = SimpleNamespace(about={})  # (a file of an older version)
    assert backend.sky_of_film(film, 1, settings()).sure is False
    assert backend.sky_of_film(backend.Film([None], [0.0], "jupiter"), 0, settings()) is None  # (its times are not known)
    assert backend.sky_of_film(backend.Film([None], [], "jupiter"), 0, settings()) is None


def test_derotating_does_not_turn_round_what_the_moons_told():
    from planetary_stacker.geometry import simulate as sim
    from planetary_stacker.geometry.planet import outline_for
    from planetary_stacker.jobs import Job
    o = outline_for("jupiter", T, 23.4 / 40.0, 30.0, False, (55.0, 54.0))
    stacks = [sim.stack("jupiter", T + 720 * k, o, (110, 110), noise=0.004, seed=k) for k in range(2)]
    for s in stacks:
        s.info["outline"] = {"turn_known": True, "north_known": True, "mirrored_known": True}
    _, notes = backend.derotate(stacks, None, Job(), "jupiter")
    assert all(s.outline is o for s in stacks) and not any("mirrored" in n for n in notes)


def test_north_typed_in_and_taken_back(monkeypatch):
    """Its end moves with it, and both are as the file has them when nothing is typed in any more."""
    from planetary_stacker.gui.session import Session
    from planetary_stacker.jobs import Job
    monkeypatch.setattr(backend, "place", lambda stack: [])
    from_file = known(north_deg=10.0, north_end_deg=14.0)
    piece = SimpleNamespace(stack=SimpleNamespace(meta=Meta(from_file), info={}, scale=None), typed={}, object="jupiter",
                            info=SimpleNamespace(meta=from_file))
    window = SimpleNamespace(work=SimpleNamespace(preview=lambda key, run, done, *a, **k: run(Job())), told=None)
    ends = []
    for typed in ({"north_deg": 200.0}, {"north_deg": 300.0}, {}):
        piece.typed = typed
        Session._place_again(window, [piece])
        ends.append((piece.stack.meta.get_value("north_deg"), piece.stack.meta.get_value("north_end_deg")))
    assert ends == [(200.0, 204.0), (300.0, 304.0), (10.0, 14.0)]

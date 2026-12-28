"""How a body of the solar system looked at one moment, in a few lines of text: its size, its height above the horizon, the
central meridian, the Great Red Spot, how long a recording may last. For the box at the top right of the picture.

The numbers are the imager's (bodies/info.py says the same about the present); here the moment lies in the past and all times
are UTC.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

from planetary_imager.bodies import info
from planetary_imager.bodies.ephemeris import BodyView, horizon, view
from planetary_imager.lunar.ephemeris import Site

NEAR_H = 3.0  # hours before and after: what Jupiter's moons did then
KEY_ROWS = ("Size", "Phase", "Height", "Central meridian", "Great Red Spot", "Rings", "Libration", "Longest recording")


def when(time: float) -> datetime:
    return datetime.fromtimestamp(float(time), timezone.utc)


def body_at(key: str, time: float, site: tuple[float, float] | None = None) -> BodyView:
    """The imager's view of the body. The place matters for the Moon only."""
    return view(key, when(time), Site(*site)) if site is not None else view(key, when(time))


def red_spot(time: float) -> float:
    """The System II longitude of the Great Red Spot, as far as it can be told from one value and its drift: the one that Planetary
    Imager was given on this computer, else the one it came with. It wanders unevenly: some degrees off after a year."""
    from planetary_imager.config import SETTINGS_FILE, Settings
    s = Settings()
    l2, on, drift = s.grs_l2, s.grs_date, s.grs_drift
    try:
        d = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        l2, on, drift = float(d["grs_l2"]), str(d["grs_date"]), float(d["grs_drift"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return info.grs_longitude(when(time), l2, on, drift)


def moon_events(time: float) -> list:
    """What Jupiter's moons did in the hours around: moons.Event, in the order of time. Takes a moment."""
    from planetary_imager.bodies.moons import events
    return events(when(time) - timedelta(hours=NEAR_H), 2 * NEAR_H)


def hm(t: datetime) -> str:
    return f"{t.astimezone(timezone.utc):%H:%M}"


def facts(bv: BodyView, site: tuple[float, float] | None = None, aperture_mm: float | None = None, scale: float | None = None,
          grs: float | None = None, events: list | None = None) -> list[tuple[str, str]]:
    """(name, text) rows. site: (latitude, longitude), scale: arcsec per pixel; what is not known is left out."""
    key, rows = bv.body.key, []
    if bv.flattening > 0.003:
        rows.append(("Size", f"{bv.diameter_arcsec:.1f}″ × {bv.polar_diameter_arcsec:.1f}″"))
    else:
        rows.append(("Size", info.fmt_angle_size(bv.diameter_arcsec)))
    if key == "moon":
        rows.append(("Phase", f"{info.moon_phase_name(bv)}, {bv.illuminated * 100:.0f} % lit"))
    elif key != "sun" and bv.illuminated < 0.995:
        rows.append(("Phase", f"{bv.illuminated * 100:.0f} % lit"))
    if site is not None:
        rows.append(("Height", _height(bv, Site(*site))))
    if key == "jupiter":
        e = bv.extras
        rows.append(("Central meridian", f"I {e['cm1']:.1f}°, II {e['cm2']:.1f}°, III {e['cm3']:.1f}°"))
        if grs is not None:
            rows.append(("Great Red Spot", _spot(bv, grs)))
    elif key == "sun":
        rows.append(("Central meridian", f"Carrington L0 {bv.sub_obs_lon:.1f}°, B0 {bv.sub_obs_lat:+.1f}°"))
    elif key == "moon":
        e = bv.extras
        l, b = e.get("libration_l", 0.0), e.get("libration_b", 0.0)
        rows.append(("Libration", f"{l:+.1f}° in longitude, {b:+.1f}° in latitude"))
    else:
        rows.append(("Central meridian", f"{bv.sub_obs_lon:.1f}°"))
    if key == "saturn":
        b = bv.extras["ring_b"]
        rows.append(("Rings", f"open {abs(b):.1f}°, {'north' if b >= 0 else 'south'} side"))
    if aperture_mm:
        blur = info.blur_allowed(aperture_mm, scale)
        limit = info.rotation_limit_s(bv, blur)
        if limit is not None:
            rows.append(("Longest recording", f"{info.fmt_duration(limit)}, then the rotation blurs {blur:.2f}″"))
    # the rest is shown on demand
    if key == "moon":
        rows.append(("Distance", f"{bv.distance_au * 149_597_870.7:,.0f} km".replace(",", " ")))
    else:
        rows.append(("Distance", f"{bv.distance_au:.3f} AU ({bv.light_time_s / 60:.1f} light-minutes)"))
    if bv.magnitude is not None and key != "sun":
        rows.append(("Brightness", f"magnitude {bv.magnitude:+.1f}"))
    if key not in ("sun", "moon"):
        rows.append(("From the Sun", f"{bv.elongation:.0f}°"))
    tilt = bv.sub_obs_lat_c
    rows.append(("Axis", f"north pole at position angle {bv.pole_pa:.0f}°; {'north' if tilt >= 0 else 'south'} pole tipped "
                         f"{abs(tilt):.1f}° toward us"))
    if key == "mars":
        ls = bv.extras.get("ls", 0.0)
        rows.append(("Season", f"Ls {ls:.0f}°: northern {info.MARS_SEASONS[int(ls // 90) % 4]}"))
    if key == "jupiter" and events:
        rows.append(("Moons", "; ".join(f"{hm(e.when)} {e.moon} {e.what}" for e in events)))
    return rows


def _height(bv: BodyView, site: Site) -> str:
    where = None
    if bv.body.key == "moon":
        from planetary_imager.lunar.ephemeris import moon_view

        def where(t: datetime) -> tuple[float, float]:
            v = moon_view(t, site)
            return v.ra, v.dec
    h = horizon(bv.ra, bv.dec, bv.when, site, where)
    if not h.up:
        return f"below the horizon ({h.altitude:.0f}°): is the time right?"
    return f"{h.altitude:.0f}°; highest {h.transit_altitude:.0f}° at {hm(h.transit)} UTC"


def _spot(bv: BodyView, grs: float) -> str:
    """Where the Great Red Spot was: in the middle, on its way, or behind the planet."""
    off = (grs - bv.extras["cm2"] + 180.0) % 360.0 - 180.0  # degrees until it is in the middle: it comes when the meridian grows
    before, after = info.grs_transits(bv, grs)
    if abs(off) > 90:
        return f"on the far side; in the middle at {hm(after)} UTC"
    if abs(off) < 3:
        return "in the middle of the disk"
    t = after if off > 0 else before
    minutes = abs((t - bv.when).total_seconds()) / 60
    return f"{minutes:.0f} min {'before' if off > 0 else 'past'} the middle of the disk"


def orientation(bv: BodyView, pole_deg: float | None, north_deg: float | None, mirrored: bool):
    """The unit-scale matrix from pixels to the sky (east, north) that the imager's drawing takes: from the planet's own pole on
    the picture, or from celestial north (both degrees clockwise from up)."""
    from planetary_imager.control.field import manual_px_to_sky

    from .planet import north_deg_for
    if pole_deg is not None:
        north_deg = north_deg_for(bv, pole_deg, mirrored)
    return manual_px_to_sky(0.0 if north_deg is None or not math.isfinite(north_deg) else north_deg, bool(mirrored))

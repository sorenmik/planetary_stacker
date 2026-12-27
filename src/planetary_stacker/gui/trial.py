"""A small made-up night: recordings of a simulated Jupiter as the imager writes them. For the build's own check and for the
tests; quick to make, so the seeing is simple (a shift and a blur that change from frame to frame). The bench has the honest
simulation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

T0 = datetime(2026, 12, 26, 21, 39, tzinfo=timezone.utc).timestamp()


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds")


def small_night(folder: Path, recordings: int = 5, frames: int = 80, step_s: float = 240.0, seconds: float = 40.0,
                size: tuple[int, int] = (150, 170),
                cloudy: tuple[int, ...] = (), key: str = "jupiter", seed: int = 1, seeing=lambda k: 1.4) -> list[Path]:
    """`recordings` files of `frames` colour frames, one every step_s seconds. cloudy: numbers of those behind clouds."""
    from planetary_imager.bodies.catalog import BODIES
    from planetary_imager.capture.frame_log import FrameLog
    from planetary_imager.capture.naming import winjupos_stem, write_sidecar
    from planetary_imager.hardware.camera import Roi
    from planetary_imager.imaging.ser import SerWriter

    from ..finish.trial import planet

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    name, out = BODIES[key].name, []
    h, w = size
    for k in range(recordings):
        t = T0 + k * step_s
        truth, _outline, scale = planet(key, 0.36 * min(size), size, datetime.fromtimestamp(t + seconds / 2, timezone.utc))
        path = folder / f"{winjupos_stem(name, t + seconds / 2)}.ser"
        light = 0.35 if k in cloudy else 1.0
        log = FrameLog(path.with_suffix(".csv"))
        with SerWriter(path, w, h, "RGGB", 8, instrument="ZWO ASI462MC", telescope="C11") as ser:
            for i in range(frames):
                blur = 1.0 + 1.6 * rng.random() ** 2
                m = np.array([[1, 0, rng.normal(0, 1.5)], [0, 1, rng.normal(0, 1.5)]], np.float32)
                img = cv2.warpAffine(cv2.GaussianBlur(truth, (0, 0), blur), m, (w, h)) * light + 0.03
                raw = np.empty((h, w), np.float32)
                raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2] = (img[0::2, 0::2, 0], img[0::2, 1::2, 1],
                                                                                      img[1::2, 0::2, 1],
                                                                                      img[1::2, 1::2, 2])
                raw += rng.normal(0, 0.012, raw.shape).astype(np.float32)
                at = t + seconds * i / frames
                ser.write(np.clip(raw * 255, 0, 255).astype(np.uint8), at)
                log.add(at, (0.02 / blur ** 2, w / 2 + m[0, 2], h / 2 + m[1, 2], 153 * light), Roi(0, 0, w, h, 1))
        log.close()
        write_sidecar(path.with_suffix(".txt"), {
            "Camera": "ZWO ASI462MC", "Target": name, "Object": key, "Frames": frames, "Dropped": 0, "Start_UTC": iso(t),
            "Mid_UTC": iso(t + seconds / 2),
            "End_UTC": iso(t + seconds), "Exposure_ms": 5.0, "Gain": 250, "Sensor": "colour", "Bayer": "RGGB",
            "Telescope": "C11", "Aperture_mm": 280,
            "ImageScale_arcsec_px": f"{scale:.4f}", "NorthFrom": "mount", "NorthAtStart_deg": 0.0,
            "NorthAtEnd_deg": 0.0, "Mirrored": "False", "Seeing_arcsec": f"{seeing(k):.2f}",
            "Software": "Planetary Imager 0.2.0"})
        out.append(path)
    return out


def small_mosaic(folder: Path, size: int = 900, tile: tuple[int, int] = (420, 320), frames: int = 24,
                 again: tuple[int, ...] = (1,),
                 seed: int = 1, moon: tuple[np.ndarray, object, float] | None = None) -> list[Path]:
    """A mosaic of the simulator's Moon as the imager records it: a recording for each tile, and its list (tiles.json). again:
    tiles that were behind clouds and were recorded a second time. moon: from `real_moon`, instead of the made-up one."""
    from planetary_imager.capture.naming import winjupos_stem, write_sidecar
    from planetary_imager.imaging.ser import SerWriter

    from ..mosaic.trial import make_trial, moon_picture

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth, view, scale = moon or (moon_picture(size), None, 2.0)
    light = {} if view is None else {"phase": view.illuminated, "limb_pa_deg": view.bright_limb_pa}
    north = {} if view is None else {"NorthFrom": "plate solve", "NorthAtStart_deg": 0.0, "NorthAtEnd_deg": 0.0,
                                     "Mirrored": "False"}
    trial = make_trial(truth, *tile, off_px=5, clouded=again, again=again, noise=0.0, scale=scale, time0=T0 - 9000, **light)
    out, w, h = [], *tile
    for k, st in enumerate(trial.tiles):
        t, true = T0 - 9000 + 60 * k, trial.true[k]
        path = folder / f"{winjupos_stem('Moon', t + 10, f'mosaic-r{true.row:02d}c{true.col:02d}')}.ser"
        with SerWriter(path, w, h, "MONO", 8, instrument="ZWO ASI290MM", telescope="C11") as ser:
            for i in range(frames):
                m = np.array([[1, 0, rng.normal(0, 1.2)], [0, 1, rng.normal(0, 1.2)]], np.float32)
                img = cv2.warpAffine(st.image, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
                img = cv2.GaussianBlur(img, (0, 0), 0.6 + rng.random()) + rng.normal(0, 0.012, (h, w)).astype(np.float32)
                ser.write(np.clip(img * 230 + 6, 0, 255).astype(np.uint8), t + 20 * i / frames)
        write_sidecar(path.with_suffix(".txt"), {
            "Camera": "ZWO ASI290MM", "Target": "Moon", "Object": "moon", "Frames": frames, "Dropped": 0, "Start_UTC": iso(t),
            "Mid_UTC": iso(t + 10),
            "End_UTC": iso(t + 20), "Exposure_ms": 4.0, "Gain": 100, "Sensor": "mono", "Bayer": "-", "Telescope": "C11",
            "Aperture_mm": 280,
            "ImageScale_arcsec_px": scale, **north, "MosaicTile": f"{true.index + 1}/{len(trial.hints['tiles'])}",
            "Software": "Planetary Imager 0.2.0"})
        trial.hints["tiles"][true.index]["file"] = str(path)  # (a tile recorded again: the later one)
        out.append(path)
    name = f"mosaic-{datetime.fromtimestamp(T0 - 9030, timezone.utc):%Y%m%d-%H%M%S}-tiles.json"
    (folder / name).write_text(json.dumps(trial.hints), encoding="utf-8")
    return out


def real_moon(size: int = 1500) -> tuple[np.ndarray, object, float] | None:
    """The Moon as it stood that evening, drawn from NASA's maps: (picture, its MoonView, arcsec per px). None: the maps are not
    on this computer."""
    from planetary_imager.lunar.ephemeris import moon_view
    from planetary_imager.lunar.frame import MoonFrame
    from planetary_imager.lunar.render import render

    from ..mosaic.moonmap import moon_maps

    maps = moon_maps()
    if maps is None:
        return None
    view = moon_view(datetime.fromtimestamp(T0 - 9000, timezone.utc))
    scale = 2 * view.radius_arcsec * 1.04 / size
    frame = MoonFrame(view, np.array([[-scale, 0], [0, -scale]]), ((size - 1) / 2, (size - 1) / 2))
    moon = render(view, maps, frame.px_to_sky, frame.centre, (size, size))
    return (moon * 0.8 / np.percentile(moon[moon > 0], 99.5)).astype(np.float32), view, scale

"""Teaching the trained noise remover (finish/trained_noise.py) on simulated stacks, whose noise is known.

    P="bash scripts/py.sh -m planetary_stacker.bench.teach_noise"
    $P make out/noise/data --count 504 --seed 11   places of many stacks: what the network is told, the layer with noise and without
    $P learn out/noise/data                        teach it, write finish/trained_noise.npz
    $P test                                        finished pictures with the usual remover and with the trained one

(With these numbers the network in the program was made. It was judged with `test --count 100` on the seeds 89 and 93.)

The stacks are those of `teach.py`. The network is taught to make (kept part) x (layer) come as near as it can to the same layer
without the noise, on average over places that look the same to it.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..finish import colour, recipe, smear, trained_noise, wavelets
from ..finish.which import finisher_for
from . import teach

PLACES = 500  # of each layer of each stack
LEFT = 0.25  # how much noise that is left counts, against detail that is taken out (1) ...
TRUE = 0.8  # ... and how much the difference to the truth itself does
HIDDEN = (12, 6)  # (24 and 16 did no better on stacks never seen, and take three times as long to ask)
ACT = "hard"  # what the hidden layers do, see trained_noise.Net


def _stack(seed: int):
    rng = np.random.default_rng(seed)
    key = str(rng.choice([k for k, _ in teach.PLANETS], p=[p for _, p in teach.PLANETS]))
    truth = teach.draw(rng, key)
    quiet: list = []
    return rng, key, truth, teach.spoil(rng, truth, quiet), quiet[0]


def _without_noise(f, look, stack, quiet: np.ndarray, x: np.ndarray, sky: np.ndarray | None, bal: np.ndarray) -> np.ndarray:
    """The sharpened picture x as it would be without noise. The noise that was put in goes the way that the difference of the
    halves goes: the same shifts, the same filter. What it leaves is taken off. (Not the truth: what the sharpening could not
    bring back, or put a little wrong, is no noise, and a remover that flattens it makes the picture dull.)"""
    e = (stack.image - quiet).astype(np.float32)
    e = e if e.ndim == 3 else e[..., None]
    p = dict(f.prepared(look.align_colours, None, look.smear))
    e = np.dstack([smear.take_out(np.ascontiguousarray(colour.shift_channel(np.ascontiguousarray(e[..., c]), *p["shifts"][c])
                                                       if any(p["shifts"][c]) else np.ascontiguousarray(e[..., c])), p["smear"][c])
                   for c in range(e.shape[2])])
    p["a"], p["b"] = e, -e
    f._cache.pop("transforms", None)
    n = f._sharpen(p, look)["noise"] * bal
    f._cache.pop("transforms", None)
    return x - (n if sky is None else n * sky)


def _lesson(seed: int) -> dict:
    """Places of one stack."""
    rng, _, truth, stack, quiet = _stack(seed)
    look = replace(recipe.built_in(stack.meta.get_value("object")).finish, strength=float(rng.uniform(-0.3, 0.5)))
    f = finisher_for(stack)
    _, used, info, _ = f._linear(look, None)
    x, noise = f._cache["noise_layers"][1]["x"], f._cache["sharpen"][1]["noise"] * np.array(used.balance or [1.0], np.float32)
    sky = f._cache["noise_layers"][1]["sky"]
    noise = noise if sky is None else noise * sky
    # the truth, in the brightness and colours of the picture: colour by colour, compared where both are smooth
    t = truth.image if truth.image.ndim == 3 else truth.image[..., None]
    size, real = max(2.0, 1.5 * truth.limit_px), np.empty_like(x)
    for c in range(x.shape[2]):
        a, b = (cv2.GaussianBlur(np.ascontiguousarray(v[..., c]), (0, 0), size)[truth.on] for v in (x, t))
        real[..., c] = t[..., c] * float(a @ b) / max(float(b @ b), 1e-12)
    want = _without_noise(f, look, stack, quiet, x, sky, np.array(used.balance or [1.0], np.float32))
    on = truth.on
    parts = [(x[..., 0], noise[..., 0], want[..., 0], real[..., 0])]
    if x.shape[2] == 3:
        lum = [v.mean(axis=2) for v in (x, noise, want, real)]
        parts = [tuple(lum)] + [tuple(v[..., c] - m for v, m in zip((x, noise, want, real), lum)) for c in range(3)]
    near = cv2.dilate(on.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
    feats, layer, true, weight, also, bright = [], [], [], [], [], {}
    for k, (v, n, w, r) in enumerate(parts):
        lay, nlay, tlay, rlay = (wavelets.split(np.ascontiguousarray(q), trained_noise.LAYERS)[0] for q in (v, n, w, r))
        power, quiet = trained_noise.powers(lay), trained_noise.powers(nlay)
        for j in range(trained_noise.LAYERS):
            q = trained_noise.describe(lay, power, quiet, j, info["blur_px"], info["detail_px"], bright.get(j) if k else None,
                                       truth.outline is None)
            if k == 0:
                bright[j] = q[..., 0]
            s = trained_noise.step_of(j)
            h, wd = q.shape[:2]
            # (one place of the smaller grid stands for several pixels: their products are averaged)
            ll, lt, tt, lr = (trained_noise._smaller(z.astype(np.float32), s)
                              for z in (lay[j] ** 2, lay[j] * tlay[j], tlay[j] ** 2, lay[j] * rlay[j]))
            ys, xs = np.nonzero(trained_noise._smaller(near.astype(np.float32), s)[:h, :wd] > 0.5)
            pick = rng.choice(len(ys), min(PLACES // (1 if k == 0 else 3), len(ys)), replace=False)
            ys, xs = ys[pick], xs[pick]
            # each layer counts alike, each stack too; colours a third of the brightness
            unit = (1.0 if k == 0 else 0.33) / max(float(ll[near[:h * s:s, :wd * s:s][:h, :wd]].mean()), 1e-20)
            feats.append(q[ys, xs])
            layer.append(ll[ys, xs] * unit)
            true.append(lt[ys, xs] * unit)
            weight.append(tt[ys, xs] * unit)
            also.append(lr[ys, xs] * unit)
    return {"f": np.concatenate(feats).astype(np.float32), "ll": np.concatenate(layer), "lt": np.concatenate(true),
            "tt": np.concatenate(weight), "lr": np.concatenate(also)}


def _lessons(seeds: list[int], file: str) -> str:
    cv2.setNumThreads(1)
    got = []
    for s in seeds:
        try:
            got.append(_lesson(s))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError, KeyError) as e:
            print(f"lesson {s}: {e!r}", file=sys.stderr, flush=True)
    np.savez_compressed(file, **{k: np.concatenate([g[k] for g in got]) for k in got[0]},
                        stack=np.concatenate([np.full(len(g["ll"]), i) for i, g in enumerate(got)]))
    return f"{file}: {len(got)}"


def make(folder: Path, count: int, seed: int, workers: int, piece: int = 12) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    first = seed * 100000
    todo = [(list(range(s, min(s + piece, first + count))), str(folder / f"{s}.npz")) for s in range(first, first + count, piece)]
    todo = [v for v in todo if not Path(v[1]).exists()]
    began = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, said in enumerate(pool.map(_lessons, *zip(*todo))):
            print(f"{i + 1}/{len(todo)}  {said}  {time.monotonic() - began:.0f} s", flush=True)


def loss(kept: np.ndarray, d: dict) -> float:
    """The mean square difference to the truth's layers, in parts of the layers' own strength."""
    return float(np.mean(kept * kept * d["ll"] - 2 * kept * d["lt"] + d["tt"]))


def usual(f: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """What the usual remover keeps at these places."""
    from ..finish.finish import NOISE_BY_LAYER
    by = np.array([*NOISE_BY_LAYER, 0.0, 0.0])[f[:, 9].astype(int)] * np.where(f[:, 10] > 0, 1.6, 1.0) * amount
    return np.maximum(1 - by * by * np.exp(-f[:, 0]), 0)


def _weigh(d: dict, stack: np.ndarray) -> None:
    """Each layer of each stack counts alike (colours a third): measured in what the picture and the truth have there together.
    (The truth can hold much more than the picture shows, where the blur left nothing: no remover can bring that back.)"""
    colours = d["f"][:, 10] > 0
    group = np.unique(stack * 100 + d["f"][:, 9].astype(int) * 2 + colours, return_inverse=True)[1]
    many = np.bincount(group)
    have = (np.bincount(group, d["ll"]) + np.bincount(group, d["tt"])) / many
    unit = (np.where(colours, 0.33, 1.0) / np.maximum(have[group], 1e-12)).astype(np.float32)
    for k in ("ll", "lt", "tt", "lr"):
        d[k] = d[k] * unit


def learn(folders: list[Path], rounds: int, file: Path, left: float = LEFT, true: float = TRUE) -> None:
    files = sorted(q for folder in folders for q in folder.glob("*.npz"))
    parts = [dict(np.load(f)) for f in files]
    every = {k: np.concatenate([p[k] for p in parts]) for k in ("f", "ll", "lt", "tt", "lr")}
    kept_back = np.concatenate([(7 * i + p["stack"]) % 8 == 0 for i, p in enumerate(parts)])  # (whole stacks)
    _weigh(every, np.concatenate([1000 * i + p["stack"] for i, p in enumerate(parts)]))
    # the error is made of two parts, detail lost (1 - kept)^2 |signal|^2 and noise left kept^2 |noise|^2. Lost detail is worse
    noise = np.maximum(every["ll"] - 2 * every["lt"] + every["tt"], 0)
    # (`lr`: where the sharpening left detail too weak, the truth is stronger still, and nothing should be taken away)
    every["ll"], every["lt"] = every["tt"] + left * noise + true * every["ll"], every["tt"] + true * every["lr"]
    test, d = ({k: v[on] for k, v in every.items()} for on in (kept_back, ~kept_back))
    middle, spread = d["f"].mean(axis=0), np.maximum(d["f"].std(axis=0), 1e-2)
    x, xt = (np.clip((v["f"] - middle) / spread, -4, 4).astype(np.float32) for v in (d, test))
    print(f"{len(x)} places; nothing taken out: {loss(np.ones(len(xt)), test):.4f}; the usual remover: "
          f"{loss(usual(test['f']), test):.4f} (half: {loss(usual(test['f'], 0.5), test):.4f})", flush=True)
    rng = np.random.default_rng(0)
    n, (h1, h2) = x.shape[1], HIDDEN
    w = [rng.normal(0, 1 / math.sqrt(n), (n, h1)), np.zeros(h1), rng.normal(0, 1 / math.sqrt(h1), (h1, h2)), np.zeros(h2),
         np.zeros((h2, 1)), np.ones(1)]
    w = [v.astype(np.float32) for v in w]
    m1, m2, step, size = [np.zeros_like(v) for v in w], [np.zeros_like(v) for v in w], 0, 4096
    cap = np.percentile(d["ll"], 99.9)  # (a few very bright places must not decide everything)
    down = np.minimum(1.0, cap / np.maximum(d["ll"], 1e-12))
    ll, lt = (d["ll"] * down).astype(np.float32), (d["lt"] * down).astype(np.float32)
    best, keep = 1e9, w
    for r in range(rounds):
        lr = 4e-3 * 0.5 * (1 + math.cos(math.pi * r / rounds)) + 2e-5
        order = rng.permutation(len(x))
        for i in range(0, len(x) - size + 1, size):
            k = order[i:i + size]
            a, b, out = trained_noise.forward(w, x[k], ACT)
            back = ((out[:, 0] * ll[k] - lt[k]) * out[:, 0] * (1 - out[:, 0]))[:, None] / size
            db = (back @ w[4].T) * trained_noise.slope(b, ACT)
            da = (db @ w[2].T) * trained_noise.slope(a, ACT)
            grads = [x[k].T @ da, da.sum(axis=0), a.T @ db, db.sum(axis=0), b.T @ back, back.sum(axis=0)]
            step += 1
            for q, g in enumerate(grads):
                m1[q] = 0.9 * m1[q] + 0.1 * g
                m2[q] = 0.999 * m2[q] + 0.001 * g * g
                w[q] = w[q] - (lr * m1[q] / (1 - 0.9 ** step) / (np.sqrt(m2[q] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        now = loss(trained_noise.forward(w, xt, ACT)[-1][:, 0], test)
        if now < best:
            best, keep = now, [v.copy() for v in w]
        if r % 5 == 4 or r == rounds - 1:
            print(f"round {r + 1}: {now:.4f} (best {best:.4f})", flush=True)
    trained_noise.Net(middle.astype(np.float32), spread.astype(np.float32), keep, f"{len(files)} files, {best:.4f}", ACT).save(file)
    print(f"{file}: {file.stat().st_size / 1e3:.0f} kB")


def examine(seed: int) -> tuple:
    """(kind, points with the usual remover, with none, with the trained one)"""
    cv2.setNumThreads(1)
    _, key, truth, stack, _ = _stack(seed)
    look = recipe.built_in(stack.meta.get_value("object")).finish
    f = finisher_for(stack)
    usual_, none = f.finish(look), f.finish(replace(look, denoise=0.0))
    aim = teach.Aim(truth, look, usual_.image.ndim == 3)
    trained = f.finish(replace(look, trained_noise=True))
    return key, *(aim.score(v.image)[0] for v in (usual_, none, trained)), seed


def test(count: int, seed: int, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        got = list(pool.map(examine, range(seed * 100000, seed * 100000 + count), chunksize=2))
    p = np.array([v[1:4] for v in got])
    d = p[:, 2] - p[:, 0]
    print(f"{len(got)} stacks: usual {p[:, 0].mean():.2f}, none {p[:, 1].mean():.2f}, trained {p[:, 2].mean():.2f} "
          f"({d.mean():+.2f}); better {np.mean(d > 0.1):.0%}, worse {np.mean(d < -0.1):.0%}")
    for k, _ in teach.PLANETS:
        s = [i for i, v in enumerate(got) if v[0] == k]
        if s:
            print(f"  {k:8} {len(s):3}  {p[s, 0].mean():6.2f} -> {p[s, 2].mean():6.2f}")
    for i in np.argsort(d)[:5]:
        print(f"  worst: {got[i][4]} {got[i][0]} {p[i].round(1)}")


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="what", required=True)
    p = sub.add_parser("make")
    p.add_argument("folder", type=Path)
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("learn")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--left", type=float, default=LEFT)
    p.add_argument("--true", type=float, default=TRUE)
    p.add_argument("--file", type=Path, default=trained_noise.FILE)
    p = sub.add_parser("test")
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--seed", type=int, default=88)
    p.add_argument("--workers", type=int, default=6)
    got = a.parse_args(argv)
    if got.what == "make":
        make(got.folder, got.count, got.seed, got.workers)
    elif got.what == "learn":
        learn(got.folders, got.rounds, got.file, got.left, got.true)
    else:
        test(got.count, got.seed, got.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())

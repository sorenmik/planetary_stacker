"""The stacking pass on the graphics card: every frame placed, moved and added up there, in batches, without coming back in
between. Through `wgpu` (WebGPU: Vulkan or DirectX 12 on Windows, Vulkan on Linux, Metal on a Mac), on cards of every maker.

Off unless it is asked for (USE, or the environment variable PLANETARY_STACKER_GPU). `wgpu` need not be installed, and this
process never imports it: a helper process does the work (gpu_chip.py says why), and this side reads the frames, hands them over
in shared memory and takes the sums back.

The processor's way in stacker.py is the measure of what is right: the first frames of every recording are stacked both ways and
compared. At anything unusual (no card, too little memory, an error, a lost card, another picture) `stack_pass` gives None, says
why in one sentence, and the processor does the work."""
from __future__ import annotations

import atexit
import copy
import importlib.util
import logging
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory

import numpy as np

from ..jobs import Job, Stopped
from . import align
from .frames import free_memory, threads
from .gpu_chip import HEAD, RING, NotHere, Work

log = logging.getLogger(__name__)

# "off", "on", or which way to the card: "vulkan", "d3d12", "metal". The environment variable PLANETARY_STACKER_GPU goes first
USE = "off"
WORTH = 4e8  # pixels in all frames together: with less the processor is done before the card has started
BATCH_PIXELS = 40_000_000  # about so many pixels are worked on at once ...
BATCH_FRAMES = (2, 32)  # ... and so many frames
READERS = 4  # threads that read frames for the card
MAX_SHARES = 8  # shares of the frames that can be tried in one pass
SHARED = 0.6  # of the memory that is free, this much may be used by the card (most cards here share it with the processor)
PATIENCE = 60.0  # s: a card that gives no sign for so long is lost
CHECK_FRAMES = 2  # so many frames are stacked by the processor too, and compared
# how far the two may be apart, of the brightness: on average, and at all but 0.1 % of the pixels
SAME_MEAN, SAME_MOST = 2e-4, 2e-3
HELPER = "--graphics-card-helper"  # what a built program has to be started with to run gpu_chip.helper()

# passes made on the card since the program began, and those that the card should have made and could not (night/speed.py)
made = refused = 0
_lock = threading.Lock()  # one stacking pass at a time
_helper: _Helper | None = None  # kept for the next recording: starting it takes seconds


def asked_for() -> str:
    """"off", "on", or the way to the card that was asked for."""
    how = os.environ.get("PLANETARY_STACKER_GPU", "").strip().lower() or str(USE).lower()
    return {"1": "on", "auto": "on", "yes": "on", "0": "off", "no": "off", "dx12": "d3d12"}.get(how, how)


def card(how: str = "on") -> str:
    """The name of the graphics card that would be used. NotHere (or another error) when there is none."""
    with _lock:
        try:
            return _open(how, Job()).card
        except Exception:
            _let_go()
            raise


def wake(run) -> None:
    """Starts the helper process already, when it will probably be needed soon: the references are made in the meantime."""
    how = asked_for()
    if how == "off" or float(run.analysis.good.sum()) * run.w * run.h < WORTH or not _lock.acquire(blocking=False):
        return
    try:
        _start(how)
    except Exception:  # noqa: BLE001 (stack_pass meets it again and says it)
        _let_go()
    finally:
        _lock.release()


def stack_pass(run, refs: list[align.Reference], plans: list[tuple[np.ndarray, np.ndarray | None]], raw: bool, job: Job
               ) -> list | None:
    """What run.stack_pass (stacker.py) gives, made on the graphics card, or None: then the processor must do it. `run` is only
    changed when it worked, but for run.card (the card's name) and run.card_said (why it was not used, a sentence)."""
    global made, refused
    how = asked_for()
    if how == "off":
        return None
    frames = _frames(run, plans)
    if len(frames) < 2 * CHECK_FRAMES or len(frames) * float(run.w * run.h) < WORTH:
        return None
    job.step(0.0, "Stacking")
    if not _lock.acquire(blocking=False):
        run.card_said = "The graphics card was not used: it is busy with another recording. The processor did the work."
        return None
    going = None
    try:
        work = _work(run, refs, plans, raw)
        helper = _open(how, job)
        going = _Pass(helper, work, run, refs, plans, job)
        sums, keep = going.go(frames)
        keep()
        run.card = helper.card
        made += 1
        return sums
    except BaseException as e:
        said = _helper.last_words() if _helper is not None else ""
        _let_go()  # (what it was doing may never end: the next recording gets a new one)
        if isinstance(e, Stopped) or not isinstance(e, Exception):
            raise
        if isinstance(e, NotHere):
            why = str(e)
        elif isinstance(e, TimeoutError):
            why = "it did not answer"
        else:
            log.warning("The graphics card failed%s", ":\n" + said if said else "", exc_info=True)
            why = "it stopped working" if isinstance(e, ConnectionError) else f"it failed ({e or type(e).__name__})"
        refused += 1
        run.card_said = f"The graphics card was not used: {why}. The processor did the work."
        log.info(run.card_said)
        return None
    finally:
        if going is not None:
            going.close()
        _lock.release()


def _frames(run, plans: list) -> list[int]:
    """The frames that count in any of the plans."""
    used = np.zeros(run.analysis.n, bool)
    for whole, cells in plans:
        used |= whole > 0 if cells is None else cells.reshape(len(cells), -1).max(1) > 0
    return [int(i) for i in np.nonzero(used & (run.half >= 0))[0]]


def _work(run, refs: list[align.Reference], plans: list, raw: bool) -> Work:
    """What the card has to know of a stacking pass."""
    src, a = run.src, run.analysis
    if len(run.patches) < 4 or align.MATCHING != "flow" or not all(r.flow for r in refs):
        raise NotHere("too few places in the picture can be followed")
    if len(plans) > MAX_SHARES:
        raise NotHere("too many shares of the frames are tried at once")
    slim = []
    for r in refs:  # without the pictures that only the processor's way needs
        r = copy.copy(r)
        r.lum = r.bp = r.bp2 = r.tpl = None
        slim.append(r)
    sample = src.frame(0)
    gy, gx = a.local.shape[1:]
    return Work(w=run.w, h=run.h, out_w=run.out_w, out_h=run.out_h, k=run.k, field=run.field, refs=slim,
                mean_bend=run.mean_bend, reach=run.reach, n=a.n, shares=len(plans), m=len(run.patches), gx=gx, gy=gy,
                cell=a.cell, ch=src.channels,
                what="bayer" if src.bayer else ("colour" if src.colour else "mono"),
                kind={np.uint8: "u8", np.uint16: "u16"}.get(sample.dtype.type, "f32"), full=float(src.rec.full),
                bayer=src.bayer, raw=raw, shifted=bool(np.any(run.shift != 0)) and src.channels == 3,
                geometry=run.geometry is not None and src.rec.times is not None, frame_bytes=(sample.nbytes + 7) // 8 * 8)


# the helper process ---------------------------------------------------------------------------------------------------------


def _command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, HELPER]
    return [sys.executable, "-c", "from planetary_stacker.core.gpu_chip import helper; helper()"]


def installed() -> bool:
    """Whether the package is there. (Whether there is a card shows only when it is asked.)"""
    try:
        return importlib.util.find_spec("wgpu") is not None
    except (ImportError, ValueError):
        return False


class _Helper:
    """The process that works with the card. What it answers comes into `events`, and ("gone",) when it has ended."""

    def __init__(self, how: str) -> None:
        self.how, self.card, self.limits, self.events = how, "", {}, queue.Queue()
        self.words = tempfile.TemporaryFile()  # what it writes when something goes wrong
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p or os.getcwd() for p in sys.path)}
        self.process = subprocess.Popen(_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.words, env=env,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._listen, daemon=True, name="graphics card").start()
        self.send("open", how)

    def _listen(self) -> None:
        try:
            while True:
                self.events.put(pickle.load(self.process.stdout))
        except Exception:  # noqa: BLE001 (the process has ended, whatever reading then says)
            self.events.put(("gone",))

    def send(self, *what) -> None:
        try:
            pickle.dump(what, self.process.stdin, 5)
            self.process.stdin.flush()
        except (OSError, ValueError) as e:
            raise ConnectionError("the helper process has ended") from e

    def last_words(self) -> str:
        try:
            self.words.seek(0)
            return self.words.read()[-3000:].decode("utf-8", "replace").strip()
        except (OSError, ValueError):
            return ""

    def end(self) -> None:
        self.process.kill()
        self.process.wait(10)
        for f in (self.process.stdin, self.process.stdout, self.words):
            try:
                f.close()
            except OSError:  # (what was still to be written to it)
                pass


def _start(how: str) -> _Helper:
    """The helper process, a new one when there is none (or one for another way to the card)."""
    global _helper
    if not installed():
        raise NotHere("the package wgpu is not installed")
    if _helper is not None and (_helper.how != how or _helper.process.poll() is not None):
        _let_go()
    if _helper is None:
        _helper = _Helper(how)
    return _helper


def _open(how: str, job: Job) -> _Helper:
    """The helper process with the card opened."""
    helper = _start(how)
    if not helper.card:
        _, helper.card, helper.limits = _hear(helper, lambda: job.step(0.0), "card")
    return helper


def _let_go() -> None:
    """Ends the helper process, whatever it is doing."""
    global _helper
    if _helper is not None:
        helper, _helper = _helper, None
        helper.end()


atexit.register(_let_go)


def _hear(helper: _Helper, step: Callable[[], None], kind: str, meanwhile: Callable[[tuple], None] | None = None) -> tuple:
    """Waits for an answer of this kind. step: called a few times a second. meanwhile: gets the answers of other kinds."""
    heard = time.monotonic()
    while True:
        try:
            got = helper.events.get(timeout=0.2)
            heard = time.monotonic()
        except queue.Empty:
            if time.monotonic() - heard > PATIENCE:
                raise TimeoutError("the graphics card does not answer") from None
            got = ("sign",)
        step()
        if got[0] == kind:
            return got
        if got[0] == "not here":
            raise NotHere(got[1])
        if got[0] == "gone":
            raise ConnectionError("the helper process has ended")
        if got[0] == "error":
            raise RuntimeError(got[1])
        if got[0] == "reading failed":
            raise got[1]
        if meanwhile is not None:
            meanwhile(got)


# one recording --------------------------------------------------------------------------------------------------------------


class _Pass:
    """One stacking pass: reads the frames ahead into shared memory, and has the helper process add them up."""

    def __init__(self, helper: _Helper, work: Work, run, refs: list[align.Reference], plans: list, job: Job) -> None:
        self.helper, self.work, self.run, self.refs, self.plans, self.job = helper, work, run, refs, plans, job
        self.done, self.over = 0.0, False
        self.shared: list[SharedMemory] = []
        self.slots: queue.Queue = queue.Queue()  # the pieces of shared memory that are free to be filled
        self.reader: threading.Thread | None = None
        self.filled: deque = deque()

    def _step(self) -> None:
        self.job.step(self.done)

    def _hear(self, kind: str) -> tuple:
        return _hear(self.helper, self._step, kind, self._meanwhile)

    def _meanwhile(self, got: tuple) -> None:
        if got[0] == "free":
            self.slots.put(got[1])
        elif got[0] == "filled":
            self.filled.append(got)

    def _sizes(self) -> None:
        """How many frames go up at once, and how many shares' sums fit into one piece of the card's memory."""
        w = self.work
        frame, out = w.w * w.h, w.out_w * w.out_h
        largest = min(self.helper.limits.values())
        extra = 8 if w.what == "bayer" and not w.raw else 0  # bytes a pixel for the colours filled in
        one = 4 * w.layers * out
        w.group = min(w.shares, int(largest // one))
        most = min(int(largest // max(max(extra, 4) * frame, w.frame_bytes)),
                   int(np.clip(BATCH_PIXELS // max(frame, out), *BATCH_FRAMES)))
        free = free_memory()
        if free is not None:  # (at the end the sums are in the card's memory and in the program's)
            most = min(most, int((SHARED * free - (4 * w.shares + 2) * one)
                                 // ((12 + extra) * frame + (1 + 2 * RING) * w.frame_bytes)))
        if w.group < 1 or most < BATCH_FRAMES[0]:
            raise NotHere("the picture is too large for its memory")
        w.count = most

    def _prepare(self) -> None:
        self._sizes()
        w = self.work
        self.offsets, self.one = w.offsets(), 4 * w.layers * w.out_w * w.out_h
        for size in [self.offsets[-1]] * RING + [self.one]:
            self.shared.append(SharedMemory(create=True, size=size))
        for k in range(RING):
            self.slots.put(k)
        names = [m.name for m in self.shared]
        self.helper.send("work", w, names[:-1], names[-1])
        self._hear("ready")

    def _read(self, batches: list[list[int]]) -> None:
        """In a thread of its own: the next batches are read while the card works on those before."""
        try:
            with ThreadPoolExecutor(max(1, min(READERS, self.run.workers or threads()))) as pool:
                for frames in batches:
                    slot = self.slots.get()
                    if slot is None or self.over:
                        return
                    self._fill(np.frombuffer(self.shared[slot].buf, np.uint8, self.offsets[-1]), frames, pool)
                    self.helper.events.put(("filled", slot, frames))
        except BaseException as e:  # noqa: BLE001 (handed on)
            self.helper.events.put(("reading failed", e))

    def _fill(self, into: np.ndarray, frames: list[int], pool: ThreadPoolExecutor) -> None:
        """One batch: the frames, and what is known of them."""
        run, w = self.run, self.work
        head, cells = np.zeros(w.count, HEAD), np.zeros((w.count, w.gy, w.gx, 4 * w.sets), np.uint8)
        geo = np.zeros((w.count, w.field.ny, w.field.nx, 4) if w.geometry else (1, 4), np.float32)

        def one(k: int) -> None:
            i = frames[k]
            f = np.ascontiguousarray(run.src.frame(i)).reshape(-1).view(np.uint8)
            into[k * w.frame_bytes:k * w.frame_bytes + f.size] = f
            h = head[k]
            h["ox"], h["oy"], h["gain"], h["at"] = run.ox[i], run.oy[i], run.gain[i], i
            for p, (whole, some) in enumerate(self.plans):
                h["whole"][p] = whole[i] if some is None else 1.0
                cells[k, ..., p] = 255 if some is None else some[i]
            if w.geometry:
                x, y, seen = run.expected(i)
                geo[k, ..., 0], geo[k, ..., 1], geo[k, ..., 2] = x, y, seen
                seen = seen * run.in_box  # the whole-frame match sees the expected move too, on average
                total = float(seen.sum()) or 1.0
                h["gx"], h["gy"] = float((x * seen).sum()) / total, float((y * seen).sum()) / total

        list(pool.map(one, range(len(frames))))
        few = np.zeros(16, np.float32)
        few[:1].view(np.uint32)[0] = len(frames)
        few[1] = self.least
        few[4:].reshape(3, 4)[:, :2] = run.shift
        for data, at in zip((head, cells, few, geo), self.offsets[1:]):
            into[at:at + data.nbytes] = data.reshape(-1).view(np.uint8)

    def _sum(self, hf: int, plan: int) -> tuple[np.ndarray, np.ndarray]:
        """What a half has added up for one share of the frames: the light of each colour, and how much it counts."""
        w = self.work
        self.helper.send("sum", hf, plan)
        self._hear("sum")
        a = np.frombuffer(self.shared[-1].buf, np.float32, self.one // 4).reshape(w.layers, w.out_h, w.out_w).copy()
        if not np.isfinite(a.sum()):
            raise ArithmeticError("numbers that are none")
        return a[:w.ch], a[w.ch:]

    def go(self, frames: list[int]) -> tuple[list, Callable[[], None]]:
        """All frames through the card. Gives the sums as stacker._Run.stack_pass does, and what puts the rest of what was found
        into `run`."""
        from .stacker import ELSEWHERE, _Sum
        run, a, began = self.run, self.run.analysis, time.perf_counter()
        self._prepare()
        self.least = ELSEWHERE * run.found_usual if a.surface and run.found_usual else -1.0
        first = [i for i in frames if run.half[i] == run.half[frames[0]]][:CHECK_FRAMES]
        halves: list[list[int]] = [[], []]
        batches = [first]
        for i in frames:
            if i in first:
                continue
            q = halves[int(run.half[i])]
            q.append(i)
            if len(q) == self.work.count:
                batches.append(list(q))
                q.clear()
        batches += [q for q in halves if q]
        self.reader = threading.Thread(target=self._read, args=(batches,), daemon=True, name="frames for the graphics card")
        self.reader.start()
        added = 0
        for k in range(len(batches)):
            _, slot, got = self.filled.popleft() if self.filled else self._hear("filled")
            self.helper.send("add", slot, len(got), int(run.half[got[0]]))
            if k == 0:
                self._check(got)
            added += len(got)
            self.done = 0.98 * added / len(frames)
            self._step()
        self.helper.send("numbers")
        fr, times = np.array(frames, np.int64), run.src.rec.times
        info = self._hear("numbers")[1][fr].astype(np.float64)
        if not np.isfinite(info).all():
            raise ArithmeticError("numbers that are none")
        out = []
        for p in range(len(self.plans)):
            out.append([])
            for hf in range(2):
                s = _Sum(0, 0, self.work.ch, self.work.raw)
                s.num, s.den = self._sum(hf, p)
                mine = run.half[fr] == hf
                part = info[mine, 8 + p]
                s.frames = int((part > 0).sum())
                if times is not None:
                    s.time, s.time_weight = float((part * np.asarray(times)[fr[mine]]).sum()), float(part.sum())
                out[p].append(s)
            self.done = 0.98 + 0.02 * (p + 1) / len(self.plans)
        self.helper.send("end")
        self._hear("ended")

        def keep() -> None:
            run.ox[fr], run.oy[fr], run.found[fr] = info[:, 0], info[:, 1], info[:, 3]
            run.match += info[:, 4].tolist()
            run.bend += info[:, 5].tolist()
            run.elsewhere += int((info[:, 6] == 0).sum())
            run.ms["graphics card"] = (time.perf_counter() - began) * 1e3

        return out, keep

    def _check(self, frames: list[int]) -> None:
        """The first frames once more, by the processor: is it the same picture?"""
        from .stacker import _divide
        run, hf = self.run, int(self.run.half[frames[0]])
        plan = int(np.argmax([(w[frames].sum() if c is None else c[frames].mean() / 255) for w, c in self.plans]))
        mine = np.zeros(run.analysis.n, bool)
        mine[frames] = True
        whole, cells = self.plans[plan]
        twin = copy.copy(run)  # what the pass changes, it changes there
        twin.ox, twin.oy, twin.found = run.ox.copy(), run.oy.copy(), run.found.copy()
        twin.match, twin.bend, twin.far, twin.ms, twin.elsewhere = [], [], [], {}, 0
        only = np.where(mine, whole, 0).astype(whole.dtype), None if cells is None else cells * mine[:, None, None]
        want = twin.stack_pass(self.refs, [only], self.work.raw, Job())[0][hf]
        num, den = self._sum(hf, plan)
        a, b = _divide(num, den), _divide(want.num, want.den)
        most = float(want.den.max())
        if max(most, float(den.max())) <= 0:
            return  # (these frames count nowhere)
        # only where both see something: at the frame's edge the last digit decides whether a pixel counts
        ok = (want.den.min(0) > 0.05 * most) & (den.min(0) > 0.05 * most)
        level = float(np.quantile(b[ok], 0.995)) if ok.any() else 0.0
        off = np.abs(a - b)[ok] / max(level, 1e-9) if ok.any() else np.ones(1)
        apart = float(np.mean(off)), float(np.quantile(off, 0.999))
        log.debug("The graphics card against the processor: %.2e on average, %.2e at most", *apart)
        if not (apart[0] <= SAME_MEAN and apart[1] <= SAME_MOST):
            raise NotHere("its picture was not the same as the processor's")

    def close(self) -> None:
        self.over = True
        self.slots.put(None)  # the reader stops waiting
        if self.reader is not None:
            self.reader.join()  # (at most one batch is still being read)
        for m in self.shared:
            m.unlink()
            try:
                m.close()
            except BufferError:  # (an error still holds on to it: it goes when that is gone)
                pass
        self.shared.clear()

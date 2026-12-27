"""The graphics card itself. This runs in a process of its own (`helper`, started by gpu.py): when a card is lost or its driver
crashes, wgpu's library ends the whole process it is in, and Python cannot catch that.

Requests come in through the standard input and answers go out through the standard output, as pickles; frames and sums lie in
shared memory. The steps' texts are in gpu_shaders.py. The processor's way (stacker.py, align.py) is the measure of what is
right: a change there has to be made here too, or gpu.py finds another picture and no longer uses the card."""
from __future__ import annotations

import os
import pickle
import queue
import re
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from string import Template

import cv2
import numpy as np

from . import align
from . import gpu_shaders as sh
from .frames import cfa_colours

RING = 3  # pieces of memory that both the processor and the card can reach: one is filled while the card works on the others
INFO = 16  # numbers kept for each frame: x, y, match of the whole frame, patches found, match, bend, used, -, the 8 shares

HEAD = np.dtype([("ox", "f4"), ("oy", "f4"), ("gx", "f4"), ("gy", "f4"), ("gain", "f4"), ("at", "u4"), ("a", "f4"), ("b", "f4"),
                 ("whole", "f4", 8)])
PATCH = np.dtype([(k, "i4") for k in ("bx", "by", "side", "first", "points")]
                 + [(k, "f4") for k in ("x0", "y0", "wide", "hxx", "hxy", "hyy", "pad")])


class NotHere(RuntimeError):
    """The card cannot do this one. The text finishes the sentence "The graphics card was not used: ..."."""


@dataclass
class Work:
    """One stacking pass as the card needs to know it. (The names are those of stacker._Run where it has them.)"""

    w: int
    h: int
    out_w: int
    out_h: int
    k: float
    field: align.Field
    refs: list[align.Reference]
    mean_bend: list | None
    reach: int
    n: int  # frames of the recording
    shares: int  # shares of the frames that are tried
    m: int  # patches
    gx: int  # cells of the analysis across, down, and their size in px
    gy: int
    cell: int
    ch: int  # colours of the stack
    what: str  # "bayer", "colour" or "mono"
    kind: str  # "u8", "u16" or "f32"
    full: float
    bayer: str | None
    raw: bool
    shifted: bool  # red and blue lie beside green
    geometry: bool
    frame_bytes: int
    count: int = 0  # frames that go up at once
    group: int = 0  # shares whose sums lie in one piece of memory

    @property
    def layers(self) -> int:
        """Pictures that are summed up for each share: the light of each colour, and how much it counts."""
        return 6 if self.raw else self.ch + 1

    @property
    def sets(self) -> int:
        """The weights of four shares go into one number."""
        return 1 if self.shares <= 4 else 2

    @property
    def nodes(self) -> int:
        return self.field.nx * self.field.ny

    def parts(self) -> list[int]:
        """How many bytes of what goes up for one batch: frames, HEAD, cells, the numbers for all, geometry."""
        b = self.count
        return [self.frame_bytes * b, HEAD.itemsize * b, 4 * self.sets * self.gx * self.gy * b, 64,
                16 * (self.nodes * b if self.geometry else 1)]

    def offsets(self) -> list[int]:
        """Where each of them begins in a piece of shared memory, and where the last one ends."""
        return np.concatenate([[0], np.cumsum([(p + 7) // 8 * 8 for p in self.parts()])]).tolist()


def open_card(how: str) -> tuple:
    """(device, name) of the graphics card. how: "on", or which way to it: "vulkan", "d3d12", "metal"."""
    try:
        import wgpu
    except Exception as e:  # (its library does not load)
        raise NotHere("the package wgpu does not work here") from e
    found = []
    for a in wgpu.gpu.enumerate_adapters_sync():
        way, kind = str(a.info["backend_type"]).lower(), a.info["adapter_type"]
        if kind in ("DiscreteGPU", "IntegratedGPU") and way in ("vulkan", "metal", "d3d12") and how in ("on", way):
            found.append(((kind != "DiscreteGPU", way == "d3d12"), len(found), a))  # Vulkan starts more quickly than DirectX
    if not found:
        raise NotHere("no graphics card was found that can do this")
    a = min(found)[2]
    limits = {k: a.limits[k] for k in ("max-buffer-size", "max-storage-buffer-binding-size")}
    return a.request_device_sync(required_limits=limits), f"{a.info['device']} ({a.info['backend_type']})"


class Chip:
    """One stacking pass on the card: its memory, its steps, and the batches going through."""

    def __init__(self, device, work: Work, slots: list[str], result: str, say: Callable) -> None:
        import wgpu
        self.use, self.map_mode, self.stage = wgpu.BufferUsage, wgpu.MapMode, wgpu.ShaderStage
        self.d, self.work, self.count, self.say = device, work, work.count, say
        self.shared = [_attach(name) for name in (*slots, result)]
        self.offsets = work.offsets()
        self.made: list = []
        self.pipes: dict = {}
        self.v = self._numbers()
        self._memory()
        self._steps()

    def _numbers(self) -> dict:
        """The recording's numbers as the steps' texts name them."""
        work, fld, k = self.work, self.work.field, self.work.k
        gw, gh = int(round(fld.nx * fld.step * k)), int(round(fld.ny * fld.step * k))
        return dict(W=work.w, H=work.h, nx=fld.nx, ny=fld.ny, m=work.m, words=work.frame_bytes // 4, info=INFO,
                    one=_f(1.0 if work.kind == "f32" else np.float32(1.0 / work.full)), read=sh.READ[work.kind],
                    colour=sh.COLOUR,
                    cfa=", ".join(str(int(c)) for c in np.ravel(cfa_colours(work.bayer))) if work.bayer else "0, 0, 0, 0",
                    ow=work.out_w, oh=work.out_h, cx=work.gx, cy=work.gy, sets=work.sets, layers=work.layers,
                    cw=int(round(work.gx * work.cell * k)), ch=int(round(work.gy * work.cell * k)),
                    gw=f"{gw}.0", gh=f"{gh}.0", gwi=gw, ghi=gh, k=_f(k), geometry="true" if work.geometry else "false",
                    least=_f(align.MIN_MATCH), reach=work.reach)

    def _buffer(self, size: int = 0, data: np.ndarray | None = None, use: int | None = None):
        u = self.use
        use = u.STORAGE | u.COPY_DST | u.COPY_SRC if use is None else use
        b = self.d.create_buffer(size=(int(size) + 3) // 4 * 4, usage=use) if data is None else \
            self.d.create_buffer_with_data(data=np.ascontiguousarray(data), usage=use)
        self.made.append(b)
        return b

    def _memory(self) -> None:
        work, u = self.work, self.use
        src, fin, cells, few, geo = work.parts()
        self.src, self.fin, self.cells, self.geo = (self._buffer(size) for size in (src, fin, cells, geo))
        self.batch = self._buffer(few, use=u.UNIFORM | u.COPY_DST)
        self.parts = [self.src, self.fin, self.cells, self.batch, self.geo]
        self.info = self._buffer(4 * INFO * work.n)
        self.groups = [list(range(p, min(p + work.group, work.shares))) for p in range(0, work.shares, work.group)]
        self.one = 4 * work.layers * work.out_w * work.out_h
        self.sums = [[self._buffer(self.one * len(g)) for g in self.groups] for _ in range(2)]
        self.down = self._buffer(max(self.one, self.info.size), use=u.MAP_READ | u.COPY_DST)
        self.ring: queue.Queue = queue.Queue()
        for _ in range(RING):
            b = self.d.create_buffer(size=self.offsets[-1], usage=u.MAP_WRITE | u.COPY_SRC, mapped_at_creation=True)
            self.made.append(b)
            self.ring.put((b, None))

    # the steps ---------------------------------------------------------------------------------------------------------------

    def _pipe(self, text: str, **more) -> tuple:
        """A step made ready: its text with the numbers put in, compiled (once for each text)."""
        v = {**self.v, **more}
        code = sh.COMMON + sh.FRAME + text
        for _ in range(3):  # what is put in may itself name numbers
            code = Template(code).safe_substitute(v)
        if code not in self.pipes:
            # the bindings as the text declares them (an automatic layout leaves out those that a variant does not use)
            kinds = {"storage, read": "read-only-storage", "storage, read_write": "storage", "uniform": "uniform"}
            layout = self.d.create_bind_group_layout(entries=[
                {"binding": int(i), "visibility": self.stage.COMPUTE, "buffer": {"type": kinds[k]}}
                for i, k in re.findall(r"@binding\((\d+)\) var<([^>]*)>", code)])
            pipe = self.d.create_compute_pipeline(
                layout=self.d.create_pipeline_layout(bind_group_layouts=[layout]),
                compute={"module": self.d.create_shader_module(code=code), "entry_point": "main"})
            self.pipes[code] = pipe, layout
            self.say("sign")
        return self.pipes[code]

    def _step(self, pipe: tuple, groups: Callable[[int], tuple], *buffers) -> None:
        """One more step for every batch. groups: how many workgroups (across, down, deep) a number of frames needs."""
        entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(buffers)]
        self.steps.append((pipe[0], self.d.create_bind_group(layout=pipe[1], entries=entries), groups))

    def _clear(self, b) -> None:
        self.steps.append((None, b, None))

    def _smooth(self, a, b, size: tuple, out: tuple, taps: np.ndarray, down: bool, stride: int = 1, less=None) -> None:
        """A filter along the rows or down the columns. less: what the result is taken from (the picture before)."""
        more = "@group(0) @binding(3) var<storage, read> keep: array<f32>;" if less is not None else ""
        pipe = self._pipe(sh.FILTER, lines=filter_lines(taps, down, stride), iw=size[0], ih=size[1], ow=out[0], oh=out[1],
                          more=more, out="keep[(f * OH + y) * OW + x] - v" if less is not None else "v")
        self._step(pipe, _tiles(*out, 16), a, b, self.batch, *([] if less is None else [less]))

    def _steps(self) -> None:
        """All the steps, once for each half (each has its own reference)."""
        B, work, r = self.count, self.work, self.work.refs[0]
        W, H, fld = work.w, work.h, work.field
        room = lambda n: self._buffer(4 * B * n)  # noqa: E731
        self.shapes = [(W >> (k + 1), H >> (k + 1)) for k in range(len(r.flow))]
        s = r.sw * r.sh
        self.lum, self.small = room(W * H), [room(s) for _ in range(3)]
        self.pics, self.smooth = [room(a * b) for a, b in self.shapes], [room(a * b) for a, b in self.shapes]
        self.between = [room(self.shapes[0][0] * H)] + [room(a * b) for a, b in self.shapes[1:]]
        self.rgb = room(2 * W * H) if work.what == "bayer" and not work.raw else None
        owner = np.full((fld.ny, fld.nx), -1, np.int32)
        owner[fld.j, fld.i] = fld.k
        self.first = np.concatenate([[0], np.cumsum(np.bincount(fld.k, minlength=work.m))]).astype(np.int32)
        self.owner = self._buffer(data=owner)
        self.points = self._buffer(data=(fld.j * fld.nx + fld.i)[np.argsort(fld.k, kind="stable")].astype(np.int32))
        self.moves, self.score = room(2 * work.nodes), room((2 * align.GLOBAL_REACH + 1) ** 2)
        self.blocks, self.off, self.middle = room(5 * max(q.nbx * q.nby for q in work.refs)), room(8 * work.m), room(2)
        self.placed, self.held = room(4 * work.m), [room(work.nodes) for _ in range(2)]
        self.known, self.filled, self.field = (room(4 * work.nodes) for _ in range(3))
        self.thin = room(1)
        self.lists = []
        for hf, ref in enumerate(work.refs):
            self.steps: list = []
            self._whole_frame(ref)
            self._pyramid(ref)
            self._patches(ref)
            self._bending(hf)
            self._add(hf)
            self.lists.append(self.steps)

    def _whole_frame(self, ref: align.Reference) -> None:
        """The brightness, and the move of the whole frame found on a small picture (Reference.whole)."""
        W, H, g, size = self.work.w, self.work.h, ref.gf, (ref.sw, ref.sh)
        self._step(self._pipe(sh.LUMA, body=sh.LUMA_BODY[self.work.what]), _tiles(W, H, 16), self.src, self.lum, self.batch,
                   self.fin)
        a, b, c = self.small
        row = " ".join(f"v += src[at + {i}];" for i in range(g))
        self._step(self._pipe(sh.SMALL, g=g, row=row, iw=W, ih=H, ow=ref.sw, oh=ref.sh), _tiles(*size, 8), self.lum, a,
                   self.batch)
        for taps, last in ((_gauss(1.0), a), (_flat(ref.swide), c)):
            self._smooth(a, b, size, size, taps, False)
            self._smooth(b, last, size, size, taps, True, less=a if last is c else None)
        more = dict(g=g, r=align.GLOBAL_REACH, sw=ref.sw, sh=ref.sh, **{f"b{i}": int(q) for i, q in enumerate(ref.sbox)})
        tries = (2 * align.GLOBAL_REACH + 1) ** 2
        self._step(self._pipe(sh.WHOLE, **more), lambda n: (tries, n, 1), c, self._buffer(data=np.float32(ref.small)), self.fin,
                   self.score, self.batch)
        self._step(self._pipe(sh.PEAK, **more), lambda n: (n, 1, 1), self.fin, self.score, self.info, self.batch)

    def _pyramid(self, ref: align.Reference) -> None:
        """The pictures of half, a quarter ... of the size that the patches are matched on (align.pyramid)."""
        W, H = self.work.w, self.work.h
        g = _gauss(align.SIGMA)
        half = 0.5 * (np.append(g, 0) + np.append(0, g))  # smoothed and every two pixels averaged, in one step
        for lv, size in enumerate(self.shapes):
            here, tmp = self.smooth[lv], self.between[lv]
            if lv == 0:
                self._smooth(self.lum, tmp, (W, H), (size[0], H), half, False, 2)
                self._smooth(tmp, here, (size[0], H), size, half, True, 2)
            else:
                (pw, ph), before = self.shapes[lv - 1], self.smooth[lv - 1]
                self._step(self._pipe(sh.SMALL, g=2, row="v += src[at] + src[at + 1];", iw=pw, ih=ph, ow=size[0], oh=size[1]),
                           _tiles(*size, 8), before, here, self.batch)
            taps = _flat(max(3, ref.wide >> (lv + 1)))
            self._smooth(here, tmp, size, size, taps, False)
            self._smooth(tmp, self.pics[lv], size, size, taps, True, less=here)

    def _patches(self, ref: align.Reference) -> None:
        """All patches placed at once, on the small picture first (Reference.local_flow)."""
        work, fld, batch = self.work, self.work.field, self.batch
        t = np.zeros(work.m, PATCH)
        t["bx"], t["by"] = np.round((ref.px0 - ref.region[0]) / ref.block), np.round((ref.py0 - ref.region[1]) / ref.block)
        t["side"], t["first"], t["points"] = np.round(ref.pside / ref.block), self.first[:-1], np.diff(self.first)
        t["x0"], t["y0"], t["wide"] = ref.px0, ref.py0, ref.pside
        t["hxx"], t["hxy"], t["hyy"] = ref.hold.T
        self.table = self._buffer(data=t.view(np.uint8))
        each, on_grid = self._each_patch, _tiles(fld.nx, fld.ny, 8)
        if work.geometry:
            self._step(self._pipe(sh.START), on_grid, self.geo, self.table, self.points, self.owner, self.moves, batch)
        else:
            self._clear(self.moves)
        names = ("mt", "mgx", "mgy", "axx", "axy", "ayy", "bx", "by", "tt", "n")
        for lv in range(len(ref.flow) - 1, -1, -1):
            q = ref.flow[lv]
            f, s, side = q["f"], fld.step / q["f"], ref.block / q["f"]
            level = self._buffer(data=np.stack([q[k] for k in names] + [np.zeros(work.m)] * 2, 1).astype(np.float32))
            want = self._buffer(data=np.float32(q["with"]))
            k = max(1, int(8 // side))  # blocks along a group
            if side == int(side) and side <= 8:
                n = int(side) * k
                more = dict(main=sh.BLOCKS_WHOLE, s=int(side), k=k, wide=n, all=n * n)
                groups = _tiles(ref.nbx, ref.nby, k)
            else:
                more, groups = dict(main=sh.BLOCKS_PART, k=k), _tiles(ref.nbx, ref.nby, 8)
            blocks = self._pipe(sh.BLOCKS, f=f, pw=self.shapes[lv][0], ph=self.shapes[lv][1], rx=q["x0"], ry=q["y0"],
                                rw=q["t"].shape[1], nbx=ref.nbx, nby=ref.nby, side=_f(side), dw=int(round(fld.nx * s)),
                                dh=int(round(fld.ny * s)), **more)
            for turn in range(align.FLOW_ROUNDS[lv]):
                self._step(blocks, groups, self.pics[lv], want, self.moves, self.fin, self.info, self.blocks, batch)
                self._step(self._pipe(sh.SUMUP, nbx=ref.nbx, nby=ref.nby), each, self.blocks, self.table, level, self.off,
                           batch)
                self._step(self._pipe(sh.MEDIAN), each, self.off, self.middle, batch)
                self._step(self._pipe(sh.SOLVE, f=f, soft=_f(align.FLOW_SOFT), step=_f(align.FLOW_STEP)), each, self.off,
                           self.middle, level, self.table, self.points, self.moves, batch)
                if lv > 0 or turn < align.FLOW_ROUNDS[0] - 1:
                    self._step(self._pipe(sh.SPREAD, follow=_f(align.FLOW_FOLLOW[lv])), on_grid, self.off, self.owner,
                               self.moves, batch)
        self._step(self._pipe(sh.JUDGE), each, self.off, self.table, self.points, self.geo, self.fin, self.info, self.placed,
                   batch)
        self._step(self._pipe(sh.COUNT), lambda n: (n, 1, 1), self.placed, self.fin, self.info, batch)

    def _each_patch(self, n: int) -> tuple:
        return -(-self.work.m // 32), n, 1

    def _bending(self, hf: int) -> None:
        """The patches' moves put on the grid (Field.nodes), the references' own bending taken out, the expected move added."""
        fld, batch, (one, two) = self.work.field, self.batch, self.held
        on_grid, fixed = _tiles(fld.nx, fld.ny, 8), (self.placed, self.table, self.owner)
        drop = dict(flag="", kind="f32", end=sh.NODES_DROP)
        again = "was[(f * NY + j + y) * NX + i + x]"
        self._step(self._pipe(sh.NODES, conf="v.z", **drop), on_grid, *fixed, two, one, batch)
        self._step(self._pipe(sh.NODES, conf=again, **drop), on_grid, *fixed, one, two, batch)
        flag = "@group(0) @binding(6) var<storage, read_write> thin: array<atomic<u32>>;"
        self._step(self._pipe(sh.NODES, conf=again, flag=flag, kind="vec4f", end=sh.NODES_LAST, lam=_f(align.FOLLOW)), on_grid,
                   *fixed, two, self.known, batch, self.thin)
        taps = ", ".join(_f(v) for v in _gauss(1.5))
        self._step(self._pipe(sh.FILL, more="", taps=taps, along="i", n="NX", at="(f * NY + j) * NX + p",
                              value="vec3f(s.z * s.x, s.z * s.y, s.z)", end="dst[(f * NY + j) * NX + i] = vec4f(v, 0.0);"),
                   on_grid, self.known, self.filled, batch)
        mean = np.zeros((fld.ny, fld.nx, 2), np.float32)
        if self.work.mean_bend is not None:
            mean[..., 0], mean[..., 1] = self.work.mean_bend[hf]
        expected = dict(plus=" + geo[here].xy", weight="geo[here].z") if self.work.geometry else dict(plus="", weight="1.0")
        more = sh.FILL_MORE + ("@group(0) @binding(6) var<storage, read> geo: array<vec4f>;" if self.work.geometry else "")
        self._step(self._pipe(sh.FILL, more=more, taps=taps, along="j", n="NY", at="(f * NY + p) * NX + i", value="s.xyz",
                              end=sh.FILL_END, **expected),
                   on_grid, self.filled, self.field, batch, self.known, self.thin, self._buffer(data=mean),
                   *([self.geo] if self.work.geometry else []))
        self._clear(self.thin)

    def _add(self, hf: int) -> None:
        """Every pixel of the stack fetched from every frame of the batch, and added to this half's sums."""
        work, batch = self.work, self.batch
        source, stype, read = self.src, "u32", sh.READ[work.kind]
        self._step(self._pipe(sh.SHARE), lambda n: (n, 1, 1), self.field, self.cells, self.fin, self.info, batch)
        if work.raw:
            fetch = sh.fetch_raw(work.shifted)
        elif work.ch == 1:
            fetch = sh.fetch_cubic(1, "fn px(f: i32, k: i32) -> f32 { return raw(f, k); }", False)
        elif self.rgb is not None:
            whole = {} if work.kind != "f32" else dict(read=sh.READ_WHOLE)
            self._step(self._pipe(sh.DEBAYER, **whole), _tiles(work.w, work.h, 16), self.src, self.rgb, batch)
            source, stype, read = self.rgb, "vec2u", ""
            fetch = sh.fetch_cubic(3, "fn px(f: i32, k: i32) -> vec3f { let q = src[f * W * H + k];\n"
                                      "  return vec3f(unpack2x16unorm(q.x), unpack2x16unorm(q.y).x); }", work.shifted)
        else:
            fetch = sh.fetch_cubic(3, "fn px(f: i32, k: i32) -> vec3f {\n"
                                      "  return vec3f(raw(f, 3 * k), raw(f, 3 * k + 1), raw(f, 3 * k + 2)); }", work.shifted)
        for group, sums in zip(self.groups, self.sums[hf]):
            pipe = self._pipe(sh.ADD, fetch=fetch, read=read, srctype=stype, **sh.add_parts(group, work.ch, work.raw))
            tiles = _tiles(work.out_w, work.out_h, 8)
            self._step(pipe, lambda n, t=tiles: (*t(n)[:2], 1), self.field, self.cells, self.fin, self.info, source, sums,
                       batch)

    # the batches -------------------------------------------------------------------------------------------------------------

    def add(self, slot: int, n: int, hf: int) -> None:
        """One batch of n frames of half hf, from a piece of shared memory through all steps."""
        up, ready = self.ring.get()
        if ready is not None:
            ready.sync_wait()  # until the card has read what was in it
        shared = self.shared[slot].buf
        up.write_mapped(shared[:self.work.frame_bytes * n], 0)
        up.write_mapped(shared[self.offsets[1]:self.offsets[-1]], self.offsets[1])
        up.unmap()
        self.say("free", slot)
        encoder, now = self.d.create_command_encoder(), None
        for b, at in zip(self.parts, self.offsets):
            encoder.copy_buffer_to_buffer(up, at, b, 0, self.work.frame_bytes * n if b is self.src else b.size)
        for pipe, group, groups in self.lists[hf]:
            if pipe is None:
                if now is not None:
                    now.end()
                    now = None
                encoder.clear_buffer(group)
                continue
            if now is None:
                now = encoder.begin_compute_pass()
            now.set_pipeline(pipe)
            now.set_bind_group(0, group)
            now.dispatch_workgroups(*groups(n))
        now.end()
        self.d.queue.submit([encoder.finish()])
        self.ring.put((up, up.map_async(self.map_mode.WRITE)))

    def _fetch(self, b, at: int, into: np.ndarray) -> None:
        """A piece of the card's memory, copied into an array of bytes."""
        encoder = self.d.create_command_encoder()
        encoder.copy_buffer_to_buffer(b, at, self.down, 0, into.nbytes)
        self.d.queue.submit([encoder.finish()])
        self.down.map_sync(self.map_mode.READ, 0, into.nbytes)
        into[:] = np.frombuffer(self.down.read_mapped(0, into.nbytes, copy=False), np.uint8)
        self.down.unmap()

    def sum(self, hf: int, share: int) -> None:
        """What a half has added up for one share of the frames, put into the shared memory for results."""
        into = np.frombuffer(self.shared[-1].buf, np.uint8, self.one)
        self._fetch(self.sums[hf][share // self.work.group], (share % self.work.group) * self.one, into)

    def numbers(self) -> np.ndarray:
        """INFO numbers for each frame of the recording."""
        out = np.empty((self.work.n, INFO), np.float32)
        self._fetch(self.info, 0, out.reshape(-1).view(np.uint8))
        return out

    def close(self) -> None:
        """Gives the memory back."""
        for b in self.made:
            b.destroy()
        for s in self.shared:
            s.close()


def _attach(name: str) -> SharedMemory:
    """Shared memory that belongs to the program: it is not taken away when this process ends."""
    return SharedMemory(name=name, **({"track": False} if sys.version_info >= (3, 13) else {}))


def _tiles(w: int, h: int, side: int) -> Callable[[int], tuple]:
    """Groups of side x side that cover a picture, for a number of frames."""
    return lambda n: (-(-w // side), -(-h // side), n)


def _gauss(sigma: float) -> np.ndarray:
    """The weights cv2.GaussianBlur uses for float pictures."""
    return cv2.getGaussianKernel(int(round(sigma * 8 + 1)) | 1, sigma, cv2.CV_32F).ravel()


def _flat(wide: int) -> np.ndarray:
    n = int(wide) | 1
    return np.full(n, 1.0 / n)


def _f(v: float) -> str:
    """A number as WGSL takes it for a float."""
    s = f"{float(v):.9g}"
    return s if any(c in s for c in ".en") else s + ".0"


def filter_lines(taps: np.ndarray, down: bool, stride: int = 1) -> str:
    """The sum of the step FILTER written out. The weights with an even count lie half a pixel to the right."""
    n = len(taps)
    first = -(n // 2) if n % 2 else 1 - n // 2
    even = len({float(t) for t in taps}) == 1
    out = []
    for k, t in enumerate(taps):
        pos = f"mirror({stride} * {'y' if down else 'x'} + ({first + k}), {'IH' if down else 'IW'})"
        at = f"(row + {pos}) * IW + x" if down else f"(row + y) * IW + {pos}"
        out.append(f"v += src[{at}];" if even else f"v += {_f(t)} * src[{at}];")
    return "\n  ".join(out) + (f"\n  v *= {_f(taps[0])};" if even else "")


def helper() -> None:
    """The helper process: does what gpu.py asks for until the program has gone."""
    out, source = os.fdopen(os.dup(1), "wb"), os.fdopen(os.dup(0), "rb")
    os.dup2(2, 1)  # what a library prints must not get between the answers
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8007)  # no window of Windows' own when it crashes
    inbox: queue.Queue = queue.Queue()

    def read() -> None:
        try:
            while True:
                inbox.put(pickle.load(source))
        except Exception:  # the program has gone, or has let go of this process, which may be waiting for the card for ever
            os._exit(0)

    def say(*what) -> None:
        pickle.dump(what, out, 5)
        out.flush()

    threading.Thread(target=read, daemon=True).start()
    device = chip = None
    while True:
        what, *more = inbox.get()
        try:
            if what == "open":
                device, name = open_card(*more)
                say("card", name, {k: device.limits[k] for k in ("max-buffer-size", "max-storage-buffer-binding-size")})
            elif what == "work":
                chip = Chip(device, *more, say)
                say("ready")
            elif what == "add":
                chip.add(*more)
            elif what == "sum":
                chip.sum(*more)
                say("sum")
            elif what == "numbers":
                say("numbers", chip.numbers())
            elif what == "end":
                chip.close()
                chip = None
                say("ended")
        except NotHere as e:
            say("not here", str(e))
        except Exception as e:  # whatever it is: the next one starts afresh
            traceback.print_exc()
            sys.stderr.flush()
            say("error", type(e).__name__)
            os._exit(1)

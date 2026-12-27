"""The steps of a stacking pass as the graphics card does them, in WGSL (the shading language of WebGPU). gpu.py puts the
recording's numbers in for ${...}. The same reckoning as in align.py and stacker.py.

Every step works on a whole batch of frames. Pictures lie in memory frame after frame, row after row, as float32. Tables that
are looked up in loops, and arrays inside a step, are avoided: they are slow, and DirectX's compiler does not take them."""
from __future__ import annotations

COMMON = """
const W = ${W}i; const H = ${H}i; const NX = ${nx}i; const NY = ${ny}i; const M = ${m}i;
struct Batch { count: u32, least: f32, a: f32, b: f32, shift: array<vec4f, 3> }
fn mirror(i: i32, n: i32) -> i32 { var k = abs(i); if (k >= n) { k = 2 * (n - 1) - k; } return clamp(k, 0, n - 1); }
"""

READ = {
    "u8": "fn raw(f: i32, i: i32) -> f32 { let k = f * FRAME * 4 + i; "
          "return f32((src[k >> 2u] >> (8u * u32(k & 3))) & 255u) * ONE; }",
    "u16": "fn raw(f: i32, i: i32) -> f32 { let k = f * FRAME * 2 + i; "
           "return f32((src[k >> 1u] >> (16u * u32(k & 1))) & 65535u) * ONE; }",
    "f32": "fn raw(f: i32, i: i32) -> f32 { return bitcast<f32>(src[f * FRAME + i]); }",
}
# the colours are filled in on whole numbers of 16 bits (Source.planes)
READ_WHOLE = "fn raw(f: i32, i: i32) -> f32 { " \
             "return round(clamp(bitcast<f32>(src[f * FRAME + i]), 0.0, 1.0) * 65535.0) / 65535.0; }"

LUMA = """
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> lum: array<f32>;
@group(0) @binding(2) var<uniform> batch: Batch;
@group(0) @binding(3) var<storage, read> fin: array<FrameIn>;
const FRAME = ${words}i; const ONE = ${one};
${read}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = i32(g.x); let y = i32(g.y); let f = i32(g.z);
  if (x >= W || y >= H) { return; }
  ${body}
  lum[(f * H + y) * W + x] = v;
}"""
LUMA_BODY = {
    "bayer": """let xa = mirror(x - 1, W); let xb = mirror(x + 1, W); let a = mirror(y - 1, H) * W; let b = y * W;
  let c = mirror(y + 1, H) * W;
  let v = 0.0625 * (raw(f, a + xa) + raw(f, a + xb) + raw(f, c + xa) + raw(f, c + xb)) 
        + 0.125 * (raw(f, a + x) + raw(f, c + x) + raw(f, b + xa) + raw(f, b + xb)) + 0.25 * raw(f, b + x);""",
    "mono": "let v = raw(f, y * W + x) * fin[f].gain;",
    "colour": "let k = 3 * (y * W + x); let v = (raw(f, k) + raw(f, k + 1) + raw(f, k + 2)) / 3.0;",
}

# which of red, green, blue (0, 1, 2) a pixel of the sensor is
COLOUR = "fn colour(x: i32, y: i32) -> i32 { var c = array<i32, 4>(${cfa}); return c[(y & 1) * 2 + (x & 1)]; }"

DEBAYER = """
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> rgb: array<vec2u>;
@group(0) @binding(2) var<uniform> batch: Batch;
const FRAME = ${words}i; const ONE = ${one};
${read}
${colour}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let f = i32(g.z);
  if (i32(g.x) >= W || i32(g.y) >= H) { return; }
  let x = clamp(i32(g.x), 1, W - 2); let y = clamp(i32(g.y), 1, H - 2);
  let i = y * W + x;
  let me = raw(f, i);
  let across = 0.5 * (raw(f, i - 1) + raw(f, i + 1)); let down = 0.5 * (raw(f, i - W) + raw(f, i + W));
  let slanted = 0.25 * (raw(f, i - W - 1) + raw(f, i - W + 1) + raw(f, i + W - 1) + raw(f, i + W + 1));
  let c = colour(x, y); let red_beside = colour(x + 1, y) == 0;
  var v = vec3f(select(down, across, red_beside), me, select(across, down, red_beside));
  if (c == 0) { v = vec3f(me, 0.5 * (across + down), slanted); }
  if (c == 2) { v = vec3f(slanted, 0.5 * (across + down), me); }
  rgb[(f * H + i32(g.y)) * W + i32(g.x)] = vec2u(pack2x16unorm(v.xy), pack2x16unorm(vec2f(v.z, 0.0)));
}"""

# a row or column filter: out[y][x] = sum of taps[k] * in[y][stride * x + first + k]
FILTER = """
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> batch: Batch;
${more}
const IW = ${iw}; const IH = ${ih}; const OW = ${ow}; const OH = ${oh};
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = i32(g.x); let y = i32(g.y); let f = i32(g.z);
  if (x >= OW || y >= OH) { return; }
  var v = 0.0;
  let row = f * IH;
  ${lines}
  dst[(f * OH + y) * OW + x] = ${out};
}"""

SMALL = """
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> batch: Batch;
const G = ${g};
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = i32(g.x); let y = i32(g.y); let f = i32(g.z);
  if (x >= ${ow} || y >= ${oh}) { return; }
  var v = 0.0;
  for (var j = 0; j < G; j++) { let at = (f * ${ih} + y * G + j) * ${iw} + x * G; ${row} }
  dst[(f * ${oh} + y) * ${ow} + x] = v / f32(G * G);
}"""

FRAME = """
struct FrameIn { ox: f32, oy: f32, gx: f32, gy: f32, gain: f32, at: u32, x: f32, y: f32, whole: array<vec4f, 2> }
"""

WHOLE = """
@group(0) @binding(0) var<storage, read> pic: array<f32>;
@group(0) @binding(1) var<storage, read> tpl: array<f32>;
@group(0) @binding(2) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(3) var<storage, read_write> score: array<f32>;
@group(0) @binding(4) var<uniform> batch: Batch;
const G = ${g}.0; const R = ${r}; const S = 2 * R + 1; const SW = ${sw}; const SH = ${sh};
var<workgroup> part: array<vec4f, 256>; var<workgroup> more: array<f32, 256>;
@compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u,
      @builtin(local_invocation_index) li: u32) {
  let f = i32(w.y); let s = i32(w.x);
  let fr = fin[f];
  let nx = i32(round((fr.ox + fr.gx) / G)); let ny = i32(round((fr.oy + fr.gy) / G));
  let x0 = max(${b0}, R - nx); let y0 = max(${b1}, R - ny); let x1 = min(${b2}, SW - R - nx); let y1 = min(${b3}, SH - R - ny);
  let dx = nx + s % S - R; let dy = ny + s / S - R;
  var a = vec4f(0.0); var m = 0.0;
  let small = x1 - x0 < 12 || y1 - y0 < 12;
  if (!small) {
    for (var y = y0 + i32(l.y); y < y1; y += 16) { for (var x = x0 + i32(l.x); x < x1; x += 16) {
      let t = tpl[y * SW + x]; let v = pic[(f * SH + y + dy) * SW + x + dx];
      a += vec4f(t, v, t * t, v * v); m += t * v;
    } }
  }
  part[li] = a; more[li] = m;
  workgroupBarrier();
  if (li != 0u) { return; }
  for (var k = 1; k < 256; k++) { a += part[k]; m += more[k]; }
  let n = f32(max((x1 - x0) * (y1 - y0), 1));
  let up = m - a.x * a.y / n; let down = (a.z - a.x * a.x / n) * (a.w - a.y * a.y / n);
  score[f * S * S + s] = select(up / sqrt(max(down, 1e-30)), -2.0, small);
}"""

PEAK = """
@group(0) @binding(0) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(1) var<storage, read> score: array<f32>;
@group(0) @binding(2) var<storage, read_write> info: array<f32>;
@group(0) @binding(3) var<uniform> batch: Batch;
const G = ${g}.0; const R = ${r}; const S = 2 * R + 1;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) {
  let f = i32(g.x); let fr = fin[f]; let at = i32(fr.at) * ${info};
  var ox = fr.ox + fr.gx; var oy = fr.oy + fr.gy;
  let nx = round(ox / G); let ny = round(oy / G);
  var top = 0; var c = score[f * S * S];
  for (var k = 1; k < S * S; k++) { let v = score[f * S * S + k]; if (v > c) { c = v; top = k; } }
  let px = top % S; let py = top / S;
  var found = 0.0;
  if (px >= 1 && py >= 1 && px <= S - 2 && py <= S - 2 && c >= ${least}) {
    let q = f * S * S + py * S + px;
    var a = array<f32, 9>(score[q - S - 1], score[q - S], score[q - S + 1], score[q - 1], score[q], score[q + 1],
                          score[q + S - 1], score[q + S], score[q + S + 1]);
    let left = a[0] + a[3] + a[6]; let mid = a[1] + a[4] + a[7]; let right = a[2] + a[5] + a[8];
    let up = a[0] + a[1] + a[2]; let row = a[3] + a[4] + a[5]; let low = a[6] + a[7] + a[8];
    let b = (right - left) / 6.0; let cc = (low - up) / 6.0; let d = (left + right - 2.0 * mid) / 6.0;
    let ff = (up + low - 2.0 * row) / 6.0;
    let e = (a[0] + a[8] - a[2] - a[6]) / 4.0;
    let det = 4.0 * d * ff - e * e;
    var dx = 0.0; var dy = 0.0; var ok = false;
    if (d < 0.0 && ff < 0.0 && det > 1e-12) {
      dx = (-2.0 * ff * b + e * cc) / det; dy = (-2.0 * d * cc + e * b) / det;
      ok = abs(dx) <= 1.0 && abs(dy) <= 1.0;
    }
    if (!ok) {
      dx = clamp(0.5 * (a[3] - a[5]) / min(a[3] - 2.0 * a[4] + a[5], -1e-9), -0.5, 0.5);
      dy = clamp(0.5 * (a[1] - a[7]) / min(a[1] - 2.0 * a[4] + a[7], -1e-9), -0.5, 0.5);
    }
    ox = (nx + f32(px - R) + dx) * G; oy = (ny + f32(py - R) + dy) * G; found = c;
  }
  info[at] = ox - fr.gx; info[at + 1] = oy - fr.gy; info[at + 2] = found; info[at + 6] = 1.0;
}"""

GRID = """
fn axis(p: i32, n: i32, size: i32) -> vec2f { // where pixel p of a picture of `size` lies among n grid points, drawn straight
  let v = (f32(min(p, size - 1)) + 0.5) * (f32(n) / f32(size)) - 0.5;
  return vec2f(clamp(floor(v), 0.0, f32(n - 1)), select(v - floor(v), 0.0, v < 0.0 || v >= f32(n - 1)));
}
"""

BLOCKS = GRID + """
@group(0) @binding(0) var<storage, read> pic: array<f32>;
@group(0) @binding(1) var<storage, read> want: array<vec4f>;
@group(0) @binding(2) var<storage, read> shifted: array<vec2f>;
@group(0) @binding(3) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(4) var<storage, read> info: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<array<f32, 5>>;
@group(0) @binding(6) var<uniform> batch: Batch;
const F = ${f}.0; const PW = ${pw}; const PH = ${ph}; const RX = ${rx}; const RY = ${ry}; const RW = ${rw};
const NBX = ${nbx}; const NBY = ${nby}; const SIDE = ${side}; const DW = ${dw}; const DH = ${dh};
fn at(f: i32, x: i32, y: i32) -> f32 {
  if (x < 0 || y < 0 || x >= PW || y >= PH) { return 0.0; }
  return pic[(f * PH + y) * PW + x];
}
${main}"""
# a pixel of the frame, bent by what is known so far, and the reference's slopes there
BENT_PIXEL = """
fn bent(f: i32, x: i32, y: i32, o: vec2f) -> f32 {
  let grid = f * NX * NY;
  let gy = axis(y + RY, NY, DH); let r0 = grid + i32(gy.x) * NX; let r1 = grid + min(i32(gy.x) + 1, NY - 1) * NX;
  let gx = axis(x + RX, NX, DW); let c0 = i32(gx.x); let c1 = min(c0 + 1, NX - 1);
  let u = mix(mix(shifted[r0 + c0], shifted[r0 + c1], gx.y), mix(shifted[r1 + c0], shifted[r1 + c1], gx.y), gy.y) / F;
  let p = vec2f(f32(x + RX), f32(y + RY)) + u + o;
  let q = floor(p); let t = p - q; let xi = i32(q.x); let yi = i32(q.y);
  return mix(mix(at(f, xi, yi), at(f, xi + 1, yi), t.x), mix(at(f, xi, yi + 1), at(f, xi + 1, yi + 1), t.x), t.y);
}
"""
# blocks of whole pixels: one invocation for each pixel, so that neighbours read the same memory
BLOCKS_WHOLE = BENT_PIXEL + """
const S = ${s}; const K = ${k}; // pixels along a block, blocks along a workgroup
var<workgroup> four: array<vec4f, ${all}>; var<workgroup> fifth: array<f32, ${all}>;
@compute @workgroup_size(${wide}, ${wide}) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(workgroup_id) w: vec3u,
      @builtin(local_invocation_index) li: u32) {
  let f = i32(g.z); let i = i32(fin[f].at) * ${info};
  let x = i32(g.x); let y = i32(g.y);
  var v = 0.0; var t = vec4f(0.0);
  if (x < NBX * S && y < NBY * S) { v = bent(f, x, y, vec2f(info[i], info[i + 1]) / F); t = want[y * RW + x]; }
  four[li] = v * vec4f(t.xyz, 1.0); fifth[li] = v * v;
  workgroupBarrier();
  let n = i32(li);
  if (n >= K * K) { return; }
  let bx = i32(w.x) * K + n % K; let by = i32(w.y) * K + n / K;
  if (bx >= NBX || by >= NBY) { return; }
  var sum = vec4f(0.0); var ww = 0.0;
  for (var b = 0; b < S; b++) {
    let r = ((n / K) * S + b) * K * S + (n % K) * S;
    for (var a = 0; a < S; a++) { sum += four[r + a]; ww += fifth[r + a]; }
  }
  let k = 1.0 / f32(S * S);
  dst[(f * NBY + by) * NBX + bx] = array<f32, 5>(sum.x * k, sum.y * k, sum.z * k, sum.w * k, ww * k);
}"""
BLOCKS_PART = BENT_PIXEL + """
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let bx = i32(g.x); let by = i32(g.y); let f = i32(g.z);
  if (bx >= NBX || by >= NBY) { return; }
  let i = i32(fin[f].at) * ${info}; let o = vec2f(info[i], info[i + 1]) / F;
  let fx = f32(bx) * SIDE; let fy = f32(by) * SIDE; let ex = fx + SIDE; let ey = fy + SIDE;
  var sum = vec4f(0.0); var ww = 0.0;
  for (var y = i32(floor(fy)); f32(y) < ey - 1e-3; y++) {
    let hy = min(ey, f32(y + 1)) - max(fy, f32(y));
    for (var x = i32(floor(fx)); f32(x) < ex - 1e-3; x++) {
      let part = hy * (min(ex, f32(x + 1)) - max(fx, f32(x)));
      let v = bent(f, x, y, o); let t = want[y * RW + x];
      sum += part * v * vec4f(t.xyz, 1.0); ww += part * v * v;
    }
  }
  let k = 1.0 / (SIDE * SIDE);
  dst[(f * NBY + by) * NBX + bx] = array<f32, 5>(sum.x * k, sum.y * k, sum.z * k, sum.w * k, ww * k);
}"""

PATCH = """
struct Patch { bx: i32, by: i32, side: i32, first: i32, points: i32, x0: f32, y0: f32, wide: f32, hxx: f32, hxy: f32,
      hyy: f32, pad: f32 }
"""
LEVEL = """
struct Level { mt: f32, mgx: f32, mgy: f32, axx: f32, axy: f32, ayy: f32, bx: f32, by: f32, tt: f32, n: f32, p: f32, q: f32 }
struct Off { a: f32, ok: f32, bx: f32, by: f32, rest: f32, c: f32, x: f32, y: f32 }
"""

SUMUP = PATCH + LEVEL + """
@group(0) @binding(0) var<storage, read> blocks: array<array<f32, 5>>;
@group(0) @binding(1) var<storage, read> patches: array<Patch>;
@group(0) @binding(2) var<storage, read> level: array<Level>;
@group(0) @binding(3) var<storage, read_write> off: array<Off>;
@group(0) @binding(4) var<uniform> batch: Batch;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) li: u32) {
  let p = i32(w.x * 32u + li); let f = i32(w.y);
  if (p >= M) { return; }
  let q = patches[p]; let lv = level[p];
  var s = vec4f(0.0); var s4 = 0.0;
  for (var y = 0; y < q.side; y++) { let row = (f * ${nby} + q.by + y) * ${nbx} + q.bx;
    for (var x = 0; x < q.side; x++) { let b = blocks[row + x]; s += vec4f(b[0], b[1], b[2], b[3]); s4 += b[4]; } }
  let k = 1.0 / f32(q.side * q.side);
  let mw = s[3] * k; let wt = s[2] * k - mw * lv.mt; let ww = s4 * k - mw * mw;
  let height = wt / lv.tt; let ok = height > 0.05; let a = select(1.0, height, ok);
  var o: Off;
  o.a = a; o.ok = select(0.0, 1.0, ok);
  o.bx = (s[0] * k - mw * lv.mgx) / a - lv.bx; o.by = (s[1] * k - mw * lv.mgy) / a - lv.by;
  o.rest = max(ww - a * a * lv.tt, 0.0);
  o.c = select(0.0, wt / sqrt(max(ww * lv.tt, 1e-30)), ok);
  off[f * M + p] = o;
}"""

MEDIAN = LEVEL + """
@group(0) @binding(0) var<storage, read> off: array<Off>;
@group(0) @binding(1) var<storage, read_write> middle: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> batch: Batch;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) li: u32) {
  let p = i32(w.x * 32u + li); let f = i32(w.y);
  if (p >= M) { return; }
  let me = off[f * M + p];
  var below = 0; var same = 0; var n = 0;
  for (var k = 0; k < M; k++) { let ok = off[f * M + k].ok > 0.0; let r = off[f * M + k].rest;
    n += select(0, 1, ok); below += select(0, 1, ok && r < me.rest); same += select(0, 1, ok && r == me.rest); }
  if (n == 0) { if (p == 0) { atomicStore(&middle[2 * f], 0u); atomicStore(&middle[2 * f + 1], 0u); } return; }
  if (me.ok == 0.0) { return; }
  let a = (n - 1) / 2; let b = n / 2;
  if (a >= below && a < below + same) { atomicStore(&middle[2 * f], bitcast<u32>(me.rest)); }
  if (b >= below && b < below + same) { atomicStore(&middle[2 * f + 1], bitcast<u32>(me.rest)); }
}"""

SOLVE = PATCH + LEVEL + """
@group(0) @binding(0) var<storage, read_write> off: array<Off>;
@group(0) @binding(1) var<storage, read> middle: array<u32>;
@group(0) @binding(2) var<storage, read> level: array<Level>;
@group(0) @binding(3) var<storage, read> patches: array<Patch>;
@group(0) @binding(4) var<storage, read> points: array<i32>;
@group(0) @binding(5) var<storage, read> shifted: array<vec2f>;
@group(0) @binding(6) var<uniform> batch: Batch;
fn near(f: i32, i: i32, j: i32) -> vec2f {
  var v = vec2f(0.0); var k3 = array<f32, 3>(0.25, 0.5, 0.25);
  for (var b = -1; b < 2; b++) { for (var a = -1; a < 2; a++) {
    v += k3[a + 1] * k3[b + 1] * shifted[(f * NY + clamp(j + b, 0, NY - 1)) * NX + clamp(i + a, 0, NX - 1)]; } }
  return v;
}
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) li: u32) {
  let p = i32(w.x * 32u + li); let f = i32(w.y);
  if (p >= M) { return; }
  let q = patches[p]; let lv = level[p]; var o = off[f * M + p];
  var here = vec2f(0.0);
  for (var k = 0; k < q.points; k++) { let g = points[q.first + k]; here += near(f, g % NX, g / NX); }
  here /= f32(max(q.points, 1));
  let noise = 0.5 * (bitcast<f32>(middle[2 * f]) + bitcast<f32>(middle[2 * f + 1]));
  let soft = ${soft} * noise / (o.a * o.a * lv.n) + 1e-4 * (lv.axx + lv.ayy) + 1e-20;
  let axx = lv.axx + soft; let ayy = lv.ayy + soft;
  let det = max(axx * ayy - lv.axy * lv.axy, 1e-12);
  let e = vec2f(ayy * o.bx - lv.axy * o.by, axx * o.by - lv.axy * o.bx) / det;
  let far = max(length(e) / ${step}, 1.0);
  let d = here - select(vec2f(0.0), e / far * ${f}.0, o.ok > 0.0);
  o.x = d.x; o.y = d.y;
  off[f * M + p] = o;
}"""

SPREAD = LEVEL + """
@group(0) @binding(0) var<storage, read> off: array<Off>;
@group(0) @binding(1) var<storage, read> owner: array<i32>;
@group(0) @binding(2) var<storage, read_write> shifted: array<vec2f>;
@group(0) @binding(3) var<uniform> batch: Batch;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = i32(g.x); let j = i32(g.y); let f = i32(g.z);
  if (i >= NX || j >= NY) { return; }
  var k3 = array<f32, 3>(0.25, 0.5, 0.25);
  var v = vec2f(0.0); var c = 0.0;
  for (var b = -1; b < 2; b++) { for (var a = -1; a < 2; a++) {
    if (i + a < 0 || j + b < 0 || i + a >= NX || j + b >= NY) { continue; }
    let p = owner[(j + b) * NX + i + a];
    if (p < 0) { continue; }
    let o = off[f * M + p];
    let w = select(0.1, 1.0, o.ok > 0.0) * (${follow} * k3[a + 1] * k3[b + 1] + select(0.0, 1.0, a == 0 && b == 0));
    v += w * vec2f(o.x, o.y); c += w;
  } }
  shifted[(f * NY + j) * NX + i] = v / (c + 1e-6);
}"""

# the expected move of each patch (from the planet's rotation), and the grid that the first round starts from
START = PATCH + """
@group(0) @binding(0) var<storage, read> geo: array<vec4f>;
@group(0) @binding(1) var<storage, read> patches: array<Patch>;
@group(0) @binding(2) var<storage, read> points: array<i32>;
@group(0) @binding(3) var<storage, read> owner: array<i32>;
@group(0) @binding(4) var<storage, read_write> shifted: array<vec2f>;
@group(0) @binding(5) var<uniform> batch: Batch;
fn expect(f: i32, p: i32) -> vec2f {
  let q = patches[p]; var v = vec2f(0.0);
  for (var k = 0; k < q.points; k++) { v += geo[f * NX * NY + points[q.first + k]].xy; }
  return v / f32(max(q.points, 1));
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = i32(g.x); let j = i32(g.y); let f = i32(g.z);
  if (i >= NX || j >= NY) { return; }
  var k3 = array<f32, 3>(0.25, 0.5, 0.25);
  var v = vec2f(0.0); var c = 0.0;
  for (var b = -1; b < 2; b++) { for (var a = -1; a < 2; a++) {
    if (i + a < 0 || j + b < 0 || i + a >= NX || j + b >= NY) { continue; }
    let p = owner[(j + b) * NX + i + a];
    if (p < 0) { continue; }
    let w = k3[a + 1] * k3[b + 1] + select(0.0, 1.0, a == 0 && b == 0);
    v += w * expect(f, p); c += w;
  } }
  shifted[(f * NY + j) * NX + i] = v / (c + 1e-6);
}"""

JUDGE = PATCH + LEVEL + """
@group(0) @binding(0) var<storage, read> off: array<Off>;
@group(0) @binding(1) var<storage, read> patches: array<Patch>;
@group(0) @binding(2) var<storage, read> points: array<i32>;
@group(0) @binding(3) var<storage, read> geo: array<vec4f>;
@group(0) @binding(4) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(5) var<storage, read> info: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(7) var<uniform> batch: Batch;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) li: u32) {
  let p = i32(w.x * 32u + li); let f = i32(w.y);
  if (p >= M) { return; }
  let q = patches[p]; let o = off[f * M + p]; let at = i32(fin[f].at) * ${info};
  var was = vec2f(0.0);
  if (${geometry}) {
    for (var k = 0; k < q.points; k++) { was += geo[f * NX * NY + points[q.first + k]].xy; }
    was /= f32(max(q.points, 1));
  }
  let d = vec2f(o.x, o.y) - was;
  let x0 = q.x0 + info[at] + was.x + d.x; let y0 = q.y0 + info[at + 1] + was.y + d.y;
  let good = o.c >= ${least} && abs(d.x) <= ${reach}.0 && abs(d.y) <= ${reach}.0 && x0 >= 0.0 && y0 >= 0.0
        && x0 + q.wide <= f32(W) && y0 + q.wide <= f32(H);
  let c = min(o.c, 1.0);
  dst[f * M + p] = select(vec4f(0.0), vec4f(d, c * c, 0.0), good);
}"""

COUNT = """
@group(0) @binding(0) var<storage, read> at: array<vec4f>;
@group(0) @binding(1) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(2) var<storage, read_write> info: array<f32>;
@group(0) @binding(3) var<uniform> batch: Batch;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) {
  let f = i32(g.x); let k = i32(fin[f].at) * ${info};
  var all = 0.0; var bend = 0.0; var used = 0.0;
  for (var p = 0; p < M; p++) {
    let v = at[f * M + p];
    if (v.z > 0.0) { all += sqrt(v.z); bend += dot(v.xy, v.xy); used += 1.0; }
  }
  let found = all / f32(M);
  info[k + 3] = found; info[k + 4] = all / max(used, 1.0); info[k + 5] = sqrt(bend / max(used, 1.0));
  if (found < batch.least) { info[k + 6] = 0.0; }
}"""

NODES = PATCH + """
@group(0) @binding(0) var<storage, read> at: array<vec4f>;
@group(0) @binding(1) var<storage, read> patches: array<Patch>;
@group(0) @binding(2) var<storage, read> owner: array<i32>;
@group(0) @binding(3) var<storage, read> was: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<${kind}>;
@group(0) @binding(5) var<uniform> batch: Batch;
${flag}
fn solve(axx: f32, axy: f32, ayy: f32, bx: f32, by: f32) -> vec2f {
  return vec2f(ayy * bx - axy * by, axx * by - axy * bx) / max(axx * ayy - axy * axy, 1e-12); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = i32(g.x); let j = i32(g.y); let f = i32(g.z);
  if (i >= NX || j >= NY) { return; }
  let here = (f * NY + j) * NX + i;
  var k3 = array<f32, 3>(0.25, 0.5, 0.25);
  var n = 0.0; var a = vec3f(1e-4, 0.0, 1e-4); var b = vec2f(0.0);
  var c0 = 0.0; var h0 = vec3f(0.0); var v0 = vec2f(0.0);
  for (var y = -1; y < 2; y++) { for (var x = -1; x < 2; x++) {
    if (i + x < 0 || j + y < 0 || i + x >= NX || j + y >= NY) { continue; }
    let p = owner[(j + y) * NX + i + x];
    if (p < 0) { continue; }
    let v = at[f * M + p];
    let c = ${conf};
    let h = vec3f(patches[p].hxx, patches[p].hxy, patches[p].hyy);
    let w = k3[x + 1] * k3[y + 1] * c;
    n += w; a += w * h; b += w * vec2f(h.x * v.x + h.y * v.y, h.y * v.x + h.z * v.y);
    if (x == 0 && y == 0) { c0 = c; h0 = h; v0 = v.xy; }
  } }
  let s = solve(a.x, a.y, a.z, b.x, b.y);
  ${end}
}"""
NODES_DROP = """let e = v0 - s;
  let far = c0 > 0.0 && h0.x * e.x * e.x + 2.0 * h0.y * e.x * e.y + h0.z * e.y * e.y > 2.25;
  dst[here] = select(c0, 0.0, far);"""
NODES_LAST = """let q = c0 * h0; let L = ${lam};
  let v = solve(q.x + L, q.y, q.z + L, q.x * v0.x + q.y * v0.y + L * s.x, q.y * v0.x + q.z * v0.y + L * s.y);
  let known = min(c0 + n, 1.0);
  if (known < 1e-3) { atomicStore(&thin[f], 1u); }
  dst[here] = vec4f(v, known, 0.0);"""

FILL = """
@group(0) @binding(0) var<storage, read> src: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(2) var<uniform> batch: Batch;
${more}
var<private> taps: array<f32, 13> = array<f32, 13>(${taps});
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = i32(g.x); let j = i32(g.y); let f = i32(g.z);
  if (i >= NX || j >= NY) { return; }
  var v = vec3f(0.0);
  for (var k = 0; k < 13; k++) {
    let p = ${along} + k - 6;
    if (p < 0 || p >= ${n}) { continue; }
    let s = src[${at}];
    v += taps[k] * ${value};
  }
  ${end}
}"""
FILL_MORE = """
@group(0) @binding(3) var<storage, read> known: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> thin: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> bend: array<vec2f>;
"""
FILL_END = """let here = (f * NY + j) * NX + i; let me = known[here]; var r = me.xy;
  if (atomicLoad(&thin[f]) > 0u) { r = me.z * me.xy + (1.0 - me.z) * v.xy / (v.z + 0.03); }
  dst[here] = vec4f(r - bend[j * NX + i]${plus}, ${weight}, 0.0);"""

WEIGHTS = GRID + """
fn cell(f: i32, part4: i32, gx: vec2f, gy: vec2f) -> vec4f {
  let c0 = i32(gx.x); let c1 = min(c0 + 1, CX - 1);
  let r0 = (f * CY + i32(gy.x)) * CX; let r1 = (f * CY + min(i32(gy.x) + 1, CY - 1)) * CX;
  let a = mix(unpack4x8unorm(cells[(r0 + c0) * ${sets} + part4]), unpack4x8unorm(cells[(r0 + c1) * ${sets} + part4]), gx.y);
  let b = mix(unpack4x8unorm(cells[(r1 + c0) * ${sets} + part4]), unpack4x8unorm(cells[(r1 + c1) * ${sets} + part4]), gx.y);
  return mix(a, b, gy.y);
}
fn cubic(x: f32) -> vec4f { // the weights of the four pixels around, as OpenCV has them
  const A = -0.75; let y = 1.0 - x; let u = x + 1.0;
  let a = ((A * u - 5.0 * A) * u + 8.0 * A) * u - 4.0 * A; let b = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
  let c = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
  return vec4f(a, b, c, 1.0 - a - b - c);
}
struct Spot { ix: vec4i, iy: vec4i, wx: vec4f, wy: vec4f, at: vec2f }
fn spot(x: i32, y: i32) -> Spot { // the 4 x 4 grid points around a pixel of the stack
  let u = (f32(x) + 0.5) * (f32(NX) / ${gw}) - 0.5; let v = (f32(y) + 0.5) * (f32(NY) / ${gh}) - 0.5;
  let i = vec4i(i32(floor(u))) + vec4i(-1, 0, 1, 2); let j = vec4i(i32(floor(v))) + vec4i(-1, 0, 1, 2);
  return Spot(clamp(i, vec4i(0), vec4i(NX - 1)), clamp(j, vec4i(0), vec4i(NY - 1)) * NX,
              cubic(u - floor(u)), cubic(v - floor(v)), vec2f((f32(x) + 0.5) / ${k} - 0.5, (f32(y) + 0.5) / ${k} - 0.5));
}
fn across(r: i32, s: Spot) -> vec2f {
  return s.wx.x * field[r + s.ix.x].xy + s.wx.y * field[r + s.ix.y].xy
       + s.wx.z * field[r + s.ix.z].xy + s.wx.w * field[r + s.ix.w].xy;
}
fn place(f: i32, s: Spot) -> vec2f {
  let g = f * NX * NY;
  return s.wy.x * across(g + s.iy.x, s) + s.wy.y * across(g + s.iy.y, s)
       + s.wy.z * across(g + s.iy.z, s) + s.wy.w * across(g + s.iy.w, s) + s.at;
}
fn inside(p: vec2f) -> bool { return p.x >= 1.0 && p.y >= 1.0 && p.x <= f32(W) - 2.0 && p.y <= f32(H) - 2.0; }
"""
BENT = """fn sees(f: i32, gx: vec2f, gy: vec2f) -> f32 { let g = f * NX * NY; let c0 = i32(gx.x); let c1 = min(c0 + 1, NX - 1);
  let r0 = g + i32(gy.x) * NX; let r1 = g + min(i32(gy.x) + 1, NY - 1) * NX;
  return mix(mix(field[r0 + c0].z, field[r0 + c1].z, gx.y), mix(field[r1 + c0].z, field[r1 + c1].z, gx.y), gy.y); }"""

SHARE = """
@group(0) @binding(0) var<storage, read> field: array<vec4f>;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(3) var<storage, read_write> info: array<f32>;
@group(0) @binding(4) var<uniform> batch: Batch;
const OW = ${ow}; const OH = ${oh}; const CX = ${cx}; const CY = ${cy};
""" + WEIGHTS + BENT + """
var<workgroup> part: array<vec4f, 64>; var<workgroup> more: array<vec4f, 64>;
@compute @workgroup_size(8, 8) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u,
      @builtin(local_invocation_index) li: u32) {
  let f = i32(w.x); let fr = fin[f]; let at = i32(fr.at) * ${info};
  var a = vec4f(0.0); var b = vec4f(0.0);
  for (var j = i32(l.y); j < 64; j += 8) { for (var i = i32(l.x); i < 64; i += 8) {
    let x = min((2 * i + 1) * OW / 128, OW - 1); let y = min((2 * j + 1) * OH / 128, OH - 1);
    let p = place(f, spot(x, y)) + vec2f(info[at], info[at + 1]);
    if (!inside(p)) { continue; }
    var v = 1.0;
    if (${geometry}) { v = sees(f, axis(x, NX, ${gwi}), axis(y, NY, ${ghi})); }
    let gx = axis(x, CX, ${cw}); let gy = axis(y, CY, ${ch});
    a += v * cell(f, 0, gx, gy); if (${sets} == 2) { b += v * cell(f, ${sets} - 1, gx, gy); }
  } }
  part[li] = a; more[li] = b;
  workgroupBarrier();
  if (li != 0u) { return; }
  for (var k = 1; k < 64; k++) { a += part[k]; b += more[k]; }
  a *= fr.whole[0] * info[at + 6] / 4096.0; b *= fr.whole[1] * info[at + 6] / 4096.0;
  info[at + 8] = a.x; info[at + 9] = a.y; info[at + 10] = a.z; info[at + 11] = a.w;
  info[at + 12] = b.x; info[at + 13] = b.y; info[at + 14] = b.z; info[at + 15] = b.w;
}"""

ADD = """
@group(0) @binding(0) var<storage, read> field: array<vec4f>;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read> fin: array<FrameIn>;
@group(0) @binding(3) var<storage, read> info: array<f32>;
@group(0) @binding(4) var<storage, read> src: array<${srctype}>;
@group(0) @binding(5) var<storage, read_write> sums: array<f32>;
@group(0) @binding(6) var<uniform> batch: Batch;
const OW = ${ow}; const OH = ${oh}; const CX = ${cx}; const CY = ${cy}; const LAYERS = ${layers};
const FRAME = ${words}; const ONE = ${one};
""" + WEIGHTS + BENT + """
struct Got { light: ${light}, much: ${much} }
${read}
${fetch}
fn keep(at: i32, v: f32) { sums[at] += v; }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = i32(g.x); let y = i32(g.y);
  if (x >= OW || y >= OH) { return; }
  let s = spot(x, y); let cgx = axis(x, CX, ${cw}); let cgy = axis(y, CY, ${ch});
  let ggx = axis(x, NX, ${gwi}); let ggy = axis(y, NY, ${ghi});
  ${begin}
  for (var f = 0; f < i32(batch.count); f++) {
    let at = i32(fin[f].at) * ${info};
    if (info[at + 6] == 0.0) { continue; }
    ${weights}
    if (most <= 0.0) { continue; }
    let here = place(f, s) + vec2f(info[at], info[at + 1]);
    if (!inside(here)) { continue; }
    var v = 1.0;
    if (${geometry}) { v = sees(f, ggx, ggy); }
    let got = fetch(f, here);
    let light = got.light * (v * fin[f].gain); let much = got.much * v;
    ${more}
  }
  let to = y * OW + x;
  ${end}
}"""


def add_parts(plans: list[int], colours: int, raw: bool) -> dict[str, str]:
    """The lines of ADD that are written out for each share of the frames. plans: the numbers of the shares."""
    kind = {1: "f32", 3: "vec3f"}
    xyz = lambda v, n: [v] if n == 1 else [f"{v}.{q}" for q in "xyz"[:n]]
    dens = colours if raw else 1
    out = dict(light=kind[colours], much=kind[dens], begin="", weights="", more="", end="")
    sets = sorted({p // 4 for p in plans})
    for s in sets:
        out["weights"] += f"let c{s} = cell(f, {s}, cgx, cgy) * fin[f].whole[{s}]; "
    out["weights"] += "var most = 0.0; " + " ".join(f"most = max(most, c{p // 4}.{'xyzw'[p % 4]});" for p in plans)
    for n, p in enumerate(plans):
        out["begin"] += f"var a{p} = {kind[colours]}(0.0); var b{p} = {kind[dens]}(0.0); "
        w = f"c{p // 4}.{'xyzw'[p % 4]}"
        out["more"] += f"a{p} += {w} * light; b{p} += {w} * much; "
        for k, v in enumerate(xyz(f"a{p}", colours) + xyz(f"b{p}", dens)):
            out["end"] += f"keep({n * (colours + dens) + k} * OW * OH + to, {v}); "
    return out


def fetch_raw(shifted: bool) -> str:
    """Each raw pixel for its own colour only: the four around the place that is looked for, the nearer the more."""
    code = COLOUR + """
fn one(f: i32, x0: i32, y0: i32, w: f32) -> vec4f {
  let x = clamp(x0, 0, W - 1); let y = clamp(y0, 0, H - 1); let c = colour(x, y); let v = w * raw(f, y * W + x);
  return vec4f(select(0.0, v, c == 0), select(0.0, v, c == 1), select(0.0, v, c == 2), f32(c)); }
fn four(f: i32, at: vec2f) -> Got {
  let u = floor(at); let t = at - u; let x = i32(u.x); let y = i32(u.y);
  let w = vec4f((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
  let a = one(f, x, y, w.x); let b = one(f, x + 1, y, w.y); let c = one(f, x, y + 1, w.z); let d = one(f, x + 1, y + 1, w.w);
  let k = vec4f(a.w, b.w, c.w, d.w);
  return Got(a.xyz + b.xyz + c.xyz + d.xyz, vec3f(dot(w, select(vec4f(0.0), vec4f(1.0), k == vec4f(0.0))),
             dot(w, select(vec4f(0.0), vec4f(1.0), k == vec4f(1.0))), dot(w, select(vec4f(0.0), vec4f(1.0), k == vec4f(2.0)))));
}
"""
    if not shifted:
        return code + "fn fetch(f: i32, at: vec2f) -> Got { return four(f, at); }"
    v = [f"four(f, at + batch.shift[{c}].xy)" for c in range(3)]
    return code + (f"fn fetch(f: i32, at: vec2f) -> Got {{ let r = {v[0]}; let g = {v[1]}; let b = {v[2]};\n"
                   "  return Got(vec3f(r.light.x, g.light.y, b.light.z), vec3f(r.much.x, g.much.y, b.much.z)); }")


def fetch_cubic(colours: int, pixel: str, shifted: bool) -> str:
    """The picture between its pixels (4 x 4 around). pixel: the text of a function px(f, k, c) or px(f, k)."""
    kind = {1: "f32", 3: "vec3f"}[colours]
    code = pixel + f"""
fn row(f: i32, r: i32, i: vec4i, w: vec4f) -> {kind} {{
  return w.x * px(f, r + i.x) + w.y * px(f, r + i.y) + w.z * px(f, r + i.z) + w.w * px(f, r + i.w); }}
fn sixteen(f: i32, at: vec2f) -> {kind} {{
  let u = floor(at); let wx = cubic(at.x - u.x); let wy = cubic(at.y - u.y);
  let i = clamp(vec4i(i32(u.x)) + vec4i(-1, 0, 1, 2), vec4i(0), vec4i(W - 1));
  let j = clamp(vec4i(i32(u.y)) + vec4i(-1, 0, 1, 2), vec4i(0), vec4i(H - 1)) * W;
  return wy.x * row(f, j.x, i, wx) + wy.y * row(f, j.y, i, wx) + wy.z * row(f, j.z, i, wx) + wy.w * row(f, j.w, i, wx);
}}
"""
    if not shifted:
        return code + "fn fetch(f: i32, at: vec2f) -> Got { return Got(sixteen(f, at), 1.0); }"
    v = [f"sixteen(f, at + batch.shift[{c}].xy).{'xyz'[c]}" for c in range(3)]
    return code + f"fn fetch(f: i32, at: vec2f) -> Got {{ return Got(vec3f({', '.join(v)}), 1.0); }}"

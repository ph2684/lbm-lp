"""v24: the registered runs of notes/v24-design.md (BGK in FP32 with the store of Lehmann et al., FP16C and FP16).

    uv run python scripts/v24_runs.py estimate
    uv run python scripts/v24_runs.py check                     # checks 1, 2, 3, 5 of section 3.4 (no long runs)
    uv run python scripts/v24_runs.py side --jobs 4 --raw <dir> # checks 4 and 6 (FP16S, FP64 arithmetic) -> v24_side
    uv run python scripts/v24_runs.py smoke --raw <dir>         # check 7: one cell per store, 0.05 decay time
    uv run python scripts/v24_runs.py run --jobs 6 --raw <dir>  # -> <dir>/v24_runs.jsonl, longest first
    uv run python scripts/v24_runs.py list                      # index, hours, key of each run, longest first
    uv run python scripts/v24_runs.py one --only <i> --raw <dir> # run i alone -> <dir>/v24_runs/<i>.jsonl
    uv run python scripts/v24_runs.py compact --raw <dir>       # -> results/v24_runs.jsonl.gz, v24_side.jsonl.gz

The arm: BGK (``coll`` std), every operation of the step in FP32 RtN (the kernel of ``v15_1_runs``/``v14_highomega``
unchanged), no correction, then every population F = 36 (f - w) stored as f - w = fl32(F / 36) in a 16-bit format
and read back times 36 (exact).  ``store`` = "fp16c": the FP32 -> FP16C conversion of Lehmann et al. (arXiv
2112.08926, Listing 1, ``float_to_half_custom``; ties away from zero, saturating) and its inverse; "fp16": IEEE FP16,
ties to even (``vstore_half_rte``); "fp16s": IEEE FP16 of x 2^15 (their FP16S).  The start: the exact state, shifted
by r / R along y (``ysh``), divided by 36 and rounded by SR onto the grid of the store, times 36.  Built by
``v21b_runs._add`` and run by ``v15_1_runs.one`` with the lattice class below; nothing else is changed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v21b_runs as b  # noqa: E402  (installs the cached kernels; the v21b spec builder and runner)

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _fmt, _round  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402
import v15_2_runs as base  # noqa: E402

NAME = "v24"
OB, OA, OC = b.OB, b.OA, b.OC  # omega = 1.95, 1.98, 1.99 as in v21b G1
REST, CROSS = b.REST, b.CROSS
STORES = ("fp16c", "fp16", "fp16s")  # FP16S added in revision 4 (registered check 4)
NOMINAL, SLOW, CONV = 1.03e-6, 1.61e-6, 1.0  # s per node, step and replica: measured on the check 6 FP32 twins
# (store included); pessimistic = measured x 4.06 / 2.6 (the ratio of the slowest to the median logged G1 run)
F32, F64 = _FMT["fp32"], c13.F64
MODE = {"fp16c": 0, "fp16": 1, "fp16s": 2}
FMT_C = _fmt(12, -14, 1.99951171875)  # the FP16C grid (12-bit significand, emin -14, max 2 - 2^-11): SR only
FMT_S = _fmt(11, -29, 65504.0 / 32768.0)  # FP16S: IEEE FP16 of x 2^15


def conditions():
    """(omega, N, flow, replicas per run, runs): the FP16 conditions of Table I; FP16C at rest in two runs."""
    out = []
    for n, r in ((24, 32), (38, 32), (66, 16), (96, 8)):
        out += [(OB, n, REST, r), (OB, n, CROSS, r)]
    for n, r in ((24, 32), (38, 32), (66, 16)):
        out += [(OA, n, REST, r), (OA, n, CROSS, 64 if n == 24 else r)]
    out += [(OC, 24, CROSS, 32), (OC, 38, REST, 32), (OC, 38, CROSS, 32), (OC, 66, REST, 16), (OC, 66, CROSS, 16)]
    return out


def nruns(store, fl):
    return 2  # revision 4: every cell in two independent runs of the registered size (salts v24k0, v24k1)


def spec(store, om, n, fl, reps, k, blk="V24", salt=None, **kw):
    out = []
    b._add(out, blk, "fp16", n, om, fl, reps, coll="std", rnd="rne", arith="fp32", ysh=1, store=store, chunk=k, **kw)
    out[-1]["salt"] = salt or f"v24k{k}"
    return out[-1]


def specs():
    out = [spec(s, om, n, fl, r, k) for s in STORES for om, n, fl, r in conditions() for k in range(nruns(s, fl))]
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def side_specs():
    """Check 4: FP16S against FP16 (24 x 24, 1.95, across, 32 replicas, same start); check 6: FP64 against FP32
    arithmetic with the FP16C store (38 x 38 across at 1.95 and 1.98, same start as the production run k = 0; the FP32 twins run here too)."""
    out = [spec(s, OB, 24, CROSS, 32, 0, blk="V24S", salt="v24side") for s in ("fp16", "fp16s")]
    for om in (OB, OA):
        out.append(spec("fp16c", om, 38, CROSS, 32, 0, blk="V24A"))
        out[-1]["arith"] = "fp64"
        out.append(spec("fp16c", om, 38, CROSS, 32, 0, blk="V24A"))  # its FP32 twin (the start of production k = 0)
    return out


def cost(j, rate=NOMINAL):
    return b._nsr(j) * rate * (CONV if (rate == SLOW and j.get("store") == "fp16c") else 1.0)


# --- the stores ---------------------------------------------------------------------------------------------------------

@nb.njit(cache=True)
def enc_c(x):
    """FP32 -> FP16C, Listing 1 of Lehmann et al. (float_to_half_custom), on the bits of the float32 x (as uint32)."""
    bb = np.uint32(x + np.uint32(0x00000800))
    e = (bb & np.uint32(0x7F800000)) >> np.uint32(23)
    m = bb & np.uint32(0x007FFFFF)
    r = (bb & np.uint32(0x80000000)) >> np.uint32(16)
    if e > 112:
        r |= (((e - np.uint32(112)) << np.uint32(11)) & np.uint32(0x7800)) | (m >> np.uint32(12))
    if e < 113 and e > 100:
        r |= (((np.uint32(0x007FF800) + m) >> (np.uint32(124) - e)) + np.uint32(1)) >> np.uint32(1)
    if e > 127:
        r |= np.uint32(0x7FFF)
    return np.uint16(r)


@nb.njit(cache=True)
def dec_c(x):
    """FP16C -> FP32 bits, Listing 1 (half_to_float_custom); returns the uint32 bits of the float32.  v, the biased
    exponent of (float)m, is computed as 127 + floor(log2 m) (m < 2^23: the conversion is exact)."""
    x = np.uint32(x)
    e = (x & np.uint32(0x7800)) >> np.uint32(11)
    m = (x & np.uint32(0x07FF)) << np.uint32(12)
    v = np.uint32(127)
    t = m
    while t > 1:
        t >>= np.uint32(1)
        v += np.uint32(1)
    r = (x & np.uint32(0x8000)) << np.uint32(16)
    if e != 0:
        r |= ((e + np.uint32(112)) << np.uint32(23)) | m
    if e == 0 and m != 0:
        r |= ((v - np.uint32(37)) << np.uint32(23)) | ((m << (np.uint32(150) - v)) & np.uint32(0x007FF000))
    return np.uint32(r)


@nb.njit(cache=True)
def _enc_all(u):
    out = np.empty(u.size, dtype=np.uint32)
    for i in range(u.size):
        out[i] = enc_c(u[i])
    return out


TABLE = None  # float64 value of each of the 65536 FP16C codes (filled by ``_table``)


def _table():
    global TABLE
    if TABLE is None:
        bits = np.array([dec_c(np.uint32(c)) for c in range(65536)], dtype=np.uint32)
        TABLE = bits.view(np.float32).astype(np.float64)
    return TABLE


def _store(f, mode, cnt, st):
    """Every population F -> 36 * store(fl32(F / 36)) in place; cnt[0] counts saturated FP16C codes, cnt[1] stored
    values with 0 < |f - w| < 2^-14, cnt[2] all stored values."""
    v = f.reshape(-1)
    q = (v / 36.0).astype(np.float32)  # fp64 quotient of FP32 values rounded once to FP32: correctly rounded
    if mode == 0:
        c = _enc_all(q.view(np.uint32))
        cnt[0] += int(((c & 0x7FFF) == 0x7FFF).sum())
        y = _table()[c]
    else:
        y = q.astype(np.float64)
        h._store_round(y, _FMT["fp16"] if mode == 1 else FMT_S, 0, st)
    a = np.abs(y)
    cnt[1] += int(((a > 0) & (a < 6.103515625e-05)).sum())
    cnt[2] += y.size
    v[:] = y * 36.0


@nb.njit(cache=True)
def _dither(f, fmt, st):
    """The start: F -> 36 * SR(F / 36) on the grid ``fmt`` (exact state in, one SR draw per value)."""
    v = f.ravel()
    for i in range(v.size):
        v[i] = _round(v[i] / 36.0, fmt, 1, st) * 36.0


DFMT = {"fp16c": FMT_C, "fp16": _FMT["fp16"], "fp16s": FMT_S}


class LatS(base.LatR):
    """``LatR`` with the store of ``j["store"]`` after the FP32 (or FP64) step, and its own dithered start."""

    def __init__(self, j, rounding=None, reps=None, init="dither"):
        st = j.get("store")
        super().__init__(j, rounding, reps, "exact" if (st and init == "dither") else init)
        if st and init == "dither":
            assert j.get("ysh") and not j.get("qcorr") and not j.get("qmass") and j["prec"] == "fp16"
            s = np.array([(self.seed * 2654435761 + 977) % 2**64], dtype=np.uint64)
            _dither(self.f, DFMT[st], s)
        self.cnt = np.zeros(4, dtype=np.int64)

    def step(self, n):
        st = self.j.get("store")
        if not st or self.rounding == "fp64" or n <= 0:
            return super().step(n)
        fa = F64 if self.j.get("arith") == "fp64" else F32
        mode = MODE[st]
        for _ in range(n):
            self.kernel(self.f, 1, fa, 0, self.st)
            _store(self.f, mode, self.cnt, self.st)
            self.t += 1


def one(j):
    """One run: the arm and its fp64 companion (``v15_1_runs.one``) with the class above; the store counters added."""
    if not j.get("store"):
        return b.one(j)
    orig, made = runs.Lat16, []

    def mk(x, *a, **k):
        lat = LatS(x, *a, **k)
        made.append(lat)
        return lat

    runs.Lat16 = mk
    try:
        r = runs.one(j)
    finally:
        runs.Lat16 = orig
    c = made[0].cnt
    r["store_sat"], r["store_small"], r["store_n"] = int(c[0]), int(c[1]), int(c[2])
    return r


def warm():
    b.warm()
    for st in ("fp16c", "fp16", "fp16s"):
        j = spec(st, OB, 4, CROSS, 2, 0, blk="W", salt="w")
        a = LatS(dict(j, nx=2, ny=8))
        a.step(2)
        a.companion().step(2)


# --- check 5: the FP16C conversion --------------------------------------------------------------------------------------
# Reference transcription of Listing 1, lines 33-44 (arXiv 2112.08926v2, Appendix 8.8, PDF p. 28; read from the typeset
# listing), line by line in Python integers. The comment of line 34 says round-to-nearest-even; the code rounds ties away.
# Every C operation on uint is taken modulo 2^32.

M32 = 0xFFFFFFFF


def ref_enc(x):  # ushort float_to_half_custom(const float x), x given as its uint bits
    bb = (x + 0x00000800) & M32                  # const uint b = as_uint(x)+0x00000800;
    e = (bb & 0x7F800000) >> 23                  # const uint e = (b&0x7F800000)>>23;
    m = bb & 0x007FFFFF                          # const uint m = b&0x007FFFFF;
    r = (bb & 0x80000000) >> 16                  # return (b&0x80000000)>>16
    r |= (e > 112) * ((((e - 112) << 11) & 0x7800) | m >> 12)           # | (e>112)*((((e-112)<<11)&0x7800)|m>>12)
    if (e < 113) & (e > 100):                    # | ((e<113)&(e>100))*((((0x007FF800+m)>>(124-e))+1)>>1)
        r |= (((0x007FF800 + m) >> (124 - e)) + 1) >> 1
    r |= (e > 127) * 0x7FFF                      # | (e>127)*0x7FFF;
    return r & 0xFFFF


def ref_dec(x):  # float half_to_float_custom(const ushort x), returns the uint bits of the float
    e = (x & 0x7800) >> 11                       # const uint e = (x&0x7800)>>11;
    m = (x & 0x07FF) << 12                       # const uint m = (x&0x07FF)<<12;
    v = (np.float32(m).view(np.uint32).item() >> 23) if m else 0   # const uint v = as_uint((float)m)>>23;
    r = (x & 0x8000) << 16                       # return as_float((x&0x8000)<<16
    r |= (e != 0) * (((e + 112) << 23) | m)      # | (e!=0)*((e+112)<<23|m)
    if (e == 0) & (m != 0):                      # | ((e==0)&(m!=0))*((v-37)<<23|((m<<(150-v))&0x007FF000)));
        r |= (((v - 37) << 23) & M32) | (((m << (150 - v)) & M32) & 0x007FF000)
    return r & M32


def f32bits(x):
    return int(np.float32(x).view(np.uint32))


def bits2f(u):
    return float(np.uint32(u).view(np.float32))


def exact_nearest(u, vals):
    """Semantic reference: the code of the value nearest to the float32 with bits u, ties away from zero; values beyond
    the range give the largest code; the sign is kept (+-0 included)."""
    s = u >> 31
    x = abs(Fraction(bits2f(u)))
    lo, hi = 0, len(vals) - 1  # vals: the 32768 nonnegative code values, increasing (code = index)
    if x >= vals[hi]:
        c = hi
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if vals[mid] <= x:
                lo = mid
            else:
                hi = mid
        c = hi if (x - vals[lo]) >= (vals[hi] - x) else lo
    return c | (s << 15)


def check_conversion(nrand=10**7, nsem=10**5):
    codes = np.arange(65536, dtype=np.uint32)
    dec_nb = np.array([dec_c(c) for c in codes], dtype=np.uint64)  # the numba routine
    dec_ref = np.array([ref_dec(int(c)) for c in codes], dtype=np.uint64)
    assert np.array_equal(dec_nb, dec_ref), "decode differs from the transcription"
    vals = [Fraction(bits2f(int(u))) for u in dec_ref[:32768]]
    assert all(a < b2 for a, b2 in zip(vals, vals[1:])), "decode not increasing"
    assert vals[0x7FFF] == Fraction(2) - Fraction(1, 2048) and vals[1] == Fraction(1, 2**25) and \
        vals[0x0800] == Fraction(1, 2**14)
    inputs = set()
    for c in range(65536):
        inputs.add(int(dec_ref[c]))
    for c in range(32767):  # midpoints (exact in FP32: 13 significant bits) and their neighbors
        mid = (vals[c] + vals[c + 1]) / 2
        u = f32bits(float(mid))
        assert Fraction(bits2f(u)) == mid
        for s in (0, 0x80000000):
            inputs.update({(u - 1) | s, u | s, (u + 1) | s})
    for x in (1.99951171875, 2.0, 2.5, 1e30, 2.0**-25, 2.0**-26, 2.0**-27, 2.0**-30, 1e-40, 0.0):
        u = f32bits(x)
        for s in (0, 0x80000000):
            inputs.update({(u - 1) & 0x7FFFFFFF | s, u | s, (u + 1) | s})
    inputs = sorted(i for i in inputs if (i & 0x7F800000) != 0x7F800000)
    bad = [u for u in inputs if int(enc_c(np.uint32(u))) != ref_enc(u)]
    assert not bad, f"encode differs from the transcription at {len(bad)} inputs, e.g. {hex(bad[0])}"
    sem = [u for u in inputs if ref_enc(u) != exact_nearest(u, vals)]
    rng = np.random.default_rng(20261211)
    rnd = (rng.random(nrand) * 5.0 - 2.5).astype(np.float32).view(np.uint32)
    enc_nb = np.array([enc_c(u) for u in rnd], dtype=np.uint32) if nrand <= 10**5 else _enc_all(rnd)
    ref_np = _ref_enc_np(rnd)
    assert np.array_equal(enc_nb, ref_np), "encode differs from the transcription on random inputs"
    sub = [int(u) for u in rnd[:nsem]]
    sem += [u for u in sub if ref_enc(u) != exact_nearest(u, vals)]
    assert not sem, f"encode is not the nearest code with ties away from zero at {len(sem)} inputs"
    t = Fraction(1) + Fraction(1, 2**12)  # the tie between 1 and 1 + 2^-11
    tie = ref_enc(f32bits(float(t)))
    print(f"FP16C: decode of 65536 codes and encode of {len(inputs)} chosen inputs (all codes, every tie and its FP32 "
          f"neighbors, range ends, values below the smallest code) identical to the transcription of Listing 1; "
          f"{nrand} random FP32 inputs identical; encode = nearest code, ties away from zero, saturating, on "
          f"{len(inputs) + nsem} inputs; the tie 1 + 2^-12 -> {hex(tie)} (odd: away from zero, not to even)", flush=True)


def _ref_enc_np(u):
    """The same transcription vectorized in numpy uint64 (for the random inputs)."""
    U = np.uint64
    bb = (u.astype(U) + U(0x800)) & U(M32)
    e = (bb & U(0x7F800000)) >> U(23)
    m = bb & U(0x007FFFFF)
    r = (bb & U(0x80000000)) >> U(16)
    r |= (e > 112).astype(U) * ((((e - U(112)) & U(M32)) << U(11) & U(0x7800)) | (m >> U(12)))
    ok = (e < 113) & (e > 100)
    sh = np.where(ok, U(124) - e, U(0)).astype(U)
    r |= ok.astype(U) * ((((U(0x007FF800) + m) >> sh) + U(1)) >> U(1))
    r |= (e > 127).astype(U) * U(0x7FFF)
    return (r & U(0xFFFF)).astype(np.uint32)


# --- checks 1, 2, 3 -----------------------------------------------------------------------------------------------------

def _load(name):
    with gzip.open(os.path.join(runs.RES, name), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


Q = ("t", "theta", "dA", "dM", "dJx", "dJy", "erel")


def check():
    # 1: G14 (iv), FP16 24 x 24 at 1.95 at rest, proj, FP32, RtN store, ysh = 1, through this module's runner
    ref = [r for r in _load("v21b_s3.jsonl.gz") if r["spec"]["blk"] == "G14" and r["spec"]["prec"] == "fp16"
           and r["spec"]["ny"] == 24 and r["spec"].get("arith") == "fp32" and r["spec"]["rounding"] == "rne"
           and abs(r["spec"]["om"] - OB) < 1e-9]
    assert len(ref) == 1
    r = one(ref[0]["spec"])
    same = all(r[q] == ref[0][q] for q in Q if q in ref[0])
    print(f"check 1, G14 (iv) FP16 24 x 24 1.95 rest, RtN store: {'bit-identical' if same else 'DIFFERENT'}", flush=True)
    assert same
    # 2: v14U, FP16 38 x 38 at 1.95 across 0.08, BGK, FP32, RtN store, uncorrected, through the v14 runner (drv v14m)
    ref = [r for r in _load("v14U_runs.jsonl.gz") if r["spec"]["prec"] == "fp16" and r["spec"].get("U0y") == 0.08
           and r["spec"]["coll"] == "std" and r["spec"].get("arith") == "fp32" and r["spec"]["rounding"] == "rne"
           and not r["spec"].get("qcorr")]
    assert len(ref) == 1
    r = b.one(dict(ref[0]["spec"], drv="v14m"))
    same = all(r[q] == ref[0][q] for q in Q if q in ref[0])
    print(f"check 2, v14U FP16 38 x 38 1.95 across 0.08, BGK RtN store: {'bit-identical' if same else 'DIFFERENT'}",
          flush=True)
    assert same
    # 3: keys distinct, absent from every committed record file; starts distinct
    js = specs() + side_specs()
    keys = {c13.jkey(j) for j in js}
    assert len(keys) == len(js)
    old = set()
    for nm in os.listdir(runs.RES):
        if nm.endswith(".jsonl.gz"):
            try:
                old |= {r.get("key") for r in _load(nm)}
            except (OSError, ValueError):
                pass
    assert not keys & old, "a v24 key exists in the committed records"
    seeds = {}
    for j in specs():
        seeds.setdefault((LatS(j, init="exact").seed, j["store"]), []).append(c13.jkey(j))
    assert all(len(v) == 1 for v in seeds.values()), "two v24 runs of one store share a start"
    print(f"check 3: {len(js)} keys distinct and new; {len(seeds)} starts distinct within each store", flush=True)
    # 5: the FP16C conversion
    check_conversion()


def run(js, raw, njobs, name):
    os.makedirs(raw, exist_ok=True)
    runs._run(one, js, os.path.join(raw, f"{name}.jsonl"), njobs, NAME, cost)


def estimate():
    js = specs()
    for st in STORES:
        sel = [j for j in js if j["store"] == st]
        print(f"{st}: {len(sel)} runs, {sum(cost(j) for j in sel) / 3600:.1f} core-h nominal, "
              f"{sum(cost(j, SLOW) for j in sel) / 3600:.1f} pessimistic")
    sj = side_specs()
    print(f"side runs (checks 4, 6): {len(sj)}, {sum(cost(j) for j in sj) / 3600:.2f} / "
          f"{sum(cost(j, SLOW) for j in sj) / 3600:.2f} core-h")
    nom, pes = sum(cost(j) for j in js), sum(cost(j, SLOW) for j in js)
    print(f"total {len(js)} runs, {nom / 3600:.1f} core-h nominal, {pes / 3600:.1f} pessimistic; longest run "
          f"{max(cost(j) for j in js) / 3600:.2f}-{max(cost(j, SLOW) for j in js) / 3600:.2f} h; "
          f"wall at 8 workers {nom / 8 / 3600:.1f}-{pes / 8 / 3600:.1f} h")


def _sets():
    smoke = [dict(spec(s, OB, 24, CROSS, 32, 0, salt="v24smoke"), ndt=0.05) for s in STORES]
    return {"runs": specs(), "smoke": smoke}


def one_file(raw, i, which="runs"):
    """Run ``i`` of a set alone in this process; its record goes to its own file, written whole and renamed, so a
    failed run leaves no file and the queue shows the failure."""
    j = _sets()[which][i]
    d = os.path.join(raw, f"{NAME}_{which}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{i:03d}.jsonl")
    assert not os.path.exists(path), f"{path} exists"
    warm()
    r = one(j)
    assert r["key"] == c13.jkey(j)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(path + ".part", path)
    print(f"{which} {i}: {r.get('seconds', 0):.1f} s -> {path}", flush=True)


def _rows(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}_runs.jsonl"))
    d = os.path.join(raw, f"{NAME}_runs")
    for nm in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if nm.endswith(".jsonl"):
            for key, r in c13.load(os.path.join(d, nm)).items():
                assert key not in rows, f"{key} recorded twice"
                rows[key] = r
    return rows


def compact(raw):
    rows = _rows(raw)
    keys = {c13.jkey(j) for j in specs()}
    assert set(rows) == keys, f"{len(keys - set(rows))} runs missing, {len(set(rows) - keys)} unexpected"
    with gzip.open(os.path.join(runs.RES, "v24_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")
    p = os.path.join(raw, f"{NAME}_side.jsonl")
    if os.path.exists(p):
        side = c13.load(p)
        with gzip.open(os.path.join(runs.RES, "v24_side.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for key in sorted(side):
                fh.write(json.dumps(side[key], separators=(",", ":")) + "\n")
        print(len(side), "side records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "check", "side", "smoke", "run", "list", "one", "compact"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", type=int)
    ap.add_argument("--set", default="runs", choices=("runs", "smoke"))
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "check":
        warm()
        check()
    elif a.cmd == "side":
        warm()
        run(side_specs(), a.raw, a.jobs, f"{NAME}_side")
    elif a.cmd == "smoke":
        warm()
        js = _sets()["smoke"]
        run(js, a.raw, min(a.jobs, 2), f"{NAME}_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0]) or [0]) > 0]
        for k, r in rows.items():
            print(f"  {r['spec']['store']}: {len(r['t'])} marks, {r['spec']['reps']} replicas, saturated "
                  f"{r['store_sat']}, |f - w| < 2^-14: {r['store_small']} of {r['store_n']}, {r.get('seconds', 0):.1f} s")
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        warm()
        run(specs(), a.raw, a.jobs, f"{NAME}_runs")
    elif a.cmd == "list":
        for i, j in sorted(enumerate(specs()), key=lambda ij: -cost(ij[1])):
            print(i, f"{cost(j) / 3600:.2f}", c13.jkey(j))
    elif a.cmd == "one":
        one_file(a.raw, a.only, a.set)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()

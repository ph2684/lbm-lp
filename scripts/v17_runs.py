"""v17: the registered runs of notes/v17-prereg.md, the mean amplitude loss of the corrected SR scheme in BF16.

    uv run python scripts/v17_runs.py estimate
    uv run python scripts/v17_runs.py selftest                       # the split kernel against the registered ones
    uv run python scripts/v17_runs.py smoke --raw <dir>              # every arm, 4 replicas, 1/20 decay time
    uv run python scripts/v17_runs.py run --block G,N,L --jobs 6 --raw <dir>    # -> <dir>/v17_runs.jsonl
    uv run python scripts/v17_runs.py compact --raw <dir>            # -> results/v17_runs.jsonl.gz

Every arm is an arm of scripts/v15_2_runs.py (increment-form MRT ``irb`` with every rate omega, SR, the correction
of the total mass and the total momentum every step, ``qcorr``/``qmass`` = 1, added by SR, totals in double
precision; ``arith`` = "fp32" the mixed-precision scheme with an SR store), U = 0.08, salt "v17".  Arms on 1 x N
nodes are split into chunks of ``CHUNK`` replicas (key ``chunk``, salt "v17c<chunk>": the seed reads the salt),
pooled in the analysis.

``gm`` (block G only) is the bit mask of ``scripts/v15_1_mech.py`` with its SUM group split in two: 1 SUMc (the sums
that form the density and the momentum), 64 SUMn (the sums that form the six non-conserved moments); 2 EQ, 4 NEQ,
8 REL, 16 BACK, 32 FIN as there.  Groups whose bit is off are rounded to FP32 by RtN.  ``gm`` = 127 is the registered
kernel bit for bit, and ``gm`` = 97 is the v15.1 arm FIN + SUM bit for bit (``selftest``).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_runs as base  # noqa: E402  (installs the cached kernels)

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

import v13_counter as c13  # noqa: E402
import v15_1_mech as mech  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v17_runs"
SALT = "v17"
OA, OB, OC = runs.OA, runs.OB, 1.99  # 2 - omega = 0.0203, 0.0501, 0.01
REST, CROSS, ALONG = (0.0, 0.0), (0.0, 0.08), (0.08, 0.0)
SUMC, SUMN = 1, 64
CHUNK = 512
_rag, _rg = mech._rag, mech._rg
OLD_SQM = mech._sqm


@nb.njit(error_model="numpy")
def _sqm17(f, g, nsteps, fm, sr, st, sigma, M, NM, gm, f32):
    """``v15_1_mech._sqm`` with the SUM switch split: bit 1 the density and momentum sums, bit 64 the six others."""
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    osum, oeq, oneq, orel, obk, ofin = gm & 1, (gm >> 1) & 1, (gm >> 2) & 1, (gm >> 3) & 1, (gm >> 4) & 1, (gm >> 5) & 1
    osumn = (gm >> 6) & 1
    fi = np.empty(9)
    mom = np.empty(9)
    meq = np.empty(9)
    bk = np.empty(9)
    for t in range(nsteps):
        for r in range(nR):
            for x in range(NX):
                for y in range(NY):
                    for i in range(9):
                        fi[i] = f[i, r, x, y]
                    m = fi[0]
                    for i in range(1, 9):
                        m = _rag(m, fi[i], osum, fm, sr, f32, st)
                    jx = fi[1]
                    jx = _rag(jx, -fi[3], osum, fm, sr, f32, st)
                    jx = _rag(jx, fi[5], osum, fm, sr, f32, st)
                    jx = _rag(jx, -fi[6], osum, fm, sr, f32, st)
                    jx = _rag(jx, -fi[7], osum, fm, sr, f32, st)
                    jx = _rag(jx, fi[8], osum, fm, sr, f32, st)
                    jy = fi[2]
                    jy = _rag(jy, -fi[4], osum, fm, sr, f32, st)
                    jy = _rag(jy, fi[5], osum, fm, sr, f32, st)
                    jy = _rag(jy, fi[6], osum, fm, sr, f32, st)
                    jy = _rag(jy, -fi[7], osum, fm, sr, f32, st)
                    jy = _rag(jy, -fi[8], osum, fm, sr, f32, st)
                    for k in (1, 2, 4, 6, 7, 8):
                        acc = 0.0
                        first = True
                        for i in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * fi[i]
                                    first = False
                                else:
                                    acc = _rag(acc, M[k, i] * fi[i], osumn, fm, sr, f32, st)
                        mom[k] = acc
                    R = _rag(36.0, m, oeq, fm, sr, f32, st)
                    ux = _rg(jx / R, oeq, fm, sr, f32, st)
                    uy = _rg(jy / R, oeq, fm, sr, f32, st)
                    uxx = _rg(ux * ux, oeq, fm, sr, f32, st)
                    uyy = _rg(uy * uy, oeq, fm, sr, f32, st)
                    usq = _rag(uxx, uyy, oeq, fm, sr, f32, st)
                    t3 = _rg(3.0 * _rg(R * usq, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[1] = _rag(t3, -2.0 * m, oeq, fm, sr, f32, st)
                    meq[2] = _rag(m, -t3, oeq, fm, sr, f32, st)
                    meq[7] = _rg(R * _rag(uxx, -uyy, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[8] = _rg(R * _rg(ux * uy, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[4], meq[6] = -jx, -jy
                    for k in (1, 2, 4, 6, 7, 8):
                        nk = _rag(mom[k], -meq[k], oneq, fm, sr, f32, st)
                        mom[k] = _rag(_rg(sigma * nk, orel, fm, sr, f32, st), -2.0 * nk, orel, fm, sr, f32, st)
                        bk[k] = _rg(mom[k] / NM[k], orel, fm, sr, f32, st)
                    for i in range(9):
                        acc = 0.0
                        first = True
                        for k in (1, 2, 4, 6, 7, 8):
                            if M[k, i] != 0.0:
                                term = M[k, i] * bk[k]
                                if first:
                                    acc = term
                                    first = False
                                else:
                                    acc = _rag(acc, term, obk, fm, sr, f32, st)
                        g[i, r, (x + cx[i]) % NX, (y + cy[i]) % NY] = _rag(fi[i], acc, ofin, fm, sr, f32, st)
        for i in range(9):
            for r in range(nR):
                for x in range(NX):
                    for y in range(NY):
                        f[i, r, x, y] = g[i, r, x, y]
    return nsteps


mech._sqm = _sqm17  # ``LatM.kernel`` calls the module global; in this process ``gm`` has the split meaning


# --- design ----------------------------------------------------------------------------------------------------------

def _add(out, blk, prec, nx, ny, om, fl, reps, **kw):
    runs._add(out, blk, prec, ny, om, fl, "irb", "sr", reps, nx=nx, qcorr=1, qround="sr", qmass=1, **kw)
    out[-1]["salt"] = SALT + (f"c{kw['chunk']}" if "chunk" in kw else "")  # the seed reads the salt, not the chunk


def specs():
    out = []
    # G: which half of the sums.  BF16 24 x 24, 2 - omega = 0.0203, cross-flow 0.08, 64 replicas
    for gm in (mech.FIN | SUMC, mech.FIN | SUMN, mech.FIN | SUMC | SUMN, 127 & ~(SUMC | SUMN)):
        _add(out, "G", "bf16", 24, 24, OA, CROSS, 64, gm=gm)
    # N: N x N nodes, fully 16-bit and mixed-precision
    for prec, n, om, flows, reps in (("bf16", 66, OA, (REST, CROSS), 16),
                                     ("bf16", 24, OC, (REST, CROSS, ALONG), 32),
                                     ("bf16", 38, OC, (REST, CROSS), 32),
                                     ("fp16", 38, OA, (REST, CROSS), 32),
                                     ("bf16", 24, OA, (ALONG,), 32)):
        for fl in flows:
            for ar in (None, "fp32"):
                _add(out, "N", prec, n, n, om, fl, reps, arith=ar)
    # U: a quarter of the wave amplitude at the same cross-flow (U = 0.02, U0y = 0.08), fully 16-bit
    _add(out, "U", "bf16", 24, 24, OA, CROSS, 128, U=0.02)
    # L: 1 x 24 nodes, chunks of CHUNK replicas
    for om, fl, nch in ((OB, CROSS, 1), (OA, CROSS, 3), (OC, CROSS, 6), (OA, REST, 3), (OC, REST, 6), (OA, ALONG, 3)):
        for ar in (None, "fp32"):
            for c in range(nch):
                _add(out, "L", "bf16", 1, 24, om, fl, CHUNK, arith=ar, chunk=c)
    return out


def cost(j):
    return runs.cost(j) * (1.5 if j.get("gm") is not None else 1.0)


def estimate():
    by = {}
    for j in specs():
        b = by.setdefault(j["blk"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"block {k}: {n} runs, {c / 3600:.2f} core-h (at {runs.RATE * 1e6:.1f} us per node, step and replica)")
    print(f"total {sum(n for n, _ in by.values())} runs, {sum(c for _, c in by.values()) / 3600:.2f} core-h; "
          f"largest run {max(cost(j) for j in specs()) / 3600:.2f} core-h")


def selftest():
    """gm = 127 is the registered kernel bit for bit; gm = 97 is the v15.1 FIN + SUM kernel bit for bit; the two
    halves differ from each other."""
    j = c13.P("T", "shear", "bf16", 6, 6, OB, 0.08, 2, "irb", "bgk", "sr", ne=0.0, salt="t", delta=2.0 - OB, ndt=1.0,
              U0y=0.08, qcorr=1, qround="sr", qmass=1)
    a, b = mech.LatM(j), mech.LatM(dict(j, gm=127))
    for lat in (a, b):
        lat.step(40)
    assert np.array_equal(a.f, b.f), "gm = 127 differs from the registered kernel"
    lats = {gm: mech.LatM(dict(j, gm=gm)) for gm in (97, 33, 96)}
    for lat in lats.values():
        lat.step(40)
    mech._sqm = OLD_SQM
    try:
        o = mech.LatM(dict(j, gm=33))  # the v15.1 meaning: FIN + SUM
        o.step(40)
    finally:
        mech._sqm = _sqm17
    assert np.array_equal(lats[97].f, o.f), "gm = 97 differs from the v15.1 FIN + SUM kernel"
    assert not np.array_equal(lats[33].f, lats[96].f)
    print("selftest ok", flush=True)


def warm(gm=True):
    """Load the kernels in the parent; the uncached split kernel (about 2 GB of compiler heap) only for gm arms."""
    base.warm()
    if not gm:
        return
    j = c13.P("T", "shear", "bf16", 4, 4, OB, 0.08, 1, "irb", "bgk", "sr", ne=0.0, salt="w", delta=2.0 - OB, ndt=1.0,
              U0y=0.08, qcorr=1, qround="sr", qmass=1, gm=33)
    mech.LatM(j).step(2)


def one(j):
    return base.one(j)


def run(js, raw, njobs, name=NAME):
    import threading
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(one, js, path, njobs, "v17", cost)
    finally:
        stop.set()
        th.join()


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}.jsonl"))
    with gzip.open(os.path.join(RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "selftest", "smoke", "run", "compact"))
    ap.add_argument("--block", default="G,N,L")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "smoke":
        warm()
        js = [dict(j, reps=4, ndt=0.05, salt=j["salt"] + "smoke") for j in specs() if j.get("chunk", 0) == 0]
        run(js, a.raw, a.jobs, name=NAME + "_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0])) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        js = [j for j in specs() if j["blk"] in a.block.split(",")]
        warm(any(j.get("gm") is not None for j in js))
        run(js, a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()

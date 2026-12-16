"""v16: the registered runs of notes/v16-prereg.md, all on 1 x N nodes (N_x = 1).

    uv run python scripts/v16_runs.py estimate
    uv run python scripts/v16_runs.py verify                         # two committed 1 x N records (v15.1 C1), bit for bit
    uv run python scripts/v16_runs.py smoke --raw <dir>              # every arm of the design, 4 replicas, 1/20 decay time
    uv run python scripts/v16_runs.py run --block W,R,M --jobs 6 --raw <dir>    # -> <dir>/v16_runs.jsonl
    uv run python scripts/v16_runs.py compact --raw <dir>            # -> results/v16_runs.jsonl.gz

Blocks L, M, R are arms of scripts/v15_2_runs.py (increment-form MRT ``irb`` with every rate omega; ``arith`` =
"fp32" the mixed-precision scheme with an SR store; ``qcorr``/``qmass`` the correction of the total momentum and of
the total mass, added by SR, totals in double precision) with N_x = 1; ``marks`` sets the records per decay time
(default 20, as v15.1).  Block W: single SR steps (``w_one``).  Salt "v16s2" (the v15.1 records used "v16").
Kernels: ``v15_2_kern.install()`` through scripts/v15_2_runs.py (cached on disk; loaded in the parent before it forks).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_runs as base  # noqa: E402  (installs the cached kernels)

import numpy as np  # noqa: E402

from lbmlp.fast import _FMT  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v16_runs"
SALT = "v16s2"
OA, OB = runs.OA, runs.OB  # 2 - omega = 0.0203, 0.0501
REST = runs.REST
W_OMS = (0.6, 1.0, 1.5, 1.7, 1.9, 1.95, 1.98)
W_COLLS = (("std", "bgk", None), ("std", "l4w", None), ("irb", "bgk", None), ("proj", "bgk", None),
           ("std", "bgk", "fp32"))
W_LAMTS = (0.0, 0.6)
W_STATES, W_DRAWS = 8, 64


def _add(out, blk, prec, n, om, rnd, reps, U0y=0.0, coll="irb", **kw):
    runs._add(out, blk, prec, n, om, (0.0, U0y), coll, rnd, reps, nx=1, **kw)
    out[-1]["salt"] = SALT


def specs():
    out = []
    cor = dict(qcorr=1, qround="sr", qmass=1)
    # L: the corrected scheme on 1 x N; fully 16-bit corrected, mixed-precision corrected, fully 16-bit uncorrected
    for prec in ("bf16", "fp16"):
        for n in (16, 24, 48, 96, 192):
            _add(out, "L", prec, n, OB, "sr", 64, **cor)
            _add(out, "L", prec, n, OB, "sr", 64, arith="fp32", **cor)
            if n < 192:  # the uncorrected walk at 1 x 192 is left out (cost; L6 needs N <= 96 only)
                _add(out, "L", prec, n, OB, "sr", 64, marks=100)
    for n in (16, 24, 48, 96):
        _add(out, "L", "bf16", n, OA, "sr", 64, **cor)
        _add(out, "L", "bf16", n, OA, "sr", 64, arith="fp32", **cor)
    # M: the mass lag with a flow along y; momentum alone, both totals
    mom = dict(qcorr=1, qround="sr", marks=100)
    for U0y in (0.08, 0.02):
        for n in (38, 96):
            _add(out, "M", "bf16", n, OB, "sr", 64, U0y=U0y, **mom)
            _add(out, "M", "bf16", n, OB, "sr", 64, U0y=U0y, qmass=1, **mom)
    _add(out, "M", "fp16", 96, OB, "sr", 64, U0y=0.08, **mom)
    _add(out, "M", "fp16", 96, OB, "sr", 64, U0y=0.08, qmass=1, **mom)
    # R: RtN, increment collision, at rest, no correction (deterministic start rounded by RtN, shifted replicas)
    for prec in ("bf16", "fp16"):
        for n in (24, 48, 96, 192):
            _add(out, "R", prec, n, OB, "rne", 16, start="rtn", ysh=1)
    # W: single SR steps at U = 0.08 on 1 x 96
    for prec in ("bf16", "fp16"):
        for om in W_OMS:
            for coll, rates, arith in W_COLLS:
                j = c13.P("W", "shear", prec, 1, 96, om, 0.08, W_STATES, coll, rates, "sr", ne=0.0, salt=SALT,
                          delta=2.0 - om)
                if arith:
                    j["arith"] = arith
                out.append(j)
    return out


def cost(j):
    if j["blk"] == "W":
        return 2 * len(W_LAMTS) * W_STATES * W_DRAWS * j["ny"] * 2.5e-6 + 2.0 * W_LAMTS[-1] / (
            c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2) * j["ny"] * W_STATES * 1e-6
    return runs.cost(j)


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


# --- block W -------------------------------------------------------------------------------------------------------------

def kappa_floor(E, lat, prec):
    """Store floor of kappa (eps^2 / N): variance of the relative modulus of the wave's coefficient when every
    population of E is rounded by SR with variance ulp^2 / 6 (J_x part through u_x = j_x / (36 + m))."""
    ulp = np.zeros_like(E)
    nz = E != 0
    ulp[nz] = 2.0 ** (np.maximum(np.floor(np.log2(np.abs(E[nz]))), _FMT[prec][1]) - (_FMT[prec][0] - 1))
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)[:, None, None, None]
    var_jx = (cx**2 * ulp**2 / 6).sum(0)  # (R, nx, ny)
    m, _, _, u, _ = h.fields(E)
    c = h._wave(lat, u)
    e = np.exp(-1j * lat.k * np.arange(lat.ny))[None, None, :] * (2.0 / (lat.nx * lat.ny))
    a = (e * np.conj(c)[:, None, None]).real / (np.abs(c) ** 2)[:, None, None]
    R = 36.0 + m
    return (a**2 * var_jx / R**2).sum((-2, -1)) * lat.nx * lat.ny / c13.EPS[prec] ** 2


def w_one(j):
    """One SR step from states of the double-precision trajectory rounded once by SR (W_STATES states, W_DRAWS draws
    each, at W_LAMTS decay times) against one double-precision step: variances of the total mass and momentum kicks
    (eps^2), kappa (modulus) and kappa_phase, and the exact store floors of the same states."""
    t0 = time.time()
    a = h.HWLat(j)
    b = a.companion()
    prec, eps = j["prec"], c13.EPS[j["prec"]]
    st = np.array([(a.seed * 104729 + 23) % 2**64], dtype=np.uint64)
    rows = []
    for lt in W_LAMTS:
        b.step(int(round(lt / a.lam)) - b.t)
        S = dither(np.ascontiguousarray(b.f), prec, a.seed + b.t + 13)
        E = S.copy()
        a.kernel(E, 1, h.F64, 0, np.zeros(1, np.uint64))
        m0, x0, y0 = h.tot(E)
        c0 = h._wave(a, h.fields(E)[3])
        F = np.ascontiguousarray(np.repeat(S, W_DRAWS, axis=1))
        if j.get("arith"):
            a.kernel(F, 1, _FMT["fp32"], 0, st)
            h._store_round(F, _FMT[prec], 1, st)
        else:
            a.kernel(F, 1, _FMT[prec], 1, st)
        m1, x1, y1 = h.tot(F)
        R = S.shape[1]

        def var(u, v):
            return float((((u.reshape(R, W_DRAWS) - v[:, None]) / eps)).var(1, ddof=1).mean())

        d = h._wave(a, h.fields(F)[3]).reshape(R, W_DRAWS) / c0[:, None] - 1
        sc = a.nx * a.ny / eps**2
        fx, fy, fm = h.floors(E, prec)
        rows.append({"lamt": lt, "Dm": var(m1, m0), "Dx": var(x1, x0), "Dy": var(y1, y0),
                     "kappa": float(d.real.var(1, ddof=1).mean() * sc),
                     "kappa_phase": float(d.imag.var(1, ddof=1).mean() * sc),
                     "floor_x": fx / R, "floor_y": fy / R, "floor_m": fm / R,
                     "kappa_floor": float(kappa_floor(E, a, prec).mean()),
                     "A": float(np.abs(c0).mean())})
    return {"key": c13.jkey(j), "spec": j, "rows": rows, "seconds": time.time() - t0}


# --- runner ----------------------------------------------------------------------------------------------------------------

def one(j):
    if j["blk"] == "W":
        return w_one(j)
    runs.M_MARKS = j.get("marks", 20)  # read by runs.one at call time (forked worker: no effect on other runs)
    try:
        return base.one(j)
    finally:
        runs.M_MARKS = 20


def warm():
    """Load every kernel of the design in the parent so that no worker compiles."""
    base.warm()
    for coll, rates, arith in W_COLLS:
        j = c13.P("W", "shear", "bf16", 1, 8, OB, 0.08, 1, coll, rates, "sr", ne=0.0, salt="w", delta=2.0 - OB)
        a = h.HWLat(dict(j, **({"arith": arith} if arith else {})))
        a.step(2)
        a.companion().step(2)


def verify():
    """Two committed 1 x N records of v15.1 block C1 (RtN, irb, at rest) reproduced bit for bit by the cached kernels
    through this module's runner."""
    with gzip.open(os.path.join(RES, "v15_1_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        rec = {r["key"]: r for r in map(json.loads, fh)}
    js = []
    runs._add(js, "C1", "bf16", 24, OA, REST, "irb", "rne", 32, nx=1, start="rtn", ysh=1)
    runs._add(js, "C1", "bf16", 38, OB, REST, "irb", "rne", 32, nx=1, start="rtn", ysh=1)
    for j in js:
        r, ref = one(j), rec[c13.jkey(j)]
        same = all(r[q] == ref[q] for q in ("t", "theta", "dA", "dM", "dJx", "dJy", "erel"))
        print(f"{j['prec']} 1 x {j['ny']} 2-omega {2 - j['om']:.4f}: {'bit-identical' if same else 'DIFFERENT'}", flush=True)
        assert same


def run(js, raw, njobs, name=NAME):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(one, js, path, njobs, "v16", cost)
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
    ap.add_argument("cmd", choices=("estimate", "verify", "smoke", "run", "compact"))
    ap.add_argument("--block", default="W,R,M,L")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "verify":
        warm()
        verify()
    elif a.cmd == "smoke":
        warm()
        js = [dict(j, reps=4 if j["blk"] != "W" else 2, ndt=0.05, salt=SALT + "smoke") for j in specs()]
        js = [j for j in js if j["blk"] != "W" or (j["om"] in (0.6, 1.98))]
        run(js, a.raw, a.jobs, name=NAME + "_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if r["spec"]["blk"] != "W" and max(r.get("nf", [0])) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        warm()
        run([j for j in specs() if j["blk"] in a.block.split(",")], a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()

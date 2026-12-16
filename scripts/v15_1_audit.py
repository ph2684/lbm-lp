"""v15.1: four checks of the comparison arm (FP32 arithmetic, 16-bit store) and of the kernel, asked for by a code
audit.  Checks, not registered results.

    uv run python scripts/v15_1_audit.py abd      # checks a, b, d -> results/v15_1_audit_abd.json
    uv run python scripts/v15_1_audit.py c        # check c        -> results/v15_1_audit_c.json
    uv run python scripts/v15_1_audit.py report   # -> results/v15_1_audit.md

The step kernel ``v13_square._sq`` is run here as plain Python (its ``py_func``), with only the rounding primitives
compiled: nothing large is compiled (a compilation of the kernel takes 9 GB), and check c then also shows that the
compiled kernel, which produced the committed records, and the interpreted source give the same numbers.

a  after one step of the arm with FP32 arithmetic, every stored population is a number of the 16-bit format
b  one step of that arm before the store equals, bit for bit, an independent numpy float32 implementation of the
   increment-form MRT step (every operation a float32 operation, in the order of the kernel)
c  one run of block M, to its first record, reproduces the committed theta, dA and field energy of every replica
d  the double-precision kernel against a textbook moment-space MRT step in double precision, 10 steps; the moment
   matrix of the kernel against the rows of Lallemand and Luo written out here
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from lbmlp.fast import _FMT  # noqa: E402

import v11_controls as vc  # noqa: E402
import v13_counter as c13  # noqa: E402
import v13_square as sq  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402
import v15_1_mass as mass  # noqa: E402

sq._sq, sq._sq64 = sq._sq.py_func, sq._sq64.py_func  # the kernel as plain Python: no large compilation

RES = runs.RES
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([16, 4, 4, 4, 4, 1, 1, 1, 1]) / 36.0
F32 = _FMT["fp32"]
NONCONS = (1, 2, 4, 6, 7, 8)


def spec(prec, n=6, reps=2, **kw):
    return c13.P("T", "shear", prec, n, n, runs.OB, 0.08, reps, "irb", "bgk", "sr", ne=0.0, salt="audit",
                 delta=2.0 - runs.OB, ndt=1.0, U0y=0.08, **kw)


def step32(f, sigma):
    """One increment-form MRT step, every operation in numpy float32; f (9, R, NX, NY) float32."""
    f4 = np.float32
    M, NM = vc.MLL.astype(f4), vc.NLL.astype(f4)
    sg = f4(sigma)
    m = f[0].copy()
    for i in range(1, 9):
        m = m + f[i]
    jx = ((((f[1] - f[3]) + f[5]) - f[6]) - f[7]) + f[8]
    jy = ((((f[2] - f[4]) + f[5]) + f[6]) - f[7]) - f[8]
    mom = {}
    for k in NONCONS:
        acc = None
        for i in range(9):
            if M[k, i] != 0:
                acc = M[k, i] * f[i] if acc is None else acc + M[k, i] * f[i]  # the products are exact (powers of two)
        mom[k] = acc
    R = f4(36.0) + m
    ux, uy = jx / R, jy / R
    uxx, uyy = ux * ux, uy * uy
    usq = uxx + uyy
    t3 = f4(3.0) * (R * usq)
    meq = {1: t3 - f4(2.0) * m, 2: m - t3, 7: R * (uxx - uyy), 8: R * (ux * uy), 4: -jx, 6: -jy}
    bk = {}
    for k in NONCONS:
        nk = mom[k] - meq[k]
        bk[k] = (sg * nk - f4(2.0) * nk) / NM[k]
    g = np.empty_like(f)
    for i in range(9):
        acc = None
        for k in NONCONS:
            if M[k, i] != 0:
                acc = M[k, i] * bk[k] if acc is None else acc + M[k, i] * bk[k]
        g[i] = np.roll(f[i] + acc, (CX[i], CY[i]), axis=(1, 2))
    assert g.dtype == np.float32
    return g


def textbook_step(f, omega):
    """Moment-space MRT of Lallemand and Luo with every non-conserved rate omega, double precision; f (9, R, NX, NY)
    the populations themselves (not the stored deviations)."""
    M = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1],          # density
                  [-4, -1, -1, -1, -1, 2, 2, 2, 2],     # energy
                  [4, -2, -2, -2, -2, 1, 1, 1, 1],      # energy squared
                  [0, 1, 0, -1, 0, 1, -1, -1, 1],       # j_x
                  [0, -2, 0, 2, 0, 1, -1, -1, 1],       # q_x
                  [0, 0, 1, 0, -1, 1, 1, -1, -1],       # j_y
                  [0, 0, -2, 0, 2, 1, 1, -1, -1],       # q_y
                  [0, 1, -1, 1, -1, 0, 0, 0, 0],        # p_xx
                  [0, 0, 0, 0, 0, 1, -1, 1, -1]], float)  # p_xy
    rho = f.sum(0)
    ux = np.tensordot(CX, f, 1) / rho
    uy = np.tensordot(CY, f, 1) / rho
    feq = np.empty_like(f)
    for i in range(9):
        cu = CX[i] * ux + CY[i] * uy
        feq[i] = W[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy))
    S = np.diag([0, omega, omega, 0, omega, 0, omega, omega, omega])
    dm = np.tensordot(S @ M, f - feq, 1)
    post = f - np.tensordot(np.linalg.inv(M), dm, 1)
    return np.stack([np.roll(post[i], (CX[i], CY[i]), axis=(1, 2)) for i in range(9)]), M


def check_abd():
    out = {}
    # a: the store acts in place and leaves numbers of the format
    a = []
    for prec in ("bf16", "fp16"):
        for kw in ({"rounding": "sr"}, {"rounding": "rne"}, {"rounding": "sr", "qcorr": 1, "qround": "sr", "qmass": 1}):
            lat = mass.LatQ(dict(spec(prec, arith="fp32"), **kw))
            f0 = lat.f.copy()
            lat.step(1)
            same = bool(np.array_equal(c13._rne_arr(lat.f, _FMT[prec]), lat.f))
            in32 = bool(np.array_equal(lat.f.astype(np.float32).astype(np.float64), lat.f))
            a.append({"prec": prec, **kw, "in_format": same, "changed": bool(not np.array_equal(lat.f, f0)),
                      "n": int(lat.f.size), "also_fp32": in32})
    # the same state after the FP32 step and before the store is not in the format (the store does something)
    lat = mass.LatQ(spec("bf16", arith="fp32"))
    F = lat.f.copy()
    lat.kernel(F, 1, F32, 0, lat.st)
    out["a"] = {"rows": a, "before_store_in_format": float(np.mean(c13._rne_arr(F, _FMT["bf16"]) == F)),
                "pass": all(x["in_format"] and x["changed"] for x in a)}
    # b: the FP32 step against numpy float32
    b = []
    for prec in ("bf16", "fp16"):
        for fl in ({"U0y": 0.08}, {"U0y": 0.0, "U0x": 0.08}):
            lat = mass.LatQ(dict(spec(prec, arith="fp32"), **fl))
            F = lat.f.copy()
            assert np.array_equal(F.astype(np.float32).astype(np.float64), F)
            ref = F.astype(np.float32)
            nst = 3
            ok, dmax = True, 0.0
            for _ in range(nst):
                lat.kernel(F, 1, F32, 0, lat.st)
                ref = step32(ref, lat.sigma)
                ok = ok and np.array_equal(F, ref.astype(np.float64))
                dmax = max(dmax, float(np.abs(F - ref).max()))
            b.append({"prec": prec, **fl, "steps": nst, "bit_equal": bool(ok), "max_abs_diff": dmax, "n": int(F.size)})
    out["b"] = {"rows": b, "pass": all(x["bit_equal"] for x in b)}
    # d: the double-precision kernel against the textbook moment-space MRT, and the moment matrix
    d = []
    for fl in ({"U0y": 0.08}, {"U0y": 0.0, "U0x": 0.08}, {"U0y": 0.0}):
        lat = mass.LatQ(dict(spec("bf16"), **fl), rounding="fp64", init="exact")
        f = W[:, None, None, None] + lat.f / 36.0
        omega = 2.0 - lat.sigma
        scale = float(np.abs(lat.f).max())
        dmax = 0.0
        for _ in range(10):
            lat.step(1)
            f, M = textbook_step(f, omega)
            dmax = max(dmax, float(np.abs(36.0 * (f - W[:, None, None, None]) - lat.f).max()))
        d.append({**fl, "steps": 10, "max_abs_diff": dmax, "relative": dmax / scale})
    rows = bool(np.array_equal(M, vc.MLL))
    norms = bool(np.array_equal((M * M).sum(1), vc.NLL))
    orth = bool(np.array_equal(M @ M.T, np.diag(vc.NLL)))
    out["d"] = {"rows": d, "matrix_rows_equal": rows, "norms_equal": norms, "rows_orthogonal": orth,
                "pass": rows and norms and orth and all(x["relative"] < 1e-11 for x in d)}
    with open(os.path.join(RES, "v15_1_audit_abd.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


C_KEY = {"blk": "M", "prec": "bf16", "ny": 24}


def check_c():
    with gzip.open(os.path.join(RES, "v15_1_mech.jsonl.gz"), "rt", encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    rec = [r for r in recs if all(r["spec"].get(k) == v for k, v in C_KEY.items())
           and abs(r["spec"]["om"] - runs.OB) < 1e-12][0]
    j = rec["spec"]
    t0 = time.time()
    new = runs.one(dict(j, ndt=1.0 / runs.M_MARKS))  # to the first record; the seeds do not depend on ndt
    out = {"key": rec["key"], "steps": new["steps"], "t": [new["t"], rec["t"][:2]], "seconds": time.time() - t0, "q": {}}
    ok = new["t"] == rec["t"][:2]
    for q in ("theta", "dA", "erel", "dM", "dJy", "ehigh", "erho"):
        a, b = np.array(new[q][1], float), np.array(rec[q][1], float)
        same = new[q][1] == rec[q][1]
        out["q"][q] = {"equal_as_recorded": bool(same), "max_abs_diff": float(np.abs(a - b).max()), "n": int(a.size)}
        ok = ok and same
    out["pass"] = bool(ok)
    with open(os.path.join(RES, "v15_1_audit_c.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


def report():
    A = json.load(open(os.path.join(RES, "v15_1_audit_abd.json"), encoding="utf-8"))
    C = json.load(open(os.path.join(RES, "v15_1_audit_c.json"), encoding="utf-8"))
    pf = lambda b: "pass" if b else "**fail**"  # noqa: E731
    o = ["# v15.1: four checks of the comparison arm and of the kernel", "",
         "Generated by `scripts/v15_1_audit.py`. Checks asked for by a code audit, not registered results. The step "
         "kernel is run as plain Python with only the rounding primitives compiled; the committed records were produced "
         "by the compiled kernel. The arm with FP32 arithmetic and a 16-bit store is the *control* of the records and "
         "the *mixed-precision scheme* of the manuscript.", "",
         "| check | what | result | verdict |", "|---|---|---|---|",
         f"| a | after one step of the arm with FP32 arithmetic (6 × 6, 2 replicas; BF16 and FP16; SR store, RtN store, SR "
         f"store with the correction of mass and momentum) every stored population is a number of the 16-bit format | "
         f"{sum(x['in_format'] for x in A['a']['rows'])} of {len(A['a']['rows'])} states; before the store "
         f"{100 * A['a']['before_store_in_format']:.0f} % of the populations are in the format | {pf(A['a']['pass'])} |",
         f"| b | three steps of that arm before the store against an independent numpy float32 implementation of the "
         f"increment-form MRT step (6 × 6, 2 replicas; both formats; flow across the wave and along x) | bit for bit "
         f"equal at {sum(x['bit_equal'] for x in A['b']['rows'])} of {len(A['b']['rows'])}; largest difference "
         f"{max(x['max_abs_diff'] for x in A['b']['rows']):g} | {pf(A['b']['pass'])} |",
         f"| c | block M, BF16 24 × 24, 2 − omega = 0.0501, flow across the wave, 32 replicas, correction of mass and "
         f"momentum, to its first record ({C['steps']} steps): theta, dA, field energy and four more quantities of every "
         f"replica as recorded | " + "; ".join(f"{k} {'equal' if v['equal_as_recorded'] else 'differs by ' + format(v['max_abs_diff'], '.2g')}"
                                                for k, v in C["q"].items()) + f" | {pf(C['pass'])} |",
         f"| d | the double-precision kernel against a moment-space MRT step written from the rows of Lallemand and "
         f"Luo, 10 steps (6 × 6; flow across the wave, along x, at rest) | largest difference relative to the largest "
         f"stored population {max(x['relative'] for x in A['d']['rows']):.1e}; rows of the moment matrix equal: "
         f"{A['d']['matrix_rows_equal']}, norms equal: {A['d']['norms_equal']}, rows orthogonal: "
         f"{A['d']['rows_orthogonal']} | {pf(A['d']['pass'])} |", "",
         f"Check c took {C['seconds'] / 60:.0f} min of one worker (interpreted kernel)."]
    with open(os.path.join(RES, "v15_1_audit.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"abd": check_abd, "c": check_c, "report": report}[sys.argv[1]]()

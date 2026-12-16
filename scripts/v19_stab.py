"""v19: seed-only stability controls of the N x N conditions at 2 - omega <= 0.020 that the text quotes (notes/v19-prereg.md).

    uv run python scripts/v19_stab.py selftest
    uv run python scripts/v19_stab.py estimate
    uv run python scripts/v19_stab.py warm
    uv run python scripts/v19_stab.py run --raw <dir> [--jobs 6]   # -> <dir>/v19_stab.jsonl (+ .mem.log)
    uv run python scripts/v19_stab.py compact --raw <dir>          # -> results/v19_stab.jsonl.gz

Per condition (format, N, 2 - omega, mean flow, U of the quoted run; increment-form MRT, the correction of mass and
momentum) two double-precision lattices with the same rounded constants: the companion from the SR-rounded initial
state of the format (``REPS`` replicas) and one lattice from the exact initial state.  Their difference is the rounding
of the initial state alone, propagated without rounding.  Recorded every decay time / M_MARKS, per replica: ``eout``, the
energy of that difference (sum over nodes of |du|^2) outside the wave mode (u_x at wave vectors (0, +-k)) and outside
the mean (wave vector 0), and ``nf``, the replicas that are not finite.  Runs last one decay time, and ``NDT_LONG``
decay times where U k / (2 - omega) >= 1 (near the stability bound of the scheme).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_runs as base  # noqa: E402  (installs the cached kernels and the lattice class)

import numpy as np  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v19_stab"
SALT = "v19"
REPS = 8  # replicas of the companion (4 on 66 x 66)
NDT_LONG = 3.0
M_MARKS = runs.M_MARKS
RATE64 = 0.8e-6  # s per node, step and replica in double precision (v15.1 block E)
OA = 2.0 - runs.OA  # 0.0203
OC = 0.0100
FLOWS = {"rest": {}, "across": {"U0y": 0.08}, "along": {"U0x": 0.08}}

# the conditions quoted in the text (Sec. IV, Fig. 5(b), abstract, Conclusion, cover letter) at 2 - omega <= 0.020;
# (format, N, 2 - omega, flow, U); 24 x 24 at rest at 0.010 (diverged in v17) is the reference that must fail
CONDITIONS = [
    ("bf16", 24, OA, "rest", 0.08), ("bf16", 24, OA, "across", 0.08), ("bf16", 24, OA, "along", 0.08),
    ("bf16", 24, OA, "across", 0.02),
    ("bf16", 38, OA, "rest", 0.08), ("bf16", 38, OA, "across", 0.08),
    ("bf16", 66, OA, "rest", 0.08), ("bf16", 66, OA, "across", 0.08),
    ("bf16", 24, OC, "across", 0.08), ("bf16", 24, OC, "along", 0.08),
    ("bf16", 38, OC, "rest", 0.08), ("bf16", 38, OC, "across", 0.08),
    ("fp16", 24, OA, "across", 0.08), ("fp16", 38, OA, "rest", 0.08), ("fp16", 38, OA, "across", 0.08),
    ("bf16", 24, OC, "rest", 0.08),  # reference
]


def ukd(n, delta, U):
    return U * 2 * math.pi / n / delta


def spec(prec, n, delta, flow, U, reps=None, salt=SALT):
    reps = reps or (REPS // 2 if n > 38 else REPS)
    ndt = NDT_LONG if ukd(n, delta, U) >= 1.0 else 1.0
    return c13.P("S", "shear", prec, n, n, 2.0 - delta, U, reps, "irb", "bgk", "sr", ne=0.0, salt=salt, delta=delta,
                 ndt=ndt, qcorr=1, qround="sr", qmass=1, **FLOWS[flow])


def specs():
    return [spec(*c) for c in CONDITIONS]


def cost(j):
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    return j["ndt"] / lam * j["nx"] * j["ny"] * (j["reps"] + 1) * RATE64


def estimate(js=None):
    js = js or specs()
    for j in js:
        print(f"{j['prec']} {j['ny']} 2-w {j['delta']:.4f} U0 ({j.get('U0x', 0)}, {j.get('U0y', 0)}) U {j['U']} "
              f"Uk/(2-w) {ukd(j['ny'], j['delta'], j['U']):.2f} ndt {j['ndt']}: {cost(j) / 3600:.3f} core-h")
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.2f} core-h (at {RATE64 * 1e6:.1f} us per node, step "
          f"and replica)")


def eout(fa, fb):
    """Energy of u(a) - u(b) per replica outside the wave mode and the mean (b may have one replica)."""
    _, _, _, ua, va = h.fields(fa)
    _, _, _, ub, vb = h.fields(fb)
    Fx, Fy = np.fft.fft2(ua - ub), np.fft.fft2(va - vb)
    n = ua.shape[-1] * ua.shape[-2]
    p = (np.abs(Fx) ** 2 + np.abs(Fy) ** 2) / n  # Parseval: sum over k of p = sum over nodes of |du|^2
    tot = p.sum((-2, -1))
    out = tot - p[:, 0, 0] - (np.abs(Fx[:, 0, 1]) ** 2 + np.abs(Fx[:, 0, -1]) ** 2) / n
    return out


def one(j):
    t0 = time.time()
    a = runs.Lat16(j)
    b = a.companion()
    x = runs.Lat16(dict(j, reps=1), rounding="fp64", init="exact")
    e = a.companion()
    e.f, e.g = x.f.copy(), np.empty_like(x.f)
    del a, x
    T = 1.0 / b.lam
    marks = [int(round(i * T / M_MARKS)) for i in range(int(round(j["ndt"] * M_MARKS)) + 1)]
    rec = {"t": [], "eout": [], "nf": []}
    for mk in marks:
        for lat in (b, e):
            lat.step(mk - lat.t)
        with np.errstate(all="ignore"):
            v = eout(b.f, e.f)
        rec["t"].append(mk)
        rec["eout"].append(runs._f(v, 8))
        rec["nf"].append(int((~np.isfinite(b.f).all(axis=(0, 2, 3))).sum()) + int(not np.isfinite(e.f).all()))
        if rec["nf"][-1] >= b.f.shape[1]:
            break
    return {"key": c13.jkey(j), "spec": j, "steps": b.t, "T": T, "sigma": b.sigma, "seconds": time.time() - t0, **rec}


def selftest():
    """(1) The exact lattice has the constants of the companion and the exact start; (2) the difference is the initial
    rounding (non-zero, of order the unit roundoff squared in energy); (3) a run returns finite records."""
    j = spec("bf16", 12, OA, "across", 0.08, reps=2, salt="s19")
    a = runs.Lat16(j)
    b = a.companion()
    x = runs.Lat16(dict(j, reps=1), rounding="fp64", init="exact")
    assert b.sigma == a.sigma and abs(b.sigma - j["delta"]) > 0, (b.sigma, j["delta"])
    v = eout(b.f, x.f)
    assert (v > 0).all() and (v < 1e-3).all(), v
    r = one(dict(j, ndt=0.1))
    assert all(y is not None for y in r["eout"][-1]) and r["nf"][-1] == 0
    print(f"selftest ok (initial eout {v.mean():.2e}, after 0.1 decay time {np.mean(r['eout'][-1]):.2e})", flush=True)


def warm():
    base.warm()
    one(dict(spec("bf16", 4, OA, "rest", 0.08, reps=1, salt="w"), ndt=0.002))


def run(js, raw, njobs, name=NAME):
    import threading
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        warm()
        runs._run(one, js, path, njobs, "v19", cost)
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
    ap.add_argument("cmd", choices=("selftest", "estimate", "warm", "run", "compact"))
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate()
    elif a.cmd == "warm":
        warm()
    elif a.cmd == "run":
        run(specs(), a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()

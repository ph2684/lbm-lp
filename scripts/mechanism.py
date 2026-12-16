"""Direct test of the RNE stagnation mechanism of the shear wave.

    uv run python scripts/mechanism.py [--jobs 4] [--out results]

For each configuration the x-invariant shear wave (one column) runs for 4
fp64 e-folds; then, over ``W`` further steps, every step is also taken in
fp64 from the same stored state.  Measured:

* ``realised`` (per replica, over one e-fold): sum of the amplitude change of the low-precision step over the
  sum of the fp64 step's change from the same states (1: the decay goes on at
  the exact rate; 0: every step's decrement is lost);
* ``dj/ulp``: median over nodes of |Delta j_x| of the fp64 step (the momentum
  the step should move) over the ulp of the largest population at the node;
* ``unch1``, ``unch2``: fraction of populations equal to their value 1 and 2
  steps earlier (exact fixed point: 1; period-2 orbit: unch2 = 1);
* ``period``: exact recurrence of the whole state within ``REC`` steps
  (``None``: none found).

Writes ``<out>/mechanism.{md,json}``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import CX, D2Q9, Config  # noqa: E402
from lbmlp.fast import Fast  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.precision import get_format  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

W, REC, REPS = 2000, 20000, 8


def configs():
    out = []
    for prec in ("fp16", "bf16"):
        for n, om in ((16, 1.9), (32, 1.9), (32, 1.99), (64, 1.9)):
            for v in ("plain", "accum", "accum-mom-sr", "mom-sr", "linear", "sr"):
                out.append((prec, n, om, v))
    return out


def work(c):
    prec, n, om, v = c
    seed = zlib.crc32(repr(c).encode())
    cfg = Config(prec, True, "sigma", "int36", 0, "sr" if v == "sr" else "rne", seed=seed,
                 accum="fp32" if v.startswith("accum") else None)
    nu = nu_of_omega(om)
    case = Case("shear", n, 0.01, nx=1)
    rho, ux, uy, modes = case.fields(1)
    big = [np.broadcast_to(x, (REPS,) + x.shape[1:]) for x in (rho, ux, uy)]
    s = D2Q9(cfg, nu, *big)
    exact = D2Q9(Config("fp64"), nu, rho, ux, uy)
    if v == "linear":
        s.c45 = s.c15 = s.ar.const(0)
    s.f = dither(np.broadcast_to(exact.f, (9, REPS) + exact.f.shape[2:]), prec, seed).astype(s.ar.dtype)
    fast = Fast(s, moment_rounding="sr" if v.endswith("mom-sr") else None)
    lam = nu * case.k**2
    fast.step(math.ceil(4 / lam))
    ref = D2Q9(Config("fp64"), nu, *big)
    if v == "linear":
        ref.c45 = ref.c15 = 0.0
    rf = Fast(ref)
    eps = get_format(prec).eps
    d_lp, d_64, dj, u1, u2 = 0.0, 0.0, [], [], []
    hist = [fast.f.copy()]
    a0 = amplitude(s, modes)
    amp_ratio = float(np.mean(a0) / (0.01 * math.exp(-lam * s.t)))
    for _ in range(max(W, math.ceil(1 / lam))):
        rf.f[...] = fast.f
        rf.step(1)
        jx64 = np.tensordot(CX, rf.f, axes=1)
        jx0 = np.tensordot(CX, fast.f, axes=1)
        top = np.abs(fast.f).max(axis=0)
        ulp = 2 * eps * np.maximum(top, 1e-300)
        dj.append(np.median(np.abs(jx64 - jx0) / ulp))
        a_ex = amplitude(ref, modes)  # ref.f follows rf after every step
        fast.step(1)
        a1 = amplitude(s, modes)
        d_lp = d_lp + (a1 - a0)
        d_64 = d_64 + (a_ex - a0)
        a0 = a1
        hist.append(fast.f.copy())
        u1.append(float(np.mean(hist[-1] == hist[-2])))
        if len(hist) > 2:
            u2.append(float(np.mean(hist[-1] == hist[-3])))
            hist.pop(0)
    seen, period = {}, None
    for t in range(REC):
        h = fast.f[:, 0].tobytes()  # replica 0
        if h in seen:
            period = (seen[h], t - seen[h])
            break
        seen[h] = t
        fast.step(1)
    real = d_lp / d_64  # per replica
    return {"prec": prec, "n": n, "omega": om, "variant": v, "eps_lam": eps / lam, "realised": float(real.mean()),
            "realised_se": float(real.std(ddof=1) / math.sqrt(len(real))),
            "dj_ulp": float(np.median(dj)), "unch1": float(np.mean(u1)), "unch2": float(np.mean(u2)),
            "period": period, "amp_ratio": amp_ratio}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(work, configs()))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "mechanism.json"), "w") as f:
        json.dump(rows, f, indent=1)
    L = ["# RNE stagnation mechanism (scripts/mechanism.py)\n",
         f"Shear wave, one column, sigma, int36, {REPS} dithered replicas, after 4 fp64 e-folds; diagnostics over "
         f"max({W}, 1 / lambda) steps (one e-fold), each step also taken in fp64 from the same stored state.  realised = sum dA(low precision) / "
         "sum dA(fp64 step) per replica (mean +- s.e.); dj/ulp = median |dj_x| of the fp64 step / ulp of the largest population at the node; "
         "unch1 / unch2 = fraction of populations equal to their value 1 / 2 steps earlier; period = exact "
         f"recurrence of replica 0 within {REC} steps (first, period); A / A_64 at the start of the diagnostics.\n",
         "| prec | N | omega | eps/lam | variant | realised | s.e. | dj/ulp | unch1 | unch2 | period | A / A_64 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['prec']} | {r['n']} | {r['omega']} | {r['eps_lam']:.3g} | {r['variant']} | {r['realised']:+.3f} | {r['realised_se']:.3f} "
                 f"| {r['dj_ulp']:.3g} | {r['unch1']:.3f} | {r['unch2']:.3f} | {r['period'] or '-'} "
                 f"| {r['amp_ratio']:.3g} |")
    with open(os.path.join(args.out, "mechanism.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""Statistical equivalence of stochastic rounding in the numpy reference and the compiled kernel.

    uv run python scripts/sr_equiv.py [--jobs 4] [--out results]

With RNE the compiled kernel (``lbmlp.fast``) is bit-identical to the numpy
solver (``tests/test_fast.py``).  With SR the two draw different random
streams, so they can only agree in distribution.  For each configuration both
kernels run ``REPS`` independent replicas of the same flow; the per-replica
observable is compared by Welch's t (z), the two-sample Kolmogorov-Smirnov
test (asymptotic p) and the ratio of standard deviations.

Observables: shear wave (N = 16, one column, U = 0.01) decay rate fitted over
one decay time; force-driven Poiseuille (H = 16, from rest, 12 diffusion
times) mean velocity averaged over the last 2 diffusion times.

Writes ``<out>/sr_equiv.{md,json}``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.fast import Fast  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.poiseuille import diffusion_time, force_for  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402

REPS = 64
CHUNK = 16


def configs():
    out = []
    for prec in ("fp16", "bf16"):
        for relax in ("sigma", "omega"):
            for om in (1.5, 1.9, 1.99):
                out.append(("shear", om, Config(prec, True, relax, "int36", rounding="sr")))
        out.append(("shear", 1.9, Config(prec, True, "sigma", "rounded", rounding="sr")))
        out.append(("shear", 1.9, Config(prec, True, "sigma", "int36", rounding="sr", accum="fp32")))
        out.append(("shear", 1.99, Config("fp64", True, "sigma", "int36", storage=prec, store_rounding="sr")))
        for om in (1.5, 1.9):
            out.append(("poiseuille", om, Config(prec, True, "sigma", "int36", rounding="sr")))
    out.append(("shear", 1.9, Config("fp32", True, "sigma", "rounded", rounding="sr")))
    return out


def work(job):
    flow, om, cfg, compiled, seed = job
    cfg = replace(cfg, seed=seed)
    nu = nu_of_omega(om)
    if flow == "shear":
        case = Case("shear", 16, 0.01, nx=1)
        rho, ux, uy, modes = case.fields(1)
        s = D2Q9(cfg, nu, *(np.broadcast_to(v, (CHUNK,) + v.shape[1:]) for v in (rho, ux, uy)))
        steps = math.ceil(1.0 / (nu * case.k**2))
        step = Fast(s).step if compiled else s.step
        every = max(1, steps // 50)
        ts, amps = [0], [amplitude(s, modes)]
        while s.t < steps:
            step(min(every, steps - s.t))
            ts.append(s.t)
            amps.append(amplitude(s, modes))
        t, a = np.array(ts, dtype=float), np.array(amps)
        sel = t >= 0.2 * steps
        return [float(-np.polyfit(t[sel], np.log(a[sel, r]), 1)[0]) for r in range(CHUNK)]
    H = 16
    z = np.zeros((CHUNK, 1, H))
    s = D2Q9(cfg, nu, z + 1, z, z, force=force_for(H, nu, 0.01), walls=True)
    td = diffusion_time(H, nu)
    step = Fast(s).step if compiled else s.step
    step(math.ceil(10 * td))
    qs = []
    every = max(1, math.ceil(td / 20))
    while s.t < 12 * td:
        step(every)
        qs.append(s.macroscopic()[1].mean(axis=(-2, -1)))
    return np.mean(qs, axis=0).tolist()


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                            - np.searchsorted(b, grid, side="right") / len(b))))
    ne = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(max(p, 0.0), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    cs = configs()
    js = [(f, om, c, comp, 1000 * comp + k) for f, om, c in cs for comp in (False, True) for k in range(REPS // CHUNK)]
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(work, js))
    rows = []
    for i, (f, om, c) in enumerate(cs):
        per = REPS // CHUNK
        base = 2 * per * i
        a = np.concatenate(res[base:base + per])
        b = np.concatenate(res[base + per:base + 2 * per])
        z = (b.mean() - a.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        d, p = ks(a, b)
        rows.append({"flow": f, "omega": om, "label": c.label(), "numpy_mean": float(a.mean()),
                     "compiled_mean": float(b.mean()), "numpy_sd": float(a.std(ddof=1)),
                     "compiled_sd": float(b.std(ddof=1)), "z": float(z), "ks_d": d, "ks_p": p, "reps": len(a)})
    chi2 = sum(r["z"] ** 2 for r in rows)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sr_equiv.json"), "w") as f:
        json.dump({"rows": rows, "chi2": chi2, "dof": len(rows)}, f, indent=1)
    L = ["# SR: numpy reference vs compiled kernel (scripts/sr_equiv.py)\n",
         f"{REPS} independent replicas per kernel and configuration.  Observable: shear-wave decay rate "
         "(N = 16, one decay time) or Poiseuille mean velocity (H = 16, last 2 of 12 diffusion times).  "
         "z: Welch; KS: two-sample Kolmogorov-Smirnov (asymptotic p); sd ratio = compiled / numpy.\n",
         f"Pooled: chi^2 = {chi2:.1f} for {len(rows)} dof; min KS p = {min(r['ks_p'] for r in rows):.2g} "
         f"(Bonferroni threshold 0.05 / {len(rows)} = {0.05 / len(rows):.2g}).\n",
         "| flow | omega | run | numpy mean | compiled mean | rel. diff | z | sd ratio | KS D | KS p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['flow']} | {r['omega']} | {r['label']} | {r['numpy_mean']:.6e} | {r['compiled_mean']:.6e} "
                 f"| {r['compiled_mean'] / r['numpy_mean'] - 1:+.1e} | {r['z']:+.2f} "
                 f"| {r['compiled_sd'] / r['numpy_sd']:.2f} | {r['ks_d']:.3f} | {r['ks_p']:.2f} |")
    with open(os.path.join(args.out, "sr_equiv.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

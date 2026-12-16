"""Minimal two-population model of the LBM stall: slow mode + sign-flipping ghost.

    uv run python scripts/theory_scalar.py

Two stored numbers p1, p2 = s +- G (one format, RNE), s the slow ("hydrodynamic")
part, G the ghost.  One step, exact then rounded once per population:

    s' = (1 - delta) s,   G' = -(1 - sigma) G + kappa xi s eps_u,   p1,2' = rnd(s' +- G')

xi ~ N(0, 1) i.i.d. models the rounding kicks the u^2 terms give the LBM ghost
(kappa = 0: no kicks, as the linear equilibrium).  delta = chi eps_u.  Variants:

* ``closed``: kicks only, the ghost amplitude is whatever the OU balance gives
  (D = kappa' / sqrt(sigma (2 - sigma)) ulp, kappa' = kappa / 2 per ulp);
* ``static``: G' = -G (sigma = 0, no kicks) with a fixed random amplitude per
  replica, uniform in [0, 2 D] ulp -- a frozen two-point dither.

beta = fitted rate of s over [0.2, 1] e-folds / -ln(1 - delta) - 1, mean of 512
replicas with s0 uniform in a binade.  Output: results/theory_scalar.json / .md.
"""
from __future__ import annotations

import json
import math

import numpy as np

from lbmlp.precision import get_format, round_nearest

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}


def run(prec, chi, sigma, kappa, static_D=None, reps=512, seed=0):
    fmt = get_format(prec)
    eps = EPS[prec]
    delta = chi * eps
    rng = np.random.default_rng(seed)
    s0 = 2.0 ** rng.random(reps)  # one binade of starting values
    if static_D is not None:
        G = rng.random(reps) * 2 * static_D * 2 * eps * s0
    else:
        G = np.zeros(reps)
    p1 = round_nearest(s0 + G, fmt).astype(np.float64)
    p2 = round_nearest(s0 - G, fmt).astype(np.float64)
    lam = -math.log1p(-delta)
    steps = math.ceil(1.0 / lam)
    t0 = math.ceil(0.2 / lam)
    every = max(1, (steps - t0) // 200)
    ts, ss, gs = [], [], []
    for t in range(1, steps + 1):
        s = 0.5 * (p1 + p2)
        g = 0.5 * (p1 - p2)
        s = (1 - delta) * s
        if static_D is not None:
            g = -g
        else:
            g = -(1 - sigma) * g + kappa * eps * s * rng.standard_normal(reps)
        p1 = round_nearest(s + g, fmt).astype(np.float64)
        p2 = round_nearest(s - g, fmt).astype(np.float64)
        if t >= t0 and (t - t0) % every == 0:
            ts.append(t)
            ss.append(0.5 * (p1 + p2))
            gs.append(np.abs(0.5 * (p1 - p2)) / (2 * eps * 0.5 * (p1 + p2)))
    ts, ss = np.array(ts, float), np.array(ss)
    rates = -np.polyfit(ts, np.log(ss), 1)[0]
    b = rates / lam - 1
    g_rms = float(np.sqrt(np.mean(np.array(gs) ** 2)))
    return {"prec": prec, "chi": chi, "sigma": sigma, "kappa": kappa, "static_D": static_D,
            "beta": float(b.mean()), "se": float(b.std(ddof=1) / math.sqrt(reps)), "g": g_rms}


def main():
    rows = []
    for prec in ("fp16", "bf16"):
        for chi in (0.1, 0.2, 0.5, 1.0, 2.0):
            for sigma in (0.02, 0.1, 0.5):
                for kappa in (0.0, 0.5, 1.0, 2.0):
                    rows.append(run(prec, chi, sigma, kappa))
            for D in (0.5, 1, 2, 4, 8):
                rows.append(run(prec, chi, 0.0, 0.0, static_D=D))
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    json.dump(rows, open("results/theory_scalar.json", "w"), indent=1)


if __name__ == "__main__":
    main()

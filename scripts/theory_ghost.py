"""Ghost (non-hydrodynamic, eigenvalue ~ 1 - omega) amplitude in the RNE shear wave.

    uv run python scripts/theory_ghost.py

One column, sigma form, int36, DDF shifting, every op RNE (lbmlp.fast), dithered
initial state as scripts/second_var_runs.py.  Over lambda_64 t in [0.2, 1] the
x-momentum moments per lattice level, a_c = sum_{c_iy = c} c_ix G_i, give
J = a_0 + a_+ + a_-, Pi = a_+ - a_-, Q = a_+ + a_- - J/3.  Their fp64 values are
quasi-steady (slaved to J); a ghost flips sign every step, so the ghost
amplitude is half the step-to-step difference.  Reported in units of the ulp
of the diagonal populations at the crest, ulp_d = 2 eps max|J| / 12.
"""
from __future__ import annotations

import json
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from second_var_runs import EPS, build, job, key, lam0  # noqa: E402

from lbmlp.fast import Fast  # noqa: E402


def levels(f):
    G = f[:, :, 0, :]  # (9, R, ny)
    a0 = G[1] - G[3]
    ap = G[5] - G[6]
    am = G[8] - G[7]
    J = a0 + ap + am
    return J, ap - am, ap + am - J / 3


def ghost(prec, n, nu, U=0.01, reps=8, nsamp=400):
    j = job("G", "shear", prec, n, nu, U=U, reps=reps)
    s, modes = build(j, zlib.crc32(key(j).encode()))
    fast = Fast(s)
    lam = lam0(j)
    t0, t1 = math.ceil(0.2 / lam), math.ceil(1.0 / lam)
    fast.step(t0)
    every = max(1, (t1 - t0) // nsamp)
    gP, gQ, dJ = [], [], []
    while s.t < t1:
        J0, P0, Q0 = levels(fast.f)
        fast.step(1)
        J1, P1, Q1 = levels(fast.f)
        ulp = 2 * EPS[prec] * np.abs(J1).max() / 12  # diagonal populations ~ J / 12 at the crest
        gP.append(np.sqrt(np.mean(((P1 - P0) / 2) ** 2)) / ulp)
        gQ.append(np.sqrt(np.mean(((Q1 - Q0) / 2) ** 2)) / ulp)
        dJ.append(np.sqrt(np.mean((J1 - J0) ** 2)) / ulp)
        fast.step(max(0, min(every - 1, t1 - s.t)))
    sigma = 2 - 1 / (3 * nu + 0.5)
    return {"prec": prec, "n": n, "nu": nu, "sigma": sigma, "chi": lam / EPS[prec],
            "gP": float(np.median(gP)), "gQ": float(np.median(gQ)), "dJ": float(np.median(dJ))}


if __name__ == "__main__":
    rows = []
    for prec in ("fp16", "bf16"):
        for n in (16, 32, 64):
            for om in (1.5, 1.8, 1.9, 1.95, 1.98, 1.99):
                nu = (1 / om - 0.5) / 3
                r = ghost(prec, n, nu)
                r["pred"] = 1 / math.sqrt(2 * r["sigma"])
                rows.append(r)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/theory_ghost.json", "w"), indent=1)

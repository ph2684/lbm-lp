"""Smoke of blocks S, T, B before their registration (not part of the design): the code paths, rates, finiteness.

No design condition is run.  N x N = 16 x 16 (BF16, chi 0.03, 2 - omega 0.0091, U = 0.02, U k / (2 - omega) = 0.87),
4 replicas, 0.3 decay time: FP32 arithmetic with the SR and the RtN store, each without and with the total-momentum
correction every step; the SR store with a background cross-flow U0y = 0.02.  1 x 20 (BF16, chi 0.2, U = 0.01),
4 replicas, 0.3 decay time: all-16-bit RtN and FP32 arithmetic with the RtN store.  fp64 against the analytic wave on
1 x 20 without and with U0y = 0.02.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import v14_highomega as h  # noqa: E402
import v13_counter as c13  # noqa: E402


def rms(x):
    return float(np.sqrt(np.nanmean(np.array([np.nan if v is None else v for v in x], float) ** 2)))


def row(j):
    r = h.m_one(j)
    s = r["spec"]
    out = {k: s.get(k) for k in ("prec", "nx", "ny", "U", "coll", "rates", "rounding", "arith", "qcorr", "U0y")}
    out |= {"us_per_node_step_rep": 1e6 * r["seconds"] / (r["steps"] * s["nx"] * s["ny"] * s["reps"]),
            "nf": r["nf"][-1], "nf_b": r["nf_b"][-1], "theta_rms": rms(r["theta"][-1]), "dJy_rms": rms(r["dJy"][-1]),
            "dA_mean": float(np.nanmean(np.array(r["dA"][-1], float))), "erel_rms": rms(np.sqrt(r["erel"][-1])),
            "tb": r["tb"][-1], "ab": r["ab"][-1]}
    print(json.dumps(out), flush=True)


def main():
    h._warm()
    om = c13.om_for(0.03, 16, "bf16")

    def P(nx, ny, om, U, coll, rnd, **kw):
        return c13.P("MS", "shear", "bf16", nx, ny, om, U, 4, coll, "bgk", rnd, ne=0.0, salt="msmoke", delta=2 - om,
                     ndt=0.3, **kw)

    for rnd in ("sr", "rne"):
        row(P(16, 16, om, 0.02, "std", rnd, arith="fp32"))
        row(P(16, 16, om, 0.02, "std", rnd, arith="fp32", qcorr=1, qround=rnd))
    row(P(16, 16, om, 0.02, "std", "sr", arith="fp32", U0y=0.02))
    oc = c13.om_for(0.2, 20, "bf16")
    row(P(1, 20, oc, 0.01, "std", "rne"))
    row(P(1, 20, oc, 0.01, "std", "rne", arith="fp32"))
    for u0 in (0.0, 0.02):
        j = c13.P("BT", "shear", "bf16", 1, 20, oc, 0.01, 1, "std", "bgk", "rne", ne=0.0, salt="msmoke",
                  **({"U0y": u0} if u0 else {}))
        r = h.trunc_one(j)
        print(json.dumps({"trunc": True, "ny": 20, "U0y": u0, "theta": r["theta"][-1], "dA": r["dA"][-1],
                          "s": r["seconds"]}), flush=True)


if __name__ == "__main__":
    main()

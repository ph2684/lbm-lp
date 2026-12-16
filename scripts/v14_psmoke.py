"""Smoke of block P before its registration (not part of the design): rates, stability of the 2 - omega = 2e-3 cell.

16 x 16 (BF16, chi 0.03, 2 - omega 0.0091; not a design cell), 4 replicas, 0.3 decay time: 16-bit SR BGK and the P arms,
at U = 0.08 (U k / (2 - omega) = 3.5: beyond the fp64 stability boundary, every arm blows up) and U = 0.02 (0.87).
P-RtN rows show finiteness and rate only (its modulus error is registered before it is looked at).
The 2e-3 cell (FP16 24 x 24, U = 0.01), 4 replicas, 0.2 decay time: finiteness and rate only.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import v14_highomega as h  # noqa: E402
import v13_counter as c13  # noqa: E402


def row(j, show):
    r = h.p_one(j)
    s = r["spec"]
    out = {k: s.get(k) for k in ("prec", "ny", "U", "delta", "coll", "rates", "rounding", "arith")}
    out["us_per_node_step_rep"] = 1e6 * r["seconds"] / (r["steps"] * s["nx"] * s["ny"] * s["reps"])
    out["nf"] = r["nf"]
    if show and s["rounding"] == "sr":
        th = np.array([np.nan if v is None else v for v in r["theta"]])
        dA = np.array([np.nan if v is None else v for v in r["dA"]])
        out |= {"theta_rms": float(np.sqrt(np.nanmean(th**2))), "dA_mean": float(np.nanmean(dA))}
        if "pred_traj" in r:
            out |= {"pred_traj": r["pred_traj"], "pred_once": r["pred_once"], "pred_floor": r["pred_floor"],
                    "D0_over_floor": r["D"][0]["D_once"] / r["D"][0]["floor_y"]}
    print(json.dumps(out), flush=True)


def main():
    h._warm()
    t0 = time.time()
    om = c13.om_for(0.03, 16, "bf16")
    for U in (0.08, 0.02):
        for coll, rates, rnd, ar in (("std", "bgk", "sr", None), ("std", "bgk", "sr", "fp32"), ("std", "bgk", "rne", "fp32"),
                                     ("irb", "bgk", "sr", "fp32"), ("std", "l4", "sr", "fp32")):
            kw = {"arith": ar} if ar else {}
            row(c13.P("PS", "shear", "bf16", 16, 16, om, U, 4, coll, rates, rnd, ne=0.0, salt="psmoke", frac=0.3,
                      delta=2 - om, **kw), True)
    prec, n, om, U, _ = h.P_E
    for ar in (None, "fp32"):
        kw = {"arith": ar} if ar else {}
        row(c13.P("PS", "shear", prec, n, n, om, U, 4, "std", "bgk", "sr", ne=0.0, salt="psmoke", frac=0.2,
                  delta=2 - om, **kw), False)
    print("seconds", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

"""Smoke of block V before its registration (not part of the design): code paths, rates, and the stability of the
fp64 scheme at the 2 - omega = 0.0020 conditions of part d.

16 x 16 (BF16, chi 0.03, 2 - omega 0.0091, U = 0.02; not a design condition), 4 replicas, 0.3 decay time: all-16-bit
RtN with increment-form MRT (per-replica shift of the wave), at rest and with U0y = 0.02; all-16-bit SR increment-form
MRT with the correction.  The single-step sampler ``vc_one`` on the same lattice (all-16-bit irb, control BGK).
fp64 only, from the dither, at the four conditions of part d, one decay time: finiteness, the energy in parts that
depend on x relative to the wave.  No 16-bit run of a design condition is made here.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import v14_highomega as h  # noqa: E402
import v13_counter as c13  # noqa: E402


def row(j):
    r = h.m_one(j)
    s = r["spec"]
    out = {k: s.get(k) for k in ("prec", "ny", "U", "coll", "rounding", "arith", "qcorr", "U0y", "ysh")}
    th, dA = np.array(r["theta"][-1], float), np.array(r["dA"][-1], float)
    out |= {"us_per_node_step_rep": 1e6 * r["seconds"] / (r["steps"] * s["nx"] * s["ny"] * s["reps"]),
            "nf": r["nf"][-1], "theta_mean": float(th.mean()), "theta_sd": float(th.std()),
            "dA_mean": float(dA.mean()), "dA_sd": float(dA.std()), "dJy_mean": float(np.mean(r["dJy"][-1]))}
    print(json.dumps(out), flush=True)


def main():
    h._warm()
    om = c13.om_for(0.03, 16, "bf16")

    def P(coll, rnd, reps=4, **kw):
        return c13.P("VS", "shear", "bf16", 16, 16, om, 0.02, reps, coll, "bgk", rnd, ne=0.0, salt="vsmoke",
                     delta=2 - om, ndt=0.3, **kw)

    row(P("irb", "rne", ysh=1))
    row(P("irb", "rne", ysh=1, U0y=0.02))
    row(P("irb", "sr", qcorr=1, qround="sr"))
    for coll, arith in (("irb", None), ("std", "fp32")):
        r = h.vc_one(P(coll, "sr", 8, **({"arith": arith} if arith else {})))
        print(json.dumps({"kicks": coll, "arith": arith, "rows": r["rows"], "s": r["seconds"]}), flush=True)
    for prec, n, U, _ in h.V_D:
        j = c13.P("VS", "shear", prec, n, n, h.V_OMD, U, 2, "std", "bgk", "sr", ne=0.0, salt="vsmoke",
                  delta=2 - h.V_OMD)
        b = h.HWLat(j).companion()
        b.step(int(round(1.0 / b.lam)))
        m, jx, jy, u, v = h.fields(b.f)
        c = h._wave(b, u)
        e2d = ((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2).mean((-2, -1)) / (abs(c) ** 2 / 2)
        print(json.dumps({"fp64": True, "prec": prec, "n": n, "U": U, "steps": b.t,
                          "finite": bool(np.isfinite(b.f).all()), "E2D_over_wave": float(np.max(e2d))}), flush=True)


if __name__ == "__main__":
    main()

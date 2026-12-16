"""Smoke of block U before its registration (not part of the design): code paths, rates, and the stability of the
fp64 scheme with a mean flow on the lattices of the design.

16 x 16 (BF16, chi 0.03, 2 - omega 0.0091, U = 0.02; not a design condition), 4 replicas, 0.3 decay time, FP32
arithmetic: the RtN store with the per-replica shift of the wave, without and with a flow along x (U0x = 0.02), and
with the correction; the SR store with U0x = 0.02.
fp64 only, from the BF16 / FP16 dither, on the design lattices with each mean flow, one decay time: finiteness, the
energy in parts that depend on x relative to the wave, and the modulus against the analytic wave.  No 16-bit run of a
design condition is made here.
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
    out = {k: s.get(k) for k in ("prec", "nx", "ny", "U", "coll", "rounding", "arith", "qcorr", "U0x", "U0y", "ysh")}
    th = np.array(r["theta"][-1], float)
    out |= {"us_per_node_step_rep": 1e6 * r["seconds"] / (r["steps"] * s["nx"] * s["ny"] * s["reps"]),
            "nf": r["nf"][-1], "theta_mean": float(th.mean()), "theta_sd": float(th.std()),
            "dJx_mean": float(np.mean(r["dJx"][-1])), "dJy_mean": float(np.mean(r["dJy"][-1])),
            "dJy_rms": rms(r["dJy"][-1])}
    print(json.dumps(out), flush=True)


def stab(prec, n, om, fl):
    kw = ({"U0x": fl[0]} if fl[0] else {}) | ({"U0y": fl[1]} if fl[1] else {})
    j = c13.P("US", "shear", prec, n, n, om, 0.08, 2, "std", "bgk", "sr", ne=0.0, salt="usmoke", delta=2 - om, **kw)
    b = h.HWLat(j).companion()
    T = int(round(1.0 / b.lam))
    c0 = h._wave(b, h.fields(b.f)[3])
    b.step(T)
    m, jx, jy, u, v = h.fields(b.f)
    c = h._wave(b, u)
    e2d = ((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2).mean((-2, -1)) / (abs(c) ** 2 / 2)
    nu_s = b.sigma / (6.0 * (2.0 - b.sigma))
    print(json.dumps({"fp64": True, "prec": prec, "n": n, "flow": fl, "finite": bool(np.isfinite(b.f).all()),
                      "E2D_over_wave": float(np.max(e2d)),
                      "modulus_vs_analytic": float(np.mean(abs(c) / (abs(c0) * np.exp(-nu_s * b.k**2 * T)) - 1))}),
          flush=True)


def main():
    h._warm()
    om = c13.om_for(0.03, 16, "bf16")

    def P(rnd, **kw):
        return c13.P("US", "shear", "bf16", 16, 16, om, 0.02, 4, "std", "bgk", rnd, ne=0.0, salt="usmoke",
                     delta=2 - om, ndt=0.3, arith="fp32", **kw)

    row(P("rne", ysh=1))
    row(P("rne", ysh=1, U0x=0.02))
    row(P("rne", ysh=1, U0x=0.02, qcorr=1, qround="rne"))
    row(P("sr", U0x=0.02))
    for prec, n, om_ in h.u_conds():
        for fl in h.U_FLOWS[1:]:
            stab(prec, n, om_, fl)


if __name__ == "__main__":
    main()

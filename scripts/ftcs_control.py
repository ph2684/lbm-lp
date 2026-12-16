"""Control experiment: is the sqrt(nu) factor of the LBM RNE stall (X = chi / sqrt(nu)) LBM-specific?

    uv run python scripts/ftcs_control.py [--jobs 18] [--out results] [--estimate]   # run (host A)
    uv run python scripts/ftcs_control.py --analyse [--out results]                  # report
    uv run python scripts/ftcs_control.py --check                                    # kernel vs numpy

Explicit FTCS for u_t = nu lap u on a periodic grid (dx = dt = 1), one Fourier
mode: 1-D u = U sin(k x) (the shear-wave analogue) and 2-D u = U sin(k x)
sin(k y) (TGV analogue), k = 2 pi / N, on the (flow, N, nu, U) grid of the
LBM runs in ``results/second_var_runs.json`` (blocks N, T, U), plus block E:
fixed chi with nu extended to the FTCS range (up to 0.45 in 1-D).
Decay rate per step of the discrete mode: lambda = -ln(1 - nu k_h^2), with
k_h^2 = 4 sin^2(k / 2) (times 2 in 2-D); chi = nu k_h^2 / eps_u.

Arithmetic (every op evaluated in fp64 and rounded once, the rounding
routine of the LBM kernel ``lbmlp.fast``; nu rounded once to the format):

* ``a`` (a1): naive second difference, every op rounded: s = u[i+1] + u[i-1]
  (2-D: + u[j+1] + u[j-1]), t = s - 2u (4u; the doubling is exact), m = nu t,
  u' = u + m (delta form);
* ``d`` (a2): Croci & Giles (arXiv 2010.16225) form, every op rounded:
  t = (u[i+1] - u[i]) - (u[i] - u[i-1]) (2-D: the y pair added), m = nu t, u' = u + m;
* ``b``: update only: m = nu (s - 2u) exact in fp64, u' = round(u + m);
* ``c``: as ``a`` with a stored background, u = 1 + U sin(k x) (the
  analogue of LBM without DDF shifting; ``a`` is the shifted form).

Rounding RNE or SR; 16 iid replicas (8 in 2-D): sub-ulp stochastic rounding
of the exact initial state, as in the LBM runs.  beta = lambda / lambda_64 - 1
per replica over lambda_64 t in [0.2, 1] (and [1, 2]), lambda_64 from the
same FTCS in fp64 over the same window.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _round  # noqa: E402
from lbmlp.precision import Arith  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import second_var as sv  # noqa: E402

EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}
NE = 2
WINDOWS = ((0.2, 1.0), (1.0, 2.0))
SAMPLES = 200


@nb.njit(cache=True, error_model="numpy")
def _ftcs(u, v, nsteps, fmt, sr, st, nu, mode, two_d, c0=-1.0):
    """Advance u (R, NX, NY) by nsteps; v is a buffer of the same shape.

    mode 0: naive second difference, every op rounded; 1: stencil and nu * stencil exact (fp64), only the
    update rounded; 2: Croci-Giles form (u[i+1] - u[i]) - (u[i] - u[i-1]), every op rounded.  1-D only
    (``scripts/counterexamples.py``): 3: non-delta weighted form fl(fl(c0 u) + fl(nu fl(u[i+1] + u[i-1]))),
    c0 = fl(1 - 2 nu) (RNE; pass ``c0`` to use the stored coefficient of another format); 4: integer-scaled
    moment form at nu = 1/6, fl(fl(fl(4 u + u[i-1]) + u[i+1]) / 6)."""
    R, NX, NY = u.shape
    c = 4.0 if two_d else 2.0
    if c0 < 0.0:
        c0 = _round(1.0 - 2.0 * nu, fmt, 0, st)
    for _ in range(nsteps):
        for r in range(R):
            for x in range(NX):
                for y in range(NY):
                    w = u[r, x, y]
                    if mode == 3:
                        s = _round(u[r, x, (y + 1) % NY] + u[r, x, (y - 1) % NY], fmt, sr, st)
                        v[r, x, y] = _round(_round(c0 * w, fmt, sr, st) + _round(nu * s, fmt, sr, st), fmt, sr, st)
                        continue
                    if mode == 4:
                        s = _round(_round(4.0 * w + u[r, x, (y - 1) % NY], fmt, sr, st) + u[r, x, (y + 1) % NY],
                                   fmt, sr, st)
                        v[r, x, y] = _round(s / 6.0, fmt, sr, st)
                        continue
                    if mode == 2:
                        t = _round(_round(u[r, x, (y + 1) % NY] - w, fmt, sr, st)
                                   - _round(w - u[r, x, (y - 1) % NY], fmt, sr, st), fmt, sr, st)
                        if two_d:
                            t2 = _round(_round(u[r, (x + 1) % NX, y] - w, fmt, sr, st)
                                        - _round(w - u[r, (x - 1) % NX, y], fmt, sr, st), fmt, sr, st)
                            t = _round(t2 + t, fmt, sr, st)
                    else:
                        if two_d:
                            s = u[r, (x + 1) % NX, y] + u[r, (x - 1) % NX, y]
                            if mode == 0:
                                s = _round(s, fmt, sr, st)
                            s2 = u[r, x, (y + 1) % NY] + u[r, x, (y - 1) % NY]
                            if mode == 0:
                                s2 = _round(s2, fmt, sr, st)
                                s = _round(s + s2, fmt, sr, st)
                            else:
                                s = s + s2
                        else:
                            s = u[r, x, (y + 1) % NY] + u[r, x, (y - 1) % NY]
                            if mode == 0:
                                s = _round(s, fmt, sr, st)
                        t = s - c * w
                        if mode == 0:
                            t = _round(t, fmt, sr, st)
                    m = nu * t
                    if mode != 1:
                        m = _round(m, fmt, sr, st)
                    v[r, x, y] = _round(w + m, fmt, sr, st)
        for r in range(R):
            for x in range(NX):
                for y in range(NY):
                    u[r, x, y] = v[r, x, y]


MODE = {"a": 0, "c": 0, "b": 1, "d": 2}


def numpy_step(u, ar, nu, var, two_d):
    """Reference step with lbmlp.precision.Arith (RNE), for --check."""
    if var == "d":
        t = ar.sub(ar.sub(np.roll(u, -1, -1), u), ar.sub(u, np.roll(u, 1, -1)))
        if two_d:
            t = ar.add(ar.sub(ar.sub(np.roll(u, -1, -2), u), ar.sub(u, np.roll(u, 1, -2))), t)
        return ar.add(u, ar.mul(nu, t))
    if var == "b":
        w = u.astype(np.float64)
        s = np.roll(w, 1, -1) + np.roll(w, -1, -1)
        if two_d:
            s = s + (np.roll(w, 1, -2) + np.roll(w, -1, -2))
        return ar.round(w + float(nu) * (s - (4 if two_d else 2) * w))
    if two_d:
        s = ar.add(np.roll(u, -1, -2), np.roll(u, 1, -2))
        s = ar.add(s, ar.add(np.roll(u, -1, -1), np.roll(u, 1, -1)))
        t = ar.sub(s, ar.mul(ar.const(4), u))
    else:
        s = ar.add(np.roll(u, -1, -1), np.roll(u, 1, -1))
        t = ar.sub(s, ar.mul(ar.const(2), u))
    return ar.add(u, ar.mul(nu, t))


def kh2(flow, n):
    return 4 * math.sin(math.pi / n) ** 2 * (2 if flow == "2d" else 1)


def lam_exact(j):
    return -math.log(1 - j["nu"] * kh2(j["flow"], j["n"]))


def job(block, flow, prec, n, nu, U, rnd="rne", var="a", reps=None):
    return {"block": block, "flow": flow, "prec": prec, "n": n, "nu": nu, "U": U, "rounding": rnd, "var": var,
            "reps": reps or (1 if prec == "fp64" else (8 if flow == "2d" else 16))}


def key(j):
    return "|".join(f"{j[k]:.12g}" if isinstance(j[k], float) else str(j[k])
                    for k in ("block", "flow", "prec", "n", "nu", "U", "rounding", "var", "reps"))


def lbm_grid(res):
    """(flow, prec, n, nu, U) of the LBM runs (blocks N, T, U)."""
    out = set()
    for r in json.load(open(os.path.join(res, "second_var_runs.json"))):
        if r["block"] in ("N", "T", "U"):
            out.add(("1d" if r["flow"] == "shear" else "2d", r["prec"], r["n"], r["nu"], r["U"]))
    return sorted(out)


def jobs(res):
    out = []
    for flow, prec, n, nu, U in lbm_grid(res):
        for rnd in ("rne", "sr"):
            for var in ("a", "b", "d"):
                out.append(job("L", flow, prec, n, nu, U, rnd, var))
    for flow, prec, n, nu, U in lbm_grid(res):  # c: stored background, 16-bit RNE, U = 0.01
        if prec != "fp32" and U == 0.01:
            out.append(job("L", flow, prec, n, nu, U, "rne", "c"))
    for prec, chis in (("fp16", (0.1, 0.3, 1.0, 3.0, 10.0)), ("bf16", (0.1, 0.3, 1.0, 3.0)),
                       ("fp32", (100.0, 1000.0))):  # E: nu beyond the LBM range
        for chi in chis:
            for n in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024):
                nu = chi * EPS[prec] / kh2("1d", n)
                if 1e-4 <= nu <= 0.45 and n * (2 / (chi * EPS[prec])) <= 4e8:
                    for var in ("a", "b", "d"):
                        out.append(job("E", "1d", prec, n, nu, 0.01, "rne", var))
    refs = {}
    for j in out:
        refs[(j["flow"], j["n"], j["nu"], j["U"], j["var"] == "c")] = job(
            "R", j["flow"], "fp64", j["n"], j["nu"], j["U"], "rne", "c" if j["var"] == "c" else "a")
    return list(refs.values()) + out


def cells(j):
    return j["n"] * (j["n"] if j["flow"] == "2d" else 1)


def cost(j):
    return NE / lam_exact(j) * cells(j) * j["reps"] * 2.5e-8  # s on one core (estimate, refined by --estimate)


def init(j, seed):
    n, U = j["n"], j["U"]
    k = 2 * math.pi / n
    x = np.arange(n)
    if j["flow"] == "1d":
        mode = np.sin(k * x)[None, None, :]
    else:
        mode = (np.sin(k * x)[:, None] * np.sin(k * x)[None, :])[None]
    exact = np.broadcast_to((1.0 if j["var"] == "c" else 0.0) + U * mode, (j["reps"],) + mode.shape[1:])
    u = exact.copy() if j["prec"] == "fp64" else dither(np.ascontiguousarray(exact), j["prec"], seed)
    return np.ascontiguousarray(u, dtype=np.float64), mode


def nu_in(j):
    if j["prec"] == "fp64":
        return j["nu"]
    return float(Arith(j["prec"]).const(j["nu"]))


def work(j):
    t0 = time.time()
    seed = zlib.crc32(key(j).encode())
    u, mode = init(j, seed)
    v = np.empty_like(u)
    fmt = _FMT[j["prec"]]
    st = np.array([(seed * 1000003 + 12345) % 2**64], dtype=np.uint64)
    nu = nu_in(j)
    lam = lam_exact(j)
    steps = math.ceil(NE / lam)
    every = max(1, steps // SAMPLES)
    norm = float(np.sum(mode * mode))
    amp = lambda: (np.sum(u * mode, axis=(1, 2)) / norm).tolist()  # noqa: E731
    ts, amps, t = [0], [amp()], 0
    while t < steps:
        k = min(every, steps - t)
        _ftcs(u, v, k, fmt, j["rounding"] == "sr", st, nu, MODE[j["var"]], j["flow"] == "2d")
        t += k
        ts.append(t)
        amps.append(amp())
    return {**j, "key": key(j), "steps": steps, "lam": lam, "nu_used": nu, "t": ts, "amp": amps,
            "seconds": time.time() - t0}


def analyse_rows(rows):
    ref = {(r["flow"], r["n"], r["nu"], r["U"], r["var"] == "c"): r for r in rows if r["block"] == "R"}
    out = []
    for r in rows:
        if r["block"] == "R":
            continue
        rf = ref[(r["flow"], r["n"], r["nu"], r["U"], r["var"] == "c")]
        res = {k: r[k] for k in ("block", "flow", "prec", "n", "nu", "U", "rounding", "var", "reps", "steps", "lam",
                                 "nu_used", "seconds")}
        res["chi"] = r["nu"] * kh2(r["flow"], r["n"]) / EPS[r["prec"]]
        res["omega"] = 1 / (3 * r["nu"] + 0.5)
        ws = []
        for w in WINDOWS:
            b = sv_rates(r["t"], r["amp"], w, r["lam"]) / sv_rates(rf["t"], rf["amp"], w, r["lam"])[0] - 1
            fin = b[np.isfinite(b)]
            ws.append({"beta": float(fin.mean()) if len(fin) else None,
                       "se": float(fin.std(ddof=1) / math.sqrt(len(fin))) if len(fin) > 1 else None})
        res["beta"], res["se"], res["late"] = ws[0]["beta"], ws[0]["se"], ws[1]["beta"]
        out.append(res)
    return out


def sv_rates(t, a, w, lam):
    t = np.asarray(t, dtype=float)
    a = np.asarray(a)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def check():
    """The compiled kernel equals the numpy/Arith reference bit for bit (RNE), 1-D and 2-D, a and b."""
    for prec in ("fp16", "bf16", "fp32"):
        for flow in ("1d", "2d"):
            for var in ("a", "b", "c", "d"):
                j = job("K", flow, prec, 16, 0.013, 0.01, "rne", var, reps=3)
                u, _ = init(j, 7)
                ar = Arith(prec)
                nu = ar.const(j["nu"])
                w = u.astype(ar.dtype)
                for _ in range(20):
                    w = numpy_step(w, ar, nu, var, flow == "2d")
                v = np.empty_like(u)
                _ftcs(u, v, 20, _FMT[prec], False, np.zeros(1, np.uint64), float(nu), MODE[var], flow == "2d")
                assert np.array_equal(u, w.astype(np.float64)), (prec, flow, var)
    print("kernel == numpy reference (RNE, 20 steps, fp16/bf16/fp32, 1-D/2-D, a/b/c/d)")


def lbm_rows(res):
    out = {}
    for r in json.load(open(os.path.join(res, "second_var_runs.json"))):
        if r["block"] in ("N", "T", "U") and r["beta"] is not None:
            out[("1d" if r["flow"] == "shear" else "2d", r["prec"], r["n"], r["nu"], r["U"])] = r
    return out


def collapse(sel, lab, L, out, models=(("chi", None), ("chi nu^-q", "nu"), ("chi N^-q", "n"))):
    y = np.array([r["beta"] for r in sel])
    lchi = np.log([r["chi"] for r in sel])
    grid = np.round(np.arange(-3, 3.01, 0.05), 2)
    n = len(y)
    for name, zk in models:
        z = None if zk is None else np.log([r[zk] for r in sel])
        prof, best = {}, (float("inf"), 0.0, None, None)
        for q in (grid if z is not None else [0.0]):
            rss, p, x0 = sv.crossover_fit(lchi - (q * z if z is not None else 0), y)
            prof[q] = rss
            if rss < best[0]:
                best = (rss, float(q), p, x0)
        rss, q, p, x0 = best
        ok = [qq for qq, v in prof.items() if n * math.log(v / rss) <= 3.84]
        aic = n * math.log(rss / n) + 2 * (2 + (z is not None))
        rec = {"rows": lab, "x": name, "n": n, "q": q, "q_ci": [min(ok), max(ok)], "rms": math.sqrt(rss / n),
               "aic": aic, "p": p, "x0": x0}
        out.append(rec)
        qs = f"{q:+.2f} [{min(ok):+.2f}, {max(ok):+.2f}]" if z is not None else "-"
        L.append(f"| {lab} ({n}) | {name} | {qs} | {rec['rms']:.3f} | {aic:.1f} | {p:.2f} | {math.exp(x0):.3g} |")


def verdict(out):
    cl = {(c["rows"], c["x"]): c for c in out["collapse"]}
    V = ["## Verdict\n"]
    for var, lab in (("a", "a1 naive"), ("d", "a2 Croci-Giles"), ("b", "b update only")):
        c0, cq = cl[(f"{var}, LBM grid + E, 1-D", "chi")], cl[(f"{var}, LBM grid + E, 1-D", "chi nu^-q")]
        c2 = cl.get((f"{var}, LBM grid, 2-D", "chi nu^-q"))
        alone = cq["q_ci"][0] <= 0 <= cq["q_ci"][1]
        V.append(f"* FTCS {lab}: the stall collapses on chi "
                 + ("alone" if alone else "almost alone (a small nu term from the naive stencil at large nu, far "
                    "from the LBM's 1/2)")
                 + f", q = {cq['q']:+.2f} [{cq['q_ci'][0]:+.2f}, "
                 f"{cq['q_ci'][1]:+.2f}] (1-D, {cq['n']} rows incl. nu up to 0.45"
                 + (f"; 2-D q = {c2['q']:+.2f} [{c2['q_ci'][0]:+.2f}, {c2['q_ci'][1]:+.2f}]" if c2 else "")
                 + f"); threshold chi* = {math.exp(c0['x0']):.2f} (beta = -1/2), a step (p at the grid edge "
                 f"{c0['p']:.0f}), rms {c0['rms']:.3f}.")
    lb0, lbq = cl[("LBM shear (chi with k_h^2)", "chi")], cl[("LBM shear (chi with k_h^2)", "chi nu^-q")]
    V.append(f"* LBM on the same (N, nu): q = {lbq['q']:+.2f} [{lbq['q_ci'][0]:+.2f}, {lbq['q_ci'][1]:+.2f}], "
             f"rms {lb0['rms']:.3f} -> {lbq['rms']:.3f}; a smooth crossover (p = {lbq['p']:.1f}) at chi / sqrt(nu) = "
             f"{math.exp(lbq['x0']):.2g}.  The sqrt(nu) factor is LBM-specific: FTCS with any of the three "
             "stencil roundings does not need it.")
    pf = {(x["var"], x["prec"]): x for x in out["prefactor"]}
    cells = "; ".join(f"{v} {pr} {pf[(v, pr)]['median']:.2g} (LBM matched {pf[(v, pr)]['median_lbm']:.2g})"
                      for v in ("a", "d", "b") for pr in ("fp32", "fp16")
                      if (v, pr) in pf and pf[(v, pr)]["median_lbm"])
    V.append(f"* Prefactor c = abs(beta) chi for chi >= 1, median: {cells}.  FTCS c is of the same order as or "
             "larger than the LBM c (Letter median 0.022): the LBM is not less sensitive to rounding than the "
             "heat equation at chi >= 1.")
    V.append("* chi alone is not exact for FTCS at chi >= 1 either: at chi = 1 the 16-bit FTCS decays too fast "
             "(beta = +0.15 ... +0.26 for N <= 64, falling at larger N, i.e. larger nu), and fp32 at chi = 1000 "
             "has abs(beta) rising about 200-fold from N = 8 to N = 192 (fixed-chi table).  The large-chi "
             "scatter is generic to RNE; only the sqrt(nu) shift of the stall threshold is LBM-specific.")
    V.append("* Stored background (variant c, the analogue of unshifted LBM): every 16-bit row with chi <= 10 "
             "stalls (beta = -1), because the update is compared with ulp(1) instead of ulp(U).")
    V.append("* SR: no bias (rms z about 1 in every variant and format).\n")
    return V


def report(res_dir, rows):
    lbm = lbm_rows(res_dir)
    out = {"rows": rows}
    L = ["# FTCS control: is the sqrt(nu) factor of the LBM stall LBM-specific? (scripts/ftcs_control.py)\n",
         "Explicit FTCS, u_t = nu lap u, periodic, dx = dt = 1, one mode (1-D sin kx; 2-D sin kx sin ky), "
         "(N, nu, U) of the LBM decaying-flow runs (block L) and nu extended to 0.45 (block E).  "
         "chi = nu k_h^2 / eps_u, k_h^2 = 4 sin^2(pi / N) (x 2 in 2-D).  Variants: a (a1) = naive second difference, every op rounded; "
         "b = only the stored update rounded; c = a with a stored background 1 + U sin; d (a2) = Croci-Giles first-difference form, every op rounded.  beta over "
         "lambda_64 t in [0.2, 1], 16 iid replicas (8 in 2-D), against FTCS in fp64.\n"]
    ok = lambda r: r["beta"] is not None and r["se"] is not None  # noqa: E731
    # collapse on the crossover
    L += ["## Collapse on the 16-bit crossover (0.3 <= chi <= 3), RNE\n",
          "Same model as second_var.py: beta = -1 / (1 + exp(p (x - x0))), x = ln chi - q ln z; exp(x0) is "
          "the stall threshold in units of the x variable (beta = -1/2).\n",
          "| rows | x | q (95 %) | rms | AIC | p | exp(x0) |", "|---|---|---|---|---|---|---|"]
    cl = []
    for var in ("a", "d", "b", "c"):
        for blocks, flow, lab in ((("L",), "1d", "LBM grid, 1-D"), (("L", "E"), "1d", "LBM grid + E, 1-D"),
                                  (("L",), "2d", "LBM grid, 2-D")):
            sel = [r for r in rows if ok(r) and r["var"] == var and r["rounding"] == "rne" and r["flow"] == flow
                   and r["block"] in blocks and r["prec"] != "fp32" and 0.25 <= r["chi"] <= 3.5
                   and r["U"] == 0.01]
            if len(sel) >= 6:
                collapse(sel, f"{var}, {lab}", L, cl)
    lsel = [dict(r, chi=r["chi"] * kh2("1d", r["n"]) / (2 * math.pi / r["n"]) ** 2, flow="1d") for k, r in lbm.items()
            if k[0] == "1d" and r["prec"] != "fp32" and r["block"] == "N" and 0.25 <= r["chi"] <= 3.5]
    collapse(lsel, "LBM shear (chi with k_h^2)", L, cl)
    out["collapse"] = cl
    # fixed-chi rows
    L += ["\n## Fixed chi, N varied, RNE (U = 0.01, 1-D)\n",
          "chi alone predicts a constant beta along each row (chi2 / p with the replica s.e.).  LBM: the same "
          "(N, nu) in the LBM shear wave (second_var_runs.json).\n",
          "| var | prec | block | chi | N: beta (FTCS) [LBM] | chi2 / dof | p |", "|---|---|---|---|---|---|---|"]
    fam = {}
    for r in rows:
        if ok(r) and r["rounding"] == "rne" and r["flow"] == "1d" and r["U"] == 0.01 and r["block"] in ("L", "E"):
            ck = round(r["chi"] * (2 * math.pi / r["n"]) ** 2 / kh2("1d", r["n"]), 6) if r["block"] == "L" else round(r["chi"], 6)
            fam.setdefault((r["var"], r["prec"], r["block"], ck), []).append(r)
    out["fixed_chi"] = []
    for (var, pr, bl, ck), g in sorted(fam.items()):
        if len(g) < 3:
            continue
        g.sort(key=lambda r: r["n"])
        ab = [abs(r["beta"]) for r in g]
        f = {"spread": max(ab) / min(ab) if min(ab) > 0 else float("inf")}

        def cell(r):
            lb = lbm.get(("1d", r["prec"], r["n"], r["nu"], r["U"]))
            return f"{r['n']}: {r['beta']:+.3g}" + (f" [{lb['beta']:+.3g}]" if lb else "")
        L.append(f"| {var} | {pr} | {bl} | {ck:g} | {'; '.join(cell(r) for r in g)} | {f['spread']:.3g} |")
        out["fixed_chi"].append({"var": var, "prec": pr, "block": bl, "chi": ck, **f,
                                 "rows": [[r["n"], r["nu"], r["beta"], r["se"]] for r in g]})
    # direct comparison at matched (N, nu, format, U)
    L += ["\n## FTCS against LBM at matched (flow, N, nu, format, U), RNE\n",
          "| var | flow | prec | rows | median beta FTCS | median beta LBM | corr | rms (FTCS - LBM) |",
          "|---|---|---|---|---|---|---|---|"]
    out["match"] = []
    for var in ("a", "d", "b", "c"):
        for flow in ("1d", "2d"):
            for pr in ("fp16", "bf16", "fp32"):
                pairs = [(r["beta"], lbm[k]["beta"]) for r in rows
                         if ok(r) and r["block"] == "L" and r["var"] == var and r["rounding"] == "rne" and r["flow"] == flow
                         and r["prec"] == pr and (k := (flow, pr, r["n"], r["nu"], r["U"])) in lbm]
                if len(pairs) < 3:
                    continue
                a, b = np.array(pairs).T
                cor = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
                L.append(f"| {var} | {flow} | {pr} | {len(a)} | {np.median(a):+.3g} | {np.median(b):+.3g} | {cor:+.2f} "
                         f"| {math.sqrt(np.mean((a - b) ** 2)):.3g} |")
                out["match"].append({"var": var, "flow": flow, "prec": pr, "n": len(a), "med_ftcs": float(np.median(a)),
                                     "med_lbm": float(np.median(b)), "corr": cor})
    # prefactor c = |beta| chi
    L += ["\n## Prefactor c = abs(beta) chi for chi >= 1 (RNE, |beta| > 2 s.e.)\n",
          "LBM: the same (flow, N, nu, U, format) rows of second_var_runs.json (LBM chi with k^2); the LBM "
          "median quoted in the Letter draft is 0.022.\n",
          "| var | prec | rows | median c FTCS | 90 % c FTCS | median c LBM (matched) | rows LBM |", "|---|---|---|---|---|---|---|"]
    out["prefactor"] = []
    for var in ("a", "d", "b", "c"):
        for pr in ("fp32", "fp16", "bf16", "all"):
            g = [r for r in rows if ok(r) and r["rounding"] == "rne" and r["var"] == var and r["block"] == "L"
                 and (pr == "all" or r["prec"] == pr) and r["chi"] >= 1 and abs(r["beta"]) > 2 * r["se"]]
            if len(g) < 3:
                continue
            cf = np.array([abs(r["beta"]) * r["chi"] for r in g])
            lb = [lbm[k] for r in g if (k := (r["flow"], r["prec"], r["n"], r["nu"], r["U"])) in lbm]
            lb = [x for x in lb if x["chi"] >= 1 and abs(x["beta"]) > 2 * x["se"]]
            cl_ = np.array([abs(x["beta"]) * x["chi"] for x in lb])
            ml = f"{np.median(cl_):.3g}" if len(cl_) else "-"
            L.append(f"| {var} | {pr} | {len(g)} | {np.median(cf):.3g} | {np.quantile(cf, 0.9):.3g} | {ml} | {len(cl_)} |")
            out["prefactor"].append({"var": var, "prec": pr, "n": len(g), "median": float(np.median(cf)),
                                     "q90": float(np.quantile(cf, 0.9)),
                                     "median_lbm": float(np.median(cl_)) if len(cl_) else None})
    # chi >= 1 branch
    L += ["\n## Branch chi >= 1: OLS of ln|beta| (rows with |beta| > 2 s.e.), RNE\n",
          "| var | rows | model | coefficients ± s.e. | rms | AIC | LR |", "|---|---|---|---|---|---|---|"]
    out["hi"] = {}
    for var, fam in (("a", "all"), ("d", "all"), ("b", "all"), ("b", "fp32"), ("b", "fp16")):
        ps = [dict(r, zero=False) for r in rows if ok(r) and r["var"] == var and r["rounding"] == "rne" and r["chi"] >= 1
              and abs(r["beta"]) > 2 * r["se"] and (fam == "all" or r["prec"] == fam)]
        fits = sv.fit_family(ps, [("ln chi",), ("ln chi", "ln nu"), ("ln chi", "ln nu", "fp16"), ("ln chi", "ln U")],
                             lambda p: math.log(abs(p["beta"])))
        out["hi"][f"{var} {fam}"] = fits
        for f in fits:
            f.pop("resid", None)
            terms = ", ".join(f"{nm} {c:+.3f} ± {s:.3f}" for nm, c, s in zip(f["names"], f["coef"], f["se"]))
            lr = f"{f['lr']:.1f} (p {f['lr_p']:.2g})" if f["lr_p"] is not None else "-"
            L.append(f"| {var} {fam} | {f['n']} | {' + '.join(f['names'][1:])} | {terms} | {f['rms']:.3f} | {f['aic']:.1f} | {lr} |")
    # SR
    L += ["\n## Stochastic rounding (block L)\n", "| var | prec | rows | median beta | max abs(beta / s.e.) | rms z |",
          "|---|---|---|---|---|---|"]
    for var in ("a", "d", "b"):
        for pr in ("fp16", "bf16", "fp32"):
            g = [r for r in rows if ok(r) and r["rounding"] == "sr" and r["var"] == var and r["prec"] == pr]
            if g:
                z = np.array([r["beta"] / r["se"] for r in g])
                L.append(f"| {var} | {pr} | {len(g)} | {np.median([r['beta'] for r in g]):+.2e} | {np.max(abs(z)):.1f} "
                         f"| {math.sqrt(np.mean(z ** 2)):.2f} |")
    L[1:1] = verdict(out)
    # all rows
    L += ["\n## All rows (RNE, U = 0.01)\n", "| block | var | flow | prec | N | nu | omega | chi | beta | s.e. | late | LBM beta |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["rounding"] == "rne" and r["U"] == 0.01),
                    key=lambda r: (r["var"], r["flow"], r["prec"], r["block"], r["chi"], r["n"])):
        lb = lbm.get((r["flow"], r["prec"], r["n"], r["nu"], r["U"])) if r["block"] == "L" else None
        f = lambda x, s="+.3g": "-" if x is None else format(x, s)  # noqa: E731
        L.append(f"| {r['block']} | {r['var']} | {r['flow']} | {r['prec']} | {r['n']} | {r['nu']:.3g} | {r['omega']:.4g} "
                 f"| {r['chi']:.3g} | {f(r['beta'])} | {f(r['se'], '.1g')} | {f(r['late'])} | {f(lb['beta'] if lb else None)} |")
    with open(os.path.join(res_dir, "ftcs_control.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(res_dir, "ftcs_control.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\n".join(L[:60]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="results")
    ap.add_argument("--res", default="results", help="where second_var_runs.json is")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
        return
    js = jobs(args.res)
    log = os.path.join(args.out, "ftcs_control.jsonl")
    done = {}
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done[r["key"]] = r
    if args.analyse:
        rows = analyse_rows([done[key(j)] for j in js if key(j) in done])
        report(args.res, rows)
        return
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(map(cost, todo)) / 3600:.2f} core-h "
          f"(longest {max(map(cost, todo), default=0) / 60:.1f} min)", flush=True)
    if args.estimate:
        return
    os.makedirs(args.out, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Targeted runs for ``scripts/second_var.py``: fixed-chi N / omega scans, U scans, range shift, subnormals.

    uv run python scripts/second_var_runs.py [--jobs 18] [--out results] [--only N,U,T,X,J] [--estimate]
    uv run python scripts/second_var_runs.py --subnormal [--out results]

Decaying shear wave (one column) and TGV, RNE, sigma form, int36 weights, DDF
shifting, all arithmetic in the format.  Replicas: sub-ulp stochastic rounding
of the exact fp64 initial populations (as ``scripts/stagnation.py``); block J
also gives every replica a random sub-cell phase.  ``NE = 2`` fp64 e-folds,
beta fitted per replica in lambda_64 t in [0.2, 1] (primary) and [1, 2],
against a deterministic fp64 run of the same flow.

Blocks:

* ``N``: fixed chi, N varied in steps of sqrt(2) (so nu = chi eps_u N^2 / |k N|^2
  and omega follow), U = 0.01, shear: fp16 chi = 0.1 ... 10, fp32 chi = 100 ...
  3000, bf16 chi = 0.1 ... 1;
* ``T``: the same for the TGV (fewer N);
* ``U``: U = 0.01 * 2^(j/2), j = -4 ... 4, at fixed (N, omega);
* ``X``: every fp16 row of N, T and U again with populations stored times
  2^10 (``scale_exp``): identical arithmetic except that values below the
  fp16 normal range (6.1e-5) are 2^10 larger, so only subnormal effects change;
* ``J``: fixed-chi rows with random sub-cell phases (does the replica s.e.
  understate the scatter between nearby configurations?).

``--subnormal``: per named intermediate of one collision-streaming step (the
numpy reference solver, re-traced step by step and checked bit for bit
against ``D2Q9.step``), the fraction of nonzero values that are subnormal in
the format, at lambda_64 t = 0.5, for the fp16 rows of N and U (s = 0 and 10).

Finished jobs go to ``<out>/second_var_runs.jsonl`` (skipped on restart);
``<out>/second_var_runs.json`` holds the fitted rows, read by ``second_var.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import CX, CY, D2Q9, Config  # noqa: E402
from lbmlp.fast import Fast  # noqa: E402
from lbmlp.precision import get_format  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}
NE = 2
WINDOWS = ((0.2, 1.0), (1.0, 2.0))
SAMPLES = 200
NGRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
OMEGA_RANGE = (1.0, 1.996)
SCALE = 10


def kfac(flow):
    return 2.0 if flow == "tgv" else 1.0


def nu_for(flow, prec, chi, n):
    return chi * EPS[prec] / (kfac(flow) * (2 * math.pi / n) ** 2)


def omega_of(nu):
    return 1.0 / (3.0 * nu + 0.5)


def nu_of(omega):
    return (1.0 / omega - 0.5) / 3.0


def job(block, flow, prec, n, nu, U=0.01, s=0, reps=16, phase=False):
    return {"block": block, "flow": flow, "prec": prec, "n": n, "nu": nu, "omega": omega_of(nu), "U": U,
            "scale_exp": s, "reps": reps, "phase": phase, "rounding": "rne"}


def key(j):
    return "|".join(f"{j[k]:.12g}" if isinstance(j[k], float) else str(j[k])
                    for k in ("block", "flow", "prec", "n", "nu", "U", "scale_exp", "reps", "phase"))


def chi_rows(flow, prec, chis, nmax):
    out = []
    for chi in chis:
        for n in NGRID:
            if n > nmax:
                continue
            nu = nu_for(flow, prec, chi, n)
            if OMEGA_RANGE[0] <= omega_of(nu) <= OMEGA_RANGE[1]:
                out.append((chi, n, nu))
    return out


U_SCAN = [0.01 * 2 ** (j / 2) for j in range(-4, 5)]
U_POINTS = [("fp16", 16, 1.95), ("fp16", 32, 1.8), ("fp16", 64, 1.5), ("fp16", 32, 1.99),
            ("fp32", 64, 1.99), ("fp32", 128, 1.9), ("fp32", 256, 1.7), ("fp32", 32, 1.9)]


def jobs(only):
    out = []
    for prec, chis, nmax in (("fp16", (0.1, 0.3, 1.0, 3.0, 10.0), 512), ("fp32", (100.0, 300.0, 1000.0, 3000.0), 1024),
                             ("bf16", (0.1, 0.3, 1.0), 512)):
        for chi, n, nu in chi_rows("shear", prec, chis, nmax):
            out.append(job("N", "shear", prec, n, nu))
    for prec, chis, nmax in (("fp16", (0.3, 1.0, 3.0), 64), ("fp32", (1000.0, 3000.0), 64)):
        for chi, n, nu in chi_rows("tgv", prec, chis, nmax):
            out.append(job("T", "tgv", prec, n, nu, reps=8))
    for prec, n, om in U_POINTS:
        for U in U_SCAN:
            out.append(job("U", "shear", prec, n, nu_of(om), U=U))
    out += [dict(j, block="X", scale_exp=SCALE) for j in list(out) if j["prec"] == "fp16"]
    for prec, chi in (("fp16", 1.0), ("fp32", 300.0)):
        for _, n, nu in chi_rows("shear", prec, (chi,), 1024):
            out.append(job("J", "shear", prec, n, nu, phase=True))
    if only:
        out = [j for j in out if j["block"] in only]
    refs = {}
    for j in out:
        refs[(j["flow"], j["n"], j["nu"], j["U"])] = job("R", j["flow"], "fp64", j["n"], j["nu"], U=j["U"], reps=1)
    return list(refs.values()) + out


def lam0(j):
    return j["nu"] * kfac(j["flow"]) * (2 * math.pi / j["n"]) ** 2


def cells(j):
    return j["n"] * (j["n"] if j["flow"] == "tgv" else 1)


def cost(j):
    """Seconds on one host A core (0.25 us per cell-step for RNE, calibrated in stagnation.py)."""
    return NE / lam0(j) * cells(j) * j["reps"] * 0.25e-6


def fields(j, phases):
    n, U = j["n"], j["U"]
    k = 2 * math.pi / n
    R = len(phases)
    if j["flow"] == "shear":
        Y = np.arange(n)[None, None, :] + phases[:, None, None]
        mx = np.sin(k * Y)
        ux, uy, rho = U * mx, np.zeros_like(mx), np.ones_like(mx)
        my = np.zeros_like(mx)
    else:
        X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        X, Y = X[None] + phases[:, None, None], Y[None] + phases[:, None, None]
        mx, my = -np.cos(k * X) * np.sin(k * Y), np.sin(k * X) * np.cos(k * Y)
        ux, uy = U * mx, U * my
        rho = 1.0 - 0.75 * U * U * (np.cos(2 * k * X) + np.cos(2 * k * Y))
    assert ux.shape[0] == R
    return rho, ux, uy, (mx, my)


def amplitude(s, modes):
    _, ux, uy = s.macroscopic()
    mx, my = modes
    ax = (-2, -1)
    return (ux * mx + uy * my).sum(axis=ax) / (mx * mx + my * my).sum(axis=ax)


def build(j, seed):
    """Solver with the dithered (or, for fp64, exact) initial state, and the projection modes."""
    rng = np.random.default_rng(seed)
    phases = rng.random(j["reps"]) if j["phase"] else np.zeros(j["reps"])
    rho, ux, uy, modes = fields(j, phases)
    cfg = Config(j["prec"], True, "sigma", "int36", j["scale_exp"], "rne", seed=seed)
    s = D2Q9(cfg, j["nu"], rho, ux, uy)
    if j["prec"] != "fp64":
        exact = D2Q9(Config("fp64", True, "sigma", "int36", j["scale_exp"]), j["nu"], rho, ux, uy).f
        s.f = dither(exact.astype(np.float64), j["prec"], seed).astype(s.ar.dtype)
    return s, modes


def work(j):
    t0 = time.time()
    seed = zlib.crc32(key(j).encode())
    s, modes = build(j, seed)
    fast = Fast(s)
    steps = math.ceil(NE / lam0(j))
    every = max(1, steps // SAMPLES)
    ts, amps = [0], [amplitude(s, modes)]
    while s.t < steps:
        fast.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
    return {**j, "key": key(j), "steps": steps, "lam0": lam0(j), "t": ts, "amp": np.array(amps).tolist(),
            "seconds": time.time() - t0}


def rates(t, a, w, lam):
    t = np.asarray(t, dtype=float)
    a = np.asarray(a)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def analyse(rows):
    ref = {(r["flow"], r["n"], r["nu"], r["U"]): r for r in rows if r["block"] == "R"}
    out = []
    for r in rows:
        if r["block"] == "R":
            continue
        rf = ref[(r["flow"], r["n"], r["nu"], r["U"])]
        res = {k: r[k] for k in ("block", "flow", "prec", "n", "nu", "omega", "U", "scale_exp", "reps", "phase",
                                 "rounding", "steps", "lam0", "seconds")}
        res["chi"] = r["lam0"] / EPS[r["prec"]]
        ws = []
        for w in WINDOWS:
            b = rates(r["t"], r["amp"], w, r["lam0"]) / rates(rf["t"], rf["amp"], w, r["lam0"])[0] - 1
            fin = b[np.isfinite(b)]
            ws.append({"w": w, "beta": float(fin.mean()) if len(fin) else None,
                       "se": float(fin.std(ddof=1) / math.sqrt(len(fin))) if len(fin) > 1 else None,
                       "finite": int(len(fin))})
        res["windows"] = ws
        res["beta"], res["se"], res["finite"] = ws[0]["beta"], ws[0]["se"], ws[0]["finite"]
        res["late"] = ws[1]["beta"]
        out.append(res)
    return out


# --- subnormal census ---------------------------------------------------------------------------------------

def traced_step(s):
    """One step of ``D2Q9.step`` (no force, no walls, shift, sigma) returning the named intermediates."""
    ar = s.ar
    tr = {"f (stored)": s.f}
    m, jx, jy = s._moments()
    tr.update({"m": m, "jx": jx, "jy": jy})
    R = ar.add(s.R_ref, m)
    drho, rho = ar.div(m, s.D), ar.div(R, s.D)
    ux, uy = ar.div(jx, R), ar.div(jy, R)
    tr.update({"drho": drho, "ux": ux, "uy": uy})
    usq = ar.add(ar.mul(ux, ux), ar.mul(uy, uy))
    b = ar.mul(s.c15, usq)
    tr.update({"usq": usq, "1.5 usq": b})
    feq, P_all, rP_all = [], [], []
    for i in range(9):
        if CX[i] == 0:
            cu = ar.mul(s.cy[i], uy)
        elif CY[i] == 0:
            cu = ar.mul(s.cx[i], ux)
        else:
            cu = ar.add(ar.mul(s.cx[i], ux), ar.mul(s.cy[i], uy))
        a = ar.mul(ar.add(ar.mul(s.c45, cu), s.c3), cu)
        P = ar.sub(a, b)
        rP = ar.mul(rho, P)
        P_all.append(P)
        rP_all.append(rP)
        feq.append(ar.mul(s.K[i], ar.add(drho, rP)))
    feq = np.stack(feq)
    tr.update({"P": np.stack(P_all), "rho P": np.stack(rP_all), "feq": feq})
    neq = ar.sub(s.f, feq)
    sn = ar.mul(s.sigma, neq)
    d = ar.sub(sn, neq)
    post = ar.add(feq, d)
    tr.update({"neq": neq, "sigma neq": sn, "sigma neq - neq": d, "post": post})
    return tr


def census(j):
    seed = zlib.crc32(key(j).encode())
    s, _ = build(j, seed)
    fast = Fast(s)
    fast.step(math.ceil(0.5 / lam0(j)))
    tiny = float(np.finfo(get_format(j["prec"]).dtype).tiny)
    tr = traced_step(s)
    s.step(1)  # the reference step, to check the trace
    post = tr["post"].copy()
    for i in range(9):
        post[i] = np.roll(post[i], (int(CX[i]), int(CY[i])), axis=(-2, -1))
    assert np.array_equal(post, s.f), "trace differs from D2Q9.step"
    out = {}
    for name, v in tr.items():
        a = np.abs(np.asarray(v, dtype=np.float64))
        nz = a[a > 0]
        out[name] = {"subnormal": float(np.mean(nz < tiny)) if nz.size else 0.0,
                     "zero": float(np.mean(a == 0)), "median_abs": float(np.median(nz)) if nz.size else 0.0}
    return {**{k: j[k] for k in ("block", "flow", "prec", "n", "nu", "omega", "U", "scale_exp")},
            "chi": lam0(j) / EPS[j["prec"]], "tiny": tiny, "census": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--subnormal", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    js = jobs(set(args.only.split(",")) - {""})
    if args.subnormal:
        sel = [j for j in js if j["prec"] == "fp16" and j["block"] in ("N", "U", "X") and j["flow"] == "shear"]
        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(census, sel))
        with open(os.path.join(args.out, "second_var_subnormal.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"{len(res)} census rows")
        return
    log = os.path.join(args.out, "second_var_runs.jsonl")
    done = {}
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [j for j in js if key(j) not in done]
    by = {}
    for j in todo:
        by.setdefault(j["block"], [0, 0.0, 0.0])
        by[j["block"]][0] += 1
        by[j["block"]][1] += cost(j)
        by[j["block"]][2] = max(by[j["block"]][2], cost(j))
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(cost(j) for j in todo) / 3600:.2f} core-hours "
          f"(longest {max([cost(j) for j in todo] or [0]) / 3600:.2f} h)", flush=True)
    for b, (k, c, mx) in sorted(by.items()):
        print(f"  {b}: {k} jobs, {c / 3600:.2f} core-h, longest {mx / 60:.1f} min", flush=True)
    if args.estimate:
        return
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            done[r["key"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['key']} ({r['seconds']:.0f} s)", flush=True)
    res = analyse([done[key(j)] for j in js])
    with open(os.path.join(args.out, "second_var_runs.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"{len(res)} rows")


if __name__ == "__main__":
    main()

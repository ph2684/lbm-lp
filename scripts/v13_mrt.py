"""v13 reserve: increment-form MRT and TRT at Lambda = 1/4 at low viscosity, 16-bit (notes/v13-mrt-prereg.md).

    uv run python scripts/v13_mrt.py estimate                       # core-hours of the SR and RZ runs
    uv run python scripts/v13_mrt.py momentum                       # M1: total momentum / mass change per SR step -> results/v13_momentum.{json,md}
    uv run python scripts/v13_mrt.py predict [--jobs 4]             # M2: sampled kappa / c of every run point -> results/v13_pred.json
    uv run python scripts/v13_mrt.py run [--jobs 4] [--raw DIR]     # M3 / M4: SR and RZ runs -> DIR/v13_runs.jsonl
    uv run python scripts/v13_mrt.py ghost [--jobs 4] [--raw DIR]   # non-equilibrium q + j at omega >= 1.9 -> DIR/v13_ghost.jsonl
    uv run python scripts/v13_mrt.py m5 [--jobs 4] [--raw DIR]      # M5: WP2 corner, four collisions -> DIR/v13_m5{,_pred}.jsonl
    uv run python scripts/v13_mrt.py compact [--raw DIR]            # -> results/v13_{runs,ghost}.jsonl.gz
    uv run python scripts/v13_mrt.py analyse                        # -> results/v13_*.{json,md}

Collisions (``v11_controls._colx``): std (population BGK / TRT), proj (projected), imx and irb (increment-form MRT,
Lallemand-Luo moments, zero rates for density and momentum; imx: dense stored M^-1, irb: r_k / N_k, then M^T).
Rates: "bgk" (all non-conserved rates omega) and "l4" (even omega_+ = omega, odd omega_- = 2 - omega: Lambda = 1/4).
The initial states and the SR streams depend on (format, N, omega, rates) only, so all collisions are paired, and the
std / proj BGK points of the v11 K1 omegas reproduce the v11 records.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import counterexamples as cx  # noqa: E402
import sr_law as sl  # noqa: E402
import v11_controls as vc  # noqa: E402

RES = vc.RES
EPS = vc.EPS
PRECS = vc.PRECS
OMS = (0.6, 1.0, 1.5, 1.7, 1.9, 1.95, 1.98)
LOWV = (1.5, 1.7, 1.9, 1.95, 1.98)
COLLS = ("std", "proj", "imx", "irb")
RATES = ("bgk", "l4")
GHOST_LT = (0.25, 0.5, 1.0)
vc.COLL_COST.update({"imx": 1.7, "irb": 1.6})


def om_m_of(om, rates):
    return None if rates == "bgk" else 2.0 - om


def rate_sets(om):
    return ("bgk",) if om == 1.0 else RATES  # Lambda = 1/4 at omega 1 is BGK


def pt(kind, prec, n, reps, om, coll, rates, **kw):
    j = vc.pt("M13", kind, prec, "lbm", n, reps, om=om, coll=coll, rates=rates, **kw)
    om_m = om_m_of(om, rates)
    if om_m is not None:
        j["om_m"] = om_m
    return j


def design_sr():
    out = []
    for prec in PRECS:
        eps = EPS[prec]
        for om in OMS:
            for rates in rate_sets(om):
                for coll in COLLS:
                    for chi in (0.3, 3.0):
                        n = round(cx.n_lbm(prec, om, chi))
                        if n >= 8:
                            out.append(pt("sr", prec, n, 64, om, coll, rates, block="Mc", chi_t=chi))
                    for n in (32, 64):
                        chi = cx.nu_of(om) * (2 * math.pi / n) ** 2 / eps
                        if 0.01 <= chi <= 30:
                            out.append(pt("sr", prec, n, 64, om, coll, rates, block="Mn", chi_t=round(chi, 4)))
    return out


def design_rz():
    out = []
    for om in OMS:
        for rates in rate_sets(om):
            for coll in COLLS:
                n = round(cx.n_lbm("fp32", om, 300.0))
                out.append(pt("rz", "fp32", n, 4, om, coll, rates, block="Mz32", chi_t=300.0))
                for prec in PRECS:
                    out.append(pt("rz", prec, 12, 8, om, coll, rates, block="Mz16"))
    return out


def specs():
    return design_sr() + design_rz()


def runner(j, rounding=None, init="dither", reps=None):
    return vc.make_runner({k: v for k, v in j.items() if k != "rates"}, rounding, init, reps)


# --- M1: total momentum and mass per SR step ------------------------------------------------------------------------

def _jm(f):
    J = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]).sum(-1)
    return J, f.sum(axis=(0, -1))


def momentum(n=32, reps=1024):
    """The design of ``v12_checks.py momentum`` (N_y 32, 1024 replicas, dithered initial state, salt v12mom)."""
    rows = []
    for prec in PRECS:
        eps = EPS[prec]
        for om in OMS:
            for rates in rate_sets(om):
                for coll in COLLS:
                    s = vc.XCol(prec, n, om, vc.U_DEF, reps, "sr", "horner", om_m_of(om, rates), coll, salt="v12mom")
                    J0, M0 = _jm(s.f)
                    s.step(1)
                    J1, M1 = _jm(s.f)
                    dJ, dM = (J1 - J0) / eps, (M1 - M0) / eps
                    rows.append({"prec": prec, "om": om, "rates": rates, "coll": coll, "n": n, "reps": reps,
                                 "rms_dJ": float(np.sqrt(np.mean(dJ ** 2))), "mean_dJ": float(np.mean(dJ)),
                                 "rms_dM": float(np.sqrt(np.mean(dM ** 2))), "mean_dM": float(np.mean(dM))})
    with open(os.path.join(RES, "v13_momentum.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": rows}, fh, indent=1)
    print(len(rows), "rows")


# --- M2: predictions (sampled kappa, sampled RZ c) --------------------------------------------------------------------

def pred_one(j):
    def make(rounding, init, reps):
        return runner(j, rounding, init, reps)
    if j["kind"] == "rz":
        snaps = cx.sample_c(make, j["prec"])
        cm = float(np.mean([s["c"] for s in snaps]))
        return {"c": cm, "c_snaps": snaps, "beta_pred": cm / vc.chi_of(j)}
    snaps, lam, a = cx.sample_q(make, j["prec"])
    r = make("fp64", "exact", 1)
    p = cx.window_pred(snaps, r.lam, lam)
    p["kappa"] = [s["q"] * j["n"] / EPS[j["prec"]] ** 2 for s in snaps]
    return p


def predict(njobs):
    js = specs()
    rows = []
    with ProcessPoolExecutor(njobs) as ex:
        futs = {ex.submit(pred_one, dict(j, reps=1)): j for j in js}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                rows.append({**j, "key": vc.jkey(j), "chi": vc.chi_of(j), **fu.result()})
            except Exception as e:  # reported, not hidden
                print("prediction failed:", j, repr(e), flush=True)
    rows.sort(key=lambda r: r["key"])
    with open(os.path.join(RES, "v13_pred.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=0)
    print(len(rows), "predictions", flush=True)


# --- M3 / M4: runs (vc.measure_x plus the non-hydrodynamic content) ----------------------------------------------

def moments_dev(a, b):
    """rms over replicas and nodes of the Lallemand-Luo moments of (SR state - fp64 companion), units eps."""
    d = np.einsum("ki,iry->kry", vc.MLL, a.f - b.f)
    return [float(np.sqrt(np.nanmean(d[k] ** 2)) / EPS[a.prec]) for k in range(9)]


def measure13(a, ne):
    """``v11_controls.measure_x`` (same marks, estimators) with the moment deviations at GHOST_LT decay times."""
    b = a.companion()
    lam = a.lam
    steps = math.ceil(ne / lam)
    every = max(1, int(1 / (lam * sl.SPD)))
    marks = sorted(set(range(0, steps + 1, every)) | {steps})
    gm = {min(marks, key=lambda m: abs(lam * m - g)): g for g in GHOST_LT}
    A, B, ghosts = [], [], []
    for m in marks:
        a.step(m - a.t)
        b.step(m - b.t)
        A.append(np.asarray(a.amp(), float).reshape(-1))
        B.append(np.asarray(b.amp(), float).reshape(-1))
        if m in gm:
            ghosts.append({"lamt": gm[m], "rms": moments_dev(a, b), "nonfinite": int(np.sum(~np.isfinite(a.f)))})
    t = np.array(marks, float)
    A, B = np.array(A), np.array(B)
    r, r64 = vc.rates_v(t, A, lam), vc.rates_v(t, B, lam)
    sel = (lam * t >= sl.WIN[0] - 1e-12) & (lam * t <= sl.WIN[1] + 1e-12)
    gw = sl.ols_weights(t[sel])
    blin = -(gw @ (A[sel] / B[sel] - 1.0)) / r64
    out = {"beta": sl._f(r / r64 - 1), "beta_lin": sl._f(blin), "r64": sl._f(r64), "steps": steps,
           "nan": int(np.sum(~np.isfinite(r))), "ghosts": ghosts}
    if ne > 1.0:
        from rz_scan import passage
        out["beta_1"] = sl._f(passage(t, B, 1.0) / passage(t, A, 1.0) - 1)
    return out


def work(j):
    t0 = time.time()
    res = {**j, "key": vc.jkey(j), "chi": vc.chi_of(j)}
    res.update(measure13(runner(j), 1.4 if j["kind"] == "rz" else 1.0))
    res["seconds"] = time.time() - t0
    return res


def run(raw, njobs):
    path = os.path.join(raw, "v13_runs.jsonl")
    js = specs()
    done = cx.load(path)
    todo = [j for j in js if vc.jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(vc.cost(j) for j in todo) / 3600:.2f} core-h (estimate)",
          flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -vc.cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            bb = [x for x in r["beta"] if x is not None]
            print(json.dumps({k: r.get(k) for k in ("block", "prec", "coll", "rates", "n", "om", "kind")}
                             | {"chi": round(r["chi"], 4), "beta": round(float(np.mean(bb)), 4) if bb else None,
                                "nan": r["nan"], "s": round(r["seconds"], 1)}), flush=True)


def ghost_specs():
    """The omega_+ >= 1.9 SR points without the N = 64 lines (cost), for the non-equilibrium odd moments."""
    return [j for j in design_sr() if j["om"] >= 1.9 and not (j["block"] == "Mn" and j["n"] == 64)]


def ghost_one(j):
    """rms of (q + j) of (SR - fp64 companion) at GHOST_LT: q_eq = -j in the Lallemand-Luo basis, so this is the
    non-equilibrium (non-hydrodynamic) odd content, which the moment rms of ``measure13`` does not separate."""
    a = runner(j)
    b = a.companion()
    out = []
    for g in GHOST_LT:
        m = round(g / a.lam)
        a.step(m - a.t)
        b.step(m - b.t)
        d = np.einsum("ki,iry->kry", vc.MLL, a.f - b.f)
        e = EPS[a.prec]
        out.append({"lamt": g, "step": m, "gx": float(np.sqrt(np.nanmean((d[4] + d[3]) ** 2)) / e),
                    "gy": float(np.sqrt(np.nanmean((d[6] + d[5]) ** 2)) / e),
                    "jx": float(np.sqrt(np.nanmean(d[3] ** 2)) / e), "nonfinite": int(np.sum(~np.isfinite(a.f)))})
    return {**j, "key": vc.jkey(j), "ghost": out}


def ghost(raw, njobs):
    path = os.path.join(raw, "v13_ghost.jsonl")
    done = cx.load(path)
    todo = [j for j in ghost_specs() if vc.jkey(j) not in done]
    print(f"{len(todo)} ghost jobs, {sum(vc.cost(j) for j in todo) / 3600:.2f} core-h (estimate)", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(ghost_one, j) for j in sorted(todo, key=lambda j: -vc.cost(j))]):
            fh.write(json.dumps(fu.result(), separators=(",", ":")) + "\n")
            fh.flush()


# --- M5: the corner where the SR law fails (WP2 points, four collisions) -------------------------------------------

M5_COLLS = (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4"))
M5_COST = {"std": 1.0, "proj": 1.3, "irb": 1.6}


def m5_specs():
    """The WP2 runs with omega >= 1.7, chi0 <= 0.1: BF16 at r 20.48 and 2.56; FP16 at r 20.48 on the chi 0.1 line only
    (budget).  Keys and seeds of WP2 (``sr_law.wp2_specs``)."""
    out = []
    for w in sl.wp2_specs():
        om = 1 / (3 * w["nu"] + 0.5)
        if om < 1.69 or w["chi0"] > 0.1:
            continue
        if w["prec"] == "fp16" and not (w["r"] == 20.48 and w["chi0"] == 0.1):
            continue
        for coll, rates in M5_COLLS:
            out.append({**w, "m5": 1, "coll": coll, "rates": rates})
    return out


def m5_key(j):
    return sl.jkey(j)


def m5_cost(j):
    return 2.0 * sl.run_cost(j) * M5_COST[j["coll"]]  # _colx costs 2x sr_law._col on host B (K5b vs WP2)


def w2col(j, rounding=None, init="dither", reps=None):
    """``vc.XCol`` stepped by ``_colx`` from the state, coefficients and SR stream of the WP2 ``sr_law.Column``
    (``_colx`` coll std equals ``sr_law._col`` bit for bit)."""
    rnd = rounding or j["rounding"]
    R = reps or j["reps"]
    c = sl.Column(j["prec"], j["n"], j["nu"], j["U"], R, rounding=rnd, variant="horner", salt=j["set"], init=init)
    om = 2.0 - c.sigma
    x = vc.XCol(j["prec"], j["n"], om, j["U"], R, rnd, "horner", c.sigma if j["rates"] == "l4" else None, j["coll"])
    x.f, x.g, x.st = c.f, c.g, c.st
    x.K, x.sigma, x.c45, x.c15 = c.K, c.sigma, c.c45, c.c15
    x.nu, x.lam, x.seed, x.mode = j["nu"], c.lam, c.seed, c.mode
    return x


def _jxy(f):
    return (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]).sum(-1), (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]).sum(-1)


def _amod(x, f):
    m = f.sum(axis=0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / (36.0 + m)
    s = np.sin(2 * math.pi * np.arange(x.n) / x.n)
    c = np.cos(2 * math.pi * np.arange(x.n) / x.n)
    return np.hypot((ux * s).sum(-1) / (s * s).sum(), (ux * c).sum(-1) / (c * c).sum())


def m5_work(j):
    """``sr_law.work`` (same marks, sin amplitude, window rates) plus the k = 0 momentum of (SR - companion) and the
    modulus amplitude."""
    t0 = time.time()
    a = w2col(j)
    b = w2col(j, rounding="fp64")
    lam = a.lam
    steps = math.ceil(1.0 / lam)
    every = max(1, int(1 / (lam * sl.SPD)))
    marks = set(range(0, steps + 1, every)) | {steps}
    eps = EPS[j["prec"]]
    ts, A, A64, M, M64, kt, vx, vy = [], [], [], [], [], [], [], []
    for m in sorted(marks | {1}):
        a.step(m - a.t)
        b.step(m - b.t)
        jxa, jya = _jxy(a.f)
        jxb, jyb = _jxy(b.f)
        dx, dy = (jxa - jxb) / eps, (jya - jyb) / eps
        ok = np.isfinite(dx) & np.isfinite(dy)
        kt.append(m)
        vx.append(float(np.mean(dx[ok] ** 2)) if ok.any() else None)
        vy.append(float(np.mean(dy[ok] ** 2)) if ok.any() else None)
        if m in marks:
            ts.append(m)
            A.append(a.amp())
            A64.append(b.amp())
            M.append(_amod(a, a.f))
            M64.append(_amod(b, b.f))
    t = np.array(ts, float)
    r64 = sl._rates(t, np.array(A64), lam)
    res = {**j, "key": m5_key(j), "omega_hat": 2 - a.sigma, "steps": steps, "chi": lam / eps,
           "beta": sl._f(sl._rates(t, np.array(A), lam) / r64 - 1), "r64": sl._f(r64),
           "beta_mod": sl._f(sl._rates(t, np.array(M), lam) / sl._rates(t, np.array(M64), lam) - 1),
           "k0_t": kt, "k0_var_x": vx, "k0_var_y": vy, "nonfinite": int(np.sum(~np.isfinite(a.f)))}
    res["seconds"] = time.time() - t0
    return res


def m5_pred(j):
    def make(rounding, init, reps):
        return w2col(j, rounding, init, reps)
    snaps, lam, _ = cx.sample_q(make, j["prec"])
    p = cx.window_pred(snaps, make("fp64", "exact", 1).lam, lam)
    return {"key": m5_key(j), "kappa": [s["q"] * j["n"] / EPS[j["prec"]] ** 2 for s in snaps], **p}


def m5(raw, njobs):
    path = os.path.join(raw, "v13_m5.jsonl")
    ppath = os.path.join(raw, "v13_m5_pred.jsonl")
    js = m5_specs()
    done, pdone = cx.load(path), cx.load(ppath)
    todo = [j for j in js if m5_key(j) not in done]
    ptodo = [j for j in js if m5_key(j) not in pdone]
    print(f"{len(js)} runs, {len(todo)} to run, {sum(m5_cost(j) for j in todo) / 3600:.2f} core-h (estimate); "
          f"{len(ptodo)} predictions", flush=True)
    with ProcessPoolExecutor(njobs) as ex:
        with open(ppath, "a", encoding="utf-8") as fh:
            for fu in as_completed([ex.submit(m5_pred, dict(j, reps=1)) for j in ptodo]):
                fh.write(json.dumps(fu.result(), separators=(",", ":")) + "\n")
                fh.flush()
        with open(path, "a", encoding="utf-8") as fh:
            for fu in as_completed([ex.submit(m5_work, j) for j in sorted(todo, key=lambda j: -m5_cost(j))]):
                r = fu.result()
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
                fh.flush()
                print(json.dumps({k: r[k] for k in ("prec", "r", "chi0", "n", "coll", "rates")}
                                 | {"lost": sum(x is None for x in r["beta"]), "s": round(r["seconds"], 1)}),
                      flush=True)


def compact(raw):
    for name in ("v13_runs", "v13_ghost", "v13_m5", "v13_m5_pred"):
        if not os.path.exists(os.path.join(raw, name + ".jsonl")):
            continue
        rows = cx.load(os.path.join(raw, name + ".jsonl"))
        with gzip.open(os.path.join(RES, name + ".jsonl.gz"), "wt", encoding="utf-8") as fh:
            for k in sorted(rows):
                fh.write(json.dumps(rows[k], separators=(",", ":")) + "\n")
        print(name, len(rows), "rows")


def estimate():
    by = {}
    for j in specs():
        k = (j["block"], j["kind"], j["coll"], j["rates"])
        c = by.setdefault(k, [0, 0.0])
        c[0] += 1
        c[1] += vc.cost(j)
    for k, (n, s) in sorted(by.items(), key=str):
        print(k, n, f"{s / 3600:.3f} core-h")
    print("total", len(specs()), "jobs", f"{sum(v[1] for v in by.values()) / 3600:.2f} core-h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "momentum", "predict", "run", "ghost", "m5", "compact", "analyse"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(vc.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "momentum":
        momentum()
    elif a.cmd == "predict":
        predict(a.jobs)
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        run(a.raw, a.jobs)
    elif a.cmd == "ghost":
        os.makedirs(a.raw, exist_ok=True)
        ghost(a.raw, a.jobs)
    elif a.cmd == "m5":
        os.makedirs(a.raw, exist_ok=True)
        m5(a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "analyse":
        import v13_analysis as an
        an.analyse()


if __name__ == "__main__":
    main()

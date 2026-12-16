"""Does the sqrt(nu) threshold come from the rounding of the u^2 terms?  Linear-equilibrium crossover scan.

    uv run python scripts/lineq_crossover.py --selftest
    uv run python scripts/lineq_crossover.py [--jobs 18] [--raw DIR] [--only S60,EXT,TRT]   # -> DIR/lineq_crossover.jsonl
    uv run python scripts/lineq_crossover.py --compact [--raw DIR]                          # -> results/lineq_crossover.json
    uv run python scripts/lineq_crossover.py --analyse                                      # -> results/lineq_crossover.md

Linear equilibrium: ``theory_lab.Col(linear=True)``, i.e. c45 = c15 = 0 in the kernel (the u^2 terms of f_eq
dropped; bit-identical to ``lock_cause.LC(quad=1)``, the "lin@e" switch of ``results/lock_cause.md``), from the
first collision on.  Column shear wave, BGK (TRT in block TRT), RNE, shifted int36 storage.  The initial state
is the dithered one of ``scripts/second_var_runs.py`` (built with the full equilibrium), so every configuration
runs twice from the *same* initial state and seed, once with the full and once with the linear equilibrium,
and beta is compared replica by replica.  beta of a linear run is measured against an fp64 run with the linear
equilibrium (its own exact decay rate); chi = lambda_0 / eps_u with the analytic lambda_0 = nu k^2 in both.

Blocks:

* ``S60`` -- the 60 shear configurations of Appendix B (``results/second_var.json``, 0.3 <= chi <= 3; fp16 48,
  bf16 12; U = 0.0025 ... 0.04 for the fp16 U scans, otherwise 0.01), 16 replicas, NE = 2 e-folds, windows
  [0.2, 1] and [1, 2]; tag = the ``second_var_runs.py`` block where the configuration is one of its rows (same
  seed and initial state), S otherwise (as ``scripts/wide_crossover.py``);
* ``EXT`` -- more chi (U = 0.01, tag E, N grid and omega range of ``second_var_runs.chi_rows``): fp16
  chi in {1.5, 2, 10, 30, 100}, bf16 chi in {1.5, 2, 3, 10, 30}, both equilibria, so that the linear threshold
  is crossed and resolved;
* ``TRT`` -- linear equilibrium only, omega = 1.5, N = 8 ... 128 at fixed nu (finer N near the linear
  threshold), sigma_m in {0.1, 0.5 (= BGK
  rate, TRT sequence), 1.0}: does the odd rate still move chi* at fixed (N, nu)?  Compare with the
  full-equilibrium rows of block decouple in ``results/theory_runs.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
NE = 2
WINDOWS = ((0.2, 1.0), (1.0, 2.0))
SAMPLES = 200
QS = np.arange(-2.5, 2.51, 0.05)  # unrestricted grid, as wide_crossover.py
NBOOT = 200
BOOT_JOBS = int(os.environ.get("BOOT_JOBS", "8"))
EXT_CHI = {"fp16": (1.5, 2.0, 10.0, 30.0, 100.0), "bf16": (1.5, 2.0, 3.0, 10.0, 30.0)}
TRT_NS = {"fp16": (8, 12, 16, 24, 32, 36, 40, 44, 48, 52, 56, 64, 96, 128),
          "bf16": (8, 12, 14, 16, 18, 20, 22, 24, 32, 48, 64, 96, 128)}
TRT_SM = (0.1, 0.5, 1.0)
TRT_OMEGA = 1.5
FTCS = (0.3, 0.7)  # chi* bracket of the FTCS control (results/ftcs_control.md)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def key(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


# --- jobs ---------------------------------------------------------------------------------------------------

def s60_jobs():
    import second_var_runs as SV
    ref = [j for j in SV.jobs({"N", "U"}) if j["prec"] in EPS and j["flow"] == "shear"]
    pts = [p for p in rj("second_var.json")["points"]
           if p["prec"] in EPS and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
    out = []
    for p in pts:
        m = [j for j in ref if j["prec"] == p["prec"] and j["n"] == p["n"] and abs(j["omega"] - p["omega"]) < 1e-6
             and j["U"] == p["U"]]
        tag, nu = (m[0]["block"], m[0]["nu"]) if m else ("S", SV.nu_of(p["omega"]))
        for linear in (False, True):
            out.append({"set": "S60", "tag": tag, "prec": p["prec"], "n": p["n"], "nu": nu, "U": p["U"],
                        "linear": linear})
    return out


def ext_jobs():
    import second_var_runs as SV
    out = []
    for prec, chis in EXT_CHI.items():
        for _, n, nu in SV.chi_rows("shear", prec, chis, 512):
            for linear in (False, True):
                out.append({"set": "EXT", "tag": "E", "prec": prec, "n": n, "nu": nu, "U": 0.01, "linear": linear})
    return out


def trt_jobs():
    import second_var_runs as SV
    nu = SV.nu_of(TRT_OMEGA)
    return [{"set": "TRT", "tag": "T", "prec": p, "n": n, "nu": nu, "U": 0.01, "linear": True, "sigma_m": sm}
            for p in EPS for n in TRT_NS[p] for sm in TRT_SM]


# --- runs ---------------------------------------------------------------------------------------------------

def rates(t, a, w, lam):
    t = np.asarray(t, float)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def history(prec, j, reps, steps, every):
    from theory_lab import Col
    c = Col(prec, j["n"], j["nu"], U=j["U"], reps=reps, tag=j["tag"], linear=j["linear"],
            sigma_m=j.get("sigma_m", -1.0))
    ts, amps = [0], [c.amp()]
    while c.t < steps:
        c.step(min(every, steps - c.t))
        ts.append(c.t)
        amps.append(c.amp())
    return c, np.array(ts), np.array(amps)


def work(j):
    """beta per replica in both windows against the fp64 run with the same equilibrium (and sigma_m)."""
    t0 = time.time()
    from second_var_runs import job, lam0
    lam = lam0(job(j["tag"], "shear", j["prec"], j["n"], j["nu"], U=j["U"]))
    steps = math.ceil(NE / lam)
    every = max(1, steps // SAMPLES)
    c, t, a = history(j["prec"], j, 16, steps, every)
    _, t64, a64 = history("fp64", j, 1, steps, every)
    ws, r64 = [], []
    for w in WINDOWS:
        r = rates(t64, a64, w, lam)[0]
        r64.append(float(r))
        ws.append((rates(t, a, w, lam) / r - 1).tolist())
    # exact lock: the last two samples equal (replicas whose amplitude no longer changes at all)
    frozen = int(np.sum(a[-1] == a[-2]))
    return {**j, "key": key(j), "omega": 1 / (3 * j["nu"] + 0.5), "chi": lam / EPS[j["prec"]], "lam": lam,
            "steps": steps, "r64": r64, "betas": ws, "frozen": frozen, "seconds": time.time() - t0}


def compact(r):
    out = {k: r[k] for k in ("set", "tag", "prec", "linear", "n", "nu", "omega", "U", "chi", "lam", "steps", "r64",
                             "frozen", "seconds", "key")}
    if "sigma_m" in r:
        out["sigma_m"] = r["sigma_m"]
    out["betas"] = [[None if not math.isfinite(x) else float(f"{x:.6g}") for x in b] for b in r["betas"]]
    for i, w in enumerate(("", "_late")):
        b = np.array([x for x in r["betas"][i] if math.isfinite(x)])
        out["beta" + w] = float(b.mean()) if len(b) else None
        out["se" + w] = float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 1 else None
        out["finite" + w] = int(len(b))
    return out


def selftest():
    """The full-equilibrium path reproduces the wide_crossover fp16 rerun of one configuration (same seed, same
    kernel), and the linear switch changes nothing but the u^2 terms."""
    from theory_lab import Col
    a = Col("bf16", 16, 0.02, U=0.04, reps=2, tag="Z")
    b = Col("bf16", 16, 0.02, U=0.04, reps=2, tag="Z", linear=True)
    assert np.array_equal(a.f, b.f) and b.c45 == 0.0 and b.c15 == 0.0 and a.c45 != 0.0
    rec = {r["key"]: r for r in rj("wide_crossover.json") if r["set"] == "S60" and not r["wide"]}
    j = min((x for x in s60_jobs() if x["prec"] == "fp16" and not x["linear"]), key=lambda x: x["n"] ** 3 / x["nu"])
    wk = {"set": "S60", "tag": j["tag"], "prec": "fp16", "n": j["n"], "nu": j["nu"], "U": j["U"], "wide": False}
    from wide_crossover import key as wkey
    c = compact(work(j))
    ref = rec[wkey(wk)]
    print(f"S60 fp16 N {j['n']} omega {c['omega']:.4f}: beta {c['beta']!r} against wide_crossover {ref['beta']!r}")
    assert c["betas"][0] == ref["betas"][0]


# --- analysis -----------------------------------------------------------------------------------------------

def _boot_one(a):
    from theory_fit import fit, scan_q
    chi, nu, b, q = a
    if q is None:
        f = scan_q(chi, nu, b, qs=QS)
        return -f["q"], f["x0"]
    return q, fit(chi / nu**q, b)["x0"]


def boot(rows, rng, q=None):
    """Crossover fit of beta(chi / nu^q); q profiled on QS when None.  Returns the fit on all rows and the
    bootstrap (over configurations) arrays of q and of the threshold X0 = (chi / nu^q)*."""
    from theory_fit import fit, scan_q
    chi = np.array([r["chi"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    b = np.array([r["beta"] for r in rows])

    def one(i):
        if q is None:
            f = scan_q(chi[i], nu[i], b[i], qs=QS)
            return -f["q"], f
        return q, fit(chi[i] / nu[i] ** q, b[i])

    q0, f0 = one(np.arange(len(b)))
    idx = [rng.integers(0, len(b), len(b)) for _ in range(NBOOT)]
    with ProcessPoolExecutor(BOOT_JOBS) as ex:
        res = list(ex.map(_boot_one, [(chi[i], nu[i], b[i], q) for i in idx], chunksize=8))
    out = {"q": q0, "x0": f0["x0"], "p": f0["p"], "rms": f0["rms"], "n": len(b)}
    if q is None:
        out["q_ci"] = [-f0["q_hi"], -f0["q_lo"]]
    bq, bx = [r[0] for r in res], [r[1] for r in res]
    out["q_boot"] = np.percentile(bq, [16, 84]).tolist()
    out["x0_boot"] = np.percentile(bx, [16, 84]).tolist()
    return out


def paired(A, B, w=0):
    """Per configuration: mean over replicas of beta_B - beta_A (same initial state and seed)."""
    idx = {(r["prec"], r["n"], round(r["nu"], 12), r["U"]): r for r in B}
    per = []
    for r in A:
        s = idx.get((r["prec"], r["n"], round(r["nu"], 12), r["U"]))
        if s is None:
            continue
        a, b = np.array(r["betas"][w], float), np.array(s["betas"][w], float)
        ok = np.isfinite(a) & np.isfinite(b)
        d = b[ok] - a[ok]
        per.append({"prec": r["prec"], "n": r["n"], "omega": r["omega"], "U": r["U"], "chi": r["chi"],
                    "X": r["chi"] / math.sqrt(r["nu"]), "bq": float(a[ok].mean()), "bl": float(b[ok].mean()),
                    "d": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0,
                    "r64q": r["r64"][w], "r64l": s["r64"][w], "frozen_q": r["frozen"], "frozen_l": s["frozen"],
                    "tag": r["tag"]})
    return per


def crossings(S, E, J):
    """Model-free threshold: along each fixed-chi N scan (U = 0.01, >= 3 rows), the nu at which beta crosses -1/2
    (linear interpolation in ln nu between the bracketing rows, scanning from large to small nu)."""
    L = ["## Fixed-chi N scans: nu* where beta crosses -1/2 (model-free)", "",
         "Each row: one chi of the N grid (U = 0.01); beta rises from about -1 at large nu to 0 at small nu.  nu* by "
         "linear interpolation in ln nu between the bracketing configurations; '> max' / '< min' when not "
         "bracketed.  Local q = d ln chi* / d ln nu between neighbouring chi levels.", "",
         "| equilibrium | prec | chi | configs | nu range | beta (large nu -> small nu) | nu* |", "|---|---|---|---|---|---|---|"]
    J["crossings"] = []
    for lin, lab in ((False, "full"), (True, "linear")):
        for prec in ("fp16", "bf16"):
            g = {}
            for r in S[lin] + E[lin]:
                if r["prec"] == prec and r["U"] == 0.01:
                    g.setdefault(round(r["chi"], 2), []).append(r)
            prev = None
            for chi, rows in sorted(g.items()):
                if len(rows) < 3:
                    continue
                rows = sorted(rows, key=lambda r: -r["nu"])
                b = [r["beta"] for r in rows]
                nus = [r["nu"] for r in rows]
                ns = None
                if b[0] > -0.5:
                    ns = "> max"
                elif max(b) <= -0.5:
                    ns = "< min"
                else:
                    i = max(k for k in range(len(b) - 1) if b[k] <= -0.5 < b[k + 1])
                    t = (-0.5 - b[i]) / (b[i + 1] - b[i])
                    ns = math.exp(math.log(nus[i]) + t * (math.log(nus[i + 1]) - math.log(nus[i])))
                txt = f"{ns:.3g}" if isinstance(ns, float) else ns
                if isinstance(ns, float) and prev is not None:
                    txt += f" (local q {math.log(chi / prev[0]) / math.log(ns / prev[1]):.2f})"
                if isinstance(ns, float):
                    prev = (chi, ns)
                L.append(f"| {lab} | {prec} | {chi:g} | {len(rows)} | {nus[0]:.3g}-{nus[-1]:.3g} | "
                         f"{' '.join(f'{x:+.2f}' for x in b)} | {txt} |")
                J["crossings"].append({"eq": lab, "prec": prec, "chi": chi, "nu_star": ns,
                                       "rows": [(r["n"], r["nu"], r["beta"]) for r in rows]})
    L.append("")
    return L


def analyse():
    from theory_fit import fit
    rs = rj("lineq_crossover.json")
    L = ["# Linear-equilibrium crossover scan (scripts/lineq_crossover.py)", "",
         "Linear equilibrium (no u^2 terms, theory_lab.Col(linear=True)) from the first collision; full and linear "
         "runs share the dithered initial state and seed.  beta of a linear run is measured against the fp64 run "
         "with the linear equilibrium.  q profiled on the unrestricted grid (-2.5 ... 2.5, step 0.05; 95 % "
         "likelihood-ratio interval) and bootstrapped over configurations (16-84 %, "
         f"{NBOOT} resamples); X0 = threshold of chi / nu^q (beta = -1/2 of beta = -1/(1 + (x/X0)^p)).", ""]
    J = {}
    rec = {(p["prec"], p["n"], round(p["omega"], 6), p["U"]): p for p in rj("second_var.json")["points"]
           if p["flow"] == "shear"}
    S = {lin: [r for r in rs if r["set"] == "S60" and r["linear"] == lin] for lin in (False, True)}
    E = {lin: [r for r in rs if r["set"] == "EXT" and r["linear"] == lin] for lin in (False, True)}
    d = [abs(r["beta"] - rec[(r["prec"], r["n"], round(r["omega"], 6), r["U"])]["beta"]) for r in S[False]
         if r["tag"] != "S" and rec[(r["prec"], r["n"], round(r["omega"], 6), r["U"])]["src"].startswith("runs")]
    L.append(f"Full-equilibrium S60 reruns against the committed second_var rows of the same seed (runs N / U only): "
             f"{len(d)} configurations, max |beta - record| = {max(d):.2g}.")
    w = {(r["n"], round(r["nu"], 12), r["U"]): r for r in rj("wide_crossover.json") if r["set"] == "S60"
         and not r["wide"]}
    dw = [r["betas"][0] == w[(r["n"], round(r["nu"], 12), r["U"])]["betas"][0] for r in S[False] if r["prec"] == "fp16"]
    L.append(f"fp16 full-equilibrium reruns equal to the wide_crossover fp16 rerun replica by replica: {sum(dw)} of "
             f"{len(dw)}.")
    L.append("")
    # fp64 decay rates: linear vs full
    pr = paired(S[False] + E[False], S[True] + E[True])
    dr = np.array([p["r64l"] / p["r64q"] - 1 for p in pr])
    L.append(f"fp64 decay rate, linear / full - 1 over [0.2, 1] ({len(dr)} configurations): median {np.median(dr):+.2e}, "
             f"range [{dr.min():+.2e}, {dr.max():+.2e}].")
    L.append("")
    # collapse
    L += ["## Collapse and thresholds", "",
          "Rows: S60 (0.3 <= chi <= 3) or S60 + EXT (chi up to 100 fp16, 30 bf16).  X0(q) = threshold of "
          "chi / nu^q at the profiled q; X0(1/2) = threshold of chi / sqrt(nu); chi*(nu = 1/18) = X0 (1/18)^q, the "
          "threshold in chi at omega = 1.5.", "",
          "| equilibrium | prec | rows | n | q (95 % LR) | q boot 16-84 % | X0(q) (16-84 %) | rms at q | "
          "X0(1/2) (16-84 %) | rms, q = 1/2 | chi*, q = 0 | rms, q = 0 | chi* at omega = 1.5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    J["fits"] = []
    for lin, lab in ((False, "full"), (True, "linear")):
        for prec in ("fp16", "bf16"):
            for rows_lab, rows in (("S60", [r for r in S[lin] if r["prec"] == prec]),
                                   ("S60 + EXT", [r for r in S[lin] + E[lin] if r["prec"] == prec])):
                fq = boot(rows, np.random.default_rng(11))
                fh = boot(rows, np.random.default_rng(11), q=0.5)
                f0 = fit(np.array([r["chi"] for r in rows]), np.array([r["beta"] for r in rows]))
                cs = fq["x0"] * (1 / 18) ** fq["q"]
                L.append(f"| {lab} | {prec} | {rows_lab} | {fq['n']} | {fq['q']:.2f} [{fq['q_ci'][0]:.2f}, "
                         f"{fq['q_ci'][1]:.2f}] | {fq['q_boot'][0]:.2f}-{fq['q_boot'][1]:.2f} | {fq['x0']:.3g} "
                         f"({fq['x0_boot'][0]:.3g}-{fq['x0_boot'][1]:.3g}) | {fq['rms']:.3f} | {fh['x0']:.3g} "
                         f"({fh['x0_boot'][0]:.3g}-{fh['x0_boot'][1]:.3g}) | {fh['rms']:.3f} | {f0['x0']:.3g} | {f0['rms']:.3f} | "
                         f"{cs:.3g} |")
                J["fits"].append({"eq": lab, "prec": prec, "rows": rows_lab, "free": fq, "half": fh, "chi_only": f0,
                                  "chi_star_omega15": cs})
    L.append("")
    L.append(f"FTCS control (Croci-Giles first-difference form): chi* in [{FTCS[0]}, {FTCS[1]}], independent of nu.")
    L.append("")
    L += crossings(S, E, J)
    # paired
    L += ["## Paired beta, linear - full (same initial state and seed, replica by replica, window [0.2, 1])", "",
          "| set | prec | configs | mean d | median d | configs with d > 3 s.e. | configs with d < -3 s.e. | "
          "frozen replicas full / linear |", "|---|---|---|---|---|---|---|---|"]
    J["paired"] = {}
    for sl, A, B in (("S60", S[False], S[True]), ("EXT", E[False], E[True])):
        for prec in ("fp16", "bf16"):
            per = paired([r for r in A if r["prec"] == prec], [r for r in B if r["prec"] == prec])
            if not per:
                continue
            dv = np.array([p["d"] for p in per])
            z = np.array([p["d"] / p["se"] if p["se"] > 0 else 0.0 for p in per])
            fq = sum(p["frozen_q"] for p in per)
            fl = sum(p["frozen_l"] for p in per)
            L.append(f"| {sl} | {prec} | {len(per)} | {dv.mean():+.3f} | {np.median(dv):+.3f} | {int(np.sum(z > 3))} | "
                     f"{int(np.sum(z < -3))} | {fq} / {fl} of {16 * len(per)} |")
            J["paired"][f"{sl} {prec}"] = per
    L.append("")
    for k, per in J["paired"].items():
        L += [f"### {k}: per configuration", "",
              "| N | omega | U | chi | chi/sqrt(nu) | beta full | beta linear | d | s.e.(d) | fp64 rate lin/full - 1 | "
              "frozen full, linear |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(per, key=lambda p: (p["X"], p["U"])):
            L.append(f"| {p['n']} | {p['omega']:.4f} | {p['U']:.4g} | {p['chi']:.3g} | {p['X']:.3g} | {p['bq']:+.4f} | "
                     f"{p['bl']:+.4f} | {p['d']:+.4f} | {p['se']:.4f} | {p['r64l'] / p['r64q'] - 1:+.1e} | "
                     f"{p['frozen_q']}, {p['frozen_l']} |")
        L.append("")
    # TRT
    T = [r for r in rs if r["set"] == "TRT"]
    if T:
        from theory_fit import fit
        th = [json.loads(x) for x in open(os.path.join(ROOT, "results", "theory_runs.jsonl"))]
        L += ["## TRT at fixed nu (omega = 1.5), linear equilibrium", "",
              "chi* = x0 of beta = -1/(1 + (chi_h/x0)^p) over the N scan (N = 8 ... 128), chi_h = nu k_h^2 / eps_u.  Full-equilibrium chi* from "
              "block decouple of results/theory_runs.jsonl (same fit).", "",
              "| prec | sigma_m | rows | chi* linear | p | chi* full | linear / full |", "|---|---|---|---|---|---|---|"]
        J["trt"] = []
        for prec in ("fp16", "bf16"):
            for sm in TRT_SM:
                rl = [r for r in T if r["prec"] == prec and abs(r["sigma_m"] - sm) < 1e-9 and r["beta"] is not None]
                rq = [r for r in th if r["block"] == "decouple" and r["prec"] == prec and abs(r["omega"] - 1.5) < 1e-6
                      and abs(r["sigma_m"] - sm) < 1e-9 and r["beta"] <= 0.1]
                chih = [r["nu"] * 4 * math.sin(math.pi / r["n"]) ** 2 / EPS[prec] for r in rl]  # as decouple
                fl = fit(np.array(chih), np.array([r["beta"] for r in rl]))
                fqq = fit(np.array([r["chi_h"] for r in rq]), np.array([r["beta"] for r in rq])) if len(rq) >= 4 else None
                cq = fqq["x0"] if fqq else float("nan")
                L.append(f"| {prec} | {sm} | {len(rl)} | {fl['x0']:.3g} | {fl['p']:.2f} | {cq:.3g} | "
                         f"{fl['x0'] / cq:.2f} |")
                J["trt"].append({"prec": prec, "sigma_m": sm, "chi_lin": fl["x0"], "p_lin": fl["p"], "chi_full": cq,
                                 "rows": [(r["n"], r["chi"], r["beta"], r["se"]) for r in sorted(rl, key=lambda r: r["n"])]})
        L.append("")
        L += ["| prec | sigma_m | N | chi | beta linear | s.e. | frozen |", "|---|---|---|---|---|---|---|"]
        for r in sorted(T, key=lambda r: (r["prec"], r["sigma_m"], r["chi"])):
            L.append(f"| {r['prec']} | {r['sigma_m']} | {r['n']} | {r['chi']:.3g} | {r['beta']:+.4f} | "
                     f"{(r['se'] or 0):.4f} | {r['frozen']} |")
        L.append("")
    with open(os.path.join(ROOT, "results", "lineq_crossover.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "lineq_crossover_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--only", default="S60,EXT,TRT")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "lineq_crossover.jsonl")
    if args.selftest:
        selftest()
        sys.exit()
    if args.analyse:
        analyse()
        sys.exit()
    if args.compact:
        rows = [compact(r) for r in load(raw).values()]
        json.dump(rows, open(os.path.join(ROOT, "results", "lineq_crossover.json"), "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/lineq_crossover.json")
        sys.exit()
    only = set(args.only.split(","))
    js = ((s60_jobs() if "S60" in only else []) + (ext_jobs() if "EXT" in only else [])
          + (trt_jobs() if "TRT" in only else []))
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"] ** 3 / j["nu"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            c = compact(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                              if k in ("set", "tag", "prec", "n", "omega", "U", "linear", "beta", "se", "frozen",
                                       "seconds")}), flush=True)

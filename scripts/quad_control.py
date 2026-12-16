"""Is the shift of the linear-equilibrium threshold caused by the rounding of the u^2 terms?  Clean controls.

    uv run python scripts/quad_control.py --selftest
    uv run python scripts/quad_control.py [--jobs 16] [--raw DIR] [--only S60,EXT,TRT]   # -> DIR/quad_control.jsonl
    uv run python scripts/quad_control.py --compact [--raw DIR]                          # -> results/quad_control.json
    uv run python scripts/quad_control.py --analyse                                      # -> results/quad_control.md
    uv run python scripts/quad_control.py --only DEC,BX,BGK [--raw DIR]                  # decomposition runs
    uv run python scripts/quad_control.py --decomp                                       # -> results/quad_decomp.md

Dropping the u^2 terms (``results/lineq_crossover.md``) removes their roundings but also zeroes three
populations of the shear wave in shifted storage and changes how the mass sum is rounded.  With
P_i = L_i + Q_i, L_i = 3 c.u, Q_i = 4.5 (c.u)^2 - 1.5 u^2 (``theory_lab.Col(qmode=...)``):

* ``exact`` (A): every operation rounded as in the full scheme except that Q_i is evaluated in fp64 from the
  rounded u and added to the rounded linear part, P_i = rnd(rnd(3 c.u) + Q_i).  Populations, mass sum and all
  other operations are those of the full scheme; only the roundings inside Q (and the mixed rounding of
  4.5 c.u + 3) are gone.
* ``only`` (B): everything in fp64 (populations stored in fp64) except the operations of Q_i, rounded to the
  target format in the order of the full scheme.

Decomposition of the full-to-linear gap (block ``DEC``, same S60 + EXT configurations; ``theory_lab.Col``
switches): (C) ``split``, Q rounded as in the full scheme but without the mixed rounding of 4.5 c.u + 3; (D)
``lin024``, P_0, P_2, P_4 as with the linear equilibrium (rnd(3 c.u)); (E) ``mass64``, mass sum m and R, drho,
rho in fp64; and the combinations AD, AE, DE, ADE.  Block ``BX``: 38 more bf16 shear configurations (chi in
{0.5, 0.75, 1.25, 2.5} on the grid of ``second_var_runs.chi_rows``; U scans at (N, omega) = (22, 1.5) and
(12, 1.8), the bf16 counterparts of the fp16 U points) with every equilibrium including linear.  Block ``BGK``:
plain BGK N scans at fixed omega = 1.5 and 1.9 over the TRT N grid, full, A and linear.

Configurations, seeds, replicas (16), NE = 2 and windows are those of ``scripts/lineq_crossover.py`` (S60, EXT;
TRT for A only); the full-equilibrium runs are repeated here and must equal its rows replica by replica, so A
and B are paired with full and linear on the same initial state.  beta against the fp64 run (the exact decay
rate is the same for all four equilibria, see ``results/lineq_crossover.md``).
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

from lineq_crossover import (EPS, FTCS, NE, SAMPLES, TRT_NS, TRT_SM, WINDOWS, boot, compact, ext_jobs,  # noqa: E402
                             key, paired, rates, rj, s60_jobs, trt_jobs)

EQS = ("full", "exact", "only")
NEW = ("C", "D", "E", "AD", "AE", "DE", "ADE")
VAR = {"full": {}, "linear": {"linear": True}, "exact": {"qmode": "exact"}, "only": {"qmode": "only"},
       "C": {"qmode": "split"}, "D": {"lin024": True}, "E": {"mass64": True},
       "AD": {"qmode": "exact", "lin024": True}, "AE": {"qmode": "exact", "mass64": True},
       "DE": {"lin024": True, "mass64": True}, "ADE": {"qmode": "exact", "lin024": True, "mass64": True}}
LAB = {"full": "full", "linear": "linear", "exact": "(A) exact-Q", "only": "(B) only-Q-rounded",
       "C": "(C) no mixed +3", "D": "(D) P0,2,4 linear", "E": "(E) mass fp64", "AD": "A+D", "AE": "A+E",
       "DE": "D+E", "ADE": "A+D+E"}
BX_CHI = (0.5, 0.75, 1.25, 2.5)
BX_U = ((22, 1.5), (12, 1.8))
BGK_OMEGA = (1.5, 1.9)
NPERM = 200000


def jobs(only):
    out = []
    for block, src in (("S60", s60_jobs), ("EXT", ext_jobs)):
        if block in only:
            out += [{**{k: v for k, v in j.items() if k != "linear"}, "eq": eq} for j in src() if not j["linear"]
                    for eq in EQS]
    if "TRT" in only:
        out += [{**{k: v for k, v in j.items() if k != "linear"}, "eq": "exact"} for j in trt_jobs()]
    if "DEC" in only:
        out += [{**{k: v for k, v in j.items() if k != "linear"}, "eq": eq} for j in s60_jobs() + ext_jobs()
                if not j["linear"] for eq in NEW]
    if "BX" in only:
        out += [{**j, "eq": eq} for j in bx_points() for eq in ("full", "linear") + EQS[1:] + NEW]
    if "BGK" in only:
        import second_var_runs as SV
        out += [{"set": "BGK", "tag": "G", "prec": p, "n": n, "nu": SV.nu_of(om), "U": 0.01, "eq": eq}
                for p in EPS for om in BGK_OMEGA for n in TRT_NS[p] for eq in ("full", "exact", "linear")]
    return out


def bx_points():
    import second_var_runs as SV
    out = [{"set": "BX", "tag": "B", "prec": "bf16", "n": n, "nu": nu, "U": 0.01}
           for _, n, nu in SV.chi_rows("shear", "bf16", BX_CHI, 512)]
    out += [{"set": "BX", "tag": "B", "prec": "bf16", "n": n, "nu": SV.nu_of(om), "U": u}
            for n, om in BX_U for u in SV.U_SCAN]
    return out


def history(prec, j, reps, steps, every):
    from theory_lab import Col
    kw = {} if prec == "fp64" else VAR[j["eq"]]
    c = Col(prec, j["n"], j["nu"], U=j["U"], reps=reps, tag=j["tag"], sigma_m=j.get("sigma_m", -1.0), **kw)
    ts, amps = [0], [c.amp()]
    while c.t < steps:
        c.step(min(every, steps - c.t))
        ts.append(c.t)
        amps.append(c.amp())
    return np.array(ts), np.array(amps)


def work(j):
    t0 = time.time()
    from second_var_runs import job, lam0
    lam = lam0(job(j["tag"], "shear", j["prec"], j["n"], j["nu"], U=j["U"]))
    steps = math.ceil(NE / lam)
    every = max(1, steps // SAMPLES)
    t, a = history(j["prec"], j, 16, steps, every)
    t64, a64 = history("fp64", j, 1, steps, every)
    ws, r64 = [], []
    for w in WINDOWS:
        r = rates(t64, a64, w, lam)[0]
        r64.append(float(r))
        ws.append((rates(t, a, w, lam) / r - 1).tolist())
    frozen = int(np.sum(a[-1] == a[-2]))
    return {**j, "linear": False, "key": key(j), "omega": 1 / (3 * j["nu"] + 0.5), "chi": lam / EPS[j["prec"]],
            "lam": lam, "steps": steps, "r64": r64, "betas": ws, "frozen": frozen, "seconds": time.time() - t0}


def compact_q(r):
    c = compact(r)
    c["eq"] = r["eq"]
    del c["linear"]
    return c


def selftest():
    """The full-equilibrium path here equals the lineq_crossover full row of one configuration replica by
    replica, and the exact-Q run starts from the same state."""
    rec = {(r["set"], r["prec"], r["n"], round(r["nu"], 12), r["U"]): r for r in rj("lineq_crossover.json")
           if not r["linear"] and r["set"] in ("S60", "EXT")}
    j = min((x for x in jobs({"S60"}) if x["prec"] == "bf16" and x["eq"] == "full"),
            key=lambda x: x["n"] ** 3 / x["nu"])
    c = compact_q(work(j))
    ref = rec[("S60", "bf16", j["n"], round(j["nu"], 12), j["U"])]
    print(f"S60 bf16 N {j['n']} omega {c['omega']:.4f}: beta {c['beta']!r} against lineq_crossover {ref['beta']!r}")
    assert c["betas"] == ref["betas"]
    a = compact_q(work({**j, "eq": "exact"}))
    print(f"  exact-Q beta {a['beta']:+.4f}")


# --- analysis -----------------------------------------------------------------------------------------------

def signflip(d, rng):
    """Two-sided sign-flip permutation test of mean(d) = 0 over configurations (paired, exact for n <= 16)."""
    d = np.asarray(d)
    n = len(d)
    obs = abs(d.mean())
    if n <= 16:
        s = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        s = rng.choice((-1, 1), size=(NPERM, n))
    return float(np.mean(np.abs((s * d).mean(axis=1)) >= obs - 1e-15))


def wilcoxon(d):
    """Wilcoxon signed-rank, normal approximation with tie correction; returns (W+, z, two-sided p)."""
    d = np.asarray([x for x in d if x != 0.0])
    n = len(d)
    order = np.argsort(np.abs(d))
    ranks = np.empty(n)
    a = np.abs(d)[order]
    i = 0
    while i < n:
        k = i
        while k + 1 < n and a[k + 1] == a[i]:
            k += 1
        ranks[order[i:k + 1]] = 0.5 * (i + k) + 1
        i = k + 1
    wp = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    _, cnt = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - np.sum(cnt**3 - cnt) / 48
    z = (wp - mu) / math.sqrt(var)
    return float(wp), float(z), float(math.erfc(abs(z) / math.sqrt(2)))


def bootmean(d, rng, nb=10000):
    d = np.asarray(d)
    m = d[rng.integers(0, len(d), (nb, len(d)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5]).tolist()


def analyse():
    from theory_fit import fit
    rs = rj("quad_control.json")
    lq = rj("lineq_crossover.json")
    rows = {eq: {s: [r for r in rs if r["eq"] == eq and r["set"] == s] for s in ("S60", "EXT", "TRT")} for eq in EQS}
    rows["linear"] = {s: [r for r in lq if r["linear"] and r["set"] == s] for s in ("S60", "EXT", "TRT")}
    L = ["# Quadratic-term controls of the crossover (scripts/quad_control.py)", "",
         "P_i = L_i + Q_i, L_i = 3 c.u, Q_i = 4.5 (c.u)^2 - 1.5 u^2.  (A) exact-Q: all operations rounded as in the "
         "full scheme except Q_i, evaluated in fp64 from the rounded u, P_i = rnd(rnd(3 c.u) + Q_i).  (B) "
         "only-Q-rounded: everything in fp64 (populations too) except the operations of Q_i, rounded to the target "
         "format.  Linear: no u^2 terms (results/lineq_crossover.json).  Same initial state, seed and 16 replicas "
         "for all four; window lambda_64 t in [0.2, 1].", ""]
    J = {}
    # bit-identity of the full reruns
    rec = {(r["set"], r["prec"], r["n"], round(r["nu"], 12), r["U"]): r for r in lq if not r["linear"]}
    same = [r["betas"] == rec[(r["set"], r["prec"], r["n"], round(r["nu"], 12), r["U"])]["betas"]
            for s in ("S60", "EXT") for r in rows["full"][s]]
    L.append(f"Full-equilibrium reruns equal to the lineq_crossover rows replica by replica (both windows): "
             f"{sum(same)} of {len(same)}.")
    L.append("")
    # fits
    L += ["## Collapse and thresholds", "",
          "q profiled on -2.5 ... 2.5 (95 % likelihood-ratio interval), configuration bootstrap 16-84 % (200 "
          "resamples).  X0(1/2) = threshold of chi / sqrt(nu) (beta = -1/2).  chi* at omega = 1.5 = X0(q) "
          "(1/18)^q.", "",
          "| equilibrium | prec | rows | n | q (95 % LR) | q boot 16-84 % | X0(1/2) (16-84 %) | rms, q = 1/2 | "
          "chi* at omega = 1.5 | min beta |", "|---|---|---|---|---|---|---|---|---|---|"]
    J["fits"] = []
    for eq in ("full", "linear", "exact", "only"):
        for prec in ("fp16", "bf16"):
            for rl, sets in (("S60", ("S60",)), ("S60 + EXT", ("S60", "EXT"))):
                rr = [r for s in sets for r in rows[eq][s] if r["prec"] == prec]
                if not rr:
                    continue
                mb = min(r["beta"] for r in rr)
                if mb > -0.5:  # never crosses: no threshold
                    L.append(f"| {LAB[eq]} | {prec} | {rl} | {len(rr)} | - | - | < {min(r['chi'] / math.sqrt(r['nu']) for r in rr):.3g} | - | - | {mb:+.3f} |")
                    J["fits"].append({"eq": eq, "prec": prec, "rows": rl, "n": len(rr), "min_beta": mb})
                    continue
                fq = boot(rr, np.random.default_rng(11))
                fh = boot(rr, np.random.default_rng(11), q=0.5)
                cs = fq["x0"] * (1 / 18) ** fq["q"]
                L.append(f"| {LAB[eq]} | {prec} | {rl} | {fq['n']} | {fq['q']:.2f} [{fq['q_ci'][0]:.2f}, "
                         f"{fq['q_ci'][1]:.2f}] | {fq['q_boot'][0]:.2f}-{fq['q_boot'][1]:.2f} | {fh['x0']:.3g} "
                         f"({fh['x0_boot'][0]:.3g}-{fh['x0_boot'][1]:.3g}) | {fh['rms']:.3f} | {cs:.3g} | {mb:+.3f} |")
                J["fits"].append({"eq": eq, "prec": prec, "rows": rl, "free": fq, "half": fh,
                                  "chi_star_omega15": cs, "min_beta": mb})
    L.append("")
    L.append(f"FTCS control: chi* in [{FTCS[0]}, {FTCS[1]}], independent of nu.")
    L.append("")
    # paired
    rng = np.random.default_rng(5)
    L += ["## Paired beta differences (same initial state and seed; per configuration the replica mean)", "",
          "d = beta_X - beta_Y per configuration; mean with configuration-bootstrap 95 % interval; sign-flip "
          "permutation test of mean d = 0 over configurations (exact for n <= 16) and Wilcoxon signed-rank (normal "
          "approximation); counts of configurations with |d| > 3 s.e. (replica s.e.).  Shift fraction = "
          "median over configurations with |beta_lin - beta_full| > 0.1 of (beta_A - beta_full) / "
          "(beta_lin - beta_full): 0 = A behaves as full, 1 = A reproduces the linear shift.", "",
          "| X - Y | set | prec | configs | mean d (95 %) | median d | d > 3 s.e. | d < -3 s.e. | p sign-flip | "
          "p Wilcoxon | shift fraction (n) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    J["paired"] = {}
    for X, Y in (("exact", "full"), ("exact", "linear"), ("linear", "full"), ("only", "full")):
        for s in ("S60", "S60 + EXT"):
            sets = ("S60",) if s == "S60" else ("S60", "EXT")
            for prec in ("fp16", "bf16"):
                A = [r for t in sets for r in rows[Y][t] if r["prec"] == prec]
                B = [r for t in sets for r in rows[X][t] if r["prec"] == prec]
                per = paired(A, B)
                dv = np.array([p["d"] for p in per])
                z = np.array([p["d"] / p["se"] if p["se"] > 0 else 0.0 for p in per])
                ci = bootmean(dv, rng)
                pf = signflip(dv, rng)
                _, _, pw = wilcoxon(dv)
                fr = ""
                if (X, Y) == ("exact", "full"):
                    F = {_k(r): r["beta"] for t in sets for r in rows["linear"][t] if r["prec"] == prec}
                    fs = [(p["bl"] - p["bq"]) / (F[_k(p)] - p["bq"]) for p in per if abs(F[_k(p)] - p["bq"]) > 0.1]
                    fr = f"{np.median(fs):.2f} ({len(fs)})" if fs else "-"
                    J.setdefault("shift_fraction", {})[f"{s} {prec}"] = fs
                L.append(f"| {LAB[X]} - {LAB[Y]} | {s} | {prec} | {len(per)} | {dv.mean():+.3f} [{ci[0]:+.3f}, "
                         f"{ci[1]:+.3f}] | {np.median(dv):+.3f} | {int(np.sum(z > 3))} | {int(np.sum(z < -3))} | "
                         f"{pf:.2g} | {pw:.2g} | {fr} |")
                J["paired"][f"{X}-{Y} {s} {prec}"] = per
    L.append("")
    # per configuration table, all four
    for s in ("S60", "EXT"):
        for prec in ("fp16", "bf16"):
            idx = {eq: {_k(r): r for r in rows[eq][s] if r["prec"] == prec}
                   for eq in ("full", "linear", "exact", "only")}
            L += [f"### {s} {prec}: beta per configuration (replica mean; frozen replicas in brackets)", "",
                  "| N | omega | U | chi | chi/sqrt(nu) | full | linear | (A) exact-Q | (B) only-Q | A - full (s.e.) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            per = {_k(p): p for p in J["paired"][f"exact-full S60 + EXT {prec}"]}
            for k, r in sorted(idx["full"].items(), key=lambda kv: (kv[1]["chi"] / math.sqrt(kv[1]["nu"]), kv[0][2])):
                c = [idx[eq].get(k) for eq in ("full", "linear", "exact", "only")]
                cell = lambda x: f"{x['beta']:+.4f} [{x['frozen']}]" if x else "-"  # noqa: E731
                p = per.get(k)
                L.append(f"| {r['n']} | {r['omega']:.4f} | {r['U']:.4g} | {r['chi']:.3g} | "
                         f"{r['chi'] / math.sqrt(r['nu']):.3g} | " + " | ".join(cell(x) for x in c) +
                         (f" | {p['d']:+.4f} ({p['se']:.4f}) |" if p else " | - |"))
            L.append("")
    # (B) summary
    ob = [r for s in ("S60", "EXT") for r in rows["only"][s]]
    if ob:
        bb = np.array([r["beta"] for r in ob])
        L += ["## (B) only-Q-rounded", "",
              f"{len(ob)} configurations: beta in [{bb.min():+.4f}, {bb.max():+.4f}], median {np.median(bb):+.4f}, "
              f"mean |beta| {np.abs(bb).mean():.4f}; frozen replicas {sum(r['frozen'] for r in ob)} of "
              f"{16 * len(ob)}.", ""]
        J["only"] = {"min": float(bb.min()), "max": float(bb.max()), "median": float(np.median(bb))}
    # TRT
    T = rows["exact"]["TRT"]
    if T:
        th = [json.loads(x) for x in open(os.path.join(ROOT, "results", "theory_runs.jsonl"))]
        lt = rj("lineq_crossover_fit.json")["trt"]
        L += ["## TRT at fixed nu (omega = 1.5), (A) exact-Q", "",
              "chi* = x0 of beta = -1/(1 + (chi_h/x0)^p) over the N scan, chi_h = nu k_h^2 / eps_u (as "
              "results/lineq_crossover.md).  Full: block decouple of results/theory_runs.jsonl; linear: "
              "results/lineq_crossover_fit.json.", "",
              "| prec | sigma_m | rows | chi* (A) | p | chi* full | chi* linear | A / full |", "|---|---|---|---|---|---|---|---|"]
        J["trt"] = []
        for prec in ("fp16", "bf16"):
            for sm in TRT_SM:
                ra = [r for r in T if r["prec"] == prec and abs(r["sigma_m"] - sm) < 1e-9 and r["beta"] is not None]
                rq = [r for r in th if r["block"] == "decouple" and r["prec"] == prec and abs(r["omega"] - 1.5) < 1e-6
                      and abs(r["sigma_m"] - sm) < 1e-9 and r["beta"] <= 0.1]
                chih = [r["nu"] * 4 * math.sin(math.pi / r["n"]) ** 2 / EPS[prec] for r in ra]
                fa = fit(np.array(chih), np.array([r["beta"] for r in ra]))
                cq = fit(np.array([r["chi_h"] for r in rq]), np.array([r["beta"] for r in rq]))["x0"]
                cl = next(x["chi_lin"] for x in lt if x["prec"] == prec and abs(x["sigma_m"] - sm) < 1e-9)
                L.append(f"| {prec} | {sm} | {len(ra)} | {fa['x0']:.3g} | {fa['p']:.2f} | {cq:.3g} | {cl:.3g} | "
                         f"{fa['x0'] / cq:.2f} |")
                J["trt"].append({"prec": prec, "sigma_m": sm, "chi_exact": fa["x0"], "p": fa["p"], "chi_full": cq,
                                 "chi_lin": cl, "rows": [(r["n"], r["chi"], r["beta"], r["se"], r["frozen"])
                                                         for r in sorted(ra, key=lambda r: r["n"])]})
        L.append("")
    with open(os.path.join(ROOT, "results", "quad_control.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "quad_control_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))


def _k(r):
    return (r["n"], round(r["omega"], 9), r["U"])


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", default="S60,EXT,TRT")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--decomp", action="store_true")
    ap.add_argument("--decomp-bgk", action="store_true")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "quad_control.jsonl")
    if args.selftest:
        selftest()
        sys.exit()
    if args.analyse:
        analyse()
        sys.exit()
    if args.decomp:
        from quad_decomp import decomp
        decomp()
        sys.exit()
    if args.decomp_bgk:
        from quad_decomp import bgk_only
        bgk_only()
        sys.exit()
    if args.compact:
        rows = [compact_q(r) for r in load(raw).values()]
        json.dump(rows, open(os.path.join(ROOT, "results", "quad_control.json"), "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/quad_control.json")
        sys.exit()
    js = jobs(set(args.only.split(",")))
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"] ** 3 / j["nu"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            c = compact_q(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                              if k in ("set", "prec", "n", "omega", "U", "eq", "beta", "se", "frozen", "seconds")}),
                  flush=True)

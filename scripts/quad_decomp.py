"""Decomposition of the full-to-linear threshold gap and BGK fixed-omega scans (analysis of scripts/quad_control.py).

    uv run python scripts/quad_control.py --decomp      # -> results/quad_decomp.md, results/quad_decomp_fit.json

Rows: results/quad_control.json (full, A, B, C, D, E and combinations; BX bf16 rows with linear; BGK) and the
linear rows of results/lineq_crossover.json (S60, EXT).  Every equilibrium is fitted on the same configurations,
and the configuration bootstrap uses the same resampled indices for all of them, so differences of ln X0 and q
between equilibria carry paired bootstrap intervals.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lineq_crossover import BOOT_JOBS, EPS, NBOOT, QS, TRT_NS, TRT_SM, _boot_one, paired, rj
from quad_control import BGK_OMEGA, LAB, bootmean, signflip, wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORDER = ("full", "C", "exact", "D", "E", "AD", "AE", "DE", "ADE", "linear", "only")
STEPS = (("full", "C", "mixed rounding of 4.5 c.u + 3"),
         ("C", "exact", "Q's own roundings"),
         ("full", "exact", "all roundings inside Q (A)"),
         ("full", "E", "mass sum fp64 (E alone)"),
         ("exact", "AE", "mass sum fp64, after A"),
         ("AE", "linear", "remainder: the Q values themselves (exact), absent in linear"),
         ("full", "linear", "total"),
         ("full", "D", "P0, P2, P4 linear (D alone; breaks mass conservation)"),
         ("exact", "AD", "P0, P2, P4 linear, after A (breaks mass conservation)"),
         ("AE", "ADE", "P0, P2, P4 linear, after A+E (breaks mass conservation)"))


def _k(r):
    return (r["n"], round(r["omega"], 9), r["U"])


def rowsets():
    rs = rj("quad_control.json")
    lq = rj("lineq_crossover.json")
    by = {}
    for r in rs:
        by.setdefault((r["eq"], r["set"], r["prec"]), []).append(r)
    for r in lq:
        if r["linear"] and r["set"] in ("S60", "EXT"):
            by.setdefault(("linear", r["set"], r["prec"]), []).append(r)
    sets = {("fp16", "S60"): ("S60",), ("fp16", "S60 + EXT"): ("S60", "EXT"),
            ("bf16", "S60 + BX"): ("S60", "BX"), ("bf16", "S60 + BX + EXT"): ("S60", "BX", "EXT")}
    out = {}
    for (prec, lab), ss in sets.items():
        per = {}
        for eq in ORDER:
            d = {}
            for s in ss:
                for r in by.get((eq, s, prec), []):
                    assert _k(r) not in d, (eq, s, _k(r))
                    d[_k(r)] = r
            per[eq] = d
        common = sorted(set.intersection(*(set(d) for d in per.values())))
        out[(prec, lab)] = {eq: [per[eq][k] for k in common] for eq in ORDER}
    return out


def fitboot(rows, idx):
    """Free-q and q = 1/2 fits plus bootstrap arrays over the given resampled indices."""
    from theory_fit import fit, scan_q
    chi = np.array([r["chi"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    f = scan_q(chi, nu, b, qs=QS)
    fh = fit(chi / np.sqrt(nu), b)
    with ProcessPoolExecutor(BOOT_JOBS) as ex:
        bq = list(ex.map(_boot_one, [(chi[i], nu[i], b[i], None) for i in idx], chunksize=8))
        bh = list(ex.map(_boot_one, [(chi[i], nu[i], b[i], 0.5) for i in idx], chunksize=8))
    return {"q": -f["q"], "q_ci": [-f["q_hi"], -f["q_lo"]], "x0q": f["x0"], "rms_q": f["rms"], "x0h": fh["x0"],
            "rms_h": fh["rms"], "bq": np.array([x[0] for x in bq]), "bx0q": np.array([x[1] for x in bq]),
            "bx0h": np.array([x[1] for x in bh]), "n": len(b), "min_beta": float(b.min())}


def crossing(xs, bs):
    """x where beta first falls to -1/2 coming from large x (beta about 0), log interpolation."""
    o = np.argsort(xs)[::-1]
    x, b = np.asarray(xs)[o], np.asarray(bs)[o]
    if b[0] <= -0.5:
        return "> max"
    k = next((k for k in range(1, len(b)) if b[k] <= -0.5), None)
    if k is None:
        return "< min"
    t = (-0.5 - b[k - 1]) / (b[k] - b[k - 1])
    return math.exp(math.log(x[k - 1]) + t * (math.log(x[k]) - math.log(x[k - 1])))


def bgk_section(F, J):
    """BGK fixed-omega table; F maps 'prec rows eq' to a free-q fit with x0q and q."""
    from theory_fit import fit
    L = []
    G = [r for r in rj("quad_control.json") if r["set"] == "BGK"]
    if G:
        th = [json.loads(x) for x in open(os.path.join(ROOT, "results", "theory_runs.jsonl"))]
        lt = rj("lineq_crossover_fit.json")["trt"]
        T = [r for r in rj("quad_control.json") if r["set"] == "TRT"]
        L += ["## BGK at fixed omega: N scans (U = 0.01, N grid of the TRT scans)", "",
              "chi*_h = x0 of beta = -1/(1 + (chi_h/x0)^p) over the N scan, chi_h = nu k_h^2 / eps_u (as the TRT "
              "table); model-free = chi_h where beta first falls to -1/2 coming from large chi_h (log interpolation; fp16 at omega = 1.9 is not monotone at small chi_h, see the rows).  TRT columns: chi*_h at "
              "omega = 1.5 for sigma_m = 0.1 / 0.5 / 1 (full: block decouple of results/theory_runs.jsonl; A: "
              "results/quad_control.md; linear: results/lineq_crossover_fit.json).  Global = X0(q) nu^q from the "
              "free-q fit (fp16 S60 + EXT, bf16 S60 + BX + EXT), in the analytic chi; BGK fit in chi for "
              "comparison.", "",
              "| prec | omega | equilibrium | rows | chi*_h BGK (p) | model-free | TRT 0.1 / 0.5 / 1 | chi* BGK (chi) | "
              "global fit chi* |", "|---|---|---|---|---|---|---|---|---|"]
        J["bgk"] = []
        for prec in EPS:
            glab = "S60 + EXT" if prec == "fp16" else "S60 + BX + EXT"
            for om in BGK_OMEGA:
                for eq in ("full", "exact", "linear"):
                    rr = sorted([r for r in G if r["prec"] == prec and abs(r["omega"] - om) < 1e-6 and r["eq"] == eq],
                                key=lambda r: r["n"])
                    chih = np.array([r["nu"] * 4 * math.sin(math.pi / r["n"]) ** 2 / EPS[prec] for r in rr])
                    b = np.array([r["beta"] for r in rr])
                    fh = fit(chih, b)
                    fc = fit(np.array([r["chi"] for r in rr]), b)
                    mf = crossing(chih, b)
                    trt = "-"
                    if abs(om - 1.5) < 1e-9:
                        vals = []
                        for sm in TRT_SM:
                            if eq == "full":
                                rq = [r for r in th if r["block"] == "decouple" and r["prec"] == prec
                                      and abs(r["omega"] - 1.5) < 1e-6 and abs(r["sigma_m"] - sm) < 1e-9 and r["beta"] <= 0.1]
                                vals.append(fit(np.array([r["chi_h"] for r in rq]), np.array([r["beta"] for r in rq]))["x0"])
                            elif eq == "exact":
                                ra = [r for r in T if r["prec"] == prec and abs(r["sigma_m"] - sm) < 1e-9]
                                vals.append(fit(np.array([r["nu"] * 4 * math.sin(math.pi / r["n"]) ** 2 / EPS[prec]
                                                          for r in ra]), np.array([r["beta"] for r in ra]))["x0"])
                            else:
                                vals.append(next(x["chi_lin"] for x in lt if x["prec"] == prec
                                                 and abs(x["sigma_m"] - sm) < 1e-9))
                        trt = " / ".join(f"{v:.3g}" for v in vals)
                    g = F.get(f"{prec} {glab} {eq}")
                    nu = rr[0]["nu"]
                    gl = g["x0q"] * nu ** g["q"] if g else float("nan")
                    mft = f"{mf:.3g}" if isinstance(mf, float) else mf
                    L.append(f"| {prec} | {om} | {LAB[eq]} | {len(rr)} | {fh['x0']:.3g} ({fh['p']:.2f}) | {mft} | {trt} | "
                             f"{fc['x0']:.3g} | {gl:.3g} |")
                    J["bgk"].append({"prec": prec, "omega": om, "eq": eq, "chi_h_star": fh["x0"], "p": fh["p"],
                                     "model_free": mf, "chi_star": fc["x0"], "global": gl, "trt": trt,
                                     "rows": [(r["n"], r["chi"], r["beta"], r["se"], r["frozen"]) for r in rr]})
        L.append("")
        L += ["| prec | omega | N | chi | beta full | beta A | beta linear |", "|---|---|---|---|---|---|---|"]
        for prec in EPS:
            for om in BGK_OMEGA:
                for n in TRT_NS[prec]:
                    c = {r["eq"]: r for r in G if r["prec"] == prec and abs(r["omega"] - om) < 1e-6 and r["n"] == n}
                    L.append(f"| {prec} | {om} | {n} | {c['full']['chi']:.3g} | {c['full']['beta']:+.4f} | "
                             f"{c['exact']['beta']:+.4f} | {c['linear']['beta']:+.4f} |")
        L.append("")
    return L


def bgk_only():
    """Rewrite only the BGK section of results/quad_decomp.md from the saved fits (no bootstrap)."""
    path = os.path.join(ROOT, "results", "quad_decomp.md")
    J = rj("quad_decomp_fit.json")
    md = open(path, encoding="utf-8").read()
    head = md[:md.index("## BGK at fixed omega")]
    L = bgk_section(J["fits"], J)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(head + "\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "quad_decomp_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))


def decomp():
    from theory_fit import fit
    R = rowsets()
    L = ["# Decomposition of the full-to-linear threshold gap (scripts/quad_decomp.py)", "",
         "Variants (theory_lab.Col, shifted int36, BGK, RNE; same configurations, seeds and initial states): (A) "
         "exact-Q, P_i = rnd(rnd(3 c.u) + Q_i) with Q_i in fp64; (C) no mixed rounding, P_i = rnd(rnd(3 c.u) + "
         "rnd(rnd(rnd(4.5 c.u) c.u) - b)); (D) P_0, P_2, P_4 = rnd(3 c.u) as with the linear equilibrium; (E) mass "
         "sum m and R, drho, rho in fp64; combinations AD, AE, DE, ADE; (B) only Q rounded (fp64 elsewhere).  "
         "fp16 rows: S60 (48) and EXT (23); bf16 rows: S60 (12), BX (38 new configurations) and EXT (14).  "
         f"Configuration bootstrap with the same {NBOOT} resampled index sets for every equilibrium (paired "
         "intervals for differences); q profiled on -2.5 ... 2.5 (95 % likelihood-ratio interval).", ""]
    J = {"fits": {}, "steps": {}, "paired": {}}
    L += ["## Fits", "",
          "X0(1/2) = threshold of chi / sqrt(nu); chi* at omega = 1.5 = X0(q) (1/18)^q.", "",
          "| prec | rows | n | equilibrium | q (95 % LR) | q boot 16-84 % | X0(1/2) (16-84 %) | rms, q = 1/2 | "
          "chi* at omega = 1.5 |", "|---|---|---|---|---|---|---|---|---|"]
    F = {}
    for (prec, lab), per in R.items():
        n = len(per["full"])
        rng = np.random.default_rng(11)
        idx = [rng.integers(0, n, n) for _ in range(NBOOT)]
        for eq in ORDER:
            rows = per[eq]
            if min(r["beta"] for r in rows) > -0.5:
                L.append(f"| {prec} | {lab} | {n} | {LAB[eq]} | - | - | no threshold (min beta "
                         f"{min(r['beta'] for r in rows):+.3f}) | - | - |")
                continue
            f = fitboot(rows, idx)
            F[(prec, lab, eq)] = f
            cs = f["x0q"] * (1 / 18) ** f["q"]
            L.append(f"| {prec} | {lab} | {n} | {LAB[eq]} | {f['q']:.2f} [{f['q_ci'][0]:.2f}, {f['q_ci'][1]:.2f}] | "
                     f"{np.percentile(f['bq'], 16):.2f}-{np.percentile(f['bq'], 84):.2f} | {f['x0h']:.3g} "
                     f"({np.percentile(f['bx0h'], 16):.3g}-{np.percentile(f['bx0h'], 84):.3g}) | {f['rms_h']:.3f} | "
                     f"{cs:.3g} |")
            J["fits"][f"{prec} {lab} {eq}"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}
    L.append("")
    # attribution
    L += ["## Attribution of the shift", "",
          "d ln X0 = ln X0(1/2)[to] - ln X0(1/2)[from] (positive: threshold raised), with the paired bootstrap 95 % "
          "interval; share = d ln X0 / total (full -> linear).  d q likewise (free-q fits).", "",
          "| prec | rows | step | from -> to | d ln X0 (95 %) | share | d q (95 %) |", "|---|---|---|---|---|---|---|"]
    for (prec, lab) in R:
        tot = math.log(F[(prec, lab, "linear")]["x0h"] / F[(prec, lab, "full")]["x0h"])
        for a, b, what in STEPS:
            if (prec, lab, a) not in F or (prec, lab, b) not in F:
                L.append(f"| {prec} | {lab} | {what} | {LAB[a]} -> {LAB[b]} | no threshold in one of the two | - | - |")
                continue
            fa, fb = F[(prec, lab, a)], F[(prec, lab, b)]
            d = math.log(fb["x0h"] / fa["x0h"])
            bd = np.log(fb["bx0h"] / fa["bx0h"])
            dq = fb["q"] - fa["q"]
            bdq = fb["bq"] - fa["bq"]
            L.append(f"| {prec} | {lab} | {what} | {LAB[a]} -> {LAB[b]} | {d:+.3f} [{np.percentile(bd, 2.5):+.3f}, "
                     f"{np.percentile(bd, 97.5):+.3f}] | {d / tot:.2f} | {dq:+.2f} [{np.percentile(bdq, 2.5):+.2f}, "
                     f"{np.percentile(bdq, 97.5):+.2f}] |")
            J["steps"][f"{prec} {lab} {a}->{b}"] = {"dlnx0": d, "dlnx0_ci": np.percentile(bd, [2.5, 97.5]).tolist(),
                                                    "share": d / tot, "dq": dq,
                                                    "dq_ci": np.percentile(bdq, [2.5, 97.5]).tolist()}
    L.append("")
    # paired beta
    rng = np.random.default_rng(5)
    L += ["## Paired beta differences (replica means per configuration, window [0.2, 1])", "",
          "d = beta_X - beta_Y; configuration-bootstrap 95 % interval of the mean; sign-flip permutation test and "
          "Wilcoxon signed-rank over configurations; configurations with |d| > 3 s.e. (replica s.e.).", "",
          "| prec | rows | X - Y | configs | mean d (95 %) | median d | d > 3 s.e. | d < -3 s.e. | p sign-flip | "
          "p Wilcoxon |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (prec, lab), per in R.items():
        if lab not in ("S60", "S60 + BX"):
            continue
        for X, Y in [(eq, "full") for eq in ORDER[1:]] + [(eq, "linear") for eq in ("exact", "AD", "AE", "ADE")] + [("C", "exact"), ("AE", "exact")]:
            pr = paired(per[Y], per[X])
            dv = np.array([p["d"] for p in pr])
            z = np.array([p["d"] / p["se"] if p["se"] > 0 else 0.0 for p in pr])
            ci = bootmean(dv, rng)
            L.append(f"| {prec} | {lab} | {LAB[X]} - {LAB[Y]} | {len(pr)} | {dv.mean():+.3f} [{ci[0]:+.3f}, "
                     f"{ci[1]:+.3f}] | {np.median(dv):+.3f} | {int(np.sum(z > 3))} | {int(np.sum(z < -3))} | "
                     f"{signflip(dv, rng):.2g} | {wilcoxon(dv)[2]:.2g} |")
            J["paired"][f"{prec} {lab} {X}-{Y}"] = {"mean": float(dv.mean()), "ci": ci, "n": len(pr)}
    L.append("")
    L += bgk_section({f"{p} {lab} {e}": v for (p, lab, e), v in F.items()}, J)
    with open(os.path.join(ROOT, "results", "quad_decomp.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "quad_decomp_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))

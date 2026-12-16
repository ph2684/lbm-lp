"""Is chi or Re the control variable of the RNE flux error?  (reads ceiling.json)

    uv run python scripts/causal.py [--res results]

* Section U of ``ceiling``: fixed (n, omega), hence fixed chi, with U (and
  Re = U n / nu) varied 100-fold: the spread of err over U.
* Section R: fixed Re (10, 100) with chi varied through (n, omega).
* Pooled over all RNE rows of M, K, U, R: least squares of log |err| on
  log chi and log Re (branch chi >= 1), and of err on log chi and log Re
  (stall branch chi < 1); a Re coefficient consistent with zero means Re
  is only a correlate (through U and n at fixed Mach).  Ma_D = sqrt(3) U is
  tried as a third regressor (finite-Mach effect).
* Section A: fixed chi with Ma_D from 0.01 to 0.2, deterministic and dithered.

Writes ``<res>/causal.{md,json}``.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def fit(X, y):
    A = np.column_stack([np.ones(len(y))] + X)
    co, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ co
    dof = max(len(y) - A.shape[1], 1)
    cov = float(r @ r) / dof * np.linalg.inv(A.T @ A)
    return co, np.sqrt(np.diag(cov)), float(math.sqrt(r @ r / len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    allrows = [r for r in json.load(open(os.path.join(args.res, "ceiling.json")))
               if r["rounding"] == "rne" and r["prec"] != "fp64" and r["finite"] and r["nx"] == 1]
    rows = [r for r in allrows if r["mode"] == "det" and r["sec"] in ("M", "K", "U", "R", "A")]
    L = ["# chi or Re? (scripts/causal.py)\n",
         "Deterministic RNE runs of ceiling.json (sections M, K, U, R, A), err = q / q* - 1, "
         "Ma_D = sqrt(3) U (U the peak velocity).\n",
         "## Fixed chi, U varied (section U plus the U = 0.01 run of M / K)\n",
         "| flow | n | omega | prec | start | chi | U: err ... | Re range | spread of err | spread / mean |err| |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    out = {"fixed_chi": [], "fixed_re": [], "fixed_chi_mach": [], "pooled": {}}
    groups = {}
    for r in rows:
        groups.setdefault((r["kind"], r["n"], r["omega"], r["prec"], r["start"]), []).append(r)
    for k, rs in sorted(groups.items()):
        if not any(r["sec"] == "U" for r in rs):
            continue
        rs = sorted({r["U"]: r for r in rs}.values(), key=lambda r: r["U"])
        e = np.array([r["err"] for r in rs])
        spread = float(e.max() - e.min())
        cells = " ".join(f"{r['U']:g}: {r['err']:+.3g}" for r in rs)
        rel = spread / max(np.mean(np.abs(e)), 1e-300)
        out["fixed_chi"].append({"key": k, "chi": rs[0]["chi"], "U": [r["U"] for r in rs], "err": e.tolist(),
                                 "Re": [r["Re"] for r in rs]})
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {rs[0]['chi']:.3g} | {cells} "
                 f"| {rs[0]['Re']:.3g}-{rs[-1]['Re']:.3g} | {spread:.2g} | {rel:.2g} |")
    L += ["\n## Fixed Re, chi varied (section R)\n",
          "| flow | Re | prec | start | (n, omega, chi, err) ... | Spearman(err, chi) |", "|---|---|---|---|---|---|"]
    for kind in ("poiseuille", "kolmogorov"):
        for Re in (10.0, 100.0):
            for prec in ("fp32", "fp16", "bf16"):
                for start in ("rest", "exact"):
                    rs = sorted([r for r in rows if r["sec"] == "R" and r["kind"] == kind and r["prec"] == prec
                                 and r["start"] == start and abs(r["Re"] / Re - 1) < 1e-3], key=lambda r: r["chi"])
                    if len(rs) < 2:
                        continue
                    x = np.argsort(np.argsort([r["chi"] for r in rs]))
                    y = np.argsort(np.argsort([r["err"] for r in rs]))
                    rho = float(np.corrcoef(x, y)[0, 1])
                    out["fixed_re"].append({"kind": kind, "Re": Re, "prec": prec, "start": start,
                                            "chi": [r["chi"] for r in rs], "err": [r["err"] for r in rs],
                                            "spearman": rho})
                    cells = "; ".join(f"{r['n']}, {r['omega']}, {r['chi']:.3g}, {r['err']:+.3g}" for r in rs)
                    L.append(f"| {kind} | {Re:g} | {prec} | {start} | {cells} | {rho:+.2f} |")
    L += ["\n## Fixed chi, Ma_D varied (section A; det and mean of 4 dithered replicas)\n",
          "| flow | n | omega | prec | start | chi | Ma_D: err det / dith ... | spread det | spread dith |",
          "|---|---|---|---|---|---|---|---|---|"]
    arows = [r for r in allrows if r["sec"] == "A"]
    for k in sorted({(r["kind"], r["n"], r["omega"], r["prec"], r["start"]) for r in arows}):
        rs = [r for r in arows if (r["kind"], r["n"], r["omega"], r["prec"], r["start"]) == k]
        us = sorted({r["U"] for r in rs})
        get = lambda u, m: next((r["err"] for r in rs if r["U"] == u and r["mode"] == m), float("nan"))  # noqa: E731
        cells = " ".join(f"{math.sqrt(3) * u:.2g}: {get(u, 'det'):+.3g} / {get(u, 'dith'):+.3g}" for u in us)
        sp = [float(np.nanmax(e) - np.nanmin(e)) for e in ([get(u, m) for u in us] for m in ("det", "dith"))]
        out["fixed_chi_mach"].append({"key": k, "chi": rs[0]["chi"], "Ma": [math.sqrt(3) * u for u in us],
                                      "det": [get(u, "det") for u in us], "dith": [get(u, "dith") for u in us]})
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {rs[0]['chi']:.3g} | {cells} | {sp[0]:.2g} | {sp[1]:.2g} |")
    L += ["\n## Pooled regressions\n",
          "Stall branch: rows with |err| > 2 (runaway from the exact start) are left out.\n",
          "| start | branch | variables | rows | coef chi | coef Re | coef Ma_D | rms |",
          "|---|---|---|---|---|---|---|---|"]
    branches = (("chi >= 1", lambda r: r["chi"] >= 1 and r["err"] != 0, "log |err|"),
                ("chi < 1", lambda r: r["chi"] < 1 and abs(r["err"]) <= 2, "err"))
    models = (("chi", "Re"), ("chi",), ("Re",), ("chi", "Ma"), ("chi", "Re", "Ma"))
    for start, (branch, sel, ylab) in [(st, b) for st in ("rest", "exact") for b in branches]:
        rs = [r for r in rows if r["start"] == start and sel(r)]
        if len(rs) < 6:
            continue
        var = {"chi": np.log10([r["chi"] for r in rs]), "Re": np.log10([r["Re"] for r in rs]),
               "Ma": np.log10([math.sqrt(3) * r["U"] for r in rs])}
        y = np.log10([abs(r["err"]) for r in rs]) if ylab == "log |err|" else np.array([r["err"] for r in rs])
        for m in models:
            co, se, rms = fit([var[v] for v in m], y)
            c = {v: f"{co[i + 1]:+.3f} +- {se[i + 1]:.3f}" for i, v in enumerate(m)}
            out["pooled"][f"{start} {branch} {' + '.join(m)}"] = {"rows": len(rs), "vars": m, "coef": co.tolist(),
                                                                  "se": se.tolist(), "rms": rms}
            L.append(f"| {start} | {branch} ({ylab}) | {' + '.join(m)} | {len(rs)} | {c.get('chi', '-')} "
                     f"| {c.get('Re', '-')} | {c.get('Ma', '-')} | {rms:.3f} |")
    with open(os.path.join(args.res, "causal.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.res, "causal.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

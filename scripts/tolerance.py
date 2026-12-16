"""Tolerance criterion from the Re-ceiling runs: attainable chi and Re per format.

    uv run python scripts/tolerance.py [--res results]

Reads ``<res>/ceiling.json`` and writes ``<res>/tolerance.{md,json}``.

For RNE rows with ``chi >= CHI_MIN`` the flux error is modelled as
``|err| = c / chi``; ``c = |err| chi`` is collected per format over both
flows, both starts and all replicas' means, and summarised by its median and
90th percentile with 95 % bootstrap intervals (rows resampled).  The slope
``b`` of ``log |err|`` against ``log chi`` tests the 1 / chi form.  For a
tolerance ``eta`` the criterion is ``chi >= c90 / eta``.  With
``chi = 8 nu / (H^2 eps_u)`` (Poiseuille) and ``Re = U H / nu`` this gives

    Re_max = 8 U eta / (c90 eps_u H),

and for Kolmogorov flow (``chi = nu k^2 / eps_u``, ``Re = U L / nu``)
``Re_max = 4 pi^2 U eta / (c90 eps_u L)``.  Below ``chi = 1`` the flow
stalls; ``(1 + err) / chi`` is listed for that branch.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}
CHI_MIN = 1.0
ETAS = (0.01, 0.1)
B = 4000


def boot(x, q, rng):
    x = np.asarray(x)
    s = np.array([np.quantile(rng.choice(x, len(x)), q) for _ in range(B)])
    return float(np.quantile(x, q)), float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def slope(chi, err):
    x, y = np.log(chi), np.log(np.abs(err))
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = len(x)
    if n < 3:
        return float(coef[0]), float("nan")
    s2 = float(np.sum((y - A @ coef) ** 2)) / (n - 2)
    sxx = float(np.sum((x - x.mean()) ** 2))
    return float(coef[0]), float(math.sqrt(s2 / sxx)) if sxx > 0 else float("nan")


def points(rows, prec, pred):
    return [r for r in rows if r["rounding"] == "rne" and r["prec"] == prec and r["finite"] and pred(r)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    rows = json.load(open(os.path.join(args.res, "ceiling.json")))
    rng = np.random.default_rng(1)
    out = {"chi_min": CHI_MIN, "formats": {}}
    L = ["# Tolerance criterion for the Re ceiling (scripts/tolerance.py)\n",
         f"RNE rows of ceiling.json with chi >= {CHI_MIN:g} (both flows, both starts, det and dithered means); "
         "c = |err| chi.  Median and 90th percentile of c with 95 % bootstrap intervals; b: slope of "
         "log |err| on log chi (1 / chi form: b = -1).\n",
         "| format | subset | rows | median c | 95 % | c90 | 95 % | max c | b | s.e. |", "|---|---|---|---|---|---|---|---|---|---|"]
    subsets = {"all": lambda r: True, "poiseuille": lambda r: r["kind"] == "poiseuille",
               "kolmogorov": lambda r: r["kind"] == "kolmogorov", "rest": lambda r: r["start"] == "rest",
               "exact": lambda r: r["start"] == "exact", "nx > 1": lambda r: r["nx"] > 1}
    for prec in EPS:
        out["formats"][prec] = {}
        for name, sel in subsets.items():
            ps = points(rows, prec, lambda r: r["chi"] >= CHI_MIN and sel(r))
            ps = [r for r in ps if r["err"] != 0]
            if len(ps) < 3:
                continue
            c = [abs(r["err"]) * r["chi"] for r in ps]
            med, ml, mh = boot(c, 0.5, rng)
            c90, l90, h90 = boot(c, 0.9, rng)
            b, bse = slope([r["chi"] for r in ps], [r["err"] for r in ps])
            out["formats"][prec][name] = {"rows": len(ps), "median": med, "median_ci": [ml, mh], "c90": c90,
                                          "c90_ci": [l90, h90], "max": float(max(c)), "slope": b, "slope_se": bse}
            L.append(f"| {prec} | {name} | {len(ps)} | {med:.3g} | [{ml:.3g}, {mh:.3g}] | {c90:.3g} "
                     f"| [{l90:.3g}, {h90:.3g}] | {max(c):.3g} | {b:+.2f} | {bse:.2f} |")
    L += ["\n## Stalled branch (chi < 1): (1 + err) / chi\n", "| format | rows | median | min | max |",
          "|---|---|---|---|---|"]
    for prec in EPS:
        ps = points(rows, prec, lambda r: r["chi"] < CHI_MIN)
        if ps:
            v = [(1 + r["err"]) / r["chi"] for r in ps]
            out["formats"][prec]["stall"] = {"rows": len(ps), "median": float(np.median(v)), "min": float(min(v)),
                                             "max": float(max(v))}
            L.append(f"| {prec} | {len(ps)} | {np.median(v):.3g} | {min(v):.3g} | {max(v):.3g} |")
    L += ["\n## Attainable chi and Re (c = pooled c90, upper bootstrap bound in brackets)\n",
          "Poiseuille Re = U H / nu with Re_max = 8 U eta / (c eps_u H); Kolmogorov Re_max = 4 pi^2 U eta / "
          "(c eps_u L).  U = 0.1; Re_max scales with U.\n",
          "| format | eta | chi_min | H = 32 | 64 | 128 | 256 | 512 | 1024 |", "|---|---|---|---|---|---|---|---|---|"]
    out["re_max"] = {}
    for prec, eps in EPS.items():
        a = out["formats"][prec].get("all")
        if not a:
            continue
        for eta in ETAS:
            cells = []
            for H in (32, 64, 128, 256, 512, 1024):
                re = 8 * 0.1 * eta / (a["c90"] * eps * H)
                re_lo = 8 * 0.1 * eta / (a["c90_ci"][1] * eps * H)
                cells.append(f"{re:.3g} ({re_lo:.3g})")
                out["re_max"].setdefault(prec, {}).setdefault(str(eta), {})[H] = [re, re_lo]
            L.append(f"| {prec} | {eta:g} | {a['c90'] / eta:.3g} | " + " | ".join(cells) + " |")
    with open(os.path.join(args.res, "tolerance.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.res, "tolerance.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

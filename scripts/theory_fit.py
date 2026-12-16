"""Collapse of beta on candidate variables (results/theory_runs.jsonl -> results/theory_fit.md / .json).

    uv run python scripts/theory_fit.py

Model as scripts/second_var.py: beta = -1 / (1 + (x / x0)^p), least squares in
beta (unweighted), on two row sets:

* ``crossover``: base rows with 0.3 <= chi_h <= 3 (the set of second_var.py);
* ``all``: every row (base, noise, trt; linear excluded) with chi_h <= 3 and
  -1.1 <= beta <= 0.1 (the model cannot represent beta > 0).

``q`` free: x = chi_h * nu^-q (or * D^q for the ghost variables), q on a grid.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from theory_runs import load  # noqa: E402


def model(lx, lx0, p):
    return -1.0 / (1.0 + np.exp(np.clip(p * (lx - lx0), -50, 50)))


def fit(x, b):
    """Grid least squares over (ln x0, p), refined once around the best cell."""
    lx = np.log(x)
    L = np.linspace(lx.min() - 1, lx.max() + 1, 241)
    P = np.linspace(0.2, 6.0, 117)
    best = None
    for _ in range(2):
        r = model(lx[None, None, :], L[:, None, None], P[None, :, None]) - b
        s = (r**2).mean(-1)
        i, j = np.unravel_index(np.argmin(s), s.shape)
        best = (L[i], P[j], s[i, j])
        dL, dP = L[1] - L[0], P[1] - P[0]
        L = np.linspace(L[i] - 2 * dL, L[i] + 2 * dL, 41)
        P = np.clip(np.linspace(P[j] - 2 * dP, P[j] + 2 * dP, 41), 0.2, 6.0)
    rms = math.sqrt(best[2])
    n = len(b)
    return {"x0": float(math.exp(best[0])), "p": float(best[1]), "rms": rms, "n": n,
            "aic": n * math.log(rms**2) + 2 * 2}


def scan_q(chi, z, b, qs=np.arange(-1.0, 1.51, 0.05)):
    res = [(q, fit(chi * z**q, b)) for q in qs]
    best = min(res, key=lambda t: t[1]["rms"])
    n = len(b)
    # 95 % profile interval: Delta(n ln rms^2) <= 3.84
    s0 = n * math.log(best[1]["rms"] ** 2)
    ok = [q for q, f in res if n * math.log(f["rms"] ** 2) - s0 <= 3.84]
    out = dict(best[1])
    out.update({"q": float(best[0]), "q_lo": float(min(ok)), "q_hi": float(max(ok)),
                "aic": best[1]["aic"] + 2})
    return out


def main():
    rows = [r for r in load().values()]
    sets = {
        "crossover": [r for r in rows if r["block"] == "base" and 0.3 <= r["chi_h"] <= 3],
        "all": [r for r in rows if r["block"] != "linear" and r["chi_h"] <= 3 and -1.1 <= r["beta"] <= 0.1],
    }
    out = {}
    lines = ["# Collapse of the RNE stall on ghost variables (scripts/theory_fit.py)", "",
             "beta = -1 / (1 + (x / x0)^p) fitted to the column runs of scripts/theory_runs.py.  "
             "D_OU = [sigma (2 - sigma)]^-1/2 (sigma = 2 - omega) is the predicted rms ghost amplitude (ulp); "
             "gP, gQ the measured ones, g = sqrt(gP^2 + gQ^2).", ""]
    for name, rs in sets.items():
        chi = np.array([r["chi_h"] for r in rs])
        b = np.array([r["beta"] for r in rs])
        nu = np.array([r["nu"] for r in rs])
        sg = np.array([r["sigma"] for r in rs])
        sm = np.array([r.get("sigma_m", r["sigma"]) for r in rs])
        gP = np.array([r["gP"] for r in rs])
        gQ = np.array([r["gQ"] for r in rs])
        dou = 1 / np.sqrt(sg * (2 - sg))
        cands = {
            "chi": fit(chi, b),
            "chi / sqrt(nu)": fit(chi / np.sqrt(nu), b),
            "chi D_OU": fit(chi * dou, b),
            "chi gP": fit(chi * gP, b),
            "chi gQ": fit(chi * gQ, b),
            "chi g": fit(chi * np.hypot(gP, gQ), b),
            "chi nu^-q": scan_q(chi, nu, b, qs=np.arange(-0.5, 1.51, 0.05)),
            "chi g^q": scan_q(chi, np.hypot(gP, gQ), b, qs=np.arange(0.0, 2.51, 0.05)),
        }
        if name == "all":
            dQ = 1 / np.sqrt(np.abs(sm * (2 - sm)) + 1e-12)
            cands["chi sqrt(D_OU(sigma)^2 + D_OU(sigma_m)^2)"] = fit(chi * np.hypot(dou, dQ), b)
        out[name] = cands
        lines += [f"## {name} ({len(rs)} rows)", "", "| x | q (95 %) | x0 | p | rms | AIC |", "|---|---|---|---|---|---|"]
        for k, f in cands.items():
            q = f"{f['q']:+.2f} [{f['q_lo']:+.2f}, {f['q_hi']:+.2f}]" if "q" in f else "-"
            lines.append(f"| {k} | {q} | {f['x0']:.3g} | {f['p']:.2f} | {f['rms']:.3f} | {f['aic']:.1f} |")
        lines.append("")
    # out of sample: curves fitted on the base crossover, applied to the interventions
    base = sets["crossover"]
    cb = np.array([r["chi_h"] for r in base])
    bb = np.array([r["beta"] for r in base])
    fq = fit(cb / np.sqrt([r["nu"] for r in base]), bb)
    fg = fit(cb * np.array([math.hypot(r["gP"], r["gQ"]) for r in base]), bb)
    lines += ["## Out of sample: interventions predicted from the base crossover fit", "",
              "chi / sqrt(nu) cannot see an intervention at fixed (N, nu); chi g uses the ghost amplitude "
              "measured in the intervened run.", "",
              "| block | rows | rms chi / sqrt(nu) | rms chi g | rms beta = beta(base) |", "|---|---|---|---|---|"]
    bases = {(r["prec"], r["n"], round(r["nu"], 12)): r["beta"] for r in rows if r["block"] == "base"}
    oos = {}
    for blk in ("noise", "trt"):
        rs = [r for r in rows if r["block"] == blk and r["chi_h"] <= 3 and r["beta"] <= 0.1]
        b = np.array([r["beta"] for r in rs])
        c = np.array([r["chi_h"] for r in rs])
        pq = model(np.log(c / np.sqrt([r["nu"] for r in rs])), math.log(fq["x0"]), fq["p"])
        pg = model(np.log(c * np.array([math.hypot(r["gP"], r["gQ"]) for r in rs])), math.log(fg["x0"]), fg["p"])
        pb = np.array([bases[(r["prec"], r["n"], round(r["nu"], 12))] for r in rs])
        oos[blk] = {"rows": len(rs), "rms_sqrtnu": float(np.sqrt(np.mean((pq - b) ** 2))),
                    "rms_g": float(np.sqrt(np.mean((pg - b) ** 2))), "rms_same": float(np.sqrt(np.mean((pb - b) ** 2)))}
        o = oos[blk]
        lines.append(f"| {blk} | {o['rows']} | {o['rms_sqrtnu']:.3f} | {o['rms_g']:.3f} | {o['rms_same']:.3f} |")
    lines.append("")
    out["out_of_sample"] = oos
    json.dump(out, open("results/theory_fit.json", "w"), indent=1)
    open("results/theory_fit.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))




def decouple():
    """Threshold chi* (beta = -1/2) per (format, omega, sigma_m) from the N scans of block decouple."""
    rows = [r for r in load().values() if r["block"] == "decouple" and r["beta"] <= 0.1]
    groups = {}
    for r in rows:
        groups.setdefault((r["prec"], round(r["omega"], 3), round(r["sigma_m"], 3)), []).append(r)
    out = []
    lines = ["## Decoupling the ghost rate from nu (TRT, block decouple)", "",
             "Fixed nu (omega), N = 8 ... 128 scans chi; chi* = x0 of beta = -1/(1 + (chi/x0)^p).  "
             "D = sqrt(D_OU(sigma)^2 + D_OU(sigma_m)^2); g = median measured sqrt(gP^2 + gQ^2) over rows "
             "with -0.8 <= beta <= -0.2.", "",
             "| prec | omega | sigma_m | rows | chi* | p | chi* D | chi* g |", "|---|---|---|---|---|---|---|---|"]
    for (prec, om, sm), rs in sorted(groups.items()):
        if len(rs) < 4:
            continue
        f = fit(np.array([r["chi_h"] for r in rs]), np.array([r["beta"] for r in rs]))
        s = 2 - om
        D = math.hypot(1 / math.sqrt(s * (2 - s)), 1 / math.sqrt(sm * (2 - sm)))
        mid = [math.hypot(r["gP"], r["gQ"]) for r in rs if -0.8 <= r["beta"] <= -0.2]
        g = float(np.median(mid)) if mid else float("nan")
        out.append({"prec": prec, "omega": om, "sigma_m": sm, "rows": len(rs), "chi_star": f["x0"], "p": f["p"],
                    "D": D, "g": g})
        lines.append(f"| {prec} | {om} | {sm} | {len(rs)} | {f['x0']:.3g} | {f['p']:.2f} | {f['x0'] * D:.2f} | "
                     f"{f['x0'] * g:.2f} |")
    with open("results/theory_fit.md", "a") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(out, open("results/theory_decouple.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
    decouple()

"""Collapse of RNE errors in decaying and forced flows on chi = (per-step relative change) / eps_u.

    uv run python scripts/collapse.py [--res results]

Decaying flows (shear wave, TGV): ``chi = lambda / eps_u`` with ``lambda`` the
fp64 decay rate per step (``nu |k|^2``), error ``beta = lambda / lambda_64 - 1``.
Forced flows (Poiseuille, Kolmogorov): ``chi = (F / U) / eps_u``, error
``q / q* - 1``.  Only RNE, integer weights (int36), sigma form, DDF shifting,
all arithmetic in the format (no storage-only rows); fp32 accumulation and the
other mechanism variants are listed separately as ``variant`` rows.

Sources: ``replicas`` (iid RNE replicas of sweep / dense / hardware),
``stagnation`` (groups S, F, G, A; window [0.2, 1] and the late window
[1, 4] for the stall branch), ``poiseuille`` (v2, deterministic), ``ceiling``
(if present: deterministic and dithered means).

Model: ``err ~ -1`` (stall) for chi << 1 and ``|err| = c / chi`` for
chi >= 1; ``c = |err| chi`` is summarised per family with bootstrap intervals.
Writes ``<res>/collapse.{md,json}`` (the json holds every point, for figures).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from lbmlp.predict import nu_of_omega

EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}


def load(res, name):
    p = os.path.join(res, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def lam(case, n, omega):
    k2 = (2 * math.pi / n) ** 2 * (2 if case == "tgv" else 1)
    return nu_of_omega(omega) * k2


def points(res):
    out = []

    def add(src, flow, prec, chi, err, se, n, omega, U, variant="plain", note=""):
        if err is None or err != err:
            return
        out.append({"src": src, "flow": flow, "prec": prec, "chi": chi, "err": err, "se": se, "n": n,
                    "omega": omega, "U": U, "variant": variant, "note": note})

    for r in load(res, "replicas") or []:
        c = r["cfg"]
        if c["rounding"] != "rne" or c["weights"] != "int36" or c["relax"] != "sigma" or not c["shift"] \
                or c["storage"] or c["precision"] == "fp64":
            continue
        v = "accum" if c.get("accum") else "plain"
        add("replicas " + r["table"], r["case"], c["precision"],
            lam(r["case"], r["n"], r["omega"]) / EPS[c["precision"]], r["bias"], r["bias_err"], r["n"], r["omega"],
            r["u0"], v)
    for r in load(res, "stagnation") or []:
        if r["group"] not in ("S", "F", "G", "A") or r["rounding"] != "rne" or r["weights"] != "int36" \
                or r["relax"] != "sigma" or r["storage"] or r["reps"] == 1:
            continue
        w0, wl = r["windows"][0], r["windows"][4]
        chi = r["lam0"] / EPS[r["prec"]]
        add("stagnation " + r["group"], "shear", r["prec"], chi, w0["beta"], w0["se"], r["n"], r["omega"], r["U"],
            r["variant"], f"late [0.2,4] {wl['beta']:+.2e}" if wl["beta"] is not None else "")
    for r in load(res, "poiseuille") or []:
        c = r["cfg"]
        if r.get("section") != "M" or c["rounding"] != "rne" or c["weights"] != "int36" or c["relax"] != "sigma" \
                or not c["shift"] or c["precision"] == "fp64":
            continue
        add("poiseuille v2", "poiseuille", c["precision"], r["chi"], r["q"], None, r["H"], r["omega"], r["U"])
    for r in load(res, "ceiling") or []:
        if r["rounding"] != "rne" or r["prec"] == "fp64" or not r["finite"]:
            continue
        add(f"ceiling {r['sec']} {r['start']} {r['mode']}", r["kind"], r["prec"], r["chi"], r["err"], r["err_se"],
            r["n"], r["omega"], r["U"], "plain" if r["nx"] == 1 else f"nx={r['nx']}")
    return out


def boot(x, q, rng, B=4000):
    x = np.asarray(x)
    s = np.quantile(rng.choice(x, (B, len(x))), q, axis=1)
    return float(np.quantile(x, q)), float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    pts = points(args.res)
    rng = np.random.default_rng(2)
    decay = lambda p: p["flow"] in ("shear", "tgv")  # noqa: E731
    fams = [("decaying, plain", lambda p: decay(p) and p["variant"] == "plain"),
            ("decaying, fp32", lambda p: decay(p) and p["variant"] == "plain" and p["prec"] == "fp32"),
            ("decaying, fp16", lambda p: decay(p) and p["variant"] == "plain" and p["prec"] == "fp16"),
            ("decaying, bf16", lambda p: decay(p) and p["variant"] == "plain" and p["prec"] == "bf16"),
            ("decaying, fp32 accumulation", lambda p: decay(p) and p["variant"] == "accum"),
            ("forced, plain", lambda p: not decay(p) and p["variant"] == "plain"),
            ("forced, fp32", lambda p: not decay(p) and p["variant"] == "plain" and p["prec"] == "fp32"),
            ("forced, fp16", lambda p: not decay(p) and p["variant"] == "plain" and p["prec"] == "fp16"),
            ("forced, bf16", lambda p: not decay(p) and p["variant"] == "plain" and p["prec"] == "bf16")]
    L = ["# Collapse of RNE errors on chi = per-step relative change / eps_u (scripts/collapse.py)\n",
         "Decaying: chi = lambda / eps_u, err = beta (window [0.2, 1] for stagnation rows, t >= 0.2 steps for "
         "replicas).  Forced: chi = (F / U) / eps_u, err = q / q* - 1.  RNE, int36, sigma, shift, all arithmetic "
         "in the format.  c = |err| chi.\n",
         "## Branch chi >= 1: |err| = c / chi\n",
         "| family | rows | median c | 95 % | c90 | 95 % | max c | slope of log|err| on log chi | s.e. |",
         "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for name, sel in fams:
        ps = [p for p in pts if sel(p) and p["chi"] >= 1 and p["err"] != 0]
        if len(ps) < 3:
            continue
        c = [abs(p["err"]) * p["chi"] for p in ps]
        med, ml, mh = boot(c, 0.5, rng)
        c90, l9, h9 = boot(c, 0.9, rng)
        x, y = np.log([p["chi"] for p in ps]), np.log([abs(p["err"]) for p in ps])
        A = np.vstack([x, np.ones_like(x)]).T
        co = np.linalg.lstsq(A, y, rcond=None)[0]
        s2 = float(np.sum((y - A @ co) ** 2)) / max(len(x) - 2, 1)
        sxx = float(np.sum((x - x.mean()) ** 2))
        bse = math.sqrt(s2 / sxx) if sxx > 0 else float("nan")
        summary[name] = {"rows": len(ps), "median": med, "median_ci": [ml, mh], "c90": c90, "c90_ci": [l9, h9],
                         "max": max(c), "slope": float(co[0]), "slope_se": bse}
        L.append(f"| {name} | {len(ps)} | {med:.3g} | [{ml:.3g}, {mh:.3g}] | {c90:.3g} | [{l9:.3g}, {h9:.3g}] "
                 f"| {max(c):.3g} | {co[0]:+.2f} | {bse:.2f} |")
    L += ["\n## Binned in chi (plain rows): median err and median |err| chi\n",
          "| chi bin | decaying rows | median err | median c | forced rows | median err | median c |",
          "|---|---|---|---|---|---|---|"]
    edges = [0, 0.01, 0.1, 0.3, 1, 3, 10, 100, 1e3, 1e4, 1e5, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = []
        for sel in (lambda p: decay(p), lambda p: not decay(p)):
            ps = [p for p in pts if sel(p) and p["variant"] == "plain" and lo <= p["chi"] < hi]
            if ps:
                cells.append(f"{len(ps)} | {np.median([p['err'] for p in ps]):+.3g} "
                             f"| {np.median([abs(p['err']) * p['chi'] for p in ps]):.3g}")
            else:
                cells.append("0 | - | -")
        L.append(f"| [{lo:g}, {hi:g}) | {cells[0]} | {cells[1]} |")
    L += ["\n## Outliers (plain rows with chi >= 1 and |err| chi > 3, or chi < 1 and err > -0.5)\n",
          "| src | flow | prec | N | omega | U | chi | err | s.e. | c | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(pts, key=lambda p: p["chi"]):
        c = abs(p["err"]) * p["chi"]
        if p["variant"] == "plain" and ((p["chi"] >= 1 and c > 3) or (p["chi"] < 1 and p["err"] > -0.5)):
            L.append(f"| {p['src']} | {p['flow']} | {p['prec']} | {p['n']} | {p['omega']} | {p['U']} | {p['chi']:.3g} "
                     f"| {p['err']:+.3g} | {p['se'] if p['se'] is None else format(p['se'], '.1e')} | {c:.3g} "
                     f"| {p['note']} |")
    L += ["\n## Mechanism variants (decaying, stagnation group A)\n",
          "| variant | prec | N | omega | chi | err | c |", "|---|---|---|---|---|---|---|"]
    for p in pts:
        if p["variant"] not in ("plain",) and p["src"].startswith("stagnation"):
            L.append(f"| {p['variant']} | {p['prec']} | {p['n']} | {p['omega']} | {p['chi']:.3g} | {p['err']:+.3g} "
                     f"| {abs(p['err']) * p['chi']:.3g} |")
    with open(os.path.join(args.res, "collapse.json"), "w") as f:
        json.dump({"summary": summary, "points": pts}, f, indent=1)
    with open(os.path.join(args.res, "collapse.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

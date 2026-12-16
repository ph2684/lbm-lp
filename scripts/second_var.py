"""Does chi alone order the RNE decay-rate bias of decaying flows, or is a second variable needed?

    uv run python scripts/second_var.py [--res results] [--extra results/second_var_runs.json]
        [--sub results/second_var_subnormal.json]

Decaying shear wave and TGV, RNE, sigma form, int36 weights, DDF shifting, all
arithmetic in the format, iid replicas (sub-ulp stochastic rounding of the
exact fp64 initial populations).  Fit window lambda_64 t in [0.2, 1] in every
source (``replicas`` tables sweep / dense full: ``t >= 0.2 steps`` with
``steps`` = one e-fold; ``stagnation`` groups S, F, G: window 0).

De-duplication: one row per (flow, format, N, omega, U).  Independent replica
sets of the same configuration are combined by inverse-variance weighting;
Cochran's Q flags sets that disagree.  ``--extra`` adds rows from
``scripts/second_var_runs.py`` (same window, same replica construction).

Fits (``chi >= 1``, rows with ``|beta| > 2 s.e.``): OLS of ln|beta| on ln chi,
then with ln N, ln U, ln nu, a format offset; per format and pooled.  Within
one format at fixed chi, N, nu, omega and Kn_D are one parameter
(ln chi = ln nu + 2 ln(2 pi / N) - ln eps_u, + ln 2 for TGV), so ln N and ln nu
are alternative, not additive, second variables there; pooled they differ by
the format offset.  Stall branch (``chi < 1``): OLS of beta itself.
Writes ``<res>/second_var.{md,json}``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os

import numpy as np

from lbmlp.predict import nu_of_omega

EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}


def load(res, name):
    p = os.path.join(res, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def lam(flow, n, omega):
    return nu_of_omega(omega) * (2 * math.pi / n) ** 2 * (2 if flow == "tgv" else 1)


def raw_rows(res, extra):
    out = []

    def add(src, flow, prec, n, omega, U, beta, se, reps, late=None):
        if beta is None or beta != beta or se is None or not se > 0:
            return
        out.append({"src": src, "flow": flow, "prec": prec, "n": n, "omega": omega, "U": U, "beta": beta, "se": se,
                    "reps": reps, "late": late})

    for r in load(res, "replicas") or []:
        c = r["cfg"]
        if r["table"] not in ("sweep", "dense full") or c["rounding"] != "rne" or c["weights"] != "int36" \
                or c["relax"] != "sigma" or not c["shift"] or c["storage"] or c["accum"] or c["scale_exp"] \
                or c["precision"] == "fp64":
            continue
        add("replicas " + r["table"], r["case"], c["precision"], r["n"], r["omega"], r["u0"], r["bias"],
            r["bias_err"], r["finite"])
    for r in load(res, "stagnation") or []:
        if r["group"] not in ("S", "F", "G") or r["rounding"] != "rne" or r["weights"] != "int36" \
                or r["relax"] != "sigma" or r["storage"] or r["variant"] != "plain" or r["reps"] == 1:
            continue
        w0, wl = r["windows"][0], r["windows"][4]
        add("stagnation " + r["group"], "shear", r["prec"], r["n"], r["omega"], r["U"], w0["beta"], w0["se"],
            w0["finite"], wl["beta"])
    if extra and os.path.exists(extra):
        for r in json.load(open(extra)):
            if r["scale_exp"] or r["phase"] or r["rounding"] != "rne":
                continue
            add("runs " + r["block"], r["flow"], r["prec"], r["n"], round(r["omega"], 6), r["U"], r["beta"], r["se"],
                r["finite"], r.get("late"))
    return out


def wfit(x, y, se):
    """Weighted LS of y on x (+ const): slope, its s.e., chi^2 and p of the constant model, with k rows."""
    x, y, w = np.asarray(x, float), np.asarray(y, float), 1 / np.asarray(se, float) ** 2
    ybar = float(np.sum(w * y) / np.sum(w))
    c2 = float(np.sum(w * (y - ybar) ** 2))
    xb = np.sum(w * x) / np.sum(w)
    sxx = float(np.sum(w * (x - xb) ** 2))
    b = float(np.sum(w * (x - xb) * (y - ybar)) / sxx) if sxx > 0 else float("nan")
    return {"k": len(x), "mean": ybar, "chi2": c2, "p": chi2_sf(c2, len(x) - 1), "slope": b,
            "slope_se": 1 / math.sqrt(sxx) if sxx > 0 else float("nan")}


def crossover_fit(x, y):
    """Least squares of y = -1 / (1 + exp(p (x - x0))) over a grid in (p, x0); returns (rss, p, x0)."""
    best = (float("inf"), None, None)
    for p in np.linspace(0.25, 6, 47):
        x0 = np.linspace(x.min() - 1, x.max() + 1, 301)[:, None]
        r = y[None, :] + 1 / (1 + np.exp(np.clip(p * (x[None, :] - x0), -50, 50)))
        rss = np.sum(r * r, axis=1)
        i = int(np.argmin(rss))
        if rss[i] < best[0]:
            best = (float(rss[i]), float(p), float(x0[i, 0]))
    return best


def collapse_search(rs, out):
    """Which combination x = ln chi - q z (- c ln eps_u) orders the 16-bit crossover branch (0.3 <= chi <= 3)?"""
    L = ["\n### Collapse search, 16-bit shear, 0.3 <= chi <= 3 (block N, U = 0.01)\n",
         "Model beta = -1 / (1 + exp(p (x - x0))), least squares, x as listed; q and c by grid search (step 0.05), "
         "95 % profile interval of q from n ln(rss / rss_min) <= 3.84.  AIC with Gaussian errors, k = 2 + free "
         "exponents.  Within one format ln N, ln nu and ln(omega - 1) at fixed chi are one direction (nu = chi "
         "eps N^2 / 4 pi^2); across formats they differ.  chi < 0.3 is left out: there fp16 has positive beta up to "
         "+2 that no crossover curve follows.\n",
         "| rows | x | q (95 %) | c | rms | AIC | p | exp(x0) |", "|---|---|---|---|---|---|---|---|"]
    res = []
    grid = np.round(np.arange(-3, 3.01, 0.05), 2)
    for fam in ("fp16 + bf16", "fp16", "bf16"):
        sel = [r for r in rs if r["block"] == "N" and r["prec"] in fam.split(" + ") and r["beta"] is not None
               and 0.25 <= r["chi"] <= 3.5]
        y = np.array([r["beta"] for r in sel])
        lchi = np.array([math.log(r["chi"]) for r in sel])
        cols = {"ln N": np.array([math.log(r["n"]) for r in sel]), "ln nu": np.array([math.log(r["nu"]) for r in sel]),
                "ln(omega - 1)": np.array([math.log(r["omega"] - 1) for r in sel])}
        leps = np.array([math.log(EPS[r["prec"]]) for r in sel])
        n = len(y)
        models = [("ln chi", None, False), ("ln chi - q ln N", "ln N", False), ("ln chi - q ln nu", "ln nu", False),
                  ("ln chi - q ln(omega - 1)", "ln(omega - 1)", False)]
        if fam == "fp16 + bf16":
            models += [("ln chi - q ln nu - c ln eps", "ln nu", True), ("ln chi - q ln N - c ln eps", "ln N", True)]
        for name, zn, free_c in models:
            z = cols[zn] if zn else None
            prof = {}
            best = (float("inf"), 0.0, 0.0, None, None)
            for q in (grid if z is not None else [0.0]):
                for c in (grid if free_c else [0.0]):
                    rss, p, x0 = crossover_fit(lchi - (q * z if z is not None else 0) - c * leps, y)
                    prof[q] = min(prof.get(q, float("inf")), rss)
                    if rss < best[0]:
                        best = (rss, float(q), float(c), p, x0)
            rss, q, c, p, x0 = best
            ok = [qq for qq, v in prof.items() if n * math.log(v / rss) <= 3.84]
            ci = [float(min(ok)), float(max(ok))]
            k = 2 + (z is not None) + free_c
            aic = n * math.log(rss / n) + 2 * k
            res.append({"rows": fam, "x": name, "q": q, "q_ci": ci, "c": c, "rms": math.sqrt(rss / n), "aic": aic,
                        "p": p, "x0": x0, "n": n})
            qs = f"{q:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]" if z is not None else "-"
            L.append(f"| {fam} ({n}) | {name} | {qs} | {c:+.2f} | {math.sqrt(rss / n):.3f} | {aic:.1f} | {p:.2f} "
                     f"| {math.exp(x0):.3g} |")
    out["collapse"] = res
    return L


def verdict(ro):
    """Summary lines computed from the targeted-run sections."""
    fc = [f for f in ro["fixed_chi"] if f["flow"] == "shear" and f["prec"] != "fp32" and 0.25 <= f["chi"] <= 3.5]
    span = max(fc, key=lambda f: max(r[2] for r in f["rows"]) - min(r[2] for r in f["rows"]))
    co = {(c["rows"], c["x"]): c for c in ro["collapse"]}
    c0, cn, cv, ce = (co[("fp16 + bf16", x)] for x in ("ln chi", "ln chi - q ln N", "ln chi - q ln nu",
                                                         "ln chi - q ln nu - c ln eps"))
    q16, qbf = co[("fp16", "ln chi - q ln nu")], co[("bf16", "ln chi - q ln nu")]
    zs = np.array([s["z"] for s in ro["shift"]])
    ph = ro["phase"]
    return ["## Verdict\n",
            f"* chi alone does not order beta.  At fixed chi the constant-beta model fails in every row of the "
            f"targeted scan ({len(ro['fixed_chi'])} rows, largest p = {max(f['p'] for f in ro['fixed_chi']):.1g}); "
            f"e.g. {span['prec']} chi = {span['chi']:g}: beta from {span['rows'][0][2]:+.3g} (N = {span['rows'][0][0]}) "
            f"to {span['rows'][-1][2]:+.3g} (N = {span['rows'][-1][0]}).",
            f"* The second variable is nu (equivalently omega or Kn_D), not N: on the 16-bit crossover "
            f"(0.3 <= chi <= 3, {c0['n']} rows) beta = -1 / (1 + (X / X0)^p) with X = chi nu^-q, "
            f"q = {cv['q']:.2f} [{cv['q_ci'][0]:.2f}, {cv['q_ci'][1]:.2f}] pooled (fp16 {q16['q']:.2f}, bf16 "
            f"{qbf['q']:.2f}), X0 = {math.exp(cv['x0']):.2g}, p = {cv['p']:.1f}: rms {cv['rms']:.3f} against "
            f"{c0['rms']:.3f} for chi alone (Delta AIC {cv['aic'] - c0['aic']:+.0f}) and {cn['rms']:.3f} for "
            f"chi N^-q (q fitted pooled, Delta AIC {cn['aic'] - c0['aic']:+.0f}).  With q = 1/2, X = chi / sqrt(nu) "
            f"= sqrt(nu) |k|^2 / eps_u.  A residual format factor eps_u^{ce['c']:.2f} lowers the rms to "
            f"{ce['rms']:.3f}.",
            "* U is not a smooth second variable: the 16-bit U scans (U = 0.0025 ... 0.04) have no trend but "
            "irregular +-30 % scatter beyond the replica s.e.; in fp32 at chi = 135 ... 355 beta jumps by "
            "10^2 ... 10^3 between neighbouring U, so the large-chi fp32 branch has no law in chi (rms of "
            "ln|beta| 1.5 ... 1.8 with any covariate).",
            f"* Subnormals are not the cause: storing fp16 populations times 2^10 (range shift) leaves beta "
            f"unchanged (rms z {math.sqrt(np.mean(zs ** 2)):.2f} over {len(zs)} pairs, |z| > 3 in "
            f"{int(np.sum(abs(zs) > 3))}), although sigma neq is 37 ... 100 % subnormal without it.  The u^2 "
            "terms are scale-free and stay subnormal at U = 0.01; the U scan (u^2 normal at U = 0.04) shows no "
            "trend.",
            f"* Replica s.e. are honest: a random sub-cell phase per replica changes beta by |z| <= 2 in "
            f"{sum(abs(p['z']) <= 2 for p in ph)} of {len(ph)} rows (s.e. ratio "
            f"{min(p['se_phase'] / p['se_plain'] for p in ph):.2f} ... {max(p['se_phase'] / p['se_plain'] for p in ph):.2f}).",
            "* Not covered by the nu law: fp16 at chi = 0.1 (beta up to +2) and the fp16 TGV at chi = 0.3 "
            "(beta +0.15 ... +0.26 for N <= 32).\n"]


def runs_report(extra, sub):
    """Sections on the targeted runs of scripts/second_var_runs.py."""
    if not extra or not os.path.exists(extra):
        return [], {}
    rs = json.load(open(extra))
    L, out = [], {}
    tag = lambda r: (r["flow"], r["prec"], r["n"], round(r["nu"], 12), r["U"])  # noqa: E731
    base = {tag(r): r for r in rs if r["block"] in ("N", "T", "U")}
    L += ["\n## Targeted runs (scripts/second_var_runs.py)\n",
          "Same model, replicas and window as above; NE = 2 e-folds (late = [1, 2]).  chi-alone predicts a "
          "constant beta along each row; chi2 / p test that with the replica s.e.; slope = weighted "
          "d beta / d ln N.\n",
          "### Fixed chi, N varied (blocks N, T; U = 0.01)\n",
          "| flow | prec | chi | N: beta ± s.e. (omega) | chi2 / dof | p | slope d beta / d ln N | z |",
          "|---|---|---|---|---|---|---|---|"]
    fam = {}
    for r in rs:
        if r["block"] in ("N", "T") and r["beta"] is not None and r["se"]:
            fam.setdefault((r["flow"], r["prec"], round(r["chi"], 6)), []).append(r)
    out["fixed_chi"] = []
    for (fl, pr, chi), g in sorted(fam.items()):
        g.sort(key=lambda r: r["n"])
        f = wfit([math.log(r["n"]) for r in g], [r["beta"] for r in g], [r["se"] for r in g])
        cells = "; ".join(f"{r['n']}: {r['beta']:+.3g} ± {r['se']:.1g} ({r['omega']:.4g})" for r in g)
        z = f["slope"] / f["slope_se"]
        L.append(f"| {fl} | {pr} | {chi:g} | {cells} | {f['chi2']:.1f} / {f['k'] - 1} | {f['p']:.2g} "
                 f"| {f['slope']:+.3g} ± {f['slope_se']:.2g} | {z:+.1f} |")
        out["fixed_chi"].append({"flow": fl, "prec": pr, "chi": chi, **f,
                                 "rows": [[r["n"], r["omega"], r["beta"], r["se"], r["late"]] for r in g]})
    L += ["\n### U scans at fixed (N, omega), shear (block U)\n",
          "| prec | N | omega | chi | U: beta ± s.e. | chi2 / dof | p | slope d beta / d ln U |",
          "|---|---|---|---|---|---|---|---|"]
    us = {}
    for r in rs:
        if r["block"] == "U" and r["beta"] is not None and r["se"]:
            us.setdefault((r["prec"], r["n"], round(r["omega"], 6)), []).append(r)
    out["u_scan"] = []
    for (pr, n, om), g in sorted(us.items()):
        g.sort(key=lambda r: r["U"])
        f = wfit([math.log(r["U"]) for r in g], [r["beta"] for r in g], [r["se"] for r in g])
        cells = "; ".join(f"{r['U']:.3g}: {r['beta']:+.3g} ± {r['se']:.1g}" for r in g)
        L.append(f"| {pr} | {n} | {om:g} | {g[0]['chi']:.3g} | {cells} | {f['chi2']:.1f} / {f['k'] - 1} "
                 f"| {f['p']:.2g} | {f['slope']:+.3g} ± {f['slope_se']:.2g} |")
        out["u_scan"].append({"prec": pr, "n": n, "omega": om, "chi": g[0]["chi"], **f,
                              "rows": [[r["U"], r["beta"], r["se"], r["late"]] for r in g]})
    L += ["\n### Range shift: fp16 rows again with populations times 2^10 (block X)\n",
          "Same arithmetic except at values below 6.1e-5 (fp16 subnormals); velocity-level quantities (u, u^2) "
          "are scale-free and keep their subnormals.\n",
          "| flow | N | omega | U | chi | beta (s = 0) | beta (s = 10) | z of difference |", "|---|---|---|---|---|---|---|---|"]
    out["shift"] = []
    zs = []
    for r in sorted((r for r in rs if r["block"] == "X"), key=lambda r: (r["flow"], r["chi"], r["n"], r["U"])):
        b = base.get(tag(r))
        if not b or b["beta"] is None or r["beta"] is None:
            continue
        z = (r["beta"] - b["beta"]) / math.hypot(r["se"], b["se"])
        zs.append(z)
        L.append(f"| {r['flow']} | {r['n']} | {r['omega']:.4g} | {r['U']:.3g} | {r['chi']:.3g} "
                 f"| {b['beta']:+.3g} ± {b['se']:.1g} | {r['beta']:+.3g} ± {r['se']:.1g} | {z:+.1f} |")
        out["shift"].append({"flow": r["flow"], "n": r["n"], "omega": r["omega"], "U": r["U"], "chi": r["chi"],
                             "beta0": b["beta"], "se0": b["se"], "beta10": r["beta"], "se10": r["se"], "z": z})
    if zs:
        zs = np.array(zs)
        L.append(f"\n{len(zs)} pairs: rms z {math.sqrt(np.mean(zs ** 2)):.2f}, |z| > 3 in {int(np.sum(abs(zs) > 3))}.\n")
    L += ["\n### Random sub-cell phase per replica (block J) against the plain replicas (block N)\n",
          "| prec | chi | N | omega | beta, plain | beta, phase | s.e. ratio phase / plain | z |",
          "|---|---|---|---|---|---|---|---|"]
    out["phase"] = []
    for r in sorted((r for r in rs if r["block"] == "J"), key=lambda r: (r["prec"], r["n"])):
        b = base.get(tag(r))
        if not b or b["beta"] is None or r["beta"] is None:
            continue
        z = (r["beta"] - b["beta"]) / math.hypot(r["se"], b["se"])
        L.append(f"| {r['prec']} | {r['chi']:.3g} | {r['n']} | {r['omega']:.4g} | {b['beta']:+.3g} ± {b['se']:.1g} "
                 f"| {r['beta']:+.3g} ± {r['se']:.1g} | {r['se'] / b['se']:.2f} | {z:+.1f} |")
        out["phase"].append({"prec": r["prec"], "n": r["n"], "omega": r["omega"], "chi": r["chi"], "beta_plain": b["beta"],
                             "se_plain": b["se"], "beta_phase": r["beta"], "se_phase": r["se"], "z": z})
    L += collapse_search(rs, out)
    if sub and os.path.exists(sub):
        cs = json.load(open(sub))
        names = ["f (stored)", "drho", "usq", "1.5 usq", "P", "feq", "neq", "sigma neq", "sigma neq - neq", "post"]
        L += ["\n### fp16 subnormal census (one traced step at lambda_64 t = 0.5)\n",
              "Fraction of nonzero values below 2^-14 = 6.1e-5, per intermediate (all directions, nodes, replicas); "
              "`sigma neq` is the small term (sigma = 2 - omega) of post = feq + (sigma - 1) neq.\n",
              "| N | omega | U | chi | s | " + " | ".join(names) + " |", "|" + "---|" * (5 + len(names))]
        for c in sorted(cs, key=lambda c: (c["scale_exp"], c["block"], c["chi"], c["n"], c["U"])):
            L.append(f"| {c['n']} | {c['omega']:.4g} | {c['U']:.3g} | {c['chi']:.3g} | {c['scale_exp']} | "
                     + " | ".join(f"{c['census'][k]['subnormal']:.2f}" for k in names) + " |")
        out["subnormal"] = cs
    return L, out


def dedupe(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["flow"], r["prec"], r["n"], r["omega"], r["U"]), []).append(r)
    out = []
    for (flow, prec, n, om, U), g in sorted(groups.items()):
        w = np.array([1 / r["se"] ** 2 for r in g])
        b = np.array([r["beta"] for r in g])
        mean = float(np.sum(w * b) / np.sum(w))
        se = float(1 / math.sqrt(np.sum(w)))
        Q = float(np.sum(w * (b - mean) ** 2))
        lat = [r["late"] for r in g if r["late"] is not None]
        chi = lam(flow, n, om) / EPS[prec]
        out.append({"flow": flow, "prec": prec, "n": n, "omega": om, "U": U, "chi": chi, "nu": nu_of_omega(om),
                    "KnD": nu_of_omega(om) * math.sqrt(3), "beta": mean, "se": se, "c": abs(mean) * chi,
                    "sets": len(g), "reps": sum(r["reps"] for r in g), "Q": Q, "Q_p": chi2_sf(Q, len(g) - 1),
                    "src": " + ".join(r["src"] for r in g), "late": lat[0] if lat else None,
                    "zero": abs(mean) <= 2 * se})
    return out


def chi2_sf(x, k):
    """Survival function of chi^2 with k degrees of freedom (regularised upper incomplete gamma)."""
    if k <= 0:
        return float("nan")
    a, x = k / 2, x / 2
    if x <= 0:
        return 1.0
    if x < a + 1:  # series for P
        s = t = 1 / a
        for i in range(1, 500):
            t *= x / (a + i)
            s += t
        return max(0.0, 1 - s * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)  # continued fraction for Q
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / d if d != 0 else 1e300
        c = b + an / c if c != 0 else 1e300
        h *= d * c
    return h * math.exp(-x + a * math.log(x) - math.lgamma(a))


def ols(y, cols, names):
    X = np.column_stack([np.ones_like(y)] + cols)
    n, p = X.shape
    co, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ co
    rss = float(r @ r)
    s2 = rss / max(n - p, 1)
    cov = s2 * np.linalg.pinv(X.T @ X)
    ll = -0.5 * n * (math.log(2 * math.pi * rss / n) + 1)
    k = p + 1
    return {"names": ["const"] + names, "coef": co.tolist(), "se": np.sqrt(np.diag(cov)).tolist(), "n": n,
            "rms": math.sqrt(rss / n), "ll": ll, "aic": 2 * k - 2 * ll, "bic": k * math.log(n) - 2 * ll,
            "resid": r.tolist()}


def var(p, name):
    if name == "ln chi":
        return math.log(p["chi"])
    if name == "ln N":
        return math.log(p["n"])
    if name == "ln U":
        return math.log(p["U"])
    if name == "ln nu":
        return math.log(p["nu"])
    if name == "fp16":
        return float(p["prec"] == "fp16")
    if name == "bf16":
        return float(p["prec"] == "bf16")
    if name == "tgv":
        return float(p["flow"] == "tgv")
    raise KeyError(name)


def fit_family(ps, models, ycol):
    y = np.array([ycol(p) for p in ps])
    fits = []
    base = None
    for names in models:
        cols = [np.array([var(p, v) for p in ps]) for v in names]
        if any(np.ptp(c) == 0 for c in cols) or len(ps) <= len(names) + 2:
            continue
        X = np.column_stack([np.ones_like(y)] + cols)
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        f = ols(y, cols, list(names))
        if base is None:
            base = f
        df = len(f["names"]) - len(base["names"])
        lr = 2 * (f["ll"] - base["ll"])
        f["lr"], f["lr_df"], f["lr_p"] = lr, df, (chi2_sf(lr, df) if df > 0 else None)
        fits.append(f)
    return fits


def fmt_fit(f):
    terms = ", ".join(f"{nm} {c:+.3f} ± {s:.3f}" for nm, c, s in zip(f["names"], f["coef"], f["se"]))
    lr = f"{f['lr']:.1f} (df {f['lr_df']}, p {f['lr_p']:.2g})" if f["lr_p"] is not None else "-"
    return f"| {' + '.join(f['names'][1:])} | {f['n']} | {terms} | {f['rms']:.3f} | {f['aic']:.1f} | {f['bic']:.1f} " \
           f"| {lr} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--extra", default=None)
    ap.add_argument("--sub", default=None)
    args = ap.parse_args()
    raw = raw_rows(args.res, args.extra)
    pts = dedupe(raw)
    L = ["# Second variable beyond chi for the RNE decay-rate bias (scripts/second_var.py)\n",
         "Decaying shear wave / TGV, RNE, sigma, int36, shift, all arithmetic in the format, iid replicas "
         "(sub-ulp SR of the exact initial state), beta fitted over lambda_64 t in [0.2, 1].  One row per "
         "(flow, format, N, omega, U); replica sets of the same configuration combined by inverse variance.  "
         f"{len(raw)} source rows -> {len(pts)} unique configurations.\n",
         "## Unique configurations\n",
         "| flow | prec | N | omega | U | chi | beta | s.e. | c = abs(beta) chi | late [0.2,4] | sets (reps) | Q p | "
         "source |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(pts, key=lambda p: (p["prec"], p["chi"])):
        late = "-" if p["late"] is None else f"{p['late']:+.2e}"
        qp = "-" if p["sets"] == 1 else f"{p['Q_p']:.2g}"
        z = " (0)" if p["zero"] else ""
        L.append(f"| {p['flow']} | {p['prec']} | {p['n']} | {p['omega']} | {p['U']} | {p['chi']:.3g} "
                 f"| {p['beta']:+.3e}{z} | {p['se']:.1e} | {p['c']:.3g} | {late} | {p['sets']} ({p['reps']}) | {qp} "
                 f"| {p['src']} |")
    L.append("\n(0): |beta| <= 2 s.e., excluded from the log fits.  Q p: Cochran's Q p-value across replica sets.\n")

    # --- branch chi >= 1: ln|beta| ---
    hi = [p for p in pts if p["chi"] >= 1 and not p["zero"]]
    hz = [p for p in pts if p["chi"] >= 1 and p["zero"]]
    out = {"points": pts, "fits": {}}
    single = [("ln chi",), ("ln chi", "ln N"), ("ln chi", "ln U"), ("ln chi", "ln N", "ln U")]
    pooled = single + [("ln chi", "fp16"), ("ln chi", "ln N", "fp16"), ("ln chi", "ln nu", "fp16"),
                       ("ln chi", "ln N", "ln U", "fp16"), ("ln chi", "ln N", "ln U", "fp16", "tgv")]
    L += ["## Branch chi >= 1: OLS of ln|beta|\n",
          f"{len(hi)} rows with |beta| > 2 s.e.; {len(hz)} rows consistent with zero (listed at the end).  "
          "LR: likelihood ratio against the first (chi-only) model of the family; within one format ln nu is "
          "equivalent to ln N at fixed chi, so only ln N is listed there.\n"]
    for fam, sel, models in (("fp32", lambda p: p["prec"] == "fp32", single),
                             ("fp16", lambda p: p["prec"] == "fp16", single),
                             ("pooled", lambda p: True, pooled)):
        ps = [p for p in hi if sel(p)]
        fits = fit_family(ps, models, lambda p: math.log(abs(p["beta"])))
        out["fits"]["hi " + fam] = fits
        L += [f"### {fam} ({len(ps)} rows)\n", "| model | n | coefficients ± s.e. | rms | AIC | BIC | LR |",
              "|---|---|---|---|---|---|---|"]
        L += [fmt_fit(f) for f in fits]
        L.append("")

    # --- stall branch chi < 1: beta itself ---
    lo = [p for p in pts if p["chi"] < 1]
    L += ["## Stall branch chi < 1: OLS of beta\n",
          "All rows (zero-consistent included); bf16 and fp16 only.  Weighted fits would be dominated by the few "
          "rows with tiny s.e., so OLS.\n"]
    stall_models = [("ln chi",), ("ln chi", "ln N"), ("ln chi", "ln U"), ("ln chi", "ln N", "ln U")]
    for fam, sel, models in (("fp16", lambda p: p["prec"] == "fp16", stall_models),
                             ("bf16", lambda p: p["prec"] == "bf16", stall_models),
                             ("pooled", lambda p: True, stall_models + [("ln chi", "ln N", "fp16")])):
        ps = [p for p in lo if sel(p)]
        fits = fit_family(ps, models, lambda p: p["beta"])
        out["fits"]["lo " + fam] = fits
        L += [f"### {fam} ({len(ps)} rows)\n", "| model | n | coefficients ± s.e. | rms | AIC | BIC | LR |",
              "|---|---|---|---|---|---|---|"]
        L += [fmt_fit(f) for f in fits]
        L.append("")
    # same, U = 0.01 only (U enters only through the scan rows)
    for fam in ("fp16", "bf16"):
        ps = [p for p in lo if p["prec"] == fam and p["U"] == 0.01]
        fits = fit_family(ps, [("ln chi",), ("ln chi", "ln N")], lambda p: p["beta"])
        out["fits"]["lo U=0.01 " + fam] = fits
        L += [f"### {fam}, U = 0.01 only ({len(ps)} rows)\n",
              "| model | n | coefficients ± s.e. | rms | AIC | BIC | LR |", "|---|---|---|---|---|---|---|"]
        L += [fmt_fit(f) for f in fits]
        L.append("")

    # --- raw comparisons ---
    L += ["## Fixed-chi comparisons (same format, chi within a factor 1.6, different N)\n",
          "| prec | chi_a | N_a | omega_a | beta_a ± s.e. | chi_b | N_b | omega_b | beta_b ± s.e. | z of difference |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    pairs = []
    for a, b in itertools.combinations(sorted(pts, key=lambda p: (p["prec"], p["n"])), 2):
        if a["prec"] != b["prec"] or a["n"] == b["n"] or a["U"] != b["U"] or a["flow"] != b["flow"]:
            continue
        if max(a["chi"], b["chi"]) / min(a["chi"], b["chi"]) > 1.6:
            continue
        z = (b["beta"] - a["beta"]) / math.hypot(a["se"], b["se"])
        pairs.append({"a": a, "b": b, "z": z})
        L.append(f"| {a['prec']} | {a['chi']:.3g} | {a['n']} | {a['omega']} | {a['beta']:+.3g} ± {a['se']:.1g} "
                 f"| {b['chi']:.3g} | {b['n']} | {b['omega']} | {b['beta']:+.3g} ± {b['se']:.1g} | {z:+.1f} |")
    L += ["\n## U scans at fixed (flow, format, N, omega)\n", "| flow | prec | N | omega | chi | U: beta ± s.e. |",
          "|---|---|---|---|---|---|"]
    scans = {}
    for p in pts:
        scans.setdefault((p["flow"], p["prec"], p["n"], p["omega"]), []).append(p)
    for (fl, pr, n, om), g in sorted(scans.items()):
        if len(g) < 2:
            continue
        g.sort(key=lambda p: p["U"])
        cells = "; ".join(f"{p['U']:g}: {p['beta']:+.3g} ± {p['se']:.1g}" for p in g)
        L.append(f"| {fl} | {pr} | {n} | {om} | {g[0]['chi']:.3g} | {cells} |")
    L += ["\n## chi >= 1 rows consistent with zero\n", "| flow | prec | N | omega | U | chi | beta | s.e. | 2 s.e. chi |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(hz, key=lambda p: p["chi"]):
        L.append(f"| {p['flow']} | {p['prec']} | {p['n']} | {p['omega']} | {p['U']} | {p['chi']:.3g} "
                 f"| {p['beta']:+.2e} | {p['se']:.1e} | {2 * p['se'] * p['chi']:.3g} |")
    RL, ro = runs_report(args.extra, args.sub)
    L += RL
    out["runs"] = ro
    if ro:
        L[2:2] = verdict(ro)
    out["pairs"] = [{"prec": q["a"]["prec"], "a": [q["a"]["n"], q["a"]["omega"], q["a"]["U"]],
                     "b": [q["b"]["n"], q["b"]["omega"], q["b"]["U"]], "z": q["z"]} for q in pairs]
    for f in out["fits"].values():
        for x in f:
            x.pop("resid", None)
    with open(os.path.join(args.res, "second_var.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(args.res, "second_var.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

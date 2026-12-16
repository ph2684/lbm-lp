"""How the over-relaxation threshold law chi* = X0 Kn_Delta^q depends on the amplitude relative to the unit roundoff
and on the order of operations of the equilibrium; every row selection explicit.

    uv run python scripts/amp_order.py fitcheck                         # fast fitter against theory_fit.fit
    uv run python scripts/amp_order.py wp1 [--boot 1000] [--jobs 4]     # -> results/amp_order_wp1.{md,json}
    uv run python scripts/amp_order.py selftest                         # kernels against theory_lab / lbmlp.d2q9
    uv run python scripts/amp_order.py estimate [--set WP2,WP3]         # core-hour estimate of the new runs
    uv run python scripts/amp_order.py run --set WP2 [--jobs 4] [--raw DIR]   # -> DIR/amp_order_runs.jsonl
    uv run python scripts/amp_order.py compact [--raw DIR]              # -> results/amp_order_runs.jsonl.gz
    uv run python scripts/amp_order.py wp2|wp3|wp4 [--boot 1000] [--jobs 4]   # -> results/amp_order_wp*.{md,json}
    uv run python scripts/amp_order.py figures                          # -> results/fig_amp_order_*.{pdf,png}

Notation: Kn = Kn_Delta = 1/omega - 1/2 = 3 nu; chi = nu k^2 / eps_u (analytic, the actual chi of every run);
r = U / eps_u.  The crossover fit is Eq. (4) of the manuscript, beta = -1/(1 + (x/x0)^p), x = chi / Kn^q, with q
profiled on -2.5 ... 2.5 (step 0.05) and (ln x0, p) by grid least squares (p in [0.2, 6]); X0 = x0 at q = 1/2 is
the prefactor of chi* = X0 Kn^(1/2) in Kn units (Table I divides the nu-unit value by sqrt 3).  The fitter here is
a faster grid (coarse grid plus two zooms, per q) than ``theory_fit.fit``; ``fitcheck`` compares the two.

Bootstraps: 'design' draws design points (format, N, nu) with replacement, as paper/scripts/v8_numbers; 'line'
draws whole fixed-chi lines (format, chi rounded to 2 digits; chi0 for the omega = 1 scan), so that the
correlation along a line is not counted as independent information.

New runs (WP2, WP3): column shear wave, BGK, RNE, shifted int36 storage, 16 replicas (sub-ulp stochastic rounding
of the exact fp64 initial populations; seed crc32 of the second_var_runs key with block 'AO', so new seeds, shared
by the variants of one configuration), U = r eps_u with r = 2.56 * 2^k (k = 0..5: fp16 U = 0.00125 * 2^k, bf16
U = 0.01 * 2^k, the grid of results/u_scan.md extended), NE = 7 decay times, the amplitude sampled 100 times per
decay time, beta per replica in the windows of WINDOWS against an fp64 run of the same variant.  Design per
(format, r): chi in CHIS, N on a quarter-octave grid, 1.05 <= omega <= 1.99, chi exact on a line (nu from N).
Variants: horner (manuscript, ``theory_lab.Col``), split (``qmode="split"``), linear (u^2 terms dropped), omega
(the collision G* = G - fl(omega)(G - G_eq), Horner equilibrium; its fp64 reference uses the same stored
coefficient fl(omega), so its beta is round-off only, and r64_exact keeps the exact-omega rate as well).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
PRECS = ("fp16", "bf16")
QS = np.round(np.arange(-2.5, 2.51, 0.05), 10)
SEED = 2026
RATIOS = tuple(2.56 * 2**k for k in range(6))
CHIS = (0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8, 1.1, 1.6, 2.3, 3.2)
NGRID = tuple(sorted({int(round(8 * 2 ** (k / 4))) for k in range(0, 25)}))
OMEGA = (1.05, 1.99)
NE = 7
SPD = 100  # amplitude samples per decay time
WINDOWS = {"w1": (0.2, 1.0), "late": (1.0, 2.0), "w2": (0.2, 2.0), "w4": (0.2, 4.0), "w7": (0.2, 7.0),
           **{f"d{k}": (float(k), float(k + 1)) for k in range(1, 7)}}
TAG = "AO"
VARIANTS = ("horner", "split", "linear", "omega")
WP3_RATIOS = (RATIOS[3], RATIOS[0])  # 20.48 (fp16 at U = 1e-2) and 2.56 (bf16 at U = 1e-2)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def rjl(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(os.path.join(ROOT, "results", name), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def pct(v, lo, hi):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if len(v) else [math.nan, math.nan]


# --- fast crossover fit -------------------------------------------------------------------------------------

def _model(lx, lx0, p):
    return -1.0 / (1.0 + np.exp(np.clip(p * (lx - lx0), -50, 50)))


def fit(lx, b):
    """Least squares of Eq. (4) in (ln x0, p): coarse grid, then two zooms around the best cell."""
    L = np.linspace(lx.min() - 1, lx.max() + 1, 61)
    P = np.linspace(0.2, 6.0, 30)
    for _ in range(3):
        s = ((_model(lx[None, None, :], L[:, None, None], P[None, :, None]) - b) ** 2).mean(-1)
        i, j = np.unravel_index(np.argmin(s), s.shape)
        best = (L[i], P[j], s[i, j])
        dL, dP = L[1] - L[0], P[1] - P[0]
        L = np.linspace(L[i] - 1.5 * dL, L[i] + 1.5 * dL, 13)
        P = np.clip(np.linspace(P[j] - 1.5 * dP, P[j] + 1.5 * dP, 13), 0.2, 6.0)
    return {"x0": float(math.exp(best[0])), "p": float(best[1]), "rms": float(math.sqrt(best[2]))}


def stats(chi, kn, b, qs=QS):
    """q profiled (x = chi / Kn^q), its 95 % profile interval, and X0 at q = 1/2 (Kn units)."""
    lc, lk = np.log(chi), np.log(kn)
    res = [fit(lc - q * lk, b) for q in qs]
    rms = np.array([r["rms"] for r in res])
    i = int(np.argmin(rms))
    n = len(b)
    s = n * np.log(rms**2)
    ok = qs[s - s[i] <= 3.84]
    h = fit(lc - 0.5 * lk, b)
    return {"q": float(qs[i]), "q_lo": float(ok.min()), "q_hi": float(ok.max()), "xq": res[i]["x0"],
            "p_q": res[i]["p"], "rms_q": float(rms[i]), "X0": h["x0"], "p": h["p"], "rms_half": h["rms"],
            "rms_fixed": {f"{q:g}": float(rms[int(np.argmin(abs(qs - q)))]) for q in (0.0, 0.5, 1.0)}, "n": n}


def _resample(groups, rng):
    ug = sorted(set(groups))
    pick = rng.integers(0, len(ug), len(ug))
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    return np.array([i for k in pick for i in by[ug[k]]])


def _boot_chunk(a):
    chi, kn, b, groups, seeds = a
    out = []
    for s in seeds:
        i = _resample(groups, np.random.default_rng(s))
        st = stats(chi[i], kn[i], b[i])
        out.append((st["q"], st["X0"]))
    return out


def boot(rows, nboot, jobs, kind, ex=None, beta="beta"):
    """Fit on all rows plus a bootstrap ('design' or 'line') of q and X0."""
    chi = np.array([r["chi"] for r in rows])
    kn = np.array([1 / r["omega"] - 0.5 for r in rows])
    b = np.array([r[beta] for r in rows])
    st = stats(chi, kn, b)
    out = dict(st)
    if nboot:
        groups = [r["dp"] if kind == "design" else r["lid"] for r in rows]
        seeds = [SEED + k for k in range(nboot)]
        chunks = [(chi, kn, b, groups, seeds[k::jobs]) for k in range(jobs)]
        res = [x for part in (ex.map(_boot_chunk, chunks) if ex else map(_boot_chunk, chunks)) for x in part]
        bq = np.array([x[0] for x in res])
        bx = np.array([x[1] for x in res])
        out.update({"boot": kind, "nboot": nboot, "groups": len(set(groups)), "q68": pct(bq, 16, 84),
                    "q95": pct(bq, 2.5, 97.5), "X095": pct(bx, 2.5, 97.5), "X068": pct(bx, 16, 84),
                    "P_q_ge_1": float(np.mean(bq >= 1 - 1e-9)), "P_q_le_0": float(np.mean(bq <= 1e-9))})
    out["npos"] = int(sum(r[beta] > 0 for r in rows))
    out["omega_range"] = [min(r["omega"] for r in rows), max(r["omega"] for r in rows)]
    out["lines"] = len({r["lid"] for r in rows})
    return out


def fitcheck():
    """The fast fitter against theory_fit.fit on Table I's omega >= 1 sets (q_pin rows)."""
    from theory_fit import fit as gfit
    rows = existing()
    for prec in PRECS:
        f = dict((lab, g) for _, lab, g in wp1_specs())["Table I as published (58 / 36)"]
        rs = [r for r in rows if r["prec"] == prec and f(r)]
        chi = np.array([r["chi"] for r in rs])
        kn = np.array([1 / r["omega"] - 0.5 for r in rs])
        b = np.array([r["beta"] for r in rs])
        t = time.time()
        st = stats(chi, kn, b)
        dt = time.time() - t
        worst = 0.0
        for q in (0.0, 0.25, 0.5, 0.75, 1.0):
            a = fit(np.log(chi / kn**q), b)
            g = gfit(chi / kn**q, b)
            worst = max(worst, a["rms"] - g["rms"])
        print(f"{prec}: n = {len(rs)}, q = {st['q']:.2f} [{st['q_lo']:.2f}, {st['q_hi']:.2f}], X0 = {st['X0']:.3f} "
              f"(Kn units), rms(q) = {st['rms_q']:.4f}; {dt:.2f} s per profile; max rms(fast) - rms(grid) = "
              f"{worst:+.1e}")


# --- existing rows (WP1) ------------------------------------------------------------------------------------

SETS = ("earlier", "Q", "R", "W1", "EXT", "KIN", "ADAPT", "PREREG")
SET_DOC = {
    "earlier": "results/second_var.json points, shear, U = 1e-2 (every chi; the 36 of Table I are those with "
               "0.3 <= chi <= 3)",
    "Q": "results/q_pin.json set Q (half-octave N grid, chi in {0.5, 0.7, 1, 1.4, 2, 3})",
    "R": "results/q_pin.json set R (finer N, 0.5 <= omega <= 1.3)",
    "W1": "results/omega_one.json, var full (the omega = 1 scan and its neighbours, chi0 lines)",
    "EXT": "results/lineq_crossover.json, set EXT, full equilibrium, U = 1e-2 (chi 1.5, 2, 3, 10, 30, 100)",
    "KIN": "results/kinetic_runs.jsonl (omega_one design extended to omega 1.5, 1.7, 1.9)",
    "ADAPT": "results/kinetic_adaptive.jsonl (adaptive omega maps on 8 chi lines, 0.3 <= omega <= 1.99)",
    "PREREG": "results/kinetic_prereg_adaptive.jsonl + kinetic_prereg_stencil.jsonl (registered test, new seeds)",
}


def existing():
    """Every U = 1e-2 shear row of the 16-bit formats on main, one per (format, N, chi to 1e-3), first source wins
    in the order of SETS.  'dp' is the design point, 'lid' the fixed-chi line."""
    rows, seen = [], set()

    def add(s, prec, n, nu, beta, se, line=None, late=None):
        if prec not in EPS or beta is None:
            return
        chi = nu * (2 * math.pi / n) ** 2 / EPS[prec]
        k = (prec, n, round(chi, 3))
        if k in seen:
            return
        seen.add(k)
        om = 1 / (3 * nu + 0.5)
        ln = round(line if line is not None else chi, 2 if (line or chi) < 10 else 0)
        rows.append({"set": s, "prec": prec, "n": n, "nu": nu, "omega": om, "chi": chi, "beta": beta, "se": se,
                     "beta_late": late, "dp": (prec, n, round(nu, 9)), "lid": (prec, float(f"{ln:.2g}")),
                     "omega1": abs(om - 1) < 1e-9})

    for p in rj("second_var.json")["points"]:
        if p["flow"] == "shear" and p["U"] == 0.01:
            add("earlier", p["prec"], p["n"], p["nu"], p["beta"], p["se"])
    q = rj("q_pin.json")
    for s in ("Q", "R"):
        for r in q:
            if r["set"] == s:
                add(s, r["prec"], r["n"], r["nu"], r["beta"], r["se"], late=r["beta_late"])
    for r in rj("omega_one.json")["rows"]:
        if r["var"] == "full":
            add("W1", r["prec"], r["n"], r["nu"], r["beta"], r["se"], line=r["chi0"])
    for r in rj("lineq_crossover.json"):
        if r["set"] == "EXT" and not r["linear"] and r["U"] == 0.01:
            add("EXT", r["prec"], r["n"], r["nu"], r["beta"], r["se"], late=r["beta_late"])
    for r in rjl("kinetic_runs.jsonl"):
        add("KIN", r["prec"], r["n"], r["nu"], r["beta"], r["se"], line=r["chi0"])
    for r in rjl("kinetic_adaptive.jsonl"):
        add("ADAPT", r["prec"], r["n"], r["nu"], r["beta"], r["se"], line=r["chi0"])
    for f in ("kinetic_prereg_adaptive.jsonl", "kinetic_prereg_stencil.jsonl"):
        for r in rjl(f):
            add("PREREG", r["prec"], r["n"], r["nu"], r["beta"], r["se"], line=r["chi0"])
    # Table I's omega >= 1 rows exactly as q_pin.analyse selects them: the earlier rows with the stored chi field in
    # [0.3, 3] (strict float comparison) plus the set-Q rows with omega >= 1, 16 finite replicas, not among them.
    import q_pin as QP
    t1 = set()
    for prec in PRECS:
        old = QP.old_rows(prec)
        ok = {QP.gkey(o) for o in old}
        for r in old + [r for r in q if r["set"] == "Q" and r["prec"] == prec and r["omega"] >= 1
                        and r["finite"] == 16 and QP.gkey(r) not in ok]:
            if r["omega"] >= 1:
                t1.add((prec, r["n"], round(r["nu"] * (2 * math.pi / r["n"]) ** 2 / EPS[prec], 3)))
    for r in rows:
        r["t1"] = (r["prec"], r["n"], round(r["chi"], 3)) in t1
    return rows


def wp1_specs():
    """(group, label, selector) of every fit of WP1.  Base = earlier + Q + R + W1 + EXT, omega > 1, 0.3 <= chi <= 3
    (the referee's 'all eligible' rows)."""
    base_sets = ("earlier", "Q", "R", "W1", "EXT")

    def sel(sets=base_sets, olo=1.0, ohi=2.0, chi=(0.3, 3.0), nmin=0, strict=True):
        def f(r):
            return (r["set"] in sets and (r["omega"] > olo + 1e-9 if strict else r["omega"] >= olo - 1e-9)
                    and r["omega"] < ohi and (chi is None or chi[0] * (1 - 1e-4) <= r["chi"] <= chi[1] * (1 + 1e-4))
                    and r["n"] >= nmin)
        return f

    S = []
    # row sets and their unions
    S.append(("sets", "Table I as published (58 / 36)", lambda r: r["t1"]))
    S.append(("sets", "earlier + Q, omega >= 1", sel(("earlier", "Q"), strict=False)))
    S.append(("sets", "earlier only, omega > 1", sel(("earlier",))))
    S.append(("sets", "Q only, omega > 1", sel(("Q",))))
    S.append(("sets", "earlier + Q, omega > 1", sel(("earlier", "Q"))))
    S.append(("sets", "earlier + Q + R", sel(("earlier", "Q", "R"))))
    S.append(("sets", "earlier + Q + R + W1", sel(("earlier", "Q", "R", "W1"))))
    S.append(("sets", "base: earlier + Q + R + W1 + EXT", sel()))
    S.append(("sets", "base + KIN", sel(base_sets + ("KIN",))))
    S.append(("sets", "base + KIN + PREREG", sel(base_sets + ("KIN", "PREREG"))))
    S.append(("sets", "base + KIN + ADAPT + PREREG", sel(base_sets + ("KIN", "ADAPT", "PREREG"))))
    S.append(("sets", "W1 + KIN + ADAPT + PREREG only", sel(("W1", "KIN", "ADAPT", "PREREG"))))
    # cuts on the base
    for lo in (1.05, 1.1, 1.2, 1.3, 1.5):
        S.append(("omega_lo", f"base, omega >= {lo:g}", sel(olo=lo, strict=False)))
    for hi in (1.95, 1.9, 1.8, 1.7):
        S.append(("omega_hi", f"base, omega < {hi:g}", sel(ohi=hi)))
    for nm in (16, 24, 32):
        S.append(("nmin", f"base, N >= {nm}", sel(nmin=nm)))
    S.append(("chi", "base, 0.2 <= chi <= 3", sel(chi=(0.2, 3.0))))
    S.append(("chi", "base, every chi", sel(chi=None)))
    S.append(("chi", "base, 0.5 <= chi <= 3", sel(chi=(0.5, 3.0))))
    S.append(("chi", "base, 0.3 <= chi <= 2", sel(chi=(0.3, 2.0))))
    return S


def wp1(nboot, jobs):
    rows = existing()
    for r in rows:
        r["beta_clip"] = min(r["beta"], 0.0)
    L = ["# WP1: the omega > 1 threshold law refitted on the existing rows (scripts/amp_order.py wp1)", "",
         "Every fit: Eq. (4), x = chi / Kn^q, q profiled on -2.5 ... 2.5 (step 0.05); X0 = threshold of chi / Kn^(1/2) "
         "(Kn units; Table I's value).  Intervals: 95 % of " + str(nboot) + " bootstrap resamples (200 for sets of "
         "more than 300 rows), over design "
         "points ('design', as Table I) and over fixed-chi lines ('line').  'clip': beta > 0 set to 0 (treated as "
         "'no stall').  Rows: one per (format, N, chi to 1e-3), first source in this order:", ""]
    L += [f"* {s}: {SET_DOC[s]}" for s in SETS]
    L += ["", "## Row inventory (omega > 1)", "", "| format | set | rows | 0.3 <= chi <= 3 | lines | omega range |",
          "|---|---|---|---|---|---|"]
    J = {"inventory": [], "fits": []}
    for prec in PRECS:
        for s in SETS:
            g = [r for r in rows if r["prec"] == prec and r["set"] == s and r["omega"] > 1 + 1e-9]
            if not g:
                continue
            gi = [r for r in g if 0.3 <= r["chi"] <= 3]
            J["inventory"].append({"prec": prec, "set": s, "n": len(g), "n_chi": len(gi)})
            L.append(f"| {prec} | {s} | {len(g)} | {len(gi)} | {len({r['lid'] for r in g})} | "
                     f"{min(r['omega'] for r in g):.3f}-{max(r['omega'] for r in g):.3f} |")
    L += ["", "## Fits", "",
          "| group | rows | format | n | lines | q (profile 95 %) | q design 95 % | q line 95 % | X0 | X0 design 95 % | "
          "X0 line 95 % | rms q / 1/2 | beta>0 | q clip | X0 clip |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    with ProcessPoolExecutor(jobs) as ex:
        for grp, lab, f in wp1_specs():
            for prec in PRECS:
                rs = [r for r in rows if r["prec"] == prec and f(r)]
                if len(rs) < 8:
                    continue
                nb = nboot if len(rs) <= 300 else min(nboot, 200)
                d = boot(rs, nb, jobs, "design", ex)
                ln = boot(rs, nb, jobs, "line", ex)
                cl = boot(rs, 0, jobs, "design", ex, beta="beta_clip")
                J["fits"].append({"group": grp, "label": lab, "prec": prec, "design": d, "line": ln, "clip": cl,
                                  "sets": sorted({r["set"] for r in rs})})
                c = lambda v: f"{v[0]:.2f}-{v[1]:.2f}"  # noqa: E731
                L.append(f"| {grp} | {lab} | {prec} | {d['n']} | {d['lines']} | {d['q']:.2f} [{d['q_lo']:.2f}, "
                         f"{d['q_hi']:.2f}] | {c(d.get('q95', [math.nan] * 2))} | {c(ln.get('q95', [math.nan] * 2))} | "
                         f"{d['X0']:.2f} | {c(d.get('X095', [math.nan] * 2))} | {c(ln.get('X095', [math.nan] * 2))} | "
                         f"{d['rms_q']:.3f} / {d['rms_half']:.3f} | {d['npos']} | {cl['q']:.2f} | {cl['X0']:.2f} |")
                print(grp, lab, prec, f"q {d['q']:.2f}", flush=True)
    L += ["", wp1_uscan(J, nboot, jobs), "", wp1_lineq(J, nboot, jobs)]
    open(os.path.join(ROOT, "results", "amp_order_wp1.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "amp_order_wp1.json"), "w"), indent=1, default=str)
    print("\n".join(L))


def _boot_half(a):
    """(q, X0 at q = 1/2) per resample; q only when ``full``."""
    chi, kn, b, groups, seeds, full = a
    out = []
    lx = np.log(chi) - 0.5 * np.log(kn)
    for s in seeds:
        i = _resample(groups, np.random.default_rng(s))
        q = stats(chi[i], kn[i], b[i])["q"] if full else math.nan
        out.append((q, fit(lx[i], b[i])["x0"]))
    return out


def boot_x0(rows, nboot, jobs, ex, full=True, kind="design"):
    """Bootstrap arrays of (q, X0) over design points (or lines)."""
    chi = np.array([r["chi"] for r in rows])
    kn = np.array([1 / r["omega"] - 0.5 for r in rows])
    b = np.array([r["beta"] for r in rows])
    groups = [r["dp"] if kind == "design" else r["lid"] for r in rows]
    if not nboot:
        return np.full(1, math.nan), np.full(1, math.nan)
    seeds = [SEED + k for k in range(nboot)]
    res = [x for part in ex.map(_boot_half, [(chi, kn, b, groups, seeds[k::jobs], full) for k in range(jobs)])
           for x in part]
    return np.array([x[0] for x in res]), np.array([x[1] for x in res])


def uscan_rows():
    rows = []
    for r in rj("u_scan.json"):
        if r["block"] != "U" or r["wide"] or r["beta"] is None:
            continue
        rows.append({**r, "r": r["U"] / EPS[r["prec"]], "dp": (r["prec"], r["n"], round(r["nu"], 9)),
                     "lid": (r["prec"], round(r["chi"], 2))})
    return rows


def trend(rs, X, BX):
    """Slope of ln X0 on ln r and its bootstrap interval (resamples paired by index)."""
    lr = np.log(rs)
    s0 = float(np.polyfit(lr, np.log(X), 1)[0])
    sb = np.array([np.polyfit(lr, np.log(BX[:, k]), 1)[0] for k in range(BX.shape[1])])
    return {"s": s0, "ci68": pct(sb, 16, 84), "ci95": pct(sb, 2.5, 97.5)}


def wp1_uscan(J, nboot=1000, jobs=4):
    rows = uscan_rows()
    L = ["## WP1 b: amplitude scan (results/u_scan.json, block U, plain)", "",
         "Fixed-chi lines chi in {0.1, 0.3, 1, 3}, all at omega > 1 (1.01-1.996), 16 replicas, beta over [0.2, 1].  "
         "Per (format, U): q free (profile 95 %, bootstrap 68 %) and X0 = threshold of chi / Kn^(1/2) (Kn units), "
         f"{nboot} design-point resamples.  Row set A: 0.3 <= chi <= 3 (as results/u_scan.md); B: every chi "
         "(adds chi = 0.1).", "",
         "| rows | format | U | r = U/eps_u | n | q (profile 95 %) | q boot 68 % | X0 (95 %) | rms q / 1/2 | beta > 0.05 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    J["uscan"] = {"per": [], "trend": {}, "ratio": {}}
    B = {}
    with ProcessPoolExecutor(jobs) as ex:
        for lab, chi in (("A", (0.3, 3.0)), ("B", (0.0, 3.0))):
            for prec in PRECS:
                for U in sorted({r["U"] for r in rows if r["prec"] == prec}):
                    rs = [r for r in rows if r["prec"] == prec and r["U"] == U
                          and chi[0] - 1e-9 <= r["chi"] <= chi[1] + 1e-9]
                    ch = np.array([r["chi"] for r in rs])
                    kn = np.array([1 / r["omega"] - 0.5 for r in rs])
                    b = np.array([r["beta"] for r in rs])
                    st = stats(ch, kn, b)
                    bq, bx = boot_x0(rs, nboot, jobs, ex)
                    B[(lab, prec, U)] = (st["X0"], bx, st["q"], bq)
                    rec = {"rows": lab, "prec": prec, "U": U, "r": U / EPS[prec], "n": len(rs), **st,
                           "X095": pct(bx, 2.5, 97.5), "q68": pct(bq, 16, 84), "q95": pct(bq, 2.5, 97.5),
                           "npos": int(sum(x > 0.05 for x in b))}
                    J["uscan"]["per"].append(rec)
                    L.append(f"| {lab} | {prec} | {U:.4g} | {U / EPS[prec]:.3g} | {len(rs)} | {st['q']:.2f} "
                             f"[{st['q_lo']:.2f}, {st['q_hi']:.2f}] | {rec['q68'][0]:.2f}-{rec['q68'][1]:.2f} | "
                             f"{st['X0']:.2f} ({rec['X095'][0]:.2f}-{rec['X095'][1]:.2f}) | {st['rms_q']:.3f} / "
                             f"{st['rms_half']:.3f} | {rec['npos']} |")
                    print("uscan", lab, prec, U, flush=True)
    L += ["", "Trend of X0 and of q with r over the whole scanned range (slope of ln X0, and of q, on ln r; "
          "95 % from the per-U resamples, paired by index):", ""]
    for lab in ("A", "B"):
        for prec in PRECS:
            Us = sorted(U for (l2, p, U) in B if l2 == lab and p == prec)
            rs = [U / EPS[prec] for U in Us]
            X = [B[(lab, prec, U)][0] for U in Us]
            t = trend(rs, X, np.array([B[(lab, prec, U)][1] for U in Us]))
            Q = np.array([B[(lab, prec, U)][2] for U in Us])
            BQ = np.array([B[(lab, prec, U)][3] for U in Us])
            lr = np.log(rs)
            sq = float(np.polyfit(lr, Q, 1)[0])
            sqb = np.array([np.polyfit(lr, BQ[:, k], 1)[0] for k in range(BQ.shape[1])])
            t["q_slope"], t["q_slope95"] = sq, pct(sqb, 2.5, 97.5)
            t["X0_range"] = [min(X), max(X)]
            J["uscan"]["trend"][f"{lab} {prec}"] = t
            L.append(f"* {lab} {prec}: r = {rs[0]:.3g}-{rs[-1]:.3g}; X0 from {min(X):.2f} to {max(X):.2f} (factor "
                     f"{max(X) / min(X):.2f}); d ln X0 / d ln r = {t['s']:+.3f} (95 % {t['ci95'][0]:+.3f} ... "
                     f"{t['ci95'][1]:+.3f}); dq / d ln r = {sq:+.3f} (95 % {t['q_slope95'][0]:+.3f} ... "
                     f"{t['q_slope95'][1]:+.3f}); q range {Q.min():.2f}-{Q.max():.2f}")
    L += ["", "BF16 / FP16 ratio of X0 at matched r (bf16 at U, fp16 at U/8) and at equal U:", "",
          "| rows | match | r or U | ratio (95 %) |", "|---|---|---|---|"]
    for lab in ("A", "B"):
        for match in ("r", "U"):
            lg, lgb = [], []
            for Ub in sorted(U for (l2, p, U) in B if l2 == lab and p == "bf16"):
                Uf = Ub / 8 if match == "r" else Ub
                kf = [k for k in B if k[0] == lab and k[1] == "fp16" and abs(k[2] - Uf) < 1e-9]
                if not kf:
                    continue
                xb, bb = B[(lab, "bf16", Ub)][:2]
                xf, bf = B[kf[0]][:2]
                rb = bb / bf
                lg.append(math.log(xb / xf))
                lgb.append(np.log(rb))
                L.append(f"| {lab} | {match} | {Ub / EPS['bf16'] if match == 'r' else Ub:.3g} | {xb / xf:.2f} "
                         f"({pct(rb, 2.5, 97.5)[0]:.2f}-{pct(rb, 2.5, 97.5)[1]:.2f}) |")
            gm = math.exp(np.mean(lg))
            gmb = np.exp(np.mean(np.array(lgb), 0))
            J["uscan"]["ratio"][f"{lab} {match}"] = {"gmean": gm, "ci95": pct(gmb, 2.5, 97.5), "n": len(lg)}
            L.append(f"| {lab} | {match} | geometric mean of {len(lg)} | {gm:.2f} ({pct(gmb, 2.5, 97.5)[0]:.2f}-"
                     f"{pct(gmb, 2.5, 97.5)[1]:.2f}) |")
    return "\n".join(L)


def c95(v):
    return "-" if not v or not all(map(math.isfinite, v)) else f"{v[0]:.2f}-{v[1]:.2f}"


def lineq_rows():
    out = {False: [], True: []}
    for r in rj("lineq_crossover.json"):
        if r["set"] in ("S60", "EXT") and r["U"] == 0.01 and r["beta"] is not None:
            out[r["linear"]].append({**r, "dp": (r["prec"], r["n"], round(r["nu"], 9)),
                                     "lid": (r["prec"], float(f"{r['chi']:.2g}"))})
    return out


def wp1_lineq(J, nboot=1000, jobs=4):
    R = lineq_rows()
    L = ["## WP1 c: linear against full equilibrium on the paired design (results/lineq_crossover.json)", "",
         "S60 + EXT, U = 1e-2, the same configurations, initial states and seeds for both equilibria; omega > 1.  "
         f"q profiled, 95 % from {nboot} resamples over design points and over lines.", "",
         "| chi rows | format | equilibrium | n | q (profile 95 %) | q design 95 % | q line 95 % | X0 (q = 1/2) | "
         "rms q / 1/2 / 0 |", "|---|---|---|---|---|---|---|---|---|"]
    J["lineq"] = []
    with ProcessPoolExecutor(jobs) as ex:
        for lab, chi in (("0.3-3", (0.3, 3.0)), ("all", (0.0, 1e9))):
            for prec in PRECS:
                keys = None
                for lin in (False, True):
                    ks = {r["dp"] for r in R[lin] if r["prec"] == prec and r["omega"] > 1 + 1e-9
                          and chi[0] <= r["chi"] <= chi[1]}
                    keys = ks if keys is None else keys & ks
                for lin in (False, True):
                    rs = [r for r in R[lin] if r["prec"] == prec and r["dp"] in keys]
                    d = boot(rs, nboot, jobs, "design", ex)
                    ln = boot(rs, nboot, jobs, "line", ex)
                    J["lineq"].append({"chi": lab, "prec": prec, "linear": lin, "design": d, "line": ln})
                    L.append(f"| {lab} | {prec} | {'linear' if lin else 'full'} | {d['n']} | {d['q']:.2f} "
                             f"[{d['q_lo']:.2f}, {d['q_hi']:.2f}] | {c95(d.get('q95'))} | "
                             f"{c95(ln.get('q95'))} | {d['X0']:.2f} | {d['rms_q']:.3f} / "
                             f"{d['rms_half']:.3f} / {d['rms_fixed']['0']:.3f} |")
                    print("lineq", lab, prec, lin, flush=True)
    return "\n".join(L)


# --- runs (WP2, WP3) ----------------------------------------------------------------------------------------

def _omega_kernel():
    import numba as nb
    from lbmlp.fast import _round

    @nb.njit
    def run(f, g, nsteps, fm, K, om, c45, c15, R_ref, st):
        """theory_lab.run_col (shifted storage, Horner equilibrium) with the collision G* = G - fl(omega)(G - G_eq):
        post_i = rnd(G_i - rnd(om * neq_i)), as lbmlp.d2q9 with relax = omega."""
        nR, NY = f.shape[1], f.shape[2]
        cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
        cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
        fi = np.empty(9)
        feq = np.empty(9)
        for t in range(nsteps):
            for r in range(nR):
                for y in range(NY):
                    for i in range(9):
                        fi[i] = f[i, r, y]
                    m = fi[0]
                    for i in range(1, 9):
                        m = _round(m + fi[i], fm, False, st)
                    jx = fi[1]
                    jx = _round(jx - fi[3], fm, False, st)
                    jx = _round(jx + fi[5], fm, False, st)
                    jx = _round(jx - fi[6], fm, False, st)
                    jx = _round(jx - fi[7], fm, False, st)
                    jx = _round(jx + fi[8], fm, False, st)
                    jy = fi[2]
                    jy = _round(jy - fi[4], fm, False, st)
                    jy = _round(jy + fi[5], fm, False, st)
                    jy = _round(jy + fi[6], fm, False, st)
                    jy = _round(jy - fi[7], fm, False, st)
                    jy = _round(jy - fi[8], fm, False, st)
                    R = _round(R_ref + m, fm, False, st)
                    drho = _round(m / 36.0, fm, False, st)
                    rho = _round(R / 36.0, fm, False, st)
                    ux = _round(jx / R, fm, False, st)
                    uy = _round(jy / R, fm, False, st)
                    usq = _round(_round(ux * ux, fm, False, st) + _round(uy * uy, fm, False, st), fm, False, st)
                    b = _round(c15 * usq, fm, False, st)
                    for i in range(9):
                        if cx[i] == 0:
                            c = cy[i] * uy
                        elif cy[i] == 0:
                            c = cx[i] * ux
                        else:
                            c = _round(cx[i] * ux + cy[i] * uy, fm, False, st)
                        a = _round(_round(c45 * c, fm, False, st) + 3.0, fm, False, st)
                        a = _round(a * c, fm, False, st)
                        P = _round(a - b, fm, False, st)
                        feq[i] = _round(K[i] * _round(drho + _round(rho * P, fm, False, st), fm, False, st),
                                        fm, False, st)
                    for i in range(9):
                        neq = _round(fi[i] - feq[i], fm, False, st)
                        g[i, r, (y + cy[i]) % NY] = _round(fi[i] - _round(om * neq, fm, False, st), fm, False, st)
            for i in range(9):
                for r in range(nR):
                    for y in range(NY):
                        f[i, r, y] = g[i, r, y]
        return nsteps

    return run


_OMK = []


def column(prec, j, reps, coef_prec=None):
    """A theory_lab.Col for the variant of job j; for 'omega' its step is the omega-form kernel with the stored
    coefficient fl(omega) in ``coef_prec`` (default: prec)."""
    from theory_lab import Col
    v = j["variant"]
    kw = {"split": {"qmode": "split"}, "linear": {"linear": True}}.get(v, {})
    c = Col(prec, j["n"], j["nu"], U=j["U"], reps=reps, tag=j.get("tag", TAG), **kw)
    if v == "omega":
        if not _OMK:
            _OMK.append(_omega_kernel())
        from lbmlp.precision import Arith
        cp = coef_prec or prec
        om = 1 / (3 * j["nu"] + 0.5)
        c.omega_hat = om if cp == "fp64" else float(Arith(cp).const(om))

        def step(n, c=c):
            _OMK[0](c.f, c.g, n, c.fm, c.K, c.omega_hat, c.c45, c.c15, c.R_ref, c.st)
            c.t += n
        c.step = step
    return c


def history(prec, j, reps, steps, every, coef_prec=None):
    c = column(prec, j, reps, coef_prec)
    ts, amps = [0], [c.amp()]
    while c.t < steps:
        c.step(min(every, steps - c.t))
        ts.append(c.t)
        amps.append(c.amp())
    return c, np.array(ts), np.array(amps)


def rates(t, a, w, lam):
    sel = (lam * t >= w[0] - 1e-12) & (lam * t <= w[1] + 1e-12)
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def jkey(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def jobs(sets):
    """WP2: horner at every (format, r); WP3: split, linear, omega at r in WP3_RATIOS (horner shared with WP2)."""
    out = []
    for prec in PRECS:
        for ratio in RATIOS:
            vs = (["horner"] if "WP2" in sets else []) + \
                (["split", "linear", "omega"] if "WP3" in sets and ratio in WP3_RATIOS else [])
            for chi in CHIS:
                for n in NGRID:
                    nu = chi * EPS[prec] / (2 * math.pi / n) ** 2
                    om = 1 / (3 * nu + 0.5)
                    if OMEGA[0] <= om <= OMEGA[1]:
                        for v in vs:
                            out.append({"prec": prec, "r": ratio, "U": ratio * EPS[prec], "chi0": chi, "n": n,
                                        "nu": nu, "variant": v})
    return out


def cost(j):
    """Seconds, calibrated on results/q_pin.json (fp16 N 256, 8192 steps, 16 + 1 replicas: 13.6 s)."""
    lam = j["nu"] * (2 * math.pi / j["n"]) ** 2
    return j["n"] * math.ceil(j.get("ne", NE) / lam) / 1.54e5 * (1.6 if j["variant"] == "omega" else 1.0)


def work(j):
    t0 = time.time()
    lam = j["nu"] * (2 * math.pi / j["n"]) ** 2
    ne = j.get("ne", NE)
    steps = math.ceil(ne / lam)
    every = max(1, int(1 / (lam * SPD)))
    c, t, a = history(j["prec"], j, 16, steps, every)
    _, t64, a64 = history("fp64", j, 1, steps, every, coef_prec=j["prec"] if j["variant"] == "omega" else None)
    out = {**j, "key": jkey(j), "omega": 1 / (3 * j["nu"] + 0.5), "chi": lam / EPS[j["prec"]], "lam": lam,
           "steps": steps, "every": every, "r64": {}, "betas": {}}
    for w, lim in ((w, lim) for w, lim in WINDOWS.items() if lim[1] <= ne):
        r64 = float(rates(t64, a64, lim, lam)[0])
        out["r64"][w] = r64
        out["betas"][w] = [None if not math.isfinite(x) else float(f"{x:.6g}") for x in rates(t, a, lim, lam) / r64 - 1]
    if j["variant"] == "omega":  # exact-omega reference rate (fp64 horner run: sigma form with the exact omega)
        _, te, ae = history("fp64", dict(j, variant="horner"), 1, steps, every)
        out["r64_exact"] = {w: float(rates(te, ae, lim, lam)[0]) for w, lim in WINDOWS.items()}
        out["omega_hat"] = c.omega_hat
    idx = [int(np.argmin(abs(lam * t - k))) for k in range(1, ne + 1)]
    out["aratio"] = [[float(f"{x:.6g}") for x in a[i] / a64[i, 0]] for i in idx]
    out["frozen"] = int(np.sum(a[-1] == a[-2]))
    out["seconds"] = time.time() - t0
    return out


def selftest():
    """(1) The omega-form kernel equals lbmlp.d2q9 with relax = omega step by step (fp16, bf16); (2) the history
    runner (Col, tag N, NE = 2 sampling) reproduces a committed q_pin row in the window [0.2, 1]."""
    global NE, TAG
    from lbmlp.d2q9 import D2Q9, Config
    from second_var_runs import fields, job, key
    j = job(TAG, "shear", "fp16", 16, 0.004, U=0.01, reps=2)
    seed = zlib.crc32(key(j).encode())
    rho, ux, uy, _ = fields(j, np.zeros(2))
    for prec in ("fp16", "bf16"):
        s = D2Q9(Config(prec, True, "omega", "int36", 0, "rne", seed=seed), j["nu"], rho, ux, uy)
        c = column(prec, {"variant": "omega", "n": 16, "nu": 0.004, "U": 0.01}, 2)
        s.f = c.f[:, :, None, :].astype(s.ar.dtype)
        assert float(s.omega) == c.omega_hat
        for k in range(5):
            s.step(1)
            c.step(1)
            assert np.array_equal(np.asarray(s.f, np.float64)[:, :, 0, :], c.f), (prec, k)
        print(f"{prec}: omega-form kernel equals D2Q9(relax=omega) over 5 steps; omega_hat = {c.omega_hat!r}")
    ref = [r for r in rj("q_pin.json") if r["set"] == "Q" and r["prec"] == "bf16"][0]
    sv = (NE, TAG)
    NE, TAG = 2, "N"
    try:
        lam = ref["nu"] * (2 * math.pi / ref["n"]) ** 2
        steps = math.ceil(2 / lam)
        every = max(1, steps // 200)
        jj = {"variant": "horner", "prec": "bf16", "n": ref["n"], "nu": ref["nu"], "U": 0.01}
        _, t, a = history("bf16", jj, 16, steps, every)
        _, t64, a64 = history("fp64", jj, 1, steps, every)
        b = rates(t, a, (0.2, 1.0), lam) / rates(t64, a64, (0.2, 1.0), lam)[0] - 1
        print(f"history runner, tag N, NE 2: bf16 N {ref['n']} beta {b.mean()!r} against q_pin {ref['beta']!r}")
        assert abs(b.mean() - ref["beta"]) < 1e-12
    finally:
        NE, TAG = sv
    print("selftest ok")


def estimate(sets):
    js = jobs(sets)
    by = {}
    for j in js:
        k = (j["prec"], j["variant"])
        n, s = by.get(k, (0, 0.0))
        by[k] = (n + 1, s + cost(j))
    for k, (n, s) in sorted(by.items()):
        print(f"{k[0]} {k[1]}: {n} runs, {s / 3600:.2f} core-h")
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.2f} core-h (calibrated on q_pin)")


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    return done


def run(sets, raw, njobs):
    t1 = "T1" in sets
    path = os.path.join(raw, "short_tests_t1_runs.jsonl" if t1 else "amp_order_runs.jsonl")
    js = t1_jobs() if t1 else jobs(sets)
    done = load(path)
    todo = [j for j in js if jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            b = [x for x in r["betas"]["w1"] if x is not None]
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                              if k in ("prec", "variant", "r", "n", "omega", "chi", "seconds")}
                             | {"beta": round(float(np.mean(b)), 4) if b else None}), flush=True)


def compact(raw, t1=False):
    name = "short_tests_t1_runs.jsonl" if t1 else "amp_order_runs.jsonl"
    rows = list(load(os.path.join(raw, name)).values())
    rows.sort(key=lambda r: (r["prec"], r["variant"], r["r"], r.get("off", 0), r["chi0"], r["n"]))
    with gzip.open(os.path.join(ROOT, "results", name + ".gz"), "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"{len(rows)} rows -> results/{name}.gz")


# --- analysis of the new runs -------------------------------------------------------------------------------

def new_rows(win="w1", ref="same", name="amp_order_runs.jsonl.gz"):
    """Rows of results/``name`` with beta = replica mean in window ``win``; ref = 'exact' rescales the omega variant
    to the exact-omega fp64 rate.  'tag' is the seed block (design) of the run, part of 'dp' and 'lid'."""
    out = []
    for r in rjl(name):
        b = np.array([np.nan if x is None else x for x in r["betas"][win]], float)
        if ref == "exact" and r["variant"] == "omega":
            b = (1 + b) * r["r64"][win] / r["r64_exact"][win] - 1
        ok = np.isfinite(b)
        out.append({**{k: r[k] for k in ("prec", "variant", "r", "U", "chi0", "n", "nu", "omega", "chi", "lam",
                                         "frozen")},
                    "reps": b, "beta": float(b[ok].mean()) if ok.any() else None, "finite": int(ok.sum()),
                    "chi_meas": r["r64"]["w1"] / EPS[r["prec"]], "tag": r.get("tag", TAG), "off": r.get("off"),
                    "dp": (r["prec"], round(r["r"], 6), r.get("tag", TAG), r["n"], round(r["nu"], 12)),
                    "lid": (r["prec"], round(r["r"], 6), r.get("tag", TAG), r["chi0"])})
    return [r for r in out if r["beta"] is not None]


def crossing_line(rs, level, absval=False, beta=None):
    """First crossing of beta = level (or |beta| = -level) scanning from small to large Kn; ln Kn* by linear
    interpolation in beta.  Returns (Kn*, flag, number of crossings): flag 'ok', '<min' or '>max'."""
    rs = sorted(rs, key=lambda r: 1 / r["omega"])
    kn = np.array([1 / r["omega"] - 0.5 for r in rs])
    b = np.array([r["beta"] for r in rs] if beta is None else beta)
    y = -np.abs(b) if absval else b
    below = y <= level
    nx = int(np.sum(below[1:] != below[:-1]))
    if below[0]:
        return math.nan, "<min", nx
    if not below.any():
        return math.nan, ">max", nx
    i = int(np.argmax(below))
    f = (level - y[i - 1]) / (y[i] - y[i - 1])
    return float(math.exp(math.log(kn[i - 1]) + f * (math.log(kn[i]) - math.log(kn[i - 1])))), "ok", nx


def crossings(rows, level=-0.5, absval=False):
    by = {}
    for r in rows:
        by.setdefault(r["lid"], []).append(r)
    out = []
    for lid, rs in sorted(by.items()):
        if len(rs) < 3:
            continue
        k, flag, nx = crossing_line(rs, level, absval)
        out.append({"lid": lid, "chi0": rs[0]["chi0"], "kn": k, "flag": flag, "nx": nx, "rows": rs})
    return out


def law_from_crossings(cr):
    ok = [c for c in cr if c["flag"] == "ok"]
    if len(ok) < 2:
        return {"n": len(ok), "q": math.nan, "X0": math.nan, "X0_half": math.nan}
    lk = np.log([c["kn"] for c in ok])
    lc = np.log([c["chi0"] for c in ok])
    q, a = np.polyfit(lk, lc, 1)
    return {"n": len(ok), "q": float(q), "X0": float(math.exp(a)), "X0_half": float(math.exp(np.mean(lc - 0.5 * lk))),
            "rms": float(np.sqrt(np.mean((lc - a - q * lk) ** 2)))}


def boot_crossings(cr, level, absval, nboot, rng):
    """Replica bootstrap (replicas resampled within every configuration, crossings recomputed) and line bootstrap
    (bracketed crossings resampled) of the crossing law."""
    rq, rx, lq, lx = [], [], [], []
    for _ in range(nboot):
        c2 = []
        for c in cr:
            bb = []
            for r in sorted(c["rows"], key=lambda r: 1 / r["omega"]):
                v = r["reps"][np.isfinite(r["reps"])]
                bb.append(float(v[rng.integers(0, len(v), len(v))].mean()))
            k, flag, _ = crossing_line(c["rows"], level, absval, beta=bb)
            c2.append({"chi0": c["chi0"], "kn": k, "flag": flag})
        f = law_from_crossings(c2)
        rq.append(f["q"])
        rx.append(f["X0_half"])
        ok = [c for c in cr if c["flag"] == "ok"]
        if len(ok) >= 2:
            pick = [ok[i] for i in rng.integers(0, len(ok), len(ok))]
            f = law_from_crossings(pick) if len({p["chi0"] for p in pick}) > 1 else {"q": math.nan, "X0_half": math.nan}
            lq.append(f["q"])
            lx.append(f["X0_half"])
    return {"rep_q95": pct(rq, 2.5, 97.5), "rep_X095": pct(rx, 2.5, 97.5), "line_q95": pct(lq, 2.5, 97.5),
            "line_X095": pct(lx, 2.5, 97.5), "rep_q": rq, "rep_X0": rx}


def group_fit(rs, nboot, jobs, ex, rng, level=-0.5):
    d = boot(rs, nboot, jobs, "design", ex)
    ln = boot(rs, nboot, jobs, "line", ex)
    cr = crossings(rs, level)
    law = law_from_crossings(cr)
    bc = boot_crossings(cr, level, False, nboot, rng) if nboot else {}
    flags = {f: sum(c["flag"] == f for c in cr) for f in ("ok", "<min", ">max")}
    return {"design": d, "line": ln, "cross": {**law, **{k: v for k, v in bc.items() if not k.startswith("rep_q") and
                                                         k != "rep_X0"}, "rep_q95": bc.get("rep_q95"),
                                               "flags": flags, "multi": sum(c["nx"] > 1 for c in cr),
                                               "points": [[c["chi0"], c["kn"], c["flag"], c["nx"]] for c in cr]},
            "_bq": bc.get("rep_q"), "_bx": bc.get("rep_X0")}


def joint_models(rows):
    """AIC of nested crossover models over the horner rows of both formats and every r (groups g = (format, r)).
    Each group keeps its own (x0, p) unless stated.  RSS minimised over the q grid where q is shared."""
    G = {}
    for r in rows:
        G.setdefault((r["prec"], round(r["r"], 6)), []).append(r)
    arr = {g: (np.log([r["chi"] for r in rs]), np.log([1 / r["omega"] - 0.5 for r in rs]),
               np.array([r["beta"] for r in rs])) for g, rs in G.items()}
    n = sum(len(v[2]) for v in arr.values())
    rss_g = {g: np.array([fit(lc - q * lk, b)["rms"] ** 2 * len(b) for q in QS]) for g, (lc, lk, b) in arr.items()}
    out = {}

    def aic(rss, k):
        return n * math.log(rss / n) + 2 * k

    ng = len(G)
    free = sum(v.min() for v in rss_g.values())
    out["q per (format, r)"] = {"rss": free, "k": 3 * ng, "aic": aic(free, 3 * ng)}
    for p in PRECS:
        pass
    fm = sum(min(sum(rss_g[g] for g in G if g[0] == p)) for p in PRECS)
    out["q per format"] = {"rss": fm, "k": 2 * ng + 2, "aic": aic(fm, 2 * ng + 2),
                           "q": {p: float(QS[np.argmin(sum(rss_g[g] for g in G if g[0] == p))]) for p in PRECS}}
    tot = sum(rss_g.values())
    out["q common"] = {"rss": float(tot.min()), "k": 2 * ng + 1, "aic": aic(float(tot.min()), 2 * ng + 1),
                       "q": float(QS[np.argmin(tot)])}
    rs_ = sorted({g[1] for g in G})
    sh = []
    for q in QS:
        s = 0.0
        for rr in rs_:
            gs = [g for g in G if g[1] == rr]
            lc = np.concatenate([arr[g][0] for g in gs])
            lk = np.concatenate([arr[g][1] for g in gs])
            b = np.concatenate([arr[g][2] for g in gs])
            s += fit(lc - q * lk, b)["rms"] ** 2 * len(b)
        sh.append(s)
    sh = np.array(sh)
    out["q common, (X0, p) shared by the formats at equal r"] = {
        "rss": float(sh.min()), "k": 2 * len(rs_) + 1, "aic": aic(float(sh.min()), 2 * len(rs_) + 1),
        "q": float(QS[np.argmin(sh)])}
    cf = []
    for q in QS:
        s = 0.0
        for p in PRECS:
            gs = [g for g in G if g[0] == p]
            lc = np.concatenate([arr[g][0] for g in gs])
            lk = np.concatenate([arr[g][1] for g in gs])
            b = np.concatenate([arr[g][2] for g in gs])
            s += fit(lc - q * lk, b)["rms"] ** 2 * len(b)
        cf.append(s)
    cf = np.array(cf)
    out["q common, (X0, p) per format, no r dependence"] = {"rss": float(cf.min()), "k": 5, "aic": aic(float(cf.min()), 5),
                                                            "q": float(QS[np.argmin(cf)])}
    return out


def crossing_models(points):
    """OLS on the crossings ln chi* = a_g + q_g ln Kn*: F tests of a common slope (per format, overall) and of
    shared intercepts across the formats at equal r."""
    G = {}
    for g, chi0, kn in points:
        G.setdefault(g, []).append((math.log(kn), math.log(chi0)))
    G = {g: v for g, v in G.items() if len(v) >= 3}

    def ols(groups, slope_by, icpt_by):
        cols, y = {}, []
        X = []
        for g, v in groups.items():
            for lk, lc in v:
                row = {("a", icpt_by(g)): 1.0, ("q", slope_by(g)): lk}
                X.append(row)
                y.append(lc)
        names = sorted({k for row in X for k in row}, key=str)
        A = np.array([[row.get(k, 0.0) for k in names] for row in X])
        y = np.array(y)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        rss = float(((A @ coef - y) ** 2).sum())
        lab = lambda k: (f"{k[1][0]} r={k[1][1]:.3g}" if isinstance(k[1], tuple) else str(k[1]))  # noqa: E731
        return rss, len(names), len(y), {("q " if k[0] == "q" else "a ") + lab(k): c for k, c in zip(names, coef)}

    M = {"free": ols(G, lambda g: g, lambda g: g), "q per format": ols(G, lambda g: g[0], lambda g: g),
         "q common": ols(G, lambda g: 0, lambda g: g),
         "q common, intercept shared at equal r": ols(G, lambda g: 0, lambda g: g[1])}
    rss0, k0, n, _ = M["free"]
    out = {}
    for name, (rss, k, n_, coef) in M.items():
        F = ((rss - rss0) / (k0 - k)) / (rss0 / (n - k0)) if k < k0 else math.nan
        out[name] = {"rss": rss, "k": k, "n": n, "F": F, "df": [k0 - k, n - k0],
                     "p": f_sf(F, k0 - k, n - k0) if k < k0 else math.nan,
                     "q": {kk[2:]: v for kk, v in coef.items() if kk.startswith("q ")}}
    return out


def f_sf(F, d1, d2):
    """Survival function of the F distribution (regularized incomplete beta by continued fraction)."""
    if not math.isfinite(F) or F <= 0:
        return 1.0
    x = d2 / (d2 + d1 * F)
    return _betainc(d2 / 2, d1 / 2, x)


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for m in range(200):
        for k in (0, 1):
            if m == 0 and k == 0:
                num = 1.0
            elif k == 0:
                num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
            else:
                num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            d = 1 + num * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + num / (c if abs(c) > 1e-300 else 1e-300)
            f *= c * d
            if abs(c * d - 1) < 1e-12:
                return math.exp(lbeta) * (f - 1) / a
    return math.exp(lbeta) * (f - 1) / a


def fmt_ci(v, f="{:.2f}"):
    return "-" if not v or not all(map(math.isfinite, v)) else (f + "-" + f).format(*v)


T1WIN = (0.27, 3.3)  # chi lines 0.28-3.2: the Table I window 0.3-3 widened to the nearest lines


def wp2(nboot, jobs):
    allrows = [r for r in new_rows() if r["variant"] == "horner"]
    rng = np.random.default_rng(SEED)
    L = ["# WP2: the omega > 1 threshold law at matched amplitude r = U / eps_u (scripts/amp_order.py wp2)", "",
         f"New runs (results/amp_order_runs.jsonl.gz, variant horner = the manuscript scheme): per (format, r) chi in "
         f"{list(CHIS)}, N on a quarter-octave grid with {OMEGA[0]} <= omega <= {OMEGA[1]}, 16 replicas, fresh seeds "
         "(tag AO), beta over [0.2, 1] decay times.  chi is exact on a line (nu from N): every run's chi equals its "
         "line's chi0 to rounding; the measured fp64 decrement chi_meas = r64 / eps_u differs from chi by the lattice "
         "error only (column 'chi_meas / chi').  Crossover fit: all rows of the group, q profiled (Kn units), "
         f"95 % from {nboot} resamples of design points and of lines.  Crossings: per line, the first Kn where beta "
         "falls to -1/2 scanning from omega = 1.99 down; law ln chi0 = ln X0 + q ln Kn* by OLS over the bracketed "
         "lines; 95 % from replica resampling (crossings recomputed) and from line resampling.", ""]
    WIN2 = (("every chi line", "all", None), ("chi lines 0.28-3.2 (the Table I window 0.3-3, widened to the nearest lines)",
                                             "t1win", T1WIN))
    JJ = {}
    for title, tag, win in WIN2:
        rows = [r for r in allrows if win is None or win[0] <= r["chi"] <= win[1]]
        L += ["", f"## {title}", ""]
        J = {"groups": []}
        pos = {}
        L += ["| format | r | U | rows | chi_meas / chi | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % "
              "| X0 line 95 % | rms q / 1/2 | crossings ok / <min / >max | multi | q cross | q cross rep 95 % | q cross line 95 % "
              "| X0 cross (q = 1/2) | rows beta > +0.2 |", "|" + "---|" * 19]
        B = {}
        with ProcessPoolExecutor(jobs) as ex:
            for prec in PRECS:
                for ratio in RATIOS:
                    rs = [r for r in rows if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9]
                    if len(rs) < 8:
                        continue
                    g = group_fit(rs, nboot, jobs, ex, rng)
                    d, ln, c = g["design"], g["line"], g["cross"]
                    cm = np.array([r["chi_meas"] / r["chi"] for r in rs])
                    B[(prec, ratio)] = g
                    J["groups"].append({"prec": prec, "r": ratio, "U": ratio * EPS[prec], "n": len(rs),
                                        "chi_meas_ratio": [float(cm.min()), float(cm.max())],
                                        **{k: v for k, v in g.items() if not k.startswith("_")}})
                    L.append(f"| {prec} | {ratio:.3g} | {ratio * EPS[prec]:.4g} | {len(rs)} | {cm.min():.3f}-{cm.max():.3f} | "
                             f"{d['q']:.2f} [{d['q_lo']:.2f}, {d['q_hi']:.2f}] | {fmt_ci(d.get('q95'))} | "
                             f"{fmt_ci(ln.get('q95'))} | {d['X0']:.2f} | {fmt_ci(d.get('X095'))} | {fmt_ci(ln.get('X095'))} | "
                             f"{d['rms_q']:.3f} / {d['rms_half']:.3f} | {c['flags']['ok']} / {c['flags']['<min']} / "
                             f"{c['flags']['>max']} | {c['multi']} | {c['q']:.2f} | {fmt_ci(c.get('rep_q95'))} | "
                             f"{fmt_ci(c.get('line_q95'))} | {c['X0_half']:.2f} | {sum(r['beta'] > 0.2 for r in rs)} |")
                    print("wp2", prec, ratio, f"q {d['q']:.2f} X0 {d['X0']:.2f}", flush=True)
        # trend with r and format ratio
        L += ["", "### Trend with r (per format) and the BF16 / FP16 ratio at matched r", ""]
        J["trend"], J["ratio"] = {}, []
        for prec in PRECS:
            ks = sorted(k for k in B if k[0] == prec)
            if len(ks) < 3:
                continue
            rs_ = [k[1] for k in ks]
            lr = np.log(rs_)
            X = [B[k]["design"]["X0"] for k in ks]
            sx = float(np.polyfit(lr, np.log(X), 1)[0])
            Q = [B[k]["design"]["q"] for k in ks]
            sq = float(np.polyfit(lr, Q, 1)[0])
            out = {"dlnX0_dlnr": sx, "dq_dlnr": sq, "X0": X, "q": Q, "r": rs_}
            if B[ks[0]]["_bx"] is not None:
                BX = np.array([B[k]["_bx"] for k in ks])
                BQ = np.array([B[k]["_bq"] for k in ks])
                ok = np.all(np.isfinite(BX), 0) & np.all(BX > 0, 0)
                out["dlnX0_dlnr95_cross"] = pct([np.polyfit(lr, np.log(BX[:, j]), 1)[0] for j in np.where(ok)[0]], 2.5, 97.5)
                ok = np.all(np.isfinite(BQ), 0)
                out["dq_dlnr95_cross"] = pct([np.polyfit(lr, BQ[:, j], 1)[0] for j in np.where(ok)[0]], 2.5, 97.5)
                Xc = [B[k]["cross"]["X0_half"] for k in ks]
                Qc = [B[k]["cross"]["q"] for k in ks]
                out.update({"dlnX0_dlnr_cross": float(np.polyfit(lr, np.log(Xc), 1)[0]),
                            "dq_dlnr_cross": float(np.polyfit(lr, Qc, 1)[0])})
            J["trend"][prec] = out
            L.append(f"* {prec}: crossover fit X0 = " + ", ".join(f"{x:.2f}" for x in X) + f" at r = "
                     + ", ".join(f"{x:.3g}" for x in rs_) + f"; d ln X0 / d ln r = {sx:+.3f}; q = "
                     + ", ".join(f"{x:.2f}" for x in Q) + f"; dq / d ln r = {sq:+.3f}")
            if "dlnX0_dlnr_cross" in out:
                L.append(f"  * crossings: d ln X0 / d ln r = {out['dlnX0_dlnr_cross']:+.3f} (replica 95 % "
                         f"{fmt_ci(out['dlnX0_dlnr95_cross'], '{:+.3f}')}); dq / d ln r = {out['dq_dlnr_cross']:+.3f} "
                         f"({fmt_ci(out['dq_dlnr95_cross'], '{:+.3f}')})")
        L += ["", "| r | X0 bf16 / fp16, crossover fit (design 95 %) | crossings (replica 95 %) | q bf16 - fp16 (fit) |",
              "|---|---|---|---|"]
        for ratio in RATIOS:
            if ("fp16", ratio) not in B or ("bf16", ratio) not in B:
                continue
            a, b = B[("bf16", ratio)], B[("fp16", ratio)]
            rf = a["design"]["X0"] / b["design"]["X0"]
            rc = a["cross"]["X0_half"] / b["cross"]["X0_half"]
            ci_c = pct(np.array(a["_bx"]) / np.array(b["_bx"]), 2.5, 97.5) if a["_bx"] is not None else None
            lo = a["design"].get("X095")
            hi = b["design"].get("X095")
            J["ratio"].append({"r": ratio, "fit": rf, "cross": rc, "cross95": ci_c,
                               "dq": a["design"]["q"] - b["design"]["q"]})
            L.append(f"| {ratio:.3g} | {rf:.2f} | {rc:.2f} ({fmt_ci(ci_c)}) | {a['design']['q'] - b['design']['q']:+.2f} |")
        lg = [math.log(x["fit"]) for x in J["ratio"]]
        if lg:
            J["ratio_gmean_fit"] = math.exp(np.mean(lg))
            L.append(f"| geometric mean | {J['ratio_gmean_fit']:.2f} | "
                     f"{math.exp(np.mean([math.log(x['cross']) for x in J['ratio']])):.2f} | |")
        # joint model tests
        L += ["", "### Joint model: is chi* = X0(r) Kn^q with one q and one X0(r) for both formats adequate?", "",
              "Crossover models on the horner rows of this window (groups = (format, r); k = parameters; AIC = n ln(RSS/n) + 2k; lower "
              "is better, a difference above about 10 is decisive).", "", "| model | k | RSS | AIC | dAIC | q |",
              "|---|---|---|---|---|---|"]
        jm = joint_models(rows)
        a0 = min(v["aic"] for v in jm.values())
        for name, v in jm.items():
            L.append(f"| {name} | {v['k']} | {v['rss']:.2f} | {v['aic']:.1f} | {v['aic'] - a0:+.1f} | {v.get('q', '-')} |")
        J["joint_crossover"] = jm
        pts = [((c[0][0], c[0][1]), c[1], c[2]) for k, g in B.items() for c in
               [((k[0], k[1]), p[0], p[1]) for p in g["cross"]["points"] if p[2] == "ok"]]
        cmod = crossing_models([(g, chi0, kn) for g, chi0, kn in pts])
        J["joint_crossings"] = cmod
        L += ["", "Crossing models (OLS of ln chi* on ln Kn*; F test against the free model with one slope and intercept "
              "per (format, r)):", "", "| model | k | n | RSS | F | p | slopes |", "|---|---|---|---|---|---|---|"]
        for name, v in cmod.items():
            sl = ", ".join(f"{kk}: {val:.2f}" for kk, val in v["q"].items())
            L.append(f"| {name} | {v['k']} | {v['n']} | {v['rss']:.3f} | {v['F']:.2f} | {v['p']:.3g} | {sl} |")
        JJ[tag] = J
    JJ["groups"] = JJ["t1win"]["groups"]
    J = JJ
    open(os.path.join(ROOT, "results", "amp_order_wp2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "amp_order_wp2.json"), "w"), indent=1, default=str)
    print("\n".join(L))


def paired_boot(A, B, nboot, rng):
    """Paired design-point bootstrap of (q, X0) for two variants on the same configurations."""
    ka = {(r["n"], round(r["nu"], 12)): r for r in A}
    kb = {(r["n"], round(r["nu"], 12)): r for r in B}
    keys = sorted(set(ka) & set(kb))
    arr = lambda D: (np.array([D[k]["chi"] for k in keys]), np.array([1 / D[k]["omega"] - 0.5 for k in keys]),  # noqa: E731
                     np.array([D[k]["beta"] for k in keys]))
    a, b = arr(ka), arr(kb)
    dq, rx = [], []
    for _ in range(nboot):
        i = rng.integers(0, len(keys), len(keys))
        sa = stats(a[0][i], a[1][i], a[2][i])
        sb = stats(b[0][i], b[1][i], b[2][i])
        dq.append(sb["q"] - sa["q"])
        rx.append(sb["X0"] / sa["X0"])
    db = b[2] - a[2]
    return {"n": len(keys), "dq95": pct(dq, 2.5, 97.5), "X0ratio95": pct(rx, 2.5, 97.5),
            "dbeta_mean": float(db.mean()), "dbeta_absmax": float(np.abs(db).max()),
            "n_within_003": int(np.sum(np.abs(db) <= 0.03))}


def _pb(a):
    A, B, nboot, seed = a
    return paired_boot(A, B, nboot, np.random.default_rng(seed))


def wp3(nboot, jobs):
    R = {"same": new_rows(), "exact": new_rows(ref="exact")}
    rng = np.random.default_rng(SEED + 3)
    L = ["# WP3: order of operations of the equilibrium and form of the collision (scripts/amp_order.py wp3)", "",
         "Same design as WP2 at r = 20.48 (fp16 at U = 1e-2) and r = 2.56 (bf16 at U = 1e-2), variants on the same "
         "configurations, initial states and seeds: horner = fl(fl(fl(4.5 c.u) + 3) c.u) - b (manuscript); split = "
         "fl(fl(3 c.u) + fl(fl(fl(4.5 c.u) c.u) - b)); linear = u^2 terms dropped; omega = Horner equilibrium with the "
         "collision G - fl(omega)(G - G_eq) (beta against fp64 with the same stored fl(omega); 'omega, exact ref' "
         "against fp64 with the exact omega).  Fits and crossings as WP2.  Paired: the same design points resampled "
         f"for both variants ({nboot} resamples); d beta = beta(variant) - beta(horner) per configuration.  chi window: "
         "'all' = every chi line 0.1-3.2; '0.28-3.2' = the Table I window widened to the nearest lines.", "",
         "| chi window | format | r | variant | rows | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | "
         "rms q / 1/2 | crossings ok / <min / >max | q cross (rep 95 %) | X0 cross | q - q_horner (paired 95 %) | "
         "X0 / X0_horner (paired 95 %) | mean d beta | max abs d beta | abs d beta <= 0.03 |", "|" + "---|" * 19]
    J = {"groups": []}
    with ProcessPoolExecutor(jobs) as ex:
      for wtag, win in (("t1win", T1WIN), ("all", None)):
        inw = (lambda r: True) if win is None else (lambda r, w=win: w[0] <= r["chi"] <= w[1])  # noqa: E731
        wlab = "all" if win is None else "0.28-3.2"
        for prec in PRECS:
            for ratio in WP3_RATIOS:
                base = [r for r in R["same"] if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9
                        and r["variant"] == "horner" and inw(r)]
                for v, ref in (("horner", "same"), ("split", "same"), ("linear", "same"), ("omega", "same"),
                               ("omega", "exact")):
                    rs = [r for r in R[ref] if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9 and r["variant"] == v
                          and inw(r)]
                    if len(rs) < 8:
                        continue
                    g = group_fit(rs, nboot, jobs, ex, rng)
                    d, ln, c = g["design"], g["line"], g["cross"]
                    pb = ex.submit(_pb, (base, rs, nboot, SEED + 7)).result() if v != "horner" and nboot else None
                    lab = v + (", exact ref" if ref == "exact" else "")
                    J["groups"].append({"win": wtag, "prec": prec, "r": ratio, "variant": lab, "n": len(rs), "paired": pb,
                                        **{k: val for k, val in g.items() if not k.startswith("_")}})
                    L.append(f"| {wlab} | {prec} | {ratio:.3g} | {lab} | {len(rs)} | {d['q']:.2f} [{d['q_lo']:.2f}, "
                             f"{d['q_hi']:.2f}] | {fmt_ci(d.get('q95'))} | {fmt_ci(ln.get('q95'))} | {d['X0']:.2f} | "
                             f"{fmt_ci(d.get('X095'))} | {d['rms_q']:.3f} / {d['rms_half']:.3f} | {c['flags']['ok']} / "
                             f"{c['flags']['<min']} / {c['flags']['>max']} | {c['q']:.2f} ({fmt_ci(c.get('rep_q95'))}) | "
                             f"{c['X0_half']:.2f} | " + (f"{fmt_ci(pb['dq95'], '{:+.2f}')} | {fmt_ci(pb['X0ratio95'])} | "
                                                         f"{pb['dbeta_mean']:+.3f} | {pb['dbeta_absmax']:.3f} | "
                                                         f"{pb['n_within_003']} / {pb['n']} |" if pb else "| | | | |"))
                    print("wp3", wtag, prec, ratio, lab, f"q {d['q']:.2f}", flush=True)
    open(os.path.join(ROOT, "results", "amp_order_wp3.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "amp_order_wp3.json"), "w"), indent=1, default=str)
    print("\n".join(L))


def ftcs_contours(levels):
    """FTCS control (variant d, the Croci-Giles first-difference form of the manuscript): per (format, N), the
    smallest chi above which every row has |beta| <= a (and beta > -1/2 for the stall step)."""
    rows = [r for r in rj("ftcs_control.json")["rows"] if r.get("var") == "d" and r["prec"] in EPS
            and r.get("flow") == "1d" and r.get("rounding", "rne") == "rne" and r["beta"] is not None]
    out = []
    by = {}
    for r in rows:
        by.setdefault((r["prec"], r["n"]), []).append(r)
    for (prec, n), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["chi"])
        if len(rs) < 3:
            continue
        rec = {"prec": prec, "n": n, "chis": [r["chi"] for r in rs]}
        for a in levels:
            bad = [i for i, r in enumerate(rs) if (abs(r["beta"]) > a if a < 0.5 else r["beta"] <= -0.5)]
            if not bad:
                rec[str(a)] = [rs[0]["chi"], 3 * rs[0]["nu"], "<min"]
            elif bad[-1] == len(rs) - 1:
                rec[str(a)] = [math.nan, math.nan, ">max"]
            else:
                i = bad[-1] + 1
                rec[str(a)] = [rs[i]["chi"], 3 * rs[i]["nu"], "ok", rs[i - 1]["chi"]]
        out.append(rec)
    return out


def wp4(nboot, jobs):
    rng = np.random.default_rng(SEED + 4)
    L = ["# WP4: accuracy contours and the measurement window (scripts/amp_order.py wp4)", ""]
    J = {"contours": [], "windows": [], "ftcs": None}
    rows = [r for r in new_rows() if r["variant"] == "horner"]
    L += ["## Accuracy contours", "",
          "For each line of the WP2 design (horner, fixed chi), the first Kn (scanning from omega = 1.99 down) where "
          "|beta| exceeds a (a = 0.05, 0.1; and beta = -1/2 for comparison); the law ln chi0 = ln A + q ln Kn_a by OLS "
          "over the bracketed lines, replica-bootstrap 95 %.  '<min': |beta| > a already at omega = 1.99; '>max': "
          "never within the line.  Read as: at this Kn a mode is computed to |beta| <= a only if chi > A Kn^q.", "",
          "| format | r | level | lines ok / <min / >max | q (95 %) | A (= chi at Kn = 1) | chi at Kn = 0.01 | chi at Kn = 0.1 |",
          "|---|---|---|---|---|---|---|---|"]
    for prec in PRECS:
        for ratio in RATIOS:
            rs = [r for r in rows if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9]
            if not rs:
                continue
            for lev, absval in ((-0.5, False), (-0.1, True), (-0.05, True)):
                cr = crossings(rs, lev, absval)
                law = law_from_crossings(cr)
                bc = boot_crossings(cr, lev, absval, min(nboot, 300), rng) if nboot else {}
                fl = {f: sum(c["flag"] == f for c in cr) for f in ("ok", "<min", ">max")}
                rec = {"prec": prec, "r": ratio, "level": -lev if absval else lev, "abs": absval, **law, "flags": fl,
                       "q95": bc.get("rep_q95"), "points": [[c["chi0"], c["kn"], c["flag"]] for c in cr]}
                J["contours"].append(rec)
                A = law.get("X0", math.nan)
                q = law.get("q", math.nan)
                L.append(f"| {prec} | {ratio:.3g} | {'|beta| = ' + str(-lev) if absval else 'beta = -1/2'} | "
                         f"{fl['ok']} / {fl['<min']} / {fl['>max']} | {q:.2f} ({fmt_ci(bc.get('rep_q95'))}) | {A:.3g} | "
                         f"{A * 0.01 ** q:.3g} | {A * 0.1 ** q:.3g} |")
    ft = ftcs_contours((0.05, 0.1, 0.5))
    J["ftcs"] = ft
    L += ["", "FTCS control (variant d, results/ftcs_control.json, 1-D, RNE): per (format, N) the interval of the chi "
          "grid (last failing, first passing] above which every row has |beta| <= a ('0.5': beta > -1/2, the stall "
          "step).  Kn = 3 nu at that chi "
          "(abscissa only).", "", "| format | N | chi grid | a = 0.05: chi (Kn) | a = 0.1 | stall step |",
          "|---|---|---|---|---|---|"]
    for rec in ft:
        cell = lambda v: f"({v[3]:.3g}, {v[0]:.3g}] (Kn {v[1]:.3g})" if v[2] == "ok" else v[2]  # noqa: E731
        L.append(f"| {rec['prec']} | {rec['n']} | {min(rec['chis']):.3g}-{max(rec['chis']):.3g} | {cell(rec['0.05'])} | "
                 f"{cell(rec['0.1'])} | {cell(rec['0.5'])} |")
    # windows
    L += ["", "## Measurement window", "",
          "beta measured over [0.2, T] decay times, T = 1 (manuscript), 2, 4, 7, on the same runs (horner, NE = 7); "
          "crossover fit and crossings as WP2 on the chi lines 0.28-3.2 (no bootstrap of the windows beyond the replica 95 % of the crossing "
          "slope).  'stalled late' = configurations with beta < -1/2 in the decay-time window [6, 7] among those with "
          "beta > -1/2 over [0.2, 1].", "",
          "| format | r | window | q fit (profile) | X0 fit | X0 / X0[0.2,1] | crossings ok / <min / >max | q cross (rep 95 %) "
          "| X0 cross | stalled late |", "|---|---|---|---|---|---|---|---|---|---|"]
    W = {w: [r for r in new_rows(w) if r["variant"] == "horner" and T1WIN[0] <= r["chi"] <= T1WIN[1]]
         for w in ("w1", "w2", "w4", "w7", "d6")}
    for prec in PRECS:
        for ratio in RATIOS:
            base = None
            for w in ("w1", "w2", "w4", "w7"):
                rs = [r for r in W[w] if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9]
                if len(rs) < 8:
                    continue
                st = stats(np.array([r["chi"] for r in rs]), np.array([1 / r["omega"] - 0.5 for r in rs]),
                           np.array([r["beta"] for r in rs]))
                cr = crossings(rs, -0.5)
                law = law_from_crossings(cr)
                bc = boot_crossings(cr, -0.5, False, min(nboot, 300), rng) if nboot else {}
                fl = {f: sum(c["flag"] == f for c in cr) for f in ("ok", "<min", ">max")}
                base = st["X0"] if w == "w1" else base
                late = ""
                if w == "w1":
                    d6 = {r["dp"]: r["beta"] for r in W["d6"] if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9}
                    up = [r for r in rs if r["beta"] > -0.5 and r["dp"] in d6]
                    late = f"{sum(d6[r['dp']] < -0.5 for r in up)} / {len(up)}"
                J["windows"].append({"prec": prec, "r": ratio, "window": w, **st, "cross": law, "flags": fl,
                                     "q95": bc.get("rep_q95"), "late": late})
                L.append(f"| {prec} | {ratio:.3g} | [0.2, {WINDOWS[w][1]:g}] | {st['q']:.2f} [{st['q_lo']:.2f}, "
                         f"{st['q_hi']:.2f}] | {st['X0']:.2f} | {st['X0'] / base:.2f} | {fl['ok']} / {fl['<min']} / "
                         f"{fl['>max']} | {law['q']:.2f} ({fmt_ci(bc.get('rep_q95'))}) | {law['X0_half']:.2f} | {late} |")
                print("wp4", prec, ratio, w, flush=True)
    open(os.path.join(ROOT, "results", "amp_order_wp4.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "amp_order_wp4.json"), "w"), indent=1, default=str)
    print("\n".join(L))


# --- short test 1 (v10 G3): between-design variation of q at fixed r ----------------------------------------

T1_GROUPS = (("fp16", RATIOS[3]), ("bf16", RATIOS[3]), ("fp16", RATIOS[1]))  # r = 20.48, 20.48, 5.12
T1_OFFSETS = (0, 1, 2, 3, 4, 5)  # N grid offset in 1/24 octave (= 1/6 of the quarter-octave step)
T1_NE = 2  # beta over [0.2, 1] needs one decay time; [0.2, 2] kept as a check


def t1_ngrid(off):
    """The WP2 quarter-octave grid N = 8 * 2^(k/4), shifted by off/24 octave, rounded to integers."""
    return tuple(sorted({n for k in range(-1, 26) if 8 <= (n := int(round(8 * 2 ** ((k + off / 6) / 4)))) <= 512}))


def t1_jobs():
    """Six further designs of the WP2 kind per group: chi lines 0.28-3.2, 1.05 <= omega <= 1.99, horner, 16 replicas,
    seed block 'SD<off>' (off = 0 is the WP2 grid itself with new seeds)."""
    out = []
    for prec, ratio in T1_GROUPS:
        for off in T1_OFFSETS:
            for chi in CHIS:
                if not T1WIN[0] <= chi <= T1WIN[1]:
                    continue
                for n in t1_ngrid(off):
                    nu = chi * EPS[prec] / (2 * math.pi / n) ** 2
                    if OMEGA[0] <= 1 / (3 * nu + 0.5) <= OMEGA[1]:
                        out.append({"prec": prec, "r": ratio, "U": ratio * EPS[prec], "chi0": chi, "n": n, "nu": nu,
                                    "variant": "horner", "tag": f"SD{off}", "off": off, "ne": T1_NE})
    return out


def t1_designs(prec, ratio):
    """{design label: rows} for one group, chi lines 0.28-3.2, beta over [0.2, 1]."""
    D = {}
    if prec == "fp16" and abs(ratio - RATIOS[3]) < 1e-9:
        D["Table I"] = [dict(r) for r in existing() if r["prec"] == prec and r["t1"]]
    D["WP2"] = [r for r in new_rows() if r["variant"] == "horner" and r["prec"] == prec and abs(r["r"] - ratio) < 1e-9
                and T1WIN[0] <= r["chi"] <= T1WIN[1]]
    for r in new_rows(name="short_tests_t1_runs.jsonl.gz"):
        if r["prec"] == prec and abs(r["r"] - ratio) < 1e-9 and T1WIN[0] <= r["chi"] <= T1WIN[1]:
            D.setdefault(r["tag"], []).append(r)
    return D


def chi2_q(p, k):
    """Wilson-Hilferty quantile of the chi-square distribution (no scipy)."""
    z = {0.025: -1.959964, 0.975: 1.959964}[p]
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def sd_ci(v):
    v = np.asarray(v, float)
    k = len(v) - 1
    s = float(np.std(v, ddof=1))
    return s, [s * math.sqrt(k / chi2_q(0.975, k)), s * math.sqrt(k / chi2_q(0.025, k))]


def _between(ds, key):
    """Mean, between-design s.d. (chi-square 95 %), range and the median within-design bootstrap s.e."""
    get = {"q fit": lambda x: x["design"]["q"], "ln X0 fit": lambda x: math.log(x["design"]["X0"]),
           "q cross": lambda x: x["cross"]["q"], "ln X0 cross": lambda x: math.log(x["cross"]["X0_half"])}[key]
    ci = {"q fit": ("design", "q95"), "ln X0 fit": ("design", "X095"), "q cross": ("cross", "rep_q95"),
          "ln X0 cross": ("cross", None)}[key]
    v = [get(x) for x in ds if math.isfinite(get(x))]
    s, s95 = sd_ci(v)
    w = []
    for x in ds:
        iv = x[ci[0]].get(ci[1]) if ci[1] else None
        if iv and all(map(math.isfinite, iv)):
            w.append((math.log(iv[1]) - math.log(iv[0])) / 3.92 if "X0" in key else (iv[1] - iv[0]) / 3.92)
    return {"k": len(v), "mean": float(np.mean(v)), "sd": s, "sd95": s95, "min": min(v), "max": max(v),
            "within_se": float(np.median(w)) if w else math.nan}


def t1(nboot, njobs):
    rng = np.random.default_rng(SEED + 11)
    L = ["# Short test 1: between-design variation of the exponent q (scripts/amp_order.py t1)", "",
         "Designs of the WP2 kind (chi lines 0.28-3.2, 1.05 <= omega <= 1.99, horner, 16 replicas, beta over [0.2, 1]): "
         "WP2 (seed block AO, quarter-octave N grid) and SD0-SD5 (seed blocks SD<off>, the same grid shifted by off/24 "
         "octave; SD0 = the WP2 grid with new seeds).  'Table I' = the 58 fp16 rows of Table I (fp16, r = 20.5 only; "
         "no fixed-chi lines, so no crossings).  Crossover fit and crossings exactly as WP2; 95 % from "
         f"{nboot} resamples (design points, lines; crossings: replicas).  Between-design s.d. over the designs of the "
         "WP2 kind, 95 % from chi-square (Wilson-Hilferty); 'within' = median bootstrap s.e. (95 % width / 3.92) of one "
         "design.", ""]
    J = {"groups": []}
    with ProcessPoolExecutor(njobs) as ex:
        for prec, ratio in T1_GROUPS:
            D = t1_designs(prec, ratio)
            if len([k for k in D if k.startswith("SD")]) < 2:
                continue
            G = {"prec": prec, "r": ratio, "U": ratio * EPS[prec], "designs": [], "between": {}, "pooled": {}}
            L += ["", f"## {prec}, r = {ratio:.3g} (U = {ratio * EPS[prec]:.4g})", "",
                  "| design | N offset (oct) | rows | configs shared with WP2 | q fit | q design 95 % | q line 95 % | "
                  "X0 fit | X0 design 95 % | X0 line 95 % | rms q / 1/2 | crossings ok / <min / >max | q cross (rep 95 %) "
                  "| X0 cross (q = 1/2) |", "|" + "---|" * 14]
            wp2keys = {(r["chi0"], r["n"]) for r in D["WP2"]}
            for lab, rs in D.items():
                tab = lab == "Table I"
                if tab:
                    g = {"design": boot(rs, nboot, njobs, "design", ex), "line": boot(rs, nboot, njobs, "line", ex),
                         "cross": None}
                else:
                    g = group_fit(rs, nboot, njobs, ex, rng)
                d, ln, c = g["design"], g["line"], g["cross"]
                off = rs[0].get("off") if lab.startswith("SD") else (0 if lab == "WP2" else None)
                sh = None if tab else sum((r["chi0"], r["n"]) in wp2keys for r in rs)
                G["designs"].append({"label": lab, "off": off, "n": len(rs), "shared_wp2": sh,
                                     "nodd": sum(r["n"] % 2 for r in rs),
                                     **{k: v for k, v in g.items() if not k.startswith("_")}})
                L.append(f"| {lab} | {'-' if off is None else f'{off}/24'} | {len(rs)} | {'-' if sh is None else sh} | "
                         f"{d['q']:.2f} | {fmt_ci(d.get('q95'))} | {fmt_ci(ln.get('q95'))} | {d['X0']:.2f} | "
                         f"{fmt_ci(d.get('X095'))} | {fmt_ci(ln.get('X095'))} | {d['rms_q']:.3f} / {d['rms_half']:.3f} | "
                         + ("- | - | - |" if tab else
                            f"{c['flags']['ok']} / {c['flags']['<min']} / {c['flags']['>max']} | {c['q']:.2f} "
                            f"({fmt_ci(c.get('rep_q95'))}) | {c['X0_half']:.2f} |"))
                print("t1", prec, ratio, lab, f"q {d['q']:.2f} X0 {d['X0']:.2f}", flush=True)
            ds = [x for x in G["designs"] if x["label"] != "Table I"]
            for key in ("q fit", "ln X0 fit", "q cross", "ln X0 cross"):
                G["between"][key] = _between(ds, key)
            if "Table I" in D:
                G["between_with_table1"] = {"q fit": sd_ci([x["design"]["q"] for x in G["designs"]]),
                                            "ln X0 fit": sd_ci([math.log(x["design"]["X0"]) for x in G["designs"]])}
            allr = [r for lab, rs in D.items() if lab != "Table I" for r in rs]
            pools = [("pooled, WP2 kind", allr), ("pooled, WP2 kind, even N", [r for r in allr if r["n"] % 2 == 0]),
                     ("pooled, WP2 kind, odd N", [r for r in allr if r["n"] % 2 == 1])]
            if "Table I" in D:
                pools.append(("pooled + Table I", allr + D["Table I"]))
            nbp = min(nboot, 300)
            for lab, rs in pools:
                d = boot(rs, nbp, njobs, "design", ex)
                ln = boot(rs, nbp, njobs, "line", ex)
                cr = law_from_crossings(crossings([r for r in rs if "reps" in r]))
                G["pooled"][lab] = {"design": d, "line": ln, "cross": cr}
                print("t1", prec, ratio, lab, f"q {d['q']:.2f}", flush=True)
            L += ["", "Between the designs of the WP2 kind:", "",
                  "| quantity | k | mean | between s.d. (95 %) | min-max | within-design s.e. (median) |",
                  "|---|---|---|---|---|---|"]
            for key, b in G["between"].items():
                L.append(f"| {key} | {b['k']} | {b['mean']:.3f} | {b['sd']:.3f} ({b['sd95'][0]:.3f}-{b['sd95'][1]:.3f}) | "
                         f"{b['min']:.2f}-{b['max']:.2f} | {b['within_se']:.3f} |")
            if "between_with_table1" in G:
                bt = G["between_with_table1"]
                L.append(f"| q fit, with Table I | {len(G['designs'])} | | {bt['q fit'][0]:.3f} "
                         f"({bt['q fit'][1][0]:.3f}-{bt['q fit'][1][1]:.3f}) | | |")
            L += ["", f"Pooled rows ({nbp} resamples; design points of different designs are distinct, lines are per "
                  "design; crossings: OLS over every bracketed line of every design):", "",
                  "| rows | n | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | "
                  "q cross (lines ok) | X0 cross |", "|---|---|---|---|---|---|---|---|---|---|"]
            for lab, p in G["pooled"].items():
                d, ln, c = p["design"], p["line"], p["cross"]
                L.append(f"| {lab} | {d['n']} | {d['q']:.2f} [{d['q_lo']:.2f}, {d['q_hi']:.2f}] | {fmt_ci(d.get('q95'))} | "
                         f"{fmt_ci(ln.get('q95'))} | {d['X0']:.2f} | {fmt_ci(d.get('X095'))} | {fmt_ci(ln.get('X095'))} | "
                         f"{c['q']:.2f} ({c['n']}) | {c['X0_half']:.2f} |")
            a = {(r["chi0"], r["n"]): r["beta"] for r in D["WP2"]}
            b0 = {(r["chi0"], r["n"]): r["beta"] for r in D.get("SD0", [])}
            ks = sorted(set(a) & set(b0))
            if ks:
                db = np.array([b0[k] - a[k] for k in ks])
                G["seed_only"] = {"n": len(ks), "dbeta_mean": float(db.mean()), "dbeta_sd": float(db.std(ddof=1)),
                                  "dbeta_absmax": float(np.abs(db).max()), "n_abs_gt_0.1": int(np.sum(np.abs(db) > 0.1))}
                L += ["", f"Seeds only (SD0 against WP2 on the same {len(ks)} configurations): d beta mean "
                      f"{db.mean():+.3f}, s.d. {db.std(ddof=1):.3f}, max |d beta| {np.abs(db).max():.3f}, "
                      f"{int(np.sum(np.abs(db) > 0.1))} with |d beta| > 0.1."]
            J["groups"].append(G)
    open(os.path.join(ROOT, "results", "short_tests_t1.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "short_tests_t1.json"), "w"), indent=1, default=str)
    print("\n".join(L))


def t1_figure():
    """uv run --with matplotlib python scripts/amp_order.py t1fig"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    J = rj("short_tests_t1.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    cols = {("fp16", 20.48): "#2a78d6", ("bf16", 20.48): "#eb6834", ("fp16", 5.12): "#1baf7a"}
    labs = ["Table I", "WP2"] + [f"SD{o}" for o in T1_OFFSETS]
    for gi, G in enumerate(J["groups"]):
        col = cols.get((G["prec"], round(G["r"], 2)), "0.3")
        ds = G["designs"]
        x = np.array([labs.index(d["label"]) for d in ds]) + 0.15 * (gi - 1)
        for a, key, ci in ((ax[0], "q", "q95"), (ax[1], "X0", "X095")):
            y = np.array([d["design"][key] for d in ds])
            lo = np.array([d["design"].get(ci, [np.nan] * 2)[0] for d in ds])
            hi = np.array([d["design"].get(ci, [np.nan] * 2)[1] for d in ds])
            a.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", color=col, ms=3.5, capsize=2, lw=0.8,
                       label=f"{G['prec']}, r = {G['r']:.3g}")
            p = G["pooled"]["pooled, WP2 kind"]["design"]
            a.axhspan(*p[ci], color=col, alpha=0.12, lw=0)
            a.axhline(p[key], color=col, lw=0.6, ls="--")
        cx = [(xx, d["cross"]["q"]) for xx, d in zip(x, ds) if d["cross"]]
        ax[0].plot([c[0] for c in cx], [c[1] for c in cx], "s", color=col, mfc="none", ms=3.5, lw=0)
    for a in ax:
        a.set_xticks(range(len(labs)))
        a.set_xticklabels(labs, rotation=45, fontsize=6.5)
    ax[0].axhline(0.5, color="0.6", lw=0.6, ls=":")
    ax[0].set_ylabel(r"exponent $q$ (fit, design 95 %; squares: crossings)")
    ax[1].set_ylabel(r"$X_0$ ($\chi^\ast = X_0\,\mathrm{Kn}_\Delta^{1/2}$)")
    ax[0].legend(fontsize=6, frameon=False)
    plt.tight_layout()
    for e in ("pdf", "png"):
        plt.savefig(os.path.join(ROOT, "results", f"fig_short_tests_t1.{e}"), dpi=200, bbox_inches="tight")
    print("figure written")


# --- figures ------------------------------------------------------------------------------------------------

COL = {"fp16": "#2a78d6", "bf16": "#eb6834"}
VCOL = {"horner": "#2a78d6", "split": "#eb6834", "linear": "#1baf7a", "omega": "#6250d6"}


def figures():
    """uv run --with matplotlib python scripts/amp_order.py figures"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    out = lambda name: [plt.savefig(os.path.join(ROOT, "results", f"{name}.{e}"), dpi=200, bbox_inches="tight")  # noqa: E731
                        for e in ("pdf", "png")]
    W2 = rj("amp_order_wp2.json")
    W1 = rj("amp_order_wp1.json")
    # WP2: q and X0 against r
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for prec, dx in (("fp16", 0.97), ("bf16", 1.03)):
        gs = [g for g in W2["groups"] if g["prec"] == prec]
        r = np.array([g["r"] for g in gs])
        for a, key, ci in ((ax[0], "q", "q95"), (ax[1], "X0", "X095")):
            y = np.array([g["design"][key] for g in gs])
            lo = np.array([g["design"].get(ci, [np.nan] * 2)[0] for g in gs])
            hi = np.array([g["design"].get(ci, [np.nan] * 2)[1] for g in gs])
            a.errorbar(r * dx, y, yerr=[y - lo, hi - y], fmt="o-", color=COL[prec], ms=4, capsize=2, lw=1,
                       label=f"{prec}, new design (fit, 95 %)")
        yc = np.array([g["cross"]["q"] for g in gs])
        ax[0].plot(r * dx, yc, "s--", color=COL[prec], mfc="none", ms=4, lw=0.8, label=f"{prec}, crossings")
        us = [u for u in W1["uscan"]["per"] if u["prec"] == prec and u["rows"] == "A"]
        ax[1].plot([u["r"] * dx for u in us], [u["X0"] for u in us], "^", color=COL[prec], mfc="none", ms=4,
                   label=f"{prec}, u_scan (main)")
    ax[0].axhline(0.5, color="0.6", lw=0.6, ls=":")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(r"$r = U/\epsilon_u$")
    ax[1].set_yscale("log")
    ax[0].set_ylabel(r"exponent $q$")
    ax[1].set_ylabel(r"prefactor $X_0$ ($\chi^\ast = X_0\,\mathrm{Kn}_\Delta^{1/2}$)")
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].legend(fontsize=6, frameon=False)
    plt.tight_layout()
    out("fig_amp_order_wp2")
    plt.close()
    # WP3: crossings per variant
    W3 = rj("amp_order_wp3.json")
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
    k = 0
    for prec in PRECS:
        for ratio in WP3_RATIOS:
            a = ax[k]
            k += 1
            for g in W3["groups"]:
                if (g["prec"] != prec or abs(g["r"] - ratio) > 1e-9 or g["variant"] == "omega, exact ref"
                        or g.get("win", "t1win") != "t1win"):
                    continue
                pts = [(p[1], p[0]) for p in g["cross"]["points"] if p[2] == "ok"]
                if not pts:
                    continue
                kn, ch = zip(*sorted(pts))
                a.loglog(kn, ch, "o", color=VCOL[g["variant"]], ms=3.5, mfc="none" if g["variant"] != "horner" else
                         VCOL[g["variant"]], label=f"{g['variant']} (q = {g['design']['q']:.2f})")
                c = g["cross"]
                if math.isfinite(c["q"]):
                    xs = np.geomspace(min(kn), max(kn), 20)
                    a.loglog(xs, c["X0"] * xs ** c["q"], "-", color=VCOL[g["variant"]], lw=0.8)
            a.set_title(f"{prec}, r = {ratio:.3g}", fontsize=7.5)
            a.set_xlabel(r"$\mathrm{Kn}_\Delta^\ast$")
            a.legend(fontsize=5.5, frameon=False, loc="lower right")
    ax[0].set_ylabel(r"$\chi$ of the line")
    plt.tight_layout()
    out("fig_amp_order_wp3")
    plt.close()
    # WP4: contours at the manuscript amplitudes and window dependence
    W4 = rj("amp_order_wp4.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a, (prec, ratio) in zip(ax[:2], (("fp16", RATIOS[3]), ("bf16", RATIOS[0]))):
        for lev, mk, lab in ((0.5, "o", r"$\beta=-1/2$"), (0.1, "s", r"$|\beta|=0.1$"), (0.05, "^", r"$|\beta|=0.05$")):
            c = [x for x in W4["contours"] if x["prec"] == prec and abs(x["r"] - ratio) < 1e-9
                 and abs(abs(x["level"]) - lev) < 1e-9]
            if not c:
                continue
            pts = sorted((p[1], p[0]) for p in c[0]["points"] if p[2] == "ok")
            if pts:
                kn, ch = zip(*pts)
                a.loglog(kn, ch, mk + "-", color=COL[prec], ms=3.5, mfc="none" if lev < 0.5 else COL[prec], lw=0.7,
                         label=lab)
        ft = [f for f in W4["ftcs"] if f["prec"] == prec]
        for key, ls in (("0.5", "-"), ("0.1", "--")):
            pts = sorted((f[key][1], f[key][0]) for f in ft if f[key][2] == "ok")
            if pts:
                kn, ch = zip(*pts)
                a.loglog(kn, ch, ls, color="0.45", lw=0.9, label=f"FTCS {'step' if key == '0.5' else '|beta|=0.1'}")
        a.set_title(f"{prec}, r = {ratio:.3g}", fontsize=7.5)
        a.set_xlabel(r"$\mathrm{Kn}_\Delta$")
        a.legend(fontsize=5.5, frameon=False)
    ax[0].set_ylabel(r"$\chi$")
    T = {"w1": 1, "w2": 2, "w4": 4, "w7": 7}
    for prec in PRECS:
        for ratio, ls in ((RATIOS[0], "-"), (RATIOS[3], "--")):
            ws = [w for w in W4["windows"] if w["prec"] == prec and abs(w["r"] - ratio) < 1e-9]
            if not ws:
                continue
            b = [w["X0"] for w in ws if w["window"] == "w1"][0]
            ax[2].plot([T[w["window"]] for w in ws], [w["X0"] / b for w in ws], "o" + ls, color=COL[prec], ms=3.5,
                       label=f"{prec}, r = {ratio:.3g}")
    ax[2].set_xlabel("window end (decay times)")
    ax[2].set_ylabel(r"$X_0 / X_0[0.2, 1]$")
    ax[2].legend(fontsize=5.5, frameon=False)
    plt.tight_layout()
    out("fig_amp_order_wp4")
    plt.close()
    print("figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--set", default="WP2,WP3")
    a = ap.parse_args()
    if a.cmd == "fitcheck":
        fitcheck()
    elif a.cmd == "wp1":
        wp1(a.boot, a.jobs)
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate(a.set.split(","))
    elif a.cmd == "run":
        run(a.set.split(","), a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw, "T1" in a.set.split(","))
    elif a.cmd == "t1":
        t1(a.boot, a.jobs)
    elif a.cmd == "t1fig":
        t1_figure()
    elif a.cmd == "figures":
        figures()
    elif a.cmd == "wp2":
        wp2(a.boot, a.jobs)
    elif a.cmd == "wp3":
        wp3(a.boot, a.jobs)
    elif a.cmd == "wp4":
        wp4(a.boot, a.jobs)

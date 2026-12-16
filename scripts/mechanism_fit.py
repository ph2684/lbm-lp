"""Analysis of the mechanism runs (results/mechanism_runs.json) -> results/mechanism_fit.{md,json}.

    uv run python scripts/mechanism_fit.py

Sections follow notes/mechanism-runs.md: E1 (Pi-only injection), A1 (AR(1) tests, what g measures,
early-window g), collapses, J1 (long runs), I1 (unshifted).  Curves beta = -1 / (1 + (x / x0)^p) as in
scripts/theory_fit.py.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mechanism_runs import lin_g  # noqa: E402
from theory_fit import fit, model  # noqa: E402
from theory_runs import load as load_theory  # noqa: E402

L = []
OUT = {}


def out(s=""):
    L.append(s)


def pct(a, f=".3g"):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)])
    if not len(a):
        return "-"
    return f"{np.median(a):{f}} [{np.percentile(a, 16):{f}}, {np.percentile(a, 84):{f}}]"


def ghd(r, w="early"):
    st = r["windows"].get(w)
    return math.hypot(st["Pi"]["g_hd"], st["Q"]["g_hd"]) if st else None


def glate(r, tag=""):
    a, b = r.get("gP" + tag), r.get("gQ" + tag)
    return math.hypot(a, b) if a is not None and b is not None else None


KICK = np.diag([16.0, 1.0, 1.0])  # per-level kick covariance shape (a0 kicks ~4x a+-, see A1)


def dlin(sigma, sigma_m=None, n=256):
    """A-priori amplitude: half rms step change sqrt(gP^2 + gQ^2) of the linear model for unit kicks."""
    g = lin_g(KICK, n, sigma - 1, (sigma if sigma_m is None else sigma_m) - 1)
    return math.hypot(g["gP"], g["gQ"])


def main():
    rows = json.load(open("results/mechanism_runs.json"))
    for r in rows:
        r["g_e"] = ghd(r, "early")
        r["g_l"] = glate(r)
        r["g_lr"] = glate(r, "_rep")
    by = {}
    for r in rows:
        by.setdefault(r["block"], []).append(r)
    old = list(load_theory().values())
    oldk = {(r["block"], r["prec"], r["n"], round(r["nu"], 12), r.get("noise"), r.get("sigma_m")): r for r in old}
    out("# Mechanism runs: analysis (scripts/mechanism_fit.py)")
    out()
    out(f"Rows: " + ", ".join(f"{k} {len(v)}" for k, v in by.items()) + ".  Core-hours (sum of row wall times): "
        f"{sum(r['seconds'] for r in rows) / 3600:.3f}.")
    OUT["core_h"] = sum(r["seconds"] for r in rows) / 3600
    out()
    e1(by, oldk)
    a1(by)
    coll = collapses(by, old)
    j1(by)
    i1(by, coll)
    json.dump(OUT, open("results/mechanism_fit.json", "w"), indent=1)
    open("results/mechanism_fit.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# --- E1 ------------------------------------------------------------------------------------------------------

def e1(by, oldk):
    out("## E1. Pi-only injection against the per-population injection")
    out()
    base = {(r["prec"], r["n"], round(r["nu"], 12)): r for r in by["base"]}
    nz = {(r["prec"], r["n"], round(r["nu"], 12), r["noise"]): r for r in by["noise"]}
    rep = [abs(r["beta"] - oldk[("noise", r["prec"], r["n"], round(r["nu"], 12), r["noise"], None)]["beta"])
           for r in by["noise"]]
    rep += [abs(r["beta"] - oldk[("base", r["prec"], r["n"], round(r["nu"], 12), None, None)]["beta"])
            for r in by["base"]]
    out(f"Reproduction: the {len(rep)} rerun old rows (per-population noise and base, tag T) give the old beta "
        f"to max |diff| = {max(rep):.1e}.")
    out()
    out("| prec | N | omega | chi_h | a | beta old | beta Pi-only | gP old | gP Pi | dJ old | dJ Pi | s_Pi old | s_Pi Pi |")
    out("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tab = []
    for r in sorted(by["pinoise"], key=lambda r: (r["prec"], r["n"], r["nu"], r["noise"])):
        k = (r["prec"], r["n"], round(r["nu"], 12))
        o = nz[k + (r["noise"],)]
        b0 = base[k]
        se = lambda x: x["windows"]["early"]["Pi"]["s"] if "early" in x["windows"] else float("nan")  # noqa: E731
        tab.append({"prec": r["prec"], "n": r["n"], "omega": r["omega"], "a": r["noise"], "beta0": b0["beta"],
                    "beta_old": o["beta"], "beta_pi": r["beta"], "gP_old": o["gP"], "gP_pi": r["gP"], "gP0": b0["gP"],
                    "dJ_old": o["dJ"], "dJ_pi": r["dJ"], "dJ0": b0["dJ"], "sigma": r["sigma"], "chi_h": r["chi_h"],
                    "g_old": o["g_l"], "g_pi": r["g_l"], "g0": b0["g_l"]})
        out(f"| {r['prec']} | {r['n']} | {r['omega']:.3g} | {r['chi_h']:.2f} | {r['noise']:g} | {o['beta']:+.3f} | "
            f"{r['beta']:+.3f} | {o['gP']:.2f} | {r['gP']:.2f} | {o['dJ']:.2f} | {r['dJ']:.2f} | {se(o):.2f} | {se(r):.2f} |")
    out()
    OUT["e1"] = tab
    for pt in sorted({(t["prec"], t["n"], round(t["omega"], 3)) for t in tab}):
        ts = [t for t in tab if (t["prec"], t["n"], round(t["omega"], 3)) == pt]
        out(f"* {pt}: beta(a = 0) {ts[0]['beta0']:+.3f}; per-population "
            + " ".join(f"{t['beta_old']:+.2f}" for t in ts) + "; Pi-only " + " ".join(f"{t['beta_pi']:+.2f}" for t in ts))
    out()
    x = np.array([t["a"] ** 2 / t["sigma"] for t in tab])
    for lab, key, k0 in (("per-population", "gP_old", "gP0"), ("Pi-only", "gP_pi", "gP0")):
        y = np.array([t[key] ** 2 - t[k0] ** 2 for t in tab])
        out(f"* {lab}: least-squares k in gP^2 - gP0^2 = k a^2 / sigma: {float(x @ y / (x @ x)):.3f}")
    out(f"* dJ / dJ(a = 0) at a = 8: per-population {pct([t['dJ_old'] / t['dJ0'] for t in tab if t['a'] == 8])}, "
        f"Pi-only {pct([t['dJ_pi'] / t['dJ0'] for t in tab if t['a'] == 8])} (the local J change of a Pi kick "
        f"after streaming is a momentum flux; column totals of mass and J are exact, see theory_lab.selftest)")
    out()


# --- A1 ------------------------------------------------------------------------------------------------------

def a1(by):
    out("## A1. Free-part series: AR(1) tests and what g measures")
    out()
    for blk in ("series", "trt", "pinoise", "noise"):
        rs = [r for r in by[blk] if "early" in r["windows"]]
        W = [r["windows"]["early"] for r in rs]
        out(f"### {blk} ({len(rs)} rows, early window)")
        out()
        out(f"* exact kicks (ulp): a0 {pct([w['kick']['rms'][0] for w in W])}, a+ {pct([w['kick']['rms'][1] for w in W])}; "
            f"corr(a+, a-) {pct([w['kick']['corr'][1][2] for w in W], '.2f')}, corr(a0, a+) "
            f"{pct([w['kick']['corr'][0][1] for w in W], '.2f')}")
        out(f"* kick lag-1 in time (a+): {pct([w['kick']['r1_time'][1] for w in W], '.2f')}; in space "
            f"{pct([w['kick']['r1_space'][1] for w in W], '.2f')}")
        for nm in ("Pi", "Q"):
            out(f"* per node, {nm}: lag-1 autocorrelation {pct([w[nm]['r1'] for w in W], '.2f')} against gamma "
                f"{pct([w[nm]['gamma'] for w in W], '.2f')}; var / (s^2 / (sigma(2-sigma))) "
                f"{pct([w[nm]['var_ratio'] for w in W], '.2f')}; var_d / (2 s^2 / sigma) "
                f"{pct([w[nm]['vd_ratio'] for w in W], '.2f')}; m / g_hd {pct([w[nm]['m'] / w[nm]['g_hd'] for w in W], '.2f')}")
        M = [w["modes"] for w in W if "modes" in w]
        out(f"* eigenmodes: |r1 - lambda| {pct([m['dlam_med'] for m in M], '.3f')} (|lambda| "
            f"{pct([m['lam_abs_med'] for m in M], '.2f')}); var ratio {pct([m['var_ratio_med'] for m in M], '.2f')}; "
            f"kick-state correlation kz {pct([m['kz_med'] for m in M], '.3f')}")
        lr = [w["Pi"]["g_hd"] / w["lin"]["gP"] for w in W if "lin" in w]
        out(f"* measured g_hd / linear-model g (measured kick covariance): Pi {pct(lr, '.2f')}, Q "
            f"{pct([w['Q']['g_hd'] / w['lin']['gQ'] for w in W if 'lin' in w], '.2f')}")
        out()
    # dependence on sigma (series block): which normalisation gives a fixed ratio
    rs = [r for r in by["series"] if "early" in r["windows"] and r["beta"] > -0.5 and r["n"] >= 16]
    out(f"### What g measures (series rows with beta > -0.5: {len(rs)})")
    out()
    sg = np.array([r["sigma"] for r in rs])
    gP = np.array([r["windows"]["early"]["Pi"]["g_hd"] for r in rs])
    sP = np.array([r["windows"]["early"]["Pi"]["s"] for r in rs])
    mP = np.array([r["windows"]["early"]["Pi"]["m"] for r in rs])
    lin = np.array([r["windows"]["early"]["lin"]["gP"] for r in rs])
    ss = np.array([r["windows"]["early"]["kick"]["rms"][1] for r in rs])
    res = {}
    for lab, pred in (("s / sqrt(2 sigma) (per-node AR(1))", sP / np.sqrt(2 * sg)),
                      ("s / sqrt(2 sigma (2 - sigma)) (rotating ghosts, white kicks)", sP / np.sqrt(2 * sg * (2 - sg))),
                      ("linear model, measured kicks", lin)):
        rat = gP / pred
        c = np.polyfit(np.log(sg), np.log(rat), 1)
        res[lab] = {"median": float(np.median(rat)), "slope": float(c[0])}
        out(f"* gP / [{lab}]: {pct(rat, '.2f')}, slope on ln sigma {c[0]:+.3f}")
    c = np.polyfit(np.log(sg), np.log(ss), 1)
    out(f"* level kick rms (a+) {pct(ss, '.2f')} ulp, slope on ln sigma {c[0]:+.3f}; Pi kick sP {pct(sP, '.2f')}")
    out(f"* stationary rms mP / gP {pct(mP / gP, '.2f')} (sqrt 2 = 1.41 for rotating ghosts)")
    OUT["a1_norm"] = res
    OUT["a1_points"] = [{"sigma": float(a), "gP": float(b), "sP": float(c), "lin": float(d)}
                        for a, b, c, d in zip(sg, gP, sP, lin)]
    # linear-model gP for level kicks (a0, a+, a-) of rms (4, 1, 1) ulp
    OUT["dlin_curve"] = [[float(x), lin_g(KICK, 256, x - 1, x - 1)["gP"]] for x in np.geomspace(0.003, 1.0, 40)]
    OUT["a1_points_level"] = [{"sigma": r["sigma"], "gP": r["windows"]["early"]["Pi"]["g_hd"],
                               "kick": r["windows"]["early"]["kick"]["rms"][1:], "a0": r["windows"]["early"]["kick"]["rms"][0]}
                              for r in rs]
    out()
    # early vs late g
    out("### Early against late g (endogeneity)")
    out()
    out("g about the replica mean in both windows (early: series window before lambda t = 0.2; late: step pairs in "
        "[0.2, 1]); raw = the theory_lab estimator, which also carries the deterministic ghost transient of the "
        "equilibrium initial state (large for small N).")
    out()
    rs = [r for r in by["series"] if r["g_e"] and r["g_lr"]]
    for lo, hi in ((-2, -0.8), (-0.8, -0.2), (-0.2, 0.1), (0.1, 5)):
        sel = [r for r in rs if lo <= r["beta"] < hi]
        if sel:
            out(f"* beta in [{lo}, {hi}): {len(sel)} rows, g_late / g_early {pct([r['g_lr'] / r['g_e'] for r in sel], '.2f')}; "
                f"raw late / about the mean late {pct([r['g_l'] / r['g_lr'] for r in sel], '.2f')}")
    out()


# --- collapses -----------------------------------------------------------------------------------------------

def collapses(by, old):
    out("## Collapses (crossover 0.3 <= chi_h <= 3)")
    out()
    res = {}
    cands = {
        "chi": lambda r: 1.0,
        "chi / sqrt(nu)": lambda r: 1 / math.sqrt(r["nu"]),
        "chi (2 sigma)^-1/2 (a priori)": lambda r: 1 / math.sqrt(2 * r["sigma"]),
        "chi [sigma(2-sigma)]^-1/2 (a priori)": lambda r: 1 / math.sqrt(r["sigma"] * (2 - r["sigma"])),
        "chi D_lin (a priori, linear model, unit kicks)": lambda r: dlin(r["sigma"]),
    }
    for lab, rs, extra in (
            ("old theory base rows", [r for r in old if r["block"] == "base" and 0.3 <= r["chi_h"] <= 3],
             {"chi g (late, measured)": lambda r: math.hypot(r["gP"], r["gQ"])}),
            ("new series rows (i.i.d. replicas)", [r for r in by["series"] if 0.3 <= r["chi_h"] <= 3],
             {"chi g (late, measured)": lambda r: r["g_l"],
              "chi g (late, about the replica mean)": lambda r: r["g_lr"],
              "chi g (early window, before the stall)": lambda r: r["g_e"],
              "chi m (early window, stationary rms)": lambda r: math.hypot(r["windows"]["early"]["Pi"]["m"],
                                                                           r["windows"]["early"]["Q"]["m"])})):
        rs = [r for r in rs if all(f(r) is not None for f in extra.values())]
        out(f"### {lab}: {len(rs)} rows")
        out()
        out("| x | x0 | p | rms |")
        out("|---|---|---|---|")
        chi = np.array([r["chi_h"] for r in rs])
        b = np.array([r["beta"] for r in rs])
        res[lab] = {}
        for name, f in {**cands, **extra}.items():
            z = np.array([f(r) for r in rs])
            ft = fit(chi * z, b)
            res[lab][name] = ft
            out(f"| {name} | {ft['x0']:.3g} | {ft['p']:.2f} | {ft['rms']:.3f} |")
        out()
    OUT["collapse"] = res
    # out of sample: Pi-only injection predicted from the base crossover (old rows)
    ob = res["old theory base rows"]
    out("### Out of sample: Pi-only injection (curves from the old base crossover)")
    out()
    rs = [r for r in by["pinoise"] if r["chi_h"] <= 3 and r["beta"] <= 0.1]
    b = np.array([r["beta"] for r in rs])
    c = np.array([r["chi_h"] for r in rs])
    oos = {}
    for name, z in (("chi / sqrt(nu)", np.array([1 / math.sqrt(r["nu"]) for r in rs])),
                    ("chi g (late, measured)", np.array([r["g_l"] for r in rs]))):
        ft = ob[name]
        pr = model(np.log(c * z), math.log(ft["x0"]), ft["p"])
        oos[name] = float(np.sqrt(np.mean((pr - b) ** 2)))
        out(f"* {name}: rms {oos[name]:.3f} over {len(rs)} rows (beta <= 0.1; "
            f"{len([r for r in by['pinoise'] if r['beta'] > 0.1])} rows with beta > 0.1 excluded)")
    OUT["oos_pinoise"] = oos
    out()
    return res


# --- J1 ------------------------------------------------------------------------------------------------------

def j1(by):
    out("## J1. Ten e-folds near the threshold")
    out()
    out("beta per e-fold (first window [0.2, 1]); locked = fraction of quarter-e-fold windows (replica x window) "
        "with beta < -0.5; g per e-fold (half-difference, ulp of the current amplitude).")
    out()
    out("| prec | omega | N | chi_h/sqrt(nu) | beta per e-fold | locked per e-fold | g first, last |")
    out("|---|---|---|---|---|---|---|")
    tab = []
    for r in sorted(by["long"], key=lambda r: (r["prec"], r["omega"], r["chi_h"] / math.sqrt(r["nu"]))):
        x = r["chi_h"] / math.sqrt(r["nu"])
        bs = [w["beta"] for w in r["windows_beta"]]
        lk = [w["locked"] for w in r["windows_beta"]]
        ge = r.get("g_efold") or []
        tab.append({"prec": r["prec"], "omega": r["omega"], "n": r["n"], "x": x, "beta": bs, "locked": lk, "g": ge,
                    "sd": [w["sd"] for w in r["windows_beta"]]})
        f = lambda v: " ".join("-" if a is None else f"{a:+.2f}" for a in v)  # noqa: E731
        gs = f"{ge[0]:.2f}, {ge[-1]:.2f}" if ge and None not in (ge[0], ge[-1]) else "-"
        out(f"| {r['prec']} | {r['omega']:.3g} | {r['n']} | {x:.2f} | {f(bs)} | "
            + " ".join("-" if a is None else f"{a:.2f}" for a in lk) + f" | {gs} |")
    OUT["j1"] = tab
    out()
    out("### J1b. Amplitude scan (U) with the mean mass offset")
    out()
    out("drho = |<m>| / 36 per crest diagonal (median over replicas): the mean density offset left by the "
        "non-conserving rounding of the mass, in units of the decaying signal of the populations.")
    out()
    out("| prec | omega | N | U | beta per e-fold | locked per e-fold | drho per e-fold |")
    out("|---|---|---|---|---|---|---|")
    tab = []
    for r in sorted(by.get("longU", []), key=lambda r: (r["prec"], r["omega"], r["U"])):
        bs = [w["beta"] for w in r["windows_beta"]]
        lk = [w["locked"] for w in r["windows_beta"]]
        dr = r.get("drho_efold") or []
        tab.append({"prec": r["prec"], "omega": r["omega"], "n": r["n"], "U": r["U"], "beta": bs, "locked": lk,
                    "drho": dr})
        f = lambda v, s="+.2f": " ".join("-" if a is None else f"{a:{s}}" for a in v)  # noqa: E731
        out(f"| {r['prec']} | {r['omega']:.3g} | {r['n']} | {r['U']:g} | {f(bs)} | {f(lk, '.2f')} | {f(dr, '.2g')} |")
    OUT["j1b"] = tab
    out()
    # lock onset: lower edge of the first e-fold window with beta < -0.5 and locked >= 0.5
    def onset(t):
        for i, (b, lk) in enumerate(zip(t["beta"], t["locked"])):
            if b is not None and lk is not None and b < -0.5 and lk >= 0.5:
                return 0.2 if i == 0 else float(i)
        return None
    for t in OUT["j1"] + tab:
        t["onset"] = onset(t)
    on = [t["onset"] for t in OUT["j1"] if t["x"] >= 4]
    out(f"* J1, x >= 4: lock onset (e-folds) {sorted(on, key=lambda v: (v is None, v))}; none before 2 e-folds: "
        f"{all(v is None or v >= 2 for v in on)}")
    xs, ys, gs = [], [], []
    for t in tab:
        if t["onset"] is not None:
            xs.append(math.log(t["U"]))
            ys.append(math.log(t["U"]) - t["onset"])
            gs.append((t["prec"], round(t["omega"], 3)))
    G = sorted(set(gs))
    X = np.column_stack([xs] + [[1.0 if g == k else 0.0 for g in gs] for k in G])
    c, *_ = np.linalg.lstsq(X, np.array(ys), rcond=None)
    ueff = [math.exp(y) for y in ys]
    out(f"* J1b: onset per (group, U): " + "; ".join(f"{t['prec']} {t['omega']:g} U={t['U']:g}: {t['onset']}" for t in tab))
    out(f"* J1b: velocity amplitude at onset U_eff = U exp(-onset) {pct(ueff, '.2g')}; d ln U_eff / d ln U = {c[0]:.2f} "
        f"(0: onset at a fixed absolute amplitude; 1: at a fixed number of e-folds)")
    OUT["j1b_slope"] = float(c[0])
    out()


# --- I1 ------------------------------------------------------------------------------------------------------

def i1(by, coll):
    out("## I1. Unshifted runs with measured g")
    out()
    ft = coll["new series rows (i.i.d. replicas)"]["chi g (late, about the replica mean)"]
    out(f"Prediction: beta = -1 / (1 + (chi g / {ft['x0']:.3g})^{ft['p']:.2f}) (new series crossover, late g about the replica mean); "
        "g in ulp of the crest diagonal *deviation* for both storages.")
    out()
    out("chi_bg = 3 U chi_h: the decrement per step in ulp of the diagonal *background* (w_i), the single-field "
        "(FTCS-like) variable of a stored background; sd = replica s.d. of beta.")
    out()
    out("| prec | N | omega | chi_h | shift | beta | sd | finite | g early | g late | chi g | beta pred | chi_bg | mass drift |")
    out("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tab = []
    for r in sorted(by["unshift"], key=lambda r: (r["prec"], r["omega"], r["n"], r["shift"])):
        g = r["g_lr"] or r["g_l"]
        pr = float(model(math.log(r["chi_h"] * g), math.log(ft["x0"]), ft["p"])) if g else None
        sd = r["windows_beta"][0]["sd"]
        tab.append({k: r.get(k) for k in ("prec", "n", "omega", "chi_h", "shift", "beta", "se", "finite", "g_e", "g_l",
                                          "g_lr", "mass_drift")} | {"pred": pr, "sd": sd})
        f = lambda v, s=".2f": "-" if v is None else f"{v:{s}}"  # noqa: E731
        out(f"| {r['prec']} | {r['n']} | {r['omega']:.3g} | {r['chi_h']:.2f} | {'on' if r['shift'] else 'off'} | "
            f"{f(r['beta'], '+.3f')} | {f(sd)} | {r['finite']} | {f(r['g_e'])} | {f(g)} | "
            f"{f(r['chi_h'] * g if g else None)} | {f(pr, '+.2f')} | {3 * 0.01 * r['chi_h']:.3f} | {f(r['mass_drift'], '.2g')} |")
    OUT["i1"] = tab
    for sh in (False, True):
        sel = [t for t in tab if t["shift"] == sh and t["beta"] is not None and t["pred"] is not None and t["beta"] <= 0.1]
        if sel:
            e = np.sqrt(np.mean([(t["beta"] - t["pred"]) ** 2 for t in sel]))
            out(f"* shift {'on' if sh else 'off'}: rms(beta - pred) {e:.3f} over {len(sel)} rows with beta <= 0.1")
    out()


if __name__ == "__main__":
    main()

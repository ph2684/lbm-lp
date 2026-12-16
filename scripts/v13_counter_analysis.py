"""Analysis of the v13 counter runs (notes/v13-drift-counter-prereg.md).

    uv run --with matplotlib python scripts/v13_counter_analysis.py [--raw DIR]   # -> results/v13c_*.md, v13c.json, fig_v13c_*.png
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

RES = os.path.join(HERE, "..", "results")
EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}


def load(path):
    out = []
    if os.path.exists(path):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as fh:
            out = [json.loads(x) for x in fh if x.strip()]
    return out


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def theta_series(r):
    """(times in decay times, theta (T, R) unwrapped, theta_walk (T, R))."""
    t = np.array(r["ct"], float) * r["lam"]
    th = np.array([arr(x) for x in r["theta"]])
    th = np.unwrap(np.nan_to_num(th), axis=0)
    tw = np.array([arr(x) for x in r["theta_walk"]])
    return t, th, tw


def rms(x, axis=-1):
    return np.sqrt(np.nanmean(np.asarray(x) ** 2, axis=axis))


def at(t, y, t0):
    return y[int(np.argmin(np.abs(t - t0)))]


def slope(t, y, lo, hi):
    s = (t >= lo - 1e-9) & (t <= hi + 1e-9) & (y > 0)
    if s.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0])


def bstats(b):
    b = arr(b)
    ok = np.isfinite(b)
    n = int(ok.sum())
    m = float(np.mean(b[ok])) if n else float("nan")
    sd = float(np.std(b[ok], ddof=1)) if n > 1 else float("nan")
    return m, sd, int((~ok).sum()), n


def efrac(r, key="1.0"):
    e = r["energy"].get(key)
    if e is None:
        return None
    tot = np.nanmean(arr(e["Etot"]))
    parts = {k: float(np.nanmean(arr(e[k])) / tot) for k in ("Ek0", "Eamp", "Eph")}
    parts["Erest"] = 1 - sum(parts.values())
    parts["Etot_rel"] = float(tot / np.nanmean(arr(e["Esig"])))
    return parts


def label(r):
    return f"{r['coll']}/{r['rates']}"


def f3(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    a = abs(x)
    return f"{x:.3g}" if (a >= 1e-3 or a == 0) else f"{x:.2e}"


def table(h, rows):
    out = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def chi_of(r):
    return round(r["chi"], 3)


def analyse(raw):
    runs = load(os.path.join(raw, "v13c_runs.jsonl")) or load(os.path.join(RES, "v13c_runs.jsonl.gz"))
    kicks = load(os.path.join(raw, "v13c_kicks.jsonl")) or load(os.path.join(RES, "v13c_kicks.jsonl.gz"))
    res = {}
    md = {}

    # --- E: rounding modes ------------------------------------------------------------------------------------------
    L = ["# v13c E: rounding modes at the corner (BF16, U 0.08, N_x 1, 32 replicas, 1 decay time)", ""]
    rows, rE = [], []
    for r in sorted([r for r in runs if r["blk"] == "E"], key=lambda r: (r["chi"], r["coll"], r["rounding"])):
        t, th, tw = theta_series(r)
        th1, tw1 = th[-1], tw[-1]
        mb, sdb, lost, n = bstats(r["beta_mod"])
        ms, _, lost_s, _ = bstats(r["beta_sin"])
        z = float(np.mean(th1) / (np.std(th1, ddof=1) / math.sqrt(len(th1)))) if np.std(th1) > 0 else 0.0
        jy = rms(arr(r["dJy"][-1]))
        d = {"chi": chi_of(r), "ny": r["ny"], "om": r["om"], "coll": r["coll"], "rounding": r["rounding"],
             "theta_rms": float(rms(th1)), "theta_walk_rms": float(rms(tw1)), "theta_mean_z": z, "beta_mod": mb,
             "beta_mod_sd": sdb, "beta_sin": ms, "lost_sin": lost_s, "Jy_rms": float(jy),
             "dA_mod_1": float(np.nanmean(arr(r["dA_mod_1"])))}
        rE.append(d)
        rows.append([d["chi"], d["ny"], f"{d['om']:.3f}", d["coll"], d["rounding"], f3(d["theta_rms"]),
                     f3(d["theta_walk_rms"]), f3(z), f3(mb), f3(sdb), f3(ms), lost_s, f3(jy)])
    L += table(["chi", "N_y", "omega", "coll", "rounding", "theta_rms(1)", "theta_walk_rms(1)", "z(mean theta)",
                "mean beta_mod", "sd beta_mod", "mean beta_sin", "lost (sin)", "rms dJ_y (eps)"], rows)
    res["E"] = rE
    md["E"] = L

    # --- C: channel vs periodic; Kolmogorov vs unforced ---------------------------------------------------------
    L = ["# v13c C: walls and forcing (BF16, N_x 1, 64 replicas)", "", "## C1 channel (walls) vs periodic column",
         ""]
    C1 = [r for r in runs if r["blk"] == "C" and r["ne"] == 1.0]
    rows, rC = [], []
    for chi in sorted({chi_of(r) for r in C1}):
        for coll in ("std", "proj"):
            for flow in ("channel", "shear"):
                g = {round(r["U"] / EPS["bf16"], 2): r for r in C1 if chi_of(r) == chi and r["coll"] == coll and
                     r["flow"] == flow}
                if 20.48 not in g or 2.56 not in g:
                    continue
                hi, lo = g[20.48], g[2.56]
                mh, sh, lh, nh = bstats(hi["beta_sin"])
                ml, sl_, ll, nl = bstats(lo["beta_sin"])
                mm, smh, _, _ = bstats(hi["beta_mod"]) if flow == "shear" else (float("nan"),) * 4
                _, sml, _, _ = bstats(lo["beta_mod"]) if flow == "shear" else (float("nan"),) * 4
                zh = mh / (sh / math.sqrt(nh)) if nh > 1 else float("nan")
                ratio = sh / sl_
                ratio_m = smh / sml if flow == "shear" else float("nan")
                ok = (0.67 <= ratio <= 1.5) and abs(zh) <= 3 and lh == 0
                d = {"chi": chi, "coll": coll, "flow": flow, "ny": hi["ny"], "om": hi["om"], "sd_hi": sh,
                     "sd_lo": sl_, "ratio_sin": ratio, "ratio_mod": ratio_m, "mean_hi": mh, "z_hi": zh, "lost_hi": lh,
                     "lost_lo": ll, "law_holds": bool(ok)}
                rC.append(d)
                rows.append([chi, coll, flow, hi["ny"], f"{hi['om']:.3f}", f3(sh), f3(sl_), f3(ratio), f3(ratio_m),
                             f3(mh), f3(zh), f"{lh} / {ll}", "yes" if ok else "no"])
    L += table(["chi", "coll", "flow", "N_y", "omega", "sd beta_sin r20.48", "sd r2.56", "ratio (sin)",
                "ratio (mod)", "mean beta_sin r20.48", "z", "lost r20.48 / r2.56", "law holds (reg.)"], rows)
    L += ["", "## C2 Kolmogorov forcing vs unforced periodic (U 0.08, 3 relaxation / decay times)", ""]
    C2 = [r for r in runs if r["blk"] == "C" and r["ne"] == 3.0]
    rows, rK, figK = [], [], []
    for r in sorted(C2, key=lambda r: (r["chi"], r["coll"], r["flow"])):
        t, th, tw = theta_series(r)
        tr = rms(th)
        V = np.array([rms(arr(x)) for x in r["dJy"]]) * EPS["bf16"] / (36.0 * r["N"])  # rms mean u_y error
        nu = (1 / r["om"] - 0.5) / 3
        k = 2 * math.pi / r["ny"]
        pin = rms(np.array([arr(x) for x in r["dJy"]]) * EPS["bf16"] / (36.0 * r["N"]) / (nu * k))
        d = {"chi": chi_of(r), "coll": r["coll"], "flow": r["flow"], "slope_05_3": slope(t, tr, 0.5, 3.0),
             "slope_005_03": slope(t, tr, 0.05, 0.3), "theta_rms_1": float(at(t, tr, 1)),
             "theta_rms_3": float(at(t, tr, 3)), "V_rms_3_over_U": float(at(t, V, 3) / r["U"]),
             "pinned_pred_3": float(at(t, pin, 3)),
             "corr_theta_V_3": float(np.corrcoef(th[-1], arr(r["dJy"][-1]))[0, 1])}
        rK.append(d)
        figK.append((r, t, tr))
        rows.append([d["chi"], r["coll"], r["flow"], f3(d["theta_rms_1"]), f3(d["theta_rms_3"]),
                     f3(d["slope_005_03"]), f3(d["slope_05_3"]), f3(d["pinned_pred_3"]), f3(d["corr_theta_V_3"]),
                     f3(d["V_rms_3_over_U"])])
    L += table(["chi", "coll", "flow", "theta_rms(1)", "theta_rms(3)", "slope [0.05, 0.3]", "slope [0.5, 3]",
                "V/(nu k) rms (3)", "corr(theta, J_y) (3)", "V_rms / U (3)"], rows)
    res["C1"], res["C2"] = rC, rK
    md["C"] = L

    # --- A: lattice width -------------------------------------------------------------------------------------------
    L = ["# v13c A: lattice width N_x at fixed N_y (BF16, U 0.08, 1 decay time)", ""]
    A = [r for r in runs if r["blk"] in ("A", "A16", "E2") or (r["blk"] == "E" and r["rounding"] == "rne" and
                                                                 r["coll"] in ("std", "proj"))]
    rows, rA, figA = [], [], []
    for r in sorted(A, key=lambda r: (r["rounding"], r["prec"], r["ny"], r["coll"], r["nx"], r["U"], r["key"])):
        t, th, tw = theta_series(r)
        ms, sds, ls, ns = bstats(r["beta_sin"])
        mm, sdm, lm, nm = bstats(r["beta_mod"])
        e = efrac(r)
        d = {"rounding": r["rounding"], "prec": r["prec"], "U": r["U"], "chi": chi_of(r), "ny": r["ny"], "nx": r["nx"], "om": r["om"],
             "coll": r["coll"], "theta_rms": float(rms(th[-1])), "theta_walk_rms": float(rms(tw[-1])),
             "Y_rms": float(rms(th[-1]) * r["ny"] / (2 * math.pi)), "beta_sin": ms, "beta_mod": mm, "sd_sin": sds,
             "sd_mod": sdm, "lost_sin": ls, "excess_z": (ms - mm) / (sdm / math.sqrt(max(nm, 1))), **(e or {})}
        rA.append(d)
        figA.append(d)
        rows.append([r["rounding"], r["prec"], f"{r['U']:.3g}", d["chi"], r["ny"], r["nx"], f"{r['om']:.3f}", r["coll"],
                     f3(d["theta_rms"]), f3(d["theta_walk_rms"]), f3(d["Y_rms"]), f3(ms), f3(mm), f3(sds), f3(sdm),
                     ls, f3(d["excess_z"]), f3(d.get("Eph")), f3(d.get("Eamp")), f3(d.get("Ek0")), f3(d.get("Erest")),
                     f3(d.get("Etot_rel"))])
    L += table(["rounding", "prec", "U", "chi", "N_y", "N_x", "omega", "coll", "theta_rms", "theta_walk_rms", "Y_rms (spacings)",
                "mean beta_sin", "mean beta_mod", "sd sin", "sd mod", "lost", "z(sin − mod)", "E_ph/E", "E_amp/E",
                "E_k0/E", "E_rest/E", "E/E_sig"], rows)
    fits = []
    for rnd, prec in sorted({(d["rounding"], d["prec"]) for d in rA}):
        for ny in sorted({d["ny"] for d in rA if d["prec"] == prec}):
            for coll in ("std", "proj"):
                s = [d for d in rA if d["prec"] == prec and d["ny"] == ny and d["coll"] == coll and
                     d["rounding"] == rnd and d["U"] == 0.08 and (d["nx"] < 90 or d["nx"] == ny) and
                     d.get("Erest", 0.0) < 0.9]  # excluded: wave destroyed (N_x 16 > N_y 13; see S)
                if len(s) < 3:
                    continue
                x = np.log([d["nx"] for d in s])
                y = np.log([d["theta_rms"] for d in s])
                p = np.polyfit(x, y, 1)
                nstar = math.exp((math.log(0.1) - p[1]) / p[0]) if p[0] < 0 else float("inf")
                eph = [d.get("Eph", float("nan")) / max(d.get("Eamp", float("nan")), 1e-300) for d in s]
                fits.append({"rounding": rnd, "prec": prec, "ny": ny, "coll": coll, "slope": float(p[0]), "nx_star": nstar,
                             "Eph_over_Eamp": eph, "nx": [d["nx"] for d in s]})
    L += ["", "## Fits: theta_rms ∝ N_x^a; N_x* where the fit reaches 0.1; E_ph / E_amp per N_x", ""]
    L += table(["rounding", "prec", "N_y", "coll", "a (registered: survives >= −0.3; averages in [−0.65, −0.35])", "N_x*",
                "N_x", "E_ph / E_amp"],
               [[f["rounding"], f["prec"], f["ny"], f["coll"], f3(f["slope"]), f3(f["nx_star"]), f["nx"],
                 ", ".join(f3(x) for x in f["Eph_over_Eamp"])] for f in fits])
    res["A"], res["A_fits"] = rA, fits
    md["A"] = L

    # --- G: long runs -----------------------------------------------------------------------------------------------
    L = ["# v13c G: three decay times (BF16, U 0.08)", ""]
    G = [r for r in runs if r["blk"] == "G"] + [r for r in C2 if r["flow"] == "shear"]
    rows, rG, figG = [], [], []
    for r in sorted(G, key=lambda r: (r["chi"], r["nx"], r["coll"], r["rates"], r["blk"])):
        t, th, tw = theta_series(r)
        tr = rms(th)
        V = np.array([rms(arr(x)) for x in r["dJy"]]) * EPS[r["prec"]] / (36.0 * r["N"])
        A_t = np.exp(-t)
        d = {"blk": r["blk"], "chi": chi_of(r), "nx": r["nx"], "coll": label(r), "slope_early": slope(t, tr, 0.05, 0.3),
             "slope_mid": slope(t, tr, 0.3, 1.0), "slope_late": slope(t, tr, 1.0, 3.0),
             "V3_over_V1": float(at(t, V, 3) / at(t, V, 1)), "theta_rms_1": float(at(t, tr, 1)),
             "theta_rms_3": float(at(t, tr, 3)),
             "V_over_UA": [float(at(t, V, x) / (r["U"] * at(t, A_t, x))) for x in (1, 2, 3)]}
        mm, sdm, _, _ = bstats(r.get("beta_mod", []))
        d["beta_mod"] = mm
        rG.append(d)
        figG.append((r, t, tr))
        rows.append([d["blk"], d["chi"], r["nx"], d["coll"], f3(d["theta_rms_1"]), f3(d["theta_rms_3"]),
                     f3(d["slope_early"]), f3(d["slope_mid"]), f3(d["slope_late"]), f3(d["V3_over_V1"]),
                     ", ".join(f3(x) for x in d["V_over_UA"])])
    L += table(["blk", "chi", "N_x", "coll", "theta_rms(1)", "theta_rms(3)", "slope [0.05, 0.3]", "slope [0.3, 1]",
                "slope [1, 3] (reg. <= 1.2)", "V(3)/V(1) (reg. <= 1.25)", "V_rms / (U A(t)) at 1, 2, 3"], rows)
    res["G"] = rG
    md["G"] = L

    # --- F: TGV and background flow ---------------------------------------------------------------------------------
    L = ["# v13c F: Taylor–Green vortex and a background cross-flow (BF16, U 0.08, 1 decay time)", ""]
    rows, rF = [], []
    for r in sorted([r for r in runs if r["blk"] == "F"], key=lambda r: (r["flow"], r["chi"], r["coll"])):
        t, th, tw = theta_series(r)
        e = efrac(r) or {}
        mm, _, _, _ = bstats(r["beta_mod"])
        ms, _, ls, _ = bstats(r["beta_sin"])
        Dy = float(np.mean(arr(r["dJy"][-1]) ** 2) / r["steps"])
        d = {"flow": r["flow"], "chi": chi_of(r), "n": r["ny"], "coll": r["coll"], "U0y": r.get("U0y", 0.0),
             "theta_rms": float(rms(th[-1])), "beta_sin": ms, "beta_mod": mm, "lost": ls, "Dy_mean": Dy, **e}
        rF.append(d)
        rows.append([r["flow"], d["chi"], r["ny"], r["coll"], d["U0y"], f3(d["theta_rms"]), f3(ms), f3(mm), ls,
                     f3(Dy), f3(e.get("Eph")), f3(e.get("Eamp")), f3(e.get("Ek0")), f3(e.get("Erest"))])
    L += table(["flow", "chi", "N", "coll", "U0y", "theta_rms (y)", "mean beta_sin", "mean beta_mod", "lost",
                "var dJ_y(1) / steps (eps^2)", "E_ph/E", "E_amp/E", "E_k0/E", "E_rest/E"], rows)
    res["F"] = rF
    md["F"] = L

    # --- S: seed controls (post hoc) ---------------------------------------------------------------------------------
    L = ["# v13c S: is the exponential error growth a seeded flow instability?  (post hoc)", "",
         "E_tot (node mean |delta u|^2, mean over replicas) relative to the companion's mode energy E_sig, for three "
         "pairs from the same state: run = SR from the dithered state vs fp64 from it (blocks F, G); seed = fp64 from "
         "the dithered state vs fp64 from the exact state (no round-off after t = 0); exact = SR from the exact state "
         "vs fp64 from it (round-off after t = 0 only).", ""]
    rows, rS = [], []
    TS = ("0.1", "0.25", "0.5", "1.0")

    def erel(r):
        out = []
        for k in TS:
            e = r["energy"].get(k)
            out.append(float(np.mean(arr(e["Etot"])) / np.mean(arr(e["Esig"]))) if e else float("nan"))
        return out

    for r in sorted([r for r in runs if r["blk"] == "S" and r.get("ctrl") == "seed"],
                    key=lambda r: (r["flow"], r["chi"], r["nx"], r["coll"])):
        same = lambda q: (q["flow"], q["nx"], q["ny"], q["coll"], q["prec"]) == (r["flow"], r["nx"], r["ny"],
                                                                                  r["coll"], r["prec"])
        ex = [q for q in runs if q.get("ctrl") == "exact" and same(q)]
        orig = [q for q in runs if q["blk"] in ("F", "G") and not q.get("ctrl") and q["rounding"] == "sr" and
                q.get("U0y", 0.0) == 0.0 and q.get("rates", "bgk") == "bgk" and same(q)]
        for name, q in (("run", orig[0] if orig else None), ("seed", r), ("exact", ex[0] if ex else None)):
            if q is None:
                continue
            v = erel(q)
            rS.append({"flow": r["flow"], "chi": chi_of(r), "nx": r["nx"], "ny": r["ny"], "coll": r["coll"],
                       "pair": name, "E_over_Esig": dict(zip(TS, v))})
            rows.append([r["flow"], rS[-1]["chi"], f"{r['nx']} x {r['ny']}", r["coll"], name] + [f3(x) for x in v])
    L += table(["flow", "chi", "N_x x N_y", "coll", "pair"] + [f"E/E_sig at {k}" for k in TS], rows)
    res["S"] = rS
    md["S"] = L

    # --- B: observables over every corner run ---------------------------------------------------------------------
    L = ["# v13c B: what the walk corrupts — error energy of u_SR − u_companion at 1 decay time", "",
         "Fractions of E_tot (node mean |delta u|^2); E_ph + E_amp is the tracked-mode error, E_k0 the mean flow, "
         "E_rest everything else; E/E_sig relative to the companion's mode energy; Y = theta N_y / (2 pi).", ""]
    rows, rB = [], []
    for r in sorted([r for r in runs if r["flow"] in ("shear", "tgv") and r["rounding"] == "sr" and
                     r["U"] == 0.08 and r["prec"] == "bf16" and not r.get("ctrl")],
                    key=lambda r: (r["flow"], r["chi"], r["nx"], r["coll"], r["rates"], r["blk"])):
        e = efrac(r)
        if e is None:
            continue
        t, th, _ = theta_series(r)
        Y = float(rms(at(t, th, 1.0)) * r["ny"] / (2 * math.pi))
        d = {"blk": r["blk"], "flow": r["flow"], "chi": chi_of(r), "nx": r["nx"], "ny": r["ny"], "coll": label(r),
             "Y": Y, **e}
        rB.append(d)
        rows.append([r["blk"], r["flow"], d["chi"], r["nx"], r["ny"], d["coll"], f3(Y), f3(e["Eph"]), f3(e["Eamp"]),
                     f3(e["Ek0"]), f3(e["Erest"]), f3(e["Etot_rel"])])
    L += table(["blk", "flow", "chi", "N_x", "N_y", "coll", "Y_rms (spacings)", "E_ph/E", "E_amp/E", "E_k0/E",
                "E_rest/E", "E/E_sig"], rows)
    res["B"] = rB
    md["B"] = L

    # --- D: kicks ---------------------------------------------------------------------------------------------------
    L = ["# v13c D: single-step J_y kick of the column (N_y 66, state at 0.2 decay times, 2048 draws)", "",
         "D_y: variance per step of the column total J_y kick (eps^2); floor = sum c_iy^2 ulp(G_i)^2 / 6; masks of "
         "`_colx`: 7 all, 4 store only, 3 no store, 1 equilibrium only, 2 relaxation only.", ""]
    rows, rD = [], []
    seen = set()
    for k in sorted(kicks, key=lambda r: (r["om"], r.get("U0y", 0), r["coll"], r["rates"], r["prec"], r["U"])):
        key = (k["om"], k.get("U0y", 0), k["coll"], k["rates"], k["prec"], k["U"])
        if key in seen:
            continue
        seen.add(key)
        D = k["Dy_7"]
        d = {"om": k["om"], "U0y": k.get("U0y", 0.0), "coll": label(k), "prec": k["prec"], "U": k["U"],
             "Dy_over_U2": D / k["U"] ** 2, "Dy_over_floor": D / k["floor_y"], "store_frac": k["Dy_4"] / D,
             "nostore_frac": k["Dy_3"] / D, "eq_frac": k["Dy_1"] / D, "relax_frac": k["Dy_2"] / D,
             "Dx_over_floor": k["Dx_7"] / k["floor_x"]}
        rD.append(d)
        rows.append([k["om"], d["U0y"], d["coll"], k["prec"], f"{k['U']:.3g}", f3(d["Dy_over_U2"]),
                     f3(d["Dy_over_floor"]), f3(d["store_frac"]), f3(d["nostore_frac"]), f3(d["eq_frac"]),
                     f3(d["relax_frac"]), f3(d["Dx_over_floor"])])
    L += table(["omega", "U0y", "coll", "prec", "U", "D_y / U^2 (eps^2)", "D_y / floor", "D_y(4)/D_y", "D_y(3)/D_y",
                "D_y(1)/D_y", "D_y(2)/D_y", "D_x / floor_x"], rows)
    res["D"] = rD
    md["D"] = L

    for k, L in md.items():
        with open(os.path.join(RES, f"v13c_{k}.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
    with open(os.path.join(RES, "v13c.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    figures(figA, figG, figK)
    print("\n\n".join("\n".join(L) for L in md.values()))


def figures(figA, figG, figK):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib: figures skipped")
        return
    if figA:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for (ny, coll), mk in zip(sorted({(d["ny"], d["coll"]) for d in figA if d["prec"] == "bf16" and
                                          d["rounding"] == "sr" and d["ny"] < 90}), "osd^v<>ph"):
            s = sorted([d for d in figA if d["prec"] == "bf16" and d["ny"] == ny and d["coll"] == coll and
                        d["rounding"] == "sr" and d.get("Erest", 0.0) < 0.9],
                       key=lambda d: d["nx"])
            if s:
                ax.loglog([d["nx"] for d in s], [d["theta_rms"] for d in s], marker=mk,
                          ls="-" if coll == "std" else "--", label=f"N_y {ny} {coll}")
        x = np.array([1, 100])
        ax.loglog(x, 2 * x ** -0.5, color="0.6", lw=0.8, label="N_x^-1/2")
        ax.axhline(0.1, color="0.8", lw=0.8)
        ax.set_xlabel("N_x")
        ax.set_ylabel("theta_rms at 1 decay time (rad)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "fig_v13c_A.png"), dpi=150)
        plt.close(fig)
    if figG or figK:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for r, t, tr in figG:
            if r["chi"] < 0.02 and r["nx"] == 1:
                ax.loglog(t[1:], tr[1:], label=f"unforced {r['coll']}/{r['rates']} N_x {r['nx']}")
        for r, t, tr in figK:
            if r["flow"] == "kolm" and r["chi"] < 0.02:
                ax.loglog(t[1:], tr[1:], ls="--", label=f"forced {r['coll']}")
        x = np.array([0.03, 0.3])
        ax.loglog(x, 3 * x**1.5, color="0.6", lw=0.8, label="t^3/2")
        x = np.array([1, 3])
        ax.loglog(x, 2 * x, color="0.8", lw=0.8, label="t")
        ax.set_xlabel("t (decay / relaxation times)")
        ax.set_ylabel("theta_rms (rad)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "fig_v13c_G.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "..", "raw"))
    analyse(ap.parse_args().raw)

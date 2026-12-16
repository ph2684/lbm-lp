"""v13 drift: analysis against notes/v13-drift-prereg.md -> results/v13d_*.md, results/v13d.json, results/fig_v13d_*.png.

    uv run --with matplotlib python scripts/v13_drift_analysis.py [--raw DIR]
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import counterexamples as cx  # noqa: E402
import v13_mrt as m13  # noqa: E402
import v13_drift as d  # noqa: E402

RES = d.RES
TH_MIN = 0.05


def om_of(s):
    return 1 / (3 * s["nu"] + 0.5)


def cname(s):
    c = s["coll"] + ("/l4" if s["rates"] == "l4" else "")
    if s.get("cst"):
        c += "+cst"
    return c


def label(s):
    return f"{s['prec']} U {s['U']:.3g} N {s['n']} om {om_of(s):.3f}"


def vals(x):
    return np.array([v for v in x if v is not None], float)


def loglog_slope(t, v, T, lo=0.25):
    t, v = np.asarray(t, float), np.asarray(v, float)
    sel = (t >= lo * T) & (t <= T) & (v > 0) & (t > 0)
    if sel.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(t[sel]), np.log(v[sel]), 1)[0])


def sum_d(p, steps):
    lt = [r["lamt"] for r in p["d"]]
    key = "all_cst" if p["spec"].get("cst") else "all"
    dy = [r[key][1] for r in p["d"]]
    return float(d.d_steps(p["lam_an"], steps, lt, dy).sum())


def sub_stats(r):
    """Replica statistics from the per-replica records (every SUB-th mark and the last): Var / mean of theta and kX,
    rms(theta - kX), at the sub marks (the summary fields of the first T4/T5 records were taken along time)."""
    m = r["marks"]
    tm = np.array(m[::d.SUB] + [m[-1]], float)
    th = np.array([[np.nan if v is None else v for v in row] for row in r["th_sub"]])
    kx = np.array([[np.nan if v is None else v for v in row] for row in r["kx_sub"]])
    return {"t": tm, "var_th": np.nanvar(th, 1), "mean_th": np.nanmean(th, 1), "var_kx": np.nanvar(kx, 1),
            "mean_kx": np.nanmean(kx, 1), "rms_diff": np.sqrt(np.nanmean((th - kx) ** 2, 1)),
            "rms_th": np.sqrt(np.nanmean(th ** 2, 1)), "rms_kx": np.sqrt(np.nanmean(kx ** 2, 1))}


def load(raw):
    path = os.path.join(raw, "v13d_runs.jsonl")
    runs = cx.load(path if os.path.exists(path) else os.path.join(RES, "v13d_runs.jsonl.gz"))
    preds = cx.load(os.path.join(RES, "v13d_pred.jsonl"))
    preds.update(cx.load(os.path.join(RES, "v13d_cand.jsonl")))
    return list(runs.values()), preds


def per_run(r, p):
    """The T1 / T2 / T3 quantities of one run against its prediction."""
    T = r["marks"][-1]
    b = vals(r["beta"])
    n = len(b)
    th_T = np.array([v if v is not None else np.nan for v in r["th_sub"][-1]])
    kx_T = np.array([v if v is not None else np.nan for v in r["kx_sub"][-1]])
    ss = sub_stats(r)
    var_th = float(ss["var_th"][-1])
    rms_th = float(ss["rms_th"][-1])
    vpred = p["theta_rms_T"] ** 2 + p["window"]["V_end"]
    tm = p["theta_marks"]
    out = {"key": r["key"], "label": label(r), "coll": cname(r), "steps": T, "n_ok": n,
           "theta_pred": p["theta_rms_T"], "theta_pred_tot": math.sqrt(vpred), "theta_meas": rms_th,
           "kx_rms": float(ss["rms_kx"][-1]),
           "var_ratio": var_th / vpred if vpred > 0 else float("nan"),
           "rms_diff": float(ss["rms_diff"][-1]), "th_T": th_T, "kx_T": kx_T,
           "slope_meas": loglog_slope(ss["t"], ss["var_kx"], T),
           "slope_pred": loglog_slope(tm, p["var_theta"], T),
           "jy_ratio": r["k0_var_y"][-1] / sum_d(p, T),
           "lost": len(r["beta"]) - n, "lost_mc": p["mc"]["sin"]["lost"] * len(r["beta"]),
           "mean_sin": float(b.mean()) if n else float("nan"), "sd_sin": float(b.std(ddof=1)) if n > 1 else float("nan"),
           "mc_mean": p["mc"]["sin"]["mean"], "mc_sd": p["mc"]["sin"]["sd"],
           "mean_mod": float(vals(r["beta_mod"]).mean()), "sd_mod": float(vals(r["beta_mod"]).std(ddof=1)),
           "kappa_sd": p["window"]["beta_sd"], "kappa_bias": p["window"]["beta_bias"]}
    out["se_sin"] = out["sd_sin"] / math.sqrt(n) if n > 1 else float("nan")
    out["sd_ratio"] = out["sd_sin"] / out["mc_sd"]
    out["z_mc"] = (out["mean_sin"] - out["mc_mean"]) / out["se_sin"]
    reps = len(r["beta"])
    pl = p["mc"]["sin"]["lost"]
    out["lost_ok"] = abs(out["lost"] - reps * pl) <= 3 * math.sqrt(reps * pl * (1 - pl)) + 1
    out["sd_ratio_kappa"] = out["sd_sin"] / out["kappa_sd"]
    out["z_kappa"] = (out["mean_sin"] - out["kappa_bias"]) / out["se_sin"]
    out["mod_ratio_kappa"] = out["sd_mod"] / out["kappa_sd"]
    return out


def frac(x):
    x = list(x)
    return (sum(bool(v) for v in x), len(x))


def fmt_frac(fr):
    return f"{fr[0]} / {fr[1]} ({100 * fr[0] / max(fr[1], 1):.0f} %)"


def t1_t2(runs, preds):
    m5 = cx.load(os.path.join(RES, "v13_m5.jsonl.gz"))
    rows, repro = [], []
    for r in runs:
        if r["set"] != "WP2" or r.get("iv") or r.get("variant") != "horner" or r.get("cst") or r["rounding"] != "sr":
            continue
        ref = m5.get(m13.m5_key({k: v for k, v in r.items() if k in d.m5_specs()[0]} | {"m5": 1}))
        repro.append(ref is not None and ref["beta"] == r["beta"] and ref["beta_mod"] == r["beta_mod"])
        rows.append(per_run(r, preds[r["key"]]))
    pts = [x for x in rows if x["theta_pred"] >= TH_MIN]
    th = np.concatenate([x["th_T"] for x in pts])
    kx = np.concatenate([x["kx_T"] for x in pts])
    ok = np.isfinite(th) & np.isfinite(kx)
    v = {"n_runs": len(rows), "n_points": len(pts),
         "1a_repro": frac(repro),
         "1b_corr_pooled": float(np.corrcoef(th[ok], kx[ok])[0, 1]),
         "1b_rmsdiff": frac(x["rms_diff"] <= 0.3 * x["theta_meas"] for x in pts),
         "1c_var": frac(0.67 <= x["var_ratio"] <= 1.5 for x in pts),
         "1c_jy": frac(0.67 <= x["jy_ratio"] <= 1.5 for x in rows),
         "1c_slope": frac(abs(x["slope_meas"] - x["slope_pred"]) <= 0.4 for x in pts),
         "F2_slope_lt2": frac(x["slope_meas"] < 2 for x in pts),
         "2_sd": frac(0.8 <= x["sd_ratio"] <= 1.25 for x in rows),
         "2_mean": frac(abs(x["z_mc"]) <= 3 for x in rows),
         "2_lost": frac(x["lost_ok"] for x in rows),
         "lost_total": sum(x["lost"] for x in rows), "lost_mc_total": sum(x["lost_mc"] for x in rows),
         "F5_mod": frac(not (0.8 <= x["mod_ratio_kappa"] <= 1.25) for x in rows if x["theta_meas"] >= 0.3),
         "var_ratio_gm": float(np.exp(np.mean(np.log([x["var_ratio"] for x in pts])))),
         "var_ratio_range": [min(x["var_ratio"] for x in pts), max(x["var_ratio"] for x in pts)]}
    for c in sorted({x["coll"] for x in rows}):
        sub = [x for x in rows if x["coll"] == c]
        v["by_" + c] = {"2_sd": frac(0.8 <= x["sd_ratio"] <= 1.25 for x in sub),
                        "2_mean": frac(abs(x["z_mc"]) <= 3 for x in sub),
                        "1c_var": frac(0.67 <= x["var_ratio"] <= 1.5 for x in sub if x["theta_pred"] >= TH_MIN),
                        "theta_meas_max": max(x["theta_meas"] for x in sub)}
    lines = ["| point | coll | theta pred (walk / +perp) | theta meas | rms kX | rms(th-kX) | Var ratio | slope meas / pred"
             " | VarJy / sum d | mean beta_sin meas / MC | sd meas / MC | lost / MC |", "|---|" + "---|" * 11]
    for x in sorted(rows, key=lambda x: (x["label"], x["coll"])):
        lines.append(f"| {x['label']} | {x['coll']} | {x['theta_pred']:.3f} / {x['theta_pred_tot']:.3f} | "
                     f"{x['theta_meas']:.3f} | {x['kx_rms']:.3f} | {x['rms_diff']:.3f} | {x['var_ratio']:.2f} | "
                     f"{x['slope_meas']:.2f} / {x['slope_pred']:.2f} | {x['jy_ratio']:.2f} | {x['mean_sin']:.3f} / "
                     f"{x['mc_mean']:.3f} | {x['sd_sin']:.3f} / {x['mc_sd']:.3f} | {x['lost']} / {x['lost_mc']:.1f} |")
    # post hoc: split Var theta into the walk part (Var kX vs the walk law) and the rest (vs V_perp)
    lines += ["", "Post hoc split (geometric means over points): walk = rms kX^2 / walk prediction, "
              "rest = rms(theta - kX)^2 / V_perp.", "",
              "| collision | U | points | walk | rest | Var theta ratio | VarJy / sum d |", "|---|---|---|---|---|---|---|"]
    split = {}
    for x in pts:
        p = preds[x["key"]]
        u = "0.08" if "U 0.08" in x["label"] else "0.01"
        split.setdefault((x["coll"], u), []).append(
            (x["kx_rms"] ** 2 / p["theta_rms_T"] ** 2, x["rms_diff"] ** 2 / p["window"]["V_end"], x["var_ratio"], x["jy_ratio"]))
    for (c, u), a in sorted(split.items()):
        g = np.exp(np.log(np.array(a)).mean(0))
        lines.append(f"| {c} | {u} | {len(a)} | {g[0]:.2f} | {g[1]:.2f} | {g[2]:.2f} | {g[3]:.2f} |")
    v["posthoc_split"] = {f"{c} U {u}": [float(t) for t in np.exp(np.log(np.array(a)).mean(0))] for (c, u), a in split.items()}
    open(os.path.join(RES, "v13d_T1.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return v, rows


def t3(runs, preds):
    rows = []
    for r in runs:
        if r["set"] != "V14":
            continue
        rows.append(per_run(r, preds[r["key"]]) | {"line": r["line"]})
    cnt = [x for x in rows if TH_MIN <= x["theta_pred"] <= 2.0]
    v = {"n_runs": len(rows), "n_counted": len(cnt),
         "3_pass": frac(1 / 1.5 <= x["theta_meas"] / x["theta_pred"] <= 1.5 for x in cnt),
         "3_pass_tot": frac(1 / 1.5 <= x["theta_meas"] / x["theta_pred_tot"] <= 1.5 for x in cnt),
         "ratio_gm": float(np.exp(np.mean(np.log([x["theta_meas"] / x["theta_pred"] for x in cnt])))),
         "ratio_range": [min(x["theta_meas"] / x["theta_pred"] for x in cnt),
                         max(x["theta_meas"] / x["theta_pred"] for x in cnt)],
         "2_sd": frac(0.8 <= x["sd_ratio"] <= 1.25 for x in rows),
         "2_mean": frac(abs(x["z_mc"]) <= 3 for x in rows)}
    lines = ["| line | point | coll | theta pred | theta meas | ratio | rms kX | mean beta_sin meas / MC | sd meas / MC |"
             " lost / MC |", "|---|" + "---|" * 9]
    for x in sorted(rows, key=lambda x: (x["line"], x["label"], x["coll"])):
        lines.append(f"| {x['line']} | {x['label']} | {x['coll']} | {x['theta_pred']:.3f} | {x['theta_meas']:.3f} | "
                     f"{x['theta_meas'] / x['theta_pred']:.2f} | {x['kx_rms']:.3f} | {x['mean_sin']:.3f} / "
                     f"{x['mc_mean']:.3f} | {x['sd_sin']:.3f} / {x['mc_sd']:.3f} | {x['lost']} / {x['lost_mc']:.1f} |")
    open(os.path.join(RES, "v13d_T3.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return v, rows


SPEC_KEYS = ("set", "prec", "chi0", "n", "nu", "U", "r", "reps", "coll", "rates")


def base_key(r):
    return d.key({k: r[k] for k in SPEC_KEYS} | {"variant": "horner", "rounding": "sr"})


def t4_t5(runs, preds, t1rows):
    t1 = {x["key"]: x for x in t1rows}
    out, lines = {}, ["| cell | coll | iv | theta meas | theta T1 | rms kX | mean beta_sin (T1) | sd beta_sin / kappa sd |"
                      " z vs kappa bias | lost | VarJy / sum d |", "|---|" + "---|" * 10]
    groups = {"remove": [], "impose": [], "linear": [], "cst": [], "rz": [], "rne": []}
    for r in runs:
        tag = r.get("iv") if r.get("iv") else ("linear" if r.get("variant") == "linear" else
                                               ("cst" if r.get("cst") else (r["rounding"] if r["rounding"] != "sr"
                                                                            else None)))
        if tag is None or r["set"] != "WP2":
            continue
        bk = base_key(r)
        base = t1.get(bk)
        pb = preds[bk]
        T = r["marks"][-1]
        b = vals(r["beta"])
        ss = sub_stats(r)
        x = {"label": label(r), "coll": cname(r), "iv": tag,
             "theta_meas": float(ss["rms_th"][-1]), "kx_rms": float(ss["rms_kx"][-1]),
             "mean_th": float(ss["mean_th"][-1]), "sd_th": float(math.sqrt(ss["var_th"][-1])),
             "mean_sin": float(b.mean()) if len(b) else float("nan"),
             "sd_sin": float(b.std(ddof=1)) if len(b) > 1 else float("nan"), "n_ok": len(b),
             "lost": len(r["beta"]) - len(b), "kappa_sd": pb["window"]["beta_sd"], "kappa_bias": pb["window"]["beta_bias"],
             "base": base, "slope_mean": loglog_slope(ss["t"], np.abs(ss["mean_th"]), T),
             "slope_var": loglog_slope(ss["t"], ss["var_th"], T)}
        pk = preds.get(r["key"])
        x["jy_ratio"] = r["k0_var_y"][-1] / sum_d(pk if pk else pb, T)
        x["se"] = x["sd_sin"] / math.sqrt(max(x["n_ok"], 1))
        x["sd_ratio_kappa"] = x["sd_sin"] / x["kappa_sd"]
        x["z_kappa"] = (x["mean_sin"] - x["kappa_bias"]) / x["se"]
        groups[tag].append(x)
        bt = f"{base['theta_meas']:.3f}" if base else "-"
        bm = f"{base['mean_sin']:.3f}" if base else "-"
        lines.append(f"| {x['label']} | {x['coll']} | {tag} | {x['theta_meas']:.3f} | {bt} | {x['kx_rms']:.3f} | "
                     f"{x['mean_sin']:.3f} ({bm}) | {x['sd_ratio_kappa']:.2f} | {x['z_kappa']:.1f} | {x['lost']} | "
                     f"{x['jy_ratio']:.2f} |")
    band = lambda x: 0.8 <= x["sd_ratio_kappa"] <= 1.25 and abs(x["z_kappa"]) <= 3  # noqa: E731
    g = groups
    out["4a_theta"] = frac(x["theta_meas"] <= 0.05 for x in g["remove"])
    out["4a_band"] = frac(band(x) for x in g["remove"])
    out["4b_mean"] = frac(abs(x["mean_sin"] - x["base"]["mean_sin"]) <= 3 * math.hypot(x["se"], x["base"]["se_sin"])
                          for x in g["impose"])
    out["4b_theta"] = frac(1 / 1.5 <= x["theta_meas"] / x["base"]["theta_meas"] <= 1.5 for x in g["impose"])
    out["4c_jy"] = frac(0.67 <= x["jy_ratio"] <= 1.5 for x in g["linear"])
    out["4c_theta"] = frac(x["theta_meas"] <= 0.2 * x["kx_rms"] for x in g["linear"] if x["kx_rms"] >= 0.1)
    out["4d_theta"] = frac(x["theta_meas"] <= 0.3 * x["base"]["theta_meas"] for x in g["cst"])
    out["4d_band"] = frac(band(x) for x in g["cst"])
    out["5"] = [{k: x[k] for k in ("label", "coll", "iv", "mean_th", "sd_th", "slope_mean", "slope_var", "mean_sin",
                                     "sd_sin", "lost", "kx_rms")} for x in g["rz"] + g["rne"]]
    open(os.path.join(RES, "v13d_T4.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return out, groups


def l5(preds):
    """Operation-group decomposition of d at the BF16 M5 points (T1 predictions), averaged over the snapshots."""
    rows = {}
    for p in preds.values():
        s = p["spec"]
        if s.get("set") != "WP2" or s["prec"] != "bf16" or s.get("variant", "horner") != "horner" or s.get("cst"):
            continue
        c = cname(s)
        for r in p["d"]:
            if r["all"][1] <= 0:
                continue
            e = rows.setdefault(c, {g: [[], []] for g in d.GROUPS})
            for g in d.GROUPS:
                e[g][0].append(r[g][0] / r["all"][0])
                e[g][1].append(r[g][1] / r["all"][1])
            e.setdefault("sto_floor", []).append(r["sto"][1] / (6.5 * s["n"] * r["A"] ** 2))
            e.setdefault("all_over_sto", []).append(r["all"][1] / r["sto"][1])
            e.setdefault("dy_over_dx", []).append(r["all"][1] / r["all"][0])
    # registered criteria per point (sums over the snapshots)
    crit = {}
    for p in preds.values():
        s = p["spec"]
        if s.get("set") != "WP2" or s["prec"] != "bf16" or s.get("variant", "horner") != "horner" or s.get("cst"):
            continue
        c = cname(s)
        S = {g: sum(r[g][1] for r in p["d"]) for g in d.GROUPS}
        flo = sum(6.5 * s["n"] * r["A"] ** 2 for r in p["d"])
        e = crit.setdefault(c, {"a_sto": [], "a_eq": [], "b_eq": [], "b_ratio": [], "c_floor": [], "d_cst": [], "F6": []})
        e["F6"].append(S["all"] / S["sto"] < 0.5)
        e["a_sto"].append(S["sto"] / S["all"] >= 0.7)
        e["a_eq"].append((S["sum"] + S["div"] + S["u2"] + S["poly"]) / S["all"] < 0.05)
        e["b_eq"].append((S["sum"] + S["div"] + S["poly"]) / S["all"] >= 0.7)
        e["b_ratio"].append(10 <= S["all"] / S["sto"] <= 20)
        e["c_floor"].append(0.5 <= S["sto"] / flo <= 2)
        e["d_cst"].append(S["all_cst"] / S["all"] <= 0.1 if c in ("proj", "irb") else 0.8 <= S["all_cst"] / S["all"]
                          <= 1.25)
    out = {"criteria": {c: {k: frac(v) for k, v in e.items()} for c, e in crit.items()}}
    lines = ["| collision | comp | " + " | ".join(d.GROUPS) + " |", "|---|---|" + "---|" * len(d.GROUPS)]
    for c, e in sorted(rows.items()):
        out[c] = {}
        for ax, nm in ((0, "x"), (1, "y")):
            cells = []
            for g in d.GROUPS:
                a = np.array(e[g][ax])
                out[c][f"{g}_{nm}"] = [float(np.median(a)), float(a.min()), float(a.max())]
                cells.append(f"{np.median(a):.3g} ({a.min():.2g}-{a.max():.2g})")
            lines.append(f"| {c} | d_{nm} | " + " | ".join(cells) + " |")
        for k in ("sto_floor", "all_over_sto", "dy_over_dx"):
            a = np.array(e[k])
            out[c][k] = [float(np.median(a)), float(a.min()), float(a.max())]
    lines.append("")
    lines.append("| collision | d_y(STO) / 6.5 N A^2 | d_y(all) / d_y(STO) | d_y / d_x |")
    lines.append("|---|---|---|---|")
    for c in sorted(rows):
        o = out[c]
        lines.append(f"| {c} | " + " | ".join(f"{o[k][0]:.3g} ({o[k][1]:.3g}-{o[k][2]:.3g})"
                                             for k in ("sto_floor", "all_over_sto", "dy_over_dx")) + " |")
    open(os.path.join(RES, "v13d_L5.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return out


def figures(t1rows, t3rows, g4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mk = {"std": "o", "proj": "s", "irb": "^", "std/l4": "D"}
    # T1: theta vs kX per replica; measured vs predicted Var theta
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for c in mk:
        sub = [x for x in t1rows if x["coll"] == c and x["theta_pred"] >= TH_MIN]
        if not sub:
            continue
        ax[0].plot(np.concatenate([x["kx_T"] for x in sub]), np.concatenate([x["th_T"] for x in sub]), mk[c],
                   ms=2, alpha=0.4, label=c)
        ax[1].loglog([x["theta_pred_tot"] for x in sub], [x["theta_meas"] for x in sub], mk[c], ms=5, mfc="none",
                     label=c)
    lim = max(abs(np.nanmax(np.concatenate([x["th_T"] for x in t1rows]))), 1)
    ax[0].plot([-lim, lim], [-lim, lim], "k-", lw=0.6)
    ax[0].set_xlabel("k X(T) from the recorded mean flow (rad)")
    ax[0].set_ylabel("Fourier phase theta(T) (rad)")
    xs = np.array([1e-3, 10])
    ax[1].plot(xs, xs, "k-", lw=0.6)
    ax[1].plot(xs, 1.5 * xs, "k:", lw=0.6)
    ax[1].plot(xs, xs / 1.5, "k:", lw=0.6)
    ax[1].set_xlim(5e-3, 10)
    ax[1].set_ylim(5e-3, 10)
    ax[1].set_xlabel("predicted rms theta(T) from sampled d (rad)")
    ax[1].set_ylabel("measured rms theta(T) (rad)")
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_v13d_T1.png"), dpi=130)
    plt.close(fig)
    # T2: estimator, measured vs MC
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for c in mk:
        sub = [x for x in t1rows if x["coll"] == c]
        ax[0].errorbar([x["mc_mean"] for x in sub], [x["mean_sin"] for x in sub],
                       yerr=[3 * x["se_sin"] for x in sub], fmt=mk[c], ms=4, mfc="none", lw=0.6, label=c)
        ax[1].loglog([x["mc_sd"] for x in sub], [x["sd_sin"] for x in sub], mk[c], ms=5, mfc="none", label=c)
    ax[0].plot([-0.1, 1], [-0.1, 1], "k-", lw=0.6)
    ax[0].set_xlabel("MC mean beta_sin (sampled d, q)")
    ax[0].set_ylabel("measured mean beta_sin (+-3 se)")
    xs = np.array([3e-3, 3])
    ax[1].plot(xs, xs, "k-", lw=0.6)
    ax[1].plot(xs, 1.25 * xs, "k:", lw=0.6)
    ax[1].plot(xs, 0.8 * xs, "k:", lw=0.6)
    ax[1].set_xlabel("MC sd beta_sin")
    ax[1].set_ylabel("measured sd beta_sin")
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_v13d_T2.png"), dpi=130)
    plt.close(fig)
    # T3: out of sample
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    lm = {"U": "o", "N": "s", "om": "^", "fp16": "D"}
    for ln in lm:
        for c, col in (("std", "C0"), ("proj", "C3")):
            sub = [x for x in t3rows if x["line"] == ln and x["coll"] == c]
            ax.loglog([x["theta_pred"] for x in sub], [x["theta_meas"] for x in sub], lm[ln], color=col, mfc="none",
                      label=f"{ln} line, {c}")
    xs = np.array([1e-2, 5])
    ax.plot(xs, xs, "k-", lw=0.6)
    ax.plot(xs, 1.5 * xs, "k:", lw=0.6)
    ax.plot(xs, xs / 1.5, "k:", lw=0.6)
    ax.set_xlim(1.5e-2, 4)
    ax.set_ylim(1.5e-2, 4)
    ax.set_xlabel("registered prediction rms theta(T) (rad)")
    ax.set_ylabel("measured rms theta(T) (rad)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_v13d_T3.png"), dpi=130)
    plt.close(fig)
    # T4: theta per cell and intervention
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cells = sorted({x["label"] for x in g4["remove"]})
    for j, (tag, m) in enumerate((("base", "o"), ("remove", "v"), ("impose", "^"), ("linear", "s"), ("cst", "D"))):
        for c, col in (("std", "C0"), ("proj", "C3"), ("proj+cst", "C3")):
            if tag == "base":
                sub = [x["base"] for x in g4["remove"] if x["coll"] == c and x["base"]]
            else:
                sub = [x for x in g4[tag] if x["coll"] == c]
            if not sub:
                continue
            xpos = [cells.index(x["label"]) + 0.1 * (j - 2) for x in sub]
            ax.semilogy(xpos, [max(x["theta_meas"], 1e-3) for x in sub], m, color=col, mfc="none",
                        label=f"{tag}, {c}")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([c.replace("bf16 U 0.08 ", "") for c in cells], rotation=20, fontsize=8)
    ax.set_ylabel("rms theta(T) (rad)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_v13d_T4.png"), dpi=130)
    plt.close(fig)


def analyse(raw=os.path.join(d.vc.ROOT, "raw")):
    runs, preds = load(raw)
    summary = {}
    v1, t1rows = t1_t2(runs, preds)
    summary["T1_T2"] = v1
    v3, t3rows = t3(runs, preds)
    summary["T3"] = v3
    v4, g4 = t4_t5(runs, preds, t1rows)
    summary["T4_T5"] = v4
    summary["L5"] = l5(preds)
    json.dump(summary, open(os.path.join(RES, "v13d.json"), "w", encoding="utf-8"), indent=1, default=float)
    figures(t1rows, t3rows, g4)
    print(json.dumps(summary, indent=1, default=float)[:6000])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(d.vc.ROOT, "raw"))
    analyse(ap.parse_args().raw)

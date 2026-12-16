"""Figures of ``scripts/counterexamples.py`` from results/counterexamples_{A..F}.json -> results/fig_counterexamples_*."""
from __future__ import annotations

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OMS = (1.2, 1.5, 1.9)
COL = {"fp16": "#1f77b4", "bf16": "#d62728"}
MK = {"fp16": "o", "bf16": "s"}


def load(t):
    return json.load(open(os.path.join(RES, f"counterexamples_{t}.json")))


def save(fig, t):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, f"fig_counterexamples_{t}.{ext}"), dpi=150)
    plt.close(fig)


def err(v, lo, hi):
    return [[max(v - lo, 0)], [max(hi - v, 0)]]


def fig_A():
    d = load("A")
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    kn = np.geomspace(0.008, 1.2, 50)
    for ax, s in zip(axs, ("ftcs_d", "ftcs_a", "ftcs_w", "d1q3")):
        for p in d["points"]:
            if p["scheme"] != s or p["block"] != "AC" or not p["kappa_eff"] > 0:
                continue
            ls = {0.03: 0.35, 0.3: 0.65, 3.0: 1.0}[p["chi_t"]]
            ax.errorbar(p["kn"], p["kappa_eff"], yerr=err(p["kappa_eff"], *p["kappa_eff95"]), fmt=MK[p["prec"]],
                        color=COL[p["prec"]], alpha=ls, ms=4)
            if "kappa_pred" in p:
                ax.plot(p["kn"], np.mean(p["kappa_pred"]), "x", color="k", ms=4, alpha=ls)
        ax.plot(kn, 3.0 / (kn + 0.5) ** 2, "k--", lw=1, label="LBM D2Q9: 3 / (Kn + 1/2)^2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        pool = d.get("pooled", {}).get(s)
        ax.set_title(f"{s}" + (f": s = {pool['s']:.2f}" if pool else ""))
        ax.set_xlabel("Kn_Delta = 3 nu")
    axs[0].set_ylabel("kappa_eff = Var(beta) N chi / (1.5 eps)")
    axs[0].legend(fontsize=7)
    axs[-1].text(0.02, 0.02, "o fp16, s bf16; shade: chi 0.03 / 0.3 / 3; x = sampled-kick prediction",
                 transform=axs[-1].transAxes, fontsize=7)
    save(fig, "A")


def fig_B():
    d = load("B")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    ax = axs[0]
    schemes = ("ftcs_d", "ftcs_a", "ftcs_s6", "d1q3", "lbm_linear", "lbm_split", "lbm")  # ftcs_w: inconsistent, excluded
    for k, prec in enumerate(("fp16", "bf16")):
        for i, s in enumerate(schemes):
            r = d["B1"].get(f"{prec}|{s}")
            if not r or not r["chi50"] == r["chi50"]:
                continue
            ax.errorbar(i + 0.15 * (2 * k - 1), r["chi50"], yerr=err(r["chi50"], *r["run95"]), fmt=MK[prec],
                        color=COL[prec], label=prec if i == 0 else None)
    ax.set_xticks(range(len(schemes)))
    ax.set_xticklabels(schemes, rotation=30, fontsize=8)
    ax.set_ylabel("chi50 at omega = 1 (RtN, U = 0.01)")
    ax.legend()
    ax.set_title("(a) omega = 1: FTCS forms -> populations -> D2Q9")
    ax = axs[1]
    for g in d["groups"]:
        if g["flag"] != "ok" or g["scheme"] not in ("d1q3", "lbm_linear", "lbm") or g["om"] is None:
            continue
        mk = {"d1q3": "^", "lbm_linear": "v", "lbm": "o"}[g["scheme"]]
        ax.errorbar(g["kn"], g["chi50"], yerr=err(g["chi50"], *g["run95"]), fmt=mk, color=COL[g["prec"]],
                    mfc="none" if g["prec"] == "bf16" else None)
    for s, mk in (("d1q3", "^"), ("lbm_linear", "v"), ("lbm", "o")):
        ax.plot([], [], mk, color="k", label=s)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kn_Delta")
    ax.set_ylabel("chi50")
    ax.legend(fontsize=8)
    ax.set_title("(b) omega 1, 1.2, 1.5, 1.9 (filled fp16, open bf16)")
    save(fig, "B")


def fig_C():
    d = load("C")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for k, prec in enumerate(("fp16", "bf16")):
        ax = axs[k]
        M = np.array(d["rtn"][prec]["lnchi50"])
        for i, op in enumerate(OMS):
            ax.plot(OMS, np.exp(M[i]), "o-", label=f"omega+ = {op} (fixed nu)")
        for kk, om in enumerate(OMS):
            ax.plot(OMS, np.exp(M[:, kk]), "s--", alpha=0.5, label=f"omega- = {om} (vs omega+)")
        ax.set_yscale("log")
        ax.set_xlabel("omega- (solid) / omega+ (dashed)")
        ax.set_ylabel("chi50 (RtN)")
        ax.set_title(f"({'ab'[k]}) {prec}")
        ax.legend(fontsize=6)
    ax = axs[2]
    for p in d["sr"]:
        if "sd_pred" not in p:
            continue
        ax.errorbar(p["sd_pred"], p["sd"], yerr=err(p["sd"], *p["sd95"]), fmt=MK[p["prec"]], color=COL[p["prec"]],
                    ms=3 + 2 * OMS.index(p["om_m"]))
    lim = [min(p["sd"] for p in d["sr"]) * 0.7, max(p["sd"] for p in d["sr"]) * 1.4]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sd(beta) predicted (TRT kick model)")
    ax.set_ylabel("sd(beta) measured")
    kf = d.get("kappa_fit", {})
    ax.set_title("(c) SR: " + "; ".join(f"{k}: a+ {v['a_plus']:.2f}, b- {v['b_minus']:.2f}" for k, v in kf.items()),
                 fontsize=7)
    save(fig, "C")


def _chi50_vs_kn(ax, recs, label, color, mk, mfc=None, flags=None):
    """chi50 against Kn; bounds (flag != ok) are left out of the line and drawn as open markers."""
    xs, ys = [], []
    for om in OMS:
        r = recs.get(str(om))
        if r is None or not r == r:
            continue
        if flags and flags.get(str(om)) != "ok":
            ax.plot(1 / om - 0.5, r, mk, mfc="none", color="0.5", ms=7)
            continue
        xs.append(1 / om - 0.5)
        ys.append(r)
    if xs:
        ax.plot(xs, ys, mk + "-", color=color, label=label, mfc=mfc)


def fig_D():
    d = load("D")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for k, prec in enumerate(("fp16", "bf16")):
        ax = axs[k]
        for name, mk in (("column", "o"), ("2D axis", "s"), ("2D (1,1)", "^"), ("2D (1,2)", "v")):
            q = d["q"].get(f"{prec}|{name}")
            if q:
                _chi50_vs_kn(ax, q["chi50"], f"{name}: q = {q['q']['q']:.2f}", None, mk, flags=q.get("flags"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Kn_Delta")
        ax.set_ylabel("chi50 (RtN)")
        ax.legend(fontsize=7)
        ax.set_title(f"({'ab'[k]}) {prec}")
        nost = [nm for nm in ("2D axis", "2D (1,1)", "2D (1,2)") if f"{prec}|{nm}" in d["q"]
                and any(f == "<min" for f in d["q"][f"{prec}|{nm}"]["flags"].values())]
        if nost:
            ax.text(0.03, 0.03, "no stall for chi >= 0.1 at some omega: " + ", ".join(nost) +
                    "; open grey: bound", transform=ax.transAxes, fontsize=7)
    ax = axs[2]
    for p in d["sr"]:
        if "ratio_sd" not in p:
            continue
        x = p["om"] + (0.02 if p["prec"] == "bf16" else 0)
        mk = {"D1S": "o", "D2S": "s", "DOS": "^"}[p["block"]]
        ax.errorbar(x, p["ratio_sd"], yerr=err(p["ratio_sd"], p["sd95"][0] / p["sd_pred"], p["sd95"][1] / p["sd_pred"]),
                    fmt=mk, color=COL[p["prec"]])
    ax.axhspan(0.8, 1.25, color="0.9")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("omega")
    ax.set_ylabel("sd / sd_pred (o column, s 2D axis, ^ oblique)")
    ax.set_title("(c) SR")
    save(fig, "D")


def fig_E():
    d = load("E")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for k, prec in enumerate(("fp16", "bf16")):
        ax = axs[k]
        for case, mk in zip(("rest", "Ux1", "Ux10", "Uy1", "Uy10", "rho01", "rho10"), "osDv^<>"):
            q = d["q"].get(f"{prec}|{case}")
            if q:
                _chi50_vs_kn(ax, q["chi50"], f"{case}: q = {q['q']['q']:.2f}", None, mk, flags=q.get("flags"))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Kn_Delta")
        ax.set_ylabel("chi50 (RtN)")
        ax.legend(fontsize=6)
        ax.set_title(f"({'ab'[k]}) {prec}; open grey: bound (no crossing in the scan / grid edge)")
    ax = axs[2]
    cases = ("rest", "Ux1", "Ux10", "Uy1", "Uy10", "rho01", "rho10")
    for p in d["sr"]:
        i = cases.index(p["case"])
        ax.errorbar(i + (0.1 if p["prec"] == "bf16" else -0.1), p["kappa_eff"],
                    yerr=err(p["kappa_eff"], *p["kappa_eff95"]), fmt=MK[p["prec"]], color=COL[p["prec"]])
        if "kappa_pred" in p:
            ax.plot(i + (0.1 if p["prec"] == "bf16" else -0.1), np.mean(p["kappa_pred"]), "kx")
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(cases, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("kappa_eff (x = predicted)")
    ax.set_title("(c) SR at omega 1.5, chi 0.3")
    save(fig, "E")


def fig_F():
    d = load("F")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for k, prec in enumerate(("fp16", "bf16")):
        ax = axs[k]
        for key, r in d["ratio"].items():
            p, m, rr, om = key.split("|")
            if p != prec or not r["ratio"] == r["ratio"]:
                continue
            x = float(rr) * {"3": 0.85, "8": 1.0, "N/4": 1.18}[m]
            ax.errorbar(x, r["ratio"], yerr=err(r["ratio"], *r["r95"]), fmt={"3": "o", "8": "s", "N/4": "^"}[m],
                        color={"1.2": "C0", "1.5": "C1", "1.9": "C2"}[om])
        ax.axhspan(0.8, 1.25, color="0.9")
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("U2 / U1 (o m = 3, s m = 8, ^ m = N/4; colour omega 1.2 / 1.5 / 1.9)")
        ax.set_ylabel("chi50 two modes / single mode")
        ax.set_title(f"({'ab'[k]}) {prec}")
    save(fig, "F")


def figure(t):
    {"A": fig_A, "B": fig_B, "C": fig_C, "D": fig_D, "E": fig_E, "F": fig_F, "H": fig_H, "R": fig_R}[t]()


def fig_H():
    d = load("H")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    ax = axs[0]
    for p in d["points"]:
        if p["block"] not in ("H1", "H4") or p["scheme"] != "lbm":
            continue
        col = {"fp16": COL["fp16"], "bf16": COL["bf16"], "fp32": "k"}[p["prec"]]
        if p["fp_ok"] and p["c_1"] == p["c_1"]:
            ax.plot(p["om"], p["c_1"], "o", color=col, mfc="none", ms=4)
        if p["win_ok"] and p["c_w"] == p["c_w"]:
            ax.plot(p["om"], p["c_w"], "s", color=col, ms=4)
    om = np.linspace(0.55, 1.95, 50)
    ax.plot(om, 6.6 * om, "k:", lw=1, label="6.6 omega (proportional)")
    ax.plot(om, 0.6 + 6.6 * om, "k--", lw=1, label="0.6 + 6.6 omega (affine, kappa_post ~ 0.6)")
    ax.set_xlabel("omega")
    ax.set_ylabel("c = beta chi (s window, o first passage)")
    ax.legend(fontsize=7)
    ax.set_title("(a) RZ c(omega): fp16 blue, bf16 red, fp32 black")
    ax = axs[1]
    for r in d["H3"]:
        v = r["r1"] if r["r1"] == r["r1"] else r["rw"]
        if v == v:
            mk = "^" if r["form"] == "lbm_linear" else "v"
            ax.plot(r["rp"], v, mk, color=COL[r["prec"]])
    ax.plot([0.5, 1], [0.5, 1], "k-", lw=0.8)
    ax.axhline(1, color="0.7", lw=0.8)
    ax.set_xlabel("predicted c_form / c_horner")
    ax.set_ylabel("measured")
    ax.set_title("(b) equilibrium form under RZ (^ linear, v split)")
    ax = axs[2]
    for l in d["H2"]:
        ax.plot(l["kn"], l["c"], "o-", color=COL[l["prec"]], alpha=0.4 + 0.2 * (l["chi"] > 5),
                label=f"FTCS {l['prec']} chi {l['chi']:g}")
    kn = np.geomspace(0.01, 1, 30)
    ax.plot(kn, 0.6 + 6.6 / (kn + 0.5), "k--", label="LBM 0.6 + 6.6 omega")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kn_Delta")
    ax.set_ylabel("c")
    ax.legend(fontsize=6)
    ax.set_title("(c) FTCS d under RZ against the LBM")
    save(fig, "H")


def fig_R():
    d = load("R")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    ax = axs[0]
    for key, r in d["ratio"].items():
        prec, om, tf = key.split("|")
        if r["ratio"] != r["ratio"]:
            continue
        x = float(om) + (0.02 if tf == "ref" else -0.02)
        ax.errorbar(x, r["ratio"], yerr=err(r["ratio"], *r["r95"]), fmt="o" if tf == "rot" else "s",
                    color=COL[prec], mfc="none" if tf == "ref" else None)
    ax.axhspan(0.8, 1.25, color="0.9")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("omega (o rotated, open s reflected)")
    ax.set_ylabel("chi50 / chi50(column), RtN")
    ax.set_title("(a) RtN threshold")
    ax = axs[1]
    for key, r in d["paired"].items():
        prec, om, tf = key.split("|")
        x = float(om) + (0.02 if tf == "ref" else -0.02)
        ax.plot(x, r["median"], "o" if tf == "rot" else "s", color=COL[prec], mfc="none" if tf == "ref" else None)
        ax.plot(x, r["max"], "_", color=COL[prec], ms=12)
    ax.set_yscale("log")
    ax.set_xlabel("omega")
    ax.set_ylabel("paired |d beta|: median (marker), max (bar)")
    ax.set_title("(b) paired beta, same initial state")
    ax = axs[2]
    for r in d["sr_ratio"]:
        ax.plot(r["om"], r["ratio"], MK[r["prec"]], color=COL[r["prec"]])
        ax.plot(r["om"], r["pred"], "x", color="k")
    for r in d["rz"]:
        ax.plot(r["om"], r["c1"][1] / r["c1"][0], "^", color="C2")
    ax.axhspan(0.85, 1.18, color="0.9")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("omega")
    ax.set_ylabel("rotated / column")
    ax.set_title("(c) SR sd (o fp16, s bf16; x predicted), RZ c (^)")
    save(fig, "R")

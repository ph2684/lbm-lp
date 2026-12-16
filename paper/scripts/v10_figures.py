"""Figures 1-3 of the v10 manuscript, from committed result files.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v10_figures.py
        -> paper/fig_v10_sr.pdf, fig_v10_rz.pdf, fig_v10_rtn.pdf (+ .png)

LaTeX (MiKTeX) must be on PATH (text is typeset by LaTeX, as in the manuscript; style from figures.py).
Fig. 1: SR, measured against predicted sd(beta) for every registered point, and kappa against the relaxation rate.
Fig. 2: rounding toward zero, c against omega.  Fig. 3: RtN threshold chi* against Kn_Delta on N_x = 1.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

WIDTH = F.WIDTH
COL = F.COLOR
GREY = "#555555"


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def fin(x):
    return x is not None and x == x and not math.isinf(x)


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ Fig. 1 -------
def fig_sr():
    w2 = rj("results", "sr_law_wp2.json")
    A = rj("results", "counterexamples_A.json")
    C = rj("results", "counterexamples_C.json")
    Dd = rj("results", "counterexamples_D.json")
    E = rj("results", "counterexamples_E.json")
    Fm = rj("results", "counterexamples_F.json")
    pr = rj("results", "sr_law_wp3_predict.json")

    groups = [  # (label, marker, filled, list of (prec, sd_pred, sd))
        ("LBM, BGK", "o", False, [(p["prec"], p["sd_pred"], p["sd"]) for p in w2["points"]]),
        ("finite differences", "v", True,
         [(p["prec"], p["sd_pred"], p["sd"]) for p in A["points"] if p["scheme"] in ("ftcs_d", "ftcs_a")]),
        ("three-population", "^", True,
         [(p["prec"], p["sd_pred"], p["sd"]) for p in A["points"] if p["scheme"] == "d1q3"]),
        ("TRT", "D", True, [(p["prec"], p["sd_pred"], p["sd"]) for p in C["sr"]]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.45), constrained_layout=True)
    ax = axs[0]
    lo, hi = 3e-4, 2.0
    xx = np.array([lo, hi])
    ax.fill_between(xx, 0.8 * xx, 1.25 * xx, color=F.SHADE, lw=0, alpha=0.6)
    ax.plot(xx, xx, color="k", lw=0.6)
    for lab, mk, filled, pts in groups:
        for prec in ("fp16", "bf16"):
            q = [(a, b) for (pp, a, b) in pts if pp == prec and fin(a) and fin(b) and a > 0 and b > 0]
            if not q:
                continue
            a, b = np.array(q).T
            ax.scatter(a, b, s=7 if mk != "o" else 5, marker=mk, lw=0.4,
                       facecolors=COL[prec] if filled else "none", edgecolors=COL[prec], zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"predicted sd$(\hat\beta)$"); ax.set_ylabel(r"measured sd$(\hat\beta)$")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    panel(ax, "a")

    ax = axs[1]
    # BGK D2Q9: sampled kappa against omega (horner), and c omega^2
    kap = pr["kappa"]
    for prec in ("fp16", "bf16"):
        om = sorted({float(k.split("|")[1]) for k in kap if k.startswith(prec) and k.endswith("horner")})
        kv = [kap[f"{prec}|{o:g}|horner"] if f"{prec}|{o:g}|horner" in kap else kap[f"{prec}|{o}|horner"] for o in om]
        ax.plot(om, kv, "-", color=COL[prec], lw=0.8)
    oo = np.linspace(0.55, 2.0, 50)
    ax.plot(oo, pr["fits"]["fp16|horner"]["c_omega2"] * oo**2, ":", color="k", lw=0.6)
    # TRT: kappa_eff against omega_minus, one marker style, three omega_plus
    for prec in ("fp16", "bf16"):
        q = [(s["om_m"], s["kappa_eff"]) for s in C["sr"] if s["prec"] == prec]
        a, b = np.array(q).T
        ax.scatter(a, b, s=8, marker="D", lw=0.4, facecolors=COL[prec], edgecolors=COL[prec], zorder=3)
    # three-population scheme and finite differences at chi = 0.3, against 1/(Kn + 1/2)
    for scheme, mk in (("d1q3", "^"), ("ftcs_d", "v")):
        for prec in ("fp16", "bf16"):
            q = [(1 / (p["kn"] + 0.5), p["kappa_eff"]) for p in A["points"]
                 if p["scheme"] == scheme and p["prec"] == prec and p["block"] == "AC" and abs(p["chi"] - 0.3) < 0.02]
            if q:
                a, b = np.array(sorted(q)).T
                ax.scatter(a, b, s=8, marker=mk, lw=0.4, facecolors=COL[prec], edgecolors=COL[prec], zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0.55, 2.0); ax.set_ylim(0.2, 30)
    ax.set_xlabel(r"$\omega$, $\omega_-$, or $1/(\mathrm{Kn}_\Delta+\frac12)$")
    ax.set_ylabel(r"$\kappa$")
    panel(ax, "b")
    save(fig, "fig_v10_sr")


# ------------------------------------------------------------------------------------------------ Fig. 2 -------
def fig_rz():
    S = rj("results", "rz_scan.json")["fits"]
    H = rj("results", "counterexamples_H.json")
    ops = rj("results", "counterexamples_pred_H_ops.json")
    T = rj("results", "rz_theory.json")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.45), constrained_layout=True)
    cnt = np.array(sorted([(o["omega"], o["c_total"]) for o in ops if o["prec"] == "fp16"] +
                          [(t["omega"], t["c_total"]) for t in T if t["prec"] == "fp16" and t["omega"] > 1.5]))
    sh = [f for f in S if f["flow"] == "shear"]
    com = np.mean([f["c"] / f["omega"] for f in sh])
    oo = np.linspace(0.55, 2.0, 10)
    pts = []  # (omega, c, prec, marker, filled)
    for prec in ("fp16", "bf16"):
        pts += [(f["omega"], f["c"], prec, F.MARKER[prec], True) for f in S if f["flow"] == "shear" and f["prec"] == prec]
        pts += [(f["omega"] + 0.015, f["c"], prec, F.MARKER[prec], False) for f in S if f["flow"] == "tgv" and f["prec"] == prec]
        pts += [(c["om"], c["c"], prec, F.MARKER[prec], True) for c in H["comega"] if c["prec"] == prec]
    pts += [(c["om"], c["c"], "fp32", "^", True) for c in H["comega"] if c["prec"] == "fp32"]
    for ax, ratio, letter in ((axs[0], False, "a"), (axs[1], True, "b")):
        f = (lambda o, c: c / o) if ratio else (lambda o, c: c)
        ax.plot(cnt[:, 0], f(cnt[:, 0], cnt[:, 1]), "-", color="k", lw=0.7, zorder=2)
        ax.plot(oo, f(oo, com * oo), ":", color=GREY, lw=0.7)
        for o, c, prec, mk, filled in pts:
            ax.scatter([o], [f(o, c)], s=12, marker=mk, facecolors=COL[prec] if filled else "none",
                       edgecolors=COL[prec], lw=0.5, zorder=3)
        ax.set_xlim(0.55, 2.02)
        ax.set_xlabel(r"$\omega$")
        panel(ax, letter)
    q = [(1 / (kn + 0.5), c) for l in H["H2"] for kn, c in zip(l["kn"], l["c"])]
    a, b = np.array(q).T
    axs[0].scatter(a, b, s=10, marker="x", color="k", lw=0.6, zorder=3)
    axs[0].set_ylim(0, 15)
    axs[0].set_ylabel(r"$c=\hat\beta\chi$")
    axs[1].set_ylim(5.5, 9.5)
    axs[1].set_ylabel(r"$c/\omega$")
    save(fig, "fig_v10_rz")


# ------------------------------------------------------------------------------------------------ Fig. 3 -------
def fig_rtn():
    B2 = rj("results", "counterexamples_B.json")["B2"]
    rule = rj("results", "short_tests_t2.json")["rule"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True, constrained_layout=True)
    style = {"lbm": ("o", True, "-"), "lbm_linear": ("s", False, "--"), "d1q3": ("^", False, ":")}
    floor = math.exp(-2.0)
    for ax, prec, letter in ((axs[0], "fp16", "a"), (axs[1], "bf16", "b")):
        for key, (mk, filled, ls) in style.items():
            ch = B2[f"{prec}|{key}"]["chi50"]
            om = np.array(sorted(float(o) for o in ch))
            kn = 1 / om - 0.5
            v = np.array([ch[f"{o:.1f}"] for o in om])
            kn_p = np.where(kn > 0, kn, 0.5)  # omega = 1 sits at Kn = 1/2
            bound = np.isclose(v, floor)
            ax.plot(kn_p, v, ls, color=COL[prec], lw=0.7)
            ax.scatter(kn_p[~bound], v[~bound], s=14, marker=mk, facecolors=COL[prec] if filled else "white",
                       edgecolors=COL[prec], lw=0.6, zorder=3)
            for x, y in zip(kn_p[bound], v[bound]):
                ax.annotate("", xy=(x, y * 0.7), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=0.6,
                                                                                   color=COL[prec]))
        r = [x for x in rule if x["prec"] == prec][0]
        f = [(x["kn"], x["ftcs50"]) for x in r["per_kn"] if fin(x["ftcs50"])]
        a, b = np.array(f).T
        ax.plot(a, b, "-", color="k", lw=0.8)
        ax.scatter(a, b, s=10, marker="x", color="k", lw=0.6, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.007, 0.7); ax.set_ylim(0.08, 4)
        ax.set_xlabel(r"$\mathrm{Kn}_\Delta$")
        panel(ax, letter)
    axs[0].set_ylabel(r"$\chi^\ast$")
    save(fig, "fig_v10_rtn")


if __name__ == "__main__":
    fig_sr(); fig_rz(); fig_rtn()
    print("ok")

"""Figures 1-3 of the v11 manuscript, from committed result files.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v11_figures.py
        -> paper/fig_v11_kappa.pdf, fig_v11_rz.pdf, fig_v11_law.pdf (+ .png)

LaTeX (MiKTeX) must be on PATH (style from figures.py).  Markers: standard collision filled circle, moment space
open square, projected filled triangle; colour gives the format (figures.COLOR).
Fig. 1: SR kick variance kappa against omega (BGK) and omega_- (TRT), results/v11_K1.json, K3 medians.
Fig. 2: rounding toward zero, c against omega for the three collisions (K1) and FP32 on 18 rates (K6).
Fig. 3: SR law, measured against predicted sd (WP2, K1, K4) and the powered mean test (K5).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

WIDTH = F.WIDTH
COL = F.COLOR
STY = {"std": dict(marker="o", fill=True), "mrt": dict(marker="s", fill=False), "proj": dict(marker="^", fill=True)}


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def pts(ax, x, y, coll, prec, ms=3.2, **kw):
    s = STY[coll]
    ax.plot(x, y, ls="none", marker=s["marker"], ms=ms, mew=0.7, color=COL[prec],
            mfc=COL[prec] if s["fill"] else "white", **kw)


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def fig_kappa():
    d = rj("results", "v11_K1.json")
    num = rj("paper", "data", "v11_numbers.json")
    keq, kst = num["keqmed"], num["kstmed"]
    sr = d["sr"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True, sharey=True)
    ax = axs[0]
    om = np.linspace(0.55, 2.0, 100)
    ax.plot(om, keq * om**2 + kst, color="k", lw=0.6, ls="--")
    for c in ("std", "mrt", "proj"):
        for prec in ("fp16", "bf16"):
            q = [x for x in sr if x["coll"] == c and x["prec"] == prec and x["om_m"] is None]
            pts(ax, [x["om"] * (1.0 if prec == "fp16" else 1.015) for x in q], [x["kappa_eff"] for x in q], c, prec, ms=2.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\kappa$")
    ax.set_xlim(0.5, 2.05)
    panel(ax, "a")
    ax = axs[1]
    for c in ("std", "mrt", "proj"):
        for prec in ("fp16", "bf16"):
            q = [x for x in sr if x["coll"] == c and x["prec"] == prec and x["om_m"] is not None]
            off = {1.2: -0.03, 1.5: 0.0, 1.9: 0.03}
            pts(ax, [x["om_m"] + off[round(x["om"], 1)] for x in q], [x["kappa_eff"] for x in q], c, prec, ms=2.6)
    ax.set_xlabel(r"$\omega_-$")
    ax.set_xlim(1.05, 2.05)
    panel(ax, "b")
    save(fig, "fig_v11_kappa")


def fig_rz():
    d = rj("results", "v11_K1.json")
    k6 = rj("results", "v11_K6.json")
    num = rj("paper", "data", "v11_numbers.json")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True)
    ax = axs[0]
    for c in ("std", "mrt", "proj"):
        for prec in ("fp32", "fp16", "bf16"):
            q = [x for x in d["rz"] if x["coll"] == c and x["prec"] == prec]
            off = {"fp32": -0.03, "fp16": 0.0, "bf16": 0.03}[prec]
            pts(ax, [x["om"] + off for x in q], [x["c1"] for x in q], c, prec, ms=2.8)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$c$")
    panel(ax, "a")
    ax = axs[1]
    a = k6["a"]
    om = np.array([x["om"] for x in a])
    c1 = np.array([x["c1"] for x in a])
    kp = np.array([x["kappa_post"] for x in a])
    B = 0.5 * sum(num["B"])
    xx = np.linspace(0.5, 2.0, 10)
    ax.plot(xx, B * xx, color="k", lw=0.6, ls="--")
    pts(ax, om, c1, "std", "fp32", ms=2.8)
    ax.plot(om, c1 - kp, ls="none", marker="o", ms=2.8, mew=0.7, color=COL["fp32"], mfc="white")
    ax.set_xlabel(r"$\omega$")
    ax.set_xlim(0.5, 2.0)
    ax.set_ylim(0, 15)
    panel(ax, "b")
    save(fig, "fig_v11_rz")


def fig_law():
    w2 = rj("results", "sr_law_wp2.json")["points"]
    k1 = rj("results", "v11_K1.json")["sr"]
    k4 = rj("results", "v11_K4.json")["rows"]
    k5 = rj("results", "v11_K5.json")["a"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True)
    ax = axs[0]
    lo, hi = 5e-4, 3.0
    xx = np.array([lo, hi])
    ax.fill_between(xx, 0.8 * xx, 1.25 * xx, color=F.SHADE, lw=0, alpha=0.6)
    ax.plot(xx, xx, color="k", lw=0.5)
    for prec in ("fp16", "bf16"):
        q = [x for x in w2 if x["prec"] == prec and x["sd"] == x["sd"]]
        ok = [x for x in q if x["nan"] <= 0.1 * x["reps"]]
        bad = [x for x in q if x["nan"] > 0.1 * x["reps"]]
        ax.plot([x["sd_pred"] for x in ok], [x["sd"] for x in ok], ls="none", marker="o", ms=2.4, mew=0.6,
                color=COL[prec], mfc="white")
        ax.plot([x["sd_pred"] for x in bad], [x["sd"] for x in bad], ls="none", marker="x", ms=3.2, mew=0.7,
                color=COL[prec])
        for c in ("mrt", "proj"):
            r = [x for x in k1 if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["sd_pred"] for x in r], [x["sd"] for x in r], c, prec, ms=2.4)
        r = [x for x in k4 if x["prec"] == prec]
        ax.plot([x["sd_pred2d"] for x in r], [x["sd"] for x in r], ls="none", marker="D", ms=2.6, mew=0.6,
                color=COL[prec], mfc=COL[prec])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"predicted sd$(\hat\beta)$")
    ax.set_ylabel(r"sd$(\hat\beta)$")
    panel(ax, "a")
    ax = axs[1]
    g, gse = k5["g"], k5["g_se"]
    ax.axhspan(g - 1.96 * gse, g + 1.96 * gse, color=F.SHADE, lw=0, alpha=0.6)
    ax.axhline(1.0, color="k", lw=0.5)
    ax.axhline(0.0, color="k", lw=0.5, ls=":")
    for x in k5["rows"]:
        y = x["mean"] / x["bias_pred"]
        e = 1.96 * x["se"] / x["bias_pred"]
        ax.errorbar(x["bias_pred"], y, yerr=e, fmt="o", ms=2.6, mew=0.6, lw=0.6, color=COL[x["prec"]],
                    mfc=COL[x["prec"]])
    ax.set_xscale("log")
    ax.set_xlabel(r"predicted $\langle\hat\beta\rangle=V/2$")
    ax.set_ylabel(r"$\langle\hat\beta\rangle/(V/2)$")
    ax.set_ylim(-1.5, 3.5)
    panel(ax, "b")
    save(fig, "fig_v11_law")


if __name__ == "__main__":
    fig_kappa()
    fig_rz()
    fig_law()

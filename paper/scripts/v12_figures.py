"""Figures 1-3 of the v12 manuscript, from committed result files.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v12_figures.py
        -> paper/fig_v12_sr.pdf, fig_v12_rz.pdf, fig_v12_law.pdf (+ .png)

LaTeX (MiKTeX) must be on PATH (style from figures.py).  Markers: standard collision filled circle, projected open
triangle; colour gives the format (figures.COLOR).  BGK only.
Fig. 1: one SR step against omega: (a) rms change of the total momentum (results/v12_momentum.json), (b) sampled kick
        variance on the shear wave (kappa_pred of results/v11_K1.json).
Fig. 2: rounding toward zero, c against omega after the TwoSum fix (results/v12_rz_twosum.json).
Fig. 3: SR, measured against predicted sd(beta_hat): registered design (results/sr_law_wp2.json) and the standard and
        projected collisions of results/v11_K1.json.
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
STY = {"std": dict(marker="o", fill=True), "proj": dict(marker="^", fill=False)}
OFF = {"fp32": 0.985, "fp16": 1.0, "bf16": 1.015}


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def pts(ax, x, y, coll, prec, ms=3.0):
    s = STY[coll]
    ax.plot(np.asarray(x) * OFF[prec], y, ls="none", marker=s["marker"], ms=ms, mew=0.7, color=COL[prec],
            mfc=COL[prec] if s["fill"] else "white")


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def guide(ax, x, y, p):
    """Dashed power law x^p through the geometric mean of y / x^p."""
    a = float(np.exp(np.mean(np.log(np.asarray(y) / np.asarray(x) ** p))))
    xx = np.linspace(0.55, 2.0, 50)
    ax.plot(xx, a * xx**p, color="k", lw=0.6, ls="--")


def fig_sr():
    mo = rj("results", "v12_momentum.json")["rows"]
    k1 = [x for x in rj("results", "v11_K1.json")["sr"] if x["om_m"] is None]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.05), constrained_layout=True)
    ax = axs[0]
    s = [x for x in mo if x["coll"] == "std" and x["om"] >= 1.0]
    guide(ax, [x["om"] for x in s], [x["rms_dJ"] for x in s], 1)
    for c in ("std", "proj"):
        for prec in ("fp16", "bf16"):
            q = [x for x in mo if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [x["rms_dJ"] for x in q], c, prec)
    ax.set_yscale("log")
    ax.set_yticks([0.3, 0.5, 1, 2, 4])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["0.3", "0.5", "1", "2", "4"])
    ax.set_ylim(0.28, 5)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"rms $\Delta J/\epsilon_{\mathsf u}$")
    ax.set_xlim(0.5, 2.05)
    panel(ax, "a")
    ax = axs[1]
    kp = lambda x: float(np.mean(x["kappa_pred"]))
    s = [x for x in k1 if x["coll"] == "std"]
    guide(ax, [x["om"] for x in s], [kp(x) for x in s], 2)
    for c in ("std", "proj"):
        for prec in ("fp16", "bf16"):
            q = [x for x in k1 if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [kp(x) for x in q], c, prec, ms=2.6)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\kappa$")
    ax.set_xlim(0.5, 2.05)
    panel(ax, "b")
    save(fig, "fig_v12_sr")


def fig_rz():
    rows = rj("results", "v12_rz_twosum.json")["rows"]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9), constrained_layout=True)
    for c in ("std", "proj"):
        for prec in ("fp32", "fp16", "bf16"):
            q = [x for x in rows if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [x["c_v12"] for x in q], c, prec)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$c$")
    ax.set_xlim(0.5, 2.05)
    save(fig, "fig_v12_rz")


def fig_law():
    w2 = rj("results", "sr_law_wp2.json")["points"]
    k1 = [x for x in rj("results", "v11_K1.json")["sr"] if x["om_m"] is None]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), constrained_layout=True)
    lo, hi = 5e-4, 3.0
    xx = np.array([lo, hi])
    ax.fill_between(xx, 0.8 * xx, 1.25 * xx, color=F.SHADE, lw=0, alpha=0.6)
    ax.plot(xx, xx, color="k", lw=0.5)
    dom = lambda x: x["omega"] >= 1.69 and x["chi0"] <= 0.1
    for prec in ("fp16", "bf16"):
        q = [x for x in w2 if x["prec"] == prec and x["sd"] == x["sd"]]
        ok = [x for x in q if not dom(x)]
        bad = [x for x in q if dom(x)]
        ax.plot([x["sd_pred"] for x in ok], [x["sd"] for x in ok], ls="none", marker="o", ms=2.4, mew=0.6,
                color=COL[prec], mfc="white")
        ax.plot([x["sd_pred"] for x in bad], [x["sd"] for x in bad], ls="none", marker="x", ms=3.2, mew=0.7,
                color=COL[prec])
        r = [x for x in k1 if x["coll"] == "proj" and x["prec"] == prec]
        ax.plot([x["sd_pred"] for x in r], [x["sd"] for x in r], ls="none", marker="^", ms=2.6, mew=0.6,
                color=COL[prec], mfc=COL[prec])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"predicted sd$(\hat\beta)$")
    ax.set_ylabel(r"sd$(\hat\beta)$")
    save(fig, "fig_v12_law")


if __name__ == "__main__":
    fig_sr()
    fig_rz()
    fig_law()

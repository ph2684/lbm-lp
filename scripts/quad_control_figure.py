"""Figure for notes/quad-control.md from results/quad_control.json and results/lineq_crossover.json.

    uv run --with matplotlib python scripts/quad_control_figure.py   # -> results/fig_quad_control.{pdf,png}
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theory_fit import fit, model  # noqa: E402

Q = [r for r in json.load(open("results/quad_control.json")) if r["set"] in ("S60", "EXT")]
L = [{**r, "eq": "linear"} for r in json.load(open("results/lineq_crossover.json"))
     if r["linear"] and r["set"] in ("S60", "EXT")]
R = Q + L
STY = {"full": ("o", "#0072B2", "none", "full"), "linear": ("s", "#D55E00", None, "linear"),
       "exact": ("^", "#009E73", None, "(A) exact $Q$"), "only": ("x", "0.45", None, "(B) only $Q$ rounded")}


def k(r):
    return (r["prec"], r["n"], round(r["omega"], 9), r["U"])


plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
xs = np.geomspace(0.6, 400, 300)
for a, prec in zip(ax[:2], ("fp16", "bf16")):
    for eq in ("full", "linear", "exact", "only"):
        mk, c, mfc, lab = STY[eq]
        rows = [r for r in R if r["prec"] == prec and r["eq"] == eq]
        x = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rows])
        b = np.array([r["beta"] for r in rows])
        a.semilogx(x, b, mk, color=c, ms=3.0, mfc=mfc or c, mew=0.7, alpha=0.8, label=lab)
        if b.min() < -0.5:
            f = fit(x, b)
            a.semilogx(xs, model(np.log(xs), math.log(f["x0"]), f["p"]), color=c, lw=0.7)
    a.set_xlim(0.6, 400)
    a.set_ylim(-1.08, 0.12)
    a.set_xlabel(r"$\chi/\sqrt{\nu}$")
    a.set_title(f"({'ab'[prec == 'bf16']}) {prec}", fontsize=8, loc="left")
ax[0].set_ylabel(r"$\beta$ ($\lambda_{64}t\in[0.2,1]$)")
ax[1].set_yticklabels([])
ax[0].legend(fontsize=6, loc="center right", framealpha=0.9, edgecolor="none")
# (c) paired shifts per configuration: (A) - full against linear - full
a = ax[2]
F = {k(r): r for r in R if r["eq"] == "full"}
for prec, c in (("fp16", "#0072B2"), ("bf16", "#D55E00")):
    pts = []
    for r in R:
        if r["eq"] != "exact" or r["prec"] != prec:
            continue
        lin = next((s for s in L if k(s) == k(r)), None)
        if lin is None:
            continue
        pts.append((lin["beta"] - F[k(r)]["beta"], r["beta"] - F[k(r)]["beta"]))
    p = np.array(pts)
    a.plot(p[:, 0], p[:, 1], "o", color=c, ms=3.0, mfc="none", mew=0.7, label=prec)
a.plot([-1, 0.1], [-1, 0.1], ":", color="0.5", lw=0.6)
a.axhline(0, color="0.5", lw=0.6)
a.set_xlim(-1, 0.1)
a.set_ylim(-1, 0.1)
a.set_xlabel(r"$\beta_{\rm lin}-\beta_{\rm full}$")
a.set_ylabel(r"$\beta_{A}-\beta_{\rm full}$", labelpad=1)
a.set_title("(c) paired shifts", fontsize=8, loc="left")
a.legend(fontsize=6, loc="upper left", framealpha=0.9, edgecolor="none")
fig.tight_layout(pad=0.4, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(f"results/fig_quad_control.{ext}", dpi=200)

"""Figure for the decomposition and the BGK fixed-omega scans (results/quad_control.json, quad_decomp_fit.json).

    uv run --with matplotlib python scripts/quad_decomp_figure.py   # -> results/fig_quad_decomp.{pdf,png}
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

J = json.load(open("results/quad_decomp_fit.json"))
Q = json.load(open("results/quad_control.json"))
EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
STY = {"full": ("#0072B2", "-", "full"), "exact": ("#009E73", "-", "(A) exact $Q$"), "linear": ("#D55E00", "-", "linear")}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
EQ = ("full", "C", "exact", "E", "AE", "linear")
NAME = {"full": "full", "C": "C", "exact": "A", "E": "E", "AE": "A+E", "linear": "lin."}
for prec, lab, dx, col in (("fp16", "S60 + EXT", -0.12, "#0072B2"), ("bf16", "S60 + BX + EXT", 0.12, "#D55E00")):
    fs = [J["fits"][f"{prec} {lab} {eq}"] for eq in EQ]
    x = np.arange(len(EQ)) + dx
    y = [f["x0h"] for f in fs]
    lo = [y[i] - np.percentile(f["bx0h"], 16) for i, f in enumerate(fs)]
    hi = [np.percentile(f["bx0h"], 84) - y[i] for i, f in enumerate(fs)]
    ax[0].errorbar(x, y, yerr=[lo, hi], fmt="o", color=col, ms=3.5, capsize=2, lw=0.8, label=prec)
    q = [f["q"] for f in fs]
    ax[1].errorbar(x, q, yerr=[[q[i] - f["q_ci"][0] for i, f in enumerate(fs)],
                               [f["q_ci"][1] - q[i] for i, f in enumerate(fs)]],
                   fmt="s", color=col, ms=3.5, capsize=2, lw=0.8, label=prec)
for a in ax[:2]:
    a.set_xticks(range(len(EQ)))
    a.set_xticklabels([NAME[e] for e in EQ])
    a.legend(fontsize=6, loc="upper left", framealpha=0.9, edgecolor="none")
ax[0].set_yscale("log")
ax[0].set_ylabel(r"threshold $X_0(1/2)$ of $\chi/\sqrt{\nu}$")
ax[0].set_title("(a) threshold (bootstrap 16-84 %)", fontsize=8, loc="left")
ax[1].axhline(0.5, color="0.6", lw=0.6, ls=":")
ax[1].set_ylabel(r"$q$ (95 % LR)")
ax[1].set_title(r"(b) exponent $q$ of $\chi^*\propto\nu^q$", fontsize=8, loc="left")
a = ax[2]
for om, mk in ((1.5, "o"), (1.9, "^")):
    for eq in ("full", "exact", "linear"):
        rr = sorted([r for r in Q if r["set"] == "BGK" and r["prec"] == "bf16" and abs(r["omega"] - om) < 1e-6
                     and r["eq"] == eq], key=lambda r: r["n"])
        x = [r["nu"] * 4 * math.sin(math.pi / r["n"]) ** 2 / EPS["bf16"] for r in rr]
        a.semilogx(x, [r["beta"] for r in rr], mk + STY[eq][1], color=STY[eq][0], ms=3, mfc="none", mew=0.7,
                   lw=0.6, label=STY[eq][2] + r", $\omega$ = " + f"{om}")
a.set_xlabel(r"$\chi_h$ (BGK, fixed $\omega$, N scan)")
a.set_ylim(-1.25, 0.15)
a.set_title(r"(c) bf16, BGK at fixed $\omega$", fontsize=8, loc="left")
a.legend(fontsize=5.2, loc="upper left", framealpha=0.9, edgecolor="none", ncol=1)
fig.tight_layout(pad=0.4, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(f"results/fig_quad_decomp.{ext}", dpi=200)

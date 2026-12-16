"""Figure for notes/lineq-crossover.md from results/lineq_crossover.json.

    uv run --with matplotlib python scripts/lineq_crossover_figure.py   # -> results/fig_lineq_crossover.{pdf,png}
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
from lineq_crossover import FTCS  # noqa: E402
from theory_fit import fit, model  # noqa: E402

R = [r for r in json.load(open("results/lineq_crossover.json")) if r["set"] in ("S60", "EXT")]
COL = {"fp16": "#0072B2", "bf16": "#D55E00"}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
panels = [(ax[0], lambda r: r["chi"] / math.sqrt(r["nu"]), r"$\chi/\sqrt{\nu}$", (0.6, 400),
           r"(a) against $\chi/\sqrt{\nu}$"),
          (ax[1], lambda r: r["chi"], r"$\chi=\nu|k|^2/\epsilon_u$", (0.2, 120), r"(b) against $\chi$")]
for a, xf, xl, xr, title in panels:
    xs = np.geomspace(*xr, 300)
    for prec in ("fp16", "bf16"):
        for lin, mk in ((False, "o"), (True, "s")):
            rows = [r for r in R if r["prec"] == prec and r["linear"] == lin]
            x = np.array([xf(r) for r in rows])
            b = np.array([r["beta"] for r in rows])
            f = fit(x, b)
            lab = f"{prec}, {'linear' if lin else 'full'} eq."
            a.semilogx(x, b, mk, color=COL[prec], ms=3.2, mfc=COL[prec] if lin else "none", mew=0.7,
                       alpha=0.85, label=lab)
            a.semilogx(xs, model(np.log(xs), math.log(f["x0"]), f["p"]), "--" if lin else "-", color=COL[prec],
                       lw=0.7)
    a.set_xlim(*xr)
    a.set_xlabel(xl)
    a.set_title(title, fontsize=8, loc="left")
ax[1].axvspan(*FTCS, color="0.85", lw=0, zorder=0)
ax[1].text(math.sqrt(FTCS[0] * FTCS[1]), -0.3, "FTCS\n$\\chi^*$", ha="center", fontsize=6.5, color="0.35")
# (c) fixed-chi N scans (U = 0.01): beta against nu
a = ax[2]
for prec, chi, mk in (("fp16", 1.0, "o"), ("fp16", 1.5, "s"), ("fp16", 2.0, "^"), ("bf16", 1.5, "s"), ("bf16", 2.0, "^")):
    for lin in (False, True):
        rows = sorted([r for r in R if r["prec"] == prec and r["linear"] == lin and r["U"] == 0.01
                       and abs(r["chi"] - chi) < 1e-6], key=lambda r: r["nu"])
        a.semilogx([r["nu"] for r in rows], [r["beta"] for r in rows], mk + ("--" if lin else ":"), color=COL[prec],
                   ms=3.0, mfc=COL[prec] if lin else "none", mew=0.7, lw=0.6,
                   label=f"{prec} $\\chi$ = {chi:g}" if lin else None)
a.set_xlabel(r"$\nu$ (filled: linear, open: full)")
a.set_title(r"(c) fixed $\chi$, N scans", fontsize=8, loc="left")
a.legend(fontsize=5.8, loc="lower left", framealpha=0.9, edgecolor="none")
ax[0].set_ylabel(r"$\beta$ ($\lambda_{64}t\in[0.2,1]$)")
ax[0].set_ylim(-1.08, 0.12)
ax[0].legend(fontsize=6.3, loc="lower right", framealpha=0.9, edgecolor="none")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"results/fig_lineq_crossover.{ext}", dpi=200)
print("results/fig_lineq_crossover.{pdf,png}")

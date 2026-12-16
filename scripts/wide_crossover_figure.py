"""Figure for notes/wide-crossover.md from results/wide_crossover.json and the committed bf16 rows.

    uv run --no-project --with numpy --with matplotlib python scripts/wide_crossover_figure.py
                                                                    # -> results/fig_wide_crossover.{pdf,png}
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

R = json.load(open("results/wide_crossover.json"))
F = json.load(open("results/wide_crossover_fit.json"))
pts = [p for p in json.load(open("results/second_var.json"))["points"]
       if p["prec"] == "bf16" and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
COL = {"fp16": "#0072B2", "wide": "#009E73", "bf16": "#D55E00"}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))

# (a) the 60 shear configurations against chi / sqrt(nu)
a = ax[0]
S = {w: [r for r in R if r["set"] == "S60" and r["wide"] == w] for w in (False, True)}
groups = [("fp16", S[False], "o", "fp16"), ("wide", S[True], "x", "wide fp16"),
          ("bf16", pts, "s", "bf16 (record)")]
xs = np.geomspace(0.7, 70, 300)
for c, rows, mk, lab in groups:
    x = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rows])
    b = np.array([r["beta"] for r in rows])
    f = fit(x, b)
    a.semilogx(x, b, mk, color=COL[c], ms=3.5, mfc="none" if mk == "o" else COL[c], mew=0.8,
               label=f"{lab}, $X_0$ = {f['x0']:.2f}")
    a.semilogx(xs, model(np.log(xs), math.log(f["x0"]), f["p"]), "-", color=COL[c], lw=0.7)
a.set_xlabel(r"$\chi/\sqrt{\nu}$")
a.set_ylabel(r"$\beta$ ($\lambda_{64}t\in[0.2,1]$)")
a.set_ylim(-1.08, 0.12)
a.legend(fontsize=6.5, loc="lower right", framealpha=0.9, edgecolor="none")
a.set_title("(a) 60 shear configurations", fontsize=8, loc="left")

# (b) paired beta: wide against fp16, same initial state and seed
a = ax[1]
for s, mk, lab in (("T1", "o", "Table I set (33)"), ("S60", "^", "60-configuration set (48)")):
    w = {(r["n"], round(r["nu"], 12), r.get("U")): r for r in R if r["set"] == s and r["wide"]}
    rows = [(r, w[(r["n"], round(r["nu"], 12), r.get("U"))]) for r in R if r["set"] == s and not r["wide"]]
    b16 = np.array([r["beta"] for r, _ in rows])
    bw = np.array([q["beta"] for _, q in rows])
    a.plot(b16, bw, mk, color=COL["wide"] if s == "S60" else COL["fp16"], ms=3.5, mfc="none", mew=0.8, label=lab)
a.plot([-1.05, 0.05], [-1.05, 0.05], "-", color="0.5", lw=0.5)
t1, s60 = F["sets"]["T1"], F["sets"]["S60"]
a.text(-1.0, -0.12, "$X_0$ fp16 / wide / bf16\n"
       f"Table I: {t1['fp16 (record)']['X0']:.2f} / {t1['wide fp16']['X0']:.2f} / {t1['wide fp16']['X0_bf16']:.2f}\n"
       f"60 shear: {s60['fp16 (rerun, 16 reps)']['X0']:.2f} / {s60['wide fp16']['X0']:.2f} / "
       f"{s60['wide fp16']['X0_bf16']:.2f}", fontsize=6.5, va="top")
a.set_xlabel(r"$\beta$, fp16")
a.set_ylabel(r"$\beta$, wide fp16")
a.set_xlim(-1.05, 0.05)
a.set_ylim(-1.05, 0.05)
a.legend(fontsize=6.5, loc="lower right", framealpha=0.9, edgecolor="none")
a.set_title("(b) paired runs (16 replicas each)", fontsize=8, loc="left")

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"results/fig_wide_crossover.{ext}", dpi=200)
print("results/fig_wide_crossover.{pdf,png}")

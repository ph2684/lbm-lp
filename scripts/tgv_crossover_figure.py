"""Figure for notes/tgv-crossover.md: TGV scan and the 60 shear configurations against chi/sqrt(nu).

    uv run --no-project --with numpy --with matplotlib python scripts/tgv_crossover_figure.py
                                                                    # -> results/fig_tgv_crossover.{pdf,png}

(a, b) beta against X = chi/sqrt(nu) per format: shear (grey), regular TGV rows coloured by omega, irregular
TGV rows (over-decay up, growth or lost replicas down) clipped to the frame; fits of Eq. (4) to shear, and the
plateau fit to the regular TGV rows.  (c) Where the TGV is irregular: (X, sigma) per format.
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
from theory_fit import model  # noqa: E402
from tgv_crossover import shear60  # noqa: E402

F = json.load(open("results/tgv_crossover_fit.json"))
R = F["rows"]
S = shear60()
YLO, YHI = -1.08, 0.5

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
xs = np.geomspace(0.05, 40, 300)
for a, prec in zip(ax[:2], ("fp16", "bf16")):
    f = F["formats"][prec]
    sh = [p for p in S if p["prec"] == prec]
    a.semilogx([p["chi"] / math.sqrt(p["nu"]) for p in sh], [p["beta"] for p in sh], "s", color="0.6", ms=2.8,
               mfc="none", mew=0.6, label="shear (60 set)")
    reg = [r for r in R if r["prec"] == prec and r["cls"] == "regular"]
    sc = a.scatter([r["X"] for r in reg], [r["beta"] for r in reg], c=[r["omega"] for r in reg], cmap="viridis",
                   vmin=1.0, vmax=2.0, s=10, edgecolors="none", label="TGV, regular", zorder=3)
    for cls, mk, y in (("over", "^", YHI - 0.04), ("growth", "v", YLO + 0.03)):
        rr = [r for r in R if r["prec"] == prec and r["cls"] == cls]
        a.plot([r["X"] for r in rr], [min(max(r["beta"] if r["beta"] is not None else YLO, YLO + 0.03), YHI - 0.04)
                                      for r in rr], mk, color="#CC3311", ms=3, mfc="none", mew=0.6,
               label=f"TGV, {cls}")
    s6, fl = f["shear 60"], f["TGV"]["floor"]
    a.plot(xs, model(np.log(xs), math.log(s6["X0"]), s6["p"]), "--", color="0.4", lw=0.7,
           label=f"shear, $X_0$ = {s6['X0']:.2f}")
    a.plot(xs, fl["b_inf"] * model(np.log(xs), math.log(fl["x0"]), fl["p"]), "-", color="k", lw=0.8,
           label="TGV plateau fit")
    a.axhline(0, color="0.85", lw=0.5, zorder=0)
    a.set_xlabel(r"$\chi/\sqrt{\nu}$")
    a.set_ylim(YLO, YHI)
    a.set_title(rf"({'ab'[prec == 'bf16']}) {prec}, TGV $\beta_\infty$ = {-fl['b_inf']:.2f}"
                + (" (grid cap)" if fl["b_inf"] >= 1.2 - 1e-9 else ""), fontsize=8, loc="left")
ax[0].set_ylabel(r"$\beta$ ($\lambda_{64}t\in[0.2,1]$)")
h, lab = ax[1].get_legend_handles_labels()
h0, lab0 = ax[0].get_legend_handles_labels()
fig.legend(h[:4] + [h0[4], h[4], h[5]], lab[:4] + [f"fp16 {lab0[4]}", f"bf16 {lab[4]}", lab[5]],
           fontsize=6, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.45, -0.13))
cb = fig.colorbar(sc, ax=ax[1], pad=0.02, fraction=0.05)
cb.set_label(r"$\omega$", labelpad=1)
a = ax[2]
for prec, mk in (("fp16", "o"), ("bf16", "s")):
    for cls, col in (("regular", "0.6"), ("over", "#CC3311"), ("growth", "#882255")):
        rr = [r for r in R if r["prec"] == prec and r["cls"] == cls]
        a.loglog([r["X"] for r in rr], [r["sigma"] for r in rr], mk, color=col, ms=3,
                 mfc=col if prec == "bf16" else "none", mew=0.6,
                 label=f"{prec} {cls}" if rr else None)
a.set_xlabel(r"$\chi/\sqrt{\nu}$")
a.set_ylabel(r"$\sigma=2-\omega$")
a.set_title("(c) TGV branch", fontsize=8, loc="left")
a.legend(fontsize=5, loc="lower right", framealpha=0.9, edgecolor="none")
fig.tight_layout(w_pad=0.6)
fig.savefig("results/fig_tgv_crossover.pdf", bbox_inches="tight")
fig.savefig("results/fig_tgv_crossover.png", dpi=200, bbox_inches="tight")
print("results/fig_tgv_crossover.{pdf,png}")

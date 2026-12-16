"""Figure for notes/lock-cause.md from results/lock_cause.json.

    uv run --no-project --with matplotlib python scripts/lock_cause_figure.py      # -> results/fig_lock_cause.{pdf,png}
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = json.load(open("results/lock_cause.json"))
by = {(r["prec"], r["omega"], r["variant"], r["U"]): r for r in R}
UQ = {"fp16": 4 / 9 * 2.0**-11, "bf16": 4 / 9 * 2.0**-8}
USUB = 2.0**-14
COL = {"fp16": "#0072B2", "bf16": "#D55E00"}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))

# (a) lock amplitude against the initial amplitude
a = ax[0]
for prec, om, v, mk, lab in (("fp16", 1.5, "base", "o-", "fp16, $\\omega$ = 1.5"),
                             ("fp16", 1.8, "base", "s-", "fp16, $\\omega$ = 1.8"),
                             ("fp16", 1.5, "wide", "o--", "fp16, no subnormals, $\\omega$ = 1.5"),
                             ("bf16", 1.5, "base", "o-", "bf16, $\\omega$ = 1.5"),
                             ("bf16", 1.9, "base", "s-", "bf16, $\\omega$ = 1.9")):
    rows = sorted((k[3], r["u_lock_med"]) for k, r in by.items() if k[:3] == (prec, om, v) and r["u_lock_med"])
    U, u = zip(*rows)
    a.loglog(U, u, mk, color=COL[prec], ms=3.5, lw=0.9, mfc="none" if v == "wide" else COL[prec], label=lab)
a.axhline(USUB, color=COL["fp16"], lw=0.5, ls=":")
a.text(6e-4, USUB * 1.12, "$2^{-14}$ (fp16 subnormal $u$)", color=COL["fp16"], fontsize=6.5)
for p in UQ:
    a.axhline(UQ[p], color=COL[p], lw=0.5, ls="-.")
    a.text(1.1e-2, UQ[p] * 1.15, f"$U_q = (4/9)\\epsilon_u$ ({p})", color=COL[p], fontsize=6.5)
a.set_xlabel("initial amplitude $U_0$")
a.set_ylabel("amplitude at lock onset $u_{lock}$")
a.set_ylim(1e-6, 3e-2)
a.legend(fontsize=6, loc="upper left", framealpha=0.9, edgecolor="none")
a.set_title("(a) lock amplitude (median of 16 replicas)", fontsize=8, loc="left")

# (b) bf16 omega = 1.5, U0 = 0.01: beta, g, u^2-term fraction, mass offset per half e-fold
a = ax[1]
r = by[("bf16", 1.5, "base", 0.01)]
e = [0.5 * i + 0.25 for i in range(len(r["bins"]))]
bt = [b["beta"] for b in r["bins"]]
g = [(b["gP"] ** 2 + b["gQ"] ** 2) ** 0.5 for b in r["bins"]]
q = [b["q_frac"] for b in r["bins"]]
d = [b["drho"] for b in r["bins"]]
a.plot(e, [-x for x in bt], "-", color="0.2", label="$-\\beta$ (1 = locked)")
a.plot(e, [x / 3 for x in g], "-", color=COL["bf16"], label="$g$ / 3 (ulp)")
a.plot(e, q, "-", color=COL["fp16"], label="fraction of $f_{eq}$ changed by $u^2$ terms")
a.plot(e, [x / 3 for x in d], "--", color="0.5", label="mass offset / 3 (crest diagonals)")
lin = by[("bf16", 1.5, "lin@2", 0.01)]
a.axvline(r["onset_med"], color="0.2", lw=0.5, ls=":")
a.text(r["onset_med"] - 0.15, 0.93,  f"onset {r['onset_med']:.1f}\n(lin@2: {lin['onset_med']:.1f})", fontsize=6.5, ha="right")
a.set_xlabel("e-folds $\\lambda t$")
a.set_ylim(-0.05, 1.1)
a.legend(fontsize=6, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08))
a.set_title("(b) bf16, $\\omega$ = 1.5, N = 16, $U_0$ = 0.01", fontsize=8, loc="left")

fig.tight_layout()
fig.savefig("results/fig_lock_cause.pdf")
fig.savefig("results/fig_lock_cause.png", dpi=200)
print("results/fig_lock_cause.{pdf,png}")

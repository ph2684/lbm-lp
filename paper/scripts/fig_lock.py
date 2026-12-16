"""Fig. 3 of the revised article: the transient and the format-set amplitude at the onset of stagnation.

    uv run --no-project --with matplotlib --with numpy python paper/scripts/fig_lock.py

Reads results/mechanism_fit.md (ten-e-fold runs, J1) and results/lock_cause.md (onset and lock amplitude
against the initial amplitude, base runs) and writes paper/fig_lock.pdf.
(a) beta per e-fold for the ten-e-fold runs above the threshold chi*/sqrt(nu) of their format.
(b) measured lock amplitude u_lock against the initial amplitude U0, with (4/9) eps_u of each format and
    2^-14 (FP16 subnormal velocities).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
import figures as F  # noqa: E402  (rcParams, colors)
from appendix_tables import md_tables  # noqa: E402

plt, COLOR, INK, WIDTH = F.plt, F.COLOR, F.INK, F.WIDTH
EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
THRESHOLD = {"fp16": 3.53, "bf16": 5.15}  # chi*/sqrt(nu), shear design points at U = 1e-2 (paper/data/v8_numbers.md)


def main():
    T = md_tables("mechanism_fit.md")
    J = T[[k for k in T if k.startswith("J1. Ten e-folds")][0]][1:]
    L = md_tables("lock_cause.md")
    K = [c for c in L[[k for k in L if k.startswith("Lock amplitude")][0]][1:] if c[3] in ("base", "wide")]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 5.0), constrained_layout=True)
    for c in J:
        x = float(c[3])
        if x < THRESHOLD[c[0]]:
            continue
        b = [min(max(float(v), -1.45), 0.25) for v in c[4].split()]
        ax.plot(range(1, len(b) + 1), b, color=COLOR[c[0]], lw=0.8, alpha=0.85,
                marker=F.MARKER[c[0]], ms=2.5, mew=0)
    ax.axhline(0, color=INK, lw=0.5)
    ax.axhline(-1, color=INK, lw=0.5, ls=":")
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(-1.5, 0.75)
    ax.set_xlabel(r"$\lambda t$")
    ax.set_ylabel(r"$\beta$ per unit of $\lambda t$")
    ax.text(0.03, 0.08, r"(a) $\chi\ge\chi^\ast$ of the format", transform=ax.transAxes)
    h = [F.Line2D([], [], color=COLOR[f], marker=F.MARKER[f], ms=3, lw=0.8) for f in ("fp16", "bf16")]
    ax.legend(h, ["FP16", "BF16"], loc="upper right", ncol=2, borderaxespad=0.3)

    for c in K:
        f = c[0]
        mk = F.MARKER[f] if c[1] == "1.5" else ("^" if f == "bf16" else "D")
        bx.plot(float(c[4]), float(c[7]), marker=mk, ls="", ms=4, mfc="white" if c[3] == "wide" else COLOR[f],
                mec=COLOR[f] if c[3] == "wide" else INK, mew=0.8 if c[3] == "wide" else 0.5)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(4e-4, 2.5e-1)
    bx.set_ylim(1.5e-6, 6e-2)
    for f, ls in (("fp16", "--"), ("bf16", "-.")):
        bx.axhline(4 / 9 * EPS[f], color=COLOR[f], lw=0.8, ls=ls)
    bx.axhline(2.0**-14, color=COLOR["fp16"], lw=0.8, ls=":")
    bx.text(0.24, 4 / 9 * EPS["bf16"] * 1.15, r"$\frac49\epsilon_{\mathsf u}$ BF16", fontsize=8, ha="right")
    bx.text(0.24, 4 / 9 * EPS["fp16"] * 1.15, r"$\frac49\epsilon_{\mathsf u}$ FP16", fontsize=8, ha="right")
    bx.text(0.24, 2.0**-14 * 1.15, r"$2^{-14}$", fontsize=8, ha="right")
    bx.set_xlabel(r"initial amplitude $U_0$")
    bx.set_ylabel(r"amplitude at onset")
    bx.text(0.97, 0.05, "(b)", transform=bx.transAxes, ha="right")
    h = [F.Line2D([], [], marker="o", ls="", mfc=COLOR["fp16"], mec=INK, mew=0.5, ms=4),
         F.Line2D([], [], marker="s", ls="", mfc=COLOR["bf16"], mec=INK, mew=0.5, ms=4),
         F.Line2D([], [], marker="^", ls="", mfc=COLOR["bf16"], mec=INK, mew=0.5, ms=4),
         F.Line2D([], [], marker="D", ls="", mfc=COLOR["fp16"], mec=INK, mew=0.5, ms=4),
         F.Line2D([], [], marker="o", ls="", mfc="white", mec=COLOR["fp16"], mew=0.8, ms=4),
         F.Line2D([], [], marker="D", ls="", mfc="white", mec=COLOR["fp16"], mew=0.8, ms=4)]
    bx.legend(h, [r"FP16, $\omega=1.5$", r"BF16, $\omega=1.5$", r"BF16, $\omega=1.9$", r"FP16, $\omega=1.8$",
                  r"FP16$^{\mathrm{w}}$, $\omega=1.5$", r"FP16$^{\mathrm{w}}$, $\omega=1.8$"], loc="upper left",
              ncol=2, borderaxespad=0.3, fontsize=7)
    fig.savefig(os.path.join(ROOT, "paper", "fig_lock.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()

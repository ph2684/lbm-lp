"""Figure of the RZ scan: signed decay-rate error vs chi for RNE, SR and RZ, and c(omega).

    uv run --no-project --with matplotlib --with numpy python scripts/rz_figure.py results

Reads ``results/rz_scan.json`` and ``results/rz_theory.json``; writes ``results/fig_rz_scan.{pdf,png}``.
LaTeX must be on PATH (Computer Modern, as in the paper figures).  One APS column, 9 pt.

(a) |beta_1| vs chi = nu |k|^2 / eps_u; open markers beta > 0 (over-decay), filled beta < 0 (stall);
    color = rounding, marker = flow and format; lines: c / chi with the fitted c at omega = 1.5 and 1.99.
(b) c = beta_1 chi of the RZ runs vs omega (mean and range over N, flow, format), the per-operation
    accounting (rz_theory) and the ideal count kappa_0 (1 + 23 omega / 2) with kappa_0 = ln 2.
"""

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

WIDTH = 3.375
FS = 9
INK = "black"
COLOR = {"rne": "#08306b", "sr": "#999999", "rz": "#d55e00"}
LABEL = {"rne": "RNE", "sr": "SR", "rz": "RZ"}
MARK = {("shear", "fp16"): "o", ("shear", "bf16"): "s", ("tgv", "fp16"): "^", ("tgv", "bf16"): "D"}

plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS - 1, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5, "lines.linewidth": 0.8, "pdf.fonttype": 42,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.top": True, "ytick.minor.right": True, "legend.frameon": False, "legend.handlelength": 1.5,
    "legend.columnspacing": 0.8, "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
})


def main(d):
    scan = json.load(open(f"{d}/rz_scan.json", encoding="utf-8"))
    theory = json.load(open(f"{d}/rz_theory.json", encoding="utf-8"))
    runs = [r for r in scan["runs"] if r["group"] in ("S", "T")]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 5.4), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.45, 1]})
    for r in runs:
        b = r["beta_1"]["mean"]
        if b is None or b == 0:
            continue
        col = COLOR[r["rounding"]]
        pos = b > 0
        ax.plot(r["chi"], abs(b), marker=MARK[(r["flow"], r["prec"])], ls="", ms=3.6,
                mfc="white" if pos else col, mec=col, mew=0.7, zorder={"rne": 4, "sr": 3, "rz": 5}[r["rounding"]])
    fits = {(q["omega"]): q["c"] for q in scan["fits"] if q["flow"] == "all"}
    chi = np.logspace(-3.6, 2.2, 200)
    for om, ls in ((1.5, ":"), (1.99, "--")):
        ax.plot(chi, fits[om] / chi, color=INK, lw=0.8, ls=ls, zorder=2)
    ax.axhline(1.0, color=INK, lw=0.5, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** -3.6, 10 ** 2.2)
    ax.set_ylim(1e-5, 1e5)
    ax.set_xlabel(r"$\chi=\nu|\mathbf{k}|^2/\epsilon_{\mathsf{u}}$")
    ax.set_ylabel(r"$|\beta|$")
    h = [Line2D([], [], marker="o", ls="", mfc=COLOR[k], mec=COLOR[k], ms=4) for k in ("rne", "sr", "rz")]
    lab = [LABEL[k] for k in ("rne", "sr", "rz")]
    h += [Line2D([], [], marker=MARK[k], ls="", mfc="none", mec=INK, mew=0.7, ms=4) for k in MARK]
    lab += ["shear FP16", "shear BF16", "TGV FP16", "TGV BF16"]
    h += [Line2D([], [], color=INK, ls=":"), Line2D([], [], color=INK, ls="--")]
    lab += [rf"${fits[1.5]:.1f}/\chi$", rf"${fits[1.99]:.1f}/\chi$"]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.7, ms=4),
          Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=4)]
    lab += [r"$\beta>0$", r"$\beta<0$"]
    ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, borderaxespad=0.2, handletextpad=0.3)
    ax.text(0.97, 0.95, r"(a)", transform=ax.transAxes, ha="right", va="top")

    oms = sorted({r["omega"] for r in runs})
    cs = [[r["beta_1"]["mean"] * r["chi"] for r in runs if r["rounding"] == "rz" and r["omega"] == om] for om in oms]
    bx.errorbar(oms, [np.mean(c) for c in cs], yerr=[[np.mean(c) - min(c) for c in cs], [max(c) - np.mean(c)
                for c in cs]], fmt="o", ms=3.6, color=COLOR["rz"], mfc="white", mew=0.7, capsize=2, lw=0.7,
                label="scan (range)")
    for prec, mk in (("fp16", "x"), ("bf16", "+")):
        t = [r for r in theory if r["prec"] == prec]
        bx.plot([r["omega"] for r in t], [r["c_sum"] for r in t], ls="", marker=mk, ms=4.5, color=INK, mew=0.7,
                label=f"accounting, {prec.upper()}")
    om = np.linspace(1.45, 2.0, 50)
    bx.plot(om, math.log(2) * (1 + 11.5 * om), color=INK, ls="--", lw=0.8, label=r"$\ln 2\,(1+23\omega/2)$")
    bx.set_xlabel(r"$\omega$")
    bx.set_ylabel(r"$c=\beta\chi$")
    bx.set_xlim(1.45, 2.02)
    bx.legend(loc="upper left", borderaxespad=0.3)
    bx.text(0.97, 0.08, r"(b)", transform=bx.transAxes, ha="right", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(f"{d}/fig_rz_scan.{ext}", dpi=200, metadata={"Title": "Signed decay-rate error under three roundings"}
                    if ext == "pdf" else None)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")

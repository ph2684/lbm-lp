"""Figures 2-3 and Table I of the v8 manuscript.

    uv run python paper/scripts/v8_figures.py

Reads the committed records (results/lineq_crossover.json, results/tgv_crossover.json, results/second_var.json,
results/theory_runs.jsonl) and the bootstrap of paper/scripts/v8_numbers.py (paper/data/v8_numbers.json), and writes

* paper/fig_lineq_tgv.pdf  (a) shear wave, full against linear equilibrium; (b) TGV against the shear law
* paper/fig_trt.pdf        (a) stress fluctuation against (2 sigma)^-1/2; (b) TRT thresholds, full and linear
* paper/tab_fits.tex       Table I, crossover fits with the configuration bootstrap

LaTeX (MiKTeX) must be on PATH; the style is that of figures.py.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import figures as F  # noqa: E402

plt, COLOR, INK, WIDTH, Line2D = F.plt, F.COLOR, F.INK, F.WIDTH, F.Line2D
MARK = {"fp16": "o", "bf16": "s"}
FMT = {"fp16": r"\fpsixteen", "bf16": r"\bfsixteen"}


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def boot():
    return json.load(open(os.path.join(HERE, "..", "data", "v8_numbers.json"), encoding="utf-8"))


def crossover(x, x0, p, b=1.0):
    return -b / (1.0 + (x / x0) ** p)


def classify(r):
    if r["beta"] is None or r["finite"] < r["reps"] or r["late"] is None:
        return "growth"
    if r["beta"] < -1 or r["late"] < -1:
        return "growth"
    if r["beta"] > 0.02 and (r["beta"] > 3 * r["se"] or r["beta"] > 0.1):
        return "over"
    return "regular"


def fig_lineq_tgv(B):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 5.2), constrained_layout=True)
    lo, hi = -1.15, 0.3
    rows = [r for r in rj("lineq_crossover.json") if r["set"] in ("S60", "EXT") and r["U"] == 0.01]
    ax.axvspan(B["ftcs"]["lo"], B["ftcs"]["hi"], color="0.88", lw=0, zorder=0)
    for r in rows:
        f = r["prec"]
        y = min(max(r["beta"], lo + 0.03), hi - 0.03)
        if r["linear"]:
            ax.plot(r["chi"], y, marker=MARK[f], ls="", ms=3.4, mfc="white", mec=COLOR[f], mew=0.8, zorder=4)
        else:
            ax.plot(r["chi"], y, marker=MARK[f], ls="", ms=3.4, mfc=COLOR[f], mec=INK, mew=0.5, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 120)
    ax.set_ylim(lo, hi)
    ax.axhline(0, color=INK, lw=0.5)
    ax.axhline(-1, color=INK, lw=0.5, ls=":")
    ax.set_xlabel(r"$\chi$")
    ax.set_ylabel(r"$\beta$")
    ax.text(0.97, 0.93, "(a) shear wave", transform=ax.transAxes, va="top", ha="right")
    h = [Line2D([], [], marker=MARK[f], ls="", mfc=COLOR[f], mec=INK, mew=0.5, ms=4) for f in ("fp16", "bf16")]
    h += [Line2D([], [], marker=MARK[f], ls="", mfc="white", mec=COLOR[f], mew=0.8, ms=4) for f in ("fp16", "bf16")]
    ax.legend(h, ["FP16, full", "BF16, full", "FP16, linear", "BF16, linear"], loc="center right", ncol=1,
              borderaxespad=0.3)

    lo, hi = -1.25, 0.45
    for r in rj("tgv_crossover.json"):
        f = r["prec"]
        x = r["chi"] / math.sqrt(r["nu"])
        c = classify(r)
        if c == "regular":
            bx.plot(x, r["beta"], marker=MARK[f], ls="", ms=3.4, mfc=COLOR[f], mec=INK, mew=0.5, zorder=5)
        else:
            y = -1.2 if r["beta"] is None else min(max(r["beta"], lo + 0.05), hi - 0.05)
            bx.plot(x, y, marker="x", ls="", ms=3.6, color=COLOR[f], mew=0.9, zorder=4)
    fits = {(r["set"], r["prec"]): r for r in B["crossover"]}
    x = np.logspace(-1, 2, 300)
    for f in ("fp16", "bf16"):
        t = fits[("TGV regular", f)]
        bx.plot(x, crossover(x, t["X0_pl"], t["p_pl"], t["b_inf"]), color=COLOR[f], lw=1.0, zorder=3)
        s = fits[("shear S60, full", f)]
        bx.plot(x, crossover(x, s["X0"], s["p"]), color=COLOR[f], lw=0.6, ls="--", zorder=3)
    bx.set_xscale("log")
    bx.set_xlim(0.2, 40)
    bx.set_ylim(lo, hi)
    bx.axhline(0, color=INK, lw=0.5)
    bx.axhline(-1, color=INK, lw=0.5, ls=":")
    bx.set_xlabel(r"$\chi/\sqrt\nu$")
    bx.set_ylabel(r"$\beta$")
    bx.text(0.03, 0.93, "(b) TGV", transform=bx.transAxes, va="top")
    h = [Line2D([], [], marker=MARK[f], ls="", mfc=COLOR[f], mec=INK, mew=0.5, ms=4) for f in ("fp16", "bf16")]
    h += [Line2D([], [], marker="x", ls="", color=INK, mew=0.9, ms=4),
          Line2D([], [], color=INK, lw=0.6, ls="--")]
    bx.legend(h, ["FP16", "BF16", "too fast or growth", "shear fit"], loc="center right",
              bbox_to_anchor=(1.0, 0.32), borderaxespad=0.3)
    fig.savefig(os.path.join(ROOT, "paper", "fig_lineq_tgv.pdf"))
    plt.close(fig)


def fig_trt(B):
    from theory_runs import load
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 5.0), constrained_layout=True)
    for r in load().values():
        if r["block"] != "base":
            continue
        f = r["prec"]
        stall = r["beta"] <= -0.5
        ax.plot(1 / math.sqrt(2 * r["sigma"]), r["gP"], marker=MARK[f], ls="", ms=3.4,
                mfc="white" if stall else COLOR[f], mec=COLOR[f] if stall else INK, mew=0.6, zorder=5)
    d = np.logspace(-0.2, 1.4, 50)
    ax.plot(d, d, color=INK, lw=1.0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.65, 13)
    ax.set_ylim(0.05, 30)
    ax.set_xlabel(r"$[2(2-\omega)]^{-1/2}$")
    ax.set_ylabel(r"$g_\Pi$ (ulp)")
    ax.text(0.03, 0.93, "(a)", transform=ax.transAxes, va="top")
    h = [Line2D([], [], marker=MARK[f], ls="", mfc=COLOR[f], mec=INK, mew=0.6, ms=4) for f in ("fp16", "bf16")]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4)]
    ax.legend(h, ["FP16", "BF16", r"$\beta\le-1/2$"], loc="lower right", borderaxespad=0.3)

    style = {("full", 1.5): "-", ("full", 1.9): "-.", ("linear", 1.5): "--"}
    for (eq, om), ls in style.items():
        for f in ("bf16", "fp16"):
            s = sorted((r for r in B["trt"] if r["eq"] == eq and r["omega"] == om and r["prec"] == f),
                       key=lambda r: r["sigma_m"])
            if not s or (f, om) == ("fp16", 1.9):
                continue
            xs = np.array([r["sigma_m"] for r in s]) * (1.06 if eq == "linear" else 1.0)
            ys = np.array([r["chi_star"] for r in s])
            yerr = np.array([[y - r["b68"][0] for y, r in zip(ys, s)], [r["b68"][1] - y for y, r in zip(ys, s)]])
            bx.errorbar(xs, ys, yerr=np.clip(yerr, 0, None), color=COLOR[f], ls=ls, lw=1.0, marker=MARK[f], ms=4,
                        mfc="white" if eq == "linear" else COLOR[f], mec=COLOR[f] if eq == "linear" else INK,
                        mew=0.7, capsize=1.5, elinewidth=0.6)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(0.015, 1.4)
    bx.set_ylim(0.12, 4)
    bx.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    bx.set_xticks([0.02, 0.1, 0.5, 1], ["0.02", "0.1", "0.5", "1"])
    bx.yaxis.set_minor_formatter(F.matplotlib.ticker.NullFormatter())
    bx.xaxis.set_minor_formatter(F.matplotlib.ticker.NullFormatter())
    bx.set_xlabel(r"$\hat\sigma_m$")
    bx.set_ylabel(r"$\chi^\ast$")
    bx.text(0.03, 0.93, "(b)", transform=bx.transAxes, va="top")
    h = [Line2D([], [], color=INK, ls="-", lw=1.0), Line2D([], [], color=INK, ls="-.", lw=1.0),
         Line2D([], [], color=INK, ls="--", lw=1.0, marker="o", mfc="white", mec=INK, ms=4)]
    bx.legend(h, [r"full, $\omega=1.5$", r"full, $\omega=1.9$", r"linear, $\omega=1.5$"], loc="lower right",
              borderaxespad=0.3)
    fig.savefig(os.path.join(ROOT, "paper", "fig_trt.pdf"))
    plt.close(fig)


def tab_fits(B):
    def iv(a, d=2):
        return f"{a[0]:.{d}f}--{a[1]:.{d}f}"

    def num(x):
        return f"{x:.1f}" if x >= 10 else f"{x:.2f}"

    def fmt(p):
        return r"\fpsixteen{}" if p == "fp16" else r"\bfsixteen{}"

    L = ["% Generated by paper/scripts/v8_figures.py from paper/data/v8_numbers.json. Do not edit.",
         r"\begin{table*}",
         r"\caption{\label{tab:fits}Fits of Eq.~\eqref{eq:crossover} per format, with 95\% intervals from a bootstrap "
         r"over design points $(N,\nu)$. Shear, the design points with $0.3\le\chi\le3$ at $U=10^{-2}$; the row marked "
         r"all $U$ adds eight further amplitudes ($U/\uro$ up to 82) at three \fpsixteen{} design points. "
         r"Shear $+$ scans, the same with the fixed-$\chi$ scans up to $\chi=100$ (\fpsixteen) and $30$ (\bfsixteen) at "
         r"$U=10^{-2}$, run with the full and the linear equilibrium from the same initial states and seeds. TGV, the "
         r"rows selected as in Sec.~\ref{sec:tgv}. $q$, profiled exponent of $\nu$, and rms at that $q$; "
         r"$\chi^\ast/\sqrt\nu$ and $r$, fit at $q=1/2$; for the TGV, $x_0$ and $r$ of the plateau form "
         r"$\beta=-b_\infty/[1+(x/x_0)^r]$, where $x_0$ is not a threshold, and $q$ from Eq.~\eqref{eq:crossover}. "
         r"$n_+$, rows with $\beta>0$, which Eq.~\eqref{eq:crossover} cannot represent.}",
         r"\begin{ruledtabular}",
         r"\begin{tabular}{lllcrrcccccc}",
         r"flow & equilibrium & rows & format & points & $n_+$ & $q$ & 95\% & rms & $\chi^\ast/\sqrt\nu$ or $x_0$ (95\%) "
         r"& $r$ & $b_\infty$ (95\%) \\",
         r"\hline"]
    lab = {"shear S60, full": ("shear", r"$U=10^{-2}$"), "shear S60 all U, full": ("shear", "all $U$"),
           "shear S60+EXT, full vs linear": ("shear", r"$+$ scans"), "TGV regular": ("TGV", "selected")}
    for r in B["crossover"]:
        flow, rows = lab[r["set"]]
        if flow == "TGV":
            x0 = f"${num(r['X0_pl'])}$ ({iv(r['X0pl95'])})"
            p, binf = f"${r['p_pl']:.1f}$", f"${r['b_inf']:.2f}$ ({iv(r['binf95'])})"
        else:
            x0 = f"${num(r['X0'])}$ ({iv(r['X095'], 1 if r['X0'] >= 10 else 2)})"
            p, binf = f"${r['p']:.1f}$", "1"
        L.append(f"{flow} & full & {rows} & {fmt(r['prec'])} & {r['points']} & {r['npos']} & ${r['q']:.2f}$ & "
                 f"{iv(r['q95'])} & ${r['rms_q']:.3f}$ & {x0} & {p} & {binf} " + "\\\\")
        if "linear" in r:
            q = r["linear"]
            L.append(f"shear & linear & {rows} & {fmt(r['prec'])} & {r['points']} & {q['npos']} & ${q['q']:.2f}$ & "
                     f"{iv(q['q95'])} & ${q['rms_q']:.3f}$ & ${num(q['X0'])}$ ({iv(q['X095'], 1 if q['X0'] >= 10 else 2)})"
                     f" & ${q['p']:.1f}$ & 1 " + "\\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    open(os.path.join(ROOT, "paper", "tab_fits.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    B = boot()
    tab_fits(B)
    fig_lineq_tgv(B)
    fig_trt(B)


if __name__ == "__main__":
    main()

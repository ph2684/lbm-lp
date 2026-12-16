"""Figures 1-5 and Table I of the v9 manuscript.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v9_figures.py

Reads the design points of scripts/kinetic_collapse.load() and the committed records results/{ftcs_gap,
q_pin_fit,omega_one,quad_decomp_fit,kinetic_collapse,kinetic_prereg}.json and results/kinetic_adaptive.jsonl,
and paper/data/v9_numbers.json (run v9_numbers.py first).  Writes

* paper/fig_v9_phase.pdf   Fig. 1, outcomes in the (omega, chi) plane with the LBM law and the heat-equation threshold
* paper/fig_v9_qpin.pdf    Fig. 2, beta against chi/sqrt(nu) for omega > 1 and omega < 1
* paper/fig_v9_sigma.pdf   Fig. 3, beta(omega) at fixed chi (exploratory) and the registered jumps
* paper/fig_v9_dither.pdf  Fig. 4, attribution of the dither, the split variant through omega = 1, the kick split
* paper/fig_v9_safe.pdf    Fig. 5, largest decaying wavelength against nu, LBM and finite differences
* paper/tab_v9_fits.tex    Table I

LaTeX (MiKTeX) must be on PATH; the style is that of figures.py.
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import figures as F  # noqa: E402
import kinetic_collapse as KC  # noqa: E402
import v9_numbers as V  # noqa: E402

plt, COLOR, INK, WIDTH = F.plt, F.COLOR, F.INK, F.WIDTH
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib import cm  # noqa: E402

EPS = V.EPS
PRECS = ("fp16", "bf16")
NAME = {"fp16": "FP16", "bf16": "BF16"}
TNAME = {"fp16": r"\fpsixteen{}", "bf16": r"\bfsixteen{}"}
OUT = os.path.join(ROOT, "paper")
N9 = json.load(open(os.path.join(OUT, "data", "v9_numbers.json")))
CMAP = plt.get_cmap("Purples")
NORM = Normalize(vmin=0.0, vmax=1.0)  # colour = -beta, 0 (correct decay) light, 1 (complete stall) dark


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def nu_of(om):
    return (1 / np.asarray(om) - 0.5) / 3


def X0(p, key="ge1"):
    return N9["fits_" + p][key]["X0"]


def pexp(p):
    return N9["fits_" + p]["ge1"]["p"]


def crossover(x, x0, p):
    return -1 / (1 + (x / x0) ** p)


def panel(ax, letter, text=""):
    """The one panel-label style of the paper: '(a) descriptor' above the axes, left-aligned, 8 pt."""
    ax.set_title(f"({letter}) {text}".rstrip(), loc="left", fontsize=8, pad=3)



def beta_marks(ax, xs, ys, betas, s=11):
    """Regular rows coloured by -beta; biased rows (beta > 0.1) and growth (beta < -1.05) in their own marks."""
    xs, ys, b = map(np.asarray, (xs, ys, betas))
    reg = (b <= 0.1) & (b >= -1.05)
    ax.scatter(xs[reg], ys[reg], c=np.clip(-b[reg], 0, 1), cmap=CMAP, norm=NORM, s=s, lw=0.3,
               edgecolors="0.35", zorder=3)
    hi = b > 0.1
    ax.scatter(xs[hi], ys[hi], marker="^", s=s + 4, facecolors="none", edgecolors=INK, lw=0.6, zorder=4)
    lo = b < -1.05
    ax.scatter(xs[lo], ys[lo], marker="x", s=s + 4, c=INK, lw=0.6, zorder=4)


# ------------------------------------------------------------------ Fig. 1 -----------------------------------------
# Colour gives the format (figures.COLOR, shared by every figure; FP32 in Appendix C), with a redundant marker shape for
# greyscale; filled = stall, open = decay. LBM law in the format colour at ordinary weight, heat-equation threshold
# as a thin black dashed line; the omega = 1 points are shown as data (no bar). No text inside the axes.
MK = {"fp16": "o", "bf16": "s", "fp32": "^"}
YLO, YHI = 0.25, 3.6


def _phase_axes(ax, ylo=YLO):
    ax.set_yscale("log")
    ax.set_ylim(ylo, YHI)
    t = [y for y in (0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3) if y >= ylo]
    ax.set_yticks(t, [f"{y:g}" for y in t])
    ax.minorticks_off()
    ax.set_xlim(0.48, 2.0)
    ax.set_xlabel(r"$\omega$")
    f = ax.get_xaxis_transform()
    ax.text(0.74, 1.02, "under-relaxation", transform=f, fontsize=7, ha="center", va="bottom")
    ax.text(1.5, 1.02, "over-relaxation", transform=f, fontsize=7, ha="center", va="bottom")
    ax.plot([1, 1], [1.0, 1.08], transform=f, color=INK, lw=0.6, clip_on=False)


def _points(ax, rows, p, s=10, dx1=0.0):
    R = [r for r in rows if r["prec"] == p]
    x = np.array([r["omega"] + (dx1 if r["omega1"] else 0.0) for r in R])
    y = np.array([r["chi"] for r in R])
    b = np.array([r["beta"] for r in R])
    odd = (b > 0.1) | (b < -1.05)
    st = (b <= -0.5) & ~odd
    dc = (b > -0.5) & ~odd
    c = COLOR[p]
    ax.scatter(x[dc], y[dc], s=s, marker=MK[p], facecolors="white", edgecolors=c, lw=0.7, zorder=3)
    ax.scatter(x[st], y[st], s=s, marker=MK[p], facecolors=c, edgecolors=c, lw=0.7, zorder=3)
    ax.scatter(x[odd], y[odd], s=s * 0.8, marker="x", c=c, lw=0.6, zorder=3)


def fig_phase(rows):
    chiF, pts = V.chi_ftcs()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6), constrained_layout=True)
    om = np.linspace(0.48, 1.999, 1500)
    nu = nu_of(om)
    hi = om > 1.0
    ax.axvspan(0.48, 1.0, color="#f2f2f2", lw=0, zorder=0)
    fd = chiF(nu)
    nlo, nhi = min(q[0] for q in pts), max(q[0] for q in pts)
    meas = (nu >= nlo) & (nu <= nhi)
    ax.plot(om[meas], fd[meas], color=INK, lw=0.6, ls=(0, (4, 2)), zorder=2)
    ax.plot(om[~meas & (om < 1)], fd[~meas & (om < 1)], color=INK, lw=0.6, ls=(0, (1, 1.5)), zorder=2)
    for p, ls in (("fp16", "-"), ("bf16", (0, (5, 1.5)))):
        ax.plot(om[hi], X0(p) * np.sqrt(nu[hi]), color=COLOR[p], lw=1.0, ls=ls, zorder=2)
    _points(ax, rows, "bf16", dx1=+0.008)
    _points(ax, rows, "fp16", dx1=-0.008)
    _phase_axes(ax)
    ax.set_ylabel(r"$\chi$")
    fig.savefig(os.path.join(OUT, "fig_v9_phase.pdf"))
    fig.savefig(os.path.join(OUT, "fig_v9_phase.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Appendix C ---------------------------------------
# FP32 map (results/fp32_map.json, main U) in the Fig. 1 convention: its points and its law (dotted), with the FP16
# law (solid) for comparison; no 16-bit points.
def fig_fp32():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6), constrained_layout=True)
    om = np.linspace(0.48, 1.999, 1500)
    nu = nu_of(om)
    hi = om > 1.0
    ax.axvspan(0.48, 1.0, color="#f2f2f2", lw=0, zorder=0)
    ax.plot(om[hi], X0("fp16") * np.sqrt(nu[hi]), color=COLOR["fp16"], lw=1.0, zorder=2)
    ax.plot(om[hi], N9["vnKnAS"] * np.sqrt(3 * nu[hi]), color=COLOR["fp32"], lw=1.0, ls=(0, (1, 1.2)), zorder=2.5)
    r32 = [dict(r, omega1=False) for r in rj("results", "fp32_map.json")["fp32_rows"] if r["beta"] is not None]
    _points(ax, r32, "fp32")
    _phase_axes(ax, ylo=0.18)
    ax.set_ylabel(r"$\chi$")
    fig.savefig(os.path.join(OUT, "fig_v9_fp32.pdf"))
    fig.savefig(os.path.join(OUT, "fig_v9_fp32.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2 -----------------------------------------
def fig_qpin(rows):
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 4.0), sharex=True, constrained_layout=True)
    x = np.logspace(-0.55, 1.35, 200)
    for ax, sel, ttl in ((axs[0], lambda r: r["omega"] > 1, r"(a) $\omega>1$"),
                         (axs[1], lambda r: r["omega"] < 1, r"(b) $\omega<1$")):
        for p in PRECS:
            R = [r for r in rows if r["prec"] == p and sel(r) and not r["omega1"]
                 and KC.CHI_RANGE[0] <= r["chi"] <= KC.CHI_RANGE[1]]
            old = [r for r in R if r["src"] == "second_var"]
            new = [r for r in R if r["src"] != "second_var"]
            kw = dict(s=12, lw=0.6, zorder=3)
            if old:
                ax.scatter([r["chi"] / math.sqrt(3 * r["nu"]) for r in old], [r["beta"] for r in old], c=COLOR[p],
                           marker="o", label=f"{NAME[p]} earlier points", **kw)
            ax.scatter([r["chi"] / math.sqrt(3 * r["nu"]) for r in new], [r["beta"] for r in new], facecolors="none",
                       edgecolors=COLOR[p], marker="o", label=f"{NAME[p]} added", **kw)
            ax.plot(x, crossover(x, X0(p) / math.sqrt(3), pexp(p)), color=COLOR[p], lw=1.0)
        ax.set_xscale("log")
        ax.set_ylim(-1.08, 0.25)
        ax.axhline(0, color="0.7", lw=0.4)
        ax.axhline(-0.5, color="0.45", lw=0.5, ls=":")
        ax.set_ylabel(r"$\beta$")
        panel(ax, ttl[1], ttl[4:])
    axs[0].legend(fontsize=6, frameon=False, loc="upper left")
    axs[1].set_xlabel(r"$\chi/\sqrt{\mathrm{Kn}_\Delta}$")
    fig.savefig(os.path.join(OUT, "fig_v9_qpin.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 3 -----------------------------------------
def fig_sigma():
    A = defaultdict(list)
    for x in open(os.path.join(ROOT, "results", "kinetic_adaptive.jsonl")):
        r = json.loads(x)
        A[(r["prec"], r["chi0"])].append(r)
    fig, axs = plt.subplots(3, 1, figsize=(WIDTH, 5.0), constrained_layout=True,
                            gridspec_kw={"height_ratios": [1, 1, 1.05]})
    for ax, p in zip(axs[:2], PRECS):
        L = sorted(A[(p, 1.4)], key=lambda r: r["omega"])
        ax.plot([r["omega"] for r in L], [r["beta"] for r in L], color=COLOR[p], lw=0.6, marker="o", ms=1.6)
        for om in (0.5, 0.75, 1.25, 1.5, 1.75):
            ax.axvline(om, color="0.5", lw=0.5, ls=":")
        ax.axvline(1.0, color=INK, lw=0.6, ls="--")
        ax.set_ylim(-1.05, 0.25)
        ax.set_xlim(0.28, 2.0)
        ax.set_ylabel(r"$\beta$")
        panel(ax, "ab"[PRECS.index(p)], f"{NAME[p]}, $\\chi=1.4$, exploratory map (400 runs)")
    axs[1].set_xlabel(r"$\omega$")
    ax = axs[2]
    pos = rj("results", "kinetic_prereg.json")["positions"]
    kinds = [("tooth", r"$k/4$"), ("extra", "other 2--3 bit"), ("k16", r"odd $k/16$"), ("random", "random")]
    rng = np.random.default_rng(0)
    for i, (k, lab) in enumerate(kinds):
        for j, p in enumerate(PRECS):
            J = [r["jump"] for r in pos if r["kind"] == k and r["prec"] == p and not r["saturated"]]
            xx = i + (j - 0.5) * 0.32 + rng.uniform(-0.08, 0.08, len(J))
            ax.scatter(xx, J, s=8, color=COLOR[p], lw=0, label=NAME[p] if i == 0 else None, zorder=3)
    ax.axhline(0.05, color="0.5", lw=0.5, ls="--")
    ax.axhline(0, color="0.8", lw=0.4)
    ax.set_xticks(range(len(kinds)), [k[1] for k in kinds])
    ax.set_ylabel(r"jump of $\beta$")
    panel(ax, "c", r"registered test on fresh $\chi$ lines")
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    fig.savefig(os.path.join(OUT, "fig_v9_sigma.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 4 -----------------------------------------
def fig_dither():
    fig, axs = plt.subplots(1, 3, figsize=(2 * WIDTH, 2.25), constrained_layout=True)
    ax = axs[0]
    steps = [("mix", "mixed\nrounding"), ("own", r"$Q$ own"), ("mass", "mass\nsum"), ("rem", r"exact $Q$" "\nvalues")]
    for j, p in enumerate(PRECS):
        q = N9["quad_" + p]
        v = [q[s]["dlnx0"] for s, _ in steps]
        e = np.array([[q[s]["dlnx0"] - q[s]["dlnx0_ci"][0], q[s]["dlnx0_ci"][1] - q[s]["dlnx0"]] for s, _ in steps]).T
        ax.bar(np.arange(4) + (j - 0.5) * 0.36, v, 0.34, color=COLOR[p], yerr=e, error_kw=dict(lw=0.6, capsize=1.5),
               label=NAME[p])
    ax.set_xticks(range(4), [s[1] for s in steps], fontsize=6)
    ax.axhline(0, color="0.6", lw=0.4)
    ax.set_ylabel(r"shift of $\ln\chi^\ast$")
    panel(ax, "a", "full $\\to$ linear, by step")
    ax.legend(fontsize=6, frameon=False)
    ax = axs[1]
    rows = rj("results", "omega_one.json")["rows"]
    for chi0, shade in ((1.0, "0.0"), (1.4, "0.55")):
        for var, ls, fc in (("full", "-", shade), ("split", "--", "none")):
            L = sorted([r for r in rows if r["prec"] == "fp16" and r["chi0"] == chi0 and r["var"] == var],
                       key=lambda r: r["omega"])
            if L:
                ax.plot([r["omega"] for r in L], [r["beta"] for r in L], ls=ls, color=shade, lw=0.8, marker="o",
                        ms=2.6, mfc=fc, mec=shade, label=f"$\\chi={chi0:g}$, {var}")
    ax.axvline(1.0, color="0.6", lw=0.5, ls="--")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\beta$")
    panel(ax, "b", "FP16, full and split")
    ax = axs[2]
    ks = rj("results", "kinetic_collapse.json")["kick_split"]
    by = defaultdict(lambda: defaultdict(list))
    for r in ks:
        for part in ("G_eq", "bracket", "final"):
            by[part][r["omega0"]].append(r["s"][part])
    for part, c, lab in (("G_eq", INK, r"$G^{\mathrm{eq}}$"), ("bracket", "0.45", "relaxation bracket"),
                         ("final", "0.7", "final rounding")):
        o = sorted(by[part])
        ax.plot(o, [np.median(by[part][x]) for x in o], color=c, marker="o", ms=2.6, lw=0.8, label=lab)
    ax.axvline(1.0, color="0.6", lw=0.5, ls="--")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel("kick per step (crest ulp)")
    panel(ax, "c", "round-off kick by source")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(os.path.join(OUT, "fig_v9_dither.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 5 -----------------------------------------
def fig_safe():
    chiF, pts = V.chi_ftcs()
    g = rj("results", "ftcs_gap.json")
    cr = rj("results", "kinetic_collapse.json")["crossings"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6), constrained_layout=True)
    for p in PRECS:
        nu = np.logspace(-4, math.log10(1 / 6), 200)
        ax.plot(3 * nu, 2 * np.pi * nu**0.25 / np.sqrt(X0(p) * EPS[p]), color=COLOR[p], lw=1.2)
        nuF = np.logspace(-4, math.log10(0.3), 200)
        ax.plot(3 * nuF, 2 * np.pi * np.sqrt(nuF / (chiF(nuF) * EPS[p])), color=COLOR[p], lw=1.0, ls="--")
        S = [s for s in g["series"] if s["var"] == "d" and s["chi_star"] and s["prec"] == p]
        ax.scatter([3 * s["nu_star"] for s in S], [s["n"] for s in S], marker="D", s=10, facecolors="none",
                   edgecolors=COLOR[p], lw=0.7, zorder=3)
        C = [c for c in cr if c["prec"] == p]
        ax.scatter([3 * c["nu"] for c in C if c["omega"] > 1], [c["n"] for c in C if c["omega"] > 1], marker="o", s=12,
                   color=COLOR[p], zorder=3)
        ax.scatter([3 * c["nu"] for c in C if c["omega"] < 1], [c["n"] for c in C if c["omega"] < 1], marker="o", s=12,
                   facecolors="white", edgecolors=COLOR[p], lw=0.7, zorder=3)
        xc = N9["vnCross" + ("H" if p == "fp16" else "B")]
        ax.axvline(xc, color=COLOR[p], lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\mathrm{Kn}_\Delta$")
    ax.set_ylabel(r"longest decaying wavelength $L/\Delta x$")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="0.3", lw=1.2, label=r"LBM, $\chi^\ast\propto\sqrt{\mathrm{Kn}_\Delta}$"),
         Line2D([], [], color="0.3", lw=1.0, ls="--", label="finite-difference step"),
         Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5, label=r"LBM crossings ($\omega>1$; open $<1$)"),
         Line2D([], [], color="0.3", marker="D", ls="none", ms=3, mfc="none", label="finite-difference steps"),
         Line2D([], [], color=COLOR["fp16"], lw=3, label=NAME["fp16"]),
         Line2D([], [], color=COLOR["bf16"], lw=3, label=NAME["bf16"])]
    ax.legend(handles=h, fontsize=5.8, frameon=False, loc="upper left")
    fig.savefig(os.path.join(OUT, "fig_v9_safe.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 6 (App. B) -------------------------------
def fig_trt():
    """Ghost statistics and the odd-damping intervention, one row (replaces v8_figures.fig_trt)."""
    from theory_runs import load
    from matplotlib.lines import Line2D
    B = json.load(open(os.path.join(OUT, "data", "v8_numbers.json")))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(2 * WIDTH, 2.3), constrained_layout=True)
    for r in load().values():
        if r["block"] != "base":
            continue
        f = r["prec"]
        stall = r["beta"] <= -0.5
        ax.plot(1 / math.sqrt(2 * r["sigma"]), r["gP"], marker=MK[f], ls="", ms=3.2,
                mfc="white" if stall else COLOR[f], mec=COLOR[f], mew=0.7, zorder=5)
    d = np.logspace(-0.2, 1.4, 50)
    ax.plot(d, d, color=INK, lw=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.65, 13)
    ax.set_ylim(0.05, 30)
    ax.set_xlabel(r"$[2(2-\omega)]^{-1/2}$")
    ax.set_ylabel(r"$g_\Pi$ (ulp)")
    panel(ax, "a", "stress fluctuation")
    h = [Line2D([], [], marker=MK[f], ls="", mfc=COLOR[f], mec=COLOR[f], ms=3.5) for f in PRECS]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=3.5)]
    ax.legend(h, ["FP16", "BF16", r"$\beta\le-1/2$"], loc="lower right", fontsize=6, frameon=False)
    style = {("full", 1.5): "-", ("full", 1.9): "-.", ("linear", 1.5): "--"}
    for (eq, om), ls in style.items():
        for f in ("bf16", "fp16"):
            rs = sorted((r for r in B["trt"] if r["eq"] == eq and r["omega"] == om and r["prec"] == f),
                        key=lambda r: r["sigma_m"])
            if not rs or (f, om) == ("fp16", 1.9):
                continue
            xs = np.array([r["sigma_m"] for r in rs]) * (1.06 if eq == "linear" else 1.0)
            ys = np.array([r["chi_star"] for r in rs])
            yerr = np.array([[y - r["b68"][0] for y, r in zip(ys, rs)], [r["b68"][1] - y for y, r in zip(ys, rs)]])
            bx.errorbar(xs, ys, yerr=np.clip(yerr, 0, None), color=COLOR[f], ls=ls, lw=0.9, marker=MK[f], ms=3.5,
                        mfc="white" if eq == "linear" else COLOR[f], mec=COLOR[f], mew=0.7, capsize=1.5,
                        elinewidth=0.6)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(0.015, 1.4)
    bx.set_ylim(0.12, 4)
    bx.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    bx.set_xticks([0.02, 0.1, 0.5, 1], ["0.02", "0.1", "0.5", "1"])
    bx.minorticks_off()
    bx.set_xlabel(r"$\hat\sigma_m$")
    bx.set_ylabel(r"$\chi^\ast$")
    panel(bx, "b", "two-relaxation-time threshold")
    h = [Line2D([], [], color="0.3", ls="-", lw=0.9), Line2D([], [], color="0.3", ls="-.", lw=0.9),
         Line2D([], [], color="0.3", ls="--", lw=0.9, marker="o", mfc="white", mec="0.3", ms=3.5)]
    bx.legend(h, [r"full, $\omega=1.5$", r"full, $\omega=1.9$", r"linear, $\omega=1.5$"], loc="lower right",
              fontsize=6, frameon=False)
    fig.savefig(os.path.join(OUT, "fig_v9_trt.pdf"))
    plt.close(fig)



# ------------------------------------------------------------------ Table I ----------------------------------------
def table():
    kc = rj("results", "kinetic_collapse.json")["scores"]["chi g2^(1/2) (OU rms)"]["par"]
    L = [r"% Generated by paper/scripts/v9_figures.py from results/q_pin_fit.json, results/kinetic_collapse.json and results/fp32_map.json. Do not edit.",
         r"\begin{table*}",
         r"\caption{\label{tab:fits}Shear-wave thresholds per format and set of design points: exponent $q$ of $\mathrm{Kn}_\Delta$ and empirical prefactor $X_0$ of $\chi^\ast\propto\sqrt{\mathrm{Kn}_\Delta}$, with 95\% bootstrap intervals, and rms of $\beta$ at $q=0$, $1/2$ and $1$. The last row of each 16-bit format is the out-of-sample prediction of the added points; \fpthirtytwo{} is at the amplitude relative to $\uro$ of \fpsixteen{} at $U\Delta t/\Delta x=10^{-2}$ and includes its $\omega=1$ points.}",
         r"\begin{ruledtabular}",
         r"\begin{tabular}{llrllccc}",
         r"format & set & points & $q$ (95\%) & $X_0$ (95\%) & \multicolumn{3}{c}{rms of $\beta$ at $q=0$, $1/2$, $1$} \\",
         r"\hline"]
    for p in PRECS:
        F_ = N9["fits_" + p]
        for key, lab in (("old", "earlier"), ("ge1", r"all, $\omega\ge1$"), ("all", r"all, every $\omega$")):
            f = F_[key]
            L.append(f"{TNAME[p]} & {lab} & {f['n']} & ${f['q']:.2f}$ ({f['q95'][0]:.2f}--{f['q95'][1]:.2f}) & "
                     f"${f['X0'] / 3 ** 0.5:.2f}$ ({f['X095'][0] / 3 ** 0.5:.2f}--{f['X095'][1] / 3 ** 0.5:.2f}) & "
                     f"{f['rms_fixed']['0']:.3f} & {f['rms_fixed']['0.5']:.3f} & {f['rms_fixed']['1']:.3f} \\\\")
        s = "H" if p == "fp16" else "B"
        L.append(f"{TNAME[p]} & added, $\\omega\\ge1$, predicted & {N9['vnPredN' + s]} & & & "
                 f"{N9['vnPredZero' + s]:.3f} & {N9['vnPredHalf' + s]:.3f} & {N9['vnPredOne' + s]:.3f} \\\\")
    f = N9["fits_fp32"]
    L.append(f"\\fpthirtytwo{{}} & matched $U/\\uro$, $\\omega\\ge1$ & {f['n']} & ${f['q']:.2f}$ ({f['q95'][0]:.2f}--{f['q95'][1]:.2f}) & "
             f"${f['A']:.2f}$ ({f['A95'][0]:.2f}--{f['A95'][1]:.2f}) & "
             f"{f['rms_fixed']['0']:.3f} & {f['rms_fixed']['0.5']:.3f} & {f['rms_fixed']['1']:.3f} \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    open(os.path.join(OUT, "tab_v9_fits.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L))


def main():
    rows, _ = KC.load()
    table()
    fig_phase(rows)
    fig_fp32()
    fig_qpin(rows)
    fig_sigma()
    fig_dither()
    fig_safe()
    fig_trt()


if __name__ == "__main__":
    main()

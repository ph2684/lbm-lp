"""Figures and derived numbers of the v5 manuscript that are not in figures.py.

    uv run --no-project --with matplotlib --with numpy python paper/scripts/v5_figures.py

Reads the committed run records in results/ and writes

* paper/fig_ftcs_lbm.pdf  signed beta vs chi for FTCS and the LBM, and the LBM vs chi / sqrt(nu)
* paper/fig_ghost.pdf     ghost amplitude vs the AR(1) prediction; beta vs chi g with interventions; TRT thresholds
* paper/fig_forced.pdf    forced-flow error vs chi, RNE from rest, one row per configuration
* paper/data/v5_numbers.md  every number of the manuscript that these scripts derive (counts, medians, slopes)

LaTeX (MiKTeX) must be on PATH; the style is that of figures.py.
"""

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import figures as F  # noqa: E402  (rcParams, colors, markers)
from theory_runs import load as load_theory  # noqa: E402

plt = F.plt
Line2D = F.Line2D
COLOR, LABEL, INK, WIDTH = F.COLOR, F.LABEL, F.INK, F.WIDTH
MARK = {"fp32": "D", "fp16": "o", "bf16": "s"}
EPS = {"fp32": 2.0**-24, "fp16": 2.0**-11, "bf16": 2.0**-8}
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "..")
LINES = []


def note(s=""):
    LINES.append(s)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def crossover(x, x0, p):
    return -1.0 / (1.0 + (x / x0) ** p)


# ----------------------------------------------------------------------------- decaying LBM rows
def lbm_rows():
    """Unique configurations of results/second_var.json, with the count of replicas lost to non-finite amplitudes."""
    pts = rj("second_var.json")["points"]
    lost = defaultdict(lambda: [0, 0])  # (flow, prec, n, omega, U) -> [lost replicas, source rows with a loss]

    def k(flow, prec, n, om, U):
        return (flow, prec, int(n), round(float(om), 4), round(float(U), 6))

    for r in rj("replicas.json"):
        c = r["cfg"]
        if r["table"] not in ("sweep", "dense full") or c["rounding"] != "rne" or c["weights"] != "int36" \
                or c["relax"] != "sigma" or not c["shift"] or c["storage"] or c["accum"] or c["scale_exp"] \
                or c["precision"] == "fp64":
            continue
        if r["finite"] < r["replicas"]:
            e = lost[k(r["case"], c["precision"], r["n"], r["omega"], r["u0"])]
            e[0] += r["replicas"] - r["finite"]
            e[1] += 1
    for r in rj("stagnation.json"):
        if r["group"] not in ("S", "F", "G") or r["rounding"] != "rne" or r["weights"] != "int36" \
                or r["relax"] != "sigma" or r["storage"] or r["variant"] != "plain" or r["reps"] == 1:
            continue
        w = r["windows"][0]
        if w["finite"] < r["reps"]:
            e = lost[k("shear", r["prec"], r["n"], r["omega"], r["U"])]
            e[0] += r["reps"] - w["finite"]
            e[1] += 1
    for r in rj("second_var_runs.json"):
        if r["scale_exp"] or r["phase"] or r["rounding"] != "rne":
            continue
        if r["finite"] < r["reps"]:
            e = lost[k(r["flow"], r["prec"], r["n"], r["omega"], r["U"])]
            e[0] += r["reps"] - r["finite"]
            e[1] += 1
    for p in pts:
        p["lost"] = lost.get(k(p["flow"], p["prec"], p["n"], p["omega"], p["U"]), [0, 0])[0]
    return pts, lost


def decaying_numbers(pts, lost):
    note("## Decaying LBM, RNE (results/second_var.json, one row per configuration)")
    note()
    note(f"* configurations: {len(pts)}; with replicas lost to non-finite amplitudes: "
         f"{sum(p['lost'] > 0 for p in pts)} (source rows with a loss: {sum(v[1] for v in lost.values())}, "
         f"replicas lost: {sum(v[0] for v in lost.values())}); configurations with every replica lost: 0")
    for f in ("fp32", "fp16", "bf16"):
        s = [p for p in pts if p["prec"] == f]
        hi = [p for p in s if p["chi"] >= 1]
        sig = [p for p in hi if abs(p["beta"]) > 2 * p["se"]]
        c = [abs(p["beta"]) * p["chi"] for p in sig]
        pos = sum(p["beta"] > 2 * p["se"] for p in s)
        neg1 = sum(p["beta"] < -1 - 2 * p["se"] for p in s)
        note(f"* {f}: {len(s)} configurations, chi {min(p['chi'] for p in s):.3g} ... {max(p['chi'] for p in s):.3g}; "
             f"chi >= 1: {len(hi)} ({len(sig)} with |beta| > 2 s.e.), median c = |beta| chi = "
             + (f"{np.median(c):.3g}, 90th percentile {np.percentile(c, 90):.3g}" if c else "-")
             + f"; beta > 2 s.e.: {pos}; beta < -1 - 2 s.e.: {neg1}")
    allc = [abs(p["beta"]) * p["chi"] for p in pts if p["chi"] >= 1 and abs(p["beta"]) > 2 * p["se"]]
    note(f"* all formats, chi >= 1, |beta| > 2 s.e.: {len(allc)} rows, median c {np.median(allc):.3g}")
    fits = rj("second_var.json")["fits"]
    for key in ("hi fp32", "hi fp16", "hi pooled"):
        m = fits[key][0]
        note(f"* slope of ln|beta| on ln chi, {key}: {m['coef'][1]:+.3f} +- {m['se'][1]:.3f} (n = {m['n']})")
    note()


# ----------------------------------------------------------------------------- FTCS
def ftcs_rows(var="d"):
    return [r for r in rj("ftcs_control.json")["rows"] if r["var"] == var and r["rounding"] == "rne"
            and r["flow"] == "1d" and r.get("U", 0.01) == 0.01 and r["beta"] == r["beta"]]


def ftcs_numbers():
    note("## FTCS control (results/ftcs_control.json)")
    note()
    for var in ("a", "b", "d"):
        rs = ftcs_rows(var)
        lo = [r for r in rs if r["chi"] < 0.3 and r["prec"] in ("fp16", "bf16")]
        hi = [r for r in rs if 0.7 <= r["chi"] < 1 and r["prec"] in ("fp16", "bf16")]
        note(f"* var {var}, 1-D RNE 16-bit: chi < 0.3: {len(lo)} rows, median beta {np.median([r['beta'] for r in lo]):+.3f}; "
             f"0.7 <= chi < 1: {len(hi)} rows, median beta {np.median([r['beta'] for r in hi]):+.3f}")
    note()


# ----------------------------------------------------------------------------- figure 1
def fig_ftcs_lbm(pts):
    fig, axs = plt.subplots(3, 1, figsize=(WIDTH, 6.6), constrained_layout=True)
    lo, hi = -1.6, 1.0

    def draw(ax, x, y, f, open_mark=False, ms=3.6, fitted=True):
        yc = min(max(y, lo + 0.04), hi - 0.04)
        m = MARK[f] if yc == y else ("v" if y < lo else "^")
        ax.plot(x, yc, marker=m, ls="", ms=ms, mfc="white" if open_mark else COLOR[f],
                mec=COLOR[f] if open_mark else INK, mew=0.6, zorder=5 if fitted else 4,
                alpha=1.0 if fitted else 0.3)

    for r in ftcs_rows("d"):
        if r["prec"] in ("fp16", "bf16"):
            draw(axs[0], r["chi"], r["beta"], r["prec"], fitted=0.3 <= r["chi"] <= 3)
    for p in pts:
        if p["prec"] in ("fp16", "bf16"):
            fit_ = p["flow"] == "shear" and 0.3 <= p["chi"] <= 3
            draw(axs[1], p["chi"], p["beta"], p["prec"], open_mark=p["lost"] > 0, fitted=fit_)
            draw(axs[2], p["chi"] / math.sqrt(p["nu"]), p["beta"], p["prec"], open_mark=p["lost"] > 0, fitted=fit_)
    x = np.logspace(-3, 3, 400)
    axs[0].plot(x, crossover(x, 0.495, 6.0), color=INK, lw=1.0, zorder=3)
    axs[1].plot(x, crossover(x, 0.437, 1.25), color=INK, lw=1.0, ls="--", zorder=3)
    axs[2].plot(x, crossover(x, 3.27, 2.61), color=COLOR["fp16"], lw=1.0, zorder=3)  # per format, 60 shear configs
    axs[2].plot(x, crossover(x, 5.15, 3.30), color=COLOR["bf16"], lw=1.0, zorder=3)
    labels = [r"$\chi=\nu|\mathbf{k}|^2/\epsilon_{\mathsf{u}}$", r"$\chi=\nu|\mathbf{k}|^2/\epsilon_{\mathsf{u}}$",
              r"$\chi/\sqrt{\nu}$"]
    for ax, t, xl, xlim in zip(axs, ("(a) FTCS", "(b) LBM", "(c) LBM"), labels,
                               ((1e-2, 1e2), (1e-3, 1e2), (1e-1, 1e3))):
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(lo, hi)
        ax.axhline(0, color=INK, lw=0.5, zorder=2)
        ax.axhline(-1, color=INK, lw=0.5, ls=":", zorder=2)
        ax.set_xlabel(xl)
        ax.set_ylabel(r"$\beta$")
        ax.text(0.03, 0.93, t, transform=ax.transAxes, va="top", ha="left")
    h = [Line2D([], [], marker=MARK[f], ls="", mfc=COLOR[f], mec=INK, mew=0.6, ms=4) for f in ("fp16", "bf16")]
    axs[0].legend(h, ["FP16", "BF16"], loc="lower right", ncol=2, borderaxespad=0.3)
    h2 = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4)]
    axs[1].legend(h2, ["replicas lost"], loc="lower right", borderaxespad=0.3)
    fig.savefig(os.path.join(OUT, "fig_ftcs_lbm.pdf"))
    plt.close(fig)


# ----------------------------------------------------------------------------- ghost figure
def ghost_numbers_and_fig():
    rows = list(load_theory().values())
    base = [r for r in rows if r["block"] == "base"]
    note("## Ghost amplitude (results/theory_runs.jsonl via scripts/theory_runs.load)")
    note()
    dec = [r for r in base if r["beta"] > -0.5]
    D = np.array([1 / math.sqrt(r["sigma"] * (2 - r["sigma"])) for r in dec])
    gP = np.array([r["gP"] for r in dec])
    gQ = np.array([r["gQ"] for r in dec])
    for name, g in (("gP", gP), ("gQ", gQ)):
        b = np.polyfit(np.log(1 / D**2), np.log(g), 1)[0]
        note(f"* base rows with beta > -0.5 ({len(dec)}): median {name} / D_OU = {np.median(g / D):.3g}, "
             f"16-84 % range {np.percentile(g / D, 16):.2f} ... {np.percentile(g / D, 84):.2f}; "
             f"simple slope of ln {name} on ln[sigma(2-sigma)] {b:+.3f}")
    mid = [r for r in base if -0.8 <= r["beta"] <= -0.2]
    gr = float(np.median([math.hypot(r["gP"], r["gQ"]) * math.sqrt(r["sigma"] * (2 - r["sigma"])) for r in mid]))
    note(f"* partly stalled base rows (-0.8 <= beta <= -0.2, {len(mid)}): median g / D_OU = {gr:.3g} "
         f"(g = sqrt(gP^2 + gQ^2)); implied chi* = 1.13 / ({gr:.3g}) sqrt(24 nu) = {1.13 / gr * math.sqrt(24):.3g} sqrt(nu)")
    stalled = [r for r in base if r["beta"] < -0.9]
    if stalled:
        note(f"* base rows with beta < -0.9 ({len(stalled)}): median gP / D_OU = "
             f"{np.median([r['gP'] * math.sqrt(r['sigma'] * (2 - r['sigma'])) for r in stalled]):.3g}")
    lin = [r for r in rows if r["block"] == "linear"]
    note(f"* linear equilibrium ({len(lin)} rows): beta {min(r['beta'] for r in lin):+.4f} ... "
         f"{max(r['beta'] for r in lin):+.4f}; gP {min(r['gP'] for r in lin):.2f} ... {max(r['gP'] for r in lin):.2f}")
    sigmas = sorted({round(r["sigma"], 4) for r in base})
    Ns = sorted({r["n"] for r in base})
    note(f"* base grid: N in {Ns}, sigma in {sigmas}")
    note()

    fig, axs = plt.subplots(3, 1, figsize=(WIDTH, 7.2), constrained_layout=True)
    ax = axs[0]
    for r in base:
        f = r["prec"]
        Dr = 1 / math.sqrt(2 * r["sigma"])  # step-change amplitude (2 sigma)^-1/2 per unit kick (v6)
        stall = r["beta"] <= -0.5
        ax.plot(Dr, r["gP"], marker=MARK[f], ls="", ms=3.6, mfc="white" if stall else COLOR[f],
                mec=COLOR[f] if stall else INK, mew=0.6, zorder=5)
    d = np.logspace(-0.2, 1.4, 50)
    ax.plot(d, d, color=INK, lw=1.0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.65, 13)
    ax.set_ylim(0.05, 30)
    ax.set_xlabel(r"$(2\sigma)^{-1/2}$")
    ax.set_ylabel(r"$g_\Pi$ (ulp)")
    ax.text(0.03, 0.93, "(a)", transform=ax.transAxes, va="top")
    h = [Line2D([], [], marker=MARK[f], ls="", mfc=COLOR[f], mec=INK, mew=0.6, ms=4) for f in ("fp16", "bf16")]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4)]
    ax.legend(h, ["FP16", "BF16", r"$\beta\le-1/2$"], loc="lower right", borderaxespad=0.3)

    ax = axs[1]
    style = {"base": ("o", None), "noise": ("^", "white"), "trt": ("D", "white"), "linear": ("x", None)}
    for r in rows:
        if r["block"] not in style or r["chi_h"] > 3 or r["block"] == "decouple":
            continue
        g = math.hypot(r["gP"], r["gQ"])
        m, mfc = style[r["block"]]
        c = COLOR[r["prec"]]
        y = max(min(r["beta"], 0.45), -1.55)
        if m == "x":
            ax.plot(r["chi_h"] * g, y, marker="x", ls="", ms=4, color=c, mew=0.9, zorder=6)
        else:
            ax.plot(r["chi_h"] * g, y, marker=m, ls="", ms=3.4 if m == "o" else 3.8, mfc=mfc or c,
                    mec=c if mfc else INK, mew=0.6, zorder=5 if m == "o" else 6)
    x = np.logspace(-3, 2, 300)
    ax.plot(x, crossover(x, 1.13, 2.09), color=INK, lw=1.0, zorder=3)
    ax.axhline(0, color=INK, lw=0.5)
    ax.axhline(-1, color=INK, lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 50)
    ax.set_ylim(-1.6, 0.5)
    ax.set_xlabel(r"$\chi g$")
    ax.set_ylabel(r"$\beta$")
    ax.text(0.03, 0.93, "(b)", transform=ax.transAxes, va="top")
    h = [Line2D([], [], marker="o", ls="", mfc=F.MUTED_FILL, mec=INK, mew=0.6, ms=4),
         Line2D([], [], marker="^", ls="", mfc="white", mec=INK, mew=0.6, ms=4),
         Line2D([], [], marker="D", ls="", mfc="white", mec=INK, mew=0.6, ms=4),
         Line2D([], [], marker="x", ls="", color=INK, mew=0.9, ms=4)]
    ax.legend(h, ["BGK", "noise, per pop.", "TRT", "linear $f^{\\mathrm{eq}}$"], loc="lower right", ncol=2,
              borderaxespad=0.3, columnspacing=0.8)

    ax = axs[2]
    dc = rj("theory_decouple.json")
    lines = {("bf16", 1.5): "-", ("bf16", 1.9): "--", ("fp16", 1.5): ":"}
    for (f, om), ls in lines.items():
        s = sorted((r for r in dc if r["prec"] == f and r["omega"] == om), key=lambda r: r["sigma_m"])
        ax.plot([r["sigma_m"] for r in s], [r["chi_star"] for r in s], color=COLOR[f], ls=ls, lw=1.0,
                marker=MARK[f], ms=4, mfc=COLOR[f], mec=INK, mew=0.6,
                label=rf"{LABEL[f]}, $\omega={om}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.015, 1.3)
    ax.set_ylim(0.1, 3)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.set_xticks([0.02, 0.1, 0.5, 1], ["0.02", "0.1", "0.5", "1"])
    ax.yaxis.set_minor_formatter(F.matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(F.matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$\sigma_m$")
    ax.set_ylabel(r"$\chi^\ast$")
    ax.text(0.03, 0.93, "(c)", transform=ax.transAxes, va="top")
    ax.legend(loc="lower right", borderaxespad=0.3)
    fig.savefig(os.path.join(OUT, "fig_ghost.pdf"))
    plt.close(fig)

    note("## TRT decoupling (results/theory_decouple.json)")
    note()
    for r in dc:
        note(f"* {r['prec']} omega {r['omega']} sigma_m {r['sigma_m']}: chi* {r['chi_star']:.3g}, p {r['p']:.2f}, "
             f"chi* g {r['chi_star'] * r['g']:.2f}")
    for f, om in lines:
        s = [r for r in dc if r["prec"] == f and r["omega"] == om]
        note(f"* {f} omega {om}: chi* ratio max/min over sigma_m = "
             f"{max(r['chi_star'] for r in s) / min(r['chi_star'] for r in s):.2f}")
    note()


# ----------------------------------------------------------------------------- forced flows
def forced_numbers_and_fig():
    rows = [r for r in rj("ceiling.json") if r["rounding"] == "rne" and r["prec"] != "fp64" and r["nx"] == 1]
    note("## Forced flows, RNE, one column (results/ceiling.json)")
    note()
    note(f"* rows {len(rows)}, non-finite {sum(not r['finite'] for r in rows)} "
         f"({', '.join(f'{r['prec']} {r['kind']} n={r['n']} om={r['omega']} U={r['U']} {r['start']} {r['mode']}' for r in rows if not r['finite'])})")
    # one row per configuration: deterministic run where there is one, else the dithered mean
    cfg = {}
    bad = {(r["kind"], r["n"], r["omega"], r["U"], r["prec"], r["start"]) for r in rows if not r["finite"]}
    for r in rows:
        k = (r["kind"], r["n"], r["omega"], r["U"], r["prec"], r["start"])
        if k not in cfg or (cfg[k]["mode"] != "det" and r["mode"] == "det"):
            cfg[k] = r
    note(f"* unique configurations (det preferred over dithered): {len(cfg)}; with a non-finite run: {len(bad)} "
         f"(from rest: {sum(k[5] == 'rest' for k in bad)})")
    for start in ("rest", "exact"):
        for f in ("fp32", "fp16", "bf16"):
            for kind in ("kolmogorov", "poiseuille", None):
                s = [r for k, r in cfg.items() if k[5] == start and k[4] == f and (kind is None or k[0] == kind)
                     and r["finite"] and r["chi"] >= 1 and r["err"] != 0]
                if len(s) < 3:
                    continue
                c = np.array([abs(r["err"]) * r["chi"] for r in s])
                b = np.polyfit(np.log([r["chi"] for r in s]), np.log([abs(r["err"]) for r in s]), 1)[0]
                note(f"* {start} {f} {kind or 'both'}: chi >= 1 rows {len(s)}, median c {np.median(c):.3g}, "
                     f"90th percentile {np.percentile(c, 90):.3g}, OLS slope {b:+.2f}, q > 0 in {sum(r['err'] > 0 for r in s)}")
        s = [r for k, r in cfg.items() if k[5] == start and r["finite"] and r["chi"] >= 1 and r["err"] != 0]
        note(f"* {start} all formats: chi >= 1 rows {len(s)}, median c {np.median([abs(r['err']) * r['chi'] for r in s]):.3g}")
        lo = [r for k, r in cfg.items() if k[5] == start and r["finite"] and r["chi"] < 0.1]
        note(f"* {start} chi < 0.1: {len(lo)} rows, median q {np.median([r['err'] for r in lo]):+.3f}")
    note()

    fig, ax = plt.subplots(figsize=(WIDTH, 3.2), constrained_layout=True)
    fm = {"kolmogorov": "s", "poiseuille": "^"}
    top = 3.0
    for k, r in cfg.items():
        if k[5] != "rest":
            continue
        f = r["prec"]
        if k in bad:
            ax.plot(r["chi"], top * 0.8, marker="x", ls="", ms=5, color=COLOR[f], mew=1.0, zorder=7)
        if not r["finite"]:
            continue
        if r["err"] == 0:
            continue
        pos = r["err"] > 0
        ax.plot(r["chi"], min(abs(r["err"]), top * 0.8), marker=fm[r["kind"]], ls="", ms=3.8,
                mfc="white" if pos else COLOR[f], mec=COLOR[f] if pos else INK, mew=0.6, zorder=5)
    x = np.logspace(-4, 6, 200)
    ax.plot(x, 0.5 / x, color=INK, lw=1.0, ls="--", zorder=3)
    ax.axhline(1, color=INK, lw=0.5, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1e6)
    ax.set_ylim(1e-7, top)
    ax.set_xlabel(r"$\chi=(F/U)/\epsilon_{\mathsf{u}}$")
    ax.set_ylabel(r"$|q|$")
    h = [Line2D([], [], color=COLOR[f], lw=1.5) for f in ("fp32", "fp16", "bf16")]
    l = [LABEL[f] for f in ("fp32", "fp16", "bf16")]
    h += [Line2D([], [], marker="s", ls="", mfc=F.MUTED_FILL, mec=INK, mew=0.6, ms=4),
          Line2D([], [], marker="^", ls="", mfc=F.MUTED_FILL, mec=INK, mew=0.6, ms=4),
          Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4),
          Line2D([], [], marker="x", ls="", color=INK, mew=1.0, ms=5),
          Line2D([], [], color=INK, lw=1.0, ls="--")]
    l += ["Kolmogorov", "channel", r"$q>0$", "non-finite", r"$0.5/\chi$"]
    ax.legend(h, l, loc="lower left", ncol=2, borderaxespad=0.3)
    fig.savefig(os.path.join(OUT, "fig_forced.pdf"))
    plt.close(fig)


def kn_bounds():
    """Smallest Kn_Delta that keeps a mode of wavelength L off the stall (decaying) or within 1 % (forced channel)."""
    note("## Cell Knudsen bounds (formulas of the manuscript, constants from the results above)")
    note()
    s3 = math.sqrt(3)
    chi_ftcs = 0.50  # ftcs_control.md (variant d)
    # pooled X0 (main text) and per-format x0 of chi/sqrt(nu), shear crossover (paper/data/objections.md; SM S15)
    for f, X0 in (("fp16", 4.35), ("bf16", 4.35), ("fp16", 3.27), ("bf16", 5.15)):
        note(f"* X0 = {X0} ({'pooled' if X0 == 4.35 else 'per format'}):")
        for L in (16, 32, 64):
            lbm = s3 * (X0 * EPS[f]) ** 2 * L**4 / (2 * math.pi) ** 4
            single = s3 * chi_ftcs * EPS[f] * L**2 / (2 * math.pi) ** 2
            note(f"* {f} L = {L}: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = {lbm:.2g}; "
                 f"single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = {single:.2g}")
        Lx = (2 * math.pi) * math.sqrt(chi_ftcs / (X0**2 * EPS[f]))
        note(f"* {f}: the two bounds cross at L = 2 pi sqrt(chi*/(X0^2 eps)) = {Lx:.3g}")
    c90 = {"fp32": 1.16, "fp16": 0.652}  # from rest, chi >= 1, one row per configuration (above)
    for f, c in c90.items():
        note(f"* channel H = 32, eta = 0.01, c90 = {c}: Kn_D >= (c/eta) sqrt3 eps H^2 / 8 = "
             f"{c / 0.01 * s3 * EPS[f] * 32**2 / 8:.2g}")
    note()


# ----------------------------------------------------------------------------- supplement tables
def tex_num(x, sig=3):
    if x != x:
        return "--"
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    if -3 <= e <= 3:
        return f"{x:.{max(0, sig - 1 - e)}f}"
    m = x / 10**e
    return rf"{m:.{sig - 1}f}\mathrm{{e}}{{{e}}}"


def pm(b, s):
    return f"${tex_num(b)}\\pm{tex_num(s, 2)}$"


def write(name, lines):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        fh.write("% Generated by paper/scripts/v5_figures.py. Do not edit.\n" + "\n".join(lines) + "\n")


def supp_ftcs():
    f = rj("ftcs_control.json")
    L = [r"\begin{table}[!htbp]", r"\caption{FTCS and LBM: fits of the crossover model to the 16-bit rows with $0.3\le\chi\le3$ "
         r"(RNE). Variants: a naive stencil, b update only, d Croci--Giles stencil; ``E'' adds $\nu$ up to 0.45. "
         r"$x=\chi z^{-q}$; $\chi^\ast=x_0$ in units of $x$.}", r"\begin{ruledtabular}",
         r"\begin{tabular}{lllcccc}", r"rows & $n$ & $x$ & $q$ (95\%) & $x_0$ & $p$ & rms \\ \hline"]
    for r in f["collapse"]:
        if r["rows"].startswith("c"):
            continue
        x = {"chi": r"$\chi$", "chi nu^-q": r"$\chi\nu^{-q}$", "chi N^-q": r"$\chi N^{-q}$"}[r["x"]]
        q = "--" if r["x"] == "chi" else f"${r['q']:+.2f}$ $[{r['q_ci'][0]:+.2f},{r['q_ci'][1]:+.2f}]$"
        rows = r["rows"].replace("(chi with k_h^2)", r"($\chi$ with $k_h^2$)")
        L.append(f"{rows} & {r['n']} & {x} & {q} & ${math.exp(r['x0']):.3g}$ & ${r['p']:.2f}$ & ${r['rms']:.3f}$ \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", "",
          r"\begin{table}[!htbp]", r"\caption{Prefactor $c=|\beta|\chi$ for $\chi\ge1$ (RNE, $|\beta|>2$ s.e.), FTCS and the LBM "
          r"rows at matched $(N,\nu,U,\text{format})$, and SR bias of FTCS ($z=\beta/\text{s.e.}$).}",
          r"\begin{ruledtabular}", r"\begin{tabular}{llcccc}",
          r"variant & format & rows & median $c$ FTCS & 90\% $c$ FTCS & median $c$ LBM \\ \hline"]
    for r in f["prefactor"]:
        if r["var"] == "c":
            continue
        L.append(f"{r['var']} & {r['prec']} & {r['n']} & ${r['median']:.3g}$ & ${r['q90']:.3g}$ & ${r['median_lbm']:.3g}$ \\\\")
    L += [r"\hline", r"variant & format & SR rows & median $\beta$ & max $|z|$ & rms $z$ \\ \hline"]
    for var in ("a", "b", "d"):
        for p in ("fp32", "fp16", "bf16"):
            s = [r for r in f["rows"] if r["var"] == var and r["prec"] == p and r["rounding"] == "sr"
                 and r["block"] == "L" and r["se"] and r["se"] > 0 and r["beta"] == r["beta"]]
            z = np.array([r["beta"] / r["se"] for r in s])
            L.append(f"{var} & {p} & {len(s)} & ${tex_num(float(np.median([r['beta'] for r in s])))}$ & "
                     f"${np.abs(z).max():.1f}$ & ${math.sqrt(np.mean(z**2)):.2f}$ \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    write("rec_ftcs.tex", L)


def supp_secondvar():
    """Appendix J: one row per fixed-chi scan and per amplitude scan (the full listings stay in the repository)."""
    sv = rj("second_var.json")["runs"]
    fmt = {"fp16": "FP16", "bf16": "BF16", "fp32": "FP32"}
    L = [r"\begin{table}[!htbp]", r"\caption{Fixed-$\chi$ scans (RNE, $U=0.01$): $N$ and $\omega$ varied at fixed $\chi$, one row "
         r"per scan. $\chi^2$ and $p$ test a constant $\beta$ over the rows of the scan.}", r"\begin{ruledtabular}",
         r"\begin{tabular}{lllcccc}",
         r"flow & format & $\chi$ & $N$ & $\omega$ & $\beta$ range & $\chi^2$/dof, $p$ \\ \hline"]
    for r in sv["fixed_chi"]:
        ns = [x[0] for x in r["rows"]]
        om = [x[1] for x in r["rows"]]
        b = [x[2] for x in r["rows"]]
        L.append(f"{r['flow']} & {fmt[r['prec']]} & {r['chi']:g} & {min(ns)}--{max(ns)} & {min(om):.3f}--{max(om):.3f} & "
                 f"${min(b):+.3f}$ to ${max(b):+.3f}$ & {r['chi2']:.0f}/{r['k'] - 1}, ${tex_num(r['p'], 2)}$ \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", "",
          r"\begin{table}[!htbp]", r"\caption{Amplitude scans at fixed $(N,\omega)$, shear wave, $U=0.0025$--$0.04$, one row per "
          r"scan; $p$ tests a constant $\beta$.}", r"\begin{ruledtabular}", r"\begin{tabular}{lccccc}",
          r"format & $N$ & $\omega$ & $\chi$ & $\beta$ range & $p$ \\ \hline"]
    for r in sv["u_scan"]:
        b = [x[1] for x in r["rows"]]
        L.append(f"{fmt[r['prec']]} & {r['n']} & {r['omega']:.3g} & ${tex_num(r['chi'])}$ & ${tex_num(min(b))}$ to "
                 f"${tex_num(max(b))}$ & ${tex_num(r['p'], 2)}$ \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    write("rec_secondvar.tex", L)


def supp_ghost():
    fit = rj("theory_fit.json")
    names = {"chi": r"$\chi$", "chi / sqrt(nu)": r"$\chi/\sqrt\nu$", "chi D_OU": r"$\chi D$", "chi gP": r"$\chi g_\Pi$",
             "chi gQ": r"$\chi g_Q$", "chi g": r"$\chi g$", "chi nu^-q": r"$\chi\nu^{-q}$", "chi g^q": r"$\chi g^{q}$",
             "chi sqrt(D_OU(sigma)^2 + D_OU(sigma_m)^2)": r"$\chi(D_\sigma^2+D_{\sigma_m}^2)^{1/2}$"}
    L = [r"\begin{table}[!htbp]", r"\caption{LBM column runs: crossover fits on candidate variables. $D=[\sigma(2-\sigma)]^{-1/2}$; "
         r"$g_\Pi$, $g_Q$ measured free amplitudes (ulp), $g=(g_\Pi^2+g_Q^2)^{1/2}$. ``crossover'': BGK rows with "
         r"$0.3\le\chi\le3$; ``all'': BGK, noise and TRT rows with $\chi\le3$ and $-1.1\le\beta\le0.1$.}",
         r"\begin{ruledtabular}", r"\begin{tabular}{llccccc}", r"set & $x$ & rows & $q$ (95\%) & $x_0$ & $p$ & rms \\ \hline"]
    for st in ("crossover", "all"):
        for k, r in fit[st].items():
            q = f"${r['q']:+.2f}$ $[{r['q_lo']:+.2f},{r['q_hi']:+.2f}]$" if "q" in r else "--"
            L.append(f"{st} & {names[k]} & {r['n']} & {q} & ${r['x0']:.3g}$ & ${r['p']:.2f}$ & ${r['rms']:.3f}$ \\\\")
    L += [r"\hline", r"\multicolumn{7}{l}{Out of sample, predicted from the crossover fit (rms of $\beta$):} \\"]
    for k, r in fit["out_of_sample"].items():
        L.append(f"{k} & & {r['rows']} & \\multicolumn{{4}}{{l}}{{$\\chi/\\sqrt\\nu$ ${r['rms_sqrtnu']:.3f}$, "
                 f"$\\chi g$ ${r['rms_g']:.3f}$, unchanged $\\beta$ ${r['rms_same']:.3f}$}} \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    write("rec_ghost.tex", L)


def main():
    supp_ftcs()
    supp_secondvar()
    kn_bounds()
    pts, lost = lbm_rows()
    decaying_numbers(pts, lost)
    ftcs_numbers()
    fig_ftcs_lbm(pts)
    ghost_numbers_and_fig()
    forced_numbers_and_fig()
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    with open(os.path.join(OUT, "data", "v5_numbers.md"), "w", encoding="utf-8") as fh:
        fh.write("# Derived numbers of the v5 manuscript (paper/scripts/v5_figures.py)\n\n" + "\n".join(LINES) + "\n")
    print("\n".join(LINES))


if __name__ == "__main__":
    main()

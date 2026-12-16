"""Figures 1-3 of the paper.

    git show origin/main:results/sweep.json > sweep.json
    git show <computation commit>:results/poiseuille.md > poiseuille.md
    uv run --no-project --with matplotlib --with numpy python paper/scripts/figures.py sweep.json paper poiseuille.md paper/data/chi_points.json paper-letter

LaTeX (MiKTeX) must be on PATH: all text is typeset by LaTeX in Computer Modern, as in the manuscript.
Fig. 1 (fig_holes.pdf) is computed from Eq. (2) and the rounding rule alone;
the measured points and all of Fig. 3 (fig_layers.pdf) come from sweep.json.

APS figure rules applied: one-column width (3 3/8 in) at final size (included without scaling),
smallest characters >= 2 mm (9 pt Computer Modern numerals are 2.0 mm high), lines >= 0.5 pt,
black text and axes, format colors with distinct gray levels plus distinct markers,
explanatory text in the captions.
"""

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

WIDTH = 3.375  # in, one APS column
# Format colors ordered dark -> light in grayscale (luma about 45, 120, 175).
COLOR = {"fp32": "#08306b", "fp16": "#d55e00", "bf16": "#74c0ee"}
LABEL = {"fp32": "FP32", "fp16": "FP16", "bf16": "BF16"}
MARKER = {"fp16": "o", "bf16": "s"}
P = {"fp32": 24, "fp16": 11, "bf16": 8}  # significand bits incl. the hidden one
INK = "black"
SHADE = "#bdbdbd"  # light gray, used only where it encodes data
LW = 0.8  # default data line width (pt), >= 0.5 pt
FS = 9  # pt, every character on the figures

plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.titlesize": FS,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "lines.linewidth": LW,
    # Full black box with inward ticks on all four sides (physics convention).
    "axes.spines.top": True, "axes.spines.right": True, "pdf.fonttype": 42,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.top": True, "ytick.minor.right": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.0,
    # Typeset all text with LaTeX in Computer Modern, the body font of the revtex manuscript.
    "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
})

SQRT3 = np.sqrt(3.0)
ETA = 1e-2  # target viscosity accuracy of the map
U0 = 1e-2  # velocity amplitude of the sweep
H_CH = 32  # channel width (cells) for the forced-flow RNE floor
KN_MAX = 1 / (2 * SQRT3)  # omega = 1


def round_p(x, p):
    """Round to nearest even with a p-bit significand (normal range only)."""
    m, e = np.frexp(x)  # x = m 2^e, 0.5 <= m < 1
    return np.ldexp(np.round(np.ldexp(m, p)), e - p)  # np.round is half-to-even


def nu(omega):
    return (2.0 - omega) / (6.0 * omega)


def sigma_of_kn(kn):
    """sigma = 2 - omega with tau - 1/2 = sqrt(3) Kn_Delta."""
    return 2 * SQRT3 * kn / (0.5 + SQRT3 * kn)


def kn_of_omega(w):
    with np.errstate(divide="ignore"):
        return (2 - w) / (2 * SQRT3 * w)


def omega_bound(kn, u):
    """Worst-case |dnu/nu| when omega in [1, 2) is rounded to nearest: |d omega| <= u."""
    s = sigma_of_kn(kn)
    return 2 * u / ((2 - s) * s)


def kn_floor(u, eta=ETA):
    """Smallest Kn_Delta (with omega >= 1) whose worst-case omega-rounding error is eta; bisection in log."""
    lo, hi = 1e-12, KN_MAX
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if omega_bound(mid, u) > eta else (lo, mid)
    return hi


def sweep_points(runs, f):
    """Integer weights, SR, omega rounded, shifting on: the runs that resolve the coefficient bias."""
    return [r for r in runs if r["cfg"]["precision"] == f and r["cfg"]["rounding"] == "sr"
            and r["cfg"]["relax"] == "omega" and r["cfg"]["weights"] == "int36" and r["cfg"]["shift"]]


def format_key(marked=False, formats=("fp32", "fp16", "bf16")):
    """Color key; with marked=True the 16-bit entries also show their measurement marker."""
    handles = [Line2D([], [], color=COLOR[f], lw=1.5,
                      marker=MARKER.get(f) if marked else None, ms=6, mfc=COLOR[f], mec=INK, mew=0.8)
               for f in formats]
    return handles, [LABEL[f] for f in formats]


def fig_holes(runs, out):
    kn = np.logspace(-4, np.log10(KN_MAX), 6000)
    sigma = sigma_of_kn(kn)
    omega = 2.0 - sigma
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6), constrained_layout=True)
    for f in ("fp32", "fp16", "bf16"):
        p = P[f]
        u = 2.0 ** -p
        stair = np.abs(nu(round_p(omega, p)) / nu(omega) - 1.0)
        flat = np.abs(nu(2.0 - round_p(sigma, p)) / nu(omega) - 1.0)
        ax.plot(kn, stair, color=COLOR[f], lw=0.5, solid_joinstyle="miter")
        ax.plot(kn, flat, color=COLOR[f], lw=0.5, ls=(0, (1, 1.5)))
        ax.plot(kn, 2 * u / (omega * sigma), color=INK, lw=1.0, ls="--")
    for f in ("fp16", "bf16"):
        for r in sweep_points(runs, f):
            ax.errorbar(SQRT3 * nu(r["omega"]), abs(r["bias"]), yerr=r["bias_err"], fmt=MARKER[f], ms=6,
                        mfc=COLOR[f], mec=INK, mew=0.8, ecolor=INK, elinewidth=0.8, capsize=2, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, KN_MAX)
    ax.set_ylim(1e-10, 3)
    ax.set_xlabel(r"$\mathrm{Kn}_\Delta$")
    ax.set_ylabel(r"$|\delta\nu/\nu|$")
    ax.tick_params(axis="x", which="both", top=False)  # the top side carries the omega axis
    sec = ax.secondary_xaxis("top", functions=(lambda k: 2 - sigma_of_kn(k), kn_of_omega))
    sec.tick_params(direction="in")
    sec.set_ticks([1.0, 1.9, 1.99, 1.999], ["1", "1.9", "1.99", "1.999"])
    sec.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    sec.set_xlabel(r"$\omega$")
    h, l = format_key(marked=True)
    h += [Line2D([], [], color=INK, lw=0.8), Line2D([], [], color=INK, lw=0.8, ls=(0, (1, 1.5))),
          Line2D([], [], color=INK, lw=1.0, ls="--")]
    l += [r"$\omega$ rounded", r"$\sigma$ rounded", r"bound"]
    fig.legend(h, l, loc="outside lower center", ncol=2)
    fig.savefig(out)


def fig_map(runs, out):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 7.6), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.15, 1]})
    # (a) Re_Delta - Ma_Delta plane
    re = np.logspace(-2, 5, 400)
    lo_ma, hi_ma = 1e-3, 1.0
    for kn in 10.0 ** np.arange(-6, 1):
        ax.plot(re, kn * re, color=SHADE, lw=0.5, zorder=1)
        r_lab = hi_ma / kn / 1.8
        if 3e-2 < r_lab < 5e4 and kn >= 1e-4:
            ax.text(r_lab, hi_ma / 1.8, f"$10^{{{int(np.log10(kn))}}}$", color=INK,
                    rotation=36, ha="center", va="center", zorder=2, bbox=dict(fc="white", ec="none", pad=0.2))
    floors = {f: kn_floor(2.0 ** -P[f]) for f in ("bf16", "fp16", "fp32")}
    for f, k in floors.items():
        # granularity of a rounded omega: a line, not an excluded region
        ax.plot(re, k * re, color=COLOR[f], lw=0.8, ls=GRAN, zorder=3)
        k2 = 2.0 ** -P[f] / (4 * SQRT3)  # omega rounds to 2 below sigma ~ u
        ax.plot(re, k2 * re, color=COLOR[f], lw=0.6, zorder=3)
    for f in ("fp16", "bf16"):  # RNE floor of a steady forced channel, Kn >= sqrt(3) u H^2 / 8
        k = SQRT3 * 2.0 ** -P[f] * H_CH ** 2 / 8
        ax.plot(re, k * re, color=COLOR[f], lw=1.5, zorder=4)
    kl = 0.1 * 32 / (2 * np.pi)  # Kn_L <= 0.1 at a wavelength of 32 cells
    ax.fill_between(re, np.clip(kl * re, lo_ma, hi_ma), hi_ma, color=SHADE, alpha=0.5, lw=0, zorder=0)
    ax.plot(re, kl * re, color=INK, lw=0.8, ls="-.", zorder=3)
    for m, ls in ((0.1, "--"), (0.3, ":")):
        ax.axhline(m, color=INK, lw=0.8, ls=ls, zorder=3)
    for w in (1.9, 1.99):
        ax.plot(U0 / nu(w), SQRT3 * U0, marker="D", ms=5, color=INK, ls="", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e5)
    ax.set_ylim(lo_ma, hi_ma)
    ax.set_xlabel(r"$\mathrm{Re}_\Delta$")
    ax.set_ylabel(r"$\mathrm{Ma}_\Delta$")
    ax.set_title("(a)", loc="left")
    h, l = format_key()
    h += [Line2D([], [], color=INK, lw=1.5), Line2D([], [], color=INK, lw=0.8, ls=GRAN),
          Line2D([], [], color=INK, lw=0.6), Line2D([], [], color=INK, lw=0.8, ls="-."),
          Line2D([], [], color=INK, lw=0.8, ls="--"), Line2D([], [], color=INK, lw=0.8, ls=":"),
          Line2D([], [], color=INK, marker="D", ms=5, ls="")]
    l += [rf"$\chi=1$, $H={H_CH}$", r"$2\epsilon_{\mathsf{u}}/(\omega\sigma)=1\%$", r"$\tilde\omega=2$",
          r"$\mathrm{Kn}_L=0.1$", r"$\mathrm{Ma}_\Delta=0.1$", r"$\mathrm{Ma}_\Delta=0.3$", "sweep"]
    ax.legend(h, l, loc="upper left", bbox_to_anchor=(-0.18, -0.15), ncol=2)
    # (b) measured omega-rounding bias in units of u vs Kn_Delta
    kn = np.logspace(-4, np.log10(KN_MAX), 3000)
    w = 2.0 - sigma_of_kn(kn)
    for f in ("fp16", "bf16"):
        u = 2.0 ** -P[f]
        bx.plot(kn, np.abs(nu(round_p(w, P[f])) / nu(w) - 1.0) / u, color=COLOR[f], lw=0.5)
    bx.plot(kn, omega_bound(kn, 1.0), color=INK, lw=1.0, ls="--")
    bx.plot(kn, 2.0 / w, color=INK, lw=1.0, ls=":")
    for f in ("fp16", "bf16"):
        u = 2.0 ** -P[f]
        for r in sweep_points(runs, f):
            bx.errorbar(SQRT3 * nu(r["omega"]), abs(r["bias"]) / u, yerr=r["bias_err"] / u, fmt=MARKER[f], ms=6,
                        mfc=COLOR[f], mec=INK, mew=0.8, ecolor=INK, elinewidth=0.8, capsize=2, zorder=5)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(1e-4, KN_MAX)
    bx.set_ylim(1e-2, 3e3)
    bx.set_xlabel(r"$\mathrm{Kn}_\Delta$")
    bx.set_ylabel(r"$|\delta\nu/\nu|/\epsilon_{\mathsf{u}}$")
    bx.set_title("(b)", loc="left")
    h, l = format_key(marked=True, formats=("fp16", "bf16"))
    h += [Line2D([], [], color=INK, lw=1.0, ls="--"), Line2D([], [], color=INK, lw=1.0, ls=":")]
    l += [r"$2/(\omega\sigma)$", r"$\sigma$: $2/\omega$"]
    bx.legend(h, l, loc="upper left", bbox_to_anchor=(-0.18, -0.15), ncol=2)
    fig.savefig(out)


COLUMNS = [  # (label, rounding, relax, weights)
    ("$\\tilde w_i$\nRNE\n$\\omega$", "rne", "omega", "rounded"),
    ("$\\times36$\nRNE\n$\\omega$", "rne", "omega", "int36"),
    ("$\\times36$\nSR\n$\\omega$", "sr", "omega", "int36"),
    ("$\\times36$\nSR\n$\\sigma$", "sr", "sigma", "int36"),
]


def fig_layers(runs, out):
    sel = [r for r in runs if r["case"] == "shear" and r["n"] == 32 and r["cfg"]["shift"]]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), constrained_layout=True)
    top = 30.0
    for j, f in enumerate(("fp16", "bf16")):
        dx = -0.14 if j == 0 else 0.14
        for i, (_, rnd, relax, w) in enumerate(COLUMNS):
            r = next(r for r in sel if r["cfg"]["precision"] == f and r["cfg"]["rounding"] == rnd
                     and r["cfg"]["relax"] == relax and r["cfg"]["weights"] == w)
            x = i + dx
            ax.plot([x - 0.11, x + 0.11], [abs(r["pred"])] * 2, color=COLOR[f], lw=2.5, solid_capstyle="butt")
            b, e = r["bias"], r["bias_err"]
            if not np.isfinite(b):
                ax.annotate("", xy=(x, top), xytext=(x, top / 4),
                            arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
            elif abs(b) > 2 * e:  # open marker: beta > 0 (decay too fast), filled: beta < 0
                ax.errorbar(x, abs(b), yerr=e, fmt=MARKER[f], ms=6, mfc="white" if b > 0 else COLOR[f],
                            mec=COLOR[f] if b > 0 else INK, mew=0.8, ecolor=INK, elinewidth=0.8, capsize=2, zorder=5)
            else:  # not resolved: plot the 2 s.e. upper bound
                ax.plot(x, 2 * e, marker="v", ms=7, mfc=COLOR[f], mec=INK, mew=0.8, ls="", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, top)
    ax.set_xlim(-0.5, len(COLUMNS) - 0.5)
    ax.set_xticks(range(len(COLUMNS)), [c[0] for c in COLUMNS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(r"$|\beta|$")
    handles = [Line2D([], [], marker=MARKER[f], ls="", mfc=COLOR[f], mec=INK, mew=0.8, ms=6) for f in ("fp16", "bf16")]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.8, ms=6),
                Line2D([], [], color=INK, lw=2.5, solid_capstyle="butt"),
                Line2D([], [], marker="v", ls="", mfc="white", mec=INK, mew=0.8, ms=7)]
    ax.legend(handles, ["FP16", "BF16", r"$\beta>0$", "prediction", "bound"], loc="upper right", ncol=2)
    fig.savefig(out)


def read_poiseuille(md):
    """Rows of results/poiseuille.md, sections M (main) and U (amplitude scan), as dicts."""
    rows, sec, H, om, U = [], None, None, None, None
    head = None
    for line in open(md, encoding="utf-8"):
        line = line.strip()
        m = re.match(r"### M: H=(\d+) omega=([\d.]+) U=([\d.]+)", line)
        if m:
            sec, H, om, U = "M", int(m[1]), float(m[2]), float(m[3])
            continue
        if line.startswith("## U:"):
            sec = "U"
            continue
        if line.startswith("## "):
            sec = None
            continue
        if sec is None or not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("precision", "omega"):
            head = cells
            continue
        r = dict(zip(head, cells))
        r["sec"] = sec
        if sec == "M":
            r.update(H=H, omega=om, U=U)
        else:
            r.update(H=16, omega=float(r["omega"]), U=float(r["U"]))
        for k in ("chi", "q", "+-"):
            r[k] = float(r[k]) if k in r else float("nan")
        rows.append(r)
    return rows


def fig_poiseuille(md, out):
    rows = read_poiseuille(md)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 6.4), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.25, 1]})
    hm = {8: "o", 16: "s", 32: "^", 64: "D", 128: "v"}
    sel = [r for r in rows if r["precision"] in COLOR and r["rounding"] == "rne"
           and r.get("relax", "sigma") == "sigma" and r.get("weights", "int36") == "int36"
           and r.get("s", "0") == "0" and np.isfinite(r["q"])]
    for r in sel:
        ax.plot(r["chi"], abs(r["q"]), marker=hm[r["H"]], ls="", ms=6 if r["sec"] == "M" else 4,
                mfc=COLOR[r["precision"]] if r["sec"] == "M" else "white", mec=COLOR[r["precision"]]
                if r["sec"] == "U" else INK, mew=0.8, zorder=5)
    for r in sel:  # runs above the plotted range: arrow at the top edge
        if abs(r["q"]) > 3:
            ax.annotate("", xy=(r["chi"], 2.9), xytext=(r["chi"], 0.9), zorder=6,
                        arrowprops=dict(arrowstyle="->", color=COLOR[r["precision"]], lw=1.0))
    chi = np.logspace(-3.2, 5.5, 400)
    ax.plot(chi, 1 / chi, color=INK, lw=1.0, ls="--", zorder=3)
    ax.plot(chi, 0.2 / chi, color=INK, lw=1.0, ls=":", zorder=3)
    st = chi[chi < 1]
    ax.plot(st, 1 - st, color=INK, lw=1.0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** -3.2, 10 ** 5.5)
    ax.set_ylim(1e-7, 3)
    ax.set_xlabel(r"$\chi=8\nu/(H^2\epsilon_{\mathsf{u}})$")
    ax.set_ylabel(r"$|q|$")
    ax.set_title("(a)", loc="left")
    h, l = format_key()
    h += [Line2D([], [], marker=hm[k], ls="", mfc=MUTED_FILL, mec=INK, mew=0.8, ms=6) for k in (8, 16, 32)]
    l += [f"$H={k}$" for k in (8, 16, 32)]
    h += [Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=INK, lw=1.0, ls="--"),
          Line2D([], [], color=INK, lw=1.0, ls=":")]
    l += [r"stall, $1-\chi$", r"$1/\chi$", r"$0.2/\chi$"]
    ax.legend(h, l, loc="lower left", ncol=2, borderaxespad=0.3)
    # (b) q vs H at fixed omega, RNE and SR, sigma form
    cases = [("fp16", 1.9), ("bf16", 1.5)]
    kn = {1.5: r"9.6\times10^{-2}", 1.9: r"1.5\times10^{-2}"}
    for f, om in cases:
        for rnd, ls, mfc in (("rne", "-", COLOR[f]), ("sr", "--", "white")):
            pts = sorted((r for r in rows if r["sec"] == "M" and r["precision"] == f and r["omega"] == om
                          and r["rounding"] == rnd and r["relax"] == "sigma" and r["weights"] == "int36"),
                         key=lambda r: r["H"])
            Hs = [r["H"] for r in pts]
            qs = [r["q"] for r in pts]
            es = [r["+-"] if np.isfinite(r["+-"]) else 0.0 for r in pts]
            bx.errorbar(Hs, qs, yerr=es, color=COLOR[f], ls=ls, lw=1.0, marker=MARKER[f], ms=6, mfc=mfc,
                        mec=INK, mew=0.8, ecolor=INK, elinewidth=0.8, capsize=2,
                        label=rf"{LABEL[f]}, {rnd.upper()}, $\mathrm{{Kn}}_\Delta={kn[om]}$")
    bx.axhline(0, color=INK, lw=0.6)
    hs = sorted({r["H"] for r in rows if r["sec"] == "M"})
    bx.set_xscale("log", base=2)
    bx.set_xticks(hs, [str(h) for h in hs])
    bx.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bx.set_xlim(hs[0] / 1.15, hs[-1] * 1.15)
    bx.set_ylim(-1.75, 0.2)  # room for the legend below the data
    bx.set_xlabel(r"$H$")
    bx.set_ylabel(r"$q$")
    bx.set_title("(b)", loc="left")
    bx.legend(loc="lower left", ncol=1, borderaxespad=0.3)
    fig.savefig(out)


MUTED_FILL = "#bdbdbd"
GRAN = (0, (3, 1, 1, 1, 1, 1))  # dash-dot-dot: the omega granularity line of the map
FLOW_MARK = {"decaying": "o", "kolmogorov": "s", "channel": "^"}


def fig_chi(points_json, out):
    """|err| vs chi for RNE runs from rest: decaying modes, Kolmogorov flow, channel (paper/data/chi_*.json)."""
    pts = json.load(open(points_json, encoding="utf-8"))["points"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3), constrained_layout=True)
    for p in pts:
        if p["prec"] not in COLOR or abs(p["err"]) <= 0:
            continue
        open_mark = p["flow"] == "decaying"
        ax.plot(p["chi"], min(abs(p["err"]), 2.5), marker=FLOW_MARK[p["flow"]], ls="", ms=4.5,
                mfc="white" if open_mark else COLOR[p["prec"]], mec=COLOR[p["prec"]] if open_mark else INK,
                mew=0.8, zorder=5 if p["flow"] != "decaying" else 4)
    chi = np.logspace(-4.2, 5.5, 400)
    ax.plot(chi, 0.5 / chi, color=INK, lw=1.0, ls="--", zorder=3)
    ax.plot(chi, 0.02 / chi, color=INK, lw=1.0, ls=":", zorder=3)
    ax.axhline(1.0, color=INK, lw=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** -4.2, 10 ** 5.5)
    ax.set_ylim(1e-8, 3)
    ax.set_xlabel(r"$\chi$")
    ax.set_ylabel(r"$|\beta|$, $|q|$")
    h, l = format_key()
    h += [Line2D([], [], marker=FLOW_MARK[k], ls="", mfc="white" if k == "decaying" else MUTED_FILL,
                 mec=INK, mew=0.8, ms=5) for k in ("decaying", "kolmogorov", "channel")]
    l += ["decaying", "Kolmogorov", "channel"]
    h += [Line2D([], [], color=INK, lw=1.0, ls="--"), Line2D([], [], color=INK, lw=1.0, ls=":")]
    l += [r"$0.5/\chi$", r"$0.02/\chi$"]
    ax.legend(h, l, loc="lower left", ncol=2, borderaxespad=0.3)
    fig.savefig(out)


def fig_chi_decaying(points_json, out):
    """Letter figure: |beta| vs chi = nu |k|^2 / eps_u for the RNE decaying runs only (open: beta > 0)."""
    pts = [p for p in json.load(open(points_json, encoding="utf-8"))["points"] if p["flow"] == "decaying"]
    mark = {"fp32": "D", **MARKER}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), constrained_layout=True)
    for p in pts:
        if p["prec"] in COLOR and abs(p["err"]) > 0:
            pos = p["err"] > 0
            ax.plot(p["chi"], min(abs(p["err"]), 2.5), marker=mark[p["prec"]], ls="", ms=4.5,
                    mfc="white" if pos else COLOR[p["prec"]], mec=COLOR[p["prec"]] if pos else INK, mew=0.8, zorder=5)
    chi = np.logspace(-3.5, 5, 400)
    ax.plot(chi, 0.02 / chi, color=INK, lw=1.0, ls="--", zorder=3)
    ax.axhline(1.0, color=INK, lw=0.6, zorder=2)
    ax.axvline(1.0, color=INK, lw=0.5, ls=":", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** -3.5, 1e5)
    ax.set_ylim(1e-8, 3)
    ax.set_xlabel(r"$\chi=\nu|\mathbf{k}|^2/\epsilon_{\mathsf{u}}$")
    ax.set_ylabel(r"$|\beta|$")
    h = [Line2D([], [], marker=mark[f], ls="", mfc=COLOR[f], mec=INK, mew=0.6, ms=5) for f in ("fp32", "fp16", "bf16")]
    l = [LABEL[f] for f in ("fp32", "fp16", "bf16")]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.8, ms=5),
          Line2D([], [], color=INK, lw=1.0, ls="--")]
    l += [r"$\beta>0$", r"$0.02/\chi$"]
    ax.legend(h, l, loc="lower left", ncol=1, borderaxespad=0.3)
    fig.savefig(out)


def main(src, outdir, poiseuille_md=None, chi_json=None, letter_dir=None):
    if poiseuille_md:
        fig_poiseuille(poiseuille_md, f"{outdir}/fig_poiseuille.pdf")
    if chi_json:
        fig_chi(chi_json, f"{outdir}/fig_chi.pdf")
        if letter_dir:
            fig_chi_decaying(chi_json, f"{letter_dir}/fig_chi_decaying.pdf")
    runs = json.load(open(src, encoding="utf-8"))
    ref = {(r["case"], r["n"], r["omega"]): r["lam"] for r in runs if r["cfg"]["precision"] == "fp64"}
    for r in runs:
        lam0 = ref[(r["case"], r["n"], r["omega"])]
        r["bias"] = r["lam"] / lam0 - 1.0 if r["lam"] is not None else float("nan")
        r["bias_err"] = r["lam_err"] / lam0 if r["lam_err"] is not None else float("nan")
    fig_holes(runs, f"{outdir}/fig_holes.pdf")
    fig_layers(runs, f"{outdir}/fig_layers.pdf")
    fig_map(runs, f"{outdir}/fig_map.pdf")


if __name__ == "__main__":
    main(*sys.argv[1:6])

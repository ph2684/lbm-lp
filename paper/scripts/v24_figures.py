"""v24: Figs. 3 and 4 in the standard quantities (notes/v24-design.md, sections 11 and 12), in the layout and marker code
of paper/scripts/v21_figures.py.

    uv run --no-project --with numpy --with scipy --with matplotlib python paper/scripts/v24_figures.py
        -> paper/fig_v24_line.pdf (fig:size, was fig_v21_line), paper/fig_v24_square.pdf (fig:square, was
           fig_v22_square) (and .png), paper/data/v24_figures.json

fig_v24_line: 1 x N, delta form, omega = 1.95 (G3): (a) theta_rms of the fully 16-bit scheme with and without the
correction and of the mixed-precision scheme, with (1/3)^(1/2) times the law of (b) and Eq. (walk) with D = D_st; (b) the scatter of dnu = -ln(1 + a) of the two corrected schemes, with
Eq. (sd) (kappa_st averaged over the decay time) and k^2/12.
fig_v24_square: N x N at 1.95 without a uniform flow, the cells pooled as in paper/scripts/v22_numbers.py: (a) the scatter
of dnu of both schemes with Eq. (sd) (kappa = 3 gamma / 8) and k^2/12; (b) the mean viscosity error with the flow across
against nu on 38 x 38 nodes (v21_numbers.inventory with the loss replaced by 100 <dnu>).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import v21_figures as FIG  # noqa: E402
import v24_numbers as VN  # noqa: E402

N, V, W, F, plt = FIG.N, FIG.V, FIG.W, FIG.F, FIG.plt
REF, LAW, TRI, MS_T, key, logN, FMT = FIG.REF, FIG.LAW, FIG.TRI, FIG.MS_T, FIG.key, FIG.logN, FIG.FMT
ARMS = (("16-bit corr", True, 1.06, TRI), ("mixed", False, 1.0, TRI), ("16-bit uncorr", None, 1.0, "x"))


def legend(fig, arms, **kw):
    h, lab = [], []
    names = {"16-bit corr": "", "mixed": "mixed", "16-bit uncorr": "without the correction"}
    for arm, fill, _, mk in arms:
        for prec, fname in FMT:
            h.append(key(mk, prec, fill, MS_T if fill is not None else 3.6))
            lab.append(f"{names[arm]}, {fname}" if names[arm] else fname)
    fig.legend(h, lab, fontsize=6, frameon=False, handlelength=1.8, handletextpad=0.3, **kw)


def points(ax, rows, prec, arms, q):
    col = F.COLOR[prec]
    for arm, fill, dx, mk in arms:
        sel = sorted((d for d in rows if d["prec"] == prec and d["arm"] == arm), key=lambda d: d["N"])
        kw = dict(mec=col, mfc=col if fill else "white") if fill is not None else dict(color=col)
        ax.plot([d["N"] * dx for d in sel], [d[q] for d in sel], ls="none", marker=mk,
                ms=MS_T if fill is not None else 3.6, mew=0.7, **kw)


def fig_line(C):
    g3 = [r for r in C.rows if r["spec"]["blk"] == "G3" and not any(N.flow(r["spec"]))]
    out = {}
    VN.L16.block_L([dict(r, spec=dict(r["spec"], blk="L")) for r in g3], out, [])
    rows = [d for d in out["L"]["rows"] if abs(d["om"] - N.OA) < 1e-3]
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.45))
    nn = np.geomspace(10, 250, 60)
    for prec in ("bf16", "fp16"):
        points(axs[0], rows, prec, ARMS, "theta_rms")
        points(axs[1], rows, prec, ARMS[:2], "sd_a")
        law = [W.EPS[prec] * math.sqrt(np.mean([W.floor(prec, int(n), 0.08 * math.exp(-t))["kappa"]
                                                for t in np.linspace(0, 1, 6)]) * n
                                       / (4 * math.pi**2 * W.nu_of(1.9499))) for n in nn]
        axs[1].plot(nn, law, color=F.COLOR[prec], **dict(LAW, zorder=3))
        # (a): the phase of the corrected runs, (1/3)^(1/2) times the law of (b) (kicks of variance kappa / 3), and
        # Eq. (walk) with D = D_st over one decay time for the runs without the correction; both edge to edge as in (b)
        axs[0].plot(nn, [x / math.sqrt(3) for x in law], color=F.COLOR[prec], **dict(LAW, zorder=3))
        walk = [VN.L16.walk_pred(prec, int(round(n)), 0.08, N.OA, 1 / (VN.L16.nu_of(N.OA) * (2 * math.pi / n) ** 2))
                for n in nn]
        axs[0].plot(nn, walk, color=F.COLOR[prec], **dict(LAW, ls="--", zorder=3))
    axs[1].plot(nn, math.pi**2 / 3 / nn**2, **REF)
    for ax, lab, t in ((axs[0], r"$\hat\theta_{\mathrm{rms}}$", "(a) phase error"),
                       (axs[1], r"scatter of $\delta_\nu$", r"(b) scatter of $\delta_\nu$")):
        logN(ax, 10, 250)
        ax.set_ylabel(lab)
        ax.set_title(t, loc="left", fontsize=8, pad=3)
    legend(fig, ARMS, loc="upper center", ncol=3, columnspacing=1.2, borderaxespad=0.1, labelspacing=0.3)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.8, bottom=0.17, wspace=0.45)
    V.save(fig, "fig_v24_line")
    keep = ("prec", "N", "arm", "theta_rms", "sd_a", "mean_a", "se_a", "e_tr", "sd_law", "theta_walk")
    return [{k: d[k] for k in keep if k in d} for d in rows]


def fig_square(C):
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.65))
    ax = axs[0]
    data = {"a": [], "b": []}
    n2 = np.geomspace(10, 150, 40)
    ax.plot(n2, math.pi**2 / 3 / n2**2, **REF)
    for prec in ("bf16", "fp16"):
        col = F.COLOR[prec]
        for mix, dx in ((False, 1.06), (True, 1.0)):
            a = [C.arm(C.find("G1", prec, n, n, N.OA, N.REST, arith="fp32" if mix else None, **N.CORR))
                 for n in N.NLIST]
            sd = [VN.stat_dnu(x.dA)["sd"] / 100 for x in a]
            ax.plot([n * dx for n in N.NLIST], sd, ls="none", marker=TRI, ms=MS_T, mew=0.7, mec=col,
                    mfc="white" if mix else col)
            data["a"] += [{"prec": prec, "N": n, "mix": mix, "sd_dnu": s, "n": x.n} for n, s, x in zip(N.NLIST, sd, a)]
        e = N.EPS[prec] * math.sqrt(N.KAP_ST / (4 * math.pi**2 * V.nu_of(1.9499)))
        ax.plot(n2, e + 0 * n2, color=col, **LAW)
    logN(ax, 10, 150)
    ax.set_ylabel(r"scatter of $\delta_\nu$")
    ax.set_title(r"(a) scatter of $\delta_\nu$", loc="left", fontsize=8, pad=3)
    ax = axs[1]
    _, P = N.inventory(C)  # N.loss patched: L is 100 <dnu>
    oms = (N.OA, N.OD, N.OB, N.OE, N.OC)
    for prec in ("bf16", "fp16"):
        col = F.COLOR[prec]
        for mix in (False, True):
            pts = []
            for om in oms:
                k = (prec, FIG.LAT_B, round(om, 4), N.AC, 0.08, "mix" if mix else "16", "mass+mom")
                if k in P:
                    pts.append((V.nu_of(om), P[k]["L"], P[k]["se"]))
            pts.sort()
            dx = 1.04 if mix else 0.96
            ax.errorbar([q[0] * dx for q in pts], [q[1] for q in pts], yerr=[q[2] for q in pts], ls="none",
                        color=col, marker=TRI, ms=MS_T, mew=0.7, mec=col, mfc="white" if mix else col,
                        elinewidth=0.6, capsize=1.2, zorder=3)
            data["b"] += [{"prec": prec, "N": FIG.LAT_B, "mix": mix, "nu": q[0], "dnu": q[1], "se": q[2]} for q in pts]
    ax.axhline(0, **REF)
    ax.set_xscale("log")
    ax.set_xlim(0.00075, 0.005)
    ax.set_xticks([0.001, 0.002, 0.004])
    ax.set_xticklabels(["0.001", "0.002", "0.004"])
    ax.minorticks_off()
    ax.set_ylim(-0.5, 7.2)
    ax.set_xlabel(r"$\nu$")
    ax.set_ylabel(r"$\langle\delta_\nu\rangle$ (\%)")
    ax.set_title(r"(b) mean of $\delta_\nu$", loc="left", fontsize=8, pad=3)
    legend(fig, ARMS[:2], loc="upper center", ncol=2, columnspacing=1.2, borderaxespad=0.1, labelspacing=0.3)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.153, wspace=0.45)
    V.save(fig, "fig_v24_square")
    return data


def main():
    VN.patch()
    rows, _ = VN.P.pooled_rows()
    C = VN.V22.run_blocks(sorted(rows, key=lambda r: r["key"]))
    data = {"fig_v24_line": fig_line(C), "fig_v24_square": fig_square(C)}
    ymax = max(d["dnu"] + d["se"] for d in data["fig_v24_square"]["b"])
    assert ymax < 7.2, ymax
    with open(os.path.join(ROOT, "paper", "data", "v24_figures.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1)
    print("fig_v24_line, fig_v24_square")


if __name__ == "__main__":
    main()

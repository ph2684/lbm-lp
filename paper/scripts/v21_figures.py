"""v21: the figures that the projected-collision records of v21b determine, drawn by the functions that drew them
before (paper/scripts/v18_figures.py fig_line, paper/scripts/v16_figures.py fig_rtn), in their layout, with one
marker code for Figs. 1-4 (below) and legends of markers only, each drawn as in the figure.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v21_figures.py
        -> paper/fig_v21_step.pdf (Fig. 1, was fig_v18_step), paper/fig_v21_walk.pdf (Fig. 2, was fig_v13_walk),
           paper/fig_v21_line.pdf (Fig. 3, was fig_v18_line), paper/fig_v21_square.pdf (Fig. 4, was fig_v18_square),
           paper/fig_v21_rtn.pdf (was fig_v16_rtn; not in the text) (and .png), paper/data/v21_figures.json

Data: results/v21b_runs.jsonl.gz through paper/scripts/v21_numbers.v16_out (G3 at omega = 1.95; G5 on 1 x N with
the projected collision, and its uncorrected RtN runs on N x N at rest for the open symbols of fig_v21_rtn).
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
import v16_figures as V  # noqa: E402
import v18_figures as W  # noqa: E402
import v21_numbers as N  # noqa: E402

F, plt = V.F, V.plt
REF = dict(color="0.3", lw=0.6, ls=":", zorder=1)  # equality lines, e_tr, zero
LAW = dict(lw=0.6, ls="-.", zorder=1)  # (4/3)^(1/2) x Eq. (sd), one line per format, in the format colour
# markers, the same in Figs. 1-4: colour = format; shape = collision (BGK circle, TRT square, delta form triangle, three
# unrelated shapes); fill = scheme (filled fully 16-bit, open mixed precision); cross = without the correction.
# Every legend entry is a marker as drawn, in its colour.
SHAPE = {"std": "o", "trt": "s", "proj": "^"}
TRI = SHAPE["proj"]
MS_T = 3.8  # the delta-form triangle: about the area of the circle at 3.2 and the square at 2.8
LAT_B = 38  # Fig. 4(b): one lattice, 38 x 38 nodes (all five rates in both formats and schemes)
WALK_MS = {"std": 3.0, "proj": 3.6}  # Fig. 2(b): one size per shape (the area of (a) scales with it)
FMT = (("fp16", "FP16"), ("bf16", "BF16"))


def key(marker, prec, fill, ms, mew=0.7, **kw):
    """A legend handle: the marker as drawn, filled (True), open (False) or a cross (None), in its format colour."""
    from matplotlib.lines import Line2D
    col = F.COLOR[prec]
    c = dict(color=col) if fill is None else dict(color=col, mec=kw.pop("mec", col), mfc=col if fill else "white")
    return Line2D([], [], ls="none", marker=marker, ms=ms, mew=mew, **c, **kw)


def decades(ax, lo, hi, step=1, xstep=None):
    """Log ticks on both axes: labels every ``step`` decades (``xstep`` on x, if given) between lo and hi, minor ticks
    at each decade."""
    from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullFormatter
    e0, e1 = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    minor = [10.0**e for e in range(e0, e1 + 1)]
    for axis, st in ((ax.xaxis, xstep or step), (ax.yaxis, step)):
        major = [10.0**e for e in range(e0, e1 + 1) if e % st == 0]
        axis.set_major_locator(FixedLocator(major))
        axis.set_major_formatter(LogFormatterSciNotation())
        axis.set_minor_locator(FixedLocator([t for t in minor if t not in major]))
        axis.set_minor_formatter(NullFormatter())


def logN(ax, lo, hi):
    """Log-log axes with N on x: standard log ticks (labels at the decades, minor ticks 2-9) from lo to hi."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(r"$N$")


def fig_line(L):
    """v18_figures.fig_line (Fig. 3) with the reference lines of this paper: e_tr dotted, the prediction dash-dotted and
    on top of the markers; the markers named in a legend to the right (the caption names the lines)."""
    fig, ax = plt.subplots(figsize=(F.WIDTH, 2.0))
    rows = [d for d in L["rows"] if abs(2 - d["om"] - 0.0501) < 2e-3]
    nn = np.geomspace(10, 250, 60)  # the whole axis: reference lines run from edge to edge
    ax.plot(nn, math.pi**2 / 3 / nn**2, **REF)
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        for arm, fill, dx, msym in (("16-bit corr", True, 1.06, TRI), ("mixed", False, 1.0, TRI),
                                    ("16-bit uncorr", None, 1.0, "x")):
            sel = sorted((d for d in rows if d["prec"] == prec and d["arm"] == arm), key=lambda d: d["N"])
            kw = dict(mec=col, mfc=col if fill else "white") if fill is not None else dict(color=col)
            ax.plot([d["N"] * dx for d in sel], [d["e_m"] for d in sel], ls="none", marker=msym,
                    ms=MS_T if fill is not None else 3.6, mew=0.7, **kw)
        law = [W.EPS[prec] * math.sqrt(4 / 3 * np.mean([W.floor(prec, int(n), 0.08 * math.exp(-t))["kappa"]
                                                         for t in np.linspace(0, 1, 6)]) * n
                                       / (4 * math.pi**2 * W.nu_of(1.9499))) for n in nn]
        ax.plot(nn, law, color=col, **dict(LAW, zorder=3))
    ax.set_ylabel(r"$e_{\mathrm m}$")
    logN(ax, 10, 250)
    h, lab = [], []  # markers only; the caption names the lines
    for mk, fill, name in ((TRI, True, ""), (TRI, False, "mixed"), ("x", None, "without the correction")):
        for prec, fname in FMT:
            h.append(key(mk, prec, fill, MS_T if fill is not None else 3.6))
            lab.append(f"{name}, {fname}" if name else fname)  # fully 16-bit: the format alone
    fig.legend(h, lab, fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(0.495, 0.55), handlelength=1.8,
               handletextpad=0.4, labelspacing=0.35)
    fig.subplots_adjust(left=0.15, right=0.48, top=0.96, bottom=0.2)
    V.save(fig, "fig_v21_line")


def fig_rtn(R):
    """v16_figures.fig_rtn with the N x N reference passed in (it read the irb blocks C4 and R); not in the text."""
    fig, ax = plt.subplots(figsize=(F.WIDTH * 0.62, 1.9))
    ref = {}
    for k, v in R["nxn"].items():
        prec, n = k.split()
        ref.setdefault(prec, {})[int(n)] = -100 * v
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        sel = sorted((d for d in R["rows"] if d["prec"] == prec), key=lambda d: d["N"])
        ax.plot([d["N"] for d in sel], [-100 * d["bias"] for d in sel], ls="-", lw=0.6, color=col, marker=mk, ms=3.6,
                mew=0.7, mec=col, mfc=col)
        r = ref.get(prec, {})
        ax.plot(sorted(r), [r[n] for n in sorted(r)], ls="none", marker=mk, ms=4.2, mew=0.7, mec=col, mfc="white")
    ax.set_xscale("log")  # the dotted N^2 guide of v16 is gone (v21.0.18: the text claims growth, not an exponent)
    ax.set_yscale("log")
    ax.set_xticks([24, 48, 96, 192])
    ax.set_xticklabels(["24", "48", "96", "192"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"amplitude loss (\%)")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.96, bottom=0.21)
    V.save(fig, "fig_v21_rtn")


def fig_square(C):
    """Fig. 4, v18_figures.fig_square on the v21b records: (a) G1 without a mean flow at 1.95, fully 16-bit (filled) and
    mixed (open), G2 without the correction (crosses, both formats); (b) the pooled loss with the flow across against nu
    (paper/scripts/v21_numbers.inventory), both formats and schemes, on 38 x 38 nodes, at the five relaxation rates.
    Returns the plotted values."""
    import math
    import numpy as np
    from v16_figures import EPS
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.65))
    ax = axs[0]
    data = {"a": [], "b": []}
    n2 = np.geomspace(10, 150, 40)  # the whole axis: reference lines run from edge to edge
    ax.plot(n2, math.pi**2 / 3 / n2**2, **REF)
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], TRI
        a = [C.arm(C.find("G1", prec, n, n, N.OA, N.REST, **N.CORR)) for n in N.NLIST]
        c = [C.arm(C.find("G1", prec, n, n, N.OA, N.REST, arith="fp32", **N.CORR)) for n in N.NLIST]
        u = [C.arm(C.find("G2", prec, n, n, N.OA, N.REST, qcorr=None)) for n in N.NLIST]
        ax.plot(list(N.NLIST), [x.e_mode for x in c], ls="none", marker=mk, ms=MS_T, mew=0.7, mec=col, mfc="white")
        ax.plot([n * 1.06 for n in N.NLIST], [x.e_mode for x in a], ls="none", marker=mk, ms=MS_T, mew=0.7, mec=col,
                mfc=col)
        ax.plot(list(N.NLIST), [x.e_mode for x in u], ls="none", marker="x", ms=3.6, mew=0.7, color=col)
        e = EPS[prec] * math.sqrt(4 / 3 * 3 / (32 * math.log(2)) / (4 * math.pi**2 * V.nu_of(1.9499)))
        ax.plot(n2, e + 0 * n2, color=col, **LAW)
        for n, x, y, z in zip(N.NLIST, a, c, u):
            data["a"].append({"prec": prec, "N": n, "e_m_16": x.e_mode, "e_m_mix": y.e_mode, "e_m_uncorr": z.e_mode})
    logN(ax, 10, 150)
    ax.set_ylabel(r"$e_{\mathrm m}$")
    ax.set_title(r"(a) mode error", loc="left", fontsize=8, pad=3)
    ax = axs[1]
    _, P = N.inventory(C)
    oms = (N.OA, N.OD, N.OB, N.OE, N.OC)
    D = {}
    for prec in ("bf16", "fp16"):
        for n in (LAT_B,):
            for mix in (False, True):
                for om in oms:
                    k = (prec, n, round(om, 4), N.AC, 0.08, "mix" if mix else "16", "mass+mom")
                    if k in P:
                        D[(prec, n, om, mix)] = (P[k]["L"], P[k]["se"])
    for prec in ("bf16", "fp16"):
        col = F.COLOR[prec]
        for n in (LAT_B,):
            for mix in (False, True):
                pts = sorted((V.nu_of(om), *v) for (p, nn, om, mx), v in D.items() if (p, nn, mx) == (prec, n, mix))
                dx = 1.04 if mix else 0.96  # near zero the FP16 schemes overlap: apart in nu by scheme
                ax.errorbar([q[0] * dx for q in pts], [q[1] for q in pts], yerr=[q[2] for q in pts], ls="none",
                            color=col, marker=TRI, ms=MS_T, mew=0.7, mec=col, mfc="white" if mix else col,
                            elinewidth=0.6, capsize=1.2, zorder=3)
                data["b"] += [{"prec": prec, "N": n, "mix": mix, "nu": q[0], "L": q[1], "se": q[2]} for q in pts]
    ax.axhline(0, **REF)  # no nu^p lines: v21.1.0 reports the trend in nu without a fitted law
    ax.set_xscale("log")
    ax.set_xlim(0.00075, 0.005)
    ax.set_xticks([0.001, 0.002, 0.004])
    ax.set_xticklabels(["0.001", "0.002", "0.004"])
    ax.minorticks_off()
    ax.set_ylim(-0.5, 7.2)
    h, lab = [], []  # one key above both panels, markers only, a column per scheme (FP16 over BF16)
    for mk_, fill, name in ((TRI, True, ""), (TRI, False, "mixed"), ("x", None, "without the correction")):
        for prec, fname in FMT:
            h.append(key(mk_, prec, fill, MS_T if fill is not None else 3.6))
            lab.append(f"{name}, {fname}" if name else fname)
    ax.set_xlabel(r"$\nu$")
    ax.set_ylabel(r"mean loss (\%)")
    ax.set_title(r"(b) mean loss", loc="left", fontsize=8, pad=3)
    fig.legend(h, lab, fontsize=6, frameon=False, loc="upper center", ncol=3,
               handlelength=1.8, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1, labelspacing=0.3)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.153, wspace=0.45)
    V.save(fig, "fig_v21_square")
    return data


def fig_step(S3):
    """Fig. 1 on G15: the layout, arms and vertical axes of v18_figures.fig_step (the delta-form collision and the mixed
    arm of rule 1 in place of the increment-form MRT and BGK in FP32), against 2 - omega on a log axis, with the
    marker code of this module and its legend above the panels."""
    rows = [d for d in S3["G15"]["rows"] if d["blk"] == "G15" and d["lamt"] == 0.6]
    arms = (("std/bgk", SHAPE["std"], True, "BGK"), ("std/l4w", SHAPE["trt"], True, "TRT"),
            ("proj/bgk", SHAPE["proj"], True, "delta form"),
            ("mixed proj/bgk", SHAPE["proj"], False, "delta form, mixed"))
    ms = {SHAPE["std"]: 3.2, SHAPE["trt"]: 2.8, SHAPE["proj"]: MS_T}  # alike in area
    dx = {"proj/bgk": 0.9, "mixed proj/bgk": 1.1}  # TRT (at 1) and both delta forms sit on the floor at omega >= 1.9
    fx = {"bf16": 0.96, "fp16": 1.04}  # no joining lines: the formats, alike in value, apart by a smaller offset
    ticks = (0.01, 0.1, 1.0)  # the data sit at 0.01, 0.02, 0.05, 0.1 and 1; labels at the decades, which do not collide
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.65))
    for ax, (a, b), letter, lab in zip(axs, (("Dy", "floor_y"), ("kappa", "kappa_floor")), "ab",
                                       (r"$D/D_{\mathrm{st}}$", r"$\kappa/\kappa_{\mathrm{st}}$")):
        for arm, mk, fill, name in arms:
            for prec in ("bf16", "fp16"):
                sel = sorted((d for d in rows if d["arm"] == arm and d["prec"] == prec), key=lambda d: d["om"])
                col = F.COLOR[prec]
                ax.plot([(2 - d["om"]) * dx.get(arm, 1.0) * fx[prec] for d in sel], [d[a] / d[b] for d in sel],
                        ls="none", color=col, marker=mk, ms=ms[mk], mew=0.6, mec=col, mfc=col if fill else "white")
        ax.axhline(1.0, **dict(REF, zorder=5))  # the store floor: thin, on top of the data
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlim(0.007, 1.45)
        ax.yaxis.set_minor_formatter(plt.NullFormatter())  # labels at the decades only
        ax.set_xlabel(r"$2-\omega$")
        ax.set_title(f"({letter}) {lab}", loc="left", fontsize=8, pad=3)
    h = [key(mk, prec, fill, ms[mk], mew=0.6) for prec, _ in FMT for _, mk, fill, _ in arms]  # a column per format
    lab = [f"{name}, {fname}" for _, fname in FMT for _, _, _, name in arms]
    fig.legend(h, lab, fontsize=6, frameon=False, loc="upper center", ncol=2, handletextpad=0.2,
               columnspacing=2.0, borderaxespad=0.1, labelspacing=0.3)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.74, bottom=0.155, wspace=0.32)
    V.save(fig, "fig_v21_step")
    return [{k: d[k] for k in ("prec", "om", "arm", "lamt", "Dy", "floor_y", "kappa", "kappa_floor")} for d in rows]


def fig_walk(S3):
    """v13_figures.fig_walk on G11 (with the walk arms of G3) and G2 (Fig. 2): (a) theta against k X per replica on
    1 x N nodes, both collisions and formats; (b) theta_rms against Eq. (walk) with D from G11k, the 36 conditions on
    1 x N nodes (the N x N rows of G13 are no longer drawn)."""
    import numpy as np
    import v13_figures as T
    import v21b_s3_analysis as S
    R = S.Rec(S.load("v21b_s3.jsonl.gz") + S.load("v21b_runs.jsonl.gz"))
    fig, axs = plt.subplots(1, 2, figsize=(T.WIDTH, 2.65), constrained_layout=True)
    ax = axs[0]
    # |theta| against |k X| on log axes, both formats in one random order (fixed seed) so that neither hides the other;
    # shape = collision; the replicas whose two signs differ are counted (vxTopp), not marked
    xs, ys, cs, cl, dis = [], [], [], [], {"fp16": 0, "bf16": 0}
    for prec in ("fp16", "bf16"):
        for n, om in S.LINE:
            for coll in ("std", "proj"):
                r, _ = S.line_rec(R, prec, n, om, coll)
                for th, kx in zip(S.theta_end(r), S.kx_end(r)):
                    xs.append(float(kx))
                    ys.append(float(th))
                    cs.append(T.COL[prec])
                    cl.append(coll)
                    dis[prec] += int(np.sign(th) != np.sign(kx))
    xs, ys = np.array(xs), np.array(ys)
    assert np.all(np.isfinite(xs) & np.isfinite(ys) & (xs != 0) & (ys != 0))
    ax_, ay_ = np.abs(xs), np.abs(ys)
    lo, hi = 1e-6, 1e3  # whole decades; labels every three decades on both axes (two collide at this width)
    assert lo < min(ax_.min(), ay_.min()) and max(ax_.max(), ay_.max()) < hi
    ax.plot([lo, hi], [lo, hi], **dict(REF, zorder=4))  # on top of the opaque points, so that it shows throughout
    order = np.random.default_rng(0).permutation(len(xs))
    for coll in ("std", "proj"):  # one scatter per shape; the random order is kept within each
        o = [i for i in order if cl[i] == coll]
        ax.scatter(ax_[o], ay_[o], s=5.0 * (WALK_MS[coll] / 3.0) ** 2, c=[cs[i] for i in o], marker=SHAPE[coll],
                   linewidths=0, zorder=2)  # the circle at s = 5; the triangle larger by the ratio of (b)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    decades(ax, lo, hi, 3)
    ax.set_xlabel(r"$|k\int V\,dt|$ (rad)")
    ax.set_ylabel(r"$|\hat\theta|$ (rad)")
    lim = {"lo": lo, "hi": hi, "n": int(len(xs)), "opposite_sign": dis}
    T.panel(ax, "a")
    ax = axs[1]
    pts = S3["G11"]["points"]
    lo, hi = 1e-3, 1e2  # whole decades, as (a); x labels every other decade, which do not touch at this width
    assert lo < min(min(p["theta_pred"], p["theta_rms"]) for p in pts)
    assert max(max(p["theta_pred"], p["theta_rms"]) for p in pts) < hi
    xx = np.array([lo, hi])
    ax.fill_between(xx, xx / 1.5, 1.5 * xx, color=F.SHADE, lw=0, alpha=0.6, zorder=0)
    ax.plot(xx, xx, **REF)
    for rank, i in enumerate(np.random.default_rng(1).permutation(len(pts))):  # one random order: no group on top
        p = pts[i]
        ax.plot(p["theta_pred"], p["theta_rms"], ls="none", marker=SHAPE[p["coll"]], ms=WALK_MS[p["coll"]],
                mew=0, color=T.COL[p["prec"]], zorder=2 + rank / len(pts))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    decades(ax, lo, hi, xstep=2)
    ax.set_xlabel(r"predicted $\hat\theta_{\mathrm{rms}}$ (rad)")
    ax.set_ylabel(r"$\hat\theta_{\mathrm{rms}}$ (rad)")
    T.panel(ax, "b")
    h, lab = [], []  # the markers as drawn in (b), without an edge, as in (a)
    for coll, name in (("std", "BGK"), ("proj", "delta form")):
        for prec, fname in FMT:
            h.append(key(SHAPE[coll], prec, True, WALK_MS[coll], mew=0))
            lab.append(f"{name}, {fname}")
    fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=7, frameon=False, handletextpad=0.3,
               columnspacing=1.5, borderaxespad=0.2)
    T.save(fig, "fig_v21_walk")
    keep = ("prec", "N", "om", "coll", "theta_rms", "theta_pred")
    return {"line": [{k: p[k] for k in keep} for p in S3["G11"]["points"]], "axis_a_lim": lim}


def main():
    C = N.Cells(N.read())
    out = N.v16_out(C)
    fig_line(out["L"])
    fig_rtn(out["R"])
    sq = fig_square(C)
    S3 = N.s3()
    st, wk = fig_step(S3), fig_walk(S3)
    keep = ("prec", "N", "om", "arm", "e_m", "theta_rms", "sd_a", "mean_a", "se_a", "e_tr")
    data = {"fig_v21_line": [{k: d[k] for k in keep} for d in out["L"]["rows"] if abs(2 - d["om"] - 0.0501) < 2e-3],
            "fig_v21_rtn": {"rows": out["R"]["rows"], "nxn": out["R"]["nxn"]}, "fig_v21_square": sq,
            "fig_v21_step": st, "fig_v21_walk": wk}
    with open(os.path.join(ROOT, "paper", "data", "v21_figures.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1)
    print("fig_v21_line, fig_v21_rtn, fig_v21_square, fig_v21_step, fig_v21_walk")


if __name__ == "__main__":
    main()

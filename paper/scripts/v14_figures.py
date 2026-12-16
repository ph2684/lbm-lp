"""Figures 3 and 4 of the v14 manuscript (Figs. 1 and 2 are fig_v13_wb and fig_v13_walk of v13_figures.py).

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v14_figures.py
        -> paper/fig_v14_budget.pdf, paper/fig_v14_flow.pdf (and .png)

fig_v14_budget: round-off error over truncation error, R, after one decay time, per configuration, on three lattices,
at rest and with a uniform mean flow of 0.08 across the wave and along x (results/v14U.json, v14V.json, v14M.json).
fig_v14_flow: phase of each replica against time with a mean flow of 0.08 across the wave, all-16-bit arithmetic with
the increment-form collision, SR, RtN and SR with the total momentum restored (results/v14V_runs.jsonl.gz).
"""
from __future__ import annotations

import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REST, ACROSS, ALONG = (0.0, 0.0), (0.0, 0.08), (0.08, 0.0)
FLOWS = (REST, ACROSS, ALONG)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def fig_budget():
    u, v, mj = rj("v14U.json")["rows"], rj("v14V.json")["rows"], rj("v14M.json")["B"]["rows"]

    def fl(x):
        return tuple(x["flow"])

    def R_u(prec, n, f, arith, store, coll, corr=False):
        xs = [x["R"] for x in u if (x["prec"], x["N"], fl(x), x["arith"], x["store"], x["coll"], x["corr"])
              == (prec, n, f, arith, store, coll, corr)]
        return xs[0] if xs else None

    def R_v(prec, n, f, coll, rnd, corr=False):
        xs = [x["R"] for x in v if x["part"] in "ab" and (x["prec"], x["N"], fl(x), x["coll"], x["rnd"], x["corr"])
              == (prec, n, f, coll, rnd, corr)]
        return xs[0] if xs else None

    def R_rest_bgk(prec, n):
        xs = [x["R"] for x in mj if x["config"] == "all-16-bit SR, std/bgk" and (x["prec"], x["N"], x["U"]) == (prec, n, 0.08)
              and x["U0y"] == 0.0]
        return xs[0] if xs else None

    series = (  # label, marker, filled, getter
        ("16-bit SR, BGK", "o", True,
         lambda p, n, f: R_rest_bgk(p, n) if f == REST else R_u(p, n, f, "all-16-bit", "SR", "std/bgk")),
        ("16-bit RtN, increment", "x", True, lambda p, n, f: R_v(p, n, f, "irb", "RtN")),
        ("16-bit SR, increment", "p", False, lambda p, n, f: R_v(p, n, f, "irb", "SR")),
        ("control (FP32, SR store)", "s", False, lambda p, n, f: R_u(p, n, f, "FP32", "SR", "std/bgk")),
        ("16-bit SR, increment, corrected", "v", False, lambda p, n, f: R_v(p, n, f, "irb", "SR", True)),
        ("control, corrected", "D", False, lambda p, n, f: R_u(p, n, f, "FP32", "SR", "std/bgk", True)),
    )
    lats = (("bf16", 38, r"BF16, $38\times38$"), ("bf16", 24, r"BF16, $24\times24$"), ("fp16", 38, r"FP16, $38\times38$"))
    fig, axs = plt.subplots(1, 3, figsize=(F.WIDTH, 2.75), sharey=True)
    dx = np.linspace(-0.3, 0.3, len(series))
    for ax, (prec, n, title), letter in zip(axs, lats, "abc"):
        col = F.COLOR[prec]
        for (lab, mk, fill, get), d in zip(series, dx):
            xs = [i + d for i, f in enumerate(FLOWS) if get(prec, n, f) is not None]
            ys = [get(prec, n, f) for f in FLOWS if get(prec, n, f) is not None]
            kw = dict(ls="none", marker=mk, ms=3.6, mew=0.8, color=col, label=lab)
            if mk != "x":
                kw["mfc"] = col if fill else "white"
            ax.plot(xs, ys, **kw)
        ax.axhline(1.0, color="k", lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["rest", r"$\perp$", r"$\parallel$"], fontsize=8)
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=7, pad=3)
        ax.tick_params(axis="y", labelsize=8)
    axs[0].set_ylabel(r"round-off / truncation, $R$", fontsize=9)
    h, lab = axs[0].get_legend_handles_labels()
    for hh in h:
        hh.set_color("k")
    leg = fig.legend(h, lab, loc="lower center", ncol=2, fontsize=6.5, frameon=False, handletextpad=0.2,
                     columnspacing=0.8, bbox_to_anchor=(0.5, 0.0))
    for hh, (_, mk, fill, _) in zip(leg.legend_handles, series):
        hh.set_color("k")
        if mk != "x":
            hh.set_markerfacecolor("k" if fill else "white")
    for ax, (prec, _, _) in zip(axs, lats):  # legend handles share the artists: restore the panel colours
        for ln, (_, mk, fill, _) in zip(ax.get_lines(), series):
            ln.set_color(F.COLOR[prec])
            if mk != "x":
                ln.set_markerfacecolor(F.COLOR[prec] if fill else "white")
    fig.subplots_adjust(left=0.15, right=0.99, top=0.92, bottom=0.30, wspace=0.08)
    save(fig, "fig_v14_budget")


def fig_flow():
    runs = {}
    with gzip.open(os.path.join(ROOT, "results", "v14V_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r["spec"]
            if s["blk"] in ("Va", "Vb") and s["ny"] == 38 and s["coll"] == "irb" and s.get("U0y") == 0.08 \
                    and not s.get("U0x"):
                runs[(s["prec"], s["rounding"], bool(s.get("qcorr")))] = r
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.2))
    for ax, prec, letter in zip(axs, ("bf16", "fp16"), "ab"):
        for key, col, lw, z in (((prec, "rne", False), "k", 0.5, 2), ((prec, "sr", False), F.COLOR[prec], 0.4, 1),
                                ((prec, "sr", True), "0.45", 0.4, 3)):
            r = runs[key]
            t = np.array(r["t"], float) / r["T"]
            th = np.unwrap(np.array(r["theta"], float), axis=0)
            ax.plot(t, th, color=col, lw=lw, zorder=z)
        ax.set_xlabel(r"$\nu k^2 t$", fontsize=9)
        ax.set_title(f"({letter}) {F.LABEL[prec]}", loc="left", fontsize=8, pad=3)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, 1)
    axs[0].set_ylabel(r"phase $\hat\theta$ (rad)", fontsize=9)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="k", lw=0.8, label="RtN"), Line2D([], [], color=F.COLOR["bf16"], lw=0.8, label="SR (BF16)"),
         Line2D([], [], color=F.COLOR["fp16"], lw=0.8, label="SR (FP16)"),
         Line2D([], [], color="0.45", lw=0.8, label="SR, momentum restored")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.5, frameon=False, handlelength=1.2, handletextpad=0.3,
               columnspacing=0.8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.91, bottom=0.33, wspace=0.42)
    save(fig, "fig_v14_flow")


if __name__ == "__main__":
    F_rc = getattr(F, "setup", None)
    if F_rc:
        F_rc()
    fig_budget()
    fig_flow()

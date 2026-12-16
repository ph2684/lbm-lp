"""Figure 3 of the v15.2 manuscript (replaces fig_v15_1_size).

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v15_2_figures.py
        -> paper/fig_v15_2_size.pdf (and .png)

(a), (b): mode and field error against N, as fig_v15_1_size (results/v15_1_mass.json, block A; uncorrected arms from
block D1 and results/v14V.json; the error k^2/12 of the scheme).  (c): the mean amplitude loss after one decay time
against N, 2 - omega = 0.0501, BF16: under SR with the correction (block S pooled with block A, results/v15_2.json),
16-bit along x and across the wave and the mixed-precision scheme along x; under RtN at rest without a correction
(results/v15_2_recheck.json, C4, and block R at 96) and with the flow across the wave and the correction added in
quanta (block R).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REST, CROSS = [0.0, 0.0], [0.0, 0.08]


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def size_panels(axs):
    J = rj("v15_1_mass.json")
    rows = J["A"]["rows"]
    unc = {24: next(x for x in J["D"]["D1"] if x["m"] == 1)["mode_u"]}
    for x in rj("v14V.json")["rows"]:
        if x["part"] == "b" and not x["corr"] and (x["prec"], x["N"], x["flow"]) == ("bf16", 38, REST):
            unc[38] = x["e_ro"]
    nn = np.array([20.0, 115.0])
    for ax, key, letter, lab in zip(axs, ("e_mode", "e_field"), "ab",
                                    (r"mode error $e_{\mathrm m}$", r"field error $e_{\mathrm f}$")):
        ax.plot(nn, math.pi**2 / 3 / nn**2, color="k", lw=0.8)
        ax.plot(nn, 2 * math.pi**2 / 3 / nn**2, color="k", lw=0.8, ls=":")
        for prec in ("bf16", "fp16"):
            col, mk = F.COLOR[prec], F.MARKER[prec]
            for flow, ms in ((REST, 4.2), (CROSS, 2.6)):
                xs = sorted((x for x in rows if x["prec"] == prec and x["flow"] == flow), key=lambda x: x["N"])
                ax.plot([x["N"] for x in xs if x.get("ctl")], [x["ctl"][key] for x in xs if x.get("ctl")], ls="none",
                        marker=mk, ms=ms, mew=0.7, mec=col, mfc="white", zorder=3)
                ax.plot([x["N"] * 1.06 for x in xs], [x[key] for x in xs], ls="none", marker=mk, ms=ms, mew=0.7,
                        mec=col, mfc=col, zorder=4)
        if key == "e_mode":
            ax.plot(sorted(unc), [unc[n] for n in sorted(unc)], ls="none", marker="x", ms=4, mew=0.8,
                    color=F.COLOR["bf16"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(20, 115)
        ax.set_xticks([24, 38, 66, 96])
        ax.set_xticklabels(["24", "38", "66", "96"])
        ax.minorticks_off()
        ax.set_xlabel(r"$N$")
        ax.set_title(f"({letter}) {lab}", loc="left", fontsize=8, pad=3)


def loss_panel(ax):
    R = rj("v15_2.json")
    C = rj("v15_2_recheck.json")
    col = F.COLOR["bf16"]
    S = R["S"]
    for key, mk, fill, lab in (("along x|16", "s", True, "SR, along $x$"), ("across the wave|16", "^", True,
                                                                          "SR, across"),
                               ("along x|fp32", "s", False, "SR, mixed, along $x$")):
        pts = S[key]["pts"]
        ns = np.array([n for n, _ in pts], float)
        m = np.array([-p["mean"] for _, p in pts]) * 100
        e = np.array([p["se"] for _, p in pts]) * 100
        ok = m > 0
        ax.errorbar(ns[ok], m[ok], yerr=e[ok], ls="none", marker=mk, ms=3.6, mew=0.7, mec=col,
                    mfc=col if fill else "white", ecolor=col, elinewidth=0.6, capsize=0, label=lab)
    rest = [(n, -v * 100) for n, v in C["rtn_rest"]["bf16"]]
    r96 = [x for x in R["R_rows"] if x["N"] == 96 and x["q"] is None]
    rest += [(96, -r96[0]["dA"]["mean"] * 100)] if r96 else []
    ax.plot([n for n, _ in rest], [v for _, v in rest], ls="-", lw=0.6, marker="o", ms=3.4, color=F.COLOR["fp32"],
            mfc="white", label="RtN, at rest")
    q = sorted([x for x in R["R_rows"] if x["prec"] == "bf16" and x["q"] == "quant" and x["order"] == "stride"
                and abs(x["delta"] - 0.0501) < 1e-3 and x["flow"] == "across the wave"], key=lambda x: x["N"])
    ax.plot([x["N"] for x in q], [-x["dA"]["mean"] * 100 for x in q], ls="-", lw=0.6, marker="^", ms=3.4,
            color=F.COLOR["fp32"], label="RtN, across, in quanta")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(20, 115)
    ax.set_xticks([24, 38, 66, 96])
    ax.set_xticklabels(["24", "38", "66", "96"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")
    ax.set_title(r"(c) mean amplitude loss in \%, BF16", loc="left", fontsize=8, pad=3)
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)


def main():
    fig = plt.figure(figsize=(F.WIDTH, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.34)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    size_panels(axs)
    loss_panel(fig.add_subplot(gs[1, :]))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.95, bottom=0.09)
    fig.savefig(os.path.join(OUT, "fig_v15_2_size.pdf"))
    fig.savefig(os.path.join(OUT, "fig_v15_2_size.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

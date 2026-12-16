"""Figure 3 of the v15.1 manuscript (replaces fig_v14_budget).

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v15_1_figures.py
        -> paper/fig_v15_1_size.pdf (and .png)

Mode error and field error of the corrected fully 16-bit scheme and of the control with the same collision after one
decay time against the lattice size N, 2 - omega = 0.0501, U = 0.08, at rest and with a mean flow of 0.08 across the
wave (results/v15_1_mass.json, block A), with the uncorrected fully 16-bit scheme at rest (block D1 and results/v14V.json)
and the truncation error k^2 / 12.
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


def main():
    J = rj("v15_1_mass.json")
    rows = J["A"]["rows"]
    unc = {24: next(x for x in J["D"]["D1"] if x["m"] == 1)["mode_u"]}
    for x in rj("v14V.json")["rows"]:
        if x["part"] == "b" and not x["corr"] and (x["prec"], x["N"], x["flow"]) == ("bf16", 38, REST):
            unc[38] = x["e_ro"]
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.3), sharex=True)
    nn = np.array([20.0, 115.0])
    for ax, key, letter, lab in zip(axs, ("e_mode", "e_field"), "ab",
                                    (r"mode error $e_{\mathrm m}$", r"field error $e_{\mathrm f}$")):
        ax.plot(nn, math.pi**2 / 3 / nn**2, color="k", lw=0.8)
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
        ax.tick_params(axis="y", which="minor", left=True, right=True)
        ax.set_xlabel(r"$N$")
        ax.set_title(f"({letter}) {lab}", loc="left", fontsize=8, pad=3)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.18, wspace=0.34)
    fig.savefig(os.path.join(OUT, "fig_v15_1_size.pdf"))
    fig.savefig(os.path.join(OUT, "fig_v15_1_size.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

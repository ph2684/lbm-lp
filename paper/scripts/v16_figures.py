"""Figures 1, 3 and 4 of the v16 manuscript.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v16_figures.py
        -> paper/fig_v16_step.pdf, fig_v16_size.pdf, fig_v16_rtn.pdf (and .png)

Fig. 1: one SR step against omega on 1 x 96 nodes, U = 0.08, states at lambda t = 0.6 (results/v16.json, block W):
D and kappa over their exact store floor.  Fig. 3: mode error against N, (a) 1 x N (block L), (b) N x N (results/
v15_1_mass.json block A, uncorrected arms from block D1 and results/v14V.json), with (4/3)^(1/2) times Eq. (sd) and
e_tr = k^2/12.  Fig. 4: mean amplitude error under RtN at rest against N, 1 x N (block R) and N x N (results/
v15_1_runs.jsonl.gz block C4, results/v15_2_runs.jsonl.gz block R at 96).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from v16_stage1 import floor  # noqa: E402

EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
COLL = (("std/bgk", "^", True, "BGK"), ("std/l4w", "v", True, "TRT"), ("irb/bgk", "s", True, "increment-form MRT"),
        ("proj/bgk", "D", True, "projected"), ("mixed std/bgk", "^", False, "BGK, mixed-precision scheme"))
GRAY = "#555555"


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)
    plt.close(fig)


def fig_step(V):
    rows = [d for d in V["W"]["rows"] if d["lamt"] == 0.6]
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.25))
    for ax, (a, b), letter, lab in zip(axs, (("Dy", "floor_y"), ("kappa", "kappa_floor")), "ab",
                                       (r"$D$ / store floor", r"$\kappa$ / store floor")):
        for arm, mk, fill, name in COLL:
            for prec in ("bf16", "fp16"):
                sel = sorted((d for d in rows if d["arm"] == arm and d["prec"] == prec), key=lambda d: d["om"])
                col = F.COLOR[prec]
                ax.plot([d["om"] for d in sel], [d[a] / d[b] for d in sel], ls="--" if prec == "bf16" else "-", lw=0.6, color=col, marker=mk,
                        ms=3.0, mew=0.6, mec=col, mfc=col if fill else "white")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\omega$")
        ax.set_xlim(0.5, 2.05)
        ax.set_title(f"({letter}) {lab}", loc="left", fontsize=8, pad=3)
    for arm, mk, fill, name in COLL:
        axs[0].plot([], [], ls="none", marker=mk, ms=3.0, mew=0.6, mec=GRAY, mfc=GRAY if fill else "white", label=name)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6, frameon=False, loc="upper center", ncol=3,
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.76, bottom=0.18, wspace=0.32)
    save(fig, "fig_v16_step")


def nu_of(om):
    return (1 / om - 0.5) / 3


def fig_size(V):
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.2), sharey=True)
    ax = axs[0]
    L = [d for d in V["L"]["rows"] if abs(2 - d["om"] - 0.0501) < 2e-3]
    nn = np.geomspace(14, 220, 50)
    ax.plot(nn, math.pi**2 / 3 / nn**2, color="k", lw=0.8)
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        for arm, fill, dx, msym in (("16-bit corr", True, 1.06, mk), ("mixed", False, 1.0, mk),
                                    ("16-bit uncorr", None, 1.0, "x")):
            sel = sorted((d for d in L if d["prec"] == prec and d["arm"] == arm), key=lambda d: d["N"])
            kw = dict(mec=col, mfc=col if fill else "white") if fill is not None else dict(color=col)
            ax.plot([d["N"] * dx for d in sel], [d["e_m"] for d in sel], ls="none", marker=msym, ms=3.6, mew=0.7, **kw)
        law = [EPS[prec] * math.sqrt(4 / 3 * np.mean([floor(prec, int(n), 0.08 * math.exp(-t))["kappa"]
                                                       for t in np.linspace(0, 1, 6)]) * n / (4 * math.pi**2 * nu_of(1.9499)))
               for n in nn]
        ax.plot(nn, law, color=col, lw=0.7, ls="--")
    ax.set_title(r"(a) $1\times N$", loc="left", fontsize=8, pad=3)
    ax.set_ylabel(r"$e_{\mathrm m}$")
    ax = axs[1]
    J = rj("v15_1_mass.json")
    rows = [x for x in J["A"]["rows"] if x["flow"] == [0.0, 0.0]]
    unc = {24: next(x for x in J["D"]["D1"] if x["m"] == 1)["mode_u"]}
    for x in rj("v14V.json")["rows"]:
        if x["part"] == "b" and not x["corr"] and (x["prec"], x["N"], x["flow"]) == ("bf16", 38, [0.0, 0.0]):
            unc[38] = x["e_ro"]
    n2 = np.geomspace(20, 115, 30)
    ax.plot(n2, math.pi**2 / 3 / n2**2, color="k", lw=0.8)
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        xs = sorted((x for x in rows if x["prec"] == prec), key=lambda x: x["N"])
        ax.plot([x["N"] for x in xs if x.get("ctl")], [x["ctl"]["e_mode"] for x in xs if x.get("ctl")], ls="none",
                marker=mk, ms=3.6, mew=0.7, mec=col, mfc="white")
        ax.plot([x["N"] * 1.06 for x in xs], [x["e_mode"] for x in xs], ls="none", marker=mk, ms=3.6, mew=0.7, mec=col,
                mfc=col)
        e = EPS[prec] * math.sqrt(4 / 3 * 3 / (32 * math.log(2)) / (4 * math.pi**2 * nu_of(1.9499)))
        ax.plot(n2, e + 0 * n2, color=col, lw=0.7, ls="--")
    ax.plot(sorted(unc), [unc[n] for n in sorted(unc)], ls="none", marker="x", ms=3.6, mew=0.7, color=F.COLOR["bf16"])
    ax.set_title(r"(b) $N\times N$", loc="left", fontsize=8, pad=3)
    for a, ticks in zip(axs, ((16, 24, 48, 96, 192), (24, 38, 66, 96))):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks])
        a.minorticks_off()
        a.set_xlabel(r"$N$")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.9, bottom=0.18, wspace=0.08)
    save(fig, "fig_v16_size")


def fig_rtn(V):
    fig, ax = plt.subplots(figsize=(F.WIDTH * 0.62, 1.9))
    ref = {}
    for fn, blk in (("v15_1_runs.jsonl.gz", "C4"), ("v15_2_runs.jsonl.gz", "R")):
        with gzip.open(os.path.join(ROOT, "results", fn), "rt", encoding="utf-8") as fh:
            for r in map(json.loads, fh):
                s = r["spec"]
                if s["blk"] == blk and s["nx"] > 1 and not s.get("U0y") and not s.get("U0x") and not s.get("qcorr") \
                        and s["rounding"] == "rne" and abs(2 - s["om"] - 0.0501) < 2e-3:
                    ref.setdefault(s["prec"], {})[s["ny"]] = -100 * float(np.mean(np.array(r["dA"], float)[-1]))
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        sel = sorted((d for d in V["R"]["rows"] if d["prec"] == prec), key=lambda d: d["N"])
        ax.plot([d["N"] for d in sel], [-100 * d["bias"] for d in sel], ls="-", lw=0.6, color=col, marker=mk, ms=3.6,
                mew=0.7, mec=col, mfc=col)
        r = ref.get(prec, {})
        ax.plot(sorted(r), [r[n] for n in sorted(r)], ls="none", marker=mk, ms=4.2, mew=0.7, mec=col, mfc="white")
    nn = np.array([20, 220])
    ax.plot(nn, 0.6 * (nn / 24) ** 2, color="k", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([24, 48, 96, 192])
    ax.set_xticklabels(["24", "48", "96", "192"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"amplitude loss (\%)")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.96, bottom=0.21)
    save(fig, "fig_v16_rtn")


def main():
    V = rj("v16.json")
    if "W" in V:
        fig_step(V)
    if "L" in V:
        fig_size(V)
    if "R" in V:
        fig_rtn(V)


if __name__ == "__main__":
    main()

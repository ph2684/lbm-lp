"""Figures 1, 3 and 5 of the v18 manuscript (Figs. 2 and 4 as in v13 and v16).

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v18_figures.py
        -> paper/fig_v18_step.pdf, fig_v18_line.pdf, fig_v18_square.pdf (and .png)

Fig. 1: one SR step against omega (results/v16.json, block W), as in v16 with the increment-form MRT and the projected
collision offset in omega so that both show.  Fig. 3: mode error against N on 1 x N nodes (v16 Fig. 3(a)).  Fig. 5:
(a) mode error against N on N x N nodes (v16 Fig. 3(b)); (b) mean loss of amplitude after one decay time against
nu with the flow across the wave, BF16 and FP16, both schemes: every record of each condition pooled
(results/v20_inventory.json); the guides are the fits in nu on 24 x 24 nodes over five viscosities (dotted) and over
four, without omega = 1.99 (dash-dotted).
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
import v16_figures as V  # noqa: E402  (style, helpers and the store floor)

F, plt, EPS, rj, save, nu_of, floor = V.F, V.plt, V.EPS, V.rj, V.save, V.nu_of, V.floor
DX = {"irb/bgk": 0.985, "proj/bgk": 1.015}  # offsets in omega of the two collisions that sit on the floor
MS = {"irb/bgk": 3.4, "proj/bgk": 2.6}


def fig_step(W):
    rows = [d for d in W["rows"] if d["lamt"] == 0.6]
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.25))
    for ax, (a, b), letter, lab in zip(axs, (("Dy", "floor_y"), ("kappa", "kappa_floor")), "ab",
                                       (r"$D$ / store floor", r"$\kappa$ / store floor")):
        for arm, mk, fill, name in V.COLL:
            for prec in ("bf16", "fp16"):
                sel = sorted((d for d in rows if d["arm"] == arm and d["prec"] == prec), key=lambda d: d["om"])
                col = F.COLOR[prec]
                ax.plot([d["om"] * DX.get(arm, 1.0) for d in sel], [d[a] / d[b] for d in sel],
                        ls="--" if prec == "bf16" else "-", lw=0.6, color=col, marker=mk, ms=MS.get(arm, 3.0), mew=0.6,
                        mec=col, mfc=col if fill else "white")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\omega$")
        ax.set_xlim(0.5, 2.05)
        ax.set_title(f"({letter}) {lab}", loc="left", fontsize=8, pad=3)
    for arm, mk, fill, name in V.COLL:
        axs[0].plot([], [], ls="none", marker=mk, ms=MS.get(arm, 3.0), mew=0.6, mec=V.GRAY, mfc=V.GRAY if fill else "white",
                    label=name)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6, frameon=False, loc="upper center", ncol=3,
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.76, bottom=0.18, wspace=0.32)
    save(fig, "fig_v18_step")


def logn(ax, ticks):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")


def fig_line(Vj):
    fig, ax = plt.subplots(figsize=(F.WIDTH * 0.62, 2.0))
    L = [d for d in Vj["L"]["rows"] if abs(2 - d["om"] - 0.0501) < 2e-3]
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
    ax.set_ylabel(r"$e_{\mathrm m}$")
    logn(ax, (16, 24, 48, 96, 192))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.96, bottom=0.2)
    save(fig, "fig_v18_line")


def loss_arms():
    """{(prec, N, delta, mix): (L %, s.e. %)} with the flow across the wave (U0y = 0.08), U = 0.08, increment-form MRT,
    SR, corrected: the pooled values of every record of the condition (v20: results/v20_inventory.json, real-part
    estimator)."""
    P = rj("v20_inventory.json")["pooled"]
    out = {}
    for x in P:
        if x["flow"] == "across 0.08" and x["U"] == 0.08 and x["scheme"] in ("16", "mix") and x["lat"] in ("24x24", "38x38"):
            out[(x["prec"], int(x["lat"].split("x")[0]), round(x["delta"], 4), x["scheme"] == "mix")] = (x["L"], x["se"])
    return out


def fig_square(Vj):
    fig, axs = plt.subplots(1, 2, figsize=(F.WIDTH, 2.25))
    ax = axs[0]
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
    logn(ax, (24, 38, 66, 96))
    ax.set_ylabel(r"$e_{\mathrm m}$")
    ax.set_title(r"(a) mode error", loc="left", fontsize=8, pad=3)
    ax = axs[1]
    D = loss_arms()
    for prec in ("bf16", "fp16"):
        col, mk = F.COLOR[prec], F.MARKER[prec]
        for n, ls, dn in ((24, "-", 0.96), (38, "--", 1.04)):
            for mix, dm in ((False, 1.0), (True, 1.0)):
                pts = sorted((k[2], *v) for k, v in D.items() if k[:2] == (prec, n) and k[3] == mix)
                if not pts:
                    continue
                x = [nu_of(2 - p[0]) * dn for p in pts]
                ax.errorbar(x, [p[1] for p in pts], yerr=[p[2] for p in pts], ls=ls, lw=0.6, color=col, marker=mk, ms=3.4,
                            mew=0.7, mec=col, mfc="white" if mix else col, elinewidth=0.6, capsize=1.2)
    # the fits on 24 x 24 (weighted, in log): five viscosities (dotted) and four without omega = 1.99 (dash-dotted)
    for ds, ls in (((0.01, 0.014, 0.0203, 0.03, 0.0501), ":"), ((0.014, 0.0203, 0.03, 0.0501), "-.")):
        X = np.log([nu_of(2 - d) for d in ds])
        Y = np.log([D[("bf16", 24, d, False)][0] for d in ds])
        w = np.array([D[("bf16", 24, d, False)][0] / D[("bf16", 24, d, False)][1] for d in ds])
        p, c = np.polyfit(X, Y, 1, w=w)
        xx = np.geomspace(0.0008, 0.0046, 60)
        ax.plot(xx, np.exp(c) * xx ** p, color="k", lw=0.6, ls=ls)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xscale("log")
    ax.set_xlim(0.00075, 0.005)
    ax.set_xticks([0.001, 0.002, 0.004])
    ax.set_xticklabels(["0.001", "0.002", "0.004"])
    ax.minorticks_off()
    ax.set_ylim(-0.5, 7.2)
    ax.set_xlabel(r"$\nu$")
    ax.set_ylabel(r"mean loss (\%)")
    ax.set_title(r"(b) mean loss", loc="left", fontsize=8, pad=3)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.18, wspace=0.45)
    save(fig, "fig_v18_square")
    return D


def main():
    Vj = rj("v16.json")
    fig_step(Vj["W"])
    fig_line(Vj)
    D = fig_square(Vj)
    for k in sorted(D):
        print(k, "L = %.3f +- %.3f %%" % D[k])


if __name__ == "__main__":
    main()

"""Figures 1-4 of the v13 manuscript, from committed result files.

    uv run --no-project --with numpy --with matplotlib python paper/scripts/v13_figures.py
        -> paper/fig_v13_wb.pdf, fig_v13_walk.pdf, fig_v13_iv.pdf, fig_v13_nx.pdf (+ .png)

Fig. 1: one SR step against omega, every collision class: (a) rms change of the total momentum (v12_momentum.json,
        v13_momentum.json; TRT with the odd rate stored as fl(2 - omega): v14W.json, the same 1 x 32 lattice),
        (b) sampled kick variance kappa (v11_K1.json kappa_pred, v13_pred.json; no TRT).
Fig. 2: the walk of the mean flow: (a) phase against k times the integrated mean flow per replica, the 112 runs of T1
        (v13d_runs.jsonl.gz); (b) theta_rms at one decay time against the law: T3 out of sample (v13d_runs, v13d_cand)
        and the registered square lattices (v13s_runs.jsonl.gz, v13s_pred.jsonl), BGK and increment collisions.
Fig. 3: theta_rms against N_x, BF16, U = 0.08, SR and RtN (v13c.json, block A, E, E2).
Fig. 4: the interventions of T4 (v13d_T4.md, written by scripts/v13_drift_analysis.py): walk removed, synthetic walk
        imposed on an exact run, linear equilibrium, each against the 16-bit run of the same cell.
LaTeX (MiKTeX) must be on PATH (style from figures.py).  Colour gives the format (figures.COLOR).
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
import figures as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

WIDTH = F.WIDTH
COL = F.COLOR
# collision -> (marker, filled)
STY = {"std/bgk": ("o", True), "mrt/bgk": ("s", True), "proj/bgk": ("^", False), "imx/bgk": ("D", False),
       "irb/bgk": ("p", False), "std/l4": ("x", True), "proj/l4": ("^", False), "irb/l4": ("p", False)}
OFF = {"fp16": 0.99, "bf16": 1.01}


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def rjl(*p):
    path = os.path.join(ROOT, *p)
    if not os.path.exists(path):
        return []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def pts(ax, x, y, coll, prec, ms=3.0, off=True):
    mk, fill = STY[coll]
    x = np.asarray(x, float) * (OFF[prec] if off else 1.0)
    if mk == "x":
        ax.plot(x, y, ls="none", marker=mk, ms=ms, mew=0.8, color=COL[prec])
    else:
        ax.plot(x, y, ls="none", marker=mk, ms=ms, mew=0.7, color=COL[prec], mfc=COL[prec] if fill else "white")


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, pad=3)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def key(fig, entries, ncol):
    """Legend below the panels: (label, marker, filled, colour) per entry; formats as coloured squares."""
    from matplotlib.lines import Line2D
    h = []
    for lab, mk, fill, col in entries:
        if mk == "-":
            h.append(Line2D([], [], color=col, lw=0.8, ls="--" if fill else "-", label=lab))
        elif mk == "x":
            h.append(Line2D([], [], ls="none", marker=mk, ms=3.5, mew=0.8, color=col, label=lab))
        else:
            h.append(Line2D([], [], ls="none", marker=mk, ms=3.8, mew=0.7, color=col, mfc=col if fill else "white",
                            label=lab))
    fig.legend(handles=h, loc="outside lower center", ncol=ncol, fontsize=7, frameon=False, handletextpad=0.3,
               columnspacing=1.0, borderaxespad=0.2)


FMT_KEY = [("FP16", "s", True, COL["fp16"]), ("BF16", "s", True, COL["bf16"])]


def guide(ax, x, y, p, lo=0.55, hi=2.0):
    a = float(np.exp(np.mean(np.log(np.asarray(y) / np.asarray(x) ** p))))
    xx = np.linspace(lo, hi, 50)
    ax.plot(xx, a * xx**p, color="k", lw=0.6, ls="--")


def rms(x):
    x = np.array([np.nan if v is None else v for v in x], float)
    return float(np.sqrt(np.nanmean(x**2)))


def fig_wb():
    v12 = rj("results", "v12_momentum.json")["rows"]
    v13 = rj("results", "v13_momentum.json")["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.85), constrained_layout=True)
    ax = axs[0]
    s = [x for x in v12 if x["coll"] == "std" and x["om"] >= 1.0]
    guide(ax, [x["om"] for x in s], [x["rms_dJ"] for x in s], 1)
    for prec in ("fp16", "bf16"):
        for c in ("std", "mrt", "proj"):
            q = [x for x in v12 if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [x["rms_dJ"] for x in q], f"{c}/bgk", prec)
        for c in ("imx/bgk", "irb/bgk"):
            q = [x for x in v13 if f"{x['coll']}/{x['rates']}" == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [x["rms_dJ"] for x in q], c, prec, ms=2.6)
        q = [x for x in rj("results", "v14W.json")["a"]["rows"] if x["prec"] == prec]  # TRT, odd rate fl(2 - omega)
        pts(ax, [x["om"] for x in q], [x["new"]["dJx"] for x in q], "std/l4", prec, ms=2.6)
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.5, 1, 2, 4])
    ax.set_yticks([], minor=True)
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.set_ylim(0.1, 5)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"rms $\Delta J/\epsilon_{\mathsf u}$")
    ax.set_xlim(0.5, 2.05)
    panel(ax, "a")
    ax = axs[1]
    k1 = [x for x in rj("results", "v11_K1.json")["sr"] if x["block"] == "K1c" and x["om_m"] is None]
    pr = [x for x in rj("results", "v13_pred.json") if x.get("kind") == "sr"]
    kp = lambda x: float(np.mean(x.get("kappa_pred", x.get("kappa"))))
    s = [x for x in k1 if x["coll"] == "std"]
    guide(ax, [x["om"] for x in s], [kp(x) for x in s], 2)
    for prec in ("fp16", "bf16"):
        for c in ("std", "mrt", "proj"):
            q = [x for x in k1 if x["coll"] == c and x["prec"] == prec]
            pts(ax, [x["om"] for x in q], [kp(x) for x in q], f"{c}/bgk", prec, ms=2.6)
        for c in ("imx/bgk", "irb/bgk"):
            q = [x for x in pr if f"{x['coll']}/{x['rates']}" == c and x["prec"] == prec and x["chi_t"] == 0.3]
            pts(ax, [x["om"] for x in q], [kp(x) for x in q], c, prec, ms=2.4)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\kappa$")
    ax.set_xlim(0.5, 2.05)
    panel(ax, "b")
    key(fig, [("BGK", "o", True, "k"), ("moment space", "s", True, "k"), ("TRT, (a) only", "x", True, "k"),
              ("projected", "^", False, "k"), ("increment MRT, order 1", "D", False, "k"),
              ("increment MRT, order 2", "p", False, "k")] + FMT_KEY
        + [(r"$\propto\omega$, $\omega^2$", "-", True, "k")], 3)
    save(fig, "fig_v13_wb")


def fig_walk():
    runs = rjl("results", "v13d_runs.jsonl.gz")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.65), constrained_layout=True)
    ax = axs[0]
    t1 = [r for r in runs if r["set"] == "WP2" and r.get("iv", "none") == "none" and r["rounding"] == "sr"
          and r["variant"] == "horner" and "cst" not in r["key"] and r["rates"] == "bgk"]  # without the old-form TRT
    for prec in ("fp16", "bf16"):
        q = [r for r in t1 if r["prec"] == prec]
        if not q:
            continue
        a = np.concatenate([np.array(r["th_sub"], float)[-1] for r in q])
        b = np.concatenate([np.array(r["kx_sub"], float)[-1] for r in q])
        ax.plot(b, a, ls="none", marker=".", ms=1.0, color=COL[prec], alpha=0.5, rasterized=True)
    ax.plot([-13, 13], [-13, 13], color="k", lw=0.5)
    ax.set_xlim(-13, 13)
    ax.set_ylim(-13, 13)
    ax.set_xlabel(r"$k\int V\,dt$ (rad)")
    ax.set_ylabel(r"$\hat\theta$ (rad)")
    panel(ax, "a")
    ax = axs[1]
    lo, hi = 3e-3, 6
    xx = np.array([lo, hi])
    ax.fill_between(xx, xx / 1.5, 1.5 * xx, color=F.SHADE, lw=0, alpha=0.6)
    ax.plot(xx, xx, color="k", lw=0.5)
    pred = {p["key"]: p for p in rjl("results", "v13d_cand.jsonl")}
    for r in [r for r in runs if r["set"] == "V14" and r["key"] in pred]:
        fill = r["coll"] == "std"
        ax.plot(pred[r["key"]]["theta_rms_T"], rms(r["th_sub"][-1]), ls="none", marker="o", ms=2.6, mew=0.6,
                color=COL[r["prec"]], mfc=COL[r["prec"]] if fill else "white")
    sp = {p["key"]: p for p in rjl("results", "v13s_pred.jsonl")}
    for r in rjl("results", "v13s_runs.jsonl.gz"):
        if r["rates"] != "bgk":  # the TRT rows of v13 are the old form of the odd constant (results/v14W.md)
            continue
        fill = r["coll"] == "std" and r["rates"] == "bgk"
        ax.plot(sp[r["key"]]["theta_pred"], rms(r["theta"][-1]), ls="none", marker="*", ms=4.5, mew=0.6,
                color=COL[r["prec"]], mfc=COL[r["prec"]] if fill else "white")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"predicted $\hat\theta_{\mathrm{rms}}$ (rad)")
    ax.set_ylabel(r"$\hat\theta_{\mathrm{rms}}$ (rad)")
    panel(ax, "b")
    key(fig, [(r"$1\times N$, BGK", "o", True, "k"), (r"$1\times N$, increment", "o", False, "k"),
              (r"$N\times N$, BGK", "*", True, "k"), (r"$N\times N$, increment", "*", False, "k")] + FMT_KEY, 3)
    save(fig, "fig_v13_walk")


def fig_nx():
    A = rj("results", "v13c.json")["A"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1), constrained_layout=True)
    shade = {13: "#9ecae1", 38: "#4292c6", 66: "#08306b"}
    seen = set()
    for d in A:
        if d["prec"] != "bf16" or d["ny"] not in shade or d["nx"] > d["ny"]:  # N_x > N_y: seeded instability (block S)
            continue
        key = (d["rounding"], d["ny"], d["nx"], d["coll"])
        if key in seen:
            continue
        seen.add(key)
        mk = "o" if d["rounding"] == "sr" else "v"
        fill = d["coll"] == "std"
        ax.plot(d["nx"], d["theta_rms"], ls="none", marker=mk, ms=3.2, mew=0.7, color=shade[d["ny"]],
                mfc=shade[d["ny"]] if fill else "white")
    for ny in shade:
        q = sorted([d for d in A if d["prec"] == "bf16" and d["ny"] == ny and d["rounding"] == "sr"
                    and d["coll"] == "proj" and d.get("Erest", 0) <= 0.9], key=lambda d: d["nx"])
        if q:
            ax.plot([q[0]["nx"], q[-1]["nx"]], [q[0]["theta_rms"], q[0]["theta_rms"] * (q[-1]["nx"] / q[0]["nx"]) ** -0.5],
                    color=shade[ny], lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$N_x$")
    ax.set_ylabel(r"$\hat\theta_{\mathrm{rms}}$")
    save(fig, "fig_v13_nx")


def t4_rows():
    """Rows of results/v13d_T4.md: cell, coll, iv, theta, theta of the 16-bit run, rms kX, mean beta_sin (16-bit)."""
    out = []
    for ln in open(os.path.join(ROOT, "results", "v13d_T4.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 11 or c[2] not in ("remove", "impose", "linear") or c[1] not in ("std", "proj"):
            continue
        ms, mb = c[6].replace(")", "").split("(")
        out.append({"cell": c[0], "coll": c[1], "iv": c[2], "th": float(c[3]), "th0": float(c[4]), "kx": float(c[5]),
                    "b": float(ms), "b0": float(mb)})
    return out


def fig_iv():
    rows = t4_rows()
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.15), constrained_layout=True)
    mk = {"impose": "^", "remove": "v", "linear": "s"}
    c = COL["bf16"]
    ax = axs[0]
    lo, hi = 5e-3, 8
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.5)
    for r in rows:
        f = r["coll"] == "std"
        ax.plot(r["th0"], r["th"], ls="none", marker=mk[r["iv"]], ms=3.0, mew=0.7, color=c, mfc=c if f else "white")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.08, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$\hat\theta_{\mathrm{rms}}$, 16-bit run")
    ax.set_ylabel(r"$\hat\theta_{\mathrm{rms}}$, intervention")
    panel(ax, "a")
    ax = axs[1]
    ax.plot([-0.1, 0.9], [-0.1, 0.9], color="k", lw=0.5)
    for r in rows:
        f = r["coll"] == "std"
        ax.plot(r["b0"], r["b"], ls="none", marker=mk[r["iv"]], ms=3.0, mew=0.7, color=c, mfc=c if f else "white")
    ax.set_xlim(-0.05, 0.85)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xlabel(r"mean $\hat\beta_{\sin}$, 16-bit run")
    ax.set_ylabel(r"mean $\hat\beta_{\sin}$, intervention")
    panel(ax, "b")
    save(fig, "fig_v13_iv")


if __name__ == "__main__":
    fig_iv()
    fig_wb()
    fig_walk()
    fig_nx()

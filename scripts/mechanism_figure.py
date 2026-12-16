"""Figure of the mechanism runs (results/mechanism_fit.json) -> results/fig_mechanism.{pdf,png}.

    uv run --no-project --with matplotlib --with numpy python scripts/mechanism_figure.py

(a) E1: beta against the injected amplitude a, per-population (open) and Pi-only (filled) injection.
(b) A1: measured half rms step change of Pi per level kick (about the replica mean, early window)
    against sigma; per-node AR(1) and linear collide-stream model with white kicks.
(c) J1: beta per e-fold for the long runs (chi_h / sqrt(nu) ~ 4.5 and 9).
(d) I1: beta against chi g (deviation ulp) for shifted and unshifted runs, with the base crossover curve.
"""

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

F = json.load(open("results/mechanism_fit.json"))
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))

# (a)
a = ax[0, 0]
pts = sorted({(t["prec"], t["n"], round(t["omega"], 3)) for t in F["e1"]})
cols = plt.cm.viridis(np.linspace(0, 0.9, len(pts)))
for c, pt in zip(cols, pts):
    ts = [t for t in F["e1"] if (t["prec"], t["n"], round(t["omega"], 3)) == pt]
    A = [0.125] + [t["a"] for t in ts]
    a.plot(A, [ts[0]["beta0"]] + [t["beta_old"] for t in ts], "o--", mfc="none", color=c, ms=3.5, lw=0.7)
    a.plot(A, [ts[0]["beta0"]] + [t["beta_pi"] for t in ts], "o-", color=c, ms=3.5, lw=0.9,
           label=f"{pt[0]} N={pt[1]} $\\omega$={pt[2]:g}")
a.set_xscale("log", base=2)
a.set_xlabel("injected amplitude $a$ (ulp; leftmost: $a=0$)")
a.set_ylabel(r"$\beta$ (first e-fold)")
a.set_ylim(-1.1, 1.4)
a.axhline(0, color="0.6", lw=0.5)
a.legend(fontsize=5.5, ncol=2, loc="upper left", frameon=False)
a.set_title("(a) noise injection: open per-population, filled Pi only", fontsize=7.5, loc="left")

# (b)
b = ax[0, 1]
P = F["a1_points_level"]
sg = np.array([p["sigma"] for p in P])
gk = np.array([p["gP"] / np.mean(p["kick"]) for p in P])
b.loglog(sg, gk, "o", ms=3, color="#08306b", mfc="none", label="measured $g_\\Pi$ / level kick")
x = np.geomspace(0.003, 1, 100)
cv = np.array(F["dlin_curve"])
b.loglog(cv[:, 0], cv[:, 1], "-", color="#d55e00", label="linear collide-stream, white kicks")
b.loglog(x, np.sqrt(2) / np.sqrt(2 * x), ":", color="0.3", label=r"per-node AR(1): $s_\Pi/\sqrt{2\sigma}$")
b.set_xlabel(r"$\sigma = 2-\omega$")
b.set_ylabel("$g_\\Pi$ per level kick")
b.legend(fontsize=6, frameon=False)
b.set_title("(b) what g measures (early window)", fontsize=7.5, loc="left")

# (c)
c = ax[1, 0]
for t in F["j1"]:
    if abs(t["x"] - 4.5) < 0.4 or t["x"] > 8:
        e = np.arange(len(t["beta"])) + 0.5
        e[0] = 0.6
        ls = "-" if t["x"] > 8 else "--"
        c.plot(e, t["beta"], ls, marker="o", ms=2.5, lw=0.8,
               label=f"{t['prec']} $\\omega$={t['omega']:g} x={t['x']:.1f}")
c.axhline(-0.5, color="0.6", lw=0.5)
c.set_xlabel(r"$\lambda_{64} t$ (e-folds)")
c.set_ylabel(r"$\beta$ per e-fold")
c.set_ylim(-1.5, 0.3)
c.legend(fontsize=5.5, ncol=2, frameon=False, loc="lower left")
c.set_title(r"(c) long runs, $x=\chi_h/\sqrt{\nu}$ (threshold 4.3)", fontsize=7.5, loc="left")

# (d)
d = ax[1, 1]
x0, p = F["collapse"]["new series rows (i.i.d. replicas)"]["chi g (late, about the replica mean)"]["x0"], \
    F["collapse"]["new series rows (i.i.d. replicas)"]["chi g (late, about the replica mean)"]["p"]
xx = np.geomspace(0.03, 3000, 200)
d.semilogx(xx, -1 / (1 + (xx / x0) ** p), "-", color="0.4", lw=0.8, label="base crossover fit")
for sh, mk, lab in ((True, "o", "shifted"), (False, "s", "unshifted")):
    for om, colr in ((1.5, "#08306b"), (1.8, "#4292c6"), (1.9, "#d55e00"), (1.99, "#999999")):
        ts = [t for t in F["i1"] if t["shift"] == sh and abs(t["omega"] - om) < 1e-3 and t["beta"] is not None]
        xs = [t["chi_h"] * (t["g_lr"] or t["g_l"]) for t in ts]
        d.semilogx(xs, [t["beta"] for t in ts], mk, ms=3.5, color=colr, mfc=colr if sh else "none",
                   label=f"{lab} $\\omega$={om:g}")
d.set_ylim(-1.6, 1.0)
d.set_xlabel(r"$\chi g$ ($g$ about the replica mean, ulp of the deviation)")
d.set_ylabel(r"$\beta$")
d.legend(fontsize=5.5, ncol=2, frameon=False, loc="upper left")
d.set_title("(d) unshifted against shifted", fontsize=7.5, loc="left")

fig.tight_layout()
fig.savefig("results/fig_mechanism.pdf")
fig.savefig("results/fig_mechanism.png", dpi=200)
print("results/fig_mechanism.{pdf,png}")

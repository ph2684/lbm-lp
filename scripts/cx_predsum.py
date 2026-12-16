"""Summary of the registered SR predictions for notes/counterexamples-prereg.md (prints markdown bullets)."""
import json
import math
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(t):
    return json.load(open(os.path.join(R, f"counterexamples_pred_{t}.json")))


def kn(r):
    return 3 * r["nu"] if r["scheme"].startswith("ftcs") else 1 / r["om"] - 0.5


def slope(rows):
    x = np.log([kn(r) + 0.5 for r in rows])
    y = np.log([np.mean(r["kappa"]) for r in rows])
    return float(np.polyfit(x, y, 1)[0])


A = load("A")
print("A:")
for s in ("ftcs_d", "ftcs_a", "ftcs_w", "d1q3"):
    out = []
    for p in ("fp16", "bf16"):
        for c in (0.03, 0.3, 3.0):
            rs = sorted([r for r in A if r["scheme"] == s and r["prec"] == p and r["block"] == "AC" and r["chi_t"] == c],
                        key=kn)
            if len(rs) >= 3:
                out.append(f"{p} chi {c}: kappa {np.mean(rs[0]['kappa']):.3g} (Kn {kn(rs[0]):.2g}) -> "
                           f"{np.mean(rs[-1]['kappa']):.3g} (Kn {kn(rs[-1]):.2g}), s {slope(rs):+.2f}")
    print(f"  {s}: " + "; ".join(out))
C = load("C")
print("C:")
X = np.column_stack([np.ones(len(C)), np.log([r["om"] for r in C]), np.log([r["om_m"] for r in C])])
y = np.log([np.mean(r["kappa"]) for r in C])
print("  fit kappa = c om+^a om-^b:", np.linalg.lstsq(X, y, rcond=None)[0])
for p in ("fp16", "bf16"):
    for c in (0.3, 3.0):
        M = np.full((3, 3), np.nan)
        for r in C:
            if r["prec"] == p and r["chi_t"] == c:
                M[(1.2, 1.5, 1.9).index(r["om"]), (1.2, 1.5, 1.9).index(r["om_m"])] = np.mean(r["kappa"])
        print(f"  {p} chi {c} kappa rows om+ 1.2/1.5/1.9, cols om- 1.2/1.5/1.9:", np.round(M, 2).tolist())
for t in ("D", "E", "F"):
    print(t + ":")
    for r in load(t):
        print("  ", {k: r.get(k) for k in ("block", "prec", "n", "om", "kvec", "case", "m2", "ratio", "chi_t")},
              f"sd {r['beta_sd']:.4g} bias {r['beta_bias']:.3g} kappa {np.round(r['kappa'], 2).tolist()}")

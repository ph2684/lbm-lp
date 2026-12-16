"""v16 stage 1: closed forms of the theory study (notes/v16-theory-study.md) against committed records; no run.

    uv run python scripts/v16_stage1.py      # writes results/v16_stage1.json and prints the tables

1. Store floor of the shear wave, from the exact ulp of the equilibrium populations, against the closed form with
   gamma = 1/(4 ln 2): d_y = D_y/(N U^2) = 18 gamma, d_x (J_x or mass) = 162 gamma, kappa = 3 gamma/8; its dependence
   on the position of the amplitude within its binade; and the records: v13 M1 (|dJ_x|, |dM| per step, 1 x 32,
   U = 0.01), v13 M2 (sampled kappa on 1 x N, U = 0.01), v14 V c (D and kappa on N x N, U = 0.08, four times).
2. D_BGK = D_floor + omega^2 D_def: slope of log(D_BGK - D_floor) against log omega, v13 M1 (J_x) and v13 M2 (kappa).
3. The corrected roundoff after one decay time: amplitude scatter against eps [kappa N^(2-d)/(4 pi^2 nu)]^(1/2) and
   the crossover N* with e_tr = k^2/12 (v15.1 records with the correction of both totals, results/v15_1_mass.json).
4. The viscosity defect with a flow across the wave: D1Q3 advection-diffusion with an equilibrium linear in the
   advecting velocity, nu (1 - 3 V^2).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
FMT = {"fp16": (11, -14), "bf16": (8, -126)}
GAMMA = 1.0 / (4.0 * math.log(2.0))
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([16.0, 4, 4, 4, 4, 1, 1, 1, 1])
INC = ("proj", "imx", "irb")


def rj(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def ulp_over_eps(x, prec):
    """ulp(x) / eps with eps = 2^-p (subnormals kept); 0 for x = 0, which SR stores exactly."""
    p, emin = FMT[prec]
    a = np.abs(x)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, 2.0 ** (np.maximum(e, emin) + 1), 0.0)


def floor(prec, n, A, phase=0.0):
    """Store floor of u_x = A sin(2 pi y/n + phase) at rest, equilibrium populations F_i = 36 (f_i - w_i)."""
    ux = A * np.sin(2 * np.pi * np.arange(n) / n + phase)
    F = W[:, None] * (3 * CX[:, None] * ux + 4.5 * CX[:, None] ** 2 * ux ** 2 - 1.5 * ux ** 2)
    v = ulp_over_eps(F, "bf16" if prec == "bf16" else "fp16") ** 2 / 6.0
    s = np.sin(2 * np.pi * np.arange(n) / n + phase)
    var_jx = (CX[:, None] ** 2 * v).sum(0)
    kappa = n * (4.0 / n ** 2) * (s ** 2 * var_jx).sum() / (36.0 ** 2 * A ** 2)
    return {"dy": float((CY[:, None] ** 2 * v).sum() / (n * A * A)), "dx": float(var_jx.sum() / (n * A * A)),
            "dm": float(v.sum() / (n * A * A)), "kappa": kappa}


def stats(x):
    x = np.asarray(x, float)
    return {"n": int(x.size), "gm": float(np.exp(np.mean(np.log(x)))), "min": float(x.min()), "max": float(x.max())}


def part1():
    out = {"gamma": GAMMA, "closed": {"dy": 18 * GAMMA, "dx": 162 * GAMMA, "kappa": 3 * GAMMA / 8}}
    # binade position: A over one binade, a long lattice so that the nodes sample the sine finely;
    As = 2.0 ** np.linspace(-10, -9, 129)[:-1]  # small A: the U^2 parts negligible, only the binade position
    for prec in FMT:
        fl = [floor(prec, 4096, A) for A in As]
        out[f"binade_{prec}"] = {k: [min(f[k] for f in fl), max(f[k] for f in fl)] for k in ("dy", "dx", "kappa")}
    out["at_U"] = {f"{prec} U={U}": floor(prec, 4096, U) for prec in FMT for U in (0.01, 0.02, 0.05, 0.08)}
    # v13 M1: 1 x 32, U = 0.01, one SR step from the dithered state, 1024 replicas
    m1 = []
    for r in rj("v13_momentum.json")["rows"]:
        if r["coll"] in INC and r["rates"] == "bgk":
            f = floor(r["prec"], 32, 0.01)
            m1.append({"prec": r["prec"], "om": r["om"], "coll": r["coll"],
                       "Jx_over_floor": r["rms_dJ"] / math.sqrt(f["dx"] * 32 * 1e-4),
                       "Jx_over_closed": r["rms_dJ"] / math.sqrt(162 * GAMMA * 32 * 1e-4),
                       "M_over_floor": r["rms_dM"] / math.sqrt(f["dm"] * 32 * 1e-4)})
    out["v13_M1"] = {k: stats([x[k] for x in m1]) for k in ("Jx_over_floor", "Jx_over_closed", "M_over_floor")}
    # v13 M2: kappa sampled at lambda t = 0.2, 0.6, 1.0 on 1 x N, U = 0.01, SR, increment collisions, single rate
    m2, m2c = [], []
    for r in rj("v13_pred.json"):
        if r["kind"] == "sr" and r["rates"] == "bgk" and r["coll"] in INC:
            for lt, k in zip((0.2, 0.6, 1.0), r["kappa"]):
                m2.append(k / floor(r["prec"], r["n"], r["U"] * math.exp(-lt))["kappa"])
                m2c.append(k / (3 * GAMMA / 8))
    out["v13_M2_kappa_over_floor"] = stats(m2)
    out["v13_M2_kappa_over_closed"] = stats(m2c)
    # v14 V c: N x N, U = 0.08, lambda t = 0, 0.2, 0.6, 1.0; D and kappa of the increment collision and the control
    vc = []
    for r in rj("v14V.json")["c"]["rows"]:
        A = 0.08 * math.exp(-r["lamt"])
        f = floor(r["prec"], r["N"], A)
        for arm in ("irb", "ctl"):
            vc.append({"arm": arm, "prec": r["prec"], "N": r["N"], "lamt": r["lamt"],
                       "d": r[f"D_{arm}"] / (r["N"] ** 2 * A * A), "d_floor": f["dy"],
                       "kappa": r[f"kappa_{arm}"], "kappa_floor": f["kappa"]})
    out["v14V_c"] = {
        "d_over_floor": stats([x["d"] / x["d_floor"] for x in vc]),
        "d_over_closed": stats([x["d"] / (18 * GAMMA) for x in vc]),
        "kappa_over_floor": stats([x["kappa"] / x["kappa_floor"] for x in vc]),
        "kappa_over_closed": stats([x["kappa"] / (3 * GAMMA / 8) for x in vc]),
        "d_floor_range": [min(x["d_floor"] for x in vc), max(x["d_floor"] for x in vc)],
        "d_range": [min(x["d"] for x in vc), max(x["d"] for x in vc)]}
    return out


def part2():
    """log-log slope of the BGK excess over the increment floor against omega (2 if D_def is independent of omega)."""
    out = {}
    rows = rj("v13_momentum.json")["rows"]
    for prec in FMT:
        inc = np.mean([r["rms_dJ"] ** 2 for r in rows if r["prec"] == prec and r["coll"] in INC and r["rates"] == "bgk"])
        pts = [(r["om"], r["rms_dJ"] ** 2 - inc) for r in rows if r["prec"] == prec and r["coll"] == "std"
               and r["rates"] == "bgk"]
        om, ex = np.array(pts).T
        out[f"M1_Jx_{prec}"] = {"slope": float(np.polyfit(np.log(om), np.log(ex), 1)[0]),
                                "Ddef_over_floor": (ex / om ** 2 / inc).round(1).tolist(), "om": om.tolist()}
    pr = rj("v13_pred.json")
    for prec in FMT:
        inc = np.mean([np.mean(r["kappa"]) for r in pr if r["prec"] == prec and r["kind"] == "sr"
                       and r["rates"] == "bgk" and r["coll"] in INC])
        pts = [(r["om"], np.mean(r["kappa"]) - inc) for r in pr if r["prec"] == prec and r["kind"] == "sr"
               and r["rates"] == "bgk" and r["coll"] == "std"]
        om, ex = np.array(pts).T
        b = ex / om ** 2
        out[f"M2_kappa_{prec}"] = {"slope": float(np.polyfit(np.log(om), np.log(ex), 1)[0]), "n": int(om.size),
                                   "b_over_floor_gm": float(np.exp(np.mean(np.log(b / inc)))),
                                   "b_cv": float(np.std(b) / np.mean(b))}
    return out


def part3():
    """Corrected runs at rest (v15.1 records, increment collision, both totals restored, 2 - omega = 0.05)."""
    out = {"rows": []}
    nu = (1 / 1.95 - 0.5) / 3
    for r in rj("v15_1_mass.json")["A"]["rows"]:
        if r["flow"] != [0.0, 0.0]:
            continue
        eps = 2.0 ** -FMT[r["prec"]][0]
        kf = floor(r["prec"], r["N"], 0.08)["kappa"]
        sd_law = eps * math.sqrt(kf / (4 * math.pi ** 2 * nu))  # d = 2: no N
        out["rows"].append({"prec": r["prec"], "N": r["N"], "e_mode": r["e_mode"], "dA_sd": r["dA"]["sd"],
                            "theta_rms": r["theta_rms"], "sd_law_floor": sd_law, "e_tr": r["e_tr"],
                            "sd_over_law": r["dA"]["sd"] / sd_law, "emode_over_law": r["e_mode"] / sd_law})
    for prec in FMT:
        eps = 2.0 ** -FMT[prec][0]
        e = eps * math.sqrt(3 * GAMMA / 8 / (4 * math.pi ** 2 * nu))
        em = [x["e_mode"] for x in out["rows"] if x["prec"] == prec]
        out[f"Nstar_{prec}"] = {"closed_amplitude_only": math.pi / math.sqrt(3 * e),
                                "from_mean_measured_e_mode": math.pi / math.sqrt(3 * float(np.exp(np.mean(np.log(em)))))}
    return out


def part4():
    return {"defect_pct_at_0.08": 100 * 3 * 0.08 ** 2}


def main():
    res = {"floor": part1(), "bgk": part2(), "corrected": part3(), "crossflow": part4()}
    with open(os.path.join(RES, "v16_stage1.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1)[:12000])


if __name__ == "__main__":
    main()

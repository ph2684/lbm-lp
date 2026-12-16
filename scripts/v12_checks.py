"""Checks for the v12 response (paper/v12-response.md), all small.

    uv run python scripts/v12_checks.py momentum      # 2b: total (k = 0) momentum and mass change per SR step -> results/v12_momentum.{json,md}
    uv run python scripts/v12_checks.py lambda4       # 2c: SR kick variance kappa along Lambda = 1/4 (TRT)  -> results/v12_lambda4.{json,md}
    uv run python scripts/v12_checks.py rz [--raw DIR] # 2a: RZ c after the TwoSum fix of _colx against v11  -> results/v12_rz_twosum.{json,md}

2a pairs the re-run of ``v11_controls.py run --test Z12`` (same keys, same initial states) with the v11 records in
results/v11_runs.jsonl.gz; B = (c - c_store) / omega with c_store of results/v11_K6.json (the per-operation count,
which does not use _colx).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import counterexamples as cx  # noqa: E402
import v11_controls as vc  # noqa: E402

RES = vc.RES
U = vc.U_DEF
MOM_OMS = (0.6, 1.0, 1.2, 1.5, 1.7, 1.8, 1.9, 1.95, 1.98)


def _dump(name, obj, md):
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    with open(os.path.join(RES, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


def _jm(f):
    """Column totals of momentum J_x and mass M (exact sums of the stored populations, per replica)."""
    J = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]).sum(-1)
    return J, f.sum(axis=(0, -1))


def momentum(n=32, reps=1024):
    """rms change of the column-total momentum and mass in one SR step from the dithered initial state (the design of
    ``v11_controls.py selftest`` item 3), over omega; units eps (unit roundoff, populations scaled by 36)."""
    rows = []
    for prec in vc.PRECS:
        eps = vc.EPS[prec]
        for om in MOM_OMS:
            for coll in vc.COLLS:
                s = vc.XCol(prec, n, om, U, reps, "sr", "horner", None, coll, salt="v12mom")
                J0, M0 = _jm(s.f)
                s.step(1)
                J1, M1 = _jm(s.f)
                dJ, dM = (J1 - J0) / eps, (M1 - M0) / eps
                rows.append({"prec": prec, "om": om, "coll": coll, "n": n, "reps": reps,
                             "rms_dJ": float(np.sqrt(np.mean(dJ ** 2))), "mean_dJ": float(np.mean(dJ)),
                             "rms_dM": float(np.sqrt(np.mean(dM ** 2))), "mean_dM": float(np.mean(dM))})
    slopes = {}
    for prec in vc.PRECS:
        for coll in vc.COLLS:
            sel = [r for r in rows if r["prec"] == prec and r["coll"] == coll and r["om"] >= 1.0]
            x = np.log([r["om"] for r in sel])
            y = np.log([r["rms_dJ"] for r in sel])
            slopes[f"{prec}_{coll}"] = float(np.polyfit(x, y, 1)[0])
    md = [f"# Total momentum and mass change in one SR step (N_y = {n}, N_x = 1, {reps} replicas, U = {U})", "",
          "rms over replicas of the change of the column totals sum_y J_x and sum_y M (exact sums of stored "
          "populations, 36-scaled), in units of the unit roundoff. Relative sampling error of an rms about "
          f"{100 / math.sqrt(2 * reps):.1f}%.", "",
          "| format | omega | J std | J moment-space | J projected | std/proj | M std | M projected |",
          "|---|---|---|---|---|---|---|---|"]
    for prec in vc.PRECS:
        for om in MOM_OMS:
            d = {r["coll"]: r for r in rows if r["prec"] == prec and r["om"] == om}
            md.append(f"| {prec} | {om} | {d['std']['rms_dJ']:.3g} | {d['mrt']['rms_dJ']:.3g} | {d['proj']['rms_dJ']:.3g} "
                      f"| {d['std']['rms_dJ'] / d['proj']['rms_dJ']:.3g} | {d['std']['rms_dM']:.3g} "
                      f"| {d['proj']['rms_dM']:.3g} |")
    md += ["", "d ln rms(dJ) / d ln omega over omega >= 1: " +
           ", ".join(f"{k} {v:.2f}" for k, v in slopes.items())]
    _dump("v12_momentum", {"rows": rows, "slopes_om_ge_1": slopes}, md)


L4_OMP = (1.5, 1.9, 1.95, 1.98)


def lambda4(chi=0.3):
    """kappa (units eps^2 / N) from single SR steps (``v11_controls.pred_job``) along Lambda = 1/4, omega_- = 2 - omega_+,
    next to BGK at the same omega_+ (standard collision, Horner, N from chi = 0.3 at omega_+)."""
    rows = []
    for prec in vc.PRECS:
        for op in L4_OMP:
            n = round(cx.n_lbm(prec, op, chi))
            for om_m in (2.0 - op, None):
                j = vc.pt("L4", "sr", prec, "lbm", n, 1, om=op, coll="std", **({"om_m": om_m} if om_m else {}))
                p = vc.pred_job(j)
                rows.append({"prec": prec, "om_p": op, "om_m": om_m if om_m else op, "n": n,
                             "kappa": p["kappa"], "kappa_mean": float(np.mean(p["kappa"]))})
    md = [f"# SR kick variance along Lambda = 1/4 (TRT, omega_- = 2 - omega_+) and BGK, chi = {chi} at omega_+", "",
          "kappa in units eps^2 / N, sampled from 512 single SR steps of stored states at 0.2, 0.6, 1 decay times "
          "(mean of the three).", "",
          "| format | omega_+ | N | omega_- (TRT) | kappa TRT | kappa BGK | BGK / TRT |", "|---|---|---|---|---|---|---|"]
    for prec in vc.PRECS:
        for op in L4_OMP:
            t = next(r for r in rows if r["prec"] == prec and r["om_p"] == op and r["om_m"] != op)
            b = next(r for r in rows if r["prec"] == prec and r["om_p"] == op and r["om_m"] == op)
            md.append(f"| {prec} | {op} | {t['n']} | {t['om_m']:.2f} | {t['kappa_mean']:.3g} | {b['kappa_mean']:.3g} "
                      f"| {b['kappa_mean'] / t['kappa_mean']:.3g} |")
    _dump("v12_lambda4", {"rows": rows, "chi": chi}, md)


def _c(r):
    b = [x for x in r["beta_1"] if x is not None]
    return float(np.mean(b)) * r["chi"]


def rz(raw):
    new = cx.load(os.path.join(raw, "v11_runs.jsonl")) if raw else cx.load(os.path.join(RES, "v12_rz_runs.jsonl.gz"))
    old = cx.load(os.path.join(RES, "v11_runs.jsonl.gz"))
    cst = {round(a["om"], 4): a["kappa_post"] for a in json.load(open(os.path.join(RES, "v11_K6.json")))["a"]}
    rows = []
    for k, r in sorted(new.items(), key=lambda kv: (kv[1]["block"], kv[1]["prec"], kv[1].get("coll"), kv[1]["om"])):
        o = old[k]
        cn, co = _c(r), _c(o)
        row = {"block": r["block"], "prec": r["prec"], "coll": r.get("coll"), "om": r["om"], "n": r["n"],
               "chi": r["chi"], "c_v11": co, "c_v12": cn, "rel": cn / co - 1}
        if r["block"] == "K6a":
            cs = cst[round(r["om"], 4)]
            row.update({"c_store": cs, "B_v11": (co - cs) / r["om"], "B_v12": (cn - cs) / r["om"]})
        rows.append(row)
    k6 = [r for r in rows if r["block"] == "K6a"]
    summ = {"max_abs_rel": max(abs(r["rel"]) for r in rows),
            "by_prec": {p: max((abs(r["rel"]) for r in rows if r["prec"] == p), default=None)
                        for p in ("fp16", "bf16", "fp32")},
            "B_v11": [min(r["B_v11"] for r in k6), max(r["B_v11"] for r in k6)],
            "B_v12": [min(r["B_v12"] for r in k6), max(r["B_v12"] for r in k6)]}
    md = ["# RZ: c = beta_1 chi before (v11) and after (v12) the TwoSum fix of _colx", "",
          "Same keys, initial states and replicas as v11; only the RZ sums changed.", "",
          "| block | format | collision | omega | N | c v11 | c v12 | change |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['block']} | {r['prec']} | {r['coll']} | {r['om']} | {r['n']} | {r['c_v11']:.4g} | "
                  f"{r['c_v12']:.4g} | {100 * r['rel']:+.2f}% |")
    md += ["", f"Largest |change|: {100 * summ['max_abs_rel']:.2f}% (by format: " +
           ", ".join(f"{p} {100 * v:.2f}%" for p, v in summ["by_prec"].items() if v is not None) + ")",
           f"K6a B = (c - c_store)/omega: v11 {summ['B_v11'][0]:.3f}-{summ['B_v11'][1]:.3f}, "
           f"v12 {summ['B_v12'][0]:.3f}-{summ['B_v12'][1]:.3f}"]
    _dump("v12_rz_twosum", {"rows": rows, "summary": summ}, md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("momentum", "lambda4", "rz"))
    ap.add_argument("--raw", default=None, help="raw dir of the Z12 re-run (default: results/v12_rz_runs.jsonl.gz)")
    a = ap.parse_args()
    {"momentum": momentum, "lambda4": lambda4, "rz": lambda: rz(a.raw)}[a.cmd]()


if __name__ == "__main__":
    main()

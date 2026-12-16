"""v22: the registered analysis of notes/v22-prereg.md (section 3), on the records of scripts/v22_runs.py.

    uv run --no-project --with numpy --with scipy python scripts/v22_analysis.py                      # results/v22_runs.jsonl.gz -> results/v22.json, v22.md
    uv run --no-project --with numpy --with scipy python scripts/v22_analysis.py --rec <jsonl> --smoke  # any records: runs every step, prints counts only

Per arm (format, fully 16-bit or mixed) and lattice N, the replicas of all chunks pooled:
    y   = ln(e_mode / F),  e_mode = (rms theta^2 + rms dA^2)^(1/2),  F = (4/3)^(1/2) E13
    y_A = ln(rms dA / E13),  y_th = ln(3^(1/2) rms theta / E13)
    E13 = eps (kappa / (4 pi^2 nu))^(1/2), kappa the store-floor kappa of the stored values (v16_stage1.floor) averaged
    over A = 0.08 exp(-t), t = 0, 0.2, ..., 1.
s.e. by bootstrap over the pooled replicas (2000 resamples, a generator per cell).  Error check E (batch means): per
cell, the s.e. of ln e_mode from the K chunks, s_K = sd(e_c^2) / (2 K^(1/2) mean(e_c^2)), against the bootstrap s.e.;
f^2 = sum (K - 1) (s_K / s_boot)^2 / sum (K - 1), 95 % interval from chi^2 on sum (K - 1) degrees of freedom.
sigma = max(1, f) s_boot for every criterion.  Slopes: weighted least squares of y on ln N.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import zlib

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "paper", "scripts"))

import v15_1_analysis as A  # noqa: E402  (Arm: theta unwrapped, dA, nu at the last mark)
from v16_stage1 import floor as store_floor  # noqa: E402

EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
NREP = {"fp16": {24: 128, 38: 128, 66: 64, 96: 32}, "bf16": {24: 128, 38: 128}}
CHUNK = 8
NB = 2000
LO, HI = math.log(0.8), math.log(1.25)  # the floor band
PMAX = math.log(1.25) / math.log(4.0)  # a slope that changes y by 25 % over N = 24 -> 96
V21B = {("fp16", "16"): -0.382, ("fp16", "mixed"): 0.259}  # v21b G1 slopes of y by this module (prereg section 2)
QS = ("y", "y_A", "y_th")


def e13(prec, n, nu):
    kap = float(np.mean([store_floor(prec, n, 0.08 * math.exp(-t))["kappa"] for t in np.linspace(0, 1, 6)]))
    return EPS[prec] * math.sqrt(kap / (4 * math.pi**2 * nu))


def stats_of(t, d, e):
    return {"y": 0.5 * math.log((t**2).mean() + (d**2).mean()) - math.log(math.sqrt(4 / 3) * e),
            "y_A": 0.5 * math.log((d**2).mean()) - math.log(e),
            "y_th": 0.5 * math.log(3 * (t**2).mean()) - math.log(e)}


def wfit(x, y, s):
    x, y, w = np.log(np.asarray(x, float)), np.asarray(y, float), 1 / np.asarray(s, float) ** 2
    xm = (w * x).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    return float((w * (x - xm) * (y - (w * y).sum() / w.sum())).sum() / sxx), float(1 / math.sqrt(sxx))


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def cells(rows):
    """{(prec, arm, N): [(chunk, theta, dA, nu, nonfinite)]}, chunks in order."""
    out = {}
    for r in rows:
        a = A.Arm(r)
        s = r["spec"]
        ok = np.isfinite(a.theta) & np.isfinite(a.dA)
        out.setdefault((s["prec"], "mixed" if s.get("arith") else "16", s["ny"]), []).append(
            (s.get("chunk", 0), a.theta[ok], a.dA[ok], a.nu, int((~ok).sum()), a.full))
    return {k: sorted(v, key=lambda x: x[0]) for k, v in out.items()}


def analyse(C):
    res = {}
    for (prec, arm, n), ch in sorted(C.items()):
        t = np.concatenate([x[1] for x in ch])
        d = np.concatenate([x[2] for x in ch])
        e = e13(prec, n, ch[0][3])
        m = t.size
        rng = np.random.default_rng(zlib.crc32(f"v22|{prec}|{arm}|{n}".encode()))
        bs = {q: [] for q in QS}
        for _ in range(NB):
            ix = rng.integers(0, m, m)
            for q, v in stats_of(t[ix], d[ix], e).items():
                bs[q].append(v)
        e2 = np.array([(x[1] ** 2).mean() + (x[2] ** 2).mean() for x in ch])
        K = len(ch)
        sK = float(e2.std(ddof=1) / (2 * math.sqrt(K) * e2.mean())) if K > 1 else float("nan")
        c = {"m": m, "K": K, "nonfinite": sum(x[4] for x in ch), "incomplete": sum(not x[5] for x in ch), "E13": e,
             "sK": sK, **stats_of(t, d, e), **{f"s_{q}": float(np.std(bs[q], ddof=1)) for q in QS},
             "y_chunks": [stats_of(x[1], x[2], e)["y"] for x in ch]}
        res[(prec, arm, n)] = c
    return res


def error_check(res, keys):
    num = dof = 0.0
    for k in keys:
        c = res[k]
        if c["K"] > 1:
            num += (c["K"] - 1) * (c["sK"] / c["s_y"]) ** 2
            dof += c["K"] - 1
    f2 = num / dof
    return {"f": math.sqrt(f2), "lo": math.sqrt(f2 * dof / stats.chi2.ppf(0.975, dof)),
            "hi": math.sqrt(f2 * dof / stats.chi2.ppf(0.025, dof)), "dof": int(dof)}


def verdicts(res, E):
    fu = max(1.0, E["f"])
    out = {"f_used": fu, "H-bars": bool(E["lo"] > 1.0 and E["f"] > 1.25), "formats": {}}
    for prec, ns in NREP.items():
        arms = {}
        brk, hold = [], True
        for arm in ("16", "mixed"):
            ks = [(prec, arm, n) for n in ns]
            a = {}
            for q in QS:
                y = [res[k][q] for k in ks]
                s = [fu * res[k][f"s_{q}"] for k in ks]
                p, sp = wfit(list(ns), y, s)
                over = [max(LO - v, v - HI, 0.0) / si for v, si in zip(y, s)]
                a[q] = {"p": p, "sp": sp, "z_p": p / sp, "band_z": over}
                if abs(p) > 3 * sp and abs(p) > PMAX:
                    brk.append(f"{arm} {q}: slope {p:+.3f} +- {sp:.3f}")
                for n, z in zip(ns, over):
                    if z > 3:
                        brk.append(f"{arm} {q}: N = {n} outside the band by {z:.1f} sigma")
            yy = a["y"]
            ok = all(z <= 2 for z in yy["band_z"]) and abs(yy["z_p"]) < 2
            if (prec, arm) in V21B:
                zx = abs(yy["p"] - V21B[(prec, arm)]) / yy["sp"]
                yy["z_v21b"] = zx
                ok = ok and zx > 3
            hold = hold and ok
            arms[arm] = a
        v = "H-break" if brk else "H-hold" if hold else "inconclusive"
        out["formats"][prec] = {"verdict": v, "why": brk, "arms": arms}
    return out


def md(res, E, Ef, V):
    L = ["# v22: results of the registered test (notes/v22-prereg.md)", "",
         "Generated by `scripts/v22_analysis.py` from `results/v22_runs.jsonl.gz`.", "",
         f"## Error check E: f = {E['f']:.2f} (95 % {E['lo']:.2f}-{E['hi']:.2f}), {E['dof']} dof; "
         f"H-bars {'holds' if V['H-bars'] else 'does not hold'}; sigma = {V['f_used']:.2f} x bootstrap s.e.", "",
         "Per format (secondary): " + "; ".join(f"{p.upper()} f = {e['f']:.2f} ({e['lo']:.2f}-{e['hi']:.2f})"
                                                for p, e in Ef.items()), ""]
    for prec in NREP:
        F = V["formats"][prec]
        L += [f"## {prec.upper()}: **{F['verdict']}**", ""]
        L += [f"- {w}" for w in F["why"]] + ([""] if F["why"] else [])
        L += ["| arm | N | replicas (chunks) | e_mode / floor | y | y_A | y_th | s_y boot | s_K / s_y | non-finite |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ("16", "mixed"):
            for n in NREP[prec]:
                c = res[(prec, arm, n)]
                L.append(f"| {'fully 16-bit' if arm == '16' else 'mixed'} | {n} | {c['m']} ({c['K']}) | "
                         f"{math.exp(c['y']):.3f} | {c['y']:+.3f} | {c['y_A']:+.3f} | {c['y_th']:+.3f} | "
                         f"{c['s_y']:.3f} | {c['sK'] / c['s_y']:.2f} | {c['nonfinite']} |")
        L += ["", "| arm | quantity | slope in ln N | sigma_p | z | band z (largest) | z against v21b |",
              "|---|---|---|---|---|---|---|"]
        for arm in ("16", "mixed"):
            for q in QS:
                a = F["arms"][arm][q]
                zx = f"{a['z_v21b']:.1f}" if "z_v21b" in a else "–"
                L.append(f"| {'fully 16-bit' if arm == '16' else 'mixed'} | {q} | {a['p']:+.3f} | {a['sp']:.3f} | "
                         f"{a['z_p']:+.1f} | {max(a['band_z']):.1f} | {zx} |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.join(ROOT, "results", "v22_runs.jsonl.gz"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rows = load(a.rec)
    C = cells(rows)
    res = analyse(C)
    if a.smoke:
        fin = all(math.isfinite(c[q]) and math.isfinite(c[f"s_{q}"]) for c in res.values() for q in QS)
        print(f"smoke: {len(rows)} records, {len(res)} cells, {sum(c['m'] for c in res.values())} replicas, "
              f"{sum(c['nonfinite'] for c in res.values())} non-finite, every statistic finite: {fin}")
        return
    want = {(p, arm, n): r // CHUNK for p, d in NREP.items() for n, r in d.items() for arm in ("16", "mixed")}
    got = {k: (c["K"], c["m"]) for k, c in res.items()}
    assert set(got) == set(want), "cells missing or unexpected"
    short = {k: v for k, v in got.items() if v != (want[k], want[k] * CHUNK)}
    if short:
        print("DEVIATION: cells not complete (chunks, finite replicas):", short)
    E = error_check(res, list(want))
    Ef = {p: error_check(res, [k for k in want if k[0] == p]) for p in NREP}
    V = verdicts(res, E)
    out = {"E": E, "E_format": Ef, "verdicts": V,
           "cells": {"|".join(map(str, k)): c for k, c in res.items()}}
    with open(os.path.join(ROOT, "results", "v22.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(ROOT, "results", "v22.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md(res, E, Ef, V))
    print(md(res, E, Ef, V))


if __name__ == "__main__":
    main()

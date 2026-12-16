"""v22b: the registered analysis of notes/v22b-prereg.md, on the records of scripts/v22b_runs.py.

    uv run --no-project --with numpy --with scipy python scripts/v22b_analysis.py          # -> results/v22b.json, .md
    uv run --no-project --with numpy --with scipy python scripts/v22b_analysis.py --rec <jsonl> --smoke  # counts only

Estimators of scripts/v22_analysis.py (y, y_A, y_th; pooled bootstrap s.e.; batch-means f), with each run of 32
replicas as one batch.  Q1: f per cell and pooled per format.  Q2: the pooled level per cell against the band.  Q3
(descriptive): the v21b values among the run values, and the joint statistic D.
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import v22_analysis as Z  # noqa: E402

CELLS = {("fp16", 24): 64, ("fp16", 38): 48, ("bf16", 24): 64}
ARMS = ("16", "mixed")
R = 32
OM = 1.9498533


def run_boot(t, d, e, seed, nb=1000):
    rng = np.random.default_rng(seed)
    m = t.size
    return float(np.std([Z.stats_of(t[ix], d[ix], e)["y"] for ix in (rng.integers(0, m, m) for _ in range(nb))],
                        ddof=1))


def v21b_cells():
    with gzip.open(os.path.join(ROOT, "results", "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    rows = [r for r in rows if r["spec"]["blk"] == "G1" and abs(r["spec"]["om"] - OM) < 1e-6
            and not r["spec"].get("U0x") and not r["spec"].get("U0y") and r["spec"].get("qmass")
            and (r["spec"]["prec"], r["spec"]["ny"]) in CELLS]
    C = Z.cells(rows)
    out = {}
    for k, ch in C.items():
        _, t, d, nu, _, _ = ch[0]
        e = Z.e13(k[0], k[2], nu)
        out[k] = {"y": Z.stats_of(t, d, e)["y"], "s": run_boot(t, d, e, zlib.crc32(f"v21b|{k}".encode()))}
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.join(ROOT, "results", "v22b_runs.jsonl.gz"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rows = Z.load(a.rec)
    C = Z.cells(rows)
    res = Z.analyse(C)
    # per-run y and its own bootstrap s.e.
    runs = {}
    for k, ch in C.items():
        e = res[k]["E13"]
        runs[k] = [(c, Z.stats_of(t, d, e)["y"], run_boot(t, d, e, zlib.crc32(f"v22b|{k}|{c}".encode())))
                   for c, t, d, _, _, _ in ch]
    if a.smoke:
        fin = all(math.isfinite(v) for c in res.values() for q in Z.QS for v in (c[q], c[f"s_{q}"])) and \
            all(math.isfinite(y) and math.isfinite(s) for v in runs.values() for _, y, s in v)
        print(f"smoke: {len(rows)} records, {len(res)} cells, {sum(c['m'] for c in res.values())} replicas, "
              f"{sum(c['nonfinite'] for c in res.values())} non-finite, every statistic finite: {fin}")
        return
    want = {(p, arm, n): kk for (p, n), kk in CELLS.items() for arm in ARMS}
    assert set(res) == set(want), "cells missing or unexpected"
    dev = {k: (res[k]["K"], res[k]["m"]) for k in want if (res[k]["K"], res[k]["m"]) != (want[k], want[k] * R)}
    out = {"deviation_incomplete": {"|".join(map(str, k)): v for k, v in dev.items()}}
    # Q1
    E = {"|".join(map(str, k)): Z.error_check(res, [k]) for k in want}
    Ef = {p: Z.error_check(res, [k for k in want if k[0] == p]) for p in ("fp16", "bf16")}
    q1 = {}
    for p, e in Ef.items():
        q1[p] = "present" if (e["f"] > 1.25 and e["lo"] > 1.0) else "absent" if e["hi"] < 1.25 else "inconclusive"
    # Q2
    q2 = {}
    for k in want:
        c = res[k]
        fu = max(1.0, Ef[k[0]]["f"])
        z = {q: max(Z.LO - c[q], c[q] - Z.HI, 0.0) / (fu * c[f"s_{q}"]) for q in Z.QS}
        q2["|".join(map(str, k))] = {"y": c["y"], "s": fu * c["s_y"], "band_z": z,
                                     "verdict": "off the floor" if max(z.values()) > 3 else
                                     "on the floor" if z["y"] <= 2 else "inconclusive"}
    # Q3 (descriptive)
    old = v21b_cells()
    q3 = {}
    for k in want:
        ys = np.array([y for _, y, _ in runs[k]])
        yo = old[k]["y"]
        lo, hi = float((ys <= yo).mean()), float((ys >= yo).mean())
        q3["|".join(map(str, k))] = {"v21b": yo, "rank_low": int((ys < yo).sum()) + 1, "K": len(ys),
                                     "frac_le": lo, "frac_ge": hi, "two_sided": min(1.0, 2 * min(lo, hi)),
                                     "runs_min": float(ys.min()), "runs_max": float(ys.max())}
    fk = [k for k in want if k[0] == "fp16"]
    kmin = min(len(runs[k]) for k in fk)
    D = [sum(((runs[k][i][1] - res[k]["y"]) / runs[k][i][2]) ** 2 for k in fk) for i in range(kmin)]
    Do = sum(((old[k]["y"] - res[k]["y"]) / old[k]["s"]) ** 2 for k in fk)
    q3["D_fp16"] = {"v21b": Do, "runs": D, "frac_ge": float((np.array(D) >= Do).mean()), "K": kmin}
    out.update({"E_cell": E, "E_format": Ef, "Q1": q1, "Q2": q2, "Q3": q3,
                "cells": {"|".join(map(str, k)): {q: res[k][q] for q in ("m", "K", "y", "s_y", "y_A", "y_th", "sK")}
                          for k in want}})
    with open(os.path.join(ROOT, "results", "v22b.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    L = ["# v22b: results of the registered test (notes/v22b-prereg.md)", "",
         "Generated by `scripts/v22b_analysis.py` from `results/v22b_runs.jsonl.gz`.", ""]
    if dev:
        L += [f"DEVIATION: incomplete cells {dev}", ""]
    L += ["## Q1: a run-level component at R = 32 (batch means over runs)", "",
          "| | f | 95 % | dof | verdict |", "|---|---|---|---|---|"]
    for p, e in Ef.items():
        L.append(f"| {p.upper()} pooled | {e['f']:.2f} | {e['lo']:.2f}-{e['hi']:.2f} | {e['dof']} | {q1[p]} |")
    for k in want:
        e = E["|".join(map(str, k))]
        L.append(f"| {k[0].upper()} {'fully 16-bit' if k[1] == '16' else 'mixed'} N = {k[2]} | {e['f']:.2f} | "
                 f"{e['lo']:.2f}-{e['hi']:.2f} | {e['dof']} | – |")
    L += ["", "## Q2: level (pooled over the runs)", "",
          "| cell | replicas (runs) | e_mode / floor | y ± sigma | y_A | y_th | largest band z | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    for k in want:
        c, g = res[k], q2["|".join(map(str, k))]
        L.append(f"| {k[0].upper()} {'fully 16-bit' if k[1] == '16' else 'mixed'} N = {k[2]} | {c['m']} ({c['K']}) | "
                 f"{math.exp(c['y']):.3f} | {c['y']:+.3f} ± {g['s']:.3f} | {c['y_A']:+.3f} | {c['y_th']:+.3f} | "
                 f"{max(g['band_z'].values()):.1f} | {g['verdict']} |")
    L += ["", "## Q3 (descriptive): v21b among the runs", "",
          "| cell | v21b e_mode / floor | runs: min-max | runs <= v21b | runs >= v21b | two-sided fraction |",
          "|---|---|---|---|---|---|"]
    for k in want:
        g = q3["|".join(map(str, k))]
        L.append(f"| {k[0].upper()} {'fully 16-bit' if k[1] == '16' else 'mixed'} N = {k[2]} | {math.exp(g['v21b']):.3f} | "
                 f"{math.exp(g['runs_min']):.3f}-{math.exp(g['runs_max']):.3f} | {g['frac_le']:.3f} | "
                 f"{g['frac_ge']:.3f} | {g['two_sided']:.3f} |")
    d = q3["D_fp16"]
    L += ["", f"Joint statistic D (FP16, 4 cells): v21b {d['v21b']:.1f}; runs median {np.median(d['runs']):.1f}, "
          f"max {max(d['runs']):.1f}; fraction of runs with D >= v21b: {d['frac_ge']:.3f} (K = {d['K']})", ""]
    with open(os.path.join(ROOT, "results", "v22b.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

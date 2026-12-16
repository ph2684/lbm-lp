"""v20 stage 0: every committed record that measures the mean loss of the shear wave (notes/v20-loss-records.md).

    uv run --no-project --with numpy python scripts/v20_inventory.py   # -> notes/v20-loss-records.md, results/v20_inventory.json

One row per record (condition and scheme) with SR rounding or synthetic noise: the loss after one decay time with the
signed real part of the relative deviation of the wave amplitude, L = -mean[(1 + dA) cos(theta) - 1] in percent, its
standard error over the replicas, z, and the loss of the modulus.  Records of the same condition in different files or
blocks are grouped, with the z of their difference.  The Taylor-Green records (v18) are listed with the same estimator
((1 + dA)^2 + 1 - em2)/2 - 1.
"""
from __future__ import annotations

import gzip
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FILES = ("v15_1_runs", "v15_1_mass", "v15_1_mech", "v15_1_multi", "v15_2_runs", "v17_runs")
COND = ("prec", "pb", "gm", "nx", "ny", "mw", "d", "U0x", "U0y", "U", "coll", "rates", "rounding", "arith", "qcorr",
        "qmass", "qround", "qacc", "qorder", "qftz", "noise", "namp", "start", "pert", "ysh")


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def stat(x):
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"n": n, "L": math.nan, "se": math.nan, "z": math.nan}
    L, se = -100 * x.mean(), 100 * x.std(ddof=1) / math.sqrt(n)
    return {"n": n, "L": float(L), "se": float(se), "z": float(L / se) if se > 0 else math.nan}


def cond(s):
    c = dict(s, d=round(s["delta"], 4))
    return tuple((k, c.get(k)) for k in COND)


def flow(s):
    if s.get("U0x"):
        return f"along {s['U0x']:g}"
    if s.get("U0y"):
        return f"across {s['U0y']:g}"
    return "rest"


def scheme(s):
    if s.get("noise"):
        return f"fp64 + {s['noise']} noise {s['namp']:g}"
    a = "mix" if s.get("arith") else "16"
    if s.get("coll") != "irb" or s.get("rates") != "bgk":
        a += f" {s.get('coll')}/{s.get('rates')}"
    if s.get("qacc"):
        a += f" (totals summed {s['qacc']})"
    if s.get("qftz"):
        a += " (flush to zero)"
    if s.get("pb"):
        a += f" ({s['pb']}-bit significand)"
    if s.get("gm"):
        a += f" (groups {s['gm']})"
    return a


def main():
    rows = []
    for f in FILES:
        with gzip.open(os.path.join(ROOT, "results", f"{f}.jsonl.gz"), "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = r["spec"]
                if f == "v17_runs" and s.get("gm"):  # v17 splits the SUM group: its 97 is the v15.1 33 (FIN + SUM)
                    s = dict(s, gm=33 if s["gm"] == 97 else f"v17 split {s['gm']}")
                if s.get("flow") != "shear" or (s.get("rounding") != "sr" and not s.get("noise")):
                    continue
                da, th = arr(r["dA"][-1]), arr(r["theta"][-1])
                st = stat((1 + da) * np.cos(th) - 1)
                sm = stat(da)
                done = r["t"][-1] >= round(r["T"] * s.get("ndt", 1.0)) - 1
                rows.append({"file": f, "blk": s["blk"], "prec": s["prec"], "lat": f"{s['nx']}x{s['ny']}",
                             "delta": s["delta"], "flow": flow(s), "U": s["U"], "scheme": scheme(s),
                             "corr": ("mass+mom" if s.get("qmass") else "mom") if s.get("qcorr") else "none",
                             "reps": s["reps"], "marks": len(r["t"]), "done": bool(done), "lost": int(r["nf"][-1]),
                             **{k: st[k] for k in ("n", "L", "se", "z")}, "Lmod": sm["L"], "cond": cond(s)})
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["cond"], []).append(i)
    for g, ix in groups.items():
        for i in ix:
            rows[i]["dup"] = len(ix) > 1
        if len(ix) > 1:
            base = rows[ix[0]]
            for i in ix[1:]:
                a = rows[i]
                rows[i]["dz"] = (a["L"] - base["L"]) / math.hypot(a["se"], base["se"]) if a["se"] and base["se"] else math.nan
    # pooled per condition (inverse-variance), the scheme with the correction of mass and momentum and the noise runs
    pooled = []
    for g, ix in groups.items():
        rs = [rows[i] for i in ix if rows[i]["n"] > 1 and math.isfinite(rows[i]["se"])]
        if not rs or rs[0]["corr"] == "mom" or (rs[0]["corr"] == "none" and "noise" not in rs[0]["scheme"]):
            continue
        w = np.array([1 / r["se"] ** 2 for r in rs])
        x = np.array([r["L"] for r in rs])
        L, se = float((w * x).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
        r0 = rs[0]
        pooled.append({k: r0[k] for k in ("prec", "lat", "delta", "flow", "U", "scheme", "corr")} |
                      {"recs": [f"{r['file']}:{r['blk']}" for r in rs], "n": sum(r["n"] for r in rs), "L": L, "se": se,
                       "z": L / se, "chi2": float((w * (x - L) ** 2).sum()), "dof": len(rs) - 1})
    # the Taylor-Green records
    tg = []
    with gzip.open(os.path.join(ROOT, "results", "v18_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r["spec"]
            da, em2 = arr(r["dA"][-1]), arr(r["em2"][-1])
            st = stat(((1 + da) ** 2 + 1 - em2) / 2 - 1)
            tg.append({"prec": s["prec"], "lat": f"{s['nx']}x{s['ny']}", "delta": s["delta"], "U": s["U"],
                       "scheme": "mix" if s.get("arith") else "16", **st, "Lmod": stat(da)["L"]})
    order = lambda r: (r["prec"], r["lat"] != "1x24", int(r["lat"].split("x")[1]), round(r["delta"], 4), r["flow"],  # noqa: E731
                       r["U"], r["scheme"], r["corr"], r["file"], r["blk"])
    rows.sort(key=order)
    o = ["# v20 stage 0: records of the mean loss", "",
         "Generated by `scripts/v20_inventory.py` from every committed record of the shear wave with SR rounding or "
         "synthetic noise (v15.1 runs, mass, mech, multi; v15.2 runs; v17 runs) and the Taylor-Green records (v18). "
         "L: -mean Re[(c - c_ref)/c_ref] after one decay time, percent (s.e. over the replicas, z); L_mod: the same with "
         "the modulus. corr: the correction (mom = momentum only, mass+mom = both, none). Same condition: rows marked "
         "= share every spec field but the salt; dz is the z of their difference from the first such row. Every record "
         "also holds, per mark (20 per decay time), the per-replica amplitude and phase and the spectral energies "
         "`ewave`, `elow`, `eshell`, `ehigh`, `e2d`, `erel`, `erho`, `colmod`, `deph` of the 16-bit run and `e2d_b` of "
         "the companion; `marks` gives the number of marks.", "",
         "| file | blk | format | lattice | 2 - omega | flow | U | scheme | corr | n | L, % | z | L_mod, % | marks | same | dz |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        o.append(f"| {r['file']} | {r['blk']} | {r['prec']} | {r['lat']} | {r['delta']:.4f} | {r['flow']} | {r['U']:g} | "
                 f"{r['scheme']} | {r['corr']} | {r['n']}{'' if r['done'] else ' (stopped)'} | "
                 f"{r['L']:+.3f} ± {r['se']:.3f} | {r['z']:+.1f} | {r['Lmod']:+.3f} | {r['marks']} | "
                 f"{'=' if r['dup'] else ''} | {'' if 'dz' not in r else '%+.1f' % r['dz']} |")
    o += ["", "## Taylor-Green vortex (v18, one decay time)", "",
          "| format | lattice | 2 - omega | U | scheme | n | L, % | z | L_mod, % |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(tg, key=lambda r: (r["prec"], int(r["lat"].split("x")[1]), r["scheme"])):
        o.append(f"| {r['prec']} | {r['lat']} | {r['delta']:.4f} | {r['U']:g} | {r['scheme']} | {r['n']} | "
                 f"{r['L']:+.3f} ± {r['se']:.3f} | {r['z']:+.1f} | {r['Lmod']:+.3f} |")
    pooled.sort(key=lambda r: (r["prec"], r["lat"] != "1x24", int(r["lat"].split("x")[1]), round(r["delta"], 4),
                               r["flow"], r["U"], r["scheme"]))
    o += ["", "## Pooled per condition (correction of mass and momentum, or synthetic noise)", "",
          "Inverse-variance mean over the records of one condition; chi2 on dof tests their agreement.", "",
          "| format | lattice | 2 - omega | flow | U | scheme | records | n | L, % | z | chi2 / dof |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pooled:
        o.append(f"| {r['prec']} | {r['lat']} | {r['delta']:.4f} | {r['flow']} | {r['U']:g} | {r['scheme']} | "
                 f"{', '.join(r['recs'])} | {r['n']} | {r['L']:+.3f} ± {r['se']:.3f} | {r['z']:+.1f} | "
                 f"{r['chi2']:.1f} / {r['dof']} |")
    with open(os.path.join(ROOT, "notes", "v20-loss-records.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o) + "\n")
    for r in rows:
        r["cond"] = dict(r["cond"])
    json.dump({"rows": rows, "tg": tg, "pooled": pooled},open(os.path.join(ROOT, "results", "v20_inventory.json"), "w", encoding="utf-8"),
              indent=0)
    print(len(rows), "rows,", sum(1 for g in groups.values() if len(g) > 1), "conditions measured twice or more")


if __name__ == "__main__":
    main()

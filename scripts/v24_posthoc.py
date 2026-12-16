"""v24 post hoc (notes/v24-design.md section 11, not registered): three standard quantities from the existing records.

    uv run --no-project --with numpy --with scipy python scripts/v24_posthoc.py   # -> results/v24_posthoc.md, .json

Per arm and condition, at t = T against the double-precision companion: e_L2 = sqrt(mean erel) (``Arm.e_field``,
bootstrap s.e. of its log), dnu = -ln(1 + dA) per replica (mean, plain s.e. and sd over replicas), theta per replica
unwrapped over the marks (``Arm.theta``; mean, plain s.e., rms).  Arms: the fully 16-bit scheme and the mixed-precision
control of Table I (v21b G1; at 1.95 at rest pooled with v22 and v22b), and BGK in FP32 with the store of Lehmann et
al. (v24; its two runs merged into one set of replicas, as in the registered analysis).  The registered analysis and
its verdicts (results/v24.md) are not changed.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v24_analysis as V  # noqa: E402
from v15_2_analysis import re_pool  # noqa: E402

A, RES, OMS, OMLAB, STORES = V.A, V.RES, V.OMS, V.OMLAB, V.STORES
FLOWS = {**V.FLOWS, (0.08, 0.0): "along"}
PRECS = ("fp16", "bf16")


def table_rows(rows):
    """{(prec, om, N, flow, arm): [records]} of Table I: the corrected SR pair (arm "16" and "mix"), G1, with the v22
    and v22b replicas at 1.95 at rest (the selection of ``v24_analysis.fully16``, both formats and both arms)."""
    out = {}
    for r in sorted(rows, key=lambda r: (r["spec"]["blk"] != "G1", r["spec"]["blk"], r["spec"].get("chunk", 0),
                                         r["key"])):
        s = r["spec"]
        om = next((w for w in OMS if abs(s["om"] - w) < 1e-6), None)
        fl = FLOWS.get((s.get("U0x", 0.0), s.get("U0y", 0.0)))
        if (s["blk"] in ("G1", "V22", "V22B") and om and fl and s.get("arith") in (None, "fp32")
                and s.get("qcorr") == 1 and s.get("qmass") == 1 and s.get("qround") == "sr" and s["drv"] == "run"
                and s["coll"] == "proj" and s["rates"] == "bgk" and s["rounding"] == "sr" and s["nx"] == s["ny"]
                and s["U"] == 0.08 and (s["blk"] == "G1" or (om == OMS[0] and fl == "rest"))):
            arm = "mix" if s.get("arith") else "16"
            out.setdefault((s["prec"], om, s["ny"], fl, arm), []).append(r)
    return out


def quant(a):
    """The three quantities of one arm (``A.Arm``)."""
    dnu = -np.log1p(a.dA)
    D, T = A.st(dnu), a.T
    return {"n": a.n, "L2": a.e_field, "L2_se_log": a.se_field, "dnu": D["mean"], "dnu_se": D["se"],
            "dnu_sd": D["sd"], "dnu_z": D["z"], "th": T["mean"], "th_se": T["se"], "th_rms": T["rms"], "th_z": T["z"],
            "mode": a.e_mode, "rms_dA": a.A["rms"]}


def ratio(a, b):
    x, s = A.ratio(a, b, "field")
    return {"r": math.exp(x), "lo": math.exp(x - 1.96 * s), "hi": math.exp(x + 1.96 * s)}


def etr(n):
    return math.pi**2 / 3 / n**2  # k^2 / 12 with k = 2 pi / N


def compute():
    """The tables (a), (b) and the checks, from the records (also read by paper/scripts/v24_numbers.py)."""
    reused =[r for f, _ in V.REUSED for r in V.load(os.path.join(RES, f))]
    T = table_rows(reused)
    den = V.baseline(V.load(os.path.join(RES, "v24_runs.jsonl.gz")))
    num = V.fully16(reused)
    reg = {(c["store"], c["om"], c["N"], c["flow"]): c
           for c in json.load(open(os.path.join(RES, "v24.json"), encoding="utf-8"))["v24"]["conditions"]}
    conds = sorted(V.COND)

    # (a) v24: the fully 16-bit FP16 arm and the three baselines; arms built as in the registered analysis
    a_rows, chk_i, chk_ii = [], [], []
    for c in conds:
        om, n, fl = c
        row = {"om": OMLAB[om], "N": n, "flow": fl}
        for st in STORES:
            lab = f"v24|{st}|{OMLAB[om]}|{n}|{fl}"
            a16, aS = V.arm(num[c], lab + "|16"), V.arm(den[(st, c)], lab + "|" + st)
            if st == STORES[0]:
                row["16"] = quant(a16)
            row[st] = quant(aS)
            row[st + "_ratio"] = ratio(a16, aS)
            g = reg[(st, OMLAB[om], n, fl)]
            chk_i.append(abs(row[st + "_ratio"]["r"] / g["field"]["r"] - 1))
            chk_ii.append(abs(math.hypot(row[st]["th_rms"], row[st]["rms_dA"]) / (g["eS_mode/etr"] * etr(n)) - 1))
        a_rows.append(row)

    # (b) Table I conditions, both formats: fully 16-bit, control, and (FP16) the FP16C baseline
    b_rows = []
    for prec in PRECS:
        for c in conds:
            om, n, fl = c
            if (prec, om, n, fl, "16") not in T:
                continue
            lab = f"v24ph|{prec}|{OMLAB[om]}|{n}|{fl}"
            a16, am = V.arm(T[(prec, om, n, fl, "16")], lab + "|16"), V.arm(T[(prec, om, n, fl, "mix")], lab + "|mix")
            row = {"prec": prec, "om": OMLAB[om], "N": n, "flow": fl, "16": quant(a16), "mix": quant(am),
                   "ratio_mix": ratio(a16, am)}
            if prec == "fp16":
                aS = V.arm(den[("fp16c", c)], lab + "|fp16c")
                row["fp16c"] = quant(aS)
                row["ratio_fp16c"] = ratio(a16, aS)
            b_rows.append(row)

    # check (iii): the 24 pairs at 1.95 of the paper (rest, across, along), field ratio pooled (random effects)
    pairs = []
    for prec in PRECS:
        for n in (24, 38, 66, 96):
            for fl in ("rest", "across", "along"):
                lab = f"v24ph|{prec}|1.95|{n}|{fl}"
                a16 = V.arm(T[(prec, OMS[0], n, fl, "16")], lab + "|16")
                am = V.arm(T[(prec, OMS[0], n, fl, "mix")], lab + "|mix")
                pairs.append(A.ratio(a16, am, "field"))
    p195 = re_pool(pairs)

    res = {"a": a_rows, "b": b_rows,
           "checks": {"i_max_rel": max(chk_i), "i_rows": len(chk_i), "ii_max_rel": max(chk_ii), "ii_rows": len(chk_ii),
                      "iii_pool_195": {"re": p195["re"], "fe": p195["fe"], "Q": p195["Q"], "pairs": len(pairs)}}}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = compute()
    with open(os.path.join(RES, "v24_posthoc.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    text = md(res)
    with open(os.path.join(RES, "v24_posthoc.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def pm(m, s, scale=100, d=2):
    return f"{scale * m:+.{d}f} ± {scale * s:.{d}f}"


def cell_dnu(q):
    return f"{pm(q['dnu'], q['dnu_se'], 100, 3)} ({100 * q['dnu_sd']:.3f})"


def cell_th(q):
    return f"{pm(q['th'], q['th_se'], 1e3, 2)} ({1e3 * q['th_rms']:.2f})"


def rr(x):
    return f"{x['r']:.3f} ({x['lo']:.3f}–{x['hi']:.3f})"


def rng(v):
    return f"{min(v):.2f}–{max(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def md(res):
    L = ["# v24 post hoc: standard quantities (post hoc, not registered)", "",
         "Generated by `scripts/v24_posthoc.py` from existing records only (notes/v24-design.md, section 11). The "
         "registered analysis and its verdicts are in `results/v24.md` and are unchanged; nothing here replaces them.",
         "", "Quantities at t = T = 1/(nu k^2), per replica against its double-precision companion:",
         "", "- L2: relative L2 error of the velocity, sqrt(mean over replicas of erel) (the registered field error);",
         "  ratios with the registered bootstrap interval (95 %).",
         "- dnu: relative viscosity error -ln(1 + dA) per replica, in %: mean ± plain s.e. over replicas (sd in "
         "parentheses).",
         "- theta: phase error at T per replica, unwrapped over the marks, in 10^-3 rad: mean ± plain s.e. over "
         "replicas (rms, not mean-subtracted, in parentheses).",
         "", "Arms: 16 = fully 16-bit (corrected, SR); mix = the mixed-precision control of Table I; FP16C, FP16, FP16S "
         "= BGK in FP32 with that store of Lehmann et al., no correction, its two runs merged into one set of replicas "
         "(replica-equal weighting, as in the registered analysis). Replicas per arm as in `results/v24.md`.", ""]
    # (a)
    L += ["## (a) v24, FP16: L2 error", "",
          "| omega | N | flow | L2 16 | L2 FP16C | L2 FP16 | L2 FP16S | 16 / FP16C | 16 / FP16 | 16 / FP16S |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["a"]:
        L.append(f"| {r['om']} | {r['N']} | {r['flow']} | {r['16']['L2']:.3g} | " +
                 " | ".join(f"{r[s]['L2']:.3g}" for s in STORES) + " | " +
                 " | ".join(rr(r[s + "_ratio"]) for s in STORES) + " |")
    L += ["", "## (a) v24, FP16: viscosity error dnu [%], mean ± s.e. (sd)", "",
          "| omega | N | flow | 16 | FP16C | FP16 | FP16S |", "|---|---|---|---|---|---|---|"]
    for r in res["a"]:
        L.append(f"| {r['om']} | {r['N']} | {r['flow']} | " + " | ".join(cell_dnu(r[k]) for k in ("16",) + STORES)
                 + " |")
    L += ["", "## (a) v24, FP16: phase error theta [10^-3 rad], mean ± s.e. (rms)", "",
          "| omega | N | flow | 16 | FP16C | FP16 | FP16S |", "|---|---|---|---|---|---|---|"]
    for r in res["a"]:
        L.append(f"| {r['om']} | {r['N']} | {r['flow']} | " + " | ".join(cell_th(r[k]) for k in ("16",) + STORES)
                 + " |")
    # (b)
    for prec in PRECS:
        rows = [r for r in res["b"] if r["prec"] == prec]
        ext = prec == "fp16"
        L += ["", f"## (b) Table I conditions, {prec.upper()}: fully 16-bit, control" + (", FP16C baseline" if ext
                                                                                        else ""), "",
              "| omega | N | flow | L2 16 | L2 mix | 16 / mix |" + (" L2 FP16C | 16 / FP16C |" if ext else "") +
              " dnu 16 | dnu mix |" + (" dnu FP16C |" if ext else "") + " theta 16 | theta mix |" +
              (" theta FP16C |" if ext else ""),
              "|---|---|---|---|---|---|" + ("---|---|" if ext else "") + "---|---|" + ("---|" if ext else "") +
              "---|---|" + ("---|" if ext else "")]
        for r in rows:
            L.append(f"| {r['om']} | {r['N']} | {r['flow']} | {r['16']['L2']:.3g} | {r['mix']['L2']:.3g} | "
                     f"{rr(r['ratio_mix'])} |" +
                     (f" {r['fp16c']['L2']:.3g} | {rr(r['ratio_fp16c'])} |" if ext else "") +
                     f" {cell_dnu(r['16'])} | {cell_dnu(r['mix'])} |" + (f" {cell_dnu(r['fp16c'])} |" if ext else "")
                     + f" {cell_th(r['16'])} | {cell_th(r['mix'])} |" + (f" {cell_th(r['fp16c'])} |" if ext else ""))
    # (c)
    L += ["", "## (c) At rest: |mean dnu| and sd dnu in units of e_tr = k^2 / 12", "",
          "e_tr is the relative truncation error of the scheme's viscosity for the wave without a uniform flow; it is "
          "not the yardstick with a uniform flow, so only the rest conditions are listed.", "",
          "| format | omega | N | 16 abs mean | 16 sd | mix abs mean | mix sd | FP16C abs mean | FP16C sd | FP16 abs mean "
          "| FP16 sd | FP16S abs mean | FP16S sd |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    A_ = {(r["om"], r["N"], r["flow"]): r for r in res["a"]}
    for r in res["b"]:
        if r["flow"] != "rest":
            continue
        e = etr(r["N"])
        cells = [f"{abs(r[k]['dnu']) / e:.3g} | {r[k]['dnu_sd'] / e:.3g}" for k in ("16", "mix")]
        a = A_.get((r["om"], r["N"], "rest")) if r["prec"] == "fp16" else None
        cells += ([f"{abs(a[s]['dnu']) / e:.3g} | {a[s]['dnu_sd'] / e:.3g}" for s in STORES] if a else ["– | –"] * 3)
        L.append(f"| {r['prec'].upper()} | {r['om']} | {r['N']} | " + " | ".join(cells) + " |")
    # (d)
    L += ["", "## (d) FP16 by omega: the fully 16-bit arm against both references", "",
          "Yardsticks: L2 / FP16C is the ratio of L2 errors to BGK in FP32 with the FP16C store (point value as in (a); "
          "the interval from the same bootstrap with this table's generators, so its ends differ from (a) in the third "
          "digit); L2 / mix is the ratio to the mixed-precision control; z = mean / plain s.e. over replicas of the "
          "fully 16-bit arm (resolved if |z| > 2); the control's mean is given beside it, with its own z.", "",
          "| omega | flow | N | L2 / FP16C | L2 / mix | dnu 16 [%] (z) | dnu mix [%] (z) | theta 16 [mrad] (z) | "
          "theta mix [mrad] (z) |", "|---|---|---|---|---|---|---|---|---|"]
    fp = [r for r in res["b"] if r["prec"] == "fp16"]
    for r in fp:
        q, m = r["16"], r["mix"]
        L.append(f"| {r['om']} | {r['flow']} | {r['N']} | {rr(r['ratio_fp16c'])} | {rr(r['ratio_mix'])} | "
                 f"{100 * q['dnu']:+.3f} ({q['dnu_z']:+.1f}) | {100 * m['dnu']:+.3f} ({m['dnu_z']:+.1f}) | "
                 f"{1e3 * q['th']:+.2f} ({q['th_z']:+.1f}) | {1e3 * m['th']:+.2f} ({m['th_z']:+.1f}) |")
    L += ["", "Summary over N (point values):", "",
          "| omega | flow | L2 / FP16C | L2 / mix | dnu 16 resolved (of N) | theta 16 resolved (of N) |",
          "|---|---|---|---|---|---|"]
    for w in ("1.95", "1.98", "1.99"):
        for fl in ("rest", "across"):
            s = [r for r in fp if r["om"] == w and r["flow"] == fl]
            if s:
                L.append(f"| {w} | {fl} | {rng([r['ratio_fp16c']['r'] for r in s])} | "
                         f"{rng([r['ratio_mix']['r'] for r in s])} | "
                         f"{sum(abs(r['16']['dnu_z']) > 2 for r in s)} of {len(s)} | "
                         f"{sum(abs(r['16']['th_z']) > 2 for r in s)} of {len(s)} |")
    c = res["checks"]
    p = c["iii_pool_195"]
    L += ["", "## Checks", "",
          f"- (i) L2 ratios against `results/v24.md`: {c['i_rows']} rows, largest relative difference "
          f"{c['i_max_rel']:.1e}.",
          f"- (ii) hypot(theta_rms, rms dA) against the registered baseline mode error: {c['ii_rows']} rows, largest "
          f"relative difference {c['ii_max_rel']:.1e}.",
          f"- (iii) field ratio 16 / mix pooled over the {p['pairs']} pairs at 1.95 (rest, across, along; random "
          f"effects): {p['re'][0]:.2f} ({p['re'][1]:.2f}–{p['re'][2]:.2f}); the bootstrap s.e. here use per-arm "
          "generators, not the sequential generator of the paper's script, so the weights differ slightly.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()

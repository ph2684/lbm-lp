"""v21b stage 2: the registered verdicts that stage 2 decides (notes/v21b-prereg.md section 5: the criteria A, AR, B, C,
CR, E, F, G of notes/v21-prereg.md section 5 on the proj cells, and the headline rows at 1.97-1.99), with the momentum
budget (v20 criterion M), the seed-only stability controls (v19) and the tables that phase 3 needs (G4, G7).

    uv run --no-project --with numpy python scripts/v21b_s2_analysis.py              # results/v21b_runs.jsonl.gz
    uv run --no-project --with numpy python scripts/v21b_s2_analysis.py <records>    # another file: print only

Writes results/v21b_s2.md and results/v21b_s2.json.  Committed before any record of stage 2 was read (only the counts of
non-finite replicas of the six records at 24 x 24 at rest at 1.99, G1 and G10, were read for the gate of stage 3).
Every measure is computed by the function that computed the reference, unchanged: ``v15_1_analysis.Arm``,
``ratio``; ``v16_analysis.block_L``; ``v17_analysis.stat``, ``slope`` (L as -100 mean dA, the modulus, as v17 N);
the real-part loss and ``wfit`` of v20 (as ``v20_inventory`` and ``paper/scripts/v20_numbers.py``);
``v20_analysis.mrow``, ``srow``; ``v19_analysis.verdict``.  Each criterion uses the estimator of the number it tests:
the modulus for the v17 sentences (the growth with N, "at rest it stays"), the real part for the v20 ones (the
viscosity, the order, the shares).  The references (irb) are the committed values that the text cited; they are the
predictions (section 5).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "paper", "scripts"))
import v15_1_analysis as A  # noqa: E402
import v16_analysis as L16  # noqa: E402
import v17_analysis as V17  # noqa: E402
import v19_analysis as V19  # noqa: E402
import v20_analysis as V20  # noqa: E402
from v20_numbers import wfit  # noqa: E402  (paper/scripts/v20_numbers.py)

OB, OA, OC, OD, OE = 1.9498533, 1.9796908, 1.99, 1.97, 1.986  # 1.95, 1.98 (v21b_runs names), 1.99, and the nu fit
EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
REST, CROSS, ALONG = A.REST, A.CROSS, A.ALONG
FLN = {REST: "rest", CROSS: "across", ALONG: "along"}
EXPECTED = {"G1": 84, "G3": 16, "G4": 44, "G7": 21, "G10": 38}  # 203 runs (stage(j) == 2 of scripts/v21b_runs.py)
NU = lambda om: (1 / om - 0.5) / 3  # noqa: E731


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        rows = {}
        for x in fh:
            if x.strip():
                r = json.loads(x)
                rows[r["key"]] = r
    return [rows[k] for k in sorted(rows)]


def near(a, b, tol=1e-3):
    return abs(a - b) < tol


def fl(s):
    return (s.get("U0x", 0.0), s.get("U0y", 0.0))


def stage2(s):
    """scripts/v21b_runs.stage(j) == 2."""
    if s["blk"] in ("G1", "G3"):
        return not near(s["om"], OB, 1e-6)
    return s["blk"] in ("G4", "G7", "G10")


def registered_divergence(s):
    """24 x 24 without a mean flow at 1.99, in any group (notes/v21b-prereg.md section 11.10, gate)."""
    return s["nx"] == 24 and s["ny"] == 24 and near(s["om"], OC) and not any(fl(s))


def lost(r):
    f = lambda k: int(max([x for x in r.get(k, [0]) if x is not None] or [0]))  # noqa: E731
    return f("nf"), f("nf_b")


def first_loss(r):
    t, T = r.get("t", []), r.get("T")
    for i, x in enumerate(r.get("nf", [])):
        if x:
            return round(t[i] / T, 3) if T else t[i]
    return None


def lreal(r):
    """v20_inventory.stat on (1 + dA) cos(theta) - 1 at the last record: L (%), s.e., z (the real part)."""
    da, th = A.arr(r["dA"][-1]), A.arr(r["theta"][-1])
    x = (1 + da) * np.cos(th) - 1
    x = x[np.isfinite(x)]
    L, se = -100 * x.mean(), 100 * x.std(ddof=1) / math.sqrt(x.size)
    return {"n": int(x.size), "L": float(L), "se": float(se), "z": float(L / se)}


def lmod(r):
    """v17_analysis.stat on dA at the last record (the modulus)."""
    return V17.stat(A.arr(r["dA"][-1]))


def as_before(xn, sn, xo, so, signed=False):
    """Section 5: |ln x_proj - ln x_irb| (or |x_proj - x_irb| when signed) <= 2 sqrt(s_proj^2 + s_irb^2)."""
    d = abs(xn - xo) if signed else abs(math.log(xn) - math.log(xo))
    lim = 2 * math.hypot(sn, so)
    return {"proj": xn, "se_proj": sn, "irb": xo, "se_irb": so, "d": d, "limit": lim,
            "verdict": "as before" if d <= lim else "out of band"}


def two_point(a, b, om_a, om_b):
    """paper/scripts/v20_numbers.py l.80-83: the exponent in nu between two viscosities, with its s.e."""
    k = math.log(NU(om_b) / NU(om_a))
    return math.log(b["L"] / a["L"]) / k, math.hypot(a["se"] / a["L"], b["se"] / b["L"]) / abs(k)


def chi2_sf(x, k):
    """Survival function of chi-square with k degrees of freedom (series for integer k; numpy only)."""
    if k <= 0:
        return float("nan")
    if k % 2 == 0:
        s, t = 0.0, 1.0
        for i in range(k // 2):
            if i:
                t *= (x / 2) / i
            s += t
        return math.exp(-x / 2) * s
    s, t = 0.0, math.sqrt(x / 2)
    out = math.erfc(math.sqrt(x / 2))
    term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    for i in range(1, (k + 1) // 2):
        out += term
        term *= x / (2 * i + 1)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    test = len(sys.argv) > 1
    rows = read(sys.argv[1] if test else os.path.join(RES, "v21b_runs.jsonl.gz"))
    s2 = [r for r in rows if stage2(r["spec"])]
    res = {}
    o = ["# v21b stage 2: registered verdicts (notes/v21b-prereg.md)", "",
         "Generated by `scripts/v21b_s2_analysis.py`. L_r: −100 mean[(1 + dA) cos θ − 1] after one decay time (%, the "
         "real part, as v20); L_m: −100 mean dA (the modulus, as v17); s.e. over the replicas, z = L / s.e. e_m, e_f: "
         "mode and field errors (`v15_1_analysis.Arm`); r_m, r_f: fully 16-bit over mixed precision within a pair "
         "(bootstrap s.e. of the log). \"irb\": the committed value that the text cites, the prediction (section 5). "
         "\"As before\": |ln x_proj − ln x_irb| ≤ 2 √(s_proj² + s_irb²).", ""]

    # =================================================================================== records and divergence ===
    cnt = {}
    for r in s2:
        cnt[r["spec"]["blk"]] = cnt.get(r["spec"]["blk"], 0) + 1
    sec = sum(r.get("seconds", 0.0) for r in s2)
    reg, bad = [], []
    for r in s2:
        a, b = lost(r)
        if a or b:
            d = {"key": r["key"], "blk": r["spec"]["blk"], "prec": r["spec"]["prec"], "arith": r["spec"].get("arith"),
                 "drv": r["spec"]["drv"], "reps": r["spec"]["reps"], "nf": a, "nf_b": b, "first": first_loss(r),
                 "end": round(r["t"][-1] / r["T"], 3) if r.get("T") else None}
            (reg if registered_divergence(r["spec"]) else bad).append(d)
    res["records"] = {"n": len(s2), "by_group": cnt, "expected": EXPECTED, "core_h": sec / 3600,
                      "registered_divergence": reg, "other_divergence": bad}
    o += ["## Records and divergence", "",
          f"{len(s2)} records of stage 2 ({', '.join(f'{k} {v}' for k, v in sorted(cnt.items()))}); expected "
          f"{', '.join(f'{k} {v}' for k, v in EXPECTED.items())}; {sec / 3600:.1f} core-h summed over the runs.", "",
          "The registered divergence (24 × 24 without a mean flow at ω = 1.99): replicas lost (nf), double-precision "
          "companions lost (nf_b), first loss and end of the record in decay times:", ""]
    for d in reg:
        o.append(f"- {d['blk']} {d['drv']} {d['prec']} {'mixed' if d['arith'] else '16-bit'} ({d['reps']} replicas): "
                 f"nf {d['nf']}, nf_b {d['nf_b']}, first loss at {d['first']} T, record ends at {d['end']} T")
    o += ["", f"Any other run with a lost replica: {len(bad)}" + ("" if not bad else " (the analysis of its block "
                                                                    "stops; section 7 of notes/v21-prereg.md)"), ""]
    for d in bad:
        o.append(f"- {d}")
    stopped = {d["blk"] for d in bad}
    o.append("")

    ok = [r for r in s2 if not registered_divergence(r["spec"])]
    arms = {r["key"]: A.Arm(r) for r in ok if r["spec"]["drv"] in ("run", "line") and r["spec"].get("chunk") is None}

    def find(blk, prec, n, om, f, arith=None, nx=None, U=0.08, **kw):
        out = [r for r in ok if r["spec"]["blk"] == blk and r["spec"]["prec"] == prec and r["spec"]["ny"] == n
               and r["spec"]["nx"] == (nx or n) and near(r["spec"]["om"], om) and fl(r["spec"]) == f
               and r["spec"].get("arith") == arith and r["spec"]["U"] == U
               and all(r["spec"].get(k) == v for k, v in kw.items())]
        assert len(out) == 1, (blk, prec, n, om, f, arith, nx, U, kw, len(out))
        return out[0]

    COR = {"qcorr": 1, "qmass": 1}
    g1 = lambda prec, n, om, f, arith=None: find("G1", prec, n, om, f, arith, **COR)  # noqa: E731

    def g1_or_s1(prec, n, om, f, arith=None):
        """The cell at 1.95 is a stage-1 record (G1 at 1.95); read it from the same file."""
        if near(om, OB, 1e-6):
            out = [r for r in rows if r["spec"]["blk"] == "G1" and r["spec"]["prec"] == prec and r["spec"]["ny"] == n
                   and near(r["spec"]["om"], OB, 1e-6) and fl(r["spec"]) == f and r["spec"].get("arith") == arith]
            assert len(out) == 1
            return out[0]
        return g1(prec, n, om, f, arith)

    def pair(prec, n, om, f):
        a, c = g1(prec, n, om, f), g1(prec, n, om, f, "fp32")
        A1, C1 = arms[a["key"]], arms[c["key"]]
        rm, rf = A.ratio(A1, C1, "mode"), A.ratio(A1, C1, "field")
        return {"prec": prec, "N": n, "om": om, "flow": FLN[f], "rm": math.exp(rm[0]), "se_rm": rm[1],
                "rf": math.exp(rf[0]), "se_rf": rf[1], "Lr16": lreal(a), "Lrmix": lreal(c), "Lm16": lmod(a),
                "Lmmix": lmod(c), "ef16": A1.e_field, "nu": A1.nu}

    def fmtL(x):
        return f"{x['L']:+.3f} ± {x['se']:.3f} ({x['z']:+.1f})"

    # ======================================================================== the table of every G1 pair ======
    P = {}
    for r in sorted(ok, key=lambda r: r["key"]):
        s = r["spec"]
        if s["blk"] == "G1" and not s.get("arith"):
            P[(s["prec"], s["ny"], round(s["om"], 3), FLN[fl(s)])] = pair(s["prec"], s["ny"], s["om"], fl(s))
    o += ["## Every G1 pair of stage 2", "",
          "| format | N | ω | flow | r_m | r_f | L_r 16-bit (z) | L_r mixed (z) | L_m 16-bit (z) |", "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(P):
        p = P[k]
        o.append(f"| {k[0].upper()} | {k[1]} | {k[2]} | {k[3]} | {p['rm']:.3f} (±{p['se_rm']:.3f}) | "
                 f"{p['rf']:.3f} (±{p['se_rf']:.3f}) | {fmtL(p['Lr16'])} | {fmtL(p['Lrmix'])} | {fmtL(p['Lm16'])} |")
    res["G1_pairs"] = [dict(p, key=list(k)) for k, p in P.items()]
    o.append("")
    V = {}

    # ================================================================================= A: BF16 66 x 66, 1.99, across
    if "G1" not in stopped:
        a98, a99 = P[("bf16", 66, 1.98, "across")], P[("bf16", 66, 1.99, "across")]
        pp = {n: two_point(P[("bf16", n, 1.98, "across")]["Lr16"], P[("bf16", n, 1.99, "across")]["Lr16"], OA, OC)
              for n in (24, 38, 66)}
        d38 = abs(pp[66][0] - pp[38][0]) / math.hypot(pp[66][1], pp[38][1])
        d24 = abs(pp[66][0] - pp[24][0]) / math.hypot(pp[66][1], pp[24][1])
        a1 = "as 38 × 38" if d38 <= 2 and d24 > 2 else "as 24 × 24" if d24 <= 2 and d38 > 2 else "unresolved"
        sl = {k: V17.slope([(n, P[("bf16", n, 1.99, "across")]["Lm16"]) for n in ns])
              for k, ns in (("24-66", (24, 38, 66)), ("38-66", (38, 66)))}
        a3 = {k: (None if v is None else ("grows" if v["p"] > 2 * v["se"] else "not shown to grow")) for k, v in sl.items()}
        a4 = a99["Lrmix"]["L"] / a99["Lr16"]["L"]
        V["A"] = {"A1": {"p": {str(n): v for n, v in pp.items()}, "sigma_from_38": d38, "sigma_from_24": d24,
                         "verdict": a1},
                  "A2": {"rm": a99["rm"], "pass": 3.0 <= a99["rm"] <= 5.5},
                  "A3": {"fits": sl, "verdict": a3},
                  "A4": {"ratio": a4, "pass": 0.05 <= a4 <= 0.30},
                  "A5": {"stable": True}}
        o += ["## A. BF16 66 × 66 at ω = 1.99 with the flow across", "",
              f"- A1: exponent in ν between 1.98 and 1.99 (L_r): 24 × 24 {pp[24][0]:+.2f} ± {pp[24][1]:.2f}, 38 × 38 "
              f"{pp[38][0]:+.2f} ± {pp[38][1]:.2f}, 66 × 66 {pp[66][0]:+.2f} ± {pp[66][1]:.2f} ({d38:.1f} s.e. from 38, "
              f"{d24:.1f} from 24): **{a1}** (predicted: as 38 × 38)",
              f"- A2: r_m = {a99['rm']:.2f}: **{'pass' if V['A']['A2']['pass'] else 'FAIL'}** [3.0, 5.5] (predicted 4.3)",
              "- A3: exponent of L_m in N at 1.99 across: " + "; ".join(
                  f"{k}: " + ("not fitted" if v is None else f"{v['p']:+.2f} ± {v['se']:.2f} ({v['n']} resolved)")
                  + f" → {a3[k]}" for k, v in sl.items()) + " (predicted about 0.3)",
              f"- A4: L_mix / L_16 (L_r) = {a4:.2f}: **{'pass' if V['A']['A4']['pass'] else 'FAIL'}** [0.05, 0.30]",
              "- A5: stable (no lost replica in the pair)", ""]

        # ===================================================================== AR, CR: at rest at 1.99 =========
        r38, r66 = P[("bf16", 38, 1.99, "rest")], P[("bf16", 66, 1.99, "rest")]
        ar2 = r66["Lm16"]["L"] / r38["Lm16"]["L"]
        V["AR"] = {"AR1": {"stable": True}, "AR2": {"ratio": ar2, "pass": 0.5 <= ar2 <= 2.0},
                   "AR3": {"rm": r66["rm"], "pass": 1.2 <= r66["rm"] <= 2.2},
                   "AR4": {"ratio": (r66["Lrmix"]["L"] / r66["Lr16"]["L"]) if r66["Lr16"]["z"] >= 3 else None}}
        cr = [P[("fp16", n, 1.99, "rest")] for n in (38, 66)]
        V["CR"] = {"CR1": {"stable": True},
                   "CR2": {"rm": [c["rm"] for c in cr], "pass": all(0.85 <= c["rm"] <= 1.30 for c in cr)},
                   "CR3": {"z": [c["Lr16"]["z"] for c in cr], "pass": all(abs(c["Lr16"]["z"]) < 3 for c in cr)}}
        o += ["## A-rest, C-rest: at rest at ω = 1.99", "",
              f"- AR2: L_m(66) / L_m(38), BF16 at rest = {r66['Lm16']['L']:.3f} / {r38['Lm16']['L']:.3f} = {ar2:.2f}: "
              f"**{'pass' if V['AR']['AR2']['pass'] else 'FAIL'}** [0.5, 2.0]",
              f"- AR3: r_m BF16 66 × 66 at rest = {r66['rm']:.2f}: **{'pass' if V['AR']['AR3']['pass'] else 'FAIL'}** "
              f"[1.2, 2.2] (predicted 1.6)",
              f"- AR4: L_mix / L_16 = {V['AR']['AR4']['ratio']}" + ("" if r66["Lr16"]["z"] >= 3 else
                                                                   " (L_16 not resolved)"),
              f"- CR2: r_m FP16 at rest, 38 and 66 = {', '.join(f'{c:.2f}' for c in V['CR']['CR2']['rm'])}: "
              f"**{'pass' if V['CR']['CR2']['pass'] else 'FAIL'}** [0.85, 1.30]",
              f"- CR3: z of L_r, FP16 at rest, 38 and 66 = {', '.join(f'{z:+.1f}' for z in V['CR']['CR3']['z'])}: "
              f"**{'not resolved' if V['CR']['CR3']['pass'] else 'RESOLVED'}**",
              "- AR1, CR1: stable", ""]

        # ===================================================================== B: FP16 24 x 24, 1.98, at rest ===
        b = P[("fp16", 24, 1.98, "rest")]
        b3 = b["ef16"] / (A.C_FIELD * EPS["fp16"] / math.sqrt(b["nu"]))
        V["B"] = {"B1": {"rm": b["rm"], "pass": 0.85 <= b["rm"] <= 1.40},
                  "B2": {"rf": b["rf"], "pass": 1.1 <= b["rf"] <= 1.9},
                  "B3": {"ratio": b3, "pass": 0.8 <= b3 <= 1.25},
                  "B4": {"L": b["Lr16"], "pass": abs(b["Lr16"]["z"]) < 3}}
        o += ["## B. FP16 24 × 24 at ω = 1.98 without a mean flow", "",
              f"- B1: r_m = {b['rm']:.2f}: **{'pass' if V['B']['B1']['pass'] else 'FAIL'}** [0.85, 1.40]",
              f"- B2: r_f = {b['rf']:.2f}: **{'pass' if V['B']['B2']['pass'] else 'FAIL'}** [1.1, 1.9]",
              f"- B3: e_f(16) / (0.43 ε ν^−1/2) = {b3:.2f}: **{'pass' if V['B']['B3']['pass'] else 'FAIL'}** [0.8, 1.25]",
              f"- B4: L_r = {fmtL(b['Lr16'])}: **{'not resolved' if V['B']['B4']['pass'] else 'RESOLVED'}**", ""]

        # ===================================================================== C: FP16 at 1.99 across ==========
        c = {n: P[("fp16", n, 1.99, "across")] for n in (24, 38, 66)}
        qs = []
        for n in (24, 38, 66):
            lf, lb = c[n]["Lr16"], P[("bf16", n, 1.99, "across")]["Lr16"]
            if lf["z"] >= 3 and lf["L"] > 0:
                q = -math.log2(lf["L"] / lb["L"]) / 3
                se = math.hypot(lf["se"] / lf["L"], lb["se"] / lb["L"]) / (3 * math.log(2))
                qs.append((n, q, se))
        if qs:
            w = np.array([1 / s**2 for _, _, s in qs])
            qp = float((w * np.array([q for _, q, _ in qs])).sum() / w.sum())
            qse = float(1 / math.sqrt(w.sum()))
            c2 = {"per_N": qs, "q": qp, "se": qse, "first_order_excluded": qp - 1 > 3 * qse,
                  "consistent_second": abs(qp - 2) <= 2 * qse, "below_second": qp < 2 - 2 * qse}
        else:
            bound = []
            for n in (24, 38, 66):
                lf, lb = c[n]["Lr16"], P[("bf16", n, 1.99, "across")]["Lr16"]
                up = max(lf["L"], 0) + 2 * lf["se"]
                bound.append((n, -math.log2(up / lb["L"]) / 3))
            c2 = {"per_N": [], "bound_q_at_least": bound}
        V["C"] = {"C1": {"stable": True}, "C2": c2,
                  "C3": {"rm": {str(n): c[n]["rm"] for n in c}, "pass": all(0.85 <= c[n]["rm"] <= 1.30 for n in c)},
                  "C4": "FP16 points at 1.99 enter Fig. 5(b)"}
        o += ["## C. FP16 at ω = 1.99 with the flow across (24, 38, 66)", "",
              "- C2: " + ("; ".join(f"N = {n}: q = {q:.2f} ± {s:.2f}" for n, q, s in qs) +
                          f"; pooled q = {c2['q']:.2f} ± {c2['se']:.2f}: first order "
                          f"{'excluded' if c2['first_order_excluded'] else 'not excluded'}; "
                          f"{'consistent with' if c2['consistent_second'] else 'not consistent with'} second order"
                          + ("; below second order" if c2["below_second"] else "")
                          if qs else "no lattice resolved; q ≥ " + ", ".join(f"{q:.2f} (N = {n})"
                                                                              for n, q in c2["bound_q_at_least"])),
              "  L_r FP16: " + "; ".join(f"N = {n}: {fmtL(c[n]['Lr16'])}" for n in c),
              f"- C3: r_m = {', '.join(f'{c[n]['rm']:.2f}' for n in c)} (24, 38, 66): "
              f"**{'pass' if V['C']['C3']['pass'] else 'FAIL'}** [0.85, 1.30] (predicted 1.2–1.5, expected to fail)",
              "- C1: stable. C4: the FP16 points at 1.99 go into Fig. 5(b) in every outcome.", ""]

        # ===================================================================== E: FP16 66 x 66, 1.98 ===========
        e = {f: P[("fp16", 66, 1.98, f)] for f in ("rest", "across")}
        V["E"] = {"E1": {"rm": {f: e[f]["rm"] for f in e}, "pass": all(0.85 <= e[f]["rm"] <= 1.40 for f in e)},
                  "E2": {"rf": {f: e[f]["rf"] for f in e}, "pass": all(1.0 <= e[f]["rf"] <= 1.9 for f in e)},
                  "E3": {"z": {f: e[f]["Lr16"]["z"] for f in e}, "pass": all(abs(e[f]["Lr16"]["z"]) < 3 for f in e)}}
        o += ["## E. FP16 66 × 66 at ω = 1.98, at rest and across", "",
              f"- E1: r_m rest {e['rest']['rm']:.2f}, across {e['across']['rm']:.2f}: "
              f"**{'pass' if V['E']['E1']['pass'] else 'FAIL'}** [0.85, 1.40]",
              f"- E2: r_f rest {e['rest']['rf']:.2f}, across {e['across']['rf']:.2f}: "
              f"**{'pass' if V['E']['E2']['pass'] else 'FAIL'}** [1.0, 1.9]",
              f"- E3: L_r rest {fmtL(e['rest']['Lr16'])}, across {fmtL(e['across']['Lr16'])}: "
              f"**{'not resolved' if V['E']['E3']['pass'] else 'RESOLVED'}**", ""]

        # ===================================================================== F: the nu fits =================
        oms = (OB, OD, OA, OE, OC)
        fits = {}
        for n in (24, 38):
            pts = [lreal(g1_or_s1("bf16", n, om, CROSS)) for om in oms]
            for nm, sel in (("five", oms), ("four without 1.99", oms[:4]), ("four 1.97-1.99", oms[1:])):
                ix = [oms.index(x) for x in sel]
                p, s, chi, dof = wfit([NU(oms[i]) for i in ix], [pts[i]["L"] for i in ix], [pts[i]["se"] for i in ix])
                fits[f"{n}|{nm}"] = {"p": p, "se": s, "chi2": chi, "dof": dof, "p_value": chi2_sf(chi, dof)}
            fits[f"{n}|points"] = [{"om": om, **x} for om, x in zip(oms, pts)]
        f1 = fits["38|five"]
        mix = []
        for n in (24, 38):
            for om in (OD, OE):
                p = P[("bf16", n, round(om, 3), "across")]
                mix.append({"N": n, "om": om, "ratio": p["Lrmix"]["L"] / p["Lr16"]["L"], "z16": p["Lr16"]["z"]})
        f3 = {"98": P[("bf16", 38, 1.98, "across")]["rm"], "99": P[("bf16", 38, 1.99, "across")]["rm"],
              "97": P[("bf16", 38, 1.97, "across")]["rm"], "986": P[("bf16", 38, 1.986, "across")]["rm"]}
        V["F"] = {"F1": {"fit": f1, "pass": -2.4 <= f1["p"] <= -1.6, "one_law_rejected": f1["p_value"] < 0.01},
                  "F1b": fits["38|four 1.97-1.99"], "F2": mix, "F3": f3, "fits": fits}
        o += ["## F. The viscosity: BF16 across, five viscosities on 24 × 24 and 38 × 38 (L_r, weighted fit in log)", ""]
        for k, v in fits.items():
            if k.endswith("points"):
                o.append(f"- {k.split('|')[0]} × {k.split('|')[0]} points: " + "; ".join(
                    f"ω {x['om']:.3f}: {fmtL(x)}" for x in v))
            else:
                o.append(f"- {k}: p = {v['p']:+.2f} ± {v['se']:.2f}, χ² {v['chi2']:.1f} on {v['dof']} (p = "
                         f"{v['p_value']:.3g})")
        o += [f"- F1 (38 × 38, five): **{'pass' if V['F']['F1']['pass'] else 'FAIL'}** [−2.4, −1.6]"
              + ("; one power law rejected (p < 0.01)" if V["F"]["F1"]["one_law_rejected"] else ""),
              "- F2: L_mix / L_16 at the new conditions: " + "; ".join(
                  f"{x['N']} × {x['N']} ω {x['om']}: {x['ratio']:.2f} (z16 {x['z16']:+.1f})" for x in mix),
              f"- F3: r_m 38 × 38 across at 1.97, 1.98, 1.986, 1.99: {f3['97']:.2f}, {f3['98']:.2f}, {f3['986']:.2f}, "
              f"{f3['99']:.2f}", ""]

    # ========================================================================== G: FP16 1 x N at 1.98 ============
    if "G3" not in stopped:
        g3 = [r for r in rows if r["spec"]["blk"] == "G3"]
        out, md = {}, []
        L16.block_L([dict(r, spec=dict(r["spec"], blk="L")) for r in g3 if not any(fl(r["spec"]))], out, md)
        tab = out["L"]["rows"]
        c16 = {(d["prec"], d["N"], round(d["om"], 3)): d for d in tab if d["arm"] == "16-bit corr"}
        mx = {(d["prec"], d["N"], round(d["om"], 3)): d for d in tab if d["arm"] == "mixed"}
        ns = (16, 24, 48, 96)
        g1r = [c16[("fp16", n, 1.98)]["sd_a"] / c16[("fp16", n, 1.98)]["sd_law"] for n in ns]
        g2r = [c16[("fp16", n, 1.98)]["e_m"] / mx[("fp16", n, 1.98)]["e_m"] for n in ns]
        g2 = float(np.exp(np.mean(np.log(g2r))))
        nu_r = math.sqrt(NU(OB) / NU(OA))
        g3r = [c16[("fp16", n, 1.98)]["sd_a"] / c16[("fp16", n, 1.95)]["sd_a"] for n in ns]
        zs = [d["mean_a"] / d["se_a"] for k, d in list(c16.items()) + list(mx.items()) if k[0] == "fp16" and k[2] == 1.98]
        V["G"] = {"G1": {"ratios": g1r, "in": sum(0.7 <= x <= 1.4 for x in g1r), "pass": sum(0.7 <= x <= 1.4 for x in g1r) >= 3},
                  "G2": {"ratios": g2r, "gmean": g2, "pass": 0.9 <= g2 <= 1.25},
                  "G3": {"ratios": g3r, "pred": nu_r, "in": sum(nu_r / 1.25 <= x <= nu_r * 1.25 for x in g3r),
                         "pass": sum(nu_r / 1.25 <= x <= nu_r * 1.25 for x in g3r) >= 3},
                  "G4": {"z": zs, "pass": all(abs(z) < 3 for z in zs)},
                  "L_all": out["L"]["verdicts"]}
        o += ["## G. FP16 1 × N at ω = 1.98 with the correction (v16 L)", "",
              f"- G1: sd(a) / Eq. (sd), N = 16, 24, 48, 96: {', '.join(f'{x:.2f}' for x in g1r)}: "
              f"{V['G']['G1']['in']} of 4 in [0.7, 1.4]: **{'pass' if V['G']['G1']['pass'] else 'FAIL'}**",
              f"- G2: r_m {', '.join(f'{x:.2f}' for x in g2r)}; geometric mean {g2:.2f}: "
              f"**{'pass' if V['G']['G2']['pass'] else 'FAIL'}** [0.9, 1.25]",
              f"- G3: sd(1.98) / sd(1.95): {', '.join(f'{x:.2f}' for x in g3r)} against {nu_r:.2f} × 1.25^±1: "
              f"{V['G']['G3']['in']} of 4: **{'pass' if V['G']['G3']['pass'] else 'FAIL'}**",
              f"- G4: z of the eight means: {', '.join(f'{z:+.1f}' for z in zs)}: "
              f"**{'no loss' if V['G']['G4']['pass'] else 'LOSS RESOLVED'}**",
              "- v16 L over every row of G3 (1.95 and 1.98): " + json.dumps(
                  {k: {kk: vv for kk, vv in v.items() if kk in ("pass", "in", "n", "pooled", "pred")}
                   for k, v in out["L"]["verdicts"].items()}, default=float), ""]

    # ========================================================== headline rows (section 5 of v21b), stage 2 ======
    if "G1" not in stopped:
        H = {}
        x = P[("bf16", 24, 1.98, "across")]["Lm16"]
        H["mean loss 1.98 across BF16 24 (L_m)"] = as_before(x["L"], x["se"], 1.03, 0.07, signed=True)
        f5, f4 = V["F"]["fits"]["24|five"], V["F"]["fits"]["24|four without 1.99"]
        H["nu exponent 24, five"] = as_before(f5["p"], f5["se"], -1.99, 0.07, signed=True)
        H["nu exponent 24, four"] = as_before(f4["p"], f4["se"], -1.77, 0.09, signed=True)
        pt = two_point(P[("bf16", 38, 1.98, "across")]["Lr16"], P[("bf16", 38, 1.99, "across")]["Lr16"], OA, OC)
        H["nu exponent 38, 1.98-1.99"] = as_before(pt[0], pt[1], -1.83, 0.10, signed=True)
        H["nu exponent 38, five (new)"] = V["F"]["fits"]["38|five"]
        H["r_m 1.99 across (irb 3.4-4.2)"] = {str(n): P[("bf16", n, 1.99, "across")]["rm"] for n in (24, 38, 66)}
        H["FP16 1.98 r_m (irb 0.99-1.19)"] = {f"{n} {f}": P[("fp16", n, 1.98, f)]["rm"] for n in (24, 38, 66)
                                               for f in ("rest", "across")}
        H["FP16 1.98 r_f (irb 1.30-1.64)"] = {f"{n} {f}": P[("fp16", n, 1.98, f)]["rf"] for n in (24, 38, 66)
                                               for f in ("rest", "across")}
        res["headline"] = H
        o += ["## Headline rows at 1.97–1.99 (section 5)", ""]
        for k, v in H.items():
            if "verdict" in v:
                o.append(f"- {k}: proj {v['proj']:+.3f} ± {v['se_proj']:.3f}, irb {v['irb']:+.3f} ± {v['se_irb']:.3f}: "
                         f"**{v['verdict']}** (|d| {v['d']:.3f}, limit {v['limit']:.3f})")
            elif "p" in v:
                o.append(f"- {k}: {v['p']:+.2f} ± {v['se']:.2f}, χ² {v['chi2']:.1f} on {v['dof']}")
            else:
                o.append(f"- {k}: " + ", ".join(f"{kk}: {vv:.2f}" for kk, vv in v.items()))
        o.append("")

    # ============================================================== G7: the momentum budget (v20 criterion M) ====
    if "G7" not in stopped:
        st = [r for r in ok if r["spec"]["blk"] == "G7" and r["spec"]["drv"] == "stress"]
        M = [dict(V20.mrow(r), om=r["spec"]["om"]) for r in st]
        sd = [V20.srow(r) for r in ok if r["spec"]["blk"] == "G7" and r["spec"]["drv"] == "seed"]
        res["G7_budget"] = M
        res["G7_seed"] = sd
        o += ["## G7: the momentum budget (v20 criterion M: P/L in [0.67, 1.5] consistent, outside [0.33, 3] excluded)",
              "", "| N | ω | U | scheme | L_r, % | P, % | P/L | corr | verdict |", "|---|---|---|---|---|---|---|---|---|"]
        for x in sorted(M, key=lambda x: (x["N"], x["delta"], x["U"], x["mix"])):
            o.append(f"| {x['N']} | {2 - x['delta']:.3f} | {x['U']} | {'mix' if x['mix'] else '16'} | "
                     f"{x['L']:+.3f} ± {x['se']:.3f} | {x['P']:+.3f} ± {x['pse']:.3f} | {x['ratio']:.2f} ± {x['rse']:.2f} | "
                     f"{x['corr']:.2f} | {x['verdict']} |")
        o += ["", "Late seed-only energy (v20 S): " + "; ".join(
            f"{x['N']} × {x['N']} 2 − ω {x['delta']} {x['flow']}: wave-mode share {x['wave_mode_late_share']:.2f}, "
            f"plateau {x['plateau']['comp']} (share {x['plateau']['share']:.2f}, rate {x['plateau']['rate']:.2g}), "
            f"slow {x['slow']}" for x in sd), ""]
        # every other G7 arm and the G4 means, for phase 3
        o += ["## G7 arms and G4 means (tabulated for phase 3)", "", "| arm | n | L_r (z) | L_m (z) | e_m | e_f |",
              "|---|---|---|---|---|---|"]
        g7 = [r for r in ok if r["spec"]["blk"] == "G7" and r["spec"]["drv"] == "run"]
        tab = []
        for r in g7:
            s = r["spec"]
            a = arms[r["key"]]
            lab = (f"G7 U={s['U']} U0=({s.get('U0x', 0)}, {s.get('U0y', 0)}) pb={s.get('pb')} "
                   f"{'mixed' if s.get('arith') else '16-bit'} noise={s.get('noise')} namp={s.get('namp')}")
            tab.append({"arm": lab, "n": a.n, "Lr": lreal(r), "Lm": lmod(r), "e_m": a.e_mode, "e_f": a.e_field})
        g4 = {}
        for r in ok:
            s = r["spec"]
            if s["blk"] == "G4":
                g4.setdefault((round(s["om"], 3), FLN[fl(s)], bool(s.get("arith"))), []).append(r)
        for k, rs in sorted(g4.items()):
            v = np.concatenate([((1 + A.arr(r["dA"][-1])) * np.cos(A.arr(r["theta"][-1])) - 1) for r in rs])
            v = v[np.isfinite(v)]
            Lr = {"n": int(v.size), "L": float(-100 * v.mean()), "se": float(100 * v.std(ddof=1) / math.sqrt(v.size))}
            Lr["z"] = Lr["L"] / Lr["se"]
            vm = np.concatenate([A.arr(r["dA"][-1]) for r in rs])
            tab.append({"arm": f"G4 1 × 24 ω {k[0]} {k[1]} {'mixed' if k[2] else '16-bit'} ({len(rs)} chunks)",
                        "n": Lr["n"], "Lr": Lr, "Lm": V17.stat(vm), "e_m": None, "e_f": None})
        for t in tab:
            o.append(f"| {t['arm']} | {t['n']} | {fmtL(t['Lr'])} | {fmtL(t['Lm'])} | "
                     f"{'–' if t['e_m'] is None else f'{t['e_m']:.4g}'} | {'–' if t['e_f'] is None else f'{t['e_f']:.4g}'} |")
        res["G4_G7"] = tab
        o.append("")

    # ============================================================ G10: seed-only stability controls (v19) =====
    if "G10" not in stopped:
        st = [V19.verdict(r) for r in s2 if r["spec"]["blk"] == "G10"]
        res["G10"] = st
        unreg = [x for x in st if not x["stable"] and not (x["N"] == 24 and abs(x["delta"] - 0.01) < 1e-6
                                                            and x["flow"] == "rest")]
        reg_ = [x for x in st if x["N"] == 24 and abs(x["delta"] - 0.01) < 1e-6 and x["flow"] == "rest"]
        V["G10"] = {"quoted_stable": sum(x["stable"] for x in st if x not in reg_), "quoted": len(st) - len(reg_),
                    "unstable_quoted": unreg, "reference_unstable": [not x["stable"] for x in reg_]}
        o += ["## G10: seed-only stability controls (v19: stable if no replica is lost and every energy ratio ≤ 1)", "",
              "| format | N | 2 − ω | flow | U k/(2 − ω) | decay times | S2 | S3 | S4 | stable |", "|---|---|---|---|---|---|---|---|---|---|"]
        for x in sorted(st, key=lambda x: (x["prec"], x["delta"], x["N"], x["flow"])):
            o.append(f"| {x['prec'].upper()} | {x['N']} | {x['delta']} | {x['flow']} | {x['ukd']:.2f} | {x['ndt']} | "
                     + " | ".join(f"{x[k]:.3g}" if k in x else "–" for k in ("S2", "S3", "S4")) + f" | {x['stable']} |")
        o += ["", f"- quoted conditions stable: {V['G10']['quoted_stable']} of {V['G10']['quoted']}; the registered "
                  f"cell (24 × 24 at rest at 1.99) unstable: {V['G10']['reference_unstable']}", ""]

    res["verdicts"] = V
    txt = "\n".join(o) + "\n"
    if test:
        print(txt)
        return
    with open(os.path.join(RES, "v21b_s2.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    with open(os.path.join(RES, "v21b_s2.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"results/v21b_s2.md, results/v21b_s2.json: {len(s2)} records")


if __name__ == "__main__":
    main()

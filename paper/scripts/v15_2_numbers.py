"""Numbers of the manuscript from the v15.2 recomputation and runs, as macros \\vv...

    uv run --no-project python paper/scripts/v15_2_numbers.py
        -> paper/v15_2_numbers.tex, paper/data/v15_2_numbers.json

Sources: results/v15_2_recheck.json (the v15.1 records recomputed for the four reports: ratios with fixed and random
effects, pooled means, the lattice sizes of equality with two yardsticks, the TRT kick variance) and results/v15_2.json
(the registered runs of notes/v15.2-prereg.md; read when present).  Ranges are full ranges.
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
D: dict[str, object] = {}
AND = r"\text{ and }"
DASH = r"\text{--}"


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)
    D[name] = val if isinstance(val, str) else float(val)


def ci(v, f="{:.2f}"):
    return f.format(v[1]) + DASH + f.format(v[2])


def rng(name, xs, f="{:.2f}"):
    xs = [float(x) for x in xs]
    a, b = f.format(min(xs)), f.format(max(xs))
    m(name, a if a == b else a + DASH + b)
    D[name] = [min(xs), max(xs)]


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def main():
    C = rj("v15_2_recheck.json")
    A = C["A"]
    # equivalence: fixed and random effects
    m("vvPoolM", A["all"]["mode"]["fe"][0])
    m("vvPoolMre", ci(A["all"]["mode"]["re"]))
    m("vvQm", f"{A['all']['mode']['Q']:.0f}")
    m("vvQdf", str(A["all"]["mode"]["df"]))
    m("vvPoolMbf", f"{A['bf16']['mode']['fe'][0]:.2f}")
    m("vvPoolMbfre", ci(A["bf16"]["mode"]["re"]))
    m("vvPoolMfp", f"{A['fp16']['mode']['fe'][0]:.2f}")
    m("vvPoolMfpre", ci(A["fp16"]["mode"]["re"]))
    m("vvPoolMtf", f"{A['N24']['mode']['fe'][0]:.2f}")
    m("vvPoolMtfre", ci(A["N24"]["mode"]["re"]))
    m("vvPoolF", A["all"]["field"]["fe"][0])
    m("vvPoolFre", ci(A["all"]["field"]["re"]))
    m("vvQf", f"{A['all']['field']['Q']:.0f}")
    # abstract: rounded pooled ratios at 2 - omega = 0.05 and the largest mode ratio at 0.02
    m("vvAbsM", f"{A['all']['mode']['fe'][0]:.1f}")
    m("vvAbsF", f"{A['all']['field']['fe'][0]:.1f}")
    m("vvAbsMhi", f"{max(r['rm'] for r in C['B'] if 'rm' in r):.0f}")
    for nm, k in (("vvFa", "N24"), ("vvFb", "N38"), ("vvFc", "N66")):
        m(nm, A[k]["field"]["fe"][0])
    B = [r for r in C["B"] if r["prec"] == "bf16" and r["flow"] == "cross" and "rm" in r]
    m("vvBm", AND.join(f"{r['rm']:.2f}" for r in sorted(B, key=lambda r: r["N"])))
    Br = [r for r in C["B"] if r["prec"] == "bf16" and r["flow"] == "rest"]
    m("vvBrest", AND.join(pct(-r["dA"]["mean"]) for r in sorted(Br, key=lambda r: r["N"])))
    # the mean amplitude, block A
    am = C["Amean"]
    g = am["16-bit, BF16"]
    m("vvAbfN", f"{g['neg']}")
    m("vvAbfn", f"{g['n']}")
    m("vvAbfMean", pct(-g["mean"], 2))
    m("vvAbfSe", pct(g["se"], 2))
    m("vvAbfZ", f"{abs(g['z']):.1f}")
    al = [r for r in C["Aown16"] if r["prec"] == "bf16" and r["flow"] == "along"]
    m("vvAlong", ", ".join(pct(-r["mean"]) for r in sorted(al, key=lambda r: r["N"])[:-1]) + AND
      + pct(-sorted(al, key=lambda r: r["N"])[-1]["mean"]))
    m("vvCtlFp", pct(am["control, FP16"]["mean"], 3))
    m("vvCtlFpZ", f"{am['control, FP16']['z']:.1f}")
    d = am["16-bit − control"]
    m("vvDiffNeg", str(d["neg"]))
    m("vvDiffN", str(d["n"]))
    # lattice size of equality, two yardsticks
    ns = C["Nstar"]
    m("vvNsBtwo", ns["bf16|mode"]["N2"], "{:.0f}")
    m("vvNsHtwo", ns["fp16|mode"]["N2"], "{:.0f}")
    m("vvNsfHtwo", ns["fp16|field"]["N2"], "{:.0f}")
    # block A of v15.1 with a mean flow (BF16 only), exponents with their standard errors
    J = rj("v15_1_mass.json")["A"]
    ex = J["exponents"]
    for nm, key in (("vvPfCross", "bf16|cross|field"), ("vvPfAlong", "bf16|along|field")):
        m(nm, f"{ex[key][0]:.2f}" + r"\pm" + f"{ex[key][1]:.2f}")
    rows = J["rows"]
    rest = {(x["prec"], x["N"]): x for x in rows if x["flow"] == [0.0, 0.0]}
    rng("vvFlowFb", [x["e_field"] / rest[(x["prec"], x["N"])]["e_field"] for x in rows
                     if x["flow"] != [0.0, 0.0] and x["prec"] == "bf16"], "{:.1f}")
    # residual defect of the corrected arms
    dj = C["dJ"]
    rtn = [abs(r["dJ"]) for r in dj if r["rnd"] == "rne" and r["nx"] > 1]
    srr = [abs(r["dJ"]) for r in dj if r["rnd"] == "sr"]
    m("vvDjRtn", f"{min(rtn):.0f}" + DASH + f"{max(rtn):.0f}")
    m("vvDjSr", f"{max(srr):.0f}")
    # uncorrected RtN at rest
    rr = C["rtn_rest"]
    m("vvRtnRestB", AND.join(pct(-x[1]) for x in rr["bf16"]))
    m("vvRtnRestH", AND.join(pct(-x[1]) for x in rr["fp16"]))
    # TRT
    t = [r["kappa_trt"] / (2 - r["omega"]) for r in C["trt"] if r["omega"] >= 1.9]
    rng("vvTrtK", t)
    BB = rj("v15_1_mass.json")["B"]
    m("vvBfour", f"{BB['qU'][0]:.2f}" + r"\pm" + f"{BB['qU'][1]:.2f}")
    HH = rj("v15_1_mass_mech.json")["H"]
    m("vvBfourP", 2.0 ** -(HH["U0_exp"][0] + HH["U_exp"][0]))
    pv = [abs(HH["p"][k]["mean"]) for k in ("7", "8", "9", "10")]
    rng("vvHepsLoc", [math.log2(pv[i] / pv[i + 1]) for i in range(3)])
    h5 = C["h5_nu"]
    m("vvHfiveLo", h5[0]["ratio"])
    m("vvHfiveHi", h5[-1]["ratio"])
    m("vvHfiveDlo", h5[0]["delta"], "{:.3f}")
    m("vvHfiveDhi", h5[-1]["delta"], "{:.3f}")
    # the RtN store of the mixed-precision scheme, BF16 over FP16 (v14 records)
    V14 = json.load(open(os.path.join(ROOT, "paper", "data", "v14_numbers.json"), encoding="utf-8"))
    m("vvStoreRat", min(V14["vyStoreAmp"]) / V14["vyStoreAmpH"], "{:.0f}")
    # block M of v15.1: the two criteria on adding the mass (M3, M4)
    MM = rj("v15_1_mass_mech.json")["M"]
    m("vvMthree", max(MM["mode_over_rest"]), "{:.3f}")
    m("vvMfour", min(MM["field_ratio"]), "{:.3f}")

    P = os.path.join(ROOT, "results", "v15_2.json")
    if os.path.exists(P):
        R = rj("v15_2.json")
        D["v15_2"] = "present"
        r = R["R"]
        m("vvRone", f"{max(r['r1']):.0f}")
        rng("vvRtwo", r["r2"])
        rng("vvRfive", r["r5"])
        r3 = r["R3_rows"]
        rng("vvRthreeRatio", [x["ratio"] for x in r3])
        m("vvRthree", r["R3"])
        if r.get("r6"):
            m("vvRsixRate", r["r6"]["rate"], "{:.2f}")
            m("vvRsixdA", pct(-r["r6"]["dA"]["mean"], 1))
        for p, v in r["R4"].items():
            m("vvRfour" + ("B" if p == "bf16" else "H"), f"{v['p']:.1f}")
            m("vvRfour" + ("B" if p == "bf16" else "H") + "ci", f"{v['lo']:.1f}" + DASH + f"{v['hi']:.1f}")
        rows = R["R_rows"]

        def sel(prec, delta, flow, q="quant", order="stride"):
            return sorted([x for x in rows if x["prec"] == prec and abs(x["delta"] - delta) < 1e-3 and x["flow"] == flow
                           and x["q"] == q and x["order"] == order], key=lambda x: x["N"])

        def lst(xs, f):
            v = [f(x) for x in xs]
            return ", ".join(v[:-1]) + AND + v[-1] if len(v) > 1 else v[0]

        qb = sel("bf16", 0.0501, "across the wave")
        m("vvRqB", lst(qb, lambda x: pct(-x["dA"]["mean"])))
        m("vvRqBN", lst(qb, lambda x: str(x["N"])))
        m("vvRqBsr", lst([x for x in qb if "sr" in x], lambda x: pct(-x["sr"]["dA"]["mean"])))
        m("vvRqBlast", pct(-qb[-1]["dA"]["mean"], 1))
        m("vvRqBsrlast", pct(-qb[-1]["sr"]["dA"]["mean"]))
        m("vvRqBunc", lst([x for x in qb if "unc" in x], lambda x: pct(-x["unc"]["dA"]["mean"])))
        m("vvRqBuncN", lst([x for x in qb if "unc" in x], lambda x: str(x["N"])))
        qa = sel("bf16", 0.0203, "across the wave")
        m("vvRqA", lst(qa, lambda x: pct(-x["dA"]["mean"])))
        m("vvRqAsr", lst([x for x in qa if "sr" in x], lambda x: pct(-x["sr"]["dA"]["mean"])))
        qh = sel("fp16", 0.0501, "across the wave")
        m("vvRqH", lst(qh, lambda x: pct(-x["dA"]["mean"], 3)))
        rng("vvRqHz", [abs(x["dA"]["mean"] / x["dA"]["se"]) for x in qh], "{:.0f}")
        rb = [x["ratio"] for x in r3 if x["biased"]]
        rng("vvRthreeB", rb, "{:.1f}")
        m("vvRthreeNb", str(len(rb)))
        m("vvRthreeN", str(len(r3)))
        rng("vvRvOne", [x["v15"]["dA"]["mean"] * -100 for x in rows if x["prec"] == "bf16" and "v15" in x
                        and x["q"] == "quant" and x["order"] == "stride"], "{:.1f}")
        m("vvRdjOne", f"{max(r['r1']):.1f}")
        d96 = [x["delta"] for x in rows if x["N"] == 96][0]
        nu96 = (1 / (2 - d96) - 0.5) / 3
        m("vvChiNs", nu96 * (2 * math.pi / 96) ** 2 / 2.0**-8, "{:.4f}")
        Zs = R["Z"].get("Z2")
        if Zs:
            L = Zs["limit"]
            m("vvZpairH", str(L["fp16|pair"]))
            m("vvZseqH", str(L["fp16|seq"]))
            m("vvZseqB", str(L["bf16|seq"]))
            zr = {(r["prec"], r["N"], r["acc"]): r for r in Zs["rows"]}
            m("vvZpairHN", f"{zr[('fp16', 96, 'pair')]['err_Jy']:.1f}")
            m("vvZpairBmax", f"{zr[('bf16', 768, 'pair')]['err_Jy']:.1f}")
        if "S" in R:
            S = R["S"]
            s1 = S["along x|16"]
            m("vvSp", f"{s1['p']:.2f}")
            m("vvSci", f"{s1['lo']:.2f}" + DASH + f"{s1['hi']:.2f}")
            m("vvSlist", ", ".join(pct(-p["mean"]) for n, p in s1["pts"][:-1]) + AND + pct(-s1["pts"][-1][1]["mean"]))
            m("vvSNlist", ", ".join(str(n) for n, p in s1["pts"][:-1]) + AND + str(s1["pts"][-1][0]))
            for nm, k in (("vvSpc", "along x|fp32"), ("vvSpx", "across the wave|16")):
                m(nm, f"{S[k]['p']:.2f}")
                m(nm + "ci", f"{S[k]['lo']:.2f}" + DASH + f"{S[k]['hi']:.2f}")
        Q = R["Q"]
        rng("vvQr", Q["RQ"])
        m("vvQK", Q["K"], "{:.3g}")
        rng("vvQref", list(Q["refs"].values()))
        Z = R["Z"]
        m("vvZm", Z["zm"])
        m("vvZf", Z["zf"])
        m("vvZdj", f"{Z['djf']:.0f}")
        m("vvZdjg", f"{Z['djg']:.1f}")
        m("vvZth", Z["thr"], "{:.1f}")

    out = ["% generated by paper/scripts/v15_2_numbers.py; do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{{val}}}" for k, val in M.items()]
    with open(os.path.join(ROOT, "paper", "v15_2_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    json.dump(D, open(os.path.join(ROOT, "paper", "data", "v15_2_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k, val in M.items():
        print(k, val)


if __name__ == "__main__":
    main()

"""Numbers of the v17 manuscript, as macros \\vt...

    uv run --no-project --with numpy python paper/scripts/v17_numbers.py
        -> paper/v17_numbers.tex, paper/data/v17_numbers.json

Sources: the v15.1 records with the correction of mass and momentum (results/v15_1_mass.json, v15_2_recheck.json,
results/v15_1_runs.jsonl.gz for the replica counts), the v16 records (results/v16.json, v16_runs.jsonl.gz) and the
registered constant kappa of the v15.1 analysis (scripts/v15_1_analysis.py).  Ranges are full ranges.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
DASH = r"\text{--}"
AND = r"\text{ and }"
COMMA = r",\ "
REST, CROSS, ALONG = [0.0, 0.0], [0.0, 0.08], [0.08, 0.0]


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)


def rng(name, xs, f="{:.2f}"):
    xs = list(xs)
    lo, hi = f.format(min(xs)), f.format(max(xs))
    m(name, lo if lo == hi else lo + DASH + hi)


def lst(name, xs):
    xs = [str(x) for x in xs]
    m(name, COMMA.join(xs[:-1]) + AND + xs[-1] if len(xs) > 1 else xs[0])


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def pm(r, f="{:.1f}"):
    return f"{f.format(r['p'] if 'p' in r else r['ratio'])}\\pm{f.replace('+', '').format(r['se'])}"


def v17_results(C):
    """The mean loss L (%) of the v17 runs (results/v17.json) with the v15.2 arms at 2 - omega = 0.0203 (block B)."""
    J = rj("v17.json")
    N, n3, n6 = J["N"], {}, {}
    for r in N["N3"]:
        n3[r["arm"]] = r
    for r in N["N6"]:
        n6[r["arm"]] = r
    m("tDelC", "0.010")
    fits = N["N1_fits"]
    assert all(N["N1"])
    m("tNone", AND.join(pm(fits[f"{n}|across"]) for n in (24, 38)))
    m("tNoneRng", f"{fits['24|across']['p']:.1f}" + r"\text{ to }" + f"{{{fits['38|across']['p']:.1f}}}")
    B = {(r["N"], r["flow"]): r for r in C["B"] if r["prec"] == "bf16"}
    rng("tLossB", [-100 * B[(n, "cross")]["dA"]["mean"] for n in (24, 38)] + [n3["bf16 66 0.0203 across"]["L16"]["L"]], "{:.1f}")
    rng("tRestB", [-100 * B[(n, "rest")]["dA"]["mean"] for n in (24, 38)] + [n3["bf16 66 0.0203 rest"]["L16"]["L"]])
    xc = [n3[f"bf16 {n} 0.01 across"] for n in (24, 38)]
    rng("tLossC", [r["L16"]["L"] for r in xc], "{:.1f}")
    rng("tMixFrac", [r["Lmix"]["L"] / r["L16"]["L"] for r in xc])
    rng("tShareC", [n6[f"bf16 {n} 0.01 across"]["share"] for n in (24, 38)])
    rng("tRatB", [B[(n, "cross")]["rm"] for n in (24, 38)] + [n6["bf16 66 0.0203 across"]["rm"]], "{:.1f}")
    rng("tRatC", [n6[f"bf16 {n} 0.01 across"]["rm"] for n in (24, 38)], "{:.1f}")
    assert all(r["pass"] for r in N["N3"] if r["L16"]["n"] and r["L16"]["z"] >= 3)
    m("tNtwoX", pm(N["N2"]["across"]["fit"], "{:+.2f}"))
    m("tNtwoR", pm(N["N2"]["rest"]["fit"], "{:+.2f}"))
    assert (N["N2"]["across"]["verdict"], N["N2"]["rest"]["verdict"]) == ("grows", "flat")
    n5 = {r["delta"]: r for r in N["N5"]}
    assert all(r["in"] for r in n5.values())
    m("tNfiveB", pm(n5[0.0203]))
    m("tNfiveC", pm(n5[0.01]))
    assert all(r["pass"] for r in N["N4"])
    m("tFpL", f"{max(r['L']['L'] for r in N['N4']):.2f}")
    G = J["G"]
    assert G["G1"] and G["G3"] and G["G2"] == "both"
    m("tSc", G["sc"])
    m("tSn", G["sn"])
    m("tUone", pm(J["U"]))
    L = J["L"]
    assert L["L1"]["verdict"] == "absent" and L["L2"] is None
    ls = [r[k] for r in L["L3"] for k in ("L16", "Lmix")]
    m("tLn", str(len(ls)))
    m("tLz", f"{max(abs(r['z']) for r in ls):.1f}")
    # the arm that diverged: decay times to the loss of every replica, and the double-precision companions lost
    ts, comp, reps = [], 0, None
    with gzip.open(os.path.join(ROOT, "results", "v17_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r["spec"]
            if s["blk"] == "N" and r["nf"][-1] == s["reps"]:
                ts.append(r["t"][-1] / r["T"])
                comp = max(comp, r["nf_b"][-1])
                reps = s["reps"]
                assert (s["nx"], s["ny"], round(2 - s["om"], 4), s.get("U0x"), s.get("U0y")) == (24, 24, 0.01, None, None)
    assert len(ts) == 2
    m("tDivT", f"{math.ceil(10 * max(ts)) / 10:.1f}")
    m("tDivComp", str(comp))
    m("tDivReps", str(reps))
    copyedit(C, n6)


def copyedit(C, n6):
    """Numbers that the v17 copy-edit asked to be generated rather than typed."""
    H = rj("v15_1_mass_mech.json")["H"]
    m("tEpsExp", f"{H['eps_exp'][0]:.2f}\\pm{H['eps_exp'][1]:.2f}")
    bits = sorted(int(b) for b in H["ef_p"])
    m("tEpsBits", f"{bits[0]}{DASH}{bits[-1]}")
    L4 = rj("v16.json")["L"]["verdicts"]["L4"]
    m("tNsPred", f"{L4['bf16']['pred']:.0f}{AND}{L4['fp16']['pred']:.0f}")
    Z = rj("v15_2.json")["Z"]["Z2"]["rows"]
    m("tZmax", str(max(r["N"] for r in Z if r["prec"] == "bf16" and r["acc"] == "pair")))
    m("tAccN", str(len(rj("v14V.json")["b"]["Vb1_theta"])))
    # FP16 at 2 - omega = 0.0203: fully 16-bit over mixed precision (v15.2 block B and the v17 arms of block N)
    import sys
    os.environ["V15_1_MASS"] = "1"
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import v15_1_analysis as A
    rm = [r["rm"] for r in C["B"] if r["prec"] == "fp16" and "rm" in r]
    rf = [r["rf"] for r in C["B"] if r["prec"] == "fp16" and "rf" in r]
    rm += [n6[f"fp16 38 0.0203 {fl}"]["rm"] for fl in ("across", "rest")]
    arms = {}
    with gzip.open(os.path.join(ROOT, "results", "v17_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r["spec"]
            if s["blk"] == "N" and s["prec"] == "fp16":
                arms[(bool(s.get("U0y")), bool(s.get("arith")))] = A.Arm(r).e_field
    rf += [arms[(fl, False)] / arms[(fl, True)] for fl in (True, False)]
    rng("tFpRm", rm)
    rng("tFpRf", rf)


def main():
    src = open(os.path.join(ROOT, "scripts", "v15_1_analysis.py"), encoding="utf-8").read()
    cf, kap = map(float, re.search(r"C_FIELD, KAPPA = ([0-9.]+), ([0-9.]+)", src).groups())
    m("tKap", kap)
    J = rj("v15_1_mass.json")
    A = J["A"]
    rows = A["rows"]
    # A5: the amplitude scatter at rest over Eq. (sd) with the constant kappa; order BF16 then FP16, N ascending
    rest = [x for p in ("bf16", "fp16") for x in sorted((x for x in rows if x["prec"] == p and x["flow"] == REST),
                                                         key=lambda x: x["N"])]
    sd = A["A5"]["sd"]
    assert len(sd) == len(rest) and not A["A5"]["pass"]
    bad = [(v, x) for v, x in zip(sd, rest) if not 0.8 <= v <= 1.6]
    m("tSdBand", "0.8" + DASH + "1.6")
    m("tSdBad", AND.join(f"{v:.2f}" for v, _ in bad))
    assert len({x["N"] for _, x in bad}) == 1
    m("tSdBadN", str(bad[0][1]["N"]))
    m("tSdBadR", str(bad[0][1]["reps"]))
    m("tSdIn", str(len(sd) - len(bad)))
    m("tSdN", str(len(sd)))
    # replica counts of the N x N arms (block A), by N
    reps = {}
    for x in rows:
        reps.setdefault(x["N"], set()).add(x["reps"])
    assert all(len(v) == 1 for v in reps.values())
    lst("tRepsNN", [reps[n].pop() for n in sorted(reps)])
    C = rj("v15_2_recheck.json")
    lst("tPairN", sorted({p["N"] for p in C["A"]["pairs"]}))
    # the field error at rest at the lower viscosity (block B) against the law with the fitted constant
    B = J["B"]["rows"]
    om_b = None
    with gzip.open(os.path.join(ROOT, "results", "v15_1_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)["spec"]
            if s["blk"] == "B":
                om_b = s["om"]
                break
    eps = {"bf16": 2.0**-8, "fp16": 2.0**-11}
    lv = [x["e_field"] / (cf * eps[x["prec"]] / math.sqrt(nu_of(om_b))) for x in B if x["flow"] == REST and x["U"] == 0.08]
    m("tCfTolB", max(max(lv), 1 / min(lv)))
    # a flow along x against rest, BF16, 2 - omega = 0.05: mode and field error factors of the fully 16-bit scheme
    r0 = {x["N"]: x for x in rows if x["prec"] == "bf16" and x["flow"] == REST}
    al = [x for x in rows if x["prec"] == "bf16" and x["flow"] == ALONG]
    rng("tAlongM", [x["e_mode"] / r0[x["N"]]["e_mode"] for x in al], "{:.1f}")
    rng("tAlongF", [x["e_field"] / r0[x["N"]]["e_field"] for x in al], "{:.1f}")
    # v16: RtN bias on 1 x N, the mass lag at the smaller cross-flow, replica counts
    V = rj("v16.json")
    R = V["R"]["rows"]
    d = {(r["prec"], r["N"]): abs(r["bias"]) for r in R}
    ns = sorted({r["N"] for r in R})
    m("tRNlo", str(ns[0]))
    m("tRNhi", str(ns[-1]))
    loc = [math.log(d[("fp16", b)] / d[("fp16", a)]) / math.log(b / a) for a, b in zip(ns, ns[1:])]
    rng("tRHloc", loc, "{:.1f}")
    rng("tRrat", [d[("fp16", n)] / d[("bf16", n)] for n in ns], "{:.3f}")
    mm = [r for r in V["M"]["rows"] if r["U0y"] == 0.02 and r["arm"] == "momentum"]
    m("tFlowLo", f"{min(r['U0y'] for r in V['M']['rows']):.2f}")
    m("tMslopeLo", AND.join(f"{r['slope']:.2f}" for r in sorted(mm, key=lambda r: r["N"])))
    rr = set()
    nmin = None
    with gzip.open(os.path.join(ROOT, "results", "v16_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)["spec"]
            if s["blk"] == "R":
                rr.add(s["reps"])
            if s["blk"] == "L":
                nmin = s["ny"] if nmin is None else min(nmin, s["ny"])
    assert len(rr) == 1
    m("tRtnStarts", str(rr.pop()))
    m("tNminLine", str(nmin))
    v17_results(C)

    out =["% generated by paper/scripts/v17_numbers.py; do not edit"]
    out += [f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in M.items()]
    with open(os.path.join(ROOT, "paper", "v17_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    json.dump(M, open(os.path.join(ROOT, "paper", "data", "v17_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k, val in M.items():
        print("\\v" + k, val)


if __name__ == "__main__":
    main()

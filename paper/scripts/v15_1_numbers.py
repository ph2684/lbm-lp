"""Numbers of the manuscript from the v15.1 records (registration: notes/v15.1-prereg.md), as macros \\vw...

    uv run --no-project python paper/scripts/v15_1_numbers.py
        -> paper/v15_1_numbers.tex, paper/data/v15_1_numbers.json

Sources: results/v15_1_mass.json, v15_1_mass_multi.json, v15_1_mass_mech.json (blocks A-H, the corrected arms with
the correction of mass and momentum; section 10 of the registration), results/v15_1_mass_cmp.json (that correction
against the one of the momentum alone), results/v15_1.json (the arms with the momentum alone),
results/v15_1_review_check.json and results/v14V.json (records of v15 recomputed), results/v15_1_runs.jsonl.gz (the
stored constant).  Ranges are full ranges.
"""
from __future__ import annotations

import gzip
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
D: dict[str, object] = {}
REST, CROSS, ALONG = [0.0, 0.0], [0.0, 0.08], [0.08, 0.0]
AND = r"\text{ and }"  # usable in text and in math
COMMA = r",\ "


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)
    D[name] = val if isinstance(val, str) else float(val)


def sg(x, n=2):
    """x to n significant digits, as printed."""
    if x == 0:
        return "0"
    d = n - 1 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, d):.{max(d, 0)}f}"


def rng(name, xs, f="{:.2f}"):
    xs = [float(x) for x in xs]
    fm = (lambda v: f.format(v)) if isinstance(f, str) else f
    a, b = fm(min(xs)), fm(max(xs))
    m(name, a if a == b else f"{a}\\text{{--}}{b}")
    D[name] = [min(xs), max(xs)]


def lst(name, xs, f=sg):
    s = [f(float(x)) for x in xs]
    m(name, COMMA.join(s[:-1]) + AND + s[-1])
    D[name] = [float(x) for x in xs]


def main():
    J = rj("v15_1_mass.json")
    J0 = rj("v15_1.json")  # the corrected arms with the momentum alone
    C = rj("v15_1_review_check.json")
    V = rj("v14V.json")
    A, B, Cc, Dd, E = J["A"], J["B"], J["C"], J["D"], J["E"]
    rows = A["rows"]

    def row(prec, n, flow):
        return next(x for x in rows if (x["prec"], x["N"], x["flow"]) == (prec, n, flow))

    ns_rest = sorted({x["N"] for x in rows if x["flow"] == REST})
    ns_flow = sorted({x["N"] for x in rows if x["flow"] == CROSS})
    lst("vwNlist", ns_rest, lambda v: f"{v:.0f}")
    lst("vwNflowList", ns_flow, lambda v: f"{v:.0f}")
    m("vwNflow", str(max(ns_flow)))
    m("vwNmin", str(min(ns_rest)))
    m("vwNmax", str(max(ns_rest)))
    m("vwNpair", str(A["A1"]["pooled"]["n"]))
    nu = (1 / (2 - max(x["delta"] for x in E["rows"])) - 0.5) / 3  # 2 - omega = 0.0501
    rng("vwRe", [0.08 * n / nu for n in ns_rest], lambda v: f"{round(v, -1):.0f}")

    # the stored constant fl(2 - omega) in BF16: shift of the viscosity
    sh = set()
    with gzip.open(os.path.join(ROOT, "results", "v15_1_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["spec"]["prec"] == "bf16":
                nu = lambda dl: (1 / (2 - dl) - 0.5) / 3  # noqa: E731
                sh.add(round(100 * abs(nu(r["sigma"]) / nu(r["spec"]["delta"]) - 1), 6))
    rng("vwNuShift", sh)

    # stability of the double-precision scheme, U k / (2 - omega)
    er = E["rows"]
    m("vwStabOk", max(x["s0"] for x in er if x["N"] == 24 and x["flow"] == REST and not x["unstable"]))
    m("vwStabBad", min(x["s0"] for x in er if x["N"] == 24 and x["flow"] == REST and x["unstable"]))
    fl = [x for x in er if x["N"] == 24 and x["flow"] != REST]
    assert not any(x["unstable"] for x in fl)
    m("vwStabFlow", max(x["s0"] for x in fl))

    # truncation error
    m("vwTrC", math.pi**2 / 3)
    tr = {(x["N"], tuple(x["flow"]), x["init"]): x for x in C["trunc"]}
    m("vwTrA", 100 * abs(tr[(24, (0.0, 0.0), "ce")]["dA"]))
    m("vwTrB", 100 * abs(tr[(38, (0.0, 0.0), "ce")]["dA"]))
    m("vwDefect", 100 * max(C["etr_N"]["0.08"]), "{:.1f}")

    # without the correction (v15 records), against k^2 / 12
    unc = [x for x in V["rows"] if x["part"] == "b" and not x["corr"]]
    for nm, prec in (("vwRuB", "bf16"), ("vwRuH", "fp16")):
        rng(nm, [x["e_ro"] / (math.pi**2 / 3 / x["N"] ** 2) for x in unc if x["prec"] == prec], sg)
    rng("vwDrange", [x["D_irb"] / (x["N"] ** 2 * 0.08**2) for x in V["c"]["rows"] if x["lamt"] == 0.0], "{:.1f}")

    # block A: the laws at rest
    ex = A["exponents"]
    for nm, key in (("vwPmB", "bf16|rest|mode"), ("vwPmH", "fp16|rest|mode"), ("vwPfB", "bf16|rest|field"),
                    ("vwPfH", "fp16|rest|field"), ("vwPcross", "bf16|cross|mode")):
        m(nm, f"{ex[key][0]:.2f}\\pm{ex[key][1]:.2f}")
        D[nm] = ex[key][:2]
    m("vwPfFlow", f"{ex['bf16|cross|field'][0]:.2f}" + AND + f"{ex['bf16|along|field'][0]:.2f}")
    m("vwPalong", f"{ex['bf16|along|mode'][0]:.2f}\\pm{ex['bf16|along|mode'][1]:.2f}")
    e0 = J0["A"]["exponents"]["bf16|cross|mode"]
    m("vwPcrossMom", f"{e0[0]:.2f}\\pm{e0[1]:.2f}")
    assert A["A6"]["pass"] and not J0["A"]["A6"]["pass"]
    rng("vwSdTol", A["A5"]["sd"])
    m("vwCf", 0.43)
    m("vwCfTol", max(max(A["A5"]["field"]), 1 / min(A["A5"]["field"])))
    for nm, prec, n in (("vwRcBlo", "bf16", min(ns_rest)), ("vwRcBhi", "bf16", max(ns_rest)),
                        ("vwRcHlo", "fp16", min(ns_rest)), ("vwRcHhi", "fp16", max(ns_rest))):
        x = row(prec, n, REST)
        m(nm, sg(x["e_mode"] / x["e_tr"]))
    for nm, key in (("vwNsB", "bf16|mode"), ("vwNsH", "fp16|mode"), ("vwNsfB", "bf16|field"), ("vwNsfH", "fp16|field")):
        m(nm, A["Nstar"][key], "{:.0f}")
    rng("vwFlowF", [x["e_field"] / row(x["prec"], x["N"], REST)["e_field"] for x in rows if x["flow"] != REST], "{:.1f}")
    lst("vwRcross", [row("bf16", n, CROSS)["e_mode"] / row("bf16", n, CROSS)["e_tr"] for n in ns_flow])
    lst("vwRalong", [row("bf16", n, ALONG)["e_mode"] / row("bf16", n, ALONG)["e_tr"] for n in ns_flow])

    # block A: the two arithmetics
    pm, pf = A["A1"]["pooled"], A["A2"]["pooled"]
    m("vwPoolM", pm["ratio"])
    m("vwPoolMci", f"{pm['lo']:.2f}\\text{{--}}{pm['hi']:.2f}")
    m("vwPoolF", pf["ratio"])
    m("vwPoolFci", f"{pf['lo']:.2f}\\text{{--}}{pf['hi']:.2f}")
    rng("vwPairM", [x["ratio_mode"] for x in rows if "ctl" in x and x.get("ratio_mode")])
    rng("vwPairF", [x["ratio_field"] for x in rows if "ctl" in x and x.get("ratio_field")])
    pn = A["A2"]["perN"]
    m("vwFa", pn[str(min(ns_flow))]["ratio"])
    m("vwFc", pn[str(max(ns_flow))]["ratio"])
    rng("vwFrange", [v["ratio"] for v in pn.values()], "{:.1f}")
    dz, own = A["A3"]["dz"], A["A3"]["own"]
    m("vwAzIn", str(sum(abs(z) <= 3 for z in dz)))
    m("vwAzN", str(len(dz)))
    m("vwAzMax", max(abs(z) for z in dz), "{:.1f}")
    m("vwAownOut", str(sum(abs(z) > 3 for z in own)))
    m("vwAownN", str(len(own)))
    assert not A["A3"]["pass"] and not A["A5"]["pass"] and A["A1"]["verdict"] == "equal" and A["A4"]["pass"]
    sd = A["A5"]["sd"]  # order: BF16 then FP16, N ascending
    assert [i for i, v in enumerate(sd) if not 0.8 <= v <= 1.6] == [3, 7] and all(0.8 <= v <= 1.25 for v in A["A5"]["field"])
    assert Dd["D2_pass"] and Cc["C3ii"] and not Cc["C3i"] and not Cc["C3iii"] and Cc["C4_pass"] and B["B1"] and B["B5"]

    # block B: the mean amplitude in BF16 at 2 - omega = 0.0203
    def brow(prec, n, U, flow):
        return next(x for x in B["rows"] if (x["prec"], x["N"], x["U"], x["flow"]) == (prec, n, U, flow))

    def pc(v):
        s = f"{-100 * v:.1f}"
        return "0.0" if s == "-0.0" else s

    for nm, n in (("vwDefA", 24), ("vwDefB", 38)):
        x = brow("bf16", n, 0.08, CROSS)
        m(nm, pc(x["irb"]["mean"]))
        m(nm + "c", pc(x["ctl"]["mean"]))
    m("vwDefH", B["qE"][0])
    m("vwDefU", B["qU"][0])
    m("vwDefS", B["qS"][0])

    # block D
    m("vwAccF", f"{min(x['rf'] for x in Dd['D2']):.2f}\\text{{--}}{max(x['rf'] for x in Dd['D2']):.2f}")
    m("vwAccM", f"{min(x['rm'] for x in Dd['D2']):.2f}\\text{{--}}{max(x['rm'] for x in Dd['D2']):.2f}")
    m("vwCorrF", next(x for x in Dd["D1"] if x["m"] == 1)["f"])

    # block C: round-to-nearest
    det = [x for x in Cc["C1"] if not x["corr"]]
    assert not any(x["stalled"] for x in det)
    m("vwDetN", str(len(det)))
    rng("vwDetRate", [x["rate"] for x in det])
    rng("vwDetQ", [x["q"] for x in Cc["C2"]])
    rng("vwRtnHz", [abs(x["zA"]) for x in C["rtn"] if x["prec"] == "fp16"], "{:.1f}")
    c3b = [x for x in Cc["C3"] if x["prec"] == "bf16"]
    c3h = [x for x in Cc["C3"] if x["prec"] == "fp16"]
    rng("vwRtnCB", [-100 * x["dA"]["mean"] for x in c3b], sg)
    rng("vwRtnCBm", [x["ratio"] for x in c3b], sg)
    rng("vwRtnCH", [-100 * x["dA"]["mean"] for x in c3h])
    rng("vwRtnCHz", [abs(x["dA"]["z"]) for x in c3h], "{:.1f}")
    rng("vwRtnCHm", [x["ratio"] for x in c3h], "{:.1f}")
    lag = lambda rs: [100 * abs(x["theta"]["mean"] / x["theta_unc"]) for x in rs if x["flow"] == CROSS]  # noqa: E731
    rng("vwLagB", lag(c3b), "{:.1f}")
    rng("vwLagH", lag(c3h), "{:.1f}")
    c4 = Cc["C4"]
    m("vwRtnPB", c4["bf16|rest, uncorrected"]["p"], "{:.1f}")
    m("vwRtnPH", c4["fp16|rest, uncorrected"]["p"], "{:.1f}")
    hr = c4["fp16|rest, uncorrected"]["dA"]
    m("vwRtnHa", -100 * hr["38"]["mean"], "{:.3f}")
    m("vwRtnHb", -100 * hr["66"]["mean"], "{:.3f}")
    m("vwSrHa", 100 * row("fp16", 38, REST)["dA"]["sd"], "{:.3f}")
    m("vwSrHb", 100 * row("fp16", 66, REST)["dA"]["sd"], "{:.3f}")
    bc = c4["bf16|cross-flow, corrected"]["dA"]
    lst("vwRtnBN", [-100 * bc[k]["mean"] for k in ("24", "38", "66")])

    # block F: several wavelengths per box
    fp = os.path.join(ROOT, "results", "v15_1_mass_multi.json")
    if os.path.exists(fp):
        F = json.load(open(fp, encoding="utf-8"))
        m("vwMultiRe", "1")
        rng("vwMultiC", F["f3"])
        rng("vwMultiF", F["f4"])
        rng("vwMultiM", F["f2"])
        rng("vwMultiLow", [100 * x["low"] for x in F["rows"] if x["m"] > 1], "{:.0f}")
        D["vwMultiVerdict"] = F["verdict"]

    # blocks G, H, M: the mean amplitude deficit and the total mass
    gp = os.path.join(ROOT, "results", "v15_1_mass_mech.json")
    if os.path.exists(gp):
        G = json.load(open(gp, encoding="utf-8"))
        P = json.load(open(os.path.join(ROOT, "results", "v15_1_post.json"), encoding="utf-8"))["mass"]
        g, hh = G["G"], G["H"]
        loss = lambda s: -100 * s["mean"]  # noqa: E731
        m("vwGall", loss(g["all"]))
        m("vwGfin", loss(g["fin"]))
        m("vwGctl", loss(g["ctl"]))
        m("vwGsum", loss(g["one"]["SUM"]["dA"]))
        rng("vwGoth", [loss(v["dA"]) for k, v in g["one"].items() if k != "SUM"])
        m("vwGsumF", g["sh_f"]["SUM"])
        m("vwGreps", "64")
        pmf = lambda v: f"{v[0]:.2f}\\pm{v[1]:.2f}"  # noqa: E731
        m("vwHeps", pmf(hh["eps_exp"]))
        m("vwHnu", pmf(hh["nu_exp"]))
        m("vwHU", pmf(hh["U_exp"]))
        m("vwHUo", pmf(hh["U0_exp"]))
        m("vwHctl", loss(hh["ctl7"]))
        m("vwHseven", loss(hh["p"]["7"]), "{:.1f}")
        dl = sorted(hh["delta"], key=float)
        m("vwHdelLo", float(dl[0]), "{:.3f}")
        m("vwHdelHi", float(dl[-1]), "{:.3f}")
        m("vwHlo", loss(hh["delta"][dl[-1]]))
        m("vwHhi", loss(hh["delta"][dl[0]]), "{:.1f}")
        m("vwHcollIn", str(hh["collapse"][0]))
        m("vwHcollN", str(hh["collapse"][1]))
        m("vwMassN", str(P["n"]))
        m("vwMassSlope", f"{P['slope'][0]:.2f}\\text{{--}}{P['slope'][1]:.2f}")
        m("vwMassCorr", f"{P['corr'][0]:.2f}\\text{{--}}{P['corr'][1]:.2f}")
        K = rj("v15_1_mass_cmp.json")
        rng("vwMassTh", K["N1"])
        m("vwMassArms", str(len(K["N1"])))
        m("vwMassNoM", K["N2"]["mode"]["ratio"])
        m("vwMassNoF", K["N2"]["field"]["ratio"])
        D["vwMassVerdict"] = K["verdict"]
        D["vwMechVerdict"] = G["verdict"]
        v = G["verdict"]
        assert v["H1"] and v["H2"] and not v["H3"] and not v["H4"] and v["G1"] and v["G2"] and v["G5"], v
        assert all(K["verdict"].values()), K["verdict"]

    out = ["% generated by paper/scripts/v15_1_numbers.py; do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{{val}}}" for k, val in M.items()]
    with open(os.path.join(ROOT, "paper", "v15_1_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    json.dump(D, open(os.path.join(ROOT, "paper", "data", "v15_1_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k, val in M.items():
        print(k, val)


if __name__ == "__main__":
    main()

"""Numbers of the v19 manuscript from existing records, as macros \\vq...

    uv run --no-project --with numpy python paper/scripts/v19_numbers.py   -> paper/v19_numbers.tex, paper/data/v19_numbers.json

The mean loss is recomputed per replica with the signed real part of the relative deviation of the wave amplitude,
Re[(c - c_ref)/c_ref] = (1 + dA) cos(theta) - 1 for the shear wave (dA = |c|/|c_ref| - 1, theta the phase difference),
and ((1 + dA)^2 + 1 - em2)/2 - 1 for the Taylor-Green mode (em2 = |c - c_ref|^2/|c_ref|^2), free of the bias
<theta^2>/2 of the modulus.  Sources: results/v15_1_runs.jsonl.gz with the correction of mass and momentum (blocks A,
B; as scripts/v15_2_recheck.py), v17_runs.jsonl.gz (blocks N, L), v18_runs.jsonl.gz, v15_2.json (blocks Q, S),
v15_2_recheck.json (pooled field factor), sr_law_wp2.json (test T6 of Eq. (sr)), v14_diag_tables.md (block A', the
stability bound of the double-precision scheme).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
M: dict[str, str] = {}
DASH = r"\text{--}"
NU = lambda d: (1 / (2 - d) - 0.5) / 3  # noqa: E731


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def rl(name):
    with gzip.open(os.path.join(ROOT, "results", name), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)


def rng(name, xs, f="{:.2f}"):
    lo, hi = f.format(min(xs)), f.format(max(xs))
    m(name, lo if lo == hi else lo + DASH + hi)


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def stat(x):
    x = x[np.isfinite(x)]
    return {"n": len(x), "L": float(-100 * x.mean()), "se": float(100 * x.std(ddof=1) / math.sqrt(len(x)))}


def shear(r):
    """(real-part, modulus) per replica at the last record."""
    da, th = arr(r["dA"][-1]), arr(r["theta"][-1])
    return (1 + da) * np.cos(th) - 1, da


def pool(sts):
    w = np.array([1 / s["se"] ** 2 for s in sts])
    x = np.array([s["L"] for s in sts])
    return {"L": float((w * x).sum() / w.sum()), "se": float(1 / math.sqrt(w.sum()))}


def flw(s):
    return "across" if s.get("U0y") else "along" if s.get("U0x") else "rest"


def arms():
    """{(blk, prec, N, delta, flow, mix): (real-part stat, modulus stat)} on N x N nodes at U = 0.08, and block L."""
    import v15_1_analysis as A
    out = {}
    for r in A.load("runs", mass=True):
        a = A.Arm(r)
        if (a.blk in ("A", "B") and a.coll == "irb" and a.rnd == "sr" and a.corr and a.U == 0.08 and a.nx == a.N
                and not a.s.get("qacc")):
            k = (a.blk, a.prec, a.N, round(2 - a.s["om"], 4), flw(a.s), a.arith == "fp32")
            assert k not in out, k
            x, y = shear(r)
            out[k] = (stat(x), stat(y))
    L = {}
    for r in rl("v17_runs.jsonl.gz"):
        s = r["spec"]
        x, y = shear(r)
        k = (s["blk"], s["prec"], s["ny"], round(s["delta"], 4), flw(s), bool(s.get("arith")))
        if s["blk"] == "N" and s["U"] == 0.08 and np.isfinite(x).sum() > 1:
            out[k] = (stat(x), stat(y))
        if s["blk"] == "L":
            L.setdefault(k, ([], []))
            L[k][0].append(x)
            L[k][1].append(y)
    L = {k: (stat(np.concatenate(v[0])), stat(np.concatenate(v[1]))) for k, v in L.items()}
    return out, L


def main():
    D, L = arms()
    # the two estimators on N x N nodes: largest difference over every arm
    m("qEstD", max(abs(a["L"] - b["L"]) for a, b in D.values()))
    # 1 x N: the pooled mean of the twelve arm means of v17 block L, both estimators, and the largest |z| per arm
    pl = pool([v[0] for v in L.values()])
    pm_ = pool([v[1] for v in L.values()])
    assert len(L) == 12
    m("qLinRe", f"{pl['L']:+.2f}\\pm{pl['se']:.2f}")
    m("qLinReZ", abs(pl["L"] / pl["se"]), "{:.1f}")
    m("qLinMod", f"{pm_['L']:+.2f}\\pm{pm_['se']:.2f}")
    m("qLinModZ", abs(pm_["L"] / pm_["se"]), "{:.1f}")
    m("qLz", max(abs(v[0]["L"] / v[0]["se"]) for v in L.values()), "{:.1f}")
    # BF16 at 2 - omega = 0.050 (block A), fully 16-bit, pooled over N and flows
    a50 = pool([v[0] for k, v in D.items() if k[0] == "A" and k[1] == "bf16" and not k[5]])
    m("qLA", f"{a50['L']:.2f}\\pm{a50['se']:.2f}")
    m("qLAz", a50["L"] / a50["se"], "{:.1f}")
    # the share of the mixed-precision scheme over the resolved BF16 conditions (fully 16-bit z >= 3)
    fr = []
    for k, (x, _) in D.items():
        if k[1] == "bf16" and not k[5] and x["L"] / x["se"] >= 3:
            c = D.get(k[:5] + (True,))
            if c:
                fr.append(c[0]["L"] / x["L"])
    m("qMixMax", max(fr))
    m("qMixN", str(len(fr)))
    # FP16 on 38 x 38 at 0.0203 with the flow across, and the BF16 value there times 2^-6 (second order in the unit roundoff)
    f38 = D[("N", "fp16", 38, 0.0203, "across", False)][0]
    b38 = D[("B", "bf16", 38, 0.0203, "across", False)][0]
    m("qFpL", f"{f38['L']:.3f}\\pm{f38['se']:.3f}")
    m("qFpPred", b38["L"] / 64, "{:.3f}")
    # along x at 0.050 (v15.2 block S pooled with v15.1 A): the loss per N and its exponent
    S = rj("v15_2.json")["S"]["along x|16"]
    rng("qAlong", [-100 * p[1]["mean"] for p in S["pts"]])
    m("qAlongP", f"{S['p']:.1f}")
    m("qAlongPi", f"{S['lo']:.1f}" + DASH + f"{S['hi']:.1f}")
    m("qAlongN", f"{S['pts'][0][0]}" + DASH + f"{S['pts'][-1][0]}")
    # block Q: the loss against the squared field error, synthetic noise; the mixed-precision share at its condition
    Q = rj("v15_2.json")["Q"]
    assert Q["Q1"] == "stands"
    m("qQK", Q["K"])
    rng("qQR", Q["RQ"])
    B = {(r["prec"], r["N"], r["flow"]): r for r in rj("v15_2_recheck.json")["B"]}
    q = B[("bf16", 24, "cross")]
    m("qQmix", D[("B", "bf16", 24, 0.0203, "across", True)][0]["L"] / D[("B", "bf16", 24, 0.0203, "across", False)][0]["L"])
    m("qQpred", 1 / q["rf"] ** 2)
    # the Taylor-Green vortex: BF16 pooled over N, both schemes
    tg = {}
    for r in rl("v18_runs.jsonl.gz"):
        s = r["spec"]
        da, em2 = arr(r["dA"][-1]), arr(r["em2"][-1])
        tg[(s["prec"], s["ny"], bool(s.get("arith")))] = stat(((1 + da) ** 2 + 1 - em2) / 2 - 1)
    for mix, k in ((False, "16"), (True, "mix")):
        p = pool([v for kk, v in tg.items() if kk[0] == "bf16" and kk[2] == mix])
        m(f"qTg{'Mix' if mix else 'Sixteen'}", f"{p['L']:.2f}\\pm{p['se']:.2f}")
        if not mix:
            m("qTgZ", p["L"] / p["se"], "{:.1f}")
    # the seed-only energy outside the mode at one decay time against the field error of the runs (v18)
    rat = []
    for r in rl("v18_runs.jsonl.gz"):
        s1 = np.nanmean(arr(r["sef2"][-1]) * arr(r["sout"][-1]))
        rat.append(s1 / np.nanmean(arr(r["ef2"][-1])))
    e = math.floor(math.log10(max(rat)))
    m("qTgSeed", f"{math.ceil(max(rat) / 10**e)}\\times10^{{{e}}}")
    # Eq. (sr): the standard-deviation ratio in BF16 at omega >= 1.9
    T6 = rj("sr_law_wp2.json")["T6"]["by_omega"]
    rng("qTsixB", [v["gm"] for k, v in T6.items() if k.startswith("bf16") and float(k.split("|")[1]) >= 1.9])
    # the pooled field factor with random effects, Q, and the ratio per N on the shear wave (v15.2 recheck, block A)
    A = rj("v15_2_recheck.json")["A"]
    fe = A["all"]["field"]
    m("qFre", fe["re"][0])
    m("qFreI", f"{fe['re'][1]:.2f}" + DASH + f"{fe['re'][2]:.2f}")
    m("qFQ", fe["Q"], "{:.0f}")
    m("qFsTop", A["N24"]["field"]["fe"][0])
    m("qFsBot", A["N66"]["field"]["fe"][0])
    tgf = {(r["prec"], r["N"]): r["rf"] for r in rj("v18.json")["pairs"]}
    rng("qFtTop", [tgf[(p, 24)] for p in ("bf16", "fp16")])
    rng("qFtBot", [tgf[(p, 66)] for p in ("bf16", "fp16")])
    # the Reynolds number U N / nu over every N x N condition used (shear wave)
    re_ = [0.08 * k[2] / NU(k[3]) for k in D if k[0] in ("A", "B", "N")]
    m("qRe", f"{round(min(re_), -1):.0f}" + DASH + f"{round(max(re_), -1):.0f}")
    # the stability bound of the double-precision scheme at rest (v14 block A', BGK at 2 - omega = 0.002)
    t = open(os.path.join(ROOT, "results", "v14_diag_tables.md"), encoding="utf-8").read()
    row = re.search(r"\| bgk \| 2e-03 \| ([0-9., ]+) \| ([0-9., ]+) \|", t)
    m("qBdel", "0.002")
    assert "| bgk | 2e-03 |" in t
    m("qBlo", f"{max(map(float, row.group(1).split(','))):.2f}")
    m("qBhi", f"{min(map(float, row.group(2).split(','))):.2f}")
    m("qUkd", 0.08 * 2 * math.pi / 24 / 0.01)
    # the share of the squared mode error of the denominator D of block G (relative s.e.)
    G = rj("v17.json")["G"]["D"]
    m("qDrel", 100 * G["se"] / G["L"], "{:.0f}")

    # v19 stability controls: every quoted condition stable, the reference unstable
    V = rj("v19.json")
    ref = [r for r in V["rows"] if (r["prec"], r["N"], r["delta"], r["flow"]) == ("bf16", 24, 0.01, "rest")]
    q = [r for r in V["rows"] if r not in ref]
    assert not V["void"] and not ref[0]["stable"] and all(r["stable"] for r in q)
    m("qStabN", str(len(q)))
    m("qStabMax", max(r["ukd"] for r in q))
    # BF16 at rest at 2 - omega = 0.050 (v15.1 block A): field error over the truncation error, both schemes
    rows = [x for x in rj("v15_1_mass.json")["A"]["rows"] if x["prec"] == "bf16" and x["flow"] == [0.0, 0.0]]
    rng("qRfRestS", [x["e_field"] / x["e_tr"] for x in rows], "{:.1f}")
    rng("qRfRestM", [x["ctl"]["e_field"] / x["e_tr"] for x in rows if x.get("ctl")], "{:.1f}")
    m("qRfRestMN", str(max(x["N"] for x in rows if x.get("ctl"))))
    # BF16 at 0.050 at rest and with the flow across, fully 16-bit: no single arm resolved, and the pool
    ra = [v[0] for k, v in D.items() if k[0] == "A" and k[1] == "bf16" and k[4] in ("rest", "across") and not k[5]]
    assert all(abs(x["L"] / x["se"]) < 3 for x in ra)
    pr = pool(ra)
    m("qLRA", f"{pr['L']:.2f}\\pm{pr['se']:.2f}")
    m("qLRAz", pr["L"] / pr["se"], "{:.1f}")
    # along x at 0.050 (v15.2 block S): every N resolved singly
    assert all(-p[1]["mean"] / p[1]["se"] >= 3 for p in S["pts"])
    out = ["% generated by paper/scripts/v19_numbers.py; do not edit"]
    out += [f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in M.items()]
    with open(os.path.join(ROOT, "paper", "v19_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    json.dump(M, open(os.path.join(ROOT, "paper", "data", "v19_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k, val in M.items():
        print("\\v" + k, val)


if __name__ == "__main__":
    main()

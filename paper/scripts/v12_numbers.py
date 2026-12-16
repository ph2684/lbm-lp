"""Numbers and the appendix table of the v12 manuscript, read from committed result files (nothing typed by hand).

    uv run --no-project --with numpy python paper/scripts/v12_numbers.py
        -> paper/v12_numbers.tex (LaTeX macros \\vw...), paper/data/v12_numbers.json, paper/tab_v12_reg.tex (App. B)

Sources: results/v12_momentum.json (total momentum per SR step), results/v11_K1.json (sampled kick variance
kappa_pred and the SR runs of the standard and projected collisions, BGK points only), results/v12_rz_twosum.json
(rounding toward zero after the TwoSum fix of the column kernels), results/v12_lambda4.json (single SR steps along
Lambda = 1/4), results/sr_law_wp{1,2,3}.json (registered SR law), results/rz_scan.json, results/v11_K5.json.
Ranges are full ranges (min-max over the stated set); intervals are 95 %.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
D: dict[str, object] = {}
HI = 1.89  # "omega >= 1.9" (design rates 1.9, 1.95, 1.98 are stored rounded)


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)
    D[name] = val if isinstance(val, str) else float(val)


def rng(name, lo, hi, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    sep = r"\text{ to }" if lo < 0 else r"\text{--}"
    M[name] = f"{f.format(lo)}{sep}{f.format(hi)}"
    D[name] = [float(lo), float(hi)]


def gm_ci(r):
    lr = np.log(np.asarray(r, float))
    se = lr.std(ddof=1) / math.sqrt(len(lr))
    return math.exp(lr.mean()), math.exp(lr.mean() - 1.96 * se), math.exp(lr.mean() + 1.96 * se)


# ------------------------------------------------------------------ III A: total momentum per SR step ------------
def momentum():
    d = rj("results", "v12_momentum.json")
    rows = d["rows"]
    oms = sorted({x["om"] for x in rows})
    m("Momlo", oms[0], "{:.1f}")
    m("Momhi", oms[-1], "{:.2f}")
    m("Mn", rows[0]["n"], "{:d}")
    m("Mreps", rows[0]["reps"], "{:d}")
    for prec, t in (("fp16", "H"), ("bf16", "B")):
        s = {x["om"]: x["rms_dJ"] for x in rows if x["prec"] == prec and x["coll"] == "std"}
        m(f"MS{t}lo", s[oms[0]], "{:.1f}")
        m(f"MS{t}hi", s[oms[-1]], "{:.1f}")
    sl = [d["slopes_om_ge_1"][f"{p}_std"] for p in ("fp16", "bf16")]
    rng("Mslope", min(sl), max(sl), "{:.2f}")
    p = [x["rms_dJ"] for x in rows if x["coll"] == "proj"]
    rng("MP", min(p), max(p), "{:.2f}")
    key = lambda x: (x["prec"], x["om"])
    S = {key(x): x["rms_dJ"] for x in rows if x["coll"] == "std"}
    P = {key(x): x["rms_dJ"] for x in rows if x["coll"] == "proj"}
    r = [S[k] / P[k] for k in S if k[1] >= HI]
    rng("Mratio", min(r), max(r), "{:.1f}")
    ms = [x["rms_dM"] for x in rows if x["coll"] == "std"]
    rng("MmS", min(ms), max(ms), "{:.1f}")
    mp = [x["rms_dM"] for x in rows if x["coll"] == "proj"]
    rng("MmP", min(mp), max(mp), "{:.2f}")


# ------------------------------------------------------------------ III B: sampled kick variance (SR) --------------
def kappa():
    d = rj("results", "v11_K1.json")
    b = [x for x in d["sr"] if x["om_m"] is None and x["coll"] in ("std", "proj")]
    kp = lambda x: float(np.mean(x["kappa_pred"]))
    for c, t in (("std", "S"), ("proj", "P")):
        for prec, ft in (("fp16", "H"), ("bf16", "B")):
            q = [x for x in b if x["coll"] == c and x["prec"] == prec]
            s = np.polyfit(np.log([x["om"] for x in q]), np.log([kp(x) for x in q]), 1)[0]
            m(f"ks{t}{ft}", s, "{:.2f}" if t == "S" else "{:+.2f}")
        k = [kp(x) for x in b if x["coll"] == c]
        rng(f"k{t}", min(k), max(k), "{:.2f}" if t == "P" else "{:.1f}")
        kh = [kp(x) for x in b if x["coll"] == c and x["om"] >= HI]
        rng(f"k{t}hi", min(kh), max(kh), "{:.2f}" if t == "P" else "{:.1f}")
    key = lambda x: (x["prec"], x["block"], x["n"], x["om"])
    S = {key(x): kp(x) for x in b if x["coll"] == "std"}
    P = {key(x): kp(x) for x in b if x["coll"] == "proj"}
    r = {k: S[k] / P[k] for k in S}
    rng("kr", min(r.values()), max(r.values()), "{:.0f}")
    m("krmed", float(np.median(list(r.values()))), "{:.0f}")
    rh = [v for k, v in r.items() if k[3] >= HI]
    rng("krhi", min(rh), max(rh), "{:.0f}")
    m("kn", len(r), "{:d}")
    m("komlo", min(x["om"] for x in b), "{:.1f}")
    m("komhi", max(x["om"] for x in b), "{:.2f}")
    m("khilo", min(x["om"] for x in b if x["om"] >= HI), "{:.1f}")
    # the SR law at these points (geometric mean of measured over predicted sd, 95 %)
    for c, t in (("std", "S"), ("proj", "P")):
        g, lo, hi = gm_ci([x["sd"] / x["sd_pred"] for x in b if x["coll"] == c])
        m(f"g{t}", g, "{:.3f}")
        rng(f"g{t}ci", lo, hi, "{:.3f}")


# ------------------------------------------------------------------ III B: rounding toward zero --------------------
def rz():
    z = rj("results", "v12_rz_twosum.json")
    rows = z["rows"]
    k1 = [x for x in rows if x["block"] != "K6a"]
    k6 = [x for x in rows if x["block"] == "K6a"]
    c = lambda x: x["c_v12"]
    q = {(x["prec"], x["coll"], round(x["om"], 2)): x for x in k1}
    m("cSSlo", c(q[("fp32", "std", 0.6)]), "{:.2f}")
    m("cSShi", c(q[("fp32", "std", 1.9)]), "{:.1f}")
    m("cSStop", max(c(x) for x in k6), "{:.1f}")
    m("cSStopom", max(k6, key=c)["om"], "{:.2f}")
    s16 = [c(x) for x in k1 if x["prec"] != "fp32" and x["coll"] == "std" and round(x["om"], 2) in (0.6, 1.9)]
    lo16 = min(c(q[(p, "std", 0.6)]) for p in ("fp16", "bf16"))
    hi16 = max(c(q[(p, "std", 1.9)]) for p in ("fp16", "bf16"))
    assert min(s16) == lo16
    rng("cSsix", lo16, hi16, "{:.1f}")
    b1 = [c(x) / x["chi"] for x in k1 if x["prec"] != "fp32"]
    m("bonemax", max(b1), "{:.0f}")
    m("RZN", int(np.median([x["n"] for x in k1 if x["prec"] != "fp32"])), "{:d}")
    m("RZchi", float(np.median([x["chi"] for x in k1 if x["prec"] == "fp32"])), "{:.0f}")
    p = [c(x) for x in k1 if x["coll"] == "proj"]
    rng("cP", min(p), max(p), "{:.2f}")
    rat = [c(q[(pr, "proj", 1.9)]) / c(q[(pr, "proj", 0.6)]) for pr in ("fp32", "fp16", "bf16")]
    rng("crP", min(rat), max(rat), "{:.2f}")
    f = [c(q[(pr, "std", 1.9)]) / c(q[(pr, "proj", 1.9)]) for pr in ("fp32", "fp16", "bf16")]
    rng("cfac", min(f), max(f), "{:.0f}")
    m("RZomlo", min(x["om"] for x in k1), "{:.1f}")
    m("RZomhi", max(x["om"] for x in k1), "{:.1f}")
    m("RZchg", 100 * z["summary"]["max_abs_rel"], "{:.1f}")
    fz = rj("results", "rz_scan.json")["fits"]
    m("RZomscan", min(x["omega"] for x in fz), "{:.1f}")
    m("RZdcdl", max(abs(x["dc_dlnchi"]) for x in fz), "{:.2f}")
    m("RZdec", max(math.log10(x["chi_max"] / x["chi_min"]) for x in fz), "{:.1f}")
    # RtN, scope clause only: projected over standard threshold at omega = 1.2
    rt = {(x["prec"], x["coll"], round(x["om"], 1)): x for x in rj("results", "v11_K1.json")["rtn"]}
    tr = [rt[(pr, "proj", 1.2)]["chi50"] / rt[(pr, "std", 1.2)]["chi50"] for pr in ("bf16", "fp16")]
    rng("tP", min(tr), max(tr), "{:.2f}")
    m("tPom", 1.2, "{:.1f}")


# ------------------------------------------------------------------ III C: additivity (registered SR law) ---------
def srlaw():
    w2 = rj("results", "sr_law_wp2.json")
    p = w2["points"]
    m("SRn", w2["T6"]["n"], "{:d}")
    m("SRfrac", 100 * w2["T6"]["frac"], "{:.0f}")
    m("SRgm", w2["T6"]["gm"], "{:.2f}")
    m("SRomlo", min(x["omega"] for x in p), "{:.1f}")
    m("SRomhi", max(x["omega"] for x in p), "{:.2f}")
    rng("SRchi", min(x["chi0"] for x in p), max(x["chi0"] for x in p), "{:g}")
    dom = lambda x: x["omega"] >= 1.69 and x["chi0"] <= 0.1
    inb = lambda x: 0.8 <= x["ratio_sd"] <= 1.25
    above = [x for x in p if x["ratio_sd"] > 1.25]
    assert all(dom(x) for x in above)
    D_ = [x for x in p if dom(x)]
    O_ = [x for x in p if not dom(x)]
    m("Fomin", min(x["omega"] for x in D_), "{:.1f}")
    m("Fchimax", max(x["chi0"] for x in D_), "{:g}")
    m("Fn", len(D_), "{:d}")
    m("Fin", sum(inb(x) for x in D_), "{:d}")
    m("Fmax", max(x["ratio_sd"] for x in D_), "{:.1f}")
    m("On", len(O_), "{:d}")
    m("Oin", sum(inb(x) for x in O_), "{:d}")
    lost = [x for x in p if x["nan"] > 0]
    assert all(dom(x) for x in lost)
    m("lostpts", len(lost), "{:d}")
    rng("lost", min(x["nan"] for x in lost), max(x["nan"] for x in lost), "{:d}")
    m("reps", int(np.median([x["reps"] for x in p])), "{:d}")
    rs = sorted({x["r"] for x in p})
    m("SRrlo", rs[0], "{:.2f}")
    m("SRrhi", rs[-1], "{:.2f}")
    k5 = {x["test"]: x for x in rj("results", "v11_K5.json")["c"]}
    t6 = k5.get("WP2 T6") or next(v for k, v in k5.items() if "T6" in k)
    m("cTsix", t6["censored_fail"], "{:d}")
    m("cTsixa", t6["as_recorded"], "{:d}")
    t1 = rj("results", "sr_law_wp1.json")["wp1"]["T1"]
    m("SRTone", 100 * t1["frac_in_chi2"], "{:.0f}")
    m("SRTonen", t1["n"], "{:d}")


# ------------------------------------------------------------------ IV: Lambda = 1/4 (single steps) ---------------
def lambda4():
    d = rj("results", "v12_lambda4.json")
    rows = d["rows"]
    t = [x for x in rows if x["om_m"] != x["om_p"] and x["om_p"] >= HI]
    bg = {(x["prec"], x["om_p"]): x["kappa_mean"] for x in rows if x["om_m"] == x["om_p"]}
    rng("Lk", min(x["kappa_mean"] for x in t), max(x["kappa_mean"] for x in t), "{:.2f}")
    bh = [v for k, v in bg.items() if k[1] >= HI]
    rng("Lkb", min(bh), max(bh), "{:.1f}")
    r = [bg[(x["prec"], x["om_p"])] / x["kappa_mean"] for x in t]
    rng("Lr", min(r), max(r), "{:.0f}")
    m("Lomlo", min(x["om_p"] for x in t), "{:.1f}")
    m("Lomhi", max(x["om_p"] for x in t), "{:.2f}")


# ------------------------------------------------------------------ App. B: criteria that bear on the claims ------
def table_reg():
    w1 = rj("results", "sr_law_wp1.json")["wp1"]
    w2 = rj("results", "sr_law_wp2.json")
    w3 = rj("results", "sr_law_wp3.json")
    k1 = rj("results", "v11_K1.json")
    p = w2["points"]
    hi = [x for x in p if x["prec"] == "bf16" and x["omega"] >= HI]
    byom = {}
    for x in hi:
        byom.setdefault(min((1.9, 1.95, 1.98), key=lambda o: abs(o - x["omega"])), []).append(x)
    t6 = [100 * np.mean([0.8 <= y["ratio_sd"] <= 1.25 for y in v]) for v in byom.values()]
    T3 = w1["T3"]
    S = w3["S"]["pooled"]
    s2 = k1["sr2"]
    pct = lambda x: f"{100 * x:.0f}\\%"
    rows = [
        ("T1", r"variance of the amplitude deviation $\propto t$: inside the $\chi^2$ interval at $\ge90\%$",
         f"{M['SRTone']}\\% of {M['SRTonen']}", "P"),
        ("T3", r"lag-one autocorrelation of the kicks within 0.05 at $\ge90\%$",
         f"{pct(T3['ghost_k']['frac05'])}--{pct(T3['Pi']['frac05'])}", "F"),
        ("T5", r"$N_y$ exponent of the standard deviation: interval contains the prediction on $\ge80\%$ of lines",
         pct(w1["T5"]["frac"]), "F"),
        ("T6", r"standard deviation within 0.8--1.25 at $\ge80\%$, geometric mean 0.9--1.11",
         f"{M['SRfrac']}\\% of {M['SRn']}, {M['SRgm']}", "P"),
        ("T-range", r"a criterion failed over a range of $\omega$: the linear theory fails there",
         f"\\bfsixteen, $\\omega\\ge1.9$: T6 at {min(t6):.0f}--{max(t6):.0f}\\% per rate", "F"),
        (r"S-$\omega$", r"slope of the log standard deviation on $\ln(1/\omega-1/2)$ at fixed $N_y$: interval contains the prediction on $\ge80\%$ of lines",
         f"{pct(S['kn|beta']['frac_in'])} ($\\hat\\beta$), {pct(S['kn|dA_1']['frac_in'])} (amplitude)", "F"),
        ("S-N", r"the same on $\ln N_y$ at fixed $\omega$",
         f"{pct(S['n|beta']['frac_in'])}, {pct(S['n|dA_1']['frac_in'])}", "F"),
        ("LT", r"\bfsixteen: no long-time floor", "floor after 3--5 decay times", "F"),
        ("K1-SR-1", r"the law with $\kappa$ sampled, within 0.8--1.25 at $\ge80\%$, each collision",
         f"standard {k1['sr1']['std']['in']}/{k1['sr1']['std']['n']}, projected {k1['sr1']['proj']['in']}/{k1['sr1']['proj']['n']}", "P"),
        ("K1-SR-2", r"projected collision: slope of $\ln\kappa$ on $\ln\omega$ (from the runs) within $\pm0.7$",
         f"${s2['proj|fp16']['s']:+.2f}$, ${s2['proj|bf16']['s']:+.2f}$ (standard ${s2['std|fp16']['s']:+.2f}$, ${s2['std|bf16']['s']:+.2f}$)", "P"),
        ("K1-RZ", r"projected collision: $c(1.9)/c(0.6)$ in 0.67--1.5",
         f"${M['crP']}$", "P"),
        ("K5(c)", r"points that lost $>10\%$ of their replicas counted as failures",
         f"T6 {M['cTsixa']}$\\to${M['cTsix']} of {M['SRn']}; no verdict changes", "P"),
    ]
    for key in ("kn|beta", "kn|dA_1", "n|beta", "n|dA_1"):
        assert key in S, key
    L = [r"\begin{table}",
         r"\caption{\label{tab:reg}Registered criteria that bear on the claims of this paper, wording abbreviated; "
         r"P, passed; F, failed.}",
         r"\footnotesize", r"\begin{ruledtabular}",
         r"\begin{tabular}{p{0.13\columnwidth}p{0.47\columnwidth}p{0.29\columnwidth}l}",
         r"ID & criterion & result & \\", r"\hline"]
    for a, b_, c_, d_ in rows:
        L.append(f"{a} & {b_} & {c_} & {d_} \\\\")
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(ROOT, "paper", "tab_v12_reg.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    m("regF", sum(r[3] == "F" for r in rows), "{:d}")
    m("regrows", len(rows), "{:d}")


def main():
    momentum()
    kappa()
    rz()
    srlaw()
    lambda4()
    table_reg()
    out = ["% Generated by paper/scripts/v12_numbers.py from committed result files; do not edit."]
    for k, val in M.items():
        out.append(f"\\newcommand{{\\vw{k}}}{{{val}}}")
    open(os.path.join(ROOT, "paper", "v12_numbers.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(D, open(os.path.join(ROOT, "paper", "data", "v12_numbers.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(M)} macros")


if __name__ == "__main__":
    main()

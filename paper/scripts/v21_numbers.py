"""v21: the cited numbers recomputed from the projected-collision records of v21b, as \\renewcommand of the macros that
paper/v21_pending.tex shows as TBD.

    uv run --no-project --with numpy python paper/scripts/v21_numbers.py
        -> paper/v21_numbers.tex, paper/data/v21_numbers.json, results/v21_text_verdicts.md

Source: results/v21b_runs.jsonl.gz (notes/v21b-prereg.md).  Every macro is computed with the estimator and the
formatting of the script that generated it before (named at each block), applied to the v21b cells that replace the
older ones (notes/v21b-prereg.md sections 3 and 11.10).  A macro is written only when every cell it needs is among the
records; the others stay TBD, and the json lists them with the stage that supplies them.  Read after v21_pending.tex
(``\\InputIfFileExists{v21_numbers}{}{}``), so that each line here replaces the TBD of the same macro.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import v15_1_analysis as A  # noqa: E402
from v15_2_analysis import re_pool  # noqa: E402

M: dict[str, str] = {}
SRC: dict[str, str] = {}
WAIT: dict[str, str] = {}
VERD: dict[str, dict] = {}  # verdicts of registered tests on printed values, which only main.tex stated before
DASH = r"\text{--}"
AND = r"\text{ and }"
OA, OB, OC = 1.9498533, 1.9796908, 1.99  # omega of 2 - omega = 0.0501, 0.0203, 0.01 (v15_1_runs, v17_runs)
REST, CROSS, ALONG = A.REST, A.CROSS, A.ALONG
NEW = {"vyRtnNNb", "vyRtnNNh", "vuRfpRat", "vpLacrRes", "vvPoolMlo", "vvPoolMhi", "vqFmean", "vqFlo", "vqFhi", "vqFbf", "vqFfp",
       "vqFsLast", "vvPoolMrec", "vvPoolMbfrec", "vvPoolMfprec", "vqFrec", "vqFbfrec", "vqFfprec",
       "vqFrecNa", "vqFrecNb", "vqFrecNc", "vqFrecNd", "vvPoolMbfreI",
       "vvPoolMfpreI", "vtNtwoXc", "vqFpOrder", "vtFpRmRest", "vtFpRmCross", "vqFpCrR", "vqFpCrX", "vpRatCrN",
       "vtRatBRest", "vtFpRmRestA", "vtFpRmCrossA", "vtRatBRestA", "vtRatBCrossA",
       "vpRatCrAll", "vpRatCrL", "vpRatCrRest", "vpNuFiveTt", "vpNuFiveTtChi",
       "vtRestC", "vpRatCrRestN", "vyRtnBgkExc", "vxTwinLo", "vxTwinHi", "vxTwinN", "vxTcells", "vtKickStates",
       "vtKickDraws", "vtAlongReps", "vtLineReps",
       "vtUlowReps", "vxTopp", "vuRbgkRate", "vxToutIn", "vxToutOut", "vxToutMax", "vqReNN"}  # macros that the v21 text introduced (no older generator)
# Computed but not used by the text (v21.0.22, b26893a: the first author chose the random-effects centres): kept in the
# json only, so that the .tex holds what the text cites.
JSON_ONLY = {"vvPoolM", "vvPoolMbf", "vvPoolMfp", "vvAbsF", "vqFmean", "vqFbf", "vqFfp", "vqFsTop", "vqFsLast",
             "vqFbfrec", "vqFfprec", "vqFrecNb", "vqFrecNc"}
# v21.1.0 (3646b98): Sec. IV states laws only where a derivation and a passed registered test stand, and the rest as
# trends without fitted exponents; these are no longer cited (notes folder, v21-sec4-restructure.md).
JSON_ONLY |= set("vpCorr vpEpsChi vpEpsSub vpEpsSubV vpEstDB vpEstDH vpFpSub vpGsRate vpGsShare vpKsch vpMixCr vpNear "
                 "vpNu vpNuChi vpNuFive vpNuFiveChi vpNuFiveTt vpNuFiveTtChi vpNuTt vpPx vpRU vpRatCr vpRatCrL vpRestZ "
                 "vpTrend vpTrk vpWaveLate vqAlongP vqAlongPi vqQK vqQR vqRfRestM vqRfRestMN vqRfRestS vqTgZ vtFpRf "
                 "vtFpRm vtNtwoR vtNtwoX vtNtwoXc vwRcBhi vwRcBlo vwRcHhi vwRcHlo".split())
# Stage 3: not registered or alternative estimators, for the decisions on the text (v21b-stage3-text-changes.md)
JSON_ONLY |= {"vxTsixMod", "vxTsixMognm", "vxTsixModgmr"}


class Missing(Exception):
    pass


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)


def band(key, crit, lo, hi, need, cells, macros):
    """A registered band on the values behind printed macros: ``need`` of the cells (label, value) inside [lo, hi]."""
    n_in = sum(lo <= v <= hi for _, v in cells)
    VERD[key] = {"criterion": crit, "band": [lo, hi], "need": need, "inside": n_in, "of": len(cells),
                 "verdict": "pass" if n_in >= need else "fail", "macros": macros,
                 "cells": [[c, float(v)] for c, v in cells]}


def rng(name, xs, f="{:.2f}"):
    xs = [float(x) for x in xs]
    fmt = f if callable(f) else f.format
    lo, hi = fmt(min(xs)), fmt(max(xs))
    m(name, lo if lo == hi else lo + DASH + hi)


def pmf(v, se, f="{:.2f}"):
    return f"{f.format(v)}\\pm{f.format(se)}"


def ci(v, f="{:.2f}"):
    return f.format(v[1]) + DASH + f.format(v[2])


def near(a, b, tol=2e-4):
    return abs(a - b) < tol


def read():
    with gzip.open(os.path.join(ROOT, "results", "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    return sorted(rows, key=lambda r: r["key"])


def flow(s):
    return (s.get("U0x", 0.0), s.get("U0y", 0.0))


class Cells:
    """The records, with a selector that raises Missing when a needed cell is not (yet) recorded."""

    def __init__(self, rows):
        self.rows = rows
        self._arm = {}
        # The bootstrap of v15_1_analysis.Arm draws from one module-level generator, so a standard error depends on the
        # order in which arms are built.  Build the arms of stage 1 first, in the order of scripts/v21b_s1_analysis.py
        # (records sorted by key; G1, G3 at 1.95 and the other stage-1 groups; drivers run and line), so that every
        # value here equals the registered one of results/v21b_s1.json.  Later arms are built when first needed.
        s1 = ("G1", "G1s", "G2", "G3", "G5", "G6", "G8", "G9")
        for r in rows:
            s = r["spec"]
            if s["blk"] in s1 and (s["blk"] not in ("G1", "G3") or near(s["om"], OA, 1e-6)) \
                    and s["drv"] in ("run", "line"):
                self.arm(r)

    def find(self, blk, prec, nx, ny, om, fl, arith=None, many=False, **kw):
        out = []
        for r in self.rows:
            s = r["spec"]
            if s["blk"] != blk or s["prec"] != prec or s["nx"] != nx or s["ny"] != ny or not near(s["om"], om):
                continue
            if flow(s) != fl or s.get("arith") != arith:
                continue
            if all(s.get(k) == v for k, v in kw.items()):
                out.append(r)
        if many:
            return out
        if len(out) != 1:
            raise Missing(f"{blk} {prec} {nx}x{ny} om={om} {fl} arith={arith} {kw}: {len(out)} records")
        return out[0]

    def arm(self, r):
        if r["key"] not in self._arm:
            self._arm[r["key"]] = A.Arm(r)
        return self._arm[r["key"]]


def block(name, stage, fn, C, macros):
    """Run one block; its macros are written only if every cell is recorded (otherwise they wait for ``stage``)."""
    keep, keepv = dict(M), dict(VERD)
    try:
        fn(C)
        for k in macros:
            assert k in M, (name, k)
        for k in macros:
            SRC[k] = name
    except Missing as e:
        M.clear()
        M.update(keep)
        VERD.clear()
        VERD.update(keepv)
        for k in macros:
            WAIT[k] = f"stage {stage} ({name}; missing {e})"


# ---------------------------------------------------------------------------------------------- blocks ---------

CORR = {"qcorr": 1, "qmass": 1}


def loss(r):
    """v20_inventory.stat: L = -100 mean[(1 + dA) cos(theta) - 1] at the last mark, in percent; its s.e. and z."""
    da, th = A.arr(r["dA"][-1]), A.arr(r["theta"][-1])
    x = (1 + da) * np.cos(th) - 1
    x = x[np.isfinite(x)]
    L, se = -100 * x.mean(), 100 * x.std(ddof=1) / math.sqrt(x.size)
    return {"L": float(L), "se": float(se), "z": float(L / se)}


def v20_loss_1(C):
    """v20_numbers.py l.86-93 (pLacrN, pRestZ): BF16 fully 16-bit, corrected, omega = 1.95 (G1).  v21.0.18 quotes the
    loss with the flow across only on the lattices where it is resolved (z >= 3), 38 x 38 and 66 x 66 (vpLacrRes)."""
    acr = {n: loss(C.find("G1", "bf16", n, n, OA, CROSS, **CORR)) for n in (38, 66)}
    assert all(x["z"] >= 3 for x in acr.values()), acr
    rng("vpLacrRes", [x["L"] for x in acr.values()])
    rest = [loss(C.find("G1", "bf16", n, n, OA, REST, **CORR)) for n in (24, 38, 66, 96)]
    m("vpRestZ", max(abs(x["z"]) for x in rest), "{:.1f}")


def sg(x, n=2):
    """v15_1_numbers.sg: x to n significant digits, as printed."""
    if x == 0:
        return "0"
    d = n - 1 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, d):.{max(d, 0)}f}"


EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
KAP_ST = 3 / (32 * math.log(2))  # 3 gamma / 8, the binade average of kappa_st (\vuKfl); v15.1 used 0.14
NLIST = (24, 38, 66, 96)
CITED = {(p, n, f) for p in ("bf16", "fp16") for n in (24, 38, 66) for f in (REST, CROSS, ALONG)
         if not (p == "fp16" and n == 66 and f != REST)}  # the 16 pairs of v15.1 A that the text cites (\vwNpair)


def etr(n):
    """v15_1_analysis.etr: the truncation error of the double-precision scheme, at rest, consistent start."""
    from v15_1_review_check import trunc
    t = trunc(n, 2.0 - OA, 0.08, 0.0, 0.0, "ce", m=1)
    return math.hypot(t["dA"], t["theta"])


def g1_rows(C):
    """v15_1_analysis block A (V15_1_MASS): corrected SR arms at 1.95, fully 16-bit (a) and mixed (c), with e_tr."""
    rows = []
    for n in NLIST:
        for prec in ("bf16", "fp16"):
            for f in (REST, CROSS, ALONG):
                a = C.arm(C.find("G1", prec, n, n, OA, f, **CORR))
                c = C.arm(C.find("G1", prec, n, n, OA, f, arith="fp32", **CORR))
                rows.append({"prec": prec, "N": n, "flow": f, "a": a, "c": c, "e_tr": etr(n) if f == REST else None,
                             "rm": A.ratio(a, c, "mode"), "rf": A.ratio(a, c, "field")})
    return rows


def v15_1_A(C):
    """v15_1_numbers.py l.114-132 (block A of results/v15_1_mass.json: the laws at rest, A5, the crossover)."""
    rows = g1_rows(C)
    rest = {(x["prec"], x["N"]): x for x in rows if x["flow"] == REST}
    ex = {}
    for prec in ("bf16", "fp16"):
        rr = [rest[(prec, n)] for n in NLIST]
        ex[prec] = A.slope(NLIST, [x["a"].e_mode for x in rr], [x["a"].se_mode for x in rr])
    m("vwPmB", f"{ex['bf16'][0]:.2f}\\pm{ex['bf16'][1]:.2f}")
    m("vwPmH", f"{ex['fp16'][0]:.2f}\\pm{ex['fp16'][1]:.2f}")
    # A5 (v15_1_analysis l.285-288): kappa = 0.14, the binade average 3 gamma / 8 (\vtKap); C_f = 0.43 (\vwCf)
    sd, lf = [], []
    for prec in ("bf16", "fp16"):
        for n in NLIST:
            a = rest[(prec, n)]["a"]
            sd.append((a.A["sd"] / (EPS[prec] * math.sqrt(KAP_ST / (4 * math.pi**2 * a.nu))), n, a.n))
            lf.append(a.e_field / (A.C_FIELD * EPS[prec] / math.sqrt(a.nu)))
    rng("vwSdTol", [x for x, _, _ in sd])
    m("vwCfTol", max(max(lf), 1 / min(lf)))
    band("R4 at omega_A", "v15.1 A5, the field level at rest (notes/v15.1-prereg.md)", 0.8, 1.25, len(lf),
         [(f"{p} {n} x {n}", v) for (p, n), v in zip([(p, n) for p in ("bf16", "fp16") for n in NLIST], lf)],
         ["vwCfTol", "vwCf"])
    # the scatter of A5, as printed (kappa_st = 3 gamma / 8); the registration wrote kappa = 0.14, checked as well
    band("R1", "v15.1 A5, the amplitude scatter at rest against Eq. (sd), at least 7 of 8 "
         "(notes/v15.1-prereg.md)", 0.8, 1.6, 7,
         [(f"{p} {n} x {n} ({r} replicas)", v)
          for (v, n, r), p in zip(sd, [p for p in ("bf16", "fp16") for _ in NLIST])],
         ["vwSdTol", "vtSdBad", "vtSdBadN", "vtSdBand"])
    k14 = [v * math.sqrt(KAP_ST / 0.14) for v, _, _ in sd]
    VERD["R1"]["inside with kappa = 0.14"] = sum(0.8 <= v <= 1.6 for v in k14)
    VERD["R1"]["A5 as a whole"] = ("pass" if VERD["R1"]["verdict"] == VERD["R4 at omega_A"]["verdict"] == "pass"
                                   and VERD["R1"]["inside with kappa = 0.14"] >= 7 else "fail")
    with open(os.path.join(ROOT, "results", "v15_1_mass.json"), encoding="utf-8") as fh:
        old = json.load(fh)["A"]["A5"]
    VERD["R1"]["v15.1 runs (results/v15_1_mass.md, A5)"] = (
        f"{sum(0.8 <= v <= 1.6 for v in old['sd'])} of {len(old['sd'])}, {'pass' if old['pass'] else 'fail'}")
    for nm, prec, n in (("vwRcBlo", "bf16", 24), ("vwRcBhi", "bf16", 96), ("vwRcHlo", "fp16", 24),
                        ("vwRcHhi", "fp16", 96)):
        x = rest[(prec, n)]
        m(nm, sg(x["a"].e_mode / x["e_tr"]))
    for nm, prec in (("vwNsB", "bf16"), ("vwNsH", "fp16")):
        p, _, c = ex[prec]
        m(nm, (4 * math.pi**2 / 12 / c) ** (1 / (2 + p)), "{:.0f}")
    # v17_numbers.py l.153-162: the values of A5 outside the band 0.8-1.6
    bad = [(v, n, r) for v, n, r in sd if not 0.8 <= v <= 1.6]
    m("vtSdBad", AND.join(f"{v:.2f}" for v, _, _ in bad) if bad else "none")
    ns = sorted({n for _, n, _ in bad})
    m("vtSdBadN", AND.join(str(n) for n in ns) if ns else "none")
    m("vtSdBadR", AND.join(sorted({str(r) for _, _, r in bad})) if bad else "none")
    # v17_numbers.py l.187-189: along x over rest, BF16, fully 16-bit, every N of G1 (24-96)
    al = [x for x in rows if x["prec"] == "bf16" and x["flow"] == ALONG]
    rng("vtAlongM", [x["a"].e_mode / rest[("bf16", x["N"])]["a"].e_mode for x in al], "{:.1f}")
    rng("vtAlongF", [x["a"].e_field / rest[("bf16", x["N"])]["a"].e_field for x in al], "{:.1f}")
    # v19_numbers.py l.287-289: BF16 at rest, field error over e_tr, both schemes, N = 24-96
    br = [rest[("bf16", n)] for n in NLIST]
    rng("vqRfRestS", [x["a"].e_field / x["e_tr"] for x in br], "{:.1f}")
    rng("vqRfRestM", [x["c"].e_field / x["e_tr"] for x in br], "{:.1f}")
    m("vqRfRestMN", str(max(NLIST)))


def v15_2_A(C):
    """v15_2_numbers.py l.53-68 and v19_numbers.py l.270-275 (results/v15_2_recheck.json A): the ratios of the fully
    16-bit over the mixed-precision errors at 1.95, over every pair of G1."""
    # Ruling of 2026-11-27 (B9, B10): every pair at 1.95 (24 conditions), worded as a mean ratio with its 95 % interval
    # and the range over the conditions.  The estimators are the registered ones (v15_2_analysis.re_pool): the mean is
    # the weighted geometric mean (fixed effects), the interval that of random effects.
    pairs = g1_rows(C)
    assert len(pairs) == 24
    P = {}
    for k, fn in (("all", lambda x: True), ("bf16", lambda x: x["prec"] == "bf16"),
                  ("fp16", lambda x: x["prec"] == "fp16")) + tuple((f"N{n}", lambda x, n=n: x["N"] == n)
                                                                   for n in NLIST):
        sel = [x for x in pairs if fn(x)]
        P[k] = {"mode": re_pool([x["rm"] for x in sel]), "field": re_pool([x["rf"] for x in sel])}
    m("vwNpair", str(len(pairs)))
    m("vtPairN", r",\ ".join(str(n) for n in NLIST[:-1]) + AND + str(NLIST[-1]))
    m("vvPoolM", P["all"]["mode"]["fe"][0])
    m("vvPoolMre", ci(P["all"]["mode"]["re"]))
    m("vvPoolMlo", min(math.exp(x["rm"][0]) for x in pairs))
    m("vvPoolMhi", max(math.exp(x["rm"][0]) for x in pairs))
    m("vvPoolMbf", f"{P['bf16']['mode']['fe'][0]:.2f}")
    m("vvPoolMfp", f"{P['fp16']['mode']['fe'][0]:.2f}")
    m("vvAbsF", f"{P['all']['field']['fe'][0]:.1f}")
    fe = P["all"]["field"]
    m("vqFmean", fe["fe"][0])
    m("vqFreI", f"{fe['re'][1]:.2f}" + DASH + f"{fe['re'][2]:.2f}")
    m("vqFlo", min(math.exp(x["rf"][0]) for x in pairs))
    m("vqFhi", max(math.exp(x["rf"][0]) for x in pairs))
    m("vqFbf", P["bf16"]["field"]["fe"][0])
    m("vqFfp", P["fp16"]["field"]["fe"][0])
    m("vqFsTop", P["N24"]["field"]["fe"][0])
    m("vqFsLast", P["N96"]["field"]["fe"][0])
    # the same with the random-effects centre (one estimator for centre and interval), for the first author's choice
    m("vvPoolMrec", P["all"]["mode"]["re"][0])
    m("vvPoolMbfrec", P["bf16"]["mode"]["re"][0])
    m("vvPoolMfprec", P["fp16"]["mode"]["re"][0])
    m("vvPoolMbfreI", ci(P["bf16"]["mode"]["re"]))
    m("vvPoolMfpreI", ci(P["fp16"]["mode"]["re"]))
    m("vqFrec", fe["re"][0])
    m("vqFbfrec", P["bf16"]["field"]["re"][0])
    m("vqFfprec", P["fp16"]["field"]["re"][0])
    for n, k in zip(NLIST, "abcd"):  # N = 24, 38, 66, 96
        m(f"vqFrecN{k}", P[f"N{n}"]["field"]["re"][0])


def v15_1_corr(C):
    """v15_1_numbers.py l.108-110, 121-122, 179, 249-252: without the correction (G2) and with the momentum alone."""
    for nm, prec in (("vwRuB", "bf16"), ("vwRuH", "fp16")):  # uncorrected at rest, N = 24-96 (the text's \vwNlist)
        v = []
        for n in NLIST:
            a = C.arm(C.find("G2", prec, n, n, OA, REST, qcorr=None))
            v.append(a.e_mode / (math.pi**2 / 3 / n**2))
        rng(nm, v, sg)
    mo = {(p, n): C.arm(C.find("G2", p, n, n, OA, CROSS, qcorr=1, qmass=None)) for p in ("bf16", "fp16") for n in NLIST}
    p = A.slope(NLIST, [mo[("bf16", n)].e_mode for n in NLIST], [mo[("bf16", n)].se_mode for n in NLIST])
    m("vwPcrossMom", f"{p[0]:.2f}\\pm{p[1]:.2f}")
    a = C.arm(C.find("G1", "bf16", 24, 24, OA, REST, **CORR))
    u = C.arm(C.find("G2", "bf16", 24, 24, OA, REST, qcorr=None))
    m("vwCorrF", a.e_field / u.e_field)
    # v15_1_post.more: the phase against the walk of the mass, momentum alone, across (fully 16-bit, 1.95)
    cs, sl, rt = [], [], []
    for (prec, n), b in sorted(mo.items()):
        r = b.r
        t = np.array(r["t"], float)
        th = np.unwrap(np.array(r["theta"], float), axis=0)[-1]
        dm = np.array(r["dM"], float) * EPS[prec]
        integ = ((dm[1:] + dm[:-1]) / 2 * np.diff(t)[:, None]).sum(0)
        pred = -2 * math.pi / n * b.s["U0y"] * integ / (36 * n * n)
        cs.append(float(np.corrcoef(pred, th)[0, 1]))
        sl.append(float((pred * th).sum() / (pred**2).sum()))
        full = C.arm(C.find("G1", prec, n, n, OA, CROSS, **CORR))  # v15_1_mass_analysis N1: same start
        rt.append(full.T["rms"] / b.T["rms"])
    m("vwMassN", str(len(cs)))
    m("vwMassSlope", f"{min(sl):.2f}\\text{{--}}{max(sl):.2f}")
    m("vwMassCorr", f"{min(cs):.2f}\\text{{--}}{max(cs):.2f}")
    rng("vwMassTh", rt)


def v15_2_Z(C):
    """v15_2_numbers.py l.213 (v15_2_analysis Z1): FP16 66 x 66 across, FP32 totals node after node over double."""
    s = C.arm(C.find("G8", "fp16", 66, 66, OA, CROSS, qacc="seq", **CORR))
    d = C.arm(C.find("G1", "fp16", 66, 66, OA, CROSS, **CORR))
    m("vvZm", s.e_mode / d.e_mode)


def v16_out(C):
    """v16_analysis block_L, block_M (G3 at 1.95) and block_R (G5: 1 x N, projected collision; its N x N reference
    from the uncorrected RtN runs of G5 at rest, 24 and 66), unchanged: the dict that results/v16.json held."""
    import v16_analysis as L16
    rows = [r for r in C.rows if r["spec"]["blk"] == "G3" and near(r["spec"]["om"], OA)]
    if len(rows) != 38:
        raise Missing(f"G3 at 1.95: {len(rows)} of 38")
    out, md = {}, []
    L16.block_L([dict(r, spec=dict(r["spec"], blk="L")) for r in rows if not any(flow(r["spec"]))], out, md)
    L16.block_M([dict(r, spec=dict(r["spec"], blk="M")) for r in rows if flow(r["spec"])[1] > 0], out, md)
    g5 = [r for r in C.rows if r["spec"]["blk"] == "G5" and r["spec"]["nx"] == 1 and near(r["spec"]["om"], OA)
          and r["spec"]["coll"] == "proj"]
    if len(g5) != 8:
        raise Missing(f"G5 1 x N proj: {len(g5)} of 8")
    ref = {}
    for prec in ("bf16", "fp16"):  # block_R reads the BF16 entries; Fig. 4 shows both
        for n in (24, 66):
            r = C.find("G5", prec, n, n, OA, REST, qcorr=None)
            ref[(prec, n)] = float(np.mean(np.array(r["dA"], float)[-1]))
    keep = L16.nxn_rtn_ref
    L16.nxn_rtn_ref = lambda: ref
    try:
        L16.block_R([dict(r, spec=dict(r["spec"], blk="R")) for r in g5], out, md)
    finally:
        L16.nxn_rtn_ref = keep
    out["R"]["nxn"] = {f"{k[0]} {k[1]}": v for k, v in ref.items()}
    return out


def v16_LMR(C):
    """v16_numbers.py L(), Mb(), R() at 1.95 on G3 and G5."""
    out = v16_out(C)
    v = out["L"]["verdicts"]
    m("vuLpB", v["L2"]["bf16"]["p"])
    m("vuLpH", v["L2"]["fp16"]["p"])
    m("vuLnsB", v["L4"]["bf16"]["Nstar"], "{:.0f}")
    m("vuLnsH", v["L4"]["fp16"]["Nstar"], "{:.0f}")
    m("vuLRbf", v["L4"]["bf16"]["R"][192], "{:.0f}")
    m("vuLRfp", v["L4"]["fp16"]["R"][192], "{:.0f}")
    m("vuLmix", v["L5"]["pooled"])
    rng("vuLwalk", v["L6"]["ratios"])
    rng("vuLred", v["L6"]["reduction"], "{:.0f}")
    w = out["M"]["verdicts"]
    m("vuMslope", w["M1"]["slope"])
    m("vuMcorr", w["M1"]["corr"], "{:.3f}")
    rng("vuMred", w["M2"]["ratios"])
    mm = [r for r in out["M"]["rows"] if r["U0y"] == 0.02 and r["arm"] == "momentum"]
    m("vtMslopeLo", AND.join(f"{r['slope']:.2f}" for r in sorted(mm, key=lambda r: r["N"])))
    rows, v = out["R"]["rows"], out["R"]["verdicts"]
    m("vuRp", v["R1"]["p"])
    bf = {d["N"]: d for d in rows if d["prec"] == "bf16"}
    m("vuRbfLast", -100 * bf[max(bf)]["bias"], "{:.0f}")
    m("vuRrateLast", bf[max(bf)]["rate"])
    rng("vuRrate", [d["rate"] for d in rows])
    # v21.0.18: in FP16 the bias is resolved only on the largest lattice; its ratio to BF16 there (format of \vtRrat)
    fp = {d["N"]: d for d in rows if d["prec"] == "fp16"}
    n = max(fp)
    m("vuRfpRat", abs(fp[n]["bias"] / bf[n]["bias"]), "{:.3f}")


def rtn_nxn(C):
    """The N x N points of the former Fig. 4: G5, fully 16-bit, delta form, RtN, no correction, at rest, 1.95, on 24 x 24
    and 66 x 66 (shifted SR starts); the amplitude loss (%) per lattice."""
    for prec, nm in (("bf16", "vyRtnNNb"), ("fp16", "vyRtnNNh")):
        v = []
        for n in (24, 66):
            a = np.array(C.find("G5", prec, n, n, OA, REST, qcorr=None)["dA"], float)[-1]
            v.append(sg(-100 * float(a.mean())))
        m(nm, AND.join(v))


def rtn_bgk_line(C):
    """H1 (G5): BGK, fully 16-bit, RtN, no correction, 1 x N at rest, omega = 1.95, BF16, N = 24-192: the decay rate over
    the second half of the run over the reference run's (v16_analysis.rate_ratio)."""
    import v16_analysis as L16
    r = [L16.rate_ratio(C.find("G5", "bf16", 1, n, OA, REST, coll="std")) for n in (24, 48, 96, 192)]
    m("vuRbgkRate", f"{min(r):.2f}\\text{{ to }}{max(r):.2f}")


def re_nn(C):
    """Sec. IV: Re = U N / nu over the N x N shear-wave comparisons, G1 (U = 0.08; every lattice, omega and flow that the
    first sentence of Sec. IV names).  Replaces the frozen v19 macro vqRe (older condition set); rounded to tens as there."""
    re_ = [r["spec"]["U"] * r["spec"]["ny"] / NUF(r["spec"]["om"]) for r in C.rows
           if r["spec"]["blk"] == "G1" and r["spec"]["nx"] == r["spec"]["ny"]]
    if len(re_) != 132:  # 66 conditions x 2 schemes
        raise Missing(f"G1: {len(re_)} of 132 records")
    m("vqReNN", f"{round(min(re_), -1):.0f}" + DASH + f"{round(max(re_), -1):.0f}")


def v18_tgv(C):
    """v18_numbers.py l.53-55 and v19_numbers.py l.233-252, 276-277 (v18_analysis unchanged) on G9."""
    import v18_analysis as T18
    recs = [r for r in C.rows if r["spec"]["blk"] == "G9"]
    if len(recs) != 12:
        raise Missing(f"G9: {len(recs)} of 12")
    ar = {(a.prec, a.N, a.mix): a for a in (T18.Arm(r) for r in recs)}
    rws = []
    for (prec, n, mix), a in sorted(ar.items()):
        if mix:
            continue
        b = ar[(prec, n, True)]
        assert a.stable and b.stable
        rm, sm = T18.ratio(a, b, "em2")
        rf, sf = T18.ratio(a, b, "ef2")
        rws.append({"prec": prec, "N": n, "rm": rm, "sm": sm, "rf": rf, "sf": sf})
    for g, k in (("bf16", "Bf"), ("fp16", "Fp")):
        sel = [x for x in rws if x["prec"] == g]
        m(f"vsM{k}", T18.gmean([(x["rm"], x["sm"]) for x in sel])[0])
        m(f"vsF{k}", T18.gmean([(x["rf"], x["sf"]) for x in sel])[0])
    tgf = {(x["prec"], x["N"]): x["rf"] for x in rws}
    rng("vqFtTop", [tgf[(p, 24)] for p in ("bf16", "fp16")])
    rng("vqFtBot", [tgf[(p, 66)] for p in ("bf16", "fp16")])
    tg = {}
    for r in recs:
        s = r["spec"]
        da, em2 = A.arr(r["dA"][-1]), A.arr(r["em2"][-1])
        x = ((1 + da) ** 2 + 1 - em2) / 2 - 1
        x = x[np.isfinite(x)]
        tg[(s["prec"], s["ny"], bool(s.get("arith")))] = {"L": float(-100 * x.mean()),
                                                         "se": float(100 * x.std(ddof=1) / math.sqrt(len(x)))}
    sts = [v for kk, v in tg.items() if kk[0] == "bf16" and not kk[2]]  # v21.0.18 quotes only z of the fully 16-bit
    w = np.array([1 / s["se"] ** 2 for s in sts])
    L = float((w * np.array([s["L"] for s in sts])).sum() / w.sum())
    m("vqTgZ", L * math.sqrt(w.sum()), "{:.1f}")
    rat = [np.nanmean(A.arr(r["sef2"][-1]) * A.arr(r["sout"][-1])) / np.nanmean(A.arr(r["ef2"][-1])) for r in recs]
    e = math.floor(math.log10(max(rat)))
    m("vqTgSeed", f"{math.ceil(max(rat) / 10**e)}\\times10^{{{e}}}")


def v15_2_S(C):
    """v19_numbers.py l.207-211 (v15_2_analysis block S): the loss along x, BF16, fully 16-bit, 1.95, G1s pooled with
    the G1 arm of the same cell; -100 mean dA and powfit."""
    from v15_2_analysis import pooled_mean, powfit
    pts = []
    for n in NLIST:
        s = C.arm(C.find("G1s", "bf16", n, n, OA, ALONG, **CORR))
        g = C.arm(C.find("G1", "bf16", n, n, OA, ALONG, **CORR))
        pts.append((n, pooled_mean([s.dA, g.dA])))
    fit = powfit([n for n, _ in pts], [-p["mean"] for _, p in pts], [p["se"] for _, p in pts])
    rng("vqAlong", [-100 * p["mean"] for _, p in pts])
    m("vqAlongP", f"{fit['p']:.1f}")
    m("vqAlongPi", f"{fit['lo']:.1f}" + DASH + f"{fit['hi']:.1f}")
    m("vqAlongN", f"{pts[0][0]}" + DASH + f"{pts[-1][0]}")


# ----------------------------------------------------------------------------------------- stage 2 blocks ------

OD, OE = 1.97, 1.986  # the nu fit (2 - omega = 0.03, 0.014)
NUF = lambda om: (1 / om - 0.5) / 3  # noqa: E731


def lmod(r):
    """v17_analysis.stat: L = -100 mean dA at the last record (the modulus), s.e., z."""
    import v17_analysis as V17
    return V17.stat(A.arr(r["dA"][-1]))


def wfit(x, y, se):
    """paper/scripts/v20_numbers.wfit: weighted least squares of log y on log x: slope, s.e., chi2, dof."""
    X, Y, w = np.log(x), np.log(y), (np.array(y) / np.array(se)) ** 2
    Am = np.vstack([np.ones_like(X), X]).T
    cov = np.linalg.inv(Am.T @ (Am * w[:, None]))
    b = cov @ Am.T @ (w * Y)
    return float(b[1]), float(math.sqrt(cov[1, 1])), float((w * (Y - Am @ b) ** 2).sum()), len(x) - 2


def scheme(s):
    """scripts/v20_inventory.scheme (every arm here is proj/bgk, so that suffix is left out)."""
    if s.get("noise"):
        return f"fp64 + {s['noise']} noise {s['namp']:g}"
    a = "mix" if s.get("arith") else "16"
    if s.get("qacc"):
        a += f" (totals summed {s['qacc']})"
    if s.get("qftz"):
        a += " (flush to zero)"
    if s.get("pb"):
        a += f" ({s['pb']}-bit significand)"
    return a


def inventory(C):
    """scripts/v20_inventory on the v21b records: one row per SR (or noise) record of the shear wave on N x N nodes
    (the 1 x N lattices are left out: the v20 filters left out 1 x 24, then the only one), and the inverse-variance pool
    per condition (records of the same condition, e.g. G1s with the G1 arm along x at 1.95, pool)."""
    rows, groups = [], {}
    for r in C.rows:
        s = r["spec"]
        if s["drv"] != "run" or s["nx"] == 1 or s.get("flow") != "shear" or (s.get("rounding") != "sr" and not s.get("noise")):
            continue
        if not np.isfinite(A.arr(r["dA"][-1])).any():
            continue
        lr, lm = loss(r), lmod(r)
        f = flow(s)
        fls = f"along {f[0]:g}" if f[0] else f"across {f[1]:g}" if f[1] else "rest"
        x = {"blk": s["blk"], "prec": s["prec"], "N": s["ny"], "om": s["om"], "flow": fls, "U": s["U"],
             "scheme": scheme(s), "corr": ("mass+mom" if s.get("qmass") else "mom") if s.get("qcorr") else "none",
             "L": lr["L"], "se": lr["se"], "z": lr["z"], "Lmod": lm["L"]}
        rows.append(x)
        groups.setdefault((x["prec"], x["N"], round(x["om"], 4), x["flow"], x["U"], x["scheme"], x["corr"]), []).append(x)
    pooled = {}
    for g, rs in groups.items():
        if rs[0]["corr"] == "mom" or (rs[0]["corr"] == "none" and "noise" not in rs[0]["scheme"]):
            continue
        w = np.array([1 / q["se"] ** 2 for q in rs])
        L = float((w * np.array([q["L"] for q in rs])).sum() / w.sum())
        se = float(1 / math.sqrt(w.sum()))
        pooled[g] = {"L": L, "se": se, "z": L / se, "n": len(rs)}
    return rows, pooled


def get(P, prec, n, om, fls, U=0.08, sch="16"):
    k = (prec, n, round(om, 4), fls, U, sch, "mass+mom")
    if k not in P:
        raise Missing(f"inventory {k}")
    return P[k]


AC = "across 0.08"


def v20_stage2(C):
    """paper/scripts/v20_numbers.py on the v21b records (the order, the viscosity, the shares, the estimators)."""
    rows, P = inventory(C)
    pts = {b: get(P, "bf16", 24, OB, AC, sch="16" if b == 8 else f"16 ({b}-bit significand)") for b in (7, 8, 9, 10)}
    p, s, chi, dof = wfit([2.0**-b for b in pts], [pts[b]["L"] for b in pts], [pts[b]["se"] for b in pts])
    m("vpEps", pmf(p, s))
    m("vpEpsChi", chi, "{:.1f}")
    p, s, _, _ = wfit([2.0**-b for b in (8, 9, 10)], [pts[b]["L"] for b in (8, 9, 10)], [pts[b]["se"] for b in (8, 9, 10)])
    m("vpEpsSub", pmf(p, s))
    p8 = p
    m("vpEpsSubV", p8)
    oms4, oms5 = (OE, OB, OD, OA), (OC, OE, OB, OD, OA)
    ys = [get(P, "bf16", 24, om, AC) for om in oms4]
    p, s, chi, dof = wfit([NUF(om) for om in oms4], [y["L"] for y in ys], [y["se"] for y in ys])
    m("vpNu", pmf(p, s))
    m("vpNuChi", chi, "{:.1f}")
    y5 = [get(P, "bf16", 24, om, AC) for om in oms5]
    p, s, chi, dof = wfit([NUF(om) for om in oms5], [y["L"] for y in y5], [y["se"] for y in y5])
    m("vpNuFive", pmf(p, s))
    m("vpNuFiveChi", chi, "{:.1f}")
    a, b = get(P, "bf16", 38, OB, AC), get(P, "bf16", 38, OC, AC)
    k = math.log(NUF(OC) / NUF(OB))
    m("vpNuTt", pmf(math.log(b["L"] / a["L"]) / k, math.hypot(a["se"] / a["L"], b["se"] / b["L"]) / abs(k)))
    # the mixed-precision share where the fully 16-bit loss is resolved (BF16, N x N, U = 0.08)
    fr = []
    for g, x in P.items():
        if g[0] == "bf16" and g[5] == "16" and g[4] == 0.08 and x["z"] >= 3:
            c = P.get(g[:5] + ("mix",) + g[6:])
            if c:
                fr.append(c["L"] / x["L"])
    m("vpMixMax", max(fr))
    m("vpMixMed", float(np.median(fr)))
    m("vpMixN", str(len(fr)))
    # L / e_f^2 at 1.99 across: fully 16-bit over mixed precision
    K = {}
    for n in (24, 38):
        for ar in (None, "fp32"):
            r = C.find("G1", "bf16", n, n, OC, CROSS, arith=ar, **CORR)
            da, th = A.arr(r["dA"][-1]), A.arr(r["theta"][-1])
            K[(n, bool(ar))] = -np.nanmean((1 + da) * np.cos(th) - 1) / np.nanmean(A.arr(r["erel"][-1]))
    rng("vpKsch", [K[(n, False)] / K[(n, True)] for n in (24, 38)], "{:.1f}")
    for prec, kk in (("bf16", "B"), ("fp16", "H")):
        m(f"vpEstD{kk}", max(abs(x["L"] - x["Lmod"]) for x in rows if x["prec"] == prec and x["corr"] == "mass+mom"
                             and math.isfinite(x["L"])), "{:.3f}" if kk == "B" else "{:.4f}")
    # the check at U = 0.04 (v20_analysis runs_, section 6): trend, near, R_U
    ds = (OE, OB, OD, OA)
    yy = [get(P, "bf16", 24, om, AC) for om in ds]
    X = np.log([NUF(om) for om in ds])
    Y = np.log([y["L"] for y in yy])
    w = np.array([(y["L"] / y["se"]) ** 2 for y in yy])
    pt = float(np.polyfit(X, Y, 1, w=np.sqrt(w))[0])
    m("vpTrend", (NUF(OC) / NUF(OB)) ** pt)
    m("vpNear", get(P, "bf16", 24, OC, AC)["L"] / get(P, "bf16", 24, OB, AC)["L"])
    st = [r for r in C.rows if r["spec"]["blk"] == "G7" and r["spec"]["drv"] == "stress"]
    if len(st) != 8:
        raise Missing(f"G7 stress: {len(st)} of 8")
    import v20_analysis as V20
    M2 = {(x["N"], round(2 - x["delta"], 3), x["U"], x["mix"]): x for x in (V20.mrow(r) for r in st)}
    m("vpRU", M2[(24, 1.99, 0.04, False)]["L"] / get(P, "bf16", 24, OB, AC, U=0.04)["L"])
    # the values at 1.99 across over 24 and 38 (the text's "both lattices"; 66 x 66 is stated apart, criterion A2)
    c24, c38 = get(P, "bf16", 24, OC, AC), get(P, "bf16", 38, OC, AC)
    m24, m38 = get(P, "bf16", 24, OC, AC, sch="mix"), get(P, "bf16", 38, OC, AC, sch="mix")
    rng("vpLossCr", [c24["L"], c38["L"]], "{:.1f}")
    rng("vpMixCr", [m24["L"] / c24["L"], m38["L"] / c38["L"]])
    sh, rm = [], []
    for n in (24, 38):
        a = C.arm(C.find("G1", "bf16", n, n, OC, CROSS, **CORR))
        c = C.arm(C.find("G1", "bf16", n, n, OC, CROSS, arith="fp32", **CORR))
        sh.append((lmod(a.r)["L"] / 100) ** 2 / a.e_mode**2)  # v17_analysis N6: the modulus loss over e_m
        rm.append(a.e_mode / c.e_mode)
    rng("vpShareCr", sh)
    rng("vpRatCr", rm, "{:.1f}")
    b38 = get(P, "bf16", 38, OB, AC)["L"]
    m("vpFpFirst", b38 * 2.0**-3, "{:.2f}")
    m("vpFpSub", b38 * 2.0 ** (-3 * p8), "{:.3f}")
    # the budget (v20 criterion M): the cells that the text names; the fourth pair (24 x 24, 1.99, U = 0.08) is
    # reported in results/v21b_s2.md and enters no macro
    named = [(38, 1.99, 0.08), (24, 1.98, 0.08), (24, 1.99, 0.04)]
    m("vpPLs", f"{M2[(38, 1.99, 0.08, False)]['ratio']:.2f}" + AND + f"{M2[(24, 1.98, 0.08, False)]['ratio']:.2f}")
    x = M2[(38, 1.99, 0.08, True)]
    m("vpPLm", pmf(x["ratio"], x["rse"]))
    m("vpPLu", f"{M2[(24, 1.99, 0.04, False)]['ratio']:.2f}")
    ys = [M2[c + (mx,)] for c in named for mx in (False, True)]
    m("vpPx", 100 * max(abs(y["parts"]["lp1"]) + abs(y["parts"]["lk"]) for y in ys) / min(abs(y["P"]) for y in ys),
      "{:.1f}")
    rng("vpCorr", [M2[c + (False,)]["corr"] for c in named])
    # spectra (v20_analysis.spectra): K2 = L / (lambda * integral of e2d) over the resolved BF16 N x N arms of G1
    K2 = []
    for r in C.rows:
        s = r["spec"]
        if s["blk"] != "G1" or s["prec"] != "bf16" or not s.get("qcorr") or s["U"] != 0.08 or s.get("qacc"):
            continue
        if r["t"][-1] < round(r["T"]) - 1:
            continue
        lr = loss(r)
        if lr["z"] < 3:
            continue
        t = np.array(r["t"], float)
        e2d = np.array([np.nanmean(A.arr(x)) for x in r["e2d"]])
        K2.append(lr["L"] / 100 / (np.trapezoid(e2d, t) / r["T"]))
    m("vpTrk", max(K2) / min(K2), "{:.1f}")
    # the late seed-only energy (block S of v20; G7 seed)
    sd = [r for r in C.rows if r["spec"]["blk"] == "G7" and r["spec"]["drv"] == "seed"]
    if len(sd) != 2:
        raise Missing("G7 seed")
    rates, shares = [], []
    for rr in sd:
        t = np.array(rr["t"], float) / rr["T"]
        late = t >= t[-1] * 2 / 3
        E = {q: np.nanmean(np.array(rr[q], float), axis=1) for q in ("ux_2d", "ux_1d", "uy_2d", "uy_1d", "rho_2d", "rho_1d")}
        e0 = sum(v[0].sum() for v in E.values())
        q = max(E, key=lambda kk: E[kk][late, -1].mean())
        y = E[q][late, -1]
        rates.append(abs(np.polyfit(t[late], np.log(y), 1)[0]))
        shares.append(y.mean() / e0)
    m("vpGsRate", f"10^{{{math.ceil(math.log10(max(rates)))}}}")
    rng("vpGsShare", [100 * x for x in shares], "{:.1f}")
    rng("vpWaveLate", [V20.srow(r)["wave_mode_late_share"] for r in sd])


def pmv(r, f="{:.1f}"):
    """paper/scripts/v17_numbers.pm."""
    return f"{f.format(r['p'] if 'p' in r else r['ratio'])}\\pm{f.replace('+', '').format(r['se'])}"


def v17_stage2(C):
    """paper/scripts/v17_numbers.py v17_results and copyedit on the v21b cells at 1.98 and 1.99 (G1, G7)."""
    import v17_analysis as V17
    g = lambda prec, n, om, f, ar=None: C.find("G1", prec, n, n, om, f, arith=ar, **CORR)  # noqa: E731
    rng("vtLossB", [lmod(g("bf16", n, OB, CROSS))["L"] for n in (24, 38, 66)], "{:.1f}")
    rng("vtRestB", [lmod(g("bf16", n, OB, REST))["L"] for n in (24, 38, 66)])
    rng("vtRatB", [C.arm(g("bf16", n, OB, CROSS)).e_mode / C.arm(g("bf16", n, OB, CROSS, "fp32")).e_mode
                   for n in (24, 38, 66)], "{:.1f}")
    for nm, f in (("vtNtwoX", CROSS), ("vtNtwoR", REST)):
        sl = V17.slope([(n, lmod(g("bf16", n, OB, f))) for n in (24, 38, 66)])
        m(nm, pmv(sl, "{:+.2f}"))
    al, ac = lmod(g("bf16", 24, OB, ALONG)), lmod(g("bf16", 24, OB, CROSS))
    r, se = V17.ratio(al, ac)
    m("vtNfiveB", pmv({"ratio": r, "se": se}))
    u = lmod(C.find("G7", "bf16", 24, 24, OB, CROSS, U=0.02, **CORR))
    r, se = V17.ratio(u, ac)
    m("vtUone", pmv({"ratio": r, "se": se}))
    # the divergence at 24 x 24 without a mean flow at 1.99 (G1, both formats and schemes)
    dv = [x for x in C.rows if x["spec"]["blk"] == "G1" and x["spec"]["ny"] == 24 and near(x["spec"]["om"], OC)
          and not any(flow(x["spec"]))]
    if len(dv) != 4:
        raise Missing("G1 24 x 24 at rest at 1.99")
    assert all(x["nf"][-1] == x["spec"]["reps"] for x in dv)
    m("vtDivT", f"{math.ceil(10 * max(x['t'][-1] / x['T'] for x in dv)) / 10:.1f}")
    m("vtDivComp", str(max(x["nf_b"][-1] for x in dv)))
    # FP16 at 1.98, the four conditions of the sentence (24 and 38, without a mean flow and across; criterion B1)
    rm, rf = [], []
    for n in (24, 38):
        for f in (REST, CROSS):
            a, c = C.arm(g("fp16", n, OB, f)), C.arm(g("fp16", n, OB, f, "fp32"))
            rm.append(a.e_mode / c.e_mode)
            rf.append(a.e_field / c.e_field)
    rng("vtFpRm", rm)
    rng("vtFpRf", rf)
    # the field error at rest at 1.98 against C_f (B3: both formats; every lattice of G1 at 1.98)
    lv = []
    for prec in ("bf16", "fp16"):
        for n in (24, 38, 66):
            a = C.arm(g(prec, n, OB, REST))
            lv.append(a.e_field / (A.C_FIELD * EPS[prec] / math.sqrt(a.nu)))
    m("vtCfTolB", max(max(lv), 1 / min(lv)))
    band("R4 at omega_B", "v21 B3, the field level at rest, over every G1 lattice at omega_B (notes/v21-prereg.md)",
         0.8, 1.25, len(lv),
         [(f"{p} {n} x {n}", v) for (p, n), v in zip([(p, n) for p in ("bf16", "fp16") for n in (24, 38, 66)], lv)],
         ["vtCfTolB", "vwCf"])


def v19_stage2(C):
    """paper/scripts/v19_numbers.py: the loss on 1 x 24 (G4), FP16 at 1.98, the synthetic noise (G7)."""
    g4 = {}
    for r in C.rows:
        s = r["spec"]
        if s["blk"] == "G4":
            g4.setdefault((round(s["om"], 4), flow(s), bool(s.get("arith"))), []).append(r)
    if len(g4) != 12:
        raise Missing(f"G4: {len(g4)} of 12 arms")
    zs = []
    for rs in g4.values():
        v = np.concatenate([(1 + A.arr(r["dA"][-1])) * np.cos(A.arr(r["theta"][-1])) - 1 for r in rs])
        v = v[np.isfinite(v)]
        zs.append(abs(v.mean() / (v.std(ddof=1) / math.sqrt(v.size))))
    m("vqLz", max(zs), "{:.1f}")
    f38 = loss(C.find("G1", "fp16", 38, 38, OB, CROSS, **CORR))
    b38 = loss(C.find("G1", "bf16", 38, 38, OB, CROSS, **CORR))
    m("vqFpL", f"{f38['L']:.3f}\\pm{f38['se']:.3f}")
    m("vqFpPred", b38["L"] / 64, "{:.3f}")
    # v17 N4 (notes/v17-prereg.md): L(FP16) <= L(BF16)/16 on 38 x 38 at omega_B, both flows; second order predicts
    # 1/64 of the BF16 loss, first order 1/8
    n4 = []
    for f, nm in ((REST, "without a mean flow"), (CROSS, "across")):
        lf16 = loss(C.find("G1", "fp16", 38, 38, OB, f, **CORR))
        lb = loss(C.find("G1", "bf16", 38, 38, OB, f, **CORR))
        n4.append({"flow": nm, "L_fp16": lf16["L"], "se_fp16": lf16["se"],
                   "L_bf16": lb["L"], "bound": lb["L"] / 16, "first": lb["L"] / 8,
                   "second": lb["L"] / 64, "in": lf16["L"] <= lb["L"] / 16})
    VERD["R5"] = {"criterion": "v17 N4, FP16 loss on 38 x 38 at omega_B below L(BF16)/16, both flows "
                               "(notes/v17-prereg.md)", "need": 2, "inside": sum(x["in"] for x in n4), "of": 2,
                  "verdict": "pass" if all(x["in"] for x in n4) else "fail",
                  "macros": ["vqFpL", "vqFpPred", "vpFpFirst"], "cells": n4}
    # v15_2_analysis block Q: K from the reference arms (control, control with a 7-bit store, fully 16-bit; the
    # moment-sum groups are not in v21b), R_Q of the four synthetic-noise arms
    refs = [C.arm(C.find("G1", "bf16", 24, 24, OB, CROSS, arith="fp32", **CORR)),
            C.arm(C.find("G7", "bf16", 24, 24, OB, CROSS, arith="fp32", pb=7, **CORR)),
            C.arm(C.find("G1", "bf16", 24, 24, OB, CROSS, **CORR))]
    x2 = np.array([a.e_field**2 for a in refs])
    y = np.array([-a.A["mean"] for a in refs])
    w = 1 / np.array([a.A["se"] for a in refs]) ** 2
    K = float((w * x2 * y).sum() / (w * x2 * x2).sum())
    qa = [C.arm(r) for r in C.rows if r["spec"]["blk"] == "G7" and r["spec"].get("noise")]
    if len(qa) != 4:
        raise Missing("G7 noise")
    m("vqQK", K)
    rng("vqQR", [-a.A["mean"] / (K * a.e_field**2) for a in qa])


def stage2_new(C):
    """Macros that the v21 text introduced for stage 2 (criteria A2, A3, AR3, C2, C3, CR2 and S1-S5 of the stage-2 list),
    with the estimators of results/v21b_s2.md: the modulus slope of v17 (A3), the real-part order of C2, the ratio of the
    mode errors (v15_1_analysis.Arm), the weighted fit of v20 (F1)."""
    import v17_analysis as V17
    g = lambda prec, n, om, f, ar=None: C.find("G1", prec, n, n, om, f, arith=ar, **CORR)  # noqa: E731
    rm = lambda prec, n, om, f: C.arm(g(prec, n, om, f)).e_mode / C.arm(g(prec, n, om, f, "fp32")).e_mode  # noqa: E731
    m("vtNtwoXc", pmv(V17.slope([(n, lmod(g("bf16", n, OC, CROSS))) for n in (24, 38, 66)]), "{:+.2f}"))
    qs = []
    for n in (24, 38, 66):  # C2: q_N = -log2(L_FP16 / L_BF16) / 3 where the FP16 loss is resolved, pooled
        lf, lb = loss(g("fp16", n, OC, CROSS)), loss(g("bf16", n, OC, CROSS))
        if lf["z"] >= 3 and lf["L"] > 0:
            qs.append((-math.log2(lf["L"] / lb["L"]) / 3,
                       math.hypot(lf["se"] / lf["L"], lb["se"] / lb["L"]) / (3 * math.log(2))))
    w = np.array([1 / s**2 for _, s in qs])
    m("vqFpOrder", pmf(float((w * np.array([q for q, _ in qs])).sum() / w.sum()), float(1 / math.sqrt(w.sum()))))
    # S1: FP16 at 1.98, every lattice, without a mean flow and across
    rng("vtFpRmRest", [rm("fp16", n, OB, REST) for n in (24, 38, 66)])
    rng("vtFpRmCross", [rm("fp16", n, OB, CROSS) for n in (24, 38, 66)])
    rng("vtRatBRest", [rm("bf16", n, OB, REST) for n in (24, 38, 66)])  # Table I: BF16 at 1.98 without a mean flow
    # Table I at 1.95, the same estimator over every lattice of G1 (24, 38, 66, 96)
    rng("vtFpRmRestA", [rm("fp16", n, OA, REST) for n in NLIST])
    rng("vtFpRmCrossA", [rm("fp16", n, OA, CROSS) for n in NLIST])
    rng("vtRatBRestA", [rm("bf16", n, OA, REST) for n in NLIST])
    rng("vtRatBCrossA", [rm("bf16", n, OA, CROSS) for n in NLIST])
    # S2: FP16 at 1.99 (C3, CR2)
    rng("vqFpCrR", [rm("fp16", n, OC, REST) for n in (38, 66)])
    rng("vqFpCrX", [rm("fp16", n, OC, CROSS) for n in (24, 38, 66)])
    # S5: BF16 at 1.99 across per N, the range over 24-66, the 66 x 66 value; at rest on 66 x 66 (AR3)
    x = [rm("bf16", n, OC, CROSS) for n in (24, 38, 66)]
    m("vpRatCrN", ",\\ ".join(f"{v:.1f}" for v in x[:-1]) + AND + f"{x[-1]:.1f}")
    rng("vpRatCrAll", x, "{:.1f}")
    m("vpRatCrL", x[-1], "{:.1f}")
    m("vpRatCrRest", rm("bf16", 66, OC, REST), "{:.1f}")
    m("vpRatCrRestN", f"{rm('bf16', 38, OC, REST):.1f}" + AND + f"{rm('bf16', 66, OC, REST):.1f}")  # N = 38, 66
    # AR2 (first author, 2026-11-27): the loss without a mean flow at 1.99, BF16, on the lattices that exist (format of
    # \vtRestB, the modulus of v17; 24 x 24 diverges there)
    rest = [lmod(g("bf16", n, OC, REST)) for n in (38, 66)]
    assert all(x["z"] >= 3 for x in rest), rest
    rng("vtRestC", [x["L"] for x in rest])
    # S3: the five-point fit on 38 x 38 (F1)
    oms = (OC, OE, OB, OD, OA)
    ys = [loss(g("bf16", 38, om, CROSS)) for om in oms]
    p, s, chi, dof = wfit([NUF(om) for om in oms], [y["L"] for y in ys], [y["se"] for y in ys])
    m("vpNuFiveTt", pmf(p, s))
    m("vpNuFiveTtChi", chi, "{:.1f}")


def v19_stab(C):
    """paper/scripts/v19_numbers.py (qStabN): the quoted conditions at omega >= 1.98 whose seed-only control (G10) is
    stable, the registered cell (24 x 24 without a mean flow at 1.99) left out and required unstable."""
    import v19_analysis as V19
    st = [V19.verdict(r) for r in C.rows if r["spec"]["blk"] == "G10"]
    if len(st) != 38:
        raise Missing(f"G10: {len(st)} of 38")
    ref = [x for x in st if x["N"] == 24 and abs(x["delta"] - 0.01) < 1e-6 and x["flow"] == "rest"]
    q = [x for x in st if x not in ref]
    assert len(ref) == 2 and not any(x["stable"] for x in ref) and all(x["stable"] for x in q)
    m("vqStabN", str(len(q)))


def v16_L_both(C):
    """paper/scripts/v16_numbers.py L(): the rows over both relaxation rates (G3 at 1.95 and 1.98, both formats)."""
    import v16_analysis as L16
    rows = [r for r in C.rows if r["spec"]["blk"] == "G3"]
    if len(rows) != 54:
        raise Missing(f"G3: {len(rows)} of 54")
    out, md = {}, []
    L16.block_L([dict(r, spec=dict(r["spec"], blk="L")) for r in rows if not any(flow(r["spec"]))], out, md)
    v = out["L"]["verdicts"]
    rng("vuLsd", v["L1"]["ratios"])
    rng("vuLth", v["L3"]["ratios"])
    rng("vuLmixr", v["L5"]["ratios"] + v["L5"]["ratios_0.02"])
    # L7 is BF16 in v16_analysis; criterion G3 of notes/v21-prereg.md adds FP16 with the same ratio
    c16 = {(d["prec"], d["N"], round(d["om"], 3)): d for d in out["L"]["rows"] if d["arm"] == "16-bit corr"}
    fp = [c16[("fp16", n, 1.98)]["sd_a"] / c16[("fp16", n, 1.95)]["sd_a"] for n in (16, 24, 48, 96)]
    rng("vuLnu", v["L7"]["ratios"] + fp)


_S3 = {}


def s3():
    """The stage-3 values of scripts/v21b_s3_analysis.py (computed once)."""
    if not _S3:
        import v21b_s3_analysis as S
        if not os.path.exists(os.path.join(ROOT, "results", "v21b_s3.jsonl.gz")):
            raise Missing("results/v21b_s3.jsonl.gz")
        _S3.update(S.compute())
    return _S3


def stage3_walk(C):
    """v13d T3 and T1 (v13_numbers.walk), v13s (square), v13c A, and sr_law T6, on G11, G13, G2 and their kicks."""
    L, Q = s3()["G11"], s3()["G13"]
    lo, hi = 0.05, 2.0  # the window of theta_pred registered in notes/v21b-prereg.md (11.4)
    win = [p for p in L["points"] if lo <= p["theta_pred"] <= hi]
    assert len(win) == L["window_n"]
    m("vxTwinLo", lo, "{:g}")
    m("vxTwinHi", hi, "{:g}")
    m("vxTwinN", str(len(win)))
    m("vxTcells", str(len(L["points"])))  # every G11 condition (format, N, omega, collision)
    out = [p["theta_rms"] / p["theta_pred"] for p in L["points"] if not lo <= p["theta_pred"] <= hi]
    assert len(out) + len(win) == len(L["points"])
    m("vxToutIn", str(sum(1 / 1.5 <= x <= 1.5 for x in out)))  # outside the window, within a factor of 1.5
    m("vxToutOut", str(sum(not 1 / 1.5 <= x <= 1.5 for x in out)))
    m("vxToutMax", sg(max(max(out), 1 / min(out))))  # the largest factor, either way
    m("vxTthree", f"{L['within_1.5']}\\text{{ of }}{L['window_n']}")
    rng("vxTthrrng", [p["theta_rms"] for p in win], "{:.2g}")
    rng("vxTthrom", [p["om"] for p in win])
    rng("vxTstd", L["Tstd_range"])
    m("vxTcorr", L["Tcorr"], "{:.4f}")  # {:.3f} of v13 would print 1.000
    m("vxTreps", str(L["reps"]))
    import v21b_s3_analysis as S  # the replicas of Fig. 2(a) whose theta and k X have opposite signs
    R = S.Rec(S.load("v21b_s3.jsonl.gz") + S.load("v21b_runs.jsonl.gz"))
    opp = n_rep = 0
    for prec in S.FMTS:
        for n, om in S.LINE:
            for coll in ("std", "proj"):
                r, _ = S.line_rec(R, prec, n, om, coll)
                th, kx = np.asarray(S.theta_end(r), float), np.asarray(S.kx_end(r), float)
                opp += int(np.sum(np.sign(th) != np.sign(kx)))
                n_rep += len(th)
    assert n_rep == L["reps"], (n_rep, L["reps"])
    m("vxTopp", str(opp))
    pj = [x for x in Q["rows"] if x["coll"] == "proj"]  # the text counts the delta-form collision
    m("vxSqpass", f"{Q['proj_in']}\\text{{ of }}{Q['proj_n']}")
    rng("vxSqN", [x["N"] for x in pj], "{:.0f}")
    rng("vxSqom", [x["om"] for x in pj])
    a = [x["slope"] for x in Q["Aa"]]
    m("vxAa", f"{min(a):.2f}\\text{{ to }}{max(a):.2f}")
    # T6 (registered estimator): every cell with an sd, both collisions; BF16 the geometric mean per collision and omega
    T6 = L["T6"]
    k = T6["std all"]["in"] + T6["proj all"]["in"]
    n = T6["std all"]["n"] + T6["proj all"]["n"]
    r = [p["t6"]["ratio"] for p in L["points"] if math.isfinite(p["t6"]["ratio"])]
    m("vxTsix", 100 * k / n, "{:.0f}")
    m("vxTsixn", str(n))
    m("vxTsixgm", math.exp(sum(math.log(x) for x in r) / len(r)))
    rng("vqTsixB", [v["gm"] for q, v in T6.items() if q.split()[1:2] == ["bf16"] and len(q.split()) == 3], "{:.1f}")
    # not registered: T6 on the modulus alone (json only)
    T6m = L["T6_mod"]
    rm = [p["t6_mod"]["ratio"] for p in L["points"]]
    m("vxTsixMod", 100 * (T6m["std all"]["in"] + T6m["proj all"]["in"]) / len(rm), "{:.0f}")
    m("vxTsixMognm", math.exp(sum(math.log(x) for x in rm) / len(rm)))
    rng("vxTsixModgmr", [v["gm"] for q, v in T6m.items() if len(q.split()) == 3])


def stage3_square(C):
    """v14 V b, c and P1, v14 R-free attribution, M T (v14_numbers) and v15_2 (vvStoreRat), on G13k, G14, G2."""
    K, A = s3()["G13k"], s3()["G14"]
    rng("vyPD", K["PD"])
    rng("vyKapB", K["kapB"], "{:.0f}")
    rng("vyDB", K["DB"], "{:.0f}")
    rng("vyKapR", K["kapR"])
    rng("vyDR", K["DR"])
    rng("vyAccTh", A["range"])
    m("vyAccIn", str(A["in"]))
    m("vyAccMed", A["median"])
    m("vtAccN", str(A["n"]))
    rng("vyCorr", A["corr_range"])
    exc = [x for x in A["rtn_bgk"] if x["N"] == 24 and abs(x["om"] - 1.95) < 0.01 and tuple(x["flow"]) == (0.0, 0.08)]
    assert len(exc) == 1
    rng("vyRtnBgkA", [x["loss_pct"] for x in A["rtn_bgk"] if x is not exc[0]], "{:.0f}")  # the other seven (C4)
    m("vyRtnBgkExc", exc[0]["loss_pct"], "{:.0f}")  # 24 x 24 at 1.95, flow across
    rng("vyStoreAmp", A["store_bf16"], "{:.1f}")
    b = {(x["N"], round(x["om"], 2)): x["loss_pct"] for x in A["store"] if x["prec"] == "bf16"}
    h = {(x["N"], round(x["om"], 2)): x["loss_pct"] for x in A["store"] if x["prec"] == "fp16"}
    m("vvStoreRat", min(b[q] / h[q] for q in b), "{:.0f}")  # cell by cell (C3); not v15_2's across-cell estimator


def stage3_steps(C):
    """v16 W (v16_numbers.w), v11 K1c growth of kappa (v13_numbers.shared), v14 W a TRT kappa, on G15 and G15m."""
    W = s3()["G15"]
    m("vuWin", f"{W['W1']['in']}\\text{{ of }}{W['W1']['n']}")
    rng("vuWinc", W["W1"]["range"])
    rng("vuWbgkD", W["bgkD"], "{:.0f}")
    rng("vuWbgkM", W["bgkM"], "{:.0f}")
    rng("vuWbgkK", W["bgkK"], "{:.0f}")
    rng("vuWtrtD", W["trtD"], "{:.1f}")
    rng("vuWtrtM", W["trtM"], "{:.0f}")
    rng("vuWtrtK", W["trtK"], "{:.1f}")
    mx = [d for d in W["rows"] if d["arm"] == "mixed proj/bgk" and (d["lamt"] == 0.6 or d["om"] >= 1.9)]
    rng("vuWctlLate", [d[a] / d[b] for d in mx for a, b in (("Dy", "floor_y"), ("Dx", "floor_x"), ("Dm", "floor_m"),
                                                             ("kappa", "kappa_floor"))])  # at 0.6 and at >= 1.9
    rng("vxkgrow", [v for q, v in W["kgrow"].items() if q.startswith("std/")], "{:.1f}")
    rng("vvTrtK", [d["kappa"] / (2 - d["om"]) for d in W["rows"] if d["blk"] == "G15m" and d["lamt"] == 0.0])  # C5


def _const(path, pat):
    """An integer constant of a run driver, read from its source (the records keep the states, not the draws)."""
    import re
    with open(os.path.join(ROOT, "scripts", path), encoding="utf-8") as fh:
        return [int(x) for x in re.search(pat, fh.read(), re.M).groups()]


def table_counts(C):
    """Counts of the run table: kicks and single steps (G11k, G13k, G15, G15m), G1s, G4 and G7 at U = 0.02."""
    rm, = _const("v14_highomega.py", r"^RM = (\d+)")  # draws per state of vc_one
    ws, wd = _const("v16_runs.py", r"^W_STATES, W_DRAWS = (\d+), (\d+)")  # states and draws of w_one
    s3()  # raises Missing without the stage-3 records
    import v21b_s3_analysis as S
    kb = ("G11k", "G13k", "G15", "G15m")
    st = {r["spec"]["reps"] for r in S.load("v21b_s3.jsonl.gz") if r["spec"]["blk"] in kb}
    assert st == {ws} and rm == wd, (st, ws, rm, wd)
    m("vtKickStates", str(ws))
    m("vtKickDraws", str(wd))
    al = [C.find("G1s", "bf16", n, n, OA, ALONG)["spec"]["reps"] for n in (24, 38, 66, 96)]
    m("vtAlongReps", ", ".join(map(str, al)))  # N = 24, 38, 66, 96, as the table row
    ln = []
    for om, fl in ((OA, CROSS), (OB, CROSS), (OC, CROSS)):
        rs = C.find("G4", "bf16", 1, 24, om, fl, many=True)
        rs = [r for r in rs if r["spec"].get("arith") is None]
        ln.append(sum(r["spec"]["reps"] for r in rs))
    for om, fl, n in ((OB, REST, ln[1]), (OB, ALONG, ln[1]), (OC, REST, ln[2])):  # every flow at an omega: one count
        rs = [r for r in C.find("G4", "bf16", 1, 24, om, fl, many=True) if r["spec"].get("arith") is None]
        assert sum(r["spec"]["reps"] for r in rs) == n
    m("vtLineReps", "; ".join(map(str, ln)))  # per arm at omega_A; omega_B; omega_C, as the table row
    m("vtUlowReps", str(C.find("G7", "bf16", 24, 24, OB, CROSS, U=0.02)["spec"]["reps"]))


BLOCKS = [
    ("v20 loss at 1.95 (G1)", 1, v20_loss_1, ["vpLacrRes", "vpRestZ"]),
    ("v15.1 A at 1.95 (G1)", 1, v15_1_A, ["vwPmB", "vwPmH", "vwSdTol", "vwCfTol", "vwRcBlo", "vwRcBhi", "vwRcHlo",
                                          "vwRcHhi", "vwNsB", "vwNsH", "vtSdBad", "vtSdBadN", "vtSdBadR", "vtAlongM",
                                          "vtAlongF", "vqRfRestS", "vqRfRestM", "vqRfRestMN"]),
    ("v15.2 recheck A at 1.95 (G1, all 24 pairs)", 1, v15_2_A,
     ["vwNpair", "vtPairN", "vvPoolM", "vvPoolMre", "vvPoolMlo", "vvPoolMhi", "vvPoolMbf", "vvPoolMfp", "vvAbsF",
      "vqFmean", "vqFreI", "vqFlo", "vqFhi", "vqFbf", "vqFfp", "vqFsTop", "vqFsLast", "vvPoolMrec", "vvPoolMbfrec",
      "vvPoolMfprec", "vqFrec", "vqFbfrec", "vqFfprec", "vqFrecNa", "vqFrecNb", "vqFrecNc", "vqFrecNd",
      "vvPoolMbfreI", "vvPoolMfpreI"]),
    ("v15.1 correction (G1, G2)", 1, v15_1_corr, ["vwRuB", "vwRuH", "vwPcrossMom", "vwCorrF", "vwMassN",
                                                 "vwMassSlope", "vwMassCorr", "vwMassTh"]),
    ("v15.2 Z1 (G8)", 1, v15_2_Z, ["vvZm"]),
    ("v16 L, M, R at 1.95 (G3, G5)", 1, v16_LMR,
     ["vuLpB", "vuLpH", "vuLnsB", "vuLnsH", "vuLRbf", "vuLRfp", "vuLmix", "vuLwalk", "vuLred", "vuMslope", "vuMcorr",
      "vuMred", "vtMslopeLo", "vuRp", "vuRbfLast", "vuRrateLast", "vuRrate", "vuRfpRat"]),
    ("RtN on N x N, delta form, at rest (G5)", 1, rtn_nxn, ["vyRtnNNb", "vyRtnNNh"]),
    ("RtN with BGK on 1 x N, H1 (G5)", 1, rtn_bgk_line, ["vuRbgkRate"]),
    ("Reynolds numbers of the N x N comparisons (G1)", 2, re_nn, ["vqReNN"]),
    ("v18 Taylor-Green vortex (G9)", 1, v18_tgv,
     ["vsMBf", "vsFBf", "vsMFp", "vsFFp", "vqFtTop", "vqFtBot", "vqTgZ", "vqTgSeed"]),
    ("v15.2 S along x (G1s, G1)", 1, v15_2_S, ["vqAlong", "vqAlongP", "vqAlongPi", "vqAlongN"]),
    ("v16 L over 1.95 and 1.98 (G3)", 2, v16_L_both, ["vuLsd", "vuLth", "vuLmixr", "vuLnu"]),
    ("v17 at 1.98 and 1.99 (G1, G7)", 2, v17_stage2,
     ["vtLossB", "vtRestB", "vtRatB", "vtNtwoX", "vtNtwoR", "vtNfiveB", "vtUone", "vtDivT", "vtDivComp", "vtFpRm",
      "vtFpRf", "vtCfTolB"]),
    ("v19 at 1.98 (G1, G4, G7)", 2, v19_stage2, ["vqLz", "vqFpL", "vqFpPred", "vqQK", "vqQR"]),
    ("v19 stability controls (G10)", 2, v19_stab, ["vqStabN"]),
    ("v21 text, stage 2 (G1 at 1.95-1.99)", 2, stage2_new,
     ["vtNtwoXc", "vqFpOrder", "vtFpRmRest", "vtFpRmCross", "vtRatBRest", "vtFpRmRestA", "vtFpRmCrossA",
      "vtRatBRestA", "vtRatBCrossA", "vqFpCrR", "vqFpCrX", "vpRatCrN",
      "vpRatCrAll", "vpRatCrL", "vpRatCrRest", "vpRatCrRestN", "vtRestC", "vpNuFiveTt",
      "vpNuFiveTtChi"]),
    ("v21b stage 3: the walk (G11, G13, G2, G11k, G13k)", 3, stage3_walk,
     ["vxTwinLo", "vxTwinHi", "vxTwinN", "vxTcells", "vxToutIn", "vxToutOut", "vxToutMax",
      "vxTthree", "vxTthrrng", "vxTthrom", "vxTstd", "vxTcorr", "vxTreps", "vxTopp", "vxSqpass", "vxSqN", "vxSqom", "vxAa",
      "vxTsix", "vxTsixn", "vxTsixgm", "vqTsixB", "vxTsixMod", "vxTsixMognm", "vxTsixModgmr"]),
    ("v21b stage 3: attribution and RtN on N x N (G13k, G14, G2)", 3, stage3_square,
     ["vyPD", "vyKapB", "vyDB", "vyKapR", "vyDR", "vyAccTh", "vyAccIn", "vyAccMed", "vtAccN", "vyCorr", "vyRtnBgkA",
      "vyRtnBgkExc", "vyStoreAmp", "vvStoreRat"]),
    ("v21b run table: replica and draw counts (G1s, G4, G7, G11k, G13k, G15, G15m)", 3, table_counts,
     ["vtKickStates", "vtKickDraws", "vtAlongReps", "vtLineReps", "vtUlowReps"]),
    ("v21b stage 3: single steps (G15, G15m)", 3, stage3_steps,
     ["vuWin", "vuWinc", "vuWbgkD", "vuWbgkM", "vuWbgkK", "vuWtrtD", "vuWtrtM", "vuWtrtK", "vuWctlLate",
      "vxkgrow", "vvTrtK"]),
    ("v20 (G1 at every omega, G7)", 2, v20_stage2,
     ["vpEps", "vpEpsChi", "vpEpsSub", "vpEpsSubV", "vpNu", "vpNuChi", "vpNuFive", "vpNuFiveChi", "vpNuTt", "vpMixMax",
      "vpMixMed", "vpMixN", "vpKsch", "vpEstDB", "vpEstDH", "vpTrend", "vpNear", "vpRU", "vpLossCr", "vpMixCr",
      "vpShareCr", "vpRatCr", "vpFpFirst", "vpFpSub", "vpPLs", "vpPLm", "vpPLu", "vpPx", "vpCorr", "vpTrk",
      "vpGsRate", "vpGsShare", "vpWaveLate"]),
]


# Pending macros that no block above computes yet: the stage whose records they need (the groups of
# notes/v21b-prereg.md), and the three whose generated value stands because no record of a collision enters them.
LATER = {
    "none: the generated value stands (no collision enters it); delete its line in v21_pending.tex":
        "vtNsPred vvZpairHN vvZpairBmax",
}


def write_verdicts():
    """results/v21_text_verdicts.md: the registered tests on printed values whose verdict only the text stated."""
    out = ["# v21b: registered tests on printed values",
           "",
           "Generated by `paper/scripts/v21_numbers.py` from `results/v21b_runs.jsonl.gz`, with the estimators of the",
           "printed macros; do not edit. The same entries are under \"verdicts\" in `paper/data/v21_numbers.json`.",
           "Until v21.1.62 these verdicts were stated only in `paper/main.tex`.", ""]
    for key, v in VERD.items():
        out += [f"## {key}: {v['verdict']}", "", f"- criterion: {v['criterion']}",
                "- macros: " + ", ".join(f"`\\{x}`" for x in v["macros"]),
                f"- inside: {v['inside']} of {v['of']} (needed {v['need']})"]
        out += [f"- {k}: {x}" for k, x in v.items()
                if k not in ("criterion", "band", "need", "inside", "of", "verdict", "macros", "cells")]
        out.append("")
        if "band" in v:
            out += [f"| cell | value | inside [{v['band'][0]}, {v['band'][1]}] |", "|---|---|---|"]
            out += [f"| {c} | {x:.3f} | {'yes' if v['band'][0] <= x <= v['band'][1] else 'no'} |"
                    for c, x in v["cells"]]
        else:
            out += ["| flow | L FP16, % | L BF16, % | bound L(BF16)/16 | first order /8 | second order /64 | inside |",
                    "|---|---|---|---|---|---|---|"]
            out += [f"| {x['flow']} | {x['L_fp16']:.3f} ± {x['se_fp16']:.3f} | {x['L_bf16']:.3f} | {x['bound']:.3f} "
                    f"| {x['first']:.3f} | {x['second']:.3f} | {'yes' if x['in'] else 'no'} |" for x in v["cells"]]
        out.append("")
    with open(os.path.join(ROOT, "results", "v21_text_verdicts.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    C = Cells(read())
    for name, stage, fn, macros in BLOCKS:
        block(name, stage, fn, C, macros)
    for why, names in LATER.items():
        for k in names.split():
            assert k not in M and k not in WAIT, k
            WAIT[k] = why
    with open(os.path.join(ROOT, "paper", "v21_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("% generated by paper/scripts/v21_numbers.py from results/v21b_runs.jsonl.gz; do not edit.\n"
                 "% Read after v21_pending.tex: each line replaces the TBD of its macro.\n")
        for k in sorted(M):
            if k in JSON_ONLY:
                continue
            if k in NEW:  # defined only in v21_pending.tex: keep this file valid without it
                fh.write(f"\\providecommand{{\\{k}}}{{}}")
            fh.write(f"\\renewcommand{{\\{k}}}{{{M[k]}}}\n")
    with open(os.path.join(ROOT, "paper", "data", "v21_numbers.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"values": M, "source": SRC, "waiting": WAIT, "json_only": sorted(JSON_ONLY), "verdicts": VERD},
                  fh, indent=1, ensure_ascii=False)
    write_verdicts()
    print(len(M) - len(JSON_ONLY & set(M)), "macros written;", len(JSON_ONLY & set(M)), "in the json only;", len(WAIT),
          "waiting")


if __name__ == "__main__":
    main()

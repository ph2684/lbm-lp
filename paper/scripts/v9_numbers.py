"""Numbers of the v9 manuscript, read from committed result files (nothing typed by hand).

    uv run --no-project --with numpy python paper/scripts/v9_numbers.py
        -> paper/data/v9_numbers.json, paper/data/v9_numbers.md, paper/v9_numbers.tex (LaTeX macros \\vn...)

Sources: results/{q_pin_fit,ftcs_gap,omega_one,quad_decomp_fit,kinetic_collapse,kinetic_prereg,tgv_crossover,
theory_decouple,fp32_map}.json, the design points assembled by scripts/kinetic_collapse.load(), and paper/data/v8_numbers.json
(rounding modes, amplitude scans, TRT) for the paragraphs carried over from v8.1.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import kinetic_collapse as KC  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
FMT = {"fp16": "H", "bf16": "B"}  # macro suffix per format


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


M = {}  # macro name -> LaTeX string
D = {}  # json record


def m(name, val, fmt="{:.2f}"):
    assert name.isalpha(), name
    s = fmt.format(val) if not isinstance(val, str) else val
    M[name] = s
    D[name] = val if not isinstance(val, (np.floating, np.integer)) else float(val)
    return val


def rng(name, lo, hi, fmt="{:.2f}"):
    """A range usable in text and in math: an en dash, or 'to' when the lower end is negative."""
    sep = r"\text{ to }" if lo < 0 else r"\text{--}"
    M[name] = f"{fmt.format(lo)}{sep}{fmt.format(hi)}"
    D[name] = [float(lo), float(hi)]


def sci(name, val):
    e = int(math.floor(math.log10(abs(val))))
    c = val / 10**e
    m(name, rf"{c:.0f}\times10^{{{e}}}" if round(c) != 1 else f"10^{{{e}}}")


# ---------------------------------------------------------------- FD control ------------------------------------
def chi_ftcs():
    """Pooled FD step chi*_F(nu), first-difference form (variant d), both formats: a quadratic in ln nu fitted to the
    beta = -1/2 crossings of the filled gap (rms 0.04), held constant beyond the measured nu range."""
    pts = sorted((s["nu_star"], s["chi_star"]) for s in rj("results", "ftcs_gap.json")["series"]
                 if s["var"] == "d" and s["chi_star"])
    lnu = np.log([p[0] for p in pts])
    c = np.polyfit(lnu, [p[1] for p in pts], 2)
    lo, hi = lnu.min(), lnu.max()
    return lambda nu: np.polyval(c, np.clip(np.log(nu), lo, hi)), pts


def fd():
    g = rj("results", "ftcs_gap.json")
    ser = [s for s in g["series"] if s["var"] == "d" and s["chi_star"]]
    lo = [s["chi_star"] for s in ser if s["nu_star"] <= 0.04]
    hi = [s["chi_star"] for s in ser if s["nu_star"] >= 0.2]
    rng("vnFDlow", min(lo), max(lo))
    rng("vnFDhigh", min(hi), max(hi))
    m("vnFDKnSplit", 3 * 0.04)  # cell-Knudsen abscissa of the FD control, 3 nu dt/dx^2
    m("vnFDKnHigh", 3 * float(np.mean([s["nu_star"] for s in ser if s["nu_star"] >= 0.2])), "{:.2f}")
    sl = next(s for s in g["slope"] if s["prec"] == "both" and s["var"] == "d")
    m("vnFDq", sl["q"])
    rng("vnFDqci", *sl["q95"])
    m("vnFDrows", len(g["rows"]), "{:d}")
    nu = [s["nu_star"] for s in ser]
    m("vnFDnulo", min(nu), "{:.1g}")
    m("vnFDnuhi", max(nu), "{:.2f}")


# ---------------------------------------------------------------- shear-wave fits (q pin) ------------------------
def qpin():
    q = rj("results", "q_pin_fit.json")
    fits = {(f["set"], f["prec"]): f for f in q["fits"]}
    for p, s in FMT.items():
        o = fits[("old (36)", p)]
        a = fits[("old + new, omega >= 1", p)]
        n = fits[("new only, omega >= 1", p)]
        al = fits[("old + new", p)]
        m("vnOldq" + s, o["q"])
        rng("vnOldqci" + s, *o["q95"])
        m("vnOldX" + s, o["X0"] / (3 ** 0.5))  # X0 for chi* = X0 sqrt(Kn), Kn = 3 nu
        m("vnq" + s, a["q"])
        rng("vnqci" + s, *a["q95"])
        m("vnX" + s, a["X0"] / (3 ** 0.5))
        rng("vnXci" + s, *[x / (3 ** 0.5) for x in a["X095"]])
        m("vnN" + s, a["n"], "{:d}")
        m("vnNnew" + s, n["n"], "{:d}")
        m("vnAllq" + s, al["q"])
        rng("vnAllqci" + s, *al["q95"])
        m("vnAllX" + s, al["X0"])
        m("vnAllN" + s, al["n"], "{:d}")
        m("vnAllrms" + s, al["rms_q"])
        m("vnrmsHalf" + s, a["rms_fixed"]["0.5"], "{:.3f}")
        m("vnrmsZero" + s, a["rms_fixed"]["0"], "{:.3f}")
        m("vnrmsOne" + s, a["rms_fixed"]["1"], "{:.3f}")
        D["fits_" + p] = {"old": o, "ge1": a, "new_ge1": n, "all": al}
        pr = next(r for r in q["predict"] if r["prec"] == p and r["omega_ge_1"])
        m("vnPredZero" + s, pr["rms"][0], "{:.3f}")
        m("vnPredHalf" + s, pr["rms"][1], "{:.3f}")
        m("vnPredOne" + s, pr["rms"][2], "{:.3f}")
        m("vnPredN" + s, pr["n"], "{:d}")
        m("vnPgeOne" + s, a["P_q_ge_1"], "{:.3f}")
        m("vnPleZero" + s, a["P_q_le_0"], "{:.3f}")


# ---------------------------------------------------------------- all-omega collapse -----------------------------
def collapse(rows):
    k = rj("results", "kinetic_collapse.json")
    ou = k["scores"]["chi g2^(1/2) (OU rms)"]
    base = k["scores"]["chi/sqrt(nu)"]
    m("vnOUH", ou["par"]["fp16"]["V0"])
    m("vnOUB", ou["par"]["bf16"]["V0"])
    m("vnOUsc", ou["xscatter"])
    rng("vnOUscci", *ou["xscatter_ci"])
    m("vnSqsc", base["xscatter"])
    rng("vnSqscci", *base["xscatter_ci"])
    rng("vnOUdiffci", *ou["diff_vs_base_ci"])
    m("vnOUrmshi", ou["rms_beta_hi"], "{:.3f}")
    m("vnSqrmshi", base["rms_beta_hi"], "{:.3f}")
    m("vnOUrmslo", ou["rms_beta_lo"], "{:.3f}")
    m("vnSqrmslo", base["rms_beta_lo"], "{:.3f}")
    mk = k["models"]["OU dither, measured kick s ~ omega^b: chi omega^b [omega(2-omega)]^-1/2"]
    m("vnMKrmshi", mk["hi"], "{:.3f}")
    m("vnMKrmslo", mk["lo"], "{:.3f}")
    ts = k["models"]["two-stage Croci-Giles: chi max(omega, 2|1-omega|)/sigma"]
    m("vnTwoStagesc", ts["xscatter"])
    pn = k["profiles"]["nu"]
    m("vnBestq", pn["best"])
    rng("vnBestqci", *pn["best_ci"])
    m("vnBestqsc", min(pn["xscatter"]))
    m("vnNcross", len(k["crossings"]), "{:d}")
    lo = [c for c in k["crossings"] if c["omega"] < 0.65]
    m("vnLowCross", sorted(c["line"] for c in lo)[len(lo) // 2])
    rng("vnLowCrossOm", min(c["omega"] for c in lo), max(c["omega"] for c in lo))
    m("vnSpreadOm", k["window_spread"]["ln_omega"])
    m("vnSpreadN", k["window_spread"]["ln_n"])
    m("vnWindows", len(k["window_centres"]), "{:d}")
    m("vnRows", len(rows), "{:d}")
    fitrows = [r for r in rows if not r["omega1"] and KC.CHI_RANGE[0] <= r["chi"] <= KC.CHI_RANGE[1]]
    m("vnFitRows", len(fitrows), "{:d}")
    om = [r["omega"] for r in rows]
    m("vnOmlo", min(om))
    m("vnOmhi", max(om), "{:.3f}")
    # Navier-Stokes check below omega = 1: exact eigenvalue against nu k^2
    dev = []
    for r in k["ns"]:
        nu = (1 / r["omega"] - 0.5) / 3
        kk = 2 * math.pi / r["n"]
        if r["omega"] < 1:
            dev.append(abs(r["eig"]))
    m("vnNSdev", 100 * max(dev), "{:.1f}")
    sci("vnNSmeas", max(abs(r["meas_vs_eig"]) for r in k["ns"] if r.get("meas_vs_eig") is not None))
    # kick law and split
    for p, s in FMT.items():
        m("vnKickb" + s, k["kick_law"][p]["b"])
        m("vnKicka" + s, k["kick_law"][p]["s_at_1"])
    ks = k["kick_split"]
    s05 = [r["s"]["all"] for r in ks if abs(r["omega0"] - 0.5) < 1e-9]
    s19 = [r["s"]["all"] for r in ks if abs(r["omega0"] - 1.9) < 1e-9]
    rng("vnKickHalf", min(s05), max(s05))
    rng("vnKickNineteen", min(s19), max(s19))
    at1 = [r for r in ks if abs(r["omega0"] - 1.0) < 1e-9]
    m("vnMemOne", max(max(r["s"]["bracket"], r["s"]["final"]) for r in at1), "{:.0g}" if True else "")
    off = [r for r in ks if abs(r["omega0"] - 1.0) > 1e-9]
    rng("vnFinalOff", min(r["s"]["final"] for r in off), max(r["s"]["final"] for r in off))
    # omega = 1 exactly
    o1 = k["omega1"]
    for p, s in FMT.items():
        st = [r["chi"] for r in o1 if r["prec"] == p and r["beta"] < -0.999]
        m("vnOneStall" + s, max(st), "{:.1f}")
    D["omega1"] = o1


# ---------------------------------------------------------------- omega = 1 neighbours and split variant ---------
def omega_one():
    rows = rj("results", "omega_one.json")["rows"]
    full = {(r["prec"], r["chi0"], r["omega"]): r for r in rows if r["var"] == "full"}
    for om, nm in ((0.98, "Lo"), (1.0, "One"), (1.02, "Hi")):
        m("vnNb" + nm, full[("fp16", 1.4, om)]["beta"])
    sp = [r for r in rows if r["var"] == "split" and r["omega"] >= 0.98]
    m("vnSplitStall", sum(r["beta"] < -0.999 for r in sp), "{:d}")
    m("vnSplitN", len(sp), "{:d}")
    lo = [(r, full[(r["prec"], r["chi0"], r["omega"])]) for r in rows
          if r["var"] == "split" and r["omega"] <= 0.85 and r["chi0"] == 1.4 and r["prec"] == "fp16"]
    m("vnSplitBelow", max(abs(a["beta"] - b["beta"]) for a, b in lo))
    D["omega_one_rows"] = rows


# ---------------------------------------------------------------- quadratic-term decomposition --------------------
def quad():
    q = rj("results", "quad_decomp_fit.json")
    sets = {"fp16": "fp16 S60 + EXT", "bf16": "bf16 S60 + BX + EXT"}
    for p, s in FMT.items():
        st = q["steps"]
        mix = st[f"{sets[p]} full->C"]
        own = st[f"{sets[p]} C->exact"]
        mass = st[f"{sets[p]} exact->AE"]
        rem = st[f"{sets[p]} AE->linear"]
        tot = st[f"{sets[p]} full->linear"]
        m("vnMix" + s, 100 * mix["share"], "{:.0f}")
        m("vnOwn" + s, 100 * own["share"], "{:.0f}")
        m("vnMass" + s, 100 * mass["share"], "{:.0f}")
        m("vnRem" + s, 100 * rem["share"], "{:.0f}")
        m("vnTot" + s, math.exp(tot["dlnx0"]), "{:.1f}")
        D["quad_" + p] = {"mix": mix, "own": own, "mass": mass, "rem": rem, "tot": tot}
    D["quad_steps_keys"] = list(q["steps"])


# ---------------------------------------------------------------- sigma = k/4 teeth ---------------------------------
def prereg():
    p = rj("results", "kinetic_prereg.json")
    for f, s in FMT.items():
        v = p["verdict"][f]
        m("vnTpos" + s, v["T_pos"], "{:d}")
        m("vnT" + s, v["T"], "{:d}")
        m("vnCpos" + s, v["C_pos"], "{:d}")
        m("vnC" + s, v["C"], "{:d}")
        sci("vnTp" + s, v["p"])
        m("vnVerdict" + s, v["verdict"])
    m("vnOverall", p["overall"])
    m("vnRho", p["spearman"]["rho"])
    m("vnRhoN", p["spearman"]["n"], "{:d}")
    seg = p["drift"]["segments"]
    neg = sum(s["slope"] < 0 for s in seg)
    m("vnDriftNeg", neg, "{:d}")
    m("vnDriftN", len(seg), "{:d}")
    pb = sum(math.comb(len(seg), i) for i in range(neg, len(seg) + 1)) / 2 ** len(seg)
    sci("vnDriftP", pb)
    ex = [r for r in p["positions"] if r["kind"] == "extra" and not r["saturated"]]
    m("vnExtraPos", sum(r["positive"] for r in ex), "{:d}")
    m("vnExtraN", len(ex), "{:d}")
    one = [r for r in p["positions"] if r["kind"] == "tooth" and abs(r["sigma0"] - 1) < 1e-9]
    m("vnSigOneSat", sum(r["saturated"] for r in one), "{:d}")
    m("vnSigOneN", len(one), "{:d}")
    q4 = [r for r in p["positions"] if r["kind"] == "tooth" and r["prec"] == "bf16"
          and abs(r["sigma0"] - 0.25) < 1e-9 and not r["saturated"]]
    m("vnBQuarterPos", sum(r["positive"] for r in q4), "{:d}")
    m("vnBQuarterN", len(q4), "{:d}")
    tj = [r["jump"] for r in p["positions"] if r["kind"] == "tooth" and r["positive"]]
    rng("vnToothJump", min(tj), max(tj))
    D["prereg_positions"] = p["positions"]


# ---------------------------------------------------------------- TGV --------------------------------------------
def tgv():
    """Taylor-Green vortex (results/tgv_crossover.json, classified as in scripts/tgv_crossover.py; v8 + v9 rows).
    The note's X = chi/sqrt(nu); the manuscript variable is chi/sqrt(Kn) = X/sqrt(3)."""
    import tgv_crossover as T
    rows = rj("results", "tgv_crossover.json")
    small = {"fp16": 0.354, "bf16": 0.25}  # X limits of the small-chi counts in notes/tgv-crossover.md, Result 3
    lo_all, hi_all = [], []
    for p, s in FMT.items():
        R = [r for r in rows if r["prec"] == p]
        reg = [r for r in R if T.classify(r) == "regular"]
        m("vnTGVreg" + s, len(reg), "{:d}")
        m("vnTGVall" + s, len(R), "{:d}")
        lo = min(reg, key=lambda r: r["beta"])
        m("vnTGVmin" + s, lo["beta"])
        m("vnTGVX" + s, lo["chi"] / math.sqrt(3 * lo["nu"]), "{:.3f}" if lo["chi"] / math.sqrt(3 * lo["nu"]) < 0.1 else "{:.2f}")
        S = [r for r in R if r["chi"] / math.sqrt(r["nu"]) <= small[p] + 1e-3]
        m("vnTGVsmallN" + s, len(S), "{:d}")
        m("vnTGVsmallGrow" + s, sum(T.classify(r) == "growth" for r in S), "{:d}")
        m("vnTGVsmallX" + s, small[p] / math.sqrt(3))
        # the plateau rows: regular rows at chi/sqrt(Kn) <= 0.41 (X <= 0.71), the single full-stall row excluded
        pl = [r["beta"] for r in reg if r["chi"] / math.sqrt(r["nu"]) <= 0.71 + 1e-3 and r["beta"] > -0.9]
        lo_all.append(min(pl))
        hi_all.append(max(pl))
    rng("vnTGVplateau", min(lo_all), max(hi_all))
    v = rj("results", "tgv_crossover_fit.json")["v9"]
    f = v["fp16 v8 + v9"]["floor"]
    m("vnTGVbinfH", -f["b_inf"])
    rng("vnTGVbinfciH", -f["b_inf_boot68"][1], -f["b_inf_boot68"][0])
    m("vnTGVcapB", 100 * v["bf16 v8 + v9"]["floor"]["b_inf_at_cap"], "{:.0f}")


def fp32():
    """binary32 map (results/fp32_map.json, scripts/fp32_map.py): main set at U/eps_u matched to binary16 at
    U = 1e-2, the cross-check at U = 1e-2, the sigma-hat = k/4 stencils and the FTCS control."""
    from theory_fit import fit
    J = rj("results", "fp32_map.json")
    rows = [r for r in J["fp32_rows"] if r["beta"] is not None]
    U = rows[0]["U"]
    assert all(r["U"] == U for r in rows)
    m("vnSUeps", U / 2.0**-24, "{:.0f}")
    m("vnSbinades", math.log2(EPS["fp16"] / 2.0**-24), "{:.0f}")
    k = J["kn"]
    for p, s in (("fp16", "H"), ("bf16", "B"), ("fp32", "S")):
        m("vnKnq" + s, k[p]["q"])
        rng("vnKnqci" + s, *k[p]["q95"])
        m("vnKnA" + s, k[p]["x0"])
        rng("vnKnAci" + s, *k[p]["ci"])
    pr = J["eps_law_kn"]["pairs"]
    m("vnSratio", pr["fp32/fp16"]["ratio"])
    rng("vnSratioci", *pr["fp32/fp16"]["ci"])
    m("vnBratio", pr["bf16/fp16"]["ratio"])
    # Table I row: the over-relaxation set of scripts/fp32_map.kn_sets (omega >= 1, 0.2 <= chi <= 3)
    S = [r for r in rows if r["omega"] >= 1 - 1e-9 and 0.2 <= r["chi"] <= 3]
    assert len(S) == k["fp32"]["n"], (len(S), k["fp32"]["n"])
    chi = np.array([r["chi"] for r in S])
    nu = np.array([r["nu"] for r in S])
    b = np.array([r["beta"] for r in S])
    rf = {f"{q:g}": fit(chi / nu**q, b)["rms"] for q in (0.0, 0.5, 1.0)}
    assert abs(rf["0.5"] - k["fp32"]["rms_half"]) < 1e-6, rf
    D["fits_fp32"] = {"n": len(S), "q": k["fp32"]["q"], "q95": k["fp32"]["q95"], "A": k["fp32"]["x0"],
                      "A95": k["fp32"]["ci"], "rms_fixed": rf}
    # the stall around omega = 1: the complete stall (beta <= -0.999) on each line, contiguous through omega = 1
    def line(c):
        return sorted((r for r in rows if r["chi0"] == c), key=lambda r: r["omega"])
    band = {}
    for c in (0.7, 1.0):
        L = line(c)
        i = next(j for j, r in enumerate(L) if r["omega"] == 1.0)
        lo = hi = i
        while lo > 0 and L[lo - 1]["beta"] <= -0.999:
            lo -= 1
        while hi < len(L) - 1 and L[hi + 1]["beta"] <= -0.999:
            hi += 1
        band[c] = (L[lo]["omega"], L[hi]["omega"])
    assert band[0.7][1] == band[1.0][1]
    m("vnSbandLoA", band[0.7][0], "{:.1f}")
    m("vnSbandLoB", band[1.0][0], "{:.1f}")
    m("vnSbandHi", band[1.0][1], "{:.1f}")
    one = {r["omega"]: r["beta"] for r in line(1.4)}
    m("vnSoneLo", one[0.98])
    m("vnSoneOne", one[1.0])
    m("vnSoneHi", one[1.02])
    m("vnSoneTwo", {r["omega"]: r["beta"] for r in line(2.0)}[1.0])
    # crossings of beta = -1/2: over-relaxation at the main U and at U = 1e-2; below omega = 1 in the three formats
    X = J["crossings"]
    hi07 = [c for c in X if c["prec"] == "fp32" and c["line"] == 0.7 and c["side"] == "hi"]
    assert len(hi07) == 1
    m("vnSomMain", hi07[0]["omega"])
    ph = [c for c in J["crossings_phys"] if c["line"] == 0.7 and c["side"] == "hi"]
    assert len(ph) == 1
    m("vnSomPhys", ph[0]["omega"])
    for c, s in ((0.7, "A"), (1.0, "B")):
        om = [x["omega"] for x in X if x["side"] == "lo" and x["line"] == c]
        assert {x["prec"] for x in X if x["side"] == "lo" and x["line"] == c} == {"fp16", "bf16", "fp32"}
        rng("vnLoCross" + s, min(om), max(om))
    # sigma-hat = k/4 steps under the registered rule (d = 1e-3, saturated positions left out)
    T = [t for t in J["teeth"] if not t["sat0.001"]]
    tp = [t for t in T if t["kind"] == "tooth"]
    cp = [t for t in T if t["kind"] == "control"]
    m("vnSteethPos", sum(t["pos0.001"] for t in tp), "{:d}")
    m("vnSteethN", len(tp), "{:d}")
    m("vnSctrlPos", sum(t["pos0.001"] for t in cp), "{:d}")
    m("vnSctrlN", len(cp), "{:d}")
    from math import comb
    a, n1, c0, n0 = sum(t["pos0.001"] for t in tp), len(tp), sum(t["pos0.001"] for t in cp), len(cp)
    K, N = a + c0, n1 + n0
    pval = sum(comb(n1, x) * comb(n0, K - x) for x in range(a, min(K, n1) + 1)) / comb(N, K)
    m("vnSteethP", pval, "{:.3f}")
    # FTCS control: the step at small and moderate nu, and at nu = 0.25
    st = {(f["var"], f["nu0"]): f["chi_star"] for f in J["ftcs_steps"]}
    m("vnSFDlow", st[("d", 0.001)])
    assert abs(st[("d", 0.03)] - st[("d", 0.001)]) < 5e-3
    m("vnSFDhigh", st[("d", 0.25)])


# ---------------------------------------------------------------- carried over from v8 ---------------------------
def v8():
    v = rj("paper", "data", "v8_numbers.json")
    rz = v["modes"]["rz"]
    rng("vnRZc", rz["c_min"], rz["c_max"], "{:.1f}")
    m("vnRZn", rz["n"], "{:d}")
    sr = v["modes"]["sr"]
    m("vnSRmax", sr["hi_maxabs"])
    m("vnSRlomax", sr["lo_max"], "{:.1f}")
    for p, s in FMT.items():
        m("vnUsd" + s, v["uscan"][p]["sd"])
    ts = {(t["prec"], t["omega"]): t for t in v["trt_summary"] if t["eq"] == "full"}
    ends = [ts[k]["end"] for k in (("bf16", 1.5), ("bf16", 1.9), ("fp16", 1.5)) if k in ts]
    rng("vnTRTend", min(ends), max(ends), "{:.1f}")


# ---------------------------------------------------------------- Fig. 1 zones and crossing nu -------------------
def zones(rows):
    chiF, _ = chi_ftcs()
    res = {}
    for p, s in FMT.items():
        X0 = D["fits_" + p]["old"]["X0"]  # v8.1 calibration: the zone test is out of sample on the new points
        Z = {"Zone": [0, 0], "Zthree": [0, 0]}
        bad3 = []
        for r in rows:
            if r["prec"] != p or r["src"] == "second_var" or r["omega"] <= 1 or r["omega1"]:
                continue
            lbm, ftc = X0 * math.sqrt(r["nu"]), float(chiF(r["nu"]))
            stall = r["beta"] < -0.5
            if lbm < r["chi"] < ftc:  # FD: stall, ours: decay
                Z["Zone"][0] += 1
                Z["Zone"][1] += stall
            elif ftc < r["chi"] < lbm:  # FD: decay, ours: stall
                Z["Zthree"][0] += 1
                Z["Zthree"][1] += not stall
                if not stall:
                    bad3.append((r["chi"] / lbm, r["beta"], r["omega"]))
        for z, (n, bad) in Z.items():
            m(f"vn{z}n{s}", n, "{:d}")
            m(f"vn{z}bad{s}", bad, "{:d}")
        if bad3:
            m("vnZthreeRatio" + s, min(b[0] for b in bad3))
            m("vnZthreeBeta" + s, max(b[1] for b in bad3))
            m("vnZthreeNear" + s, sum(b[2] < 1.06 for b in bad3), "{:d}")
        # omega = 1: FD predicts decay above chi*_F
        o1 = [r for r in D["omega1"] if r["prec"] == p]
        z2 = [r for r in o1 if r["chi"] > float(chiF((1 / 1.0 - 0.5) / 3))]
        m(f"vnZtwon{s}", len(z2), "{:d}")
        m(f"vnZtwostall{s}", sum(r["beta"] < -0.5 for r in z2), "{:d}")
        # LBM-FD crossing nu with the omega >= 1 fit: X0 sqrt(nu) = chi*_F(nu)
        Xa = D["fits_" + p]["ge1"]["X0"]
        nus = np.logspace(-4, math.log10(1 / 6), 4000)
        d = Xa * np.sqrt(nus) - chiF(nus)
        i = int(np.argmax(d > 0))
        m("vnCross" + s, 3 * nus[i], "{:.2f}")  # cell Knudsen number
        m("vnCrossOm" + s, 1 / (3 * nus[i] + 0.5))
        res[p] = Z
    D["zones"] = res
    m("vnFDatOne", float(chiF(1 / 6)))



def zones_fig(rows):
    """Zone counts as drawn in Fig. 1: X0 of the omega >= 1 fit, all points (earlier and added), omega > 1."""
    chiF, _ = chi_ftcs()
    for p, s in FMT.items():
        X0 = D["fits_" + p]["ge1"]["X0"]
        c = {"low": [0, 0], "above": [0, 0]}  # [points, contradicting]
        for r in rows:
            if r["prec"] != p or r["omega"] <= 1 or r["omega1"] or r["beta"] > 0.1 or r["beta"] < -1.05:
                continue
            lbm, ftc = X0 * math.sqrt(r["nu"]), float(chiF(r["nu"]))
            stall = r["beta"] <= -0.5
            if lbm < r["chi"] < ftc:
                c["low"][0] += 1
                c["low"][1] += stall
            elif ftc < r["chi"] < lbm:
                c["above"][0] += 1
                c["above"][1] += not stall
        m("vnFigLowN" + s, c["low"][0], "{:d}")
        m("vnFigLowBad" + s, c["low"][1], "{:d}")
        m("vnFigAboveN" + s, c["above"][0], "{:d}")
        m("vnFigAboveBad" + s, c["above"][1], "{:d}")

def safe(rows):
    """Smallest beta at chi >= 1.9 over the design points and the adaptive lines with chi0 = 2."""
    b = [r["beta"] for r in rows if r["chi"] >= 1.9]
    for x in open(os.path.join(ROOT, "results", "kinetic_adaptive.jsonl")):
        r = json.loads(x)
        if r["chi0"] >= 1.9:
            b.append(r["beta"])
    m("vnSafeMin", min(b))
    m("vnSafeMax", max(b))
    m("vnSafeN", len(b), "{:d}")
    om = [json.loads(x)["omega"] for x in open(os.path.join(ROOT, "results", "kinetic_adaptive.jsonl"))]
    m("vnAdOmlo", min(om), "{:.1f}")
    m("vnAdOmhi", max(om))


def stored_coeff():
    """Decay-rate bias of the shear wave with SR when omega, not 2 - omega, is stored rounded (results/dense.md)."""
    for ln in open(os.path.join(ROOT, "results", "dense.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 14 and c[:9] == ["32", "1.99", "0.01", "30971", "fp16", "omega", "full", "sr", "32"]:
            m("vnStoredBias", 100 * abs(float(c[9])), "{:.1f}")
            m("vnStoredBiasSe", 100 * float(c[10]), "{:.1f}")
            m("vnStoredPred", 100 * abs(float(c[13])), "{:.1f}")


def main():
    rows, _ = KC.load()
    fd()
    qpin()
    collapse(rows)
    omega_one()
    quad()
    prereg()
    tgv()
    fp32()
    v8()
    zones(rows)
    zones_fig(rows)
    safe(rows)
    stored_coeff()
    out = os.path.join(ROOT, "paper")
    with open(os.path.join(out, "v9_numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% Generated by paper/scripts/v9_numbers.py from committed result files. Do not edit.\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    with open(os.path.join(out, "data", "v9_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# Numbers of the v9 manuscript (paper/scripts/v9_numbers.py)\n\n| macro | value |\n|---|---|\n")
        for k, v in M.items():
            f.write(f"| `\\{k}` | {v} |\n")
    keep = {k: v for k, v in D.items() if k not in ("omega_one_rows", "prereg_positions")}
    json.dump(keep, open(os.path.join(out, "data", "v9_numbers.json"), "w"), indent=1, default=float)
    print(f"{len(M)} macros")


if __name__ == "__main__":
    main()

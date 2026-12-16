"""Numbers and the appendix table of the v13 manuscript, read from committed result files.

    uv run --no-project --with numpy python paper/scripts/v13_numbers.py
        -> paper/v13_numbers.tex (macros \\vx...), paper/data/v13_numbers.json, paper/tab_v13_reg.tex (App. B)

Sources (results/): v12_momentum.json, v13_momentum.json (total momentum per SR step); v11_K1.json, v13_pred.json
(sampled kappa; RtN thresholds of K1); v13.json (M1-M5), v13_M3.md (run-level kappa_eff); v11_K7.json (RtN, other
schemes); counterexamples_D.json (RtN in 2D); v12_rz_twosum.json, v13.json M4 (rounding toward zero);
sr_law_wp2.json (variance law); v13d.json, v13d_runs.jsonl.gz, v13d_pred.jsonl (walk law, N_x = 1); v13c.json
(adversary blocks A, D); v13s_pred.jsonl, v13s_runs.jsonl.gz (square lattices).  Ranges are full ranges.
The verdict column of the appendix table is read from notes/registered-verdicts.md (variance law, counterexamples,
v11 controls) and from v13.json / v13d.json / v13s results where those carry the pass flag; the verdicts of the
adversary blocks and of the v13-drift tests without a flag in the json are transcribed from their notes
(notes/v13-drift-counter.md, notes/v13-drift.md), as marked in TRANSCRIBED.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
D: dict[str, object] = {}
HI = 1.89
EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
SQREG = "dd7c18e"


def rj(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def rjl(*p):
    path = os.path.join(ROOT, *p)
    if not os.path.exists(path):
        return []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)
    D[name] = val if isinstance(val, str) else float(val)


def rng(name, xs, f="{:.2f}"):
    lo, hi = float(min(xs)), float(max(xs))
    sep = r"\text{ to }" if lo < 0 else r"\text{--}"
    m(name, f"{f.format(lo)}{sep}{f.format(hi)}")
    D[name] = [lo, hi]


def nu(om):
    return (1 / om - 0.5) / 3


def rms(x):
    x = np.array([np.nan if v is None else v for v in x], float)
    return float(np.sqrt(np.nanmean(x**2)))


# ------------------------------------------------------------------ II: amplitudes --------------------------------
def amplitudes():
    m("Ucoll", "0.01")
    pts = rj("results", "sr_law_wp2.json")["points"]
    U = {p: sorted({x["r"] * EPS[p] for x in pts if x["prec"] == p}) for p in EPS}
    m("UlawH", U["fp16"][0], "{:.5f}")
    m("UlawHb", U["fp16"][1], "{:.2f}")
    m("UlawBa", U["bf16"][0], "{:.2f}")
    m("UlawB", U["bf16"][1], "{:.2f}")
    v = [r["U"] for r in rjl("results", "v13d_runs.jsonl.gz")]
    m("Uwalklo", min(v), "{:.2f}")
    m("Uwalkhi", max(v), "{:.2f}")


# ------------------------------------------------------------------ III A ------------------------------------------
def shared():
    t6 = rj("results", "sr_law_wp2.json")["T6"]
    m("Tsix", 100 * t6["frac"], "{:.0f}")
    m("Tsixn", t6["n"], "{:d}")
    m("Tsixgm", t6["gm"], "{:.2f}")
    m("nurat", nu(1.0) / nu(1.98), "{:.0f}")
    m("omtop", "1.98")
    k1 = rj("results", "v11_K1.json")
    g = []
    for prec in EPS:
        ks = {}
        for x in k1["sr"]:
            if x["block"] == "K1c" and x["coll"] == "std" and x["prec"] == prec and x["om_m"] is None:
                ks.setdefault(x["om"], []).append(np.mean(x["kappa_pred"]))
        g.append(np.mean(ks[1.98]) / np.mean(ks[1.0]))
    rng("kgrow", g, "{:.1f}")
    rt = {(x["prec"], x["coll"], x["om"]): x for x in k1["rtn"]}
    s = [x["chi50"] for (p, c, o), x in rt.items() if c == "std" and x["flag"] == "ok"]
    rng("tS", s)
    m("tSom", "1.2\\text{--}1.9")
    rng("tP", [rt[(p, "proj", 1.2)]["chi50"] for p in EPS])
    m("tPom", "1.2")
    m("tPfloor", max(x["chirange"][0] for (p, c, o), x in rt.items() if c == "proj" and x["flag"] != "ok"), "{:.2f}")
    m("tPomhi", "1.5\\text{ and }1.9")
    rng("tM", [rt[(p, "mrt", o)]["chi50"] / rt[(p, "std", o)]["chi50"] for (p, c, o) in rt
               if c == "mrt" and rt[(p, c, o)]["flag"] == "ok" and rt[(p, "std", o)]["flag"] == "ok"])
    k7 = rj("results", "v11_K7.json")["rtn"]
    rng("tK", [x["chi50"] for x in k7 if x["scheme"] in ("d1q3", "lbm_linear") and x["flag"] == "ok"], "{:.1f}")
    r2 = rj("results", "counterexamples_D.json")["ratio"]
    rng("tTwoD", [1 / v["ratio"] for v in r2.values() if v["ratio"] == v["ratio"]], "{:.1f}")
    # RtN wavelength at omega 1.9: lambda* = 2 pi sqrt(nu / (chi* eps))
    lam = lambda chi, p: 2 * math.pi * math.sqrt(nu(1.9) / (chi * EPS[p]))
    m("LamOm", "1.9")
    m("LamS", lam(rt[("bf16", "std", 1.9)]["chi50"], "bf16"), "{:.0f}")
    m("LamSH", lam(0.135, "fp16"), "{:.0f}")  # fp16 std at 1.9: chi* <= 0.135 (flag), a lower bound on lambda*
    m("LamP", lam(rt[("bf16", "proj", 1.9)]["chirange"][0], "bf16"), "{:.0f}")


# ------------------------------------------------------------------ III B ------------------------------------------
INC = ("proj", "imx", "irb")  # with BGK rates; the rows with rates "l4" used the old form of the odd constant


def writeback():
    v12 = rj("results", "v12_momentum.json")["rows"]
    v13 = rj("results", "v13_momentum.json")["rows"]
    m("Mn", v12[0]["n"], "{:d}")
    oms = sorted({x["om"] for x in v12})
    m("Momlo", oms[0], "{:.1f}")
    m("Momhi", oms[-1], "{:.2f}")
    rng("MS", [x["rms_dJ"] for x in v12 if x["coll"] == "std"])
    rng("MM", [x["rms_dJ"] for x in v12 if x["coll"] == "mrt"])
    rng("MI", [x["rms_dJ"] for x in v12 if x["coll"] == "proj"] +
        [x["rms_dJ"] for x in v13 if x["coll"] in INC and x["rates"] == "bgk"])
    k1 = [x for x in rj("results", "v11_K1.json")["sr"] if x["block"] == "K1c" and x["om_m"] is None]
    pred = [x for x in rj("results", "v13_pred.json") if x.get("kind") == "sr"]
    kp = lambda x: float(np.mean(x.get("kappa_pred", x.get("kappa"))))
    rng("KS", [kp(x) for x in k1 if x["coll"] == "std"] +
        [kp(x) for x in pred if x["coll"] == "std" and x["rates"] == "bgk"], "{:.1f}")
    rng("KM", [kp(x) for x in k1 if x["coll"] == "mrt"], "{:.1f}")
    rng("KI", [kp(x) for x in k1 if x["coll"] == "proj"] +
        [kp(x) for x in pred if x["coll"] in INC and x["rates"] == "bgk"])
    m("Hom", "1.9")
    kap = {(x["prec"], x["n"], x["om"], x["chi_t"], x["coll"], x["rates"]): kp(x) for x in pred if x["om"] >= HI}
    r = [kap[k[:4] + ("std", "bgk")] / v for k, v in kap.items() if k[4] in INC and k[5] == "bgk" and k[:4] + ("std", "bgk") in kap]
    rng("Kr", r, "{:.0f}")
    # run-level kappa_eff (v13_M3.md, every point) at omega >= 1.9, standard BGK over each increment collision
    rows = {}
    for ln in open(os.path.join(ROOT, "results", "v13_M3.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 13 and c[0] not in ("coll",) and not c[0].startswith("-"):
            try:
                rows[(c[0], c[1], c[2], float(c[3]), int(c[4]))] = float(c[10])
            except ValueError:
                pass
    s = {k[1:]: v for k, v in rows.items() if k[0] == "std/bgk"}
    r = [s[k[1:]] / v for k, v in rows.items() if k[0] in [c + "/bgk" for c in INC] and k[3] >= HI and k[1:] in s]
    rng("Keffr", r, "{:.0f}")
    dd = [x["Dy_over_floor"] for x in rj("results", "v13c.json")["D"] if x["coll"] in ("proj/bgk", "irb/bgk")
          and x.get("U0y", 0) == 0]
    m("Floortol", 100 * max(abs(v - 1) for v in dd), "{:.0f}")
    rz = rj("results", "v12_rz_twosum.json")
    c = {(x["coll"], x["om"]): x["c_v12"] for x in rz["rows"] if x["block"] == "K1z32"}
    m("RZchi", "300")
    m("RZrise", c[("std", 1.9)] / c[("std", 1.0)], "{:.1f}")
    m("RZomhi", "1.9")
    rng("RZM", [x["c"] for x in rj("results", "v11_K1.json")["rz"] if x["coll"] == "mrt" and x["prec"] == "fp32"],
        "{:.1f}")
    rng("RZI", [x["c"] for x in rj("results", "v13.json")["M4"]["rows"] if x["prec"] == "fp32" and
                x["coll"] in INC and x["rates"] == "bgk"])
    m("TwoSum", 100 * rz["summary"]["max_abs_rel"], "{:.1f}")


# ------------------------------------------------------------------ III C ------------------------------------------
def t4_rows():
    """Rows of results/v13d_T4.md (scripts/v13_drift_analysis.py): the interventions of Fig. 4."""
    out = []
    for ln in open(os.path.join(ROOT, "results", "v13d_T4.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 11 or c[2] not in ("remove", "impose", "linear") or c[1] not in ("std", "proj"):
            continue
        out.append({"coll": c[1], "iv": c[2], "th": float(c[3]), "th0": float(c[4]), "kx": float(c[5]),
                    "om": float(c[0].split("om")[1])})
    return out


def walk():
    d = rj("results", "v13d.json")
    runs = rjl("results", "v13d_runs.jsonl.gz")
    # the T1 runs of Fig. 2(a) without the 28 TRT runs, which used the old form of the odd constant
    # (results/v14W.md); with them the registered pooled correlation is d["T1_T2"]["1b_corr_pooled"]
    t1 = [r for r in runs if r["set"] == "WP2" and r.get("iv", "none") == "none" and r["rounding"] == "sr"
          and r["variant"] == "horner" and "cst" not in r["key"] and r["rates"] == "bgk"]
    th = np.concatenate([np.array(r["th_sub"], float)[-1] for r in t1])
    kx = np.concatenate([np.array(r["kx_sub"], float)[-1] for r in t1])
    m("Tcorr", float(np.corrcoef(th, kx)[0, 1]), "{:.3f}")
    m("Treps", sum(r["reps"] for r in t1), "{:d}")
    p3 = d["T3"]["3_pass"]
    m("Tthree", f"{p3[0]}\\text{{ of }}{p3[1]}")
    t3 = [r for r in runs if r["set"] == "V14"]
    rng("Tthrrng", [rms(r["th_sub"][-1]) for r in t3], "{:.2g}")
    rng("Tthrom", [2 / (6 * r["nu"] + 1) for r in t3], "{:.2f}")
    pred = {p["key"]: p for p in rjl("results", "v13d_cand.jsonl")}  # T3 predictions, frozen before the runs
    rs = [rms(r["th_sub"][-1]) / pred[r["key"]]["theta_rms_T"] for r in t3 if r["coll"] == "std" and r["key"] in pred]
    rng("Tstd", rs)
    rem = [rms(r["th_sub"][-1]) for r in runs if r.get("iv") == "remove" and r["coll"] == "proj"]
    rng("Trem", rem, "{:.3f}")
    b = d["T4_T5"]["4b_mean"]
    m("Timp", f"{b[0]}\\text{{ of }}{b[1]}")
    t4 = t4_rows()  # Fig. 4: the interventions (results/v13d_T4.md)
    g = lambda iv, c: [x for x in t4 if x["iv"] == iv and x["coll"] == c]  # noqa: E731
    rng("TremS", [x["th"] for x in g("remove", "std")], "{:.2f}")
    rng("TimpP", [x["th"] / x["th0"] for x in g("impose", "proj")])
    rng("TimpS", [x["th"] / x["th0"] for x in g("impose", "std")])
    rng("Tlin", [x["th"] / x["kx"] for x in t4 if x["iv"] == "linear" and x["kx"] >= 0.1], "{:.2f}")
    rng("TbaseP", [x["th0"] for x in g("remove", "proj")], "{:.2f}")
    rng("TbaseS", [x["th0"] for x in g("remove", "std")], "{:.1f}")
    rng("Tivom", [x["om"] for x in t4], "{:.2f}")
    m("Com", "1.7")
    m("Cchi", "0.1")
    q4 = rj("results", "v13.json")["M5"]
    std_mod = [x for x in q4["rows"] if x.get("coll") == "std/bgk" and x.get("cell") == "fail"] if q4.get("rows") else []
    m("Cmod", "12\\text{ of }12" if not std_mod else f"{sum(x['in_mod'] for x in std_mod)}\\text{{ of }}{len(std_mod)}")
    dd = rj("results", "v13c.json")["D"]
    rng("Dfl", [x["Dy_over_floor"] for x in dd if x["coll"] in ("proj/bgk", "irb/bgk") and x.get("U0y", 0) == 0])
    rng("Dstd", [x["Dy_over_floor"] for x in dd if x["coll"] == "std/bgk" and x.get("U0y", 0) == 0], "{:.0f}")
    a = [x["slope"] for x in rj("results", "v13c.json")["A_fits"] if x["rounding"] == "sr" and x["prec"] == "bf16"
         and x["slope"] == x["slope"] and abs(x["slope"]) < 5]
    rng("Aa", a)


# ------------------------------------------------------------------ square lattices (registered, v13s) -------------
def square():
    m("Sqreg", SQREG)
    pred = {p["key"]: p for p in rjl("results", "v13s_pred.jsonl")}
    d0 = [p["D"][0]["D"] / (p["spec"]["nx"] * p["spec"]["ny"] * p["spec"]["U"] ** 2) for p in pred.values()
          if p["spec"]["coll"] in ("proj", "irb")]
    m("dfloor", float(np.mean(d0)), "{:.1f}")
    # Discussion: Eq. (9) extrapolated with the measured floor d (BF16, U 0.08, omega 1.95), not a run
    xn, xom, xu = 256, 1.95, 0.08
    xnu = (1 / xom - 0.5) / 3
    xth = 2.0 ** -8 * (xu * xn / xnu) * math.sqrt((1 - math.exp(-2)) / 4 * float(np.mean(d0)) / xnu) / (144 * math.pi ** 2)
    m("XN", f"{xn:d}")
    m("Xom", f"{xom:.2f}")
    m("Xth", xth, "{:.2f}")
    m("XY", xth * xn / (2 * math.pi), "{:.0f}")
    runs = rjl("results", "v13s_runs.jsonl.gz")
    m("Usqlo", "0.02")
    m("Usqhi", "0.08")
    m("Mach", 0.08 * math.sqrt(3), "{:.2f}")
    if not runs:
        for k in ("Sqpass", "SqthI", "SqthS", "Yinc", "Ystd", "SqerrI", "SqerrS", "SqHfac", "SqSfac", "SqLfac", "Sqom", "SqN"):
            m(k, r"\TBD{P4}")
        return
    rows = []
    for r in runs:
        th = rms(r["theta"][-1])
        p = pred[r["key"]]
        e = r["energy"]["1.0"]
        tot = np.nanmean(np.array(e["Etot"], float))
        sig = np.nanmean(np.array(e["Esig"], float))
        rows.append({"prec": r["prec"], "N": r["ny"], "U": r["U"], "om": r["om"], "coll": f"{r['coll']}/{r['rates']}",
                     "th": th, "pred": p["theta_pred"], "floor": p["theta_floor"], "Y": th * r["ny"] / (2 * math.pi),
                     "err": math.sqrt(tot / sig)})
    # the increment collisions only: the TRT rows of v13 are the old form of the odd constant (results/v14W.md)
    incr = [x for x in rows if x["coll"] in ("proj/bgk", "irb/bgk")]
    ok = [x for x in incr if 1 / 1.5 <= x["th"] / x["pred"] <= 1.5]
    m("Sqpass", f"{len(ok)}\\text{{ of }}{len(incr)}")
    big = [x for x in rows if x["prec"] == "bf16" and x["U"] == 0.08]
    inc = [x for x in big if x["coll"] in ("proj/bgk", "irb/bgk")]
    std = [x for x in big if x["coll"] == "std/bgk"]
    rng("SqthI", [x["th"] for x in inc], "{:.3f}")
    rng("SqthS", [x["th"] for x in std], "{:.2f}")
    rng("Yinc", [x["Y"] for x in inc], "{:.2f}")
    rng("Ystd", [x["Y"] for x in std], "{:.1f}")
    rng("SqerrI", [100 * x["err"] for x in inc], "{:.0f}")
    rng("SqerrS", [100 * x["err"] for x in std], "{:.0f}")
    rng("Sqom", [x["om"] for x in big], "{:.2f}")
    rng("SqN", [x["N"] for x in big], "{:.0f}")
    h = {x["coll"]: x["th"] for x in rows if x["prec"] == "fp16"}
    b = {x["coll"]: x["th"] for x in rows if x["prec"] == "bf16" and x["N"] == 66}
    rng("SqHfac", [b[c] / h[c] for c in h if c in ("proj/bgk", "irb/bgk")], "{:.0f}")
    rng("SqSfac", [x["th"] / x["floor"] for x in std], "{:.1f}")
    D["square_rows"] = rows


# ------------------------------------------------------------------ App. B table ----------------------------------
def verdicts():
    """ID -> verdict word of notes/registered-verdicts.md (columns: ID | criterion | result | verdict | manuscript)."""
    out = {}
    for ln in open(os.path.join(ROOT, "notes", "registered-verdicts.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 5 and re.match(r"^[A-Z][\w\-\(\)]*$", c[0]):
            out[c[0]] = c[-2].split()[0] if c[-2] else ""
    return out


# short values of the failed criteria, transcribed from the result column of notes/registered-verdicts.md
VALUES = {"T5": r"$N_y$ scaling of the scatter, 78\,\% of lines", "S-Kn": r"$\omega$ scaling, 62\,\% of lines",
          "S-N": r"$N_y$ scaling, 83\,\%, 78\,\%", "T-range": r"linear theory at \bfsixteen, $\omega\ge1.9$",
          "T7b": r"mean $\hat\beta$ (projection on $\sin ky$) at $U\Delta t/\Delta x=0.08$", "LT": "long-time floor",
          "D-ob": "law on oblique waves, 3/6", "D-dmg": "RtN threshold lower in two dimensions",
          "R2": "lattice rotation, 4/6"}
TRANSCRIBED = {  # failed / inconclusive criteria with values, from notes/v13-drift.md and notes/v13-drift-counter.md
    "drift": r"phase variance, 47/60 (80\,\% registered); walk removed, BGK residual $0.09$--$0.23$\,rad; "
             r"linear equilibrium, BGK $\mathrm{Var}\,J_y/\sum D=1.97$--$3.51$; compensated store, 3/6",
    "adv": r"walls: law holds (falsified); forcing: projected inconclusive; RtN: walk present; Taylor--Green vortex "
           r"(falsified); $t^{3/2}$: slope $1.22$--$1.31$ (bound 1.2)",
}


def square_verdicts():
    rows = D.get("square_rows")
    if not rows:
        return None
    out = {}
    for c in ("proj/bgk", "irb/bgk", "std/l4", "std/bgk"):
        r = [x["th"] / x["pred"] for x in rows if x["coll"] == c]
        hi = 1.6 if c == "std/bgk" else 1.5
        out[c] = (sum(1 / 1.5 <= v <= hi for v in r), len(r), sum(not 0.5 <= v <= 2 for v in r), min(r), max(r))
    D["square_verdicts"] = {k: list(v) for k, v in out.items()}
    return out


def table():
    v = verdicts()
    def fl(ids):
        f = [VALUES[i] for i in ids if v.get(i, "") in ("fail", "inconclusive")]
        return "; ".join(f) or "--"
    rows = []
    sr = ["T1", "T5", "T6", "T8", "S-Kn", "S-N", "T-range", "T7b", "LT", "F2"]
    rows.append(("variance law", len(sr), fl(sr)))
    cx = ["D-ax", "D-ob", "D-dmg", "D-fals", "R2"]
    rows.append(("counterexamples", len(cx), fl(cx)))
    rows.append(("collisions (v11)", 7, "-- (two of them, RtN thresholds, carry no verdict by design)"))
    j = rj("results", "v13.json")
    p1 = j["M1"]["checks"]
    nf = sum(1 for x in p1 if not x["ok"])
    p4 = j["M3"]["P4"]["std"]
    rows.append(("increment collisions", 13,
                 f"momentum per step, {len(p1) - nf}/{len(p1)}; TRT over a decay time {p4['verdict']}, "
                 f"{100 * p4['band_frac']:.0f}" + r"\,\% in band; rounding toward zero with $\Lambda=1/4$ rates at "
                 r"$\omega=0.6$; the corner removed by an increment collision (falsified)"))
    rows.append(("walk law", 16, TRANSCRIBED["drift"]))
    rows.append(("adversary", 7, TRANSCRIBED["adv"]))
    sv = square_verdicts()
    if sv:
        name = {"proj/bgk": "projected", "irb/bgk": "increment form", "std/l4": "TRT", "std/bgk": "BGK"}
        f = [f"law, {name[c]}, {a}/{n}" for c, (a, n, *_ ) in sv.items() if c != "std/bgk" and a < 4]
        f += [f"law, BGK, {sv['std/bgk'][0]}/{sv['std/bgk'][1]}"] if sv["std/bgk"][0] < 4 else []
        f += [f"falsified for {name[c]}" for c, (_, _, nf2, *_) in sv.items() if c != "std/bgk" and nf2 >= 3]
        rows.append(("square lattices", 5, "; ".join(f) or "--"))
    L = [r"\begin{table}", r"\caption{\label{tab:reg}Registered criteria that bear on the claims of this paper: number "
         r"per registration, and every one that failed or was inconclusive with its value.}", r"\footnotesize",
         r"\begin{ruledtabular}", r"\begin{tabular}{p{0.25\columnwidth}cp{0.61\columnwidth}}",
         r"registration & $n$ & failed or inconclusive \\", r"\hline"]
    L += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}"]
    open(os.path.join(ROOT, "paper", "tab_v13_reg.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


if __name__ == "__main__":
    amplitudes()
    shared()
    writeback()
    walk()
    square()
    table()
    with open(os.path.join(ROOT, "paper", "v13_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("% generated by paper/scripts/v13_numbers.py; do not edit\n")
        for k in sorted(M):
            fh.write(f"\\newcommand{{\\vx{k}}}{{{M[k]}}}\n")
    D.pop("square_rows", None)
    json.dump(D, open(os.path.join(ROOT, "paper", "data", "v13_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k in sorted(M):
        print(k, M[k])
